#!/usr/bin/env python3
"""Publication-quality SVG charts from serve-bench JSON (pure stdlib).

The three chart grammars behind gmlx's docs/benchmarks.md figures. One
encoding grammar across the set: ENGINE owns color (gmlx = accent, reference
engine = neutral gray), ARM owns line style (solid =
baseline, dashed = speculative, so baselines compare like-for-like across
engines), log-scaled x so "widening with depth" is
geometrically honest.

  panels       per-model: prefill panel over decode panel, shared log-x
  fleet-ratio  hero: gmlx/reference speedup vs depth, one line per model
  mtp-lift     speculative (MTP) / baseline decode lift vs depth

Samples aggregate as MEDIAN over ok requests pooled across rounds; decode uses
full-length samples only (>= 150 output tokens). Model names render verbatim;
retitle with --label OLD=NEW. serve-bench.py invokes this automatically after
a run (see --no-svg there).
"""
import argparse
import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------- themes

FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

THEMES = {
    "light": {
        "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e",
        "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7",
        # Okabe-Ito colorblind-safe ordering (pale yellow swapped for a dark
        # gold that reads on white); distinguishable under deutan/protan/tritan.
        "series": ["#0072b2", "#e69f00", "#009e73", "#d55e00",
                   "#cc79a7", "#56b4e9", "#8c6d1f", "#525252"],
    },
    "dark": {
        "surface": "#1a1a19", "ink": "#ffffff", "ink2": "#c3c2b7",
        "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835",
        # Okabe-Ito, lightened leads for dark ground; yellow usable here.
        "series": ["#56b4e9", "#e69f00", "#009e73", "#d55e00",
                   "#cc79a7", "#0072b2", "#f0e442", "#bdbdbd"],
    },
}


def die(msg):
    sys.stderr.write("plot-bench: error: %s\n" % msg)
    sys.exit(2)


def need(d, key, ctx):
    if not isinstance(d, dict) or key not in d:
        die("missing field '%s' in %s" % (key, ctx))
    return d[key]


# ---------------------------------------------------------------- svg core

def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


class Svg:
    def __init__(self, w, h, theme):
        self.w, self.h, self.t = w, h, theme
        self.parts = []

    def raw(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size, fill, anchor="start", weight=None,
             opacity=None, rotate=None, tabular=False, halo=None):
        a = ['x="%.1f"' % x, 'y="%.1f"' % y, 'font-size="%.1f"' % size,
             'fill="%s"' % fill]
        if anchor != "start":
            a.append('text-anchor="%s"' % anchor)
        if weight:
            a.append('font-weight="%s"' % weight)
        if opacity is not None:
            a.append('opacity="%.2f"' % opacity)
        if rotate is not None:
            a.append('transform="rotate(%.1f %.1f %.1f)"' % (rotate, x, y))
        if halo:
            a.append('stroke="%s" stroke-width="3.5" stroke-linejoin="round" '
                     'paint-order="stroke"' % halo)
        if tabular:
            a.append('style="font-variant-numeric: tabular-nums"')
        self.parts.append("<text %s>%s</text>" % (" ".join(a), esc(s)))

    def line(self, x1, y1, x2, y2, stroke, width=1.0, dash=None, opacity=None):
        a = ['x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"' % (x1, y1, x2, y2),
             'stroke="%s"' % stroke, 'stroke-width="%.1f"' % width]
        if dash:
            a.append('stroke-dasharray="%s"' % dash)
        if opacity is not None:
            a.append('opacity="%.2f"' % opacity)
        self.parts.append("<line %s/>" % " ".join(a))

    def rect(self, x, y, w, h, fill, rx=0, opacity=None, title=None):
        a = ['x="%.1f" y="%.1f" width="%.1f" height="%.1f"' % (x, y, w, h),
             'fill="%s"' % fill]
        if rx:
            a.append('rx="%.1f"' % rx)
        if opacity is not None:
            a.append('opacity="%.2f"' % opacity)
        if title:
            self.parts.append("<rect %s><title>%s</title></rect>"
                              % (" ".join(a), esc(title)))
        else:
            self.parts.append("<rect %s/>" % " ".join(a))

    def path(self, d, fill="none", stroke=None, width=None, dash=None,
             linejoin="round", linecap="round", title=None, opacity=None):
        a = ['d="%s"' % d, 'fill="%s"' % fill]
        if stroke:
            a.append('stroke="%s"' % stroke)
        if width:
            a.append('stroke-width="%.1f"' % width)
        if opacity is not None:
            a.append('opacity="%.2f"' % opacity)
        if dash:
            a.append('stroke-dasharray="%s"' % dash)
        a.append('stroke-linejoin="%s" stroke-linecap="%s"' % (linejoin, linecap))
        if title:
            self.parts.append("<path %s><title>%s</title></path>"
                              % (" ".join(a), esc(title)))
        else:
            self.parts.append("<path %s/>" % " ".join(a))

    def circle(self, cx, cy, r, fill, stroke=None, sw=None, title=None):
        a = ['cx="%.1f" cy="%.1f" r="%.1f"' % (cx, cy, r), 'fill="%s"' % fill]
        if stroke:
            a.append('stroke="%s" stroke-width="%.1f"' % (stroke, sw or 1.0))
        if title:
            self.parts.append("<circle %s><title>%s</title></circle>"
                              % (" ".join(a), esc(title)))
        else:
            self.parts.append("<circle %s/>" % " ".join(a))

    def render(self):
        head = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
                'viewBox="0 0 %d %d" font-family="%s">'
                % (self.w, self.h, self.w, self.h, esc(FONT)))
        bg = '<rect x="0" y="0" width="%d" height="%d" fill="%s"/>' % (
            self.w, self.h, self.t["surface"])
        return head + "\n" + bg + "\n" + "\n".join(self.parts) + "\n</svg>\n"


def est_w(s, size):
    return 0.58 * size * len(str(s))


def nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / max(n, 1)))
    for m in (1, 2, 2.5, 5, 10, 20):
        if span / (step * m) <= n:
            step *= m
            break
    t0 = math.ceil(lo / step) * step
    ticks, v = [], t0
    while v <= hi + 1e-9:
        ticks.append(round(v, 10))
        v += step
    return ticks


def fmt_num(v):
    if v >= 1000:
        return "%.0f" % v
    if v >= 100:
        return "%.0f" % v
    if v >= 10:
        return "%.1f" % v
    return "%.2f" % v


def fmt_ratio(v):
    return "%.2fx" % v


def fmt_tick(v):
    return "%g" % round(v, 6)


# ---------------------------------------------------------------- loader

def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        die("input file not found: %s" % path)
    except json.JSONDecodeError as e:
        die("not valid JSON: %s (%s)" % (path, e))


# decode_tps / tpot_ms use FULL-LENGTH samples only: llama-server truncates
# gpt-oss (harmony) generation at deep context, and those short samples poison
# the decode median. prefill_tps is measured at TTFT so it uses all ok samples.
FULL_TOK = 150

# depths to exclude from serve charts (set from --drop-depth in main)
_DROP_DEPTHS = set()


def med_cv(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, 0.0
    med = statistics.median(vals)
    cv = (statistics.pstdev(vals) / med * 100.0) if med and len(vals) > 1 else 0.0
    return med, cv


def parse_serve(path, data):
    """-> list of cell dicts: model, runtime, arm, depth, conc, metric medians."""
    results = need(data, "results", path)
    cells = []
    for key, cell in results.items():
        parts = key.split("|")
        if len(parts) != 5:
            continue  # e.g. trailing "<model>|llama|mtp@3" acceptance blob
        model, runtime, arm, depth_s, conc_s = parts
        try:
            depth, conc = int(depth_s), int(conc_s)
        except ValueError:
            continue
        if depth in _DROP_DEPTHS:
            continue
        samples = need(cell, "samples", "%s cell %s" % (path, key))
        ok = [s for s in samples if s.get("ok")]
        if not ok:
            continue
        full = [s for s in ok if (s.get("output_tokens") or 0) >= FULL_TOK]
        row = {"model": model, "runtime": runtime, "arm": arm,
               "depth": depth, "conc": conc, "n": len(ok), "n_full": len(full)}
        for metric in ("decode_tps", "prefill_tps", "tpot_ms"):
            src = ok if metric == "prefill_tps" else (full or ok)
            row[metric], row[metric + "_cv"] = med_cv([s.get(metric) for s in src])
        cells.append(row)
    if not cells:
        die("no usable result cells in %s" % path)
    return cells


# ---------------------------------------------------------------- filters

def relabel(label, maps):
    for old, new in maps:
        label = label.replace(old, new)
    return label


def keep(label, include, exclude):
    if include and not any(s in label for s in include):
        return False
    if exclude and any(s in label for s in exclude):
        return False
    return True


# ---------------------------------------------------------------- figure

class Fig:
    """Title/subtitle/legend chrome; leaves a plot rect."""

    def __init__(self, args, default_title):
        self.t = THEMES[args.theme]
        if args.palette:
            self.t = dict(self.t, series=[c if c.startswith("#") else "#" + c
                                          for c in args.palette.split(",")])
        self.fs = args.font_size
        # legend font scales up so it stays legible when the SVG is shrunk into
        # an HTML contact-sheet pane.
        self.lfs = args.font_size * getattr(args, "legend_scale", 1.0)
        self.svg = Svg(args.width, args.height, self.t)
        self.args = args
        self.title = args.title if args.title is not None else default_title
        self.subtitle = args.subtitle

    def color(self, i):
        return self.t["series"][i % len(self.t["series"])]

    def layout(self, legend_items, left=None, bottom=None, right=None):
        """legend_items: [(label, color, kind)] kind in line|dash|swatch."""
        fs, t, svg = self.fs, self.t, self.svg
        pad = fs * 1.4
        y = pad + fs * 0.4
        if self.title:
            y += fs * 0.9
            svg.text(pad, y, self.title, fs * 1.45, t["ink"], weight="600")
            y += fs * 0.8
        if self.subtitle:
            y += fs * 0.5
            svg.text(pad, y, self.subtitle, fs * 1.0, t["ink2"])
            y += fs * 0.4
        top = y + fs * 1.2
        pleft = pad + (left if left is not None else fs * 3.4)
        pright = self.svg.w - pad - (right or 0)
        pbottom = self.svg.h - pad - (bottom if bottom is not None else fs * 2.6)
        lpos = self.args.legend
        if not legend_items or lpos == "none":
            return pleft, top, pright, pbottom
        lfs = self.lfs
        item_ws = [lfs * 2.0 + est_w(lbl, lfs) + lfs * 1.4
                   for lbl, *_ in legend_items]
        if lpos == "right":
            lw = max(item_ws) + lfs
            pright = self.svg.w - pad - lw
            ly = top + lfs * 0.5
            for it, _ in zip(legend_items, item_ws):
                self._legend_item(pright + lfs, ly, *it)
                ly += lfs * 1.7
            return pleft, top, pright, pbottom
        # top / bottom: flow-wrap rows
        rows, cur, curw = [], [], 0.0
        avail = self.svg.w - 2 * pad
        for it, w in zip(legend_items, item_ws):
            if cur and curw + w > avail:
                rows.append(cur)
                cur, curw = [], 0.0
            cur.append((it, w))
            curw += w
        rows.append(cur)
        rh = lfs * 1.7
        if lpos == "bottom":
            ly = self.svg.h - pad - rh * (len(rows) - 1) - fs * 0.2
            pbottom -= rh * len(rows)
        else:
            ly = top + fs * 0.3
            top += rh * len(rows) + fs * 0.4
        for row in rows:
            lx = pad
            for it, w in row:
                self._legend_item(lx, ly, *it)
                lx += w
            ly += rh
        return pleft, top, pright, pbottom

    def _legend_item(self, x, y, label, color, kind, shape="circle"):
        fs, svg = self.lfs, self.svg
        if kind == "swatch":
            svg.rect(x, y - fs * 0.75, fs * 0.9, fs * 0.9, color, rx=3)
        else:
            dash = "5,4" if kind == "dash" else None
            svg.line(x, y - fs * 0.3, x + fs * 1.3, y - fs * 0.3, color,
                     width=2.5, dash=dash)
            draw_marker(svg, x + fs * 0.65, y - fs * 0.3, fs * 0.22, shape,
                        color, self.t["surface"], sw=1.5)
        svg.text(x + fs * 1.7, y, label, fs, self.t["ink2"])

    def save(self):
        out = self.args.out
        d = os.path.dirname(out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(out, "w") as f:
            f.write(self.svg.render())
        print("wrote %s" % out)


# ------------------------------------------------------- shared axes

def y_scale(vals, logy, zero=False):
    lo, hi = min(vals), max(vals)
    if logy:
        lo = max(lo, 1e-6)
        l0, l1 = math.log2(lo), math.log2(hi)
        ticks = [2 ** e for e in range(int(math.floor(l0)),
                                       int(math.ceil(l1)) + 1)]
        while len(ticks) > 8:
            ticks = ticks[::2]
        lo, hi = ticks[0], max(ticks[-1], hi)

        def to_f(v):
            return (math.log2(max(v, 1e-6)) - math.log2(lo)) / \
                   (math.log2(hi) - math.log2(lo) or 1.0)
        return ticks, to_f
    # Anchor at zero only when the data actually reaches into the bottom
    # fifth of the range. Two engine lines pinned high in a zero-anchored
    # panel (decode 40 vs 43) are visually indistinguishable; clamping to
    # the data range spends the panel height on the gap between the lines
    # and lets the tick labels say the baseline is not zero.
    if zero and lo > 0.20 * hi:
        zero = False
    if zero:
        lo = 0.0
    pad = (hi - lo) * 0.08 or 1.0
    hi += pad
    if not zero:
        lo = max(0.0, lo - pad)
    ticks = nice_ticks(lo, hi)

    def to_f(v):
        return (v - lo) / (hi - lo)
    return ticks, to_f


def draw_grid_y(fig, px0, py0, px1, py1, ticks, to_f, fmt=fmt_tick):
    svg, t, fs = fig.svg, fig.t, fig.fs
    for v in ticks:
        y = py1 - to_f(v) * (py1 - py0)
        if y < py0 - 1 or y > py1 + 1:
            continue
        svg.line(px0, y, px1, y, t["grid"], width=1)
        svg.text(px0 - fs * 0.5, y + fs * 0.35, fmt(v), fs * 0.9, t["muted"],
                 anchor="end", tabular=True)
    svg.line(px0, py1, px1, py1, t["axis"], width=1.2)


def draw_marker(svg, cx, cy, r, shape, color, stroke, sw=2):
    """Filled marker: 'triangle' (area-matched to the circle, centroid on cy),
    'diamond', or 'circle' (default). Shape is a redundant channel alongside
    color."""
    if shape == "triangle":
        rr = r * 1.5
        svg.path("M %.1f,%.1f L %.1f,%.1f L %.1f,%.1f Z" % (
            cx, cy - rr, cx + rr * 0.92, cy + rr * 0.5, cx - rr * 0.92,
            cy + rr * 0.5), fill=color, stroke=stroke, width=sw * 0.75)
    elif shape == "diamond":
        rr = r * 1.25
        svg.path("M %.1f,%.1f L %.1f,%.1f L %.1f,%.1f L %.1f,%.1f Z" % (
            cx, cy - rr, cx + rr, cy, cx, cy + rr, cx - rr, cy),
            fill=color, stroke=stroke, width=sw * 0.75)
    else:
        svg.circle(cx, cy, r, color, stroke=stroke, sw=sw)


# ------------------------------------------------------- chart grammar

REF_NAME = {"llama": "llama.cpp", "ds4": "ds4-server", "omlx": "oMLX",
            "mtplx": "MTPLX"}


def _is_dark(t):
    return t["ink"].lower() in ("#ffffff", "#fff")


def gmlx_accent(t):
    return t["series"][0]                 # #0072b2 light / #56b4e9 dark


def ref_gray(t):
    return "#9a9a95" if _is_dark(t) else "#6f6f6d"


def fmt_depth_k(d):
    if d < 1000:
        return str(d)
    if d < 10000:
        return ("%.1fk" % (d / 1000.0)).replace(".0k", "k")
    return "%dk" % round(d / 1000.0)


def log_x(depths, x0, x1, pad_frac=0.06):
    pos = sorted({d for d in depths if d > 0})
    lo, hi = pos[0], pos[-1]
    l0, l1 = math.log10(lo), math.log10(hi)
    span = (l1 - l0) or 1.0
    pad = pad_frac * (x1 - x0)
    ax0, ax1 = x0 + pad, x1 - pad

    def fx(d):
        return ax0 + (math.log10(max(d, lo)) - l0) / span * (ax1 - ax0)
    return fx


def _lines_panel(fig, rect, series, ylabel, depths, fx, draw_x=True,
                 ratio=False, refline=None, zero=True, label_best_gmlx=False,
                 valfmt=None):
    """Draw one line panel into rect=(px0,py0,px1,py1). series entries:
    {pts:{depth:(val,cv)}, color, dash(bool), shape?}."""
    svg, t, fs = fig.svg, fig.t, fig.fs
    px0, py0, px1, py1 = rect
    vals = [v for s in series for v, _ in s["pts"].values()]
    if refline is not None:
        vals.append(refline)
    if not vals:
        return
    ticks, to_f = y_scale(vals, False, zero=zero)
    fmt = (lambda v: fmt_tick(v) + "x") if ratio else fmt_tick
    draw_grid_y(fig, px0, py0, px1, py1, ticks, to_f, fmt=fmt)
    if refline is not None:
        yr = py1 - to_f(refline) * (py1 - py0)
        svg.line(px0, yr, px1, yr, t["ink2"], width=1.6, dash="2,3")
        svg.text(px1 - fs * 0.2, yr - fs * 0.35, fmt(refline), fs * 0.8,
                 t["muted"], anchor="end")
    last_lx = None
    for d in depths:
        x = fx(d)
        svg.line(x, py1, x, py1 + (fs * 0.35 if draw_x else 0), t["axis"],
                 width=1)
        if draw_x:
            lab = fmt_depth_k(d)
            # skip a tick label that would collide with the previous one
            if last_lx is not None and x - last_lx < est_w(lab, fs * 0.85) * 0.7:
                continue
            svg.text(x, py1 + fs * 1.4, lab, fs * 0.85, t["muted"],
                     anchor="middle", tabular=True)
            last_lx = x
    fnum = valfmt or (fmt_ratio if ratio else fmt_num)
    # direct-label the final point of the strongest gmlx series in this panel
    lbl_s = None
    if label_best_gmlx:
        gm = [s for s in series if s.get("_gmlx") and s["pts"]]
        if gm:
            lbl_s = max(gm, key=lambda s: s["pts"][max(s["pts"])][0])
    for s in series:
        pts = sorted(s["pts"].items())
        seq = [(fx(d), py1 - to_f(v) * (py1 - py0)) for d, (v, _) in pts]
        w = s.get("width", 2.4)
        op = s.get("opacity")
        if len(seq) > 1:
            svg.path("M" + " L".join("%.1f,%.1f" % xy for xy in seq),
                     stroke=s["color"], width=w, opacity=op,
                     dash="6,5" if s["dash"] else None)
        if not s.get("nomark"):
            for (x, y) in seq:
                draw_marker(svg, x, y, fs * 0.26, s.get("shape", "circle"),
                            s["color"], t["surface"], sw=2)
        if s is lbl_s and seq:
            x, y = seq[-1]
            _, (v, _) = pts[-1]
            svg.text(x + fs * 0.5, y - fs * 0.45, fnum(v), fs * 0.85,
                     s["color"], anchor="start", weight="600", tabular=True)
    svg.text(px0 - fs * 3.0, (py0 + py1) / 2, ylabel, fs * 0.95, t["muted"],
             anchor="middle", rotate=-90)
    return to_f          # so callers can place direct labels on the same scale


def _panel_split(fig, top, bottom, pleft, pright, cap_lines=0):
    """Two stacked panels sharing x; reserve caption space below."""
    fs = fig.fs
    cap_h = cap_lines * fs * 1.35 + (fs * 0.6 if cap_lines else 0)
    xtick_h = fs * 2.6                    # room for shared x labels + title
    usable = bottom - top - cap_h
    gap = fs * 3.0
    ph = (usable - gap - xtick_h) / 2
    r_top = (pleft, top, pright, top + ph)
    r_bot = (pleft, top + ph + gap, pright, top + ph + gap + ph)
    return r_top, r_bot, top + ph + gap + ph + xtick_h


def _serve_cells(args):
    cells = []
    for path in args.inputs:
        data = load_json(path)
        if not (isinstance(data, dict) and "results" in data):
            die("%s: expected serve-bench JSON" % path)
        for c in parse_serve(path, data):
            if c["conc"] == args.concurrency:
                cells.append(c)
    return cells


def chart_panels(args):
    """Per-model: prefill panel stacked above decode panel, shared log-x.
    Engine=color, arm=style. One model per invocation; --model picks one out
    of a multi-model run JSON."""
    cells = _serve_cells(args)
    if args.model:
        cells = [c for c in cells if c["model"] == args.model]
    models = sorted({c["model"] for c in cells})
    if len(models) != 1:
        die("panels expects exactly one model, got %s (pick with --model)"
            % (models or "no cells"))
    model = models[0]
    ref_rt = next((r for r in ("ds4", "omlx", "mtplx")
                   if any(c["runtime"] == r for c in cells)), "llama")
    t = THEMES[args.theme]
    # arm owns style GLOBALLY: solid = baseline, dashed = speculative, on
    # every engine -- baselines compare like-for-like across engines even
    # when the reference has no speculative arm.
    spec_rt = {rt: any(c["runtime"] == rt and c["arm"] != "baseline"
                       for c in cells) for rt in ("gmlx", ref_rt)}
    # a second speculative arm on one engine (two drafters) gets its own
    # marker shape and its arm in the legend
    spec_arms = {rt: sorted({c["arm"] for c in cells if c["runtime"] == rt
                             and c["arm"] != "baseline"}, reverse=True)
                 for rt in ("gmlx", ref_rt)}
    arm_labels = dict(args.arm_labels)
    has_base = any(c["arm"] == "baseline" for c in cells)

    def build(metric, arms=None):
        by = {}                            # (rt,arm) -> {depth:(v,cv)}
        for c in cells:
            if c["runtime"] not in ("gmlx", ref_rt) or c[metric] is None:
                continue
            if arms is not None and c["arm"] not in arms:
                continue
            by.setdefault((c["runtime"], c["arm"]), {})[c["depth"]] = (
                c[metric], c[metric + "_cv"])
        out = []
        for (rt, arm), pts in by.items():
            out.append({"rt": rt, "arm": arm, "pts": pts,
                        "color": gmlx_accent(t) if rt == "gmlx"
                        else ref_gray(t), "_gmlx": rt == "gmlx",
                        "dash": arm != "baseline",
                        "shape": ("triangle" if arm in spec_arms[rt][1:2]
                                  else "circle")})
        return out

    # prefill: base-vs-base, or every arm when no engine ran a baseline
    pre = build("prefill_tps", arms={"baseline"} if has_base else None)
    dec = build("decode_tps")                        # decode: base + speculative
    depths = sorted({d for s in pre + dec for d in s["pts"]})
    if not depths:
        die("no data for %s" % model)
    # legend: one entry per (engine, arm) drawn. An engine with no speculative
    # arm reads as best-available -> bare engine name; engines with both show
    # "<eng> baseline" (solid) and "<eng> speculative (MTP)" (dashed).
    seen, items = set(), []
    for s in dec + pre:
        key = (s["rt"], s["arm"])
        if key in seen:
            continue
        seen.add(key)
        eng = "gmlx" if s["rt"] == "gmlx" else REF_NAME.get(ref_rt, ref_rt)
        if "%s:%s" % key in arm_labels:
            lbl = arm_labels["%s:%s" % key]
        elif not spec_rt[s["rt"]]:
            lbl = eng
        elif s["arm"] == "baseline":
            lbl = "%s baseline" % eng
        elif len(spec_arms[s["rt"]]) > 1:
            lbl = "%s speculative (%s)" % (eng, s["arm"].upper())
        else:
            lbl = "%s speculative (MTP)" % eng
        items.append((lbl, s["color"], "dash" if s["dash"] else "line",
                      s["shape"]))
    fig = Fig(args, "%s: prefill & decode vs KV depth"
              % relabel(model, args.labels))
    pleft, top, pright, pbottom = fig.layout(items, left=fig.fs * 3.6)
    fx = log_x(depths, pleft, pright)
    r_top, r_bot, xlab_y = _panel_split(fig, top, pbottom, pleft, pright)
    # "(baseline)" on the prefill axis: prefill is base-vs-base only; the
    # qualifier says the panel has no speculative arm to look for.
    _lines_panel(fig, r_top, pre,
                 "prefill tok/s (baseline)" if has_base else "prefill tok/s",
                 depths, fx, draw_x=False, label_best_gmlx=True)
    _lines_panel(fig, r_bot, dec, "decode tok/s", depths, fx, draw_x=True,
                 label_best_gmlx=True)
    fig.svg.text((pleft + pright) / 2, xlab_y, "KV depth (tokens, log scale)",
                 fig.fs * 0.95, fig.t["muted"], anchor="middle")
    fig.save()


def _ratio_series(cells, num_rt, den_rt, metric, arm):
    """{model: {depth: ratio}} for num_rt/den_rt at the given arm."""
    idx = {}
    for c in cells:
        if c["arm"] == arm and c[metric] is not None:
            idx[(c["model"], c["runtime"], c["depth"])] = c[metric]
    out = {}
    for (m, rt, d), v in idx.items():
        if rt != num_rt:
            continue
        den = idx.get((m, den_rt, d))
        if den:
            out.setdefault(m, {})[d] = v / den
    return out


def _direct_labels(fig, rect, entries):
    """entries: [(y, text, color)] placed at the right edge, de-collided."""
    svg, fs = fig.svg, fig.fs
    px0, py0, px1, py1 = rect
    entries = sorted(entries, key=lambda e: e[0])
    minsp = fs * 1.02
    for i in range(1, len(entries)):
        y0 = entries[i - 1][0]
        if entries[i][0] - y0 < minsp:
            entries[i] = (y0 + minsp, entries[i][1], entries[i][2])
    if entries and entries[-1][0] > py1:            # overflowed bottom: shift up
        shift = entries[-1][0] - py1
        entries = [(y - shift, tx, c) for (y, tx, c) in entries]
    for y, tx, c in entries:
        svg.text(px1 + fs * 0.5, y + fs * 0.32, tx, fs * 0.82, c,
                 anchor="start", weight="600")


def chart_fleet_ratio(args):
    """Hero: gmlx/reference throughput ratio vs depth, one line per model.
    Two panels -- prefill (base/base) and decode (speculative/speculative,
    MTP models only). Direct-labeled, no legend box."""
    vs = args.vs

    def _mlabel(m):
        return relabel(m, args.labels)
    cells = [c for c in _serve_cells(args) if keep(c["model"], args.include,
                                                   args.exclude)]
    pre = _ratio_series(cells, "gmlx", vs, "prefill_tps", "baseline")
    dec = {}
    for m, pts in _ratio_series(cells, "gmlx", vs, "decode_tps", "mtp@3").items():
        dec[m] = pts
    if not pre:
        die("no gmlx/%s prefill baseline pairs found" % vs)
    t = THEMES[args.theme]
    # 3 exemplar hues (Okabe-Ito, CVD-safe); the rest of the fleet is ghosted.
    # Deliberately skip series[0] (the gmlx engine accent) so blue keeps one
    # meaning across the doc -- these are rank-keyed, not entity-keyed.
    EX = [t["series"][1], t["series"][2], t["series"][3]]  # gold, green, verm.
    depths = sorted({d for pts in pre.values() for d in pts}
                    | {d for pts in dec.values() for d in pts})
    n_pre, n_dec = len(pre), len(dec)
    fig = Fig(args, "gmlx vs %s: throughput speedup across the fleet"
              % REF_NAME.get(vs, vs))

    def pick_exemplars(dct):
        # fastest / median / slowest by each model's deepest-depth ratio
        rank = sorted(dct, key=lambda m: dct[m][max(dct[m])], reverse=True)
        idx = list(range(len(rank))) if len(rank) <= 3 \
            else [0, len(rank) // 2, len(rank) - 1]
        return {rank[j]: EX[k] for k, j in enumerate(idx)}

    ex_pre, ex_dec = pick_exemplars(pre), pick_exemplars(dec)

    def exlabel(dct, m):
        return "%s %s" % (_mlabel(m), fmt_ratio(dct[m][max(dct[m])]))
    rmargin = max(est_w(exlabel(d, m), fig.fs * 0.82)
                  for d, ex in ((pre, ex_pre), (dec, ex_dec)) for m in ex)
    pleft, top, pright, pbottom = fig.layout([], left=fig.fs * 3.6,
                                             right=rmargin + fig.fs * 1.2)
    fx = log_x(depths, pleft, pright)
    r_top, r_bot, xlab_y = _panel_split(fig, top, pbottom, pleft, pright,
                                        cap_lines=2)

    def render(dct, ex, rect, ylabel, draw_x):
        ser = []
        for m in sorted(dct, key=lambda m: m not in ex):   # ghosts first
            is_ex = m in ex
            ser.append({"pts": {d: (v, None) for d, v in dct[m].items()},
                        "color": ex[m] if is_ex else t["muted"], "dash": False,
                        "width": 2.8 if is_ex else 1.3,
                        "opacity": None if is_ex else 0.32,
                        "nomark": not is_ex, "_gmlx": False})
        # crop: floor just below the data min (1.0 included so 1x stays visible)
        to_f = _lines_panel(fig, rect, ser, ylabel, depths, fx, draw_x=draw_x,
                            ratio=True, refline=1.0, zero=False)
        _, py0, _, py1 = rect
        ents = [(py1 - to_f(dct[m][max(dct[m])]) * (py1 - py0),
                 exlabel(dct, m), c) for m, c in ex.items()]
        _direct_labels(fig, rect, ents)

    render(pre, ex_pre, r_top, "prefill speedup", False)
    if dec:
        render(dec, ex_dec, r_bot, "decode speedup", True)
    fig.svg.text((pleft + pright) / 2, xlab_y, "KV depth (tokens, log scale)",
                 fig.fs * 0.95, fig.t["muted"], anchor="middle")
    cap1 = ("Each ghosted line is one model; fastest / median / slowest are "
            "highlighted and labeled.")
    cap2 = ("Prefill: baseline, %d models. Decode: speculative (MTP), %d models "
            "(models with no MTP arm on both engines appear in prefill only)."
            % (n_pre, n_dec))
    fig.svg.text(pleft, xlab_y + fig.fs * 1.4, cap1, fig.fs * 0.78,
                 fig.t["muted"], anchor="start")
    fig.svg.text(pleft, xlab_y + fig.fs * 2.6, cap2, fig.fs * 0.78,
                 fig.t["muted"], anchor="start")
    fig.save()


def chart_mtp_lift(args):
    """MTP decode / baseline decode (same engine) vs depth, one line per MTP
    model. gmlx accent; optional llama.cpp own-lift in gray."""
    def _mlabel(m):
        return relabel(m, args.labels)
    cells = [c for c in _serve_cells(args) if keep(c["model"], args.include,
                                                   args.exclude)]
    gm = _mtp_lift(cells, "gmlx")
    ll = _mtp_lift(cells, "llama") if args.with_ref else {}
    if not gm:
        die("no gmlx MTP/baseline pairs found")
    t = THEMES[args.theme]
    pal = t["series"]
    order = sorted(gm, key=lambda m: gm[m][max(gm[m])], reverse=True)
    color = {m: pal[i % len(pal)] for i, m in enumerate(order)}
    depths = sorted({d for pts in gm.values() for d in pts})
    fig = Fig(args, "Speculative (MTP) decode lift vs KV depth" if ll
              else "gmlx: speculative (MTP) decode lift vs KV depth")
    rmargin = max(est_w(_mlabel(m), fig.fs * 0.82) for m in order)
    # legend conveys the style grammar only; per-model identity is direct-labeled
    items = ([("gmlx (per-model color)", t["ink2"], "line", "circle"),
              ("llama.cpp (gray)", ref_gray(t), "dash", "circle")]
             if ll else [])
    pleft, top, pright, pbottom = fig.layout(
        items, left=fig.fs * 3.6, right=rmargin + fig.fs * 1.2)
    fx = log_x(depths, pleft, pright)
    ser = []
    for m in order:
        if m in ll:                            # gray dashed ref lift (recedes)
            ser.append({"pts": {d: (v, None) for d, v in ll[m].items()},
                        "color": ref_gray(t), "dash": True, "width": 1.4,
                        "opacity": 0.55, "nomark": True, "_gmlx": False})
    for m in order:                            # gmlx per-model colored on top
        ser.append({"pts": {d: (v, None) for d, v in gm[m].items()},
                    "color": color[m], "dash": False, "_gmlx": False})
    py1 = pbottom
    # crop: floor just below the data min (gm + gray ll + 1.0 all in scale)
    to_f = _lines_panel(fig, (pleft, top, pright, pbottom), ser,
                        "decode lift (MTP / baseline)", depths, fx, draw_x=True,
                        ratio=True, refline=1.0, zero=False)
    ents = [(py1 - to_f(gm[m][max(gm[m])]) * (py1 - top),
             _mlabel(m), color[m]) for m in order]
    _direct_labels(fig, (pleft, top, pright, pbottom), ents)
    fig.svg.text((pleft + pright) / 2, pbottom + fig.fs * 2.4,
                 "KV depth (tokens, log scale)", fig.fs * 0.95,
                 fig.t["muted"], anchor="middle")
    fig.save()


def _mtp_lift(cells, rt):
    base = {(c["model"], c["depth"]): c["decode_tps"] for c in cells
            if c["runtime"] == rt and c["arm"] == "baseline"
            and c["decode_tps"] is not None}
    out = {}
    for c in cells:
        if c["runtime"] == rt and c["arm"] != "baseline" \
                and c["decode_tps"] is not None:
            b = base.get((c["model"], c["depth"]))
            if b:
                out.setdefault(c["model"], {})[c["depth"]] = c["decode_tps"] / b
    return out


def chart_batch_scaling(args):
    def cells_from(paths):
        out = []
        for path in paths:
            out.extend(parse_serve(path, load_json(path)))
        return out

    def pick(cells, where):
        sel = [c for c in cells if c["arm"] == args.arm
               and c["runtime"] == args.runtime
               and (args.model in c["model"] if args.model else True)]
        models = sorted({c["model"] for c in sel})
        if len(models) > 1:
            die("multiple models in %s (%s); pick one with --model"
                % (where, ", ".join(models)))
        return sel

    main_cells = pick(cells_from(args.inputs), ", ".join(args.inputs))
    if not main_cells:
        die("no cells match arm=%s runtime=%s" % (args.arm, args.runtime))
    ref_cells = pick(cells_from([args.ref]), args.ref) if args.ref else []
    rows = []
    for cells, is_ref in ((main_cells, False), (ref_cells, True)):
        per = {}
        for c in cells:
            per.setdefault(c["depth"], {})[c["conc"]] = (
                c["conc"] * c["decode_tps"], c["decode_tps_cv"])
        for depth, pts in per.items():
            raw = fmt_depth_k(depth) + " ctx"
            if is_ref:
                raw += " (%s)" % args.ref_label
            rows.append({"raw": raw, "depth": depth, "dash": is_ref,
                         "pts": pts})
    rows = [r for r in rows if keep(r["raw"], args.include, args.exclude)]
    if not rows:
        die("no series left after --include/--exclude")
    rows.sort(key=lambda r: (r["depth"], r["dash"]))
    fig = Fig(args, "Aggregate decode throughput vs concurrent streams")
    ci = {d: i for i, d in enumerate(sorted({r["depth"] for r in rows}))}
    items = []
    for r in rows:
        r["label"] = relabel(r["raw"], args.labels)
        r["color"] = fig.color(ci[r["depth"]])
        items.append((r["label"], r["color"], "dash" if r["dash"] else "line"))
    px0, py0, px1, py1 = fig.layout(items, left=fig.fs * 3.4)
    concs = sorted({c for r in rows for c in r["pts"]})
    xpos = {c: px0 + (px1 - px0) * ((i + 0.5) / len(concs))
            for i, c in enumerate(concs)}
    _lines_panel(fig, (px0, py0, px1, py1), rows, "aggregate decode tok/s",
                 concs, lambda c: xpos[c], zero=True)
    fig.svg.text((px0 + px1) / 2, py1 + fig.fs * 2.5, "concurrent streams",
                 fig.fs * 0.95, fig.t["muted"], anchor="middle")
    fig.save()


def _fmt_comma_int(v):
    return "{:,}".format(int(round(v)))


def _fmt_k_tick(v, use_k=True):
    if v == 0:
        return "0"
    if use_k and v >= 1000 and abs(v % 1000) < 1e-6:
        return "%dk" % int(round(v / 1000.0))
    return _fmt_comma_int(v)


def _qm_depth_colors(t):
    # Okabe-Ito colorblind-safe: blue (1k), emerald (64k), amber (128k).
    return {
        "1k": t["series"][0],
        "64k": t["series"][2],
        "128k": t["series"][1],
    }


def _qm_depth_color(t, dlbl, idx):
    dcols = _qm_depth_colors(t)
    return dcols.get(dlbl, t["series"][idx % len(t["series"])])


def _qm_axis_scale(quants_data, quant_order, depths, base_key, peak_key,
                   min_max, n_ticks=6):
    """Choose a clean upper bound >= min_max and nice x-axis ticks."""
    vals = [float(min_max)]
    for qname in quant_order:
        qobj = quants_data.get(qname)
        if not isinstance(qobj, dict):
            continue
        for row in qobj.get("rows") or ():
            if row.get("depth_label") not in depths:
                continue
            v = row.get(base_key)
            if v is not None:
                vals.append(float(v))
            if peak_key and row.get(peak_key) is not None:
                vals.append(float(row[peak_key]))
    hi = max(vals)
    # Pad slightly only if data exceeds min_max so bars never clamp.
    if hi > float(min_max):
        hi *= 1.05
    ticks = [tv for tv in nice_ticks(0.0, hi, n=n_ticks) if tv >= 0.0]
    x_max = max(hi, ticks[-1] if ticks else hi, 1.0)
    return x_max, ticks


def _qm_row_val(quants_data, qname, dlbl, key):
    qobj = quants_data.get(qname)
    if not isinstance(qobj, dict):
        return None
    for row in qobj.get("rows") or ():
        if row.get("depth_label") == dlbl:
            v = row.get(key)
            return float(v) if v is not None else None
    return None


def _qm_draw_panel(svg, t, box, title, subnote, quant_order, quants_data,
                   depths, base_key, peak_key, x_max, ticks,
                   ref_x=None, label_fn=None, compact=False,
                   lpad=None, rpad=None):
    """Draw a horizontal grouped-bar panel with optional peak cap + diamond."""
    x0, y0, x1, y1 = box
    dark = _is_dark(t)
    band_fill = "#ffffff" if dark else "#000000"
    band_op = 0.03 if dark else 0.025

    tfs = 13.0 if compact else 14.5
    sfs = 10.5 if compact else 11.5
    qfs = 11.5 if compact else 13.0
    subfs = 9.5 if compact else 10.5
    vfs = 10.2 if compact else 11.2
    if lpad is None:
        lpad = 114.0 if compact else 144.0
    if rpad is None:
        rpad = 88.0 if compact else 166.0

    svg.text(x0, y0 + tfs, title, tfs, t["ink"], weight="600")
    if subnote:
        svg.text(x1, y0 + tfs, subnote, sfs, t["muted"], anchor="end")

    px0 = x0 + lpad
    px1 = x1 - rpad
    py0 = y0 + (26.0 if compact else 30.0)
    py1 = y1 - (24.0 if compact else 28.0)
    pw = max(px1 - px0, 1.0)
    ph = max(py1 - py0, 1.0)

    def fx(v):
        return px0 + (max(0.0, min(float(v), x_max)) / x_max) * pw

    # Vertical gridlines + x-axis ticks
    use_k = x_max >= 2000.0
    for tv in ticks:
        tx = fx(tv)
        svg.line(tx, py0, tx, py1, t["grid"], width=1.0)
        svg.text(tx, py1 + (15.0 if compact else 17.0),
                 _fmt_k_tick(tv, use_k=use_k),
                 sfs, t["muted"], anchor="middle", tabular=True)
    if ref_x is not None and 0 < ref_x <= x_max:
        rx = fx(ref_x)
        svg.line(rx, py0, rx, py1, t["muted"], width=1.1, dash="4,4",
                 opacity=0.6)
    svg.line(px0, py0, px0, py1, t["axis"], width=1.2)
    svg.line(px0, py1, px1, py1, t["axis"], width=1.2)

    n_q = len(quant_order)
    n_d = len(depths)
    row_h = ph / max(n_q, 1)
    bar_gap = (2.5 if compact else 3.5) if n_d == 3 else 4.0
    max_bar = (11.0 if compact else 13.5) if n_d == 3 else 15.0
    bar_h = max(2.0, min(max_bar,
                         (row_h - 10.0 - bar_gap * (n_d - 1)) / max(n_d, 1)))
    group_h = n_d * bar_h + (n_d - 1) * bar_gap

    for qi, qname in enumerate(quant_order):
        qobj = need(quants_data, qname, "quants")
        rows = need(qobj, "rows", "quant %s" % qname)
        by_depth = {r["depth_label"]: r for r in rows if "depth_label" in r}
        ry0 = py0 + qi * row_h
        if qi % 2 == 1:
            svg.rect(x0, ry0 + 1.0, x1 - x0, max(row_h - 2.0, 1.0),
                     band_fill, rx=4, opacity=band_op)
        mid_y = ry0 + row_h * 0.5
        svg.text(px0 - 10.0, mid_y - 1.0, qname, qfs, t["ink"],
                 anchor="end", weight="600")
        sub = qobj.get("sublabel")
        size_gib = qobj.get("size_gib")
        if sub is not None:
            svg.text(px0 - 10.0, mid_y + (11.5 if compact else 13.0),
                     str(sub), subfs, t["muted"], anchor="end")
        elif size_gib is not None:
            svg.text(px0 - 10.0, mid_y + (11.5 if compact else 13.0),
                     "%.1f GiB" % float(size_gib),
                     subfs, t["muted"], anchor="end", tabular=True)

        gy0 = mid_y - group_h * 0.5
        for di, dlbl in enumerate(depths):
            row = by_depth.get(dlbl)
            if not row or row.get(base_key) is None:
                continue
            val = float(row[base_key])
            pk = (float(row[peak_key])
                  if peak_key and row.get(peak_key) is not None else None)
            by = gy0 + di * (bar_h + bar_gap)
            cy = by + bar_h * 0.5
            col = _qm_depth_color(t, dlbl, di)
            vx = fx(val)
            svg.rect(px0, by, max(vx - px0, 1.0), bar_h, col, rx=2.2)
            end_x = vx
            if pk is not None and pk > val:
                pkx = fx(pk)
                svg.rect(vx, by, max(pkx - vx, 1.0), bar_h, col, rx=1.5,
                         opacity=0.28)
                draw_marker(svg, pkx, cy, 3.6 if compact else 4.2, "diamond",
                            col, t["surface"], sw=1.4)
                end_x = pkx
            elif pk is not None:
                draw_marker(svg, fx(pk), cy, 3.6 if compact else 4.2, "diamond",
                            col, t["surface"], sw=1.4)
            txt, txt_col, txt_w = (
                label_fn(qname, dlbl, row, val, pk)
                if label_fn else (_fmt_comma_int(val), t["ink2"], None)
            )
            lx = end_x + (7.5 if pk is not None else 6.0)
            svg.text(lx, cy + vfs * 0.34, txt, vfs, txt_col, anchor="start",
                     weight=txt_w, tabular=True, halo=t["surface"])


def chart_quant_matrix(args):
    """Multi-quant comparison chart from docs/benchmarks.json."""
    data = load_json(args.inputs[0])
    sec = need(data, args.section, args.inputs[0])
    quants = need(sec, "quants", args.section)
    order = need(sec, "order", args.section)
    if not order:
        die("empty 'order' list in %s" % args.section)
    for qname in order:
        need(quants, qname, "%s.quants" % args.section)
    builds = sec.get("builds", {})
    meth = sec.get("methodology", {})
    hw = sec.get("hardware", "")
    model = sec.get("model", args.section)
    rounds = meth.get("rounds", 2)
    decode_batch = meth.get("decode_batch", 16)

    t = THEMES[args.theme]
    view = args.view
    w = args.width if args.width > 0 else (
        1200 if view == "consecutive" else 1360)
    h = args.height if args.height > 0 else (
        810 if view == "consecutive" else 890)
    svg = Svg(w, h, t)
    pad_x = 34.0

    bparts = []
    if builds.get("gmlx"):
        bparts.append("gmlx %s" % builds["gmlx"])
    if builds.get("mlx-kquant"):
        bparts.append("mlx-kquant %s" % builds["mlx-kquant"])
    bstr = " / ".join(bparts)
    head_meta = ", ".join(p for p in (hw, bstr, "%d mirrored rounds" % rounds)
                          if p)
    if view == "consecutive":
        default_title = ("%s: cold prefill and pure consecutive c=%d decode"
                         % (model, decode_batch))
        default_sub = (
            "%s. Consecutive decode excludes prefill and drain tail."
            % head_meta
        )
    else:
        default_title = "%s across %d quants" % (model, len(order))
        default_sub = "%s. Context depths: 1k, 64k and 128k." % head_meta
    title = args.title if args.title is not None else default_title
    subtitle = args.subtitle if args.subtitle is not None else default_sub

    svg.text(pad_x, 42.0, title, 21.0, t["ink"], weight="700")
    svg.text(pad_x, 64.0, subtitle, 12.8, t["ink2"])

    # Legend strip
    ly = 90.0
    lx = pad_x
    for idx, (dlbl, txt) in enumerate((("1k", "1k depth"),
                                       ("64k", "64k depth"),
                                       ("128k", "128k depth"))):
        svg.rect(lx, ly - 9.5, 13.0, 11.0, _qm_depth_color(t, dlbl, idx),
                 rx=2.5)
        svg.text(lx + 18.0, ly, txt, 12.2, t["ink2"])
        lx += 18.0 + est_w(txt, 12.2) + 20.0
    # Solid bar + peak diamond legend
    svg.rect(lx, ly - 9.0, 20.0, 10.0, t["ink2"], rx=2.0, opacity=0.75)
    settled_lbl = ("settled full-batch" if view == "consecutive"
                   else "rec (c=1) / settled (c=8, c=16)")
    svg.text(lx + 26.0, ly, settled_lbl, 12.2, t["ink2"])
    lx += 26.0 + est_w(settled_lbl, 12.2) + 20.0
    svg.rect(lx, ly - 9.0, 18.0, 10.0, t["ink2"], rx=2.0, opacity=0.25)
    draw_marker(svg, lx + 18.0, ly - 4.0, 4.2, "diamond", t["ink2"],
                t["surface"], sw=1.4)
    peak_lbl = ("1.0s rolling peak" if view == "consecutive"
                else "greedy (c=1) / 1.0s peak (c=8, c=16)")
    svg.text(lx + 28.0, ly, peak_lbl, 12.2, t["ink2"])

    if view == "consecutive":
        # Derive vertical panel layout from canvas height so --height works.
        body_top = 112.0
        body_bot = h - 38.0
        div_gap = 24.0
        avail_h = max(body_bot - body_top - div_gap, 160.0)
        top_h = avail_h * 0.43
        top_y1 = body_top + top_h
        div_y = top_y1 + div_gap * 0.5
        bot_y0 = top_y1 + div_gap

        pre_order = sorted(
            order,
            key=lambda q: _qm_row_val(quants, q, "64k",
                                      "cold_prefill_tps") or 0.0,
            reverse=True,
        )
        q8_64 = _qm_row_val(quants, "Q8_0", "64k", "cold_prefill_tps")
        q8_128 = _qm_row_val(quants, "Q8_0", "128k", "cold_prefill_tps")
        tok64 = _qm_row_val(quants, order[0], "64k", "prompt_tokens")
        tok128 = _qm_row_val(quants, order[0], "128k", "prompt_tokens")
        pre_sub = (
            "64k = %s tok, 128k = %s tok (TTFT in parentheses)"
            % (_fmt_comma_int(tok64), _fmt_comma_int(tok128))
            if tok64 and tok128 else "median tok/s (TTFT in parentheses)"
        )

        def pre_lbl(qname, dlbl, row, val, _pk):
            ttft = row.get("cold_prefill_ttft_s")
            base = ("%s (%.1fs)" % (_fmt_comma_int(val), float(ttft))
                    if ttft is not None else _fmt_comma_int(val))
            if qname == "Planar-I8":
                ref = q8_64 if dlbl == "64k" else q8_128
                if ref and ref > 0:
                    pct = (val / ref - 1.0) * 100.0
                    return ("%s  +%.0f%% vs Q8_0" % (base, pct),
                            t["ink"], "600")
            return (base, t["ink2"], None)

        pre_max, pre_ticks = _qm_axis_scale(
            quants, pre_order, ("64k", "128k"),
            "cold_prefill_tps", None, 14000.0, n_ticks=7)
        _qm_draw_panel(
            svg, t, (pad_x, body_top, w - pad_x, top_y1),
            "Pure cold prefill (c=1, --no-prompt-cache, median tok/s)",
            pre_sub, pre_order, quants, ("64k", "128k"),
            "cold_prefill_tps", None, pre_max, pre_ticks,
            label_fn=pre_lbl, compact=False,
        )

        svg.line(pad_x, div_y, w - pad_x, div_y, t["grid"], width=1.0)

        dec_order = sorted(
            order,
            key=lambda q: _qm_row_val(quants, q, "1k",
                                      "c16_settled_tps") or 0.0,
            reverse=True,
        )

        def c16_lbl(qname, dlbl, _row, val, pk):
            txt = ("%s (%s pk)" % (_fmt_comma_int(val), _fmt_comma_int(pk))
                   if pk is not None else _fmt_comma_int(val))
            if qname == dec_order[0] and dlbl == "1k":
                return (txt, t["ink"], "600")
            return (txt, t["ink2"], None)

        c16_max, c16_ticks = _qm_axis_scale(
            quants, dec_order, ("1k", "64k", "128k"),
            "c16_settled_tps", "c16_peak_1s_tps", 1060.0, n_ticks=6)
        _qm_draw_panel(
            svg, t, (pad_x, bot_y0, w - pad_x, body_bot),
            "Pure consecutive c=%d decode (settled full-batch tok/s and "
            "1.0s peak)" % decode_batch,
            "window: (max(t_first)+0.5s, min(t_last)] at full c=%d overlap"
            % decode_batch,
            dec_order, quants, ("1k", "64k", "128k"),
            "c16_settled_tps", "c16_peak_1s_tps", c16_max, c16_ticks,
            ref_x=1000.0, label_fn=c16_lbl, compact=False,
        )

        foot = (
            "Source: docs/benchmarks.json (%s). Measured via gmlx serve HTTP "
            "SSE with decode batch %d." % (args.section, decode_batch)
        )
        svg.text(pad_x, h - 16.0, foot, 11.0, t["muted"])
    else:
        gap_x = 34.0
        gap_y = 26.0
        col_w = (w - 2 * pad_x - gap_x) * 0.5
        row_h = (h - 114.0 - 34.0 - gap_y) * 0.5
        lx0, lx1 = pad_x, pad_x + col_w
        rx0, rx1 = lx1 + gap_x, w - pad_x
        ty0, ty1 = 112.0, 112.0 + row_h
        by0, by1 = ty1 + gap_y, ty1 + gap_y + row_h

        def pair_lbl(_q, _d, _r, val, pk):
            if pk is not None:
                return ("%s (%s)" % (_fmt_comma_int(val), _fmt_comma_int(pk)),
                        t["ink2"], None)
            return (_fmt_comma_int(val), t["ink2"], None)

        d_all = ("1k", "64k", "128k")
        p_max, p_ticks = _qm_axis_scale(
            quants, order, d_all, "cold_prefill_tps", None, 14500.0, n_ticks=5)
        m_max, m_ticks = _qm_axis_scale(
            quants, order, d_all, "c1_mtp_rec_tps", "c1_mtp_greedy_tps",
            275.0, n_ticks=6)
        c8_max, c8_ticks = _qm_axis_scale(
            quants, order, d_all, "c8_settled_tps", "c8_peak_1s_tps",
            720.0, n_ticks=4)
        c16_max, c16_ticks = _qm_axis_scale(
            quants, order, d_all, "c16_settled_tps", "c16_peak_1s_tps",
            1080.0, n_ticks=6)

        _qm_draw_panel(
            svg, t, (lx0, ty0, lx1, ty1),
            "Pure cold prefill (c=1, --no-prompt-cache)",
            "median tok/s",
            order, quants, d_all,
            "cold_prefill_tps", None, p_max, p_ticks,
            label_fn=pair_lbl, compact=True,
        )
        _qm_draw_panel(
            svg, t, (rx0, ty0, rx1, ty1),
            "Single-stream c=1 decode (native MTP)",
            "rec (bar) and greedy (diamond)",
            order, quants, d_all,
            "c1_mtp_rec_tps", "c1_mtp_greedy_tps", m_max, m_ticks,
            label_fn=pair_lbl, compact=True,
        )
        _qm_draw_panel(
            svg, t, (lx0, by0, lx1, by1),
            "Pure consecutive c=8 decode",
            "settled (bar) and 1.0s peak (diamond)",
            order, quants, d_all,
            "c8_settled_tps", "c8_peak_1s_tps", c8_max, c8_ticks,
            label_fn=pair_lbl, compact=True,
        )
        _qm_draw_panel(
            svg, t, (rx0, by0, rx1, by1),
            "Pure consecutive c=%d decode" % decode_batch,
            "settled (bar) and 1.0s peak (diamond)",
            order, quants, d_all,
            "c16_settled_tps", "c16_peak_1s_tps", c16_max, c16_ticks,
            ref_x=1000.0, label_fn=pair_lbl, compact=True,
        )

        foot = (
            "Source: docs/benchmarks.json (%s). c=1 rec uses temp 0.6, top_p "
            "0.95, top_k 20 (n=10). c=8 and c=%d use pure overlap windows "
            "with zero prefill or drain tail." % (args.section, decode_batch)
        )
        svg.text(pad_x, h - 14.0, foot, 11.0, t["muted"])

    out = args.out
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out, "w") as f:
        f.write(svg.render())
    print("wrote %s" % out)


def chart_mode_matrix(args):
    """2x2 single-model mode comparison (cold prefill, c=1 decode with opt-in
    speculative lift, batched plain, and batched speculative) from
    docs/benchmarks.json."""
    data = load_json(args.inputs[0])
    sec = need(data, args.section, args.inputs[0])
    panels = need(sec, "panels", args.section)
    builds = sec.get("builds", {})
    meth = sec.get("methodology", {})
    hw = sec.get("hardware", "")
    model = sec.get("model", args.section)
    quant = sec.get("quant", "")
    rounds = meth.get("rounds", 2)

    t = THEMES[args.theme]
    w = args.width if args.width > 0 else 1360
    h = args.height if args.height > 0 else 890
    svg = Svg(w, h, t)
    pad_x = 34.0

    bparts = []
    if builds.get("gmlx"):
        gstr = "gmlx %s" % builds["gmlx"]
        base_b = builds.get("gmlx_c1_and_plain_batch")
        if base_b and base_b != builds["gmlx"]:
            suffix = base_b.split("+", 1)[-1] if "+" in base_b else base_b
            gstr += " (+%s)" % suffix
        bparts.append(gstr)
    if builds.get("mlx-kquant"):
        bparts.append("mlx-kquant %s" % builds["mlx-kquant"])
    bstr = " / ".join(bparts)
    head_meta = ", ".join(p for p in (hw, bstr, "%d mirrored rounds" % rounds)
                          if p)
    default_title = ("%s (%s)" % (model, quant)) if quant else model
    default_sub = "%s. Context depths: 1k, 64k and 128k." % head_meta
    title = args.title if args.title is not None else default_title
    subtitle = args.subtitle if args.subtitle is not None else default_sub

    svg.text(pad_x, 42.0, title, 21.0, t["ink"], weight="700")
    svg.text(pad_x, 64.0, subtitle, 12.8, t["ink2"])

    # Legend strip
    ly = 90.0
    lx = pad_x
    for idx, (dlbl, txt) in enumerate((("1k", "1k depth"),
                                       ("64k", "64k depth"),
                                       ("128k", "128k depth"))):
        svg.rect(lx, ly - 9.5, 13.0, 11.0, _qm_depth_color(t, dlbl, idx),
                 rx=2.5)
        svg.text(lx + 18.0, ly, txt, 12.2, t["ink2"])
        lx += 18.0 + est_w(txt, 12.2) + 20.0
    svg.rect(lx, ly - 9.0, 20.0, 10.0, t["ink2"], rx=2.0, opacity=0.75)
    settled_lbl = "rec (c=1) / settled (batch)"
    svg.text(lx + 26.0, ly, settled_lbl, 12.2, t["ink2"])
    lx += 26.0 + est_w(settled_lbl, 12.2) + 20.0
    svg.rect(lx, ly - 9.0, 18.0, 10.0, t["ink2"], rx=2.0, opacity=0.25)
    draw_marker(svg, lx + 18.0, ly - 4.0, 4.2, "diamond", t["ink2"],
                t["surface"], sw=1.4)
    peak_lbl = "greedy (c=1) / 1.0s peak (batch)"
    svg.text(lx + 28.0, ly, peak_lbl, 12.2, t["ink2"])

    gap_x = 34.0
    gap_y = 26.0
    col_w = (w - 2 * pad_x - gap_x) * 0.5
    row_h = (h - 114.0 - 34.0 - gap_y) * 0.5
    lx0, lx1 = pad_x, pad_x + col_w
    rx0, rx1 = lx1 + gap_x, w - pad_x
    ty0, ty1 = 112.0, 112.0 + row_h
    by0, by1 = ty1 + gap_y, ty1 + gap_y + row_h
    d_all = ("1k", "64k", "128k")
    lpad = 142.0
    rpad = 116.0

    def _load_panel(key, default_title, default_sub):
        pobj = need(panels, key, args.section)
        porder = need(pobj, "order", key)
        pseries = need(pobj, "series", key)
        if not porder:
            die("empty 'order' list in %s.%s" % (args.section, key))
        for sname in porder:
            need(pseries, sname, "%s.%s.series" % (args.section, key))
        return (
            pobj.get("title", default_title),
            pobj.get("subnote", default_sub),
            porder,
            pseries,
        )

    # Panel 1: Cold prefill (1 decimal place matches benchmarks.json directly)
    cp_title, cp_sub, cp_order, cp_series = _load_panel(
        "cold_prefill",
        "Pure cold prefill (c=1, --no-prompt-cache)",
        "median tok/s (opt-in +% vs default)",
    )

    def cp_lbl(sname, _d, row, val, _pk):
        base = "{:,.1f}".format(float(val))
        lift = row.get("lift_vs_default_pct")
        if cp_series[sname].get("opt_in") and lift is not None:
            return ("%s (%+.0f%%)" % (base, float(lift)), t["ink"], "600")
        return (base, t["ink2"], None)

    cp_max, cp_ticks = _qm_axis_scale(
        cp_series, cp_order, d_all, "cold_prefill_tps", None, 5000.0,
        n_ticks=6)
    _qm_draw_panel(
        svg, t, (lx0, ty0, lx1, ty1),
        cp_title, cp_sub, cp_order, cp_series, d_all,
        "cold_prefill_tps", None, cp_max, cp_ticks,
        label_fn=cp_lbl, compact=True, lpad=lpad, rpad=rpad,
    )

    # Panel 2: Single-stream c=1 decode
    c1_title, c1_sub, c1_order, c1_series = _load_panel(
        "c1_decode",
        "Single-stream c=1 decode",
        "rec (bar), greedy (diamond), opt-in +% vs default",
    )

    def c1_lbl(sname, _d, row, val, pk):
        lift = row.get("lift_vs_default_pct")
        is_opt = bool(c1_series[sname].get("opt_in") and lift is not None)
        if pk is not None:
            if is_opt:
                return ("%.1f (%.1f, %+.0f%%)" % (val, pk, float(lift)),
                        t["ink"], "600")
            return ("%.1f (%.1f)" % (val, pk), t["ink2"], None)
        if is_opt:
            return ("%.1f (%+.0f%%)" % (val, float(lift)), t["ink"], "600")
        return ("%.1f" % val, t["ink2"], None)

    c1_max, c1_ticks = _qm_axis_scale(
        c1_series, c1_order, d_all, "c1_rec_tps", "c1_greedy_tps", 120.0,
        n_ticks=6)
    _qm_draw_panel(
        svg, t, (rx0, ty0, rx1, ty1),
        c1_title, c1_sub, c1_order, c1_series, d_all,
        "c1_rec_tps", "c1_greedy_tps", c1_max, c1_ticks,
        label_fn=c1_lbl, compact=True, lpad=lpad, rpad=rpad,
    )

    # Panel 3: Batched plain decode
    bp_title, bp_sub, bp_order, bp_series = _load_panel(
        "batch_plain",
        "Batched plain decode",
        "settled (bar) and 1.0s peak (diamond)",
    )

    def dec1_lbl(_s, _d, _r, val, pk):
        if pk is not None:
            return ("%.1f (%.1f)" % (val, pk), t["ink2"], None)
        return ("%.1f" % val, t["ink2"], None)

    bp_max, bp_ticks = _qm_axis_scale(
        bp_series, bp_order, d_all, "settled_tps", "peak_1s_tps", 250.0,
        n_ticks=6)
    _qm_draw_panel(
        svg, t, (lx0, by0, lx1, by1),
        bp_title, bp_sub, bp_order, bp_series, d_all,
        "settled_tps", "peak_1s_tps", bp_max, bp_ticks,
        label_fn=dec1_lbl, compact=True, lpad=lpad, rpad=rpad,
    )

    # Panel 4: Batched speculative decode
    bd_title, bd_sub, bd_order, bd_series = _load_panel(
        "batch_dspark",
        "Batched speculative decode",
        "settled (bar) and 1.0s peak (diamond)",
    )

    bd_max, bd_ticks = _qm_axis_scale(
        bd_series, bd_order, d_all, "settled_tps", "peak_1s_tps", 150.0,
        n_ticks=4)
    _qm_draw_panel(
        svg, t, (rx0, by0, rx1, by1),
        bd_title, bd_sub, bd_order, bd_series, d_all,
        "settled_tps", "peak_1s_tps", bd_max, bd_ticks,
        label_fn=dec1_lbl, compact=True, lpad=lpad, rpad=rpad,
    )

    srec = meth.get("sampling_rec", {})
    samp_parts = []
    if srec.get("temperature") is not None:
        samp_parts.append("temp %s" % srec["temperature"])
    if srec.get("top_p") is not None:
        samp_parts.append("top_p %s" % srec["top_p"])
    samp_str = (", ".join(samp_parts) if samp_parts else "recommended sampling")
    foot = (
        "Source: docs/benchmarks.json (%s). c=1 rec and batched decode use "
        "%s. Opt-in rows are off by default. Batch panels use pure overlap "
        "windows." % (args.section, samp_str)
    )
    svg.text(pad_x, h - 14.0, foot, 11.0, t["muted"])

    out = args.out
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out, "w") as f:
        f.write(svg.render())
    print("wrote %s" % out)


# ---------------------------------------------------------------- cli

def lbl_pair(s):
    if "=" not in s:
        raise argparse.ArgumentTypeError("expected old=new")
    return tuple(s.split("=", 1))


def add_common(p):
    p.add_argument("inputs", nargs="+", help="serve-bench JSON file(s)")
    p.add_argument("--out", required=True, help="output .svg path")
    p.add_argument("--title", help="chart title (default: per-chart)")
    p.add_argument("--subtitle", help="subtitle line")
    p.add_argument("--width", type=int, default=1200, help="px (default 1200)")
    p.add_argument("--height", type=int, default=675, help="px (default 675)")
    p.add_argument("--font-size", type=float, default=15.0,
                   help="base px (default 15)")
    p.add_argument("--legend-scale", type=float, default=1.35,
                   help="legend font x base (default 1.35)")
    p.add_argument("--theme", choices=("light", "dark"), default="light",
                   help="default light")
    p.add_argument("--palette", help="series colors, comma hex list")
    p.add_argument("--include", action="append", default=[],
                   help="keep series containing substring (repeatable)")
    p.add_argument("--exclude", action="append", default=[],
                   help="drop series containing substring (repeatable)")
    p.add_argument("--label", dest="labels", action="append", default=[],
                   type=lbl_pair, metavar="OLD=NEW",
                   help="rename substring in labels (repeatable)")
    p.add_argument("--drop-depth", type=int, action="append", default=[],
                   metavar="D", help="exclude serve cells at depth D (repeatable)")
    p.add_argument("--legend", choices=("top", "bottom", "right", "none"),
                   default="top", help="default top")
    p.add_argument("--concurrency", type=int, default=1,
                   help="serve-bench c filter (default 1)")


def main():
    ap = argparse.ArgumentParser(
        prog="plot-bench.py",
        description="Render serve-bench SVG charts (stdlib only, no deps).",
        epilog="The x axis is log-scaled KV depth, so depth-0 cells cannot be "
               "placed on it -- pass --drop-depth 0 (serve-bench's SVG hook "
               "does).")
    sub = ap.add_subparsers(dest="chart", required=True)

    p = sub.add_parser("panels",
                       help="per-model: prefill panel over decode panel, "
                            "shared log-x (engine=color, arm=style)")
    add_common(p)
    p.add_argument("--arm-label", dest="arm_labels", action="append",
                   default=[], type=lbl_pair, metavar="RUNTIME:ARM=TEXT",
                   help="legend text for one arm, e.g. "
                        "'gmlx:mtp@7=gmlx DFlash 2 drafter' (repeatable)")
    p.add_argument("--model", help="model name filter (required when the "
                                   "JSON holds several models)")
    p.set_defaults(fn=chart_panels)

    p = sub.add_parser("fleet-ratio",
                       help="hero: gmlx/reference speedup vs depth, prefill+"
                            "decode panels, one direct-labeled line per model")
    add_common(p)
    p.add_argument("--vs", default="llama",
                   help="reference runtime in the denominator (default llama)")
    p.set_defaults(fn=chart_fleet_ratio)

    p = sub.add_parser("mtp-lift",
                       help="speculative(MTP)/baseline decode lift vs depth, "
                            "one line per MTP model")
    add_common(p)
    p.add_argument("--with-ref", action="store_true",
                   help="also plot llama.cpp own mtp/base lift (dashed)")
    p.set_defaults(fn=chart_mtp_lift)

    p = sub.add_parser("batch-scaling",
                       help="aggregate decode (c x per-stream median) vs "
                            "concurrency, one line per depth; --ref overlays "
                            "a second run dashed")
    add_common(p)
    p.add_argument("--arm", default="baseline", help="default baseline")
    p.add_argument("--runtime", default="gmlx", help="default gmlx")
    p.add_argument("--model", help="substring filter when inputs carry several")
    p.add_argument("--ref", help="serve-bench JSON overlaid dashed")
    p.add_argument("--ref-label", default="strict alternation",
                   help="legend suffix for --ref series")
    p.set_defaults(fn=chart_batch_scaling)

    p = sub.add_parser("quant-matrix",
                       help="multi-quant comparison (cold prefill, c=1 MTP, "
                            "pure consecutive c=8/c=16) from benchmarks.json")
    p.add_argument("inputs", nargs=1, help="docs/benchmarks.json path")
    p.add_argument("--section", default="qwen4_35b_a3b_m5_ultra",
                   help="top-level section key (default qwen4_35b_a3b_m5_ultra)")
    p.add_argument("--view", choices=("consecutive", "overview"),
                   default="consecutive", help="chart layout (default consecutive)")
    p.add_argument("--out", required=True, help="output .svg path")
    p.add_argument("--title", help="chart title override")
    p.add_argument("--subtitle", help="subtitle override")
    p.add_argument("--width", type=int, default=0, help="px (0 = view default)")
    p.add_argument("--height", type=int, default=0, help="px (0 = view default)")
    p.add_argument("--theme", choices=("light", "dark"), default="light",
                   help="default light")
    p.set_defaults(fn=chart_quant_matrix)

    p = sub.add_parser("mode-matrix",
                       help="2x2 single-model comparison (cold prefill, c=1 "
                            "decode with opt-in lift, batched plain/spec) "
                            "from benchmarks.json")
    p.add_argument("inputs", nargs=1, help="docs/benchmarks.json path")
    p.add_argument("--section", default="deepseek_v41_flash_1214_m5_ultra",
                   help="top-level section key in benchmarks.json "
                        "(default deepseek_v41_flash_1214_m5_ultra)")
    p.add_argument("--out", required=True, help="output .svg path")
    p.add_argument("--title",
                   help="chart title override (default: model and quant)")
    p.add_argument("--subtitle",
                   help="chart subtitle override (default: hardware and builds)")
    p.add_argument("--width", type=int, default=0,
                   help="canvas width in px (0 uses default 1360)")
    p.add_argument("--height", type=int, default=0,
                   help="canvas height in px (0 uses default 890)")
    p.add_argument("--theme", choices=("light", "dark"), default="light",
                   help="color theme: light or dark (default light)")
    p.set_defaults(fn=chart_mode_matrix)

    args = ap.parse_args()
    _DROP_DEPTHS.update(getattr(args, "drop_depth", []) or [])
    palette = getattr(args, "palette", None)
    if palette:
        for c in palette.split(","):
            cc = c.lstrip("#")
            if len(cc) not in (3, 6) or any(x not in "0123456789abcdefABCDEF"
                                            for x in cc):
                die("bad --palette color: %s" % c)
    args.fn(args)


if __name__ == "__main__":
    main()
