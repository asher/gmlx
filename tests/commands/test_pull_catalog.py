"""The pull catalog: its rules on fixture entries shaped like the real
ones, and the integrity of the seeded entries themselves."""

from __future__ import annotations

import dataclasses
import os
import re
import shlex

import pytest

from gmlx.load import arch_table, catalog
from gmlx.load import remote
from gmlx.load.discovery import quant_tag
from gmlx.load.preflight import strip_shard_suffix
from helpers import banned_words

GiB = 1 << 30
K = 1024
BANNED = ("kv", "drafter", "mtp", "moe", "experts", "mmproj")


def G(x: float) -> int:
    return int(x * GiB)


@pytest.fixture(autouse=True)
def _plain_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith(("GMLX_", "KV_")) or k in ("MAX_KV_SIZE", "MLX_VLM_GGUF_SPECULATIVE"):
            monkeypatch.delenv(k, raising=False)


def _r(quant, gb, tier="", *, text=None, table=0.0, sf=None, head=False):
    return catalog.Rung(quant=quant, bytes=G(gb), path=f"Model-{quant}.gguf", tier=tier,
                        text_bytes=G(text) if text is not None else 0,
                        table_bytes=G(table), streams_from_gib=sf, head=head)


def _m(name, rungs, preferred, *, mmproj=0.0, drafter=0.0, kind="dflash2", moe=False,
       native=False, cost=(("full", 0, 4096.0, 48),), heads=32, ctx=262144,
       cross_base=False, blurb="Good at long documents and code.", speed="Quick."):
    return catalog.Model(
        name=name, title=name.replace("-", " ").title(), repo=f"org/{name}",
        rungs=tuple(sorted(rungs, key=lambda r: r.bytes)), preferred=preferred, params="27B",
        blurb=blurb, speed=speed, license="apache-2.0", moe=moe, native_mtp=native,
        mmproj="mmproj-F16.gguf" if mmproj else None, mmproj_bytes=G(mmproj),
        drafter=(catalog.Drafter(kind, "org/drafter", "drafter-Q8_0.gguf",
                                 G(drafter), cross_base) if drafter else None),
        kv_cost=catalog.KvCost(tuple(cost)) if cost else None, heads=heads, trained_ctx=ctx)


# A 27B-shaped dense entry with a native head (the head block is 1 GiB).
DENSE = _m("dense", [
    _r("UD-IQ3_XXS", 10.18, text=9.18, head=True), _r("UD-IQ3_S", 11.21, text=10.21, head=True),
    _r("UD-Q3_K_XL", 12.24, text=11.24, head=True),
    _r("Q4_0", 14.95, "fastest", text=13.95, head=True),
    _r("UD-Q4_K_M", 15.33, "balanced", text=14.33, head=True),
    _r("UD-Q6_K", 20.47, "high", text=19.47, head=True),
    _r("Q8_0", 27.05, "xhigh", text=26.05, head=True)],
    "high", mmproj=0.86, drafter=1.92, native=True)
# A 12B-shaped dense entry with a companion drafter and no head.
MID = _m("mid", [_r("Q4_K_M", 6.63, "balanced"), _r("Q6_K", 9.11, "high"),
                 _r("Q8_0", 12.5, "xhigh")],
         "high", mmproj=0.16, drafter=0.43, kind="gemma4-assistant", heads=16, ctx=131072)
# An E4B-shaped dense entry: only _XL files, so no fastest tier.
SMALL = _m("small", [
    _r("UD-IQ2_M", 3.29), _r("UD-IQ3_XXS", 3.45), _r("UD-Q3_K_XL", 3.93),
    _r("UD-Q4_K_XL", 4.43, "balanced"), _r("UD-Q6_K_XL", 6.76, "high"),
    _r("UD-Q8_K_XL", 7.63, "xhigh")],
    "high", mmproj=0.52, drafter=0.37, kind="dflash", cost=(("full", 0, 2048.0, 40),),
    heads=16, ctx=131072)
# A Flash-Next-shaped MoE: every file carries a 26.82 GiB table.
MOE = _m("flashy", [
    _r("UD-IQ3_XXS", 76.33, text=76.32, table=26.82, sf=32),
    _r("UD-Q3_K_XL", 83.81, text=83.80, table=26.82, sf=32),
    _r("UD-IQ4_XS", 87.25, "fastest", text=87.24, table=26.82, sf=32),
    _r("UD-Q4_K_XL", 103.69, "balanced", text=103.68, table=26.82, sf=32),
    _r("UD-Q6_K_XL", 157.55, "high", text=157.54, table=26.82, sf=48),
    _r("Q8_0", 175.30, "xhigh", text=175.29, table=26.82, sf=64)],
    "balanced", mmproj=0.84, drafter=2.6, kind="qwen4exp", moe=True,
    cost=(("full", 0, 8192.0, 12), ("rows", 1, 2000000.0, 36)), ctx=262144)
# A V4.1-shaped MoE whose tiers stream only from 96 GiB and whose compact
# quants stream from 48.
BIG = _m("big", [
    _r("UD-IQ2_XXS", 279.84, text=279.83, table=125.89, sf=48),
    _r("UD-IQ3_XXS", 367.63, text=367.62, table=150.21, sf=48),
    _r("UD-Q4_K_XL", 466.32, "balanced", text=466.31, table=188.83, sf=96),
    _r("UD-Q8_K_XL", 473.46, "xhigh", text=473.45, table=188.83, sf=96)],
    "balanced", mmproj=0.9, moe=True, ctx=1048576)
# A Bonsai-9B-shaped entry: every file under 4 bits, one with a head.
NOTIER = _m("notier", [
    _r("PTQ1_0", 1.86), _r("PQ2_0", 2.25), _r("Q2_0", 2.38),
    _r("PQ2_0-MTP-Q8_0", 2.49, text=2.24, head=True)],
    "PQ2_0-MTP-Q8_0", mmproj=0.58, drafter=1.47, cost=(("full", 0, 2048.0, 32),),
    heads=16, ctx=262144)
# A 7B-shaped dense entry with no add-ons.
PLAIN = _m("plain", [_r("Q4_K_M", 5.21, "balanced"), _r("Q6_K", 6.89, "high"),
                     _r("Q8_0", 8.92, "xhigh")], "high", ctx=524288)
# One tier that fits only without its drafter on a 6.8 GiB budget.
TIGHT = _m("tight", [_r("Q4_K_M", 6.0, "balanced")], "balanced", mmproj=0.5, drafter=1.0)

ALL = (DENSE, MID, SMALL, MOE, BIG, NOTIER, PLAIN, TIGHT)


def box(cls: int, budget_gib: float | None = None) -> catalog.Box:
    b = catalog.box_for_class(cls)
    if budget_gib is None:
        return b
    return catalog.Box(b.ram, b.ws, G(budget_gib), b.ceiling, b.cap)


def _fits(m, r, b, addon, speculative, t):
    from gmlx.serve.mem_preflight import prompt_kv_bytes
    s = min(2048, t)
    return (catalog.resident_bytes(m, r, speculative) + addon
            + prompt_kv_bytes(catalog.kv_costs(m.kv_cost), t)
            + min(b.cap, m.heads * s * (t + s) * 2) <= b.ceiling)


def _banned(text: str, *, skip_commands: bool = True) -> list:
    return banned_words(text, skip_commands=skip_commands)


# -- state, bytes, fit ------------------------------------------------------

def test_rung_state_is_the_file_alone_through_weight_verdict():
    from gmlx.stream import plan as sp
    r = catalog.find_rung(MOE, "balanced")
    b128 = box(128)
    assert sp.weight_verdict(r.text_bytes, r.table_bytes, b128.budget, b128.ram) == sp.VERDICT_TABLES
    assert catalog.rung_state(MOE, r, b128) == catalog.RESIDENT
    assert catalog.rung_state(MOE, r, box(64)) == catalog.STREAMS       # 32 <= 64, over the bar
    assert catalog.rung_state(MOE, r, box(24)) == catalog.OVER          # 32 > 24
    assert catalog.needs_class(MOE, r) == 32
    # A dense file over the bar never streams, whatever its share of RAM.
    q8 = catalog.find_rung(DENSE, "xhigh")
    assert catalog.rung_state(DENSE, q8, box(32)) == catalog.OVER
    assert catalog.needs_class(DENSE, q8) == 48
    assert catalog.rung_label(DENSE, q8, box(32), 0, True) == ("needs a 48 GB Mac", "")
    assert catalog.needs_class_model(BIG) == 48
    # Add-ons never change the state: a tier that fits alone is resident.
    high = catalog.find_rung(MID, "high")
    b16 = box(16)
    assert catalog.rung_state(MID, high, b16) == catalog.RESIDENT
    assert not catalog.fits_with(MID, high, b16, catalog.addon_bytes(MID, True, True), True)


def test_resident_bytes_counts_the_head_block_only_when_speculating():
    for r in DENSE.rungs:
        off, on = catalog.resident_bytes(DENSE, r, False), catalog.resident_bytes(DENSE, r, True)
        assert on - off == r.bytes - r.text_bytes == G(1.0)
    for r in PLAIN.rungs:
        assert catalog.resident_bytes(PLAIN, r, False) == catalog.resident_bytes(PLAIN, r, True)
    zero = catalog.Rung("Q4_0", G(10), "m.gguf", "fastest", head=True)
    assert catalog.resident_bytes(DENSE, zero, True) == catalog.resident_bytes(DENSE, zero, False) == G(10)
    table = catalog.find_rung(MOE, "balanced")
    assert catalog.resident_bytes(MOE, table, False) == table.text_bytes - table.table_bytes
    head = catalog.find_rung(NOTIER, "PQ2_0-MTP-Q8_0")
    assert catalog.has_head(NOTIER, head) and not catalog.has_head(NOTIER, NOTIER.rungs[0])
    assert catalog.speculates(NOTIER, NOTIER.rungs[0], False) is False
    assert catalog.speculates(NOTIER, NOTIER.rungs[0], True) is True
    assert catalog.speculates(DENSE, DENSE.rungs[0], False) is True
    assert catalog.speculates(DENSE, DENSE.rungs[0], True, streaming=True) is False


# -- the default plan ---------------------------------------------------------

def _walk(m, b):
    """The plan the rules describe, written out: the first (set, rung)
    that is resident and fits, else the lowest streaming tier, else the
    largest streaming compact."""
    compacts = sorted(catalog.compact_candidates(m), key=lambda r: r.bytes, reverse=True)
    for mm, dr in catalog._addon_sets(m):
        addon = catalog.addon_bytes(m, mm, dr)
        for r in catalog._ladder(m, b) + compacts:
            if (catalog.rung_state(m, r, b) == catalog.RESIDENT
                    and catalog.fits_with(m, r, b, addon, catalog.speculates(m, r, dr))):
                return (r.quant, mm, dr, False)
    pool = catalog.tiers(m) if catalog.has_tiers(m) else list(m.rungs)
    for r in sorted(pool, key=lambda r: r.bytes) + compacts:
        if catalog.rung_state(m, r, b) == catalog.STREAMS:
            return (r.quant, False, False, True)
    return None


@pytest.mark.parametrize("cls", [8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512])
@pytest.mark.parametrize("m", ALL, ids=lambda m: m.name)
def test_default_plan_is_the_walk(m, cls):
    b = box(cls)
    dp = catalog.default_plan(m, b)
    want = _walk(m, b)
    got = None if dp is None else (dp.rung.quant, dp.mmproj, dp.drafter, dp.streaming)
    assert got == want
    if dp is not None and not dp.streaming:
        assert catalog.fits_with(m, dp.rung, b, catalog.plan_addon_bytes(dp), catalog.plan_speculates(dp))


def _shape(dp):
    return None if dp is None else (dp.rung.quant, dp.mmproj, dp.drafter, dp.streaming)


def test_preferred_at_starts_the_walk_at_that_class_only():
    m = dataclasses.replace(MOE, preferred_at=((128, "fastest"),))
    at128 = catalog.default_plan(m, box(128))
    assert at128.rung.tier == "fastest" and at128.mmproj and at128.drafter and not at128.streaming
    assert catalog.default_plan(MOE, box(128)).rung.tier == "balanced"
    for cls in (64, 96, 192, 256):
        assert _shape(catalog.default_plan(m, box(cls))) == _shape(catalog.default_plan(MOE, box(cls)))
    # Without a box the seed's word stands; the command compares against
    # the box's own default.
    assert catalog.preferred_rung(m).tier == "balanced"
    assert catalog.preferred_rung(m, box(128)).tier == "fastest"
    assert catalog.plan_command(at128, box(128)) == f"gmlx pull {m.name}"
    bal = catalog.plan_for(m, box(128), quant="balanced")
    assert catalog.plan_command(bal, box(128)) == f"gmlx pull {m.name} --quant balanced"
    assert catalog.plan_command(catalog.plan_for(m, box(192)), box(192)) == f"gmlx pull {m.name}"


def test_default_plan_drops_quality_before_speed_before_images():
    # 27B on 32 GiB: the preferred tier is over; balanced fits with both.
    dp = catalog.default_plan(DENSE, box(32))
    assert (dp.rung.tier, dp.mmproj, dp.drafter, dp.streaming) == ("balanced", True, True, False)
    # 27B on 24 GiB: no tier fits with both; the largest compact that does.
    dp = catalog.default_plan(DENSE, box(24))
    assert (dp.rung.quant, dp.mmproj, dp.drafter) == ("UD-IQ3_S", True, True)
    # 12B on 16 GiB: high fits with the tower but not the drafter; balanced
    # with both comes first.
    dp = catalog.default_plan(MID, box(16))
    assert (dp.rung.tier, dp.mmproj, dp.drafter) == ("balanced", True, True)
    # E4B on 8 GiB: every tier is resident by file alone, none fits a set;
    # the compact rung with both.
    b8 = box(8)
    assert catalog.rung_state(SMALL, catalog.find_rung(SMALL, "balanced"), b8) == catalog.RESIDENT
    dp = catalog.default_plan(SMALL, b8)
    assert (dp.rung.quant, dp.mmproj, dp.drafter) == ("UD-IQ3_XXS", True, True)
    # The tight entry: its one tier fits only without the drafter.
    dp = catalog.default_plan(TIGHT, box(16, budget_gib=6.8))
    assert (dp.rung.tier, dp.mmproj, dp.drafter) == ("balanced", True, False)
    # Nothing fits on 64 GiB for the MoE: the lowest streaming tier, both off.
    dp = catalog.default_plan(MOE, box(64))
    assert (dp.rung.tier, dp.mmproj, dp.drafter, dp.streaming) == ("fastest", False, False, True)
    # Only compact quants stream on 64 GiB for the big MoE.
    dp = catalog.default_plan(BIG, box(64))
    assert (dp.rung.quant, dp.streaming) == ("UD-IQ3_XXS", True)
    # Nothing at all on 16 GiB.
    assert catalog.default_plan(MOE, box(16)) is None
    # A native head is never an add-on: the 27B speculates with the drafter off.
    dp = catalog.default_plan(DENSE, box(128))
    assert dp.rung.tier == "high"
    assert catalog.speculates(DENSE, dp.rung, False) is True
    # A no-tier entry walks its quants from the preferred one down.
    dp = catalog.default_plan(NOTIER, box(8))
    assert (dp.rung.quant, dp.mmproj, dp.drafter) == ("PQ2_0-MTP-Q8_0", True, True)


def test_compact_rung_rules_and_shown_rungs():
    # The default plan's rung when that is a compact quant.
    assert catalog.compact_rung(DENSE, box(24)).quant == "UD-IQ3_S"
    # None while a tier is resident and the default is a tier.
    assert catalog.compact_rung(DENSE, box(32)) is None
    # No tier resident, a compact resident by file alone but not with its
    # head block under any set: the largest resident compact shows.
    b = box(24, budget_gib=10.0)
    assert catalog.default_plan(DENSE, b) is None
    assert catalog.compact_rung(DENSE, b).quant == "UD-IQ3_XXS"
    # No tier usable: the largest compact that streams shows and is the default.
    b64 = box(64)
    assert catalog.compact_rung(BIG, b64).quant == "UD-IQ3_XXS"
    assert catalog.default_plan(BIG, b64).rung.quant == "UD-IQ3_XXS"
    # A tier streams: no compact shows.
    assert catalog.compact_rung(MOE, b64) is None
    # No-tier entries show no compact; their quants show as they are.
    assert catalog.compact_rung(NOTIER, box(8)) is None
    assert [r.quant for r in catalog.shown_rungs(NOTIER, box(8))] == [
        r.quant for r in NOTIER.rungs]
    # shown_rungs: the usable tiers plus the compact, ascending, never an over tier.
    for m in ALL:
        for cls in (8, 24, 32, 64, 128):
            bb = box(cls)
            shown = catalog.shown_rungs(m, bb)
            assert list(shown) == sorted(shown, key=lambda r: r.bytes)
            for r in shown:
                assert catalog.usable(catalog.rung_state(m, r, bb))
            if catalog.has_tiers(m):
                tiers_ = [r for r in catalog.tiers(m) if catalog.usable(catalog.rung_state(m, r, bb))]
                c = catalog.compact_rung(m, bb)
                assert set(shown) == set(tiers_) | ({c} if c else set())
    b24 = box(24)
    assert [r.quant for r in catalog.shown_rungs(DENSE, b24)] == ["UD-IQ3_S", "Q4_0", "UD-Q4_K_M"]


# -- the context figure ---------------------------------------------------------

@pytest.mark.parametrize("cls", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("m", [DENSE, MID, SMALL, MOE, NOTIER, PLAIN], ids=lambda m: m.name)
def test_context_estimate_is_the_largest_fitting_multiple_of_1k(m, cls):
    b = box(cls)
    for r in m.rungs:
        for mm, dr in catalog._addon_sets(m):
            addon = catalog.addon_bytes(m, mm, dr)
            spec = catalog.speculates(m, r, dr)
            est = catalog.context_estimate(m, r, b, addon, spec)
            assert est is not None and est % K == 0 and est <= m.trained_ctx
            if est == 0:
                assert not _fits(m, r, b, addon, spec, K)
            else:
                assert _fits(m, r, b, addon, spec, est)
                if est < m.trained_ctx:
                    assert not _fits(m, r, b, addon, spec, est + K)


def test_context_estimate_details():
    # No cost: no figure, no text.
    blind = catalog.Model(**{**DENSE.__dict__, "kv_cost": None})
    r = catalog.find_rung(DENSE, "balanced")
    assert catalog.context_estimate(blind, r, box(32), 0, True) is None
    assert catalog.context_text(blind, r, box(32), 0, True) == ""
    # The estimate never gates: states, default and groups match the blind twin.
    for cls in (8, 24, 32, 128):
        b = box(cls)
        assert [catalog.rung_state(DENSE, x, b) for x in DENSE.rungs] == [
            catalog.rung_state(blind, x, b) for x in blind.rungs]
        a, c = catalog.default_plan(DENSE, b), catalog.default_plan(blind, b)
        assert (a and a.rung.quant) == (c and c.rung.quant)
    # Qwen3.5-4B-shaped on 8 GiB: positive where a flat cap would give 0.
    four = _m("four", [_r("Q4_K_M", 2.75, "balanced")], "balanced", mmproj=0.63,
              cost=(("full", 0, 147456.0, 1),), heads=32, ctx=262144)
    b8 = box(8)
    est = catalog.context_estimate(four, four.rungs[0], b8, G(0.63), False)
    assert est and est > 0
    from gmlx.serve.mem_preflight import prompt_kv_bytes
    flat = G(2.75) + G(0.63) + b8.cap + prompt_kv_bytes(catalog.kv_costs(four.kv_cost), K)
    assert flat > b8.ceiling
    # 12B with both add-ons on 16 GiB has room.
    mid = catalog.default_plan(MID, box(16))
    assert catalog.context_estimate(MID, mid.rung, box(16), catalog.plan_addon_bytes(mid), True) > 0
    # The speculation flag reaches only resident_bytes: a native head counts
    # its block with the drafter toggle on and off alike...
    hi = catalog.find_rung(DENSE, "high")
    b128 = box(128)
    on = catalog.context_estimate(DENSE, hi, b128, G(0.86) + G(1.92), True)
    off = catalog.context_estimate(DENSE, hi, b128, G(0.86) + G(1.92), catalog.speculates(DENSE, hi, False))
    assert on == off
    # ...and an entry with a drafter and no head prices the same add-on
    # bytes the same whatever the toggle.
    q6 = catalog.find_rung(MID, "high")
    assert (catalog.context_estimate(MID, q6, box(32), G(0.59), True)
            == catalog.context_estimate(MID, q6, box(32), G(0.59), False))
    # Capped at the trained context.
    assert catalog.context_estimate(PLAIN, PLAIN.rungs[0], box(512), 0, False) == PLAIN.trained_ctx


def test_context_text_and_rung_label_words():
    b = box(32)
    r = catalog.find_rung(DENSE, "balanced")
    addon = catalog.addon_bytes(DENSE, True, True)
    est = catalog.context_estimate(DENSE, r, b, addon, True)
    assert catalog.context_text(DENSE, r, b, addon, True) == f"Room for about {est // K}K tokens of context."
    assert catalog.rung_label(DENSE, r, b, addon, True) == (f"room for ~{est // K}K", "")
    # Under 1K.
    cramped = catalog.Box(b.ram, b.ws, b.budget, G(15.4), b.cap)
    assert catalog.context_text(DENSE, r, cramped, addon, True) == "Almost no room for context."
    assert catalog.rung_label(DENSE, r, cramped, addon, True) == ("almost no room", "")
    # The compact rung carries its note; a streaming rung its words.
    c = catalog.compact_rung(DENSE, box(24))
    label, note = catalog.rung_label(DENSE, c, box(24), addon, True)
    assert label.startswith("compact, room for ~") and note == "smaller, lower quality"
    s = catalog.find_rung(MOE, "fastest")
    assert catalog.rung_label(MOE, s, box(64), 0, False) == ("from SSD, slow", "")


# -- groups ---------------------------------------------------------------------

@pytest.fixture
def small_catalog(monkeypatch):
    models = {m.name: m for m in ALL}
    monkeypatch.setattr(catalog, "MODELS", models)
    monkeypatch.setattr(catalog, "RECOMMENDED", {
        8: ("notier", "small"), 16: ("mid", "plain"), 32: ("flashy", "dense"),
        64: ("flashy",), 128: ("flashy", "dense")})
    return models


def test_recommended_for_walks_down_the_classes(small_catalog):
    # 32 GiB: the MoE's default streams there, so it is skipped; the 27B leads.
    assert [m.name for m in catalog.recommended_for(box(32))] == ["dense"]
    # 48 GiB falls into the 32 class.
    assert [m.name for m in catalog.recommended_for(box(48))] == ["dense"]
    # 64 GiB: the only name streams, so the class below is used.
    assert [m.name for m in catalog.recommended_for(box(64))] == ["dense"]
    # 128 GiB: both run in memory, in list order.
    assert [m.name for m in catalog.recommended_for(box(128))] == ["flashy", "dense"]
    # 8 GiB keeps its order.
    assert [m.name for m in catalog.recommended_for(box(8))] == ["notier", "small"]
    # A box below every class falls to the first class.
    assert catalog.memory_class(4 * GiB) == 8
    assert catalog.memory_class(36 * GiB) == 32 and catalog.memory_class(128 * GiB) == 128


def test_groups_for_never_repeats_an_entry(small_catalog):
    for cls in (8, 32, 64, 128):
        rec, fits, streams, too_big = catalog.groups_for(box(cls))
        names = [m.name for g in (rec, fits, streams, too_big) for m in g]
        assert sorted(names) == sorted(small_catalog)
        for m in fits:
            assert any(catalog.rung_state(m, r, box(cls)) == catalog.RESIDENT for r in m.rungs)
        for m in streams:
            states = {catalog.rung_state(m, r, box(cls)) for r in m.rungs}
            assert catalog.STREAMS in states and catalog.RESIDENT not in states
        for m in too_big:
            assert all(catalog.rung_state(m, r, box(cls)) == catalog.OVER for r in m.rungs)
    rec, fits, streams, too_big = catalog.groups_for(box(32))
    assert [m.name for m in too_big] == ["big"] and [m.name for m in streams] == ["flashy"]


# -- plans -------------------------------------------------------------------------

def _parse(cmd: str) -> dict:
    words = shlex.split(cmd)
    assert words[:2] == ["gmlx", "pull"]
    kw: dict = {"quant": None, "mmproj": None, "drafter": None}
    it = iter(words[3:])
    for w in it:
        if w == "--quant":
            kw["quant"] = next(it)
        elif w in ("--vision", "--no-vision"):
            kw["mmproj"] = w == "--vision"
        elif w in ("--drafter", "--no-drafter"):
            kw["drafter"] = w == "--drafter"
        else:
            raise AssertionError(w)
    return words[2], kw


def test_plan_for_and_plan_command_round_trip():
    b32, b64, b128 = box(32), box(64), box(128)
    cases = [
        (DENSE, b32, {}), (DENSE, b32, {"quant": "high", "mmproj": False}),
        (DENSE, b32, {"quant": "Q6_K"}), (DENSE, b32, {"quant": "UD-Q6_K"}),
        (DENSE, b32, {"drafter": False}), (DENSE, b32, {"mmproj": False, "drafter": False}),
        (DENSE, b128, {"quant": "xhigh"}), (DENSE, b128, {}),
        (DENSE, b32, {"quant": "UD-IQ3_S"}),
        (MOE, b64, {}), (MOE, b64, {"mmproj": True}), (MOE, b64, {"quant": "balanced"}),
        (MOE, b128, {}), (MOE, b128, {"quant": "fastest", "drafter": False}),
        (NOTIER, box(8), {}), (NOTIER, box(8), {"quant": "PTQ1_0"}),
        (TIGHT, box(16, budget_gib=6.8), {}), (TIGHT, box(16, budget_gib=6.8), {"drafter": True}),
    ]
    for m, b, kw in cases:
        plan = catalog.plan_for(m, b, **kw)
        cmd = catalog.plan_command(plan, b)
        name, parsed = _parse(cmd)
        assert name == m.name
        assert catalog.plan_for(m, b, **parsed) == plan, cmd
    # The words the command carries.
    assert catalog.plan_command(catalog.plan_for(DENSE, b32), b32) == "gmlx pull dense"
    assert catalog.plan_command(catalog.plan_for(DENSE, b32, quant="high", mmproj=False), b32) == (
        "gmlx pull dense --quant high --no-vision")
    assert catalog.plan_for(DENSE, b32, quant="Q6_K") == catalog.plan_for(DENSE, b32, quant="UD-Q6_K")
    assert catalog.plan_command(catalog.plan_for(DENSE, b32, quant="UD-IQ3_S"), b32) == (
        "gmlx pull dense --quant UD-IQ3_S")
    assert catalog.plan_command(catalog.plan_for(DENSE, b128), b128) == "gmlx pull dense"
    assert catalog.plan_command(catalog.plan_for(DENSE, b128, quant="xhigh"), b128) == (
        "gmlx pull dense --quant xhigh")
    # The tight entry's default has the drafter off: --drafter when on, nothing when off.
    tb = box(16, budget_gib=6.8)
    assert catalog.plan_command(catalog.plan_for(TIGHT, tb), tb) == "gmlx pull tight"
    assert catalog.plan_command(catalog.plan_for(TIGHT, tb, drafter=True), tb) == "gmlx pull tight --drafter"
    assert catalog.plan_command(catalog.plan_for(TIGHT, tb, drafter=False), tb) == "gmlx pull tight"
    # A streaming plan: both off by default, --vision alone when images are on.
    plan = catalog.plan_for(MOE, b64)
    assert (plan.streaming, plan.mmproj, plan.drafter) == (True, False, False)
    assert catalog.plan_command(plan, b64) == "gmlx pull flashy"
    plan = catalog.plan_for(MOE, b64, mmproj=True, drafter=True)
    assert (plan.mmproj, plan.drafter) == (True, False)
    assert catalog.plan_command(plan, b64) == "gmlx pull flashy --vision"
    # A MoE tier over the bar named with --quant is a streaming plan; a dense one is not.
    plan = catalog.plan_for(MOE, b64, quant="balanced")
    assert plan.streaming and catalog.rung_state(MOE, plan.rung, b64) == catalog.STREAMS
    plan = catalog.plan_for(DENSE, b32, quant="xhigh")
    assert not plan.streaming and catalog.rung_state(DENSE, plan.rung, b32) == catalog.OVER
    assert plan.mmproj and plan.drafter


def test_plan_for_errors():
    with pytest.raises(catalog.NoResidentRung) as e:
        catalog.plan_for(MOE, box(16))
    assert "--quant UD-IQ3_XXS" in str(e.value) and "flashy" in str(e.value)
    with pytest.raises(ValueError) as e:
        catalog.plan_for(DENSE, box(32), quant="Q5_K_M")
    msg = str(e.value)
    assert "fastest" in msg and "xhigh" in msg and "UD-IQ3_S" in msg
    with pytest.raises(ValueError, match="plain has no vision tower"):
        catalog.plan_for(PLAIN, box(32), mmproj=True)
    with pytest.raises(ValueError, match="comes without faster replies; drop --drafter"):
        catalog.plan_for(PLAIN, box(32), drafter=True)
    with pytest.raises(ValueError, match="comes without faster replies; drop --no-drafter"):
        catalog.plan_for(PLAIN, box(32), drafter=False)
    # A named quant still pulls on a box with no default.
    plan = catalog.plan_for(MOE, box(16), quant="fastest")
    assert plan.rung.tier == "fastest" and plan.streaming and not plan.drafter


def test_plan_refs_pairs_bytes_and_local_state(tmp_path):
    b = box(32)
    plan = catalog.plan_for(DENSE, b)
    refs = catalog.plan_refs(plan)
    assert refs == ["hf:org/dense/Model-UD-Q4_K_M.gguf",
                    "hf:org/dense/mmproj-F16.gguf",
                    "hf:org/drafter/drafter-Q8_0.gguf"]
    for ref in refs:
        parsed = remote.parse_ref(ref)
        assert parsed.kind == "hf" and not parsed.is_dir
    # No revision: every file comes from the head of the repo's main branch.
    assert {remote.parse_ref(r).revision for r in refs} == {"main"}
    assert catalog.plan_bytes(plan) == G(15.33) + G(0.86) + G(1.92)
    pairs = catalog.plan_pairs(plan, str(tmp_path), True)
    model_path = str(tmp_path / "org__dense" / "Model-UD-Q4_K_M.gguf")
    assert pairs == {model_path: {
        "alias": "dense", "mmproj": str(tmp_path / "org__dense" / "mmproj-F16.gguf"),
        "draft_gguf": str(tmp_path / "org__drafter" / "drafter-Q8_0.gguf")}}
    flat = catalog.plan_pairs(catalog.plan_for(DENSE, b, mmproj=False, drafter=False), str(tmp_path), False)
    assert flat == {str(tmp_path / "Model-UD-Q4_K_M.gguf"): {"alias": "dense"}}
    # A file in a folder of its repo keeps that folder, as the download does.
    assert catalog.dest_path("org/repo", "MTP/mtp-Q8_0.gguf", "/lib", True) == \
        "/lib/org__repo/MTP/mtp-Q8_0.gguf"
    assert catalog.dest_path("org/repo", "UD-IQ2_XXS/m-00001-of-00002.gguf", "/lib", False) == \
        "/lib/UD-IQ2_XXS/m-00001-of-00002.gguf"
    # Nothing on disk yet.
    on, remaining, per_ref = catalog.local_state(plan, str(tmp_path), True)
    assert (on, remaining) == (0, catalog.plan_bytes(plan))
    assert all(v == (0, n, False) for v, n in zip(per_ref.values(), (G(15.33), G(0.86), G(1.92))))
    # A tower of another size is another version, so it is not on disk.
    (tmp_path / "org__dense").mkdir()
    tower = tmp_path / "org__dense" / "mmproj-F16.gguf"
    tower.write_bytes(b"x" * 1000)
    assert catalog.local_state(plan, str(tmp_path), True)[2][refs[1]] == (0, G(0.86), False)
    # A full tower (sparse, so the test writes nothing) and a partial model.
    with open(tower, "r+b") as f:
        f.truncate(G(0.86))
    (tmp_path / "org__dense" / "Model-UD-Q4_K_M.gguf.part").write_bytes(b"y" * 500)
    on, remaining, per_ref = catalog.local_state(plan, str(tmp_path), True)
    assert on == G(0.86) + 500 and remaining == catalog.plan_bytes(plan) - on
    assert per_ref[refs[1]] == (G(0.86), G(0.86), True)
    assert per_ref[refs[0]] == (500, G(15.33), False)


def test_a_speech_companion_rides_every_plan(tmp_path):
    asr = catalog.Asr("me/speech-GGUF", "speech.gguf", G(0.88))
    m = dataclasses.replace(MID, asr=asr)
    plan = catalog.plan_for(m, box(16), mmproj=False, drafter=False)
    refs = catalog.plan_refs(plan)
    assert refs[-1] == "hf:me/speech-GGUF/speech.gguf" and len(refs) == 2
    assert catalog.plan_bytes(plan) == plan.rung.bytes + G(0.88)
    assert "audio" in catalog.tags(m)
    assert catalog.extras_text(m).endswith("audio input 0.9 GB")
    pairs = catalog.plan_pairs(plan, str(tmp_path), True)
    assert next(iter(pairs.values()))["asr"] == str(tmp_path / "me__speech-GGUF" / "speech.gguf")
    _on, remaining, per_ref = catalog.local_state(plan, str(tmp_path), True)
    assert per_ref[refs[-1]] == (0, G(0.88), False) and remaining == catalog.plan_bytes(plan)


def test_a_head_off_class_plans_text_and_companions_only(tmp_path):
    """Below ``head_from_class`` the plan keeps the native head off, never
    takes the drafter, prices no head block and registers speculation off."""
    m = dataclasses.replace(DENSE, head_from_class=48)
    small = catalog.default_plan(m, box(32))
    assert small is not None and not small.head and not small.drafter
    assert not catalog.plan_speculates(small)
    assert catalog.resident_bytes(m, small.rung, catalog.plan_speculates(small)) == \
        small.rung.text_bytes
    assert catalog.plan_for(m, box(32), mmproj=False).head is False
    pairs = catalog.plan_pairs(small, str(tmp_path), True)
    assert next(iter(pairs.values()))["speculative"] is False
    big = catalog.default_plan(m, box(64))
    assert big.head and catalog.plan_speculates(big)
    assert "speculative" not in next(iter(catalog.plan_pairs(big, str(tmp_path), True).values()))
    # An entry without the field keeps its head everywhere.
    assert catalog.default_plan(DENSE, box(32)).head


def test_a_speech_encoder_rides_every_plan(tmp_path):
    """An entry whose mmproj is its speech encoder pulls it on every plan,
    streaming too, refuses --no-vision, prints no --vision and words it
    as audio."""
    m = dataclasses.replace(MOE, hears=True)
    for cls in (32, 64, 128, 512):
        p = catalog.default_plan(m, box(cls))
        assert p is not None and p.mmproj, cls
        assert "--vision" not in catalog.plan_command(p, box(cls))
        assert "mmproj" in next(iter(catalog.plan_pairs(p, str(tmp_path), True).values()))
    streams = catalog.default_plan(m, box(32))
    assert streams.streaming and streams.mmproj
    assert not catalog.default_plan(MOE, box(32)).mmproj
    assert catalog.plan_for(m, box(32), quant="xhigh").mmproj
    with pytest.raises(ValueError, match="speech encoder"):
        catalog.plan_for(m, box(128), mmproj=False)
    assert "images" not in catalog.tags(m) and "audio" in catalog.tags(m)
    assert catalog.extras_text(m).startswith("audio input ")
    # Without the flag the vision tower stays an add-on.
    assert "images" in catalog.tags(MOE)


# A projector that is the model's ears and voice as well as its eyes, in
# BF16 with an F16 twin.
VOICE = dataclasses.replace(
    DENSE, name="voice", mmproj="mmproj-Voice-BF16.gguf", mmproj_f16="mmproj-Voice-F16.gguf",
    modalities=("vision", "audio", "speech"), drafter=None)


def test_a_voice_projector_rides_the_default_plan_and_can_be_left_out():
    """A projector with audio input or speech output is in every default
    plan, where a plain vision tower drops when memory is tight. The pull
    still takes --no-vision, and says what goes with the file."""
    plain = _m("snug", [_r("Q4_K_M", 17.5, "balanced")], "balanced", mmproj=3.0)
    voice = dataclasses.replace(plain, modalities=("audio", "speech"))
    tight = next(b for b in (box(32, g / 4) for g in range(60, 120))
                 if (p := catalog.default_plan(plain, b)) is not None and not p.mmproj)
    # No default plan leaves the voice out: the entry does not run here.
    assert catalog.default_plan(voice, tight) is None
    assert catalog.keeps_projector(voice) and not catalog.keeps_projector(plain)
    assert catalog.default_plan(voice, box(64)).mmproj
    # A named quant with no default plan behind it still takes the projector.
    assert catalog.plan_for(voice, tight, quant="balanced").mmproj
    assert not catalog.plan_for(plain, tight, quant="balanced").mmproj
    b = box(64)
    assert catalog.plan_command(catalog.plan_for(VOICE, b), b) == "gmlx pull voice"
    off = catalog.plan_for(VOICE, b, mmproj=False)
    assert not off.mmproj and catalog.plan_command(off, b) == "gmlx pull voice --no-vision"
    assert catalog.projector_dropped_text(VOICE) == (
        "Without its projector, voice has no image input, no audio input "
        "and no speech output.")
    assert catalog.projector_dropped_text(plain) == ""
    assert catalog.projector_dropped_text(dataclasses.replace(MOE, hears=True)) == ""


def test_a_projectors_words_follow_what_it_adds():
    ears = dataclasses.replace(VOICE, modalities=("audio", "speech"))
    assert catalog.tags(VOICE) == ["images", "faster replies", "audio", "speech"]
    assert catalog.tags(ears) == ["faster replies", "audio", "speech"]
    assert catalog.images_cell(VOICE) == "yes" and catalog.images_cell(ears) == ""
    assert catalog.images_cell(dataclasses.replace(MOE, hears=True)) == ""
    assert catalog.projector_label(VOICE) == "image input, audio input and speech output"
    assert catalog.projector_label(ears) == "audio input and speech output"
    assert catalog.projector_label(DENSE) == "image input"
    assert catalog.extras_text(ears).startswith("audio input and speech output 0.9 GB")
    # The picker's label column is 18 wide.
    for m in (VOICE, ears, DENSE, dataclasses.replace(MOE, hears=True)):
        assert len(catalog.projector_short_label(m)) <= 18
    assert catalog.projector_short_label(VOICE) == "images and voice"
    assert catalog.projector_short_label(ears) == "voice"
    assert catalog.projector_short_label(DENSE) == "image input"


def test_the_projector_file_follows_the_chip(tmp_path, monkeypatch):
    """An entry with an F16 twin pulls it on a chip with no native
    bfloat16, and the BF16 file elsewhere."""
    from gmlx.load import dtypes

    plan = catalog.plan_for(VOICE, box(64))
    for native, name in ((True, "mmproj-Voice-BF16.gguf"), (False, "mmproj-Voice-F16.gguf")):
        monkeypatch.setattr(dtypes, "has_native_bfloat16", lambda native=native: native)
        assert catalog.mmproj_file(VOICE) == name
        assert catalog.plan_refs(plan)[1] == f"hf:org/dense/{name}"
        pairs = next(iter(catalog.plan_pairs(plan, str(tmp_path), True).values()))
        assert pairs["mmproj"] == str(tmp_path / "org__dense" / name)
        assert f"hf:org/dense/{name}" in catalog.local_state(plan, str(tmp_path), True)[2]
    # An entry with one projector file takes it on every chip.
    assert catalog.mmproj_file(DENSE) == "mmproj-F16.gguf"
    assert catalog.mmproj_file(dataclasses.replace(DENSE, mmproj=None)) is None


def test_the_lfm3_entries_name_their_projectors_and_license():
    omni, audio = catalog.model("lfm3-omni-2b"), catalog.model("lfm3-audio-2b")
    vl, text = catalog.model("lfm3-vl-2b"), catalog.model("lfm3-1.7b")
    assert omni.modalities == ("vision", "audio", "speech")
    assert audio.modalities == ("audio", "speech")
    # A projector with vision alone is a plain vision tower.
    assert vl.modalities == () and vl.mmproj and not catalog.keeps_projector(vl)
    assert text.mmproj is None
    for m in (omni, audio, vl):
        assert m.mmproj.endswith("-BF16.gguf") and m.mmproj_f16.endswith("-F16.gguf")
    for m in (omni, audio, vl, text):
        assert m.arch == "lfm3" and m.prefill_fused_head_dim == 128
        assert catalog.license_text(m) == "LFM Open License v1.0"
        assert "$10 million" in m.license_detail
    assert omni.trained_ctx == audio.trained_ctx == 32768
    # On 8 GB the Omni default leaves room beside a full context.
    small = catalog.default_plan(omni, catalog.box_for_class(8))
    assert small.rung.tier == "balanced" and small.mmproj
    assert catalog.default_plan(omni, catalog.box_for_class(16)).rung.tier == "xhigh"


def test_the_transcribe_entry_keeps_its_encoder_and_drops_the_head_on_32_gb(tmp_path):
    m = catalog.model("nemotron-transcribe")
    assert m is not None and m.hears and m.head_from_class == 48
    small = catalog.default_plan(m, catalog.box_for_class(32))
    assert small.mmproj and not small.head and not small.streaming
    pairs = next(iter(catalog.plan_pairs(small, str(tmp_path), True).values()))
    assert pairs["mmproj"].endswith("Encoder-F16.gguf") and pairs["speculative"] is False
    big = catalog.default_plan(m, catalog.box_for_class(64))
    assert big.mmproj and big.head and catalog.plan_speculates(big)


def test_the_ripple_entry_steps_down_the_quants_by_memory_class():
    m = catalog.model("ripple")
    assert m is not None and m.arch == "ricursive" and catalog.has_tiers(m)
    picks = {}
    for cls in (32, 48, 64, 128):
        dp = catalog.default_plan(m, catalog.box_for_class(cls))
        assert dp is not None and not dp.streaming
        picks[cls] = (dp.rung.quant, dp.drafter)
    # The drafter stays on wherever a tier fits beside it.
    assert picks == {32: ("IQ2_XXS", False), 48: ("IQ3_XXS", True),
                     64: ("Q4_K_M", True), 128: ("Q4_K_M", True)}
    # The drafter repo is not pinned: its ref reads main.
    refs = catalog.plan_refs(catalog.default_plan(m, catalog.box_for_class(128)))
    assert refs[1] == "hf:ashbash/Ripple-65B-Preview-DFlash2-GGUF/Ripple-65B-Preview-DFlash2-Q4_K_M.gguf"
    assert catalog.needs_class(m, catalog.find_rung(m, "balanced")) == 64
    assert catalog.needs_class(m, catalog.find_rung(m, "xhigh")) == 96


# -- text ----------------------------------------------------------------------------

def test_recommendation_and_entry_text_are_plain(small_catalog):
    b = box(32)
    groups = catalog.groups_for(b)
    text = catalog.recommendation_text(groups, b)
    assert text.isascii() and not _banned(text)
    lines = text.splitlines()
    assert lines[0] == "This Mac has 32 GB of memory."
    titles = catalog.group_titles(groups)
    assert titles[1] == "Also runs in memory"
    at = [lines.index(t) for t in titles]
    assert at == sorted(at)
    # One table per group: a header row, then one row per model, each model once.
    header = ["NAME", "DOWNLOAD", "IMAGES", "GOOD", "FOR"]
    assert lines[at[0] + 1].split() == header and lines[at[1] + 1].split() == header
    assert lines[at[3] + 1].split() == ["NAME", "NEEDS", "IMAGES", "GOOD", "FOR"]
    rows = [ln for ln in lines if ln.startswith("  ") and not ln.startswith("  NAME")]
    assert sorted(ln.split()[0] for ln in rows) == sorted(small_catalog)
    images_at = None                       # each table's IMAGES column, from its header
    for ln in lines:
        if ln.startswith("  NAME"):
            images_at = ln.index("IMAGES")
        elif ln in rows:
            m = small_catalog[ln.split()[0]]
            assert ln.rstrip().endswith(m.use), ln
            assert ln.ljust(80)[images_at:images_at + 3] == ("yes" if m.mmproj else "   "), ln
    assert any(ln.split()[1:4] == ["48", "GB", "Mac"] for ln in rows)
    # Within a group the largest download comes first.
    fits = [ln for ln in lines[at[1] + 2:at[2]] if ln.strip()]
    sizes = [float(ln.split()[1]) for ln in fits]
    assert sizes == sorted(sizes, reverse=True)
    assert "Room for about" not in text and text.rstrip().endswith(catalog.LIST_FOOTER)
    assert lines[-1] == catalog.OTHER_MODELS_LINE and len(lines[-1]) <= 80
    assert "extras:" not in text and "UD-Q4_K_M" not in text
    # --verbose keeps every line and adds the rungs and extras under each model.
    vtext = catalog.recommendation_text(groups, b, verbose=True)
    assert all(ln in vtext.splitlines() for ln in lines) and not _banned(vtext)
    vlines = vtext.splitlines()
    dense_at = next(i for i, ln in enumerate(vlines) if ln.startswith("  dense "))
    under = vlines[dense_at + 1:dense_at + 4]
    assert all(ln.startswith("      ") for ln in under)
    assert any(ln.strip().startswith("balanced  UD-Q4_K_M") and ln.rstrip().endswith("default")
               for ln in under)
    assert any(ln.strip().startswith("extras: image input") and "faster replies" in ln
               for ln in vlines[dense_at:dense_at + 8])
    assert len(vlines) > len(lines)
    assert "huggingface.co link" in lines[-1] and "hf:<org>/<repo>/<file.gguf>" in lines[-1]
    for m in small_catalog.values():
        entry = catalog.entry_text(m, b)
        assert entry.isascii() and not _banned(entry), entry
    entry = catalog.entry_text(DENSE, b)
    assert "needs a 48 GB Mac" in entry and "room for ~" in entry and "default" in entry
    assert "image input" in entry and "faster replies" in entry and "gmlx pull dense" in entry
    # An entry nothing of which runs here still lists its tiers.
    entry = catalog.entry_text(BIG, box(8))
    assert "Needs a 48 GB Mac." in entry and "balanced" in entry


# -- the seeded catalog ---------------------------------------------------------------

def _seed_models():
    return list(catalog.MODELS.values())


def test_every_seed_has_its_facts():
    for m in _seed_models():
        assert m.rungs, f"{m.name}: no rungs recorded; run scripts/refresh_pull_catalog.py"
        assert m.license, m.name
        assert m.arch, m.name


@pytest.mark.parametrize("m", _seed_models(), ids=lambda m: m.name)
def test_seed_rungs_are_well_formed(m):
    sizes = [r.bytes for r in m.rungs]
    assert sizes == sorted(sizes) and all(sizes)
    tier_names = [r.tier for r in m.rungs if r.tier]
    assert len(tier_names) == len(set(tier_names)) and set(tier_names) <= set(TIERS_SET)
    tiers_ = catalog.tiers(m)
    assert [r.bytes for r in tiers_] == sorted(r.bytes for r in tiers_)
    pref = catalog.preferred_rung(m)
    assert pref is not None, (m.name, m.preferred)
    if catalog.has_tiers(m):
        assert m.preferred in TIERS_SET
    else:
        assert m.preferred == pref.quant
    for cls, want in m.preferred_at:
        assert cls in catalog.MEMORY_CLASSES and want != m.preferred
        r = catalog.preferred_rung(m, box(cls))
        assert r is not None and (r.tier or r.quant) == want, (m.name, cls, want)
    for r in m.rungs:
        base = strip_shard_suffix(os.path.basename(r.path))
        assert base.endswith(".gguf") and f"-{r.quant}.gguf" in base, (m.name, r.path)
        if r.tier:
            assert quant_tag(base) == catalog._norm_quant(r.quant), (m.name, r.quant)
        ref = remote.parse_ref(catalog.rung_ref(m, r))
        assert ref.kind == "hf" and not ref.is_dir and ref.revision == "main"
        assert 0 < r.text_bytes <= r.bytes, (m.name, r.quant)
        assert r.table_bytes < r.bytes
        if not m.moe:
            assert r.streams_from_gib is None and r.table_bytes == 0
        if catalog.has_head(m, r):
            assert 0 < r.text_bytes < r.bytes, (m.name, r.quant)
        if not r.tier and catalog.has_tiers(m):
            assert re.match(r"^(UD-)?(IQ|Q)[123]_", r.quant), (m.name, r.quant)
    if m.drafter is not None:
        d = m.drafter
        assert d.repo and d.file.endswith(".gguf") and d.bytes > 0
        assert d.kind == "dflash2" or arch_table.drafter_serves(d.kind, m.arch) is not False, d
    if m.mmproj:
        assert m.mmproj.endswith(".gguf") and m.mmproj_bytes > 0
    if m.asr is not None:
        a = m.asr
        assert a.file.endswith(".gguf") and a.bytes > 0
        assert arch_table.ASR_COMPANION_REPOS.get(m.arch) == a.repo.split("/")[-1], m.name
    for f in m.ignored_files:
        assert f.endswith(".gguf")
        assert f not in {r.path for r in m.rungs} | {m.mmproj} | {m.drafter.file if m.drafter else None}
    if m.kv_cost is not None:
        assert m.heads > 0 and m.trained_ctx > 0
        assert catalog.kv_costs(m.kv_cost)
    if m.license == "other":
        assert m.license_note, m.name


TIERS_SET = set(catalog.TIERS)


@pytest.mark.parametrize("m", _seed_models(), ids=lambda m: m.name)
def test_seed_words_fit_the_detail_pane(m):
    for s in (m.blurb, m.speed):
        assert s.endswith(".") and ". " not in s, s
        assert s.isascii()
    assert len(f"{m.blurb} {catalog.license_text(m)}") <= 76, m.name
    assert len(m.speed) <= 76, m.name
    assert not _banned(m.blurb + "\n" + m.speed), m.name
    assert m.title and m.params, m.name
    # The params column reads as a count, never as the header's expert label.
    assert re.fullmatch(r"(E)?\d+(\.\d+)?B(-A\d+(\.\d+)?B)?", m.params), m.params


def test_params_label_takes_the_seed_then_a_plain_header_then_the_count():
    seed = catalog.Seed("x", "X", "org/x", "high", "B.", "Q.")
    label = catalog._params_label
    assert label(seed, {"params": "27B", "n_params": 27_300_000_000}) == "27B"
    assert label(seed, {"params": "26B-A4B", "n_params": 1}) == "26B-A4B"
    assert label(seed, {"params": "288x10B", "n_params": 321_400_000_000}) == "321B"
    assert label(seed, {"params": "288x10B"}) == "288x10B"
    assert label(seed, {"params": "", "n_params": 0}) == ""
    assert label(dataclasses.replace(seed, params="E4B"), {"params": "7.5B"}) == "E4B"


def test_seed_names_recommended_and_image_recipes():
    from gmlx.image.catalog import RECIPES
    names = set(catalog.MODELS)
    aliases = {a for m in catalog.MODELS.values() for a in m.aliases}
    assert not names & aliases
    taken = set(RECIPES) | {a for r in RECIPES.values() for a in r.aliases}
    assert not (names | aliases) & taken
    for cls, picks in catalog.RECOMMENDED.items():
        assert cls in catalog.MEMORY_CLASSES
        assert len(picks) == len(set(picks))
        for name in picks:
            assert name in names, name
    assert catalog.closest_name("qwen3.8-27") == "qwen3.8-27b"
    assert catalog.closest_name("zzz") is None
    assert catalog.model("bolt-e4b").name == "nemotron-3.5-bolt-e4b"
    assert catalog.model("QWEN3.8-27B").name == "qwen3.8-27b"
    assert len(catalog.MODELS) == len(catalog._SEED)


def test_image_entries_follow_the_image_catalog():
    from gmlx.image import catalog as ic

    for cls in (8, 16, 24, 32, 64, 128):
        b = box(cls)
        runs, big = catalog.image_entries(b)
        assert sorted(e.name for e in runs + big) == sorted(ic.RECIPES)
        kept = {e.name for e in runs}
        assert [e.name for e in runs] == [n for n in ic.RECIPES if n in kept]
        for e in runs + big:
            r = ic.recipe(e.name)
            assert e.default_quant == ic.default_quants(r, b.ram)[0]
            assert dict(e.quants) == {q: ic.download_bytes(r, b.ram, q) for q in r.dit_quants}
            assert [n for _q, n in e.quants] == sorted(n for _q, n in e.quants)
            assert e.download == ic.download_bytes(r, b.ram) and e.size == ic.image_size(r, b.ram)
            assert e.license and e.use == r.use and e.license_detail == r.license_note
            if cls < r.least_class:
                assert e.needs_class == r.least_class and e in big
            else:
                assert e.needs_class is None and e in runs
    assert catalog.image_entries(box(32))[1] == []
    assert catalog.image_entries(box(8))[0] == []
    # MiniMax-H3-Image makes no image under 32 GB, where the others run.
    for cls in (16, 24):
        assert [e.name for e in catalog.image_entries(box(cls))[1]] == [
            "minimax-h3-image"]


def test_image_entry_text_and_commands():
    runs, _big = catalog.image_entries(box(16))
    z = next(e for e in runs if e.name == 'z-image-turbo')
    assert catalog.image_command(z) == 'gmlx pull z-image-turbo'
    assert catalog.image_command(z, z.default_quant) == 'gmlx pull z-image-turbo'
    assert catalog.image_command(z, 'Q8_0') == 'gmlx pull z-image-turbo --quant Q8_0'
    text = catalog.image_entry_text(z)
    assert text.startswith('Z-Image-Turbo  1024x1024  Apache 2.0\n')
    assert '\nQuality\n' in text and text.endswith('gmlx pull z-image-turbo')
    rows = catalog.image_rows(z)
    quants = [q for q, _n in z.quants]
    assert len(rows) == len(quants) and sum(r.endswith('default') for r in rows) == 1
    assert rows[quants.index(z.default_quant)].endswith('default')
    assert all(catalog.human_gb(n) in row for row, (_q, n) in zip(rows, z.quants))
    nine = next(e for e in catalog.image_entries(box(8))[1] if e.name == 'flux-2-klein-9b')
    ntext = catalog.image_entry_text(nine)
    assert ntext.endswith('Needs a 16 GB Mac.') and 'gmlx pull' not in ntext
    assert '\nNon-commercial use only' in ntext
    h3 = next(e for e in catalog.image_entries(box(24))[1] if e.name == 'minimax-h3-image')
    htext = catalog.image_entry_text(h3)
    assert htext.startswith('MiniMax-H3-Image  2048x2048  MiniMax-H3-Image Community License\n')
    assert htext.endswith('Needs a 32 GB Mac.') and 'gmlx pull' not in htext
    assert '\nNo grant in the US, EU, UK or South Korea' in htext
    assert _banned(text) == [] and _banned(ntext) == [] and _banned(htext) == []


def test_recommendation_text_lists_the_image_models_after_the_chat_models():
    b = box(16)
    groups = catalog.groups_for(b)
    images = catalog.image_entries(b)
    assert 'Image models' not in catalog.recommendation_text(groups, b)
    text = catalog.recommendation_text(groups, b, images=images)
    assert _banned(text) == []
    assert text.index('Image models\n  NAME') < text.index('Too big for this Mac\n')
    assert text.index('Image models\n') > text.index('Recommended for this Mac\n')
    for e in images[0]:
        pat = rf'^  {re.escape(e.name)} +{re.escape(catalog.human_gb(e.download))} +{re.escape(e.use)}$'
        assert re.search(pat, text, re.M), e.name
    vtext = catalog.recommendation_text(groups, b, images=images, verbose=True)
    for e in images[0]:
        for row in catalog.image_rows(e):
            assert f'      {row}\n' in vtext
    eight = catalog.recommendation_text(catalog.groups_for(box(8)), box(8),
                                        images=catalog.image_entries(box(8)))
    assert 'Image models' not in eight
    assert len(re.findall(r'^  \S+ +(16|32) GB Mac +', eight, re.M)) >= len(images[0]) + len(images[1])


def test_seed_figures_on_real_boxes():
    # The smallest Mac has a recommended entry in memory with a context figure.
    b8 = box(8)
    rec = catalog.recommended_for(b8)
    assert rec and rec[0].name == catalog.RECOMMENDED[8][0]
    dp = catalog.default_plan(rec[0], b8)
    assert dp and not dp.streaming
    assert catalog.context_estimate(rec[0], dp.rung, b8, catalog.plan_addon_bytes(dp),
                                    catalog.plan_speculates(dp)) >= K
    # Flash-Next on a stock 128 GiB Mac: the balanced tier is in memory
    # through its table, and registers with no stream key.
    fn = catalog.model("qwen3.8-flash-next")
    r = catalog.find_rung(fn, "balanced")
    assert r.table_bytes > 0 and r.text_bytes > box(128).budget
    assert catalog.rung_state(fn, r, box(128)) == catalog.RESIDENT
    assert catalog.rung_state(fn, r, box(64)) == catalog.STREAMS
    # Its 128 GB default is the fastest tier: the whole model with its table
    # leaves at least 32 GB of the Mac, where the balanced file, its table
    # read through the page cache, would leave under 24 GB.
    dp = catalog.default_plan(fn, box(128))
    assert dp.rung.tier == "fastest" and dp.mmproj and dp.drafter and not dp.streaming
    assert dp.rung.bytes + catalog.plan_addon_bytes(dp) <= box(128).ram - 32 * GiB
    assert r.bytes + catalog.plan_addon_bytes(dp) > box(128).ram - 24 * GiB
    assert catalog.default_plan(fn, box(192)).rung.tier == "balanced"
    # Its drafter is Inco AI's DFlash 2 at Q6_K, which replaces the MTP
    # head's sidecar. On 256 GB the Q8_0 file holds its weights in memory,
    # its table read from the file, with the drafter on and the full context.
    assert (fn.drafter.kind, fn.drafter.repo, fn.drafter.file) == (
        "dflash2", "incoai/Qwen3.8-Flash-Next-DFlash2-GGUF",
        "Qwen3.8-Flash-Next-DFlash2-Q6_K.gguf")
    dp = catalog.default_plan(fn, box(256))
    assert dp.rung.tier == "xhigh" and dp.rung.quant == "Q8_0"
    assert dp.mmproj and dp.drafter and not dp.streaming
    assert dp.rung.table_bytes > 0
    assert catalog.context_estimate(fn, dp.rung, box(256), catalog.plan_addon_bytes(dp),
                                    catalog.plan_speculates(dp)) == fn.trained_ctx
    # GLM-5.3-Flash on a 128 GiB Mac on macOS 26: a compact rung in memory.
    glm = catalog.model("glm-5.3-flash")
    ws = int(96.8 * GiB / 0.9)
    from gmlx.gen.prefill_decay import cap_bytes_for
    from gmlx.stream.plan import ceiling_for
    mac = catalog.Box(128 * GiB, ws, int(96.8 * GiB), int(ceiling_for(128 * GiB, ws)), int(cap_bytes_for(ws)))
    dp = catalog.default_plan(glm, mac)
    assert dp and not dp.streaming and dp.rung.quant == "UD-IQ2_XXS" and dp.mmproj
    assert catalog.context_text(glm, dp.rung, mac, catalog.plan_addon_bytes(dp),
                                catalog.plan_speculates(dp)).startswith("Room for about")
    # Every recommended name runs in memory somewhere at or under its class.
    for cls, picks in catalog.RECOMMENDED.items():
        for name in picks:
            m = catalog.model(name)
            assert any(catalog.rung_state(m, r, box(cls)) == catalog.RESIDENT for r in m.rungs), (cls, name)


def test_a_recorded_quant_is_found_again_when_the_repo_renames_it():
    from gmlx.load.repo_files import find_recorded, model_files
    old = "UD-IQ4_XS/M-UD-IQ4_XS-00001-of-00003.gguf"
    resplit = model_files({"UD-IQ4_XS/M-UD-IQ4_XS-00001-of-00004.gguf": 1,
                           "UD-IQ4_XS/M-UD-IQ4_XS-00002-of-00004.gguf": 1,
                           "Q8_0/M-Q8_0-00001-of-00002.gguf": 1, "Q8_0/M-Q8_0-00002-of-00002.gguf": 1})
    assert find_recorded(resplit, old, "UD-IQ4_XS") == "UD-IQ4_XS/M-UD-IQ4_XS-00001-of-00004.gguf"
    # The same path; another name with the only file of the quant; gone; two candidates.
    same = model_files({"M-Q4_0.gguf": 1})
    assert find_recorded(same, "M-Q4_0.gguf", "Q4_0") == "M-Q4_0.gguf"
    assert find_recorded(model_files({"N-Q4_0.gguf": 1}), "M-Q4_0.gguf", "Q4_0") == "N-Q4_0.gguf"
    assert find_recorded(same, "M-Q8_0.gguf", "Q8_0") is None
    two = model_files({"M-AD-Q4_K_M.gguf": 1, "M-Q4_K_M.gguf": 1})
    assert find_recorded(two, "M-AD-Q4_K_M.gguf", "Q4_K_M") == "M-AD-Q4_K_M.gguf"
    assert find_recorded(two, "X-Q4_K_M.gguf", "Q4_K_M") is None


def test_a_live_plan_downloads_the_files_main_holds_now():
    plan = catalog.plan_for(DENSE, box(32))
    assert plan.rung.quant == "UD-Q4_K_M" and plan.mmproj and plan.drafter
    split = ["UD-Q4_K_M/Model-UD-Q4_K_M-00001-of-00002.gguf",
             "UD-Q4_K_M/Model-UD-Q4_K_M-00002-of-00002.gguf"]
    repos = {"org/dense": {split[0]: G(8), split[1]: G(8), "mmproj-F16.gguf": G(0.9)},
             "org/drafter": {"drafter-Q8_0.gguf": G(2)}}
    live = catalog.live_plan(plan, repos.get)
    assert live.rung.path == split[0] and live.rung.bytes == G(16)
    assert live.model.mmproj_bytes == G(0.9) and live.model.drafter.bytes == G(2)
    assert catalog.plan_refs(live)[0] == f"hf:org/dense/{split[0]}"
    assert live.rung in live.model.rungs and plan.rung not in live.model.rungs
    # A repo that could not be listed keeps the recorded files.
    assert catalog.live_plan(plan, lambda repo: None) == plan
    # A quant, tower or drafter gone from main is an error that says what to do.
    gone = {**repos, "org/dense": {"Model-Q8_0.gguf": 1, "mmproj-F16.gguf": 1}}
    with pytest.raises(catalog.GoneFromRepo, match=r"no UD-Q4_K_M file at main now \(it has: Q8_0\)"):
        catalog.live_plan(plan, gone.get)
    no_tower = {**repos, "org/dense": {"Model-UD-Q4_K_M.gguf": 1}}
    with pytest.raises(catalog.GoneFromRepo, match="--no-vision"):
        catalog.live_plan(plan, no_tower.get)
    no_drafter = {**repos, "org/drafter": {}}
    with pytest.raises(catalog.GoneFromRepo, match="--no-drafter"):
        catalog.live_plan(plan, no_drafter.get)


INKLING_DRAFTER = ("maternion/Inkling-2-Mini-DFlash2-GGUF", "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf",
                   "99bde2f1a9da85b636037de946040c4c98623f08")


def _listing(repos: dict, pinned: dict):
    """A live listing: ``repos[repo]`` at main, ``pinned[(repo, rev)]`` at a
    commit, None for a repo it has no entry for."""
    def listing(repo, revision="main"):
        return repos.get(repo) if revision == "main" else pinned.get((repo, revision))
    return listing


def test_inkling_pulls_its_dflash2_drafter_at_the_pinned_commit():
    """Inkling's drafter is the DFlash 2 file at the commit it was measured
    at: the ref names that commit, the live check lists the drafter there
    and not at main, and the add-on prices the file alone (the drafter
    builds nothing at bind)."""
    repo, file, rev = INKLING_DRAFTER
    m = catalog.model("inkling-2-mini")
    d = m.drafter
    assert (d.kind, d.repo, d.file, d.revision) == ("dflash2", repo, file, rev)
    assert re.fullmatch(r"[0-9a-f]{40}", d.revision)
    assert d.derived_bytes == 0
    assert (catalog.addon_bytes(m, False, True)
            == d.bytes + (m.asr.bytes if m.asr else 0))
    bal = next(r for r in m.rungs if r.tier == "balanced")
    plan = catalog.PullPlan(m, bal, False, True, False)
    assert catalog.plan_refs(plan)[-1] == f"hf:{repo}/{file}@{rev}"
    ref = remote.parse_ref(catalog.plan_refs(plan)[-1])
    assert (ref.repo, ref.path_in_repo, ref.revision) == (repo, file, rev)
    main = {"unsloth/Inkling-2-Mini-GGUF": {bal.path: bal.bytes}, repo: {}}
    live = catalog.live_plan(plan, _listing(main, {(repo, rev): {file: G(0.6)}}))
    assert live.model.drafter.bytes == G(0.6)
    with pytest.raises(catalog.GoneFromRepo, match=f"{repo} has no {file} at {rev[:8]}"):
        catalog.live_plan(plan, _listing({**main, repo: {file: G(0.6)}}, {(repo, rev): {}}))


def test_a_tier_from_another_repo_pulls_and_pairs_from_there(tmp_path):
    """Inkling's fastest tier is bartowski's Q4_0: the model file comes
    from that repo and lands in its folder, the projector comes from
    Unsloth's and the drafter from its own repo, and registration pairs
    them across the three."""
    m = catalog.model("inkling-2-mini")
    fast = next(r for r in m.rungs if r.tier == "fastest")
    assert (fast.quant, fast.repo) == ("Q4_0", "bartowski/Inkling-2-Mini-GGUF")
    assert all(r.repo == "" for r in m.rungs if r is not fast)
    plan = catalog.PullPlan(m, fast, True, True, False)
    repo, file, rev = INKLING_DRAFTER
    assert catalog.plan_refs(plan) == [
        "hf:bartowski/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_0.gguf",
        "hf:unsloth/Inkling-2-Mini-GGUF/mmproj-BF16.gguf",
        f"hf:{repo}/{file}@{rev}"]
    base = str(tmp_path)
    (model_path, pairs), = catalog.plan_pairs(plan, base, True).items()
    assert model_path == os.path.join(base, "bartowski__Inkling-2-Mini-GGUF",
                                      "Inkling-2-Mini-Q4_0.gguf")
    assert pairs["mmproj"] == os.path.join(base, "unsloth__Inkling-2-Mini-GGUF", "mmproj-BF16.gguf")
    assert pairs["draft_gguf"] == os.path.join(base, repo.replace("/", "__"), file)
    # The live listing of the file is the other repo's, the projector's the entry's.
    repos = {"bartowski/Inkling-2-Mini-GGUF": {"Inkling-2-Mini-Q4_0.gguf": G(14.5)},
             "unsloth/Inkling-2-Mini-GGUF": {"mmproj-BF16.gguf": G(0.7)}}
    pinned = {(repo, rev): {file: G(0.5)}}
    live = catalog.live_plan(plan, _listing(repos, pinned))
    assert live.rung.bytes == G(14.5) and live.rung.repo == fast.repo
    assert live.model.mmproj_bytes == G(0.7)
    gone = {**repos, "bartowski/Inkling-2-Mini-GGUF": {}}
    with pytest.raises(catalog.GoneFromRepo, match="bartowski/Inkling-2-Mini-GGUF has no Q4_0"):
        catalog.live_plan(plan, _listing(gone, pinned))


def test_deepseek_v41_flash_1214_pulls_projector_and_dspark_drafter(tmp_path, monkeypatch):
    """DeepSeek-V4.1-Flash resolves to the 1214 checkpoint with both its
    vision projector (BF16 with F16 twin) and its DSpark drafter enabled on
    resident default plans."""
    from gmlx.load import dtypes

    m = catalog.model("deepseek-v4.1-flash")
    assert m.name == "deepseek-v4.1-flash-1214"
    assert m.repo == "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
    assert (m.mmproj, m.mmproj_f16) == ("mmproj-BF16.gguf", "mmproj-F16.gguf")
    assert m.drafter is not None
    assert (m.drafter.kind, m.drafter.repo, m.drafter.file, m.drafter.revision) == (
        "dflash", m.repo, "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", "")
    assert catalog.find_rung(m, "xhigh").quant == "Q8_0"

    dp256 = catalog.default_plan(m, box(256))
    assert dp256 is not None and not dp256.streaming
    assert dp256.rung.quant == "UD-IQ2_XXS" and dp256.mmproj and dp256.drafter

    dp512 = catalog.default_plan(m, box(512))
    assert dp512 is not None and not dp512.streaming
    assert dp512.rung.tier == "balanced" and dp512.rung.quant == "UD-Q4_K_XL"
    assert dp512.mmproj and dp512.drafter

    for native, tower in ((True, "mmproj-BF16.gguf"), (False, "mmproj-F16.gguf")):
        monkeypatch.setattr(dtypes, "has_native_bfloat16", lambda native=native: native)
        assert catalog.plan_refs(dp512) == [
            f"hf:{m.repo}/{dp512.rung.path}",
            f"hf:{m.repo}/{tower}",
            f"hf:{m.repo}/{m.drafter.file}"]
        (model_path, pairs), = catalog.plan_pairs(dp512, str(tmp_path), True).items()
        assert model_path == catalog.plan_paths(dp512, str(tmp_path), True)[0]
        assert model_path == os.path.join(
            str(tmp_path), "unsloth__DeepSeek-V4.1-Flash-1214-GGUF", dp512.rung.path)
        assert pairs["mmproj"] == os.path.join(
            str(tmp_path), "unsloth__DeepSeek-V4.1-Flash-1214-GGUF", tower)
        assert pairs["draft_gguf"] == os.path.join(
            str(tmp_path), "unsloth__DeepSeek-V4.1-Flash-1214-GGUF", m.drafter.file)
        repo_files = {
            dp512.rung.path: G(472),
            "Q8_0/DeepSeek-V4.1-Flash-1214-Q8_0-00001-of-00009.gguf": G(479),
            tower: G(0.9),
            m.drafter.file: G(7.4),
        }
        live = catalog.live_plan(dp512, {m.repo: repo_files}.get)
        assert live.rung.path == dp512.rung.path and live.rung.bytes == G(472)
        assert live.model.mmproj_bytes == G(0.9)
        assert live.model.drafter.bytes == G(7.4)
        xhigh = catalog.plan_for(m, box(512), quant="xhigh")
        live_x = catalog.live_plan(xhigh, {m.repo: repo_files}.get)
        assert live_x.rung.path == "Q8_0/DeepSeek-V4.1-Flash-1214-Q8_0-00001-of-00009.gguf"
