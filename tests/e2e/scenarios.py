"""The server e2e config matrix.

Each :class:`Scenario` is one server launch (start mode + config) plus the request
targets fired at it and the post-checks run against the live server. The set
covers the config surface and its high-value combinations:

  core       single-model + config profiles (precedence, @profile, system, negatives)
  kv         quantized KV cache (baseline / 8-bit / 4-bit) under a deep needle recall
  cache      APC prompt cache: disabled / memory-only / SSD-disk / diskxkv8 combo
  residency  multi-model LRU eviction under a tight budget; idle-TTL reaping
  template   chat_template override (config + single-model --chat-template)
  endpoints  /v1/models, /v1/metrics, /unload (one + all), /v1/reload, cache reset
  negative   unknown id -> 404, unknown profile -> 400, HF-gate refuses a stray id
  discovery  --models-dir header-only scan serves derived ids
  vlm        vision model + mmproj image description
  mtp        assistant drafter speculative; lossless-greedy vs base
  stream     over-RAM MoE served with `stream: experts`: short prompts, the
             arena and KV room in /v1/metrics, a green governor, no shed

Model-dependent tiers ask the registry for a *role* (`judged`, `vlm`, `mtp_pair`,
`mtp_native`, `lru_small`, `streaming`) rather than a fixed handle, so a machine that lacks the
preferred model runs the tier on a stand-in instead of skipping it.

The coherence-judged tiers (core/kv/template/endpoints) take the `judged` role: a 0.6B
model is too weak to follow strict-format prompts, so the judge correctly fails it on
baseline weakness and that noise masks real config regressions. gemma-4 gives a clean
baseline where a config-induced degradation actually stands out. The structural tiers
(residency/discovery/negative) keep the tiny models - they need distinct small sizes for
LRU eviction and only fire the easy `capital` prompt. The cache tier runs Qwen3-0.6B for
the block tier AND gpt-oss-20b for the gmlx checkpoint tier: hybrid/SWA archs
(RotatingKVCache and friends) are served by the ckpt tier with its own counters, and
asserting only the dense model was how zero engagement on every hybrid stayed invisible.

A scenario whose role is unfilled, or whose required model handles are missing, is
skipped (not failed).
Pure construction - no model loads here, so the whole matrix builds under --dry-run.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import checks
import prompts as P
from checks import CheckResult


# data model
@dataclass
class ReqTarget:
    name: str
    model: str                       # request "model": id, id@profile, "" (default),
                                     # "__first__" (resolve via /v1/models), or a stray id
    prompts: list = field(default_factory=list)
    sampling: dict = field(default_factory=dict)
    expect_status: int = 200         # 200, or 4xx/5xx for a negative test
    image_handle: Optional[str] = None
    repeat: int = 1                  # determinism / cache-reuse: send each prompt N times
    stream: bool = False


@dataclass
class Scenario:
    key: str
    title: str
    tier: str
    needs: list = field(default_factory=list)        # required model handles
    serve_args: list = field(default_factory=list)   # extra serve args (besides host/port)
    env: dict = field(default_factory=dict)
    config: Optional[dict] = None                    # YAML config dict (runner dumps it)
    targets: list = field(default_factory=list)
    post: list = field(default_factory=list)         # [fn(client) -> list[CheckResult]]
    notes: str = ""
    request_timeout: float = 600.0                   # per request; a big load waits here


# post-check helpers (closures capture expected values at build time)
def pc_health_ready() -> Callable:
    def _check(client):
        st, body = client.health()
        ok = st == 200 and isinstance(body, dict) and body.get("status") == "healthy"
        return [CheckResult("health", ok, str(body)[:200] if not ok else "healthy")]
    return _check


def pc_models_exactly(expected_ids: set) -> Callable:
    def _check(client):
        st, body = client.models()
        if st != 200 or not isinstance(body, dict):
            return [CheckResult("models_list", False, f"status={st}")]
        ids = {m["id"] for m in body.get("data", [])}
        # configured ids must all appear; nothing from the HF cache may leak in
        missing = expected_ids - ids
        extra = ids - expected_ids
        ok = not missing
        detail = f"ids={sorted(ids)}"
        if missing:
            detail = f"missing={sorted(missing)} got={sorted(ids)}"
        res = [CheckResult("models_list", ok, detail)]
        # extras are allowed only if they are alias entries (alias_of present)
        alias_ids = {m["id"] for m in body.get("data", []) if m.get("alias_of")}
        leak = extra - alias_ids
        res.append(CheckResult("no_hf_cache_leak", not leak,
                               f"unexpected ids {sorted(leak)}" if leak else "clean"))
        return res
    return _check


def pc_apc_enabled(expected: bool) -> Callable:
    def _check(client):
        # /health is liveness-only. The enabled marker lives on
        # /v1/cache/stats and answers false when no manager is wired.
        # Compare the raw value so a missing field fails.
        st, body = client.cache_stats()
        got = body.get("enabled") if isinstance(body, dict) else None
        ok = (st == 200 and got == expected)
        return [CheckResult("apc_enabled", ok, f"expected={expected} got={got}")]
    return _check


def pc_kv_engagement(model: str, *, verdict: str,
                     layers_quantized: Optional[int] = None,
                     verdict_batched: Optional[str] = None,
                     scheme: Optional[str] = None,
                     auto: Optional[bool] = None) -> Callable:
    """/v1/models must carry a non-null kv_quant with the expected verdict
    on a row whose resident flag is true. Both legs are load-bearing: a
    missing field on a non-resident row is exactly the engagement blind
    spot that let the kv tier run fp16 for months. ``auto`` True needs the
    reason the per-model pick reports, False needs a named scheme."""
    def _check(client):
        st, body = client.models()
        row = None
        if st == 200 and isinstance(body, dict):
            row = next((m for m in body.get("data", [])
                        if m.get("id") == model), None)
        if row is None:
            return [CheckResult("kv_engagement", False,
                                f"no /v1/models row for {model} (status={st})")]
        if not row.get("resident"):
            return [CheckResult("kv_engagement", False,
                                "model not resident: engagement unprovable")]
        kq = row.get("kv_quant")
        if not isinstance(kq, dict):
            return [CheckResult("kv_engagement", False,
                                f"kv_quant={kq!r} on a resident row")]
        problems = []
        if kq.get("verdict") != verdict:
            problems.append(f"verdict={kq.get('verdict')} want {verdict}")
        if (layers_quantized is not None
                and kq.get("layers_quantized") != layers_quantized):
            problems.append(f"layers_quantized={kq.get('layers_quantized')} "
                            f"want {layers_quantized}")
        if (verdict_batched is not None
                and kq.get("verdict_batched") != verdict_batched):
            problems.append(f"verdict_batched={kq.get('verdict_batched')} "
                            f"want {verdict_batched}")
        if scheme is not None and kq.get("scheme") != scheme:
            problems.append(f"scheme={kq.get('scheme')} want {scheme}")
        if auto is not None and bool(kq.get("auto")) != auto:
            problems.append(f"auto={kq.get('auto')!r} want "
                            f"{'a pick reason' if auto else 'none'}")
        return [CheckResult("kv_engagement", not problems,
                            "; ".join(problems) if problems else str(kq))]
    return _check


def pc_kv_absent(model: str) -> Callable:
    """Without kv_bits there is no policy: kv_quant must be null (a
    phantom verdict would be as misleading as a missing one)."""
    def _check(client):
        st, body = client.models()
        row = next((m for m in (body or {}).get("data", [])
                    if m.get("id") == model), None) if st == 200 else None
        if row is None:
            return [CheckResult("kv_absent", False, f"no row (status={st})")]
        ok = row.get("kv_quant") is None
        return [CheckResult("kv_absent", ok,
                            f"kv_quant={row.get('kv_quant')!r}")]
    return _check


def _resident(client) -> list:
    st, body = client.metrics()
    if st != 200 or not isinstance(body, dict):
        return []
    return ((body.get("server") or {}).get("resident_models")) or []


def pc_cache_reuse(model: str, prompt: P.PromptInstance,
                   *, require_exercised: bool = True,
                   chat_kwargs=None) -> Callable:
    """Send the same greedy prompt twice; the second must be byte-identical (cache
    must not corrupt output) and a cache counter should advance (cache exercised).

    ``require_exercised=False`` downgrades the counter check to informational: under a
    quantized KV cache, mlx-vlm's APC is bypassed by design (``_cache_entry_supports_
    {block,exact}_apc`` admit only ``KVCache`` & friends, never ``QuantizedKVCache``),
    so no counter moves - the model just recomputes, uncorrupted. We still assert the
    real invariant (no corruption / no crash) and surface the counters for inspection."""
    extra = dict(chat_kwargs or {})

    def _check(client):
        before = client.cache_stats()[1]
        st1, b1 = client.chat(model, prompt.messages, max_tokens=prompt.max_tokens,
                              temperature=0.0, **extra)
        st2, b2 = client.chat(model, prompt.messages, max_tokens=prompt.max_tokens,
                              temperature=0.0, **extra)
        after = client.cache_stats()[1]
        t1 = checks.extract_chat_text(b1) if isinstance(b1, dict) else None
        t2 = checks.extract_chat_text(b2) if isinstance(b2, dict) else None
        if not (t1 and t2):
            detail = (f"empty/failed response "
                      f"(first={'ok' if t1 else 'empty'}, second={'ok' if t2 else 'empty'})")
        elif t1 == t2:
            detail = "identical"
        else:
            detail = "second response diverged"
        res = [CheckResult("cache_no_corruption", bool(t1) and bool(t2) and t1 == t2,
                           detail)]
        advanced = _stats_advanced(before, after)
        delta = f"{_num_summary(before)} -> {_num_summary(after)}"
        if require_exercised:
            res.append(CheckResult("cache_exercised", advanced, delta))
        else:
            note = ("advanced" if advanced else
                    "no counter moved - APC bypassed under quantized KV "
                    "(mlx-vlm has no QuantizedKVCache APC support); graceful no-op")
            res.append(CheckResult("cache_exercised_info", True, f"{note}; {delta}"))
        return res
    return _check


def pc_ckpt_reuse(model: str, prompt: P.PromptInstance) -> Callable:
    """Identical greedy resend on a ckpt-tier (hybrid/SWA) model: the first
    request must land checkpoint records (``ckpt_stores``), the second must
    adopt one (``ckpt_hits``/``ckpt_matched_tokens``) and stay byte-identical.
    The counters are the ckpt tier's own -- the block/exact counters staying
    zero here is correct, and asserting a disjunction is how the tier's total
    disengagement stayed invisible."""
    def _check(client):
        st1, b1 = client.chat(model, prompt.messages,
                              max_tokens=prompt.max_tokens, temperature=0.0)
        mid = client.cache_stats()[1]
        st2, b2 = client.chat(model, prompt.messages,
                              max_tokens=prompt.max_tokens, temperature=0.0)
        after = client.cache_stats()[1]
        t1 = checks.extract_chat_text(b1) if isinstance(b1, dict) else None
        t2 = checks.extract_chat_text(b2) if isinstance(b2, dict) else None
        stores = (mid or {}).get("ckpt_stores") or 0
        hits = (after or {}).get("ckpt_hits") or 0
        matched = (after or {}).get("ckpt_matched_tokens") or 0
        return [
            CheckResult("ckpt_no_corruption",
                        bool(t1) and bool(t2) and t1 == t2,
                        "identical" if t1 == t2 else
                        "second response diverged"),
            CheckResult("ckpt_stores", stores > 0, f"ckpt_stores={stores}"),
            CheckResult("ckpt_adopted", hits >= 1 and matched > 0,
                        f"ckpt_hits={hits} ckpt_matched_tokens={matched}"),
        ]
    return _check


def pc_disk_cache_created(path: str) -> Callable:
    def _check(client):
        exists = os.path.isdir(os.path.expanduser(path))
        nonempty = exists and any(os.scandir(os.path.expanduser(path)))
        return [CheckResult("disk_cache_dir", exists and nonempty,
                            f"{path}: exists={exists} nonempty={nonempty}")]
    return _check


def pc_residency_budget(pinned_id: str, max_resident: int) -> Callable:
    def _check(client):
        res = _resident(client)
        ids = [i for e in res for i in e.get("ids", [])]
        pinned_ok = pinned_id in ids
        count_ok = len(res) <= max_resident
        return [CheckResult("pinned_resident", pinned_ok,
                            f"pinned={pinned_id} resident_ids={ids}"),
                CheckResult("lru_evicted", count_ok,
                            f"{len(res)} resident <= {max_resident}")]
    return _check


def pc_ttl_reaped(nonpinned_id: str, pinned_id: str, model_field_nonpinned: str,
                  ttl_s: float, wait_s: float) -> Callable:
    def _check(client):
        # touch the non-pinned model so it becomes resident
        client.chat(model_field_nonpinned, P.p_capital().messages, max_tokens=8,
                    temperature=0.0)
        deadline = time.monotonic() + wait_s
        reaped = False
        while time.monotonic() < deadline:
            ids = [i for e in _resident(client) for i in e.get("ids", [])]
            if nonpinned_id not in ids and pinned_id in ids:
                reaped = True
                break
            time.sleep(1.0)
        ids = [i for e in _resident(client) for i in e.get("ids", [])]
        return [CheckResult("ttl_reaped_nonpinned", reaped,
                            f"after {wait_s:.0f}s resident={ids} (ttl={ttl_s})"),
                CheckResult("ttl_kept_pinned", pinned_id in ids,
                            f"pinned {pinned_id} resident={ids}")]
    return _check


def pc_unload_then_reload(model_field: str) -> Callable:
    def _check(client):
        # ensure resident, then unload just this id, then re-request (reloads)
        client.chat(model_field, P.p_capital().messages, max_tokens=8, temperature=0.0)
        before = len(_resident(client))
        st, body = client.unload(model_field)
        after = len(_resident(client))
        res = [CheckResult("unload_one_status", st == 200, f"status={st}"),
               CheckResult("unload_one_shrinks", after < before or before == 0,
                           f"{before} -> {after}")]
        st2, b2 = client.chat(model_field, P.p_capital().messages, max_tokens=8,
                              temperature=0.0)
        res.append(CheckResult("reload_after_unload", st2 == 200, f"status={st2}"))
        return res
    return _check


def pc_reload_endpoint() -> Callable:
    def _check(client):
        st, body = client.reload()
        return [CheckResult("reload_endpoint", st == 200, f"status={st}")]
    return _check


def pc_cache_reset() -> Callable:
    def _check(client):
        st, body = client.cache_reset()
        return [CheckResult("cache_reset", st == 200, f"status={st}")]
    return _check


def pc_hf_gate(stray_id: str) -> Callable:
    def _check(client):
        st, body = client.chat(stray_id, P.p_capital().messages, max_tokens=8,
                               temperature=0.0)
        # must be refused (any non-200) and not silently served
        return [CheckResult("hf_gate_refuses", st != 200,
                            f"stray id status={st} body={str(body)[:120]}")]
    return _check


def _gb(v) -> str:
    return f"{v / 1e9:.1f} GB" if isinstance(v, int) else "n/a"


def pc_stream_engaged(model_id: str) -> Callable:
    """The entry is resident and a decode arena is live: ``/v1/metrics``
    ``memory`` carries ``arena_bytes`` > 0 under its nominal size and a
    priced ``kv_room_bytes``. A missing field fails: a streaming entry
    that loaded resident is the engagement blind spot."""
    def _check(client):
        st, body = client.metrics()
        srv = (body.get("server") or {}) if isinstance(body, dict) else {}
        res = [e for e in srv.get("resident_models") or [] if model_id in (e.get("ids") or [])]
        mem = srv.get("memory") or {}
        arena = mem.get("arena_bytes")
        nominal = mem.get("arena_nominal_bytes")
        room = mem.get("kv_room_bytes")
        out = [CheckResult("stream_resident", st == 200 and bool(res),
                           f"status={st} resident={[e.get('ids') for e in srv.get('resident_models') or []]}")]
        ok = (isinstance(arena, int) and arena > 0 and isinstance(nominal, int)
              and 0 < arena <= nominal and isinstance(room, int) and room > 0)
        out.append(CheckResult("stream_arena_live", ok,
                               f"arena {_gb(arena)} of {_gb(nominal)} nominal, kv room {_gb(room)}"))
        # After the prompts: at most one pressure step down, ring lent or not.
        held = ok and arena >= 0.5 * nominal
        out.append(CheckResult("stream_arena_holds", held,
                               f"arena {_gb(arena)} of {_gb(nominal)} nominal after the prompts"))
        return out
    return _check


def pc_governor_calm() -> Callable:
    """After the prompts ran: the governor band is not red and no solo row
    failed. Both fields must be present."""
    def _check(client):
        st, body = client.metrics()
        srv = (body.get("server") or {}) if isinstance(body, dict) else {}
        gov = srv.get("governor") or {}
        recl = (srv.get("memory") or {}).get("reclaim") or {}
        band, solo = gov.get("band"), recl.get("solo_failures_total")
        ok = st == 200 and band in ("green", "yellow", "orange") and solo == 0
        return [CheckResult("governor_calm", ok, f"band={band} solo_failures_total={solo}")]
    return _check


def pc_log_count(needle: str, expect: int, name: str) -> Callable:
    """The live server log carries ``needle`` exactly ``expect`` times."""
    def _check(client):
        n = _count_in_log(getattr(client, "log_path", None), needle)
        return [CheckResult(name, n == expect, f"{n} occurrence(s) of {needle!r}, expect {expect}")]
    return _check


def pc_metrics_resident_shape() -> Callable:
    def _check(client):
        st, body = client.metrics()
        ok = (st == 200 and isinstance(body, dict)
              and isinstance((body.get("server") or {}).get("resident_models"), list))
        return [CheckResult("metrics_resident_view", ok, f"status={st}")]
    return _check


def _num_summary(stats) -> str:
    if not isinstance(stats, dict):
        return "n/a"
    nums = {k: v for k, v in stats.items() if isinstance(v, (int, float))}
    return ", ".join(f"{k}={v}" for k, v in sorted(nums.items())) or "no-counters"


def _stats_advanced(before, after) -> bool:
    if not (isinstance(before, dict) and isinstance(after, dict)):
        return False
    for k, v in after.items():
        if isinstance(v, (int, float)) and isinstance(before.get(k), (int, float)):
            if v > before[k]:
                return True
    return False


# config-dict helpers
def _model_entry(path: str, **kw) -> dict:
    e = {"path": path}
    e.update(kw)
    return e


# scenario builders (one per feature/combination)
def build_scenarios(reg, *, tiers, tmpdir: str, image_path: Optional[str],
                    quick: bool = False) -> list:
    """Construct every scenario whose tier is selected and whose models exist."""
    out: list = []
    suite = P.quick_suite if quick else P.core_suite

    def add(s: Scenario):
        # Empty needs means an unfilled role, not "needs nothing".
        if s.tier in tiers and s.needs and not reg.missing(*s.needs):
            out.append(s)

    qwen4 = reg.find("qwen3_0_6b_q4")
    qwen8 = reg.find("qwen3_0_6b_q8")
    judged_h = (reg.role("judged") or ("",))[0]
    judged_needs = list(reg.role("judged"))
    judged = reg.find(judged_h) or ""
    vlm_needs = list(reg.role("vlm"))
    vlm_paths = reg.role_paths("vlm")
    dsv4_needs = list(reg.role("vlm_dsv4"))
    dsv4_paths = reg.role_paths("vlm_dsv4")
    dsv41_needs = list(reg.role("vlm_dsv41"))
    dsv41_paths = reg.role_paths("vlm_dsv41")
    mtp_needs = list(reg.role("mtp_pair"))
    mtp_paths = reg.role_paths("mtp_pair")
    native_needs = list(reg.role("mtp_native"))
    native_mtp = (reg.role_paths("mtp_native") or ("",))[0]
    lru_needs = list(reg.role("lru_small"))
    lru_small = (reg.role_paths("lru_small") or ("",))[0]

    # gemma-4 is an SWA stack: only its global-attention layers quantize.
    # The exact count is E2B's; a stand-in only has to engage.
    judged_swa = judged_h.startswith("gemma4")
    judged_kv_verdict = "partial" if judged_swa else "full"
    judged_kv_layers = 2 if judged_h == "gemma4_e2b" else None

    # core: single positional
    # The coherence-judged tiers run on the `judged` role: a 0.6B model is too
    # weak to follow strict-format prompts, so the judge correctly fails it on
    # baseline weakness, drowning out real config regressions. gemma-4 gives a
    # clean baseline where a config-induced degradation actually stands out. The
    # structural tiers (residency/discovery/hf_gate) keep the tiny models - they
    # need distinct small sizes for eviction and only fire the easy `capital`
    # prompt.
    add(Scenario(
        key="single_positional", tier="core", needs=judged_needs,
        title="Single positional GGUF (no config)",
        serve_args=[judged],
        targets=[ReqTarget("default", "", prompts=suite())],
        post=[pc_health_ready(), pc_metrics_resident_shape()],
        notes="baseline: the untouched single-model path still serves coherently"))

    # core: config profiles + precedence + negatives
    cfg_prof = {
        "server": {"defaults": {"profile": "base", "model": "m"}},
        "profiles": {
            "base": {"sampling": {"temperature": 0.0, "max_tokens": 256}},
            "creative": {"extends": "base",
                         "sampling": {"temperature": 1.0, "top_p": 0.98, "min_p": 0.05}},
            "terse": {"extends": "base",
                      "system": "Always answer in a single short sentence."},
        },
        "rules": [{"match": "*coder*", "profile": "terse"}],
        "models": {"m": _model_entry(judged, profile="base")},
        "aliases": {"fast": "m@creative"},
    }
    add(Scenario(
        key="config_profiles", tier="core", needs=judged_needs,
        title="Config: profiles, extends, @profile, system, aliases, negatives",
        config=cfg_prof,
        targets=[
            ReqTarget("base", "m", prompts=[P.p_capital(), P.p_instruct()]),
            ReqTarget("inline_creative", "m@creative",
                      prompts=[P.p_capital()], sampling={}),
            ReqTarget("profile_field", "m",
                      prompts=[P.p_capital()], sampling={"profile": "terse"}),
            ReqTarget("system_terse", "m@terse",
                      prompts=[P.p_system_uppercase()]),
            ReqTarget("alias_preset", "fast", prompts=[P.p_capital()]),
            ReqTarget("unknown_id", "no-such-model",
                      prompts=[P.p_capital()], expect_status=404),
            ReqTarget("unknown_profile", "m@nope",
                      prompts=[P.p_capital()], expect_status=400),
        ],
        post=[pc_models_exactly({"m"})],
        notes="precedence ladder + addressing + clean 404/400"))

    # kv: baseline / 8-bit / 4-bit, deep needle recall. kv8 names no
    # scheme, so the per-model pick runs: kvarn on the gemma-4 SWA stack,
    # affine on a dense stand-in. kv4's group size picks affine.
    auto_kv8 = "kvarn" if judged_swa else "uniform"
    for label, load in (("baseline", {}),
                        ("kv8", {"kv_bits": 8, "kv_group_size": 64}),
                        ("kv4", {"kv_bits": 4, "kv_group_size": 32,
                                 "quantized_kv_start": 0})):
        cfg_kv = {
            "profiles": {"p": {"sampling": {"temperature": 0.0},
                              **({"load": load} if load else {})}},
            "models": {"m": _model_entry(judged, profile="p")},
        }
        add(Scenario(
            key=f"kv_{label}", tier="kv", needs=judged_needs,
            title=f"Quantized KV cache: {label} - deep needle recall + long gen",
            config=cfg_kv,
            targets=[ReqTarget("recall", "m",
                               prompts=[P.p_long_ctx_needle(f"VIOLET{label.upper()}88"),
                                        P.p_long_gen()])],
            post=[pc_kv_engagement(
                      "m", verdict=judged_kv_verdict,
                      layers_quantized=(judged_kv_layers
                                        if label == "kv4" else None),
                      scheme=auto_kv8 if label == "kv8" else "uniform",
                      auto=True)
                  if load else pc_kv_absent("m")],
            notes="KV-quant must still recall a planted fact at depth without "
                  "looping. On a gemma-4 SWA stack the engine quantizes only "
                  "the global-attention layers, so this covers the partial "
                  "policy; kv_dense_* covers the all-layers path"))

    # kv: the issue #104 regression scenarios on a dense stack, every
    # attn layer but the last quantized. kv8 adds the long generation
    # with floors only. kv4 runs the needle only: 4-bit long generation
    # on a 0.6B fails quality floors even when correct.
    # kv4 anchors on either passcode half: at 4 bits a 0.6B loses single
    # characters to quantization; a wrong passcode still fails.
    for label, load, extra, anchors in (
            ("kv8", {"kv_bits": 8, "kv_group_size": 64,
                     "quantized_kv_start": 0}, [P.p_long_gen(judge=False)],
             None),
            ("kv4", {"kv_bits": 4, "kv_group_size": 32,
                     "quantized_kv_start": 0}, [],
             {"substrs": ["CORAL", "KV455"], "mode": "any"})):
        needle = P.p_long_ctx_needle(f"CORAL{label.upper()}55")
        if anchors is not None:
            needle = replace(needle, anchors=anchors)
        add(Scenario(
            key=f"kv_dense_{label}", tier="kv", needs=["qwen3_0_6b_q8"],
            title=f"Quantized KV, dense stack: {label} on qwen3-0.6b "
                  "(27 of 28 attn layers quantized) - needle recall",
            config={
                "profiles": {"p": {"sampling": {"temperature": 0.0},
                                   "load": load}},
                "models": {"m": _model_entry(qwen8 or "", profile="p")},
            },
            targets=[ReqTarget("recall", "m", prompts=[needle] + extra)],
            post=[pc_kv_engagement("m", verdict="full",
                                   layers_quantized=27,
                                   verdict_batched="full")],
            notes="issue #104 regression: on-the-fly quantized-cache prefill "
                  "through the kv8 flash arm; corruption fails the anchor "
                  "instantly on a fully quantized stack"))

    # kv: bits 6 on a dense stack. Upstream sized the first code buffer
    # dim//(32//bits) while mx.quantize packs dim*bits//32, so every
    # empty-built quantized cache -- which is what serve builds -- raised
    # on its first append at bits 3 and 6. Only serve reaches it.
    add(Scenario(
        key="kv_dense_kv6", tier="kv", needs=["qwen3_0_6b_q8"],
        title="Quantized KV, dense stack: 6-bit on qwen3-0.6b "
              "(pack-width regression, serve-only)",
        config={
            "profiles": {"p": {"sampling": {"temperature": 0.0},
                               "load": {"kv_bits": 6, "kv_group_size": 64,
                                        "quantized_kv_start": 0}}},
            "models": {"m": _model_entry(qwen8 or "", profile="p")},
        },
        targets=[ReqTarget("recall", "m",
                           prompts=[P.p_long_ctx_needle("VIOLETKV655")])],
        post=[pc_kv_engagement("m", verdict="full", layers_quantized=27,
                               verdict_batched="full", scheme="uniform",
                               auto=True)],
        notes="a width whose el_per_int truncates; the batch cache is "
              "built empty, so this is the only path that catches it"))

    # kv: kvarn, the second scheme. Same policy, same verdict line, so
    # the engagement check also pins that /v1/models carries the scheme.
    add(Scenario(
        key="kv_dense_kvarn6", tier="kv", needs=["qwen3_0_6b_q8"],
        title="KVarN KV cache: 6-bit on qwen3-0.6b - needle recall",
        config={
            "profiles": {"p": {"sampling": {"temperature": 0.0},
                               "load": {"kv_quant_scheme": "kvarn",
                                        "kv_bits": 6,
                                        "kv_tail_tokens": 1024}}},
            "models": {"m": _model_entry(qwen8 or "", profile="p")},
        },
        targets=[ReqTarget("recall", "m",
                           prompts=[P.p_long_ctx_needle("VIOLETKVARN77")])],
        post=[pc_kv_engagement("m", verdict="full", layers_quantized=27,
                               verdict_batched="full", scheme="kvarn",
                               auto=False)],
        notes="variance-normalized records on the serve batch path; the "
              "planted fact must survive the rotation and the fp16 tail"))

    # cache: disabled / memory / disk / diskxkv8 / ckpt
    # Qwen3-0.6B exercises the block tier (plain KVCache prefix reuse); the
    # ckpt scenario below runs gpt-oss (SWA MoE) through the gmlx checkpoint
    # tier, which serves every hybrid/rotating cache stack with its own
    # counters. Each scenario asserts its own tier's counters, never a
    # disjunction.
    add(Scenario(
        key="cache_disabled", tier="cache", needs=["qwen3_0_6b_q4"],
        title="APC prompt cache disabled",
        config={"server": {"cache": {"enabled": False}},
                "models": {"m": _model_entry(qwen4 or "")}},
        targets=[ReqTarget("plain", "m", prompts=[P.p_capital()])],
        post=[pc_apc_enabled(False)],
        notes="apc off path still serves; /v1/cache/stats reports enabled=false"))

    add(Scenario(
        key="cache_memory", tier="cache", needs=["qwen3_0_6b_q4"],
        title="APC prompt cache memory-only",
        config={"server": {"cache": {"enabled": True}},
                "models": {"m": _model_entry(qwen4 or "")}},
        targets=[ReqTarget("warm", "m", prompts=[P.p_capital()])],
        post=[pc_apc_enabled(True),
              pc_cache_reuse("m", P.p_long_gen())],
        notes="cache reuse must be byte-identical (no corruption) + counter advances"))

    disk_dir = os.path.join(tmpdir, "apc_disk")
    add(Scenario(
        key="cache_disk", tier="cache", needs=["qwen3_0_6b_q4"],
        title="APC prompt cache with SSD disk tier",
        config={"server": {"cache": {"enabled": True,
                                     "disk": {"path": disk_dir, "max_gb": 2}}},
                "models": {"m": _model_entry(qwen4 or "")}},
        targets=[ReqTarget("warm", "m", prompts=[P.p_capital()])],
        post=[pc_apc_enabled(True),
              pc_cache_reuse("m", P.p_long_gen()),
              pc_disk_cache_created(disk_dir)],
        notes="disk tier created + reused without corrupting output"))

    # gpt-oss reasons in the analysis channel before it answers, so the short
    # budgets end inside the reasoning (finish_reason=length, empty content).
    harmony_budget = 512
    add(Scenario(
        key="cache_ckpt", tier="cache", needs=["gpt_oss_20b"],
        title="APC checkpoint tier on an SWA MoE (gpt-oss): resend adopts",
        config={"server": {"cache": {"enabled": True}},
                "models": {"m": _model_entry(reg.find("gpt_oss_20b") or "")}},
        targets=[ReqTarget("warm", "m", prompts=[
            replace(P.p_capital(), max_tokens=harmony_budget)])],
        post=[pc_apc_enabled(True),
              pc_ckpt_reuse("m", replace(P.p_long_ctx_needle("CKPTNEEDLE7"),
                                         max_tokens=harmony_budget))],
        notes="hybrid/SWA archs route to the gmlx ckpt tier; its own counters "
              "must move (the 2026-08 audit found the tier never engaged)"))

    # gpt-oss attention has sinks, which neither quantized attention can
    # read, and kvarn needs a head dim of 128 or more: kv_bits drops to
    # fp16 with a named reason, requests serve, and the checkpoint tier
    # keeps the fp16 stack.
    add(Scenario(
        key="cache_ckpt_kv8_sinks", tier="cache", needs=["gpt_oss_20b"],
        title="APC checkpoint tier x 8-bit KV on gpt-oss: sinks drop the "
              "width to fp16",
        config={"server": {"cache": {"enabled": True}},
                "profiles": {"p": {"sampling": {"temperature": 0.0},
                                   "load": {"kv_bits": 8}}},
                "models": {"m": _model_entry(reg.find("gpt_oss_20b") or "",
                                             profile="p")}},
        targets=[ReqTarget("warm", "m", prompts=[
            replace(P.p_capital(), max_tokens=harmony_budget)])],
        post=[pc_kv_engagement("m", verdict="dropped", auto=True),
              pc_ckpt_reuse("m", replace(P.p_long_ctx_needle("CKPTSINKS8"),
                                         max_tokens=harmony_budget))],
        notes="the dropped verdict names the sinks; before the decline the "
              "first quantized step raised"))

    # kv_bits with no scheme on a GDN hybrid: the per-model pick is kvarn,
    # which the checkpoint tier stores. Affine there turns the tier off.
    add(Scenario(
        key="cache_ckpt_kv_auto", tier="cache", needs=["qwen35_9b_q4"],
        title="APC checkpoint tier x 8-bit KV, scheme left to the per-model "
              "pick (Qwen3.5 GDN hybrid)",
        config={"server": {"cache": {"enabled": True}},
                # Thinking would spend the short recall budget.
                "profiles": {"p": {"sampling": {"temperature": 0.0},
                                   "chat_template_kwargs":
                                       {"enable_thinking": False},
                                   "load": {"kv_bits": 8}}},
                "models": {"m": _model_entry(reg.find("qwen35_9b_q4") or "",
                                             profile="p")}},
        targets=[ReqTarget("warm_recall", "m",
                           prompts=[P.p_long_ctx_needle("TEALAUTOKV8")])],
        post=[pc_kv_engagement("m", verdict="partial", scheme="kvarn",
                               auto=True),
              pc_ckpt_reuse("m", P.p_long_ctx_needle("CKPTAUTOKV8"))],
        notes="the pick names kvarn in kv_quant.auto, the first request "
              "stores checkpoint records, and the resend adopts one "
              "byte-identically"))

    disk_dir_kv = os.path.join(tmpdir, "apc_disk_kv8")
    add(Scenario(
        key="cache_disk_kv8", tier="cache", needs=["qwen3_0_6b_q8"],
        title="Combination: SSD disk cache x 8-bit quantized KV",
        config={"server": {"cache": {"enabled": True,
                                     "disk": {"path": disk_dir_kv, "max_gb": 2}}},
                "profiles": {"p": {"sampling": {"temperature": 0.0},
                                  "load": {"kv_bits": 8, "kv_group_size": 64}}},
                "models": {"m": _model_entry(qwen8 or "", profile="p")}},
        targets=[ReqTarget("warm_recall", "m",
                           prompts=[P.p_long_ctx_needle("TEALKV8RUN")])],
        post=[pc_cache_reuse("m", P.p_long_ctx_needle("CACHEDNEEDLE9"),
                             require_exercised=False,
                             # qwen3 spends the budget thinking, so
                             # compare real content
                             chat_kwargs={"chat_template_kwargs":
                                          {"enable_thinking": False}}),
              pc_disk_cache_created(disk_dir_kv)],
        notes="quantized-KV + disk-cache co-enabled: mlx-vlm bypasses APC under a "
              "QuantizedKVCache, so this asserts graceful degradation (no crash, no "
              "corruption, disk tier created), not cache reuse"))

    # kvarn stores 128-token records, so a dense model routes to the exact
    # tier and the disk store carries the records themselves: the resend
    # must adopt (a counter moves), not only survive.
    disk_dir_kvarn = os.path.join(tmpdir, "apc_disk_kvarn6")
    add(Scenario(
        key="cache_disk_kvarn6", tier="cache", needs=["qwen3_0_6b_q8"],
        title="Combination: SSD disk cache x 6-bit kvarn KV",
        config={"server": {"cache": {"enabled": True,
                                     "disk": {"path": disk_dir_kvarn, "max_gb": 2}}},
                "profiles": {"p": {"sampling": {"temperature": 0.0},
                                  "load": {"kv_quant_scheme": "kvarn",
                                           "kv_bits": 6,
                                           "kv_tail_tokens": 1024}}},
                "models": {"m": _model_entry(qwen8 or "", profile="p")}},
        targets=[ReqTarget("warm_recall", "m",
                           prompts=[P.p_long_ctx_needle("TEALKVARNRUN")])],
        post=[pc_cache_reuse("m", P.p_long_ctx_needle("CACHEDKVARN6"),
                             chat_kwargs={"chat_template_kwargs":
                                          {"enable_thinking": False}}),
              pc_disk_cache_created(disk_dir_kvarn),
              pc_kv_engagement("m", verdict="full", scheme="kvarn")],
        notes="kvarn records under the exact tier with the disk store: the "
              "resend is byte-identical, a cache counter advances, the disk "
              "tier is created, and the policy reports kvarn engaged"))

    # residency: LRU eviction + idle TTL
    if qwen4 and qwen8 and lru_small:
        # budget so exactly the two smallest fit -> the third forces an eviction
        sizes = [os.path.getsize(p) for p in (qwen4, qwen8, lru_small)]
        budget_gb = round((sum(sorted(sizes)[:2]) + 64 * 1024**2) / 1024**3, 3)
        add(Scenario(
            key="residency_lru", tier="residency",
            needs=["qwen3_0_6b_q4", "qwen3_0_6b_q8"] + lru_needs,
            title="Multi-model LRU eviction under a tight weight-byte budget",
            serve_args=["--budget-gb", str(budget_gb)],
            config={"models": {
                "q8": _model_entry(qwen8, pin=True),
                "q4": _model_entry(qwen4),
                "third": _model_entry(lru_small)}},
            targets=[ReqTarget("touch_q8", "q8", prompts=[P.p_capital()]),
                     ReqTarget("touch_q4", "q4", prompts=[P.p_capital()]),
                     ReqTarget("touch_third", "third", prompts=[P.p_capital()])],
            post=[pc_residency_budget("q8", max_resident=2),
                  pc_models_exactly({"q8", "q4", "third"})],
            notes="pinned q8 stays resident; budget forces LRU eviction of a third"))

    if qwen4 and lru_small:
        add(Scenario(
            key="residency_ttl", tier="residency",
            needs=["qwen3_0_6b_q4"] + lru_needs,
            title="Idle-TTL reaper unloads a non-pinned model, keeps the pinned one",
            env={"MLX_VLM_RESIDENT_TTL_TICK": "1"},
            config={"server": {"defaults": {"ttl_s": 4}},
                    "models": {"keep": _model_entry(qwen4, pin=True),
                              "drop": _model_entry(lru_small)}},
            targets=[ReqTarget("touch_keep", "keep", prompts=[P.p_capital()])],
            post=[pc_ttl_reaped("drop", "keep", "drop", ttl_s=4, wait_s=20)],
            notes="fast clock (ttl=4s, tick=1s): non-pinned idle model is reaped"))

    # template: chat_template override
    tmpl_path = os.path.join(tmpdir, "custom_template.jinja")
    add(Scenario(
        key="chat_template_config", tier="template", needs=judged_needs,
        title="Config chat_template override + distinct-template resident fork",
        config={
            "profiles": {"tmpl": {"chat_template": _SIMPLE_TEMPLATE}},
            "models": {"plain": _model_entry(judged),
                      "templated": _model_entry(judged, profile="tmpl")}},
        targets=[ReqTarget("plain", "plain", prompts=[P.p_capital()]),
                 ReqTarget("templated", "templated", prompts=[P.p_capital()])],
        post=[_pc_two_resident_entries_same_path(judged)],
        notes="same GGUF under two templates => two resident entries; both coherent"))

    add(Scenario(
        key="chat_template_cli", tier="template", needs=judged_needs,
        title="Single-model --chat-template flag",
        serve_args=[judged, "--chat-template", _make_template_file(tmpl_path)],
        targets=[ReqTarget("default", "", prompts=[P.p_capital(), P.p_instruct()])],
        notes="the CLI override rides the same overrides slot and stays coherent"))

    # endpoints: unload / reload / metrics / cache reset
    add(Scenario(
        key="endpoints", tier="endpoints", needs=judged_needs,
        title="Operational endpoints: unload(one+all), reload, metrics, cache reset",
        config={"server": {"cache": {"enabled": True}},
                "models": {"m": _model_entry(judged)}},
        targets=[ReqTarget("warm", "m", prompts=[P.p_capital()], stream=True)],
        post=[pc_metrics_resident_shape(),
              pc_cache_reset(),
              pc_unload_then_reload("m"),
              pc_reload_endpoint()],
        notes="also exercises the SSE streaming path on the warm-up request"))

    # negative: HF gate refuses a stray non-GGUF id
    add(Scenario(
        key="hf_gate", tier="negative", needs=["qwen3_0_6b_q4"],
        title="HF-download gate refuses a stray non-GGUF id (offline)",
        config={"server": {"hf_cache": False},
                "models": {"m": _model_entry(qwen4 or "")}},
        targets=[ReqTarget("ok", "m", prompts=[P.p_capital()])],
        post=[pc_hf_gate("mlx-community/Qwen2.5-7B-Instruct-4bit"),
              pc_models_exactly({"m"})],
        notes="no network; an unconfigured repo id is refused, never downloaded"))

    # discovery: --models-dir header scan
    if qwen4 and lru_small:
        disc_dir = _make_discovery_dir(os.path.join(tmpdir, "discover"),
                                       [qwen4, lru_small])
        add(Scenario(
            key="discovery", tier="discovery",
            needs=["qwen3_0_6b_q4"] + lru_needs,
            title="Discovery mode (--models-dir) serves header-derived ids",
            serve_args=["--models-dir", disc_dir, "--recursive"],
            targets=[ReqTarget("first", "__first__", prompts=[P.p_capital()])],
            post=[pc_metrics_resident_shape()],
            notes="a curated dir is scanned; the first derived id serves coherently"))

    # vlm: image description
    if vlm_paths and image_path:
        add(Scenario(
            key="vlm_image", tier="vlm", needs=vlm_needs,
            title=f"VLM: {vlm_needs[0]} + mmproj describes an image",
            serve_args=[vlm_paths[0], "--mmproj", vlm_paths[1]],
            targets=[ReqTarget("describe", "", prompts=[P.p_vlm_describe()],
                               image_handle=image_path)],
            notes="vision load/serve path under the harness; judge rates the caption"))

    # vlm: DeepSeek-V4-Flash-Vision-Exp image blocks (single-row, whole-block
    # prefill, media ids past the vocab) through the served OpenAI images API
    if dsv4_paths and image_path:
        add(Scenario(
            key="vlm_image_dsv4", tier="vlm", needs=dsv4_needs,
            title=f"VLM: {dsv4_needs[0]} + deepseek4v mmproj describes an image",
            serve_args=[dsv4_paths[0], "--mmproj", dsv4_paths[1]],
            targets=[ReqTarget("describe", "", prompts=[P.p_vlm_describe()],
                               image_handle=image_path)],
            notes="expanded image block ids and the span-aware chunker under "
                  "the harness; judge rates the caption"))

    # vlm: DeepSeek-V4.1-Flash image blocks (reading order, causal, chunkable)
    # on a streamed 246 GB text tower
    if dsv41_paths and image_path:
        add(Scenario(
            key="vlm_image_dsv41", tier="vlm", needs=dsv41_needs,
            title=f"VLM: {dsv41_needs[0]} + deepseek4-vision mmproj "
                  "describes an image",
            serve_args=[dsv41_paths[0], "--mmproj", dsv41_paths[1],
                        "--stream-experts"],
            targets=[ReqTarget("describe", "", prompts=[P.p_vlm_describe()],
                               image_handle=image_path)],
            notes="the fused-row mmproj and the reading-order image block "
                  "over streamed experts and engram tables; judge rates the "
                  "caption"))

    # mtp: speculative + lossless-greedy vs base
    if mtp_paths:
        target, assistant = mtp_paths
        add(Scenario(
            key="mtp_speculative", tier="mtp", needs=mtp_needs,
            title=f"MTP: {mtp_needs[0]} + assistant drafter (speculative) "
                  "stays coherent",
            config={"models": {"spec": _model_entry(
                target, draft_gguf=assistant, speculative=True)}},
            targets=[ReqTarget("spec", "spec",
                               prompts=[P.p_capital(), P.p_instruct(), P.p_long_gen()])],
            notes="assistant-shape MTP may be untested - surface any surprise"))
        add(Scenario(
            key="mtp_lossless", tier="mtp", needs=mtp_needs,
            title="MTP lossless-greedy: speculative output == base output",
            config={"models": {
                "spec": _model_entry(target, draft_gguf=assistant, speculative=True),
                "base": _model_entry(target)}},
            targets=[],     # the comparison is the post-check
            post=[_pc_mtp_lossless("spec", "base")],
            notes="greedy spec vs greedy base, token-for-token; mismatch is a finding"))

    # mtp x kv-bits: native-MTP hybrid under quantized target KV.
    # Greedy equality crosses the B=1 spec packing and the batch-built
    # cache. Engagement asserts partial when idle, dropped when batched.
    # The scheme is named: on this hybrid the per-model pick is kvarn,
    # which mtp_kvarn6 covers.
    if native_mtp:
        add(Scenario(
            key="mtp_kv8", tier="mtp", needs=native_needs,
            title=f"MTP x kv8: {native_needs[0]} native MTP, quantized target KV",
            config={
                "profiles": {"p": {"sampling": {"temperature": 0.0},
                                   "load": {"kv_bits": 8,
                                            "kv_group_size": 64,
                                            "kv_quant_scheme": "uniform"}}},
                "models": {
                    "spec": _model_entry(native_mtp, native_mtp=True, profile="p"),
                    "base": _model_entry(native_mtp, profile="p")}},
            targets=[ReqTarget("recall", "spec",
                               prompts=[P.p_long_ctx_needle("MAROONMTP88")])],
            post=[_pc_mtp_lossless(
                      "spec", "base",
                      # thinking on returns empty content and the
                      # compare would pass vacuously
                      chat_kwargs={"chat_template_kwargs":
                                   {"enable_thinking": False}}),
                  pc_kv_engagement("spec", verdict="partial",
                                   verdict_batched="dropped")],
            notes="issue #104 follow-on: the MTP arm's kv path was the "
                  "reporter's second symptom; the needle exercises the "
                  "flash arm through the spec prefill"))
        # The same crossing under kvarn: B=1 spec rounds trim kvarn
        # records (frontier groups reopen from their codes), and the
        # batched arm keeps kvarn rows too (per-row ends, mlx-kquant
        # 0.4.9 or later). The runner sends one request at a time, so
        # mid-generation admission is not covered here; the serve stress
        # runner under a kvarn boot is the place for that.
        add(Scenario(
            key="mtp_kvarn6", tier="mtp", needs=native_needs,
            title=f"MTP x kvarn6: {native_needs[0]} native MTP, kvarn target KV",
            config={
                "profiles": {"p": {"sampling": {"temperature": 0.0},
                                   "load": {"kv_quant_scheme": "kvarn",
                                            "kv_bits": 6,
                                            "kv_tail_tokens": 1024}}},
                "models": {
                    "spec": _model_entry(native_mtp, native_mtp=True, profile="p"),
                    "base": _model_entry(native_mtp, profile="p")}},
            targets=[ReqTarget("recall", "spec",
                               prompts=[P.p_long_ctx_needle("CORALKVARN61")])],
            post=[_pc_mtp_lossless(
                      "spec", "base",
                      chat_kwargs={"chat_template_kwargs":
                                   {"enable_thinking": False}}),
                  pc_kv_engagement("spec", verdict="partial",
                                   verdict_batched="partial", scheme="kvarn")],
            notes="greedy spec vs greedy base under kvarn records; the "
                  "rollback path trims records instead of raw K/V"))

        # Logprobs from the verify logits, at the 100 cap, named by id.
        add(Scenario(
            key="mtp_logprobs", tier="mtp", needs=native_needs,
            title=f"MTP logprobs: {native_needs[0]} native MTP, top 50, token ids",
            env={"TOP_LOGPROBS_K": "100"},
            config={"models": {"spec": _model_entry(native_mtp, native_mtp=True)}},
            targets=[],
            post=[_pc_logprob_ids("spec", 50)],
            notes="every token carries an entry and 50 alternatives, each "
                  "named token_id:N"))

    # stream: an over-RAM MoE with `stream: experts`
    stream_h, stream_path, _why = streaming_pick(reg)
    if stream_path:
        add(Scenario(
            key="stream_experts", tier="stream", needs=[stream_h],
            title=f"Streaming experts: {stream_h} over RAM, arena under the ceiling",
            config={"server": {"cache": {"enabled": True}},
                    "models": {"m": _model_entry(stream_path, stream="experts",
                                                 overrides={"thinking": False})}},
            request_timeout=1800.0,
            targets=[ReqTarget("sse", "m", prompts=[P.p_capital(), P.p_math(),
                                                    P.p_multiturn()], stream=True),
                     ReqTarget("plain", "m", prompts=[P.p_instruct(), P.p_count()])],
            post=[pc_stream_engaged("m"),
                  pc_governor_calm(),
                  pc_log_count("[stream] memory budget:", 1, "stream_budget_logged"),
                  pc_log_count("RowShedError", 0, "no_row_shed"),
                  pc_log_count("shed under memory pressure", 0, "no_pressure_shed")],
            notes="short prompts on a streamed MoE; the arena, KV room and governor "
                  "band are read from /v1/metrics after the prompts; issue #49"))

        # stream x kv8: a quantized KV cache under the streamed expert path
        kv_note = streaming_kv_quant_note(stream_path)
        if not kv_note:
            add(Scenario(
                key="stream_kv8", tier="stream", needs=[stream_h],
                title=f"Streaming x kv8: {stream_h} with a quantized KV cache - needle recall",
                config={"profiles": {"p": {"sampling": {"temperature": 0.0},
                                           "load": {"kv_bits": 8, "kv_group_size": 64,
                                                    "quantized_kv_start": 0}}},
                        "models": {"m": _model_entry(stream_path, stream="experts", profile="p",
                                                     overrides={"thinking": False})}},
                request_timeout=1800.0,
                targets=[ReqTarget("recall", "m", prompts=[
                    P.p_long_ctx_needle("CORALSTREAM55", filler_paras=6)])],
                post=[pc_stream_engaged("m"),
                      pc_kv_engagement("m", verdict="full"),
                      pc_governor_calm(),
                      pc_log_count("RowShedError", 0, "no_row_shed")],
                notes="the kv8 arm on a streamed model; the anchor fails on corruption"))

        # stream x APC disk tier: a resend adopts the cache on a streamed model
        stream_disk = os.path.join(tmpdir, "stream_apc_disk")
        add(Scenario(
            key="stream_apc_disk", tier="stream", needs=[stream_h],
            title=f"Streaming x APC disk tier: {stream_h} resends a prompt through the cache",
            config={"server": {"cache": {"enabled": True,
                                         "disk": {"path": stream_disk, "max_gb": 4}}},
                    "models": {"m": _model_entry(stream_path, stream="experts",
                                                 overrides={"thinking": False})}},
            request_timeout=1800.0,
            targets=[ReqTarget("warm", "m", prompts=[P.p_capital()])],
            post=[pc_apc_enabled(True),
                  pc_cache_reuse("m", replace(
                      P.p_long_ctx_needle("AMBERSTREAM21", filler_paras=6), max_tokens=16)),
                  pc_disk_cache_created(stream_disk),
                  pc_stream_engaged("m"),
                  pc_governor_calm()],
            notes="the second send must adopt the cache and stay byte-identical"))

    # stream x speculative: a streaming model with an MTP head or a sibling drafter
    spec_h, spec_path, spec_draft, _why = streaming_mtp_pick(reg)
    if spec_path:
        entry = _model_entry(spec_path, stream="experts", speculative=True,
                             overrides={"thinking": False})
        if spec_draft:
            entry["draft_gguf"] = spec_draft
        add(Scenario(
            key="stream_spec", tier="stream", needs=[spec_h],
            title=f"Streaming x speculative: {spec_h} with "
                  f"{'a sibling drafter' if spec_draft else 'its MTP head'}",
            config={"server": {"cache": {"enabled": True}}, "models": {"m": entry}},
            request_timeout=1800.0,
            targets=[ReqTarget("spec", "m", prompts=[P.p_capital(), P.p_instruct()])],
            post=[pc_stream_engaged("m"),
                  pc_log_count("[mtp] drafter:", 1, "mtp_drafter_built"),
                  pc_governor_calm(),
                  pc_log_count("RowShedError", 0, "no_row_shed")],
            notes="verify rows read experts through the arena; the drafter must build once"))

    return out


def streaming_pick(reg) -> tuple:
    """``(handle, path, note)``: the first `streaming` role model on disk that
    the fit planner says streams on this box. An unreadable working set (no
    Metal) counts as unknown and keeps the model. ``note`` says why the pick
    is empty."""
    notes = []
    for group in reg.role_groups("streaming"):
        handle = group[0]
        path = reg.find(handle)
        if not path:
            continue
        try:
            from gmlx.stream import plan
            _model, box = plan.plan_path(path)
        except Exception as e:                  # noqa: BLE001
            notes.append(f"{handle}: plan failed ({type(e).__name__}: {e})")
            continue
        verdict = getattr(box, "verdict", None)
        if verdict in ("streams", None):
            return handle, path, ""
        notes.append(f"{handle}: verdict {verdict} on this box")
    return "", "", "; ".join(notes) or "no streaming-role model on disk"


def streaming_kv_quant_note(path: str) -> str:
    """Why a `kv_bits` profile cannot engage on this streaming model, or
    empty. The mlx-lm MLA attention (GGUF arch deepseek2: DeepSeek-V3,
    Kimi-K2) reads the latent cache by matmul; the serve kv policy drops
    such a profile to fp16, so the kv8 arm has nothing to verify."""
    try:
        from gmlx.stream import plan

        arch = plan.model_plan(plan.scan_path(path)).arch
    except Exception as e:  # noqa: BLE001
        return f"header not readable: {e}"
    if arch == "deepseek2":
        return "MLA attention reads the latent cache directly; kv_bits drops to fp16"
    return ""


def streaming_mtp_pick(reg) -> tuple:
    """``(handle, path, draft_gguf, note)``: the first `streaming` role model
    that streams on this box and carries an MTP head or a sibling drafter.
    ``draft_gguf`` is empty for a native head."""
    notes = []
    for group in reg.role_groups("streaming"):
        handle = group[0]
        path = reg.find(handle)
        if not path:
            continue
        try:
            from gmlx.load.discovery import find_mtp_companion, header_meta
            from gmlx.stream import plan
            _model, box = plan.plan_path(path)
            verdict = getattr(box, "verdict", None)
            if verdict not in ("streams", None):
                notes.append(f"{handle}: verdict {verdict} on this box")
                continue
            if (header_meta(path) or {}).get("mtp"):
                return handle, path, "", ""
            drafter = find_mtp_companion(path)
            if drafter:
                return handle, path, drafter, ""
            notes.append(f"{handle}: no MTP head and no sibling drafter")
        except Exception as e:                  # noqa: BLE001
            notes.append(f"{handle}: {type(e).__name__}: {e}")
    return "", "", "", "; ".join(notes) or "no streaming-role model on disk"


# scenario-specific post-checks that need two requests
def _pc_two_resident_entries_same_path(path: str) -> Callable:
    def _check(client):
        # touch both ids, then assert the pool has two entries backing one path
        client.chat("plain", P.p_capital().messages, max_tokens=8, temperature=0.0)
        client.chat("templated", P.p_capital().messages, max_tokens=8, temperature=0.0)
        res = _resident(client)
        same_path = [e for e in res
                     if os.path.abspath(e.get("model_path", "")) == os.path.abspath(path)]
        ok = len(same_path) >= 2
        return [CheckResult("template_forks_entry", ok,
                            f"{len(same_path)} resident entries for the GGUF "
                            f"(expect >=2: distinct chat templates)")]
    return _check


def _pc_mtp_lossless(spec_id: str, base_id: str, *, chat_kwargs=None) -> Callable:
    extra = dict(chat_kwargs or {})

    def _check(client):
        out = []
        for pr in (P.p_capital(), P.p_instruct(), P.p_count()):
            _, b_spec = client.chat(spec_id, pr.messages, max_tokens=pr.max_tokens,
                                    temperature=0.0, **extra)
            _, b_base = client.chat(base_id, pr.messages, max_tokens=pr.max_tokens,
                                    temperature=0.0, **extra)
            t_spec = checks.extract_chat_text(b_spec) if isinstance(b_spec, dict) else None
            t_base = checks.extract_chat_text(b_base) if isinstance(b_base, dict) else None
            out.append(CheckResult(f"lossless[{pr.key}]", bool(t_base) and t_spec == t_base,
                                   "identical" if t_spec == t_base
                                   else f"DIVERGED spec={str(t_spec)[:60]!r} "
                                        f"base={str(t_base)[:60]!r}"))
        # The compare is meaningful only if base loaded without a
        # drafter. The "[mtp] drafter:" INFO line logs once per
        # speculative build, so the log must carry exactly one.
        n_mtp = _count_in_log(getattr(client, "log_path", None),
                              "[mtp] drafter:")
        out.append(CheckResult(
            "provenance:base_is_non_spec", n_mtp == 1,
            f"{n_mtp} MTP target build(s) (expect 1: only {spec_id!r}, not {base_id!r})"))
        return out
    return _check


def _pc_logprob_ids(model_id: str, top: int) -> Callable:
    import re

    named = re.compile(r"token_id:\d+")

    def _check(client):
        pr = P.p_capital()
        st, body = client.chat(
            model_id, pr.messages, max_tokens=24, temperature=0.0,
            logprobs=True, top_logprobs=top, return_tokens_as_token_ids=True,
            chat_template_kwargs={"enable_thinking": False})
        if st != 200 or not isinstance(body, dict):
            return [CheckResult("logprobs:status", False, f"{st} {str(body)[:200]}")]
        content = ((body["choices"][0].get("logprobs") or {}).get("content")) or []
        n = (body.get("usage") or {}).get("completion_tokens")
        bad = [e for e in content
               if not named.fullmatch(e.get("token", ""))
               or not e.get("logprob", 1.0) <= 0.0
               or len(e.get("top_logprobs") or []) != top
               or not all(named.fullmatch(t.get("token", ""))
                          for t in e["top_logprobs"])]
        return [
            CheckResult("logprobs:one_per_token", bool(content) and len(content) == n,
                        f"{len(content)} entries, {n} completion tokens"),
            CheckResult("logprobs:token_ids", not bad,
                        "every entry named by id" if not bad
                        else f"{len(bad)} bad entries, first {str(bad[0])[:160]}"),
        ]
    return _check


def _count_in_log(log_path, needle) -> int:
    """Occurrences of ``needle`` in the live server log (builds print to it as they
    happen). -1 if the log isn't readable, so the guard fails loud rather than green."""
    if not log_path:
        return -1
    try:
        with open(log_path) as f:
            return f.read().count(needle)
    except OSError:
        return -1


# fixtures written to the temp dir
_SIMPLE_TEMPLATE = (
    "{% for m in messages %}<|{{ m.role }}|>\n{{ m.content }}\n{% endfor %}"
    "<|assistant|>\n")


def _make_template_file(path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(_SIMPLE_TEMPLATE)
    return path


def _make_discovery_dir(path: str, ggufs: list) -> str:
    """A curated discovery dir: symlink a couple of small GGUFs so --models-dir
    scans a controlled set (not the user's whole library)."""
    os.makedirs(path, exist_ok=True)
    for g in ggufs:
        if not g:
            continue
        link = os.path.join(path, os.path.basename(g))
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(g), link)
    return path


ALL_TIERS = ("core", "kv", "cache", "residency", "template", "endpoints",
             "negative", "discovery", "vlm", "mtp", "stream")
