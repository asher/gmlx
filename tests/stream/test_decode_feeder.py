#!/usr/bin/env python3
"""Decode feeder (``gmlx.stream.decode_feeder``): arena residency bookkeeping -
adopt-on-miss, popularity-driven eviction that never touches a slot the
current call routes to, overflow fallback, weight-swap restore - plus the
offload wrapper's decode-feeder branch. Pure CPU: ``arena_alloc`` is faked
with numpy buffers and the "GGUF" is a temp file of known bytes, so the
tests exercise every byte movement without Metal or a real model."""

from __future__ import annotations

import gc
import threading
import weakref
from contextlib import contextmanager

import numpy as np
import pytest
import mlx.core as mx
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU

import gmlx.stream.budget
import gmlx.memory.kernel
from gmlx.load.loader import _resolve_feeder_defaults
from gmlx.stream.budget import _decode_arena_bytes
from gmlx.stream.expert_streaming import install_expert_streaming

_KINDS = ("gate", "up", "down")
_E = 4  # experts per layer
_STRIDE = {"gate": 64, "up": 64, "down": 48}  # bytes per expert slice


class _Proj:
    def __init__(self, w):
        self.weight = w
        self.bias = None


class _Mod:
    pass


def _expert_bytes(li: int, kind: str, e: int) -> bytes:
    k = _KINDS.index(kind)
    start = li * 1000 + k * 300 + e * 17
    return bytes((start + i) % 251 for i in range(_STRIDE[kind]))


def _make_fixture(tmp_path, n_layers=2, down_scale=None, fused=False):
    """Temp 'GGUF' + offsets map + fake modules whose weights are numpy
    copies of the file bytes (so the zero-copy verification passes).
    ``down_scale`` is an (attribute, value) weight scale for each down
    stack. ``fused`` stores each layer's gate and up as one gate_up range,
    each expert's gate bytes then its up bytes, as Gemma 4 files do; the
    modules still hold separate gate and up stacks, as the loader's split
    leaves them."""
    blob = bytearray()
    offsets: dict[int, list] = {}
    modules: dict[int, list] = {}
    for li in range(n_layers):
        mod = _Mod()
        offsets[li] = []
        if fused:
            off = len(blob)
            blob += b"".join(_expert_bytes(li, "gate", e)
                             + _expert_bytes(li, "up", e) for e in range(_E))
            offsets[li].append(("PATH", off, len(blob) - off, _E, "gate_up"))
        for kind in _KINDS:
            stack = b"".join(_expert_bytes(li, kind, e) for e in range(_E))
            if not fused or kind == "down":
                off = len(blob)
                blob += stack
                offsets[li].append(("PATH", off, len(stack), _E, kind))
            w = np.frombuffer(stack, dtype=np.uint8).reshape(
                (_E, 2, _STRIDE[kind] // 2)).copy()
            setattr(mod, f"{kind}_proj", _Proj(w))
        if down_scale is not None:
            setattr(mod.down_proj, *down_scale)
        modules[li] = [mod]
    path = tmp_path / "fake.gguf"
    path.write_bytes(bytes(blob))
    offsets = {
        li: [(str(path),) + r[1:] for r in ranges]
        for li, ranges in offsets.items()
    }
    return offsets, modules


def _fake_arena_alloc(shape):
    buf = np.zeros(shape[0], dtype=np.uint8)
    return buf, memoryview(buf)


def _make_feeder(monkeypatch, tmp_path, slots_per_layer=2, n_layers=2,
                 pressure=False, fast_disk="off", lend_bytes=0,
                 ring_share=0, down_scale=None, fused=False):
    import mlx_kquant as kq
    from gmlx.stream.decode_feeder import DecodeFeeder

    monkeypatch.setattr(kq, "arena_alloc", _fake_arena_alloc, raising=False)
    # The drive probe reads through read_range, so on "auto" its reads land
    # in whatever accounting a test has patched in, and the rate a tmp_path
    # fixture measures is meaningless anyway. Tests that want the fast
    # recipe ask for it by name.
    monkeypatch.setenv("GMLX_DECODE_FAST_DISK", fast_disk)
    # Residency defaults on for streamed runs; the fake numpy arena has no
    # Metal buffer to insert, so keep it off here.
    monkeypatch.setenv("GMLX_GPU_RESIDENT", "0")
    offsets, modules = _make_fixture(tmp_path, n_layers, down_scale, fused)
    per_expert = sum(_STRIDE.values())
    feeder = DecodeFeeder(
        offsets, modules, arena_bytes=slots_per_layer * per_expert * n_layers,
        lend_bytes=lend_bytes, ring_share=ring_share,
    )
    if not pressure:
        # Keep residency tests deterministic: never read the host's real
        # memory-pressure level.
        feeder._pressure_on = False
    return feeder, modules


def _arena_slot(feeder, li, kind, slot):
    view = feeder._views[(li, kind)]
    return bytes(view[slot].reshape(-1))


def test_a_biased_expert_stack_is_named_in_the_refusal(monkeypatch,
                                                       tmp_path):
    import mlx_kquant as kq
    from gmlx.stream.decode_feeder import DecodeFeeder

    monkeypatch.setattr(kq, "arena_alloc", _fake_arena_alloc, raising=False)
    offsets, modules = _make_fixture(tmp_path, 2)
    for mods in modules.values():
        mods[0].down_proj.bias = np.zeros((_E, 4), np.float32)
    with pytest.raises(RuntimeError, match=r"expert stacks with a bias \(2 layers\)"):
        DecodeFeeder(offsets, modules, arena_bytes=1 << 20)


@pytest.mark.parametrize("aligned", ["1", "0"])
def test_a_fused_gate_up_layer_stages_each_half(monkeypatch, tmp_path,
                                                aligned):
    monkeypatch.setenv("GMLX_DECODE_ALIGNED_READS", aligned)
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=3,
                             fused=True)
    ids = np.array([[0, 3]], dtype=np.uint32)
    slots = feeder.stage(1, ids)
    for e, s in zip((0, 3), slots.reshape(-1)):
        for kind in _KINDS:
            assert _arena_slot(feeder, 1, kind, int(s)) == _expert_bytes(1, kind, e)
        feeder._verify_slot(1, e, int(s), "test")
    assert feeder.stage(1, ids).tolist() == slots.tolist()
    assert feeder._hits == 2


def test_stage_adopts_misses_and_hits_after(monkeypatch, tmp_path):
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    ids = np.array([[0, 2]], dtype=np.uint32)
    slots = feeder.stage(0, ids)
    assert slots.shape == ids.shape and slots.dtype == np.uint32
    for e, s in zip((0, 2), slots.reshape(-1)):
        for kind in _KINDS:
            assert _arena_slot(feeder, 0, kind, int(s)) == _expert_bytes(0, kind, e)
    assert feeder._hits == 0 and feeder._lookups == 2

    again = feeder.stage(0, ids)
    assert np.array_equal(again, slots)
    assert feeder._hits == 2  # second pass is all arena hits


def test_eviction_prefers_cold_experts_and_spares_routed(monkeypatch, tmp_path):
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.stage(0, np.array([0, 1]))
    feeder.stage(0, np.array([0]))  # expert 0 now more popular than 1
    slots = feeder.stage(0, np.array([0, 2]))  # miss on 2; 0 is routed
    assert feeder._slot_of[0][1] == -1  # cold expert 1 evicted
    assert feeder._slot_of[0][0] >= 0  # popular + routed expert survives
    s2 = int(slots.reshape(-1)[1])
    for kind in _KINDS:
        assert _arena_slot(feeder, 0, kind, s2) == _expert_bytes(0, kind, 2)


def test_stage_overflow_returns_none(monkeypatch, tmp_path):
    feeder, _ = _make_feeder(monkeypatch, tmp_path)  # 2 slots per layer
    assert feeder.stage(0, np.array([0, 1, 2])) is None  # 3 distinct > 2 slots
    feeder.stage(0, np.array([0, 1]))
    # Full arena, both residents routed by the same call that misses.
    assert feeder.stage(0, np.array([0, 1, 3])) is None
    # State stayed consistent: the residents still serve hits.
    assert feeder._slot_of[0][0] >= 0 and feeder._slot_of[0][1] >= 0


def test_layers_are_independent(monkeypatch, tmp_path):
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.stage(0, np.array([3]))
    slots = feeder.stage(1, np.array([3]))
    s = int(slots.reshape(-1)[0])
    for kind in _KINDS:
        assert _arena_slot(feeder, 1, kind, s) == _expert_bytes(1, kind, 3)
    assert feeder._slot_of[0][3] >= 0 and feeder._slot_of[1][3] >= 0


@pytest.mark.parametrize("name", ["out_scale", "post_scale"])
def test_arena_refuses_a_scale_per_expert(name, monkeypatch, tmp_path):
    """The arena calls a stack with slot ids, so a scale per expert, in the
    kernel or in the wrapper, would be read at the wrong expert."""
    one = np.full((1,), 0.5, np.float32)
    _make_feeder(monkeypatch, tmp_path, down_scale=(name, one))
    per = np.full((_E, 1), 0.5, np.float32)
    with pytest.raises(NotImplementedError, match="per-expert"):
        _make_feeder(monkeypatch, tmp_path, down_scale=(name, per))


def test_swapped_installs_views_and_restores(monkeypatch, tmp_path):
    feeder, modules = _make_feeder(monkeypatch, tmp_path)
    mod = modules[0][0]
    orig = {k: getattr(mod, f"{k}_proj").weight for k in _KINDS}
    with feeder.swapped(0):
        for kind in _KINDS:
            assert getattr(mod, f"{kind}_proj").weight is feeder._views[(0, kind)]
    for kind in _KINDS:
        assert getattr(mod, f"{kind}_proj").weight is orig[kind]


def _pressure_setup(monkeypatch, level, *, cooldown=1000, regrow_polls=2):
    """Poll every stage call against a mutable fake level; ``cooldown``
    high by default so a sustained level takes exactly one step."""
    import gmlx.stream.decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PRESSURE_POLL_EVERY", 1)
    monkeypatch.setattr(dfm, "_PRESSURE_COOLDOWN_POLLS", cooldown)
    monkeypatch.setattr(dfm, "_REGROW_NORMAL_POLLS", regrow_polls)
    monkeypatch.setattr(dfm, "_pressure_level", lambda: level["v"])
    # No governor headroom unless a test scripts one, not the host's.
    import gmlx.stream.budget as budget

    monkeypatch.setattr(budget, "governor_headroom_bytes", lambda: None)


def test_pressure_shrink_keeps_hot_experts(monkeypatch, tmp_path):
    """A warning-level poll steps the target down one _PRESSURE_STEP_FRAC via
    gmlx.memory.policy; each layer reallocates at its own stage call, carrying
    its most popular residents byte-for-byte and dropping the coldest."""
    level = {"v": 1}
    _pressure_setup(monkeypatch, level)
    feeder, _ = _make_feeder(
        monkeypatch, tmp_path, slots_per_layer=4, pressure=True)
    feeder.stage(0, np.array([0, 1, 2, 3]))
    feeder.stage(0, np.array([0, 1]))  # 0 and 1 now hotter than 2 and 3
    feeder.stage(1, np.array([2]))
    assert feeder._slots[0] == 4
    before = feeder.arena_bytes

    level["v"] = 2
    slots = feeder.stage(0, np.array([0, 1]))
    assert feeder._pressure_steps == 1
    assert feeder._slots[0] == 3  # 4 * (1 - 0.25)
    assert feeder._slot_of[0][3] == -1  # coldest dropped
    assert feeder._slot_of[0][2] >= 0
    for e, s in zip((0, 1), slots.reshape(-1)):
        for kind in _KINDS:
            assert _arena_slot(feeder, 0, kind, int(s)) == \
                _expert_bytes(0, kind, e)
    # The survivors were copies, not re-reads: the stage call was all hits.
    assert feeder._hits == 4
    # Layer 1 converges to the same target at its own stage call; a
    # sustained warning takes no second step inside the cooldown.
    feeder.stage(1, np.array([2]))
    assert feeder._pressure_steps == 1 and feeder._slots[1] == 3
    assert feeder.arena_bytes < before
    if feeder.locked_bytes:
        assert feeder.locked_bytes == feeder.arena_bytes


def test_owner_evict_bytes_shrinks_and_keeps_hot_experts(monkeypatch, tmp_path):
    """Owner-driven evict_bytes steps the target down and preserves hot
    experts byte-for-byte while dropping the coldest."""
    level = {"v": 1}
    _pressure_setup(monkeypatch, level)
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    feeder.stage(0, np.array([0, 1, 2, 3]))
    feeder.stage(0, np.array([0, 1]))
    freed = feeder.evict_bytes(feeder._per_expert[0])
    assert freed > 0
    assert feeder._pressure_steps == 1
    assert feeder._slots[0] == 3
    assert feeder._slot_of[0][3] == -1
    assert feeder._slot_of[0][0] >= 0 and feeder._slot_of[0][1] >= 0


def test_pressure_critical_steps_twice_and_floors(monkeypatch, tmp_path):
    level = {"v": 4}
    _pressure_setup(monkeypatch, level, cooldown=1)
    feeder, _ = _make_feeder(
        monkeypatch, tmp_path, slots_per_layer=4, pressure=True)
    feeder.stage(0, np.array([0]))  # critical: two steps at once
    assert feeder._pressure_steps == 2 and feeder._slots[0] == 2
    feeder.stage(0, np.array([0]))  # cooldown passed: third step
    assert feeder._pressure_steps == 3 and feeder._slots[0] == 1
    feeder.stage(0, np.array([0]))  # capped at _PRESSURE_MAX_STEPS
    assert feeder._pressure_steps == 3 and feeder._slots[0] == 1
    # Shrunk below the call's fan-out, stage degrades to the None fallback
    # without corrupting residency.
    assert feeder.stage(0, np.array([0, 1])) is None
    assert feeder._slot_of[0][0] >= 0


def test_regrow_leaves_both_floors_behind(monkeypatch, tmp_path):
    """A step regrows only when reclaimable RAM covers the step plus the
    loader floor plus the governor kernel floor; a step that would land
    on the floor that shrank the arena waits."""
    level = {"v": 2}
    _pressure_setup(monkeypatch, level, regrow_polls=1)
    import gmlx.stream.budget as budget

    monkeypatch.setattr(gmlx.stream.budget, "_ram_floor_bytes", lambda ram: 10 << 30)
    monkeypatch.setattr(budget, "kernel_floor_bytes", lambda: float(4 << 30))
    avail = {"v": 0}
    monkeypatch.setattr(budget, "unwired_ram_bytes", lambda: avail["v"])
    feeder, _ = _make_feeder(
        monkeypatch, tmp_path, slots_per_layer=4, pressure=True)
    feeder.ensure_wired()
    feeder.stage(0, np.array([0, 1]))
    assert feeder._pressure_steps == 1
    need = feeder._arena_bytes_at(0) - feeder.arena_bytes
    level["v"] = 1
    avail["v"] = need + (10 << 30) + (4 << 30) - 1
    feeder.stage(0, np.array([0, 1]))
    assert feeder._pressure_steps == 1  # one byte short of both floors
    avail["v"] += 1
    feeder.stage(0, np.array([0, 1]))
    assert feeder._pressure_steps == 0


def test_pressure_regrow_after_sustained_normal(monkeypatch, tmp_path):
    level = {"v": 2}
    _pressure_setup(monkeypatch, level, regrow_polls=2)
    avail = {"v": 0}  # no memory left unwired: regrow must wait
    import gmlx.stream.budget as budget

    # The regrow reads the governor's floor measure, the memory not
    # wired, never the old reclaimable or free-pages-only sets.
    monkeypatch.setattr(gmlx.stream.budget, "_available_ram_bytes",
                        lambda include_inactive=True: 0)
    monkeypatch.setattr(budget, "unwired_ram_bytes", lambda: avail["v"])
    monkeypatch.setattr(budget, "kernel_floor_bytes", lambda: 4e9)
    feeder, _ = _make_feeder(
        monkeypatch, tmp_path, slots_per_layer=4, pressure=True)
    feeder.ensure_wired()
    feeder.stage(0, np.array([0, 1]))
    assert feeder._slots[0] == 3

    level["v"] = 1
    feeder.stage(0, np.array([0, 1]))
    feeder.stage(0, np.array([0, 1]))  # sustained normal, but no headroom
    assert feeder._pressure_steps == 1 and feeder._slots[0] == 3
    avail["v"] = 1 << 40
    feeder.stage(0, np.array([0, 1]))  # headroom back: regrow a step
    assert feeder._pressure_steps == 0
    assert feeder._slots[0] == 4
    for e in (0, 1):  # residents survived shrink and regrow copies
        s = int(feeder._slot_of[0][e])
        for kind in _KINDS:
            assert _arena_slot(feeder, 0, kind, s) == _expert_bytes(0, kind, e)
    # Regrown empty slots adopt organically.
    slots = feeder.stage(0, np.array([3]))
    s = int(slots.reshape(-1)[0])
    for kind in _KINDS:
        assert _arena_slot(feeder, 0, kind, s) == _expert_bytes(0, kind, 3)
    if feeder.locked_bytes:
        assert feeder.locked_bytes == feeder.arena_bytes


def test_arena_budget_math(monkeypatch):
    offsets = {0: [("p", 0, 80 << 30, 256, "gate")]}
    monkeypatch.delenv("GMLX_DECODE_ARENA_GB", raising=False)
    monkeypatch.delenv("GMLX_DECODE_KV_RESERVE_GB", raising=False)
    monkeypatch.delenv("GMLX_DECODE_ARENA_RAM_FRAC", raising=False)
    monkeypatch.delenv("GMLX_DECODE_RAM_FLOOR_GB", raising=False)
    monkeypatch.delenv("GMLX_DECODE_PAGECACHE_GB", raising=False)
    monkeypatch.delenv("GMLX_DECODE_ARENA_FORCE", raising=False)
    monkeypatch.setattr(
        gmlx.stream.budget, "unwired_ram_bytes", lambda: None
    )  # available-RAM ceiling out of the way for the deterministic cases
    monkeypatch.setattr(
        mx, "device_info", lambda: {"memory_size": 1000 << 30}
    )  # RAM cap far above the working-set budget: budget binds
    monkeypatch.setenv("GMLX_DECODE_RAM_FLOOR_GB", "0")
    monkeypatch.setenv("GMLX_DECODE_PAGECACHE_GB", "0")  # host floor too
    # budget - non-expert bytes (total - experts) - 8 GB reserve, capped at
    # expert bytes
    got = _decode_arena_bytes(100 << 30, offsets, budget=80 << 30)
    assert got == (80 << 30) - (20 << 30) - (8 << 30)
    assert _decode_arena_bytes(85 << 30, offsets, budget=200 << 30) == 80 << 30
    assert _decode_arena_bytes(60 << 30, offsets, budget=None) == 0
    # The KV room replaces the flat reserve when the caller prices it.
    got = _decode_arena_bytes(
        100 << 30, offsets, budget=40 << 30, room_bytes=10 << 30)
    assert got == (40 << 30) - (20 << 30) - (10 << 30)
    assert _decode_arena_bytes(
        100 << 30, offsets, budget=25 << 30, room_bytes=6 << 30) == 0
    # The prefill ring comes off the ceiling. The host floor comes off it
    # only past the RAM outside the ceiling: 920 GiB hold all of a 5 GiB
    # floor, 4 GiB hold all but 1 GiB.
    monkeypatch.setenv("GMLX_DECODE_RAM_FLOOR_GB", "5")
    got = _decode_arena_bytes(
        100 << 30, offsets, budget=80 << 30, ring_bytes=4 << 30)
    assert got == (80 << 30) - (20 << 30) - (8 << 30) - (4 << 30)
    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": 84 << 30})
    got = _decode_arena_bytes(
        100 << 30, offsets, budget=80 << 30, ring_bytes=4 << 30)
    assert got == (80 << 30) - (20 << 30) - (8 << 30) - (1 << 30) - (4 << 30)
    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": 1000 << 30})
    monkeypatch.setenv("GMLX_DECODE_RAM_FLOOR_GB", "0")
    # A RAM fraction caps the ceiling only when the user asks for one.
    monkeypatch.setattr(
        mx, "device_info", lambda: {"memory_size": 100 << 30}
    )
    for bad in ("abc", "1e999", "nan"):                    # ignored
        monkeypatch.setenv("GMLX_DECODE_ARENA_RAM_FRAC", bad)
        _decode_arena_bytes(100 << 30, offsets, budget=90 << 30)
    monkeypatch.delenv("GMLX_DECODE_ARENA_RAM_FRAC")
    got = _decode_arena_bytes(100 << 30, offsets, budget=90 << 30)
    assert got == (90 << 30) - (20 << 30) - (8 << 30)
    monkeypatch.setenv("GMLX_DECODE_ARENA_RAM_FRAC", "0.8")
    got = _decode_arena_bytes(100 << 30, offsets, budget=90 << 30)
    assert got == int(0.8 * (100 << 30)) - (20 << 30) - (8 << 30)
    # Live-RAM ceiling binds when memory is wired: 40 GB not
    # wired, all free or file pages, minus the floor beats the fraction
    # of a 100 GB machine.
    monkeypatch.setattr(
        gmlx.stream.budget, "unwired_ram_bytes", lambda: 40 << 30
    )
    monkeypatch.setattr(gmlx.stream.budget, "_available_ram_bytes",
                        lambda: 40 << 30)
    monkeypatch.setenv("GMLX_DECODE_RAM_FLOOR_GB", "5")
    monkeypatch.delenv("GMLX_DECODE_PAGECACHE_GB", raising=False)
    # The floor is the base margin plus the page-cache reserve (2.5 GB
    # default): buffered read paths need cache room even when the user
    # pins the base floor.
    floor = int(7.5 * (1 << 30))
    got = _decode_arena_bytes(100 << 30, offsets, budget=90 << 30)
    assert got == (40 << 30) - floor - (20 << 30) - (8 << 30)
    # A live pin is already out of the avail snapshot, so only the
    # unpinned share of the non-expert bytes is charged on that leg
    # (charging all of it double-counts the pin).
    got = _decode_arena_bytes(
        100 << 30, offsets, budget=90 << 30, pinned_bytes=20 << 30)
    assert got == (40 << 30) - floor - (8 << 30)
    monkeypatch.setenv("GMLX_DECODE_PAGECACHE_GB", "0")
    got = _decode_arena_bytes(100 << 30, offsets, budget=90 << 30)
    assert got == (40 << 30) - (5 << 30) - (20 << 30) - (8 << 30)
    monkeypatch.delenv("GMLX_DECODE_PAGECACHE_GB", raising=False)
    # A modest GMLX_DECODE_ARENA_GB passes through untouched.
    monkeypatch.setenv("GMLX_DECODE_ARENA_GB", "2.5")
    assert _decode_arena_bytes(60 << 30, offsets, budget=None) == int(2.5 * (1 << 30))
    # An oversized override is clamped to reclaimable minus the floor and
    # the KV room (the flat 8 GB here)...
    monkeypatch.setenv("GMLX_DECODE_ARENA_GB", "200")
    assert _decode_arena_bytes(60 << 30, offsets, budget=None) == (
        (40 << 30) - floor - (8 << 30))
    # ...unless forced, and passes through when reclaimable is unknown.
    monkeypatch.setenv("GMLX_DECODE_ARENA_FORCE", "1")
    assert _decode_arena_bytes(60 << 30, offsets, budget=None) == 200 << 30
    monkeypatch.delenv("GMLX_DECODE_ARENA_FORCE", raising=False)
    monkeypatch.setattr(gmlx.stream.budget, "unwired_ram_bytes", lambda: None)
    assert _decode_arena_bytes(60 << 30, offsets, budget=None) == 200 << 30


def test_feeder_default_resolution(monkeypatch):
    """Defaults: prefill feeder on; decode feeder only when the every-token
    layers are on GPU. Env vars override defaults; explicit caller intent
    beats both."""
    monkeypatch.delenv("GMLX_FEEDER_PREFILL", raising=False)
    monkeypatch.delenv("GMLX_FEEDER_DECODE", raising=False)
    monkeypatch.setattr(mx, "default_device", lambda: "Device(gpu, 0)")
    assert _resolve_feeder_defaults(None, None) == (True, True)
    monkeypatch.setattr(mx, "default_device", lambda: "Device(cpu, 0)")
    assert _resolve_feeder_defaults(None, None) == (True, False)
    monkeypatch.setenv("GMLX_FEEDER_PREFILL", "0")
    monkeypatch.setenv("GMLX_FEEDER_DECODE", "1")
    assert _resolve_feeder_defaults(None, None) == (False, True)
    # Explicit flags beat env.
    assert _resolve_feeder_defaults(True, False) == (True, False)


def test_config_feeder_keys():
    """Per-model prefill_feeder/decode_feeder parse tri-state and are
    load-affecting (distinct load signatures)."""
    from gmlx.config import _normalize_optional_bool

    assert _normalize_optional_bool(None, "k") is None
    assert _normalize_optional_bool(True, "k") is True
    assert _normalize_optional_bool("off", "k") is False
    assert _normalize_optional_bool("yes", "k") is True
    import warnings

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert _normalize_optional_bool("sideways", "k") is None
        assert len(w) == 1


def _holder_model(glu):
    class _Holder:
        pass

    layer = _Holder()
    layer.modules = lambda: [glu]
    model = _Holder()
    model.layers = [layer]
    return model


def test_wrapper_decode_feeder_branch(monkeypatch):
    """A decode-sized call with a decode feeder attached stages the routed
    experts and runs from the (identity-mapped) arena numerically
    transparently; overflow (stage -> None) falls back to the page-cache
    path (on_decode still fires)."""
    mx.random.seed(11)
    glu = SwitchGLU(16, 32, 4)
    mx.eval(glu.parameters())
    model = _holder_model(glu)
    model.parameters = lambda: {"glu": glu.parameters()}
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 1024}
    )
    real_set_wired = mx.set_wired_limit
    try:
        install_expert_streaming(model)
        assert getattr(glu, "_kq_cpu_only", False)
        x1 = mx.random.normal((1, 1, 16))
        i1 = mx.array([[[1, 3]]], dtype=mx.uint32)
        ref = mx.array(glu(x1, i1))
        mx.eval(ref)

        class _FakeDF:
            def forward_start(self, li):
                pass

            def repay_at(self, li, ids, ring_ok=False):
                return False

            def ensure_wired(self):
                pass

            stage_calls = []
            swap_calls = []
            overflow = False

            def covers(self, li):
                return True

            def slot_count(self, li):
                return 1 << 16


            def stage(self, li, ids):
                self.stage_calls.append((li, ids.copy()))
                if self.overflow:
                    return None
                return ids.astype(np.uint32)  # identity: same weights

            def wedged_at(self, li):
                return False

            @contextmanager
            def swapped(self, li):
                self.swap_calls.append(li)
                yield

        class _FakePF:
            enabled = True
            decode_calls = []

            def on_layer(self, li):
                pass

            def on_decode(self, li, expert_ids):
                self.decode_calls.append((li, list(expert_ids)))

        df, pf = _FakeDF(), _FakePF()
        object.__setattr__(glu, "_kq_decode_feeder", df)
        object.__setattr__(glu, "_kq_prefetcher", pf)
        object.__setattr__(glu, "_kq_li", 5)

        out = mx.array(glu(x1, i1))
        mx.eval(out)
        assert mx.allclose(ref, out, atol=1e-6, rtol=1e-6)
        assert len(df.stage_calls) == 1 and df.stage_calls[0][0] == 5
        assert np.array_equal(df.stage_calls[0][1].reshape(-1), [1, 3])
        assert df.swap_calls == [5]
        assert pf.decode_calls == []  # arena path skips the page-cache pull

        df.overflow = True
        out2 = mx.array(glu(x1, i1))
        mx.eval(out2)
        assert mx.allclose(ref, out2, atol=1e-6, rtol=1e-6)
        assert df.swap_calls == [5]  # no swap on fallback
        assert pf.decode_calls == [(5, [1, 3])]  # page-cache pull took over
    finally:
        mx.set_wired_limit = real_set_wired


def test_arena_call_lifts_cpu_pin(monkeypatch):
    """The arena-backed decode call lifts ``_kq_cpu_only`` for its scope:
    the fused kq decode path gates on the pin via ``_kq_fused_device_ok``,
    so without the lift every streaming decode ran the stock triple-gather.
    The pin is restored after the call, and the overflow fallback (which
    may genuinely land on the CPU stream) never sees it lifted."""
    mx.random.seed(3)
    glu = SwitchGLU(16, 32, 4)
    mx.eval(glu.parameters())
    model = _holder_model(glu)
    model.parameters = lambda: {"glu": glu.parameters()}
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 1024}
    )
    real_set_wired = mx.set_wired_limit
    try:
        install_expert_streaming(model)
        assert getattr(glu, "_kq_cpu_only", False)
        pin_in_swap = []

        class _DF:
            def forward_start(self, li):
                pass

            def repay_at(self, li, ids, ring_ok=False):
                return False

            def ensure_wired(self):
                pass

            overflow = False

            def covers(self, li):
                return True

            def slot_count(self, li):
                return 1 << 16


            def stage(self, li, ids):
                return None if self.overflow else ids.astype(np.uint32)

            def wedged_at(self, li):
                return False

            @contextmanager
            def swapped(self, li):
                pin_in_swap.append(glu._kq_cpu_only)
                yield

        df = _DF()
        object.__setattr__(glu, "_kq_decode_feeder", df)
        object.__setattr__(glu, "_kq_li", 2)
        x1 = mx.random.normal((1, 1, 16))
        i1 = mx.array([[[0, 2]]], dtype=mx.uint32)
        mx.eval(glu(x1, i1))
        assert pin_in_swap == [False]  # lifted for the arena scope
        assert glu._kq_cpu_only  # restored after

        df.overflow = True
        mx.eval(glu(x1, i1))
        assert pin_in_swap == [False]  # fallback never entered swapped
        assert glu._kq_cpu_only
    finally:
        mx.set_wired_limit = real_set_wired


def test_stage_read_failure_leaves_no_poisoned_slot(monkeypatch, tmp_path):
    """A failed read must not commit the expert->slot mapping: the victim
    slot holds partial bytes, so its old owner is evicted and the miss stays
    non-resident until a later call re-reads it."""
    import pytest

    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.stage(0, np.array([0, 1]))
    feeder.stage(0, np.array([0]))  # expert 1 is the eviction victim

    real_read = feeder._read_expert
    def failing_read(li, kind, e, slot, *rest):
        if e == 2:
            raise OSError("injected read failure")
        return real_read(li, kind, e, slot, *rest)
    monkeypatch.setattr(feeder, "_read_expert", failing_read)
    with pytest.raises(OSError, match="injected"):
        feeder.stage(0, np.array([0, 2]))
    assert feeder._slot_of[0][2] == -1  # miss not adopted
    assert feeder._slot_of[0][1] == -1  # victim's old owner evicted
    assert feeder._slot_of[0][0] >= 0  # untouched resident still serves

    monkeypatch.setattr(feeder, "_read_expert", real_read)
    slots = feeder.stage(0, np.array([0, 2]))  # re-read on the next call
    s2 = int(slots.reshape(-1)[1])
    for kind in _KINDS:
        assert _arena_slot(feeder, 0, kind, s2) == _expert_bytes(0, kind, 2)


def _wedge_setup(monkeypatch, tmp_path, wedge_offs, timeout="0.2", **kw):
    """Feeder whose reads at the given file offsets block forever (a
    simulated kernel wedge). Alignment is patched to 16 bytes - every
    fixture stride is a multiple - so each expert read keeps its own
    distinct offset."""
    import threading

    import gmlx.stream.decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PAGE", 16)
    monkeypatch.setenv("GMLX_DECODE_READ_TIMEOUT", timeout)
    release = threading.Event()
    real = dfm.read_range

    def hang_range(fd, mv, off):
        if off in wedge_offs:
            release.wait()
            return
        real(fd, mv, off)

    monkeypatch.setattr(dfm, "read_range", hang_range)
    feeder, modules = _make_feeder(monkeypatch, tmp_path, **kw)
    return feeder, release


def test_wedged_read_quarantines_and_zero_maps(monkeypatch, tmp_path):
    """A read that outlives the timeout quarantines its slot, drops the
    expert to the layer's zero slot (gathers contribute nothing for it)
    and replaces the stranded worker; decode continues."""
    import gmlx.stream.decode_feeder as dfm

    # Layer 0 gate stack starts at offset 0; expert 1's gate read is at 64.
    feeder, release = _wedge_setup(
        monkeypatch, tmp_path, {64}, slots_per_layer=3)
    try:
        slots = feeder.stage(0, np.array([[0, 1]], dtype=np.uint32))
        assert slots is not None
        s0, s1 = (int(v) for v in slots.reshape(-1))
        for kind in _KINDS:
            assert _arena_slot(feeder, 0, kind, s0) == _expert_bytes(0, kind, 0)
            assert _arena_slot(feeder, 0, kind, s1) == bytes(_STRIDE[kind])
        assert (feeder._owner[0] == -2).sum() == 1  # quarantined slot
        assert feeder._owner[0][s1] == -3  # zero slot
        assert feeder.wedged_at(0) and feeder.has_dead(0)
        assert feeder._wedges == 1
        assert len(feeder._read_pool._threads) == dfm._READ_WORKERS + 1
        # The dead expert is a permanent zero-slot resident: no re-read.
        again = feeder.stage(0, np.array([[1, 2]], dtype=np.uint32))
        assert int(again.reshape(-1)[0]) == s1
        # Fallback ids never touch the dead expert's range.
        fixed = feeder.redirect_dead(0, np.array([[1, 0], [2, 1]]))
        assert fixed.tolist() == [[0, 0], [2, 2]]
        assert not feeder.has_dead(1) and not feeder.wedged_at(1)
        # redirect_dead is the identity elsewhere.
        ids = np.array([[0, 2]])
        assert feeder.redirect_dead(1, ids) is ids
    finally:
        release.set()


def test_staging_disabled_after_max_wedges(monkeypatch, tmp_path):
    import gmlx.stream.decode_feeder as dfm

    monkeypatch.setattr(dfm, "_MAX_WEDGES", 1)
    feeder, release = _wedge_setup(
        monkeypatch, tmp_path, {64}, slots_per_layer=3)
    try:
        feeder.stage(0, np.array([[0, 1]], dtype=np.uint32))
        assert feeder._staging_disabled
        # Misses no longer stage; resident calls (zero slot included)
        # still serve from the arena.
        assert feeder.stage(1, np.array([[0]], dtype=np.uint32)) is None
        assert feeder.stage(0, np.array([[0, 1]], dtype=np.uint32)) is not None
    finally:
        release.set()


def test_wedge_without_spare_slot_drops_layer(monkeypatch, tmp_path):
    feeder, release = _wedge_setup(
        monkeypatch, tmp_path, {64}, slots_per_layer=1)
    try:
        assert feeder.stage(0, np.array([[1]], dtype=np.uint32)) is None
        assert not feeder.covers(0)  # layer out of service
        assert feeder.covers(1)
        assert feeder.has_dead(0)
        # All-dead row falls back to the first surviving expert globally.
        assert feeder.redirect_dead(0, np.array([[1]])).tolist() == [[0]]
    finally:
        release.set()


def test_wedged_layer_never_resizes(monkeypatch, tmp_path):
    """Pressure shrink must skip wedged layers: reallocating would free
    the buffer the zombie read may still write into."""
    level = {"v": 1}
    _pressure_setup(monkeypatch, level)
    import gmlx.stream.decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PAGE", 16)
    monkeypatch.setenv("GMLX_DECODE_READ_TIMEOUT", "0.2")
    import threading

    release = threading.Event()
    real = dfm.read_range

    def hang_range(fd, mv, off):
        if off == 64:
            release.wait()
            return
        real(fd, mv, off)

    monkeypatch.setattr(dfm, "read_range", hang_range)
    feeder, _ = _make_feeder(
        monkeypatch, tmp_path, slots_per_layer=4, pressure=True)
    try:
        feeder.stage(0, np.array([[0, 1]], dtype=np.uint32))  # wedge on 1
        assert feeder.wedged_at(0)
        level["v"] = 2
        feeder.stage(0, np.array([[0]], dtype=np.uint32))
        assert feeder._pressure_steps == 1
        assert feeder._slots[0] == 4  # wedged layer pinned
        feeder.stage(1, np.array([[0]], dtype=np.uint32))
        assert feeder._slots[1] == 3  # healthy layer shrinks
    finally:
        release.set()


def test_aligned_reads_and_raw_fallback(monkeypatch, tmp_path):
    """Byte movement is exact when the alignment forces a nonzero head
    offset inside the bounce (stride 48 vs 32-byte pages), and with the
    kill switch the raw pread path serves identically."""
    import gmlx.stream.decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PAGE", 32)
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    slots = feeder.stage(0, np.array([[1, 3]], dtype=np.uint32))
    for e, s in zip((1, 3), slots.reshape(-1)):
        for kind in _KINDS:
            assert _arena_slot(feeder, 0, kind, int(s)) == \
                _expert_bytes(0, kind, e)

    monkeypatch.setenv("GMLX_DECODE_ALIGNED_READS", "0")
    raw, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    assert not raw._aligned
    slots = raw.stage(1, np.array([[2]], dtype=np.uint32))
    s = int(slots.reshape(-1)[0])
    for kind in _KINDS:
        assert _arena_slot(raw, 1, kind, s) == _expert_bytes(1, kind, 2)


def test_split_pieces_execute_before_next_stage(monkeypatch):
    """Arena token-split fence: split pieces slice one precomputed routing,
    so a later piece's stage-time ``mx.eval(indices)`` does not wait for an
    earlier piece's gather - staging could overwrite arena slots the
    still-lazy gather references. The wrapper must execute each piece
    before the next stage() call, and the reassembled output must equal
    the unsplit reference."""
    mx.random.seed(4)
    glu = SwitchGLU(16, 32, 4)
    mx.eval(glu.parameters())
    model = _holder_model(glu)
    model.parameters = lambda: {"glu": glu.parameters()}
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 1024}
    )
    real_set_wired = mx.set_wired_limit
    try:
        install_expert_streaming(model)
        x4 = mx.random.normal((1, 4, 16))
        i4 = mx.array([[[0, 2], [1, 3], [2, 0], [3, 1]]], dtype=mx.uint32)
        ref = mx.array(glu(x4, i4))
        mx.eval(ref)

        events = []

        class _SplitDF:
            def forward_start(self, li):
                pass

            def repay_at(self, li, ids, ring_ok=False):
                return False

            def ensure_wired(self):
                pass

            def covers(self, li):
                return True

            def can_stage_smaller(self, li):
                return True

            def stage(self, li, ids):
                if ids.size > 2:
                    return None  # union over arena slots: force the split
                events.append("stage")
                return ids.astype(np.uint32)  # identity: same weights

            def wedged_at(self, li):
                return False

            @contextmanager
            def swapped(self, li):
                yield

        real_eval = mx.eval

        def _recording_eval(*args):
            if any(
                isinstance(a, mx.array) and a.dtype in (mx.float32, mx.float16)
                for a in args
            ):
                events.append("eval-out")
            return real_eval(*args)

        object.__setattr__(glu, "_kq_decode_feeder", _SplitDF())
        object.__setattr__(glu, "_kq_li", 3)
        monkeypatch.setattr(mx, "eval", _recording_eval)
        out = mx.array(glu(x4, i4))
        monkeypatch.setattr(mx, "eval", real_eval)
        mx.eval(out)
        assert mx.allclose(ref, out, atol=1e-6, rtol=1e-6)
        stages = [i for i, e in enumerate(events) if e == "stage"]
        assert len(stages) == 4  # one leaf per token
        for a, b in zip(stages, stages[1:]):
            assert "eval-out" in events[a:b], (
                "no piece-output eval between consecutive stage() calls: "
                f"{events}"
            )
    finally:
        mx.set_wired_limit = real_set_wired


def test_wrapper_redirects_dead_ids_on_fallback(monkeypatch):
    """Post-wedge, every non-arena path must see rewritten ids: the
    output equals computing with the dead id replaced, and the decode
    advisory only sees surviving experts."""
    mx.random.seed(12)
    glu = SwitchGLU(16, 32, 4)
    mx.eval(glu.parameters())
    model = _holder_model(glu)
    model.parameters = lambda: {"glu": glu.parameters()}
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 1024}
    )
    real_set_wired = mx.set_wired_limit
    try:
        install_expert_streaming(model)
        x1 = mx.random.normal((1, 1, 16))
        ref = mx.array(glu(x1, mx.array([[[1, 1]]], dtype=mx.uint32)))
        mx.eval(ref)

        class _WedgedDF:
            def forward_start(self, li):
                pass

            def repay_at(self, li, ids, ring_ok=False):
                return False

            def ensure_wired(self):
                pass

            def covers(self, li):
                return True

            def stage(self, li, ids):
                return None  # staging disabled after the wedge

            def wedged_at(self, li):
                return True

            def has_dead(self, li):
                return True

            def redirect_dead(self, li, ids):
                out = ids.copy()
                out[ids == 3] = 1  # expert 3 died; row survivor is 1
                return out

        class _FakePF:
            enabled = True
            decode_calls = []

            def on_decode(self, li, expert_ids):
                self.decode_calls.append((li, list(expert_ids)))

        object.__setattr__(glu, "_kq_decode_feeder", _WedgedDF())
        object.__setattr__(glu, "_kq_prefetcher", _FakePF())
        object.__setattr__(glu, "_kq_li", 7)

        out = mx.array(glu(x1, mx.array([[[1, 3]]], dtype=mx.uint32)))
        mx.eval(out)
        assert mx.allclose(ref, out, atol=1e-6, rtol=1e-6)
        assert _FakePF.decode_calls == [(7, [1])]  # dead id never advised
    finally:
        mx.set_wired_limit = real_set_wired


def test_per_layer_hit_stats(monkeypatch, tmp_path, capsys):
    """Per-layer hit counters accumulate independently and the exit line
    reports the cross-layer spread with the coldest layers named."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.stage(0, np.array([0, 1]))  # 2 misses
    feeder.stage(0, np.array([0, 1]))  # 2 hits
    feeder.stage(1, np.array([2]))     # 1 miss
    assert feeder._layer_lookups[0] == 4 and feeder._layer_hits[0] == 2
    assert feeder._layer_lookups[1] == 1 and feeder._layer_hits[1] == 0
    feeder.close()
    out = capsys.readouterr().out
    assert "per-layer hit rate" in out
    assert "median 50.0% / max 50.0%" in out
    assert "L1 0.0%" in out  # coldest layer named first (= the min)


# ---- lookahead prestage ----

def _wait_published(feeder, li, timeout=5.0):
    """Poll until layer li has no pending prestage reads."""
    import time

    deadline = time.time() + timeout
    while feeder._pending.get(li):
        feeder._flush_pending(li)
        if time.time() > deadline:
            raise AssertionError("prestage never completed")
        time.sleep(0.005)


def _counting_reads(monkeypatch):
    import gmlx.stream.decode_feeder as dfm

    calls = []
    real = dfm.read_range

    def counting(fd, mv, off):
        calls.append(off)
        real(fd, mv, off)

    monkeypatch.setattr(dfm, "read_range", counting)
    return calls


def test_prestage_publishes_and_stage_hits(monkeypatch, tmp_path):
    """Prestage fills empty slots asynchronously with the exact file
    bytes, never touches popularity, and the next stage() serves the
    predicted experts as hits without re-reading."""
    calls = _counting_reads(monkeypatch)
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.prestage(0, np.array([[1, 3]]))
    assert feeder._la_submitted == 2
    assert (feeder._owner[0] == -4).sum() == 2  # reserved while in flight
    _wait_published(feeder, 0)
    for e in (1, 3):
        s = int(feeder._slot_of[0][e])
        assert s >= 0 and feeder._owner[0][s] == e
        for kind in _KINDS:
            assert _arena_slot(feeder, 0, kind, s) == _expert_bytes(0, kind, e)
    assert not feeder._counts[0].any()  # predictions never bump counts
    n_reads = len(calls)
    assert feeder.stage(0, np.array([[1, 3]])) is not None
    assert feeder._hits == 2 and len(calls) == n_reads  # no re-read


def test_prestage_settle_joins_inflight(monkeypatch, tmp_path):
    """A pending prestage the router actually routes to is joined and
    published by stage()'s settle barrier - one read total - and its
    reserved slot is invisible to scans while the read is in flight."""
    import threading
    import time

    import gmlx.stream.decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PAGE", 16)
    monkeypatch.setenv("GMLX_DECODE_READ_TIMEOUT", "5")
    release = threading.Event()
    calls = []
    real = dfm.read_range
    blocked = {64, 320, 560}  # expert 1: gate/up/down slices

    def gated(fd, mv, off):
        calls.append(off)
        if off in blocked:
            release.wait(5)
        real(fd, mv, off)

    monkeypatch.setattr(dfm, "read_range", gated)
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.prestage(0, np.array([[1]]))
    assert 1 in feeder._pending[0]
    pending_slot = feeder._pending[0][1][0]
    assert feeder._owner[0][pending_slot] == -4  # reserved while in flight
    deadline = time.time() + 5  # all 3 prestage reads inside the gate
    while sum(o in blocked for o in calls) < 3 and time.time() < deadline:
        time.sleep(0.005)
    n_before = len(calls)
    threading.Timer(0.05, release.set).start()
    slots = feeder.stage(0, np.array([[1]]))
    s = int(slots.reshape(-1)[0])
    assert s == pending_slot and feeder._owner[0][s] == 1
    assert feeder._la_waited == 1
    # Adoption did not issue new reads for expert 1.
    assert [o for o in calls[n_before:] if o in blocked] == []
    for kind in _KINDS:
        assert _arena_slot(feeder, 0, kind, s) == _expert_bytes(0, kind, 1)


def test_settle_waits_unrouted_pending(monkeypatch, tmp_path):
    """The settle barrier joins pending prestages even when the call does
    not route to them: once stage() returns, nothing is still writing
    into the layer's arena. (Cancellation off: this test pins the pure
    wait-and-publish path.)"""
    import threading

    import gmlx.stream.decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PAGE", 16)
    monkeypatch.setenv("GMLX_DECODE_READ_TIMEOUT", "5")
    monkeypatch.setenv("GMLX_DECODE_LOOKAHEAD_CANCEL", "0")
    release = threading.Event()
    real = dfm.read_range
    blocked = {64, 320, 560}  # expert 1: gate/up/down slices

    def gated(fd, mv, off):
        if off in blocked:
            release.wait(5)
        real(fd, mv, off)

    monkeypatch.setattr(dfm, "read_range", gated)
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.prestage(0, np.array([[1]]))
    threading.Timer(0.05, release.set).start()
    feeder.stage(0, np.array([[0]]))
    assert not feeder._pending[0]
    s1 = int(feeder._slot_of[0][1])
    assert s1 >= 0 and feeder._owner[0][s1] == 1  # published, not adopted
    assert feeder._la_adopted == 0 and feeder._la_waited == 0
    for kind in _KINDS:
        assert _arena_slot(feeder, 0, kind, s1) == _expert_bytes(0, kind, 1)


def test_prestage_never_evicts_hotter(monkeypatch, tmp_path):
    """A full arena only yields slots whose residents are no more popular
    than the prediction."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.stage(0, np.array([[0, 1]]))
    feeder.stage(0, np.array([[0, 1]]))  # counts: e0=2, e1=2
    feeder.prestage(0, np.array([[2, 3]]))  # counts[2]=counts[3]=0
    assert feeder._la_submitted == 0 and not feeder._pending.get(0)
    assert feeder._slot_of[0][0] >= 0 and feeder._slot_of[0][1] >= 0
    # A prediction at least as popular as the coldest resident evicts it.
    feeder.stage(0, np.array([[0]]))  # counts: e0=3, e1=2
    feeder._counts[0][2] = 2.0
    feeder.prestage(0, np.array([[2]]))
    assert feeder._la_submitted == 1
    assert feeder._slot_of[0][1] == -1  # colder resident unmapped
    _wait_published(feeder, 0)
    assert feeder._slot_of[0][2] >= 0
    assert feeder._slot_of[0][0] >= 0  # hotter resident untouched


def test_prestage_popular_evicts_coldest_resident(monkeypatch, tmp_path):
    """Under the fast-disk recipe a rank-gated prediction displaces the
    least-popular resident outright, where the guard policy refuses and
    stops prefetching for the rest of the run."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path, fast_disk="on")
    assert (feeder._evict, feeder._settle) == ("popular", "routed")
    feeder.stage(0, np.array([[0, 1]]))
    feeder.stage(0, np.array([[0]]))  # counts: e0=2, e1=1
    feeder.prestage(0, np.array([[2]]))  # counts[2]=0, colder than both
    assert feeder._la_submitted == 1
    assert feeder._slot_of[0][1] == -1  # coldest resident yielded its slot
    _wait_published(feeder, 0)
    assert feeder._slot_of[0][2] >= 0
    assert feeder._slot_of[0][0] >= 0  # hottest resident untouched


def test_settle_routed_leaves_unrouted_pending(monkeypatch, tmp_path):
    """The narrow barrier joins only what the call routes to. An unrouted
    prestage stays in flight, and its slot stays reserved (owner -4), so it
    is invisible to the empty scan, the victim scan and the resize keep-set
    and can never reach the slot map this call returns."""
    import threading

    import gmlx.stream.decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PAGE", 16)
    monkeypatch.setenv("GMLX_DECODE_READ_TIMEOUT", "5")
    monkeypatch.setenv("GMLX_DECODE_LOOKAHEAD_CANCEL", "0")
    release = threading.Event()
    real = dfm.read_range
    blocked = {64, 320, 560}  # expert 1: gate/up/down slices

    def gated(fd, mv, off):
        if off in blocked:
            release.wait(5)
        real(fd, mv, off)

    monkeypatch.setattr(dfm, "read_range", gated)
    feeder, _ = _make_feeder(monkeypatch, tmp_path, fast_disk="on")
    feeder.prestage(0, np.array([[1]]))
    pending_slot = feeder._pending[0][1][0]
    slots = feeder.stage(0, np.array([[0]]))
    assert 1 in feeder._pending[0]  # not joined: this call never routed to it
    assert feeder._owner[0][pending_slot] == -4
    assert pending_slot not in set(slots.reshape(-1).tolist())
    release.set()
    _wait_published(feeder, 0)


def test_probe_timeout_is_not_a_fast_disk(monkeypatch, tmp_path):
    """A drive whose reads hang must not hang the load. The probe gives up
    and reads as a slow disk, which is the conservative recipe."""
    import threading

    import gmlx.stream.decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PAGE", 16)
    monkeypatch.setattr(dfm, "_FAST_DISK_PROBE_TIMEOUT_S", 0.2)
    never = threading.Event()
    monkeypatch.setattr(dfm, "read_range", lambda fd, mv, off: never.wait())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, fast_disk="auto")
    assert feeder._fast_disk is False and feeder._probe_bps == 0.0
    assert (feeder._evict, feeder._settle) == ("guard", "all")
    never.set()


def test_prestage_wedge_quarantines(monkeypatch, tmp_path):
    """A prestage read that outlives the timeout is contained exactly like
    a demand wedge: slot quarantined, expert dead, lookahead pool worker
    replaced; the layer then refuses further prestaging."""
    import time

    feeder, release = _wedge_setup(
        monkeypatch, tmp_path, {64, 320, 560}, slots_per_layer=3)
    try:
        feeder.prestage(0, np.array([[1]]))
        assert feeder._la_submitted == 1
        n_threads = len(feeder._la_pool._threads)
        time.sleep(0.25)  # outlive the 0.2s timeout
        feeder._flush_pending(0)
        assert feeder.wedged_at(0) and feeder.has_dead(0)
        assert (feeder._owner[0] == -2).sum() == 1
        assert feeder._slot_of[0][1] == feeder._zslot[0]
        assert len(feeder._la_pool._threads) == n_threads + 3
        feeder.prestage(0, np.array([[3]]))  # wedged layer: no-op
        assert feeder._la_submitted == 1
    finally:
        release.set()


def test_pending_prestage_settles_before_resize(monkeypatch, tmp_path):
    """stage() settles every pending prestage - routed or not - before the
    resize check, so no speculative read can write into a reallocated
    buffer and the resize applies in the same call."""
    from concurrent.futures import Future

    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder._pressure_steps = 1  # target shrinks 2 -> 1
    for kind in _KINDS:  # real bytes, so settle's publish verifies clean
        feeder._read_expert(0, kind, 3, 0)
    fut = Future()
    fut.set_result(None)
    feeder._owner[0][0] = -4  # reserved, as a real prestage would mark it
    feeder._pending[0] = {3: (0, [fut], __import__("time").monotonic())}
    slots = feeder.stage(0, np.array([[0]]))
    assert slots is not None
    assert not feeder._pending[0]  # settled at entry
    assert feeder._slots[0] == 1  # resize applied in the same call


def test_prestage_rank_major_cap(monkeypatch, tmp_path):
    """Multi-row predictions submit rank-major (each row's head first),
    considering only the top GMLX_DECODE_LOOKAHEAD_K ranks per row."""
    monkeypatch.setenv("GMLX_DECODE_LOOKAHEAD_K", "1")
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.prestage(0, np.array([[1, 2], [3, 2]]))
    assert sorted(feeder._pending[0]) == [1, 3]  # rank-0 column only
    _wait_published(feeder, 0)
    assert feeder._slot_of[0][2] == -1


def test_prestage_shields_predicted_residents(monkeypatch, tmp_path):
    """A lower-ranked prediction never evicts a resident this call's own
    higher ranks predicted - the best slots in the arena are the ones the
    prediction says are about to be routed."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.stage(0, np.array([[0, 1]]))  # both resident, counts 1 each
    feeder._counts[0][2] = 5.0  # prediction hotter than either resident
    feeder.prestage(0, np.array([[0, 2]]))  # rank 0 resident, rank 1 missing
    _wait_published(feeder, 0)
    assert feeder._slot_of[0][0] >= 0  # predicted resident survived
    assert feeder._slot_of[0][1] == -1  # the unpredicted one paid the slot
    assert feeder._slot_of[0][2] >= 0


def test_settle_cancels_unstarted_unrouted(monkeypatch, tmp_path):
    """A pending prediction the call does not route to is cancelled at
    settle if its reads have not started: the slot returns to empty, no
    disk bandwidth is spent, nothing is published."""
    import threading

    monkeypatch.setenv("GMLX_DECODE_LOOKAHEAD_WORKERS", "1")
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    block = threading.Event()
    feeder._la_state().submit(block.wait)  # the lone worker parks here
    try:
        feeder.prestage(0, np.array([[1]]))  # 3 reads queued, unstarted
        assert 1 in feeder._pending[0]
        slots = feeder.stage(0, np.array([[0]]))
        assert slots is not None
        assert feeder._la_cancelled == 1
        assert feeder._slot_of[0][1] == -1  # never published
        assert not feeder._pending[0]
    finally:
        block.set()


def test_read_pool_on_start_hook():
    """Worker threads run the pool's on_start hook (the lookahead pool
    drops its disk-I/O priority there) before serving reads."""
    import threading

    from gmlx.stream.feeder_common import DaemonPool

    ran = threading.Event()
    pool = DaemonPool(1, on_start=ran.set)
    assert ran.wait(2)
    pool.shutdown()


def test_read_pool_shutdown_notifies_the_work_it_cancels():
    """Work a shutdown drops counts as done for wait(). A stage that waits
    on its reads would otherwise never end once a close cancels one."""
    import threading
    from concurrent.futures import wait as futures_wait

    from gmlx.stream.feeder_common import DaemonPool

    gate = threading.Event()
    pool = DaemonPool(1)
    pool.submit(gate.wait)
    queued = pool.submit(int)
    try:
        pool.shutdown(wait=False, cancel_futures=True)
        done, _ = futures_wait([queued], timeout=5)
        assert done and queued.cancelled()
    finally:
        gate.set()


def test_exit_close_hook_holds_only_weakref(monkeypatch, tmp_path):
    """The atexit stats hook must not pin an unloaded feeder: a strong
    reference would keep every evicted model's arena alive for the life
    of a long-running server."""
    import atexit
    import gc
    import weakref

    from gmlx.stream.decode_feeder import _register_exit_close

    hooks = []
    monkeypatch.setattr(atexit, "register", hooks.append)
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    _register_exit_close(feeder)
    feeder.close()
    wref = weakref.ref(feeder)
    del feeder
    gc.collect()
    assert wref() is None
    hooks[0]()  # hook on a collected feeder is a quiet no-op


def test_close_stats_gated_on_stats_verbose(capsys):
    """All end-of-run stat lines follow _stats_verbose (the CLI's -v), and
    a feeder the garbage collector closes prints none: they would land in
    whatever the process prints then, such as a command's JSON. The wedge
    anomaly warning prints regardless."""
    import time as _time

    from gmlx.stream.decode_feeder import DecodeFeeder

    def bare(verbose):
        f = object.__new__(DecodeFeeder)
        f._closed = False
        f._stats_verbose = verbose
        f._lookups, f._hits, f._calls = 10, 9, 5
        f._layer_hits = {0: 5, 1: 4}
        f._layer_lookups = {0: 5, 1: 5}
        f._t_start = _time.monotonic()
        f._t_demand = f._t_settle = 0.5
        f._wedges = 1
        f._locked = {}
        f._fds = {}
        f.locked_bytes = 0
        return f

    bare(False).close()
    out = capsys.readouterr().out
    assert "arena hit rate" not in out
    assert "per-layer hit rate" not in out
    assert "stalls" not in out
    assert "wedged" in out
    bare(True).close()
    out = capsys.readouterr().out
    assert "arena hit rate" in out
    assert "per-layer hit rate" in out
    assert "stalls" in out
    assert "wedged" in out
    f = bare(True)
    collected = weakref.ref(f)
    del f
    gc.collect()
    assert collected() is None
    out = capsys.readouterr().out
    assert "arena hit rate" not in out
    assert "wedged" in out


# Keeper-mode prestage (--moe-prestage keepers): shed-aware targeting
def test_prestage_keeper_mode_filters_and_evicts(monkeypatch, tmp_path):
    """Keeper mode never reads a prediction the shed policy would drop on
    arrival, stages the keepers demand-grade (a colder resident is
    evicted although the prediction has no popularity), and books no
    shed stats for the filtering."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.stage(0, np.array([[0, 1]]))  # arena full: e0, e1
    feeder.stage(0, np.array([[0]]))     # counts: e0=2 > e1=1
    # e0 resident; e2 (0.3) survives the 0.3 budget, e3 (0.1) sheds.
    ids = np.array([[0, 2, 3]])
    sc = np.array([0.6, 0.3, 0.1], dtype=np.float32)
    feeder.prestage(0, ids, keep_mass=0.7, pred_scores=sc)
    assert feeder._la_submitted == 1
    assert 2 in feeder._pending[0] and 3 not in feeder._pending[0]
    assert feeder._slot_of[0][1] == -1  # cold resident evicted outright
    assert feeder._slot_of[0][0] >= 0   # predicted resident shielded
    assert feeder._shed_n == 0 and feeder._shed_tokens == 0
    _wait_published(feeder, 0)
    assert feeder._slot_of[0][2] >= 0


def test_prestage_keeper_mode_full_width_when_nothing_sheds(
        monkeypatch, tmp_path):
    """A budget that sheds nothing makes every predicted miss a keeper:
    keeper mode skips the speculative rank cap, ranked mode keeps it."""
    monkeypatch.setenv("GMLX_DECODE_LOOKAHEAD_K", "1")
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    ids = np.array([[1, 3]])
    sc = np.array([0.5, 0.5], dtype=np.float32)
    feeder.prestage(0, ids, keep_mass=1.0, pred_scores=sc)
    assert feeder._la_submitted == 2  # both, despite the rank cap of 1
    feeder.prestage(1, ids)
    assert feeder._la_submitted == 3  # ranked mode: capped to rank 0


# Lossy miss-shed (--moe-miss-shed): residency-aware expert drop
def test_shed_misses_drops_cold_lowest_first(monkeypatch, tmp_path):
    """Only demand-miss experts shed, lowest score first, capped at
    ``1 - keep_mass`` of the token's routed mass; residents are untouchable."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.stage(0, np.array([[0, 2]], dtype=np.uint32))  # 0,2 resident

    ids = np.array([0, 1, 2, 3], dtype=np.uint32)
    scores = np.array([0.4, 0.05, 0.4, 0.15], dtype=np.float32)
    keep = feeder.shed_misses(0, ids, scores, 0.9)
    # budget 0.1: expert 1 (0.05) sheds, expert 3 (0.15) would overshoot
    assert keep.tolist() == [True, False, True, True]
    assert feeder._shed_n == 1 and feeder._shed_tokens == 1
    assert abs(feeder._shed_mass - 0.05) < 1e-6

    # keep_mass 1.0 => zero budget => nothing sheds
    assert feeder.shed_misses(0, ids, scores, 1.0) is None
    # all-resident call => nothing to shed
    assert feeder.shed_misses(
        0, np.array([0, 2], dtype=np.uint32),
        np.array([0.6, 0.4], dtype=np.float32), 0.5) is None
    # unknown layer => no shed bookkeeping exists
    assert feeder.shed_misses(99, ids, scores, 0.5) is None


def test_shed_misses_spares_prestage_inflight(monkeypatch, tmp_path):
    """An expert with a pending prestage read is treated as resident: its
    bytes are already on the way, so shedding it would waste the read."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.stage(0, np.array([[0]], dtype=np.uint32))
    feeder._pending[0] = {1: (0, [], 0.0)}
    keep = feeder.shed_misses(
        0, np.array([0, 1, 3], dtype=np.uint32),
        np.array([0.5, 0.2, 0.3], dtype=np.float32), 0.5)
    assert keep.tolist() == [True, True, False]  # only 3 is a true miss


def test_shed_misses_keeps_at_least_one_expert(monkeypatch, tmp_path):
    """A token whose whole routed set misses still computes something: the
    highest-scored expert always survives, whatever the budget."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    feeder.stage(0, np.array([[0]], dtype=np.uint32))
    keep = feeder.shed_misses(
        0, np.array([1, 3], dtype=np.uint32),
        np.array([0.6, 0.4], dtype=np.float32), 0.01)
    assert keep.tolist() == [True, False]


def _stream_scores_glu(monkeypatch, recorded, stock=False):
    """A wrapped scores-carrying SwitchGLU with a recording fake feeder -
    the shared setup for the wrapper-hook tests. stock=True builds a base
    without the mix seam: it takes (x, indices) only, so a forwarded
    scores positional would raise TypeError."""
    if stock:
        class _BaseGLU(SwitchGLU):
            def __call__(self, x, indices):
                recorded.append((np.array(indices), None))
                return super().__call__(x, indices)
    else:
        class _BaseGLU(SwitchGLU):
            _kq_mix_scores = True  # real fused class advertises the seam

            def __call__(self, x, indices, scores=None):
                recorded.append((np.array(indices),
                                 None if scores is None
                                 else np.array(scores)))
                return super().__call__(x, indices)

    glu = _BaseGLU(16, 32, 4)
    mx.eval(glu.parameters())
    model = _holder_model(glu)
    model.parameters = lambda: {"glu": glu.parameters()}
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 1024}
    )
    # install replaces mx.set_wired_limit process-wide; restore at teardown
    monkeypatch.setattr(mx, "set_wired_limit", mx.set_wired_limit)
    install_expert_streaming(model)

    class _FakeDF:
        def forward_start(self, li):
            pass

        def repay_at(self, li, ids, ring_ok=False):
            return False

        def ensure_wired(self):
            pass

        def __init__(self):
            self.stage_calls = []
            self.shed_calls = []
            self.keep = None
            self.overflow = False
            self._layer_shed_n = 0

        def covers(self, li):
            return True

        def slot_count(self, li):
            return 1 << 16


        def shed_misses(self, li, ids, scores, keep_mass):
            self.shed_calls.append((li, ids.copy(), scores.copy(), keep_mass))
            return None if self.keep is None else self.keep.copy()

        def stage(self, li, ids):
            self.stage_calls.append((li, ids.copy()))
            return None if self.overflow else ids.astype(np.uint32)

        def wedged_at(self, li):
            return False

        @contextmanager
        def swapped(self, li):
            yield

    df = _FakeDF()
    object.__setattr__(glu, "_kq_decode_feeder", df)
    object.__setattr__(glu, "_kq_li", 3)
    return glu, df


def test_wrapper_miss_shed_stages_survivors(monkeypatch):
    """The miss-shed hook drops shed experts before staging and hands the
    fused call renormalized survivor scores carrying the token's full mass;
    multi-token calls and score-less calls bypass it."""
    mx.random.seed(7)
    recorded = []
    glu, df = _stream_scores_glu(monkeypatch, recorded)
    object.__setattr__(glu, "_kq_miss_shed", 0.9)

    x1 = mx.random.normal((1, 1, 16))
    i1 = mx.array([[[1, 3]]], dtype=mx.uint32)
    sc = mx.array([[[0.75, 0.25]]], dtype=mx.float32)

    df.keep = np.array([False, True])
    mx.eval(glu(x1, i1, sc))
    li, ids, scs, km = df.shed_calls[0]
    assert li == 3 and ids.tolist() == [1, 3] and km == 0.9
    assert np.allclose(scs, [0.75, 0.25])
    assert df.stage_calls[-1][1].reshape(-1).tolist() == [3]
    got_ids, got_scores = recorded[-1]
    assert got_ids.reshape(-1).tolist() == [3]
    # survivor keeps the token's full routed mass
    assert np.allclose(got_scores.reshape(-1), [1.0], atol=1e-6)

    # shed_misses declining (None) leaves the call untouched
    df.keep = None
    mx.eval(glu(x1, i1, sc))
    assert df.stage_calls[-1][1].reshape(-1).tolist() == [1, 3]
    assert np.allclose(recorded[-1][1].reshape(-1), [0.75, 0.25])

    # arena overflow after a shed: the page-cache fallback must run the
    # ORIGINAL routed set and scores (shed applies to the arena path only)
    df.keep = np.array([False, True])
    df.overflow = True
    mx.eval(glu(x1, i1, sc))
    df.overflow = False
    assert df.stage_calls[-1][1].reshape(-1).tolist() == [3]  # staged shed set
    got_ids, got_scores = recorded[-1]
    assert got_ids.reshape(-1).tolist() == [1, 3]
    assert np.allclose(got_scores.reshape(-1), [0.75, 0.25])

    # multi-token calls never shed (decode-only lever)
    n_shed = len(df.shed_calls)
    x2 = mx.random.normal((1, 2, 16))
    i2 = mx.array([[[1, 3], [0, 2]]], dtype=mx.uint32)
    sc2 = mx.array([[[0.6, 0.4], [0.5, 0.5]]], dtype=mx.float32)
    mx.eval(glu(x2, i2, sc2))
    assert len(df.shed_calls) == n_shed

    # score-less calls (stock unmixed path) never shed
    mx.eval(glu(x1, i1))
    assert len(df.shed_calls) == n_shed


def test_wrapper_scores_sink_on_stock_base(monkeypatch):
    """A base without the mix seam (an activation the installed kq cannot
    fuse) takes (x, indices) only: the wrapper advertises _kq_scores_sink so
    the block still hands over its routing weights, consumes them for
    miss-shed, strips them from every forwarded call and mixes shed
    survivors python-side (the block's weights cover the full routed
    set, so its own mix would be the wrong width)."""
    mx.random.seed(11)
    recorded = []
    glu, df = _stream_scores_glu(monkeypatch, recorded, stock=True)
    assert getattr(glu, "_kq_scores_sink", False)
    object.__setattr__(glu, "_kq_miss_shed", 0.9)

    x1 = mx.random.normal((1, 1, 16))
    i1 = mx.array([[[1, 3]]], dtype=mx.uint32)
    sc = mx.array([[[0.75, 0.25]]], dtype=mx.float32)

    # shed declines: scores reached the hook, base saw (x, indices) only,
    # unmixed full-set return leaves the mix to the block
    df.keep = None
    out = glu(x1, i1, sc)
    mx.eval(out)
    li, ids, scs, km = df.shed_calls[0]
    assert li == 3 and ids.tolist() == [1, 3] and km == 0.9
    assert np.allclose(scs, [0.75, 0.25])
    assert recorded[-1][0].reshape(-1).tolist() == [1, 3]
    assert out.shape == (1, 1, 2, 16)

    # shed engages: survivor mixed here with the token's full mass, the
    # reduced ndim tells the block to skip its own mix
    df.keep = np.array([False, True])
    out = glu(x1, i1, sc)
    mx.eval(out)
    assert recorded[-1][0].reshape(-1).tolist() == [3]
    assert out.shape == (1, 1, 16)
    ref = super(type(glu), glu).__call__(
        x1, mx.array([[[3]]], dtype=mx.uint32))
    assert np.allclose(np.array(out),
                       np.array(ref[..., 0, :]), atol=1e-6)

    # arena overflow after a shed: fallback runs the ORIGINAL routed set,
    # still without a scores positional
    df.overflow = True
    out = glu(x1, i1, sc)
    mx.eval(out)
    df.overflow = False
    assert recorded[-1][0].reshape(-1).tolist() == [1, 3]
    assert out.shape == (1, 1, 2, 16)


@pytest.mark.parametrize("stock", [False, True])
def test_wrapper_unmixed_scores_shed_keeps_per_expert_rows(monkeypatch, stock):
    """A block that norms each expert output before its own sum (muse-spark)
    hands scores over for miss-shed only. The base never sees them, even
    with the mix seam, and a shed returns one row per routed expert: the
    survivor's output at its place and zeros at the shed expert."""
    mx.random.seed(13)
    recorded = []
    glu, df = _stream_scores_glu(monkeypatch, recorded, stock=stock)
    object.__setattr__(glu, "_kq_miss_shed", 0.9)
    object.__setattr__(glu, "_kq_scores_unmixed", True)

    x1 = mx.random.normal((1, 1, 16))
    i1 = mx.array([[[1, 3]]], dtype=mx.uint32)
    sc = mx.array([[[0.25, 0.75]]], dtype=mx.float32)
    base = super(type(glu), glu).__call__

    df.keep = None
    out = glu(x1, i1, sc)
    mx.eval(out)
    assert df.shed_calls and np.allclose(df.shed_calls[-1][2], [0.25, 0.75])
    assert recorded[-1][0].reshape(-1).tolist() == [1, 3]
    assert recorded[-1][1] is None
    assert out.shape == (1, 1, 2, 16)

    df.keep = np.array([False, True])
    out = glu(x1, i1, sc)
    mx.eval(out)
    assert recorded[-1][0].reshape(-1).tolist() == [3]
    assert recorded[-1][1] is None
    assert out.shape == (1, 1, 2, 16)
    assert not np.array(mx.abs(out[..., 0, :]).sum())
    ref = base(x1, mx.array([[[3]]], dtype=mx.uint32))
    assert np.allclose(np.array(out[..., 1, :]), np.array(ref[..., 0, :]),
                       atol=1e-6)


def test_wrapper_layer_shed_returns_unmixed_zeros(monkeypatch):
    """A shed layer skips routing entirely - no stage, no gather - and
    returns unmixed zeros, so the block mixes nothing and still adds its
    shared expert; multi-token calls are exempt."""
    mx.random.seed(9)
    recorded = []
    glu, df = _stream_scores_glu(monkeypatch, recorded)
    object.__setattr__(glu, "_kq_layer_shed", 1.0)  # always shed

    x1 = mx.random.normal((1, 1, 16))
    i1 = mx.array([[[1, 3]]], dtype=mx.uint32)
    out = glu(x1, i1, mx.array([[[0.75, 0.25]]], dtype=mx.float32))
    mx.eval(out)
    assert out.shape == (1, 1, 2, 16)
    assert not np.array(mx.abs(out).sum())
    assert df._layer_shed_n == 1
    assert df.stage_calls == [] and recorded == []

    x2 = mx.random.normal((1, 2, 16))
    i2 = mx.array([[[1, 3], [0, 2]]], dtype=mx.uint32)
    mx.eval(glu(x2, i2))
    assert df.stage_calls and df._layer_shed_n == 1  # t=2 ran normally


@pytest.mark.parametrize("miss_shed", [None, 0.9])
@pytest.mark.parametrize("unmixed", [True, False])
def test_wrapper_layer_shed_keeps_the_top_expert(monkeypatch, capsys, unmixed,
                                                 miss_shed):
    """On a block with no shared expert a shed layer stages and runs only
    its top-scored expert, in place of miss-shed, wherever the top score
    sits. An unmixed block (Muse Spark) gets one row per routed expert,
    zeros at the others; a mixing base gets the token's full mass on that
    expert. A call without scores has no top expert: its layer runs in
    full and a one-time notice says so."""
    from gmlx.stream import expert_streaming

    monkeypatch.setattr(expert_streaming, "_UNSHED_NOTED", False)
    mx.random.seed(11)
    recorded = []
    glu, df = _stream_scores_glu(monkeypatch, recorded)
    object.__setattr__(glu, "_kq_layer_shed", 1.0)
    object.__setattr__(glu, "_kq_shed_keeps_top1", True)
    object.__setattr__(glu, "_kq_miss_shed", miss_shed)
    object.__setattr__(glu, "_kq_scores_unmixed", unmixed)
    base = super(type(glu), glu).__call__

    x1 = mx.random.normal((1, 1, 16))
    i1 = mx.array([[[1, 3]]], dtype=mx.uint32)
    for sc, top in (([0.25, 0.75], 3), ([0.75, 0.25], 1)):
        out = glu(x1, i1, mx.array([[sc]], dtype=mx.float32))
        mx.eval(out)
        assert df.shed_calls == []
        assert df.stage_calls[-1][1].reshape(-1).tolist() == [top]
        assert recorded[-1][0].reshape(-1).tolist() == [top]
        slot = [1, 3].index(top)
        if unmixed:
            assert recorded[-1][1] is None
            assert out.shape == (1, 1, 2, 16)
            assert not np.array(mx.abs(out[..., 1 - slot, :]).sum())
            ref = base(x1, mx.array([[[top]]], dtype=mx.uint32))
            assert np.allclose(np.array(out[..., slot, :]),
                               np.array(ref[..., 0, :]), atol=1e-6)
        else:
            assert np.allclose(recorded[-1][1].reshape(-1), [1.0], atol=1e-6)
    assert df._layer_shed_n == 2
    assert "run in full" not in capsys.readouterr().out

    out = glu(x1, i1)
    mx.eval(out)
    assert df._layer_shed_n == 2
    assert recorded[-1][0].reshape(-1).tolist() == [1, 3]
    assert np.allclose(np.array(out), np.array(base(x1, i1)), atol=1e-6)
    assert "run in full" in capsys.readouterr().out


def test_wrapper_layer_shed_runs_an_uncovered_layer_in_full(monkeypatch,
                                                          capsys):
    """A shed draw on a block with no shared expert, on a layer the decode
    feeder does not cover, has no arena to stage the top expert from: the
    layer runs in full instead of adding nothing, and a notice says so."""
    from gmlx.stream import expert_streaming

    monkeypatch.setattr(expert_streaming, "_UNSHED_NOTED", False)
    mx.random.seed(12)
    recorded = []
    glu, df = _stream_scores_glu(monkeypatch, recorded)
    object.__setattr__(glu, "_kq_layer_shed", 1.0)
    object.__setattr__(glu, "_kq_shed_keeps_top1", True)
    object.__setattr__(glu, "_kq_scores_unmixed", True)
    df.covers = lambda li: False
    base = super(type(glu), glu).__call__

    x1 = mx.random.normal((1, 1, 16))
    i1 = mx.array([[[1, 3]]], dtype=mx.uint32)
    out = glu(x1, i1, mx.array([[[0.25, 0.75]]], dtype=mx.float32))
    mx.eval(out)
    assert df._layer_shed_n == 0 and df.stage_calls == []
    assert recorded[-1][0].reshape(-1).tolist() == [1, 3]
    assert np.allclose(np.array(out), np.array(base(x1, i1)), atol=1e-5)
    assert "run in full" in capsys.readouterr().out


@pytest.mark.parametrize("top1", [False, True])
def test_wrapper_layer_shed_never_sheds_a_split_leaf(monkeypatch, top1):
    """A multi-token call whose routed union overflows the arena splits
    down to one-token leaves. Those leaves are prefill or verify work, so
    none of them sheds: the call matches the same call without the lever."""
    mx.random.seed(14)
    recorded = []
    glu, df = _stream_scores_glu(monkeypatch, recorded)
    object.__setattr__(glu, "_kq_shed_keeps_top1", top1)
    staged = df.stage

    def stage(li, ids):
        return None if np.unique(ids).size > 2 else staged(li, ids)

    df.stage = stage
    df.can_stage_smaller = lambda li: True
    df.note_split_rule = lambda split, ahead=False: None
    df.has_dead = lambda li: False

    x = mx.random.normal((1, 4, 16))
    i = mx.array([[[0, 1], [2, 3], [0, 1], [2, 3]]], dtype=mx.uint32)
    sc = mx.array([[[0.6, 0.4]] * 4], dtype=mx.float32)
    ref = glu(x, i, sc)
    mx.eval(ref)
    object.__setattr__(glu, "_kq_layer_shed", 1.0)
    out = glu(x, i, sc)
    mx.eval(out)
    assert df._layer_shed_n == 0
    assert np.array_equal(np.array(out), np.array(ref))


def test_available_ram_counts_active_file_cache(monkeypatch):
    """Reclaimable RAM counts the whole file-backed page cache (droppable
    without swap), not just the inactive queue - a machine full of hot GGUF
    cache used to look nearly out of RAM."""
    import subprocess
    out = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                                    1000.\n"
        "Pages active:                                600000.\n"
        "Pages inactive:                              200000.\n"
        "Pages speculative:                             5000.\n"
        "Pages purgeable:                                500.\n"
        "File-backed pages:                           700000.\n"
        "Anonymous pages:                             100000.\n"
    )

    class _R:
        stdout = out

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _R())
    import gmlx.memory.kernel as mem_kernel

    # vm_stat fallback
    monkeypatch.setattr(mem_kernel, "snapshot", lambda: None)
    monkeypatch.setattr(mem_kernel, "live_reclaimable_bytes", lambda: None)
    page = 16384
    assert gmlx.stream.budget._available_ram_bytes() == (1000 + 500 + 700000) * page
    # Strict no-victims set: free + purgeable + speculative only.
    assert gmlx.stream.budget._available_ram_bytes(include_inactive=False) == \
        (1000 + 500 + 5000) * page


def test_available_ram_fallback_without_file_backed_line(monkeypatch):
    import subprocess
    out = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                                    1000.\n"
        "Pages inactive:                              200000.\n"
        "Pages speculative:                             5000.\n"
        "Pages purgeable:                                500.\n"
    )

    class _R:
        stdout = out

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _R())
    import gmlx.memory.kernel as mem_kernel

    # vm_stat fallback
    monkeypatch.setattr(mem_kernel, "snapshot", lambda: None)
    monkeypatch.setattr(mem_kernel, "live_reclaimable_bytes", lambda: None)
    assert gmlx.stream.budget._available_ram_bytes() == \
        (1000 + 500 + 5000 + 200000) * 16384


def test_ensure_wired_releases_ring_once(monkeypatch, tmp_path):
    """First decode call swaps the wired budget: ring release fires exactly
    once, and wiring is deferred until then."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    calls = []
    feeder._release_ring = lambda: calls.append(1)
    assert feeder._mlock_deferred and feeder.locked_bytes == 0
    feeder.ensure_wired()
    assert calls == [1] and not feeder._mlock_deferred
    feeder.ensure_wired()
    assert calls == [1]


def test_lend_for_ring_shrinks_then_decode_restores(monkeypatch, tmp_path):
    """A post-decode prefill pass on a box whose free RAM is gone borrows
    wired budget: lend_for_ring eagerly shrinks every layer (keeping hot
    residents), and the next decode-sized call releases the ring again
    and regrows lazily."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    feeder.stage(0, np.array([0, 1, 2, 3]))
    feeder.stage(0, np.array([0, 1]))  # 0 and 1 hotter than 2 and 3
    feeder.stage(1, np.array([2]))
    released = []
    feeder._release_ring = lambda: released.append(1)
    feeder.ensure_wired()  # first decode: ring freed, arena wired
    assert released == [1]
    before = feeder.arena_bytes
    feeder._kernel_has_room = lambda n: False

    feeder.lend_for_ring(before // 2)
    assert feeder._lend_frac < 1.0
    assert feeder.arena_bytes == before // 2
    assert feeder._slots[0] == 2 and feeder._slots[1] == 2
    # Hot residents survived the shrink; the cold tail was dropped.
    assert feeder._slot_of[0][0] >= 0 and feeder._slot_of[0][1] >= 0
    assert feeder._slot_of[0][2] == -1 and feeder._slot_of[0][3] == -1
    for e in (0, 1):
        s = int(feeder._slot_of[0][e])
        for kind in _KINDS:
            assert _arena_slot(feeder, 0, kind, s) == _expert_bytes(0, kind, e)

    feeder.ensure_wired()  # next decode: repay the lend
    assert released == [1, 1]
    assert feeder._lend_frac == 1.0
    assert feeder._slots[0] == 2  # regrow is lazy...
    feeder.stage(0, np.array([0, 1]))
    assert feeder._slots[0] == 4  # ...at the layer's own stage call
    assert feeder.arena_bytes == before // 2 + 2 * feeder._per_expert[0]


class _FakeResidencySet:
    """mlx_kquant's residency calls on a model set: changes stage until a
    commit applies them in order. Like kq's, the set does not keep its
    buffers alive: one freed while a member or with a change staged lands
    in ``freed_live``. Records the thread of each commit. With a gate, the
    residency worker's calls wait for it (``waiting`` is set once one
    finds it closed). The worker's call number ``fail_at`` raises, and so
    does every erase of a buffer whose id is in ``bad``. With ``hold``,
    the worker's calls after that one wait for it (``holding`` is set
    once one does)."""

    def __init__(self, monkeypatch, gate=None):
        import mlx_kquant as kq

        self.members: set = set()
        self.staged: list = []
        self.commits: list = []
        self.freed_live: list = []
        self.gate = gate
        self.waiting = threading.Event()
        self.worker_calls = 0
        self.fail_at = None
        self.bad: set = set()
        self.hold = None
        self.holding = threading.Event()
        for name, fn in (("residency_insert", self.insert),
                         ("residency_erase", self.erase),
                         ("residency_commit", self.commit)):
            monkeypatch.setattr(kq, name, fn, raising=False)
        monkeypatch.setenv("GMLX_GPU_RESIDENT", "1")

    def _wait(self):
        if threading.current_thread().name != "gmlx-residency":
            return
        self.worker_calls += 1
        if self.gate is not None:
            if not self.gate.is_set():
                self.waiting.set()
            assert self.gate.wait(10)
        if self.worker_calls == self.fail_at:
            raise RuntimeError("residency set is gone")
        if (self.hold is not None and self.fail_at is not None
                and self.worker_calls > self.fail_at):
            self.holding.set()
            assert self.hold.wait(10)

    def _gone(self, k):
        if k in self.members or any(x == k for _, x in self.staged):
            self.freed_live.append(k)

    def insert(self, a):
        self._wait()
        weakref.finalize(a, self._gone, id(a))
        self.staged.append((True, id(a)))
        return True

    def erase(self, a):
        self._wait()
        if id(a) in self.bad:
            raise RuntimeError("residency set is gone")
        self.staged.append((False, id(a)))
        return True

    def commit(self):
        self._wait()
        for add, k in self.staged:
            if add:
                self.members.add(k)
            else:
                self.members.discard(k)
        self.staged.clear()
        self.commits.append(threading.current_thread().name)
        return True


def _arena_ids(feeder):
    return {id(a[0]) for a in feeder._arena.values()}


@pytest.mark.parametrize("worker", [True, False])
def test_a_regrown_layer_commits_off_the_decode_thread(monkeypatch, tmp_path,
                                                       worker):
    """The first decode's residency set and a repaid lend's regrow commit
    on the residency worker, so decode does not wait while pages wire. A
    lend's shrink commits on the calling thread, which needs the bytes
    now. GMLX_RESIDENCY_ASYNC=0 commits everything on the caller."""
    monkeypatch.setenv("GMLX_RESIDENCY_ASYNC", "1" if worker else "0")
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    rs = _FakeResidencySet(monkeypatch)
    feeder.stage(0, np.array([0, 1, 2, 3]))
    feeder._release_ring = lambda: None
    feeder.ensure_wired()
    feeder._kernel_has_room = lambda n: False
    feeder.lend_for_ring(feeder.arena_bytes // 2)
    feeder.ensure_wired()
    feeder.stage(0, np.array([0, 1]))
    assert feeder._slots[0] == 4
    feeder._residency_drain()
    main = threading.current_thread().name
    off = "gmlx-residency" if worker else main
    assert rs.commits == [off, main, main, off]
    assert rs.members == _arena_ids(feeder)
    assert rs.freed_live == []
    feeder.close()
    assert rs.members == set()


@pytest.mark.parametrize("mode", ["worker", "caller", "mlock-off"])
def test_a_grown_buffer_wires_on_the_worker(monkeypatch, tmp_path, mode):
    """A repaid lend's regrow wires its new buffers on the residency
    worker, so decode does not wait while pages lock. Once drained, every
    arena buffer is wired and recorded. GMLX_RESIDENCY_ASYNC=0 wires on the
    caller, as before, and GMLX_DECODE_ARENA_MLOCK=0 wires nothing."""
    from gmlx.stream import decode_feeder as dfm

    monkeypatch.setenv("GMLX_RESIDENCY_ASYNC", "0" if mode == "caller" else "1")
    feeder, rs = _lent(monkeypatch, tmp_path)
    real = dfm.lock_pages
    threads = []

    def lock_pages(mv):
        threads.append(threading.current_thread().name)
        return real(mv)

    monkeypatch.setattr(dfm, "lock_pages", lock_pages)
    if mode == "mlock-off":
        monkeypatch.setenv("GMLX_DECODE_ARENA_MLOCK", "0")
    feeder.stage(0, np.array([0, 1]))
    assert feeder._slots[0] == 4
    feeder._residency_drain()
    grown = {(0, k) for k in _KINDS}
    if mode == "mlock-off":
        assert threads == [] and not grown & set(feeder._locked)
    else:
        off = ("gmlx-residency" if mode == "worker"
               else threading.current_thread().name)
        assert threads == [off] * len(_KINDS)
        assert set(feeder._locked) == set(feeder._arena)
        assert feeder.locked_bytes == feeder.arena_bytes
    assert rs.freed_live == []
    feeder.close()


def test_a_buffer_replaced_during_its_wiring_is_unlocked(monkeypatch,
                                                         tmp_path):
    """The worker wires a grown buffer while decode may replace it. A
    buffer no longer the layer's when its lock lands is unlocked again and
    left out of the record, so a later unlock never names a freed range
    and the current buffer still wires."""
    from gmlx.stream import decode_feeder as dfm

    feeder, _ = _lent(monkeypatch, tmp_path)
    feeder._residency_drain()
    key = (0, _KINDS[0])
    stale = feeder._arena[key]
    feeder._munlock_buf(key)
    unlocked = []
    real_lock, real_unlock = dfm.lock_pages, dfm.unlock_pages

    def lock_pages(mv):
        entry = real_lock(mv)
        feeder._arena[key] = (stale[0], bytearray(len(stale[1])))
        return entry

    def unlock_pages(entry):
        unlocked.append(entry)
        real_unlock(entry)

    monkeypatch.setattr(dfm, "lock_pages", lock_pages)
    monkeypatch.setattr(dfm, "unlock_pages", unlock_pages)
    feeder._wire_grown(key, stale)
    assert key not in feeder._locked
    assert len(unlocked) == 1 and unlocked[0][1] == len(stale[1])
    feeder._arena[key] = stale
    feeder.close()


def test_a_buffer_is_wired_and_counted_once(monkeypatch, tmp_path):
    """A seed thread and the worker can wire the same grown buffer. A
    recorded buffer is not locked again, and a lock that lands after
    another thread recorded the buffer is undone, so the record holds one
    entry and locked_bytes counts it once."""
    from gmlx.stream import decode_feeder as dfm

    feeder, _ = _lent(monkeypatch, tmp_path)
    feeder._residency_drain()
    key = (0, _KINDS[0])
    a = feeder._arena[key]
    calls, unlocked = [], []
    real_lock, real_unlock = dfm.lock_pages, dfm.unlock_pages

    def lock_pages(mv):
        calls.append(1)
        return real_lock(mv)

    def unlock_pages(entry):
        unlocked.append(entry)
        real_unlock(entry)

    monkeypatch.setattr(dfm, "lock_pages", lock_pages)
    monkeypatch.setattr(dfm, "unlock_pages", unlock_pages)
    feeder._wire_grown(key, a)  # recorded already
    assert calls == [] and unlocked == []
    feeder._munlock_buf(key)
    unlocked.clear()

    def racing_lock(mv):
        monkeypatch.setattr(dfm, "lock_pages", lock_pages)
        assert feeder._mlock_buf(key)  # another thread records it first
        return lock_pages(mv)

    monkeypatch.setattr(dfm, "lock_pages", racing_lock)
    feeder._wire_grown(key, a)
    assert len(calls) == 2 and len(unlocked) == 1
    assert feeder.locked_bytes == sum(n for _, n in feeder._locked.values())
    assert set(feeder._locked) == set(feeder._arena)
    feeder.close()


def test_a_queued_wiring_job_does_not_keep_its_feeder(monkeypatch, tmp_path):
    """A wiring job still queued when its model unloads holds the feeder
    weakly: the feeder is collected and closes, and the job then does
    nothing."""
    import gc

    gate = threading.Event()
    gate.set()
    feeder, rs = _lent(monkeypatch, tmp_path, n_layers=3, gate=gate)
    feeder._residency_drain()
    gate.clear()
    feeder.stage(0, np.array([0, 1]))  # its commit waits at the gate
    assert rs.waiting.wait(10)
    feeder.stage(1, np.array([0, 1]))  # its wiring jobs queue behind it
    assert feeder._rworker._jobs
    worker = feeder._rworker._thread
    ref = weakref.ref(feeder)
    box = [feeder]
    del feeder
    _within(lambda: (box.clear(), gc.collect()))
    assert ref() is None
    gate.set()
    worker.join(10)
    assert not worker.is_alive()
    gc.collect()
    assert rs.members == set()  # the collected feeder closed
    assert rs.freed_live == []


def test_the_worker_keeps_no_buffer_it_wired(monkeypatch, tmp_path):
    """A wiring job holds its buffer only until it runs. The next lend's
    shrink then frees the grown buffers at once, so the ring gets their
    memory."""
    import gc

    feeder, rs = _lent(monkeypatch, tmp_path)
    feeder.stage(0, np.array([0, 1]))
    feeder._residency_drain()
    grown = [(0, k) for k in _KINDS]
    assert set(grown) <= set(feeder._locked)
    refs = [weakref.ref(feeder._arena[k][0]) for k in grown]
    feeder.lend_for_ring(feeder.arena_bytes // 2)
    assert feeder._slots[0] < 4
    gc.collect()
    assert [r() is None for r in refs] == [True] * len(refs)
    assert rs.freed_live == []
    feeder.close()


def test_a_shrink_commits_after_the_queued_regrow(monkeypatch, tmp_path):
    """A shrink waits for the worker's queued changes before making its
    own, so a buffer a regrow added and the shrink replaced never stays in
    the set."""
    gate = threading.Event()
    gate.set()
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    rs = _FakeResidencySet(monkeypatch, gate)
    feeder.stage(0, np.array([0, 1, 2, 3]))
    feeder._release_ring = lambda: None
    feeder.ensure_wired()
    feeder._kernel_has_room = lambda n: False
    feeder.lend_for_ring(feeder.arena_bytes // 2)
    feeder.ensure_wired()
    gate.clear()
    feeder.stage(0, np.array([0, 1]))  # the regrow waits at the gate
    opener = threading.Timer(0.2, gate.set)
    opener.start()
    feeder.lend_for_ring(feeder.arena_bytes // 2)
    opener.join()
    assert feeder._slots[0] < 4
    feeder._residency_drain()
    assert rs.commits[-2:] == ["gmlx-residency",
                               threading.current_thread().name]
    assert rs.members == _arena_ids(feeder)
    feeder.close()


def test_close_empties_the_set_after_a_queued_regrow(monkeypatch, tmp_path):
    gate = threading.Event()
    gate.set()
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    rs = _FakeResidencySet(monkeypatch, gate)
    feeder.stage(0, np.array([0, 1, 2, 3]))
    feeder._release_ring = lambda: None
    feeder.ensure_wired()
    feeder._kernel_has_room = lambda n: False
    feeder.lend_for_ring(feeder.arena_bytes // 2)
    feeder.ensure_wired()
    gate.clear()
    feeder.stage(0, np.array([0, 1]))  # the regrow waits at the gate
    opener = threading.Timer(0.2, gate.set)
    opener.start()
    feeder.close()
    opener.join()
    assert rs.members == set()


def _lent(monkeypatch, tmp_path, n_layers=2, gate=None):
    """A wired feeder whose layers each lent half their slots to the ring
    and are owed them back: a layer's next stage() call regrows it."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4,
                             n_layers=n_layers)
    rs = _FakeResidencySet(monkeypatch, gate)
    feeder.stage(0, np.array([0, 1, 2, 3]))
    feeder._release_ring = lambda: None
    feeder.ensure_wired()
    feeder._kernel_has_room = lambda n: False
    feeder.lend_for_ring(feeder.arena_bytes // 2)
    feeder.ensure_wired()
    return feeder, rs


def test_old_buffers_waiting_on_the_worker_stay_within_a_layer(monkeypatch,
                                                               tmp_path):
    """Every layer regrows in one forward while the worker is still
    committing. A grow that would leave more than one layer's stacks of
    old buffers waiting on the worker waits for it first, so the old and
    new arenas never coexist whole."""
    from gmlx.stream import decode_feeder as dfm

    gate = threading.Event()
    gate.set()
    feeder, rs = _lent(monkeypatch, tmp_path, n_layers=4, gate=gate)
    real_drain = dfm._ResidencyWorker.drain

    def drain(self):
        gate.set()
        real_drain(self)

    monkeypatch.setattr(dfm._ResidencyWorker, "drain", drain)
    gate.clear()
    held = []
    for li in range(4):
        feeder.stage(li, np.array([0, 1]))
        held.append(feeder._rworker.held)
    assert [feeder._slots[li] for li in range(4)] == [4] * 4
    assert 0 < max(held) <= 4 * sum(_STRIDE.values())
    feeder._residency_drain()
    assert rs.members == _arena_ids(feeder)
    assert rs.freed_live == []
    feeder.close()


def test_a_ring_share_repay_regrows_without_waiting_on_the_worker(
        monkeypatch, tmp_path):
    """At the first decode every lent layer is owed its slots back and
    regrows from one slot while the worker is still committing the
    arena's wiring. None of those grows waits for the worker."""
    from gmlx.stream import decode_feeder as dfm

    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4,
                             n_layers=4, ring_share=9 * per_expert)
    gate = threading.Event()
    rs = _FakeResidencySet(monkeypatch, gate)
    lent = sorted(feeder._lent)
    assert len(lent) == 3 and {feeder._slots[li] for li in lent} == {1}
    drains = []
    real_drain = dfm._ResidencyWorker.drain

    def drain(self):
        drains.append(1)
        gate.set()
        real_drain(self)

    monkeypatch.setattr(dfm._ResidencyWorker, "drain", drain)
    feeder._release_ring = lambda: None
    feeder.ensure_wired()  # the wiring commit waits at the gate
    for li in lent:
        feeder.stage(li, np.array([0, 1]))
    assert [feeder._slots[li] for li in lent] == [4] * 3
    assert drains == []
    gate.set()
    feeder._residency_drain()
    assert rs.members == _arena_ids(feeder)
    assert rs.freed_live == []
    feeder.close()


def _within(fn, timeout=10):
    """Run fn on a helper thread, so a wait on a dead worker fails the
    test instead of hanging it."""
    err = []

    def run():
        try:
            fn()
        except BaseException as e:  # noqa: BLE001 - re-raised below
            err.append(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "waited on a dead residency worker"
    if err:
        raise err[0]


@pytest.mark.parametrize("then", ["drain", "collect", "persistent"])
def test_a_failed_worker_erases_what_it_removed(monkeypatch, tmp_path,
                                                capsys, then):
    """A residency call that raises on the worker leaves the set's state
    unknown. The worker erases the buffers its failed and queued changes
    remove, then wakes a waiting drain, so they are freed as non-members.
    If that erase raises too, it keeps them all until exit. Later changes
    commit on the calling thread."""
    import gc

    from gmlx.stream import decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PARKED", [])
    gate = threading.Event()
    gate.set()
    feeder, rs = _lent(monkeypatch, tmp_path, n_layers=3, gate=gate)
    olds = [feeder._arena[(li, k)][0] for li in (0, 1) for k in _KINDS]
    removed = [weakref.ref(a) for a in olds]
    gate.clear()
    feeder.stage(0, np.array([0, 1]))  # the regrow waits at the gate
    assert rs.waiting.wait(10)
    feeder.stage(1, np.array([0, 1]))  # queued behind it
    # The held erase and the insert after it go through, the next raises.
    rs.fail_at = rs.worker_calls + 2
    if then == "persistent":
        rs.bad.add(id(olds[1]))
    del olds
    added = id(feeder._arena[(0, "gate")][0])
    if then == "drain":
        rs.hold = threading.Event()
    threading.Timer(0.2, gate.set).start()
    box = [feeder]
    del feeder

    if then == "drain":
        drained = threading.Event()
        t = threading.Thread(
            target=lambda: (box[0]._residency_drain(), drained.set()),
            daemon=True)
        t.start()
        assert rs.holding.wait(10)
        assert not drained.wait(0.2)  # the drain waits for the erase
        rs.hold.set()
        assert drained.wait(10)
        t.join(10)

    def drain_then_change():
        box[0]._residency_drain()  # waits while the worker fails
        assert box[0]._rworker.held == 0
        # the queued layer's wiring still ran
        assert set(box[0]._locked) == set(box[0]._arena)
        box[0].stage(2, np.array([0, 1]))
        assert rs.commits[-1] == threading.current_thread().name
        assert added in rs.members  # the failed batch's insert stays
        box[0].close()

    if then != "collect":
        _within(drain_then_change)
    box[0]._rworker._thread.join(10)
    out = capsys.readouterr().out
    assert "residency worker failed (RuntimeError('residency set is gone'))" \
        in out
    _within(lambda: (box.clear(), gc.collect()))
    alive = [r() is not None for r in removed]
    assert alive == [then == "persistent"] * len(removed)
    assert ("erase failed again" in out) == (then == "persistent")
    assert rs.freed_live == []


def test_a_failure_in_the_collectors_close_frees_no_member(monkeypatch,
                                                           tmp_path, capsys):
    """The collector's close queues the arena's erase on the worker and
    returns. If a call in that batch raises, the worker still erases the
    arena before the last reference to it goes."""
    import gc

    from gmlx.stream import decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PARKED", [])
    gate = threading.Event()
    gate.set()
    feeder, rs = _lent(monkeypatch, tmp_path, n_layers=2, gate=gate)
    feeder._residency_drain()
    arena = [weakref.ref(a[0]) for a in feeder._arena.values()]
    gate.clear()
    feeder.close(wait=False)  # the finalizer's form
    assert rs.waiting.wait(10)
    rs.fail_at = rs.worker_calls + 1
    worker = feeder._rworker._thread
    box = [feeder]
    del feeder
    _within(lambda: (box.clear(), gc.collect()))
    gate.set()
    worker.join(10)
    assert not worker.is_alive()
    gc.collect()
    assert "residency worker failed (RuntimeError('residency set is gone'))" \
        in capsys.readouterr().out
    assert [r() is None for r in arena] == [True] * len(arena)
    assert rs.members == set()
    assert rs.freed_live == []


def test_daemon_pool_releases_callable_before_waking_waiter():
    """A DaemonPool worker drops its reference to the submitted callable
    before set_result wakes waiters, so a thread preempted during
    completion cannot keep a closed feeder alive."""
    from gmlx.stream.feeder_common import DaemonPool

    start = threading.Event()
    in_cb = threading.Event()
    release = threading.Event()

    class _Holder:
        def work(self, payload):
            assert start.wait(10)
            return payload.value

    class _Arg:
        def __init__(self, value):
            self.value = value

    pool = DaemonPool(1)
    try:
        holder = _Holder()
        arg = _Arg(42)
        ref = weakref.ref(holder)
        arg_ref = weakref.ref(arg)
        fut = pool.submit(holder.work, arg)
        del holder, arg

        def _pause(_f):
            in_cb.set()
            release.wait(10)

        fut.add_done_callback(_pause)
        start.set()
        assert in_cb.wait(10)
        assert fut.result(timeout=10) == 42
        gc.collect()
        assert ref() is None
        assert arg_ref() is None
    finally:
        start.set()
        release.set()
        pool.shutdown(wait=True)


def test_lend_is_noop_while_the_kernel_has_the_room(monkeypatch, tmp_path):
    """The budget keeps the ring's room out of the arena, so a rebuild on
    a box that still has that room borrows nothing."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    feeder.stage(0, np.array([0, 1, 2, 3]))
    feeder._release_ring = lambda: None
    feeder.ensure_wired()
    before = feeder.arena_bytes
    asked = []
    feeder._kernel_has_room = lambda n: asked.append(n) or True
    feeder.lend_for_ring(before // 2)
    assert asked == [before // 2]
    assert feeder._lend_frac == 1.0 and feeder.arena_bytes == before


def test_ring_share_lends_cold_layers_whole_at_each_prefill(
        monkeypatch, tmp_path):
    """The arena holds the prefill ring's room while decoding. Each
    prefill that rebuilds the ring shrinks the coldest layers to one slot,
    keeping their hottest resident, even while the kernel has room; the
    next decode releases the ring and they refill. The first prefill
    starts lent, so the ring and the arena never sum past the budget."""
    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4,
                             ring_share=3 * per_expert)
    assert feeder.nominal_bytes == 8 * per_expert
    assert feeder._lent == {0} and feeder._slots == {0: 1, 1: 4}
    assert feeder.arena_bytes == 5 * per_expert
    released = []
    feeder._release_ring = lambda: released.append(1)
    feeder.stage(0, np.array([0]))  # first prefill: still lent
    assert feeder._slots[0] == 1
    feeder.ensure_wired()  # first decode
    assert released == [1] and not feeder._lent
    for ids in ([0, 1], [0, 1], [0, 1], [0, 1]):
        feeder.stage(0, np.array(ids))  # regrows, then hits
    assert feeder._slots[0] == 4
    for ids in ([0, 1], [2, 3], [0]):
        feeder.stage(1, np.array(ids))  # mostly misses: the colder layer
    feeder._kernel_has_room = lambda n: True

    feeder.lend_for_ring(3 * per_expert)
    assert feeder._lent == {1} and feeder._slots == {0: 4, 1: 1}
    assert feeder.arena_bytes == 5 * per_expert
    assert feeder._arena_bytes_at(0) == 5 * per_expert  # pressure sizes
    s = int(feeder._slot_of[1][0])
    assert s == 0 and (feeder._slot_of[1] >= 0).sum() == 1
    for kind in _KINDS:
        assert _arena_slot(feeder, 1, kind, s) == _expert_bytes(1, kind, 0)

    feeder.ensure_wired()  # next decode: the ring goes, layer 1 refills
    assert released == [1, 1] and not feeder._lent
    feeder.stage(1, np.array([0, 2]))
    assert feeder._slots[1] == 4
    assert feeder.arena_bytes == 8 * per_expert
    feeder.lend_for_ring(3 * per_expert)  # every prefill lends again
    assert feeder._ring_lends == 2 and feeder._slots[1] == 1


def test_ring_share_lend_joins_inflight_prestage(monkeypatch, tmp_path):
    """A lend never frees a buffer a prestage read still writes into: it
    joins the layer's reads, then shrinks it."""
    import threading
    import time

    import gmlx.stream.decode_feeder as dfm

    monkeypatch.setattr(dfm, "_PAGE", 16)
    monkeypatch.setenv("GMLX_DECODE_READ_TIMEOUT", "5")
    release = threading.Event()
    real = dfm.read_range
    blocked = {64, 320, 560}  # layer 0, expert 1: gate/up/down slices

    entered = []

    def gated(fd, mv, off):
        if off in blocked:
            entered.append(off)
            release.wait(5)
        real(fd, mv, off)

    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4,
                             ring_share=3 * per_expert)
    feeder._release_ring = lambda: None
    feeder.ensure_wired()
    feeder.stage(0, np.array([0]))
    feeder.stage(1, np.array([0]))
    feeder.stage(1, np.array([0]))  # layer 1 hotter: layer 0 is lent
    monkeypatch.setattr(dfm, "read_range", gated)
    feeder.prestage(0, np.array([[1]]))
    assert 1 in feeder._pending[0]
    deadline = time.time() + 5  # all 3 reads inside the gate, not cancellable
    while len(entered) < 3 and time.time() < deadline:
        time.sleep(0.005)
    threading.Timer(0.05, release.set).start()
    feeder.lend_for_ring(3 * per_expert)
    assert release.is_set() and not feeder._pending.get(0)
    assert feeder._lent == {0} and feeder._slots == {0: 1, 1: 4}


def test_ring_share_repays_at_a_wide_call_on_the_first_layer(
        monkeypatch, tmp_path):
    """Batched and speculative decode never send a one-token call. A
    multi-token call the arena serves at the forward's first layer repays
    the lend; one at a later layer of a ring pass does not, and neither
    does one routed to more experts than the layer holds repaid, which
    takes the ring anyway. A lent layer never splits: its pieces would
    bottom out at one-token fallbacks."""
    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=3,
                             ring_share=2 * per_expert)
    feeder._release_ring = lambda: True
    assert feeder._lent == {0}
    assert not feeder.can_stage_smaller(0) and feeder.can_stage_smaller(1)
    fits, wide = np.array([[0, 1], [2, 1]]), np.array([[0, 1], [2, 3]])
    feeder.ensure_wired()  # first decode
    feeder._kernel_has_room = lambda n: True
    feeder.lend_for_ring(2 * per_expert)  # the next prefill
    assert feeder._lent == {0}
    assert feeder.repay_at(0, fits, ring_ok=True)
    assert not feeder.repay_at(1, fits, ring_ok=True)
    assert not feeder.repay_at(0, wide, ring_ok=True)
    # Too narrow for the ring: it falls back off the arena either way.
    assert feeder.repay_at(0, wide)
    feeder.ensure_wired()
    assert not feeder._lent and not feeder.repay_at(0, fits)
    assert feeder.can_stage_smaller(0)
    feeder.stage(0, np.array([0, 1]))
    assert feeder.at_target(0) and feeder._slots[0] == 3


@pytest.mark.parametrize("share", [0, 2])
def test_a_wide_first_decode_wires_the_arena(monkeypatch, tmp_path, share):
    """Batched and speculative decode never send a one-token call. Their
    first call at the first layer runs the one-time wiring and repays any
    ring lend, even one routed past the layer's slots."""
    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=3,
                             ring_share=share * per_expert)
    released = []
    feeder._release_ring = lambda: released.append(1) or True
    fits, wide = np.array([[0, 1], [2, 1]]), np.array([[0, 1], [2, 3]])
    assert feeder._mlock_deferred and bool(feeder._lent) == bool(share)
    assert not feeder.repay_at(1, fits)
    assert feeder.repay_at(0, wide, ring_ok=True)
    feeder.ensure_wired()
    assert not feeder._mlock_deferred and released == [1]
    assert not feeder._lent and set(feeder._locked) == set(feeder._arena)
    assert not feeder.repay_at(0, fits)


def test_regrow_after_a_quarantined_ring_asks_for_its_step(
        monkeypatch, tmp_path):
    """After a quarantined ring every layer holds a share less. A
    pressure regrow asks only for the bytes its step adds at that size."""
    import gmlx.stream.budget as budget

    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4,
                             ring_share=3 * per_expert)
    feeder._release_ring = lambda: False
    feeder.ensure_wired()
    for li in (0, 1):
        feeder.stage(li, np.array([0, 1]))
    assert feeder.arena_bytes == 4 * per_expert
    monkeypatch.setattr(budget, "unwired_ram_bytes", lambda: 1 << 40)
    feeder.governor_evict(1 / 3)
    assert feeder._pressure_steps == 1
    assert feeder.arena_bytes == 2 * per_expert
    monkeypatch.setattr(budget, "_ram_floor_bytes", lambda ram: 0)
    monkeypatch.setattr(budget, "kernel_floor_bytes", lambda: 0)
    monkeypatch.setattr(budget, "unwired_ram_bytes",
                        lambda: 2 * per_expert)
    monkeypatch.setattr(feeder, "_governor_room_ok", lambda need: True)
    assert feeder._regrow_headroom_ok()


def test_the_ring_lend_counts_other_apps_memory_as_room(monkeypatch):
    # Apps hold the RAM beside a streamed model: free and the page cache
    # read near empty, but the kernel compresses their memory for the
    # ring, so the arena keeps its layers at prefill.
    import gmlx.memory.kernel as kv
    import gmlx.stream.budget as budget

    monkeypatch.setattr(budget, "kernel_floor_bytes", lambda: 4e9)
    monkeypatch.setattr(kv, "unwired_bytes", lambda: 40e9)
    monkeypatch.setattr(kv, "reclaimable_bytes", lambda: 1e9)
    monkeypatch.setattr(kv, "live_reclaimable_bytes", lambda: 1e9)
    from gmlx.stream.decode_feeder import DecodeFeeder

    assert DecodeFeeder._kernel_has_room(10 << 30)
    monkeypatch.setattr(kv, "unwired_bytes", lambda: 12e9)
    assert not DecodeFeeder._kernel_has_room(10 << 30)


def test_ring_back_before_a_refill_lends_the_same_layers(
        monkeypatch, tmp_path):
    """The ring can come back before the lent layers stage again, as when
    a wide call that overflows the first layer takes the ring. The new
    lend keeps the layers still at one slot and empties no more, so the
    arena stays at its nominal size less one share."""
    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=3,
                             n_layers=6, ring_share=2 * per_expert)
    feeder._release_ring = lambda: True
    feeder._kernel_has_room = lambda n: True
    lent = set(feeder._lent)
    assert len(lent) == 1
    # The other layers read colder, but emptying one would cost hits.
    feeder._layer_lookups = dict.fromkeys(range(6), 10)
    feeder._layer_hits = {li: 10 if li in lent else 0 for li in range(6)}
    for _ in range(4):
        feeder.ensure_wired()  # repaid, but no layer stages before:
        feeder.lend_for_ring(2 * per_expert)  # the next prefill
        assert feeder._lent == lent
        assert feeder.arena_bytes == feeder.nominal_bytes - 2 * per_expert


def test_ring_back_in_a_wide_forward_holds_the_lend(monkeypatch, tmp_path):
    """A wide call fits the first layer and repays, then a later layer
    overflows and takes the ring. The wide forwards after it keep the
    lend for a hold of 1, 2, 4 and on up to 16 forwards rather than
    release and rebuild the ring every step. A prefill starts no hold and
    resets it to one forward."""
    import gmlx.stream.decode_feeder as dfm

    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=3,
                             n_layers=3, ring_share=2 * per_expert)
    released = []
    feeder._release_ring = lambda: released.append(1) or True
    feeder._kernel_has_room = lambda n: True
    feeder.ensure_wired()  # first decode

    def prefill():
        feeder.forward_start(0)
        feeder.lend_for_ring(2 * per_expert)

    prefill()
    fits = np.array([[0], [1]])

    def forward(overflows):
        feeder.forward_start(0)
        if not feeder.repay_at(0, fits, ring_ok=True):
            return False
        feeder.ensure_wired()
        if overflows:  # a later layer takes the ring
            feeder.forward_start(2)
            feeder.lend_for_ring(2 * per_expert)
        return True

    assert dfm._HOLD_FORWARDS == 16
    holds = [1, 2, 4, 8, 16, 16]
    repaid = [forward(True) for _ in range(sum(holds) + len(holds))]
    assert repaid == [x for h in holds for x in [True] + [False] * h]
    assert len(released) == 1 + len(holds)
    assert forward(False)  # this forward fits every layer
    prefill()
    assert forward(True)  # a short hold again
    assert [forward(True) for _ in range(4)] == [False, True, False, False]
    feeder.ensure_wired()  # a one-token forward
    prefill()
    assert forward(True)


def test_a_call_the_layer_cannot_hold_does_not_regrow_it(
        monkeypatch, tmp_path):
    """A repaid layer regrows at its next stage() call, unless the call
    routes to more experts than the grown layer holds: it is refused
    either way, and the next lend would shrink the layer again."""
    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=3,
                             ring_share=2 * per_expert)
    feeder._release_ring = lambda: True
    assert feeder._lent == {0}
    feeder.ensure_wired()
    assert feeder.stage(0, np.array([0, 1, 2, 3])) is None
    assert feeder._slots[0] == 1
    assert feeder.stage(0, np.array([0, 1])) is not None
    assert feeder._slots[0] == 3


def test_ring_share_lend_waits_for_queued_gathers(monkeypatch, tmp_path):
    """A prestage read that wedges while the lend joins it zeroes its
    slot, so the gathers already queued on the GPU finish first."""
    import gmlx.stream.decode_feeder as dfm

    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4,
                             ring_share=3 * per_expert)
    feeder._release_ring = lambda: True
    feeder.ensure_wired()
    order = []
    monkeypatch.setattr(dfm, "_sync_gpu", lambda: order.append("sync"))
    feeder._pending[0] = {1: None}
    monkeypatch.setattr(
        feeder, "_settle_pending",
        lambda li, uniq: order.append("settle") or feeder._pending[li].clear())
    feeder._kernel_has_room = lambda n: True
    feeder.lend_for_ring(3 * per_expert)
    assert feeder._lent == {0} and order[:2] == ["sync", "settle"]


def test_quarantined_ring_spreads_the_lend(monkeypatch, tmp_path):
    """A ring that cannot release keeps its slots for good. Every layer
    gives up its share of that room, so the lent layer serves calls from
    the arena again and nothing lends again."""
    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4,
                             ring_share=3 * per_expert)
    calls = []
    feeder._release_ring = lambda: calls.append(1) or False
    assert feeder._lent == {0}
    feeder.ensure_wired()
    assert not feeder._lent and feeder._ring_share == 0
    assert feeder._slots[1] == 2  # shrunk before layer 0 regrows
    assert feeder.stage(0, np.array([0, 1])) is not None
    assert feeder._slots == {0: 2, 1: 2}
    assert feeder.arena_bytes <= feeder.nominal_bytes - 3 * per_expert
    feeder.ensure_wired()  # no retry of a dead ring on every token
    assert calls == [1] and not feeder.repay_at(0, np.array([0, 1]))
    feeder._kernel_has_room = lambda n: True
    feeder.lend_for_ring(3 * per_expert)
    assert feeder._slots == {0: 2, 1: 2} and feeder._ring_lends == 0


def test_layer_wires_at_its_first_stage_call(monkeypatch, tmp_path):
    """Before the one-time wiring pass, a layer wires when it first
    stages, so its filled slots are never left for the kernel to swap."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    assert feeder._mlock_deferred and not feeder._locked
    feeder.stage(0, np.array([0, 1]))
    assert set(feeder._locked) == {(0, k) for k in feeder._layers[0]}
    wired = feeder.locked_bytes
    feeder.stage(0, np.array([2]))  # once per layer, not per call
    assert feeder.locked_bytes == wired
    feeder.ensure_wired()  # the wiring pass takes the rest, once
    assert set(feeder._locked) == set(feeder._arena)


def test_lend_before_first_decode_is_noop(monkeypatch, tmp_path):
    """Before the first decode the ring and the cold (unwired) arena
    already coexist; there is nothing to lend."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path)
    assert feeder._mlock_deferred
    feeder.lend_for_ring(10**12)
    assert feeder._lend_frac == 1.0 and feeder._slots[0] == 2


def test_lend_skips_wedged_layers(monkeypatch, tmp_path):
    """A wedged layer never resizes (the zombie read may still write into
    its buffer); the lend shrinks the others and leaves it alone."""
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    feeder.stage(0, np.array([0, 1]))
    feeder.stage(1, np.array([0, 1]))
    feeder._release_ring = lambda: None
    feeder.ensure_wired()
    feeder._wedged_layers.add(0)
    feeder._kernel_has_room = lambda n: False
    feeder.lend_for_ring(feeder.arena_bytes // 2)
    assert feeder._slots[0] == 4 and feeder._slots[1] == 2


def test_ring_lent_at_birth_repaid_at_first_decode(monkeypatch, tmp_path):
    """The prefill ring is born out of the arena's budget: slots start at
    the lent target and regrow only once ensure_wired drops the ring."""
    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(
        monkeypatch, tmp_path, slots_per_layer=4, lend_bytes=2 * per_expert)
    assert feeder.nominal_bytes == 8 * per_expert
    assert feeder._slots == {0: 3, 1: 3}
    assert feeder.arena_bytes == 6 * per_expert
    feeder.stage(0, np.array([0, 1]))
    assert feeder._slots[0] == 3
    feeder.ensure_wired()
    feeder.stage(0, np.array([0, 1]))
    assert feeder._slots == {0: 4, 1: 3}
    assert feeder.arena_bytes == 7 * per_expert


def test_governor_evict_maps_the_fraction_onto_the_remaining_ladder(
        monkeypatch, tmp_path):
    """Sitting one step down, a first-dip fraction that rounds to one
    step of the whole ladder must still take the next step; the old
    absolute mapping returned 0 and the governor freed nothing."""
    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    for e in (0, 1, 2, 0):
        feeder.stage(0, np.array([e]))
    assert feeder.governor_evict(0.3) == 2 * per_expert  # one step
    assert feeder._pressure_steps == 1
    assert feeder.governor_evict(0.08) == 2 * per_expert  # the next step
    assert feeder._pressure_steps == 2


def test_governor_evict_walks_the_ladder(monkeypatch, tmp_path):
    per_expert = sum(_STRIDE.values())
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    for e in (0, 1, 2, 0):
        feeder.stage(0, np.array([e]))
    floor = 2 * per_expert  # one slot per layer
    assert feeder.governor_bytes() == feeder.arena_bytes - floor
    assert feeder.governor_evict(0.5) == 4 * per_expert  # two steps
    assert feeder._slots == {0: 2, 1: 2}
    # a small fraction of what is left still takes the last step
    assert feeder.governor_evict(0.1) == 2 * per_expert
    assert feeder.arena_bytes == floor and feeder.governor_bytes() == 0
    assert feeder.governor_evict(1.0) == 0
    assert feeder.governor_evict(0.4) == 0  # never steps back up
    assert feeder.locked_bytes == 0  # not wired yet: resize must not mlock
    s = int(feeder._slot_of[0][0])  # the hottest expert survives
    assert s >= 0
    for kind in _KINDS:
        assert _arena_slot(feeder, 0, kind, s) == _expert_bytes(0, kind, 0)


def test_regrow_waits_for_governor_room(monkeypatch, tmp_path):
    import gmlx.stream.budget as budget

    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    # The regrow gate reads the mach counters first; the loader's vm_stat
    # sum is only the fallback. Patch the read the gate takes, or the test
    # follows the runner's free RAM.
    monkeypatch.setattr(budget, "unwired_ram_bytes", lambda: 1 << 40)
    feeder.governor_evict(1 / 3)
    assert feeder._pressure_steps == 1
    need = feeder._arena_bytes_at(0) - feeder.arena_bytes
    feeder._room_bytes = 10 << 30
    head = {"v": need + (5 << 30) - 1}
    monkeypatch.setattr(budget, "governor_headroom_bytes", lambda: head["v"])
    assert not feeder._regrow_headroom_ok()
    head["v"] = need + (5 << 30)
    assert feeder._regrow_headroom_ok()
    head["v"] = None
    assert feeder._regrow_headroom_ok()


def test_governor_shrink_regrows_with_pressure_polling_off(monkeypatch, tmp_path):
    import gmlx.stream.budget as budget

    level = {"v": 4}  # would shrink further if the level were read
    _pressure_setup(monkeypatch, level, regrow_polls=2)
    monkeypatch.setattr(budget, "unwired_ram_bytes", lambda: 1 << 40)
    monkeypatch.setattr(budget, "governor_headroom_bytes", lambda: None)
    feeder, _ = _make_feeder(monkeypatch, tmp_path, slots_per_layer=4)
    assert not feeder._pressure_on
    feeder.governor_evict(1 / 3)
    assert feeder._pressure_steps == 1 and feeder._slots[0] == 3
    feeder.stage(0, np.array([0]))
    feeder.stage(0, np.array([0]))
    assert feeder._pressure_steps == 0
    feeder.stage(0, np.array([0]))
    assert feeder._slots[0] == 4
    feeder.stage(0, np.array([0]))
    assert feeder._pressure_steps == 0  # the level stays unread


def test_prefill_ring_reason(monkeypatch, tmp_path):
    from gmlx.stream.budget import _prefill_ring_reason
    from gmlx.stream.prefill_feeder import ring_bytes

    monkeypatch.delenv("GMLX_DECODE_ARENA_GB", raising=False)
    offsets, _ = _make_fixture(tmp_path, 2)
    ring = ring_bytes(offsets)
    assert _prefill_ring_reason(offsets, ring) is None
    reason = _prefill_ring_reason(offsets, ring - 1)
    assert reason and "exceeds" in reason
    assert _prefill_ring_reason(offsets, 0)
    assert _prefill_ring_reason(offsets, None) is None
    monkeypatch.setenv("GMLX_DECODE_ARENA_GB", "1")
    assert _prefill_ring_reason(offsets, 0) is None


def test_finalizer_never_joins_its_pools(monkeypatch, tmp_path):
    """A join from ``__del__`` deadlocks when the collection runs inside a
    thread's bootstrap, so the finalizer shuts the pools down without
    waiting while an explicit close still waits."""
    import concurrent.futures

    waits = []
    orig = concurrent.futures.ThreadPoolExecutor.shutdown

    def spy(self, wait=True, **kw):
        waits.append(wait)
        return orig(self, wait=wait, **kw)

    monkeypatch.setattr(concurrent.futures.ThreadPoolExecutor, "shutdown", spy)
    from gmlx.stream.feeder_common import DaemonPool

    orig_daemon = DaemonPool.shutdown

    def spy_daemon(self, wait=True, **kw):
        waits.append(wait)
        return orig_daemon(self, wait=wait, **kw)

    monkeypatch.setattr(DaemonPool, "shutdown", spy_daemon)
    def with_pools():  # the seed pools exist only once seeding has run
        feeder, _ = _make_feeder(monkeypatch, tmp_path)
        feeder._seed_pool = concurrent.futures.ThreadPoolExecutor(1)
        feeder._seed_copy_pool = concurrent.futures.ThreadPoolExecutor(1)
        return feeder

    collected = with_pools()
    collected.__del__()
    assert waits and all(w is False for w in waits)
    waits.clear()
    closed = with_pools()  # both stay bound: no GC here
    closed.close()
    assert waits and all(w is True for w in waits)
