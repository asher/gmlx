"""What a Mac's chip says of its speed, before a profile measures it.

The planner ranks the Macs of a split by their time per layer. Until a
saved profile holds measured times (:mod:`gmlx.cluster.profile`), it reads
them from each Mac's chip, as its STAT reply names it, and the GPU cores
it reports:

- a decode step reads each weight it uses once, so a layer's decode time
  is the bytes a step reads of it over the chip's memory bandwidth;
- a prefill token computes, so a layer's prefill time per token is two
  operations per parameter the token runs through over the GPU's rate:
  its cores times one core's rate for the chip's generation, four times
  that from M5 on, whose GPU cores carry neural accelerators.

The figures are estimates from Apple's published numbers. They order the
Macs and give an estimate in seconds; measured times replace them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Memory bandwidth in GB/s and the GPU cores of the full part, by
# generation and tier. A later generation reads as the latest one here.
# Sources, Apple's announcements and tech specs pages:
# M1: M1 (2020-11), M1 Pro and M1 Max (2021-10), M1 Ultra (2022-03).
# M2: M2 (2022-06), M2 Pro and M2 Max (2023-01), M2 Ultra (2023-06).
# M3: M3, M3 Pro and M3 Max (2023-10), M3 Ultra (2025-03).
# M4: M4 (2024-05), M4 Pro and M4 Max (2024-10). No M4 Ultra was
#   announced; its row is two M4 Max, as each Ultra before it.
# M5: M5 (2025-10), M5 Pro and M5 Max (their MacBook Pro tech specs).
#   The M5 Ultra row is two M5 Max, as each Ultra before it.
_PARTS = {
    1: {"": (68.25, 8), "Pro": (200, 16), "Max": (400, 32), "Ultra": (800, 64)},
    2: {"": (100, 10), "Pro": (200, 19), "Max": (400, 38), "Ultra": (800, 76)},
    3: {"": (100, 10), "Pro": (150, 18), "Max": (400, 40), "Ultra": (819, 80)},
    4: {"": (120, 10), "Pro": (273, 20), "Max": (546, 40), "Ultra": (1092, 80)},
    5: {"": (153, 10), "Pro": (307, 20), "Max": (614, 40), "Ultra": (1228, 80)},
}
# From M3 on, a Max of fewer cores than the full part has a narrower bus:
# its published bandwidth by generation and cores (M3 Max 30-core and M4
# Max 32-core, from the same pages). Another such Max scales the full
# part's bandwidth by its cores.
_BINNED_MAX = {(3, 30): 300, (4, 32): 410}
# One GPU core's FP16 rate in TFLOPS, by generation.
_CORE_TFLOPS = {1: 0.33, 2: 0.36, 3: 0.41, 4: 0.43, 5: 0.45}
# The generation whose GPU cores first carry neural accelerators, and what
# they multiply a core's matrix rate by.
NAX_FROM = 5
NAX_GAIN = 4.0
# The whole brand string: a generation of one or two digits, then a tier
# word or nothing, so "Apple M5 Maxi" is no chip this table knows.
_CHIP = re.compile(r"Apple M(\d{1,2})(?: (Pro|Max|Ultra))?")

__all__ = ["NAX_FROM", "NAX_GAIN", "Rates", "layer_times", "rates"]


@dataclass(frozen=True)
class Rates:
    """A Mac's memory bandwidth in bytes per second, and its GPU's rate in
    operations per second."""

    bytes_per_s: float
    ops_per_s: float


def rates(chip: str | None, gpu_cores: int = 0) -> Rates | None:
    """The rates of a Mac of ``chip`` (its ``machdep.cpu.brand_string``)
    with ``gpu_cores`` GPU cores, 0 for the full part's. None for a chip
    this table does not know. A core count that is not an int from 1 to
    ``GPU_CORES_MOST`` reads as the full part's."""
    from .identity import clean_cores

    m = _CHIP.fullmatch(chip.strip()) if isinstance(chip, str) else None
    if m is None or int(m.group(1)) < 1:
        return None
    gen = int(m.group(1))
    bw, full = _PARTS[min(gen, max(_PARTS))][m.group(2) or ""]
    cores = clean_cores(gpu_cores) or full
    if m.group(2) == "Max" and gen >= 3 and cores < full:
        bw = _BINNED_MAX.get((gen, cores), bw * cores / full)
    core = _CORE_TFLOPS[min(gen, max(_CORE_TFLOPS))] * (NAX_GAIN if gen >= NAX_FROM else 1.0)
    return Rates(bw * 1e9, cores * core * 1e12)


def layer_times(offers, costs) -> dict | None:
    """``{name: (decode_s, prefill_s)}``: each Mac's estimated seconds per
    layer per decode step and per layer per prefill token, for the mean
    layer of ``costs`` (a :class:`gmlx.cluster.placement.LayerCosts`).
    None when the chip of one of the Macs is not known."""
    step = tuple(costs.step_bytes or costs.weights)
    params = tuple(costs.step_params or step)
    mean_b = sum(step) / len(step) if step else 0.0
    mean_p = sum(params) / len(params) if params else 0.0
    if mean_b <= 0 or mean_p <= 0:
        return None
    out: dict = {}
    for o in offers:
        r = rates(getattr(o, "chip", ""), getattr(o, "gpu_cores", 0))
        if r is None:
            return None
        out[o.name] = (mean_b / r.bytes_per_s, 2.0 * mean_p / r.ops_per_s)
    return out
