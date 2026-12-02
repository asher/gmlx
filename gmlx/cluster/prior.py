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
# generation and tier. From M3 on, a Max of fewer cores than the full part
# has less bandwidth, in proportion to its cores. A later generation reads
# as the latest one here.
_PARTS = {
    1: {"": (68.25, 8), "Pro": (200, 16), "Max": (400, 32), "Ultra": (800, 64)},
    2: {"": (100, 10), "Pro": (200, 19), "Max": (400, 38), "Ultra": (800, 76)},
    3: {"": (100, 10), "Pro": (150, 18), "Max": (400, 40), "Ultra": (819, 80)},
    4: {"": (120, 10), "Pro": (273, 20), "Max": (546, 40), "Ultra": (1092, 80)},
    5: {"": (153, 10), "Pro": (307, 20), "Max": (614, 40), "Ultra": (1228, 80)},
}
# One GPU core's FP16 rate in TFLOPS, by generation.
_CORE_TFLOPS = {1: 0.33, 2: 0.36, 3: 0.41, 4: 0.43, 5: 0.45}
# The generation whose GPU cores first carry neural accelerators, and what
# they multiply a core's matrix rate by.
NAX_FROM = 5
NAX_GAIN = 4.0
_CHIP = re.compile(r"\bApple M(\d+)(?: (Pro|Max|Ultra))?\b")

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
    this table does not know."""
    m = _CHIP.search(chip or "")
    if m is None or int(m.group(1)) < 1:
        return None
    gen = int(m.group(1))
    bw, full = _PARTS[min(gen, max(_PARTS))][m.group(2) or ""]
    cores = int(gpu_cores) if isinstance(gpu_cores, int) and gpu_cores > 0 else full
    if m.group(2) == "Max" and gen >= 3 and cores < full:
        bw *= cores / full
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
