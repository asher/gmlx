"""Streaming fit planner.

Prices a MoE GGUF from its header only. The routed experts stream from
disk. Every other tensor is an every-token weight and stays resident.
A box streams the model when the every-token weights and the KV room
fit under the memory ceiling. A model that the tables it reads from the
file bring under the resident budget keeps its experts resident. What is
left after the prefill chunk, and
after what the host floor and the host overhead need past the RAM the
ceiling leaves outside it, is the decode arena, and its share of the
experts sets the decode speed. ``gmlx validate`` and ``gmlx doctor``
print this plan; the loader prints the live budget.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from gmlx.stream.budget import KvRoom, ring_share_bytes

GiB = 1 << 30
_MIN_ARENA = GiB           # decode_feeder refuses a smaller arena

VERDICT_RESIDENT = "resident"
# The load fits the stream budget without the tables it reads from the
# file, and the experts stay resident (capacity.deferred_table_bytes).
VERDICT_TABLES = "tables_from_file"
VERDICT_STREAMS = "streams"
VERDICT_PAGE_CACHE = "page_cache"
VERDICT_TOO_BIG = "too_big"

GROUP_LABELS = {
    "attention": "attention",
    "table": "streamed tables",
    "recurrent": "recurrent layers",
    "shared_experts": "shared experts",
    "ffn": "dense ffn and routers",
    "embedding": "embeddings",
    "output": "output head",
    "other": "other",
}


def group_of(name: str, arch: str | None = None) -> str | None:
    """The group of a tensor, or None for a routed-expert stack (the
    tensors ``stream: experts`` serves from disk). ``table`` is the other
    group that streams: a lookup table the arch declares streamable, such
    as deepseek41's engram n-gram tables."""
    from gmlx.stream.prefetch import _EXPS_RE
    from gmlx.stream.table_stream import streamable_table_names

    if _EXPS_RE.fullmatch(name):
        return None
    tbl = streamable_table_names(arch)
    if tbl is not None and tbl.fullmatch(name):
        return "table"
    if "shexp" in name:
        return "shared_experts"
    if name.startswith("token_embd"):
        return "embedding"
    if name.startswith("output"):
        return "output"
    if ".ssm_" in name or "linear_attn" in name:
        return "recurrent"
    if ".attn_" in name:
        return "attention"
    if ".ffn_" in name:
        return "ffn"
    return "other"


@dataclass(frozen=True)
class ModelPlan:
    arch: str | None
    total_bytes: int
    expert_bytes: int
    groups: dict
    moe_layers: int
    n_experts: int | None
    experts_per_token: int | None
    ring_bytes: int
    kv_costs: tuple | None
    trained_ctx: int | None
    table_bytes: int = 0
    # One streamed prefill chunk's live activations
    # (budget.prefill_activation_bytes), priced into the KV room, and one
    # chunk's of a load that keeps the experts in memory.
    activation_bytes: int = 0
    resident_activation_bytes: int = 0
    # Each streamable table as (bytes, GGUF type name), so a box can tell
    # the ones no array holds (table_pread.no_array_holds).
    tables: tuple = ()

    @property
    def every_token_bytes(self) -> int:
        """Bytes that stay resident. Both the routed experts and the
        declared streamable tables serve from disk, so neither counts."""
        return self.total_bytes - self.expert_bytes - self.table_bytes

    @property
    def streamable(self) -> bool:
        return self.expert_bytes > 0

    @property
    def per_token_read_bytes(self) -> int | None:
        """Expert bytes one token reads with a cold arena."""
        if not (self.n_experts and self.experts_per_token):
            return None
        return int(self.expert_bytes * self.experts_per_token / self.n_experts)

    def kv_bytes(self, tokens: int) -> float | None:
        if self.kv_costs is None:
            return None
        from gmlx.serve.mem_preflight import prompt_kv_bytes

        return prompt_kv_bytes(self.kv_costs, tokens)


@dataclass(frozen=True)
class BoxPlan:
    ram_bytes: int
    working_set_bytes: float
    ceiling_bytes: float
    room: KvRoom
    arena_bytes: int
    expert_bytes: int
    ring_fits: bool
    floor_bytes: int
    short_bytes: int
    verdict: str
    # Ring room the arena holds while decoding and lends at each prefill.
    ring_shared_bytes: int = 0
    # Process memory outside MLX and resident page cache
    # (budget.host_overhead_bytes).
    host_bytes: int = 0
    # The weight bytes a load may hold resident (device.stream_budget_for).
    budget_bytes: int = 0
    # The table bytes a load without a stream flag reads from the file
    # (capacity.deferred_table_bytes).
    deferred_bytes: int = 0
    # A streams verdict for a file that fits in RAM past the budget: the
    # live line (``live_check``) says what a load without a stream flag
    # does, as GMLX_OVERCOMMIT=1 changes it.
    past_budget: bool = False

    @property
    def arena_share(self) -> float | None:
        if self.expert_bytes <= 0:
            return None
        return self.arena_bytes / self.expert_bytes


def _int(v) -> int | None:
    return v if isinstance(v, int) and v > 0 else None


def model_plan(scans, env: dict | None = None) -> ModelPlan:
    """Price a model from its header scans (one per shard, the metadata
    shard first)."""
    kv = scans[0].kv
    arch = kv.get("general.architecture")
    from gmlx.stream.prefetch import _EXPS_RE
    from gmlx.stream.prefill_feeder import ring_bytes

    from gmlx.load.discovery import block_of, mtp_blocks

    groups: dict[str, int] = {}
    # layer -> offsets-shaped entries, so the ring is the runtime's formula
    stacks: dict[int, list] = {}
    total = expert = table = 0
    tables: list[tuple[int, str]] = []
    exps_shape = None
    # The NextN blocks load only into a drafter, as text_tensor_bytes has it.
    mtp = mtp_blocks([t for hs in scans for t in hs.tensors])
    for hs in scans:
        for t in hs.tensors:
            if block_of(t.name) in mtp:
                continue
            total += t.nbytes
            m = _EXPS_RE.fullmatch(t.name)
            if m is not None:
                expert += t.nbytes
                stacks.setdefault(int(m.group(1)), []).append(
                    (hs.path, 0, t.nbytes, 0, m.group(2)))
                exps_shape = exps_shape or t.shape
            else:
                g = group_of(t.name, arch)
                if g == "table":
                    table += t.nbytes      # streamed, not an every-token group
                    tables.append((int(t.nbytes), str(t.type_name)))
                else:
                    groups[g] = groups.get(g, 0) + t.nbytes
    n_experts = _int(kv.get(f"{arch}.expert_count"))
    if n_experts is None and exps_shape and len(exps_shape) == 3:
        n_experts = _int(exps_shape[-1])
    costs = trained = None
    activation = resident_activation = 0
    if expert:
        from gmlx.load import loadlog
        from gmlx.serve.capacity import boot_costs
        from gmlx.stream.budget import prefill_activation_bytes

        with loadlog.quiet():
            priced = boot_costs(None, env, scans=scans)
        if priced is not None:
            cfg, costs, _, _ = priced
            costs = tuple(costs)
            trained = _int(cfg.get("max_position_embeddings"))
            activation = prefill_activation_bytes(cfg)
            resident_activation = prefill_activation_bytes(cfg,
                                                           resident=True)
    return ModelPlan(
        arch=arch, total_bytes=total, expert_bytes=expert, groups=groups,
        moe_layers=len(stacks), n_experts=n_experts,
        experts_per_token=_int(kv.get(f"{arch}.expert_used_count")),
        ring_bytes=ring_bytes(stacks),
        kv_costs=costs, trained_ctx=trained, table_bytes=table,
        activation_bytes=activation,
        resident_activation_bytes=resident_activation, tables=tuple(tables))


def ceiling_for(ram_bytes: float, ws_bytes: float) -> float:
    """``capacity.ceiling_bytes`` for a box of these sizes."""
    from gmlx.serve.capacity import margin, reserve_bytes

    return min(ws_bytes * (1.0 - margin(ws_bytes, ram_bytes, hypothetical=True)),
               ram_bytes - reserve_bytes(ram_bytes))


def weight_verdict(total_bytes: int, table_bytes: int, budget: int | None,
                   ram_bytes: int, *, deferred_bytes: int | None = None,
                   arch: str | None = None) -> str | None:
    """The fit of a model's weights alone on a box: ``tables_from_file``
    when the rest fits ``budget`` without the tables a load reads from
    the file, ``resident`` when the whole file is under it and not over
    by its share of RAM, else None (the streaming verdicts need the room
    math). ``deferred_bytes`` is what a load reads from the file when the
    caller priced it, as ``box_plan`` does; without it, the tables alone,
    when the load fits without them, by ``arch``'s rule
    (``table_stream.tables_bring_under``). The catalog's rung state and
    ``box_plan`` read this one rule."""
    from gmlx.serve.capacity import classify_weight_share
    from gmlx.stream.table_stream import tables_bring_under

    if deferred_bytes is None:
        deferred_bytes = (table_bytes if tables_bring_under(
            total_bytes, table_bytes, budget, arch=arch) else 0)
    if deferred_bytes and total_bytes - deferred_bytes <= budget:
        return VERDICT_TABLES
    if (classify_weight_share(total_bytes, ram_bytes) != "over"
            and total_bytes <= budget):
        return VERDICT_RESIDENT
    return None


def _deferred(model: ModelPlan, budget: int,
              max_buffer_bytes: int | None) -> int:
    """The table bytes a load of ``model`` without a stream flag reads
    from the file: ``capacity.deferred_table_bytes`` from the header,
    with the box's buffer ceiling. All of them when it fits ``budget``
    without them, on any arch that declares tables (on one that holds
    them when they fit, or under ``tables: memory``, only when the whole
    is over); on an arch that reads them ahead, also those no array can
    hold, less the F8_E4M3 ones a load that fits holds as their bytes."""
    from gmlx.stream.table_pread import no_array_holds
    from gmlx.stream.table_stream import (holds_tables, tables_read_ahead,
                                          unflagged_tables_stream)

    if not model.table_bytes:
        return 0
    # The loader's rule (GMLX_STREAM_PLE=1 or tables: disk reads them all
    # from the file), with no check before a load to latch it.
    if unflagged_tables_stream(None, model.total_bytes, model.table_bytes,
                               budget, arch=model.arch):
        return model.table_bytes
    if not tables_read_ahead(model.arch):
        return 0
    held = holds_tables(model.arch) and model.total_bytes <= budget
    return sum(n for n, kind in model.tables
               if no_array_holds(n, kind, max_buffer_bytes)
               and not (held and kind == "F8_E4M3"
                        and (max_buffer_bytes is None
                             or n <= max_buffer_bytes)))


def box_plan(model: ModelPlan, *, ram_bytes: int | None = None,
             ws_bytes: float | None = None,
             max_buffer_bytes: int | None = None) -> BoxPlan | None:
    """Fit ``model`` on a box. Defaults to this machine; pass both sizes
    for another one, and its buffer ceiling (this machine's when None).
    None when the machine cannot be read."""
    from gmlx.device import stream_budget_for
    from gmlx.load.memfit import total_ram_bytes
    from gmlx.serve.capacity import classify_weight_share, working_set_bytes
    from gmlx.stream.budget import (host_floor_bytes, host_overhead_bytes,
                                    outside_ceiling_bytes, price_room,
                                    transient_bytes)
    from gmlx.stream.table_pread import max_buffer_bytes as device_max_buffer

    if ws_bytes is None:
        ws_bytes = working_set_bytes()
    if ram_bytes is None:
        ram_bytes = total_ram_bytes()
    if not ws_bytes or not ram_bytes:
        return None
    ceiling = ceiling_for(ram_bytes, ws_bytes)
    room = price_room(model.kv_costs, model.trained_ctx, ws_bytes,
                      transient_bytes(ws_bytes), model.activation_bytes)
    every = model.every_token_bytes
    # The fit leaves out the prefill chunk; the arena and the ring make
    # room for it.
    fit_left = int(ceiling - every - room.fit_bytes)
    left = int(ceiling - every - room.bytes)
    ring_fits = model.ring_bytes <= left
    floor = host_floor_bytes(int(ram_bytes))
    host = host_overhead_bytes(int(ram_bytes))
    # The floor and the host overhead live outside MLX: only what they
    # need past the RAM the ceiling leaves comes out of the arena.
    outside = outside_ceiling_bytes(int(ram_bytes), ceiling, host)
    full = min(max(0, left - outside), model.expert_bytes)
    held = (min(max(0, left - model.ring_bytes - outside),
                model.expert_bytes)
            if ring_fits else full)
    shared = ring_share_bytes(full, held, model.ring_bytes) if ring_fits else 0
    arena = full if shared else held
    budget = stream_budget_for(ws_bytes)
    if max_buffer_bytes is None:
        max_buffer_bytes = device_max_buffer()
    deferred = _deferred(model, budget, max_buffer_bytes)
    in_ram = classify_weight_share(model.total_bytes, ram_bytes) != "over"
    verdict = weight_verdict(model.total_bytes, model.table_bytes, budget,
                             ram_bytes, deferred_bytes=deferred,
                             arch=model.arch)
    if verdict is not None:
        pass
    elif fit_left < 0:
        verdict = VERDICT_TOO_BIG
    elif arena < _MIN_ARENA:
        verdict = VERDICT_PAGE_CACHE
    else:
        verdict = VERDICT_STREAMS
    return BoxPlan(
        ram_bytes=int(ram_bytes), working_set_bytes=float(ws_bytes),
        ceiling_bytes=ceiling, room=room, arena_bytes=arena,
        expert_bytes=model.expert_bytes, ring_fits=ring_fits,
        floor_bytes=floor,
        short_bytes=max(0, -fit_left), verdict=verdict,
        ring_shared_bytes=shared, host_bytes=host, budget_bytes=budget,
        deferred_bytes=deferred if verdict == VERDICT_TABLES else 0,
        past_budget=in_ram and verdict == VERDICT_STREAMS)


def scan_path(gguf_path: str) -> list:
    """Header scans of every shard of a local file."""
    from gmlx.load.headerscan import scan_gguf
    from gmlx.load.preflight import find_split_shards

    return [scan_gguf(p, include_tensors=True) for p in find_split_shards(gguf_path)]


def plan_path(gguf_path: str, env: dict | None = None
              ) -> tuple[ModelPlan, BoxPlan | None] | None:
    """The plan for a local file on this machine, or None when the
    header cannot be read or the file has no routed experts."""
    try:
        model = model_plan(scan_path(gguf_path), env)
    except Exception:
        return None
    if not model.streamable:
        return None
    return model, box_plan(model)


# Rendering shared by validate and doctor
def gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB"


def model_line(m: ModelPlan) -> str:
    detail = f"{m.moe_layers} layers"
    if m.n_experts:
        detail += f", {m.n_experts} experts"
    if m.experts_per_token:
        detail += f", {m.experts_per_token} per token"
    table = (f"streamed tables {gb(m.table_bytes)}, " if m.table_bytes else "")
    return (f"every-token weights {gb(m.every_token_bytes)}, {table}"
            f"routed experts {gb(m.expert_bytes)} ({detail}), prefill ring "
            f"{gb(m.ring_bytes)}")


def group_line(m: ModelPlan) -> str:
    parts = [f"{GROUP_LABELS[g]} {gb(n)}" for g, n in
             sorted(m.groups.items(), key=lambda kv: -kv[1]) if n]
    return "every-token by group: " + ", ".join(parts)


def box_summary(m: ModelPlan, b: BoxPlan) -> str:
    """One clause on the outcome, for a doctor row."""
    if b.verdict == VERDICT_RESIDENT:
        return "fits in RAM, streaming is optional"
    if b.verdict == VERDICT_TABLES:
        return (f"tables {gb(b.deferred_bytes)} read from the file, experts "
                f"in memory ({gb(m.total_bytes - b.deferred_bytes)} under the "
                f"{gb(b.budget_bytes)} budget)")
    if b.verdict == VERDICT_TOO_BIG:
        return (f"every-token weights {gb(m.every_token_bytes)} + KV room "
                f"{gb(b.room.fit_bytes)} exceed the {gb(b.ceiling_bytes)} "
                f"ceiling by {gb(b.short_bytes)}")
    if b.verdict == VERDICT_PAGE_CACHE:
        return (f"no decode arena ({gb(b.arena_bytes)} left for it), "
                "decode runs from the page cache")
    return arena_clause(b)


def arena_clause(b: BoxPlan) -> str:
    """The decode arena a streamed load sizes on this box."""
    return f"decode arena {gb(b.arena_bytes)}{share_text(b.arena_share)}"


def share_text(share: float | None) -> str:
    if share is None:
        return ""
    if share < 0.01:
        return " (under 1% of the experts)"
    return f" ({share:.0%} of the experts)"


def box_lines(m: ModelPlan, b: BoxPlan) -> list[str]:
    """The per-box lines of a validate report, verdict last."""
    from gmlx.serve.lifecycle import human_gb

    room = f"KV room {gb(b.room.bytes)}"
    room += (f" at {b.room.depth} tokens" if b.room.priced
             else " (flat, header not priced)")
    if b.room.activation_bytes:
        chunk = b.room.activation_bytes + b.room.pool_bytes
        room += f" ({gb(chunk)} of it the prefill chunk and its pool)"
    lines = [f"this Mac: {human_gb(b.ram_bytes, 0)} RAM, ceiling "
             f"{gb(b.ceiling_bytes)}, {room}, host floor {gb(b.floor_bytes)}"
             + (f", host overhead {gb(b.host_bytes)}" if b.host_bytes else "")]
    if b.verdict == VERDICT_RESIDENT:
        lines.append("=> the whole file fits in RAM; streaming is optional "
                     f"({arena_clause(b)} if streamed)")
        return lines
    if b.verdict == VERDICT_TABLES:
        lines.append(f"tables {gb(b.deferred_bytes)} read from the file; the "
                     f"other {gb(m.total_bytes - b.deferred_bytes)} fit the "
                     f"{gb(b.budget_bytes)} resident budget")
        lines.append("=> loads with its experts in memory; --stream-experts "
                     "streams them")
        return lines
    if b.verdict == VERDICT_TOO_BIG:
        lines.append(f"=> cannot stream: {box_summary(m, b)}; pick a quant "
                     "with smaller every-token tensors")
        return lines
    if b.verdict == VERDICT_PAGE_CACHE:
        lines.append(f"=> streams, but {box_summary(m, b)}; expect slow "
                     "decode")
        return lines
    line = box_summary(m, b)
    read = m.per_token_read_bytes
    if read:
        line += f"; a cold token reads about {gb(read)} of experts"
    lines.append(line)
    if not b.ring_fits:
        lines.append(f"prefill ring {gb(m.ring_bytes)} exceeds the arena; "
                     "prefill runs from the page cache")
    if not b.past_budget:
        # Past the budget in RAM, the live line says what a load does.
        lines.append("=> streams with --stream-experts (server: stream: "
                     "experts)")
    return lines


LIVE_RESIDENT = "=> with the memory free now, its experts stay in memory"
LIVE_TABLES = ("=> with the memory free now, its tables are offloaded to "
               "disk and its experts stay in memory")


def resident_room(m: ModelPlan, b: BoxPlan):
    """The KV room a load that keeps the experts in memory keeps beside
    them: the plan's, with a resident prefill chunk."""
    from gmlx.stream.budget import price_room, transient_bytes

    return price_room(m.kv_costs, m.trained_ctx, b.working_set_bytes,
                      transient_bytes(b.working_set_bytes),
                      m.resident_activation_bytes)


def live_check(m: ModelPlan, b: BoxPlan, drafter_bytes: int = 0):
    """What a load without a stream flag decides on this Mac's memory
    free now, for a plan that keeps the experts in memory or one past
    the budget in RAM: the check the load runs
    (``budget.check_wire_with_tables``) on the bytes it would wire, with
    the tables the plan holds, beside the auto MTP drafter of
    ``drafter_bytes`` it loads, with the KV room it keeps
    (``resident_room``). None for a plan that streams them anyway."""
    if b.verdict not in (VERDICT_RESIDENT, VERDICT_TABLES) and not b.past_budget:
        return None
    from gmlx.stream.budget import check_wire_with_tables
    from gmlx.stream.table_stream import stream_ple_env

    tables = (0 if stream_ple_env() == "0"
              else max(0, m.table_bytes - b.deferred_bytes))
    return check_wire_with_tables(m.total_bytes - b.deferred_bytes, tables,
                                  drafter_bytes, auto=True,
                                  room_bytes=resident_room(m, b).bytes,
                                  budget=b.budget_bytes or None)


def live_line(check, b: BoxPlan, m: ModelPlan | None = None) -> str:
    """The validate line under the plan for a ``live_check`` of ``m``."""
    if check.table_bytes and check.mtp_off:
        return ("=> with the memory free now, its tables are offloaded to "
                "disk, and " + check.mtp_off_line())
    if check.table_bytes:
        return LIVE_TABLES
    if check.mtp_off and check.fits:
        return "=> with the memory free now, " + check.mtp_off_line()
    return (LIVE_RESIDENT if check.fits else "=> " + check.line(
        b.room if m is None else resident_room(m, b)))


def to_dict(m: ModelPlan, b: BoxPlan | None) -> dict:
    out = {
        "arch": m.arch,
        "total_bytes": m.total_bytes,
        "expert_bytes": m.expert_bytes,
        "table_bytes": m.table_bytes,
        "every_token_bytes": m.every_token_bytes,
        "groups": dict(m.groups),
        "moe_layers": m.moe_layers,
        "n_experts": m.n_experts,
        "experts_per_token": m.experts_per_token,
        "per_token_read_bytes": m.per_token_read_bytes,
        "ring_bytes": m.ring_bytes,
        "activation_bytes": m.activation_bytes,
        "trained_ctx": m.trained_ctx,
        "box": None,
    }
    if b is not None:
        box = asdict(b)
        box["arena_share"] = b.arena_share
        out["box"] = box
    return out
