"""The residency pool's cold build of a chat model."""

from __future__ import annotations

import contextlib
import os

from .residency_footprint import (_decode_feeder_of, _drafter_bytes,
                                  _plain_footprint, _plain_parts,
                                  _prefill_ring_of,
                                  _stamp_apc_mode, _stamp_boot_kv_costs,
                                  _streamed_shares, text_adapter_bytes)
from gmlx.cluster.errors import NeedsPeers, SplitDeferred, SplitYielded
from gmlx.memory.policy import LoadDeferred
from .residency_types import (_Entry, _Scratch, _build_scratch, _log,
                              building_split, rehoming_load, rehoming_whole)


def _no_drafter_to_find(model_path, build_spec) -> str | None:
    """The model type of an auto speculative entry (``speculative_auto``,
    no ``draft_gguf``) of a family whose MTP load takes only a companion
    drafter (``MTP_COMPANION_AUTO_MODEL_TYPES``) and finds none beside
    the GGUF or in an MTP folder, else None. That load refuses, whatever
    head the header declares, so the build loads plain from the start, as
    a run does."""
    if not (getattr(build_spec, "speculative", False)
            and getattr(build_spec, "speculative_auto", False)
            and not getattr(build_spec, "draft_gguf", None)
            and isinstance(model_path, str) and model_path.lower().endswith(".gguf")):
        return None
    try:
        from gmlx.load.discovery import (companion_drafter, companion_only,
                                         header_model_type)

        family = header_model_type(model_path)
        if not companion_only(family, model_path):
            return None
        return family if companion_drafter(family, model_path) is None else None
    except Exception:                                      # noqa: BLE001
        return None


def builds_speculative(model_path, build_spec) -> bool:
    """Whether a build of ``build_spec`` at ``model_path`` loads a drafter:
    a speculative entry, less the auto ones :func:`_no_drafter_to_find`
    builds plain."""
    return (bool(getattr(build_spec, "speculative", False))
            and _no_drafter_to_find(model_path, build_spec) is None)


class _ChatBuild:
    """The cold build of a chat model, gated before the stock load."""

    def _gate(self, gate_bytes, model_path, *, streaming: bool = False,
              image: bool = False, quiet: bool = False,
              drain: bool = False, freeing: int = 0, ask: bool = False,
              reclaim: bool = True, retried: bool = True) -> None:
        """Gate a model load or swap against measured headroom beside the
        room resident streamed models keep. Raises with the numbers; GMLX_OVERCOMMIT=1 skips. ``quiet`` raises
        without the log line. A load of this Mac's own (``drain``) that
        the measure defers takes the peer snapshots, then drains the busy
        segments other Macs placed here, whose bytes cover the shortfall,
        and waits for them before its deadline (``_drain_measured``):
        measured room is room. Past it, it defers as today, and they keep
        draining for its retry, unless the load goes on in another mode
        (``retried`` false). ``freeing`` bytes read as free: those of
        an entry the caller would take out first. ``ask`` measures for a
        question before a load (``preload_gate``), which waits for
        nothing: while segments the governor took still tear down, it is
        short by their bytes. ``reclaim`` False, and a re-home's whole
        load, drop no table another model holds in memory
        (``preload_gate``)."""
        from gmlx.memory.policy import LoadDeferred, freeing_now, preload_gate, say_deferred

        # The segments the governor took free their bytes off the build
        # lock; the measure waits for them rather than read them as used.
        if ask:
            with self._lock:
                tearing = self.shed_segment_bytes()
            if tearing > 0:
                e = LoadDeferred(f"model load deferred: {os.path.basename(str(model_path))}: "
                                 f"{tearing / 1e9:.1f} GB of segments the memory governor "
                                 "took still tear down")
                e.short_bytes = tearing
                raise e
        else:
            self._shed_settled()
        self._hit("measure")
        extra = {"image": True} if image else {}
        if ask:
            extra["ask"] = True
        if not reclaim or rehoming_whole():
            extra["reclaim"] = False
        room, ceiling, host, floor = self._stream_reservations()
        try:
            # The peer snapshots taken and not yet dropped read as free. A
            # read the measure makes again stands for the first, so only
            # the last one's deferral is logged.
            self._coming_free(lambda coming: preload_gate(
                gate_bytes, str(model_path), streaming=streaming,
                reserved_bytes=room + ceiling,
                reserved_ram_bytes=room + host, ram_floor_bytes=floor,
                quiet=True, freeing_bytes=lambda: freeing_now(coming) + freeing,
                **extra))
        except LoadDeferred as e:
            if not quiet:
                say_deferred(e)
            if drain and e.short_bytes:
                self._drain_measured(
                    int(e.short_bytes), f"for "
                    f"{os.path.basename(str(model_path))}, "
                    f"{e.short_bytes / 1e9:.1f} GB short of the measured room",
                    retried=retried)
            raise

    def _gate_fits(self, gate_bytes, model_path) -> bool:
        """The plain build's gate as a question, with nothing logged."""
        return self._gate_short(gate_bytes, model_path) is None

    def _gate_short(self, gate_bytes, model_path, freeing: int = 0,
                    ask: bool = False, reclaim: bool = True) -> int | None:
        """The plain build's gate as a question, with nothing logged: None
        when it passes, else the bytes the measure is short, 0 when it
        does not say. ``freeing``, ``ask`` and ``reclaim`` as for
        :meth:`_gate`."""
        from gmlx.memory.policy import LoadDeferred

        try:
            self._gate(gate_bytes, model_path, quiet=True, freeing=freeing, ask=ask,
                       reclaim=reclaim)
        except LoadDeferred as e:
            return int(e.short_bytes or 0)
        except RuntimeError:
            return 0
        return None

    def _keep_room(self, keep, model_path) -> None:
        """A keep check that streams the experts, or reads the tables from
        the file, for memory not wired that busy segments and peer
        snapshots hold: take that room for the resident set first
        (``_drain_measured``), waiting before the load's deadline. Past
        it, or when they cannot cover it, the load takes the check's
        mode."""
        if keep is None or keep.unwired_bytes is None:
            return
        if (keep.fits and not keep.table_bytes) or keep.reason not in ("", "unwired"):
            return
        if keep.settle_bytes <= keep.unwired_bytes:
            return
        short = keep.settle_bytes - keep.unwired_bytes
        self._drain_measured(
            short, f"to keep {os.path.basename(str(model_path))} in memory, "
            f"{short / 1e9:.1f} GB short of the memory not wired",
            retried=False)

    def _keep_check(self, model_path: str, env=None, build_spec=None, *,
                    freeing: int = 0, ask: bool = False, settle: bool = True):
        """The check a run makes before it loads a MoE
        (``budget.check_wire_with_tables``), for a plain build: its
        resident set beside the mmproj and the MTP drafter that load with
        it, against the memory not wired less the kernel floor, the KV
        room at the serve context and the room the resident streamed
        models keep, with the table-only step first, and again once the
        memory not wired stops rising when it is short
        (``budget.settled_wire_check``). Returns the check, the KV room
        and the bytes it kept beside the room, which the install's chunk
        guard keeps too (``_latch_guarded_wire``). An auto drafter
        (``speculative_auto``) loads only when the experts fit in memory
        beside it, as run's auto drafter does. None for a dense model or
        an unreadable header. A DFly2 drafter keeps the experts in memory
        past the stream budget when the pair fits the free RAM
        (``budget.check_wire_beside_drafter``). A check that fails logs its
        line. ``freeing`` bytes, of an entry the caller would take out
        first, read as not wired. ``ask`` judges once, for a question
        before a load: no wait for the memory not wired to settle, and no
        line. ``settle`` False judges the memory once too, with no line."""
        from gmlx.device import stream_budget_bytes
        from gmlx.load.discovery import (drafter_holds_experts,
                                         speculative_drafter_file,
                                         text_tensor_bytes)
        from gmlx.stream import budget as bmod
        from gmlx.memory.policy import freeing_now
        from gmlx.stream.table_stream import stream_ple_env

        from .capacity import (deferred_table_bytes, gathered_hold_bytes,
                               streamed_expert_bytes, streamed_table_bytes)

        if not streamed_expert_bytes(model_path):
            return None
        text = text_tensor_bytes(model_path)
        if not text:
            return None
        deferred = deferred_table_bytes(model_path, env=env)
        tables = (0 if stream_ple_env(env) == "0"
                  else max(0, streamed_table_bytes(model_path) - deferred))
        mmproj = getattr(build_spec, "mmproj", None) or ""
        extra = os.path.getsize(mmproj) if os.path.isfile(mmproj) else 0
        # The adapters wire with the text set.
        extra += text_adapter_bytes(build_spec)
        room = bmod.kv_room_bytes(model_path, env=env, resident=True)
        held, _ceiling, host, _floor = self._stream_reservations()
        drafter = _drafter_bytes(model_path, build_spec)
        auto = bool(getattr(build_spec, "speculative_auto", False))
        hold = bool(drafter) and drafter_holds_experts(
            speculative_drafter_file(
                model_path, getattr(build_spec, "draft_gguf", None)))
        held_tables = bool(tables) and bool(
            gathered_hold_bytes(model_path, env=env))
        once_only = ask or not settle

        # The peer snapshots taken and not yet dropped read as unwired.
        def judge(coming):
            def once():
                return bmod.check_wire_with_tables(
                    text - deferred + extra, tables, drafter, auto=auto,
                    room_bytes=room.bytes + held + host,
                    budget=stream_budget_bytes(), freeing_bytes=freed,
                    hold=hold, held_tables=held_tables)

            def freed():
                return freeing_now(coming) + freeing

            return (once() if once_only
                    else bmod.settled_wire_check(once, freeing_bytes=freed))
        check = self._coming_free(judge)
        if not check.fits and not once_only:
            _log.warning("[stream] %s: %s", model_path, check.line(room))
        return check, room, held + host

    def _holds_tables(self, model_path: str, gate_bytes: int,
                      env=None) -> bool:
        """Whether a build whose check cleared its whole set holds the
        per-layer tables its arch holds when they fit
        (``capacity.gathered_hold_bytes``): the loaded models stay inside
        the budget with them, beside the footprints, ``gate_bytes`` of
        this build among them, and the tables others hold. Otherwise the
        load reads them from the file, as one that holds none. True on an
        arch that holds no such tables."""
        from gmlx.stream.table_hold import Held

        from .capacity import gathered_hold_bytes, table_label

        tables = gathered_hold_bytes(model_path, env=env)
        if not tables:
            return True
        why = ""
        budget = getattr(self, "_budget", 0)
        if budget:
            others = max(0, self._resident_bytes() - self._building)
            if others + gate_bytes + Held().nbytes + tables > budget:
                why = (f"with it, the loaded models pass the "
                       f"{budget / 1e9:.1f} GB budget")
        if why:
            _log.info("[tables] %s: the %s, %.1f GB, is read from the "
                      "file: %s", model_path, table_label(model_path),
                      tables / 1e9, why)
        return not why

    def _tables_for_memory(self, model_path: str, gate_bytes: int,
                           env=None) -> bool:
        """The table-only step of a plain build for the memory free now:
        the gate defers the build, and passes it without the streamable
        tables the budget step leaves in it. The step is then latched for
        the load (``table_stream.stream_tables_for_memory``): the tables
        serve from the file, and the install keeps the experts in memory
        if they fit. When busy segments and peer snapshots hold the room
        the whole set lacks, they are taken first and the load waits for
        them (``_drain_measured``); past its deadline the step stands."""
        from gmlx.stream.table_stream import (stream_ple_env,
                                              stream_tables_for_memory)

        from .capacity import (deferred_table_bytes, gathered_hold_bytes,
                               streamed_table_bytes)

        if stream_ple_env(env) == "0":
            return False
        # A table held by its arch's rule is room in gate_bytes already.
        tables = (streamed_table_bytes(model_path)
                  - deferred_table_bytes(model_path, env=env)
                  - gathered_hold_bytes(model_path, env=env))
        if tables <= 0:
            return False
        short = self._gate_short(gate_bytes, model_path)
        if short is None or not self._gate_fits(gate_bytes - tables,
                                                model_path):
            return False
        self._drain_measured(
            short, f"to keep the tables of "
            f"{os.path.basename(str(model_path))} in memory, "
            f"{short / 1e9:.1f} GB short of the measured room",
            retried=False)
        stream_tables_for_memory(model_path)
        return True

    def _build_chat(self, cache_key, model_path, adapter_path, model_kind,
                    footprint, *, ttl=None, env=None,
                    build_spec=None) -> _Entry:
        from .cb_phase import clear_thread

        # The capacity table is derived (header-based, no load needed) and
        # gated before the box's biggest allocation starts.
        from .capacity import (
            gathered_table_bytes,
            held_table_bytes,
            predicted_stream_bytes,
            preload_gate_bytes,
        )
        # The load itself runs on the new engine worker thread, which
        # holds no caps (the bridge lifts there for a streamed build).
        # This drops the calling thread's own caps, if it flipped
        # earlier, for the build's steps around the load on this thread.
        clear_thread()
        # Before the load, as in the CLI: both stream placements stream
        # the tables and the experts, and the warm touch must not wire
        # them first. Set per build, so a later resident model is touched.
        from gmlx.stream.table_hold import (await_dropping, dropping,
                                            reclaim_held_tables,
                                            reclaimable_bytes)
        from gmlx.stream.table_stream import (allow_table_hold,
                                              force_table_stream,
                                              stream_experts_for_memory,
                                              stream_tables_for_memory,
                                              table_hold_allowed)

        force_table_stream(
            getattr(build_spec, "stream", None) in ("cpu", "experts"))
        prep = building_split.get()
        if prep is not None and prep.ready:
            if prep.yielded is not None:
                raise SplitYielded(prep.yielded)
            _clear_table_step(model_path)
            return self._build_split(cache_key, model_path, adapter_path, model_kind,
                                     prep, ttl=ttl, env=env, build_spec=build_spec)
        family = _no_drafter_to_find(model_path, build_spec)
        if family is not None:
            # The window's "0" reaches every reader of this build: the
            # boot table's KV pricing, the KV policy and both MTP branches
            # of the load bridge, text and VLM. The entry keeps auto, so a
            # companion added later drafts from the next load.
            _log.info("[mtp] %s: %s drafts only with a companion drafter "
                      "GGUF and none was found beside the model or in an "
                      "MTP folder; serving it without speculative decoding",
                      model_path, family)
            env = dict(env or {}, MLX_VLM_GGUF_SPECULATIVE="0")
        # Only this build's own check below can latch the table hold.
        if isinstance(model_path, str) and model_path.endswith(".gguf"):
            allow_table_hold(model_path, False)
        # The text adapters' bytes, added where each figure is used: the
        # repricing below resets gate_bytes from the base.
        adapter_bytes = text_adapter_bytes(build_spec)
        gate_bytes = footprint
        streamed = 0
        shares = (0, 0)
        offloaded = 0
        # The bytes of gate_bytes's file priced as room for the tables a
        # load holds by its arch's rule (``_plain_parts``).
        held_tables = 0
        # Tables whose build fits the budget without them, or the memory
        # free now, on an arch that gathers them per layer: the
        # load maps them and the bridge's install serves them from the
        # file, as a stream build's table share. The experts stay in
        # memory if they fit.
        gathered = 0
        # The leg of the check before the load that streams a plain MoE's
        # experts, as the CLI streams them (``_keep_check``), and the room
        # and bytes it kept beside a set it keeps.
        for_memory = ""
        kept = (None, 0)
        if getattr(build_spec, "stream", None) is None:
            # Each build judges the memory free now afresh.
            _clear_table_step(model_path)
            gate_bytes, held_tables = _plain_parts(model_path, footprint, env)
            if isinstance(model_path, str) and model_path.endswith(".gguf"):
                # The keep check measures the memory not wired: the
                # segments the governor took and the snapshots taken free
                # theirs first, as for the gate.
                self._shed_settled()
                def short(j):
                    return j is not None and (not j[0].fits
                                              or j[0].table_bytes
                                              or j[0].mtp_off)

                # Beside tables a load that cannot hold them reads from
                # the file (``table_hold.hold``, early), held or asked
                # for, the memory is judged first as it is now: a load
                # they leave short has them dropped before any wait for
                # memory to settle, and is judged as beside such a load.
                # A re-home's whole load drops none: it is judged beside
                # them.
                whole = rehoming_whole()
                early = not whole and bool(reclaimable_bytes(early=True)
                                           or dropping(early=True))
                judged = self._keep_check(model_path, env, build_spec,
                                          settle=not early)
                if early and short(judged):
                    from .residency_keepalive import stop_for_load

                    stop_for_load()
                    reclaim_held_tables(reclaimable_bytes(early=True),
                                        early=True)
                    await_dropping(early=True)
                    judged = self._keep_check(model_path, env, build_spec)
                if short(judged) and not whole and reclaimable_bytes():
                    # The tables resident models hold in memory give
                    # their room before this load streams or leaves its
                    # drafter out for want of it.
                    reclaim_held_tables(reclaimable_bytes())
                    judged = self._keep_check(model_path, env, build_spec)
                keep, kept = ((None, (None, 0)) if judged is None
                              else (judged[0], judged[1:]))
                self._keep_room(keep, model_path)
                if keep is not None and keep.mtp_off:
                    # As a run does: the load leaves the auto drafter out,
                    # beside experts kept in memory or streamed.
                    if keep.fits:
                        _log.warning("[mtp] %s: %s", model_path,
                                     keep.mtp_off_line("speculative: true"))
                    env = dict(env or {}, MLX_VLM_GGUF_SPECULATIVE="0")
                if (keep is not None and keep.fits and not keep.table_bytes
                        and self._holds_tables(model_path,
                                               gate_bytes + adapter_bytes,
                                               env)):
                    # The check judged the live memory with the tables
                    # the load holds as their bytes.
                    allow_table_hold(model_path)
                if keep is not None and not keep.fits:
                    for_memory = keep.reason
                elif keep is not None and keep.table_bytes:
                    if not gathered_table_bytes(model_path, env=env):
                        stream_tables_for_memory(model_path)
                        gate_bytes, held_tables = _plain_parts(
                            model_path, footprint, env)
                elif self._tables_for_memory(model_path,
                                             gate_bytes + adapter_bytes, env):
                    gate_bytes, held_tables = _plain_parts(
                        model_path, footprint, env)
            # A MoE whose resident set does not fit splits across the
            # paired Macs that are up, ahead of the expert streaming it
            # takes without them: the acquire makes the split with no lock
            # held, and builds again. A model that can never be resident
            # here, dense or MoE, was split before the eviction
            # (``_wont_fit``). A re-home's whole load never streams the
            # experts: its split forms again. One inside the hold after a
            # fall back streams them at once.
            prep = building_split.get()
            if for_memory and (rehoming_whole() or (
                    prep is not None and not prep.tried and not prep.splits.none_up(prep)
                    and not prep.splits.held_back(prep))):
                raise NeedsPeers(f"its resident set does not fit ({for_memory})",
                                 _room_now(keep, kept[0]))
            if for_memory:
                # Priced and gated as a stream build; the install streams
                # the experts without trying the wire.
                stream_experts_for_memory(model_path, for_memory)
                force_table_stream(True)
                shares = predicted_stream_bytes(str(model_path), env)
                streamed = sum(shares)
                gate_bytes = preload_gate_bytes(footprint, "experts", streamed)
                offloaded = max(shares[0], held_table_bytes(str(model_path)))
            elif isinstance(model_path, str) and model_path.endswith(".gguf"):
                gathered = gathered_table_bytes(model_path, env=env)
                shares = (gathered, 0)
                streamed = gathered
                offloaded = footprint - gate_bytes
                if table_hold_allowed(model_path):
                    # Priced as room, but held in memory until a reclaim
                    # drops them (``table_hold``), which says so.
                    offloaded = max(0, offloaded - held_tables)
        elif getattr(build_spec, "stream", None) == "experts":
            # What the install will stream, by its own ladder: the
            # experts, and the tables with them.
            shares = predicted_stream_bytes(str(model_path), env)
            streamed = sum(shares)
            gate_bytes = preload_gate_bytes(footprint, "experts", streamed)
            offloaded = max(shares[0], held_table_bytes(str(model_path)))
            if streamed:
                _log.info(
                    "preload gate: stream=experts discounts %.1f GB of "
                    "off-disk bytes (streamable tables %.1f GB, routed "
                    "experts %.1f GB; gating on %.1f GB resident)",
                    streamed / 1e9, shares[0] / 1e9, shares[1] / 1e9,
                    gate_bytes / 1e9)
        try:
            self._gate(gate_bytes + adapter_bytes, model_path,
                       streaming=(getattr(build_spec, "stream", None) == "experts"
                                  or bool(for_memory)), drain=True,
                       quiet=rehoming_whole())
        except LoadDeferred as e:
            # A split model that loads whole once it fits, which the
            # measure now defers: its split forms again, as it was.
            if rehoming_whole():
                raise NeedsPeers(f"the whole model is short of the room free now: {e}") from None
            raise
        guarded = _latch_guarded_wire(
            model_path,
            getattr(build_spec, "stream", None) is None and not for_memory,
            *kept)
        _say_tables_offloaded(model_path, offloaded)
        return self._load_chat(
            cache_key, model_path, adapter_path, model_kind, footprint,
            gate_bytes=gate_bytes, adapter_bytes=adapter_bytes,
            streamed=streamed, shares=shares, gathered=gathered,
            for_memory=for_memory, guarded=guarded, ttl=ttl, env=env,
            build_spec=build_spec)

    def _wont_fit(self, model_path, footprint, env=None, build_spec=None) -> str | None:
        """Why a plain build can never hold the model resident on this Mac,
        or None: its weights, less the tables the table step reads from the
        file, exceed the working budget, which the gate refuses outright
        (``capacity.over_budget``). For a MoE those weights are its
        resident set with the experts in memory, and it would stream them.
        A dense model that is short only of the room free now defers as it
        does without a cluster, and a MoE so short splits where its keep
        check fails, under the build lock, after the eviction."""
        from gmlx.memory.policy import over_budget
        from gmlx.stream.table_stream import stream_ple_env

        from .capacity import (deferred_table_bytes, streamed_expert_bytes,
                               streamed_table_bytes)

        if (getattr(build_spec, "stream", None) is not None
                or not (isinstance(model_path, str) and model_path.endswith(".gguf"))):
            return None
        gate_bytes, held = _plain_parts(model_path, footprint, env)
        gate_bytes += text_adapter_bytes(build_spec)
        if stream_ple_env(env) != "0":
            # The footprint took off the tables held by the arch's rule.
            gate_bytes -= max(0, streamed_table_bytes(model_path)
                              - deferred_table_bytes(model_path, env=env) - held)
        budget = over_budget(gate_bytes)
        if budget is None:
            return None
        what = ("its resident set, {:.1f} GB, exceeds" if streamed_expert_bytes(model_path)
                else "its weights, {:.1f} GB, exceed")
        return (f"{what.format(gate_bytes / 1e9)} this Mac's working budget of "
                f"{budget / 1e9:.1f} GB")

    def _build_split(self, cache_key, model_path, adapter_path, model_kind, prep,
                     *, ttl=None, env=None, build_spec=None) -> _Entry:
        """The build of a split model on its coordinator: this Mac's layers
        (``prep.local``), with the embedding and the head, gated alone, its
        capacity table priced at its own layers' KV. The remote segments
        are loaded (``prep.hops``); the load installs the split on the
        model (``bridge_vlm.set_build_split``). The automatic drafter and
        the prefix cache's disk tier are off for it, each with a line, and
        under ``cluster: always`` so is an mmproj its folder paired."""
        import dataclasses

        from gmlx.cluster.prepare import split_env

        # From here every LOAD of the file is answered E_COORDINATOR, or
        # this Mac gives way to the lower node id whose LOAD it answered.
        prep.start_build()
        name = os.path.basename(str(model_path))
        # Only a drafter the whole build would load is left out: an auto
        # entry with no drafter to find (_no_drafter_to_find) has none.
        if (getattr(build_spec, "speculative_auto", False)
                and builds_speculative(model_path, build_spec)):
            _log.warning("[mtp] %s: the automatic drafter is left out of the split",
                         model_path)
        if (env or {}).get("APC_DISK_PATH") or os.environ.get("APC_DISK_PATH"):
            _log.warning("cluster: the prefix cache of split %s keeps no disk tier: its "
                         "shards carry no split", name)
        env = split_env(env, build_spec)
        if prep.drop_vision and getattr(build_spec, "mmproj", None):
            _log.warning("cluster: %s splits without vision: cluster: always leaves out "
                         "the mmproj its folder paired", name)
            build_spec = dataclasses.replace(build_spec, mmproj=None, mmproj_paired=False)
        gate_bytes = int(prep.local.weight_bytes)
        # A MoE split made for the memory free now, or over the working
        # budget, whose share the measure still defers loads as without a
        # cluster, its experts streamed: never stricter than the load with
        # no peer up.
        fall_back = ((prep.room_now is not None or prep.streams_alone)
                     and prep.policy != "always" and not rehoming_load())
        try:
            # A re-home's split formed again takes room from nothing, and
            # its deferral is the re-home's line.
            self._gate(gate_bytes, model_path, drain=True,
                       quiet=rehoming_load() or fall_back, retried=not fall_back)
        except LoadDeferred as e:
            if fall_back:
                raise SplitDeferred(str(e)) from None
            raise
        if isinstance(model_path, str) and model_path.endswith(".gguf"):
            from gmlx.stream.table_stream import allow_table_hold, stream_ple_env

            allow_table_hold(model_path, stream_ple_env(env) == "memory")
        return self._load_chat(
            cache_key, model_path, adapter_path, model_kind, gate_bytes,
            gate_bytes=gate_bytes, adapter_bytes=0, streamed=0, shares=(0, 0),
            gathered=0, for_memory="", guarded=False, ttl=ttl, env=env,
            build_spec=build_spec, prep=prep)

    def _load_chat(self, cache_key, model_path, adapter_path, model_kind,
                   footprint, *, gate_bytes, adapter_bytes, streamed, shares,
                   gathered, for_memory, guarded, ttl, env, build_spec,
                   prep=None) -> _Entry:
        """The gated build's load, from the capacity table to the entry.
        ``prep``, a split's, prices the table at this Mac's layers' KV and
        has the load install the split."""
        from gmlx.stream.table_stream import stream_experts_for_memory

        from . import bridge_vlm as _serving
        from .capacity import (held_table_bytes, install_boot_table,
                               preload_gate_bytes)

        # A split's table prices the KV of this Mac's layers alone.
        table_kw = {} if prep is None else {"kv_costs": prep.local_kv_costs()}
        # What the entry holds resident. A streaming build adds its decode
        # arena below, once the loader has sized it.
        resident_bytes = gate_bytes + adapter_bytes
        # The boot table feeds request admission (width/ctx budgets), so a
        # streaming model's table must also price only the resident share:
        # the expert stacks decode through the disk arena, not the KV budget.
        install_boot_table(str(model_path), resident_bytes, str(model_path),
                           env=env, **table_kw)
        # Imported before the try: the handlers and the finally below
        # call them.
        from gmlx.gen.prefill_decay import (
            forget_untracked_weights,
            note_build_credit,
            set_untracked_weights_owner,
        )
        from gmlx.stream.table_stream import (table_install_follows,
                                              tables_load_untracked)

        scratch = _Scratch()
        token = _build_scratch.set(scratch)
        saved_env = apc_saved = None
        split = None
        # The set-up runs inside the try, so the finally undoes whatever of
        # it ran when a step raises.
        try:
            # Per-model load-param + APC/SSD-KV env window: set this model's
            # vars around the stock load, then restore. Builds are serialized
            # by ``_build_lock``, so this os.environ mutation never races a
            # sibling load.
            saved_env = self._apply_env(env)
            # Publish the resolved spec for this build so the load bridge can
            # read its profile overrides (e.g. chat_template). ``_stock_get``
            # blocks here while the engine's generation worker thread runs the
            # bridge, where the request-thread ``_active_spec`` ContextVar is
            # invisible. This module global crosses that boundary. Safe because
            # the build lock serialises builds (one spec live at a time);
            # cleared in the finally.
            _serving.set_build_spec(build_spec)
            _serving.set_build_split(prep)
            # The stock loader's ``apc.from_env`` stays unpatched and unused:
            # capture the effective APC enablement (this model's window value
            # over any ambient shell var, the stock precedence) into
            # GMLX_APC_ENABLED for the bridge's gmlx-owned manager build, then
            # pin APC_ENABLED=0 so from_env returns None instead of building a
            # stock manager (and its disk worker threads) that the bridge's
            # manager would orphan.
            apc_saved = {k: os.environ.get(k)
                         for k in ("GMLX_APC_ENABLED", "APC_ENABLED")}
            enabled = os.environ.get("APC_ENABLED", "0") in (
                "1", "true", "True", "yes")
            os.environ["GMLX_APC_ENABLED"] = "1" if enabled else "0"
            os.environ["APC_ENABLED"] = "0"
            # Untracked-weights ownership window: every registration the stock
            # load performs on this entry's behalf (the model walk, a drafter
            # reload, the MTP stash build) attributes its key to this entry, so
            # _teardown can forget exactly those keys. Same cross-thread
            # module-global pattern as set_build_spec, serialized by the
            # build lock.
            set_untracked_weights_owner(cache_key)
            # Tables the load maps outside MLX's tracker are never wired and
            # add to no MLX count (table_stream.untracked_table_names). The
            # bridge installs the stream placement on the model this build
            # loads, so its tables may load that way, in a process under the
            # wired cap; the cpu placement too, which prices no shares.
            table_install_follows(str(model_path))
            untracked_tables = tables_load_untracked(str(model_path), env)
            # With the experts in memory and every streamed table untracked,
            # nothing the build streams is in a residency set: the limit stays
            # free, and MLX keeps the weights, KV and transients wired.
            free_limit = untracked_tables and streamed > 0 and not shares[1]
            if streamed > 0 and not free_limit:
                # Before the walk, not at the install after it: a resident
                # model's generator left the wired limit raised, and the walk
                # under it wires the file's pages (see the loader).
                from gmlx.memory.limits import (
                    _neutralize_wired_limit_sweep)
                _neutralize_wired_limit_sweep()
                # The walk wraps the routed experts as tracked MLX views. They
                # are page cache, but the install credits them only at the
                # first request. A governor tick in between reads the file as
                # live memory and sheds another model's rows. Credit what the
                # load adds, up to the streamed bytes, until the install's own
                # credit or deduction takes over. A table no array can hold is
                # read from the file and never adds any, nor does one mapped
                # untracked.
                tables = (0 if untracked_tables else shares[0] - min(
                    shares[0], held_table_bytes(str(model_path))))
                note_build_credit(cache_key, tables + shares[1])
            # A raised wired limit would wire the walk's buffers in one
            # burst, ahead of the install's chunk guard. A build that
            # leaves the limit free walks under the hold too: a load that
            # falls back to tracked tables is pinned at its install.
            from gmlx.memory.peaks import gpu_work_scope
            from gmlx.memory.limits import wired_limit_held

            with (wired_limit_held() if guarded or free_limit
                  else contextlib.nullcontext()), gpu_work_scope(
                      cache_key, "model_load"):
                self._stock_get(model_path, adapter_path,
                                model_kind=model_kind)
            if prep is not None:
                split = _installed_split(scratch, model_path)
            # One policy resolve per load, inside the env window. An
            # error verdict fails residency. Runs before the APC salt
            # below, which reads the stamp it leaves on the model.
            from .kv_policy import KvPolicyError, resolve_for_load

            rg = scratch.response_generator
            if rg is not None and getattr(rg, "model", None) is not None:
                try:
                    kv_policy = resolve_for_load(rg, model_path)
                except KvPolicyError:
                    raise
                except Exception:
                    kv_policy = None
                    _log.warning("kv policy resolve skipped", exc_info=True)
            else:
                kv_policy = None
            # Wire the bridge-built manager everywhere the stock load would
            # have put a from_env one: the scratch (captured by the _Entry
            # below and served by the runtime proxy), the registry cache dict
            # (read back on model-switch reuse and cleared at unload), and the
            # ResponseGenerator, whose binding is read lazily at the first
            # BatchGenerator build - this runs before any request reaches it.
            manager = _serving.pop_built_apc_manager()
            if manager is not None:
                # The kvarn wire salt could not be set at manager build
                # (pre-load, nothing to probe); set it here from the
                # stamped policy, gated on the loaded model actually
                # converting. Every manager passes through this block:
                # GMLX_APC_ENABLED is set only above, and
                # build_apc_manager returns None without it.
                from gmlx.cache.kvarn_apc import apply_kvarn_salt
                rg = scratch.response_generator
                model = getattr(rg, "model", None)
                if model is None:
                    mc = scratch.model_cache
                    model = mc.get("model") if hasattr(mc, "get") else None
                apply_kvarn_salt(manager, model)
                scratch.apc_manager = manager
                mc = scratch.model_cache
                if hasattr(mc, "ensure_kind"):
                    mc.ensure_kind()["apc_manager"] = manager
                elif isinstance(mc, dict):
                    mc["apc_manager"] = manager
                if rg is not None:
                    rg.apc_manager = manager
                    _stamp_apc_mode(rg)
                try:
                    manager.autosize(getattr(rg, "model", None))
                except Exception:
                    _log.warning("APC pool autosize skipped", exc_info=True)
            _stamp_boot_kv_costs(rg, str(model_path))
            if rg is not None and getattr(rg, "model", None) is not None:
                kv_quant_on = bool(
                    getattr(rg, "kv_bits", None) is not None
                    or getattr(rg, "kv_key_bits", None) is not None
                    or getattr(rg, "kv_value_bits", None) is not None
                    or getattr(rg, "kv_quant_scheme", None) == "kvarn"
                )
                try:
                    from gmlx.cache.paged_kv import build_page_pool_for_model
                    from gmlx.stream.installs import wrapper_chain

                    ctx_len = (
                        getattr(rg, "max_model_len", None)
                        or getattr(build_spec, "context_length", None)
                        or 32768
                    )
                    kv_pool = build_page_pool_for_model(
                        rg.model,
                        apc_manager=manager,
                        env=env,
                        context_length=int(ctx_len),
                        kv_quant_active=kv_quant_on,
                        kv_policy=kv_policy,
                    )
                    if kv_pool is not None:
                        rg.kv_pool = kv_pool
                        for target in wrapper_chain(rg.model):
                            try:
                                object.__setattr__(target, "_kq_kv_pool", kv_pool)
                            except Exception:  # noqa: S110 - stamp only
                                pass
                except Exception:
                    _log.warning("paged KV pool build skipped", exc_info=True)
            # The install decided on the loaded model; price what it
            # really streamed if the header prediction differed.
            repriced = priced_up = False
            if (getattr(build_spec, "stream", None) == "experts" or gathered
                    or for_memory or guarded):
                done = _streamed_shares(getattr(rg, "model", None), shares,
                                        str(model_path))
                if done is None and for_memory:
                    # No install read the latch: the experts are in memory.
                    stream_experts_for_memory(model_path)
                    _log.warning(
                        "[capacity] %s holds its experts in memory, since "
                        "this load has no streaming install; re-pricing "
                        "the resident weights", model_path)
                    gate_bytes = _plain_footprint(model_path, footprint, env)
                    resident_bytes = gate_bytes + adapter_bytes
                    repriced = priced_up = True
                elif done is not None and sum(done) != streamed:
                    _log.warning(
                        "[capacity] %s streams %.1f GB (tables %.1f GB, "
                        "experts %.1f GB), not the %.1f GB the header "
                        "predicted; re-pricing the resident weights",
                        model_path, sum(done) / 1e9, done[0] / 1e9,
                        done[1] / 1e9, streamed / 1e9)
                    gate_bytes = preload_gate_bytes(
                        footprint, "experts", sum(done))
                    resident_bytes = gate_bytes + adapter_bytes
                    repriced = True
                    priced_up = sum(done) < streamed
            # The decode arena is MLX-tracked and sized at install, after
            # the pre-load table priced the resident weights alone. Price
            # it in now so admission, /v1/estimate and the boot refusal
            # see the KV room that is really left.
            feeder = _decode_feeder_of(rg)
            if feeder is not None and getattr(feeder, "nominal_bytes", 0):
                resident_bytes = (gate_bytes + adapter_bytes
                                  + int(feeder.nominal_bytes)
                                  + _prefill_ring_of(rg))
                try:
                    install_boot_table(
                        str(model_path), resident_bytes,
                        str(model_path), env=env, **table_kw)
                except RuntimeError as e:
                    _log.warning("[capacity] the decode arena leaves no "
                                 "context at width 1 (GMLX_DECODE_ARENA_GB "
                                 "lowers it): %s", e)
            elif repriced:
                install_boot_table(str(model_path), resident_bytes,
                                   str(model_path), env=env, **table_kw)
        except BaseException as e:
            # A failed build never reaches _teardown: drop its partial
            # registrations here or they tax headroom forever.
            forget_untracked_weights(cache_key)
            _log.warning("model build failed: %s", model_path, exc_info=True)
            self._discard_failed_build(cache_key, model_path, scratch)
            rg = feeder = None
            # The frames below hold the half-built model and its views.
            # The next build's gate reads them as live memory until they
            # go; detach them so acquire's collect frees them first.
            e.__traceback__ = None
            raise e
        finally:
            table_install_follows(str(model_path), False)
            if prep is not None and isinstance(model_path, str) and model_path.endswith(".gguf"):
                from gmlx.stream.table_stream import allow_table_hold

                allow_table_hold(model_path, False)
            set_untracked_weights_owner(None)
            _serving.set_build_spec(None)
            _serving.set_build_split(None)
            _serving.pop_built_apc_manager()
            self._restore_env(apc_saved)
            self._restore_env(saved_env)
            _build_scratch.reset(token)
        entry = self._new_entry(
            cache_key, model_path, resident_bytes, ttl,
            model_cache=scratch.model_cache,
            response_generator=scratch.response_generator,
            apc_manager=scratch.apc_manager,
            kv_policy=kv_policy,
            priced_up=priced_up,
            split=split,
        )
        if prep is not None:
            # The entry owns the hops from here: its teardown unloads them.
            prep.taken = True
        return entry

    @staticmethod
    def _apply_env(env):
        """Set ``env`` in ``os.environ``, returning the prior values for restore."""
        if not env:
            return None
        saved = {}
        for k, v in env.items():
            saved[k] = os.environ.get(k)
            os.environ[k] = str(v)
        return saved

    @staticmethod
    def _restore_env(saved):
        if not saved:
            return
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _room_now(keep, room) -> int | None:
    """The bytes a keep check that failed found free now for the model's
    weights, KV and transient: the memory not wired less the kernel
    floor, and the wired cap, each less the room the resident streamed
    models keep. None under GMLX_OVERCOMMIT=1 or when neither was
    read."""
    from gmlx.stream.budget import overcommit

    if keep is None or overcommit():
        return None
    own = int(getattr(room, "bytes", 0) or 0)
    unwired = getattr(keep, "unwired_bytes", None)
    cap = getattr(keep, "cap_bytes", None)
    legs = []
    if unwired is not None:
        legs.append(int(unwired) - int(keep.keep_bytes) + own)
    if cap is not None:
        legs.append(int(cap) - int(keep.room_bytes) + own)
    return max(0, min(legs)) if legs else None


def _say_tables_offloaded(model_path, table_bytes: int) -> None:
    """The server log's [stream] line of a build that reads
    ``table_bytes`` of its tables from the file. Nothing for 0."""
    if table_bytes > 0:
        from gmlx.stream.budget import tables_offloaded

        from .capacity import table_label

        _log.warning("[stream] %s: %s", model_path,
                     tables_offloaded(table_label(str(model_path)),
                                      table_bytes))


def _clear_table_step(model_path) -> None:
    """Drop the table-only step and the table hold a plain build latched
    for ``model_path`` (``_ResidencyPool._tables_for_memory``,
    ``table_stream.allow_table_hold``). They hold while the model it
    judged is resident, so admission prices a later build of the path
    from its file."""
    if isinstance(model_path, str) and model_path.endswith(".gguf"):
        from gmlx.stream.table_stream import (allow_table_hold,
                                              guard_resident_wire,
                                              stream_experts_for_memory,
                                              stream_tables_for_memory)

        stream_tables_for_memory(model_path, False)
        stream_experts_for_memory(model_path)
        allow_table_hold(model_path, False)
        guard_resident_wire(model_path, False)


def _latch_guarded_wire(model_path, plain: bool, room=None,
                        extra: int = 0) -> bool:
    """Latch the chunked wire for a plain build of a MoE the gate admitted
    (``table_stream.guard_resident_wire``): its install wires it in
    chunks under the chunk guard, keeping the ``room`` and ``extra``
    bytes the check before the load kept, and the warm touch leaves it
    alone. Cleared for any other build of the path, and for a diffusion
    model, which the bridge hands back with no install. True when
    latched."""
    if isinstance(model_path, str) and model_path.endswith(".gguf"):
        from gmlx.gen.diffusion import DIFFUSION_ARCHES
        from gmlx.serve.capacity import _table_shards, streamed_expert_bytes
        from gmlx.stream.table_stream import guard_resident_wire

        on = (plain and bool(streamed_expert_bytes(model_path))
              and _table_shards(model_path)[1] not in DIFFUSION_ARCHES)
        guard_resident_wire(model_path, on, room, extra)
        return on
    return False


def _installed_split(scratch, model_path):
    """The split the load installed on the built model, which a split build
    requires."""
    from gmlx.memory.reclaim import split_of

    rg = scratch.response_generator
    model = getattr(rg, "model", None)
    if model is None:
        mc = scratch.model_cache
        model = mc.get("model") if hasattr(mc, "get") else None
    split = split_of(model)
    if split is None:
        raise RuntimeError(f"the load of {os.path.basename(str(model_path))} installed "
                           "no split")
    return split
