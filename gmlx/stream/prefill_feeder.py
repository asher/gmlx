"""Feeder prefill: staged expert streaming for over-RAM MoE models.

The page-cache prefill path (prefetch.py) reads every expert byte twice on a
box that is at memory capacity by definition: once populating the cache and
once faulting it back into the compute, with the kernel reclaiming pages as
fast as they arrive. This module streams each layer's expert stacks from the
GGUF *directly* into a two-slot ring of GPU-visible staging buffers
(``mlx_kquant.arena_alloc``) and runs the expert GEMM on the GPU stream from
the slot, so the bytes make one trip and the page cache is never involved.

Synchronization is host-side only. Streaming prefill already materializes
the graph layer by layer (``mx.eval`` on each expert call's input), and that
eval is a completion proof: when the wrapper reaches layer L, layer L-1's
expert kernels have finished, so L-1's slot is free to overwrite. The
protocol per call is then simply: kick staging of the next uncovered layer
into the freed slot, block until this layer's slot is staged, swap the
module's expert weights to the slot views for the duration of the call. The
GPU-encoded event pair (kq.event_signal/event_wait) is not needed here; it
becomes necessary only for a decode feeder, which has no per-layer eval.

Enable with ``GMLX_FEEDER_PREFILL=1``. Requires an mlx-kquant with
``arena_alloc`` and layers whose gate/up/down expert stacks are zero-copy
views of the GGUF (verified byte-for-byte at init; any loader transform
disables the feeder rather than corrupting compute).
"""

from __future__ import annotations

import fcntl
import os
import queue
import threading
import time
from concurrent.futures import wait as futures_wait
from contextlib import contextmanager

import numpy as np

from .feeder_common import (
    ATTRS,
    BOUNCE_BYTES,
    DaemonPool,
    copy_experts,
    kind_bytes,
    no_layers_error,
    ranges_or_reason,
    lock_pages,
    read_range,
    read_range_aligned,
    slot_itemsize,
    slot_view,
    swapped_weights,
    unlock_pages,
    unshare_on_fork,
    verify_zero_copy,
)

# Per-range read granularity: large enough for sequential SSD clustering,
# small enough that one layer's three stacks spread across the pool.
_READ_CHUNK = 32 << 20
_READ_WORKERS = 12
# Memory copies of the experts the decode arena holds (see _copy_held).
_COPY_WORKERS = 4

# A staging wait longer than this means the SSD or the staging thread died;
# raising beats silently demand-faulting garbage.
_STAGE_TIMEOUT_S = 300.0

# Slots and shard fds of rings taken out of service, held for the process:
# a wedged read can still land in a slot, or read through its fd, after its
# feeder is closed.
_QUARANTINED: list = []


def ring_slots() -> int:
    """Ring depth in layer slots (GMLX_PREFILL_RING_SLOTS, default 2). Each
    slot past two stages one more layer ahead: a layer whose compute is
    shorter than its stage (a prefill tail) then finds its experts ready,
    at one slot of arena room per layer of lookahead."""
    try:
        return max(2, int(os.environ.get("GMLX_PREFILL_RING_SLOTS", "2")))
    except ValueError:
        return 2


class PrefillFeeder:
    """Staged expert streaming through a ring of ``ring_slots()`` layer
    slots; covered layers take slots in order."""

    def __init__(
        self,
        offsets: dict[int, list[tuple[str, int, int, int, str]]],
        modules: dict[int, list],
    ):
        # li -> {kind: (module, path, off, nbytes, FeederRange)}; nbytes is
        # the stack's size in a ring slot.
        self._layers: dict[int, dict] = {}
        max_bytes: dict[str, int] = {}
        skipped: dict[str, int] = {}
        for li, ranges in offsets.items():
            franges, why = ranges_or_reason(ranges)
            if franges is None:
                skipped[why] = skipped.get(why, 0) + 1
                continue
            entry = {}
            for rng in franges:
                path, off, kind = rng.path, rng.off, rng.kind
                nbytes = rng.length * rng.n_exp
                mod = None
                for m in modules.get(li, ()):
                    proj = getattr(m, ATTRS[kind], None)
                    w = getattr(proj, "weight", None)
                    if w is not None and w.nbytes == nbytes and w.ndim == 3:
                        mod = m
                        break
                if mod is None:
                    why = f"no expert module matching the {kind} stack"
                    skipped[why] = skipped.get(why, 0) + 1
                    break
                entry[kind] = (mod, path, off, nbytes, rng)
            if len(entry) == len(franges):
                self._layers[li] = entry
                for kind, (_, _, _, nbytes, _) in entry.items():
                    max_bytes[kind] = max(max_bytes.get(kind, 0), nbytes)
        if not self._layers:
            raise no_layers_error(skipped)
        # Layer slots are flat arenas; a stack past int32 uint8 elements
        # (mx shape dims are int32) is held at a wider granule and viewed
        # back per layer (slot_itemsize / slot_view).
        self._slot_isz: dict[str, int] = {}
        for kind, n in max_bytes.items():
            last_dims = [
                getattr(mod, ATTRS[kind]).weight.shape[-1]
                for entry in self._layers.values()
                for k2, (mod, *_) in entry.items()
                if k2 == kind
            ]
            w = slot_itemsize(n, last_dims)
            if w == 0:
                raise RuntimeError(
                    f"{kind} stack ({n / 1e9:.1f} GB) fits no layer-slot "
                    "granule (int32 shape limit)")
            self._slot_isz[kind] = w

        self._fds: dict[str, int] = {}
        # A ring pass reads every routed expert once, more than any box
        # can cache; through the buffer cache it evicts the rest of the
        # box for pages it never reads again (GMLX_PREFILL_NOCACHE=0
        # restores buffered reads).
        self._nocache = (os.environ.get("GMLX_PREFILL_NOCACHE", "1") != "0"
                         and hasattr(fcntl, "F_NOCACHE"))
        self._sizes: dict[str, int] = {}
        try:
            for entry in self._layers.values():
                for _, path, *_ in entry.values():
                    if path not in self._fds:
                        fd = os.open(path, os.O_RDONLY)
                        self._fds[path] = fd
                        self._sizes[path] = os.fstat(fd).st_size
                        if self._nocache:
                            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            self._verify_zero_copy()
        except BaseException:
            self.close()
            raise

        # Two flat slots per kind, sized for the largest layer; a layer uses
        # its assigned slot through a zero-copy slice+reshape view
        # of its own geometry (mixed-codec quants - e.g. Q5_K_M's q6_k down
        # stacks on some layers - make per-kind shapes non-uniform).
        self._max_bytes = max_bytes
        self.n_slots = ring_slots()
        self._alloc_slots()
        self.slot_bytes = sum(a.nbytes for a, _ in self._slots[0].values())

        # Ring slot by position in the ordered covered set, not absolute
        # layer parity: coverage gaps (e.g. interval-2 MoE layers) would
        # otherwise map consecutive covered layers to the same slot.
        self._slot_of = {
            li: i % self.n_slots for i, li in enumerate(sorted(self._layers))
        }
        # Last layer the current pass will call (a prefill tail skips the
        # rest); staging past it would only be drained at the next pass.
        self._pass_last: int | None = None

        # Daemon workers: a read wedged in the kernel must not hang process
        # exit.
        self._stage_pool = DaemonPool(1, name="gmlx-prefill-stage")
        self._read_pool = DaemonPool(_READ_WORKERS, name="gmlx-prefill-read")
        self._copy_pool = DaemonPool(_COPY_WORKERS, name="gmlx-prefill-copy")
        self._ready: dict[int, threading.Event] = {}
        self._last_li: int | None = None
        self._error: BaseException | None = None
        # Layers whose staging outlived _STAGE_TIMEOUT_S. Non-empty = the
        # ring is out of service for the process (see _quarantine).
        self._wedged: list[int] = []
        # Set by the loader to DecodeFeeder.lend_for_ring when a decode
        # arena coexists with this ring: called before a post-decode slot
        # rebuild, it frees the room the arena holds for the ring, or
        # shrinks the arena when the kernel has lost the ring's room.
        self._lend_hook = None
        # Set by the loader to DecodeFeeder.seed_from_ring: after a layer's
        # compute, its slot's most-routed experts are copied into the
        # decode arena before the slot is rewritten (see _submit_seed).
        self._seed_hook = None
        self._seed_ids: dict[int, object] = {}  # li -> routing ids of its pass
        self._seed_present: dict[int, np.ndarray | None] = {}
        self._seed_futs: dict[int, list] = {}  # parity -> copies to join
        self._seed_prev: int | None = None
        self._t_seed_wait = 0.0
        self._t_ready_wait = 0.0  # compute blocked on a slot still staging
        # Set by the loader to DecodeFeeder.arena_sources: a stage copies
        # the experts the decode arena holds and reads only the rest.
        self._arena_hook = None
        self._sources: dict[int, object] = {}  # li -> ArenaSources to copy
        self._bytes_staged = 0
        self._bytes_copied = 0
        from .installs import record_ring

        record_ring(self)

    def _alloc_slots(self) -> None:
        import mlx_kquant as kq

        self._slots = [
            {
                k: kq.arena_alloc(
                    [-(-n // self._slot_isz[k])], itemsize=self._slot_isz[k])
                if self._slot_isz[k] > 1
                else kq.arena_alloc([n])
                for k, n in self._max_bytes.items()
            }
            for _ in range(self.n_slots)
        ]
        self._views: dict[tuple[int, int], dict] = {}  # (li, parity) -> kind -> view
        # One bounce buffer per read worker for the aligned reads, freed
        # with the slots.
        self._bounce: queue.Queue | None = None
        if self._nocache:
            self._bounce = queue.Queue()
            for _ in range(_READ_WORKERS):
                buf = kq.arena_alloc([BOUNCE_BYTES])
                unshare_on_fork(buf[1])
                self._bounce.put(buf)
        # Wired like the arena, in the room the budget keeps for it. A
        # filled slot left unwired is what the kernel compresses first
        # when free RAM is gone, and the GPU decompresses it on every use.
        for slot in self._slots:
            for _, mv in slot.values():
                unshare_on_fork(mv)
        self._locked: list[tuple[int, int]] = []
        if os.environ.get("GMLX_DECODE_ARENA_MLOCK", "1") != "0":
            self._locked = [
                e for slot in self._slots for _, mv in slot.values()
                if (e := lock_pages(mv)) is not None]
            want = sum(len(mv) for slot in self._slots for _, mv in slot.values())
            got = sum(n for _, n in self._locked)
            if got < want:
                print(
                    f"[stream] feeder prefill: ring wired {got / 1e9:.1f} of "
                    f"{want / 1e9:.1f} GB; unwired slots page out under "
                    f"pressure and the GPU pays on every use")

    def release_slots(self) -> bool:
        """Drop the ring (its physical pages with it) once decode starts.
        The next prefill pass re-allocates it, in the room kept under the
        ceiling or lent from the decode arena. False when the ring keeps
        its slots."""
        if not self._slots:
            return True
        # An out-of-service ring keeps its slots (see _quarantine).
        if self._wedged:
            return False
        if not self._drain_staging():  # a worker may still write a slot
            return False
        self._submit_seed()
        for futs in self._seed_futs.values():
            futures_wait(futs)
        self._seed_futs.clear()
        self._seed_ids.clear()
        self._seed_present.clear()
        if self._t_seed_wait >= 0.05:
            print(
                f"[stream] feeder prefill: ring waited "
                f"{self._t_seed_wait:.2f}s for arena seed copies")
            self._t_seed_wait = 0.0
        if self._t_ready_wait >= 0.05:
            print(
                f"[stream] feeder prefill: compute waited "
                f"{self._t_ready_wait:.2f}s for slots still staging")
            self._t_ready_wait = 0.0
        if self._bytes_copied:
            print(
                f"[stream] feeder prefill: {self._bytes_copied / 1e9:.1f} of "
                f"{self._bytes_staged / 1e9:.1f} GB staged were copied from "
                "the decode arena")
        self._bytes_staged = self._bytes_copied = 0
        self._ready.clear()
        self._error = None
        self._last_li = None
        for e in self._locked:
            unlock_pages(e)
        self._locked = []
        self._slots = []
        self._views = {}
        self._bounce = None
        return True

    def _verify_zero_copy(self) -> None:
        li = min(self._layers)
        verify_zero_copy(
            li, ((k, mod, path, off, rng.length)
                 for k, (mod, path, off, _, rng) in self._layers[li].items()),
            self._fds)

    def held_bytes(self) -> tuple[int, int]:
        """Return (live_bytes, full_prefill_room_bytes) of staging ring."""
        room = self.n_slots * self.slot_bytes
        if self._nocache:
            room += _READ_WORKERS * BOUNCE_BYTES
        return (room if self._slots else 0), room

    def covers(self, li: int) -> bool:
        """True when layer ``li`` stages through the ring. False for every
        layer once the ring is out of service, so the caller takes the
        page-cache path."""
        return li in self._layers and not self._wedged

    def ring_live(self) -> bool:
        """True while the ring holds its slots. Decode releases them, and
        the next ring call allocates them again."""
        return bool(self._slots) and not self._wedged

    def staged_ahead(self, li: int) -> bool:
        """True when an earlier layer of the current pass started the
        whole-layer read of layer ``li``."""
        return (
            self._last_li is not None
            and li > self._last_li
            and li in self._ready
            and self.covers(li)
        )

    def _drain_staging(self) -> bool:
        """Wait for the staging in flight, within one timeout for all of
        it. False when a stage outlived it: the ring is then out of
        service."""
        deadline = time.monotonic() + _STAGE_TIMEOUT_S
        late = [li for li, ev in self._ready.items()
                if not ev.wait(max(0.0, deadline - time.monotonic()))]
        if late:
            self._quarantine(late)
        return not late

    def _quarantine(self, late: list[int]) -> None:
        """Take the ring out of service for the process. A stage that
        outlived the timeout holds a read wedged in the kernel, which can
        complete into its slot at any time. So no slot is staged again,
        seeded from or freed (a freed slot goes back to MLX's buffer cache
        and another array would get the late bytes). The slots are
        unwired, so they stop counting against the wired budget once the
        model is gone. The worker blocked on the read holds this feeder
        for the life of the process, so the feeder lets go of the MoE
        modules, and of the decode feeder behind its hooks and its seed
        copies (a failed copy's traceback holds that feeder)."""
        self._wedged = sorted(late)
        _QUARANTINED.append(self._slots)
        for e in self._locked:
            unlock_pages(e)
        self._locked = []
        self._layers = {}
        self._views = {}
        self._lend_hook = self._seed_hook = self._arena_hook = None
        self._release_sources()
        self._seed_futs.clear()
        self._seed_ids.clear()
        self._seed_present.clear()
        self._seed_prev = None
        print(
            f"[stream] feeder prefill: staging of layer(s) {self._wedged} "
            f"outlived {_STAGE_TIMEOUT_S:.0f}s (a read wedged in the "
            "kernel), ring out of service, prefill takes page-cache "
            "prefetch from here on")

    def _out_of_service(self) -> RuntimeError:
        return RuntimeError(
            f"[feeder] prefill ring out of service: staging of layer(s) "
            f"{self._wedged} outlived {_STAGE_TIMEOUT_S:.0f}s")

    # staging

    def _stage(self, li: int) -> None:
        src = self._sources.pop(li, None)
        copies: list = []
        try:
            seeds = self._seed_futs.pop(self._slot_of[li], None)
            if seeds:  # the slot's last layer is still being copied out
                t0 = time.monotonic()
                futures_wait(seeds)
                self._t_seed_wait += time.monotonic() - t0
            slot = self._slots[self._slot_of[li]]
            # No module or seed copy in this frame: a wedged read blocks it
            # for the life of the process.
            seeds = None
            reads = [(kind, nbytes, rng)
                     for kind, (*_, nbytes, rng) in self._layers[li].items()]
            held = self._copy_held(
                src, slot, {kind: nb for kind, nb, _ in reads}, copies)
            futs = []
            for kind, nbytes, rng in reads:
                fd = self._fds[rng.path]
                mv = slot[kind][1]
                for start, end, foff in _read_jobs(rng, nbytes,
                                                   held.get(kind)):
                    futs.append(self._submit_read(
                        rng.path, fd, mv[start:end], foff))
            # The arena gets its slots back before a read can wedge.
            futures_wait(copies)
            if src is not None:
                src.release()
            # Every read ends before the slot counts as staged, a failed one
            # included: a sibling still in flight would write the slot the
            # next pass stages.
            futures_wait(futs)
            for f in copies + futs:
                f.result()
        except BaseException as e:  # surfaced on the caller's next wait
            self._error = e
        finally:
            if src is not None:
                futures_wait(copies)
                src.release()
            self._ready[li].set()

    def _copy_held(self, src, slot, sizes: dict[str, int], copies: list,
                   want: np.ndarray | None = None) -> dict:
        """Submit copies of the experts ``src`` holds (those ``want`` marks,
        if given) from the decode arena into ``slot``. ``sizes`` maps kind
        to stack bytes. Returns kind -> (held mask, stride) for the reads
        to skip."""
        held: dict = {}
        self._bytes_staged += sum(
            nb if want is None else int(want.sum()) * (nb // len(want))
            for nb in sizes.values())
        if src is None:
            return held
        experts, slots = src.experts, src.slots
        if want is not None:
            keep = want[experts]
            experts, slots = experts[keep], slots[keep]
        for kind, nbytes in sizes.items():
            (_, a_mv), stride = src.bufs[kind]
            mask = np.zeros(nbytes // stride, dtype=bool)
            mask[experts] = True
            held[kind] = (mask, stride)
            if not len(experts):
                continue
            dst = np.frombuffer(slot[kind][1], dtype=np.uint8)
            arena = np.frombuffer(a_mv, dtype=np.uint8)
            pairs = np.stack([slots, experts], axis=1)
            for chunk in np.array_split(pairs, _COPY_WORKERS):
                if len(chunk):
                    copies.append(self._copy_pool.submit(
                        copy_experts, dst, arena, chunk, stride))
            self._bytes_copied += len(experts) * stride
        return held

    def _take_sources(self, li: int):
        """The decode arena's residents of layer ``li`` (main thread)."""
        if self._arena_hook is None:
            return None
        return self._arena_hook(li, {
            kind: (rng.path, rng.off, rng.step, rng.length)
            for kind, (*_, rng) in self._layers[li].items()})

    def _release_sources(self) -> None:
        """Give the arena back the slots of stages that never started."""
        for li in list(self._sources):
            src = self._sources.pop(li, None)
            if src is not None:
                src.release()

    def _submit_read(self, path: str, fd: int, dest, off: int):
        if self._nocache:
            return self._read_pool.submit(
                read_range_aligned, fd, dest, off, self._sizes[path],
                self._bounce)
        return self._read_pool.submit(read_range, fd, dest, off)

    def _kick(self, li: int) -> None:
        if (
            li in self._layers and li not in self._ready
            and (self._pass_last is None or li <= self._pass_last)
        ):
            src = self._take_sources(li)
            self._ready[li] = threading.Event()
            if src is not None:
                self._sources[li] = src
            self._stage_pool.submit(self._stage, li)

    def limit_pass(self, last_li: int | None) -> None:
        """Stage nothing past ``last_li`` in the pass that starts next (or
        the current one); None lifts the limit."""
        self._pass_last = last_li

    # the per-call protocol

    def _drain_on_new_pass(self, li: int) -> None:
        if self._wedged:
            raise self._out_of_service()
        if not self._slots:  # ring was released for decode; rebuild
            if self._lend_hook is not None:
                self._lend_hook(self.n_slots * self.slot_bytes)
            self._alloc_slots()
        if self._last_li is None or li <= self._last_li:
            # New prefill pass (next chunk or new request). In-flight staging
            # from the old pass targets the same slots; drain before reusing.
            if not self._drain_staging():
                raise self._out_of_service()
            self._ready.clear()
            self._error = None
        self._last_li = li

    @contextmanager
    def _swapped(self, li: int):
        """Swap the layer's expert weights to its slot views for the
        duration of the call."""
        entry = self._layers[li]
        views = self._views.get((li, self._slot_of[li]))
        if views is None:
            slot = self._slots[self._slot_of[li]]
            views = {}
            for kind, (mod, _, _, nbytes, _) in entry.items():
                w = getattr(mod, ATTRS[kind]).weight
                views[kind] = slot_view(
                    slot[kind][0], nbytes, w.shape, w.dtype)
            self._views[(li, self._slot_of[li])] = views
        with swapped_weights(entry, views):
            yield

    def _submit_seed(self) -> None:
        """Seed the decode arena from the last staged layer's slot. Called
        once that layer's compute is done (the next call's eval fence, a
        new pass, or the ring release) and before the slot is rewritten:
        _stage joins the copies for the slot it targets."""
        li, self._seed_prev = self._seed_prev, None
        ids = self._seed_ids.pop(li, None)
        present = self._seed_present.pop(li, None)
        if li is None or ids is None or self._seed_hook is None \
                or not self._slots or self._wedged:
            return
        entry = self._layers[li]
        kind0 = next(iter(entry))
        n_exp = getattr(entry[kind0][0], ATTRS[kind0]).weight.shape[0]
        ids = np.asarray(np.array(ids))
        # (batch, tokens, top-k): rows are tokens, whatever the batch dim.
        n_tokens = max(1, ids.size // ids.shape[-1]) if ids.ndim >= 2 else 1
        flat = ids.reshape(-1).astype(np.int64)
        flat = flat[(flat >= 0) & (flat < n_exp)]
        counts = np.bincount(flat, minlength=n_exp).astype(np.float64)
        slot = self._slots[self._slot_of[li]]
        mvs = {kind: slot[kind][1] for kind in entry}
        futs = self._seed_hook(li, counts, n_tokens, mvs, present)
        if futs:
            self._seed_futs.setdefault(self._slot_of[li], []).extend(futs)

    def _note_routing(self, li: int, ids, present) -> None:
        if ids is None or self._seed_hook is None:
            return
        self._seed_ids[li] = ids
        self._seed_present[li] = present
        self._seed_prev = li

    @contextmanager
    def prefill_call(self, module, li: int, ids=None):
        """Caller contract: ``mx.eval`` of this call's input has run (so the
        previous covered layer's compute is finished and its slot is free),
        and the expert call happens inside the ``with`` body. ``ids`` is
        the call's routing (may be lazy): it seeds the decode arena once
        this layer's compute has run."""
        self._drain_on_new_pass(li)
        self._submit_seed()
        self._kick(li)
        # The slots of the next n_slots - 1 covered layers held layers
        # before this one, whose compute the eval fence has proven done.
        for nxt in sorted(t for t in self._layers if t > li)[:self.n_slots - 1]:
            self._kick(nxt)
        t0 = time.monotonic()
        ready = self._ready[li].wait(_STAGE_TIMEOUT_S)
        self._t_ready_wait += time.monotonic() - t0
        if not ready:
            self._quarantine([li])
            raise RuntimeError(f"[feeder] staging layer {li} timed out")
        if self._error is not None:
            raise RuntimeError(f"[feeder] staging failed: {self._error}")
        with self._swapped(li):
            yield
        self._note_routing(li, ids, None)

    @contextmanager
    def prefill_partial_call(self, module, li: int, ids, routing=None):
        """Router-aware partial staging for short-chunk passes: stage only
        the routed experts' slices into the parity slot, at their original
        expert indices (the gather reads nothing else from the slot, so the
        rest may hold a previous pass's bytes), and synchronously - a short
        chunk's per-layer compute is far too small to hide whole-layer
        staging behind, so the pipelined ring buys nothing and over-reads.

        Caller contract: ``mx.eval`` of the call's ``indices`` has run (which
        both proves the previous layer's slot free and materialized ``ids``).
        """
        self._drain_on_new_pass(li)
        self._submit_seed()
        entry = self._layers[li]
        parity = self._slot_of[li]
        seeds = self._seed_futs.pop(parity, None)
        if seeds:
            futures_wait(seeds)
        slot = self._slots[parity]
        futs = []
        n_exp = 0
        src = self._take_sources(li)
        copies: list = []
        try:
            kind0, (mod0, *_) = next(iter(entry.items()))
            want = np.zeros(getattr(mod0, ATTRS[kind0]).weight.shape[0],
                            dtype=bool)
            want[[e for e in ids if 0 <= e < len(want)]] = True
            held = self._copy_held(
                src, slot,
                {kind: nb for kind, (_, _, _, nb, _) in entry.items()},
                copies, want=want)
            for kind, (mod, path, off, _, rng) in entry.items():
                n_exp = getattr(mod, ATTRS[kind]).weight.shape[0]
                stride = rng.length
                mv = slot[kind][1]
                fd = self._fds[path]
                mask = held.get(kind, (None,))[0]
                for e in ids:
                    if 0 <= e < n_exp and not (mask is not None and mask[e]):
                        futs.append(self._submit_read(
                            path, fd, mv[e * stride:(e + 1) * stride],
                            off + e * rng.step))
        finally:
            futures_wait(copies)
            if src is not None:
                src.release()
            # Every read ends before the call returns or raises: one still
            # in flight would write the slot the next pass stages.
            _, pending = futures_wait(futs, timeout=_STAGE_TIMEOUT_S)
            if pending:
                self._quarantine([li])
        if pending:
            raise RuntimeError(f"[feeder] partial staging of layer {li} timed out")
        for f in copies + futs:
            f.result()
        with self._swapped(li):
            yield
        if routing is not None:
            present = np.zeros(n_exp, dtype=bool)
            present[[e for e in ids if 0 <= e < n_exp]] = True
            self._note_routing(li, routing, present)

    def close(self, wait: bool = True) -> None:
        """``wait=False`` is the finalizer's form: see
        ``DecodeFeeder.close``."""
        # A wedged worker never returns: joining it would hang the close.
        # Its queued work is dropped, since no slot is staged again.
        wedged = bool(getattr(self, "_wedged", None))
        for name in ("_stage_pool", "_read_pool", "_copy_pool"):
            pool = getattr(self, name, None)
            if pool is not None:
                pool.shutdown(wait=wait and not wedged, cancel_futures=wedged)
        if getattr(self, "_sources", None):
            self._release_sources()
        fds, self._fds = getattr(self, "_fds", {}), {}
        if wedged:
            # The wedged read still uses its fd, and a closed fd number
            # goes to the next open. The fds stay open with the slots.
            _QUARANTINED.append(fds)
            return
        for fd in fds.values():
            try:
                os.close(fd)
            except OSError:
                pass

    def __del__(self):
        try:
            self.close(wait=False)
        except Exception:  # noqa: S110 - GC-time cleanup must never raise
            pass


def _read_spans(nbytes: int, held=None):
    """Byte ranges of a layer stack to read, in _READ_CHUNK pieces: the
    whole stack, or the experts the (mask, stride) ``held`` leaves out."""
    if held is None:
        runs = [(0, nbytes)]
    else:
        mask, stride = held
        need = np.concatenate(([False], ~mask, [False]))
        edges = np.flatnonzero(need[1:] != need[:-1])
        runs = [(int(a) * stride, int(b) * stride)
                for a, b in zip(edges[::2], edges[1::2])]
        if len(mask) * stride < nbytes:
            runs.append((len(mask) * stride, nbytes))
    for a, b in runs:
        for start in range(a, b, _READ_CHUNK):
            yield start, min(start + _READ_CHUNK, b)


def _read_jobs(rng, nbytes: int, held=None):
    """``(start, end, file_off)`` reads that fill a ring slot of ``nbytes``
    from ``rng``: the contiguous spans of ``_read_spans``, or one read per
    expert not ``held`` where the experts sit ``rng.step`` apart in the
    file (a half of a fused gate_up tensor)."""
    if rng.step == rng.length:
        for start, end in _read_spans(nbytes, held):
            yield start, end, rng.off + start
        return
    mask = None if held is None else held[0]
    n = rng.length
    for e in range(rng.n_exp):
        if mask is not None and e < len(mask) and mask[e]:
            continue
        for start in range(0, n, _READ_CHUNK):
            end = min(start + _READ_CHUNK, n)
            yield e * n + start, e * n + end, rng.off + e * rng.step + start


def ring_bytes(offsets) -> int:
    """A-priori size of the ring: ``ring_slots()`` times the largest
    layer's expert stacks, per kind, over the layers the feeder would
    cover."""
    largest: dict[str, int] = {}
    for ranges in offsets.values():
        sizes = kind_bytes(ranges)
        if sizes is None:
            continue
        for kind, nbytes in sizes.items():
            largest[kind] = max(largest.get(kind, 0), nbytes)
    return ring_slots() * sum(largest.values())


def maybe_make_prefill_feeder(offsets, modules) -> PrefillFeeder | None:
    """A PrefillFeeder over the coverable layers, or None with a printed
    reason (opt-in feature: silence would read as 'enabled')."""
    try:
        import mlx.core as mx
        import mlx_kquant as kq

        if not hasattr(kq, "arena_alloc"):
            raise RuntimeError(
                "mlx-kquant lacks arena_alloc (needs the feeder-loop build)")
        if not mx.metal.is_available():
            raise RuntimeError("Metal unavailable")
        return PrefillFeeder(offsets, modules)
    except Exception as e:
        print(f"[stream] feeder prefill unavailable ({e}); "
              "falling back to page-cache prefetch")
        return None
