"""Shared test helpers importable from any test directory."""

import os


def _real_apple_gpu() -> bool:
    """True on a real Apple GPU; False under KQUANT_FORCE_CPU, in a VM
    (Paravirtual device), or when mlx cannot report a device. Import-time
    callable so module-level pytestmark can use it (not a fixture)."""
    if os.environ.get("KQUANT_FORCE_CPU"):
        return False
    try:
        import host_box

        name = str(host_box.real_device_info().get("device_name", ""))
    except Exception:
        return False
    return "Apple" in name and "Paravirtual" not in name


# The modules whose generation stream a generator or a speculative round
# runs its forwards on. Each made its stream on the default device when it
# was imported, the GPU on a Mac.
_STREAM_HOMES = ("gmlx.spec.helpers", "gmlx.spec.speculative",
                 "gmlx._vendor.mlx_vlm.generate.common",
                 "gmlx._vendor.mlx_vlm.generate.ar",
                 "gmlx._vendor.mlx_vlm.generate.dispatch",
                 "gmlx._vendor.mlx_lm.generate")
# Each module's stream as it made it, before a test moved it.
_IMPORTED_STREAMS: dict = {}


def generation_streams_on_cpu(monkeypatch):
    """Put every generation stream on the CPU for one test. A test that
    sets the CPU as the default device for exact float32 still runs the
    batch generator's prefill and steps, and the speculative rounds, on
    the stream each module made at import, on the GPU."""
    import importlib

    import mlx.core as mx

    for name in _STREAM_HOMES:
        mod = importlib.import_module(name)
        _IMPORTED_STREAMS.setdefault(name, mod.generation_stream)
        monkeypatch.setattr(mod, "generation_stream", mx.cpu)


def generation_streams_as_imported(monkeypatch):
    """Put back the streams each module made at import, for a test on the
    GPU in a file whose fixture moved them to the CPU."""
    import importlib

    for name, stream in _IMPORTED_STREAMS.items():
        monkeypatch.setattr(importlib.import_module(name),
                            "generation_stream", stream)


def pin_apc_arms(monkeypatch):
    """Pin every APC binding the pooling and kvarn installers rebind, and
    give the capability registry a private copy, so an install inside one
    test does not outlive it. Returns the mlx_vlm.apc module."""
    import pytest

    apc = pytest.importorskip("gmlx._vendor.mlx_vlm.apc")
    adapters = pytest.importorskip("gmlx._vendor.mlx_vlm.apc_adapters")
    coordinator = pytest.importorskip("gmlx._vendor.mlx_vlm.apc_coordinator")
    for name in ("clone_cache_entry", "merge_cache_entries",
                 "build_prefix_cache_plan"):
        monkeypatch.setattr(adapters, name, getattr(adapters, name))
    adapters.register_default_capabilities()
    monkeypatch.setattr(adapters, "_CAPABILITY", dict(adapters._CAPABILITY))
    monkeypatch.setattr(coordinator, "build_prefix_cache_plan",
                        coordinator.build_prefix_cache_plan)
    monkeypatch.setattr(apc, "_read_safetensors_tensor",
                        apc._read_safetensors_tensor)
    monkeypatch.setattr(apc, "model_apc_mode", apc.model_apc_mode)
    for name in ("_snapshot_exact_cache_entry", "_load_exact_cache_entry"):
        monkeypatch.setattr(apc.DiskBlockStore, name,
                            getattr(apc.DiskBlockStore, name))
    return apc


def served_logprobs(monkeypatch, lm, prompts, n, join_at=3):
    """Each request's per-step log-probabilities through the serve's batch
    generator (built through the serve's init, gmlx.spec.engine), greedy,
    ``n`` tokens a request, ``prompts[0]`` first and the rest joining at
    step ``join_at``. Returns ([steps, vocab] per request, the widest
    decode batch). A batch may sample a row once past its last token."""
    import importlib
    from types import SimpleNamespace

    import mlx.core as mx

    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
    from gmlx.spec import engine

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    monkeypatch.delenv("GMLX_DECODE_BATCH", raising=False)
    monkeypatch.setattr(ar.BatchGenerator, "__init__",
                        ar.BatchGenerator.__init__)
    if mx.default_device() == mx.cpu:
        generation_streams_on_cpu(monkeypatch)
    engine._install_apc_manager_stash()
    rows = {}
    real = ar._row_sampler

    class Spy:
        def __init__(self, inner):
            self.inner, self.uids = inner, []

        def bind(self, uids):
            self.uids = list(uids)
            return self.inner.bind(uids)

        def sample_target(self, logprobs, **kw):
            for i, uid in enumerate(self.uids):
                rows.setdefault(uid, []).append(logprobs[i].astype(mx.float32))
            return self.inner.sample_target(logprobs, **kw)

    monkeypatch.setattr(ar, "_row_sampler", lambda batch: Spy(real(batch)))
    proc = SimpleNamespace(tokenizer=SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(lm, proc, max_tokens=n,
                            sampler=lambda x: mx.argmax(x, axis=-1))
    uids, widest, step = [], 0, 0

    def insert(p):
        uids.extend(gen.insert([p], n, prompt_kwargs=[
            {"inputs_embeds": lm.input_embeds(mx.array([p]))}]))
    try:
        insert(prompts[0])
        while gen.has_work:
            gen.next()
            if gen._generation_batch is not None:
                widest = max(widest, len(gen._generation_batch.uids))
            step += 1
            if step == join_at:
                for p in prompts[1:]:
                    insert(p)
    finally:
        gen.close()
    monkeypatch.setattr(ar, "_row_sampler", real)
    return [mx.stack(rows[u]) for u in uids], widest


def production_dtypes(model):
    """``model`` as the loader gives it: in eval mode, and on the GPU with
    bf16 weights and its cast predicate's float32 pins. On the CPU, whose
    gather_mm takes float32 only and which has no TF32, it stays float32.
    Returns the model."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    model.eval()
    if mx.default_device() != mx.gpu:
        return model
    keep = model.cast_predicate
    model.update(tree_unflatten([
        (k, v.astype(mx.bfloat16) if keep(k) and v.dtype == mx.float32 else v)
        for k, v in tree_flatten(model.parameters())]))
    mx.eval(model.parameters())
    return model


def graph_ops(out, path) -> dict:
    """The op count of each primitive in the lazy graph of ``out``,
    exported to the dot file ``path``: the work the graph would run."""
    import collections
    import re

    import mlx.core as mx

    mx.export_to_dot(str(path), out)
    labels = re.findall(r'label\s*=\s*"([^"]+)"', open(path).read())
    return dict(collections.Counter(lab.split(" ")[0] for lab in labels))


def batched_gap(monkeypatch, lm, prompts, n, join_at=3):
    """Max abs log-probability difference of each request decoded in the
    serve's batch against the same request alone, and the widest batch."""
    import mlx.core as mx

    alone = [served_logprobs(monkeypatch, lm, [p], n)[0][0] for p in prompts]
    both, widest = served_logprobs(monkeypatch, lm, prompts, n, join_at)
    return [float(mx.abs(b[:len(a)] - a).max())
            for a, b in zip(alone, both)], widest


def tf32_route_or_skip():
    """Skip unless the default device is the GPU. A batch's float32 GEMM
    runs at TF32 only there; on the CPU a float32 router parity test
    passes with or without its fix."""
    import os

    import mlx.core as mx
    import pytest

    if (os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available()
            or mx.default_device() != mx.gpu):
        pytest.skip("TF32 is a GPU matmul; the CPU passes without the fix")


def served_batched_gap(monkeypatch, model, prompts, n, join_at=3):
    """``batched_gap`` on an owned text model in the loader's types,
    wrapped as the serve wraps it. A float32 router parity check: skipped
    off the GPU (``tf32_route_or_skip``)."""
    from gmlx.models.vlm_text_only import TextOnlyModel
    from gmlx.serve.bridge_vlm import _ensure_text_embedding_probe

    tf32_route_or_skip()
    wrap = TextOnlyModel(production_dtypes(model))
    _ensure_text_embedding_probe(wrap, model)
    return batched_gap(monkeypatch, wrap.language_model, prompts, n, join_at)


def gate_rows_match_alone(gate, d, rows=(2, 24, 64), seed=0):
    """Give a float32 router ``gate`` (``(inds, weights)`` from ``x``)
    random weights and a selection bias, and check that each of ``rows``
    bf16 rows picks the experts it picks alone, at the weights it gets
    alone. A batch's float32 GEMM at TF32 moved them about 1e-5. Skipped off the GPU."""
    import mlx.core as mx
    import numpy as np

    tf32_route_or_skip()

    rng = np.random.default_rng(seed)
    e = gate.weight.shape[0]
    gate.weight = mx.array((rng.standard_normal((e, d)) * 0.02)
                           .astype(np.float32))
    gate.e_score_correction_bias = mx.array(
        (rng.standard_normal(e) * 0.05).astype(np.float32))
    gate.eval()
    x = mx.array((rng.standard_normal((max(rows), d)) * 0.5)
                 .astype(np.float32)).astype(mx.bfloat16)

    def run(v):
        inds, w = gate(v[None])
        k = inds.shape[-1]
        inds = np.array(inds).reshape(-1, k)
        w = np.array(w.astype(mx.float32)).reshape(-1, k)
        order = np.argsort(inds, axis=-1)
        return (np.take_along_axis(inds, order, -1),
                np.take_along_axis(w, order, -1))

    alone = [run(x[i:i + 1]) for i in range(max(rows))]
    ai = np.concatenate([a[0] for a in alone])
    aw = np.concatenate([a[1] for a in alone])
    for t in rows:
        inds, w = run(x[:t])
        assert (inds == ai[:t]).all(), t
        np.testing.assert_allclose(w, aw[:t], rtol=0, atol=1e-6, err_msg=str(t))


def bind_stock_checkpoint_methods(batch):
    """Bind the stock PromptProcessingBatch checkpoint predicates to a fake
    batch, so the stock checkpoint store runs against it unchanged. A fake
    without an APC coordinator reads its checkpoint mode from _apc_mode.
    Returns the batch."""
    import types

    from gmlx._vendor.mlx_vlm.generate.ar import PromptProcessingBatch

    for name in ("_apc_uses_checkpoints", "_apc_pending_checkpoint"):
        setattr(batch, name,
                types.MethodType(getattr(PromptProcessingBatch, name), batch))
    return batch


def mint_type43_gguf(path, tensors, *, pad_last=True, cut=0, tail=0,
                     arch="deepseek41") -> bytes:
    """A GGUF whose tensors all carry GGML type id 43, which gguf-py cannot
    write. ``tensors`` is ``[(name, dims, fmt, data)]`` in file order, with
    ``fmt`` a key of ``TYPE_43_FORMATS`` and ``data`` the tensor's bytes or
    None for zeros. ``cut`` drops bytes off the end of the file and ``tail``
    appends zeros to it."""
    import struct

    from gmlx.load.headerscan import TYPE_43_FORMATS

    align = 32

    def s(b: bytes) -> bytes:
        return struct.pack("<Q", len(b)) + b

    kv = s(b"general.architecture") + struct.pack("<I", 8) + s(arch.encode())
    infos, off, blobs = b"", 0, []
    for name, dims, fmt, data in tensors:
        n = 1
        for d in dims:
            n *= d
        block, tsize = TYPE_43_FORMATS[fmt]
        size = n // block * tsize
        blob = bytes(size) if data is None else bytes(data)
        assert len(blob) == size, (name, len(blob), size)
        infos += (s(name.encode()) + struct.pack("<I", len(dims))
                  + struct.pack(f"<{len(dims)}Q", *dims)
                  + struct.pack("<IQ", 43, off))
        blobs.append(blob)
        off = (off + size + align - 1) // align * align
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + kv + infos
    body = bytearray(head + bytes(-len(head) % align))
    for i, blob in enumerate(blobs):
        body += blob
        if pad_last or i + 1 < len(blobs):
            body += bytes(-len(body) % align)
    out = bytes(body[:len(body) - cut]) + bytes(tail)
    with open(path, "wb") as f:
        f.write(out)
    return out


FLASH_NEXT = "Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf"
FLASH_NEXT_MTP = "mtp-Qwen3.8-Flash-Next-Q8_0.gguf"


def flash_next_under_its_table(monkeypatch, lib) -> int:
    """Qwen3.8-Flash-Next as minted headers in ``lib`` beside llama.cpp's
    NextN sidecar, under a stream budget that its per-layer embedding
    table alone brings it under: the table streams from the file and the
    experts stay in memory. Returns the table's bytes."""
    import numpy as np
    from gguf import GGMLQuantizationType, GGUFWriter

    import gmlx.device as device
    import gmlx.load.discovery as discovery

    w = GGUFWriter(str(lib / FLASH_NEXT), "qwen4exp")
    w.add_uint32("qwen4exp.block_count", 2)
    w.add_uint32("qwen4exp.expert_count", 4)
    w.add_uint32("qwen4exp.embedding_length", 64)
    table = np.ones((4096, 33), np.int8)
    w.add_tensor("per_layer_token_embd.weight", table,
                 raw_dtype=GGMLQuantizationType.I8)
    w.add_tensor("blk.0.ffn_gate_exps.weight",
                 np.zeros((4, 16, 64), np.float32))
    w.add_tensor("blk.0.attn_q.weight", np.zeros((64, 64), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    w = GGUFWriter(str(lib / FLASH_NEXT_MTP), "qwen4exp")
    w.add_uint32("qwen4exp.block_count", 3)
    w.add_uint32("qwen4exp.nextn_predict_layers", 1)
    w.add_uint32("qwen4exp.expert_count", 4)
    w.add_uint32("qwen4exp.embedding_length", 64)
    w.add_tensor("blk.2.nextn.eh_proj.weight",
                 np.zeros((64, 128), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    rest = discovery.text_tensor_bytes(str(lib / FLASH_NEXT)) - table.nbytes
    monkeypatch.setattr(discovery, "_stream_budget_bytes", lambda: rest)
    monkeypatch.setattr(device, "stream_budget_bytes", lambda: rest)
    return table.nbytes


# The words a user of `gmlx pull` never reads: the catalog, the picker and
# every line a catalog pull prints say "faster replies" and "image input".
PULL_BANNED_WORDS = ("kv", "drafter", "mtp", "moe", "experts", "mmproj")


def _image_model_names() -> list:
    """The image models' names and titles, longest first: tokens the user
    types or the publisher chose (FLUX.2 klein 9B KV)."""
    from gmlx.image.catalog import RECIPES

    names = {r.name for r in RECIPES.values()} | {r.title.lower() for r in RECIPES.values()}
    return sorted(names, key=len, reverse=True)


def banned_words(text: str, *, skip_commands: bool = True) -> list:
    """The banned words in ``text``, outside the tokens the user types or
    finds in their own files: command lines (``gmlx ...``), ``.gguf`` file
    names, quant names, and the config keys ``stream: experts``,
    ``draft_gguf`` and ``mmproj`` named as keys."""
    import re

    hits = []
    for line in text.splitlines():
        if skip_commands and line.strip().startswith("gmlx "):
            continue
        probe = re.sub(r"\S+\.gguf", "", line)
        probe = re.sub(r"\b[A-Z0-9_-]*Q\d[A-Z0-9_-]*\b", "", probe)
        probe = re.sub(r"stream: experts|\bdraft_gguf\b|\bmmproj\b(?= key|:)", "", probe)
        probe = probe.lower()
        for name in _image_model_names():
            probe = probe.replace(name, "")
        hits += [w for w in PULL_BANNED_WORDS if w in probe]
    return hits


def spy_guards(monkeypatch) -> list:
    """Each call of ``gmlx.mlx_guards.pad`` and ``concatenate`` from now on,
    as ("pad", the axes it widens) or ("concatenate", its axis), before it
    goes on to the guard. The guarded sites look the guards up on the
    module when they run, so the patch reaches them, and a site that calls
    the stock op leaves no call."""
    from gmlx import mlx_guards

    calls = []
    pad, concatenate = mlx_guards.pad, mlx_guards.concatenate

    def spy_pad(x, pad_width, *args, **kwargs):
        calls.append(("pad", tuple(i for i, (lo, hi) in enumerate(pad_width) if lo or hi)))
        return pad(x, pad_width, *args, **kwargs)

    def spy_concatenate(arrays, axis=0):
        arrays = list(arrays)
        calls.append(("concatenate", axis % arrays[0].ndim))
        return concatenate(arrays, axis)

    monkeypatch.setattr(mlx_guards, "pad", spy_pad)
    monkeypatch.setattr(mlx_guards, "concatenate", spy_concatenate)
    return calls


def mint_lora_gguf(path, arch, pairs, *, alpha=1.0) -> None:
    """Write a GGUF LoRA adapter: ``pairs`` maps a base tensor name to its
    ``(a, b)`` numpy factors, ``a (r, in)`` and ``b (out, r)`` for a dense
    target, ``a (E, r, in)`` and ``b (E, out, r)`` for an expert stack."""
    import gguf
    import numpy as np

    w = gguf.GGUFWriter(str(path), arch)
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(alpha))
    for name, (a, b) in pairs.items():
        w.add_tensor(f"{name}.lora_a", np.ascontiguousarray(a, np.float32))
        w.add_tensor(f"{name}.lora_b", np.ascontiguousarray(b, np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def require_arch(gguf_index: dict, arch: str) -> str:
    """Return one GGUF path for ``arch`` from the ``gguf_index`` fixture,
    or skip the test."""
    import pytest

    paths = gguf_index.get(arch)
    if not paths:
        pytest.skip(f"no {arch!r} GGUF under KQUANT_TEST_GGUF_DIR (have: {sorted(gguf_index)})")
    return paths[0]


def apc_disk_restore(tmp_path, prompt_cache, token_ids, edit=None):
    """Write ``prompt_cache`` to an APC disk shard and load it back: the
    restored caches, or None when the store misses. ``edit(prefix,
    metadata)`` changes each entry's metadata as it is written."""
    from gmlx._vendor.mlx_vlm import apc

    store = apc.DiskBlockStore(tmp_path, namespace="t")
    if edit is not None:
        snap = store._snapshot_exact_cache_entry

        def edited(c, prefix, arrays, metadata):
            ok = snap(c, prefix, arrays, metadata)
            edit(prefix, metadata)
            return ok

        store._snapshot_exact_cache_entry = edited
    try:
        store._write_exact_cache_snapshot(
            store.dir / f"exact_{9:032x}{store.SUFFIX}",
            apc._DiskExactCacheSnapshot(
                cache_hash=9, token_ids=tuple(token_ids), extra_hash=0,
                prompt_cache=prompt_cache))
        loaded = store.load_exact_cache(9)
    finally:
        stop = getattr(store, "close", None) or getattr(store, "stop", None)
        if callable(stop):
            stop()
    return None if loaded is None else loaded[2]


def blocked_waits(event) -> list:
    """Record each wait on ``event`` made while it is unset, which blocks
    its caller: the timeouts of those waits, in order. A test that pins
    that nothing waited on a drop reads the list empty, with no clock."""
    blocked: list = []
    wait = event.wait

    def recorded(timeout=None):
        if not event.is_set():
            blocked.append(timeout)
        return wait(timeout)

    event.wait = recorded
    return blocked


def device_beside(monkeypatch, target, name, run, times=4):
    """The default device the main thread reads each time ``run``, on
    another thread, calls ``target.name``: the other thread waits there
    while it is read. With ``name`` None, ``target`` lists the
    ``(target, name)`` pairs to wait at."""
    import threading

    import mlx.core as mx

    at, back = threading.Event(), threading.Event()
    worker = []

    def hooked(real):
        def hook(*a, **k):
            if worker and threading.get_ident() == worker[0]:
                at.set()
                assert back.wait(30)
                back.clear()
            return real(*a, **k)
        return hook

    for t, n in ([(target, name)] if name is not None else target):
        monkeypatch.setattr(t, n, hooked(getattr(t, n)))
    failed = []

    def work():
        worker.append(threading.get_ident())
        try:
            for _ in range(times):
                run()
        except BaseException as exc:  # noqa: BLE001
            failed.append(exc)

    seen = []
    t = threading.Thread(target=work)
    t.start()
    while t.is_alive():
        if at.wait(0.05):
            at.clear()
            seen.append(mx.default_device())
            back.set()
    t.join()
    assert not failed, failed
    assert seen
    return seen
