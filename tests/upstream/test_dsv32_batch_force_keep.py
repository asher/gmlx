"""The DSA indexer's force-keep (sink and local window) in a decode batch.

With GMLX_DSV32_SPARSE=1 the fp32 indexer forces each query's sink and
local keys into its top-k. A decode batch built them from the offset after
the cache's in-place update, as one row: the step failed on the reshape.
Each row now forces its own sink, after its left padding, and the window
before its query. Each row prefills alone, the caches merge into the
batch, and the batch decodes the forced tokens as each row does alone.
CPU, float32."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from test_dsv32_mask_decode import _build

import gmlx.upstream.dsv32_patches as dsv32_patches
from gmlx._vendor.mlx_lm.generate import _merge_caches


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def test_a_batched_row_forces_its_own_sink_and_window(monkeypatch):
    monkeypatch.setenv("GMLX_DSV32_SPARSE", "1")
    monkeypatch.setenv("GMLX_DSV32_SINK", "1")
    monkeypatch.setenv("GMLX_DSV32_LOCAL", "2")
    m = _build(index_topk=4)
    mx.random.seed(1)
    m.update(nn.utils.tree_unflatten([
        (k, mx.random.normal(v.shape) * 0.3)
        for k, v in nn.utils.tree_flatten(m.parameters())]))
    dsv32_patches._patch_dsv32_indexer_fp32(m)
    prompts = [[(7 * i + 3) % 120 + 1 for i in range(13)],
               [(5 * i + 2) % 120 + 1 for i in range(9)]]
    forced = [[4, 9, 13], [21, 8, 30]]

    def prefill(p):
        cache = m.make_cache()
        m(mx.array([p]), cache=cache)
        return cache

    alone = []
    for p, f in zip(prompts, forced):
        cache = prefill(p)
        alone.append([m(mx.array([[t]]), cache=cache)[0, -1] for t in f])
    batch = _merge_caches([prefill(p) for p in prompts])
    for step, toks in enumerate(zip(*forced)):
        got = m(mx.array([[t] for t in toks]), cache=batch)[:, -1]
        for row in range(2):
            gap = float(mx.abs(got[row] - alone[row][step]).max())
            assert gap < 1e-4, (row, step, gap)
