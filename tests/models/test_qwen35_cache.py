"""Qwen35ArraysCache: the vendored qwen3.5 model's recurrent cache keeps
0.6.15 metadata semantics (advance rebinds left_padding and lengths) on
the mlx-vlm 0.7.3 ArraysCache base. CPU; the disk prompt cache case builds
a tiny model, the rest run with no model."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from gmlx._vendor.mlx_vlm import apc_adapters
from gmlx._vendor.mlx_vlm.models.cache import ArraysCache

from gmlx.models.qwen35.cache import Qwen35ArraysCache
from gmlx.models.qwen35.language import (
    LanguageModel,
    _qwen3_5_left_padding_info,
    _qwen3_5_lengths_info,
)


def _cache(lp=(3, 0), lengths=None):
    c = Qwen35ArraysCache(size=2, left_padding=list(lp))
    if lengths is not None:
        c.lengths = mx.array(lengths)
    c[0] = mx.zeros((len(lp), 3, 8))
    c[1] = mx.ones((len(lp), 2, 4, 4))
    return c


def test_advance_rebinds_without_mutating_the_old_arrays():
    c = _cache(lengths=(5, 2))
    lp, ln = c.left_padding, c.lengths
    c.advance(2)
    assert c.left_padding is not lp and c.lengths is not ln
    assert c.left_padding.tolist() == [1, -2]
    assert c.lengths.tolist() == [3, 0]
    assert lp.tolist() == [3, 0] and ln.tolist() == [5, 2]
    assert c._left_padding_advance == 0 and c._lengths_advance == 0
    # Reads between advances return one object, so identity memos hit.
    assert c.left_padding is c.left_padding
    assert c.make_mask(3).tolist() == [[False, True, True], [True, True, True]]


def test_memo_helpers_track_every_advance():
    c = _cache(lengths=(5, 2))
    assert _qwen3_5_left_padding_info(c) == ((3, 0), 3)
    assert _qwen3_5_lengths_info(c) == 2
    c.advance(1)
    assert _qwen3_5_left_padding_info(c) == ((2, -1), 2)
    assert _qwen3_5_lengths_info(c) == 1


def test_make_cache_builds_the_gmlx_class():
    layers = [SimpleNamespace(is_linear=True), SimpleNamespace(is_linear=False)]
    caches = LanguageModel.make_cache(SimpleNamespace(layers=layers))
    assert type(caches[0]) is Qwen35ArraysCache
    assert type(caches[1]).__name__ == "KVCache"


def test_abort_restores_the_saved_metadata():
    c = _cache(lengths=(5, 2))
    gen = c.start_speculation(2)
    c.advance(2)
    c.abort_speculation(gen)
    assert c.left_padding.tolist() == [3, 0]
    assert c.lengths.tolist() == [5, 2]


def test_commit_settles_the_advance_offset():
    c = _cache()
    gen = c.start_speculation(2)
    c.update_recurrent(1, 2, lambda s, steps: (None, s + 1, (s + 0.5)[:, None]))
    c.update_window(0, mx.zeros((2, 5, 8)), 3)
    c.advance(2)
    c.commit_speculation([1, 1], gen)
    assert c._left_padding_advance == 0
    assert c.left_padding.tolist() == [2, -1]


def test_apc_contract_carries_over_from_the_base():
    c = _cache()
    assert apc_adapters.resolve_capability(c) is apc_adapters.Capability.CHECKPOINT
    assert apc_adapters.apc_exact_eligible(c)
    targets = []
    clone = apc_adapters.clone_cache_entry(
        c, min_capacity_tokens=0, eval_targets=targets)
    assert type(clone) is Qwen35ArraysCache
    assert mx.array_equal(clone[1], c[1])


def test_extract_and_merge_keep_the_class():
    c = _cache()
    row = c.extract(1)
    assert type(row) is Qwen35ArraysCache
    merged = Qwen35ArraysCache.merge([row, c.extract(0)])
    assert type(merged) is Qwen35ArraysCache
    assert isinstance(merged, ArraysCache)



def test_a_disk_restore_keeps_the_class(tmp_path):
    # The disk prompt cache names each recurrent cache's class, so the
    # restore builds Qwen35ArraysCache again, as the memory tier does. The
    # bit-equal decode after it is a guard: the base class decodes the same.
    # On the CPU, for exact fp32.
    from helpers import apc_disk_restore

    import gmlx.models.qwen35.owned as qwen35_owned
    from gmlx._vendor.mlx_vlm.models.qwen3_5.config import TextConfig

    cfg = TextConfig(
        model_type="qwen3_5", hidden_size=64, intermediate_size=128,
        linear_num_value_heads=4, linear_num_key_heads=2,
        linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, num_hidden_layers=4, num_attention_heads=4,
        rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=2,
        max_position_embeddings=2048, tie_word_embeddings=True, head_dim=32,
        rope_parameters={"type": "default", "mrope_section": [2, 1, 1],
                         "rope_theta": 100000, "partial_rotary_factor": 0.25},
        full_attention_interval=4,
    )
    top = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=124, video_token_id=125, vision_start_token_id=126)
    ids = [3, 17, 42, 9, 8, 7, 6, 5, 4, 11, 12, 13, 20, 21, 50, 51]
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(11)
        lm = qwen35_owned.language_model_class("qwen3_5")(cfg, top)
        mx.eval(lm.parameters())
        cache = lm.make_cache()
        mx.eval(lm(mx.array([ids[:12]]), cache=cache).logits)
        restored = apc_disk_restore(tmp_path, cache, ids[:12])
        assert Qwen35ArraysCache in {type(c) for c in cache}
        assert [type(c) for c in restored] == [type(c) for c in cache]
        for t in ids[12:]:
            want = lm(mx.array([[t]]), cache=cache).logits
            got = lm(mx.array([[t]]), cache=restored).logits
            assert np.array_equal(np.array(got), np.array(want))
    finally:
        mx.set_default_device(prev)


def test_a_disk_restore_whose_class_will_not_build_is_a_miss(
        tmp_path, monkeypatch):
    # A class the shard names that refuses to build loads as a miss, not
    # an error out of the prompt cache lookup.
    from helpers import apc_disk_restore

    c = _cache()

    def refuse(self, *args, **kwargs):
        raise TypeError("refused")

    monkeypatch.setattr(Qwen35ArraysCache, "__init__", refuse)
    assert apc_disk_restore(tmp_path, [c], [1, 2, 3]) is None
