"""Muse Glimmer vision: the pure index math, the mmproj remap and the image
preprocessor's grid search. CPU-only - no GGUF, no weights, no image decode.

Everything here is a function of the patch grid or of a tensor name, and every
one of them is a silent-failure surface: a wrong permutation, a transposed patch
conv or an off-by-one grid produces a model that runs and describes the wrong
picture. The expectations are derived from llama.cpp (``clip.cpp`` window/ds
permutations and ``muse_glimmer_grid_size`` in ``tools/mtmd/mtmd-image.cpp``),
not read back off this port.
"""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from gmlx.models.muse_glimmer.vlm_model import (  # noqa: E402
    pixel_shuffle_order,
    window_order,
    window_partition,
)
from gmlx.load.vlm import (  # noqa: E402
    _MuseGlimmerGgufImageProcessor,
    _muse_glimmer_vision_name,
    remap_vision_arrays,
)

# --- window permutation -------------------------------------------------------


def test_window_order_is_a_permutation_with_one_segment_per_patch():
    perm, segment = window_order(7, 5, 3)
    assert sorted(perm) == list(range(35))
    assert len(segment) == 35


def test_window_order_is_the_identity_when_the_grid_fits_one_window():
    perm, segment = window_order(4, 4, 32)
    assert perm == list(range(16))
    assert set(segment) == {0}


def test_window_order_partial_edge_windows():
    # 3x3 grid, window 2: windows of 4, 2, 2 and 1 patches, in row-major window
    # order, exactly as llama.cpp builds them.
    perm, segment = window_order(3, 3, 2)
    assert perm == [0, 1, 3, 4, 2, 5, 6, 7, 8]
    assert segment == [0, 0, 0, 0, 1, 1, 2, 2, 3]


def test_segments_are_contiguous_so_the_mask_is_block_diagonal():
    _, segment = window_order(9, 6, 4)
    assert segment == sorted(segment)


def test_two_patches_share_a_segment_iff_they_share_a_window():
    grid_w, grid_h, window = 7, 5, 3
    perm, segment = window_order(grid_w, grid_h, window)
    for i, p in enumerate(perm):
        for j, q in enumerate(perm):
            same_window = ((p % grid_w) // window == (q % grid_w) // window
                           and (p // grid_w) // window == (q // grid_w) // window)
            assert (segment[i] == segment[j]) is same_window


def test_inverse_permutation_restores_row_major_order():
    # The tower undoes the permutation with a scatter of arange; if that is
    # wrong the patch features land under the wrong soft tokens.
    perm = mx.array(window_order(7, 5, 3)[0])
    inverse = mx.zeros(perm.shape, dtype=mx.int32)
    inverse[perm] = mx.arange(perm.size, dtype=mx.int32)
    x = mx.arange(35).reshape(35, 1)
    assert mx.take(mx.take(x, perm, axis=0), inverse, axis=0).reshape(-1).tolist() \
        == list(range(35))


# --- size-grouped partition (the batched-attention layout) --------------------


def test_partition_windows_match_window_order_on_every_grid():
    # window_partition reorders windows for maskless batching; the membership
    # of every window must be identical to llama.cpp's row-major layout, or
    # the attention pattern silently changes.
    for grid_h in range(1, 12):
        for grid_w in range(1, 12):
            perm_o, segment = window_order(grid_w, grid_h, 4)
            perm_p, groups = window_partition(grid_w, grid_h, 4)
            assert sorted(perm_p) == list(range(grid_h * grid_w))
            reference: dict[int, list[int]] = {}
            for p, s in zip(perm_o, segment):
                reference.setdefault(s, []).append(p)
            expected = {frozenset(v) for v in reference.values()}
            got = set()
            for start, n_win, w_len in groups:
                for i in range(n_win):
                    got.add(frozenset(
                        perm_p[start + i * w_len:start + (i + 1) * w_len]))
            assert got == expected, (grid_h, grid_w)


def test_partition_groups_tile_the_permutation_exactly():
    perm, groups = window_partition(9, 6, 4)
    assert groups[0][0] == 0
    for (s0, n0, w0), (s1, _, _) in zip(groups, groups[1:]):
        assert s0 + n0 * w0 == s1
    s, n, w = groups[-1]
    assert s + n * w == len(perm) == 54


def test_partition_orders_groups_largest_first():
    # 9 wide x 6 high, window 4: two interior 4x4=16, one right-edge 4x1=4,
    # two bottom 2x4=8, one corner 2x1=2. Largest first keeps the dominant
    # batch leading.
    _, groups = window_partition(9, 6, 4)
    assert [(n, w) for _, n, w in groups] == [(2, 16), (2, 8), (1, 4), (1, 2)]


def test_partition_single_window_grid_is_one_group():
    perm, groups = window_partition(3, 2, 32)
    assert perm == list(range(6))
    assert groups == [(0, 1, 6)]


def test_batched_attention_matches_the_masked_reference():
    """The whole tiny tower, new batched path vs the dense block-diagonal
    mask it replaced. Any partition or reshape mistake shows up as a large
    error here; float noise does not."""
    from gmlx.models.muse_glimmer.vlm_model import (
        VisionConfig, VisionModel, _rope_2d, _rope_tables)

    cfg = VisionConfig(num_hidden_layers=4, hidden_size=64,
                       intermediate_size=128, num_attention_heads=4,
                       num_position_embeddings=16)   # window side 4
    model = VisionModel(cfg)
    mx.eval(model.parameters())

    def masked_reference(pixel_values):
        patch = cfg.patch_size
        grid_h = pixel_values.shape[1] // patch
        grid_w = pixel_values.shape[2] // patch
        x = model.patch_embed(pixel_values).reshape(1, grid_h * grid_w, -1)
        x = x + model._position_embedding(grid_w, grid_h)[None]
        perm, segment = window_order(grid_w, grid_h, model.window)
        perm, seg = mx.array(perm), mx.array(segment)
        mask = (seg[:, None] == seg[None, :])[None, None]
        x = mx.take(model.pre_layernorm(x), perm, axis=1)
        half = (cfg.hidden_size // cfg.num_attention_heads) // 2
        tw = _rope_tables(perm % grid_w + 1, half, cfg.rope_theta)
        th = _rope_tables(perm // grid_w + 1, half, cfg.rope_theta)
        n_layer = len(model.layers)
        for idx, layer in enumerate(model.layers):
            is_global = (idx == n_layer - 1
                         or (idx + 1) % cfg.sparse_factor == 0)
            h = layer.layer_norm1(x)
            a = layer.self_attn
            B, L, _ = h.shape
            shp = (B, L, a.n_heads, a.head_dim)
            q = _rope_2d(a.q_proj(h).reshape(shp).transpose(0, 2, 1, 3), tw, th)
            k = _rope_2d(a.k_proj(h).reshape(shp).transpose(0, 2, 1, 3), tw, th)
            v = a.v_proj(h).reshape(shp).transpose(0, 2, 1, 3)
            o = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=a.scale, mask=None if is_global else mask)
            x = x + a.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))
            x = x + layer.mlp(layer.layer_norm2(x))
        x = model.post_layernorm(x)
        inverse = mx.zeros(perm.shape, dtype=mx.int32)
        inverse[perm] = mx.arange(perm.size, dtype=mx.int32)
        return mx.take(x, inverse, axis=1)[0]

    for grid_h, grid_w in [(4, 4), (7, 5), (2, 6), (1, 1)]:
        img = mx.random.normal(
            (1, grid_h * cfg.patch_size, grid_w * cfg.patch_size, 3))
        got, ref = model(img), masked_reference(img)
        mx.eval(got, ref)
        err = float(mx.abs(got - ref).max().item())
        # tf32 gemm noise on M5 reaches ~4e-4 at (7,5); a partition or
        # reshape bug is orders larger.
        assert err < 1e-3, (grid_h, grid_w, err)


# --- pixel shuffle ------------------------------------------------------------


def test_pixel_shuffle_groups_each_cell_contiguously():
    # 4x2 grid, merge 2: cell (0,0) is patches 0,1,4,5 and cell (0,1) is 2,3,6,7.
    assert pixel_shuffle_order(4, 2, 2) == [0, 1, 4, 5, 2, 3, 6, 7]


def test_pixel_shuffle_covers_every_patch_once():
    order = pixel_shuffle_order(6, 4, 2)
    assert sorted(order) == list(range(24))


def test_pixel_shuffle_merge_one_is_the_identity():
    assert pixel_shuffle_order(5, 3, 1) == list(range(15))


def test_pixel_shuffle_drops_the_ragged_edge():
    # An odd grid side has no partial cell: llama.cpp merges floor(side/merge)
    # cells and the preprocessor guarantees even sides anyway.
    assert len(pixel_shuffle_order(5, 3, 2)) == (5 // 2) * (3 // 2) * 4


# --- mmproj tensor remap ------------------------------------------------------

_ROOTS = (
    "mm.0.weight", "mm.1.weight", "mm.2.weight",
    "v.patch_embd.weight", "v.position_embd.weight",
    "v.post_ln.bias", "v.post_ln.weight", "v.pre_ln.bias", "v.pre_ln.weight",
)
_BLK_LEAVES = (
    "attn_q", "attn_k", "attn_v", "attn_out", "ln1", "ln2", "ffn_up", "ffn_down",
)


def _mmproj_names(n_layers=2):
    names = list(_ROOTS)
    for i in range(n_layers):
        for leaf in _BLK_LEAVES:
            names += [f"v.blk.{i}.{leaf}.weight", f"v.blk.{i}.{leaf}.bias"]
    return names


def test_every_mmproj_tensor_is_claimed():
    assert all(_muse_glimmer_vision_name(n) is not None for n in _mmproj_names())


def test_only_the_patch_conv_is_flagged_for_transpose():
    flagged = [n for n in _mmproj_names() if _muse_glimmer_vision_name(n)[1]]
    assert flagged == ["v.patch_embd.weight"]


def test_projector_splits_across_the_adapter_and_the_llm():
    # mm.0/mm.1 are the mmproj-side adapter; mm.2 projects into the text
    # residual width and lives outside it, where the HF checkpoint keeps it.
    assert _muse_glimmer_vision_name("mm.0.weight")[0] == "vision_adapter.fc1.weight"
    assert _muse_glimmer_vision_name("mm.1.weight")[0] == "vision_adapter.fc2.weight"
    assert _muse_glimmer_vision_name("mm.2.weight")[0] == "vision_projection.weight"


def test_ffn_up_and_down_keep_their_direction():
    # fc1 widens and fc2 narrows; swapping them still loads (both linears exist)
    # and silently produces garbage features.
    assert _muse_glimmer_vision_name("v.blk.3.ffn_up.weight")[0] \
        == "vision_tower.layers.3.mlp.fc1.weight"
    assert _muse_glimmer_vision_name("v.blk.3.ffn_down.bias")[0] \
        == "vision_tower.layers.3.mlp.fc2.bias"


def test_block_norms_and_attention_land_on_the_vendored_paths():
    got = {leaf: _muse_glimmer_vision_name(f"v.blk.0.{leaf}.weight")[0]
           for leaf in _BLK_LEAVES}
    assert got["ln1"] == "vision_tower.layers.0.layer_norm1.weight"
    assert got["ln2"] == "vision_tower.layers.0.layer_norm2.weight"
    assert got["attn_q"] == "vision_tower.layers.0.self_attn.q_proj.weight"
    assert got["attn_out"] == "vision_tower.layers.0.self_attn.o_proj.weight"


def test_position_embedding_is_a_bare_array_not_a_module_weight():
    # The tower holds it as a plain mx.array attribute, so the target name has
    # no ``.weight`` suffix.
    assert _muse_glimmer_vision_name("v.position_embd.weight")[0] \
        == "vision_tower.position_embedding"


def test_unknown_tensor_is_skipped_not_guessed():
    assert _muse_glimmer_vision_name("v.blk.0.mystery.weight") is None
    assert _muse_glimmer_vision_name("a.blk.0.attn_q.weight") is None


def test_remap_transposes_the_patch_conv_and_skips_nothing():
    arrays = {n: mx.zeros((2, 2)) for n in _mmproj_names()}
    arrays["v.patch_embd.weight"] = mx.zeros((8, 3, 14, 14))   # [out, in, kH, kW]
    out, skipped, kq = remap_vision_arrays(arrays, "muse_glimmer")
    assert skipped == [] and kq == {}
    assert out["vision_tower.patch_embed.weight"].shape == (8, 14, 14, 3)
    assert len(out) == len(arrays)


# --- image preprocessing grid search -----------------------------------------

CELL = 28   # patch_size 14 * spatial_merge_size 2


def _proc(max_image_tokens=4096):
    return _MuseGlimmerGgufImageProcessor(
        image_mean=[0.5] * 3, image_std=[0.5] * 3,
        max_image_tokens=max_image_tokens)


@pytest.mark.parametrize("h,w,expect", [
    (280, 280, (280, 280)),        # exact square, no search needed
    (280, 140, (280, 140)),        # exact 2:1
    (300, 200, (308, 196)),        # 10.71 x 7.14: the 11x7 tie wins on tokens
    (10, 100, (28, 112)),          # thinner than one cell: clamps the short side
    (10, 10, (28, 28)),            # smaller than one cell
])
def test_target_grid_matches_the_llama_cpp_search(h, w, expect):
    assert _proc()._target_hw(h, w) == expect


def test_ties_go_to_the_larger_grid():
    # 300x200 has |11/7 - 3/2| == |10/7 - 3/2|; llama.cpp breaks the tie toward
    # more tokens, which is 11x7 rather than 10x7.
    h_out, w_out = _proc()._target_hw(300, 200)
    assert (h_out // CELL, w_out // CELL) == (11, 7)


@pytest.mark.parametrize("h,w", [(4000, 4000), (8000, 1000), (1000, 8000),
                                 (1234, 567), (33, 4001)])
def test_output_is_always_whole_cells_under_the_token_cap(h, w):
    proc = _proc()
    h_out, w_out = proc._target_hw(h, w)
    assert h_out % CELL == 0 and w_out % CELL == 0
    assert h_out >= CELL and w_out >= CELL
    assert proc.soft_tokens(h_out, w_out) <= proc.max_image_tokens


def test_oversized_image_shrinks_to_the_cap_keeping_its_ratio():
    proc = _proc()
    h_out, w_out = proc._target_hw(20000, 10000)
    assert (h_out // CELL, w_out // CELL) == (90, 45)
    assert proc.soft_tokens(h_out, w_out) == 4050


def test_square_oversized_image_lands_exactly_on_the_cap():
    proc = _proc()
    h_out, w_out = proc._target_hw(10000, 10000)
    assert (h_out, w_out) == (64 * CELL, 64 * CELL)
    assert proc.soft_tokens(h_out, w_out) == 4096


def test_no_candidate_under_the_cap_falls_back_to_round_and_clamp():
    # A 100:1 image against a 1-token budget: every floor/ceil pair either has a
    # zero side or exceeds the cap, so the search rounds and clamps instead of
    # returning nothing.
    h_out, w_out = _proc(max_image_tokens=1)._target_hw(1000, 10)
    assert (h_out // CELL, w_out // CELL) == (10, 1)


def test_soft_tokens_counts_merged_cells():
    proc = _proc()
    assert proc.soft_tokens(280, 140) == 10 * 5
    assert proc.soft_tokens(CELL, CELL) == 1


# --- Muse Glimmer 1.5: projector, temporal patch, video pool & processor -----


def test_glimmer_1_5_projector_resolves_and_maps_patch_embed_1():
    from gmlx.load.vlm import resolve_vlm_model_type

    assert resolve_vlm_model_type(
        "muse-glimmer", {"clip.vision.projector_type": "muse-glimmer-1.5"}
    ) == "muse_glimmer"
    assert _muse_glimmer_vision_name("v.patch_embd.weight.1") == (
        "vision_tower.patch_embed_1.weight", True)

    arrays = {n: mx.zeros((2, 2)) for n in _mmproj_names()}
    arrays["v.patch_embd.weight"] = mx.zeros((8, 3, 14, 14))
    arrays["v.patch_embd.weight.1"] = mx.zeros((8, 3, 14, 14))
    out, skipped, kq = remap_vision_arrays(arrays, "muse_glimmer")
    assert skipped == [] and kq == {}
    assert out["vision_tower.patch_embed_1.weight"].shape == (8, 14, 14, 3)


def test_vlm_config_sets_1_5_temporal_patch_and_video_pool():
    from gmlx.load.vlm import _synthesize_muse_glimmer_vlm_config

    text = {"model_type": "muse_glimmer", "hidden_size": 64, "vocab_size": 320}
    mm = {
        "clip.vision.projector_type": "muse-glimmer-1.5",
        "clip.vision.block_count": 2,
        "clip.vision.embedding_length": 32,
        "clip.vision.feed_forward_length": 64,
        "clip.vision.attention.head_count": 4,
        "clip.vision.image_size": 224,
        "clip.vision.patch_size": 14,
        "clip.vision.projection_dim": 64,
        "clip.vision.spatial_merge_size": 2,
    }
    shapes = {
        "v.patch_embd.weight": (32, 3, 14, 14),
        "v.patch_embd.weight.1": (32, 3, 14, 14),
        "v.position_embd.weight": (16, 32),
        "mm.0.weight": (48, 128),
    }
    llm_meta = {"tokenizer.ggml.tokens": ["a", "<|patch|>", "<|video|>"]}
    cfg = _synthesize_muse_glimmer_vlm_config(text, mm, llm_meta, shapes)
    assert cfg["vision_config"]["has_temporal_patch"] is True
    assert cfg["vision_config"]["video_pool_factor"] == 2
    assert cfg["image_token_id"] == 1 and cfg["image_token_index"] == 1
    assert cfg["video_token_id"] == 2 and cfg["video_token_index"] == 2

    mm_1_0 = {**mm, "clip.vision.projector_type": "muse-glimmer"}
    shapes_1_0 = {k: v for k, v in shapes.items() if k != "v.patch_embd.weight.1"}
    cfg_1_0 = _synthesize_muse_glimmer_vlm_config(
        text, mm_1_0, llm_meta, shapes_1_0)
    assert cfg_1_0["vision_config"]["has_temporal_patch"] is False
    assert cfg_1_0["vision_config"]["video_pool_factor"] == 1


def test_temporal_patch_vision_model_sums_slabs_for_image_and_splits_for_video():
    from gmlx.models.muse_glimmer.vlm_model import VisionConfig, VisionModel

    mx.random.seed(7)
    cfg = VisionConfig(
        num_hidden_layers=2, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_position_embeddings=16,
        has_temporal_patch=True, video_pool_factor=2)
    vm = VisionModel(cfg)
    mx.eval(vm.parameters())

    img0 = mx.random.normal((1, 56, 56, 3))
    img1 = mx.random.normal((1, 56, 56, 3))
    # Still image repeats the frame across both slabs, so calling with
    # frame1=None must equal calling with frame1=img0.
    still = vm(img0)
    same_pair = vm(img0, frame1=img0)
    diff_pair = vm(img0, frame1=img1)
    mx.eval(still, same_pair, diff_pair)
    assert float(mx.abs(still - same_pair).max().item()) == 0.0
    assert float(mx.abs(still - diff_pair).max().item()) > 1e-3

    # Folding patch_embed + patch_embed_1 into a 1.0 tower reproduces still.
    cfg_folded = VisionConfig(
        num_hidden_layers=2, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_position_embeddings=16,
        has_temporal_patch=False)
    folded = VisionModel(cfg_folded)
    weights = dict(vm.parameters())
    folded.update({
        k: v for k, v in weights.items() if k != "patch_embed_1"
    })
    folded.patch_embed.weight = (
        vm.patch_embed.weight + vm.patch_embed_1.weight)
    mx.eval(folded.parameters())
    got_folded = folded(img0)
    mx.eval(got_folded)
    assert float(mx.abs(still - got_folded).max().item()) < 1e-3


def test_video_pool_factor_average_pools_before_pixel_shuffle_and_scatters():
    from gmlx.models.muse_glimmer.vlm_model import (
        Model, ModelConfig, TextConfig, VisionConfig, _project_patches,
    )

    mx.random.seed(11)
    vc = VisionConfig(
        num_hidden_layers=2, hidden_size=16, intermediate_size=32,
        num_attention_heads=2, projection_dim=32, adapter_hidden_size=24,
        num_position_embeddings=16, has_temporal_patch=True,
        video_pool_factor=2)
    tc = TextConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        vocab_size=64, layer_types=["sliding_attention"])
    mc = ModelConfig(
        text_config=tc, vision_config=vc, image_token_id=60, video_token_id=61,
        vocab_size=64)
    model = Model(mc)
    mx.eval(model.parameters())

    # 4x8 patch grid -> pool 2x2 gives 2x4 -> pixel shuffle 2x2 gives 1x2 = 2 tokens.
    patches = mx.random.normal((32, 16))
    got = _project_patches(model, patches, 4, 8, pool_factor=2)
    pooled = patches.reshape(2, 2, 4, 2, 16).mean(axis=(1, 3)).reshape(8, 16)
    ref = _project_patches(model, pooled, 2, 4, pool_factor=1)
    mx.eval(got, ref)
    assert got.shape == (2, 32)
    assert float(mx.abs(got - ref).max().item()) < 1e-5

    # End-to-end get_input_embeddings with one image (28x28 -> 1 token) and
    # one 2-pair video (56x112 -> 4x8 patches -> 2 tokens/pair -> 4 tokens).
    pv_img = mx.random.normal((1, 3, 28, 28))
    pv_vid = mx.random.normal((2, 2, 3, 56, 112))
    input_ids = mx.array([[1, 60, 2, 61, 61, 61, 61, 3]], dtype=mx.int32)
    out = model.get_input_embeddings(
        input_ids=input_ids,
        pixel_values=pv_img,
        image_sizes=[(28, 28)],
        pixel_values_videos=pv_vid,
        video_grid_thw=mx.array([[2, 4, 8]], dtype=mx.int32),
    )
    base = model.language_model.model.embed_tokens(input_ids)
    mx.eval(out.inputs_embeds, base)
    assert out.inputs_embeds.shape == (1, 8, 32)
    assert float(mx.abs(out.inputs_embeds[0, 0] - base[0, 0]).max().item()) == 0.0
    assert float(mx.abs(out.inputs_embeds[0, 1] - base[0, 1]).max().item()) > 1e-3
    assert float(mx.abs(out.inputs_embeds[0, 3:7] - base[0, 3:7]).max().item()) > 1e-3
    assert float(mx.abs(out.inputs_embeds[0, 7] - base[0, 7]).max().item()) == 0.0


@pytest.mark.parametrize("n_frames,fps,expect_n,pos,expect_idx", [
    (1, 30.0, 1, 0, 0),
    (360, 60.0, 12, 2, 65),
    (456, 24.0, 38, 18, 221),
    (2000, 25.0, 160, 80, 1005),
    (706, 24.0, 58, 19, 234),
    (344, 30.0, 22, 15, 245),
    (25339, 30.0, 600, 396, 16750),
])
def test_video_frame_indices_match_torch_linspace_truncation(
    n_frames, fps, expect_n, pos, expect_idx
):
    from gmlx.load.vlm import muse_glimmer_video_frame_indices

    idx = muse_glimmer_video_frame_indices(n_frames, fps)
    assert len(idx) == expect_n
    assert int(idx[0]) == 0
    assert int(idx[-1]) == n_frames - 1
    assert int(idx[pos]) == expect_idx


def test_video_processor_and_prompt_expansion_for_glimmer_1_5():
    import numpy as np
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from gmlx._vendor.mlx_vlm.generate.video import processor_handles_video
    from gmlx._vendor.mlx_vlm.utils import VideoMetadata
    from gmlx.load.vlm import _synthesize_muse_glimmer_processor

    specials = [
        "<|patch|>", "<|image_start|>", "<|image_end|>",
        "<|video|>", "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>",
    ]
    vocab = {"[UNK]": 0, "Time:": 1, "0.0s": 2, "1.0s": 3, "hi": 4,
             **{t: 10 + i for i, t in enumerate(specials)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(specials)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]")

    mm = {
        "clip.vision.projector_type": "muse-glimmer-1.5",
        "clip.vision.patch_size": 14,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.image_mean": [0.5, 0.5, 0.5],
        "clip.vision.image_std": [0.5, 0.5, 0.5],
    }
    proc = _synthesize_muse_glimmer_processor(fast, mm)
    assert processor_handles_video(proc)
    vp = proc.video_processor
    assert vp.cell == 56 and vp.max_frames == 600 and vp.max_image_tokens == 256

    # Odd 3-frame clip (56x112) repeats its last frame -> 2 pairs of 2 tokens.
    clip = np.zeros((3, 3, 56, 112), dtype=np.uint8)
    clip[2] = 255
    meta = VideoMetadata(total_num_frames=30, fps=10.0, frames_indices=[0, 5, 10])
    out = proc(text=["<|video|> hi"], videos=[clip], video_metadata=[meta])
    pv = np.asarray(out["pixel_values_videos"])
    grid = np.asarray(out["video_grid_thw"])
    assert pv.shape == (2, 2, 3, 56, 112)
    assert grid.tolist() == [[2, 4, 8]]
    # Second pair repeats frame 2 so both temporal slots match.
    assert np.array_equal(pv[1, 0], pv[1, 1])

    expanded = proc._expand_video(
        ["<|video|> hi"], grid, video_metadata=[meta])
    assert expanded == [
        "<|vid_start|>Time: 0.0s<|video|><|video|>"
        "<|vid_frame_separator|>Time: 1.0s<|video|><|video|><|vid_end|> hi"
    ]
    ids = [int(t) for t in out["input_ids"][0].tolist()]
    assert ids.count(vocab["<|video|>"]) == 4
    assert vocab["<|vid_start|>"] in ids and vocab["<|vid_end|>"] in ids
    assert vocab["<|vid_frame_separator|>"] in ids


def test_muse_spark_vision_only_does_not_claim_native_video():
    """Vision-only Muse Spark shares the Muse Glimmer processor builder, but
    Muse Spark's Model.get_input_embeddings ignores pixel_values_videos; it
    must not attach a video_processor so videos take the frame fallback."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from gmlx._vendor.mlx_vlm.generate.video import processor_handles_video
    from gmlx.load.vlm import _synthesize_vlm_processor

    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "<|patch|>": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]")
    mm = {
        "clip.has_vision_encoder": True,
        "clip.has_audio_encoder": False,
        "clip.vision.projector_type": "muse-spark",
        "clip.vision.patch_size": 14,
        "clip.vision.spatial_merge_size": 2,
    }
    proc = _synthesize_vlm_processor("muse_spark", fast, mm)
    assert proc.video_processor is None
    assert not processor_handles_video(proc)


def test_video_helper_edge_cases():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from gmlx._vendor.mlx_vlm.utils import VideoMetadata
    from gmlx.load.vlm import (
        _synthesize_muse_glimmer_processor,
        muse_glimmer_video_frame_indices,
    )
    from gmlx.models.muse_glimmer.vlm_model import (
        Model,
        ModelConfig,
        TextConfig,
        VisionConfig,
    )

    assert muse_glimmer_video_frame_indices(10, 30.0, max_frames=1).tolist() == [0]
    assert muse_glimmer_video_frame_indices(10, 30.0, max_frames=0).tolist() == []

    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "<|video|>": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]")
    mm = {
        "clip.vision.projector_type": "muse-glimmer-1.5",
        "clip.vision.patch_size": 14,
        "clip.vision.spatial_merge_size": 2,
    }
    proc = _synthesize_muse_glimmer_processor(fast, mm)
    empty_meta = VideoMetadata(total_num_frames=10, fps=10.0, frames_indices=[])
    assert proc._video_timestamps(2, empty_meta, float("inf")) == [0.0, 1.0]

    vcfg = VisionConfig(
        num_hidden_layers=1, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_position_embeddings=16,
        projection_dim=48, has_temporal_patch=True, video_pool_factor=2)
    tcfg = TextConfig(
        hidden_size=48, num_hidden_layers=1, intermediate_size=64,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        vocab_size=32)
    vlm = Model(ModelConfig(text_config=tcfg, vision_config=vcfg))
    empty = vlm._video_features(
        mx.zeros((0, 2, 3, 56, 56), dtype=mx.float32),
        mx.zeros((0, 3), dtype=mx.int64),
    )
    assert empty.shape == (0, 48)
