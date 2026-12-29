"""Substitution-normalized drift alarms for the owned mirror forwards.

The verbatim in-tree copies have plain source-equality tests in their
own modules. Mirrors differ from upstream by a fixed substitution
table (renamed call indirections, an owned memo, a hoisted import);
each test asserts exact equality after applying its table to the
ast-normalized upstream source, so an upstream edit outside the table
fails and forces a re-mirror review.

``Qwen3_5Model.__call__`` is deliberately absent: ``_owned_model_call``
diverges structurally (B=1 shortcut removed, padded prefill hoisted,
S=0 guard added), so no substitution table fits it.

The MoE alias premise the owned constructors rely on is asserted at the
bottom: the MoE module re-exports the dense layer classes, so building
the dense owned classes in the MoE tree is a pure-alias substitution.
"""

import ast
import inspect
import textwrap

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm.models.qwen3_5_moe.language")

from gmlx.models.qwen35 import language as _L
from gmlx.models.qwen35 import moe_language as _ML
from gmlx._vendor.mlx_vlm.models import rope_utils as _RU

import gmlx.models.qwen35.attn as qwen35_attn
import gmlx.models.qwen35.gdn as qwen35_gdn
import gmlx.models.qwen35.layers as qwen35_layers
import gmlx.models.qwen35.rope as qwen35_rope


def _norm(fn) -> str:
    """ast-normalized source with the docstring dropped: whitespace and
    comment noise gone, so the substitution tables stay small."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    f = tree.body[0]
    if (
        f.body
        and isinstance(f.body[0], ast.Expr)
        and isinstance(f.body[0].value, ast.Constant)
        and isinstance(f.body[0].value.value, str)
    ):
        f.body = f.body[1:]
    return ast.unparse(tree)


def _apply(text: str, table) -> str:
    """Apply ordered (old, new, count) replacements; each old substring
    must occur exactly count times, so a table entry can never silently
    stop matching."""
    for old, new, count in table:
        found = text.count(old)
        assert found == count, (
            f"substitution {old!r} matched {found} times, expected {count} "
            f"- upstream drifted or the table is stale"
        )
        text = text.replace(old, new)
    return text


def _assert_mirror(owned_fn, upstream_fn, table, name):
    expected = _apply(_norm(upstream_fn), table)
    assert _norm(owned_fn) == expected, (
        f"owned mirror of {name} drifted from upstream beyond its "
        f"substitution table - re-mirror and update the table"
    )


def test_attention_call_mirror():
    _assert_mirror(
        qwen35_attn.OwnedQwen3_5Attention.__call__,
        _L.Qwen3_5Attention.__call__,
        [
            ("_target_verify_linears(", "verify_linears(", 1),
            (
                "self.rotary_emb.apply_rotary(queries, keys, ",
                "rope_apply_rotary(self.rotary_emb, queries, keys, ",
                1,
            ),
            (
                "_target_verify_left_padded_attention(",
                "_verify_attention(",
                1,
            ),
            (
                # the kvarn claim inserted ahead of the paged and row ends branches
                "if _paged_mod is not None and isinstance(keys, getattr(_paged_mod, 'PagedKVView', ())):",
                "if isinstance(keys, KVarNView):\n"
                "        output = _kvarn_attention(queries, cache=cache, "
                "scale=self.scale, mask=mask)\n"
                "    elif _paged_mod is not None and isinstance(keys, getattr(_paged_mod, 'PagedKVView', ())):",
                1,
            ),
            ("scaled_dot_product_attention(", "_sdpa(", 2),
            (
                # the training routes inserted ahead of the plain dispatch
                "    elif output is None:\n"
                "        output = _sdpa(queries, keys, values, cache=cache, "
                "scale=self.scale, mask=mask)",
                "    elif output is None and cache is None and self.training "
                "and env_bool('GMLX_TRAIN_BLOCKED_ATTN', True):\n"
                "        output = blocked_attention(queries, keys, values, "
                "scale=self.scale, mask=mask)\n"
                "    elif output is None and cache is None and self.training "
                "and vector_queries(queries):\n"
                "        output = unfused_attention(queries, keys, values, "
                "scale=self.scale, mask=mask)\n"
                "    elif output is None:\n"
                "        output = _sdpa(queries, keys, values, cache=cache, "
                "scale=self.scale, mask=mask)",
                1,
            ),
            ("_target_verify_linear(", "verify_linear(", 1),
            (
                "output * mx.sigmoid(gate)",
                "glu_rotate(output, gate, fold_of(self.o_proj), "
                "activation='sigmoid', kernel=not self.training)",
                1,
            ),
        ],
        "Qwen3_5Attention.__call__",
    )


def test_mlp_call_mirror():
    _assert_mirror(
        qwen35_layers.OwnedQwen3_5MLP.__call__,
        _L.Qwen3_5MLP.__call__,
        [
            ("_target_verify_linears(", "verify_linears(", 1),
            ("_target_verify_linear(", "verify_linear(", 1),
            (
                "swiglu(gate, up)",
                "glu_rotate(up, gate, fold_of(self.down_proj), "
                "kernel=not self.training)",
                1,
            ),
        ],
        "Qwen3_5MLP.__call__",
    )


def test_moe_sparse_block_call_mirror():
    block_cls, _ = qwen35_layers.moe_layer_classes()
    _assert_mirror(
        block_cls.__call__,
        _ML.Qwen3_5MoeSparseMoeBlock.__call__,
        [
            ("_target_verify_linear(", "verify_linear(", 2),
            (
                # the expert ids carry no gradient, so a training step has a backward
                "inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]",
                "inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])",
                1,
            ),
        ],
        "Qwen3_5MoeSparseMoeBlock.__call__",
    )


def test_gdn_unfused_chain_mirror():
    """The owned unfused chain mirrors the stock GDN forward body: the
    projection indirections go through the owned verify-linear family,
    the scan routes to mlx-lm's scan in the layer's head order (the
    production numerics; the tv-or-sink hoist lives in the owned dispatch
    __call__), and the verify-decode branch uses the with-states ops."""
    _assert_mirror(
        qwen35_gdn._owned_gdn_unfused,
        _L.Qwen3_5GatedDeltaNet.__call__,
        [
            (
                "def __call__(self, inputs: mx.array, "
                "mask: Optional[mx.array]=None, cache: Optional[Any]=None, "
                "gdn_sink: Optional[list]=None, target_verify: bool=False) "
                "-> mx.array:\n"
                "    B, S, _ = inputs.shape\n"
                "    target_verify = target_verify or gdn_sink is not None\n",
                "def _owned_gdn_unfused(self, inputs, mask, cache, "
                "gdn_sink, target_verify):\n"
                "    from gmlx._vendor.mlx_lm.models import gated_delta as _gd\n"
                "    B, S, _ = inputs.shape\n",
                1,
            ),
            ("_target_verify_linears(", "verify_linears(", 1),
            (
                "_gated_delta_update_verify_decode(q, k, v, a, b, "
                "self.A_log, self.dt_bias, state, mask, "
                "use_kernel=not self.training, tiled=self.gdn_kv_tiled)",
                "_gdn_update_with_states(q, k, v, a, b, "
                "self.A_log, self.dt_bias, state, mask, self.gdn_kv_tiled)",
                1,
            ),
            (
                # the training route inserted ahead of the plain dispatch
                "    else:\n"
                "        out, state = gated_delta_update(",
                "    elif self.training and cache is None:\n"
                "        out, state = training_gated_delta_update(q, k, v, "
                "a, b, self.A_log, self.dt_bias, state, mask, "
                "tiled=self.gdn_kv_tiled)\n"
                "        intermediate_states = None\n"
                "    else:\n"
                "        out, state = _gd.gated_delta_update(",
                1,
            ),
            ("_target_verify_linear(", "verify_linear(", 1),
        ],
        "Qwen3_5GatedDeltaNet.__call__ (unfused chain)",
    )


def test_rope_cos_sin_mirror():
    _assert_mirror(
        qwen35_rope.rope_cos_sin,
        _RU.MRoPERotaryEmbedding.__call__,
        [
            (
                "def __call__(self, x, position_ids):",
                "def rope_cos_sin(rotary_emb, x, position_ids):",
                1,
            ),
            ("self.", "rotary_emb.", 7),
        ],
        "MRoPERotaryEmbedding.__call__",
    )


def test_rope_apply_rotary_mirror():
    _assert_mirror(
        qwen35_rope.rope_apply_rotary,
        _RU.MRoPERotaryEmbedding.apply_rotary,
        [
            (
                "def apply_rotary(self, q, k, position_ids, *, "
                "unsqueeze_dim: int=1, cast_output: bool=True):",
                "def rope_apply_rotary(rotary_emb, q, k, position_ids, *, "
                "unsqueeze_dim: int=1, cast_output: bool=True):",
                1,
            ),
            # Bare self(...) recursion first: it carries no "self." for
            # the attribute rename below to catch.
            (
                "cos, sin = self(k, position_ids)",
                "cos, sin = rope_cos_sin(rotary_emb, k, position_ids)",
                1,
            ),
            ("self.", "rotary_emb.", 14),
            # The fused kernel is Metal-only; the owned mirror also
            # checks the active device.
            ("rotary_emb.fused_apply", "fused_rope_active(rotary_emb)", 1),
            # Owned per-ndim memo replaces the instance dict so a
            # stock-compiled entry can never masquerade as owned.
            (
                "compiled_apply = rotary_emb._compiled_apply.get(position_ids.ndim)",
                "memo = getattr(rotary_emb, '_gmlx_compiled_apply', None)\n"
                "        if memo is None:\n"
                "            memo = {}\n"
                "            rotary_emb._gmlx_compiled_apply = memo\n"
                "        compiled_apply = memo.get(position_ids.ndim)",
                1,
            ),
            (
                "rotary_emb._compiled_apply[position_ids.ndim] = compiled_apply",
                "memo[position_ids.ndim] = compiled_apply",
                1,
            ),
        ],
        "MRoPERotaryEmbedding.apply_rotary",
    )


def test_moe_alias_premise():
    """The owned MoE constructors build the DENSE owned classes where
    upstream names the Moe variants. Sound only while upstream keeps the
    Moe names as pure import aliases of the dense classes; if they ever
    become real subclasses, the owned tree would silently keep the dense
    behavior."""
    assert _ML.Qwen3_5MoeAttention is _L.Qwen3_5Attention
    assert _ML.Qwen3_5MoeGatedDeltaNet is _L.Qwen3_5GatedDeltaNet
    assert _ML.Qwen3_5MoeMLP is _L.Qwen3_5MLP
