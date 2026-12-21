# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""NemoChonk MTP speculative target hooks and native-head drafter.

NemoChonk GGUFs store the built-in MTP block at ``blk.{num_hidden_layers}``
(block 40 on Nano): four ``nextn.*`` projections and norms plus one Sparse MQA
and Shortcut Latent MoE decoder layer on a single-stream residual.

Reference runtime: llama.cpp ``src/models/nemochonk.cpp`` ``build_mtp``:

    e = rms_norm(tok_embd(tokens), enorm)
    h = rms_norm(h_trunk, hnorm)
    x = eh_proj(concat(e, h))
    res = x + sparse_mqa(attn_norm(x))
    routed = rms_norm(x, ffn_pre_exp_norm)
    shared = rms_norm(res, ffn_norm)
    cur = res + shortcut_moe(shared, routed)
    h_out = rms_norm(cur, shared_head_norm)
    logits = lm_head(h_out)

``h_trunk`` is the trunk output after stream collapse and ``output_norm``, so
the target hooks pass ``NemochonkModel``'s output directly to ``lm_head`` and
to the drafter without applying ``output_norm`` a second time. Multi-step
rollouts chain ``h_out`` (post-``shared_head_norm``) into the next draft step.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Any, List, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from gmlx.cache.attention import create_attention_mask
from gmlx.cache.kv_cache import ArraysCache
from gmlx.envflags import env_bool, env_int
from gmlx.spec.drafter_protocol import native_block_size
from gmlx.spec.mtp_drafter import QwenMTPDrafter

from . import model as nc
from .cache import NemochonkAttnCache

# Block total (draft tokens + 1 bonus token). Fixed fallback is 4 (3 drafts);
# with the confidence ladder on, block_size rises to 1 + max ladder drafts,
# capped at BLOCK_MAX (8) to stay inside the fused GDP and indexer paths.
BLOCK_DEFAULT = 4
BLOCK_MAX = 8
DRAFT_LADDER_DEFAULT = "0.9:4,0.5:2,0:1"


def _parse_ladder(spec: str) -> tuple:
    steps = []
    for part in spec.split(","):
        conf, drafts = part.split(":")
        steps.append((float(conf), max(1, min(BLOCK_MAX - 1, int(drafts)))))
    return tuple(sorted(steps, reverse=True))


def draft_ladder() -> tuple:
    """((conf, drafts), ...) highest conf first; () for a fixed block."""
    spec = os.environ.get("GMLX_NEMOCHONK_MTP_LADDER", DRAFT_LADDER_DEFAULT).strip()
    if not spec or spec == "0":
        return ()
    try:
        return _parse_ladder(spec)
    except ValueError:
        return _parse_ladder(DRAFT_LADDER_DEFAULT)


def default_block_size() -> int:
    raw = os.environ.get("GMLX_NEMOCHONK_MTP_BLOCK")
    if raw is not None and raw.strip():
        return max(2, min(BLOCK_MAX, env_int("GMLX_NEMOCHONK_MTP_BLOCK", BLOCK_DEFAULT)))
    ladder = draft_ladder()
    if not ladder:
        return BLOCK_DEFAULT
    return min(BLOCK_MAX, max(BLOCK_DEFAULT, 1 + max(d for _, d in ladder)))


@dataclass
class NemochonkMTPConfig:
    """Drafter configuration wrapping the target ``ModelArgs``."""

    text_config: nc.ModelArgs
    block_size: int = field(default_factory=default_block_size)
    native_block_size: int = BLOCK_MAX

    @property
    def model_type(self) -> str:
        return self.text_config.model_type


@dataclass
class _SpecOutput:
    """Return value expected by the owned MTP engine when ``return_hidden=True``."""

    logits: Optional[mx.array]
    hidden_states: List[mx.array]
    shared_kv_states: dict = field(default_factory=dict)
    gdn_states: Optional[list] = None


def _restore_adv(cache, pre_adv, delta: int) -> None:
    if pre_adv is None:
        return
    la, pa = pre_adv
    if getattr(cache, "_lengths", None) is not None:
        cache._lengths_advance = la + delta
    if getattr(cache, "_left_padding", None) is not None:
        cache._left_padding_advance = pa + delta


def rollback_verify_sink(sink: list, keep: int) -> None:
    """Rewind GDP ``ArraysCache`` entries after a verify pass to ``keep`` tokens."""
    for entry in sink:
        cache = entry["cache"]
        pre_adv = entry.get("pre_adv")
        fused = entry.get("fused")
        if fused is not None:
            conv_state, ssm_state, xq, xk, xv, conv_new, ssm_new, ssm_mid, t_len, ns = fused
            if keep <= 0:
                cache[0], cache[1] = conv_state, ssm_state
                _restore_adv(cache, pre_adv, 0)
                continue
            if keep >= t_len:
                cache[0], cache[1] = conv_new, ssm_new
                _restore_adv(cache, pre_adv, t_len)
                continue
            if keep >= ns:
                c_mid = mx.concatenate(
                    [xq[:, keep - ns : keep], xk[:, keep - ns : keep], xv[:, keep - ns : keep]],
                    axis=-1,
                )
            else:
                qkv_part = mx.concatenate(
                    [xq[:, :keep], xk[:, :keep], xv[:, :keep]], axis=-1
                )
                if conv_state is not None:
                    prev_tail = conv_state[:, keep:]
                    if prev_tail.dtype != xq.dtype:
                        prev_tail = prev_tail.astype(xq.dtype)
                else:
                    prev_tail = mx.zeros(
                        (xq.shape[0], ns - keep, qkv_part.shape[-1]),
                        dtype=xq.dtype,
                    )
                c_mid = mx.concatenate([prev_tail, qkv_part], axis=1)
            cache[0], cache[1] = c_mid, ssm_mid[keep - 1]
            _restore_adv(cache, pre_adv, keep)
            continue
        states = entry.get("states")
        if states is not None and 0 <= keep < len(states):
            cache[0], cache[1] = states[keep]
            _restore_adv(cache, pre_adv, keep)
            continue
        cache[0], cache[1] = entry["pre"]
        _restore_adv(cache, pre_adv, 0)
        if keep <= 0:
            continue
        mask = entry["mask"]
        if isinstance(mask, mx.array):
            mask = mask[:, :keep]
        entry["layer"](entry["inputs"][:, :keep], mask=mask, cache=cache)


def _attn_leaves(prompt_cache: List[Any], sink_ids: set[int]) -> List[Any]:
    leaves: List[Any] = []
    for entry in prompt_cache:
        if entry is None or id(entry) in sink_ids or isinstance(entry, ArraysCache):
            continue
        leaves.append(entry)
    return leaves


def build_tree_anc_mask(parents: List[int]) -> mx.array:
    """Boolean ancestor matrix ``[1, 1, T, T]`` where ``[i, j]`` is True iff
    ``j`` is an ancestor of ``i`` or ``j == i``."""
    n = len(parents)
    rows = []
    for i in range(n):
        row = [False] * n
        cur = i
        while cur >= 0:
            row[cur] = True
            cur = int(parents[cur])
        rows.append(row)
    return mx.array(rows, dtype=mx.bool_).reshape(1, 1, n, n)


def commit_tree_verify_sink(sink: list, accept_path: List[int]) -> None:
    """Commit the accepted path ``[0, n1, ..., n_{L-1}]`` into GDP and DSA caches."""
    if not accept_path:
        return
    last = int(accept_path[-1])
    path_idx = mx.array(accept_path, dtype=mx.int32)
    n_acc = len(accept_path)
    for entry in sink:
        kind = entry.get("kind")
        cache = entry["cache"]
        if kind == "gdp":
            cache[0] = entry["conv_tree"][:, last, :, :]
            cache[1] = entry["ssm_tree"][:, last, :, :, :]
            cache.advance(n_acc)
        elif kind == "dsa":
            k_acc = mx.take(entry["k"], path_idx, axis=2)
            v_acc = mx.take(entry["v"], path_idx, axis=2)
            ik_acc = mx.take(entry["ik"], path_idx, axis=1)
            cache.append(k_acc, v_acc, ik_acc)


class NemochonkSpecHooks:
    """Speculative target hooks shared by ``NemochonkSpecLM`` and ``vlm_model.LanguageModel``."""

    spec_rollback_width = 16
    speculative_rollback_repeatable = True
    supports_tree_verify = True
    supports_gpu_tree_verify = True
    _dflash_capture: Optional[tuple] = None
    _dflash_tap_mode: str = "block_readout"

    def set_dflash_capture(self, layer_ids, tap_mode: str = "block_readout") -> None:
        if tap_mode not in ("block_readout", "wide_residual_readout"):
            raise ValueError(
                f"nemochonk unsupported DFlash tap_mode {tap_mode!r}; "
                "expected 'block_readout' or 'wide_residual_readout'"
            )
        object.__setattr__(
            self, "_dflash_capture", tuple(int(i) for i in layer_ids) or None
        )
        object.__setattr__(self, "_dflash_tap_mode", str(tap_mode))

    def _dflash_pack(self, h: mx.array, captures) -> mx.array:
        return mx.concatenate([h, *captures], axis=-1)

    def _dflash_trunk(self, hidden: mx.array) -> mx.array:
        if self._dflash_capture is None:
            return hidden
        return mx.contiguous(hidden[..., : self.args.hidden_size])

    def _head(self, out: mx.array) -> mx.array:
        if getattr(self, "lm_head", None) is None or self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def chunked_prefill_policy(self, **kwargs) -> bool:
        return True

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        return self._head(self._dflash_trunk(hidden))

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        return mx.argmax(self._head(self._dflash_trunk(hidden)), axis=-1)

    def speculative_verify_hidden(self, verify_input: mx.array, prompt_cache):
        sink: list = []
        if self._dflash_capture is not None:
            hidden, caps = self.model(
                verify_input,
                cache=prompt_cache,
                ssm_verify_sink=sink,
                capture_layers=self._dflash_capture,
                capture_tap_mode=self._dflash_tap_mode,
            )
            return self._dflash_pack(hidden, caps), {}, sink
        hidden = self.model(
            verify_input, cache=prompt_cache, ssm_verify_sink=sink
        )
        return hidden, {}, sink

    def speculative_verify_tree(
        self,
        verify_input: mx.array,
        tree_parents: List[int] | mx.array,
        prompt_cache,
        tree_anc_mask: Optional[mx.array] = None,
    ):
        sink: list = []
        if isinstance(tree_parents, mx.array):
            if tree_anc_mask is None:
                raise ValueError(
                    "tree_anc_mask is required when tree_parents is an mx.array"
                )
            L = int(verify_input.shape[1])
            if (
                tree_parents.dtype != mx.int32
                or tree_parents.ndim != 1
                or int(tree_parents.shape[0]) != L
            ):
                raise ValueError(
                    f"nemochonk tree_parents array must be int32 ({L},); "
                    f"got {tree_parents.dtype} {tuple(tree_parents.shape)}"
                )
            if tuple(tree_anc_mask.shape) != (1, 1, L, L):
                raise ValueError(
                    f"nemochonk tree_anc_mask must have shape (1, 1, {L}, {L}); "
                    f"got {tuple(tree_anc_mask.shape)}"
                )
            par_arr = tree_parents
            anc = tree_anc_mask
        else:
            for idx, par in enumerate(tree_parents):
                if par < -1 or par >= idx:
                    raise ValueError(
                        f"nemochonk tree_parents[{idx}]={par} out of range [-1, {idx - 1}]"
                    )
            par_arr = mx.array(tree_parents, dtype=mx.int32)
            anc = (
                tree_anc_mask
                if tree_anc_mask is not None
                else build_tree_anc_mask(tree_parents)
            )
        if self._dflash_capture is not None:
            hidden, caps = self.model(
                verify_input,
                cache=prompt_cache,
                ssm_verify_sink=sink,
                capture_layers=self._dflash_capture,
                capture_tap_mode=self._dflash_tap_mode,
                tree_parents=par_arr,
                tree_anc_mask=anc,
            )
            return self._dflash_pack(hidden, caps), sink
        hidden = self.model(
            verify_input,
            cache=prompt_cache,
            ssm_verify_sink=sink,
            tree_parents=par_arr,
            tree_anc_mask=anc,
        )
        return hidden, sink

    def commit_tree_verify(self, sink: list, accept_path: List[int]) -> None:
        commit_tree_verify_sink(sink, accept_path)

    def rollback_speculative_cache(
        self, prompt_cache, gdn_states, accepted, block_size: int
    ) -> None:
        if isinstance(accepted, mx.array):
            accepted = int(accepted.reshape(-1)[0].item())
        accepted = int(accepted)
        rejected = int(block_size) - accepted - 1
        if rejected <= 0:
            return
        sink = gdn_states or []
        sink_ids = {id(e["cache"]) for e in sink}
        leaves = _attn_leaves(prompt_cache, sink_ids)
        refused = [
            type(leaf).__name__ for leaf in leaves if not leaf.is_trimmable()
        ]
        if refused:
            raise RuntimeError(
                f"nemochonk MTP rollback expected trimmable attention caches, "
                f"found {refused} (rejected={rejected}); pass --no-mtp if a "
                "non-trimmable cache wrapper is active"
            )
        for leaf in leaves:
            trimmed = leaf.trim(rejected)
            if trimmed != rejected:
                raise RuntimeError(
                    f"nemochonk MTP rollback expected {type(leaf).__name__}.trim"
                    f"({rejected}) to trim {rejected} rows, got {trimmed}; "
                    "cache offsets are out of sync"
                )
        if sink:
            rollback_verify_sink(sink, accepted + 1)


class NemochonkSpecLM(NemochonkSpecHooks, nc.Model):
    """Text-only NemoChonk ``Model`` with MTP speculative decoding hooks."""

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        inputs_embeds: Optional[mx.array] = None,
        n_to_process: Optional[int] = None,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
        **kwargs,
    ):
        skip_logits = kwargs.pop("skip_logits", False)
        del n_to_process, kwargs
        want_hidden = return_hidden or return_shared_kv
        if want_hidden and self._dflash_capture is not None:
            out, caps = self.model(
                inputs,
                cache=cache,
                input_embeddings=inputs_embeds,
                capture_layers=self._dflash_capture,
                capture_tap_mode=self._dflash_tap_mode,
            )
            logits = None if skip_logits else self._head(out)
            return _SpecOutput(
                logits=logits,
                hidden_states=[self._dflash_pack(out, caps)],
            )
        out = self.model(
            inputs, cache=cache, input_embeddings=inputs_embeds
        )
        logits = None if skip_logits else self._head(out)
        if not want_hidden:
            from gmlx._vendor.mlx_vlm.models.base import LanguageModelOutput

            return LanguageModelOutput(logits=logits)
        return _SpecOutput(logits=logits, hidden_states=[out])


def _mtp_layer_args(args: nc.ModelArgs) -> nc.ModelArgs:
    """Extend ``args`` by one Sparse MQA + Shortcut MoE slot for the MTP block."""
    n = int(args.num_hidden_layers)
    kv_list = [nc._at_layer(args.num_key_value_heads, i) for i in range(n)]
    ff_list = [nc._at_layer(args.intermediate_size, i) for i in range(n)]
    moe_list = [nc._at_layer(args.moe_intermediate_size, i) for i in range(n)]

    mtp_kv = int(args.mtp_num_key_value_heads or 1)
    mtp_ff = int(args.mtp_intermediate_size or 0)
    mtp_moe = int(args.mtp_moe_intermediate_size or 0)
    if mtp_moe <= 0 and mtp_ff <= 0:
        nonzero_moe = [v for v in moe_list if v > 0]
        mtp_moe = nonzero_moe[-1] if nonzero_moe else 4096

    return replace(
        args,
        num_hidden_layers=n + 1,
        num_key_value_heads=kv_list + [mtp_kv],
        intermediate_size=ff_list + [mtp_ff],
        moe_intermediate_size=moe_list + [mtp_moe],
    )


class NemochonkMTPLayer(nn.Module):
    """Single-stream Sparse MQA + Shortcut Latent MoE block for NemoChonk MTP."""

    def __init__(self, args: nc.ModelArgs):
        super().__init__()
        layer_args = _mtp_layer_args(args)
        mtp_idx = int(args.num_hidden_layers)
        dim = args.hidden_size
        eps = args.rms_norm_eps

        self.input_layernorm = nn.RMSNorm(dim, eps=eps)
        self.self_attn = nc.NemochonkSparseMQA(layer_args)
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=eps)

        self.has_moe = layer_args.moe_ffn_dim(mtp_idx) > 0
        self.has_pre_exp_norm = bool(args.mtp_has_pre_exp_norm) and self.has_moe
        if self.has_pre_exp_norm:
            self.pre_exp_norm = nn.RMSNorm(dim, eps=eps)
        if self.has_moe:
            self.mlp = nc.NemochonkMoE(layer_args, mtp_idx)
        else:
            self.mlp = nc.NemochonkDenseMLP(
                dim, layer_args.dense_ffn_dim(mtp_idx), args.relu_clamp
            )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        res = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        shared = self.post_attention_layernorm(res)
        if self.has_moe:
            routed = self.pre_exp_norm(x) if self.has_pre_exp_norm else shared
            return res + self.mlp(shared, routed)
        return res + self.mlp(shared)


class NemochonkMTPDrafter(QwenMTPDrafter):
    """Native-head MTP drafter using NemoChonk's Sparse MQA + Shortcut MoE head."""

    prefer_requested_block_size = False
    cap_at_configured_depth = True
    supports_kv_sidecar = False
    requires_owned_engine = True

    def __init__(self, config: NemochonkMTPConfig):
        nn.Module.__init__(self)
        if not 2 <= int(config.block_size) <= BLOCK_MAX:
            raise ValueError(
                f"NemochonkMTPDrafter expected block_size in [2, {BLOCK_MAX}], "
                f"found {config.block_size}; set GMLX_NEMOCHONK_MTP_BLOCK within range"
            )
        self.config = config
        self._native_block_size = (
            native_block_size(config) or int(config.block_size)
        )
        args = config.text_config
        dim = args.hidden_size
        eps = args.rms_norm_eps

        self.fc = nn.Linear(2 * dim, dim, bias=False)
        self.pre_fc_norm_embedding = nn.RMSNorm(dim, eps=eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(dim, eps=eps)
        self.layers = [NemochonkMTPLayer(args)]
        self.norm = nn.RMSNorm(dim, eps=eps)

        self._postnorm_feed = env_bool("GMLX_MTP_POSTNORM_FEED", True)

        self._input_embed = None
        self._input_embed_scale: float = 1.0
        self._lm_head_fn = None

        self._cache: List[Any] = []
        self._seed_token: Optional[mx.array] = None
        self._seed_hidden: Optional[mx.array] = None
        self._seed_conf: Optional[mx.array] = None
        self._seed_ready: bool = False
        self._ahead: Optional[tuple] = None
        self._ladder: tuple = draft_ladder()
        self._round_appended = 0

        self.accept_lens: List[float] = []
        self.draft_lens: List[int] = []

    def make_cache(self, left_padding: Optional[List[int]] = None) -> List[Any]:
        if left_padding is not None:
            raise NotImplementedError(
                "NemochonkMTPDrafter expected B=1 decoding, found batched "
                "left_padding; MoE targets cap speculative width at 1"
            )
        return [NemochonkAttnCache() for _ in self.layers]

    def inject_rows(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "NemochonkMTPDrafter supports B=1 speculative decoding only"
        )

    def reset(self, target_model, left_padding: Optional[List[int]] = None) -> List[Any]:
        self._seed_conf = None
        self._seed_ready = False
        self._ahead = None
        return super().reset(target_model, left_padding)

    def _one_row_caches(self) -> bool:
        return bool(self._cache) and all(
            isinstance(c, NemochonkAttnCache) for c in self._cache
        )

    @staticmethod
    def _conf(logits: mx.array) -> mx.array:
        f = logits.astype(mx.float32)
        return mx.exp(f.max(axis=-1) - mx.logsumexp(f, axis=-1)).reshape(-1)

    def _head_vocab_size(self) -> Optional[int]:
        head = self._lm_head_fn
        kq_head = getattr(head, "_kq_head", None)
        if kq_head is not None:
            wq = kq_head[0]
            if wq is not None and getattr(wq, "ndim", 0) == 2:
                return int(wq.shape[0])
        obj = getattr(head, "__self__", None)
        mod = (
            obj
            if (obj is not None and getattr(head, "__name__", "") == "as_linear")
            else head
        )
        w = getattr(mod, "weight", None)
        if w is not None and getattr(w, "ndim", 0) == 2:
            return int(w.shape[0])
        return None

    def _init_occ(self, cache_obj, tokens) -> None:
        if not env_bool("GMLX_NEMOCHONK_MTP_HEAD_SUBSET", True):
            return
        from gmlx.spec.dflash_drafter import _HEAD_BLOCK

        vocab = self._head_vocab_size()
        if not vocab or vocab < 2 * _HEAD_BLOCK:
            return
        occ = np.zeros((vocab + _HEAD_BLOCK - 1) // _HEAD_BLOCK, dtype=bool)
        cache_obj._mtp_occ = occ
        cache_obj._mtp_skip = None
        if tokens is not None:
            self._note_occ(cache_obj, tokens)

    @staticmethod
    def _note_occ(cache_obj, tokens) -> None:
        occ = getattr(cache_obj, "_mtp_occ", None)
        if occ is None or tokens is None:
            return
        from gmlx.spec.dflash_drafter import _HEAD_BLOCK

        if isinstance(tokens, mx.array):
            tokens = np.array(tokens)
        blk = np.asarray(tokens, dtype=np.int64).reshape(-1) // _HEAD_BLOCK
        blk = blk[(blk >= 0) & (blk < occ.shape[0])]
        if blk.size == 0:
            return
        skip = getattr(cache_obj, "_mtp_skip", None)
        if skip and bool(
            ((blk * _HEAD_BLOCK >= skip[0]) & (blk * _HEAD_BLOCK < skip[1])).any()
        ):
            cache_obj._mtp_skip = None
        occ[blk] = True

    def _head_skip(self) -> Optional[tuple]:
        if (
            not env_bool("GMLX_NEMOCHONK_MTP_HEAD_SUBSET", True)
            or not self._one_row_caches()
        ):
            return None
        c = self._cache[0]
        occ = getattr(c, "_mtp_occ", None)
        if occ is None:
            return None
        vocab = self._head_vocab_size()
        if not vocab:
            return None
        skip = getattr(c, "_mtp_skip", None)
        if skip is None:
            from gmlx.spec.dflash_drafter import _longest_free_run

            got = _longest_free_run(occ, vocab)
            skip = got if (got and got[1] - got[0] < vocab) else ()
            c._mtp_skip = skip
        return skip or None

    @staticmethod
    def _can_skip_head(sampler, greedy: bool) -> bool:
        return bool(
            greedy
            or sampler is None
            or getattr(sampler, "accepts_raw_logits", False)
        )

    @staticmethod
    def _head_rows_fast(
        head, x: mx.array, lo: int, hi: int
    ) -> Optional[mx.array]:
        kq_head = getattr(head, "_kq_head", None)
        if kq_head is not None:
            wq, sc, codec = kq_head
            n = int(wq.shape[0])
            if not 0 <= lo < hi <= n or hi - lo >= n:
                return None
            qmm = nc._kq_op("quantized_matmul")
            if qmm is None:
                return None
            parts = [
                qmm(x, wq[a:b], sc, codec)
                for a, b in ((0, lo), (hi, n))
                if b > a
            ]
            return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)
        obj = getattr(head, "__self__", None)
        mod = (
            obj
            if (obj is not None and getattr(head, "__name__", "") == "as_linear")
            else head
        )
        if (
            isinstance(mod, nn.Linear)
            and type(mod) in (nn.Linear, nc._SkinnyRowLinear)
            and not mod.training
            and "bias" not in mod
            and mod.weight.ndim == 2
            and mod.weight.dtype in (mx.bfloat16, mx.float16)
        ):
            w = mod.weight
            n = int(w.shape[0])
            if not 0 <= lo < hi <= n or hi - lo >= n:
                return None
            slices = [w[a:b] for a, b in ((0, lo), (hi, n)) if b > a]
            k_dim = x.shape[-1]
            fn = (
                nc._kq_op("skinny_matmul")
                if (
                    k_dim > 0
                    and x.size == k_dim
                    and x.ndim >= 2
                    and k_dim % 4 == 0
                    and x.dtype == w.dtype
                    and mx.default_device() == mx.gpu
                    and nc._flag_on("GMLX_KQ_SKINNY", True)
                )
                else None
            )
            if fn is not None:
                x1 = x.reshape(1, k_dim)
                parts = [
                    fn(x1, sw).reshape(*x.shape[:-1], sw.shape[0])
                    for sw in slices
                ]
            else:
                parts = [x @ sw.T for sw in slices]
            return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)
        from gmlx.spec.dflash_drafter import head_rows

        return head_rows(head, x, lo, hi)

    def _logits_with_skip(self, h_prenorm: mx.array, skip: Optional[tuple]):
        if skip is not None:
            lg = self._head_rows_fast(self._lm_head_fn, self.norm(h_prenorm), *skip)
            if lg is not None:
                return lg, skip
        return self._logits(h_prenorm), None

    @staticmethod
    def _remap_skip(tok: mx.array, skip: Optional[tuple]) -> mx.array:
        if skip is None:
            return tok
        lo, hi = skip
        return tok + (tok >= lo).astype(tok.dtype) * (hi - lo)

    def _set_seed(self, h_prenorm: mx.array, sampler, greedy: bool) -> None:
        skip = self._head_skip() if self._can_skip_head(sampler, greedy) else None
        logits, skip = self._logits_with_skip(h_prenorm, skip)
        self._seed_token = self._remap_skip(
            self._pick(logits, sampler, greedy), skip
        )
        self._seed_hidden = self._next_hidden(h_prenorm)
        self._seed_conf = self._conf(logits) if self._ladder else None
        self._seed_ready = False

    def draft_eval_state(self) -> List[Any]:
        """Return live lazy arrays without triggering ``cache.state`` tail folds."""
        if self._seed_ready:
            return []
        if not self._one_row_caches():
            state = super().draft_eval_state()
        else:
            state = [self._seed_token, self._seed_hidden]
            for c in self._cache:
                state.extend(c.lazy_arrays())
        if self._seed_conf is not None:
            state.append(self._seed_conf)
        return state

    def prefill_from_target_hidden(
        self,
        input_ids: mx.array,
        hidden: mx.array,
        bonus_token,
        sampler,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> None:
        if self._one_row_caches():
            self._init_occ(self._cache[0], input_ids)
            if isinstance(bonus_token, (int, np.integer)):
                self._note_occ(self._cache[0], int(bonus_token))
        super().prefill_from_target_hidden(
            input_ids,
            hidden,
            bonus_token,
            sampler,
            token_dtype=token_dtype,
            greedy=greedy,
        )

    def accept_ahead(
        self,
        emit: mx.array,
        verify_hidden: mx.array,
        draft_tokens: mx.array,
        sampler,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> None:
        """Submit the causal accept forward behind verify before host sync."""
        if self._ahead is not None:
            return
        rows = int(draft_tokens.shape[1]) + 1
        if (
            verify_hidden.ndim != 3
            or verify_hidden.shape[0] != 1
            or verify_hidden.shape[1] != rows
            or emit.size != rows
            or not self._one_row_caches()
        ):
            return
        if self._round_appended > 0:
            for cache in self._cache:
                cache.trim(self._round_appended)
            self._round_appended = 0
        h = self._forward(
            emit.reshape(1, rows).astype(token_dtype), verify_hidden
        )
        skip = self._head_skip() if self._can_skip_head(sampler, greedy) else None
        logits, skip = self._logits_with_skip(h, skip)
        tok = conf = None
        if greedy:
            tok = self._remap_skip(mx.argmax(logits, axis=-1), skip)
            conf = self._conf(logits) if self._ladder else None
            out = [h, tok] + ([] if conf is None else [conf])
            logits = None
        else:
            out = [h, logits]
        for cache in self._cache:
            out.extend(cache.lazy_arrays())
        self._ahead = (
            verify_hidden,
            draft_tokens,
            emit,
            rows,
            h,
            logits,
            tok,
            conf,
            skip,
        )
        mx.async_eval(*out)

    def accept_ahead_drop(self) -> None:
        """Rewind an accept-ahead pass that no accept consumed."""
        ahead, self._ahead = self._ahead, None
        if ahead is not None:
            for cache in self._cache:
                cache.trim(ahead[3])

    def _accept_from_ahead(
        self,
        ahead: tuple,
        verify_hidden: mx.array,
        accepted: int,
        new_tokens: list[int],
        sampler,
        token_dtype: mx.Dtype,
        greedy: bool,
    ) -> bool:
        key, drafts, emit, rows, h, logits, tok, conf, skip = ahead
        k = int(accepted)
        hit = (
            key is verify_hidden
            and bool(new_tokens)
            and 0 <= k < rows
            and (tok is not None) == bool(greedy)
        )
        if hit:
            sent = emit.reshape(-1).tolist()
            drf = drafts.reshape(-1).tolist()
            hit = drf[:k] == sent[:k] and int(new_tokens[-1]) == sent[k]
        for cache in self._cache:
            cache.trim(rows - k - 1 if hit else rows)
        if not hit:
            return False
        self._seed_hidden = self._next_hidden(h[:, k : k + 1])
        if tok is not None:
            self._seed_token = mx.array(
                [[tok.tolist()[0][k]]], dtype=tok.dtype
            )
            self._seed_conf = (
                None
                if conf is None
                else mx.array([conf.tolist()[k]], dtype=conf.dtype)
            )
            self._seed_ready = True
        else:
            row = logits[:, k : k + 1]
            self._seed_token = self._remap_skip(
                self._pick(row, sampler, greedy), skip
            )
            self._seed_conf = self._conf(row) if self._ladder else None
            self._seed_ready = False
        return True

    def accept_verified_tokens(
        self,
        verify_hidden: mx.array,
        draft_tokens: mx.array,
        accepted: int,
        new_tokens: list[int],
        sampler,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> None:
        if self._one_row_caches() and new_tokens:
            self._note_occ(self._cache[0], new_tokens)
        ahead, self._ahead = self._ahead, None
        if ahead is not None and self._accept_from_ahead(
            ahead, verify_hidden, accepted, new_tokens, sampler, token_dtype, greedy
        ):
            return None
        return super().accept_verified_tokens(
            verify_hidden,
            draft_tokens,
            accepted,
            new_tokens,
            sampler,
            token_dtype=token_dtype,
            greedy=greedy,
        )

    def _draft_count(self, conf: Optional[mx.array], block_size: int) -> int:
        n = block_size - 1
        if self._ladder and conf is not None:
            c = float((conf if conf.size == 1 else conf.mean()).item())
            for step_conf, drafts in self._ladder:
                if c >= step_conf:
                    n = min(n, drafts)
                    break
        return max(1, n)

    def row_context_ingest(
        self,
        ctx: dict,
        verify_hidden: mx.array,
        new_tokens: list[int],
        accepted: int,
    ) -> None:
        if ctx.get("kv") and isinstance(ctx["kv"][0], NemochonkAttnCache):
            toks = [int(t) for t in new_tokens[: int(accepted) + 1]]
            if toks:
                self._note_occ(ctx["kv"][0], toks)
        super().row_context_ingest(ctx, verify_hidden, new_tokens, accepted)

    def row_context_adopt(
        self,
        ctx: dict,
        sampler,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> None:
        self.accept_ahead_drop()
        self._seed_conf = None
        self._seed_ready = False
        super().row_context_adopt(
            ctx, sampler, token_dtype=token_dtype, greedy=greedy
        )

    def row_context_open(
        self,
        input_ids: mx.array,
        hidden: mx.array,
        bonus_token,
        kv: Optional[List[Any]] = None,
        token_dtype: mx.Dtype = mx.int32,
    ) -> dict:
        ctx = super().row_context_open(
            input_ids, hidden, bonus_token, kv=kv, token_dtype=token_dtype
        )
        if ctx.get("kv") and isinstance(ctx["kv"][0], NemochonkAttnCache):
            self._init_occ(ctx["kv"][0], input_ids)
            if isinstance(bonus_token, (int, np.integer)):
                self._note_occ(ctx["kv"][0], int(bonus_token))
        return ctx

    def row_context_state(self, ctx: dict) -> List[Any]:
        state: List[Any] = []
        for c in ctx["kv"]:
            if isinstance(c, NemochonkAttnCache):
                state.extend(c.lazy_arrays())
            else:
                state.append(c.state)
        if ctx.get("h") is not None:
            state.append(ctx["h"])
        return state

    def draft_block(
        self,
        last_bonus,
        hidden: mx.array,
        cache,
        block_size: int,
        sampler,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> mx.array:
        self.accept_ahead_drop()
        ready, self._seed_ready = self._seed_ready, False
        if self._seed_token is None or self._seed_hidden is None:
            return super().draft_block(
                last_bonus,
                hidden,
                cache,
                block_size,
                sampler,
                token_dtype=token_dtype,
                greedy=greedy,
            )
        del cache
        tok = self._seed_token.astype(token_dtype)
        h_prev = self._seed_hidden
        conf = self._seed_conf
        self._seed_token = None
        self._seed_hidden = None
        self._seed_conf = None
        self._round_appended = 0
        if not ready and block_size > 2:
            mx.eval(tok, h_prev)
        n = 1 if block_size <= 2 else self._draft_count(conf, block_size)
        tokens = [tok]
        if n > 1:
            skip = self._head_skip() if self._can_skip_head(sampler, greedy) else None
            while len(tokens) < n:
                h = self._forward(tok, h_prev)
                self._round_appended += 1
                lg, skip = self._logits_with_skip(h, skip)
                tok = self._remap_skip(self._pick(lg, sampler, greedy), skip)
                h_prev = self._next_hidden(h)
                tokens.append(tok)
        return tok if len(tokens) == 1 else mx.concatenate(tokens, axis=1)

    def _forward(
        self,
        tokens: mx.array,
        hidden: mx.array,
        cache: Optional[List[Any]] = None,
    ) -> mx.array:
        embed = self._input_embed(tokens.astype(mx.int32))
        if self._input_embed_scale != 1.0:
            embed = embed * self._input_embed_scale
        h = mx.concatenate(
            [self.pre_fc_norm_embedding(embed), self.pre_fc_norm_hidden(hidden)],
            axis=-1,
        )
        h = self.fc(h)
        caches = self._cache if cache is None else cache
        c = caches[0] if caches else None
        mask = create_attention_mask(h, c)
        return self.layers[0](h, mask=mask, cache=c)


_NEMOCHONK_MTP_MAP = {
    "nextn.eh_proj": "fc.weight",
    "nextn.enorm": "pre_fc_norm_embedding.weight",
    "nextn.hnorm": "pre_fc_norm_hidden.weight",
    "nextn.shared_head_norm": "norm.weight",
    "attn_norm": "layers.0.input_layernorm.weight",
    "attn_q": "layers.0.self_attn.q_proj.weight",
    "attn_k": "layers.0.self_attn.k_proj.weight",
    "attn_v": "layers.0.self_attn.v_proj.weight",
    "attn_output": "layers.0.self_attn.o_proj.weight",
    "indexer.q_norm": "layers.0.self_attn.indexer.q_norm.weight",
    "indexer.k_norm": "layers.0.self_attn.indexer.k_norm.weight",
    "indexer.attn_q_b": "layers.0.self_attn.indexer.wq_b.weight",
    "indexer.attn_k": "layers.0.self_attn.indexer.wk.weight",
    "indexer.wq_b": "layers.0.self_attn.indexer.wq_b.weight",
    "indexer.wk": "layers.0.self_attn.indexer.wk.weight",
    "indexer.proj": "layers.0.self_attn.indexer.weights_proj.weight",
    "ffn_norm": "layers.0.post_attention_layernorm.weight",
    "ffn_pre_exp_norm": "layers.0.pre_exp_norm.weight",
    "ffn_gate_inp": "layers.0.mlp.gate.weight",
    "ffn_latent_down": "layers.0.mlp.latent_down.weight",
    "ffn_latent_up": "layers.0.mlp.latent_up.weight",
    "ffn_routed_norm": "layers.0.mlp.routed_norm.weight",
    "ffn_up_exps": "layers.0.mlp.switch_mlp.fc1.weight",
    "ffn_down_exps": "layers.0.mlp.switch_mlp.fc2.weight",
    "ffn_up_shexp": "layers.0.mlp.shared_experts.up_proj.weight",
    "ffn_down_shexp": "layers.0.mlp.shared_experts.down_proj.weight",
    "ffn_up": "layers.0.mlp.up_proj.weight",
    "ffn_down": "layers.0.mlp.down_proj.weight",
}

_NEMOCHONK_MTP_RAW = {
    "indexer.q_norm.bias": "layers.0.self_attn.indexer.q_norm.bias",
    "indexer.k_norm.bias": "layers.0.self_attn.indexer.k_norm.bias",
    "exp_probs_b.bias": "layers.0.mlp.gate.e_score_correction_bias",
}

_NEMOCHONK_MTP_SHARED = (
    "token_embd.weight",
    "output.weight",
    "output_norm.weight",
    "hc_head_read.weight",
)


def remap_nemochonk_mtp_arrays(
    arrays: dict,
    kquant_meta: dict,
    *,
    first_mtp_block: int,
):
    """Remap ``blk.{first_mtp_block}.*`` tensors onto ``NemochonkMTPDrafter``.

    NemoChonk converts Q and K directly from Mistral format without Llama RoPE
    permutation, so all weights pass through unchanged. Unknown tensors in the
    MTP block raise a ``RuntimeError`` so converter changes fail loud at load.
    """
    from gmlx.load.planar_int8 import PLANAR_INT8_CODEC
    from gmlx.load.remap import is_weight_scale

    def _strip_weight(name: str) -> str:
        return name[: -len(".weight")] if name.endswith(".weight") else name

    hf_weights: dict[str, mx.array] = {}
    hf_kquant_meta: dict[str, str] = {}
    stats = {"mapped": 0, "skipped": 0}
    prefix = f"blk.{int(first_mtp_block)}."

    for name, arr in arrays.items():
        if name.endswith((".scales", ".biases", ".qscale")):
            continue
        if not name.startswith(prefix):
            if name in _NEMOCHONK_MTP_SHARED:
                stats["skipped"] += 1
            continue
        rest = name[len(prefix) :]
        if rest.endswith(".input_scale"):
            stats["skipped"] += 1
            continue
        if rest.endswith(".scale"):
            if not is_weight_scale(name):
                stats["skipped"] += 1
                continue
            target = _NEMOCHONK_MTP_MAP.get(rest[: -len(".scale")])
            if target is None:
                raise RuntimeError(
                    f"nemochonk MTP remap found unknown scale tensor {name!r} "
                    f"in block {first_mtp_block}; update _NEMOCHONK_MTP_MAP"
                )
            hf_weights[_strip_weight(target) + ".out_scale"] = arr.reshape(-1)
            stats["mapped"] += 1
            continue
        raw_target = _NEMOCHONK_MTP_RAW.get(rest)
        if raw_target is not None:
            hf_weights[raw_target] = arr
            stats["mapped"] += 1
            continue
        base = _strip_weight(rest)
        target = _NEMOCHONK_MTP_MAP.get(base)
        if target is None:
            raise RuntimeError(
                f"nemochonk MTP remap found unknown tensor {name!r} in block "
                f"{first_mtp_block}; update _NEMOCHONK_MTP_MAP"
            )
        hf_weights[target] = arr
        codec = kquant_meta.get(name)
        if codec is not None:
            if codec == PLANAR_INT8_CODEC:
                qscale_key = _strip_weight(name) + ".qscale"
                if qscale_key not in arrays:
                    raise RuntimeError(
                        f"nemochonk MTP remap expected {qscale_key!r} alongside "
                        f"planar int8 tensor {name!r}, found missing qscale entry"
                    )
                hf_weights[_strip_weight(target) + ".qscale"] = arrays[qscale_key]
            else:
                scales_key = _strip_weight(name) + ".scales"
                if scales_key not in arrays:
                    raise RuntimeError(
                        f"nemochonk MTP remap expected {scales_key!r} alongside "
                        f"quantized tensor {name!r}, found missing scales entry"
                    )
                hf_weights[_strip_weight(target) + ".scales"] = arrays[scales_key]
            hf_kquant_meta[target] = codec
        stats["mapped"] += 1

    return hf_weights, hf_kquant_meta, stats
