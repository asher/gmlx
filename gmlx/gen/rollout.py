"""In-process RL rollouts over vendored ``BatchGenerator``.

Uses ``gmlx.models.vlm_text_only`` and ``gmlx.gen.sampling.PositionedSampler``
so rollouts never import FastAPI, ``gmlx.serve.patches``,
``gmlx.serve.bridge_vlm``, or ``gmlx._vendor.mlx_vlm.server``.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mlx.core as mx

from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator
from gmlx.gen.generation import encode_prompt
from gmlx.gen.sampling import PositionedSampler, RecordingPositionedSampler
from gmlx.models.vlm_text_only import (
    Model as TextOnlyModel,
    _as_dict,
    _AttrDict,
    _ensure_inner_config,
    _ensure_text_embedding_probe,
    make_text_processor,
)
from gmlx.serve.decode_batch import decode_batch
from gmlx.serve.row_sampling import GREEDY_KEY, RowSettings

if TYPE_CHECKING:
    from gmlx.tune.rl_env import EnvStepInput, EnvStepOutput

RL_SAMPLER_KEY = ("rl_t1",)

_MT_USER0_SENTINEL = "GMLX_MT_USER0_5B1D"
_MT_ASST_SENTINEL = "GMLX_MT_ASST_SENTINEL_7F3A"
_MT_OBS_SENTINEL = "GMLX_MT_OBS_SENTINEL_9C4E"
_MT_PROBE_OBS = ("", " ok", "\nok")


@dataclass
class RolloutTrajectory:
    prompt_idx: int
    sample_idx: int
    prompt_ids: list[int]
    completion_ids: list[int]
    loss_mask: list[int]
    rollout_logprobs: list[float]
    finish_reason: str
    text: str
    thinking_text: str
    answer_text: str
    prompt_text: str
    meta: dict[str, Any]
    prompt_id: str | None = None
    num_turns: int = 1
    max_turn_completion_tokens: int | None = None
    turns: list[dict[str, Any]] | None = None


@dataclass
class RolloutStats:
    prefill_s: float = 0.0
    decode_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def row_seed(run_seed: int, step: int, prompt_idx: int, sample_idx: int) -> int:
    """Deterministic per-row seed derived from run seed, step, prompt, and sample."""
    payload = f"{run_seed}:{step}:{prompt_idx}:{sample_idx}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def turn_row_seed(
    run_seed: int, step: int, prompt_idx: int, sample_idx: int, turn: int
) -> int:
    """Deterministic per-row seed for multi-turn episodes.

    Turn 0 matches :func:`row_seed` exactly so single-turn runs stay
    bit-for-bit reproducible.
    """
    if turn == 0:
        return row_seed(run_seed, step, prompt_idx, sample_idx)
    payload = f"{run_seed}:{step}:{prompt_idx}:{sample_idx}:t{turn}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def validate_rollout_sampling(
    *,
    greedy: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    top_n_sigma: float | None = None,
    p_less: bool = False,
    typical_p: float = 1.0,
    logits_processors: Sequence[Any] | None = None,
    thinking_budget: int | None = None,
    allow_eval_sampling: bool = False,
) -> None:
    """Refuse every biased or unsupported sampler knob on rollouts.

    Training rollouts (``allow_eval_sampling=False``) require ``top_p == 1.0``
    and ``temperature > 0`` (unless ``greedy=True``) so exact TIS logprobs
    hold. Eval-only rollouts (``allow_eval_sampling=True``) additionally allow
    ``temperature == 0.0`` (greedy) and nucleus ``top_p`` in ``(0, 1]``.
    """
    if allow_eval_sampling:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise ValueError(
                f"eval rollouts require finite top_p in (0, 1], got {top_p!r}"
            )
        top_p_f = float(top_p)
        if not (math.isfinite(top_p_f) and 0.0 < top_p_f <= 1.0):
            raise ValueError(
                f"eval rollouts require finite top_p in (0, 1], got {top_p}"
            )
        if not greedy:
            if isinstance(temperature, bool) or not isinstance(
                temperature, (int, float)
            ):
                raise ValueError(
                    f"eval rollouts require finite temperature >= 0, got {temperature!r}"
                )
            temp_f = float(temperature)
            if not (math.isfinite(temp_f) and temp_f >= 0.0):
                raise ValueError(
                    f"eval rollouts require finite temperature >= 0, got {temperature}"
                )
            if temp_f > 0.0 and not math.isfinite(1.0 / temp_f):
                raise ValueError(
                    "eval rollouts require finite 1/temperature when temperature > 0, "
                    f"got {temperature}"
                )
    else:
        if greedy:
            return
        temp_f = float(temperature)
        if not (
            math.isfinite(temp_f) and temp_f > 0.0 and math.isfinite(1.0 / temp_f)
        ):
            raise ValueError(
                "training rollouts require finite temperature > 0 with finite "
                f"1/temperature, got {temperature}"
            )
        if float(top_p) != 1.0:
            raise ValueError(
                f"training rollouts disallow top_p truncation (expected 1.0, got {top_p})"
            )
    if int(top_k) != 0:
        raise ValueError(
            f"training rollouts disallow top_k truncation (expected 0, got {top_k})"
        )
    if float(min_p) != 0.0:
        raise ValueError(
            f"training rollouts disallow min_p truncation (expected 0.0, got {min_p})"
        )
    if top_n_sigma is not None and float(top_n_sigma) != 0.0:
        raise ValueError(
            f"training rollouts disallow top_n_sigma (got {top_n_sigma})"
        )
    if bool(p_less):
        raise ValueError("training rollouts disallow p_less")
    if float(typical_p) != 1.0:
        raise ValueError(
            f"training rollouts disallow typical_p truncation "
            f"(expected 1.0, got {typical_p})"
        )
    if logits_processors:
        raise ValueError("training rollouts disallow logits_processors")
    if thinking_budget is not None:
        raise ValueError(
            f"training rollouts disallow thinking_budget (got {thinking_budget})"
        )


def render_prompt(
    item: dict[str, Any],
    tokenizer: Any,
    *,
    system_prompt: str | None = None,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    apply_chat_template: bool = True,
) -> tuple[str, list[int]]:
    """Render one prompt item and tokenize with single-BOS ``encode_prompt``."""
    if not apply_chat_template:
        if "messages" in item:
            raise ValueError(
                "apply_chat_template=False (--no-chat-template) refuses "
                "'messages' rows; provide 'prompt' text instead"
            )
        if "prompt" not in item:
            raise ValueError(
                "apply_chat_template=False (--no-chat-template) requires a "
                "'prompt' field on each row"
            )
        if system_prompt is not None:
            raise ValueError(
                "apply_chat_template=False (--no-chat-template) cannot be "
                "combined with system_prompt"
            )
        if thinking is not None:
            raise ValueError(
                "apply_chat_template=False (--no-chat-template) cannot be "
                "combined with thinking"
            )
        if reasoning_effort is not None:
            raise ValueError(
                "apply_chat_template=False (--no-chat-template) cannot be "
                "combined with reasoning_effort"
            )
        rendered = str(item["prompt"])
    else:
        if "messages" in item:
            messages = [dict(m) for m in item["messages"]]
        elif "prompt" in item:
            messages = [{"role": "user", "content": str(item["prompt"])}]
        else:
            raise ValueError("prompt row must contain 'messages' or 'prompt'")
        if system_prompt is not None:
            if messages and messages[0].get("role") == "system":
                raise ValueError(
                    "cannot combine system_prompt (--system-prompt) with a row "
                    "that already starts with a 'system' message"
                )
            messages = [{"role": "system", "content": system_prompt}, *messages]
        from gmlx.tui.reasoning import map_thinking_controls

        template = getattr(tokenizer, "chat_template", None) or ""
        extra = (
            map_thinking_controls({}, thinking, reasoning_effort, template)
            if thinking is not None or reasoning_effort is not None
            else {}
        )
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **extra
        )
    ids = [int(t) for t in encode_prompt(tokenizer, rendered)]
    if not ids:
        raise ValueError("rendered prompt tokenized to zero tokens")
    return rendered, ids


def _parse_reasoning(
    rendered_prompt: str, text: str, tokenizer: Any
) -> tuple[str, str]:
    from gmlx.gen.thinking_budget import prompt_open_think_tag
    from gmlx.tui.reasoning import ReasoningFilter, prompt_opens_header

    start_thinking = (
        prompt_open_think_tag(rendered_prompt, tokenizer=tokenizer) is not None
    )
    start_header = prompt_opens_header(rendered_prompt)
    rf = ReasoningFilter(
        start_in_thinking=start_thinking, start_in_header=start_header
    )
    thinking_parts: list[str] = []
    answer_parts: list[str] = []
    for chunk, mode in [*rf.feed(text), *rf.flush()]:
        if mode == "reason":
            thinking_parts.append(chunk)
        else:
            answer_parts.append(chunk)
    return "".join(thinking_parts), "".join(answer_parts)


def rollout_batch(
    model: Any,
    tokenizer: Any,
    config: Any,
    prompt_items: Sequence[dict[str, Any]],
    *,
    group_size: int = 1,
    max_completion_tokens: int = 256,
    rollout_batch_size: int | None = None,
    kv_bits: int | None = None,
    seed: int = 0,
    step: int = 0,
    greedy: bool = False,
    system_prompt: str | None = None,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    apply_chat_template: bool = True,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    top_n_sigma: float | None = None,
    p_less: bool = False,
    typical_p: float = 1.0,
    logits_processors: Sequence[Any] | None = None,
    thinking_budget: int | None = None,
    allow_eval_sampling: bool = False,
) -> tuple[list[RolloutTrajectory], RolloutStats]:
    """Generate ``group_size`` completions per prompt using ``BatchGenerator``
    with explicit ``prefill_batch_size=1`` and ``apc_manager=None``."""
    validate_rollout_sampling(
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        top_n_sigma=top_n_sigma,
        p_less=p_less,
        typical_p=typical_p,
        logits_processors=logits_processors,
        thinking_budget=thinking_budget,
        allow_eval_sampling=allow_eval_sampling,
    )
    stats = RolloutStats()
    if not prompt_items or group_size <= 0:
        return [], stats

    batch_size = decode_batch() if rollout_batch_size is None else int(rollout_batch_size)
    if batch_size < 1:
        raise ValueError(f"rollout_batch_size must be >= 1, got {batch_size}")

    if not hasattr(model, "get_input_embeddings"):
        cfg_dict = _as_dict(config)
        wrapped = TextOnlyModel(model, config=cfg_dict)
        _ensure_text_embedding_probe(wrapped, model)
        _ensure_inner_config(wrapped, _AttrDict(cfg_dict))
    else:
        wrapped = model

    processor = make_text_processor(tokenizer)
    temp_f = float(temperature)
    top_p_f = float(top_p)
    eff_greedy = bool(greedy) or (bool(allow_eval_sampling) and temp_f == 0.0)
    want_logprobs = (not eff_greedy) and (not allow_eval_sampling)
    use_recorder = want_logprobs and temp_f != 1.0
    sampler: PositionedSampler | None
    if eff_greedy:
        sampler = None
        sampler_key: tuple[Any, ...] = GREEDY_KEY
    elif allow_eval_sampling:
        sampler = PositionedSampler(
            temperature=temp_f, top_p=top_p_f, top_k=0, min_p=0.0, seed=seed
        )
        sampler_key = ("eval_tp", temp_f, top_p_f)
    elif use_recorder:
        sampler = RecordingPositionedSampler(
            temperature=temp_f, top_p=1.0, top_k=0, min_p=0.0, seed=seed
        )
        sampler_key = ("rl_t", temp_f)
    else:
        sampler = PositionedSampler(
            temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, seed=seed
        )
        sampler_key = RL_SAMPLER_KEY
    lm = wrapped.language_model
    gen: BatchGenerator | None = BatchGenerator(
        lm,
        processor,
        max_tokens=int(max_completion_tokens),
        sampler=sampler,
        completion_batch_size=batch_size,
        prefill_batch_size=1,
        kv_bits=kv_bits,
        compute_logprobs=want_logprobs and (not use_recorder),
        top_logprobs_k=0,
        apc_manager=None,
        greedy_sampling=eff_greedy,
    )

    try:
        rendered_prompts: list[tuple[str, list[int], dict[str, Any], str | None]] = []
        for item in prompt_items:
            prompt_text, prompt_ids = render_prompt(
                item,
                tokenizer,
                system_prompt=system_prompt,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                apply_chat_template=apply_chat_template,
            )
            meta = dict(item.get("meta") or {})
            raw_id = item.get("id")
            prompt_id = None if raw_id is None else str(raw_id)
            rendered_prompts.append((prompt_text, prompt_ids, meta, prompt_id))

        row_specs: list[tuple[int, int]] = []
        prompt_id_lists: list[list[int]] = []
        prompt_kwargs: list[dict[str, Any]] = []
        row_settings: list[RowSettings] = []
        for p_idx, (_ptext, pids, _meta, _pid) in enumerate(rendered_prompts):
            ids_arr = mx.array(pids, dtype=mx.int32)[None]
            embeds = lm.input_embeds(ids_arr)
            for s_idx in range(group_size):
                row_specs.append((p_idx, s_idx))
                prompt_id_lists.append(list(pids))
                prompt_kwargs.append({"inputs_embeds": embeds})
                if eff_greedy:
                    row_settings.append(
                        RowSettings(sampler=None, key=GREEDY_KEY, logprobs=False)
                    )
                else:
                    row_settings.append(
                        RowSettings(
                            sampler=sampler,
                            key=sampler_key,
                            seed=row_seed(seed, step, p_idx, s_idx),
                            logprobs=want_logprobs and (not use_recorder),
                        )
                    )

        uids = gen.insert(
            prompt_id_lists,
            max_tokens=int(max_completion_tokens),
            prompt_kwargs=prompt_kwargs,
            row_settings=row_settings,
        )
        uid_to_spec = {uid: spec for uid, spec in zip(uids, row_specs)}
        comp_ids: dict[int, list[int]] = {uid: [] for uid in uids}
        loss_masks: dict[int, list[int]] = {uid: [] for uid in uids}
        logprobs: dict[int, list[float]] = {uid: [] for uid in uids}
        reasons: dict[int, str] = {}
        detoks: dict[int, Any] = {}
        for uid in uids:
            d = copy.copy(processor.detokenizer)
            d.reset()
            detoks[uid] = d

        while True:
            t0 = time.perf_counter()
            prompt_resps, gen_resps = gen.next()
            step_s = time.perf_counter() - t0
            if (
                not prompt_resps
                and not gen_resps
                and len(gen._generation_batch) == 0
                and gen._prompt_batch is None
                and not gen._unprocessed_sequences
            ):
                break
            step_prefill_s = 0.0
            for pr in prompt_resps:
                pt = float(getattr(pr, "prompt_time", 0.0) or 0.0)
                step_prefill_s += pt
                stats.prompt_tokens += int(getattr(pr, "prompt_tokens", 0) or 0)
            stats.prefill_s += step_prefill_s
            if gen_resps:
                stats.decode_s += max(0.0, step_s - step_prefill_s)
                stats.completion_tokens += len(gen_resps)
            for r in gen_resps:
                uid = int(r.uid)
                tok = int(r.token)
                tok_idx = len(comp_ids[uid])
                if use_recorder:
                    assert isinstance(sampler, RecordingPositionedSampler)
                    lp_arr = sampler.recorded_logprobs.pop((uid, tok_idx), None)
                    if lp_arr is None:
                        raise RuntimeError(
                            f"missing recorded logprob for uid={uid}, pos={tok_idx}"
                        )
                    tok_lp = float(lp_arr.item())
                elif want_logprobs:
                    if r.token_logprob is None:
                        raise RuntimeError(
                            f"missing token_logprob for uid={uid} during training rollout"
                        )
                    tok_lp = float(r.token_logprob)
                else:
                    tok_lp = 0.0
                comp_ids[uid].append(tok)
                loss_masks[uid].append(1)
                logprobs[uid].append(tok_lp)
                if r.finish_reason != "stop":
                    detoks[uid].add_token(tok)
                if r.finish_reason is not None:
                    detoks[uid].finalize()
                    reasons[uid] = str(r.finish_reason)

        results: list[RolloutTrajectory] = []
        spec_to_uid = {spec: uid for uid, spec in uid_to_spec.items()}
        for p_idx, (prompt_text, prompt_ids, meta, prompt_id) in enumerate(
            rendered_prompts
        ):
            for s_idx in range(group_size):
                uid = spec_to_uid[(p_idx, s_idx)]
                text = detoks[uid].text
                thinking_text, answer_text = _parse_reasoning(
                    prompt_text, text, tokenizer
                )
                results.append(
                    RolloutTrajectory(
                        prompt_idx=p_idx,
                        sample_idx=s_idx,
                        prompt_ids=list(prompt_ids),
                        completion_ids=comp_ids[uid],
                        loss_mask=loss_masks[uid],
                        rollout_logprobs=logprobs[uid],
                        finish_reason=reasons.get(uid, "length"),
                        text=text,
                        thinking_text=thinking_text,
                        answer_text=answer_text,
                        prompt_text=prompt_text,
                        meta=dict(meta),
                        prompt_id=prompt_id,
                    )
                )
        return results, stats
    finally:
        if isinstance(sampler, RecordingPositionedSampler):
            sampler.recorded_logprobs.clear()
        if gen is not None:
            gen.close()
        gen = None
        prompt_kwargs = []
        detoks = {}
        lm = None
        wrapped = None
        processor = None
        mx.clear_cache()


@dataclass(frozen=True)
class MultiTurnTurnTemplate:
    """Probed append-only turn wrapper for one observation role."""

    role: str
    wrapper_prefix: str
    wrapper_suffix: str
    strip_observations: bool
    empty_wrapper_tokens: int
    wrapper_prefix_ids: tuple[int, ...] = ()


class MultiTurnFormatter:
    """Strictly append-only observation formatter verified against the chat template."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
        apply_chat_template: bool = True,
        max_obs_tokens: int = 512,
        default_role: str = "user",
    ):
        if int(max_obs_tokens) < 1:
            raise ValueError(f"max_obs_tokens must be >= 1, got {max_obs_tokens}")
        self.tokenizer = tokenizer
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self.apply_chat_template = bool(apply_chat_template)
        self.max_obs_tokens = int(max_obs_tokens)
        self._templates: dict[str, MultiTurnTurnTemplate] = {}
        self.default_role = default_role
        self._templates[default_role] = self._probe_role(default_role)

    @property
    def default_template(self) -> MultiTurnTurnTemplate:
        return self._templates[self.default_role]

    def _template_extra(self) -> dict[str, Any]:
        if self.thinking is None and self.reasoning_effort is None:
            return {}
        from gmlx.tui.reasoning import map_thinking_controls

        template = getattr(self.tokenizer, "chat_template", None) or ""
        return map_thinking_controls({}, self.thinking, self.reasoning_effort, template)

    def _encode_no_special(self, text: str) -> list[int]:
        if not text:
            return []
        return [int(t) for t in self.tokenizer.encode(text, add_special_tokens=False)]

    def _probe_role(self, role: str) -> MultiTurnTurnTemplate:
        if not self.apply_chat_template:
            return MultiTurnTurnTemplate(
                role=role,
                wrapper_prefix="",
                wrapper_suffix="",
                strip_observations=False,
                empty_wrapper_tokens=0,
            )

        extra = self._template_extra()
        role_hint = (
            f"Return role={self.default_role!r} for this model."
            if role != self.default_role
            else "Pass --no-chat-template to format turns manually."
        )
        base_msgs = [
            {"role": "user", "content": _MT_USER0_SENTINEL},
            {"role": "assistant", "content": _MT_ASST_SENTINEL},
            {"role": role, "content": _MT_OBS_SENTINEL},
        ]
        try:
            rendered = self.tokenizer.apply_chat_template(
                base_msgs, tokenize=False, add_generation_prompt=True, **extra
            )
        except Exception as exc:
            raise ValueError(
                f"multi-turn chat template probe failed for role {role!r}: {exc}. "
                f"{role_hint}"
            ) from exc

        if (
            rendered.count(_MT_ASST_SENTINEL) != 1
            or rendered.count(_MT_OBS_SENTINEL) != 1
        ):
            raise ValueError(
                f"multi-turn chat template for role {role!r} did not preserve "
                f"assistant and observation sentinels cleanly. {role_hint}"
            )
        asst_pos = rendered.index(_MT_ASST_SENTINEL)
        obs_pos = rendered.index(_MT_OBS_SENTINEL)
        if obs_pos < asst_pos:
            raise ValueError(
                f"multi-turn chat template for role {role!r} reordered turns. "
                f"{role_hint}"
            )
        after_asst = rendered[asst_pos + len(_MT_ASST_SENTINEL) :]
        wrapper_prefix, wrapper_suffix = after_asst.split(_MT_OBS_SENTINEL, 1)

        # Verify empty, leading-space, and leading-newline observations against
        # only the suffix after the assistant reply sentinel.
        raw_ok = True
        stripped_ok = True
        for probe_obs in _MT_PROBE_OBS:
            probe_msgs = [
                {"role": "user", "content": _MT_USER0_SENTINEL},
                {"role": "assistant", "content": _MT_ASST_SENTINEL},
                {"role": role, "content": probe_obs},
            ]
            try:
                probe_rendered = self.tokenizer.apply_chat_template(
                    probe_msgs, tokenize=False, add_generation_prompt=True, **extra
                )
            except Exception as exc:
                raise ValueError(
                    f"multi-turn chat template probe failed for role {role!r} "
                    f"on observation {probe_obs!r}: {exc}. {role_hint}"
                ) from exc
            if probe_rendered.count(_MT_ASST_SENTINEL) != 1:
                raw_ok = False
                stripped_ok = False
                break
            p_pos = probe_rendered.index(_MT_ASST_SENTINEL)
            prefix_text = probe_rendered[: p_pos + len(_MT_ASST_SENTINEL)]
            actual_suffix = probe_rendered[p_pos + len(_MT_ASST_SENTINEL) :]
            full_ids = encode_prompt(self.tokenizer, probe_rendered)
            prefix_ids = encode_prompt(self.tokenizer, prefix_text)

            raw_cand = wrapper_prefix + probe_obs + wrapper_suffix
            if (
                actual_suffix != raw_cand
                or full_ids != prefix_ids + self._encode_no_special(raw_cand)
            ):
                raw_ok = False

            strip_cand = wrapper_prefix + probe_obs.strip() + wrapper_suffix
            if (
                actual_suffix != strip_cand
                or full_ids != prefix_ids + self._encode_no_special(strip_cand)
            ):
                stripped_ok = False

        if raw_ok:
            strip_obs = False
        elif stripped_ok:
            strip_obs = True
        else:
            raise ValueError(
                f"chat template for role {role!r} cannot be represented as an "
                "append-only multi-turn wrapper (failed probe on empty, "
                f"leading-space, and leading-newline observations). {role_hint}"
            )

        empty_ids = self._encode_no_special(wrapper_prefix + wrapper_suffix)
        if len(empty_ids) > self.max_obs_tokens:
            raise ValueError(
                f"--max-obs-tokens ({self.max_obs_tokens}) is smaller than this "
                f"model's chat-template turn wrapper for role {role!r} "
                f"({len(empty_ids)} tokens); raise --max-obs-tokens to at least "
                f"{len(empty_ids)}"
            )
        return MultiTurnTurnTemplate(
            role=role,
            wrapper_prefix=wrapper_prefix,
            wrapper_suffix=wrapper_suffix,
            strip_observations=strip_obs,
            empty_wrapper_tokens=len(empty_ids),
            wrapper_prefix_ids=tuple(self._encode_no_special(wrapper_prefix)),
        )

    def template_for_role(self, role: str) -> MultiTurnTurnTemplate:
        tmpl = self._templates.get(role)
        if tmpl is None:
            tmpl = self._probe_role(role)
            self._templates[role] = tmpl
        return tmpl

    def _encode_wrapped(
        self,
        tmpl: MultiTurnTurnTemplate,
        obs_text: str,
        *,
        asst_ids: Sequence[int],
        stop_token_ids: frozenset[int],
    ) -> list[int]:
        body = obs_text.strip() if tmpl.strip_observations else obs_text
        combined = tmpl.wrapper_prefix + body + tmpl.wrapper_suffix
        ids = self._encode_no_special(combined)
        if (
            self.apply_chat_template
            and asst_ids
            and ids
            and asst_ids[-1] in stop_token_ids
        ):
            # Drop the longest suffix-prefix overlap between the assistant's
            # emitted stop sequence and wrapper_prefix (covers both 1-token
            # EOS like <|im_end|> and multi-token endings like Inkling 2).
            max_k = min(len(asst_ids), len(tmpl.wrapper_prefix_ids), len(ids))
            for k in range(max_k, 0, -1):
                if list(asst_ids[-k:]) == ids[:k]:
                    return ids[k:]
        return ids

    def format_observation(
        self,
        obs_text: str,
        *,
        role: str = "user",
        last_asst_token: int | None = None,
        asst_ids: Sequence[int] | None = None,
        stop_token_ids: frozenset[int] = frozenset(),
    ) -> tuple[list[int], str]:
        """Encode ``obs_text`` with its turn wrapper, truncating text before
        encoding if needed so the combined block fits ``max_obs_tokens``."""
        tmpl = self.template_for_role(role)
        text = obs_text.strip() if tmpl.strip_observations else obs_text
        tail_ids: Sequence[int] = (
            asst_ids
            if asst_ids is not None
            else ([last_asst_token] if last_asst_token is not None else ())
        )
        # Bound prefix length exponentially before binary search so large
        # observations never encode megabytes repeatedly.
        bound = min(len(text), max(self.max_obs_tokens * 8, 64))
        ids = self._encode_wrapped(
            tmpl,
            text[:bound],
            asst_ids=tail_ids,
            stop_token_ids=stop_token_ids,
        )
        if bound == len(text) and len(ids) <= self.max_obs_tokens:
            next_tail = tmpl.wrapper_suffix if self.apply_chat_template else text
            return ids, next_tail

        if len(ids) <= self.max_obs_tokens:
            lo = bound
            best_ids = ids
            hi = len(text)
            while bound < len(text):
                bound = min(len(text), bound * 2)
                cand_ids = self._encode_wrapped(
                    tmpl,
                    text[:bound],
                    asst_ids=tail_ids,
                    stop_token_ids=stop_token_ids,
                )
                if len(cand_ids) <= self.max_obs_tokens:
                    lo = bound
                    best_ids = cand_ids
                else:
                    hi = bound - 1
                    break
            else:
                next_tail = (
                    tmpl.wrapper_suffix if self.apply_chat_template else text
                )
                return best_ids, next_tail
        else:
            lo = 0
            hi = bound - 1
            best_ids = self._encode_wrapped(
                tmpl,
                "",
                asst_ids=tail_ids,
                stop_token_ids=stop_token_ids,
            )

        while lo < hi:
            mid = (lo + hi + 1) // 2
            cand_ids = self._encode_wrapped(
                tmpl,
                text[:mid],
                asst_ids=tail_ids,
                stop_token_ids=stop_token_ids,
            )
            if len(cand_ids) <= self.max_obs_tokens:
                best_ids = cand_ids
                lo = mid
            else:
                hi = mid - 1
        next_tail = (
            tmpl.wrapper_suffix if self.apply_chat_template else text[:lo]
        )
        return best_ids, next_tail


def build_multiturn_formatter(
    tokenizer: Any,
    *,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    apply_chat_template: bool = True,
    max_obs_tokens: int = 512,
    default_role: str = "user",
) -> MultiTurnFormatter:
    """Probe and build an append-only :class:`MultiTurnFormatter`."""
    return MultiTurnFormatter(
        tokenizer,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        apply_chat_template=apply_chat_template,
        max_obs_tokens=max_obs_tokens,
        default_role=default_role,
    )


def _stop_token_ids(tokenizer: Any, processor: Any) -> frozenset[int]:
    ids: set[int] = set()

    def _add_ids(val: Any) -> None:
        if isinstance(val, int) and not isinstance(val, bool):
            ids.add(val)
        elif isinstance(val, (list, tuple, set, frozenset)):
            for x in val:
                if isinstance(x, int) and not isinstance(x, bool):
                    ids.add(x)

    for obj in (tokenizer, getattr(processor, "tokenizer", None)):
        if obj is None:
            continue
        _add_ids(getattr(obj, "eos_token_id", None))
        _add_ids(getattr(obj, "eos_token_ids", None))
        stopping = getattr(obj, "stopping_criteria", None)
        if stopping is not None:
            _add_ids(getattr(stopping, "eos_token_ids", None))
    return frozenset(ids)


def rollout_multiturn_batch(
    model: Any,
    tokenizer: Any,
    config: Any,
    prompt_items: Sequence[dict[str, Any]],
    env_step_batch: Callable[
        [int, int, Sequence[EnvStepInput]],
        tuple[list[EnvStepOutput], list[bool], int],
    ],
    formatter: MultiTurnFormatter,
    *,
    group_size: int = 1,
    max_turns: int = 4,
    max_completion_tokens: int = 256,
    max_episode_tokens: int | None = None,
    rollout_batch_size: int | None = None,
    kv_bits: int | None = None,
    seed: int = 0,
    step: int = 0,
    greedy: bool = False,
    system_prompt: str | None = None,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    apply_chat_template: bool = True,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    top_n_sigma: float | None = None,
    p_less: bool = False,
    typical_p: float = 1.0,
    logits_processors: Sequence[Any] | None = None,
    thinking_budget: int | None = None,
    on_env_error: str = "abort",
    episode_id_prefix: str = "",
    log_fn: Callable[[str], None] | None = None,
    allow_eval_sampling: bool = False,
) -> tuple[list[RolloutTrajectory], list[float], list[bool], int, RolloutStats, float]:
    """Run batched multi-turn episodes against ``env_step_batch``.

    Returns ``(trajs, rewards, valid, n_env_errors, stats, verify_s)``.
    Assistant tokens receive ``loss_mask = 1`` (including turn stop tokens) and
    appended environment observation tokens receive ``loss_mask = 0``.
    """
    from gmlx.tune.rl_env import EnvItemError, EnvStepInput

    validate_rollout_sampling(
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        top_n_sigma=top_n_sigma,
        p_less=p_less,
        typical_p=typical_p,
        logits_processors=logits_processors,
        thinking_budget=thinking_budget,
        allow_eval_sampling=allow_eval_sampling,
    )
    if int(max_turns) < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns}")
    stats = RolloutStats()
    if not prompt_items or group_size <= 0:
        return [], [], [], 0, stats, 0.0

    batch_size = (
        decode_batch() if rollout_batch_size is None else int(rollout_batch_size)
    )
    if batch_size < 1:
        raise ValueError(f"rollout_batch_size must be >= 1, got {batch_size}")

    if not hasattr(model, "get_input_embeddings"):
        cfg_dict = _as_dict(config)
        wrapped = TextOnlyModel(model, config=cfg_dict)
        _ensure_text_embedding_probe(wrapped, model)
        _ensure_inner_config(wrapped, _AttrDict(cfg_dict))
    else:
        wrapped = model

    processor = make_text_processor(tokenizer)
    stop_ids = _stop_token_ids(tokenizer, processor)
    temp_f = float(temperature)
    top_p_f = float(top_p)
    eff_greedy = bool(greedy) or (bool(allow_eval_sampling) and temp_f == 0.0)
    want_logprobs = (not eff_greedy) and (not allow_eval_sampling)
    use_recorder = want_logprobs and temp_f != 1.0
    sampler: PositionedSampler | None
    if eff_greedy:
        sampler = None
        sampler_key: tuple[Any, ...] = GREEDY_KEY
    elif allow_eval_sampling:
        sampler = PositionedSampler(
            temperature=temp_f, top_p=top_p_f, top_k=0, min_p=0.0, seed=seed
        )
        sampler_key = ("eval_tp", temp_f, top_p_f)
    elif use_recorder:
        sampler = RecordingPositionedSampler(
            temperature=temp_f, top_p=1.0, top_k=0, min_p=0.0, seed=seed
        )
        sampler_key = ("rl_t", temp_f)
    else:
        sampler = PositionedSampler(
            temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, seed=seed
        )
        sampler_key = RL_SAMPLER_KEY
    lm = wrapped.language_model

    rendered_prompts: list[tuple[str, list[int], dict[str, Any], str | None]] = []
    max_prompt_len = 0
    for item in prompt_items:
        prompt_text, prompt_ids = render_prompt(
            item,
            tokenizer,
            system_prompt=system_prompt,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            apply_chat_template=apply_chat_template,
        )
        if len(prompt_ids) > max_prompt_len:
            max_prompt_len = len(prompt_ids)
        meta = dict(item.get("meta") or {})
        raw_id = item.get("id")
        prompt_id = None if raw_id is None else str(raw_id)
        rendered_prompts.append((prompt_text, prompt_ids, meta, prompt_id))

    eff_episode_budget = (
        int(max_episode_tokens)
        if max_episode_tokens is not None
        else max_prompt_len
        + int(max_turns) * int(max_completion_tokens)
        + max(0, int(max_turns) - 1) * int(formatter.max_obs_tokens)
    )

    n_episodes = len(rendered_prompts) * int(group_size)
    ep_specs: list[tuple[int, int]] = []
    ep_ids: list[str] = []
    ep_prompt_ids: list[list[int]] = []
    ep_full_ids: list[list[int]] = []
    ep_comp_ids: list[list[int]] = []
    ep_loss_masks: list[list[int]] = []
    ep_logprobs: list[list[float]] = []
    ep_turn_lens: list[list[int]] = []
    ep_turns: list[list[dict[str, Any]]] = []
    ep_turn_prompts: list[str] = []
    ep_last_text: list[str] = [""] * n_episodes
    ep_last_thinking: list[str] = [""] * n_episodes
    ep_last_answer: list[str] = [""] * n_episodes
    ep_finish: list[str] = ["max_turns"] * n_episodes
    ep_rewards: list[float] = [0.0] * n_episodes
    ep_valid: list[bool] = [True] * n_episodes
    ep_active: list[bool] = [True] * n_episodes

    for p_idx, (prompt_text, prompt_ids, _meta, _pid) in enumerate(rendered_prompts):
        for s_idx in range(int(group_size)):
            ep_specs.append((p_idx, s_idx))
            ep_ids.append(f"{episode_id_prefix}{step}:{p_idx}:{s_idx}")
            ep_prompt_ids.append(list(prompt_ids))
            ep_full_ids.append(list(prompt_ids))
            ep_comp_ids.append([])
            ep_loss_masks.append([])
            ep_logprobs.append([])
            ep_turn_lens.append([])
            ep_turns.append([])
            ep_turn_prompts.append(prompt_text)

    n_env_errors = 0
    verify_s = 0.0
    logged_role_err = False
    gen: BatchGenerator | None = None

    try:
        for turn in range(int(max_turns)):
            active_eps: list[int] = []
            turn_budgets: list[int] = []
            for e_idx in range(n_episodes):
                if not ep_active[e_idx]:
                    continue
                rem = eff_episode_budget - len(ep_full_ids[e_idx])
                if rem <= 0:
                    ep_finish[e_idx] = "episode_length"
                    ep_active[e_idx] = False
                    continue
                active_eps.append(e_idx)
                turn_budgets.append(min(int(max_completion_tokens), rem))
            if not active_eps:
                break

            gen = BatchGenerator(
                lm,
                processor,
                max_tokens=int(max_completion_tokens),
                sampler=sampler,
                completion_batch_size=batch_size,
                prefill_batch_size=1,
                kv_bits=kv_bits,
                compute_logprobs=want_logprobs and (not use_recorder),
                top_logprobs_k=0,
                apc_manager=None,
                greedy_sampling=eff_greedy,
            )
            try:
                prompt_id_lists: list[list[int]] = []
                prompt_kwargs: list[dict[str, Any]] = []
                row_settings: list[RowSettings] = []
                for e_idx in active_eps:
                    p_idx, s_idx = ep_specs[e_idx]
                    ids_seq = ep_full_ids[e_idx]
                    ids_arr = mx.array(ids_seq, dtype=mx.int32)[None]
                    embeds = lm.input_embeds(ids_arr)
                    prompt_id_lists.append(list(ids_seq))
                    prompt_kwargs.append({"inputs_embeds": embeds})
                    if eff_greedy:
                        row_settings.append(
                            RowSettings(sampler=None, key=GREEDY_KEY, logprobs=False)
                        )
                    else:
                        row_settings.append(
                            RowSettings(
                                sampler=sampler,
                                key=sampler_key,
                                seed=turn_row_seed(seed, step, p_idx, s_idx, turn),
                                logprobs=want_logprobs and (not use_recorder),
                            )
                        )

                uids = gen.insert(
                    prompt_id_lists,
                    max_tokens=turn_budgets,
                    prompt_kwargs=prompt_kwargs,
                    row_settings=row_settings,
                )
                uid_to_ep = {uid: e_idx for uid, e_idx in zip(uids, active_eps)}
                turn_ids: dict[int, list[int]] = {uid: [] for uid in uids}
                turn_lps: dict[int, list[float]] = {uid: [] for uid in uids}
                turn_reasons: dict[int, str] = {}
                detoks: dict[int, Any] = {}
                for uid in uids:
                    d = copy.copy(processor.detokenizer)
                    d.reset()
                    detoks[uid] = d

                while True:
                    t0 = time.perf_counter()
                    prompt_resps, gen_resps = gen.next()
                    step_s = time.perf_counter() - t0
                    if (
                        not prompt_resps
                        and not gen_resps
                        and len(gen._generation_batch) == 0
                        and gen._prompt_batch is None
                        and not gen._unprocessed_sequences
                    ):
                        break
                    step_prefill_s = 0.0
                    for pr in prompt_resps:
                        pt = float(getattr(pr, "prompt_time", 0.0) or 0.0)
                        step_prefill_s += pt
                        stats.prompt_tokens += int(getattr(pr, "prompt_tokens", 0) or 0)
                    stats.prefill_s += step_prefill_s
                    if gen_resps:
                        stats.decode_s += max(0.0, step_s - step_prefill_s)
                        stats.completion_tokens += len(gen_resps)
                    for r in gen_resps:
                        uid = int(r.uid)
                        tok = int(r.token)
                        tok_idx = len(turn_ids[uid])
                        if use_recorder:
                            assert isinstance(sampler, RecordingPositionedSampler)
                            lp_arr = sampler.recorded_logprobs.pop((uid, tok_idx), None)
                            if lp_arr is None:
                                raise RuntimeError(
                                    f"missing recorded logprob for uid={uid}, pos={tok_idx}"
                                )
                            tok_lp = float(lp_arr.item())
                        elif want_logprobs:
                            if r.token_logprob is None:
                                raise RuntimeError(
                                    f"missing token_logprob for uid={uid} during training rollout"
                                )
                            tok_lp = float(r.token_logprob)
                        else:
                            tok_lp = 0.0
                        turn_ids[uid].append(tok)
                        turn_lps[uid].append(tok_lp)
                        if r.finish_reason != "stop":
                            detoks[uid].add_token(tok)
                        if r.finish_reason is not None:
                            detoks[uid].finalize()
                            turn_reasons[uid] = str(r.finish_reason)
            finally:
                if isinstance(sampler, RecordingPositionedSampler):
                    sampler.recorded_logprobs.clear()
                if gen is not None:
                    gen.close()
                gen = None
                prompt_kwargs = []
                mx.clear_cache()

            ep_to_uid = {e_idx: uid for uid, e_idx in uid_to_ep.items()}
            env_inputs: list[EnvStepInput] = []
            turn_asst_ids: dict[int, list[int]] = {}
            turn_hit_length: dict[int, bool] = {}

            for e_idx in active_eps:
                uid = ep_to_uid[e_idx]
                p_idx, s_idx = ep_specs[e_idx]
                prompt_text, _pids, meta, prompt_id = rendered_prompts[p_idx]
                asst_ids = turn_ids[uid]
                asst_lps = turn_lps[uid]
                treason = turn_reasons.get(uid, "length")
                text = detoks[uid].text
                thinking_text, answer_text = _parse_reasoning(
                    ep_turn_prompts[e_idx], text, tokenizer
                )
                ep_full_ids[e_idx].extend(asst_ids)
                ep_comp_ids[e_idx].extend(asst_ids)
                ep_loss_masks[e_idx].extend([1] * len(asst_ids))
                ep_logprobs[e_idx].extend(asst_lps)
                ep_turn_lens[e_idx].append(len(asst_ids))
                ep_last_text[e_idx] = text
                ep_last_thinking[e_idx] = thinking_text
                ep_last_answer[e_idx] = answer_text
                ep_turns[e_idx].append(
                    {
                        "turn": int(turn),
                        "text": text,
                        "thinking_text": thinking_text,
                        "answer_text": answer_text,
                        "finish_reason": treason,
                        "completion_tokens": len(asst_ids),
                        "reward": 0.0,
                        "done": False,
                        "observation": None,
                        "observation_role": None,
                    }
                )
                turn_asst_ids[e_idx] = asst_ids
                turn_hit_length[e_idx] = treason == "length"
                env_inputs.append(
                    EnvStepInput(
                        episode_id=ep_ids[e_idx],
                        prompt_id=prompt_id,
                        prompt_idx=p_idx,
                        sample_idx=s_idx,
                        turn=turn,
                        prompt_text=prompt_text,
                        text=text,
                        thinking_text=thinking_text,
                        answer_text=answer_text,
                        finish_reason=treason,
                        meta=dict(meta),
                    )
                )

            tv0 = time.perf_counter()
            env_outputs, env_valid, turn_errs = env_step_batch(step, turn, env_inputs)
            verify_s += time.perf_counter() - tv0
            n_env_errors += turn_errs

            for e_idx, out, ok in zip(active_eps, env_outputs, env_valid):
                trec = ep_turns[e_idx][-1]
                if not ok:
                    trec["done"] = False
                    ep_valid[e_idx] = False
                    ep_finish[e_idx] = "env_error"
                    ep_active[e_idx] = False
                    continue
                if out.error is not None:
                    # on_env_error == "zero": terminate episode with 0 turn
                    # reward, preserving truncation status if the turn hit cap.
                    trec["done"] = False
                    if turn_hit_length[e_idx]:
                        ep_finish[e_idx] = (
                            "episode_length"
                            if len(ep_full_ids[e_idx]) >= eff_episode_budget
                            else "length"
                        )
                    else:
                        ep_finish[e_idx] = "env_error"
                    ep_active[e_idx] = False
                    continue
                if turn_hit_length[e_idx]:
                    trec["reward"] = float(out.reward)
                    trec["done"] = bool(out.done)
                    ep_rewards[e_idx] += float(out.reward)
                    ep_finish[e_idx] = (
                        "episode_length"
                        if len(ep_full_ids[e_idx]) >= eff_episode_budget
                        else "length"
                    )
                    ep_active[e_idx] = False
                    continue
                if out.done:
                    trec["reward"] = float(out.reward)
                    trec["done"] = True
                    ep_rewards[e_idx] += float(out.reward)
                    ep_finish[e_idx] = "env_done"
                    ep_active[e_idx] = False
                    continue
                if turn == int(max_turns) - 1:
                    trec["reward"] = float(out.reward)
                    trec["done"] = False
                    ep_rewards[e_idx] += float(out.reward)
                    ep_finish[e_idx] = "max_turns"
                    ep_active[e_idx] = False
                    continue

                try:
                    obs_ids, next_tail = formatter.format_observation(
                        out.observation,
                        role=out.role,
                        asst_ids=turn_asst_ids[e_idx],
                        stop_token_ids=stop_ids,
                    )
                except ValueError as exc:
                    n_env_errors += 1
                    if on_env_error == "abort":
                        raise EnvItemError(
                            f"unsupported observation role {out.role!r}: {exc}"
                        ) from exc
                    if not logged_role_err and log_fn is not None:
                        log_fn(
                            f"[rl] warn: unsupported observation role {out.role!r} "
                            f"({exc}); applying on_env_error={on_env_error}"
                        )
                        logged_role_err = True
                    if on_env_error == "mask":
                        ep_valid[e_idx] = False
                    ep_finish[e_idx] = "env_error"
                    ep_active[e_idx] = False
                    continue

                trec["reward"] = float(out.reward)
                trec["done"] = False
                ep_rewards[e_idx] += float(out.reward)
                if len(ep_full_ids[e_idx]) + len(obs_ids) >= eff_episode_budget:
                    ep_finish[e_idx] = "episode_length"
                    ep_active[e_idx] = False
                    continue
                trec["observation"] = str(out.observation)
                trec["observation_role"] = str(out.role)
                ep_full_ids[e_idx].extend(obs_ids)
                ep_comp_ids[e_idx].extend(obs_ids)
                ep_loss_masks[e_idx].extend([0] * len(obs_ids))
                ep_logprobs[e_idx].extend([0.0] * len(obs_ids))
                ep_turn_prompts[e_idx] = next_tail

        results: list[RolloutTrajectory] = []
        for e_idx in range(n_episodes):
            p_idx, s_idx = ep_specs[e_idx]
            prompt_text, _pids, meta, prompt_id = rendered_prompts[p_idx]
            max_reply = max(ep_turn_lens[e_idx]) if ep_turn_lens[e_idx] else 0
            results.append(
                RolloutTrajectory(
                    prompt_idx=p_idx,
                    sample_idx=s_idx,
                    prompt_ids=ep_prompt_ids[e_idx],
                    completion_ids=ep_comp_ids[e_idx],
                    loss_mask=ep_loss_masks[e_idx],
                    rollout_logprobs=ep_logprobs[e_idx],
                    finish_reason=ep_finish[e_idx],
                    text=ep_last_text[e_idx],
                    thinking_text=ep_last_thinking[e_idx],
                    answer_text=ep_last_answer[e_idx],
                    prompt_text=prompt_text,
                    meta=dict(meta),
                    prompt_id=prompt_id,
                    num_turns=len(ep_turn_lens[e_idx]),
                    max_turn_completion_tokens=max_reply,
                    turns=ep_turns[e_idx],
                )
            )
        return results, ep_rewards, ep_valid, n_env_errors, stats, verify_s
    finally:
        if isinstance(sampler, RecordingPositionedSampler):
            sampler.recorded_logprobs.clear()
        if gen is not None:
            gen.close()
        gen = None
        lm = None
        wrapped = None
        processor = None
        mx.clear_cache()
