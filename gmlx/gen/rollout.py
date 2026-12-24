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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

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
from gmlx.serve.row_sampling import GREEDY_KEY, RowSettings

DEFAULT_ROLLOUT_BATCH = 8
RL_SAMPLER_KEY = ("rl_t1",)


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
) -> None:
    """Refuse every biased or unsupported sampler knob on training rollouts."""
    if greedy:
        return
    temp_f = float(temperature)
    if not (math.isfinite(temp_f) and temp_f > 0.0 and math.isfinite(1.0 / temp_f)):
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
            map_thinking_controls({}, thinking, None, template)
            if thinking is not None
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
    )
    stats = RolloutStats()
    if not prompt_items or group_size <= 0:
        return [], stats

    batch_size = (
        DEFAULT_ROLLOUT_BATCH
        if rollout_batch_size is None
        else int(rollout_batch_size)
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
    temp_f = float(temperature)
    use_recorder = (not greedy) and temp_f != 1.0
    sampler: PositionedSampler | None
    if greedy:
        sampler = None
        sampler_key: tuple[Any, ...] = GREEDY_KEY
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
        compute_logprobs=(not greedy) and (not use_recorder),
        top_logprobs_k=0,
        apc_manager=None,
        greedy_sampling=greedy,
    )

    try:
        rendered_prompts: list[tuple[str, list[int], dict[str, Any], str | None]] = []
        for item in prompt_items:
            prompt_text, prompt_ids = render_prompt(
                item,
                tokenizer,
                system_prompt=system_prompt,
                thinking=thinking,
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
                if greedy:
                    row_settings.append(
                        RowSettings(sampler=None, key=GREEDY_KEY, logprobs=False)
                    )
                else:
                    row_settings.append(
                        RowSettings(
                            sampler=sampler,
                            key=sampler_key,
                            seed=row_seed(seed, step, p_idx, s_idx),
                            logprobs=not use_recorder,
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
                if not greedy and use_recorder:
                    assert isinstance(sampler, RecordingPositionedSampler)
                    lp_arr = sampler.recorded_logprobs.pop((uid, tok_idx), None)
                    if lp_arr is None:
                        raise RuntimeError(
                            f"missing recorded logprob for uid={uid}, pos={tok_idx}"
                        )
                    tok_lp = float(lp_arr.item())
                elif not greedy:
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
