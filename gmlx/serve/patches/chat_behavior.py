"""Chat-completions behavior patches: chat_template_kwargs
passthrough, the thinking-budget fix, stream thinking seed, ignore-eos,
OpenAI stop sequences, and exclude_none streaming chunks."""

from __future__ import annotations

import contextvars
import functools
import importlib
import os


import gmlx.serve.bridge_vlm as serving
from gmlx.gen.thinking_budget import (
    OPEN,
    ThinkMarkers,
    marker_ids,
    normalize_end_aliases,
    open_think_pair,
    processor_template,
    prompt_opens_block,
    prompt_tail_ids,
    request_think_markers,
    resolve_think_markers,
    seq_thinking_budget_criteria_cls,
    think_pairs_in,
)
from gmlx.upstream.patching import link, wrapped_with

from ._common import (
    _CHAT_PATHS,
    _PATCH_FLAG,
    _install_gen_args_transform,
    _wrap_post_routes,
)


# Generic chat_template_kwargs passthrough
# mlx-vlm's GenerationArguments.to_template_kwargs() only forwards its own thinking
# knobs (enable_thinking + thinking_budget/start/end) to apply_chat_template. A
# template may expose other variables (e.g. Qwen3.6 / Gemma-4 `preserve_thinking`,
# which keeps prior-turn <think> blocks for agent / tool-use turns). This seam
# merges arbitrary kwargs from the active profile (config `chat_template_kwargs`)
# and the request (an `extra="allow"` `chat_template_kwargs` field, the vLLM
# convention) into that dict - request keys win. Per-request only; nothing is
# auto-enabled, the user controls every template variable.
_CTKW_FLAG = "_kq_gguf_chat_template_kwargs_patch"


def _warn_thinking(msg: str) -> None:
    import sys

    print(f"[thinking] {msg}", file=sys.stderr)


def _merged_template_kwargs(request, spec, template: str = "") -> dict:
    """Profile ``chat_template_kwargs`` as the base, the profile's dedicated
    ``thinking`` / ``reasoning_effort`` controls mapped over it (spelled as
    the variables ``template`` reads), then request ``chat_template_kwargs``
    merged on top - a request's explicit kwargs always win, verbatim. Either
    side absent => the other; both absent => {}. A request key that names a
    parameter of the template call, such as ``chat_template``, is a 400:
    the server never renders Jinja source a client sends."""
    from gmlx.tui.reasoning import map_thinking_controls, normalize_template_kwargs

    merged: dict = {}
    spec_kw = getattr(spec, "chat_template_kwargs", None) if spec is not None else None
    if isinstance(spec_kw, dict):
        merged.update(normalize_template_kwargs(spec_kw, template))
    thinking = getattr(spec, "thinking", None) if spec is not None else None
    effort = getattr(spec, "reasoning_effort", None) if spec is not None else None
    if thinking is not None or effort is not None:
        merged = map_thinking_controls(merged, thinking, effort, template,
                                       warn=_warn_thinking)
    req_kw = getattr(request, "chat_template_kwargs", None)
    if req_kw is not None and not isinstance(req_kw, dict):
        from fastapi import HTTPException

        raise HTTPException(status_code=400, detail=(
            "chat_template_kwargs must be an object, such as "
            '{"enable_thinking": false}'))
    if isinstance(req_kw, dict):
        from gmlx.config import template_call_key_refusal

        msg = template_call_key_refusal("chat_template_kwargs", req_kw,
                                        _template_call_keys())
        if msg:
            from fastapi import HTTPException

            raise HTTPException(status_code=400, detail=msg)
        merged.update(normalize_template_kwargs(req_kw, template))
    return merged


@functools.cache
def _template_call_keys() -> frozenset:
    """:data:`gmlx.config.TEMPLATE_CALL_KEYS` plus every named parameter of
    the template calls a request's kwargs reach, so a parameter that a later
    transformers or mlx-vlm adds is refused too."""
    import inspect

    from gmlx.config import TEMPLATE_CALL_KEYS

    keys = set(TEMPLATE_CALL_KEYS)
    funcs = []
    try:
        import transformers

        funcs += [transformers.PreTrainedTokenizerBase.apply_chat_template,
                  transformers.ProcessorMixin.apply_chat_template]
    except (ImportError, AttributeError):
        pass
    prompt_utils = importlib.import_module("gmlx._vendor.mlx_vlm.prompt_utils")
    funcs += [prompt_utils.apply_chat_template, prompt_utils.get_chat_template]
    for fn in funcs:
        for p in inspect.signature(fn).parameters.values():
            if p.name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
                keys.add(p.name)
    return frozenset(keys)


_model_template_text = processor_template


def _stash_template_kwargs(args, request, _processor):
    """Stash the merged template kwargs on the GenerationArguments instance so the
    patched ``to_template_kwargs`` can fold them in. Returns ``args`` (mutated).
    The profile-level thinking controls are mapped onto the variables this
    model's template reads, so one profile applies across models with
    different spellings; explicit ``chat_template_kwargs`` (profile or
    request) pass through verbatim."""
    spec = serving.get_active_spec()
    template = _model_template_text(_processor)
    merged = _merged_template_kwargs(request, spec, template)
    fields_set = getattr(request, "model_fields_set", None) or set()
    spec_sampling = getattr(spec, "sampling", None) or {} if spec else {}
    request_switch = "enable_thinking" in fields_set
    server_switch = (
        "enable_thinking" in spec_sampling
        or os.environ.get("MLX_VLM_ENABLE_THINKING") is not None
    )
    # Dedicated request controls: `thinking` as the z.ai / GLM dict
    # ({"type": "enabled"|"disabled"}) or a plain on/off/adaptive value
    # (the chat client forwards --thinking verbatim), and a top-level
    # `reasoning_effort`. Mapped onto whatever switch this model's
    # template reads. Precedence: request enable_thinking, then these
    # controls, then the profile or environment value, then the
    # template's own default.
    raw = None if request_switch else getattr(request, "thinking", None)
    req_effort = getattr(request, "reasoning_effort", None)
    if raw is not None or req_effort is not None:
        from gmlx.tui.reasoning import map_thinking_controls

        merged = map_thinking_controls(merged, raw, req_effort, template,
                                       warn=_warn_thinking)
    from gmlx.tui.reasoning import (
        effort_dialect,
        inkling_template,
        map_enable_thinking,
        normalize_template_kwargs,
        off_by_budget,
        qwen4_template,
        thinking_switch_flag,
    )

    # The request's or the server's enable_thinking, which mlx-vlm has
    # already resolved onto args, spelled as the switch a template reads in
    # its place (Hy4 reads only reasoning_effort). The request's value wins
    # over every control but its own template kwargs; the server's fills a
    # switch nothing else set.
    if (request_switch or (server_switch and raw is None)) and isinstance(
            getattr(args, "enable_thinking", None), bool):
        req_kw = getattr(request, "chat_template_kwargs", None)
        keep = (frozenset(normalize_template_kwargs(req_kw, template))
                if isinstance(req_kw, dict) else frozenset())
        merged = map_enable_thinking(merged, args.enable_thinking, template,
                                     keep=keep, override=request_switch)
    # The request's own chat_template_kwargs enable_thinking (the vLLM and
    # OpenAI client spelling) is spelled the same way, over every other
    # control. A switch those kwargs also name stays as they set it.
    req_kw = getattr(request, "chat_template_kwargs", None)
    if isinstance(req_kw, dict):
        req_kw = normalize_template_kwargs(req_kw, template)
        kw_on = _kwarg_switch(req_kw.get("enable_thinking"))
        if kw_on is not None:
            merged = map_enable_thinking(
                merged, kw_on, template,
                keep=frozenset(req_kw) - {"enable_thinking"})

    # A template with no thinking switch takes off as a thinking budget of
    # 0. An explicit budget wins.
    asked = raw if raw is not None else (
        None if request_switch else getattr(spec, "thinking", None))
    if (getattr(args, "thinking_budget", None) is None
            and off_by_budget(asked, template)):
        args.thinking_budget = 0
        args._kq_off_budget = True
    # A forced close leads into the answer only when no tool call can be.
    args._kq_has_tools = bool(getattr(request, "tools", None))
    flag = thinking_switch_flag(raw) if raw is not None else None
    if flag is not None:
        args.enable_thinking = flag
        thinking_explicit = True
    elif request_switch or server_switch:
        thinking_explicit = True
    else:
        args.enable_thinking = True
        thinking_explicit = False
    if effort_dialect(template) is not None:
        switch = _dialect_effort_kwargs(
            args, request, merged, template,
            switch=args.enable_thinking if thinking_explicit else None,
            request_switch=request_switch or flag is not None)
        args._kq_inkling = inkling_template(template)
        if qwen4_template(template):
            _switch_follows_effort(args, merged, switch, template)
    if merged:
        args._kq_template_kwargs = merged
    args._kq_thinking_explicit = thinking_explicit
    _LAST_GEN_ARGS.set(args)
    return args


def _dialect_effort_kwargs(args, request, merged, template, *, switch,
                           request_switch) -> None:
    """Spell the reasoning effort as an effort-dialect template takes it
    (Inkling, Qwen4), in ``merged``. Off is an effort level there, "none"
    on Inkling and the template's own off on Qwen4 ("off" in Qwen's), or no
    effort with the switch off where the template has none. From strongest: the request's own
    template kwargs, the request's effort, the request's thinking switch,
    then the profile's effort and its switch. ``switch`` is the resolved
    thinking switch, or None. Returns the switch it resolved. A value the
    template would refuse is a 400."""
    from gmlx.tui.reasoning import (
        OFF_EFFORTS,
        effort_dialect,
        normalize_template_kwargs,
    )

    spell, off = effort_dialect(template)

    req_kw = getattr(request, "chat_template_kwargs", None)
    req_kw = (normalize_template_kwargs(req_kw, template)
              if isinstance(req_kw, dict) else {})
    if req_kw.get("enable_thinking") is not None:
        switch = _template_switch(req_kw["enable_thinking"])
        request_switch = True
    elif switch is None and merged.get("enable_thinking") is not None:
        # The profile's own template kwargs.
        switch = _template_switch(merged["enable_thinking"])
    effort = merged.get("reasoning_effort")
    if "reasoning_effort" in req_kw:
        effort = req_kw["reasoning_effort"]
    elif getattr(args, "reasoning_effort", None) is not None:
        effort = args.reasoning_effort
    elif switch is False and (request_switch or effort is None):
        effort = off
    elif switch and request_switch and (
            str(effort).strip().lower() in OFF_EFFORTS or effort == off):
        effort = None
    if effort is not None:
        try:
            spelled = spell(effort)
        except ValueError as exc:
            from fastapi import HTTPException

            raise HTTPException(status_code=400, detail=str(exc)) from None
        if spelled is not None:
            merged["reasoning_effort"] = spelled
            return switch
        switch = False  # off, on a template that has no off effort
    merged.pop("reasoning_effort", None)
    if getattr(args, "reasoning_effort", None) is not None:
        args.reasoning_effort = None
    return switch


def _switch_follows_effort(args, merged, switch, template) -> None:
    """Qwen4's template refuses a thinking switch that disagrees with the
    effort, so a resolved effort sets the switch: off is thinking off. With
    no effort, ``switch`` (the one the effort step resolved) replaces a
    profile's switch left in ``merged``."""
    from gmlx.tui.reasoning import qwen4_thinks

    effort = merged.get("reasoning_effort")
    if effort is None:
        if switch is not None:
            args.enable_thinking = switch
            merged["enable_thinking"] = switch
        return
    args.reasoning_effort = effort
    args.enable_thinking = qwen4_thinks(effort, template)
    merged["enable_thinking"] = args.enable_thinking


def _kwarg_switch(value) -> bool | None:
    """A template kwarg ``enable_thinking`` as on/off: a bool or the
    strings true and false. None for anything else, which passes through
    as set."""
    if isinstance(value, str):
        value = {"true": True, "false": False}.get(value.strip().lower())
    return value if isinstance(value, bool) else None


def _template_switch(value) -> bool | None:
    """An ``enable_thinking`` template kwarg as on/off. A value that is
    neither is a 400."""
    from gmlx.tui.reasoning import thinking_switch_flag

    if isinstance(value, str):
        value = value.strip().lower()
        value = {"true": True, "false": False}.get(value, value)
    elif value in (0, 1) and not isinstance(value, bool):
        value = bool(value)
    flag = thinking_switch_flag(value)
    if flag is None:
        from fastapi import HTTPException

        raise HTTPException(status_code=400, detail=(
            f"enable_thinking must be true or false, got {value!r}"))
    return flag


def install_chat_template_kwargs() -> None:
    """Forward arbitrary ``chat_template_kwargs`` (active profile + request, request
    wins) into ``apply_chat_template``. Two idempotent halves: a gen-args transform
    stashes the merged dict on the args object; a ``GenerationArguments.to_template_kwargs``
    wrapper folds that stash into the kwargs mlx-vlm passes to the template.

    The pop below leaves ``enable_thinking`` absent so the template's own
    default governs."""
    _install_gen_args_transform(_CTKW_FLAG, _stash_template_kwargs)

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    cls = gen.GenerationArguments
    original = cls.to_template_kwargs
    if wrapped_with(original, _CTKW_FLAG):
        return

    def to_template_kwargs(self):
        kw = original(self)
        if not getattr(self, "_kq_thinking_explicit", True):
            kw.pop("enable_thinking", None)
        extra = getattr(self, "_kq_template_kwargs", None)
        if extra:
            kw = {**kw, **extra}
        return kw

    to_template_kwargs.__dict__[_CTKW_FLAG] = True
    cls.to_template_kwargs = link(to_template_kwargs, original)


# OpenAI `developer` role for templates that do not handle it
# The OpenAI API treats `developer` as the successor of `system`, and
# harnesses (Codex-style clients) send it unconditionally. Chat templates
# that predate the alias raise ("Unexpected message role.") instead of
# rendering. Rewrite developer -> system only when the effective template
# never mentions the role; a template that handles it gets the messages
# verbatim.
# mlx-vlm merges every system and developer message into one leading
# system message before the model is known. On /v1/chat/completions that
# merge leaves developer messages where the client sent them, so the rule
# above still decides them at render; system messages merge as upstream
# does. The Responses routes pass their ``instructions`` and keep the
# stock merge.
_ROLE_NORM_FLAG = "_kq_gguf_role_normalization"


def _normalize_developer_roles(prompt, template: str):
    """``prompt`` with `developer` roles rewritten to `system` when
    ``template`` never mentions the role; otherwise (and for non-list
    prompts) unchanged."""
    if not isinstance(prompt, list) or "developer" in template:
        return prompt
    if not any(isinstance(m, dict) and m.get("role") == "developer"
               for m in prompt):
        return prompt
    return [{**m, "role": "system"}
            if isinstance(m, dict) and m.get("role") == "developer" else m
            for m in prompt]


def roles_for_render(processor, prompt, kw: dict):
    """``prompt`` as the role-normalization wrap hands it to the template.
    ``kw`` holds the render call's keyword arguments, whose
    ``chat_template`` overrides the model's."""
    override = kw.get("chat_template")
    template = override if isinstance(override, str) and override \
        else _model_template_text(processor)
    return _normalize_developer_roles(prompt, template)


def _developer_in_place(merge):
    """``merge`` (mlx-vlm's instruction merge) leaving `developer` messages
    in place when called with the messages alone, as chat completions
    calls it. The system messages go through ``merge`` unchanged."""
    def _normalize_instruction_messages(chat_messages, *args, **kwargs):
        if args or kwargs:
            return merge(chat_messages, *args, **kwargs)
        held = {}
        masked = []
        for m in chat_messages:
            if isinstance(m, dict) and m.get("role") == "developer":
                stub = {"role": None}
                held[id(stub)] = (stub, m)
                m = stub
            masked.append(m)
        if not held:
            return merge(chat_messages)
        out = merge(masked)
        chat_messages[:] = [held[id(m)][1] if id(m) in held else m
                            for m in masked]
        return out
    return _normalize_instruction_messages


def install_role_normalization() -> None:
    """Rewrite the OpenAI `developer` role to `system` before render for
    models whose chat template does not handle it. Wraps every captured
    ``apply_chat_template`` binding; install last among the render wraps so
    the retire capture memoizes the normalized messages. Also keeps
    developer messages out of mlx-vlm's instruction merge on chat
    completions. Idempotent."""
    from ._common import _render_target_modules

    def _wrap(fn):
        def apply_chat_template(processor, config, prompt, *a, **kw):
            return fn(processor, config, roles_for_render(processor, prompt, kw),
                      *a, **kw)
        return link(apply_chat_template, fn, _ROLE_NORM_FLAG)

    for target in _render_target_modules():
        fn = getattr(target, "apply_chat_template", None)
        if fn is not None and not wrapped_with(fn, _ROLE_NORM_FLAG):
            setattr(target, "apply_chat_template", _wrap(fn))

    openai = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
    merge = getattr(openai, "_normalize_instruction_messages", None)
    if merge is not None and not wrapped_with(merge, _ROLE_NORM_FLAG):
        setattr(openai, "_normalize_instruction_messages",
                link(_developer_in_place(merge), merge, _ROLE_NORM_FLAG))


# thinking_budget for models that generate <think> (not just pre-fill it)
# mlx-vlm's ThinkingBudgetCriteria gates both token counting and the forced close
# on ``enable_thinking``, which ResponseGenerator only sets True when the *prompt*
# already opened a <think> block (``_prompt_has_open_thinking``). GLM-5.2 pre-fills
# <think>, so it works; Qwen3 and most reasoning models *generate* <think> as the
# first token, so the criteria stays disarmed and the budget is a silent no-op.
# Fix (no fork): keep the gates armed whenever a budget is set (regardless of
# enable_thinking - a group/profile config may disable it, or a model may ignore
# the flag and emit <think> anyway), and instead seed the initial in-thinking
# state from whether the prompt pre-filled - so a generated <think> still flips
# counting on, while a non-thinking answer (no <think> ever emitted) is never
# force-closed. The batched decode loop that drives the criteria
# (mlx_vlm/generate/ar.py) is unchanged; only construction is.
_TBUDGET_FLAG = "_kq_gguf_thinking_budget_fix"


def _armed_thinking_budget_criteria_cls():
    """The criteria class the budget fix builds: mlx-vlm's, with each marker
    matched on all of its tokens and the start state ('starts inside a
    block') kept apart from the gates ('armed', on enable_thinking)."""
    return seq_thinking_budget_criteria_cls()


def _budget_markers(rg, args, input_ids) -> ThinkMarkers:
    """The request's think markers, with their ids on the server tokenizer.
    The processor is the one the server renders with: the text processor
    forwards the loader wrapper's markers, the raw tokenizer has none."""
    processor = getattr(rg, "processor", None) or rg.tokenizer
    return request_think_markers(
        args, processor, input_ids, rg.tokenizer).on_vocab(rg.tokenizer)


def _budget_marker_texts(found: ThinkMarkers, args) -> tuple[str, str]:
    """The resolved pair, else the configured markers with <think> filling
    each missing side."""
    if found.pair is not None:
        return found.pair
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    return (args.thinking_start_token or gen.DEFAULT_THINKING_START_TOKEN,
            args.thinking_end_token or gen.DEFAULT_THINKING_END_TOKEN)


def _gates_answer(args) -> bool:
    """Whether the request's processors wait for the answer: a rendered
    request, or one with processors (moved aside on MTP models)."""
    from .spec_processors import _DEFERRED_ATTR

    return (isinstance(getattr(args, "_kq_think", None), ThinkMarkers)
            or getattr(args, "logits_processors", None) is not None
            or getattr(args, _DEFERRED_ATTR, None) is not None)


def _prompt_opens_thinking_tokens(rg, args, input_ids) -> bool:
    """Whether the prompt ``input_ids`` ends inside an open thinking block.
    This is the enable_thinking-independent core of mlx-vlm's
    ``_prompt_has_open_thinking`` (which returns False whenever
    ``enable_thinking`` is off - and the server default is off - so it misses
    pre-fill models whose template opened <think> regardless of the flag, exactly
    the case an explicit budget must cap). A resolved pair reads the prompt
    text; configured markers with a missing side match on all their tokens."""
    if input_ids is None:
        return False
    found = _budget_markers(rg, args, input_ids)
    if found.pair is not None and found.state is not None:
        return found.state == OPEN
    start, end = _budget_marker_texts(found, args)
    toks = input_ids.flatten().tolist() if hasattr(input_ids, "flatten") \
        else list(input_ids)
    return prompt_opens_block(toks, marker_ids(rg.tokenizer, start),
                              marker_ids(rg.tokenizer, end))



def install_thinking_budget_fix() -> None:
    """Make ``thinking_budget`` cap generate-<think> models too, by constructing
    the criteria armed (enable_thinking=True) with the in-thinking seed taken from
    the prompt. Idempotent. No-op if mlx-vlm's shape changed."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    cls = getattr(gen, "ResponseGenerator", None)
    if cls is None or not hasattr(cls, "_make_thinking_budget_criteria"):
        return
    if wrapped_with(cls._make_thinking_budget_criteria, _TBUDGET_FLAG):
        return
    armed_cls = _armed_thinking_budget_criteria_cls()

    def _make_thinking_budget_criteria(self, args, input_ids):
        budget = getattr(args, "thinking_budget", None)
        armed = budget is not None and budget >= 0
        if armed or _gates_answer(args):
            # Under the tokenizer lock, once per request: the MTP hook and
            # the structured-output gate on the GPU worker take this value.
            _budget_markers(self, args, input_ids)
        if not armed:
            return None
        # Honor an explicit budget regardless of enable_thinking: a group/profile
        # config may disable it, or the model may ignore the flag and emit <think>
        # anyway. The gates arm but in_thinking is seeded from whether the prompt
        # actually opens <think> (computed independently of enable_thinking, so a
        # pre-fill model still caps), and a never-thinking answer is never closed.
        start, end = _budget_marker_texts(
            _budget_markers(self, args, input_ids), args)
        prompt_open = _prompt_opens_thinking_tokens(self, args, input_ids)
        return armed_cls(
            tokenizer=self.tokenizer,
            thinking_budget=args.thinking_budget,
            thinking_end_token=end,
            thinking_start_token=start,
            enable_thinking=True,             # arm the gates regardless of origin
            prompt_open_thinking=prompt_open,  # but only start inside if pre-filled
            prompt_ids=prompt_tail_ids(input_ids),
            tools=getattr(args, "_kq_has_tools", False),
            message=getattr(args, "thinking_budget_message", None),
            reasoning_ids=input_ids,
        )

    _make_thinking_budget_criteria.__dict__[_TBUDGET_FLAG] = True
    cls._make_thinking_budget_criteria = _make_thinking_budget_criteria


# Streaming think-splitter seeded from the rendered prompt, not the flag
# mlx-vlm's ThinkingStreamState starts in reasoning mode when
# gen_args.enable_thinking is True, and only exits on a close marker in the
# output. Our 7b transform forces enable_thinking=True whenever thinking isn't
# explicit (so the template's own default drives it) - correct for templates
# that then PRE-FILL the open marker (Qwen3.6 appends '<think>\n' to the
# generation prompt, so the model never emits it), but wrong for templates
# whose own default is thinking-OFF (gemma-4 renders no thinking scaffold):
# the output never contains a close marker, the splitter never leaves
# reasoning mode, and the whole answer streams as `reasoning` deltas with
# content empty - while the non-streamed path (marker-driven _split_thinking)
# returns the same answer as content. Ground truth is the rendered prompt:
# start inside a think block iff the prompt actually ends inside one. The
# rendered prompt is stashed per request (contextvar - the render and the
# splitter construction run on the same asyncio task chain) by wrapping the
# apply_chat_template binding each protocol module uses; the splitter's
# __init__ then reseeds in_thinking from the prompt tail using its own marker
# pairs (so custom start/end tokens are honored). No stashed prompt (raw
# /v1/completions) keeps the stock seed.
_STREAM_SEED_FLAG = "_kq_gguf_stream_thinking_seed"

# Kimi-K3 XTML sections: the stock splitter strips only the think pair, so
# the response/message section markers and the turn terminator would leak
# into chat content verbatim. Gated on the model's think-open spelling.
_XTML_THINK_OPEN = "<|open|>think<|sep|>"
_INKLING_THINK_OPEN = "<|message_model|><|content_thinking|>"
_XTML_SECTION_MARKERS = (
    "<|open|>response<|sep|>", "<|close|>response<|sep|>",
    "<|close|>message<|sep|>", "<|end_of_msg|>",
)


def _strip_xtml_sections(content: str) -> str:
    for m in _XTML_SECTION_MARKERS:
        content = content.replace(m, "")
    return _trim_content_ws(content)


class _XtmlStreamStrip:
    """Drops the XTML section markers from streamed content and trims it
    as ``_strip_xtml_sections`` does. A tail that can start a marker, and
    trailing whitespace, wait for the next chunk."""

    def __init__(self):
        self.held = ""
        self.ws = ""
        self.lead = True

    def feed(self, text: str, last: bool = False) -> str:
        text = self.held + text
        self.held = ""
        for m in _XTML_SECTION_MARKERS:
            text = text.replace(m, "")
        if not last:
            longest = max(len(m) for m in _XTML_SECTION_MARKERS)
            for i in range(max(0, len(text) - longest + 1), len(text)):
                if any(m.startswith(text[i:]) for m in _XTML_SECTION_MARKERS):
                    text, self.held = text[:i], text[i:]
                    break
        text, self.ws = self.ws + text, ""
        if self.lead:
            body = text.lstrip()
            if not body:
                self.ws = "" if last else text
                return ""
            # Leading blank lines go; the first line keeps its indent.
            pad = text[:len(text) - len(body)]
            text, self.lead = pad[pad.rfind("\n") + 1:] + body, False
        body = text.rstrip()
        if not last:
            self.ws = text[len(body):]
        return body


def _trim_content_ws(text: str) -> str:
    from gmlx.tui.reasoning import trim_content_ws
    return trim_content_ws(text)


def _split_thinking_keep_indent(rs, cls, text, start_token, end_token):
    """rs._split_thinking with content whitespace preserved. Same marker
    walk as stock; only the content-side .strip() calls are narrowed
    (upstream body seam-fingerprinted via app._split_thinking_text)."""
    if not text:
        return None, text
    text = normalize_end_aliases(text, end_token)
    for start_marker, end_marker in cls._build_open_close_markers(
            start_token, end_token):
        start = text.find(start_marker)
        end = text.find(end_marker, start if start >= 0 else 0)
        if 0 <= start < end:
            reasoning = text[start + len(start_marker):end].strip()
            content = rs._strip_content_markers(
                text[:start] + text[end + len(end_marker):])
            return reasoning or None, _trim_content_ws(content)
        if end_marker in text:
            reasoning, content = text.split(end_marker, 1)
            reasoning = rs._clean_reasoning(reasoning, start_marker)
            return (reasoning or None,
                    _trim_content_ws(rs._strip_content_markers(content)))
        if start_marker in text:
            reasoning = rs._clean_reasoning(text, start_marker)
            return reasoning or None, ""
    return None, _trim_content_ws(rs._strip_content_markers(text))

_LAST_RENDERED_PROMPT: contextvars.ContextVar = contextvars.ContextVar(
    "kq_last_rendered_prompt", default=None)
# The request's GenerationArguments, so the render seam can set the think
# pair its prompt opens (see _adopt_prompt_think_pair).
_LAST_GEN_ARGS: contextvars.ContextVar = contextvars.ContextVar(
    "kq_last_gen_args", default=None)


def _adopt_prompt_think_pair(args, processor, rendered) -> None:
    """Set the request's think markers to the pair its rendered prompt opens,
    when the chat template names several and none is configured. K2 Horizon
    names one pair per reasoning_effort. The budget criteria, the MTP hook,
    the stream splitter and the reply split read the markers from ``args``,
    so each request closes with its own pair."""
    if args is None or not isinstance(rendered, str):
        return
    if (getattr(args, "thinking_start_token", None)
            or getattr(args, "thinking_end_token", None)):
        return
    pairs = think_pairs_in(_model_template_text(processor))
    if len(pairs) < 2:
        return
    pair = open_think_pair(rendered, pairs)
    if pair is not None:
        args.thinking_start_token, args.thinking_end_token = pair


def _keep_think_markers(args, processor, rendered) -> None:
    """Keep the request's resolved think markers and prompt state on
    ``args`` for every later reader. Set after each render, so a missing
    value means no render ran (a raw completion)."""
    if args is None or not isinstance(rendered, str):
        return
    args._kq_think = resolve_think_markers(
        getattr(args, "thinking_start_token", None),
        getattr(args, "thinking_end_token", None), processor, rendered)


def _request_think_pair():
    """The pair the render seam resolved for this request, or None."""
    found = getattr(_LAST_GEN_ARGS.get(), "_kq_think", None)
    return found.pair if isinstance(found, ThinkMarkers) else None


def _prompt_tail_opens_thinking(text, open_close_markers) -> bool:
    """Whether ``text`` ends inside an open think block for any marker pair
    (last open marker after the pair's last close marker)."""
    if not isinstance(text, str) or not text:
        return False
    for open_m, close_m in open_close_markers:
        o = text.rfind(open_m)
        if o >= 0 and o > text.rfind(close_m):
            return True
    return False


def install_stream_thinking_seed() -> None:
    """Reseed ThinkingStreamState.in_thinking from the rendered prompt (see
    the 7e comment), and give the non-stream splitter the same prompt
    ground truth for replies truncated inside a think block. Idempotent;
    no-op if mlx-vlm's shape changed."""
    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    cls = getattr(rs, "ThinkingStreamState", None)
    if cls is None:
        return
    if not wrapped_with(cls.__init__, _STREAM_SEED_FLAG):
        original_init = cls.__init__

        def __init__(self, *args, **kw):
            original_init(self, *args, **kw)
            start = kw.get("thinking_start_token",
                           args[1] if len(args) > 1 else None)
            end = kw.get("thinking_end_token",
                         args[2] if len(args) > 2 else None)
            pair = None if start or end else _request_think_pair()
            if pair is not None:
                self.open_close_markers = self._build_open_close_markers(*pair)
                self.open_markers = tuple(m for m, _ in self.open_close_markers)
                self.close_markers = tuple(
                    m for _, m in self.open_close_markers)
            if _XTML_THINK_OPEN in self.open_markers:
                self._kq_xtml = _XtmlStreamStrip()
            prompt = _LAST_RENDERED_PROMPT.get()
            if prompt is not None:
                self.in_thinking = _prompt_tail_opens_thinking(
                    prompt, self.open_close_markers)
                in_header = prompt.rstrip().endswith("<|start|>assistant")
                inkling = (getattr(_LAST_GEN_ARGS.get(), "_kq_inkling", False)
                           or _INKLING_THINK_OPEN in self.open_markers)
                if in_header or inkling:
                    # harmony (gpt-oss), ATEM (Muse models) and Inkling: the
                    # state machine's open/close pairs cannot express
                    # channel, recipient or block-header routing, so the
                    # stream splits through the REPL's marker filter
                    # instead. Harmony and ATEM prompts stop mid-header, so
                    # the filter starts inside one.
                    from gmlx.tui.reasoning import ReasoningFilter
                    self._kq_harmony = ReasoningFilter(
                        start_in_header=in_header)
                    self._kq_harmony_closed = False

        cls.__init__ = link(__init__, original_init, _STREAM_SEED_FLAG)

    if not wrapped_with(cls.feed, _STREAM_SEED_FLAG):
        original_feed = cls.feed
        delta_cls = rs.ThinkingStreamDelta

        def feed(self, text, **kw):
            filt = getattr(self, "_kq_harmony", None)
            if filt is None:
                delta = original_feed(self, text, **kw)
                xtml = getattr(self, "_kq_xtml", None)
                if xtml is not None:
                    delta.content = xtml.feed(
                        delta.content or "", kw.get("last", False)) or None
                return delta
            spans = filt.feed(text or "")
            reasoning = "".join(t for t, m in spans if m == "reason")
            content = "".join(t for t, m in spans if m == "answer")
            closed = False
            if content and not self._kq_harmony_closed:
                self._kq_harmony_closed = True
                closed = True
            return delta_cls(reasoning=reasoning or None,
                             content=content or None,
                             thinking_closed=closed)

        cls.feed = link(feed, original_feed, _STREAM_SEED_FLAG)

    def _wrap(fn):
        def apply_chat_template(*a, **kw):
            out = fn(*a, **kw)
            _LAST_RENDERED_PROMPT.set(out if isinstance(out, str) else None)
            args = _LAST_GEN_ARGS.get()
            processor = a[0] if a else kw.get("processor")
            _adopt_prompt_think_pair(args, processor, out)
            _keep_think_markers(args, processor, out)
            return out
        return link(apply_chat_template, fn, _STREAM_SEED_FLAG)

    from ._common import _render_target_modules
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
    for target in _render_target_modules():
        fn = getattr(target, "apply_chat_template", None)
        if fn is not None and not wrapped_with(fn, _STREAM_SEED_FLAG):
            setattr(target, "apply_chat_template", _wrap(fn))

    # Non-stream twin: a reply that hits max_tokens inside a prompt-opened
    # think block carries no marker, so the stock splitter classifies the
    # partial reasoning as content. Shared rule with the retirement mirror
    # (retire_key.truncated_thinking); this side supplies the prompt from
    # the request contextvar.
    import gmlx.cache.retire_key as retire_key
    split = getattr(app, "_split_thinking_text", None)
    if split is not None and not wrapped_with(split, _STREAM_SEED_FLAG):
        def _split_thinking_text(text, thinking_start_token=None,
                                 thinking_end_token=None,
                                 starts_in_thinking=False, processor=None):
            if not (thinking_start_token or thinking_end_token):
                pair = _request_think_pair()
                if pair is not None:
                    thinking_start_token, thinking_end_token = pair
            header = retire_key.header_split(text, _LAST_RENDERED_PROMPT.get())
            if header is not None:
                return header
            # Stock walk with content whitespace preserved: the stock
            # splitter's .strip() eats first-line code indent.
            reasoning, content = _split_thinking_keep_indent(
                rs, cls, text, thinking_start_token, thinking_end_token)
            if reasoning is None and content and (
                    starts_in_thinking or retire_key.truncated_thinking(
                        text, cls._build_open_close_markers(
                            thinking_start_token, thinking_end_token),
                        _LAST_RENDERED_PROMPT.get())):
                return content, ""
            if thinking_start_token == _XTML_THINK_OPEN and content:
                content = _strip_xtml_sections(content)
            return reasoning, content

        _split_thinking_text.__dict__[_STREAM_SEED_FLAG] = True
        setattr(app, "_split_thinking_text", _split_thinking_text)
        # The /v1/responses output builder calls the responses_state module
        # global directly; give it the same splitter.
        setattr(rs, "_split_thinking", _split_thinking_text)


# ignore-eos: forced-length decode (server-level)
# A server switch (serve --ignore-eos / GMLX_IGNORE_EOS) that makes decode run
# to max_tokens instead of stopping on an EOS / stop token, mirroring llama-server's
# --ignore-eos launch flag. StoppingCriteria.__call__ is the single predicate both
# the normal and speculative decode loops consult (mlx_vlm.generate.ar's
# GenerationBatch and SpeculativeGenerationBatch), so neutralizing it there covers
# every batch in one place. Request-level OpenAI stop sequences are unaffected:
# those are filtered at the SSE layer (install_openai_stop_sequences), not here.
_IGNORE_EOS_FLAG = "_kq_gguf_ignore_eos_patch"


def install_ignore_eos() -> None:
    """Suppress EOS / stop-token termination so decode runs to max_tokens. Patches
    mlx_vlm.utils.StoppingCriteria.__call__ to always return False. Server-global
    and idempotent; for benchmarking forced-length throughput. No-op if mlx-vlm's
    shape changed."""
    utils = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
    cls = getattr(utils, "StoppingCriteria", None)
    if cls is None:
        return
    original = cls.__call__
    if wrapped_with(original, _IGNORE_EOS_FLAG):
        return

    def __call__(self, input_ids):
        return False

    __call__.__dict__[_IGNORE_EOS_FLAG] = True
    cls.__call__ = __call__


# OpenAI-API stop sequences (chat completions)
# mlx-vlm's Anthropic endpoint honours ``stop_sequences`` but its OpenAI chat
# schema has no ``stop`` field - an OpenAI-API compliance hole that coding
# harnesses hit (they send stop sequences on /v1/chat/completions). The request
# schemas are ``extra="allow"`` so a client-sent ``stop`` already arrives on the
# request object; this patch wraps the chat-completions routes to honour it:
# non-stream responses are trimmed at the earliest stop, streams are filtered
# through a StopScanner (hold-back so a stop split across chunks still matches)
# and closed early - ending the upstream generator cancels the generation.
_STOP_FLAG = "_kq_gguf_openai_stop_patch"


_MAX_REQUEST_STOPS = 16   # OpenAI caps at 4; the scanner is O(stops) per token


def _request_stop_sequences(request) -> list:
    """The effective stop sequences: the request ``stop`` (str or list) wins;
    else the resolved profile's ``sampling.stop``. Empty list = none."""
    raw = getattr(request, "stop", None)
    from_request = raw is not None
    if raw is None and getattr(serving, "server_config", lambda: None)() is not None:
        try:
            _path, spec = serving.resolve_request_model(
                getattr(request, "model", None),
                profile_field=getattr(request, "profile", None))
        except Exception:
            spec = None
        if spec is not None:
            raw = (spec.sampling or {}).get("stop")
    if raw is None:
        return []
    if isinstance(raw, str):
        seqs = [raw]
    elif isinstance(raw, (list, tuple)) and all(isinstance(s, str) for s in raw):
        seqs = list(raw)
    else:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail="'stop' must be a string or an array of strings")
    if from_request and len(seqs) > _MAX_REQUEST_STOPS:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail=f"'stop' allows at most {_MAX_REQUEST_STOPS} sequences "
                   f"(got {len(seqs)})")
    return [s for s in seqs if s]


def _trim_chat_response(resp, stops: list):
    """Trim each choice's message content at the earliest stop sequence and mark
    ``finish_reason="stop"``. Non-chat shapes (error JSONResponse) pass through."""
    for choice in getattr(resp, "choices", None) or []:
        msg = getattr(choice, "message", None)
        text = getattr(msg, "content", None)
        if isinstance(text, str):
            cuts = [i for i in (text.find(s) for s in stops) if i != -1]
            if cuts:
                msg.content = text[:min(cuts)]
                choice.finish_reason = "stop"
    return resp


def _stash_held(st: dict, obj: dict, choice: dict) -> None:
    """Buffer token-level metadata from an SSE event held back by StopScanner."""
    tids = choice.get("token_ids")
    if isinstance(tids, list) and tids:
        st.setdefault("held_token_ids", []).extend(tids)
    slps = choice.get("sampled_logprobs")
    if isinstance(slps, list) and slps:
        st.setdefault("held_sampled_logprobs", []).extend(slps)
    lp = choice.get("logprobs")
    if isinstance(lp, dict):
        lp_content = lp.get("content")
        if isinstance(lp_content, list) and lp_content:
            st.setdefault("held_logprobs", []).extend(lp_content)
    pids = obj.get("prompt_token_ids")
    if pids is not None and st.get("held_prompt_token_ids") is None:
        st["held_prompt_token_ids"] = pids


def _drain_held(st: dict, obj: dict, choice: dict) -> bool:
    """Prepend buffered token-level metadata onto the next emitted SSE event."""
    attached = False
    held_tids = st.get("held_token_ids")
    if held_tids:
        cur = choice.get("token_ids")
        choice["token_ids"] = held_tids + (
            list(cur) if isinstance(cur, list) else []
        )
        st["held_token_ids"] = []
        attached = True
    held_slps = st.get("held_sampled_logprobs")
    if held_slps:
        cur = choice.get("sampled_logprobs")
        choice["sampled_logprobs"] = held_slps + (
            list(cur) if isinstance(cur, list) else []
        )
        st["held_sampled_logprobs"] = []
        attached = True
    held_lps = st.get("held_logprobs")
    if held_lps:
        lp = choice.get("logprobs")
        cur = lp.get("content") if isinstance(lp, dict) else None
        choice["logprobs"] = {
            "content": held_lps + (list(cur) if isinstance(cur, list) else [])
        }
        st["held_logprobs"] = []
        attached = True
    held_pids = st.get("held_prompt_token_ids")
    if held_pids is not None:
        if obj.get("prompt_token_ids") is None:
            obj["prompt_token_ids"] = held_pids
        st["held_prompt_token_ids"] = None
        attached = True
    return attached


def _has_held(st: dict) -> bool:
    return bool(
        st.get("held_token_ids")
        or st.get("held_sampled_logprobs")
        or st.get("held_logprobs")
        or st.get("held_prompt_token_ids") is not None
    )


def _filter_sse_event(event: str, st: dict) -> tuple:
    """Filter one SSE event through the scanner. Returns ``(events, done)`` -
    the (possibly rewritten / synthesized) events to emit, and whether the
    stream is finished (stop hit or upstream [DONE])."""
    import json

    scanner = st["scanner"]
    if not event.startswith("data: "):
        return [event + "\n\n"], False
    payload = event[len("data: "):]
    if payload.strip() == "[DONE]":
        events = []
        tail = scanner.flush()
        if (tail or _has_held(st)) and st.get("meta"):
            ch = {
                "index": 0,
                "delta": {"content": tail} if tail else {},
                "finish_reason": None,
            }
            flush_obj = {**st["meta"], "choices": [ch]}
            _drain_held(st, flush_obj, ch)
            events.append(f"data: {json.dumps(flush_obj)}\n\n")
        events.append(event + "\n\n")
        return events, True
    try:
        obj = json.loads(payload)
    except ValueError:
        return [event + "\n\n"], False
    choices = obj.get("choices") or []
    if not choices:
        return [event + "\n\n"], False          # usage-only chunk
    st["meta"] = {k: obj[k] for k in ("id", "created", "model", "object")
                  if k in obj}
    choice = choices[0]
    delta = choice.get("delta") or {}
    content = delta.get("content")

    if choice.get("finish_reason"):
        # Natural end: release the held-back tail into the final chunk (or trim
        # it if the tail itself completes a stop sequence).
        text, hit = scanner.feed(content) if isinstance(content, str) and content \
            else ("", False)
        if hit:
            choice["finish_reason"] = "stop"
        else:
            text += scanner.flush()
        if content is not None or text:
            delta["content"] = text
            choice["delta"] = delta
        _drain_held(st, obj, choice)
        return [f"data: {json.dumps(obj)}\n\n"], False

    if not isinstance(content, str) or not content:
        # Empty-content chunk (role, reasoning, or EOS token carrying metadata):
        # flush any buffered token metadata ahead of this chunk so token order
        # stays exact.
        if _drain_held(st, obj, choice):
            return [f"data: {json.dumps(obj)}\n\n"], False
        return [event + "\n\n"], False
    text, hit = scanner.feed(content)
    events = []
    if text:
        _drain_held(st, obj, choice)
        delta["content"] = text
        choice["delta"] = delta
        events.append(f"data: {json.dumps(obj)}\n\n")
    else:
        _stash_held(st, obj, choice)
    if hit:
        fin_choice = {
            "index": choice.get("index", 0),
            "delta": {},
            "finish_reason": "stop",
        }
        fin = {**st["meta"], "choices": [fin_choice]}
        _drain_held(st, fin, fin_choice)
        events.append(f"data: {json.dumps(fin)}\n\n")
        events.append("data: [DONE]\n\n")
        return events, True
    return events, False


async def _stop_filter_sse(body, stops: list):
    """Wrap a chat-completions SSE body iterator with stop-sequence filtering.
    On a hit: emit the pre-stop text, a ``finish_reason="stop"`` chunk and
    ``[DONE]``, then close the upstream generator (cancelling generation)."""
    from gmlx.gen.generation import StopScanner

    st = {"scanner": StopScanner(stops), "meta": {}}
    pending = ""    # partial SSE event split across upstream yields
    try:
        async for raw in body:
            pending += raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            while "\n\n" in pending:
                event, pending = pending.split("\n\n", 1)
                events, done = _filter_sse_event(event, st)
                for out in events:
                    yield out
                if done:
                    return
        if pending:
            yield pending
        # Upstream ended without a finish_reason chunk (engine error/cancel):
        # release the scanner's held-back tail and any buffered metadata so
        # those tokens are not lost. No [DONE] is synthesized.
        tail = st["scanner"].flush()
        if (tail or _has_held(st)) and st["meta"]:
            import json
            ch = {
                "index": 0,
                "delta": {"content": tail} if tail else {},
                "finish_reason": None,
            }
            obj = {**st["meta"], "choices": [ch]}
            _drain_held(st, obj, ch)
            yield f"data: {json.dumps(obj)}\n\n"
    finally:
        aclose = getattr(body, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:  # noqa: S110 - upstream body may already be closed
                pass


def install_openai_stop_sequences() -> None:
    """Wrap the chat-completions routes so an OpenAI ``stop`` parameter (or a
    profile ``sampling.stop``) is honoured for both stream and non-stream
    responses. ``__signature__`` is copied from the original endpoint so FastAPI
    still parses the body into ChatRequest. Idempotent per route."""
    from starlette.responses import StreamingResponse

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app

    def _make(original):
        async def endpoint(request, http_request):
            stops = _request_stop_sequences(request)
            result = await original(request, http_request)
            if not stops:
                return result
            if isinstance(result, StreamingResponse):
                result.body_iterator = _stop_filter_sse(
                    result.body_iterator, stops)
                return result
            return _trim_chat_response(result, stops)
        return endpoint

    _wrap_post_routes(app, _CHAT_PATHS, _STOP_FLAG, _make)

    # Anthropic dialect: upstream cuts at the stop sequence verbatim, but the
    # Messages API trims the whitespace run preceding a stop hit. Wrap the
    # module helper so a cut also rstrips; no-hit text passes through.
    an = importlib.import_module("gmlx._vendor.mlx_vlm.server.anthropic")
    stock_apply = getattr(an, "_apply_stop_sequences", None)
    if stock_apply is not None and not wrapped_with(stock_apply, _STOP_FLAG):
        def _apply_stop_sequences(text, stop_sequences):
            out, seq = stock_apply(text, stop_sequences)
            if seq is not None:
                out = out.rstrip()
            return out, seq

        _apply_stop_sequences.__dict__[_STOP_FLAG] = True
        setattr(an, "_apply_stop_sequences", _apply_stop_sequences)


def install_vanilla_stream_chunks() -> None:
    """Serialize streaming chat-completion chunks as byte-vanilla OpenAI.

    mlx-vlm emits each ``ChatStreamChunk`` with a plain ``model_dump_json()``, so
    every chunk carries non-standard *null* fields a real OpenAI server omits:
    ``timings: null`` at the top level (plus ``usage``/``logprobs``/``finish_reason``
    and, in the delta, ``reasoning``/``tool_calls``/``tool_call_id``/``name``). The
    ``timings: null`` is actively breaking: Open WebUI's stream relay does
    ``raw_usage.update(chunk.get("timings", {}))`` - a present-but-null key returns
    ``None`` (not the ``{}`` default), so ``{}.update(None)`` raises ``TypeError``,
    the relay's per-line handler swallows it with ``continue``, and *every* content
    chunk is dropped: the assistant message renders blank while tokens are served.

    Fix: make ``ChatStreamChunk.model_dump_json`` default ``exclude_none=True`` so
    streaming chunks drop their null fields. Real values (the final chunk's
    ``usage``/``timings`` dicts, a set ``finish_reason``) are kept; ``choices: []``
    and ``content: ""`` are not ``None`` so they survive. The non-streaming
    ``ChatResponse`` is a different class and is untouched. Idempotent."""
    schemas = importlib.import_module("gmlx._vendor.mlx_vlm.server.schemas")
    chunk_cls = schemas.ChatStreamChunk
    original = chunk_cls.model_dump_json
    if wrapped_with(original, _PATCH_FLAG):
        return

    def model_dump_json(self, **kwargs):
        kwargs.setdefault("exclude_none", True)
        return original(self, **kwargs)

    model_dump_json.__dict__[_PATCH_FLAG] = True
    chunk_cls.model_dump_json = link(model_dump_json, original)

    # Non-stream twin (mlx-vlm >= 0.6.15): GenerationTimings grew optional
    # draft_* fields, so the ChatResponse body carries timings nulls unless
    # they are stripped. Scoped to timings: choices[].logprobs stays null
    # per the OpenAI wire.
    resp_cls = getattr(schemas, "ChatResponse", None)
    if resp_cls is not None and not wrapped_with(resp_cls.model_dump, _PATCH_FLAG):
        original_dump = resp_cls.model_dump

        def model_dump(self, **kwargs):
            d = original_dump(self, **kwargs)
            t = d.get("timings")
            if isinstance(t, dict):
                d["timings"] = {k: v for k, v in t.items() if v is not None}
            return d

        model_dump.__dict__[_PATCH_FLAG] = True
        resp_cls.model_dump = model_dump


# Per-chunk stream timings
# A live client display needs the server's exact cumulative output-token count
# while a reply streams; the OpenAI shape only carries it in the final usage
# chunk, and counting SSE events undercounts whenever one chunk carries several
# tokens (an MTP verify round) or a token's delta is suppressed (thinking
# markers, tool-call markup). The engine's token items do carry exact counts
# (``token_count``), and each passes through ``GenerationMetrics.record_chunk``
# right before its chunk is yielded, so the running total is available at the
# route without touching the upstream generator. This patch mirrors
# llama.cpp's convention: a request with ``timings_per_token: true`` gets a
# ``timings`` object on each streamed content chunk, here with the running
# ``predicted_n``. The count crosses from ``record_chunk`` to the route's SSE
# rewrite through a per-request contextvar cell: the route wrapper sets it in
# the request task, and starlette's response task inherits that context.
# Off by default; without the request field the stream is byte-identical.
_STREAM_TIMINGS_FLAG = "_kq_gguf_stream_timings_patch"

_stream_count_cell: contextvars.ContextVar = contextvars.ContextVar(
    "gmlx_stream_token_count", default=None)


def _count_record_chunk(original):
    def record_chunk(self, chunk):
        original(self, chunk)
        cell = _stream_count_cell.get()
        if cell is None:
            return
        n = getattr(chunk, "generation_tokens", None)
        if n:                       # stream_generate results: cumulative
            cell["n"] = int(n)
        else:                       # engine tokens: per-item count
            cell["n"] += int(getattr(chunk, "token_count", 1) or 1)
    record_chunk.__dict__[_STREAM_TIMINGS_FLAG] = True
    return record_chunk


async def _timings_sse(body, cell):
    """Wrap a chat-completions SSE body iterator: each content chunk gains a
    ``timings`` object carrying the running ``predicted_n``. Usage-only and
    role-only chunks pass through untouched."""
    import json

    pending = ""
    try:
        async for raw in body:
            pending += raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            while "\n\n" in pending:
                event, pending = pending.split("\n\n", 1)
                yield _stamp_timings_event(event, cell, json) + "\n\n"
        if pending:
            yield pending
    finally:
        aclose = getattr(body, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:  # noqa: S110 - upstream body may already be closed
                pass


def _stamp_timings_event(event: str, cell, json) -> str:
    if not event.startswith("data: "):
        return event
    payload = event[len("data: "):]
    if payload.strip() == "[DONE]":
        return event
    try:
        obj = json.loads(payload)
    except ValueError:
        return event
    choices = obj.get("choices") or []
    if not choices:
        return event                            # final usage chunk
    delta = choices[0].get("delta") or {}
    if not (delta.get("content") or delta.get("reasoning")
            or delta.get("tool_calls")):
        return event                            # role-only or empty delta
    obj["timings"] = {"predicted_n": cell["n"]}
    return "data: " + json.dumps(obj)


def install_stream_timings() -> None:
    """Honour ``timings_per_token`` on streamed chat completions: each content
    chunk carries ``timings.predicted_n``, the exact cumulative output-token
    count (MTP verify rounds included). Idempotent per route."""
    from starlette.responses import StreamingResponse

    generation = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    metrics_cls = generation.GenerationMetrics
    if not wrapped_with(metrics_cls.record_chunk, _STREAM_TIMINGS_FLAG):
        metrics_cls.record_chunk = _count_record_chunk(metrics_cls.record_chunk)

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app

    def _make(original):
        async def endpoint(request, http_request):
            want = bool(getattr(request, "timings_per_token", False)) \
                and bool(getattr(request, "stream", False))
            if not want:
                return await original(request, http_request)
            cell = {"n": 0}
            _stream_count_cell.set(cell)
            result = await original(request, http_request)
            if isinstance(result, StreamingResponse):
                result.body_iterator = _timings_sse(result.body_iterator, cell)
            return result
        return endpoint

    _wrap_post_routes(app, _CHAT_PATHS, _STREAM_TIMINGS_FLAG, _make)
