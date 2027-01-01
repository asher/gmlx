"""Hard cap on reasoning ("thinking") tokens for the text generate path.

Thinking models open a reasoning block and reason until they emit a close
marker. Left uncapped the model can spend an unbounded number of tokens
thinking. This module provides an mlx-lm *logits processor* that counts
generated thinking tokens and, once a budget is exceeded, forces the close
sequence so the model proceeds to its answer. From then on the budget is
spent: reopened thinking blocks are closed on the spot (interleaved-thinking
models like MiniMax-M3 reopen legitimately - allowed, just not funded), and
a small EOS floor keeps the turn from ending before any answer exists.

The delimiters are not one fixed spelling. They are resolved per model from
mlx-lm's tokenizer inference, which covers ``<think>`` / ``</think>``,
``<longcat_think>``, and the multi-token channel format ``<|channel>thought`` /
``<channel|>``. A budget of 0 force-closes thinking as soon as it opens, which
is how the over-generation probe disables thinking in an injected critique.

Ported from mlx-vlm's ``ThinkingBudgetCriteria`` (a stopping-criteria callback
in mlx-vlm's own loop); reframed as a logits processor because gmlx's text
path drives generation through ``mlx_lm.generate`` / ``stream_generate``, whose
extension point is ``logits_processors``.

The MTP path has no per-step logits seam, so the ^T finish-thinking key is
served there by :class:`MTPFinishThinking` instead: the owned round loop
commits the forced close sequence directly as fully-accepted verify rounds.
"""

from __future__ import annotations

import copy
import functools
import logging
import os
import signal
import sys

import mlx.core as mx

_log = logging.getLogger(__name__)

# Harmony's analysis pair. Phi-3 also ends turns with <|end|>, so this pair
# is matched by its start tag only, and the single-token vocab probe skips
# it.
_HARMONY_PAIR = ("<|channel|>analysis<|message|>", "<|end|>")
_START_ONLY_PAIRS = (_HARMONY_PAIR,)
# Gemma 4's channel pair. Its start marker is always two tokens, so the
# single-token vocab probe takes the whole encoded start.
_GEMMA_PAIR = ("<|channel>thought", "<channel|>")
# Inkling's thinking block. The model writes the whole start itself.
_INKLING_PAIR = ("<|message_model|><|content_thinking|>", "<|end_message|>")

# Think-tag spellings scanned when the caller relies on the defaults. The
# suffixed pair is Hy3's (every control tag carries ':opensource'; its chat
# template pre-fills the open tag at reasoning_effort low/high); the mm pair
# is MiniMax-M3's. '<think>' cannot false-match inside '<think:opensource>'
# (the '>' differs) or '<mm:think>' (no leading '<'), so the pairs are
# disjoint and scanning all of them is safe.
_THINK_PAIRS = (("<think>", "</think>"),
                ("[THINK]", "[/THINK]"),
                ("<think:opensource>", "</think:opensource>"),
                ("<think:6124c78e>", "</think:6124c78e>"),
                ("<mm:think>", "</mm:think>"),
                # Kimi-K3 XTML sections (multi-token markers; the prompt
                # pre-opens the think section).
                ("<|open|>think<|sep|>", "<|close|>think<|sep|>"),
                # Onyx ATEM (Muse Glimmer, Muse Spark): the reasoning message
                # is addressed to self and ends at <|eom|>. Both literals
                # appear verbatim in the template source. The generation
                # prompt stops one marker short (at "<|start|>assistant"), so
                # the block is not prompt-opened and the model emits the whole
                # header itself.
                ("<|start|>assistant to=self<|message|>", "<|eom|>"),
                # K2 Horizon: one pair per reasoning_effort (high, medium,
                # low). The template names all three and pre-opens the one
                # the effort picks, so the prompt decides the pair.
                ("<ifm|think>", "</ifm|think>"),
                ("<ifm|think_fast>", "</ifm|think_fast>"),
                ("<ifm|think_faster>", "</ifm|think_faster>"),
                # Inkling: "<|end_message|>" closes every block of a turn,
                # and the answer opens with a header of its own.
                _INKLING_PAIR,
                # Gemma 4: a channel named "thought". Neither literal is a
                # substring of Harmony's <|channel|> spellings.
                _GEMMA_PAIR,
                # Harmony (gpt-oss, Beam): the analysis channel. Last, so a
                # real pair keeps priority. The family markers carry the full
                # "<|start|>assistant..." header.
                _HARMONY_PAIR)

# Other close tags a model ends a pair's block with. The K2 Horizon 7B ends
# its medium and low blocks with </ifm|think>; MoVA uses each pair's own
# tag. A close is detected on either, and a forced close writes the pair's
# own tag.
_END_ALIASES = {
    "</ifm|think_fast>": ("</ifm|think>",),
    "</ifm|think_faster>": ("</ifm|think>",),
}


def end_aliases(end_tag) -> tuple:
    """The other close tags that end ``end_tag``'s block."""
    return _END_ALIASES.get(end_tag, ()) if isinstance(end_tag, str) else ()


def normalize_end_aliases(text, end_tag):
    """``text`` with each alias close of ``end_tag`` spelled as ``end_tag``."""
    if not isinstance(text, str):
        return text
    for alias in end_aliases(end_tag):
        text = text.replace(alias, end_tag)
    return text


# Text that also ends a harmony analysis body, as in llama.cpp's harmony
# parsers: a new message header with no <|end|> first, and <|constrain|>.
# These end a block for the budget only, and only while it is open. They
# never rewrite text and never count as stray closes. Inside a header,
# <|constrain|> is the tool-call constraint, and a header is never inside
# an open block.
_SOFT_CLOSES = {
    _HARMONY_PAIR[0]: ("<|start|>assistant", "<|constrain|>"),
}


def soft_end_seqs(tokenizer, start_seq) -> tuple:
    """Token ids of the budget-only closes of the block ``start_seq`` opens."""
    if not start_seq:
        return ()
    try:
        text = tokenizer.decode(list(start_seq))
    except Exception:  # noqa: BLE001 - undecodable: no soft closes
        return ()
    for key, closes in _SOFT_CLOSES.items():
        if key in text:
            return tuple(s for s in (marker_ids(tokenizer, c) for c in closes)
                         if s)
    return ()


# Harmony answers on the final channel. When the request declares no tools,
# a forced close also opens that channel: after a cut analysis block, Beam
# otherwise calls a bash tool that was never declared. Kimi K3 answers in
# its response section, which the answer gate waits for.
_ANSWER_STEER = {
    _HARMONY_PAIR[0]: "<|start|>assistant<|channel|>final<|message|>",
    "<|open|>think<|sep|>": "<|open|>response<|sep|>",
    _INKLING_PAIR[0]: "<|message_model|><|content_text|>",
}


def answer_steer_ids(tokenizer, start_seq) -> list:
    """Token ids a forced close of the block ``start_seq`` opens adds to
    lead into the answer, or [] for formats with no answer header."""
    if not start_seq:
        return []
    try:
        text = tokenizer.decode(list(start_seq))
    except Exception:  # noqa: BLE001 - undecodable: no steer
        return []
    for key, header in _ANSWER_STEER.items():
        if key in text:
            return list(marker_ids(tokenizer, header))
    return []


def _report_stand_down(forced_closes: int) -> None:
    print(f"[thinking] budget stood down after {forced_closes} forced closes",
          file=sys.stderr, flush=True)


# A criteria's resume slot when no rewind filled it. An owed None means the
# replay owes no id and its first token is the model's.
_NO_RESUME = object()


def alias_end_seqs(tokenizer, end_seq) -> tuple:
    """Token ids of each alias close of the pair ``end_seq`` closes."""
    if not end_seq:
        return ()
    try:
        text = tokenizer.decode(list(end_seq))
    except Exception:  # noqa: BLE001 - undecodable: no aliases
        return ()
    return tuple(s for s in (marker_ids(tokenizer, a)
                             for a in end_aliases(text)) if s)

# Forced into the thinking block ahead of the first budget-triggered close.
# The model must see itself DECIDE to answer: a bare close tag cuts the
# thought mid-sentence, and the unresolved reasoning tends to resume untagged
# inside the answer (endless self-review). First person, decisive, final.
_BUDGET_WRAP_PHRASE = (
    "\n\nI've hit my thinking budget, so I'll stop reasoning here and "
    "write the complete final answer now.\n"
)
# the phrase a client finds at the end of a trace the budget cut
BUDGET_WRAP_PHRASE = _BUDGET_WRAP_PHRASE

# Forced when the user presses ^T (finish thinking now) - same rationale,
# but the model should see the user's request, not a phantom budget.
_SKIP_WRAP_PHRASE = (
    "\n\nI've been asked to wrap up, so I'll stop reasoning here and "
    "write the complete final answer now.\n"
)


@functools.lru_cache(maxsize=32)
def _think_pairs_cached(template: str) -> tuple[tuple[str, str], ...]:
    pairs = [p for p in _THINK_PAIRS if p[0] in template
             or (p[1] in template and p not in _START_ONLY_PAIRS)]
    # Kimi-K3 builds its markers by macro concatenation ('<|open|>' + tag +
    # '<|sep|>'), so the literal pair never appears in the template source;
    # detect the macro call on the 'think' tag instead. An MLX-format K3
    # processor renders in Python and carries only a sentinel.
    if not pairs and (template == _K3_NATIVE_RENDERER or (
            "<|open|>" in template and "open_tag('think" in template)):
        pairs = [("<|open|>think<|sep|>", "<|close|>think<|sep|>")]
    # Hy4-flash writes each marker as a format of its tag suffix, so the
    # literal pair is not in the template source either.
    if not pairs and all(s in template for s in _HY4_FORMAT_MARKS):
        pairs = [("<think:6124c78e>", "</think:6124c78e>")]
    return tuple(pairs)


def think_pairs_in(template) -> list:
    """Every ``_THINK_PAIRS`` spelling ``template`` names, in table order.
    Most templates name one; K2 Horizon names one per reasoning effort."""
    if not isinstance(template, str) or not template:
        return []
    return list(_think_pairs_cached(template))


_HY4_FORMAT_MARKS = ("HYTK = ':6124c78e'", "'<think{}>'.format(HYTK)",
                     "'</think{}>'.format(HYTK)")


# The chat_template of mlx-vlm's KimiK3Processor.
_K3_NATIVE_RENDERER = "<kimi-k3-native-python-chat-renderer>"


def template_think_pairs(tokenizer) -> list:
    """:func:`think_pairs_in` for the tokenizer's chat template."""
    return think_pairs_in(getattr(tokenizer, "chat_template", None))


def _template_think_pair(tokenizer):
    """The ``_THINK_PAIRS`` spelling the model's chat template actually uses,
    or None. The template is authoritative over vocab probing: a vocab can
    carry legacy ``</think>`` entries while the template thinks in another
    spelling (MiniMax-M3 ships both ``</think>`` and ``</mm:think>`` as real
    single tokens but only ever emits the latter), and probing then resolves
    - and forces - a tag the model treats as ordinary text. A template that
    names several pairs gives the first; :func:`prompt_think_pair` picks the
    one a rendered prompt opens."""
    pairs = template_think_pairs(tokenizer)
    return pairs[0] if pairs else None


def open_think_pair(text, pairs):
    """The pair in ``pairs`` whose block ``text`` ends inside (its last start
    marker not yet closed by a later end marker), or None."""
    if not isinstance(text, str):
        return None
    for start, end in pairs:
        i = text.rfind(start)
        if i != -1 and i > text.rfind(end):
            return (start, end)
    return None


def vlm_budget_kwargs(budget, start, end, processor, prompt=None) -> dict:
    """The thinking kwargs for mlx-vlm's ``generate`` / ``stream_generate``.
    Its budget criteria acts only with ``enable_thinking`` and watches
    ``<think>`` by default. With a budget: the given markers, else the chat
    template's pair (the one ``prompt`` opens, else the first), and
    ``enable_thinking=True``, so an explicit budget holds whatever the
    template's switch says, as on the text path and serve. A template with
    no known pair leaves the criteria unarmed."""
    if budget is not None and not (start or end):
        tok = getattr(processor, "tokenizer", processor)
        pairs = think_pairs_in(getattr(processor, "chat_template", None)
                               or getattr(tok, "chat_template", None))
        if pairs:
            start, end = open_think_pair(prompt, pairs) or pairs[0]
    out = {}
    if budget is not None and (start or end):
        out["enable_thinking"] = True
    if start:
        out["thinking_start_token"] = start
    if end:
        out["thinking_end_token"] = end
    return out


def prompt_think_pair(prompt, tokenizer):
    """The template pair a rendered ``prompt`` ends inside, or None.
    ``prompt`` is the rendered text or its token ids, whose tail is decoded.
    With K2 Horizon this is the pair the request's reasoning effort chose."""
    pairs = template_think_pairs(tokenizer)
    if not pairs or prompt is None:
        return None
    if not isinstance(prompt, str):
        try:
            ids = prompt.tolist() if hasattr(prompt, "tolist") else list(prompt)
            while ids and isinstance(ids[0], list):
                ids = ids[-1]
            prompt = tokenizer.decode([int(t) for t in ids[-64:]])
        except Exception:  # noqa: BLE001 - no decodable tail: no pair
            return None
    return open_think_pair(prompt, pairs)


def prompt_open_think_tag(prompt, start_token: str | None = None,
                          end_token: str | None = None, tokenizer=None):
    """The start marker of the thinking block a rendered ``prompt`` ends
    inside (its last start marker not yet closed by a later end marker), or
    None when the prompt is closed. The returned spelling is the model's own,
    so a raw printer can echo it to make the stream well-formed.

    A full configured pair (``start_token`` and ``end_token``, from a family
    card or the user's config) names the tags this model really emits, so it
    wins over the tokenizer probe below."""
    if not isinstance(prompt, str):
        return None
    if start_token and end_token:
        pairs = [(start_token, end_token)]
    else:
        pairs = [(start_token or "<think>", end_token or "</think>")]
        if tokenizer is not None:
            tpairs = template_think_pairs(tokenizer)
            s = getattr(tokenizer, "think_start", None)
            e = getattr(tokenizer, "think_end", None)
            if tpairs:
                pairs = tpairs
            elif s and e:
                pairs = [(s, e)]
    if pairs == [("<think>", "</think>")]:
        pairs = list(_THINK_PAIRS)
    pair = open_think_pair(prompt, pairs)
    return pair[0] if pair else None


def prompt_opens_thinking(prompt, start_token: str | None = None,
                          end_token: str | None = None, tokenizer=None) -> bool:
    """Whether the rendered ``prompt`` ends inside an open thinking block.

    This is the right signal for seeding the budget processor's in-thinking state.
    A pre-fill model (GLM-style) opens the block in the prompt, so counting must
    start immediately; a generate model (Qwen3-style) leaves the prompt closed and
    emits the start marker itself, which the processor then detects. Keying off
    this instead of ``enable_thinking`` honors an explicit budget regardless of the
    flag (the flag only shapes the prompt, via the template). Pass ``tokenizer`` to
    use the model's detected markers instead of the defaults; with the defaults,
    every known think-tag spelling (``_THINK_PAIRS``) is scanned. A configured
    ``start_token``/``end_token`` pair wins over both."""
    return prompt_open_think_tag(
        prompt, start_token=start_token, end_token=end_token, tokenizer=tokenizer
    ) is not None


def prompt_opens_thinking_any(
    prompt,
    prompt_ids=None,
    start_token: str | None = None,
    end_token: str | None = None,
    tokenizer=None,
) -> bool:
    """Like :func:`prompt_opens_thinking`, also supporting pre-tokenized
    ``prompt_ids`` (1D/2D list, numpy array, or MLX array) of arbitrary length."""
    if isinstance(prompt, str):
        return prompt_opens_thinking(
            prompt, start_token, end_token, tokenizer=tokenizer
        )
    toks = _flat_ids(prompt_ids if prompt_ids is not None else prompt)
    if not toks or tokenizer is None:
        return False
    try:
        start_seq, end_seq = _thinking_token_seqs(
            tokenizer, start_token, end_token, toks
        )
    except Exception:  # noqa: BLE001 - best-effort marker probe
        return False
    if not start_seq or not end_seq:
        return False
    end_seqs = (tuple(end_seq),) + alias_end_seqs(tokenizer, end_seq)
    last_start = rfind_seq(toks, list(start_seq))
    if last_start < 0:
        return False
    rest = toks[last_start + len(start_seq):]
    return not any(s and rfind_seq(rest, list(s)) >= 0 for s in end_seqs)


def _opens_marker(tail, seq) -> bool:
    """Whether ``tail`` ends partway into the multi-token marker ``seq``.
    The leading pieces of a start marker (ATEM's ``<|start|>assistant``)
    are not answer tokens yet."""
    if not seq or len(seq) < 2:
        return False
    tail = [int(t) for t in tail]
    return any(tail[-j:] == list(seq[:j]) for j in range(1, len(seq)))


def _encode_ids(tokenizer, text: str):
    try:
        return tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        return tokenizer.encode(text)


def marker_ids(tokenizer, text) -> tuple:
    """Every token id of a marker. mlx-vlm keeps only the last one, which
    for ATEM's ``<|start|>assistant to=self<|message|>`` is the
    ``<|message|>`` that opens every message, answer and commentary too."""
    if not text:
        return ()
    return tuple(int(t) for t in _encode_ids(tokenizer, text))


def ends_with_seq(tail, seq) -> bool:
    return bool(seq) and len(tail) >= len(seq) and tail[-len(seq):] == list(seq)


def rfind_seq(toks, seq) -> int:
    """Start index of the last occurrence of ``seq`` in ``toks``, or -1."""
    k = len(seq)
    if not k:
        return -1
    last, head = seq[-1], list(seq)
    for i in range(len(toks) - 1, k - 2, -1):
        if toks[i] == last and toks[i - k + 1:i + 1] == head:
            return i - k + 1
    return -1


def prompt_opens_block(toks, start_seq, end_seq) -> bool:
    """Whether the token list ``toks`` ends inside a block: its last start
    marker comes after its last end marker. Markers match on all their
    tokens."""
    last_start = rfind_seq(toks, start_seq)
    return last_start >= 0 and last_start > rfind_seq(toks, end_seq)


def _flat_ids(ids) -> list:
    if ids is None:
        return []
    flat = ids.flatten() if hasattr(ids, "flatten") else ids
    raw = flat.tolist() if hasattr(flat, "tolist") else flat
    out: list[int] = []
    for item in raw:
        if isinstance(item, (list, tuple)):
            out.extend(int(t) for t in item)
        else:
            out.append(int(item))
    return out


def prompt_reasoning_tokens(ids, start_seq, end_seqs) -> int:
    """The number of ``ids`` after the last start marker when ``ids`` ends
    inside an open block, else 0. ``end_seqs`` holds every end marker that
    closes the block. Markers match on all their tokens. The thinking budget
    counts these prompt tokens, as llama.cpp counts the generation prompt."""
    if not start_seq:
        return 0
    toks = _flat_ids(ids)
    start = rfind_seq(toks, list(start_seq))
    if start < 0:
        return 0
    rest = toks[start + len(start_seq):]
    if any(s and rfind_seq(rest, list(s)) >= 0 for s in end_seqs):
        return 0
    return len(rest)


def budget_message_ids(tokenizer, message) -> tuple | None:
    """The token ids of a thinking-budget message, or None for no message.
    No BOS, and special tokens in the text are parsed, as llama-server
    tokenizes ``reasoning_budget_message``."""
    if message is None:
        return None
    return tuple(int(t) for t in _encode_ids(tokenizer, message)) if message else ()


def prompt_tail_ids(input_ids, n: int = 16) -> list:
    """The last ``n`` token ids of ``input_ids`` (an array or a list) as a
    list. ``n`` is longer than any thinking marker."""
    if input_ids is None:
        return []
    flat = input_ids.flatten() if hasattr(input_ids, "flatten") else input_ids
    tail = flat[-n:]
    return [int(t) for t in (tail.tolist() if hasattr(tail, "tolist") else tail)]


@functools.cache
def seq_thinking_budget_criteria_cls():
    """Subclass of mlx-vlm's ``ThinkingBudgetCriteria`` that matches each
    marker on all of its tokens. A marker that spans several tokens opens or
    closes a block only when the whole sequence arrives, and the forced
    close emits the whole end marker. ``prompt_ids`` gives the prompt's last
    tokens, so a start marker the generation prompt begins (ATEM's prompt
    ends ``<|start|>assistant``) completes on the generated rest.
    ``prompt_open_thinking`` is the in-thinking state at the start, kept
    apart from the stock ``enable_thinking`` gates. ``reasoning_ids`` (the
    whole prompt) seeds the count with the prompt's tokens after its last
    start marker. A budget of N lets N thinking tokens through, and 0
    closes at the start marker. ``message`` is forced ahead of the end
    marker on the first close, in place of the newline. A forced run always
    runs to its end. Built lazily so importing this module never imports
    mlx-vlm."""
    from gmlx._vendor.mlx_vlm.utils import ThinkingBudgetCriteria

    class SeqThinkingBudgetCriteria(ThinkingBudgetCriteria):
        def __init__(self, tokenizer, thinking_budget,
                     thinking_end_token="</think>", thinking_start_token=None,
                     *, prompt_open_thinking=False, prompt_ids=None,
                     tools=False, message=None, reasoning_ids=None, **kw):
            super().__init__(tokenizer, thinking_budget,
                             thinking_end_token=thinking_end_token,
                             thinking_start_token=thinking_start_token, **kw)
            self._start_seq = marker_ids(tokenizer, thinking_start_token)
            self._end_seq = marker_ids(tokenizer, thinking_end_token)
            self._end_seqs = (self._end_seq,) + tuple(
                s for s in (marker_ids(tokenizer, a)
                            for a in end_aliases(thinking_end_token)) if s)
            self._soft_end_seqs = soft_end_seqs(tokenizer, self._start_seq)
            self._reclose = self._forced_sequence[:-1] + list(self._end_seq)
            message_ids = budget_message_ids(tokenizer, message)
            self._first_close = (self._reclose if message_ids is None
                                 else list(message_ids) + list(self._end_seq))
            self._forced_sequence = self._first_close
            self._force_left = 0
            # Fed after the close lands, as our own tokens.
            self._steer = ([] if tools
                           else answer_steer_ids(tokenizer, self._start_seq))
            self._steer_left: list[int] = []
            self._steering = False
            self._tail_max = max(len(self._start_seq),
                                 *(len(s) for s in self._end_seqs),
                                 *(len(s) for s in self._soft_end_seqs))
            keep = self._tail_max - 1
            self._prompt_tail = ([int(t) for t in prompt_ids[-keep:]]
                                 if prompt_ids is not None and keep else [])
            self._tail = list(self._prompt_tail)
            self._prompt_open = bool(prompt_open_thinking)
            self.in_thinking = self._prompt_open
            self._count_seed = (prompt_reasoning_tokens(
                reasoning_ids, self._start_seq, self._end_seqs)
                if self._prompt_open and reasoning_ids is not None else 0)
            self.thinking_token_count = self._count_seed
            self._first_asked = False
            self._resume = _NO_RESUME
            self._replaying = False
            self._reset_stand_down()

        def _reset_stand_down(self):
            # As in ThinkingBudgetProcessor: three forced closes with no
            # answer token between them stand the budget down.
            self.done = False
            self._spent = False
            self._answer_pending = False
            self._strikes = 0
            self._forced_closes = 0

        def reset_thinking_state(self):
            super().reset_thinking_state()
            self.in_thinking = self._prompt_open
            self.thinking_token_count = self._count_seed
            self._forced_sequence = self._first_close
            self._force_left = 0
            self._tail = list(self._prompt_tail)
            self._steer_left = []
            self._steering = False
            self._first_asked = False
            self._resume = _NO_RESUME
            self._reset_stand_down()

        def rewind(self, delivered):
            """Rebuild the state a requeued row had after ``delivered``, the
            tokens the client got, by replaying them. The id the criteria
            handed out after the last of them is owed: the replay's first
            token asks for it once."""
            self._replaying = True
            try:
                self.reset_thinking_state()
                self.forced_token_id = None
                # The class method: an instance wrapper routes elsewhere.
                owed = type(self).first_forced_token_id(self)
                for tok in delivered:
                    owed = self(int(tok))
            finally:
                self._replaying = False
            self._resume = owed
            self._first_asked = False
            self.forced_token_id = None

        def closing(self) -> bool:
            """An id is handed out and has not come back yet."""
            return bool(self._force_left or self._steering)

        def first_forced_token_id(self, speculative=False):
            """The id that replaces the first generated token, asked once
            before it is sampled, or None. A block the prompt opens with
            its budget already spent starts the close there, so no model
            token gets in first. A speculative batch never reads this
            criteria, so it forces nothing. After a rewind, the owed id."""
            if speculative or self._first_asked:
                return None
            self._first_asked = True
            if self._resume is not _NO_RESUME:
                owed, self._resume = self._resume, _NO_RESUME
                return owed
            if (not self.enable_thinking or not self.in_thinking or self.done
                    or self._force_left or self._steering
                    or self.thinking_budget is None
                    or self.thinking_token_count < self.thinking_budget):
                return None
            forced = self._start_forcing()
            self.forced_token_id = None
            return forced

        def _strike(self):
            self._strikes += 1
            if self._strikes >= 3:
                self.done = True
                self.budget_exceeded = False
                if not self._replaying:
                    _report_stand_down(self._forced_closes)

        def _steer_next(self):
            if not self._steer_left:
                self._steering = False
                self.forced_token_id = None
                return None
            forced = self._steer_left.pop(0)
            self.forced_token_id = forced
            return forced

        def _force_next(self):
            forced = self._forced_sequence[self._forced_index]
            self._forced_index += 1
            self.forced_token_id = forced
            return forced

        def __call__(self, token_id):
            self._tail.append(int(token_id))
            del self._tail[:-self._tail_max]
            if self._steering:
                return self._steer_next()
            if self._force_left:
                # Our own forced token came back. The run goes to its end,
                # whatever markers its tokens spell.
                self._force_left -= 1
                if self._force_left:
                    return self._force_next()
                return self._land()
            if self.done:
                self.forced_token_id = None
                return None
            if self.enable_thinking and ends_with_seq(self._tail, self._start_seq):
                self.in_thinking = True
                if self.thinking_token_count >= self.thinking_budget:
                    return self._start_forcing()
                return None
            if any(ends_with_seq(self._tail, s) for s in self._end_seqs):
                # Also a commentary <|eom|> outside reasoning, where it
                # changes nothing.
                self.in_thinking = False
                self.budget_exceeded = False
                self._forced_index = 0
                if self._spent and self._answer_pending:
                    self._strike()  # stray close with no answer between
                return None
            if self.in_thinking and not self.budget_exceeded and any(
                    ends_with_seq(self._tail, s) for s in self._soft_end_seqs):
                self.in_thinking = False
                return None
            if (not self.in_thinking and self._answer_pending
                    and not _opens_marker(self._tail, self._start_seq)):
                self._answer_pending = False
                self._strikes = 0
            if self.in_thinking:
                self.thinking_token_count += 1
                if self.thinking_token_count >= self.thinking_budget:
                    return self._start_forcing()
            self.forced_token_id = None
            return None

        def _start_forcing(self):
            # Once spent, a reopened block gets the bare close.
            self.budget_exceeded = True
            self._forced_sequence = (self._reclose if self._spent
                                     else self._first_close)
            self._forced_index = 0
            if not self._forced_sequence:
                return self._land()
            self._force_left = len(self._forced_sequence)
            return self._force_next()

        def _land(self):
            """The last forced token came back: the block is closed."""
            self.in_thinking = False
            self.budget_exceeded = False
            self._forced_index = 0
            self.forced_token_id = None
            self._forced_closes += 1
            self._spent = True
            if self._answer_pending:
                self._strike()
            self._answer_pending = True
            if self._steer:
                self._steering = True
                self._steer_left = list(self._steer)
                return self._steer_next()
            return None

    return SeqThinkingBudgetCriteria


# The final-answer headers of formats whose answer opens with a header of
# its own, keyed by the reasoning start marker. ATEM's reasoning closes on
# <|eom|>, which also closes commentary and tool calls, and the answer text
# starts only after "<|start|>assistant to=user<|message|>". The recipient
# is optional, as in llama.cpp's Muse parsers.
# Harmony's answer is the final channel, with the JSON-constrained variant
# llama.cpp's response-format rule accepts. Kimi K3 writes its response
# section opener after the think section; with thinking off the prompt ends
# with it.
_ANSWER_HEADERS = {
    "<|start|>assistant to=self<|message|>": (
        "<|start|>assistant to=user<|message|>",
        "<|start|>assistant<|message|>"),
    "<|start|>assistant<|channel|>analysis<|message|>": (
        "<|channel|>final<|message|>",
        "<|channel|>final <|constrain|>json<|message|>"),
    "<|open|>think<|sep|>": ("<|open|>response<|sep|>",),
    _INKLING_PAIR[0]: ("<|message_model|><|content_text|>",),
}
# Harmony's template pair, which a request with no family markers resolves.
_ANSWER_HEADERS[_HARMONY_PAIR[0]] = _ANSWER_HEADERS[
    "<|start|>assistant<|channel|>analysis<|message|>"]


def answer_opener_seqs(tokenizer, start_token, end_token) -> tuple:
    """The token sequences after which the final answer starts: the
    format's answer headers, else the whole end marker."""
    texts = _ANSWER_HEADERS.get(start_token or "") or (end_token,)
    return tuple(s for s in (marker_ids(tokenizer, t) for t in texts) if s)


def has_answer_header(start_token) -> bool:
    """Whether the answer of this marker format opens with its own header,
    so a grammar must wait for it in every request, thinking or not."""
    return (start_token or "") in _ANSWER_HEADERS


def processor_template(processor) -> str:
    """The chat template text ``processor`` renders with, or ""."""
    for obj in (processor, getattr(processor, "tokenizer", None)):
        t = getattr(obj, "chat_template", None)
        if isinstance(t, str) and t:
            return t
    return ""


def _prompt_text(prompt, tokenizer):
    """``prompt`` as text: the rendered text as is, or its ids decoded."""
    if prompt is None or isinstance(prompt, str):
        return prompt
    if tokenizer is None:
        return None
    try:
        return tokenizer.decode(_flat_ids(prompt))
    except Exception:  # noqa: BLE001 - undecodable: no prompt state
        return None


def _processor_think_pair(processor):
    """The ``think_start`` / ``think_end`` that ``processor`` carries: the
    text processor forwards them to the loader's mlx-lm wrapper."""
    try:
        s = getattr(processor, "think_start", None)
        e = getattr(processor, "think_end", None)
    except Exception:  # noqa: BLE001 - an odd processor: no pair
        return None
    if isinstance(s, str) and s and isinstance(e, str) and e:
        return (s, e)
    return None


def _single_token_pair(tokenizer):
    """The text of the first ``_THINK_PAIRS`` pair whose end marker is one
    token of the vocab. The start is None when it is not one token, except
    for Gemma's two-token start."""
    for start_tag, end_tag in _THINK_PAIRS:
        if (start_tag, end_tag) in _START_ONLY_PAIRS:
            continue
        if _single_token_id(tokenizer, end_tag) is None:
            continue
        if ((start_tag, end_tag) == _GEMMA_PAIR
                or _single_token_id(tokenizer, start_tag) is not None):
            return (start_tag, end_tag)
        return (None, end_tag)
    return None


OPEN, CLOSED, PLAIN = "open", "closed", "plain"


def think_prompt_state(text, start, end):
    """Where a rendered prompt ``text`` leaves the reply: "open" (inside a
    block: its last start marker comes after its last end marker),
    "closed" (it ends with an end marker, maybe after whitespace) or
    "plain". None with no text or no end marker. The state is read on
    text: a vocab can encode a marker inside a prompt with other pieces
    than the marker alone."""
    if not isinstance(text, str) or not end:
        return None
    ends = (end,) + end_aliases(end)
    last_end = max(text.rfind(e) for e in ends)
    if start:
        i = text.rfind(start)
        if i != -1 and i > last_end:
            return OPEN
    if text.rstrip().endswith(ends):
        return CLOSED
    return PLAIN


class ThinkMarkers:
    """A request's think markers, resolved once for every reader: the
    budget, the structured-output gate, the reasoning split and the retire
    mirror. Never written back to the request's ``thinking_start_token`` /
    ``thinking_end_token``, so usage counts and the template kwargs see
    what the request sent. A value never changes after it is built, so
    readers on other threads see one pair.

    ``start`` / ``end`` are the marker text, or None. ``partial`` is True
    when the request configured one marker only: each reader then keeps
    its own default for the missing side. ``state`` is the prompt state of
    :func:`think_prompt_state`."""

    def __init__(self, start=None, end=None, *, partial=False, prompt=None):
        self.start = start
        self.end = end
        self.partial = bool(partial)
        self._text = prompt if isinstance(prompt, str) else None
        self.state = think_prompt_state(self._text, start, end)
        self._vocab = None
        self._seqs = (None, None)

    @property
    def pair(self):
        """``(start, end)`` when both resolved, else None."""
        if self.start and self.end and not self.partial:
            return (self.start, self.end)
        return None

    def on_vocab(self, tokenizer) -> ThinkMarkers:
        """These markers with their ids on ``tokenizer``. With no text pair
        the single-token vocab probe runs, and a pair it finds comes back
        as a new value. The engine readers (the budget and the gate) take
        it; the reasoning split and the retire mirror keep the pair of the
        render. Computed once; call it where the request may use the
        tokenizer (under the server's tokenizer lock)."""
        if self._vocab is None:
            self._vocab = self._probe(tokenizer)
        return self._vocab

    def seqs(self, tokenizer) -> tuple:
        """``(start_seq, end_seq)`` of :meth:`on_vocab`."""
        return self.on_vocab(tokenizer)._seqs

    def _probe(self, tokenizer) -> ThinkMarkers:
        found, seqs = self, (None, None)
        try:
            if self.end and not self.partial:
                seqs = _tag_pair_seqs(tokenizer, self.start, self.end) or seqs
            elif not self.partial:
                pair = _single_token_pair(tokenizer)
                if pair is not None:
                    found = ThinkMarkers(*pair, prompt=self._text)
                    seqs = (marker_ids(tokenizer, pair[0]) or None,
                            marker_ids(tokenizer, pair[1]) or None)
        except Exception as exc:  # noqa: BLE001 - a tokenizer that cannot encode
            _log.warning("think markers %r, %r do not encode: %s; the "
                         "structured-output gate and the budget run without "
                         "them", self.start, self.end, exc)
            found, seqs = self, (None, None)
        found._seqs, found._vocab = seqs, found
        return found


def resolve_think_markers(start_token, end_token, processor, prompt=None,
                          tokenizer=None) -> ThinkMarkers:
    """The think markers of a request: the configured pair, else the chat
    template's pair that ``prompt`` opens, else its first, else the
    ``think_start`` / ``think_end`` that ``processor`` carries. One
    configured marker gives a partial result. ``prompt`` is the rendered
    text, or its ids, which ``tokenizer`` decodes. There is no ``<think>``
    fallback: each caller keeps its own."""
    text = _prompt_text(prompt, tokenizer)
    if start_token and end_token:
        return ThinkMarkers(start_token, end_token, prompt=text)
    if start_token or end_token:
        return ThinkMarkers(start_token, end_token, partial=True, prompt=text)
    pairs = think_pairs_in(processor_template(processor))
    if pairs:
        pair = open_think_pair(text, pairs) or pairs[0]
    else:
        pair = _processor_think_pair(processor) or (None, None)
    return ThinkMarkers(*pair, prompt=text)


def _prompt_key(prompt):
    if prompt is None or isinstance(prompt, str):
        return prompt
    n = getattr(prompt, "size", None)
    return (int(n) if n is not None else len(prompt),
            tuple(prompt_tail_ids(prompt)))


def request_think_markers(args, processor, prompt=None,
                          tokenizer=None) -> ThinkMarkers:
    """The request's :class:`ThinkMarkers`: the value the render seam keeps
    on ``args``, else resolved from ``prompt`` (a raw completion has no
    render). The second decodes the prompt, so it is kept apart on
    ``args``, keyed by the prompt, and the request's later readers take
    it."""
    found = getattr(args, "_kq_think", None)
    if isinstance(found, ThinkMarkers):
        return found
    key = _prompt_key(prompt)
    kept = getattr(args, "_kq_think_prompt", None)
    if kept is not None and kept[0] == key:
        return kept[1]
    found = resolve_think_markers(
        getattr(args, "thinking_start_token", None),
        getattr(args, "thinking_end_token", None),
        processor, prompt, tokenizer)
    try:
        args._kq_think_prompt = (key, found)
    except AttributeError:
        pass
    return found


BARE, MAYBE, WAIT, HEADER = "bare", "maybe", "wait", "header"


def answer_gate_kind(markers, start_seq, end_seq, *, thinking_off=False,
                     continues_content=False) -> str:
    """How a ``response_format`` grammar or XTC waits for the answer of a
    request with ``markers`` (not partial): "header" (until the format's
    answer header), "wait" (the prompt opens a block: until its end
    marker), "maybe" (the reply may open a block: the first step also
    allows the start marker) or "bare" (from the first token).
    ``thinking_off`` is a request that turned thinking off at the top
    level, and ``continues_content`` a request that continues the content
    of its final assistant message."""
    if has_answer_header(markers.start):
        return HEADER
    if not end_seq:
        return BARE
    if markers.state == OPEN:
        return WAIT
    if markers.state == CLOSED or continues_content:
        return BARE
    if start_seq and not thinking_off:
        return MAYBE
    return BARE


class AnswerGate:
    """Finds where the final answer starts in a token stream, so a grammar
    constrains the answer only. The answer starts on the token after any
    sequence in ``seqs``, matched on all its tokens. ``tail`` holds the
    last tokens seen, so an opener that the prompt begins completes on
    generated tokens."""

    def __init__(self, seqs, tail=()):
        self.seqs = tuple(tuple(int(t) for t in s) for s in seqs if s)
        self.keep = max((len(s) for s in self.seqs), default=1)
        self.tail = [int(t) for t in tail][-self.keep:]

    def restart(self, tail=()) -> AnswerGate:
        """A fresh gate on the same openers, seeded with ``tail``."""
        return AnswerGate(self.seqs, tail)

    def opened(self) -> bool:
        """Whether the tokens seen end with an opener."""
        return any(ends_with_seq(self.tail, s) for s in self.seqs)

    def feed(self, tok) -> bool:
        """Take one token. True when it completes an opener."""
        self.tail.append(int(tok))
        del self.tail[:-self.keep]
        return self.opened()

    def advance(self, tokens) -> int | None:
        """Take ``tokens``. The index of the first one that completes an
        opener, or None."""
        hit = None
        for j, t in enumerate(tokens):
            if self.feed(t) and hit is None:
                hit = j
        return hit

    def find(self, tokens) -> int | None:
        """As ``advance``, without changing the gate."""
        return self.restart(self.tail).advance(tokens)


def _last_token_id(tokenizer, text: str):
    """Resolve ``text`` to a single token id (its last, matching mlx-vlm)."""
    ids = _encode_ids(tokenizer, text)
    return int(ids[-1]) if ids is not None and len(ids) else None


def _single_token_id(tokenizer, text: str):
    """``text``'s id when it encodes to exactly one token (i.e. it is a real
    entry in the model's vocab, not a spelling split into BPE pieces)."""
    ids = _encode_ids(tokenizer, text)
    return int(ids[0]) if ids is not None and len(ids) == 1 else None


def _tag_pair_seqs(tokenizer, start_tag, end_tag):
    """``(start_seq, end_seq)`` for a known marker spelling, or None when the
    end tag does not encode at all (the caller then keeps probing). Each tag
    keeps its whole encoding, so a start marker that spans several tokens
    (ATEM's ``<|start|>assistant to=self<|message|>`` is five) still opens
    a block when its end marker is one token. ``start_tag`` may be None,
    which yields a None start_seq."""
    if not end_tag:
        return None
    end_ids = _encode_ids(tokenizer, end_tag)
    if not end_ids:
        return None
    start_ids = _encode_ids(tokenizer, start_tag) if start_tag else None
    return (tuple(int(t) for t in start_ids) if start_ids else None,
            tuple(int(t) for t in end_ids))


def _single_token_pair_seqs(tokenizer):
    """``(start_seq, end_seq)`` of :func:`_single_token_pair`, or None."""
    pair = _single_token_pair(tokenizer)
    if pair is None:
        return None
    return (marker_ids(tokenizer, pair[0]) or None,
            marker_ids(tokenizer, pair[1]))


def _thinking_token_seqs(tokenizer, start_token=None, end_token=None,
                         prompt=None):
    """``(start_seq, end_seq)`` token-id tuples for the model's thinking
    delimiters, from mlx-lm's ``TokenizerWrapper`` inference (covers ``<think>``,
    ``<longcat_think>``, and the ``<|channel>thought`` / ``<channel|>`` channel
    format). Bare tokenizers without the wrapper API are probed against every
    ``_THINK_PAIRS`` spelling: a pair whose tags are real single vocab tokens is
    the model's convention. The historic last-BPE-piece ``</think>`` probe stays
    as the final fallback -- it must not run first, because on a suffixed-tag
    model it resolves ``</think>`` to its trailing ``'>'`` piece, which then
    (dis)arms the processor on every ``>`` the model emits. ``end_seq`` is
    ``None`` when no thinking convention is detected. A chat template that
    names one of the ``_THINK_PAIRS`` spellings wins over everything except a
    configured ``end_token``: the template is the ground truth for which tags
    the model actually emits (see ``_template_think_pair``), and configured
    markers are the user's word for a model neither one recognizes.
    ``prompt`` (the rendered prompt, text or token ids) picks among the pairs
    a template names: the one the prompt opens wins."""
    seqs = _tag_pair_seqs(tokenizer, start_token, end_token)
    if seqs is not None:
        return seqs
    pair = prompt_think_pair(prompt, tokenizer) if end_token is None else None
    if pair is not None:
        seqs = _tag_pair_seqs(tokenizer, *pair)
        if seqs is not None:
            return seqs
    pair = _template_think_pair(tokenizer)
    if pair is not None:
        seqs = _tag_pair_seqs(tokenizer, *pair)
        if seqs is not None:
            return seqs
    end = getattr(tokenizer, "think_end_tokens", None)
    if end:
        start = getattr(tokenizer, "think_start_tokens", None)
        return (tuple(start) if start else None, tuple(end))
    seqs = _single_token_pair_seqs(tokenizer)
    if seqs is not None:
        return seqs
    end_id = _last_token_id(tokenizer, "</think>")
    if end_id is None:
        return (None, None)
    start_id = _last_token_id(tokenizer, "<think>")
    if start_id == end_id:
        # Both tags collapsed to a shared trailing piece (a bare '>'): the
        # vocab has no think tokens at all, and arming on that piece would
        # trip on every '>' the model emits.
        return (None, None)
    return ((start_id,) if start_id is not None else None, (end_id,))


class ThinkingBudgetProcessor:
    """mlx-lm logits processor that caps generated thinking tokens.

    Called as ``processor(tokens, logits)`` where ``tokens`` is the sequence
    mlx-lm accumulates (the prompt's last token, then everything generated so
    far) and ``logits`` is ``(1, vocab)`` for the next token. Only the
    generated suffix is counted: a length baseline taken on the first call
    skips the prompt. When the count of generated thinking tokens exceeds
    ``budget``, the next steps' logits are forced (one-hot) through
    ``forced_ids``; generation then continues normally.
    A natural ``end_seq`` before the budget disarms the processor.
    ``budget=None`` never trips on its own: the processor is armed only for an
    external ``request_close()`` (the ^T finish-thinking key), which closes the
    block through ``skip_ids`` and then behaves exactly like a spent budget.

    ``start_seq`` / ``end_seq`` are token-id tuples. They are multi-token for
    channel-style delimiters (``<|channel>thought`` / ``<channel|>``) and
    ATEM's reasoning header, and length one for ``<think>`` / ``</think>``.
    Matching is on the suffix of the tokens seen so far (see ``_seed_tail``
    for a start marker that the prompt begins).

    A *forced* close leaves the model at a seam it was never trained on.
    Interleaved-thinking models (MiniMax-M3) legitimately alternate think
    and answer segments, so banning either structural exit backfires: an
    outright reopen ban plus an EOS ban livelocks the model into escaping
    through stray close tags and restarting its answer forever. Instead,
    once the budget is spent the processor works *with* the format:

    * a reopened thinking block is closed on the spot (budget-0 semantics
      for the rest of the turn, via the terse ``reclose_ids`` - the wrap-up
      phrase belongs to the first close only) - reopening costs a few
      tokens, never uncapped thinking, and the empty block reads as
      "considered, moving on";
    * EOS is banned only as a floor: the first token after each forced
      close cannot be EOS (no answerless turns); the first real answer
      token lifts it, and answer boundaries are otherwise untouched;
    * three forced closes with no answer token in between mean the model
      is cycling open/close - the processor stands down (``done``) rather
      than fence with it.

    A natural close before the budget disarms everything, as ever.
    """

    def __init__(
        self,
        *,
        end_seq,
        forced_ids,
        budget,
        start_seq=None,
        start_in_thinking=True,
        eos_ids=None,
        reclose_ids=None,
        skip_ids=None,
        alt_end_seqs=(),
        soft_end_seqs=(),
        count_seed=0,
    ):
        self.end_seq = tuple(end_seq)
        self.alt_end_seqs = tuple(tuple(s) for s in alt_end_seqs if s)
        self.soft_end_seqs = tuple(tuple(s) for s in soft_end_seqs if s)
        self.start_seq = tuple(start_seq) if start_seq else None
        self.forced_ids = list(forced_ids)
        self.reclose_ids = list(reclose_ids) if reclose_ids else self.forced_ids
        self.skip_ids = list(skip_ids) if skip_ids else self.forced_ids
        self.budget = None if budget is None else max(0, int(budget))
        self.in_thinking = bool(start_in_thinking)
        self.count = int(count_seed) if self.in_thinking else 0
        self._close_requested = False
        self._baseline = None  # len(tokens) at first call -> skip the prompt
        self._tail: list[int] = []  # last tokens seen, for marker matching
        self._tail_max = max(len(self.end_seq), len(self.start_seq or ()), 1,
                             *(len(s) for s in self.alt_end_seqs),
                             *(len(s) for s in self.soft_end_seqs))
        self._forcing = False
        self._forced_idx = 0
        self._force_seq = self.forced_ids
        self.done = False
        self.eos_ids = [int(t) for t in (eos_ids or [])]
        self._spent = False  # a forced close happened; budget-0 from here on
        self._answer_pending = False  # no answer token since the last close
        self._landing = False  # next end_seq match is our own forced close
        self._strikes = 0
        self._forced_closes = 0
        self._ban_rows = {}

    def _one_hot(self, logits, tok_id):
        mask = mx.arange(logits.shape[-1]) == tok_id
        row = mx.where(mask, 0.0, -1e9).astype(logits.dtype)
        return mx.broadcast_to(row, logits.shape)

    def _ban_row(self, ids, logits):
        row = self._ban_rows.get(ids)
        if row is None:
            ar = mx.arange(logits.shape[-1])
            hit = ar == ids[0]
            for t in ids[1:]:
                hit = hit | (ar == t)
            row = mx.where(hit, -1e9, 0.0)
            self._ban_rows[ids] = row
        return row.astype(logits.dtype)

    def _tail_is(self, seq) -> bool:
        k = len(seq)
        return k > 0 and len(self._tail) >= k and self._tail[-k:] == list(seq)

    def _tail_closes(self) -> bool:
        return self._tail_is(self.end_seq) or any(
            self._tail_is(s) for s in self.alt_end_seqs)

    def _seed_tail(self, tokens) -> None:
        """Seed the marker tail from the prompt tokens of the first call.
        mlx-lm hands over only the prompt's last token, so when those tokens
        end a proper prefix of a multi-token start marker (ATEM's prompt
        ends "<|start|>assistant"), the tail takes that whole prefix and the
        generated rest of the marker completes it."""
        seen = [int(t) for t in tokens[-self._tail_max:].tolist()]
        seq = self.start_seq or ()
        for j in range(len(seq) - 1, 0, -1):
            m = min(len(seen), j)
            if m and seen[-m:] == list(seq[j - m:j]):
                self._tail = list(seq[:j])
                return
        self._tail = seen

    def _strike(self):
        self._strikes += 1
        if self._strikes >= 3:
            self.done = True
            _report_stand_down(self._forced_closes)

    def _tail_soft_closes(self) -> bool:
        return any(self._tail_is(s) for s in self.soft_end_seqs)

    def _outside_block(self) -> bool:
        """Whether an end marker now closes no block this processor saw
        open. Muse Spark ends a user-visible commentary message with the
        same <|eom|> that ends reasoning, and that must not disarm."""
        return (not self.in_thinking and not self._spent
                and self.start_seq is not None)

    def request_close(self):
        """Finish thinking now (^T): the next step force-closes the open
        thinking block exactly as if the budget had just been exceeded.
        Consumed as a no-op when the model is not thinking."""
        self._close_requested = True

    def __call__(self, tokens, logits):
        n = tokens.shape[0]
        if self._baseline is None:
            # First call: everything so far is the prompt; don't count it.
            self._baseline = n
            self._seed_tail(tokens)
        elif n > self._baseline and not self.done:
            # Exactly one new generated token per step after the first.
            self._baseline = n
            self._tail.append(int(tokens[-1].item()))
            del self._tail[:-self._tail_max]
            if self._landing:
                # The last token of our own forced close. It may end in an
                # answer header, which is no answer token.
                self._landing = False
            elif not self._forcing:
                if self._tail_closes() and not self._outside_block():
                    self.in_thinking = False
                    if not self._spent:
                        self.done = True  # natural close - disarm
                    elif self._answer_pending:
                        self._strike()  # stray close with no answer between
                elif self.in_thinking and self._tail_soft_closes():
                    self.in_thinking = False
                    if not self._spent:
                        self.done = True  # natural close - disarm
                elif self.start_seq is not None and self._tail_is(
                    self.start_seq
                ):
                    self.in_thinking = True
                    self.count = 0
                    # A reopen after a forced close trips the forcing
                    # threshold immediately: closed on the spot.
                    if self._spent:
                        self._close_requested = True
                elif self.in_thinking:
                    self.count += 1
                elif self._answer_pending and not _opens_marker(
                        self._tail, self.start_seq):
                    # A real answer token landed; the turn may end freely.
                    self._answer_pending = False
                    self._strikes = 0
        if self.done:
            return logits
        over = self.budget is not None and self.count >= self.budget
        if not self._forcing and self.in_thinking and (
                over or self._close_requested):
            self._forcing = True
            self._forced_idx = 0
            # The first close carries a wrap-up phrase (the model must SEE
            # itself decide to answer, or the cut thought continues untagged
            # in the answer); spent-mode recloses are terse.
            if self._spent:
                self._force_seq = self.reclose_ids
            elif self._close_requested:
                self._force_seq = self.skip_ids
            else:
                self._force_seq = self.forced_ids
        self._close_requested = False
        if self._forcing:
            fid = self._force_seq[self._forced_idx]
            self._forced_idx += 1
            if self._forced_idx >= len(self._force_seq):
                self._forcing = False
                self.in_thinking = False
                self._spent = True
                self._landing = True
                self._forced_closes += 1
                if self._answer_pending:
                    self._strike()  # closed again without any answer between
                self._answer_pending = True
            return self._one_hot(logits, fid)
        if self._answer_pending and self.eos_ids:
            # Floor: the first token after a forced close cannot be EOS.
            return logits + self._ban_row(tuple(self.eos_ids), logits)
        return logits


def _eos_id_list(tokenizer) -> list[int]:
    """Sorted EOS ids; tolerates the attr being an int (raw GGUF-built
    tokenizers), a set/list (mlx-lm wrapper), or absent."""
    eos = getattr(tokenizer, "eos_token_ids", None)
    if eos is None:
        return []
    if isinstance(eos, int):
        return [eos]
    return sorted(int(t) for t in eos)


def think_tokenizer_for(processor):
    """A think-capable tokenizer for an mlx-vlm processor.

    The raw GGUF-built HF tokenizer carries no thinking markers (gemma4's
    channel format lives neither in the template text nor as single-token
    tag spellings), so resolve them by wrapping with mlx-lm's
    ``TokenizerWrapper`` inference - once, cached on the processor (the
    inference scans the vocab). Falls back to the raw tokenizer."""
    cached = getattr(processor, "_gmlx_think_tokenizer", None)
    if cached is not None:
        return cached
    tok = getattr(processor, "tokenizer", processor)
    wrapped = tok
    if not getattr(tok, "think_end_tokens", None):
        try:
            from gmlx._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper

            wrapped = TokenizerWrapper(
                tok, eos_token_ids=getattr(tok, "_gguf_eos_token_ids", None)
            )
        except Exception:  # noqa: BLE001 - best-effort; ^T just stays off
            wrapped = tok
    try:
        processor._gmlx_think_tokenizer = wrapped
    except Exception:  # noqa: BLE001, S110 - unsettable processor: skip the cache
        pass
    return wrapped


def _forced_close_ids(tokenizer, budget, end_seq, steer=(), message_ids=None):
    """``(reclose_ids, forced_ids, skip_ids)`` for a resolved ``end_seq``:
    the terse newline+close, and the budget/^T variants carrying their wrap
    phrases when the budget funds any thinking at all (``None`` or > 0).
    Each ends with ``steer`` (``answer_steer_ids``) when given.
    ``message_ids`` replaces the budget close's newline or wrap phrase."""
    nl_id = _last_token_id(tokenizer, "\n")
    close = list(end_seq) + list(steer)
    reclose_ids = ([nl_id] if nl_id is not None else []) + close
    forced_ids = reclose_ids
    skip_ids = reclose_ids
    if budget is None or budget > 0:
        wrap = _encode_ids(tokenizer, _BUDGET_WRAP_PHRASE)
        if wrap:
            forced_ids = list(wrap) + close
        wrap = _encode_ids(tokenizer, _SKIP_WRAP_PHRASE)
        if wrap:
            skip_ids = list(wrap) + close
    if message_ids is not None:
        forced_ids = list(message_ids) + close
    return reclose_ids, forced_ids, skip_ids


def budget_close_tokens(tokenizer, *, start_token=None, end_token=None) -> int:
    """Tokens the first budget-triggered close spends inside the thinking
    block (the wrap phrase and the closing marker), or 0 when no
    thinking-end token resolves, since the budget is then ignored."""
    try:
        _, end_seq = _thinking_token_seqs(tokenizer, start_token, end_token)
    except Exception:  # noqa: BLE001 - a bare tokenizer with no think tokens
        return 0
    if not end_seq:
        return 0
    return len(_forced_close_ids(tokenizer, 1, end_seq)[1])


def _announce_budget(tokenizer, budget, end_seq) -> None:
    # Decode the actual forced ids first: the wrapper's think_end attr can
    # disagree with the resolved sequence (template-preferred spelling).
    try:
        end_str = tokenizer.decode(list(end_seq))
    except Exception:
        end_str = getattr(tokenizer, "think_end", None) or "</think>"
    print(
        f"[thinking-budget] capping thinking at ~{budget} tokens "
        f"(force-close {end_str!r})"
    )


def make_thinking_budget_processor(
    tokenizer, budget, *, start_in_thinking=True, verbose=False,
    eos_floor=True, interruptible=False, start_token=None, end_token=None,
    prompt=None, tools=False,
):
    """Build a thinking-budget logits processor, or ``None`` if unsupported.

    ``interruptible`` builds the processor even with no budget (``None``): it
    then never trips on its own but stays armed for the ^T finish-thinking
    key (``request_close``). Without it, ``budget=None`` returns ``None`` as
    ever.

    Resolves the model's thinking delimiters via mlx-lm's tokenizer inference
    (``<think>``, ``<longcat_think>``, and the ``<|channel>thought`` /
    ``<channel|>`` channel format), so the cap is not tied to one spelling.
    ``start_token``/``end_token`` (a family card's or the user's configured
    markers) override that inference for a model it does not recognize.
    ``prompt`` (the rendered prompt) picks the pair it opens when the
    template names several, so the close matches the open. ``tools`` says
    the request declares tools; without them a harmony close also opens
    the final channel (``answer_steer_ids``).
    Returns ``None`` (warning when ``verbose``) when no thinking-end token is
    detected; the caller then generates uncapped. ``budget=0`` force-closes as
    soon as a thinking block opens.

    ``eos_floor`` arms the post-forced-close EOS floor (see
    ``ThinkingBudgetProcessor``): the first token after a forced close cannot
    be the tokenizer's EOS, so a mid-thought cut cannot end the turn with no
    answer at all. Pass False for callers that must observe the model's
    untouched stop behavior, e.g. the over-generation critique probe.

    When ``budget > 0`` the first forced close is prefixed with
    ``_BUDGET_WRAP_PHRASE`` inside the thinking block: a bare close ambushes
    the model mid-thought, and the unresolved reasoning then tends to
    continue *untagged* in the answer (observed as endless post-code
    self-review on MiniMax-M3). Seeing itself decide to finalize keeps the
    trajectory coherent. Spent-mode recloses stay terse (``\\n`` + close).
    """
    if budget is None and not interruptible:
        return None
    if budget is not None and budget < 0:
        return None
    if budget is None:
        # An implicit (^T-only) processor is best-effort: a tokenizer the
        # probe can't handle must not break plain generation.
        try:
            start_seq, end_seq = _thinking_token_seqs(
                tokenizer, start_token, end_token, prompt)
        except Exception:  # noqa: BLE001
            return None
    else:
        start_seq, end_seq = _thinking_token_seqs(
            tokenizer, start_token, end_token, prompt)
    if not end_seq:
        if verbose and budget is not None:
            print(
                "[thinking-budget] no thinking-end token detected; "
                "ignoring thinking budget"
            )
        return None
    steer = [] if tools else answer_steer_ids(tokenizer, start_seq)
    reclose_ids, forced_ids, skip_ids = _forced_close_ids(
        tokenizer, budget, end_seq, steer)
    if verbose and budget is not None:
        _announce_budget(tokenizer, budget, end_seq)
    alt_end_seqs = alias_end_seqs(tokenizer, end_seq)
    seed = (_prompt_text_reasoning_tokens(
        tokenizer, prompt, start_seq, (tuple(end_seq),) + alt_end_seqs)
        if budget is not None and start_in_thinking else 0)
    return ThinkingBudgetProcessor(
        end_seq=end_seq,
        forced_ids=forced_ids,
        budget=budget,
        start_seq=start_seq,
        start_in_thinking=start_in_thinking,
        eos_ids=_eos_id_list(tokenizer) if eos_floor else [],
        reclose_ids=reclose_ids,
        skip_ids=skip_ids,
        alt_end_seqs=alt_end_seqs,
        soft_end_seqs=soft_end_seqs(tokenizer, start_seq),
        count_seed=seed,
    )


# --- Thinking-loop damping and soft thinking budget --------------------------

_THINKING_PIVOT_WORDS: tuple[str, ...] = (
    "Wait",
    "Wait,",
    "Hmm",
    "Hmm,",
    "Hm",
    "Actually",
    "Actually,",
    "Alternatively",
    "Alternatively,",
    "However",
    "However,",
)

_THINKING_PIVOT_PHRASES: tuple[str, ...] = (
    "Wait, let me",
    "Let me double check",
    "Let me double-check",
    "Let me verify",
    "Let me re-check",
    "Hold on",
    "On second thought",
    "But wait",
)

_DEFAULT_LOOP_GRACE: int = 2
_SOFT_CLOSE_MIN_BOOST: float = 0.5
_SOFT_CLOSE_MAX_BOOST: float = 4.5
_SOFT_PIVOT_MIN_PENALTY: float = 0.5
_SOFT_PIVOT_MAX_PENALTY: float = 2.0


def validate_thinking_steering(
    *,
    thinking_loop_damping: float | int | None = 0.0,
    thinking_soft_budget: int | None = None,
) -> tuple[float, int | None]:
    """Validate ``thinking_loop_damping`` and ``thinking_soft_budget``."""
    import math

    if thinking_loop_damping is None:
        damping = 0.0
    elif (
        isinstance(thinking_loop_damping, bool)
        or not isinstance(thinking_loop_damping, (int, float))
        or not math.isfinite(float(thinking_loop_damping))
        or float(thinking_loop_damping) < 0.0
    ):
        raise ValueError(
            "thinking_loop_damping must be a finite number >= 0, got "
            f"{thinking_loop_damping!r}"
        )
    else:
        damping = float(thinking_loop_damping)

    if thinking_soft_budget is None:
        soft = None
    elif (
        isinstance(thinking_soft_budget, bool)
        or not isinstance(thinking_soft_budget, int)
        or thinking_soft_budget < -1
    ):
        raise ValueError(
            "thinking_soft_budget must be an integer of -1 or more, got "
            f"{thinking_soft_budget!r}"
        )
    else:
        soft = None if thinking_soft_budget < 0 else int(thinking_soft_budget)

    return damping, soft


_BOUNDARY_WRAP_CHARS = " \t\"')]}*\u300d\u300f\u3011\uff09\u201d\u2019"
_LOOSE_BOUNDARY_END = (".", "!", "?", ":", "\u3002", "\uff01", "\uff1f", "\uff1a")
_STRICT_ALWAYS_END = ("?", "\u3002", "\uff1f")
_DIGIT_SENSITIVE_END = (".", ":", "\uff1a")


def _is_digit_char(ch: str) -> bool:
    return (ch.isascii() and ch.isdigit()) or ("\uff10" <= ch <= "\uff19")


def _is_boundary_piece(text: str) -> bool:
    """True when a decoded token ends a sentence or paragraph boundary
    (loose rule used for backtrack pivot counting and penalties)."""
    if not text:
        return False
    if "\n" in text:
        return True
    stripped = text.rstrip(_BOUNDARY_WRAP_CHARS)
    return bool(stripped) and stripped[-1] in _LOOSE_BOUNDARY_END


def _is_strict_boundary_piece(text: str) -> bool:
    """True when a decoded token ends a sentence or paragraph boundary for
    closing thinking: newline, ``?``, CJK full stop, fullwidth ``?``, and
    ``.``, ``:``, or fullwidth ``:`` unless directly following an ASCII or
    fullwidth digit. Never ``!`` or fullwidth ``!``."""
    if not text:
        return False
    if "\n" in text:
        return True
    stripped = text.rstrip(_BOUNDARY_WRAP_CHARS)
    if not stripped:
        return False
    if stripped[-1] in _STRICT_ALWAYS_END:
        return True
    if stripped[-1] in _DIGIT_SENSITIVE_END:
        return not (len(stripped) >= 2 and _is_digit_char(stripped[-2]))
    return False


def _is_digit_sep_boundary_piece(text: str) -> bool:
    """True when a decoded token begins with a period, colon, or fullwidth
    colon that needs the preceding token checked so split decimals, times, and
    ratios (such as ``37`` + ``.`` + ``6`` or ``6`` + ``:`` + ``45``) are skipped."""
    if not text or "\n" in text or text[0] not in _DIGIT_SENSITIVE_END:
        return False
    stripped = text.rstrip(_BOUNDARY_WRAP_CHARS)
    return len(stripped) == 1 and stripped in _DIGIT_SENSITIVE_END


def _ends_with_digit(text: str) -> bool:
    return bool(text) and _is_digit_char(text[-1])


def _compile_thinking_steering_tables(
    tokenizer,
    start_seq: tuple[int, ...] | None,
) -> tuple[
    frozenset[int],
    frozenset[int],
    frozenset[int],
    frozenset[int],
    frozenset[int],
    tuple[int, ...],
    dict[tuple[int, ...], tuple[int, ...]],
]:
    """Compile ``(boundary_ids, strict_boundary_ids, sep_boundary_ids,
    digit_end_ids, whitespace_ids, pivot_ids, pivot_phrases)`` for
    ``tokenizer``, cached per tokenizer and opening-marker tail id."""
    from .bias_rules import _VOCAB_LOCK, compile_text_rule, vocab_table

    tbl = vocab_table(tokenizer)
    cache_key = int(start_seq[-1]) if start_seq else None
    with _VOCAB_LOCK:
        cached = tbl._thinking_tables_cache.get(cache_key)
        if cached is not None:
            return cached

    exclude = set(tbl.special_ids)
    if cache_key is not None:
        exclude.add(cache_key)

    boundaries: set[int] = set()
    strict_boundaries: set[int] = set()
    sep_boundaries: set[int] = set()
    digit_ends: set[int] = set()
    whitespace: set[int] = set()
    for tid, piece in tbl.texts.items():
        if tid in exclude or not piece:
            continue
        if _ends_with_digit(piece):
            digit_ends.add(tid)
        if _is_boundary_piece(piece):
            boundaries.add(tid)
            if _is_strict_boundary_piece(piece):
                if _is_digit_sep_boundary_piece(piece):
                    sep_boundaries.add(tid)
                else:
                    strict_boundaries.add(tid)
        elif not piece.strip(" \t"):
            whitespace.add(tid)

    pivot_static: set[int] = set()
    phrase_map: dict[tuple[int, ...], set[int]] = {}
    for word in _THINKING_PIVOT_WORDS:
        s_map, _p_list = compile_text_rule(
            tokenizer, word, -1.0, match="auto", table=tbl
        )
        # Keep only single-token matches for pivot words so punctuation-split
        # forms like "Wait," never turn "," into a mid-sentence phrase rule.
        pivot_static.update(s_map.keys())

    for phrase in _THINKING_PIVOT_PHRASES:
        s_map, p_list = compile_text_rule(
            tokenizer, phrase, -1.0, match="auto", table=tbl
        )
        pivot_static.update(s_map.keys())
        for pref, final, _b in p_list:
            phrase_map.setdefault(pref, set()).add(final)

    frozen_phrases = {
        pref: tuple(sorted(finals))
        for pref, finals in phrase_map.items()
        if finals
    }
    res = (
        frozenset(boundaries),
        frozenset(strict_boundaries),
        frozenset(sep_boundaries),
        frozenset(digit_ends),
        frozenset(whitespace),
        tuple(sorted(pivot_static)),
        frozen_phrases,
    )
    with _VOCAB_LOCK:
        if len(tbl._thinking_tables_cache) >= 32:
            tbl._thinking_tables_cache.clear()
        tbl._thinking_tables_cache[cache_key] = res
    return res


class ThinkingSteeringProcessor:
    """Thinking-scoped loop damping and soft thinking-budget wrap-up ramp.

    Runs inside an open thinking block (via
    :class:`gmlx.gen.bias_rules.ThinkingStateTracker`). Outside thinking it is
    a no-op except when completing ``answer_steer_seq`` after a block closed
    at or past ``soft_budget``. Purely history-based over ``tokens``, so it
    works identically on plain decode, batched serve, and MTP speculative
    verify rounds.
    """

    def __init__(
        self,
        *,
        tracker,
        end_seq: tuple[int, ...],
        boundary_ids: frozenset[int],
        pivot_ids: tuple[int, ...],
        pivot_phrases: dict[tuple[int, ...], tuple[int, ...]],
        whitespace_ids: frozenset[int] = frozenset(),
        strict_boundary_ids: frozenset[int] | None = None,
        sep_boundary_ids: frozenset[int] = frozenset(),
        digit_end_ids: frozenset[int] = frozenset(),
        damping: float = 0.0,
        grace: int = _DEFAULT_LOOP_GRACE,
        soft_budget: int | None = None,
        hard_budget: int | None = None,
        answer_steer_seq: tuple[int, ...] = (),
    ):
        self.tracker = tracker
        self.end_seq = tuple(int(t) for t in end_seq)
        self.answer_steer_seq = tuple(int(t) for t in answer_steer_seq)
        self.boundary_ids = boundary_ids
        self.strict_boundary_ids = (
            boundary_ids - sep_boundary_ids
            if strict_boundary_ids is None
            else strict_boundary_ids
        )
        self.sep_boundary_ids = sep_boundary_ids
        self.digit_end_ids = digit_end_ids
        self.whitespace_ids = whitespace_ids
        self.pivot_ids = (
            pivot_ids if isinstance(pivot_ids, tuple) else tuple(int(t) for t in pivot_ids)
        )
        self.pivot_set = frozenset(self.pivot_ids)
        self.pivot_phrases = pivot_phrases
        self._pivot_phrase_finals: dict[tuple[int, ...], frozenset[int]] = {
            pref: frozenset(finals) for pref, finals in pivot_phrases.items() if finals
        }
        self.damping = float(damping)
        self.grace = max(0, int(grace))
        self.soft_budget = soft_budget
        self.hard_budget = hard_budget
        self._pivot_arr = (
            mx.array(list(self.pivot_ids), dtype=mx.int32)
            if self.pivot_ids
            else None
        )
        self._phrase_lengths: tuple[int, ...] = tuple(
            sorted({len(p) for p, finals in pivot_phrases.items() if finals})
        )
        self._phrase_max_len: int = (
            max(self._phrase_lengths) if self._phrase_lengths else 0
        )
        # Incremental O(1) pivot-hit cache with rollback snapshots keyed by
        # tracker._block_id (stable across rollbacks within the same block).
        self._hits_block_id: int = -1
        self._hits_block_len: int = 0
        self._hits_count: int = 0
        self._hits_prev_boundary: bool = True
        self._hits_last_idx: int = -1
        self._hits_valid_gen: int = 0
        self._hits_snaps: list[tuple[int, int, bool, int]] = []
        self._hits_recent_snaps: list[tuple[int, int, bool, int]] = []

    def clone(self) -> ThinkingSteeringProcessor:
        return ThinkingSteeringProcessor(
            tracker=self.tracker.clone(),
            end_seq=self.end_seq,
            boundary_ids=self.boundary_ids,
            whitespace_ids=self.whitespace_ids,
            strict_boundary_ids=self.strict_boundary_ids,
            sep_boundary_ids=self.sep_boundary_ids,
            digit_end_ids=self.digit_end_ids,
            pivot_ids=self.pivot_ids,
            pivot_phrases=self.pivot_phrases,
            damping=self.damping,
            grace=self.grace,
            soft_budget=self.soft_budget,
            hard_budget=self.hard_budget,
            answer_steer_seq=self.answer_steer_seq,
        )

    def _is_strict_boundary_at(
        self, seq: list[int], pos: int, prev_tid: int | None = None
    ) -> bool:
        tid = seq[pos]
        if tid in self.strict_boundary_ids:
            return True
        if tid in self.sep_boundary_ids:
            if pos > 0:
                return seq[pos - 1] not in self.digit_end_ids
            return prev_tid is None or prev_tid not in self.digit_end_ids
        return False

    def _at_strict_boundary_pos(
        self, seq: list[int], end_exclusive: int, prev_tid: int | None = None
    ) -> bool:
        """True when ``seq[:end_exclusive]`` ends on a strict close boundary
        (skipping trailing horizontal whitespace tokens)."""
        pos = end_exclusive - 1
        while pos >= 0 and seq[pos] in self.whitespace_ids:
            pos -= 1
        return pos >= 0 and self._is_strict_boundary_at(seq, pos, prev_tid=prev_tid)

    def _at_boundary_pos(self, seq: list[int], end_exclusive: int) -> bool:
        """True when ``seq[:end_exclusive]`` ends on a loose backtrack boundary
        (skipping trailing horizontal whitespace tokens)."""
        pos = end_exclusive - 1
        while pos >= 0 and seq[pos] in self.whitespace_ids:
            pos -= 1
        return pos >= 0 and seq[pos] in self.boundary_ids

    def _at_boundary(self, seq: list[int]) -> bool:
        return self._at_boundary_pos(seq, len(seq))

    def _block_pivot_hits(
        self, gen_ids: list[int], block_count: int, prompt_tail: list[int]
    ) -> int:
        """Count boundary-preceded backtrack pivot tokens and multi-token
        backtrack phrases in the active thinking block (O(1) incremental on
        forward decode and MTP rollback via periodic + recent snapshots)."""
        if block_count <= 0 or not gen_ids or (
            not self.pivot_set and not self._pivot_phrase_finals
        ):
            return 0
        # When len(gen_ids) < block_count, the active block started inside the
        # prompt (count_seed > 0), so boundary state at gen_ids[0] comes from
        # prompt_tail rather than assuming block start.
        seeded_mid_block = len(gen_ids) < block_count
        block = gen_ids if seeded_mid_block else gen_ids[-block_count:]
        n_block = len(block)
        block_start_gen = len(gen_ids) - n_block
        initial_boundary = (
            self._at_boundary(prompt_tail) if seeded_mid_block else True
        )
        block_id = getattr(self.tracker, "_block_id", -1)
        valid_len = max(0, min(self._hits_block_len, self._hits_valid_gen - block_start_gen))

        if block_id >= 0 and block_id == self._hits_block_id:
            if valid_len == self._hits_block_len and n_block >= self._hits_block_len:
                start_i = self._hits_block_len
                hits = self._hits_count
                prev_boundary = self._hits_prev_boundary
                last_hit_idx = self._hits_last_idx
            else:
                # Rollback within the active thinking block: restore the latest
                # snapshot at or before valid_len (O(1) on MTP rejections).
                while self._hits_recent_snaps and self._hits_recent_snaps[-1][0] > valid_len:
                    self._hits_recent_snaps.pop()
                while self._hits_snaps and self._hits_snaps[-1][0] > valid_len:
                    self._hits_snaps.pop()
                snap = None
                if self._hits_recent_snaps and self._hits_recent_snaps[-1][0] <= valid_len:
                    snap = self._hits_recent_snaps[-1]
                if self._hits_snaps and (snap is None or self._hits_snaps[-1][0] > snap[0]):
                    snap = self._hits_snaps[-1]
                if snap is not None:
                    start_i, hits, prev_boundary, last_hit_idx = snap
                else:
                    start_i = 0
                    hits = 0
                    prev_boundary = initial_boundary
                    last_hit_idx = -1
        else:
            start_i = 0
            hits = 0
            prev_boundary = initial_boundary
            last_hit_idx = -1
            self._hits_snaps = []
            self._hits_recent_snaps = []

        phrase_lens = self._phrase_lengths
        phrase_finals = self._pivot_phrase_finals
        for i in range(start_i, n_block):
            tid = block[i]
            matched = False
            if prev_boundary and tid in self.pivot_set:
                matched = True
            elif phrase_lens and i > 0:
                for length in phrase_lens:
                    if i < length:
                        break
                    pstart = i - length
                    # Do not double-count a phrase overlapping a pivot hit
                    # already counted inside its prefix (e.g. "Wait, let me").
                    if last_hit_idx >= pstart:
                        continue
                    # Require the phrase itself to begin at the start of the
                    # block (if not mid-block seeded) or after a boundary,
                    # skipping any leading horizontal whitespace tokens.
                    pos = pstart - 1
                    while pos >= 0 and block[pos] in self.whitespace_ids:
                        pos -= 1
                    phrase_at_boundary = (
                        initial_boundary
                        if pos < 0
                        else (block[pos] in self.boundary_ids)
                    )
                    if not phrase_at_boundary:
                        continue
                    finals = phrase_finals.get(tuple(block[pstart:i]))
                    if finals and tid in finals:
                        matched = True
                        break
            if matched:
                hits += 1
                last_hit_idx = i
            if tid in self.boundary_ids:
                prev_boundary = True
            elif tid not in self.whitespace_ids:
                prev_boundary = False
            pos_next = i + 1
            snap_row = (pos_next, hits, prev_boundary, last_hit_idx)
            self._hits_recent_snaps.append(snap_row)
            if len(self._hits_recent_snaps) > 32:
                del self._hits_recent_snaps[:-32]
            if pos_next % 64 == 0:
                self._hits_snaps.append(snap_row)

        self._hits_block_id = block_id
        self._hits_block_len = n_block
        self._hits_count = hits
        self._hits_prev_boundary = prev_boundary
        self._hits_last_idx = last_hit_idx
        self._hits_valid_gen = len(gen_ids)
        return hits

    def _soft_progress(self, block_count: int) -> float | None:
        if self.soft_budget is None or block_count < self.soft_budget:
            return None
        if self.hard_budget is not None and self.hard_budget > self.soft_budget:
            span = self.hard_budget - self.soft_budget
        else:
            span = max(64, self.soft_budget // 2)
        return min(1.0, (block_count - self.soft_budget) / max(1, span))

    def _end_prefix_next(self, ids: list[int]) -> tuple[int, int] | None:
        """If ``ids`` ends with a proper prefix of a multi-token ``end_seq``,
        return ``(prefix_len, next_token_id)`` to complete the close marker."""
        k = len(self.end_seq)
        if k <= 1 or not ids:
            return None
        for m in range(k - 1, 0, -1):
            if len(ids) >= m and tuple(ids[-m:]) == self.end_seq[:m]:
                return m, self.end_seq[m]
        return None

    def _answer_steer_next(self, gen: list[int]) -> int | None:
        """If ``gen`` just closed thinking at or past ``soft_budget`` with
        ``end_seq`` and still has tokens of ``answer_steer_seq`` left to emit,
        return the next answer-header token id."""
        if (
            self.soft_budget is None
            or not self.answer_steer_seq
            or not self.end_seq
            or not gen
        ):
            return None
        if getattr(self.tracker, "_last_closed_count", -1) < self.soft_budget:
            return None
        end = self.end_seq
        steer = self.answer_steer_seq
        k = len(end)
        for m in range(len(steer) - 1, -1, -1):
            if len(gen) >= k + m:
                start = len(gen) - k - m
                if (
                    tuple(gen[start : start + k]) == end
                    and tuple(gen[start + k :]) == steer[:m]
                ):
                    return steer[m]
        return None

    def __call__(self, tokens, logits: mx.array) -> mx.array:
        import bisect

        in_thinking, block_count, gen, prompt_tail = self.tracker.state_with_gen(
            tokens
        )
        # Track the lowest common-prefix watermark across all calls (including
        # early returns when not in thinking or block_count == 0) so rolling
        # back through a closed-thinking draft never leaves stale hit snapshots.
        self._hits_valid_gen = min(
            self._hits_valid_gen, getattr(self.tracker, "_last_common_gen", 0)
        )
        if not in_thinking:
            next_steer = self._answer_steer_next(gen)
            if next_steer is not None and 0 <= next_steer < logits.shape[-1]:
                top_f32 = mx.max(logits.astype(mx.float32), axis=-1)
                cur_f32 = logits[..., next_steer].astype(mx.float32)
                raw_gap = mx.maximum(0.0, top_f32 - cur_f32)
                gap = mx.where(
                    mx.isfinite(raw_gap), raw_gap, mx.zeros_like(raw_gap)
                )
                cap = 1e4 if logits.dtype == mx.float16 else 1e6
                raw_boost = mx.maximum(
                    mx.array(_SOFT_CLOSE_MAX_BOOST, dtype=mx.float32),
                    gap + 2.0,
                )
                boost = mx.clip(raw_boost, 0.0, cap).astype(logits.dtype)
                logits = logits.at[..., next_steer].add(boost)
            return logits

        recent = gen if gen else prompt_tail
        recent_prev_tid: int | None = None
        if len(gen) <= max(self._phrase_max_len, len(self.end_seq), 4) + 2 and prompt_tail:
            recent = prompt_tail + gen
        elif gen and prompt_tail:
            recent_prev_tid = prompt_tail[-1]

        at_boundary = self._at_boundary_pos(recent, len(recent))
        close_at_boundary = self._at_strict_boundary_pos(
            recent, len(recent), prev_tid=recent_prev_tid
        )
        vocab = logits.shape[-1]

        # 1. Adaptive backtrack damping (escalates past grace occurrences).
        pivot_penalty = 0.0
        if self.damping > 0.0 and block_count > 0:
            hits = self._block_pivot_hits(gen, block_count, prompt_tail)
            if hits >= self.grace:
                step = hits - self.grace
                pivot_penalty = min(50.0, self.damping * min(8.0, 1.0 + 0.75 * step))

        # 2. Soft thinking-budget wrap-up ramp (gap-aware so families with wide
        # logit margins between active tokens and </think> still close cleanly
        # at sentence/paragraph boundaries before the hard cap).
        progress = self._soft_progress(block_count)
        if progress is not None:
            fixed_boost = _SOFT_CLOSE_MIN_BOOST + (
                _SOFT_CLOSE_MAX_BOOST - _SOFT_CLOSE_MIN_BOOST
            ) * progress
            cont_info = self._end_prefix_next(recent)
            cont = None
            if cont_info is not None:
                m_len, next_id = cont_info
                prefix_pos = len(recent) - m_len
                scan_pos = prefix_pos - 1
                while scan_pos >= 0 and recent[scan_pos] in self.whitespace_ids:
                    scan_pos -= 1
                block_start_in_recent = len(recent) - block_count
                prefix_at_boundary = (
                    (
                        block_count <= len(gen)
                        and prefix_pos >= block_start_in_recent
                        and scan_pos < block_start_in_recent
                    )
                    or (
                        scan_pos >= 0
                        and self._is_strict_boundary_at(
                            recent, scan_pos, prev_tid=recent_prev_tid
                        )
                    )
                )
                if prefix_at_boundary or progress >= 1.0:
                    cont = next_id
            if cont is not None:
                target_close = cont
            elif cont_info is not None:
                target_close = None
            else:
                target_close = self.end_seq[0] if close_at_boundary else None
            if target_close is not None and 0 <= target_close < vocab:
                top_f32 = mx.max(logits.astype(mx.float32), axis=-1)
                cur_f32 = logits[..., target_close].astype(mx.float32)
                raw_gap = mx.maximum(0.0, top_f32 - cur_f32)
                gap = mx.where(
                    mx.isfinite(raw_gap), raw_gap, mx.zeros_like(raw_gap)
                )
                if cont is not None:
                    gap_boost = gap + 2.0
                else:
                    gap_boost = gap * (progress ** 1.5) + 2.0 * (progress ** 3)
                boost = mx.maximum(
                    mx.array(fixed_boost, dtype=mx.float32), gap_boost
                )
                cap = 1e4 if logits.dtype == mx.float16 else 1e6
                boost = mx.clip(boost, 0.0, cap).astype(logits.dtype)
                logits = logits.at[..., target_close].add(boost)
            if at_boundary:
                soft_pivot = _SOFT_PIVOT_MIN_PENALTY + (
                    _SOFT_PIVOT_MAX_PENALTY - _SOFT_PIVOT_MIN_PENALTY
                ) * progress
                pivot_penalty = max(pivot_penalty, soft_pivot)

        # Apply single-token pivot penalty at sentence/paragraph boundaries.
        if pivot_penalty > 0.0 and at_boundary and self._pivot_arr is not None:
            idx = self._pivot_arr
            if self.pivot_ids[-1] >= vocab:
                cut = bisect.bisect_left(self.pivot_ids, vocab)
                if cut == 0:
                    idx = None
                else:
                    idx = idx[:cut]
            if idx is not None and idx.size > 0:
                logits = logits.at[..., idx].add(
                    mx.array(-pivot_penalty, dtype=logits.dtype)
                )

        # Apply multi-token backtrack phrase penalty once per unique target
        # token, only when the matched phrase begins at a block or sentence
        # boundary (skipping horizontal whitespace) so mid-sentence phrases
        # are not suppressed.
        if pivot_penalty > 0.0 and self._phrase_max_len > 0 and recent:
            n_recent = len(recent)
            block_start_in_recent = n_recent - block_count
            block_started_in_gen = block_count <= len(gen)
            matched_finals: set[int] = set()
            for length in self._phrase_lengths:
                if n_recent < length:
                    break
                pstart = n_recent - length
                pos = pstart - 1
                while pos >= 0 and recent[pos] in self.whitespace_ids:
                    pos -= 1
                at_phrase_start = (
                    (
                        block_started_in_gen
                        and pstart >= block_start_in_recent
                        and pos < block_start_in_recent
                    )
                    or (pos >= 0 and recent[pos] in self.boundary_ids)
                )
                if not at_phrase_start:
                    continue
                finals = self.pivot_phrases.get(tuple(recent[pstart:]))
                if finals:
                    matched_finals.update(t for t in finals if 0 <= t < vocab)
            if matched_finals:
                idx = mx.array(sorted(matched_finals), dtype=mx.int32)
                logits = logits.at[..., idx].add(
                    mx.array(-pivot_penalty, dtype=logits.dtype)
                )

        return logits


def make_thinking_steering_processor(
    tokenizer,
    *,
    thinking_loop_damping: float = 0.0,
    thinking_soft_budget: int | None = None,
    thinking_budget: int | None = None,
    start_in_thinking: bool = True,
    start_token: str | None = None,
    end_token: str | None = None,
    prompt: str | None = None,
    prompt_ids=None,
    grace: int = _DEFAULT_LOOP_GRACE,
    steer_answer: bool = True,
) -> ThinkingSteeringProcessor | None:
    """Build a :class:`ThinkingSteeringProcessor`, or ``None`` when both loop
    damping and soft budget are off or the model has no thinking markers."""
    damping, soft = validate_thinking_steering(
        thinking_loop_damping=thinking_loop_damping,
        thinking_soft_budget=thinking_soft_budget,
    )
    if damping == 0.0 and soft is None:
        return None
    start_seq, end_seq = _thinking_token_seqs(
        tokenizer, start_token, end_token,
        prompt if prompt is not None else prompt_ids,
    )
    if not end_seq:
        return None
    from .bias_rules import ThinkingStateTracker

    alt_end = alias_end_seqs(tokenizer, end_seq)
    soft_end = soft_end_seqs(tokenizer, start_seq)
    all_ends = (tuple(end_seq),) + alt_end
    if start_in_thinking:
        if prompt_ids is not None:
            seed = prompt_reasoning_tokens(prompt_ids, start_seq, all_ends)
        else:
            seed = _prompt_text_reasoning_tokens(
                tokenizer, prompt, start_seq, all_ends
            )
    else:
        seed = 0
    tracker = ThinkingStateTracker(
        start_seq=start_seq,
        end_seq=end_seq,
        start_in_thinking=start_in_thinking,
        alt_end_seqs=alt_end,
        soft_end_seqs=soft_end,
        count_seed=seed,
        prompt_ids=prompt_ids,
    )
    (
        boundary_ids,
        strict_boundary_ids,
        sep_boundary_ids,
        digit_end_ids,
        whitespace_ids,
        pivot_ids,
        pivot_phrases,
    ) = _compile_thinking_steering_tables(tokenizer, start_seq)
    hard = None if (thinking_budget is None or thinking_budget < 0) else int(thinking_budget)
    steer_seq = (
        tuple(int(t) for t in answer_steer_ids(tokenizer, start_seq))
        if (steer_answer and soft is not None)
        else ()
    )
    return ThinkingSteeringProcessor(
        tracker=tracker,
        end_seq=tuple(end_seq),
        boundary_ids=boundary_ids,
        whitespace_ids=whitespace_ids,
        strict_boundary_ids=strict_boundary_ids,
        sep_boundary_ids=sep_boundary_ids,
        digit_end_ids=digit_end_ids,
        pivot_ids=pivot_ids,
        pivot_phrases=pivot_phrases,
        damping=damping,
        grace=grace,
        soft_budget=soft,
        hard_budget=hard,
        answer_steer_seq=steer_seq,
    )


def _prompt_text_reasoning_tokens(tokenizer, prompt, start_seq, end_seqs) -> int:
    """:func:`prompt_reasoning_tokens` for a rendered prompt given as text.
    It encodes the prompt from its last start marker, and the whole prompt
    when that piece does not open with the marker's ids."""
    if not isinstance(prompt, str) or not start_seq:
        return 0
    try:
        start_text = tokenizer.decode(list(start_seq))
        i = prompt.rfind(start_text) if start_text else -1
        if i >= 0:
            ids = list(_encode_ids(tokenizer, prompt[i:]))
            if ids[:len(start_seq)] == list(start_seq):
                return prompt_reasoning_tokens(ids, start_seq, end_seqs)
        return prompt_reasoning_tokens(
            _encode_ids(tokenizer, prompt), start_seq, end_seqs)
    except Exception:  # noqa: BLE001 - no seed when the prompt will not encode
        return 0


class MTPFinishThinking:
    """Thinking-budget + ^T finish-thinking hook for the owned MTP round loop.

    The MTP walks verify a whole draft block per target forward, so the
    per-step logits seam :class:`ThinkingBudgetProcessor` forces through does
    not exist there. But the forced close is a *known* token sequence, so the
    round loop can commit it directly as a fully-accepted verify block. This
    hook carries the state that decision needs: the loop reports every emitted
    token through :meth:`observe` (tracking whether the model is inside a
    thinking block, and counting thinking tokens against ``budget``), and asks
    :meth:`take_forced` at each round boundary for a close sequence to inject.

    Duck-typed for :func:`finish_thinking_now` (``done`` + ``request_close``).
    Semantics mirror the processor: an exceeded budget forces the close (a
    round-boundary check, so the cap is ~budget, overshooting by at most one
    draft block); the first budget close carries the budget wrap phrase and a
    ^T close the ^T one; a natural close before any forced one disarms the
    hook; a reopen after a forced close is reclosed tersely; three closes
    with no answer token in between stand the hook down. ``budget=None``
    never trips on its own (^T-only).
    """

    def __init__(self, *, end_seq, skip_ids, reclose_ids, forced_ids=None,
                 budget=None, start_seq=None, start_in_thinking=False,
                 prompt_ids=None, alt_end_seqs=(), soft_end_seqs=(),
                 count_seed=0):
        self.end_seq = tuple(end_seq)
        self.alt_end_seqs = tuple(tuple(s) for s in alt_end_seqs if s)
        self.soft_end_seqs = tuple(tuple(s) for s in soft_end_seqs if s)
        self.start_seq = tuple(start_seq) if start_seq else None
        self.skip_ids = list(skip_ids)
        self.reclose_ids = list(reclose_ids)
        self.forced_ids = list(forced_ids) if forced_ids else self.skip_ids
        self.budget = None if budget is None else max(0, int(budget))
        self.in_thinking = bool(start_in_thinking)
        self.count = int(count_seed) if self.in_thinking else 0
        self.done = False
        self._close_requested = False
        self._spent = False
        self._answer_pending = False
        self._strikes = 0
        self._forced_closes = 0
        self._own = 0  # tokens of the injected close still to observe
        self._held: list[int] = []  # the close after a forced first token
        self._tail_max = max(len(self.end_seq), len(self.start_seq or ()), 1,
                             *(len(s) for s in self.alt_end_seqs),
                             *(len(s) for s in self.soft_end_seqs))
        # The prompt's last tokens, so a start marker that the generation
        # prompt begins (ATEM's "<|start|>assistant") completes on the
        # generated tokens. Never a whole marker, so the prompt itself
        # opens and closes nothing here.
        keep = self._tail_max - 1
        self._tail: list[int] = (
            [int(t) for t in prompt_ids[-keep:]]
            if prompt_ids is not None and keep else [])
        # For a rewind: the tokens observed, the current close and the
        # stream position of its first id, and each decision take_forced
        # made, as (position, ^T requested).
        self._seen = 0
        self._close: list[int] = []
        self._close_at = 0
        self._decisions: list[tuple[int, bool]] = []
        self._replaying = False
        self._dropped = False
        self._start = copy.deepcopy(
            {k: getattr(self, k) for k in self._REWOUND})

    _REWOUND = ("_tail", "in_thinking", "count", "done", "_close_requested",
                "_spent", "_answer_pending", "_strikes", "_forced_closes",
                "_own", "_held", "_seen", "_close", "_close_at", "_decisions")

    def request_close(self):
        """Finish thinking now (^T). Consumed as a no-op at the next round
        boundary when the model is not thinking."""
        self._close_requested = True

    def stand_down(self) -> None:
        """A loop dropped this hook: its row goes on without it. A rewind
        leaves it down, so a replay that runs alone is not re-armed."""
        self._dropped = True
        self.done = True
        self._held, self._own, self._close = [], 0, []

    def rewind(self, delivered) -> None:
        """Rebuild the state a requeued row had after ``delivered``, the
        tokens the client got: observe them again, with each logged
        decision at its stream position. Decisions made on tokens the
        client never got are dropped. The rest of the current close is
        owed: ``take_first`` hands out its first id."""
        if self._dropped:
            return
        delivered = [int(t) for t in delivered]
        n = len(delivered)
        decisions = self._decisions
        self.__dict__.update(copy.deepcopy(self._start))
        self._replaying = True
        try:
            k = 0
            for p in range(n + 1):
                while k < len(decisions) and decisions[k][0] <= p:
                    if decisions[k][0] == p:
                        self._close_requested = decisions[k][1]
                        self.take_forced()
                    k += 1
                if p < n:
                    self.observe(delivered[p])
        finally:
            self._replaying = False
        sent = min(max(n - self._close_at, 0), len(self._close))
        self._held = list(self._close[sent:])
        self._own = len(self._held)

    def _outside_block(self) -> bool:
        """Whether an end marker now closes no block this hook saw open,
        as in :meth:`ThinkingBudgetProcessor._outside_block`."""
        return (not self.in_thinking and not self._spent
                and self.start_seq is not None)

    def _tail_is(self, seq) -> bool:
        k = len(seq)
        return k > 0 and len(self._tail) >= k and self._tail[-k:] == list(seq)

    def observe(self, tok) -> None:
        """Track one emitted token. The tokens of an injected close only
        extend the tail: take_forced has already closed the block, and a
        close that ends in an answer header writes no answer token."""
        self._seen += 1
        self._tail.append(int(tok))
        if len(self._tail) > self._tail_max:
            del self._tail[: len(self._tail) - self._tail_max]
        if self._own:
            self._own -= 1
            return
        closes = self._tail_is(self.end_seq) or any(
            self._tail_is(s) for s in self.alt_end_seqs)
        if closes and not self._outside_block():
            self.in_thinking = False
            if not self._spent:
                self.done = True  # natural close - disarm, as on the plain path
        elif self.in_thinking and any(self._tail_is(s)
                                      for s in self.soft_end_seqs):
            self.in_thinking = False
            if not self._spent:
                self.done = True
        elif self.start_seq is not None and self._tail_is(self.start_seq):
            self.in_thinking = True
            self.count = 0
            # A reopen after a forced close is reclosed at the next round
            # boundary (budget-0 semantics, as in the processor).
            if self._spent:
                self._close_requested = True
        elif self.in_thinking:
            self.count += 1
        elif self._answer_pending and not _opens_marker(
                self._tail, self.start_seq):
            # A real answer token landed; stop counting closes as strikes.
            self._answer_pending = False
            self._strikes = 0

    def closing(self) -> bool:
        """Whether a forced close still has ids to observe."""
        return self._own > 0

    def take_first(self):
        """The id that replaces the first generated token, or None. When
        the prompt's reasoning already spends the budget, the close starts
        there and its rest goes out at the first round boundary. After a
        rewind, the first owed id goes out whatever the count."""
        if self._held:
            first, self._held = self._held[0], self._held[1:]
            return first
        if self.budget is None or self.count < self.budget:
            return None
        seq = self.take_forced()
        if not seq:
            return None
        self._held = seq[1:]
        return seq[0]

    def take_forced(self):
        """The close sequence to inject at this round boundary, or None.
        Consumes any pending ^T request, unless it hands out a held rest."""
        if self._held:
            # The rest of a close take_first began. Counted there.
            held, self._held = self._held, []
            return held
        requested = self._close_requested
        self._close_requested = False
        if self.done or not self.in_thinking:
            return None
        over = self.budget is not None and self.count >= self.budget
        if not (requested or over):
            return None
        if self._answer_pending:
            # Closed again without any answer in between: the model is
            # cycling open/close - stand down rather than fence with it.
            self._strikes += 1
            if self._strikes >= 3:
                self.done = True
                self._decisions.append((self._seen, requested))
                if not self._replaying:
                    _report_stand_down(self._forced_closes)
                return None
        if self._spent:
            seq = self.reclose_ids
        elif requested:
            seq = self.skip_ids
        else:
            seq = self.forced_ids
        self._spent = True
        self._answer_pending = True
        self._forced_closes += 1
        self.in_thinking = False
        self._own = len(seq)
        # Every sent token was observed before a boundary, so _seen is the
        # stream position of the close's first id.
        self._decisions.append((self._seen, requested))
        self._close, self._close_at = list(seq), self._seen
        return list(seq)


_CLOSE_CUT = ("thinking_budget: a resumed request joined other MTP requests "
              "in the middle of its forced close; the close is not finished")


def drop_mtp_hook(hook, *, warn=False) -> None:
    """Stand down a hook a loop dropped, so a later replay of its row
    cannot re-arm it. ``warn`` logs when it still owed a close."""
    if hook is None:
        return
    if warn and getattr(hook, "closing", None) is not None and hook.closing():
        _log.warning(_CLOSE_CUT)
    down = getattr(hook, "stand_down", None)
    if down is not None:
        down()


def make_mtp_finish_hook(
    tokenizer, *, budget=None, start_in_thinking=False, verbose=False,
    start_token=None, end_token=None, prompt_ids=None, prompt=None,
    tools=False, message=None, reasoning_ids=None,
):
    """Build the thinking-budget/^T hook for the owned MTP round loop, or
    ``None`` when the model's thinking delimiters can't be resolved (the
    budget is then ignored - warning when ``verbose`` - and the key is a
    silent no-op, matching the plain path). ``budget=None`` arms ^T only.
    Best-effort by design: a tokenizer the probe can't handle must not break
    MTP decode. ``prompt_ids`` (the prompt's token ids, a list or a 1-D
    array) lets a start marker that the prompt begins complete on the
    generated tokens. ``prompt`` (the rendered text, else ``prompt_ids``)
    picks the pair it opens when the template names several. ``tools`` is
    as in ``make_thinking_budget_processor``. ``message`` is forced ahead of
    the end marker on the budget close, and ``reasoning_ids`` (the whole
    prompt) seeds the count, as in the serve criteria."""
    if budget is not None and budget < 0:
        return None
    try:
        start_seq, end_seq = _thinking_token_seqs(
            tokenizer, start_token, end_token,
            prompt if prompt is not None else prompt_ids)
    except Exception:  # noqa: BLE001
        return None
    if not end_seq:
        if verbose and budget is not None:
            print(
                "[thinking-budget] no thinking-end token detected; "
                "ignoring thinking budget"
            )
        return None
    steer = [] if tools else answer_steer_ids(tokenizer, start_seq)
    reclose_ids, forced_ids, skip_ids = _forced_close_ids(
        tokenizer, budget, end_seq, steer,
        message_ids=budget_message_ids(tokenizer, message))
    if verbose and budget is not None:
        _announce_budget(tokenizer, budget, end_seq)
    alt_end_seqs = alias_end_seqs(tokenizer, end_seq)
    seed = (prompt_reasoning_tokens(
        reasoning_ids, start_seq, (tuple(end_seq),) + alt_end_seqs)
        if start_in_thinking and reasoning_ids is not None else 0)
    return MTPFinishThinking(
        end_seq=end_seq,
        skip_ids=skip_ids,
        reclose_ids=reclose_ids,
        forced_ids=forced_ids,
        budget=budget,
        start_seq=start_seq,
        start_in_thinking=start_in_thinking,
        prompt_ids=prompt_ids,
        alt_end_seqs=alt_end_seqs,
        soft_end_seqs=soft_end_seqs(tokenizer, start_seq),
        count_seed=seed,
    )


# --- ^T: finish thinking now -------------------------------------------------
#
# The chat REPL and `gmlx run` route Ctrl-T here. In a cooked (or cbreak) tty
# ^T is the BSD status character: the terminal driver turns it into SIGINFO,
# which install_finish_thinking_key catches; chat's mid-reply key listener
# also forwards a raw \x14 byte in case the status character is unset. Either
# way the in-flight generation's processor gets request_close() and the open
# thinking block is closed as if the budget had just run out.

_target = None  # the in-flight generation's processor, if any


def set_finish_key_target(processor) -> None:
    """Expose ``processor`` (may be None) to the ^T finish-thinking trigger
    for the duration of one generation; pair with clear_finish_key_target."""
    global _target
    _target = processor


def clear_finish_key_target() -> None:
    global _target
    _target = None


class FinishKeyUnsupported:
    """Armed as the ^T target on generation paths the key can't reach (the
    stock mlx-vlm MTP round exposes no forced-close seam; the owned engine
    re-arms with a real :class:`MTPFinishThinking`): pressing it then
    explains itself once instead of silently doing nothing."""

    def __init__(self, why: str):
        self.why = why
        self._told = False

    def note(self) -> None:
        if not self._told:
            self._told = True
            print(f"\n[^T] finish-thinking isn't available {self.why}",
                  file=sys.stderr)


def finish_thinking_now() -> bool:
    """Ask the in-flight generation to close its thinking block. True when a
    generation was listening (the request may still be a no-op if the model
    is not currently thinking)."""
    p = _target
    if p is None:
        return False
    if isinstance(p, FinishKeyUnsupported):
        p.note()
        return False
    if p.done:
        return False
    p.request_close()
    return True


def _quiet_kernel_status() -> None:
    # Besides SIGINFO, ^T makes the kernel print a "load: ..." status line
    # straight onto the tty, mid-stream; NOKERNINFO turns that off. Python's
    # termios doesn't export the flag, so use the <sys/termios.h> value. The
    # shell restores its own tty state at the next prompt.
    try:
        import termios
        nokerninfo = getattr(termios, "NOKERNINFO", 0x02000000)
        fd = sys.stdin.fileno()
        if not os.isatty(fd):
            return
        attrs = termios.tcgetattr(fd)
        attrs[3] |= nokerninfo
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
    except Exception:  # noqa: BLE001, S110 - cosmetic; never block generation
        pass


def install_finish_thinking_key() -> bool:
    """Route ^T (SIGINFO, Darwin/BSD) to ``finish_thinking_now``. Returns
    whether the handler is installed; False off-platform or off the main
    thread. Safe to call more than once."""
    if not hasattr(signal, "SIGINFO"):
        return False
    try:
        signal.signal(signal.SIGINFO, lambda signum, frame: finish_thinking_now())
    except ValueError:
        return False
    _quiet_kernel_status()
    return True
