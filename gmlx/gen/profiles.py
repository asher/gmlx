"""Built-in per-family sampling profiles ("intents").

Model vendors publish recommended sampling for each family -- and they disagree
(Gemma wants temperature 1.0 and degrades at low temperature; Qwen3.6 publishes
three distinct operating points; gpt-oss wants temperature 1.0 / top_p 1.0 plus
a reasoning-effort switch). This module is the single table of those
recommendations, keyed by GGUF architecture, and the resolver that turns
(family, intent) into profile groups.

How it reaches a request (see ``config.resolve_model``):

* Every model's family **base** group is the lowest sampling layer -- beneath
  ``server.defaults.profile``, so anything the user configures still wins.
* The **intents** (``coding``, ``creative``, ``instruct``, ``reasoning-*``) are
  addressable like user profiles: ``id@coding``, a request ``profile`` field,
  or ``run/chat --profile coding``. A family without a card-specific value for
  an intent resolves it to its own base (per Gemma's guidance, ``@coding`` on a
  Gemma model deliberately stays at temperature 1.0).
* A user profile with the same name shadows the built-in; ``extends: coding``
  composes over it; a per-model ``profiles:`` block tweaks it for one model.
* ``server: {family_defaults: false}`` switches all of this off.

Values are copied from the primary model cards (cited per family, retrieved
2026-07). Only card-backed numbers appear here; nothing is invented beyond the
``default`` family, which carries the historic scaffold defaults for unknown
architectures. Families never set ``max_tokens`` -- that stays a user concern.

Pure-Python and import-free: ``config.py`` imports this module, never the
reverse.
"""

from __future__ import annotations

import re

# Family table. Per family: the GGUF arches it covers (optionally refined by a
# general.name regex when one arch spans families), the base group, and the
# intent deltas (merged over base when that intent is addressed).
# Group shape mirrors a profile: {"sampling": {...}, "chat_template_kwargs": {...}}.
FAMILIES: dict[str, dict] = {
    # https://huggingface.co/Qwen/Qwen3.6-27B (+ 35B-A3B), 2026-07.
    # Base = "thinking mode, general tasks" (t=1.0/top_p=0.95/top_k=20).
    # presence_penalty differs between the 27B (0.0) and 35B-A3B (1.5) cards,
    # so the base omits it; the instruct point carries the shared 1.5.
    # Covers Qwen3.5 (same thinking/coding points) and Qwen3-Next.
    "qwen3.6": {
        "label": "Qwen3.5 / 3.6 / 3.8",
        "arches": ("qwen35", "qwen35moe", "qwen3next", "qwen4exp"),
        "base": {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                              "min_p": 0.0}},
        "intents": {
            # "thinking mode, precise coding tasks (e.g. WebDev)"
            "coding": {"sampling": {"temperature": 0.6, "top_p": 0.95,
                                    "top_k": 20, "min_p": 0.0}},
            # "instruct (or non-thinking) mode"
            "instruct": {
                "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20,
                             "min_p": 0.0, "presence_penalty": 1.5},
                "chat_template_kwargs": {"enable_thinking": False},
            },
        },
    },
    # https://huggingface.co/sensenova/SenseNova-Loop-9B generation_config.
    "sensenova-loop": {
        "label": "SenseNova Loop",
        "arches": ("sensenova_loop",),
        "base": {"sampling": {"temperature": 1.0, "top_p": 0.95}},
        "intents": {},
    },
    # https://huggingface.co/Qwen/Qwen3-30B-A3B (thinking/non-thinking), 2026-07.
    "qwen3": {
        "label": "Qwen3",
        "arches": ("qwen3", "qwen3moe", "qwen3vlmoe"),
        "base": {"sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20,
                              "min_p": 0.0}},
        "intents": {
            "instruct": {
                "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20,
                             "min_p": 0.0},
                "chat_template_kwargs": {"enable_thinking": False},
            },
        },
    },
    # https://huggingface.co/Qwen/Qwen2.5-7B-Instruct generation_config, 2026-07.
    "qwen2.5": {
        "label": "Qwen2 / Qwen2.5",
        "arches": ("qwen2", "qwen2moe"),
        "base": {"sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20,
                              "repetition_penalty": 1.05}},
        "intents": {},
    },
    # https://ai.google.dev/gemma/docs/core/model_card_4, 2026-07. One point
    # across use cases; the card warns low temperature degrades output, so no
    # coding/instruct deltas exist on purpose (they resolve to base).
    "gemma": {
        "label": "Gemma",
        "arches": ("gemma", "gemma2", "gemma3", "gemma3n", "gemma4",
                   "diffusion-gemma"),
        "base": {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}},
        "intents": {},
    },
    # https://github.com/openai/gpt-oss + gpt-oss-120b card, 2026-07.
    # top_k deliberately unset (the card says disable it). reasoning_effort is
    # a chat-template variable in the GGUF-embedded harmony template. The
    # markers are the full analysis header and its close, so a thinking
    # budget can find the block (the generation prompt ends at
    # <|start|>assistant).
    "gpt-oss": {
        "label": "gpt-oss",
        "arches": ("gpt-oss",),
        "base": {"sampling": {
            "temperature": 1.0,
            "top_p": 1.0,
            "thinking_start_token": "<|start|>assistant<|channel|>analysis<|message|>",
            "thinking_end_token": "<|end|>",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-medium": {"chat_template_kwargs": {"reasoning_effort": "medium"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
        },
    },
    # https://huggingface.co/zai-org/GLM-5.2 (+ GLM-4.x cards), 2026-07.
    "glm": {
        "label": "GLM",
        "arches": ("glm4", "glm4moe", "glm-dsa", "glm5-next", "glm5next"),
        "base": {"sampling": {"temperature": 1.0, "top_p": 0.95}},
        "intents": {},
    },
    # DeepSeek-R1 / V3 usage recommendations, 2026-07 (llama.cpp 'deepseek2'
    # also covers GLM MLA conversions, which tolerate these; 'deepseek4' is
    # V4 Flash, same recommended sampling per its model card).
    "deepseek": {
        "label": "DeepSeek",
        "arches": ("deepseek2", "deepseek4"),
        "base": {"sampling": {"temperature": 0.6, "top_p": 0.95}},
        "intents": {},
    },
    # DeepSeek-V4.1-Flash model card: t=1.0, top_p 0.95. Thinking
    # is on by default; the reasoning intents map onto the template's
    # numeric effort budget (low 50, high 75, max 100).
    "deepseek41": {
        "label": "DeepSeek V4.1",
        "arches": ("deepseek41",),
        "base": {"sampling": {"temperature": 1.0, "top_p": 0.95}},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
            "reasoning-max": {"chat_template_kwargs": {"reasoning_effort": "max"}},
        },
    },
    # https://huggingface.co/MiniMaxAI/MiniMax-M2.7, 2026-07.
    "minimax": {
        "label": "MiniMax",
        "arches": ("minimax-m2",),
        "base": {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 40}},
        "intents": {},
    },
    # M2's sampling. M3 thinks in <mm:think> tags; the server's stream
    # splitter and budget criteria read them from here.
    "minimax-m3": {
        "label": "MiniMax-M3",
        "arches": ("minimax-m3",),
        "base": {"sampling": {
            "temperature": 1.0, "top_p": 0.95, "top_k": 40,
            "thinking_start_token": "<mm:think>",
            "thinking_end_token": "</mm:think>",
        }},
        "intents": {},
    },
    # https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16, 2026-07.
    # Thinking is on by default. Nemotron 3.5 Bolt's template also takes
    # medium_effort, which asks for a shorter reasoning pass; older templates
    # ignore it.
    "nemotron": {
        "label": "Nemotron",
        "arches": ("nemotron_h_moe",),
        "base": {"sampling": {"temperature": 1.0, "top_p": 0.95}},
        "intents": {
            "instruct": {"chat_template_kwargs": {"enable_thinking": False}},
            "reasoning-medium": {"chat_template_kwargs": {"medium_effort": True}},
        },
    },
    # https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B
    # "Evaluation settings", 2026-11. Base is audio understanding (reasoning
    # on, 16,384-token reasoning budget); instruct is the transcription,
    # translation and language-identification point.
    "nemotron-transcribe": {
        "label": "Nemotron Transcribe",
        "arches": (),
        "base": {"sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 0,
                              "thinking_budget": 16384}},
        "intents": {
            "instruct": {
                "sampling": {"temperature": 0.0, "top_p": 1.0},
                "chat_template_kwargs": {"enable_thinking": False},
            },
        },
    },
    # https://huggingface.co/tencent/Hunyuan-A13B-Instruct, 2026-07.
    "hunyuan": {
        "label": "Hunyuan",
        "arches": ("hunyuan-moe",),
        "base": {"sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20,
                              "repetition_penalty": 1.05}},
        "intents": {},
    },
    # https://huggingface.co/tencent/Hy3 generation_config (t=0.9, top_p/top_k
    # off), 2026-07. The chat template's reasoning_effort takes
    # no_think/low/high (defaults to no_think; other values raise in-template).
    # The thinking tokens carry Hy3's ':opensource' tag suffix so the server's
    # open-think detection, budget criteria, and stream splitter see the
    # model's real markers instead of the '<think>' default.
    "hy3": {
        "label": "Hy3",
        "arches": ("hy_v3",),
        "base": {"sampling": {
            "temperature": 0.9,
            "thinking_start_token": "<think:opensource>",
            "thinking_end_token": "</think:opensource>",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
        },
    },
    # AngelSlim/Hy4-preview: the sampling values are the GGUF's own
    # general.sampling.*. reasoning_effort takes no_think/low/high; there is
    # no reasoning-none intent because the dialect `--thinking off` already
    # maps onto the template's no_think. The thinking tokens carry HY4's
    # ':6124c78e' tag suffix, which the open-think detection, the budget
    # criteria and the stream splitter all read.
    "hy4": {
        "label": "HY4",
        "arches": ("hyv4", "hy_v4"),
        "base": {"sampling": {
            "temperature": 0.9,
            "top_p": 1.0,
            "thinking_start_token": "<think:6124c78e>",
            "thinking_end_token": "</think:6124c78e>",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
        },
    },
    # https://huggingface.co/tencent/Hy4-flash: temperature 0.9, top_p 1.0,
    # which the GGUF's general.sampling.* repeats. HY4's think tags. The
    # template thinks at reasoning_effort high unless told otherwise, and
    # takes max as well; `--thinking off` maps onto its no_think.
    "hy4-flash": {
        "label": "Hy4-flash",
        "arches": ("hy_v4_flash",),
        "base": {"sampling": {
            "temperature": 0.9,
            "top_p": 1.0,
            "thinking_start_token": "<think:6124c78e>",
            "thinking_end_token": "</think:6124c78e>",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
            "reasoning-max": {"chat_template_kwargs": {"reasoning_effort": "max"}},
        },
    },
    # moonshotai/Kimi-K3 model card, 2026-07 (generation_config carries no
    # sampling): t=1.0; top_p 0.95 single-step, 1.0 agentic - ship the
    # conservative one. The
    # chat template's thinking_effort takes low/high/max (defaults to max;
    # other values raise in-template; there is no 'medium' despite the
    # template's own prose listing it). The XTML thinking markers are set so
    # the server's open-think detection, budget criteria, and stream splitter
    # see the model's real section tags.
    "kimi": {
        "label": "Kimi K3",
        "arches": ("kimi-k3",),
        "base": {"sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "thinking_start_token": "<|open|>think<|sep|>",
            "thinking_end_token": "<|close|>think<|sep|>",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"thinking_effort": "low"}},
            "reasoning-high": {"chat_template_kwargs": {"thinking_effort": "high"}},
            "reasoning-max": {"chat_template_kwargs": {"thinking_effort": "max"}},
        },
    },
    # moonshotai/Kimi-K2.7-Code model card, 2026-08: t=1.0 (Thinking mode),
    # top_p 0.95. K2.5/K2.7 convert to llama.cpp 'deepseek2', so a
    # general.name refinement splits them off the DeepSeek card's t=0.6.
    # Thinking is always on. The template opens a bare '<think>' after the
    # generation prompt, and the card states that you cannot disable it.
    # Thus there are no reasoning intents, and the default
    # '<think>'/'</think>' markers already apply.
    "kimi-k2": {
        "label": "Kimi K2",
        "arches": (),
        "base": {"sampling": {"temperature": 1.0, "top_p": 0.95}},
        "intents": {},
    },
    # https://huggingface.co/meta-models/Muse-Glimmer-30B "Best Practices",
    # 2026-08 (generation_config carries no sampling): t=1.0/top_p=0.95/top_k=64.
    # The chat template's reasoning_strength takes low/medium/high/xhigh and
    # defaults to high; it interpolates the value into the system prompt without
    # validating it. The reasoning channel's markers are set so the server's
    # open-think detection, budget criteria, and stream splitter see the real
    # header rather than the '<think>' default.
    "muse": {
        "label": "Muse Glimmer",
        "arches": ("muse-glimmer",),
        "base": {"sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "thinking_start_token": "<|start|>assistant to=self<|message|>",
            "thinking_end_token": "<|eom|>",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_strength": "low"}},
            "reasoning-medium": {"chat_template_kwargs": {"reasoning_strength": "medium"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_strength": "high"}},
            "reasoning-xhigh": {"chat_template_kwargs": {"reasoning_strength": "xhigh"}},
        },
    },
    # Meta Muse Glimmer 1.5 shares the 'muse-glimmer' GGUF arch and sampling
    # point (t=1.0, top_p=0.95, top_k=64), while its chat template spells the
    # reasoning control reasoning_effort (low/medium/high/xhigh, default xhigh)
    # and raises on any other value. Split off 'muse' by general.name.
    "muse-1.5": {
        "label": "Muse Glimmer 1.5",
        "arches": (),
        "base": {"sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "thinking_start_token": "<|start|>assistant to=self<|message|>",
            "thinking_end_token": "<|eom|>",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-medium": {"chat_template_kwargs": {"reasoning_effort": "medium"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
            "reasoning-xhigh": {"chat_template_kwargs": {"reasoning_effort": "xhigh"}},
        },
    },
    # Muse Spark: the sampling values are the GGUF's own general.sampling.*.
    # The chat template's reasoning_effort takes low/medium/high/xhigh,
    # defaults to xhigh and raises on any other value. The reasoning message
    # uses Glimmer's to=self header. A to=commentary message also ends at
    # <|eom|>, but it is content.
    "muse-spark": {
        "label": "Muse Spark",
        "arches": ("muse-spark",),
        "base": {"sampling": {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 64,
            "thinking_start_token": "<|start|>assistant to=self<|message|>",
            "thinking_end_token": "<|eom|>",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-medium": {"chat_template_kwargs": {"reasoning_effort": "medium"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
            "reasoning-xhigh": {"chat_template_kwargs": {"reasoning_effort": "xhigh"}},
        },
    },
    # IFM/K2-Horizon-36B model card, 2026-10 (generation_config carries no
    # sampling): t=1.0, top_p=0.95. The template takes reasoning_effort
    # high/medium/low, defaults to high, and pre-opens a different think
    # pair for each, so the family sets no markers: the prompt picks them.
    "k2-horizon": {
        "label": "K2 Horizon",
        "arches": ("k2-horizon",),
        "base": {"sampling": {"temperature": 1.0, "top_p": 0.95}},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-medium": {"chat_template_kwargs": {"reasoning_effort": "medium"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
        },
    },
    # reflection/Beam-1.0-501B-A23B generation_config.json, 2026-10:
    # t=0.7, top_p=0.99. Harmony channels, so the markers match gpt-oss.
    # The template's reasoning_effort takes minimal/low/medium/high/xhigh/
    # max and defaults to max.
    "beam": {
        "label": "Beam",
        "arches": ("beam",),
        "base": {"sampling": {
            "temperature": 0.7,
            "top_p": 0.99,
            "thinking_start_token": "<|start|>assistant<|channel|>analysis<|message|>",
            "thinking_end_token": "<|end|>",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-medium": {"chat_template_kwargs": {"reasoning_effort": "medium"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
        },
    },
    # RecursiveSI/flint generation_config.json, 2026-10: t=1.0, top_p 0.95,
    # top_k 20. <think> reasoning; the template has no thinking switch.
    "flint": {
        "label": "Flint",
        "arches": ("flint",),
        "base": {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
        "intents": {},
    },
    # Llama 3.x generation_config (t=0.6/top_p=0.9); SmolLM3 card matches
    # closely enough to share.
    "llama": {
        "label": "Llama",
        "arches": ("llama", "smollm3"),
        "base": {"sampling": {"temperature": 0.6, "top_p": 0.9}},
        "intents": {},
    },
    # Mistral-Small-3.x cards recommend a very low temperature, 2026-07.
    "mistral": {
        "label": "Mistral",
        "arches": ("mistral3",),
        "base": {"sampling": {"temperature": 0.15}},
        "intents": {},
    },
    # https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview model
    # card: temperature 1.0, top_p 1.0, min_p 0.005. The chat template's
    # reasoning_effort takes low, high or max, defaults to high and raises on
    # any other value. Thinking uses [THINK] and [/THINK].
    "nemochonk": {
        "label": "NemoChonk",
        "arches": ("nemochonk",),
        "base": {"sampling": {
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "thinking_start_token": "[THINK]",
            "thinking_end_token": "[/THINK]",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
            "reasoning-max": {"chat_template_kwargs": {"reasoning_effort": "max"}},
        },
    },
    # https://huggingface.co/thinkingmachines/Inkling-2-Mini, 2026-11:
    # temperature 1.0 with no truncation. The chat template's
    # reasoning_effort takes none, minimal, low, medium, high, xhigh, max or
    # a number from 0 to 0.99, defaults to 0.9 and raises on anything else.
    "inkling": {
        "label": "Inkling",
        "arches": ("inkling2", "inkling2_loop"),
        "base": {"sampling": {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "thinking_start_token": "<|message_model|><|content_thinking|>",
            "thinking_end_token": "<|end_message|>",
        }},
        "intents": {
            "reasoning-low": {"chat_template_kwargs": {"reasoning_effort": "low"}},
            "reasoning-medium": {"chat_template_kwargs": {"reasoning_effort": "medium"}},
            "reasoning-high": {"chat_template_kwargs": {"reasoning_effort": "high"}},
            "reasoning-max": {"chat_template_kwargs": {"reasoning_effort": "max"}},
        },
    },
    # Unknown architectures: the historic scaffold defaults, plus generic
    # intent deltas so @coding/@creative still mean something.
    "default": {
        "label": "generic",
        "arches": (),
        "base": {"sampling": {"temperature": 0.7, "top_p": 0.95}},
        "intents": {
            "coding": {"sampling": {"temperature": 0.3}},
            "creative": {"sampling": {"temperature": 1.0, "min_p": 0.05}},
            "instruct": {},
        },
    },
}

# Every intent name any family defines -- the set that is addressable as
# @intent on any model (a family without its own value resolves it to base).
BUILTIN_INTENTS: frozenset = frozenset(
    name for fam in FAMILIES.values() for name in fam["intents"]
)

_ARCH_TO_FAMILY: dict[str, str] = {
    arch: key for key, fam in FAMILIES.items() for arch in fam["arches"]
}

# Optional general.name refinement for arches that span sampling families.
# gmlx checks this before _ARCH_TO_FAMILY. The first hit wins.
_NAME_REFINEMENTS: tuple = (
    # (arch, regex-on-general.name, family-key)
    # Moonshot's K2 line is MLA + fine-grained MoE, so it converts to the same
    # 'deepseek2' arch as DeepSeek V2/V3 but ships a different card.
    ("deepseek2", r"(?i)\bkimi", "kimi-k2"),
    ("muse-glimmer", r"(?i)1\.5", "muse-1.5"),
    ("nemotron_h_moe", r"(?i)nemotron-3\.5-transcribe", "nemotron-transcribe"),
)


def detect_family(arch: str | None, name: str | None = None) -> str:
    """The family key for a GGUF's ``general.architecture`` (optionally refined
    by ``general.name``). Unknown/None arch -> ``"default"``."""
    if arch:
        for a, rx, key in _NAME_REFINEMENTS:
            if a == arch and name and re.search(rx, name):
                return key
        fam = _ARCH_TO_FAMILY.get(arch)
        if fam:
            return fam
    return "default"


def builtin_intents() -> frozenset:
    """All addressable built-in intent names."""
    return BUILTIN_INTENTS


def family_base(family: str | None) -> dict:
    """The family's base group (``{"sampling": ...}``); the ``default``
    family's when unknown/None."""
    fam = FAMILIES.get(family or "default", FAMILIES["default"])
    return fam["base"]


def family_intents(family: str | None) -> dict:
    """Every built-in intent resolved for ``family``: the family's own delta
    where the card defines one, else an empty delta (-> base). Deltas are
    merged over base by the caller."""
    fam = FAMILIES.get(family or "default", FAMILIES["default"])
    return {name: fam["intents"].get(name, {}) for name in BUILTIN_INTENTS}


def groups_for(family: str | None, intent: str | None = None) -> dict:
    """Merged ``{"sampling": ..., "chat_template_kwargs": ...}`` for a family
    (base, or base + intent delta). Unknown intent -> base unchanged."""
    base = family_base(family)
    delta = family_intents(family).get(intent or "", {})
    out = {
        "sampling": {**base.get("sampling", {}), **delta.get("sampling", {})},
        "chat_template_kwargs": {**base.get("chat_template_kwargs", {}),
                                 **delta.get("chat_template_kwargs", {})},
    }
    return {k: v for k, v in out.items() if v}


def describe() -> list[dict]:
    """The full table, one row per family: key, label, covered arches, base
    group, and per-intent resolved groups. Drives ``gmlx profiles``, the docs
    table, and the docs-drift test.

    A family that only a name refinement can reach lists the arch that it
    splits off, with the matching name. Without that name, the row would
    render as the catch-all, and you could not tell it from ``default``."""
    refined: dict[str, list[str]] = {}
    for arch, rx, key in _NAME_REFINEMENTS:
        refined.setdefault(key, []).append(f"{arch} named {rx}")
    rows = []
    for key, fam in FAMILIES.items():
        rows.append({
            "family": key,
            "label": fam["label"],
            "arches": list(fam["arches"]) + refined.get(key, []),
            "base": fam["base"],
            "intents": {name: groups_for(key, name)
                        for name in sorted(BUILTIN_INTENTS)},
        })
    return rows
