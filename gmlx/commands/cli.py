"""``gmlx run`` - generate text from, or benchmark, a GGUF K-quant model.

Loads any text-only GGUF directly (no conversion) into a kquant-native mlx-lm
model and either generates a completion, runs a prefill/decode benchmark, or
prints a load inventory (``--report-only``).
"""

from __future__ import annotations

import argparse
import enum
import os
import sys
import time

from .adapter_flag import add_adapter_flag, adapter_paths, duplicate_adapter
from .cvec_flag import (add_cvec_flags, cvec_paths, duplicate_cvec,
                        resolve_layer_range)


def _prog() -> str:
    """The command name shown in help/usage text - always ``gmlx`` (the console
    script; also the fallback when run as ``python -m gmlx``)."""
    return "gmlx"


def _parse_int_list(s: str, *, flag: str) -> list[int]:
    try:
        out = [int(x) for x in s.split(",") if x.strip()]
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"{flag}: not a comma-separated int list: {s!r} ({e})"
        )
    if not out:
        raise argparse.ArgumentTypeError(f"{flag}: empty list")
    return out


# Condensed --help. run/chat expose 70+ flags, most of which a first run never
# touches: -h/--help shows the everyday subset, --help-all keeps the full
# reference. Both verbs build their parsers with add_help=False and route
# through add_condensed_help.
class _HelpAllAction(argparse.Action):
    def __init__(self, option_strings, dest=argparse.SUPPRESS,
                 default=argparse.SUPPRESS, help=None):  # noqa: A002
        super().__init__(option_strings, dest=dest, default=default, nargs=0,
                         help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.print_help()
        parser.exit()


class _CondensedHelpAction(argparse.Action):
    def __init__(self, option_strings, dest=argparse.SUPPRESS,
                 default=argparse.SUPPRESS, help=None, core=()):  # noqa: A002
        super().__init__(option_strings, dest=dest, default=default, nargs=0,
                         help=help)
        self.core = tuple(core)

    def __call__(self, parser, namespace, values, option_string=None):
        print(format_condensed_help(parser, self.core), end="")
        parser.exit()


class _DtypeAction(argparse.Action):
    """Publish --dtype through the environment as soon as it parses.

    The activation dtype has to reach every loader entry point (the text
    load, the vision/audio towers, the MTP drafter load) and the module
    installer, which sit behind different call paths. Setting the variable
    the resolver already reads covers all of them without threading a kwarg
    through each signature, and keeps serve, which builds its model list
    from config rather than these flags, on the same mechanism.
    """

    def __call__(self, parser, namespace, values, option_string=None):
        from gmlx.load.dtypes import ENV_VAR  # local: keeps mlx off the --help path

        os.environ[ENV_VAR] = str(values)
        setattr(namespace, self.dest, values)


def format_condensed_help(ap: argparse.ArgumentParser, core) -> str:
    """The short help page: usage over just the core actions, the description,
    the core options, and a pointer at --help-all for the rest."""
    keys = set(core)
    shown = [a for a in ap._actions
             if (isinstance(a, (_CondensedHelpAction, _HelpAllAction))
                 or (keys & set(a.option_strings) if a.option_strings
                     else a.dest in keys))]
    n_more = sum(1 for a in ap._actions
                 if a not in shown and a.help != argparse.SUPPRESS)
    fmt = ap._get_formatter()
    # Pass the mutually exclusive groups so the usage line keeps its
    # `[--prompt STR | --prompt-file PATH]` bracketing. argparse skips any
    # group whose actions are not all present and adjacent in `shown`, so a
    # group split by the core filter degrades to plain optionals.
    fmt.add_usage(None, shown, ap._mutually_exclusive_groups)
    fmt.add_text(ap.description)
    fmt.start_section("common options")
    fmt.add_arguments(shown)
    fmt.end_section()
    fmt.add_text(
        f"{n_more} further flags cover sampling, the KV cache, speculative "
        f"decoding, and bigger-than-RAM streaming: `{ap.prog} --help-all` "
        f"lists them, docs/cli.md explains them.")
    return fmt.format_help()


def add_condensed_help(ap: argparse.ArgumentParser, core) -> None:
    """Install -h/--help (the everyday flags) and --help-all (everything)."""
    ap.add_argument("-h", "--help", action=_CondensedHelpAction, core=core,
                    help="Show the common options (this page) and exit.")
    ap.add_argument("--help-all", action=_HelpAllAction,
                    help="Show every option and exit.")


def add_verbosity_arg(ap: argparse.ArgumentParser) -> None:
    """Add ``-v/--verbose``. Shared by ``run`` and ``chat``."""
    ap.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Full load diagnostics instead of the progress spinner.",
    )


def mass_share(value) -> float:
    """Argparse type (and config normalizer helper) for a gate-mass share:
    a float in (0, 1]. Rejects at parse time so a bad value fails before the
    model load, not after it."""
    try:
        p = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"not a number: {value!r}")
    if not 0.0 < p <= 1.0:
        raise argparse.ArgumentTypeError(
            f"must be a mass share in (0, 1], got {value}")
    return p


def add_moe_expert_args(ap: argparse.ArgumentParser) -> None:
    """Add the lossy MoE fan-out flags. Shared by ``run`` and ``chat``; they
    only act on streamed MoE layers (--stream-experts / --stream-cpu)."""
    grp = ap.add_argument_group("MoE experts (lossy speed levers)")
    grp.add_argument(
        "--moe-experts",
        type=int,
        default=None,
        metavar="K",
        help="Lossy: cap the router at K experts per token on the "
        "streamed MoE layers (--stream-experts / --stream-cpu) - fewer "
        "experts means fewer expert bytes per prefill chunk / decode "
        "token, at a quality cost (outputs differ from the trained "
        "router). Composes with --moe-expert-mass.",
    )
    lossy = grp.add_mutually_exclusive_group()
    lossy.add_argument(
        "--moe-expert-mass",
        type=mass_share,
        default=None,
        metavar="P",
        help="Lossy: adaptive experts-per-token on the streamed MoE "
        "layers - each token keeps only the smallest set of its routed "
        "experts covering share P (0 < P <= 1) of the router's gate "
        "mass, so confident tokens read fewer expert bytes. Run "
        "--moe-expert-probe first to size P.",
    )
    lossy.add_argument(
        "--moe-expert-probe",
        action="store_true",
        help="Lossless probe for --moe-expert-mass: run at the trained "
        "fan-out while recording how many experts each token needed at "
        "candidate P values; prints decode and prefill tables at exit.",
    )
    grp.add_argument(
        "--moe-miss-shed",
        type=mass_share,
        default=None,
        metavar="P",
        help="Lossy: at decode, drop routed experts that would demand-miss "
        "the expert arena, lowest scores first, keeping at least share P "
        "(0 < P <= 1) of each token's gate mass. Targets IO stalls "
        "directly; resident experts are never dropped. Composes with "
        "--moe-expert-mass.",
    )
    grp.add_argument(
        "--moe-prestage",
        choices=("ranked", "keepers"),
        default=None,
        help="Lookahead prestage targeting; default ranked. ranked: "
        "rank-gated speculative "
        "reads with guess-grade eviction. keepers: filter predictions "
        "through the active --moe-miss-shed policy - would-be-shed "
        "experts are never read, and would-be-kept misses stage "
        "demand-grade, converting their future demand stalls into "
        "overlapped reads. Needs --moe-miss-shed.",
    )
    grp.add_argument(
        "--moe-layer-shed",
        type=float,
        default=None,
        metavar="P",
        help="Lossy: at decode, skip each streamed MoE layer's routed "
        "experts with probability P (0 < P < 1) per token. A shed layer "
        "still runs its shared expert or dense MLP. On a layer with "
        "neither, Muse Spark runs its top expert and other models run the "
        "layer in full.",
    )


def add_speculative_args(parser: argparse.ArgumentParser) -> None:
    """Add the MTP speculative-decoding flags. Shared by ``run`` and ``chat`` so
    the two parsers can't drift: this group was once ``run``-only, so a config's
    ``speculative: true`` was silently dropped on ``chat`` (``_apply_resolved_to_args``
    skips a setting whose dest the verb's parser never defined). Composing both
    parsers from one builder keeps the surface - and the config plumbing - in sync."""
    ap = parser.add_argument_group("speculative decoding (MTP)")
    ap.add_argument(
        "--speculative",
        "--mtp",
        action="store_true",
        default=None,  # None = unset (auto native-head detect); True/False = explicit
        help="Force MTP speculative decoding on. Native-head models "
        "(qwen3.5/3.6 'nextn') need no companion; gemma4 needs "
        "a --draft-gguf assistant. Native-head GGUFs auto-enable MTP even "
        "without this flag; pass it to force the path when a sampler flag "
        "would otherwise keep plain decoding (those flags are then dropped).",
    )
    ap.add_argument(
        "--no-speculative",
        "--no-mtp",
        action="store_true",
        help="Disable MTP speculative decoding. Overrides the native-head "
        "auto-enable and config 'speculative: true'; forces plain decoding.",
    )
    ap.add_argument(
        "--draft-gguf",
        default=None,
        metavar="PATH",
        help="Separate assistant-drafter GGUF (gemma4 two-GGUF MTP "
        "shape); implies --speculative. Native-head models "
        "(qwen3.5/3.6) need no companion.",
    )
    ap.add_argument(
        "--draft-block-size",
        type=int,
        default=None,
        metavar="N",
        help="Speculative block size. Each round drafts N-1 tokens and checks "
             "them in one N-token target pass. Raises or lowers the drafter's "
             "own default, up to the deepest block it can produce.",
    )
    ap.add_argument(
        "--native-mtp",
        action="store_true",
        help="Draft with the GGUF's own MTP head (qwen3.5/3.6/3.8 'nextn') "
        "even when a --draft-gguf or config draft_gguf companion is set. "
        "An external drafter otherwise wins. Error if the GGUF has no head.",
    )
    ap.add_argument(
        "--stochastic-mtp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Accept MTP drafts by p/q rejection sampling on sampled runs "
        "(the default): output follows the same distribution as "
        "non-speculative sampling but is not token-identical to it, and "
        "acceptance (so decode speed) rises at temp > 0. "
        "--no-stochastic-mtp accepts only exact matches, so a seeded run "
        "matches one without speculation. Greedy decoding stays "
        "token-identical either way.",
    )
    ap.add_argument(
        "--typical-accept",
        type=_parse_typical_accept_flag,
        default=None,
        metavar="EPS",
        help="Relaxed Medusa typical speculative acceptance threshold in "
        "[0, 1] on sampled runs (default 0, off and strictly lossless; for "
        "example 0.15). Accepts drafts with target probability "
        "p(d) >= min(eps, sqrt(eps) * exp(-H(p))) in addition to rejection "
        "sampling. Greedy decoding stays token-identical either way.",
    )


def _parse_typical_accept_flag(raw: str) -> float:
    import math

    try:
        v = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a finite float in [0, 1] (for example 0.15, or 0 to "
            f"disable), got {raw!r}"
        ) from None
    if not (math.isfinite(v) and 0.0 <= v <= 1.0):
        raise argparse.ArgumentTypeError(
            f"expected a finite float in [0, 1] (for example 0.15, or 0 to "
            f"disable), got {raw!r}"
        )
    return 0.0 if v == 0.0 else v


def add_config_profile_args(ap: argparse.ArgumentParser) -> None:
    """Add the config-resolution flags. Shared by ``run`` and ``chat``."""
    ap.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="Server config to resolve a model name against when the positional "
        "isn't a file on disk (default: the first existing default config). The "
        "matched model's path + sampling/template/load settings are applied.",
    )
    ap.add_argument(
        "--profile",
        default=None,
        metavar="NAME",
        help="Sampling profile: a built-in intent (coding, creative, instruct, "
        "reasoning-low/-medium/-high) resolved for the model's family, or - "
        "for a config-named model - any profile from the config. `model@NAME` "
        "is the inline spelling. See `gmlx profiles`.",
    )
    ap.add_argument(
        "--no-family-defaults",
        action="store_true",
        help="Don't seed the model family's recommended sampling (model-card "
        "defaults) for flags you didn't pass; keep argparse defaults "
        "(temp 0.0 = greedy). Env: GMLX_NO_FAMILY_DEFAULTS=1.",
    )


ROPE_FLAGS = ("rope_scaling", "rope_scale", "rope_freq_base",
              "rope_freq_scale", "yarn_orig_ctx", "yarn_ext_factor",
              "yarn_attn_factor", "yarn_beta_slow", "yarn_beta_fast")


def add_rope_args(ap: argparse.ArgumentParser, *, title: str = "rope scaling",
                  description: str = "Run past the trained context. Each "
                  "flag wins over its GGUF header key, as in llama.cpp."
                  ) -> None:
    """The rope scaling flags, with llama.cpp's names and meanings. Shared
    by ``run``, ``chat`` and ``serve``."""
    g = ap.add_argument_group(title, description)
    g.add_argument("--rope-scaling", choices=("none", "linear", "yarn"),
                   default=None,
                   help="Rope frequency scaling method (default: the GGUF "
                   "header's, else linear with factor 1).")
    g.add_argument("--rope-scale", type=float, default=None, metavar="N",
                   help="Rope context scaling factor: expands the context "
                   "by a factor of N.")
    g.add_argument("--rope-freq-base", type=float, default=None, metavar="N",
                   help="Rope base frequency (default: from the GGUF).")
    g.add_argument("--rope-freq-scale", type=float, default=None, metavar="N",
                   help="Rope frequency scaling factor: expands the context "
                   "by a factor of 1/N.")
    g.add_argument("--yarn-orig-ctx", type=int, default=None, metavar="N",
                   help="YaRN: original context size of the model (default: "
                   "the GGUF's, else its trained context).")
    g.add_argument("--yarn-ext-factor", type=float, default=None, metavar="N",
                   help="YaRN: extrapolation mix factor (default: 1 for "
                   "yarn, 0 otherwise; 0 is full interpolation).")
    g.add_argument("--yarn-attn-factor", type=float, default=None,
                   metavar="N",
                   help="YaRN: attention magnitude scale (default: 1).")
    g.add_argument("--yarn-beta-slow", type=float, default=None, metavar="N",
                   help="YaRN: high correction dim or alpha (default: 1).")
    g.add_argument("--yarn-beta-fast", type=float, default=None, metavar="N",
                   help="YaRN: low correction dim or beta (default: 32).")


def rope_override_from_args(args):
    """The rope options of a parsed command line, or None when none was
    given. Raises ``SystemExit`` with the reason on an invalid set."""
    from gmlx.load.rope_scaling import RopeOverride

    try:
        ov = RopeOverride.from_args(args)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    return None if ov.is_empty() else ov


def add_load_args(ap: argparse.ArgumentParser) -> None:
    """Add the loader/template flags. Shared by ``run`` and ``chat``."""
    ap.add_argument(
        "--arch", default=None, metavar="ARCH", help="Override architecture detection."
    )
    ap.add_argument(
        "--chat-template",
        default=None,
        metavar="STR|PATH",
        help="Inline Jinja chat template, or a path to a "
        ".jinja/.txt file, replacing the GGUF's template.",
    )
    ap.add_argument(
        "--chat-template-config",
        default=None,
        metavar="JSON",
        help="JSON of extra chat-template kwargs, e.g. '{\"enable_thinking\": false}'.",
    )
    ap.add_argument(
        "--thinking",
        choices=("on", "off", "adaptive"),
        default=None,
        help="Thinking-model reasoning switch (sets the template variable "
        "this model's template reads; 'adaptive' = MiniMax-style "
        "model-decides mode; default: the model's default).",
    )
    ap.add_argument(
        "--reasoning-effort",
        default=None,
        metavar="LEVEL",
        help="Reasoning-effort level for models that grade their thinking "
        "(gpt-oss/GLM: low|medium|high, Hy3: no_think|low|high; the "
        "template validates its own level names).",
    )
    ap.add_argument(
        "--no-remap",
        action="store_true",
        help="Skip GGUF->HF name remap (raw GGUF names).",
    )
    ap.add_argument(
        "--no-zero-copy",
        action="store_true",
        help="memcpy tensors out of the mmap instead of viewing.",
    )
    ap.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16"),
        default=None,
        action=_DtypeAction,
        metavar="DTYPE",
        help="Activation dtype for the model graph (default: auto). "
        "'auto' selects float16 on Apple GPUs that have no native bfloat16 "
        "arithmetic (M1, M2), and bfloat16 on all other devices. Also "
        "settable as GMLX_ACTIVATION_DTYPE, which serve reads too.",
    )
    add_rope_args(ap)


def add_sampling_args(parser: argparse.ArgumentParser) -> None:
    """Add the sampler flags. Shared by ``run`` and ``chat`` (chat also adjusts
    them live via the matching /commands)."""
    ap = parser.add_argument_group("sampling")
    ap.add_argument(
        "--temp",
        type=float,
        default=0.0,
        metavar="T",
        help="Sampling temperature (default 0.0 = greedy).",
    )
    ap.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        metavar="P",
        help="Nucleus sampling: keep the smallest token set with "
        "cumulative probability top-p (default 0.95; 1 = off).",
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=0,
        metavar="N",
        help="Sample only from the k most likely tokens (default 0 = off).",
    )
    ap.add_argument(
        "--min-p",
        type=float,
        default=0.05,
        metavar="P",
        help="Drop tokens below min-p x the top token's "
        "probability (default 0.05; 0 = off).",
    )
    ap.add_argument(
        "--repetition-penalty",
        type=float,
        default=0.0,
        metavar="X",
        help="Penalize recently generated tokens, e.g. 1.1 (default 0 = off).",
    )
    ap.add_argument(
        "--presence-penalty",
        type=float,
        default=0.0,
        metavar="X",
        help="Flat penalty on tokens already generated "
        "(OpenAI semantics; default 0 = off).",
    )
    ap.add_argument(
        "--frequency-penalty",
        type=float,
        default=0.0,
        metavar="X",
        help="Penalty scaled by each token's count so far "
        "(OpenAI semantics; default 0 = off).",
    )
    ap.add_argument(
        "--repetition-context-size",
        type=int,
        default=20,
        metavar="N",
        help="How many recent tokens the repetition penalty considers (default 20).",
    )
    ap.add_argument(
        "--xtc-probability",
        type=float,
        default=0.0,
        metavar="P",
        help="XTC sampling probability (default 0 = off). "
        "Text-only - ignored with --mmproj.",
    )
    ap.add_argument(
        "--xtc-threshold",
        type=float,
        default=0.0,
        metavar="T",
        help="XTC sampling threshold (default 0.0). Text-only - ignored with --mmproj.",
    )
    ap.add_argument(
        "--logit-bias",
        default=None,
        metavar="JSON",
        help="JSON token-id->bias map, e.g. '{\"128001\": -100}'.",
    )
    ap.add_argument(
        "--bias-rule",
        action="append",
        dest="bias_rules",
        default=None,
        metavar="RULE",
        help="Tokenizer-agnostic bias preset (no_emoji, ascii_only, no_cjk, "
        "or PRESET:SCOPE with scope all, thinking, or answer) or an inline "
        "JSON rule object such as '{\"preset\":\"no_emoji\",\"bias\":0}' or "
        "'{\"text\":\"As an AI\",\"bias\":-100,\"scope\":\"answer\","
        "\"match\":\"exact\"}'. Repeatable.",
    )
    ap.add_argument(
        "--text-bias",
        default=None,
        metavar="JSON",
        help="JSON text->bias map compiled against this model's tokenizer, "
        "mapping text to a number or {bias, scope, match} object, e.g. "
        "'{\"Wait\": {\"bias\": -1.5, \"scope\": \"thinking\"}, "
        "\"As an AI\": -100}'.",
    )
    ap.add_argument(
        "--dry-multiplier",
        type=float,
        default=0.0,
        metavar="X",
        help="DRY n-gram repetition penalty multiplier, e.g. 0.8 (default 0 = off).",
    )
    ap.add_argument(
        "--dry-base",
        type=float,
        default=1.75,
        metavar="B",
        help="DRY exponential growth base >= 1.0 (default 1.75).",
    )
    ap.add_argument(
        "--dry-allowed-length",
        type=int,
        default=2,
        metavar="N",
        help="Minimum repeated token span before DRY penalizes (default 2).",
    )
    ap.add_argument(
        "--dry-penalty-last-n",
        type=int,
        default=-1,
        metavar="N",
        help="Recent tokens scanned by DRY (-1 = whole context, 0 = off, default -1).",
    )
    ap.add_argument(
        "--dry-sequence-breaker",
        action="append",
        dest="dry_sequence_breakers",
        default=None,
        metavar="STR",
        help="Token text that resets DRY sequence matching. Repeatable "
        "(default: newline, ':', '\"', '*').",
    )
    ap.add_argument(
        "--thinking-loop-damping",
        type=float,
        default=0.0,
        metavar="X",
        help="Adaptive damping inside thinking blocks for repeated backtrack "
        "words (Wait, Hmm, Actually, ...), e.g. 1.0 (default 0 = off).",
    )
    ap.add_argument(
        "--thinking-soft-budget",
        type=int,
        default=None,
        metavar="N",
        help="Start nudging the thinking close marker at sentence boundaries "
        "after N reasoning tokens (-1 or unset = off).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="N",
        help="PRNG seed for reproducible sampling.",
    )


def add_kv_cache_args(parser: argparse.ArgumentParser) -> None:
    """Add the KV-cache + prefill memory knobs. Shared by ``run`` and ``chat``."""
    ap = parser.add_argument_group("KV cache & prefill memory")
    ap.add_argument(
        "--max-kv-size",
        type=int,
        default=None,
        metavar="N",
        help="Cap the KV cache size (rotating cache above it).",
    )
    ap.add_argument(
        "--kv-bits",
        type=int,
        default=None,
        metavar="N",
        help="Quantize the KV cache to this many bits (e.g. 8 or 4) - "
        "2-4x cache memory cut at long context; off by default.",
    )
    ap.add_argument(
        "--kv-group-size",
        type=int,
        default=64,
        metavar="N",
        help="KV-cache quantization group size (default 64).",
    )
    ap.add_argument(
        "--kv-quant-scheme",
        choices=("auto", "uniform", "kvarn"),
        default=None,
        help="KV-cache quantization scheme for --kv-bits. 'auto' "
        "(default) picks kvarn on recurrent and sliding-window models "
        "and affine elsewhere, and prints its pick. 'uniform' is affine. "
        "'kvarn' is variance-normalized quantization, kv8-class quality "
        "at 6 bits, with the first tokens and the last --kv-tail-tokens "
        "kept fp16; set alone, it quantizes at 6 bits, and it accepts "
        "2/3/4/5/6/8.",
    )
    ap.add_argument(
        "--kv-tail-tokens",
        type=int,
        default=1024,
        metavar="N",
        help="kvarn precision tail: the most recent N tokens also stay "
        "fp16 (a multiple of 128; 0 disables; default 1024). Only "
        "applies under --kv-quant-scheme kvarn.",
    )
    ap.add_argument(
        "--quantized-kv-start",
        type=int,
        default=0,
        metavar="N",
        help="Keep the KV cache fp16 until it holds N tokens, then "
        "quantize all of it (default 0 = from the start).",
    )
    ap.add_argument(
        "--prefill-step-size",
        type=int,
        default=None,
        metavar="N",
        help="Prefill chunk size in tokens - lower it to cap "
        "peak memory on long prompts (default 2048; streaming "
        "--stream-experts / --stream-cpu models default to 8192).",
    )


def add_vlm_shared_args(ap: argparse.ArgumentParser) -> None:
    """Add the VLM/thinking knobs both verbs expose. Shared by ``run`` and ``chat``."""
    ap.add_argument(
        "--resize-shape",
        default=None,
        metavar="N|WxH",
        help="Resize images before encoding (VLM mode), e.g. "
        "448 or 672x448 - controls soft-token count.",
    )
    ap.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        metavar="N",
        help="Cap thinking tokens: force </think> after ~N reasoning tokens "
        "(text + VLM modes; no-op when thinking is disabled).",
    )
    ap.add_argument(
        "--thinking-start-token",
        default=None,
        metavar="STR",
        help="Reasoning open marker, for a model whose spelling is not "
        "detected from its template (default: detected).",
    )
    ap.add_argument(
        "--thinking-end-token",
        default=None,
        metavar="STR",
        help="Reasoning close marker, the tag --thinking-budget forces "
        "(default: detected).",
    )


def add_placement_args(ap: argparse.ArgumentParser) -> None:
    """Add the execution-placement knobs (the disk-streaming placements, the
    lossy MoE fan-out group, and the feeders). Shared by ``run`` and ``chat``."""
    grp = ap.add_argument_group("model placement (bigger-than-RAM streaming)")
    placement = grp.add_mutually_exclusive_group()
    placement.add_argument(
        "--stream-experts",
        action="store_true",
        help="Run an over-RAM MoE by streaming its experts from disk: "
        "the every-token layers - attention, norms, routers, shared "
        "experts, embeddings - and the KV cache stay on GPU; the "
        "routed-expert stacks (~90%% of MoE bytes) stay file-backed, "
        "with decode served from a wired popularity-managed GPU "
        "expert arena (misses read from the GGUF) and the CPU "
        "stream as fallback. A model that fits streams too, but decodes "
        "faster without it.",
    )
    placement.add_argument(
        "--stream-cpu",
        action="store_true",
        help="Run the whole model on the CPU device, every weight "
        "streamed: weights stay mmap-backed, so the page cache "
        "streams them from disk on demand. Loads models the GPU "
        "wired limit can't hold, and on Apple Silicon decoding "
        "the every-token layers on CPU too beats handing every "
        "layer across the GPU<->CPU boundary. Expert prefetch + "
        "wide prefill chunks stay on for MoE models past the "
        "wired budget.",
    )
    add_moe_expert_args(ap)
    grp.add_argument(
        "--prefill-feeder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Faster prompt processing for streaming models "
        "(--stream-experts / --stream-cpu past the wired budget): "
        "stage each prefill layer's expert stacks straight from the "
        "GGUF into GPU-visible ring slots instead of through the "
        "page cache. Default on; --no-prefill-feeder falls back to "
        "page-cache prefetch.",
    )
    grp.add_argument(
        "--decode-feeder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Faster decode for --stream-experts models: keep the "
        "most-used experts in a wired, popularity-managed GPU arena "
        "and read only the misses from the GGUF at SSD queue depth. "
        "Default on for --stream-experts (needs the every-token "
        "layers on GPU, so never under --stream-cpu); "
        "GMLX_DECODE_ARENA_GB caps the arena size.",
    )
    grp.add_argument(
        "--stream-fast-disk",
        choices=("auto", "on", "off"),
        default=None,
        help="Streamed-decode prefetch recipe (--stream-experts only). "
        "Speculative expert reads are worth their bandwidth only where "
        "demand misses leave some: 'auto' (default) measures the drive at "
        "load and takes the aggressive recipe above "
        "GMLX_DECODE_FAST_DISK_GBPS (predictions evict by popularity, the "
        "serve-time barrier joins only what the call routes to, prestage "
        "reads at normal disk priority), demoting itself if the drive turns "
        "out saturated. 'on' / 'off' pin it.",
    )
    grp.add_argument(
        "--gpu-keepwarm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Hold GPU clocks up during streamed decode with a tiny "
        "background heartbeat kernel. Streamed decode idles the GPU "
        "between per-layer bursts and each burst pays the clock ramp; "
        "the heartbeat removes that (lossless, costs a few watts while "
        "decoding; parks after GMLX_KEEPWARM_IDLE_S seconds idle, "
        "default 1). On by default with the decode feeder; "
        "--no-gpu-keepwarm turns it off.",
    )


# MTP / speculative auto-enable (shared by run + chat)
# Native-head GGUFs (qwen3.5/3.6 'nextn') auto-enable MTP speculative decoding so
# the win is on by default. It stays a pure speed win: auto engages only when the
# user set nothing the MTP verify walk can't honor (otherwise it defers to plain
# decoding so the requested flag still takes effect). Explicit --speculative/--mtp
# forces it (dropping those flags with a warning); --no-speculative/--no-mtp forces
# plain decoding. serve/discovery resolve the same notion via 'speculative: auto'.


def mtp_dropped_run_flags(args) -> list[str]:
    """run flags the MTP verify walk can't honor. Drives the drop-with-warning
    on the MTP path: MTP stays on, --no-mtp honors these via plain decoding.
    The sampler settings, logit bias and penalties apply on MTP."""
    pairs = (
        ("--stop", args.stop is not None),
        # --kv-bits/--kv-group-size/--kv-quant-scheme are handled on the MTP
        # path itself (pooled packing or kvarn where the arch supports it,
        # an accurate note where it doesn't), so they are not listed here.
        ("--quantized-kv-start", args.quantized_kv_start != 0),
        ("--max-kv-size", args.max_kv_size is not None),
        ("--over-generation", args.over_generation != 0),
        ("--inject-critique", args.inject_critique is not None),
        # --thinking-budget and --prefill-step-size are honored on the MTP path
        # (owned rounds inject the forced close at round boundaries and pass
        # prefill_step_size to the chunked prefill), so they are not listed.
    )
    return [name for name, on in pairs if on]


def mtp_dropped_chat_flags(args) -> list[str]:
    """chat MTP-incompatible flags. Narrower than run: the chat MTP path keeps
    --system-prompt (baked into the templated turn) and --stop (post-hoc stream
    filter), so only the KV knobs below are lost."""
    pairs = (
        # --kv-bits/--kv-group-size: handled on the MTP path (see
        # mtp_dropped_run_flags).
        ("--quantized-kv-start", args.quantized_kv_start != 0),
        ("--max-kv-size", args.max_kv_size is not None),
        # --thinking-budget: honored on the MTP path (see
        # mtp_dropped_run_flags).
    )
    return [name for name, on in pairs if on]


def _mtp_hard_incompatible(args) -> str | None:
    """A flag that can't run on the text-only MTP path at all (not merely dropped):
    auto defers, and an explicit --speculative plus one of these errors upstream.

    ``--stream-experts`` is NOT here: streaming composes with MTP (the
    decode-feeder arena serves any call <= its token cap, which covers the
    verify widths, and the drafter block stays resident) - the run/bench
    entry points apply placement after ``load_mtp_model``. ``--adapter`` is
    not here either: the live LoRA installs on the MTP target's trunk and
    verify runs against the adapted target, so speculation stays lossless.
    ``--stream-cpu`` stays blocked: the verify forward on the CPU stream is
    untested."""
    for name, on in (
        ("--mmproj", getattr(args, "mmproj", None) is not None),
        ("--stream-cpu", getattr(args, "stream_cpu", False)),
        ("--moe-experts", getattr(args, "moe_experts", None) is not None),
        ("--moe-expert-mass", getattr(args, "moe_expert_mass", None) is not None),
        ("--moe-expert-probe", getattr(args, "moe_expert_probe", False)),
        ("--moe-miss-shed", getattr(args, "moe_miss_shed", None) is not None),
        ("--moe-layer-shed", getattr(args, "moe_layer_shed", None) is not None),
    ):
        if on:
            return name
    return None


def _has_native_mtp_head(gguf_path: str) -> bool:
    """Header peek (cheap on multi-GB files; Qwen4 files also read the
    tensor tables): does this GGUF carry a native MTP head ('nextn'
    layers)? Rides discovery's stat-validated header cache, so this and the
    family-defaults probe share one read; the verdict matches
    serve/discovery exactly."""
    try:
        from gmlx.load.discovery import header_meta

        meta = header_meta(gguf_path)
    except Exception:
        return False
    if not (meta and meta.get("kind") == "model" and meta.get("mtp")):
        return False
    # A Qwen4 quant may strip the head and keep the header key; the loader
    # then takes a companion, so the tensors decide here too.
    import gmlx.load.arch_table as arch_table
    from gmlx.load.config_synth import GGUF_ARCH_TO_MODEL_TYPE
    from gmlx.load.discovery import carries_nextn_block

    model_type = GGUF_ARCH_TO_MODEL_TYPE.get(meta.get("arch") or "")
    if model_type in arch_table.IN_FILE_HEAD_MODEL_TYPES:
        return carries_nextn_block(gguf_path)
    return True


def resolve_speculative(args, gguf_path: str) -> tuple[bool, str]:
    """Decide whether run/chat takes the MTP path, plus a note to print.

    Precedence: --no-speculative/--no-mtp (off) > --native-mtp (the head; drops a
    configured draft_gguf) > explicit --speculative/--mtp or --draft-gguf (on) >
    auto, which a config entry's draft_gguf under ``speculative: auto`` takes
    too. Auto enables MTP iff the load has a drafter to take and no
    hard-incompatible flag (--mmproj/--adapter/--stream-cpu/--moe-*) is set:
    for a companion-only family (``_companion_only``) only its companion
    drafter, never the head its header may declare; else a native head, or
    the companion ``_companion_drafter`` finds. Sampler flags the MTP walk
    can't honor are dropped with a warning at generation (--no-mtp honors
    them via plain decoding), not deferred. The note is empty when the user was
    explicit."""
    if getattr(args, "no_speculative", False):
        return False, ""
    if getattr(args, "native_mtp", False):
        apply_native_mtp(args, gguf_path)
        return True, ""
    spec = getattr(args, "speculative", None)
    draft = getattr(args, "draft_gguf", None)
    auto_draft = bool(draft) and getattr(args, "draft_gguf_auto", False)
    if spec or (draft and not auto_draft):
        return True, ""
    if spec is False:
        # Explicit opt-out from a config model ('speculative: false'); not auto.
        return False, ""
    # auto from here (spec is None): a native head always enables MTP (sticky).
    # Flags the verify walk can't honor are dropped with a warning at generation
    # (set --no-mtp to honor them via plain decoding) -- not deferred, so a
    # habitual penalty never silently disables MTP. Only the hard-incompatible
    # flags above (--mmproj/--adapter/--stream-cpu/...) force plain decoding.
    if _mtp_hard_incompatible(args) or getattr(args, "stream_experts", False):
        # Streaming decode: auto-MTP stays off (measured wash at typical
        # no-think acceptance, and verify widths add miss IO); explicit
        # --speculative/--mtp above still opts in. An auto drafter file
        # goes too, unless a VLM's text turns may take it
        # (_vlm_mtp_drafter_available).
        if getattr(args, "mmproj", None) is None:
            args.draft_gguf = None
        return False, ""
    if auto_draft:
        return True, ""
    head = _has_native_mtp_head(gguf_path)
    if not head or _companion_only(gguf_path):
        # A companion-only family's load takes its companion and never the
        # head its header declares (DeepSeek-V4 declares one), so with no
        # companion auto stays off and the model loads plain.
        companion = _companion_drafter(gguf_path)
        if companion is None:
            return False, (_no_companion_note(gguf_path) if head else "")
        return True, (
            f"[mtp] companion MTP drafter detected "
            f"({os.path.basename(companion)}) -> speculative decoding on "
            "(--no-mtp to disable)"
        )
    note = ("[mtp] native MTP head detected -> speculative decoding on "
            "(--no-mtp to disable)")
    sibling = _sibling_drafter(gguf_path)
    if sibling:
        note += (f"; sibling drafter {os.path.basename(sibling)} found, pass "
                 "--draft-gguf to use it")
    return True, note


def apply_native_mtp(args, gguf_path: str) -> None:
    """``--native-mtp``: the head drafts; a configured companion is dropped.
    Exits when the GGUF carries no head, rather than decoding plain."""
    if not _has_native_mtp_head(gguf_path):
        print(f"error: --native-mtp: no native MTP head (nextn) in {gguf_path}",
              file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "draft_gguf", None):
        if _companion_only(gguf_path):
            # The load of this family takes the companion it finds and
            # never the head its header declares.
            print(f"[mtp] --native-mtp: {os.path.basename(args.draft_gguf)} "
                  "dropped; this model drafts only with the companion drafter "
                  "its load finds, never a head")
        else:
            print(f"[mtp] --native-mtp: using the head; companion drafter "
                  f"{os.path.basename(args.draft_gguf)} not loaded")
        args.draft_gguf = None
    args.speculative = True


def _sibling_drafter(gguf_path: str) -> str | None:
    """A same-directory companion drafter for a native-head target that the
    user did not configure (auto stays on the head). Header-cache peeks."""
    try:
        import gmlx.load.arch_table as arch_table
        import gmlx.load.config_synth as config_synth
        from gmlx.load.discovery import find_mtp_companion, header_meta

        meta = header_meta(gguf_path)
        mt = config_synth.GGUF_ARCH_TO_MODEL_TYPE.get((meta or {}).get("arch") or "")
        arches = arch_table.drafter_arches(mt) if mt else ()
        return find_mtp_companion(gguf_path, arches) if arches else None
    except Exception:
        return None


def _companion_drafter(gguf_path: str) -> str | None:
    """The companion drafter of a companion-only family
    (``MTP_COMPANION_AUTO_MODEL_TYPES``), or for a target with no native
    head its NextN sidecar or the drafter in a marked sibling repo
    (``<repo>-LiLiCorr-GGUF``). Each
    auto-enables MTP on the text path and VLM text-only MTP alike. The loader
    re-resolves the same path when draft_gguf_path is not given. Narrower
    than :func:`_sibling_drafter` on purpose: qwen3_5's native head wins over
    a sidecar, so a DFlash2 companion stays explicit ``--draft-gguf``.
    Header-cache peeks only."""
    try:
        from gmlx.load.discovery import companion_drafter, header_model_type

        return companion_drafter(header_model_type(gguf_path), gguf_path)
    except Exception:
        return None


def _companion_only(gguf_path: str) -> bool:
    """Whether the GGUF is of a family whose MTP load always takes a
    companion drafter (``MTP_COMPANION_AUTO_MODEL_TYPES``) and refuses
    without one, whatever head its header declares, unless the file
    carries a head its load drafts with (``discovery.companion_only``).
    Header-cache peek."""
    try:
        from gmlx.load.discovery import companion_only, header_model_type

        return companion_only(header_model_type(gguf_path), gguf_path)
    except Exception:
        return False


def _no_companion_note(gguf_path: str) -> str:
    """The line that says why auto MTP is off for a companion-only family
    that declares a head and has no companion drafter."""
    try:
        from gmlx.load.discovery import header_model_type

        family = header_model_type(gguf_path) or "this model"
    except Exception:
        family = "this model"
    return (f"[mtp] {family} drafts only with a companion drafter GGUF and "
            "none was found beside the model or in an MTP folder -> "
            "speculative decoding off (--draft-gguf <path> to use one)")


def _images_draft(args) -> bool:
    """Whether a drafted run takes this run's images as prompt rows: the
    family places image rows at plain positions
    (``IMAGE_ROW_DRAFT_MODEL_TYPES``) and no resize is asked for."""
    if getattr(args, "resize_shape", None):
        return False
    try:
        import gmlx.load.arch_table as arch_table
        import gmlx.load.config_synth as config_synth
        from gmlx.load.discovery import header_meta

        arch = (header_meta(args.gguf) or {}).get("arch") or ""
    except Exception:
        return False
    return (config_synth.GGUF_ARCH_TO_MODEL_TYPE.get(arch)
            in arch_table.IMAGE_ROW_DRAFT_MODEL_TYPES)


def _media_drafts(args) -> bool:
    """Whether a --mmproj run's media let it take the drafted path: no image
    unless the family drafts on images (``_images_draft``), and no audio
    unless a speech encoder hears it (``speech_prompt``)."""
    images, audios = _media_inputs(args)
    hears = not audios or is_speech_encoder(args.mmproj)
    return hears and (not images or _images_draft(args))


def _vlm_mtp_decision(args) -> tuple[bool, str]:
    """Whether a ``--mmproj`` (VLM) load should also build an MTP drafter so
    text-only requests take the fast path (image/audio requests stay on plain
    VLM), plus the line to print when auto leaves it out, as
    :func:`resolve_speculative` returns one.

    A drafter is available from a ``--draft-gguf`` companion (gemma4
    assistant, DFlash/DFlash2, qwen4exp-mtp), a native MTP head in the LLM
    GGUF (qwen3.5/3.6 ``nextn``), or an autodetected companion for a
    companion-only family (same auto domain as the text path). Under auto a
    companion-only family counts only its companion, as its load never takes
    the head its header declares, and a header that declares one gets the
    ``_no_companion_note``; an explicit --speculative keeps the load and its
    refusal. ``--no-mtp`` /
    config ``speculative: false`` opts out. Unlike :func:`resolve_speculative`,
    ``--mmproj`` is expected here (it's the VLM path), not a blocker - the
    adapter/cpu*/offload conflicts are already rejected before dispatch, so
    only the drafter source and the on/off toggle matter."""
    if getattr(args, "no_speculative", False):
        return False, ""
    if getattr(args, "native_mtp", False):
        apply_native_mtp(args, args.gguf)
        return True, ""
    draft = getattr(args, "draft_gguf", None)
    auto_draft = bool(draft) and getattr(args, "draft_gguf_auto", False)
    if draft and not auto_draft:
        return True, ""  # explicit --draft-gguf companion drafter
    if getattr(args, "speculative", None) is False:
        return False, ""  # explicit config opt-out
    if draft:
        return True, ""  # auto-configured companion drafter
    if (getattr(args, "speculative", None) is None
            and _companion_only(args.gguf)):
        if _companion_drafter(args.gguf) is not None:
            return True, ""
        return False, (_no_companion_note(args.gguf)
                       if _has_native_mtp_head(args.gguf) else "")
    return (_has_native_mtp_head(args.gguf)
            or _companion_drafter(args.gguf) is not None), ""


def _vlm_mtp_drafter_available(args) -> bool:
    """The verdict of :func:`_vlm_mtp_decision`."""
    return _vlm_mtp_decision(args)[0]


def _build_parser(prog: str = "gmlx run") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog,
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )
    add_condensed_help(ap, (
        "gguf", "--prompt", "--prompt-file", "--max-tokens", "--temp",
        "--top-p", "--min-p", "--stop", "--config", "--profile",
        "--system-prompt", "--reasoning", "--thinking", "--mmproj",
        "--image", "--max-kv-size", "--stream-experts", "--verbose",
    ))
    ap.add_argument("gguf", help="Path to the GGUF file (sharded ok).")
    prompt_group = ap.add_mutually_exclusive_group()
    prompt_group.add_argument(
        "--prompt",
        default="Hello, world!",
        metavar="STR",
        help="Generation prompt (default: 'Hello, world!').",
    )
    prompt_group.add_argument(
        "--prompt-file",
        default="",
        metavar="PATH",
        help="Read the prompt from a file (mutually exclusive with --prompt).",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        metavar="N",
        help="Decode-token cap; default: generate until the model stops. "
        "Pass N to cap the reply.",
    )
    add_sampling_args(ap)
    ap.add_argument(
        "--stop",
        action="append",
        default=None,
        metavar="STR",
        help="Stop sequence - generation ends (trimmed) when it "
        "appears. Repeatable. Text-only - ignored with "
        "--mmproj.",
    )
    ap.add_argument(
        "--system-prompt",
        default=None,
        metavar="STR",
        help="System message for the chat template.",
    )
    ap.add_argument(
        "--reasoning",
        choices=("show", "hide", "raw"),
        default="show",
        help="How to display a reasoning model's thinking: 'show' styles it "
        "under a label and strips the control markers (default), 'hide' drops "
        "it and prints only the answer, 'raw' passes everything through "
        "verbatim. Display-only - image (--image/--audio) requests print raw.",
    )
    add_kv_cache_args(ap)
    add_vlm_shared_args(ap)

    exp = ap.add_argument_group("experimental")
    exp.add_argument(
        "--over-generation",
        type=int,
        default=0,
        metavar="N",
        help="Force N continuation tokens past the stop token, or cap an "
        "injected critique reply (default 0 = off). Experimental.",
    )
    exp.add_argument(
        "--inject-critique",
        nargs="?",
        const="List any bugs or issues in the code you just wrote.",
        default=None,
        metavar="TEXT",
        help="After the stop, inject a follow-up turn and answer it from the "
        "cache; bare flag asks for bugs. Experimental.",
    )
    exp.add_argument(
        "--inject-no-thinking",
        action="store_true",
        help="Render the injected critique with enable_thinking=False "
        "(effective only where the template gates thinking by it). Experimental.",
    )
    exp.add_argument(
        "--over-temp",
        type=float,
        default=None,
        help="Sampling temperature for the continuation (default: --temp). "
        "Experimental.",
    )
    exp.add_argument(
        "--over-top-p",
        type=float,
        default=None,
        help="top-p for the continuation (default: --top-p). Experimental.",
    )
    exp.add_argument(
        "--over-top-k",
        type=int,
        default=None,
        metavar="N",
        help="top-k for the continuation (default: --top-k). Experimental.",
    )
    exp.add_argument(
        "--over-min-p",
        type=float,
        default=None,
        help="min-p for the continuation (default: --min-p). Experimental.",
    )
    exp.add_argument(
        "--over-generation-log",
        default=None,
        metavar="PATH",
        help="Append a JSONL probe record per run for analysis. Experimental.",
    )
    exp.add_argument(
        "--over-label",
        default=None,
        metavar="TAG",
        help="Tag the probe record to pair free vs injected runs in the "
        "rollup (defaults to pairing by prompt). Experimental.",
    )

    add_config_profile_args(ap)
    ap.add_argument(
        "--hf-source",
        default=None,
        metavar="ID|DIR",
        help="Load config (and, with --mmproj, the image processor + "
        "chat template) from this HF id / local dir instead of "
        "synthesizing it from GGUF metadata. Optional override.",
    )
    mmproj_group = ap.add_mutually_exclusive_group()
    mmproj_group.add_argument(
        "--mmproj",
        default=None,
        metavar="PATH",
        help="Vision projector GGUF (general.architecture=clip). "
        "Pairs a vision tower with the K-quant LLM GGUF "
        "to load a vision-language model. The image processor + "
        "chat template are synthesized from the GGUFs; "
        "--hf-source overrides that if needed.",
    )
    mmproj_group.add_argument(
        "--no-mmproj",
        action="store_true",
        help="Load the text model only, without the mmproj that the "
        "config gives this model.",
    )
    ap.add_argument(
        "--image",
        default=None,
        metavar="PATH|URL",
        help="Image to prepend to the prompt (VLM mode; repeatable "
        "by passing a comma-separated list).",
    )
    ap.add_argument(
        "--audio",
        default=None,
        metavar="PATH|URL",
        help="Audio to prepend to the prompt (omni mmproj with an "
        "audio tower; repeatable via a comma-separated list).",
    )
    ap.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Pass the prompt verbatim, even if a chat template "
        "exists (for base / non-instruct models).",
    )
    from gmlx.commands import speech_run

    speech_run.add_args(ap)
    add_load_args(ap)
    add_placement_args(ap)
    ap.add_argument(
        "--asr",
        default=None,
        metavar="PATH",
        help="Speech companion GGUF for a model that reads audio through "
        "one (Granite Switch). Found beside the model when not given.",
    )
    ap.add_argument(
        "--no-asr",
        action="store_true",
        help="Pair no speech companion, even one found beside the model.",
    )
    add_adapter_flag(
        ap,
        help="GGUF LoRA adapter applied live over the base at load, at "
        "this strength (default 1); base stays K-quant, no merge. Repeat "
        "for more adapters. Text path only (not --mmproj).",
    )
    add_cvec_flags(
        ap,
        help="GGUF control vector applied to the residual stream at load, "
        "at this strength (default 1, negative values invert steering). "
        "Repeat to sum multiple vectors. Text path only (not --mmproj).",
    )

    add_speculative_args(ap)
    add_verbosity_arg(ap)

    ap.add_argument(
        "--report-only",
        action="store_true",
        help="Load + print inventory (and, with --chat-template / "
        "default, the rendered prompt); skip model build.",
    )
    ap.add_argument(
        "--bench",
        default="",
        metavar="LIST",
        help="Comma-separated prompt lengths (e.g. 512,4096,16384); "
        "prints a prefill/decode tok/s table.",
    )
    ap.add_argument(
        "--bench-depths",
        default="",
        metavar="LIST",
        help="Comma-separated context depths (e.g. 0,4096,16384); "
        "reports tg (decode tok/s) AT each depth as its own "
        "column. With --speculative, also accept-rate + speedup.",
    )
    ap.add_argument(
        "--bench-runs",
        type=int,
        default=2,
        metavar="N",
        help="Timed runs per length; best (max tps) reported (default 2).",
    )
    ap.add_argument(
        "--bench-decode-tokens",
        type=int,
        default=None,
        metavar="N",
        help="Decode tokens per bench run (--bench default 32, "
        "--bench-depths default 128).",
    )
    ap.add_argument(
        "--bench-temp",
        type=float,
        default=0.0,
        metavar="T",
        help="Sampling temperature for speculative bench (default 0.0 = greedy).",
    )
    ap.add_argument(
        "--bench-chat-dataset",
        default="",
        metavar="DATASET",
        help="HF chat dataset for bench prompts (e.g. "
        "HuggingFaceH4/ultrachat_200k or dataset_id:split). "
        "Chat-templated prompts give representative MTP acceptance "
        "on instruct models; without this, synthetic prompts are used.",
    )
    ap.add_argument(
        "--bench-chat-seed",
        type=int,
        default=42,
        metavar="N",
        help="Seed for the per-depth chat-prompt slice (default 42). The "
        "k-th prompt at a depth is a pure function of (seed, depth, k), so "
        "identical seeds give content-identical cells across runs and "
        "depth lists; vary the seed to re-check a decision on a "
        "different slice.",
    )
    return ap


# --max-tokens unset means "until the model stops": the generation loops still
# need a finite bound, so unset resolves to a cap no real reply reaches.
_UNCAPPED_MAX_TOKENS = 1 << 25

# The denoising canvas is allocated at max_tokens, so "until the model stops"
# has no meaning for diffusion models - uncapped falls back to this bounded
# canvas (shared by run and chat so both verbs behave identically).
_DIFFUSION_MAX_TOKENS = 2048


def resolve_max_tokens(args) -> None:
    """Resolve the tri-state ``--max-tokens`` (unset/0 = until EOS) into an
    effective cap, remembering whether the user (or a config) capped it so the
    generation paths can say when the cap - not the model - ended a reply.
    Runs after the config / family-defaults overlays (either may seed a cap)."""
    capped = args.max_tokens is not None and args.max_tokens > 0
    args._max_tokens_capped = capped
    if not capped:
        args.max_tokens = _UNCAPPED_MAX_TOKENS


def max_tokens_label(args) -> str:
    """``max_tokens=`` banner value: the cap, or ``until-eos`` when uncapped."""
    return (str(args.max_tokens)
            if getattr(args, "_max_tokens_capped", True) else "until-eos")


def warn_cap_hit(args, n_tokens) -> None:
    """One stderr line when a reply ended at the --max-tokens cap, not EOS."""
    if (getattr(args, "_max_tokens_capped", False)
            and n_tokens is not None and n_tokens >= args.max_tokens):
        print(
            f"note: reply stopped at the --max-tokens cap ({args.max_tokens}); "
            "raise it or omit the flag to generate until the model stops.",
            file=sys.stderr,
        )


def _report_error(e) -> int:
    """One stderr line per failure, skipped when loadlog already printed the
    merged load-failure line for this exception (_gmlx_reported)."""
    if not getattr(e, "_gmlx_reported", False):
        print(f"error: {e}", file=sys.stderr)
    return 1


def print_family_note(args) -> None:
    """Print the family-defaults note deferred by :func:`apply_family_defaults`
    - called after a successful load so the note never trails a load failure."""
    note = getattr(args, "_family_note", None)
    if note:
        args._family_note = None
        print(note)


def _report_only(args) -> int:
    """Load wire bytes + remap, print the inventory and the rendered prompt."""
    from gmlx.load.gguf_meta import first_nonzero_int, read_int
    from gmlx.load.loader import _resolve_chat_template, print_inventory
    from gmlx.load.wire import load_gguf_wire_bytes, remap_arrays

    # Codec preflight so an IQ / unsupported-codec GGUF refuses cleanly here
    # instead of crashing kq.load_gguf. The arch gate is *skipped* - report-only
    # should still inventory an arch the loader can't yet build.
    from gmlx.load.arch_table import UnsupportedArchError
    from gmlx.load.preflight import preflight

    try:
        preflight(args.gguf, arch=args.arch)
    except UnsupportedArchError:
        pass  # UnsupportedCodecError still propagates to main()'s handler

    t0 = time.perf_counter()
    arrays, kquant_meta, arch_meta, meta, _shapes = load_gguf_wire_bytes(
        args.gguf, zero_copy=not args.no_zero_copy
    )
    print(
        f"[gguf] {len(arrays)} arrays, {len(kquant_meta)} kquant "
        f"({time.perf_counter() - t0:.2f}s)"
    )
    arch = args.arch or arch_meta
    if arch is None:
        print("error: could not determine arch; pass --arch", file=sys.stderr)
        return 1
    print(f"[arch] {arch}")
    n_head = read_int(meta, f"{arch}.attention.head_count")
    n_head_kv = first_nonzero_int(meta, f"{arch}.attention.head_count_kv")
    _, hf_kquant_meta, stats = remap_arrays(
        arrays,
        kquant_meta,
        arch,
        no_remap=args.no_remap,
        n_head=n_head,
        n_head_kv=n_head_kv,
    )
    print_inventory(arch, kquant_meta, hf_kquant_meta, stats)

    # Render the prompt the way generate would, so --report-only can preview a
    # --chat-template override without building the model.
    if not args.no_chat_template:
        from gmlx.load.tokenizer import (
            bundled_chat_template_for_arch,
            load_tokenizer_from_gguf,
        )

        override = (_resolve_chat_template(args.chat_template)
                    or bundled_chat_template_for_arch(arch))
        tok = load_tokenizer_from_gguf(meta, arch, chat_template_override=override)
        if tok.chat_template is not None:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": args.prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            print("\n=== rendered prompt ===")
            print(rendered)
    return 0


# The decode tokens a bench row runs without --bench-decode-tokens.
_BENCH_DECODE = {"bench": 32, "bench_depths": 128}


def _run_bench(args) -> int:
    import gmlx.load.loadlog as loadlog
    from gmlx.gen.benchmarks import bench
    from gmlx.load.loader import load_model

    # Fail fast on a malformed length list - before the multi-GB load.
    try:
        lengths = _parse_int_list(args.bench, flag="--bench")
    except argparse.ArgumentTypeError as e:
        print(str(e), file=sys.stderr)
        return 2
    scope = _check_cli_adapter(args)
    with loadlog.load_ui(args.verbose, args.gguf), scope:
        model, _config, tok = load_model(
            args.gguf,
            arch=args.arch,
            hf_source=args.hf_source,
            chat_template=args.chat_template,
            no_remap=args.no_remap,
            zero_copy=not args.no_zero_copy,
            rope_override=rope_override_from_args(args),
            verbose=args.verbose,
        )
    print_family_note(args)
    _apply_cli_adapter(args, model, _config)
    _apply_placement(args, model)
    decode_tokens = args.bench_decode_tokens or _BENCH_DECODE["bench"]
    print(
        f"[bench] lengths={lengths} runs={args.bench_runs} "
        f"decode_tokens={decode_tokens}"
    )
    results = bench(
        model,
        tok,
        lengths,
        decode_tokens=decode_tokens,
        runs=args.bench_runs,
        prefill_step_size=args.prefill_step_size,
        kv_bits=args.kv_bits,
        kv_group_size=args.kv_group_size,
        kv_quant_scheme=args.kv_quant_scheme,
        kv_tail_tokens=args.kv_tail_tokens,
        quantized_kv_start=args.quantized_kv_start,
    )
    print(f"\n{'prompt_len':>10} {'prefill_tps':>12} {'decode_tps':>11}")
    for L in lengths:
        r = results[L]
        print(f"{L:>10} {r['prefill_tps']:>12.1f} {r['decode_tps']:>11.1f}")
    return 0


def _bench_depths_speculative(args) -> bool:
    """Whether --bench-depths runs its MTP A/B: --speculative, --draft-gguf
    or --native-mtp, unless --no-speculative. Never auto."""
    if getattr(args, "no_speculative", False):
        return False
    if getattr(args, "native_mtp", False):
        apply_native_mtp(args, args.gguf)
    # bool(): --speculative defaults to the auto sentinel None, which would
    # otherwise render as "speculative=None" in the bench banner.
    return bool(getattr(args, "speculative", None)
                or (getattr(args, "draft_gguf", None)
                    and not getattr(args, "draft_gguf_auto", False)))


def _run_bench_depths(args) -> int:
    """``tg@depth`` benchmark: decode tok/s measured at each context depth,
    with an optional MTP speculative A/B (accept-rate + speedup) per depth."""
    from gmlx.gen.benchmarks import (
        _ChatPromptSource,
        _load_chat_dataset,
        bench_tg_depth,
    )
    from gmlx.tui.chat import parse_template_config
    from gmlx.load.loader import load_model
    from gmlx.spec.mtp_load import load_mtp_model

    try:
        depths = _parse_int_list(args.bench_depths, flag="--bench-depths")
    except argparse.ArgumentTypeError as e:
        print(str(e), file=sys.stderr)
        return 2
    decode_tokens = args.bench_decode_tokens or _BENCH_DECODE["bench_depths"]
    speculative = _bench_depths_speculative(args)

    import gmlx.load.loadlog as loadlog

    # load the chat corpus BEFORE the model: dataset prepare can spike
    # several GB, which an over-RAM wired load leaves no headroom for
    convs = None
    chat_ds = getattr(args, "bench_chat_dataset", "") or ""
    if chat_ds:
        if ":" in chat_ds:
            ds_id, ds_split = chat_ds.rsplit(":", 1)
        else:
            ds_id, ds_split = chat_ds, "train_sft"
        print(f"[bench] loading chat dataset {ds_id}:{ds_split} ...")
        convs = _load_chat_dataset(ds_id, ds_split)
        print(f"[bench] {len(convs)} conversations loaded")

    from .tool_preflight import args_kv_fp16, check_or_exit

    check_or_exit(args.gguf, ctx_tokens=max(depths) + decode_tokens,
                  streaming=getattr(args, "stream_experts", False),
                  kv_fp16=args_kv_fp16(args))
    drafter = None
    scope = _check_cli_adapter(args)
    if speculative:
        with loadlog.load_ui(args.verbose, args.gguf), scope:
            model, drafter, _config, tok = load_mtp_model(
                args.gguf,
                arch=args.arch,
                draft_gguf_path=args.draft_gguf,
                chat_template=args.chat_template,
                zero_copy=not args.no_zero_copy,
                rope_override=rope_override_from_args(args),
                verbose=args.verbose,
                wire=not getattr(args, "stream_experts", False),
                before_wire=_cli_adapter_hook(args),
            )
    else:
        with loadlog.load_ui(args.verbose, args.gguf), scope:
            model, _config, tok = load_model(
                args.gguf,
                arch=args.arch,
                hf_source=args.hf_source,
                chat_template=args.chat_template,
                no_remap=args.no_remap,
                zero_copy=not args.no_zero_copy,
                rope_override=rope_override_from_args(args),
                verbose=args.verbose,
            )
        _apply_cli_adapter(args, model, _config)
    _apply_placement(args, getattr(model, "language_model", model))
    print_family_note(args)

    prompt_source = None
    if convs is not None:
        seed = int(getattr(args, "bench_chat_seed", 42))
        from gmlx.tui.chat import fold_thinking_flag
        tkw = fold_thinking_flag(
            args, parse_template_config(args.chat_template_config))
        prompt_source = _ChatPromptSource(
            convs, tok, seed=seed, template_kwargs=tkw)
        print(f"[bench] prompt slice seed {seed}"
              + (f" template_config={tkw}" if tkw else ""))

    corpus_label = chat_ds if chat_ds else "synthetic"
    print(
        f"[bench] depths={depths} runs={args.bench_runs} "
        f"decode_tokens={decode_tokens} speculative={speculative} "
        f"corpus={corpus_label}"
    )
    results = bench_tg_depth(
        model,
        tok,
        depths,
        decode_tokens=decode_tokens,
        runs=args.bench_runs,
        drafter=drafter,
        draft_block_size=args.draft_block_size,
        prefill_step_size=args.prefill_step_size,
        temp=args.bench_temp,
        prompt_source=prompt_source,
        kv_bits=args.kv_bits,
        kv_group_size=args.kv_group_size,
        kv_quant_scheme=args.kv_quant_scheme,
        kv_tail_tokens=args.kv_tail_tokens,
        quantized_kv_start=args.quantized_kv_start,
    )

    if speculative:
        print(
            f"\n{'depth':>8} {'prefill_tps':>12} {'tg_tps':>9} "
            f"{'spec_tps':>9} {'accept':>12} {'mean_acc':>9} "
            f"{'rounds':>7} {'speedup':>8}"
        )
        for D in depths:
            r = results[D]
            dn = r.get("draft_n", 0)
            da = r.get("draft_n_accepted", 0)
            pct = 100.0 * da / dn if dn else 0.0
            accept_str = f"{da}/{dn} {pct:.0f}%" if dn else f"{r['accept_rate'] * 100:.1f}%"
            print(
                f"{D:>8} {r['prefill_tps']:>12.1f} {r['tg_tps']:>9.1f} "
                f"{r['spec_tps']:>9.1f} {accept_str:>12} "
                f"{r['mean_accept_len']:>9.2f} "
                f"{r.get('rounds', 0):>7} {r['speedup']:>7.2f}x"
            )
    else:
        print(f"\n{'depth':>8} {'prefill_tps':>12} {'tg_tps':>9}")
        for D in depths:
            r = results[D]
            print(f"{D:>8} {r['prefill_tps']:>12.1f} {r['tg_tps']:>9.1f}")
    return 0


def _check_cli_adapter(args):
    """``--adapter`` and ``--control-vector`` on the run/chat/bench trunks:
    refuse, from the base and companion headers and before the load, an
    adapter or control vector the base cannot take. Exits with the reason.
    Returns the context the load runs in: no expert store when an adapter
    takes a block's experts or shared expert (expert_store.adapter_scope)."""
    import contextlib

    cvecs = getattr(args, "control_vector", None)
    if cvecs:
        from gmlx.load.cvec import cvec_load_refusal

        per_ranges = getattr(args, "_cvec_ranges", None)
        try:
            lr = resolve_layer_range(
                getattr(args, "control_vector_layer_range", None)
            )
            specs = [
                (p, per_ranges[i] if per_ranges is not None else lr)
                for i, (p, _st) in enumerate(cvecs)
            ]
            cvec_load_refusal(args.gguf, specs)
        except (OSError, ValueError) as e:
            raise SystemExit(f"error: {e}") from None

    if not getattr(args, "adapter", None):
        return contextlib.nullcontext()
    from gmlx.load import expert_store
    from gmlx.load.adapter import adapter_load_refusal

    paths = [os.path.abspath(os.path.expanduser(p)) for p, _ in args.adapter]
    try:
        adapter_load_refusal(args.gguf, paths)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    return expert_store.adapter_scope(paths)


def _apply_cli_cvec(args, model, config) -> None:
    """``--control-vector`` on the run/chat/bench trunks: install static
    control vectors on the text trunk (or VLM text tower)."""
    items = getattr(args, "control_vector", None)
    if not items:
        return
    from gmlx.load.cvec_runtime import apply_gguf_control_vectors
    from gmlx.load.discovery import header_meta

    trunk = getattr(model, "language_model", model)
    per_ranges = getattr(args, "_cvec_ranges", None)
    per_modes = getattr(args, "_cvec_modes", None)
    cli_mode = getattr(args, "control_vector_mode", None) or "add"
    key = (
        tuple((os.path.abspath(os.path.expanduser(p)), float(st)) for p, st in items),
        tuple(getattr(args, "control_vector_layer_range", None) or ()),
        tuple(per_ranges) if per_ranges is not None else None,
        tuple(per_modes) if per_modes is not None else cli_mode,
    )
    if trunk.__dict__.get("_kq_cli_cvec") == key:
        return
    base_arch = (getattr(args, "arch", None)
                 or (header_meta(args.gguf) or {}).get("arch"))
    lr = resolve_layer_range(getattr(args, "control_vector_layer_range", None))
    state = apply_gguf_control_vectors(
        trunk,
        config,
        [(os.path.abspath(os.path.expanduser(p)), float(st)) for p, st in items],
        base_arch=str(base_arch or ""),
        layer_range=lr,
        layer_ranges=per_ranges,
        mode="static",
        apply_mode=cli_mode,
        apply_modes=per_modes,
    )
    import gmlx.load.loadlog as loadlog

    desc = ", ".join(f"{os.path.basename(p)}:{st:g}" for p, st in items)
    mode_note = (
        f", mode={cli_mode}"
        if per_modes is None and cli_mode != "add"
        else (f", modes={','.join(per_modes)}" if per_modes and any(m != "add" for m in per_modes) else "")
    )
    loadlog.note(
        f"[cvec] applied {len(items)} control vector(s) ({desc}{mode_note}) over "
        f"{len(state.steered_indices)} layer(s)"
    )
    object.__setattr__(trunk, "_kq_cli_cvec", key)


def _apply_cli_adapter(args, model, config, *, fold: bool = True) -> None:
    """``--adapter`` and ``--control-vector`` on the run/chat/bench trunks:
    install each live GGUF LoRA, adapter i in row-channel slot i, on the text
    trunk (``model.language_model`` on an MTP target, whose leaf paths the
    adapter remap targets) before placement, so the installer sees the
    plain SwitchGLU owners (it refuses offload wrappers in the owner's
    MRO). An MTP load runs it through ``before_wire``. A trunk that already
    carries these adapters is left as is. The base arch gates the adapter
    up front: a mismatched family fails with "adapter arch X != base arch
    Y", not a missing-targets install error.

    ``fold`` multiplies each adapter's strength into its static scale, for
    run, which publishes no row vector. Chat installs at strength 1 and
    publishes the strengths instead, so ``/adapter`` can change them."""
    items = getattr(args, "adapter", None)
    if items:
        from gmlx.load.adapter import apply_gguf_adapter
        from gmlx.load.discovery import header_meta

        paths = tuple(os.path.abspath(os.path.expanduser(p)) for p, _ in items)
        trunk = getattr(model, "language_model", model)
        if trunk.__dict__.get("_kq_cli_adapter") != paths:
            base_arch = (getattr(args, "arch", None)
                         or (header_meta(args.gguf) or {}).get("arch"))
            import gmlx.load.loadlog as loadlog

            for slot, (adapter, (_p, strength)) in enumerate(zip(paths, items)):
                n = apply_gguf_adapter(trunk, config, adapter, base_arch=base_arch,
                                       slot=slot, strength=strength if fold else 1.0)
                loadlog.note(f"[adapter] applied {n}-module GGUF LoRA from {adapter} "
                             f"at strength {strength:g}")
            object.__setattr__(trunk, "_kq_cli_adapter", paths)
    _apply_cli_cvec(args, model, config)


def _cli_adapter_hook(args, *, fold: bool = True):
    """The ``before_wire`` hook of an MTP load: the ``--adapter`` and
    ``--control-vector`` install on the trunk before the table install and
    the wire, or None."""
    if not getattr(args, "adapter", None) and not getattr(args, "control_vector", None):
        return None
    return lambda trunk, config: _apply_cli_adapter(args, trunk, config,
                                                    fold=fold)


def _apply_placement(args, model) -> None:
    """Apply the requested execution placement (text paths only).

    ``--stream-experts`` keeps the every-token layers + KV cache on the GPU and
    streams only the routed experts from disk; ``--stream-cpu`` runs the whole
    model on the CPU device with the streaming-expert machinery engaged.
    """
    stream_cpu = getattr(args, "stream_cpu", False)
    stream_experts = getattr(args, "stream_experts", False)
    if not (stream_cpu or stream_experts):
        used = [
            name
            for name, on in (
                ("--moe-experts", getattr(args, "moe_experts", None) is not None),
                (
                    "--moe-expert-mass",
                    getattr(args, "moe_expert_mass", None) is not None,
                ),
                ("--moe-expert-probe", getattr(args, "moe_expert_probe", False)),
                (
                    "--moe-miss-shed",
                    getattr(args, "moe_miss_shed", None) is not None,
                ),
                (
                    "--moe-layer-shed",
                    getattr(args, "moe_layer_shed", None) is not None,
                ),
                (
                    "--moe-prestage keepers",
                    getattr(args, "moe_prestage", "ranked") == "keepers",
                ),
            )
            if on
        ]
        if used:
            print(
                f"[stream] {'/'.join(used)} ignored: needs --stream-experts "
                "or --stream-cpu (they only apply to streamed MoE layers)"
            )
        from gmlx.stream.expert_streaming import install_unflagged_tables

        # The tables of a model that fits the budget without them serve from
        # the file; its experts stay in memory if they fit, else they stream.
        # An MTP load installs this before its wire, and the call is a no-op.
        install_unflagged_tables(
            model, getattr(args, "gguf", None),
            feeder_prefill=getattr(args, "prefill_feeder", None),
            feeder_decode=getattr(args, "decode_feeder", None),
            prefill_step=getattr(args, "prefill_step_size", None),
            stats_verbose=bool(getattr(args, "verbose", False)))
        return

    gguf_path = getattr(args, "gguf", None)
    keepwarm = getattr(args, "gpu_keepwarm", None)
    if keepwarm is not None:
        os.environ["GMLX_GPU_KEEPWARM"] = "1" if keepwarm else "0"
    fast_disk = getattr(args, "stream_fast_disk", None)
    if fast_disk:
        os.environ["GMLX_DECODE_FAST_DISK"] = fast_disk
    prefill = getattr(args, "prefill_feeder", None)
    decode = getattr(args, "decode_feeder", None)
    # The KV room prices the prefill chunk at the width the run asks for.
    step = getattr(args, "prefill_step_size", None)
    if stream_cpu:
        from gmlx.stream.expert_streaming import configure_stream_cpu

        n, _ = configure_stream_cpu(model, gguf_path=gguf_path,
                                    feeder_prefill=prefill,
                                    feeder_decode=decode,
                                    prefill_step=step)
        if n == 0:
            print(
                "[stream] note: no MoE expert stacks found - running this "
                "(dense?) model on the CPU device"
            )
    else:
        from gmlx.stream.expert_streaming import install_expert_streaming

        # The flag streams a model that fits too.
        n, _ = install_expert_streaming(
            model, gguf_path=gguf_path, explicit=True,
            stats_verbose=bool(getattr(args, "verbose", False)),
            feeder_prefill=prefill, feeder_decode=decode,
            prefill_step=step,
            fallback=getattr(args, "stream_fallback", ""))
        if n == 0:
            print(
                "[stream] warning: no MoE expert stacks found - "
                "--stream-experts has no effect on this (dense?) model"
            )
            return

    if getattr(args, "moe_experts", None) is not None:
        from gmlx.stream.expert_streaming import install_moe_experts_override

        install_moe_experts_override(model, args.moe_experts)
    if getattr(args, "moe_expert_mass", None) is not None:
        from gmlx.stream.moe_experts import install_moe_expert_mass

        install_moe_expert_mass(model, args.moe_expert_mass)
    elif getattr(args, "moe_expert_probe", False):
        from gmlx.stream.moe_experts import install_moe_expert_probe

        install_moe_expert_probe(model)
    if getattr(args, "moe_miss_shed", None) is not None:
        from gmlx.stream.moe_experts import install_moe_miss_shed

        install_moe_miss_shed(model, args.moe_miss_shed)
    if getattr(args, "moe_prestage", "ranked") == "keepers":
        if getattr(args, "moe_miss_shed", None) is None:
            print(
                "[stream] --moe-prestage keepers ignored: it needs "
                "--moe-miss-shed"
            )
        else:
            from gmlx.stream.moe_experts import install_moe_prestage_keepers

            install_moe_prestage_keepers(model)
    if getattr(args, "moe_layer_shed", None) is not None:
        from gmlx.stream.moe_experts import install_moe_layer_shed

        install_moe_layer_shed(model, args.moe_layer_shed)


def _run_generate(args) -> int:
    from gmlx.tui.chat import (
        fold_thinking_flag,
        parse_logit_bias,
        parse_template_config,
    )
    from gmlx.gen.generation import generate
    from gmlx.load.loader import load_model
    from .tool_preflight import args_kv_fp16, check_or_exit

    # Parse before the model load so a JSON/rule typo fails fast.
    template_kwargs = fold_thinking_flag(
        args, parse_template_config(args.chat_template_config))
    logit_bias = parse_logit_bias(args.logit_bias)
    from gmlx.gen.bias_rules import normalize_bias_rules
    from gmlx.gen.penalties import validate_dry_params
    from gmlx.gen.thinking_budget import validate_thinking_steering

    bias_rules = normalize_bias_rules(args.bias_rules, args.text_bias)
    dry_mult, dry_base, dry_alen, dry_last_n, dry_breakers = validate_dry_params(
        dry_multiplier=args.dry_multiplier,
        dry_base=args.dry_base,
        dry_allowed_length=args.dry_allowed_length,
        dry_penalty_last_n=args.dry_penalty_last_n,
        dry_sequence_breakers=args.dry_sequence_breakers,
    )
    loop_damping, soft_budget = validate_thinking_steering(
        thinking_loop_damping=args.thinking_loop_damping,
        thinking_soft_budget=args.thinking_soft_budget,
    )
    check_or_exit(args.gguf,
                  streaming=getattr(args, "stream_experts", False),
                  kv_fp16=args_kv_fp16(args))
    companion = _audio_companion(args)

    from gmlx.gen.thinking_budget import install_finish_thinking_key

    install_finish_thinking_key()  # ^T closes an open thinking block

    if args.seed is not None:
        import mlx.core as mx

        mx.random.seed(args.seed)

    use_mtp, mtp_note = resolve_speculative(args, args.gguf)
    if mtp_note:
        print(mtp_note)
    if use_mtp:
        # Sticky auto and explicit --mtp both land here; a flag the verify walk
        # has no hook for (stop, some KV knobs) is dropped with a warning --
        # --no-mtp is the escape to honor it via plain decoding.
        dropped = mtp_dropped_run_flags(args)
        if dropped:
            print(
                f"warning: {', '.join(dropped)} not applied on the MTP path "
                f"(set --no-mtp to apply via plain decoding)",
                file=sys.stderr,
            )
        import gmlx.load.loadlog as loadlog
        from gmlx.gen.generation import generate_speculative
        from gmlx.spec.mtp_load import load_mtp_model

        scope = _check_cli_adapter(args)
        with loadlog.load_ui(args.verbose, args.gguf), scope:
            model, drafter, _config, tok = load_mtp_model(
                args.gguf,
                arch=args.arch,
                draft_gguf_path=args.draft_gguf,
                chat_template=args.chat_template,
                zero_copy=not args.no_zero_copy,
                rope_override=rope_override_from_args(args),
                verbose=args.verbose,
                wire=not args.stream_experts,
                before_wire=_cli_adapter_hook(args),
            )
        # Streaming placement applies to the target trunk only (the drafter
        # block is small and stays resident); the verify calls ride the
        # decode-feeder arena like any small chunk.
        _apply_placement(args, getattr(model, "language_model", model))
        print_family_note(args)
        print(
            f"[generate] MTP speculative: max_tokens={max_tokens_label(args)} "
            f"temp={args.temp}\n"
        )
        stats = generate_speculative(
            model,
            drafter,
            tok,
            args.prompt,
            max_tokens=args.max_tokens,
            temp=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            xtc_probability=args.xtc_probability,
            xtc_threshold=args.xtc_threshold,
            repetition_penalty=args.repetition_penalty,
            repetition_context_size=args.repetition_context_size,
            presence_penalty=args.presence_penalty,
            frequency_penalty=args.frequency_penalty,
            logit_bias=logit_bias,
            bias_rules=bias_rules or None,
            dry_multiplier=dry_mult,
            dry_base=dry_base,
            dry_allowed_length=dry_alen,
            dry_penalty_last_n=dry_last_n,
            dry_sequence_breakers=dry_breakers,
            thinking_loop_damping=loop_damping,
            thinking_soft_budget=soft_budget,
            draft_block_size=args.draft_block_size,
            apply_chat_template=not args.no_chat_template,
            system_prompt=args.system_prompt,
            template_kwargs=template_kwargs,
            verbose=True,
            reasoning=args.reasoning,
            kv_bits=args.kv_bits,
            kv_group_size=args.kv_group_size,
            kv_quant_scheme=args.kv_quant_scheme,
            kv_tail_tokens=args.kv_tail_tokens,
            thinking_budget=args.thinking_budget,
            thinking_start_token=args.thinking_start_token,
            thinking_end_token=args.thinking_end_token,
            prefill_step_size=args.prefill_step_size,
        )
        print(
            f"\n[mtp] {stats['tokens']} tok @ {stats['decode_tps']:.1f} tok/s "
            f"| accept_rate={stats['accept_rate'] * 100:.1f}% "
            f"mean_accept_len={stats['mean_accept_len']:.2f} "
            f"rounds={stats['rounds']}"
            + (f" gated={stats['gated_rounds']}" if stats.get("gated_rounds") else "")
        )
        warn_cap_hit(args, stats.get("tokens"))
        return 0

    import gmlx.load.loadlog as loadlog

    scope = _check_cli_adapter(args)
    with loadlog.load_ui(args.verbose, args.gguf), scope:
        model, config, tok = load_model(
            args.gguf,
            arch=args.arch,
            hf_source=args.hf_source,
            chat_template=args.chat_template,
            no_remap=args.no_remap,
            zero_copy=not args.no_zero_copy,
            rope_override=rope_override_from_args(args),
            verbose=args.verbose,
        )
    print_family_note(args)
    _apply_cli_adapter(args, model, config)
    _apply_placement(args, model)

    from gmlx.gen.diffusion import is_diffusion_model
    if is_diffusion_model(model) and not args._max_tokens_capped:
        # Bounded canvas fallback, shown in the banner; see the constant.
        args.max_tokens = _DIFFUSION_MAX_TOKENS
        args._max_tokens_capped = True

    prompt = (args.prompt if companion is None
              else _audio_prompt_ids(args, tok, companion, template_kwargs))
    # Cap-vs-EOS is not reported back on this path (generate returns text), so
    # no cap-hit note here; the MTP/VLM paths and chat print one.
    print(f"[generate] max_tokens={max_tokens_label(args)} temp={args.temp}\n")
    generate(
        model,
        tok,
        prompt,
        max_tokens=args.max_tokens,
        temp=args.temp,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        xtc_probability=args.xtc_probability,
        xtc_threshold=args.xtc_threshold,
        repetition_penalty=args.repetition_penalty,
        repetition_context_size=args.repetition_context_size,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty,
        logit_bias=logit_bias,
        bias_rules=bias_rules or None,
        dry_multiplier=dry_mult,
        dry_base=dry_base,
        dry_allowed_length=dry_alen,
        dry_penalty_last_n=dry_last_n,
        dry_sequence_breakers=dry_breakers,
        thinking_loop_damping=loop_damping,
        thinking_soft_budget=soft_budget,
        stop=args.stop,
        system_prompt=args.system_prompt,
        template_kwargs=template_kwargs,
        max_kv_size=args.max_kv_size,
        kv_bits=args.kv_bits,
        kv_group_size=args.kv_group_size,
        quantized_kv_start=args.quantized_kv_start,
        kv_quant_scheme=args.kv_quant_scheme,
        kv_tail_tokens=args.kv_tail_tokens,
        prefill_step_size=args.prefill_step_size,
        thinking_budget=args.thinking_budget,
        thinking_start_token=args.thinking_start_token,
        thinking_end_token=args.thinking_end_token,
        apply_chat_template=not args.no_chat_template,
        prefill_progress=sys.stdout.isatty() and not args.verbose,
        over_generation=args.over_generation,
        inject_critique=args.inject_critique,
        inject_no_thinking=args.inject_no_thinking,
        over_temp=args.over_temp,
        over_top_p=args.over_top_p,
        over_top_k=args.over_top_k,
        over_min_p=args.over_min_p,
        over_generation_log=args.over_generation_log,
        over_label=args.over_label,
        verbose=True,
        reasoning=args.reasoning,
    )
    return 0


def _run_vlm(args) -> int:
    """Image+text generation through a two-GGUF VLM (K-quant LLM + mmproj).

    Loads both GGUFs into a single mlx-vlm Model and hands the image request to
    mlx-vlm's own generate path (preprocessing + soft-token expansion + decode).
    The sampling surface mirrors the text path where mlx-vlm's generate supports
    it; --stop / --xtc-* stay text-only (mlx-vlm has no seam for them here).
    """
    from gmlx.tui.chat import (
        fold_thinking_flag,
        parse_logit_bias,
        parse_template_config,
    )
    from gmlx.load.vlm import load_vlm_model

    # Parse before the model load so a JSON/rule typo fails fast.
    template_kwargs = fold_thinking_flag(
        args, parse_template_config(args.chat_template_config))
    logit_bias = parse_logit_bias(args.logit_bias)
    from gmlx.gen.bias_rules import normalize_bias_rules
    from gmlx.gen.penalties import validate_dry_params
    from gmlx.gen.thinking_budget import validate_thinking_steering

    bias_rules = normalize_bias_rules(args.bias_rules, args.text_bias)
    dry_mult, dry_base, dry_alen, dry_last_n, dry_breakers = validate_dry_params(
        dry_multiplier=args.dry_multiplier,
        dry_base=args.dry_base,
        dry_allowed_length=args.dry_allowed_length,
        dry_penalty_last_n=args.dry_penalty_last_n,
        dry_sequence_breakers=args.dry_sequence_breakers,
    )
    loop_damping, soft_budget = validate_thinking_steering(
        thinking_loop_damping=args.thinking_loop_damping,
        thinking_soft_budget=args.thinking_soft_budget,
    )
    if args.seed is not None:
        import mlx.core as mx

        mx.random.seed(args.seed)

    images = [s for s in (args.image or "").split(",") if s.strip()]
    audios = [s for s in (args.audio or "").split(",") if s.strip()]
    import gmlx.load.loadlog as loadlog

    with loadlog.load_ui(args.verbose, args.gguf):
        model, config, processor, *_ = load_vlm_model(
            args.gguf,
            args.mmproj,
            hf_source=args.hf_source,
            arch=args.arch,
            zero_copy=not args.no_zero_copy,
            rope_override=rope_override_from_args(args),
            verbose=args.verbose,
        )
    # The streaming placement applies only to the text tower. The vision
    # tower is small, and it stays resident. An over-RAM VLM is over-RAM in
    # its experts.
    _apply_placement(args, getattr(model, "language_model", model))
    print_family_note(args)

    from typing import Any, cast

    from gmlx._vendor.mlx_vlm import generate
    from gmlx._vendor.mlx_vlm.prompt_utils import apply_chat_template

    prompt = args.prompt
    if not args.no_chat_template:
        messages = (
            [{"role": "system", "content": args.system_prompt}]
            if args.system_prompt
            else []
        )
        messages.append({"role": "user", "content": prompt})
        # A plain render is the prompt text; only return_messages lists.
        prompt = cast(str, apply_chat_template(
            processor,
            config,
            messages,
            num_images=len(images),
            num_audios=len(audios),
            **template_kwargs,
        ))

    from gmlx.tui.chat import parse_resize_shape

    rep = args.repetition_penalty
    extra = {
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "repetition_penalty": None if rep in (0.0, 1.0) else rep,
        "repetition_context_size": args.repetition_context_size,
        "presence_penalty": args.presence_penalty or None,
        "frequency_penalty": args.frequency_penalty or None,
        "logit_bias": logit_bias,
    }
    if args.resize_shape:
        extra["resize_shape"] = parse_resize_shape(args.resize_shape)
    if args.thinking_budget is not None:
        extra["thinking_budget"] = args.thinking_budget
    # mlx-vlm's own criteria enforces the budget here, so it needs the markers
    # as well; it defaults them to <think> / </think>.
    from gmlx.gen.thinking_budget import vlm_budget_kwargs

    extra.update(vlm_budget_kwargs(
        args.thinking_budget, args.thinking_start_token,
        args.thinking_end_token, processor, prompt))
    kv_bits = vlm_kv_width(args, model)
    if kv_bits is not None:
        extra.update(
            kv_bits=kv_bits,
            kv_group_size=args.kv_group_size,
            quantized_kv_start=args.quantized_kv_start,
        )
    if args.max_kv_size is not None:
        extra["max_kv_size"] = args.max_kv_size
    # A text tower that streams its experts reads every expert once per
    # chunk, so it takes the wider streamed chunk, as the text path does.
    from gmlx.stream import expert_streaming

    step, defaulted = expert_streaming._resolve_prefill_step(
        getattr(model, "language_model", model), args.prefill_step_size)
    if defaulted and args.verbose:
        print(f"[prefill] streaming model: chunk size defaults to {step} "
              "(--prefill-step-size overrides)")
    if step is not None:
        extra["prefill_step_size"] = step

    # ^T closes an open thinking block: mlx-vlm's generate_step applies extra
    # logits_processors with the mlx-lm (tokens, logits) contract, so the
    # budget-less interruptible processor rides along (mlx-vlm's own criteria
    # still enforces --thinking-budget).
    from gmlx.gen.generation import build_steering_processors
    from gmlx.gen.thinking_budget import (
        clear_finish_key_target,
        install_finish_thinking_key,
        make_thinking_budget_processor,
        prompt_opens_thinking,
        set_finish_key_target,
        think_tokenizer_for,
    )

    install_finish_thinking_key()
    vlm_tok = think_tokenizer_for(processor)
    vlm_prompt_ids = None
    if isinstance(prompt, str) and vlm_tok is not None:
        from gmlx.gen.generation import encode_prompt

        try:
            vlm_prompt_ids = encode_prompt(vlm_tok, prompt)
        except Exception:  # noqa: BLE001 - best-effort prompt encoding for DRY/tracker
            vlm_prompt_ids = None
    vlm_procs = build_steering_processors(
        vlm_tok,
        bias_rules=bias_rules or None,
        dry_multiplier=dry_mult,
        dry_base=dry_base,
        dry_allowed_length=dry_alen,
        dry_penalty_last_n=dry_last_n,
        dry_sequence_breakers=dry_breakers,
        thinking_loop_damping=loop_damping,
        thinking_soft_budget=soft_budget,
        thinking_budget=args.thinking_budget,
        start_in_thinking=prompt_opens_thinking(
            prompt, args.thinking_start_token, args.thinking_end_token,
            tokenizer=vlm_tok),
        thinking_start_token=args.thinking_start_token,
        thinking_end_token=args.thinking_end_token,
        prompt=prompt,
        prompt_ids=vlm_prompt_ids,
    )
    tbp = make_thinking_budget_processor(
        vlm_tok, None, interruptible=True,
        start_token=args.thinking_start_token,
        end_token=args.thinking_end_token,
        prompt=prompt,
    )
    if tbp is not None:
        vlm_procs.append(tbp)
    if vlm_procs:
        extra["logits_processors"] = vlm_procs

    speech = speech_audio(args)
    why = unfit_request(
        model, getattr(processor, "tokenizer", processor), prompt,
        speech[1] if speech else 0, args.max_tokens, step)
    if why:
        print(f"warning: {why}.", file=sys.stderr)
    print(
        f"[generate] max_tokens={max_tokens_label(args)} temp={args.temp} "
        f"images={len(images)} audios={len(audios)}\n"
    )
    set_finish_key_target(tbp)
    try:
        result = generate(
            model,
            # The synthesized processor satisfies mlx-vlm's protocol at
            # run time; its declared union does not.
            cast(Any, processor),
            prompt,
            image=images or None,
            audio=speech_clips(args) or audios or None,
            max_tokens=args.max_tokens,
            temperature=args.temp,
            verbose=True,
            **extra,
        )
    finally:
        clear_finish_key_target()
    if getattr(result, "finish_reason", None) == "length":
        warn_cap_hit(args, getattr(result, "generation_tokens", None))
    return 0


def _run_vlm_mtp(args) -> int:
    """MTP speculative decoding on a loaded VLM (gemma4 + assistant drafter).

    A ``--mmproj`` VLM serves text-only requests in place: the request runs through
    mlx-vlm's MTP rounds (which only touch ``.language_model`` + caches), so it gets
    the speculative speedup. Speech clips, and images on families with plain image
    positions (``_images_draft``), reach it as prompt rows. Other media requests are
    routed to ``_run_vlm`` upstream; the drafter is unused for those.
    """
    from gmlx.tui.chat import (
        fold_thinking_flag,
        parse_logit_bias,
        parse_template_config,
    )
    from gmlx.gen.generation import generate_speculative
    from gmlx.spec.mtp_load import load_vlm_mtp_model
    from gmlx.gen.thinking_budget import install_finish_thinking_key

    install_finish_thinking_key()  # ^T forced-close on the owned MTP rounds
    if args.seed is not None:
        import mlx.core as mx

        mx.random.seed(args.seed)

    logit_bias = parse_logit_bias(args.logit_bias)  # fail fast on a typo
    from gmlx.gen.bias_rules import normalize_bias_rules
    from gmlx.gen.penalties import validate_dry_params
    from gmlx.gen.thinking_budget import validate_thinking_steering

    bias_rules = normalize_bias_rules(args.bias_rules, args.text_bias)
    dry_mult, dry_base, dry_alen, dry_last_n, dry_breakers = validate_dry_params(
        dry_multiplier=args.dry_multiplier,
        dry_base=args.dry_base,
        dry_allowed_length=args.dry_allowed_length,
        dry_penalty_last_n=args.dry_penalty_last_n,
        dry_sequence_breakers=args.dry_sequence_breakers,
    )
    loop_damping, soft_budget = validate_thinking_steering(
        thinking_loop_damping=args.thinking_loop_damping,
        thinking_soft_budget=args.thinking_soft_budget,
    )
    template_kwargs = fold_thinking_flag(
        args, parse_template_config(args.chat_template_config))
    clips = speech_clips(args)
    images = _media_inputs(args)[0]
    kind = "image" if images else "speech" if clips else "text-only"
    print(f"[mtp] VLM loaded, {kind} request -> MTP speculative decoding")
    dropped = mtp_dropped_run_flags(args)
    if dropped:
        print(
            f"warning: {', '.join(dropped)} not applied on the MTP path "
            f"(set --no-mtp to apply via plain decoding)",
            file=sys.stderr,
        )
    import gmlx.load.loadlog as loadlog

    with loadlog.load_ui(args.verbose, args.gguf):
        model, drafter, config, tok, processor = load_vlm_mtp_model(
            args.gguf,
            args.mmproj,
            arch=args.arch,
            draft_gguf_path=args.draft_gguf,
            chat_template=args.chat_template,
            zero_copy=not args.no_zero_copy,
            rope_override=rope_override_from_args(args),
            verbose=args.verbose,
            wire=not getattr(args, "stream_experts", False),
        )
    _apply_placement(args, getattr(model, "language_model", model))
    print_family_note(args)
    prompt, rows = args.prompt, None
    if clips or images:
        from typing import Any, cast

        from gmlx._vendor.mlx_vlm.prompt_utils import apply_chat_template

        speech = speech_audio(args)
        from gmlx.envflags import env_int
        from gmlx.spec.speculative import _PREFILL_CHUNK

        req_step = (
            args.prefill_step_size
            if args.prefill_step_size is not None and args.prefill_step_size > 0
            else env_int("PREFILL_STEP_SIZE", 0)
        )
        step_check = (
            min(req_step, _PREFILL_CHUNK)
            if req_step > 0
            else _PREFILL_CHUNK
        )
        why = unfit_request(model, tok, prompt, speech[1] if speech else 0,
                            args.max_tokens, step_check)
        if why:
            print(f"warning: {why}.", file=sys.stderr)
        if not args.no_chat_template:
            messages = ([{"role": "system", "content": args.system_prompt}]
                        if args.system_prompt else [])
            messages.append({"role": "user", "content": prompt})
            prompt = cast(str, apply_chat_template(
                processor, config, messages, num_images=len(images),
                num_audios=len(clips or ()), **template_kwargs))
        if images:
            prompt, rows = image_prompt(model, cast(Any, processor), prompt,
                                        images)
        else:
            prompt, rows = speech_prompt(model, cast(Any, processor), prompt,
                                         clips or [])
    print(
        f"[generate] VLM {kind} MTP: "
        f"max_tokens={max_tokens_label(args)} temp={args.temp}\n"
    )
    stats = generate_speculative(
        model,
        drafter,
        tok,
        prompt,
        max_tokens=args.max_tokens,
        temp=args.temp,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        # XTC is text-only and ignored in VLM mode (warned at dispatch).
        repetition_penalty=args.repetition_penalty,
        repetition_context_size=args.repetition_context_size,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty,
        logit_bias=logit_bias,
        bias_rules=bias_rules or None,
        dry_multiplier=dry_mult,
        dry_base=dry_base,
        dry_allowed_length=dry_alen,
        dry_penalty_last_n=dry_last_n,
        dry_sequence_breakers=dry_breakers,
        thinking_loop_damping=loop_damping,
        thinking_soft_budget=soft_budget,
        draft_block_size=args.draft_block_size,
        apply_chat_template=not args.no_chat_template and rows is None,
        system_prompt=args.system_prompt,
        template_kwargs=template_kwargs,
        verbose=True,
        reasoning=args.reasoning,
        kv_bits=args.kv_bits,
        kv_group_size=args.kv_group_size,
        kv_quant_scheme=args.kv_quant_scheme,
        kv_tail_tokens=args.kv_tail_tokens,
        thinking_budget=getattr(args, "thinking_budget", None),
        thinking_start_token=args.thinking_start_token,
        thinking_end_token=args.thinking_end_token,
        prompt_rows=rows,
        prefill_step_size=args.prefill_step_size,
    )
    print(
        f"\n[mtp] {stats['tokens']} tok @ {stats['decode_tps']:.1f} tok/s "
        f"| accept_rate={stats['accept_rate'] * 100:.1f}% "
        f"mean_accept_len={stats['mean_accept_len']:.2f} "
        f"rounds={stats['rounds']}"
        + (f" gated={stats['gated_rounds']}" if stats.get("gated_rounds") else "")
    )
    warn_cap_hit(args, stats.get("tokens"))
    return 0


# Config-by-name resolution (run / chat) - a positional that isn't an on-disk file
# (nor a remote ref) is looked up in the server config by id/alias, and that model's
# resolved path + merged sampling/template/load settings fill in for unset flags.
# Config sampling key -> CLI args attribute (run + chat share this surface).
_CFG_SAMPLING_TO_ARG = {
    "temperature": "temp",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "max_tokens": "max_tokens",
    "repetition_penalty": "repetition_penalty",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "repetition_context_size": "repetition_context_size",
    "seed": "seed",
    "stop": "stop",
    "xtc_probability": "xtc_probability",
    "xtc_threshold": "xtc_threshold",
    "bias_rules": "bias_rules",
    "text_bias": "text_bias",
    "dry_multiplier": "dry_multiplier",
    "dry_base": "dry_base",
    "dry_allowed_length": "dry_allowed_length",
    "dry_penalty_last_n": "dry_penalty_last_n",
    "dry_sequence_breakers": "dry_sequence_breakers",
    "thinking_loop_damping": "thinking_loop_damping",
    "thinking_soft_budget": "thinking_soft_budget",
    # Thinking keys: same names as the served sampling keys, so one family
    # card or model entry caps and delimits reasoning on every verb.
    "thinking_budget": "thinking_budget",
    "thinking_start_token": "thinking_start_token",
    "thinking_end_token": "thinking_end_token",
}
_CFG_LOAD_TO_ARG = {
    "kv_bits": "kv_bits",
    "kv_group_size": "kv_group_size",
    "kv_quant_scheme": "kv_quant_scheme",
    "kv_tail_tokens": "kv_tail_tokens",
    "max_kv_size": "max_kv_size",
    "quantized_kv_start": "quantized_kv_start",
}


def _explicit_dests(parser, argv) -> set:
    """The argparse dests the user passed explicitly in ``argv`` - so config values
    never clobber a flag the user typed. Matches each action's option strings against
    argv, handling the ``--flag=value`` form and the unique-prefix abbreviations
    argparse accepts by default (an ambiguous prefix would have failed the parse
    before the overlay runs, so a prefix match here is unambiguous)."""
    names = [a.split("=", 1)[0] for a in (argv or []) if a.startswith("-")]
    provided = set()
    for action in parser._actions:
        for opt in action.option_strings:
            if any(n == opt or (len(n) > 2 and n.startswith("--")
                                and opt.startswith(n)) for n in names):
                provided.add(action.dest)
                break
    return provided


def _apply_sampling_to_args(args, sampling, explicit: set,
                            chat_template_kwargs=None) -> list[str]:
    """Overlay a sampling group (plus optional chat-template kwargs like
    ``enable_thinking`` / gpt-oss ``reasoning_effort``) onto CLI ``args``,
    filling only what the user didn't pass explicitly. The sampling half of the
    config overlay, split out so the family-defaults layer can reuse it without
    the overlay's load/companion/speculative handling (which would clobber the
    bare-path MTP auto sentinel). Returns the applied labels."""
    applied: list[str] = []

    def _set(attr, value, label):
        if value is None or not hasattr(args, attr):
            return
        if attr in explicit:
            if attr == "bias_rules" and value and getattr(args, "bias_rules", None):
                from gmlx.gen.bias_rules import (
                    merge_bias_rule_overrides,
                    parse_bias_rule,
                )

                try:
                    has_clear = any(
                        parse_bias_rule(item).bias == 0.0
                        for item in args.bias_rules
                    )
                except ValueError:
                    has_clear = False
                if has_clear:
                    from gmlx.gen.bias_rules import normalize_bias_rules

                    base_specs = list(normalize_bias_rules(value))
                    merged = merge_bias_rule_overrides(value, args.bias_rules)
                    if merged != [r.to_dict() for r in base_specs]:
                        applied.append(label)
                    merged_specs = list(normalize_bias_rules(merged))
                    for raw_ov in args.bias_rules:
                        ov = parse_bias_rule(raw_ov)
                        if (
                            ov.bias == 0.0
                            and ov.scope != "all"
                            and any(
                                r.scope == "all"
                                and (
                                    (ov.preset is not None and r.preset == ov.preset)
                                    or (
                                        ov.text is not None
                                        and r.text == ov.text
                                        and r.match == ov.match
                                    )
                                )
                                for r in merged_specs
                            )
                        ):
                            target = ov.preset if ov.preset is not None else repr(ov.text)
                            print(
                                f"note: --bias-rule cannot clear scope {ov.scope!r} "
                                f"from all-scope rule {target}. Clear with scope 'all' "
                                "or replace the rule.",
                                file=sys.stderr,
                            )
                    args.bias_rules = merged
            return
        setattr(args, attr, value)
        applied.append(label)

    sampling = sampling or {}
    for k, v in sampling.items():
        if k == "enable_thinking":
            continue                       # folded into chat-template kwargs below
        attr = _CFG_SAMPLING_TO_ARG.get(k)
        if attr:
            _set(attr, v, k)
    # enable_thinking + arbitrary template variables ride the chat-template
    # kwargs JSON, not the sampler.
    ctk = dict(chat_template_kwargs or {})
    et = sampling.get("enable_thinking")
    if et is not None:
        ctk["enable_thinking"] = et        # the sampling key is authoritative
    if (ctk and "chat_template_config" not in explicit
            and hasattr(args, "chat_template_config")
            and not args.chat_template_config):
        import json

        args.chat_template_config = json.dumps(ctk)
        applied.extend(sorted(ctk))
    return applied


def _apply_resolved_to_args(args, rm, explicit: set) -> list[str]:
    """Overlay a config :class:`ResolvedModel`'s settings onto the CLI ``args``,
    filling only what the user didn't pass explicitly (explicit flags win). Returns the
    list of applied setting labels for a one-line note. Guarded by ``hasattr`` so it
    works for both the ``run`` and (narrower) ``chat`` arg surfaces."""
    applied = _apply_sampling_to_args(args, rm.sampling, explicit,
                                      rm.chat_template_kwargs)

    def _set(attr, value, label):
        if value is None or attr in explicit or not hasattr(args, attr):
            return
        setattr(args, attr, value)
        applied.append(label)

    for k, v in (rm.load or {}).items():
        attr = _CFG_LOAD_TO_ARG.get(k)
        if attr:
            _set(attr, v, k)
    _set("system_prompt", rm.system, "system")
    _set("chat_template", rm.chat_template, "chat_template")
    # Dedicated thinking controls ride the --thinking/--reasoning-effort args
    # so fold_thinking_flag maps them onto this model's template spelling.
    _set("thinking", getattr(rm, "thinking", None), "thinking")
    _set("reasoning_effort", getattr(rm, "reasoning_effort", None),
         "reasoning_effort")
    if not getattr(args, "no_mmproj", False):
        _set("mmproj", rm.mmproj, "mmproj")
    items = tuple(getattr(rm, "adapter_list", ()) or ())
    _set("adapter", [(a.path, a.strength) for a in items] or None, "adapter")
    cvec_items: tuple = tuple(getattr(rm, "cvec_list", ()) or ())
    if cvec_items and "control_vector" not in explicit:
        _set("control_vector",
             [(c.path, c.strength) for c in cvec_items], "control_vector")
        if "control_vector_layer_range" not in explicit:
            ranges = [getattr(c, "layer_range", None) for c in cvec_items]
            if any(r is not None for r in ranges):
                if len(set(ranges)) == 1 and ranges[0] is not None:
                    _set("control_vector_layer_range", list(ranges[0]),
                         "control_vector_layer_range")
                else:
                    args._cvec_ranges = ranges
        if "control_vector_mode" not in explicit:
            modes = [getattr(c, "apply_mode", "add") or "add" for c in cvec_items]
            if any(m != "add" for m in modes):
                if len(set(modes)) == 1:
                    _set("control_vector_mode", modes[0], "control_vector_mode")
                else:
                    args._cvec_modes = modes
    _set("draft_gguf", rm.draft_gguf, "draft_gguf")
    _set("typical_accept", getattr(rm, "typical_accept", None), "typical_accept")
    if not getattr(args, "no_asr", False):
        _set("asr", getattr(rm, "asr", None), "asr")
        if getattr(rm, "no_asr", False):
            _set("no_asr", True, "asr")
    rope = getattr(rm, "rope_scaling", None)
    if rope is not None:
        # The config's rope_scaling block, one flag at a time, so an explicit
        # flag wins over its key.
        scale_given = {"rope_scale", "rope_freq_scale"} & explicit
        for dest in ROPE_FLAGS:
            if scale_given and dest in ("rope_scale", "rope_freq_scale"):
                continue  # two spellings of one value: the flag wins
            _set(dest, getattr(rope, dest), dest.replace("_", "-"))
    if hasattr(args, "speculative") and "speculative" not in explicit:
        # Config is authoritative for a configured model id: write the resolved bool
        # (True or False) so the native-head auto never second-guesses a config
        # opt-out. `speculative: auto` and a discover scan's MTP model stay on the
        # auto path, as a bare file path does, which drops a drafter that does not
        # fit beside the experts.
        auto = getattr(rm, "speculative_auto", False)
        args.speculative = None if auto else bool(rm.speculative)
        # The entry's drafter file is an auto drafter too.
        args.draft_gguf_auto = auto and "draft_gguf" not in explicit
        if args.speculative:
            applied.append("speculative")
    if (rm.stream and "stream_cpu" not in explicit
            and "stream_experts" not in explicit):
        if rm.stream == "cpu" and hasattr(args, "stream_cpu"):
            args.stream_cpu = True
            applied.append("stream-cpu")
        elif rm.stream == "experts" and hasattr(args, "stream_experts"):
            args.stream_experts = True
            applied.append("stream-experts")
    if (getattr(rm, "moe_expert_mass", None) is not None
            and "moe_expert_mass" not in explicit
            and hasattr(args, "moe_expert_mass")
            # an explicit --moe-expert-probe wins over the config's mass
            # (they are mutually exclusive: the probe must stay lossless)
            and not getattr(args, "moe_expert_probe", False)):
        args.moe_expert_mass = rm.moe_expert_mass
        applied.append("moe-expert-mass")
    for dest, label in (("moe_experts", "moe-experts"),
                        ("moe_miss_shed", "moe-miss-shed"),
                        ("moe_layer_shed", "moe-layer-shed"),
                        ("moe_prestage", "moe-prestage"),
                        ("stream_fast_disk", "stream-fast-disk")):
        if (getattr(rm, dest, None) is not None and dest not in explicit
                and hasattr(args, dest)):
            setattr(args, dest, getattr(rm, dest))
            applied.append(label)
    # No flag: the load sets it over GMLX_STREAM_PLE (_apply_tables_key).
    if getattr(rm, "tables", None) is not None:
        args.tables = rm.tables
        applied.append("tables")
    return applied


# GMLX_STREAM_PLE as the shell set it, read at the first load whose
# config entry sets ``tables``.
_PLE_SHELL: list = []


def _apply_tables_key(args) -> None:
    """Set the config entry's ``tables`` key (``args.tables``) for this
    load as GMLX_STREAM_PLE, which every table decision reads, as a serve
    build's env window sets it: the key wins over the shell's variable.
    A later load with no key gets the shell's value back."""
    tables = getattr(args, "tables", None)
    if tables is None and not _PLE_SHELL:
        return
    if not _PLE_SHELL:
        _PLE_SHELL.append(os.environ.get("GMLX_STREAM_PLE"))
    value = tables if tables is not None else _PLE_SHELL[0]
    if value is None:
        os.environ.pop("GMLX_STREAM_PLE", None)
    else:
        os.environ["GMLX_STREAM_PLE"] = value


def split_path_intent(args) -> None:
    """Support ``path@intent`` addressing for a bare GGUF file: when the
    positional doesn't exist as-is, ends with an ``@<built-in intent>`` suffix,
    and the head does exist on disk, strip the suffix into ``args.profile``.
    Strictly gated on head-exists, so files whose names contain ``@`` (checked
    whole, first) and ``hf:...@rev`` refs are unaffected - the same last-``@``
    rule as config addressing."""
    raw = getattr(args, "gguf", None)
    if not raw or "@" not in raw or not hasattr(args, "profile"):
        return
    if raw.startswith(("hf:", "http://", "https://")):
        return
    if os.path.exists(os.path.expanduser(raw)):
        return
    head, tail = raw.rsplit("@", 1)
    import gmlx.gen.profiles as fam
    if tail in fam.BUILTIN_INTENTS and os.path.exists(os.path.expanduser(head)):
        args.gguf = head
        args.profile = args.profile or tail


def apply_family_defaults(args, parser, argv) -> int | None:
    """Seed a bare GGUF path's model-card family defaults (profiles.py) onto
    the CLI args - the same lowest layer the server applies - filling only
    flags the user didn't pass. ``--profile`` picks a built-in intent
    (``coding`` / ``creative`` / ...). Skipped when the model came from the
    config (the family layer already rode :func:`config.resolve_model`) or with
    ``--no-family-defaults`` / ``GMLX_NO_FAMILY_DEFAULTS=1``. Returns an
    exit code for an unknown ``--profile``, else ``None``."""
    if getattr(args, "_config_resolved", False):
        return None
    intent = getattr(args, "profile", None)
    if (getattr(args, "no_family_defaults", False)
            or os.environ.get("GMLX_NO_FAMILY_DEFAULTS")):
        if intent:
            print("error: --profile is a family-defaults feature; drop "
                  "--no-family-defaults (or the env opt-out) to use it",
                  file=sys.stderr)
            return 2
        return None
    import gmlx.gen.profiles as fam
    from gmlx.load.discovery import header_meta

    if intent is not None and intent not in fam.BUILTIN_INTENTS:
        print(f"error: unknown profile {intent!r}; built-in intents: "
              f"{', '.join(sorted(fam.BUILTIN_INTENTS))} (see `gmlx profiles`)",
              file=sys.stderr)
        return 2
    meta = header_meta(args.gguf)      # cached; the MTP auto probe shares it
    family = (fam.detect_family(meta.get("arch"), meta.get("name"))
              if meta else "default")
    groups = fam.groups_for(family, intent)
    # The GGUF's own embedded model-card sampling (general.sampling.*) refines
    # the arch-family guess; explicit flags still win via `explicit`.
    hs = (meta or {}).get("sampling") or {}
    if hs:
        groups = {**groups, "sampling": {**groups.get("sampling", {}), **hs}}
    label = fam.FAMILIES.get(family, {}).get("label", family)
    # An intent the family defines no delta for resolves to the base defaults;
    # say so instead of a banner claiming the intent was applied.
    has_delta = bool(intent) and bool(fam.family_intents(family).get(intent))
    if intent and not has_delta:
        print(f"[family] note: {label} has no @{intent} tuning - the family "
              f"base defaults apply", file=sys.stderr)
    explicit = _explicit_dests(parser, argv)
    applied = _apply_sampling_to_args(args, groups.get("sampling"), explicit,
                                      groups.get("chat_template_kwargs"))
    if applied:
        suffix = f" @{intent}" if has_delta else ""
        src = f"{label}{suffix} + gguf header" if hs else f"{label}{suffix}"
        # Deferred to print_family_note() after a successful load: the banner
        # must never trail a load failure claiming defaults were applied.
        args._family_note = (
            f"[family] {src} defaults: "
            f"{', '.join(sorted(applied))}  (--no-family-defaults to disable)")
    return None


def normalize_kv_scheme(args) -> None:
    """An explicit --kv-quant-scheme auto is the unset default: every path
    that builds a cache picks per model, and the image path, which hands
    the scheme to mlx-vlm, must not pass "auto" on."""
    if getattr(args, "kv_quant_scheme", None) == "auto":
        args.kv_quant_scheme = None


def vlm_declines_kvarn(args) -> bool:
    """Whether the VLM path must keep an fp16 cache because kvarn was asked for.
    Prints the warning. The VLM path has no kvarn cache, and passing the width
    on would build an affine cache the user did not ask for."""
    if getattr(args, "kv_quant_scheme", None) != "kvarn":
        return False
    print("warning: --kv-quant-scheme kvarn is not applied on the VLM path "
          "yet; KV stays fp16", file=sys.stderr)
    return True


def vlm_declines_attention(model) -> bool:
    """Whether the VLM path must keep an fp16 cache because the model's
    attention cannot read an affine-quantized one. Prints the warning.
    mlx-vlm quantizes every layer it is handed, with no per-layer policy."""
    from gmlx.cache.kv_policy import attention_kv_decline

    reason = attention_kv_decline(model)
    if reason is None:
        return False
    print(f"warning: --kv-bits dropped on the VLM path: {reason}",
          file=sys.stderr)
    return True


def vlm_kv_width(args, model) -> int | None:
    """The cache width the VLM stream packs at, or None when no width was
    asked for or a decline keeps the cache fp16. Installs the rotating-safe
    quantizer serve uses, so a sliding-window layer stays fp16 instead of
    stopping the first prefill chunk with ``RotatingKVCache Quantization
    NYI``."""
    kv_bits = getattr(args, "kv_bits", None)
    if kv_bits is None:
        return None
    if vlm_declines_kvarn(args) or vlm_declines_attention(model):
        return None
    from gmlx.cache.apc_pooling import install_safe_kv_quantization

    install_safe_kv_quantization()
    return kv_bits


def maybe_load_from_config(args, parser, argv) -> int | None:
    """If the positional model isn't an on-disk file (nor a remote ref), resolve it as a
    server-config model id/alias and overlay that model's settings onto ``args`` (and
    set ``args.gguf`` to its resolved path - including hf-cache-resident GGUFs). Returns
    an int return code on a config error, else ``None`` (whether or not a match was
    found - an unmatched name falls through to the caller's file-miss error). Sets
    ``args._config_resolved`` on a match so the bare-path family-defaults layer
    knows to stand down."""
    raw = args.gguf
    if os.path.exists(os.path.expanduser(raw)):
        return None
    if raw.startswith(("hf:", "http://", "https://")):
        return None
    # Only a bare name (no path separator, not a .gguf filename) is treated as a
    # config model id/alias; an obvious path is left to the file-miss error so a
    # typo'd path never silently reads the default config.
    if "/" in raw or os.sep in raw or raw.lower().endswith(".gguf"):
        return None
    import gmlx.config as cfgmod

    try:
        cfg, cfg_path = cfgmod.load_cli_config(getattr(args, "config", None))
        if cfg is None:
            return None
        # Family detection before resolution, so the family base layer (and
        # family-resolved @intents) shape the overlay exactly like the server.
        from gmlx.load.discovery import fill_families, merge_discovered
        if raw.split("@", 1)[0] not in cfg.models and raw not in cfg.aliases:
            merge_discovered(cfg)
        fill_families(cfg)
        rm = cfgmod.resolve_cli_model(
            raw, cfg, request_profile=getattr(args, "profile", None))
    except cfgmod.ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if rm is None:
        return None
    explicit = _explicit_dests(parser, argv)
    applied = _apply_resolved_to_args(args, rm, explicit)
    args.gguf = rm.path
    args._config_resolved = True
    print(f"[config] '{raw}' -> {rm.path}  (from {cfg_path})")
    if applied:
        print(f"[config] applied: {', '.join(sorted(applied))}")
    return None


def _lift_stream_cb_caps(argv: list[str]) -> None:
    """Lift MLX's command-buffer split caps for streaming placements.

    MLX reads the env caps once, as it fills its first command buffer,
    into its global caps, so this must run at entry, before any GPU work.
    The MLX defaults of the
    time (10 ops / 40 MB per buffer) split a streamed decode token into
    about 1450 command buffers whose turnaround gaps left the GPU 18%
    utilized; the lift measured +40% streamed decode, output
    bit-identical. The device defaults are 50 ops / 50 MB now, and each
    prefill and decode step of run, chat and serve sets its model's caps
    (cb_phase.prefill_caps and decode_caps), so the lift holds the load
    only: the streamed install ends it (cb_phase.end_lift), with
    GMLX_CB_PHASE=0 too. No prefill wants the lift: a coarse buffer
    keeps a finished layer's buffers in flight while the next layer
    allocates, and can exhaust memory on deep prompts. setdefault keeps
    explicit overrides in charge, and a cap set before the lift, either
    one, is the user's pin, which cb_phase leaves alone in every phase.
    """
    if any(a in ("--stream-experts", "--stream-cpu") for a in argv):
        from gmlx.serve.cb_phase import env_caps_set, note_lift

        if not env_caps_set():
            note_lift()
        os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "400")
        os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")


def _ensure_stream_cb_caps(args) -> None:
    """Same lift for the load of a placement that came from config, not
    argv. MLX has read the env by the time the overlay runs, so write the
    global caps instead; the streamed install sets back the caps it found.
    Also latches the stream flags before the load, for `run` and `chat`
    alike: the warm touch reads the latch to leave the streamable tables
    and the expert stacks untouched. And it declares the table stream's
    install on the model of ``args.gguf`` and decides the wired cap
    (``_decide_table_cap``), for a caller that has not yet."""
    from gmlx.stream.table_stream import force_table_stream

    stream = bool(getattr(args, "stream_experts", False)
                  or getattr(args, "stream_cpu", False))
    force_table_stream(stream)
    _decide_table_cap(args)
    if stream:
        _lift_live_cb_caps()


def _decide_table_cap(args) -> None:
    """Declare that the placement installs the table stream on the model
    of ``args.gguf``, so a table that streams may load outside MLX's
    tracker (``table_stream.table_install_follows``), and decide from
    that one model and its stream flags whether the process runs under
    the wired cap (``capacity.decide_cap``). Before the first fit: the
    check before the load (``preload_wire_check``) and the run preflight
    read the decision. `run --report-only` builds no model and installs
    nothing. First it sets the config entry's ``tables`` key for the
    load (``_apply_tables_key``)."""
    _apply_tables_key(args)
    if getattr(args, "report_only", False):
        return
    from gmlx.memory.ceiling import decide_cap
    from gmlx.stream.table_stream import table_install_follows

    path = getattr(args, "gguf", None)
    table_install_follows(path)
    decide_cap([(path, stream_placement(args))])


def stream_placement(args) -> str | None:
    """The stream placement the flags of ``args`` ask for: ``"cpu"``,
    ``"experts"`` or None."""
    return ("cpu" if getattr(args, "stream_cpu", False)
            else "experts" if getattr(args, "stream_experts", False)
            else None)


def _lift_live_cb_caps() -> None:
    """The streaming command-buffer caps in the global table, for the
    load of a placement from config."""
    from gmlx.serve.cb_phase import env_caps_set, lift

    if env_caps_set():
        return                       # argv path already latched it, or the
                                     # user pinned their own caps
    lift()


# Tokens a chat template adds around the prompt (roles, a reasoning
# preamble), priced on top of the prompt text.
_TEMPLATE_TOKENS = 256


def run_room_depth(args, *, mtp: bool = True) -> int | None:
    """The KV depth ``gmlx run`` prices its resident wire check at: the
    prompt and the system prompt (two bytes of text a token or more), a
    chat template allowance and the reply cap; or the deepest row of the
    bench that runs (--bench-depths, else --bench) and its decode tokens.
    None prices the serve context: an uncapped reply, an image or audio
    input (their token counts are known only once the processor loads;
    audio for a model's own speech encoder counts 80 ms a token), an
    unparsable bench list, or a run that loads an MTP drafter (with
    ``mtp`` False, the depth of the run without one). None for a path
    that is no file, which the run then names."""
    path = os.path.expanduser(getattr(args, "gguf", None) or "")
    if not os.path.isfile(path):
        return None
    if mtp and _mtp_loads(args, path):
        return None
    mode = _run_mode(args)
    if mode in _BENCH_DECODE:
        try:
            deepest = max(int(x) for x in getattr(args, mode).split(",")
                          if x.strip())
        except ValueError:
            return None
        return deepest + (getattr(args, "bench_decode_tokens", None)
                          or _BENCH_DECODE[mode])
    images, audios = _media_inputs(args)
    speech = None if images or not audios else speech_audio(args)
    if (images or audios) and speech is None:
        return None
    cap = getattr(args, "max_tokens", None)
    if (not cap or cap <= 0) and speech and getattr(args, "_transcribes", False):
        from gmlx.models.nemotron_h.transcription import output_budget

        cap = output_budget(speech[0], speech[1])
    if not cap or cap <= 0:
        return None
    prompt_file = getattr(args, "prompt_file", "")
    try:
        text = (os.path.getsize(os.path.expanduser(prompt_file))
                if prompt_file
                else len((getattr(args, "prompt", "") or "").encode()))
    except OSError:
        return None
    text += len((getattr(args, "system_prompt", None) or "").encode())
    template = (0 if getattr(args, "no_chat_template", False)
                else _TEMPLATE_TOKENS)
    return text // 2 + template + cap + (speech[1] if speech else 0)


def _media_inputs(args) -> tuple[list[str], list[str]]:
    """The --image and --audio paths of a run."""
    return ([s for s in (getattr(args, "image", None) or "").split(",")
             if s.strip()],
            [s for s in (getattr(args, "audio", None) or "").split(",")
             if s.strip()])


def is_speech_encoder(path) -> bool:
    """Whether ``path`` is a speech encoder GGUF that feeds a text model's
    embeddings (Nemotron 3.5 Transcribe's)."""
    from gmlx.load.discovery import is_speech_encoder as is_encoder

    return is_encoder(path)


def pair_speech_encoder(args, *, always: bool) -> None:
    """Give a model that hears audio through its own speech encoder that
    encoder as its mmproj, from the model's folder: on ``run`` when it
    has --audio, in chat (``always``) for audio staged at any turn. An
    explicit --mmproj or --no-mmproj wins. Raises ValueError for --asr on
    such a model, and for --audio when no encoder is found."""
    audios = _media_inputs(args)[1]
    no_pair = (getattr(args, "mmproj", None) or getattr(args, "no_mmproj", False)
               or not (always or audios))
    # Before the header read, which imports the loader stack: the pre-load
    # path checks run first.
    if no_pair and not getattr(args, "asr", None):
        return
    from gmlx.load.discovery import find_speech_encoder, header_meta

    meta = header_meta(args.gguf)
    if not meta or not meta.get("speech_checkpoint"):
        return
    if getattr(args, "asr", None):
        raise ValueError(
            "this model hears audio through its own speech encoder: pass "
            "that GGUF as --mmproj, not --asr")
    if no_pair:
        return
    path = find_speech_encoder(args.gguf)
    if path is None:
        if audios:
            raise ValueError(
                "--audio needs this model's speech encoder GGUF, and none "
                "is beside the model: pass it as --mmproj")
        return
    args.mmproj = path
    print(f"[asr] speech encoder: {os.path.basename(path)}", file=sys.stderr)


def speech_clips(args) -> list | None:
    """A run's --audio clips as 16 kHz samples, read once, when its mmproj
    is a speech encoder; else None (and None for a clip that does not
    read, which the processor then names)."""
    clips = _media_inputs(args)[1]
    if not clips or not is_speech_encoder(getattr(args, "mmproj", None)):
        return None
    cached = getattr(args, "_speech_clips", None)
    if cached is None:
        from gmlx._vendor.mlx_vlm.utils import load_audio

        try:
            cached = [load_audio(os.path.expanduser(c), sr=16000)
                      for c in clips]
        except (OSError, ValueError, RuntimeError):
            return None
        args._speech_clips = cached
    return cached


def speech_prompt(model, processor, prompt: str, clips: list):
    """``(token ids, prompt rows)`` of a rendered prompt and its speech
    clips: the placeholders expanded, the rows built a chunk at a time
    as the model's prefill reads them."""
    from gmlx._vendor.mlx_vlm.utils import prepare_inputs

    inputs = prepare_inputs(processor, audio=clips, prompts=prompt)
    input_ids = inputs["input_ids"]
    data = {k: v for k, v in inputs.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")}
    rows = model.get_input_embeddings(input_ids, None, prompt_rows=True,
                                      **data).inputs_embeds
    return input_ids[0].tolist(), rows


def image_prompt(model, processor, prompt: str, images: list):
    """``(token ids, prompt rows)`` of a rendered prompt and its images:
    the placeholders expanded and the vision rows placed in them."""
    from gmlx._vendor.mlx_vlm.utils import prepare_inputs

    inputs = prepare_inputs(processor, images=images, prompts=prompt)
    input_ids = inputs["input_ids"]
    data = {k: v for k, v in inputs.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")}
    rows = model.get_input_embeddings(input_ids, inputs["pixel_values"],
                                      **data).inputs_embeds
    return input_ids[0].tolist(), rows


def speech_audio(args) -> tuple[float, int] | None:
    """Seconds and audio tokens of a run's speech clips (``speech_clips``),
    else None."""
    clips = speech_clips(args)
    if clips is None:
        return None
    from gmlx.models.nemotron_h.speech import num_audio_tokens

    return (sum(len(c) for c in clips) / 16000,
            sum(num_audio_tokens(len(c)) for c in clips))


def unfit_request(model, tokenizer, prompt: str, audio_tokens: int,
                  max_tokens, step) -> str | None:
    """Why a run's prompt and output budget cannot fit this Mac at the
    smallest prefill step (``prefill_decay.request_fit``), else None."""
    from gmlx.gen.prefill_decay import request_fit

    try:
        tokens = len(tokenizer.encode(prompt)) + int(audio_tokens)
    except Exception:
        return None
    gen = max(0, int(max_tokens or 0))
    # Rows built a chunk at a time hold nothing between chunks.
    rows = 0 if getattr(model, "builds_prompt_rows", False) else None
    fit = request_fit(model, tokens, gen, int(audio_tokens), step,
                      embedded_rows=rows)
    if fit is None or fit[0] is not None:
        return None
    _, need, room = fit
    return (f"this run needs an estimated {need / 1e9:.2f} GB beside the "
            f"model weights for {tokens:,} prompt tokens and {gen:,} output "
            f"tokens, and this Mac leaves {room / 1e9:.2f} GB under its "
            "memory ceiling. Use a shorter prompt"
            + (" or clip" if audio_tokens else "") + ", or a lower --max-tokens")


def transcribes(args, parser, argv) -> bool:
    """Whether a run transcribes its --audio: the mmproj is a speech
    encoder and the user wrote no prompt."""
    return (bool(_media_inputs(args)[1])
            and is_speech_encoder(getattr(args, "mmproj", None))
            and not _explicit_dests(parser, argv) & {"prompt", "prompt_file"})


def apply_transcription_defaults(args, parser, argv) -> None:
    """A run with --audio on a model with a speech encoder and no prompt
    of its own transcribes: the model card's instruction, greedy decoding,
    no thinking, and a token budget for the audio's length. A flag the
    user passed keeps its value."""
    if not transcribes(args, parser, argv):
        return
    from gmlx.models.nemotron_h import transcription

    explicit = _explicit_dests(parser, argv)
    args.prompt = transcription.transcription_instruction()
    for dest, value in (("temp", 0.0), ("top_p", 1.0), ("thinking", "off")):
        if dest not in explicit:
            setattr(args, dest, value)
    speech = speech_audio(args)
    if "max_tokens" not in explicit and speech is not None:
        args.max_tokens = transcription.output_budget(
            speech[0], speech[1] + _TEMPLATE_TOKENS)
    print("[asr] transcribing: the model card's instruction, greedy, no "
          "thinking (--prompt to ask something else)", file=sys.stderr)


def _audio_companion(args) -> str | None:
    """The speech companion that reads this run's --audio, or None when the
    model takes audio another way or no audio is given. Raises ValueError
    for a model that reads audio through a companion when none is paired."""
    from gmlx import asr

    if not _media_inputs(args)[1] or not asr.pairs_with_companion(args.gguf):
        return None
    path = asr.companion_path(args.gguf, getattr(args, "asr", None),
                              getattr(args, "no_asr", False))
    if path is None:
        raise ValueError(asr.NO_COMPANION)
    return path


def _audio_prompt_ids(args, tok, companion: str, template_kwargs) -> list[int]:
    """The prompt ids of a run with --audio on a model that reads audio
    through ``companion``: each clip an audio part before the prompt, the
    template's markers replaced by the transcripts."""
    from gmlx import asr
    from gmlx.gen.generation import encode_prompt
    from gmlx.serve.media_programs import decode_mono

    speech = asr.companion(companion)
    clips = _media_inputs(args)[1]
    print(f"[asr] transcribing {len(clips)} clip(s) with "
          f"{os.path.basename(companion)}", file=sys.stderr)
    texts = [speech.transcribe(decode_mono(os.path.expanduser(c), speech.sample_rate))
             for c in clips]
    messages = []
    if args.system_prompt:
        messages.append({"role": "system", "content": args.system_prompt})
    messages.append({"role": "user", "content": [{"type": "audio"}] * len(clips)
                     + [{"type": "text", "text": args.prompt}]})
    rendered = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True,
                                       **(template_kwargs or {}))
    marker = asr.marker_id(tok)
    if marker is None:
        raise ValueError("the model's tokenizer has no audio marker token")
    return asr.splice(encode_prompt(tok, rendered), marker, texts,
                      lambda t: tok.encode(t, add_special_tokens=False))


def _run_mode(args) -> str:
    """The path ``gmlx run`` dispatches to: ``speech`` (--speech-out),
    ``vlm_mtp`` (a --mmproj load
    with no image unless the family drafts on images (``_images_draft``),
    and no audio unless a speech encoder hears it, when a drafter is
    available), ``vlm``,
    ``bench_depths``, ``bench`` or ``generate``. ``gmlx chat`` without
    --mmproj is ``generate``."""
    if getattr(args, "mmproj", None):
        if getattr(args, "speech_out", None):
            return "speech"
        if _media_drafts(args) and _vlm_mtp_drafter_available(args):
            return "vlm_mtp"
        return "vlm"
    if getattr(args, "bench_depths", ""):
        return "bench_depths"
    if getattr(args, "bench", ""):
        return "bench"
    return "generate"


def _mtp_loads(args, path: str) -> bool:
    """Whether ``gmlx run`` or ``gmlx chat`` loads an MTP drafter beside
    the model: the rule of the path it dispatches to (``_run_mode``)."""
    mode = _run_mode(args)
    if mode == "bench_depths":
        return _bench_depths_speculative(args)
    if mode == "generate":
        return resolve_speculative(args, path)[0]
    return mode == "vlm_mtp"


def _drafter_bytes(args, path: str) -> int:
    """Bytes of the MTP drafter a run or chat loads beside the model
    (``_mtp_loads``), in the load's order (``speculative_drafter_bytes``):
    the --draft-gguf file, else the companion the load finds, else the
    model's own NextN blocks. 0 when none loads."""
    if not _mtp_loads(args, path):
        return 0
    from gmlx.load.discovery import speculative_drafter_bytes

    native = getattr(args, "native_mtp", False)
    draft = None if native else getattr(args, "draft_gguf", None)
    return speculative_drafter_bytes(path, draft)


def _drafter_holds_experts(args, path: str) -> bool:
    """Whether the drafter file a run loads beside the model, in the
    load's order (``discovery.speculative_drafter_file``), keeps its
    experts in memory past the stream budget
    (``discovery.drafter_holds_experts``). False for the model's own head."""
    if getattr(args, "native_mtp", False):
        return False
    from gmlx.load.discovery import (drafter_holds_experts,
                                     speculative_drafter_file)

    return drafter_holds_experts(
        speculative_drafter_file(path, getattr(args, "draft_gguf", None)))


def _mtp_auto(args) -> bool:
    """Whether a drafter that loads (``_mtp_loads``) comes from the auto
    path: no --speculative, --draft-gguf or --native-mtp asked for it. A
    config entry's draft_gguf with ``speculative: auto`` is auto too."""
    return (getattr(args, "speculative", None) is None
            and (not getattr(args, "draft_gguf", None)
                 or getattr(args, "draft_gguf_auto", False))
            and not getattr(args, "native_mtp", False))


def bare_run_drafter_bytes(path: str) -> int:
    """Bytes of the auto MTP drafter ``gmlx run <path>`` loads with no
    flag (``_drafter_bytes``), which ``gmlx validate`` prices beside the
    experts."""
    return _drafter_bytes(_build_parser().parse_args([path]), path)


class _Same(enum.Enum):
    DEPTH = 0


def preload_wire_check(args, *, depth: int | None,
                       depth_without_mtp: int | None | _Same = _Same.DEPTH) -> None:
    """Before the weights load, judge a MoE's resident set against live
    memory (``budget.check_resident_wire``), with the KV room at
    ``depth`` tokens (None: the serve context). One that does not fit,
    or is past the stream budget, streams its experts:
    ``args.stream_experts`` is set, so the latch and the warm touch leave
    them alone. The set is the text tensors less the tables the load
    reads from the file, with the mmproj and the MTP drafter that load
    beside it. A set short of the memory free now that its streamable
    tables keep out first reads them from the file
    (``check_wire_with_tables``): the step is latched for the load
    (``table_stream.stream_tables_for_memory``), and the experts stay in
    memory. An auto drafter that tips it over is dropped
    (``check_wire_beside_drafter``), and the set is judged alone at
    ``depth_without_mtp`` (``depth`` unless given): the experts stay in
    memory with auto MTP off, or they stream. A DFly2 drafter keeps the
    experts in memory past the stream budget when the pair fits the free
    RAM (``_drafter_holds_experts``). A set short of the memory
    not wired is judged again once that memory stops rising
    (``budget.settled_wire_check``). A set that stays in memory wires in
    chunks at its install (``table_stream.guard_resident_wire``), and may
    hold its tables as their bytes (``table_stream.allow_table_hold``):
    a per-layer table only when the page cache holds it
    (``capacity.table_pages_cached``). A dense model, a streamed placement and GMLX_OVERCOMMIT=1 load as
    asked. Every load prices its install's own check at the depth of the
    load it makes, and names the tables it reads from the file
    (``say_tables_offloaded``)."""
    from gmlx.stream import budget as bmod
    from gmlx.stream.table_stream import (allow_table_hold,
                                          guard_resident_wire,
                                          stream_tables_for_memory)

    if depth_without_mtp is _Same.DEPTH:
        depth_without_mtp = depth
    bmod.set_wire_room_depth(depth)
    path = os.path.expanduser(getattr(args, "gguf", "") or "")
    if path:
        stream_tables_for_memory(path, False)
        guard_resident_wire(path, False)
        allow_table_hold(path, False)
    if getattr(args, "stream_cpu", False):
        return
    if getattr(args, "stream_experts", False):
        if path and os.path.isfile(path):
            say_tables_offloaded(path, _streamed_tables(path))
        return
    if not path or not os.path.isfile(path):
        return
    from gmlx.serve.capacity import streamed_expert_bytes

    if not streamed_expert_bytes(path):
        return
    from gmlx.device import stream_budget_bytes
    from gmlx.load.discovery import text_tensor_bytes
    from gmlx.serve.capacity import (deferred_table_bytes,
                                     gathered_hold_bytes,
                                     streamed_table_bytes,
                                     table_pages_cached)
    from gmlx.stream.table_stream import stream_ple_env

    text = text_tensor_bytes(path)
    if not text:
        return
    mmproj = os.path.expanduser(getattr(args, "mmproj", None) or "")
    extra = os.path.getsize(mmproj) if mmproj and os.path.isfile(mmproj) else 0
    # Before _drafter_bytes, whose --native-mtp sets --speculative (the
    # native_mtp term covers that too).
    auto = _mtp_auto(args)
    deferred = deferred_table_bytes(path)
    # The tables the budget step leaves in the set, which the step for
    # the memory free now may read from the file.
    tables = (0 if stream_ple_env() == "0"
              else max(0, streamed_table_bytes(path) - deferred))
    drafter = _drafter_bytes(args, path)
    # A run prefills a model kept in memory in chunks of the asked step,
    # else 2048 rows, and of at most _PREFILL_CHUNK rows beside a drafter.
    from gmlx.gen.generation import _PREFILL_CHUNK
    from gmlx.gen.prefill_decay import _STOCK_BASE

    plain = getattr(args, "prefill_step_size", None) or _STOCK_BASE
    room = bmod.kv_room_bytes(path, step=_PREFILL_CHUNK if drafter else plain,
                              depth=depth, resident=True)
    alone = (room if depth_without_mtp == depth and not drafter
             else bmod.kv_room_bytes(path, step=plain, depth=depth_without_mtp,
                                     resident=True))
    hold = bool(drafter) and _drafter_holds_experts(args, path)
    # A per-layer table held by the arch's rule is held only on a set
    # that fits whole, and only from the page cache: from the disk, the
    # load reads it from the file, and its read-ahead fills the cache.
    gathered = gathered_hold_bytes(path) if tables else 0
    check = bmod.settled_wire_check(lambda: bmod.check_wire_with_tables(
        text - deferred + extra, tables, drafter,
        auto=auto, room_bytes=room.bytes, alone_room_bytes=alone.bytes,
        kept_streamed=_run_mode(args) == "vlm_mtp",
        budget=stream_budget_bytes(), hold=hold,
        held_tables=bool(gathered)))
    from gmlx.load import loadlog

    if check.mtp_off:
        # No drafter loads: a resident load with auto MTP off, or a
        # streamed one, which takes no auto drafter.
        room, depth = alone, depth_without_mtp
        bmod.set_wire_room_depth(depth)
        args.draft_gguf = None
    if check.table_bytes:
        stream_tables_for_memory(path)
    if check.fits:
        guard_resident_wire(path, room=room)
        # Judged with the tables the load holds as their bytes.
        cold = (bool(gathered) and not check.table_bytes
                and not table_pages_cached(path))
        allow_table_hold(path, not check.table_bytes and not cold)
        say_tables_offloaded(path, deferred + check.table_bytes
                             + (gathered if cold else 0))
        if check.mtp_off:
            loadlog.warn(f"[mtp] {check.mtp_off_line()}")
            args.no_speculative = True
        return
    # The streamed load reads the tables from the file with the experts.
    say_tables_offloaded(path, _streamed_tables(path))
    loadlog.warn(f"[stream] {check.line(room, depth)}")
    args.stream_experts = True
    # The install names this leg, not the flag.
    args.stream_fallback = check.reason


def _streamed_tables(path: str) -> int:
    """Bytes of the tables a load that streams its experts reads from
    the file: those its ladder streams, or at least those no array can
    hold."""
    from gmlx.serve.capacity import held_table_bytes, predicted_stream_bytes

    return max(predicted_stream_bytes(path)[0], held_table_bytes(path))


def say_tables_offloaded(path: str, table_bytes: int) -> None:
    """The [stream] line of a load that reads ``table_bytes`` of the
    streamable tables of ``path`` from the file. Nothing for 0."""
    if not table_bytes:
        return
    from gmlx.load import loadlog
    from gmlx.serve.capacity import table_label
    from gmlx.stream.budget import tables_offloaded

    loadlog.warn("[stream] " + tables_offloaded(table_label(path), table_bytes))


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    from gmlx.stream import budget as bmod

    try:
        return _main(argv, prog)
    finally:
        # The run's KV depth prices only its own load.
        bmod.set_wire_room_depth(None)


def _main(argv: list[str] | None, prog: str | None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    _lift_stream_cb_caps(argv)
    parser = _build_parser(prog or f"{_prog()} run")
    args = parser.parse_args(argv)
    split_path_intent(args)
    rc = maybe_load_from_config(args, parser, argv)
    if rc is not None:
        return rc
    try:
        pair_speech_encoder(args, always=False)
        clips = speech_clips(args)
        if clips is not None:
            from gmlx.models.nemotron_h.transcription import check_clips

            check_clips([len(c) for c in clips])
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    args._transcribes = transcribes(args, parser, argv)
    from gmlx.commands import speech_run

    why = speech_run.refusal(args)
    if why:
        print(f"error: {why}.", file=sys.stderr)
        return 2
    # Before the first fit, so a load predicted to map a table untracked
    # is judged against the wired cap.
    _decide_table_cap(args)
    if not args.report_only:
        preload_wire_check(args, depth=run_room_depth(args),
                           depth_without_mtp=run_room_depth(args, mtp=False))
    _ensure_stream_cb_caps(args)
    from gmlx.serve.cb_phase import install_cb_phase_steps

    # Each prefill on its model's prefill caps; from the first token, the
    # model's decode caps.
    install_cb_phase_steps()
    if args.draft_gguf and not getattr(args, "draft_gguf_auto", False):
        args.speculative = True  # same implication as `serve`
    if args.stochastic_mtp is not None:
        from gmlx.spec.speculative import set_stoch_accept

        set_stoch_accept(args.stochastic_mtp)
    if args.typical_accept is not None:
        from gmlx.spec.speculative import set_typical_accept

        try:
            set_typical_accept(args.typical_accept)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if args.adapter and args.mmproj:
        print(
            "error: --adapter (live GGUF LoRA) on a --mmproj base is not "
            "supported yet.",
            file=sys.stderr,
        )
        return 2
    if getattr(args, "control_vector", None) and (args.mmproj or getattr(args, "_transcribes", False)):
        print(
            "error: --control-vector on a --mmproj or speech base is not "
            "supported yet.",
            file=sys.stderr,
        )
        return 2
    if args.speculative and args.stream_cpu:
        # --stream-experts composes with MTP (streaming placement after
        # load_mtp_model; auto-MTP still defers under streaming, explicit
        # --speculative opts in). CPU-stream verify stays unsupported.
        print(
            "error: --stream-cpu on a --speculative/MTP base is not "
            "supported yet.",
            file=sys.stderr,
        )
        return 2
    if args.mmproj:
        # The VLM path has no bench/report plumbing. Refuse rather than
        # silently dispatch to plain generation. --stream-experts stays
        # supported: the placement goes on the text tower after the VLM
        # load, and the vision tower stays resident. --stream-cpu does not,
        # because it moves the default device, and it moves the vision tower
        # to the CPU with it.
        unsupported = [
            flag
            for flag, on in (
                ("--bench", bool(args.bench)),
                ("--bench-depths", bool(args.bench_depths)),
                ("--report-only", args.report_only),
                ("--stream-cpu", args.stream_cpu),
            )
            if on
        ]
        if unsupported:
            print(
                f"error: {', '.join(unsupported)} not supported with --mmproj",
                file=sys.stderr,
            )
            return 2
        ignored = [
            flag
            for flag, on in (
                ("--stop", args.stop is not None),
                ("--xtc-probability", args.xtc_probability != 0.0),
                ("--xtc-threshold", args.xtc_threshold != 0.0),
            )
            if on
        ]
        if ignored:
            print(
                f"warning: {', '.join(ignored)} ignored in VLM mode (text-only)",
                file=sys.stderr,
            )
    # Validate the paths cheaply before any load machinery (or its heavy
    # imports) runs, so a path typo (or a remote ref pasted at the wrong verb)
    # gets one clear line in milliseconds.
    gguf = os.path.expanduser(args.gguf)
    if not os.path.exists(gguf):
        if args.gguf.startswith(("hf:", "http://", "https://")):
            hint = (
                " (remote refs work with `gmlx validate` / "
                "`gmlx pull`; run needs a local file)"
            )
        else:
            hint = (
                " (not a file, and no matching model id/alias in your config - "
                "see `gmlx list` or your config's models:)"
            )
        print(f"error: no such file: {args.gguf}{hint}", file=sys.stderr)
        return 2
    args.gguf = gguf
    for flag, val in (
        ("--mmproj", args.mmproj),
        ("--draft-gguf", args.draft_gguf),
        *(("--adapter", p) for p in adapter_paths(args.adapter)),
        *(("--control-vector", p) for p in cvec_paths(args.control_vector)),
    ):
        if val and not os.path.exists(os.path.expanduser(val)):
            print(f"error: {flag}: no such file: {val}", file=sys.stderr)
            return 2
    twice = duplicate_adapter(args.adapter)
    if twice is not None:
        print(f"error: --adapter: {twice} is given twice", file=sys.stderr)
        return 2
    twice_cv = duplicate_cvec(args.control_vector)
    if twice_cv is not None:
        print(f"error: --control-vector: {twice_cv} is given twice",
              file=sys.stderr)
        return 2
    if args.control_vector_layer_range is not None:
        if not args.control_vector:
            print("error: --control-vector-layer-range requires --control-vector",
                  file=sys.stderr)
            return 2
        try:
            resolve_layer_range(args.control_vector_layer_range)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if getattr(args, "control_vector_mode", None) is not None and not args.control_vector:
        print("error: --control-vector-mode requires --control-vector",
              file=sys.stderr)
        return 2
    normalize_kv_scheme(args)
    rc = apply_family_defaults(args, parser, argv)
    if rc is not None:
        return rc
    apply_transcription_defaults(args, parser, argv)
    # After the config/family overlays: either may have seeded a cap.
    resolve_max_tokens(args)
    from gmlx.load.arch_table import UnsupportedArchError
    from gmlx.load.preflight import UnsupportedCodecError

    # Resolve --prompt-file here so it applies in every mode (generate, VLM,
    # bench prompts, --report-only template preview), not just plain generate.
    if args.prompt_file:
        try:
            with open(os.path.expanduser(args.prompt_file), "r") as f:
                args.prompt = f.read()
        except OSError as e:
            print(f"error: --prompt-file: {e}", file=sys.stderr)
            return 2
        print(f"[prompt] loaded {len(args.prompt)} chars from {args.prompt_file}")
    try:
        if args.report_only:
            return _report_only(args)
        # Unbounded, MLX caches freed prefill buffers up to 1.5x the
        # working set; serve's policy bounds them here too.
        from gmlx.memory.ceiling import apply_local_cache_limit

        apply_local_cache_limit((args.gguf, args.mmproj, args.draft_gguf),
                                verbose=args.verbose,
                                stream=stream_placement(args))
        # A loaded VLM serves text-only requests in place: route a text-only
        # request through the MTP path when a drafter is available
        # (--draft-gguf companion, a native head, or an autodetected
        # companion for a companion-only family), else plain VLM
        # generation. Other media -> VLM (the drafter idles that request).
        # The pre-load wire check prices the drafter by the same rule.
        mode = _run_mode(args)
        if mode == "vlm_mtp":
            if (not getattr(args, "draft_gguf", None)
                    and (_companion_only(args.gguf)
                         or not _has_native_mtp_head(args.gguf))):
                companion = _companion_drafter(args.gguf)
                if companion:
                    print(f"[mtp] companion MTP drafter detected: "
                          f"{os.path.basename(companion)}")
            return _run_vlm_mtp(args)
        if mode == "speech":
            from gmlx.commands import speech_run

            return speech_run.run(args)
        if mode == "vlm":
            # Why auto left the drafter out, only for media a drafter
            # would take: an image run of a family that drafts on none
            # decodes plain with or without one.
            note = _vlm_mtp_decision(args)[1] if _media_drafts(args) else ""
            if note:
                print(note)
            return _run_vlm(args)
        if mode == "bench_depths":
            return _run_bench_depths(args)
        if mode == "bench":
            return _run_bench(args)
        return _run_generate(args)
    except (UnsupportedCodecError, UnsupportedArchError) as e:
        return _report_error(e)          # skips loadlog's merged line
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (ImportError, ValueError, OSError, RuntimeError) as e:
        # OSError covers FileNotFoundError plus network/HF errors from
        # --hf-source; RuntimeError covers the loader's refusals and Metal
        # errors (e.g. out of GPU memory) - all written to stand alone, so a
        # traceback adds nothing. A load failure already printed loadlog's
        # merged line; _report_error doesn't stack a second one.
        return _report_error(e)
    except Exception as e:
        # UnsupportedVLMError, without importing transformers-heavy .vlm on
        # the text-only path: if .vlm was never imported, the exception
        # cannot be one of its.
        vlm_mod = sys.modules.get("gmlx.load.vlm")
        if vlm_mod is not None and isinstance(e, vlm_mod.UnsupportedVLMError):
            return _report_error(e)
        raise


# `gmlx` umbrella dispatcher - the console script.
# Verbs route to the per-area entry points (run == this module's `main`; serve /
# init / sync-models / launch / stop / restart / status / logs / service ==
# server.main; validate / pull / list / ps / profiles == manage; chat == chat;
# train == train; rl == rl; distill == distill; kld == kld; image == image;
# comfyui == comfyui; cluster == gmlx.cluster.cli; systemone == systemone).
# The macOS menu bar is `gmlx launch menubar`, not a top-level verb.
_VERBS = (
    "run",
    "chat",
    "talk",
    "serve",
    "init",
    "sync-models",
    "launch",
    "stop",
    "restart",
    "status",
    "logs",
    "service",
    "validate",
    "pull",
    "rm",
    "list",
    "ps",
    "systemone",
    "profiles",
    "doctor",
    "train",
    "rl",
    "capture",
    "cvec",
    "tokenize",
    "distill",
    "kld",
    "image",
    "video",
    "comfyui",
    "cluster",
    "completion",
)

# Convenience verb aliases, canonicalized before dispatch.
_VERB_ALIASES = {"ls": "list"}


def _print_umbrella_help(prog: str = "gmlx") -> None:
    from gmlx import DOCS_URL
    print(
        f"{prog} - a local inference platform for Apple Silicon: run, chat "
        "with, serve, and fine-tune GGUF models\n\n"
        f"usage: {prog} <command> [options]\n\n"
        "commands:\n"
        "  run          generate text from, benchmark, or inspect a GGUF\n"
        "  chat         interactive chat REPL on a GGUF (multi-turn, KV-cached)\n"
        "  talk         voice chat with a served model (wake word, STT, TTS)\n"
        "  serve        run the batched multi-model OpenAI/Anthropic server\n"
        "  init         scaffold a starter server config\n"
        "  sync-models  reconcile a config's models with disk / the hf cache\n"
        "  launch       run a client against a running server, on the Mac or in an\n"
        "               Apple container (also: the `launch menubar` status-bar monitor)\n"
        "  stop         stop a backgrounded server (serve detaches by default)\n"
        "  restart      restart a backgrounded server with its original arguments\n"
        "  status       show whether a backgrounded server is running\n"
        "  logs         print or follow a backgrounded server's log\n"
        "  service      install/uninstall a launchd LaunchAgent (start at login)\n"
        "  validate     check a local or remote GGUF will load (no full download)\n"
        "  pull         validate a remote GGUF, then download it into your model dir\n"
        "  rm           delete a model's GGUF files and its config entry\n"
        "  list (ls)    list the models your server config defines (ids/aliases)\n"
        "  ps           show the models resident in a running server\n"
        "  systemone    answer a structured-decision request, on a running server\n"
        "               or offline\n"
        "  profiles     show the per-family sampling defaults + @intents "
        "(add an id to resolve one model)\n"
        "  doctor       check the runtime, config, models, and services in one pass\n"
        "  train        finetune a LoRA adapter on a GGUF base (writes a GGUF adapter)\n"
        "  rl           RLVR, DPO, and SimPO post-training on a resident GGUF base\n"
        "  capture      record the residual stream after each block over prompt files\n"
        "  cvec         build, merge, inspect, and run preset control-vector GGUFs\n"
        "  tokenize     tokenize or decode text offline and preview bias rules\n"
        "  distill      offline distillation: cache a teacher, align, train, eval\n"
        "  kld          KL divergence over a text from a reference GGUF to a model\n"
        "  image        generate images from GGUF diffusion models\n"
        "  video        generate clips with sound from GGUF diffusion models\n"
        "  comfyui      put the gmlx node pack into ComfyUI (install, uninstall, status)\n"
        "  cluster      pair Macs on a Thunderbolt cable to split a model across them\n"
        "  completion   print a shell completion script (zsh, bash, fish)\n\n"
        f"first run:  {prog} init   (scaffold a config) ->  {prog} pull   "
        f"(download a model)\n"
        f"        ->  {prog} serve   (start the server) ->  {prog} launch <client>\n"
        f"or one-shot:  {prog} run <model.gguf | id> --prompt \"...\"\n\n"
        f"run `{prog} <command> --help` for a command's options; "
        f"`{prog} --version` prints the installed version.\n"
        f"documentation: {DOCS_URL}"
    )


def umbrella_main(argv: list[str] | None = None) -> int:
    """Dispatch ``gmlx <verb> ...`` to the matching entry point."""
    return _exit_code(_umbrella_impl, argv)


def _exit_code(fn, *args) -> int:
    """Run an entry point and return its process exit code. A SystemExit
    gives its code (a message is printed and gives 1), Ctrl-C gives 130,
    None gives 0, and a bool or any other value that is not an int gives 1."""
    try:
        rc = fn(*args)
    except SystemExit as e:
        rc = e.code
        if rc is not None and not isinstance(rc, int):
            print(rc, file=sys.stderr)
            rc = 1
    except KeyboardInterrupt:
        rc = 130
    if isinstance(rc, bool) or not isinstance(rc, int):
        return 0 if rc is None else 1
    return rc


def _umbrella_impl(argv: list[str] | None = None) -> int:
    import warnings

    # Validation warnings (unrecognized config keys, ...) are user-facing on
    # the CLI: print the message, not the library source path and line.
    warnings.formatwarning = \
        lambda msg, cat, fn, ln, line=None: f"warning: {msg}\n"
    # transformers advises that PyTorch is missing on import - it is missing by
    # design here (all numerics run on MLX), so the advisory is pure noise.
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    # Where torch is installed, transformers imports torch.distributed, which
    # logs a note about stream redirects on every macOS import.
    import logging

    logging.getLogger(
        "torch.distributed.elastic.multiprocessing.redirects").setLevel(
            logging.ERROR)
    # Set when this process was exec'd through the renamed stub (procname.py);
    # getpath already consumed it, and it must not leak into children that run
    # their own Python (MCP tool servers via uvx/npx, ...).
    os.environ.pop("PYTHONEXECUTABLE", None)
    # A deleted cwd makes every relative-path abspath() die with a bare
    # "[Errno 2] No such file or directory" (no filename) deep in a verb.
    # Fail up front with an actionable message instead.
    try:
        os.getcwd()
    except OSError:
        print("error: current working directory no longer exists - "
              "cd to an existing directory and retry", file=sys.stderr)
        return 1
    argv = list(sys.argv[1:] if argv is None else argv)
    _lift_stream_cb_caps(argv)
    prog = _prog()
    if argv and argv[0] == "__complete":
        # Hidden: the per-TAB callback the emitted shell-completion script forwards to.
        from .completion import cmd_complete

        return cmd_complete(argv[1:])
    if not argv or argv[0] in ("-h", "--help", "help"):
        if argv and argv[0] == "help" and len(argv) > 1:
            sub = _VERB_ALIASES.get(argv[1], argv[1])
            if sub in _VERBS:              # `help serve` == `serve --help`
                return umbrella_main([sub, "--help"])
        _print_umbrella_help(prog)
        return 0
    if argv[0] in ("-V", "--version", "version"):
        import gmlx

        print(f"{prog} {gmlx.__version__}")
        return 0
    verb, rest = argv[0], argv[1:]
    verb = _VERB_ALIASES.get(verb, verb)
    if verb not in _VERBS:
        if verb.endswith(".gguf") or os.path.exists(verb):
            print(f"error: unknown command {verb!r}.\n\n"
                  f"did you mean: {prog} run {verb} ...?\n", file=sys.stderr)
            _print_umbrella_help(prog)
            return 2
        import difflib

        close = difflib.get_close_matches(
            verb, [*_VERBS, *_VERB_ALIASES], n=1, cutoff=0.6)
        if close:
            # With a likely typo in hand, two lines beat burying the
            # suggestion under the full command table.
            print(f"error: unknown command {verb!r}. did you mean "
                  f"{close[0]!r}?", file=sys.stderr)
            return 2
        print(f"error: unknown command {verb!r}.\n", file=sys.stderr)
        _print_umbrella_help(prog)
        return 2
    # Help always wins: argparse lets a value-taking flag swallow a following
    # help token (`chat --thinking --help` dies with "expected one argument"
    # instead of printing help), so hoist a bare help flag to the front. Safe:
    # argparse rejects flag-like option values anyway, so a bare help token
    # can never be a legitimate value. --help-all only where a verb defines it.
    for tok in rest:
        if tok == "--":
            break
        if tok in ("-h", "--help") or (
                tok == "--help-all" and verb in ("run", "chat")):
            # distill's, image's and video's actions own their parsers: `distill cache
            # --help` keeps the action so the action's help prints, not the
            # umbrella's. `launch pi --help` keeps the client, which the help
            # describes.
            keep = ([rest[0]] if verb in ("distill", "cvec", "image", "video", "launch", "comfyui",
                                          "cluster") and rest
                    and not rest[0].startswith("-") else [])
            rest = [*keep, tok]
            break
    # doctor must run on a broken env to diagnose it, and comfyui uninstall
    # must run there too; neither imports mlx.
    if verb not in ("doctor", "comfyui"):
        from gmlx.upstream.versions import check_mlx_version
        try:
            check_mlx_version()
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    try:
        if verb == "run":
            return main(rest, prog=f"{prog} run")
        if verb == "chat":
            from gmlx.tui.chat import cmd_chat

            return cmd_chat(rest, prog=f"{prog} chat")
        if verb == "talk":
            from gmlx.talk.main import cmd_talk

            return cmd_talk(rest, prog=f"{prog} talk")
        if verb in ("serve", "init", "sync-models", "launch", "stop", "restart",
                    "status", "logs", "service"):
            from gmlx.serve.server import main as server_main

            return server_main(
                rest if verb == "serve" else [verb, *rest], prog=f"{prog} {verb}"
            )
        if verb in ("train", "rl", "distill", "kld"):
            # MLX multiplies float32 matrices at TF32 precision on M5-class
            # GPUs by default; the chunked gated delta training scan needs
            # exact float32 (gmlx.tune.gdn.f32_gemm_exact), LoRA's float32
            # rank matmuls are small, and kld's head is float32 to keep the
            # logits exact. setdefault keeps an explicit override in charge.
            os.environ.setdefault("MLX_ENABLE_TF32", "0")
        if verb == "train":
            from .train import cmd_train

            return cmd_train(rest, prog=f"{prog} train")
        if verb == "rl":
            from .rl import cmd_rl

            return cmd_rl(rest, prog=f"{prog} rl")
        if verb == "capture":
            from .capture import cmd_capture

            return cmd_capture(rest, prog=f"{prog} capture")
        if verb == "cvec":
            from .cvec import main as cmd_cvec

            return cmd_cvec(rest, prog=f"{prog} cvec")
        if verb == "tokenize":
            from .tokenize import cmd_tokenize

            return cmd_tokenize(rest, prog=f"{prog} tokenize")
        if verb == "distill":
            from .distill import cmd_distill

            return cmd_distill(rest, prog=f"{prog} distill")
        if verb == "kld":
            from .kld import cmd_kld

            return cmd_kld(rest, prog=f"{prog} kld")
        if verb == "image":
            from .image import cmd_image

            return cmd_image(rest, prog=f"{prog} image")
        if verb == "video":
            from .video import cmd_video

            return cmd_video(rest, prog=f"{prog} video")
        if verb == "comfyui":
            from .comfyui import cmd_comfyui

            return cmd_comfyui(rest, prog=f"{prog} comfyui")
        if verb == "cluster":
            from gmlx.cluster.cli import cmd_cluster

            return cmd_cluster(rest, prog=f"{prog} cluster")
        if verb == "completion":
            from .completion import cmd_completion

            return cmd_completion(rest, prog=f"{prog} completion")
        if verb == "doctor":
            from .doctor import cmd_doctor

            return cmd_doctor(rest, prog=f"{prog} doctor")
        if verb == "systemone":
            from .systemone import cmd_systemone

            return cmd_systemone(rest, prog=f"{prog} systemone")
        from . import manage

        if verb == "validate":
            return manage.cmd_validate(rest, prog=f"{prog} validate")
        if verb == "rm":
            return manage.cmd_rm(rest, prog=f"{prog} rm")
        if verb == "list":
            return manage.cmd_list(rest, prog=f"{prog} list")
        if verb == "ps":
            return manage.cmd_ps(rest, prog=f"{prog} ps")
        if verb == "profiles":
            return manage.cmd_profiles(rest, prog=f"{prog} profiles")
        return manage.cmd_pull(rest, prog=f"{prog} pull")
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (ImportError, ValueError, OSError, RuntimeError) as e:
        return _report_error(e)          # skips loadlog's merged line
    except Exception as e:
        # The loaders raise their own refusal types (UnsupportedArchError,
        # UnsupportedCodecError, UnsupportedVLMError, ...) - `run` formats
        # them itself, but verbs like `chat` rely on this backstop. Their
        # messages are written to stand alone; a traceback adds nothing.
        from gmlx.load.arch_table import UnsupportedArchError
        from gmlx.load.preflight import UnsupportedCodecError

        if isinstance(e, (UnsupportedArchError, UnsupportedCodecError)):
            return _report_error(e)
        vlm_mod = sys.modules.get("gmlx.load.vlm")
        if vlm_mod is not None and isinstance(e, vlm_mod.UnsupportedVLMError):
            return _report_error(e)
        # Truly unexpected: a raw traceback helps a bug report but buries the
        # user. One line + next steps; --verbose / GMLX_DEBUG re-raises.
        if os.environ.get("GMLX_DEBUG") or "-v" in argv or "--verbose" in argv:
            raise
        print(f"error: unexpected failure: {type(e).__name__}: {e}",
              file=sys.stderr)
        print("run `gmlx doctor` to check your setup; set GMLX_DEBUG=1 "
              "for the full traceback", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(_exit_code(main))
