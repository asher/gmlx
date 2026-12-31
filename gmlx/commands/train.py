"""LoRA finetuning on a K-quant GGUF base, the creation half of GGUF LoRA.

The vendored mlx-lm tuner trains the adapter. It wraps each frozen K-quant
leaf through gmlx.tune.kquant_lora, and the gradient flows through the
quantized matmul by the extension's ``vjp``, so only the adapter trains and
the base carries no float copy and no optimizer state. The trained adapter
is written as a llama.cpp GGUF (:func:`adapter.save_lora_adapter`), so it
loads straight back into the inference and serving path: GGUF in, GGUF
out, with no safetensors and no merge.

Mirrors the ``mlx-kquant lora`` walkthrough, but the base is a GGUF (loaded
in-memory by :func:`loader.load_model`, which avoids mlx-lm's HF-dir
tokenizer and config assumptions) and the output is a GGUF adapter. LoRA
only: the tuner's DoRA path has no K-quant builder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Iterable
from types import SimpleNamespace

from gmlx.tune.lora import (  # noqa: F401  (re-exported for callers and tests)
    adapter_refusals,
    is_all_keys,
    lora_modules_to_gguf,
    prepare_lora_student,
    probe_writable,
    resolve_dense_keys,
    resolve_model_arg,
    save_trained_adapter,
)
from gmlx.tune.sft import (
    CHECKPOINT_DROPOUT,  # noqa: F401  (re-exported for callers and tests)
    SFTConfigError,
    build_sft_optimizer,
    check_local_sft_dataset_compat,
    locate_local_jsonl_error,
    sft_loss,
    validate_and_cache_sft_dataset,
    validate_sft_config,
    validate_sft_template_controls,
    wrap_sft_dataset,
)


class TrainRefused(SFTConfigError):
    """A setting train_lora cannot train with, or one the loaded model
    cannot take."""


def train_lora(gguf_path: str | os.PathLike[str], data: str | os.PathLike[str],
               out_path: str | os.PathLike[str], *, iters: int = 150,
               batch_size: int = 4, num_layers: int = 8, rank: int = 8,
               scale: float = 20.0, dropout: float = 0.0,
               learning_rate: float = 1e-4, max_seq_length: int = 2048,
               val_batches: int = 25, steps_per_report: int = 10,
               steps_per_eval: int = 200, seed: int = 0,
               hf_source: str | None = None,
               config: str | os.PathLike[str] | None = None,
               grad_checkpoint: bool = False,
               keys: Iterable[str] | None = None,
               mask_prompt: bool = False,
               thinking: str | None = None,
               reasoning_effort: str | None = None,
               lr_schedule: str = "constant",
               warmup_steps: int = 0,
               min_lr_ratio: float | None = None,
               grad_clip: float = 0.0) -> tuple[str, int]:
    """Train a LoRA adapter on a GGUF base and write it as a GGUF.

    Accepts a local path or server-config model id/alias for ``gguf_path``,
    expands ``~`` on paths, validates dataset and output writability before
    loading weights, and frees the model and MLX cache before returning
    ``(out_path, n_modules)``. Raises ``TrainRefused`` on invalid settings.
    """
    raw_model = os.fspath(gguf_path)
    raw_data = os.fspath(data)
    raw_out = os.fspath(out_path)
    cfg_path = os.fspath(config) if config is not None else None
    try:
        norm_keys, resolved_min_lr = validate_sft_config(
            iters=iters,
            batch_size=batch_size,
            max_seq_length=max_seq_length,
            learning_rate=learning_rate,
            dropout=dropout,
            grad_checkpoint=grad_checkpoint,
            keys=keys,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            lr_schedule=lr_schedule,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
            grad_clip=grad_clip,
            rank=rank,
            scale=scale,
            num_layers=num_layers,
            val_batches=val_batches,
            steps_per_report=steps_per_report,
            steps_per_eval=steps_per_eval,
        )
    except SFTConfigError as e:
        raise TrainRefused(str(e)) from None

    raw_model, raw_data, out_path, note = _resolve_and_check_train_paths(
        raw_model, raw_data, raw_out, config=cfg_path
    )
    if note is not None:
        print(f"[config] {note}")
    gguf_path = raw_model
    try:
        check_local_sft_dataset_compat(
            raw_data,
            mask_prompt=mask_prompt,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
        )
    except SFTConfigError as e:
        raise TrainRefused(str(e)) from None
    data = raw_data

    import mlx.core as mx
    from gmlx._vendor.mlx_lm.tuner.datasets import load_dataset
    from gmlx._vendor.mlx_lm.tuner.trainer import TrainingArgs, train

    import gmlx.load.loadlog as loadlog
    from gmlx.load import expert_store
    from gmlx.load.adapter import base_tensor_names, refusal_summary
    from gmlx.load.loader import load_model
    from gmlx.load.preflight import preflight
    from gmlx.tune.attention import install_training_attention
    from gmlx.tune.checkpoint import checkpoint_layers
    from gmlx.tune.gdn import install_training_gdn
    from gmlx.tune.indices import install_index_stop_gradient
    from gmlx.tune.kernels import install_training_switch_gemm

    mx.random.seed(seed)
    pf = preflight(gguf_path, hf_source=hf_source)
    base_arch = pf.arch
    if mask_prompt or thinking is not None or reasoning_effort is not None:
        from gmlx.load.tokenizer import bundled_chat_template_for_arch

        tmpl = bundled_chat_template_for_arch(base_arch)
        scanned_gguf = False
        if not tmpl:
            header_path = pf.shards[0] if getattr(pf, "shards", None) else gguf_path
            if os.path.isfile(header_path):
                from gmlx.load.gguf_meta import read_string
                from gmlx.load.headerscan import scan_gguf

                kv = scan_gguf(header_path, include_tensors=False).kv
                tmpl = read_string(kv, "tokenizer.chat_template")
                scanned_gguf = True
        if thinking is not None or reasoning_effort is not None:
            if tmpl or (scanned_gguf and hf_source is None):
                try:
                    validate_sft_template_controls(
                        tmpl,
                        thinking=thinking,
                        reasoning_effort=reasoning_effort,
                        mask_prompt=mask_prompt,
                    )
                except SFTConfigError as e:
                    raise TrainRefused(str(e)) from None
        elif mask_prompt and scanned_gguf and hf_source is None and not (tmpl and tmpl.strip()):
            raise TrainRefused(
                "cannot apply --mask-prompt: this model has no chat template"
            )

    base_names = base_tensor_names(gguf_path)
    # Training runs the experts' own forwards, on the mapped stacks.
    with loadlog.load_ui(False, gguf_path), expert_store.off("training"):
        model, config, tokenizer = load_model(gguf_path, hf_source=hf_source)

    try:
        return _train_loaded_lora(
            model,
            config,
            tokenizer,
            data=data,
            out_path=out_path,
            base_arch=base_arch,
            base_names=base_names,
            norm_keys=norm_keys,
            resolved_min_lr=resolved_min_lr,
            iters=iters,
            batch_size=batch_size,
            num_layers=num_layers,
            rank=rank,
            scale=scale,
            dropout=dropout,
            learning_rate=learning_rate,
            max_seq_length=max_seq_length,
            val_batches=val_batches,
            steps_per_report=steps_per_report,
            steps_per_eval=steps_per_eval,
            grad_checkpoint=grad_checkpoint,
            mask_prompt=mask_prompt,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            lr_schedule=lr_schedule,
            warmup_steps=warmup_steps,
            grad_clip=grad_clip,
            load_dataset=load_dataset,
            TrainingArgs=TrainingArgs,
            train=train,
            install_training_attention=install_training_attention,
            install_training_gdn=install_training_gdn,
            checkpoint_layers=checkpoint_layers,
            install_index_stop_gradient=install_index_stop_gradient,
            install_training_switch_gemm=install_training_switch_gemm,
            refusal_summary=refusal_summary,
        )
    finally:
        import gc

        del model, config, tokenizer
        gc.collect()
        mx.clear_cache()


def _train_loaded_lora(
    model,
    config,
    tokenizer,
    *,
    data: str,
    out_path: str,
    base_arch: str,
    base_names,
    norm_keys,
    resolved_min_lr: float,
    iters: int,
    batch_size: int,
    num_layers: int,
    rank: int,
    scale: float,
    dropout: float,
    learning_rate: float,
    max_seq_length: int,
    val_batches: int,
    steps_per_report: int,
    steps_per_eval: int,
    grad_checkpoint: bool,
    mask_prompt: bool,
    thinking: str | None,
    reasoning_effort: str | None,
    lr_schedule: str,
    warmup_steps: int,
    grad_clip: float,
    load_dataset,
    TrainingArgs,
    train,
    install_training_attention,
    install_training_gdn,
    checkpoint_layers,
    install_index_stop_gradient,
    install_training_switch_gemm,
    refusal_summary,
) -> tuple[str, int]:
    template_kwargs: dict = {}
    if thinking is not None or reasoning_effort is not None:
        tok_tmpl = getattr(tokenizer, "chat_template", None) or ""
        try:
            template_kwargs = validate_sft_template_controls(
                tok_tmpl,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                mask_prompt=mask_prompt,
                bos_token=getattr(tokenizer, "bos_token", None) or "",
                eos_token=getattr(tokenizer, "eos_token", None) or "",
            )
        except SFTConfigError as e:
            raise TrainRefused(str(e)) from None

    resolved_keys = norm_keys
    if is_all_keys(norm_keys):
        try:
            resolved_keys = resolve_dense_keys(
                model,
                norm_keys,
                num_layers=num_layers,
                base_arch=base_arch,
                base_names=base_names,
            )
        except ValueError as e:
            raise TrainRefused(str(e)) from None
        assert resolved_keys is not None
        print(
            f"[train] --keys all resolved to {len(resolved_keys)} keys: "
            f"{', '.join(resolved_keys)}"
        )

    try:
        n_adapted = prepare_lora_student(
            model, rank=rank, scale=scale, dropout=dropout,
            num_layers=num_layers, keys=resolved_keys)
    except ValueError as e:
        raise TrainRefused(str(e)) from None
    if n_adapted == 0:
        if resolved_keys is not None:
            raise TrainRefused(
                f"--keys {list(resolved_keys)} matched no adaptable dense modules in the "
                f"top {num_layers} layers"
            )
        raise TrainRefused("no adaptable modules found in the target layers")
    if resolved_keys is not None and n_adapted is not None:
        from gmlx._vendor.mlx_lm.tuner.lora import LoRALinear
        from gmlx.tune.checkpoint import layer_list
        from gmlx.tune.kquant_lora import KQuantLoRASwitchLinear

        adapted_types = (LoRALinear, KQuantLoRASwitchLinear)
        target_layers = layer_list(model)[-max(int(num_layers), 0) :]
        adapted_keys = {
            k
            for layer in target_layers
            for k, mod in layer.named_modules()
            if isinstance(mod, adapted_types)
        }
        adapted_keys.update(
            p for p, mod in model.named_modules() if isinstance(mod, adapted_types)
        )
        unmatched = [k for k in resolved_keys if k not in adapted_keys]
        if unmatched:
            raise TrainRefused(
                f"--keys {unmatched} matched no adaptable dense modules in the "
                f"top {num_layers} layers"
            )
    refused = adapter_refusals(model, base_arch=base_arch, base_names=base_names)
    if refused:
        raise TrainRefused(f"a GGUF adapter cannot hold {len(refused)} of the adapted modules, "
                           f"nothing was trained: {refusal_summary(refused)}")

    # Expand ~ on local dataset paths so vendored load_dataset sees the directory
    # instead of falling through to load_hf_dataset.
    expanded_data = os.path.expanduser(data)
    resolved_data = (
        expanded_data
        if data.startswith((".", "/", "~")) or os.path.exists(expanded_data)
        else data
    )
    # Feature keys carry mlx-lm's own string defaults (not None): create_dataset
    # reads them via getattr(config, key, default), so a None here would shadow the
    # default and break format auto-detection (chat / prompt+completion / text).
    ds_args = SimpleNamespace(
        data=resolved_data, train=True, test=False, hf_dataset=None,
        chat_feature="messages", prompt_feature="prompt",
        completion_feature="completion", text_feature="text",
        mask_prompt=mask_prompt)
    try:
        # mlx-lm types the tokenizer as PreTrainedTokenizer; its wrapper is what
        # load_dataset reads at runtime
        train_set, val_set, _ = load_dataset(ds_args, tokenizer)  # pyright: ignore[reportArgumentType]
        train_set = wrap_sft_dataset(
            train_set,
            tokenizer,
            mask_prompt=mask_prompt,
            template_kwargs=template_kwargs,
            max_seq_length=max_seq_length,
        )
        val_set = (
            []
            if val_batches == 0
            else wrap_sft_dataset(
                val_set,
                tokenizer,
                mask_prompt=mask_prompt,
                template_kwargs=template_kwargs,
                max_seq_length=max_seq_length,
            )
        )
        if 0 < len(train_set) < batch_size:
            raise SFTConfigError(
                f"training dataset has {len(train_set)} examples, fewer than "
                f"--batch-size {batch_size}"
            )
        if 0 < len(val_set) < batch_size:
            raise SFTConfigError(
                f"validation dataset has {len(val_set)} examples, fewer than "
                f"--batch-size {batch_size}"
            )
        cached_train = validate_and_cache_sft_dataset(train_set, split_name="train")
        cached_val = validate_and_cache_sft_dataset(val_set, split_name="valid")
    except json.JSONDecodeError as e:
        raise TrainRefused(locate_local_jsonl_error(resolved_data, e)) from None
    except ValueError as e:
        raise TrainRefused(str(e)) from None

    model.train()
    opt = build_sft_optimizer(
        learning_rate=learning_rate,
        iters=iters,
        lr_schedule=lr_schedule,
        warmup_steps=warmup_steps,
        min_lr_ratio=resolved_min_lr,
        grad_clip=grad_clip,
    )
    # mlx-lm's trainer unconditionally writes a final safetensors to adapter_file
    # (steps_per_save only governs the *periodic* ones) - point it at a scratch dir
    # so the only artifact left on disk is our GGUF, written below.
    restore_attention = install_training_attention(model)
    install_training_gdn(model)   # mlx-lm gated delta layers: the checkpointed scan under training
    if grad_checkpoint:
        # every decoder-layer class, under language_model too; mlx-lm's own
        # grad_checkpoint wraps the class of model.layers[0] alone
        try:
            n_ck = checkpoint_layers(model)
        except ValueError as e:
            restore_attention()
            raise TrainRefused(f"--grad-checkpoint: {e}") from None
        print(f"[train] per-layer checkpointing on {n_ck} layer classes")
    # a router gathers its weights at ids it picked from trained scores,
    # and MLX has no backward for a gather at ids that carry a gradient
    restore_ids = install_index_stop_gradient()
    restore_gemm = install_training_switch_gemm()
    try:
        with tempfile.TemporaryDirectory() as scratch:
            args = TrainingArgs(
                batch_size=batch_size, iters=iters, val_batches=val_batches,
                steps_per_report=steps_per_report, steps_per_eval=steps_per_eval,
                steps_per_save=iters + 1,  # suppress the periodic safetensors snapshots
                max_seq_length=max_seq_length, grad_checkpoint=False,
                adapter_file=os.path.join(scratch, "mlx_lm_final.safetensors"))
            train(
                model,
                opt,
                cached_train,
                cached_val,
                args=args,
                loss=sft_loss,
            )
    except SFTConfigError as e:
        raise TrainRefused(str(e)) from None
    finally:
        restore_gemm()
        restore_ids()
        restore_attention()

    n = save_trained_adapter(model, config, base_arch=base_arch,
                             out_path=out_path, rank=rank, scale=scale,
                             base_names=base_names)
    return out_path, n


def _rank(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"an integer is required, got {text!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"a rank of at least 1 is required, got {n}")
    return n


def _dropout(text: str) -> float:
    try:
        x = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a number is required, got {text!r}") from None
    if not 0.0 <= x < 1.0:
        raise argparse.ArgumentTypeError(f"a dropout of at least 0 and below 1 is required, got {text}")
    return x


def _parse_keys(text: str) -> tuple[str, ...]:
    parts = tuple(p.strip() for p in text.split(",") if p.strip())
    if not parts:
        raise argparse.ArgumentTypeError("keys list must not be empty")
    return parts


def _resolve_and_check_train_paths(
    raw_model: str,
    raw_data: str,
    raw_out: str,
    *,
    config: str | None = None,
) -> tuple[str, str, str, str | None]:
    """Resolve model id/alias, expand paths, and validate dataset and output."""
    base, note, err = resolve_model_arg(raw_model, config)
    if err is not None:
        raise TrainRefused(err)
    gguf_path = os.path.abspath(os.path.expanduser(base))

    # Fail on a bad local dataset dir before the (long) model load.
    data_dir = os.path.expanduser(raw_data)
    if raw_data.startswith((".", "/", "~")) or os.path.exists(data_dir):
        if not os.path.isdir(data_dir):
            raise TrainRefused(
                f"--data {raw_data}: no such directory (need "
                f"train.jsonl/valid.jsonl inside, or pass an HF dataset id)"
            )
        if not os.path.exists(os.path.join(data_dir, "train.jsonl")):
            raise TrainRefused(f"--data {raw_data}: no train.jsonl inside")

    out_path = os.path.abspath(os.path.expanduser(raw_out))
    if raw_out.endswith(os.sep):
        out_path += os.sep
    werr = probe_writable(out_path)
    if werr is not None:
        raise TrainRefused(f"--adapter-out is not writable: {werr}")
    return gguf_path, raw_data, out_path, note


def cmd_train(argv: list[str], prog: str = "gmlx train") -> int:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Train a LoRA adapter on a quantized or float GGUF base and "
        "write it as a GGUF adapter for gmlx serve --adapter. LoRA only.")
    p.add_argument("model", help="Path to the base GGUF (sharded ok), or a "
                   "server-config model id/alias when --config is set or a "
                   "default config exists.")
    p.add_argument("--config", default=None, metavar="FILE",
                   help="Server config to resolve the base model name against when "
                        "it is not a file on disk (default: first existing default "
                        "config).")
    p.add_argument("--data", required=True, metavar="DIR|ID",
                   help="Dataset directory (train.jsonl and optional valid.jsonl, "
                        "required) or a Hugging Face dataset id (needs pip install "
                        "datasets).")
    p.add_argument("--adapter-out", required=True, metavar="PATH",
                   help="Output path for the trained .gguf adapter (required).")
    p.add_argument("--iters", type=int, default=150,
                   help="Training iterations (default: 150).")
    p.add_argument("--batch-size", type=int, default=4,
                   help="Examples per training step (default: 4).")
    p.add_argument("--num-layers", type=int, default=8, metavar="N",
                   help="Number of top transformer layers to adapt (default: 8).")
    p.add_argument("--keys", type=_parse_keys, default=None, metavar="LIST",
                   help="Comma-separated layer-relative module paths to adapt "
                        "(such as self_attn.q_proj,mlp.down_proj), or 'all' to "
                        "auto-discover every adaptable dense linear projection "
                        "in the target layers. Output head, embedding, mixed "
                        "'all', and unmatched keys are refused (default: all "
                        "dense projections in the target layers).")
    p.add_argument("--rank", type=_rank, default=8,
                   help="LoRA rank (default: 8).")
    p.add_argument("--scale", type=float, default=20.0,
                   help="LoRA scale, alpha = scale x rank, recovered on load "
                        "(default: 20.0).")
    p.add_argument("--dropout", type=_dropout, default=0.0,
                   help="LoRA dropout in [0, 1) (default: 0.0).")
    p.add_argument("--learning-rate", type=float, default=1e-4,
                   help="Adam learning rate (default: 1e-4).")
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant",
                   help="Learning-rate schedule over --iters: constant or cosine "
                        "(default: constant).")
    p.add_argument("--warmup-steps", type=int, default=0, metavar="N",
                   help="Non-negative linear warmup steps before the main schedule, "
                        "must be below --iters (default: 0).")
    p.add_argument("--min-lr-ratio", type=float, default=None, metavar="F",
                   help="Final learning-rate floor as a fraction of --learning-rate "
                        "in [0, 1] for --lr-schedule cosine, refused with constant "
                        "(default: 0.1 with cosine).")
    p.add_argument("--grad-clip", type=float, default=0.0, metavar="F",
                   help="Global L2 gradient-norm clip threshold >= 0, 0 disables "
                        "clipping (default: 0.0).")
    p.add_argument("--max-seq-length", type=int, default=2048,
                   help="Max training sequence length in tokens (default: 2048).")
    p.add_argument("--mask-prompt", action="store_true",
                   help="Compute loss only on the completion or final assistant "
                        "turn, masking prompt and prior turns. Refused on plain "
                        "'text' datasets (default: off).")
    p.add_argument("--thinking", choices=("on", "off", "adaptive"), default=None,
                   help="Thinking template control for chat and prompt/completion "
                        "datasets: on, off, or adaptive. Refused on plain 'text', "
                        "unsupported templates, or no-ops such as without "
                        "--mask-prompt on Qwen3 (default: model template default).")
    p.add_argument("--reasoning-effort", default=None, metavar="LEVEL",
                   help="Reasoning effort level for chat and prompt/completion "
                        "datasets on models that grade thinking depth. Refused on "
                        "plain 'text', unsupported templates, or no-ops (default: "
                        "model template default).")
    p.add_argument("--val-batches", type=int, default=25,
                   help="Validation batches per eval, -1 = full set, 0 = skip "
                        "(default: 25).")
    p.add_argument("--steps-per-report", type=int, default=10,
                   help="Train-loss report interval in steps (default: 10).")
    p.add_argument("--steps-per-eval", type=int, default=200,
                   help="Validation-loss interval in steps (default: 200).")
    p.add_argument("--seed", type=int, default=0,
                   help="PRNG seed (default: 0).")
    p.add_argument("--hf-source", default=None, metavar="ID|DIR",
                   help="HF repo id for tokenizer/config fallback, rarely needed "
                        "(default: none).")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="Recompute each layer's activations in the backward "
                        "pass instead of keeping them, trading time for memory. "
                        "Requires --dropout 0. Refused on Kimi K3, DeepSeek-V4.1, "
                        "Inkling 2, Hy4, Hy4-flash, and NemoChonk (default: off).")
    a = p.parse_args(argv)

    try:
        validate_sft_config(
            iters=a.iters,
            batch_size=a.batch_size,
            max_seq_length=a.max_seq_length,
            learning_rate=a.learning_rate,
            dropout=a.dropout,
            grad_checkpoint=a.grad_checkpoint,
            keys=a.keys,
            thinking=a.thinking,
            reasoning_effort=a.reasoning_effort,
            lr_schedule=a.lr_schedule,
            warmup_steps=a.warmup_steps,
            min_lr_ratio=a.min_lr_ratio,
            grad_clip=a.grad_clip,
            rank=a.rank,
            scale=a.scale,
            num_layers=a.num_layers,
            val_batches=a.val_batches,
            steps_per_report=a.steps_per_report,
            steps_per_eval=a.steps_per_eval,
        )
        gguf_path, data_arg, adapter_out, note = _resolve_and_check_train_paths(
            a.model, a.data, a.adapter_out, config=a.config
        )
        check_local_sft_dataset_compat(
            data_arg,
            mask_prompt=a.mask_prompt,
            thinking=a.thinking,
            reasoning_effort=a.reasoning_effort,
        )
    except (SFTConfigError, TrainRefused) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if note is not None:
        print(f"[config] {note}")

    try:
        out, n = train_lora(
            gguf_path, data_arg, adapter_out,
            iters=a.iters, batch_size=a.batch_size, num_layers=a.num_layers,
            rank=a.rank, scale=a.scale, dropout=a.dropout,
            learning_rate=a.learning_rate, max_seq_length=a.max_seq_length,
            val_batches=a.val_batches, steps_per_report=a.steps_per_report,
            steps_per_eval=a.steps_per_eval, seed=a.seed, hf_source=a.hf_source,
            config=a.config, grad_checkpoint=a.grad_checkpoint, keys=a.keys,
            mask_prompt=a.mask_prompt, thinking=a.thinking,
            reasoning_effort=a.reasoning_effort, lr_schedule=a.lr_schedule,
            warmup_steps=a.warmup_steps, min_lr_ratio=a.min_lr_ratio,
            grad_clip=a.grad_clip)
    except TrainRefused as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"[gmlx] wrote {n}-module LoRA adapter -> {out}")
    return 0
