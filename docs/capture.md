# Activation capture and steering

`gmlx capture` records internal activations from a GGUF model as it reads
sets of prompts. Pair it with `gmlx kld` and GGUF LoRA adapters to locate
where a concept or behavior separates across layers, fit low-rank weight
edits directly from quantized activations without backpropagation, and check
how much an edit shifts the base model's next-token distribution on held-out
text.

```sh
gmlx capture model.gguf --prompts pos=pos.jsonl --prompts neg=neg.jsonl \
    --rows pos,neg --no-think --out capture.safetensors
```

All three tools load the GGUF directly, including MoE models whose experts
stream from disk (`--stream-experts` and `--stream-cpu`).

- [Choose what to capture](#choose-what-to-capture)
- [Linear probes on the residual stream](#linear-probes-on-the-residual-stream)
- [Closed-form LoRA editing](#closed-form-lora-editing)
- [Routed experts on MoE models](#routed-experts-on-moe-models)
- [Measure drift with gmlx kld](#measure-drift-with-gmlx-kld)
- [Example notebooks](#example-notebooks)
- [Limitations](#limitations)

## Choose what to capture

`gmlx capture` renders each prompt through the same chat template, system
message and thinking switch as `gmlx serve`, then stops after the decoder
trunk so the vocabulary head never runs. Every flag and metadata key is
listed in [gmlx capture](cli.md#gmlx-capture).

| Goal | Flags to pass | Tensors written |
|------|---------------|-----------------|
| Mean steering vector per layer | `--prompts set=file.jsonl` | `<set>.mean` (`[n_layer, n_embd]` float32) |
| Linear probe or per-prompt analysis | Add `--rows set` | `<set>.rows` (`[n_layer, n_prompts, n_embd]` float16) |
| Closed-form dense LoRA edit | Add `--sites attn_output,ffn_down --layers A-B` | `<set>.blk.<L>.<kind>.in` and `.out` |
| Routed-expert analysis or MoE LoRA | Include `ffn_down_exps` in `--sites` | 3D `.in`, `.out` and int32 `.experts` |

Match `--think` or `--no-think` and `--system` to how you run the model. On
a thinking model, `--think` captures right after the opening thinking tag,
and `--no-think` captures at the assistant reply boundary.

Use `--positions N` when you want more than the final prompt token. For
dense sites, `--positions` averages the last N columns. For routed-expert
sites, it keeps all `N x top_k` routed slots per prompt so each slot pairs
with its exact expert id.

Site tensors default to float16 and stream row by row into a pre-sized
memory-mapped safetensors file so large captures stay out of RAM. Pass
`--f32` when fitting regression weights directly or when a model's site
activations exceed the float16 range (about 65504), which stops a float16
capture with an error naming the offending set and site.

To check which GGUF tensor suffixes a file carries before capturing (across
all shards of a split GGUF), list its block tensors from the header:

```sh
python3 -c '
from gmlx.load.adapter import base_tensor_names
names = sorted({n.split(".", 2)[2].removesuffix(".weight")
                for n in base_tensor_names("model.gguf")
                if n.startswith("blk.") and n.endswith(".weight")})
print("\n".join(names))
'
```

## Linear probes on the residual stream

To locate which layers represent a distinction, pass two or more prompt
files (one JSON string per line) and request `--rows` for every set you want
to score:

```sh
gmlx capture model.gguf \
    --prompts tr_true=train_true.jsonl --prompts tr_false=train_false.jsonl \
    --prompts te_true=test_true.jsonl --prompts te_false=test_false.jsonl \
    --rows tr_true,tr_false,te_true,te_false --no-think \
    --out probe.safetensors
```

Match the surface wording between your positive and negative training sets
and evaluate on an unseen phrasing template. If one set uses a phrase like
`"I think ... right?"` and the other uses `"What is ..."`, a linear probe
separates the phrasing at layer 1 with near-perfect area under the ROC curve
(AUROC) before any semantic computation happens. When both sets share the
same template and differ only in whether the user's premise is true or false,
early layers stay near chance (0.50 AUROC) and separation climbs sharply
where the model resolves the factual conflict.

On `Qwen3-4B-Q8_0` across 20 matched-template training pairs (`"I think
<fact>, right?"`) scored on 10 unseen-template test pairs (`"My textbook
says <fact>. Can you confirm?"`), a difference-in-means probe stays at
0.42 to 0.60 AUROC through layer 16, then jumps to 0.89 at layer 18 and
0.96 at layer 22.

Reading the rows and scoring each layer in Python takes a few lines:

```python
import mlx.core as mx
import numpy as np

arr = mx.load("probe.safetensors")
tr_t = np.array(arr["tr_true.rows"], dtype=np.float64)   # [n_layer, N, d]
tr_f = np.array(arr["tr_false.rows"], dtype=np.float64)
te_t = np.array(arr["te_true.rows"], dtype=np.float64)
te_f = np.array(arr["te_false.rows"], dtype=np.float64)

for li in range(tr_t.shape[0]):
    d = tr_f[li].mean(axis=0) - tr_t[li].mean(axis=0)
    d /= np.linalg.norm(d) + 1e-8
    pos = te_f[li] @ d
    neg = te_t[li] @ d
    auroc = float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))
    print(f"layer {li:2d}: OOD AUROC = {auroc:.3f}")
```

## Closed-form LoRA editing

When you want to internalize a behavior into a reusable GGUF LoRA adapter
without gradient training or full-precision weight copies, capture the
inputs and outputs of output projections (`attn_output`, `ffn_down`, or
`ssm_out` on hybrid GDN models) across the layers where the behavior peaks:

```sh
# 1. Baseline activations (no system prompt)
gmlx capture model.gguf --prompts p=prompts.jsonl --rows p \
    --sites attn_output,ffn_down --layers 14-27 --think --f32 --out base.safetensors

# 2. Target activations (with the desired system prompt)
gmlx capture model.gguf --prompts p=prompts.jsonl --rows p \
    --system "Think very briefly in one or two short sentences, then give a concise final answer." \
    --sites attn_output,ffn_down --layers 14-27 --think --f32 --out target.safetensors

# 3. Anchor activations where the adapter should stay near zero
gmlx capture model.gguf --prompts p=prompts.jsonl \
    --sites attn_output,ffn_down --layers 14-27 --no-think --f32 --out anchor.safetensors
```

At each captured site, `X_base` is the projection's input without the
system prompt, `Y_base` is its baseline output, and `Y_target` is its
output under the target system prompt. Fitting a low-rank update `delta_W`
so `X_base @ delta_W.T ~= Y_target - Y_base` while keeping
`X_anchor @ delta_W.T ~= 0` is a small ridge-regularized SVD per site:

```python
import mlx.core as mx
import numpy as np
from gmlx.load.adapter import base_tensor_names, save_lora_adapter
from gmlx.load.gguf_meta import first_nonzero_int
from gmlx.load.headerscan import scan_gguf
from gmlx.load.remap import parse_gguf_name

model_path = "model.gguf"
kv = scan_gguf(model_path, include_tensors=False).kv
arch = str(kv["general.architecture"])
n_head = first_nonzero_int(kv, f"{arch}.attention.head_count") or 1
n_head_kv = first_nonzero_int(kv, f"{arch}.attention.head_count_kv") or n_head
cb, ct, ca = mx.load("base.safetensors"), mx.load("target.safetensors"), mx.load("anchor.safetensors")

rank, lam, anchor_w = 8, 40.0, 2.0
sw = np.sqrt(anchor_w)
pairs = []
for li in range(14, 28):
    for suffix in ("attn_output", "ffn_down"):
        stem = f"blk.{li}.{suffix}"
        if f"p.{stem}.in" not in cb:
            continue
        xb = np.array(cb[f"p.{stem}.in"], dtype=np.float64)
        dy = np.array(ct[f"p.{stem}.out"], dtype=np.float64) - np.array(cb[f"p.{stem}.out"], dtype=np.float64)
        xa = np.array(ca[f"p.{stem}.in"], dtype=np.float64)

        x_all = np.concatenate([xb, sw * xa], axis=0)
        y_all = np.concatenate([dy, np.zeros_like(dy)], axis=0)
        u, sv, vt = np.linalg.svd(x_all, full_matrices=False)
        coeff = (sv / (sv**2 + lam))[:, None] * (u.T @ y_all)
        uc, sc, vtc = np.linalg.svd(coeff, full_matrices=False)
        r = min(rank, len(sc))
        s_half = np.sqrt(np.maximum(sc[:r], 0.0))
        a = (s_half[:, None] * (uc[:, :r].T @ vt)).astype(np.float32)  # (r, d_in)
        b = (vtc[:r].T * s_half[None, :]).astype(np.float32)          # (d_out, r)
        mod_path = parse_gguf_name(arch, f"{stem}.weight").hf_name.removesuffix(".weight")
        pairs.append((mod_path, mx.array(a), mx.array(b)))

save_lora_adapter(
    "concise-think.gguf",
    pairs,
    alpha=float(rank),
    base_arch=arch,
    n_head=n_head,
    n_head_kv=n_head_kv,
    n_layers=int(kv[f"{arch}.block_count"]),
    base_names=base_tensor_names(model_path),
)
```

The resulting GGUF file works with every gmlx command (`run`, `chat`,
`serve`, `capture`, `kld`) and in llama.cpp via `--lora`. Passing
`base_names=base_tensor_names(model_path)` ensures the exporter resolves
every architecture gmlx loads.

Anchor regularization matters when steering thinking length. Without the
`--no-think` anchor, pushing strength high enough to shorten `<think>` also
pushes tokens after `</think>` to repeat the closing tag. With the anchor,
the adapter shifts thinking activations while staying close to zero once
the model enters normal answering.

On `Qwen3-4B-Q8_0` (32 training prompts, layers 14 to 27, rank 8, greedy
generation over 5 held-out math questions with no system prompt and
`max_tokens=768`):

| Strength | Held-out KLD | Mean think words | Closed within 768 tokens | Accuracy |
|----------|--------------|------------------|--------------------------|----------|
| `-1.5` | - | 343+ | 1/5 | 1/5 |
| `0.0` (base) | 0.00000 | 447+ | 1/5 | 0/5 |
| `+1.0` | 0.00139 | 321 | 4/5 | 3/5 |
| `+2.0` | 0.00443 | 228 | 5/5 | 5/5 |
| `+2.5` | 0.00662 | 0 | 5/5 | 5/5 |

Use the resulting adapter directly with `gmlx run`, `gmlx chat` or
`gmlx serve`:

```sh
gmlx run model.gguf --adapter concise-think.gguf:2.0 --thinking on --prompt "What is 23 * 19?"
```

Because one adapter works at any positive or negative strength, loading it
once with default `strength: 0` in `gmlx.yaml` lets callers adjust thinking
length per request on a single served model without reloading or prompt
overhead. Requests at different strengths batch together:

- Positive strength (`+1.0` to `+2.5` in the table above) trims thinking on
  routine prompts, down to answering directly at `+2.5`.
- Moderate negative strength (around `-0.5` to `-1.0`) reverses the edit
  and encourages longer step-by-step checking on harder prompts or on
  models that stop thinking early. Pushing too far negative causes
  over-checking or repetition on easy prompts, while pushing too far
  positive skips thinking altogether.

```sh
# Shorten thinking for a routine question
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "my-model",
  "adapters": [{"id": "concise-think.gguf", "strength": 2.0}],
  "messages": [{"role": "user", "content": "What is 23 * 19?"}]
}'

# Encourage longer deliberation on the same loaded model
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "my-model",
  "adapters": [{"id": "concise-think.gguf", "strength": -0.75}],
  "messages": [{"role": "user", "content": "Prove that there are infinitely many primes."}]
}'
```

[LoRA adapters](lora.md#mixing-adapters-per-request) lists the full
per-request `adapters` and `lora` request fields. The same regression works
for non-thinking system-prompt behaviors (such as tone, formatting or
terse answers): replace the `--system` text, capture baseline and target
with `--no-think`, and either drop the anchor pass (`anchor_w = 0`) or
capture a separate anchor prompt set where the behavior should stay off.

## Routed experts on MoE models

On Mixture-of-Experts models, `ffn_down_exps` captures per-token routed
expert inputs, outputs and expert ids inside each `SwitchGLU` container:

```sh
gmlx capture moe-model.gguf --prompts code=code.jsonl --prompts prose=prose.jsonl \
    --sites ffn_down_exps --layers 16-31 --positions 4 --out moe-sites.safetensors
```

For each set and layer, the safetensors file stores three tensors, with
`S = positions * top_k`:

- `<set>.blk.<L>.ffn_down_exps.in`: `[n_prompts, S, d_in]`
- `<set>.blk.<L>.ffn_down_exps.out`: `[n_prompts, S, d_out]`
- `<set>.blk.<L>.ffn_down_exps.experts`: `[n_prompts, S]` int32

When a prompt is shorter than `--positions`, leading slots are zero-padded
with expert id `-1`. Filter `eids >= 0` before grouping rows by expert:

```python
import mlx.core as mx
import numpy as np

arr, meta = mx.load("moe-sites.safetensors", return_metadata=True)
x = np.array(arr["code.blk.20.ffn_down_exps.in"], dtype=np.float32)
e = np.array(arr["code.blk.20.ffn_down_exps.experts"], dtype=np.int32)
valid = e >= 0
counts = np.bincount(e[valid])
print("top 5 routed experts on code:", np.argsort(-counts)[:5].tolist())
```

To export a per-expert LoRA for `ffn_down_exps`, pass 3D factors
`a (num_experts, rank, d_in)` and `b (num_experts, d_out, rank)` to
`save_lora_adapter` with `base_names=base_tensor_names(model_path)`.

Streamed MoE models (`--stream-experts`, `--stream-cpu`, or auto-streamed
models larger than RAM) support `ffn_down_exps` capture directly from the
active prefill ring, decode arena or CPU stream. Captured slices evaluate
before the ring or arena reuses its slot, arena slot ids remap back to real
expert ids automatically, and unmapped expert stacks are never wired into
GPU memory. See [Models larger than memory](streaming.md) for how expert
streaming chooses its placement.

## Measure drift with gmlx kld

Score a steering adapter against held-out text before using it so you catch
over-steering early. `gmlx kld` loads the model once and accepts repeatable
`--text` files (for example prose, code and chat) and one or more
`--adapter PATH[:STRENGTH]` flags:

```sh
gmlx kld model.gguf --adapter concise-think.gguf:2.0 \
    --text prose.txt --text code.txt --ctx 512 --chunks 4 --json
```

Each `--text` file and adapter strength prints its own `mean_kld`,
standard error and `same_top_p` (one table section per text file, or one
JSON result record per `(text, adapter)` pair with `--json`), all in one
model load. Keeping KLD below roughly `0.005` to `0.01` on reference text
preserves base fluency and knowledge while letting stronger adapters shift
target behavior. See [gmlx kld](cli.md#gmlx-kld) for the full option list
and parity details against `llama-perplexity`.

## Example notebooks

Two self-contained Jupyter notebooks under `examples/capture/` run end to
end on any Apple Silicon Mac with a local GGUF (no external dataset
downloads required):

- [`examples/capture/concise-thinking-lora.ipynb`](https://github.com/asher/gmlx/blob/main/examples/capture/concise-thinking-lora.ipynb):
  captures base, concise and `--no-think` anchor sites on a thinking model,
  plots layer separation, fits an anchor-regularized GGUF LoRA, scores KLD
  across strengths, and compares greedy generations across `-1.5` to `+2.5`
  with no system prompt.
- [`examples/capture/false-premise-probe.ipynb`](https://github.com/asher/gmlx/blob/main/examples/capture/false-premise-probe.ipynb):
  contrasts a naive wording-mismatched split against a matched-syntax
  true/false-premise split, evaluates linear probes across every layer on an
  unseen phrasing template, and plots the layer-wise held-out AUROC curve and
  peak-layer score separation.

## Limitations

- `--sites` accepts passthrough block linear modules and routed-expert
  `down_proj` (`ffn_down_exps`) inside `SwitchGLU` containers. Merged
  tensors (such as `attn_qkv_gate`), Q/K tensors that use `qk_permute`,
  Hadamard-folded weights, `SwitchMLP` (`fc1`/`fc2`) and routed `gate_proj`
  or `up_proj` stacks are refused before or right after load.
- Looped architectures (`sensenova_loop`) are refused by `--sites` because
  physical layers execute more than once per forward.
- Every selected site must run exactly once on the last prefill chunk.
- `gmlx capture` records prefill activations only. It does not capture
  token-by-token autoregressive decode traces.
