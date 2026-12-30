# Activation capture and steering

`gmlx capture` records internal activations from a GGUF model as it reads
sets of prompts. Pair it with `gmlx cvec`, `gmlx kld` and GGUF LoRA adapters
to locate where a concept or behavior separates across layers, build
llama.cpp-compatible control vectors, fit low-rank weight edits directly
from quantized activations without backpropagation, and check how much an
edit shifts the base model's next-token distribution on held-out text.

```sh
gmlx capture model.gguf --prompts pos=pos.jsonl --prompts neg=neg.jsonl \
    --rows pos,neg --no-think --out capture.safetensors
```

`gmlx capture`, `gmlx kld` and inference load the GGUF directly, including
MoE models whose experts stream from disk (`--stream-experts` and
`--stream-cpu`). `gmlx cvec` works offline on the capture and vector files
without loading a base model. For choosing among prompting, activation
steering, SFT, preference tuning, RL and distillation, see
[Choose a training command](rl.md#choose-a-training-command).

- [Choose what to capture](#choose-what-to-capture)
- [Key terms](#key-terms)
- [Linear probes on the residual stream](#linear-probes-on-the-residual-stream)
- [Closed-form LoRA editing](#closed-form-lora-editing)
- [Routed experts on MoE models](#routed-experts-on-moe-models)
- [Control vectors](#control-vectors)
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
| Linear probe, paired PCA control vector or per-prompt analysis | Add `--rows set` | `<set>.rows` (`[n_layer, n_prompts, n_embd]` float16) |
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

## Key terms

Short definitions also live in the [glossary](glossary.md):

- Residual stream: the activation vector passed from one decoder layer to the
  next as the model reads a prompt and writes a reply.
- Control vector: one small float32 vector per steered layer added to the
  residual stream during inference to nudge style or behavior without
  modifying model weights. A negative strength reverses the direction.
- Linear probe: a lightweight classifier trained on captured layer activations
  to see which layers separate two prompt categories.
- Closed-form LoRA edit: a weight-patch LoRA solved directly from captured
  layer inputs and outputs without gradient descent.
- KL divergence and `gmlx kld`: `mean_kld` measures how far an edited model's
  next-token probabilities moved from the base model on held-out text (zero
  means identical), and `same_top_p` is the share of positions keeping the
  same top predictions.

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

## Control vectors

A control vector adds a small learned or captured direction to the residual
stream after chosen decoder blocks, compatible with llama.cpp's
`controlvector` GGUF format. To build and apply one end to end:

1. Capture positive and negative prompt sets (`--rows` is not needed for
   `--method mean`, and is required for `--method pca`):

```sh
gmlx capture model.gguf --prompts pos=pos.jsonl --prompts neg=neg.jsonl \
    --rows pos,neg --no-think --out capture.safetensors
```

2. Build a vector and check each layer's original difference norm (`raw_l2`):

```sh
gmlx cvec make capture.safetensors --pos pos --neg neg --out mood.gguf
```

Capture row `L` maps directly to `direction.L` for 0-based block indices `1`
through `n_layer - 1` (block 0 is never steered in llama.cpp's format). Early
layers often have a much smaller `raw_l2` than middle and late layers, so
scaling every layer to length 1 amplifies early noise unless you narrow
`--layers` to blocks with strong separation. Re-run with `--layers` once you
pick a range, or pass `--no-normalize` with `--method mean` to keep raw
differences:

```sh
gmlx cvec make capture.safetensors --pos pos --neg neg --layers 10-20 --out mood.gguf
```

Start with `mean`. It computes `pos.mean - neg.mean` and scales each layer
vector to unit L2 length 1.0, matching `llama-cvector-generator`. Use `pca`
when you have matched prompt pairs and want the direction most pairs share.
On clean pairs the two are nearly the same. With `--method pca`, `gmlx cvec
make` reads `<pos>.rows` and `<neg>.rows` (written by
`gmlx capture --rows pos,neg`) and extracts the first principal component of
the line-for-line paired differences `pos[i] - neg[i]` for each layer:

```sh
gmlx cvec make capture.safetensors --pos pos --neg neg --method pca --layers 10-20 \
    --out mood-pca.gguf
```

Positive and negative prompt files must align line by line and hold at least
two prompts. The `pca` table prints `cos_mean`, the cosine similarity between
each principal component and `pos.mean - neg.mean`. Check that both files
align line by line before capturing. `cos_mean` only compares the `pca` and
`mean` directions and can stay near 1.0 even when rows are mispaired. Because
a principal component is unit-length by definition, `--method pca` refuses
`--no-normalize`.

To combine or subtract existing control vectors offline, run `gmlx cvec merge`
with optional `:WEIGHT` suffixes (default weight 1.0, negative weights
subtract). All inputs must come from the same base model so their hidden sizes
and layer directions match. In the example below, `mood.gguf` and
`concise.gguf` are two vectors built for `model.gguf`. Output vectors keep
weighted sums verbatim unless you pass `--normalize`:

```sh
gmlx cvec merge mood.gguf:1.0 concise.gguf:-0.5 --out combined.gguf
gmlx cvec inspect combined.gguf
gmlx validate combined.gguf
```

3. Score drift with `gmlx kld` (see below), then apply one or more vectors at
   inference, chat or serve. Repeating `--control-vector` sums additive vectors
   linearly, negative strengths invert steering,
   `--control-vector-layer-range START END` restricts all CLI control vectors
   to blocks `START..END`, and `--control-vector-mode` chooses how each vector
   modifies the residual stream:

   - `add` (default): adds `strength * v` to every token.
   - `project`: orthogonalizes along the unit direction `u` via
     `h - strength * (h . u) * u` (`strength=1.0` removes the axis
     symmetrically from both sides).
   - `clamp`: suppresses activations aligned with `+u` via
     `h - strength * max(0, h . u) * u` when `strength > 0` (useful when the
     vector points toward an unwanted behavior), and suppresses the `-u` side
     via `h + abs(strength) * max(0, -(h . u)) * u` when `strength < 0`
     (which steers a `pos - neg` preset vector toward `pos` while leaving
     aligned tokens unchanged).

```sh
gmlx run model.gguf --control-vector mood.gguf:1.5 --prompt "Write a short greeting."
gmlx run model.gguf --control-vector concise.gguf:-1.0 --control-vector-mode clamp \
    --prompt "Write a short greeting."
gmlx run model.gguf --control-vector mood.gguf:-1.5 --control-vector-layer-range 12 18 \
    --prompt "Write a short greeting."
gmlx chat model.gguf --control-vector mood.gguf:1.0
gmlx serve model.gguf --control-vector mood.gguf:1.5
```

In `gmlx chat`, `/cvec` prints the current strengths and active mode,
`/cvec STRENGTH` sets every loaded vector to `STRENGTH`,
`/cvec mode add|project|clamp` switches the application mode live,
`/cvec on` restores command-line strengths, and `/cvec off` sets them to 0
without reloading the model.

To skip manual capture, layer selection and KLD sweeps, run `gmlx cvec preset`
(built-in contrast packs `concise`, `direct`, `terse-thinking`, `formal`) or
`gmlx cvec auto` (custom positive and negative JSONL files) in a single model
load:

```sh
gmlx cvec preset --list
gmlx cvec preset concise model.gguf --out concise.gguf
gmlx cvec auto model.gguf --pos pos.jsonl --neg neg.jsonl --mode clamp --out steer.gguf
```

Positional `gmlx serve` with `--control-vector` also exposes `<id>-base`
unsteered on the same loaded model. In `gmlx.yaml`, configure
`control_vectors:` per model entry (see
[models.control_vectors](config.md#modelscontrol_vectors)) and override
strengths per request (see [Adapters and control vectors](api.md#adapters)):

```yaml
models:
  qwen3-steered:
    path: Qwen3-4B-Q8_0.gguf
    control_vectors:
      - path: mood.gguf
        strength: 0.0
        layer_range: [10, 20]
```

```sh
curl localhost:8080/v1/chat/completions -d '{
  "model": "qwen3-steered",
  "control_vectors": [{"id": "mood.gguf", "strength": 1.5}],
  "messages": [{"role": "user", "content": "Write a short greeting."}]
}'
```

To optimize control vectors directly with RLVR, DPO, SimPO or ES instead of
contrast captures, pass `--adapter-type cvec` to `gmlx rl` (see
[Adapter types](rl-reference.md#adapter-types)). For end-to-end walkthroughs,
see
[`examples/capture/control-vectors.ipynb`](https://github.com/asher/gmlx/blob/main/examples/capture/control-vectors.ipynb)
(steer tone and brevity without training weights using `capture`, `cvec make`,
`cvec merge`, `kld`, and live strength changes) and
[`examples/rl/adapter-types-and-cvec-rl.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/adapter-types-and-cvec-rl.ipynb)
(compare all four adapter types and train control vectors with
`gmlx rl --adapter-type cvec`).

## Measure drift with gmlx kld

Score a steering adapter or control vector against held-out text before using
it so you catch over-steering early. `gmlx kld` loads the model once and
accepts repeatable `--text` files (for example prose, code and chat) and one
or more `--adapter PATH[:STRENGTH]` or `--control-vector PATH[:STRENGTH]`
flags:

```sh
gmlx kld model.gguf --adapter concise-think.gguf:2.0 \
    --text prose.txt --text code.txt --ctx 512 --chunks 4 --json
gmlx kld model.gguf --control-vector mood.gguf:1.0 --control-vector mood.gguf:2.0 \
    --control-vector-layer-range 10 20 --text prose.txt --ctx 512 --chunks 4
```

Each `--text` file and adapter or control-vector strength prints its own
`mean_kld`, standard error and `same_top_p` (percentage in CLI tables, `0..1`
in `--json`, where `90%+` shows minimal general-text drift). One table
section prints per text file, or one JSON result record per `(text, point)`
pair with `--json`, all in one model load. Keeping KLD below roughly
`0.005` to `0.01` on reference text is the rule of thumb for zero-training
activation steering (`gmlx cvec make` and closed-form LoRA edits), whereas
gradient-trained RL and DPO adapters typically run in the few hundredths up
to about `0.1` (see
[A ten-minute smoke run](rl.md#a-ten-minute-smoke-run)). See
[gmlx kld](cli.md#gmlx-kld) for the full option list and parity details
against `llama-perplexity`.

## Example notebooks

Three self-contained Jupyter notebooks under `examples/capture/` run end to
end on any Apple Silicon Mac with a local GGUF (no external dataset
downloads required):

- [`examples/capture/control-vectors.ipynb`](https://github.com/asher/gmlx/blob/main/examples/capture/control-vectors.ipynb):
  steers tone and brevity without training weights by capturing paired prompts
  with `--rows`, choosing layers from `raw_l2` separation, building and
  merging vectors with `gmlx cvec make` (`mean` and `pca`) and
  `gmlx cvec merge`, calibrating strength with `gmlx kld`, and adjusting
  steering live without reloading.
- [`examples/capture/concise-thinking-lora.ipynb`](https://github.com/asher/gmlx/blob/main/examples/capture/concise-thinking-lora.ipynb):
  shortens reasoning traces on a thinking model without gradient descent by
  capturing base, concise and `--no-think` anchor sites, fitting a closed-form
  GGUF LoRA, scoring drift with `gmlx kld`, and comparing greedy outputs from
  `-1.5` to `+2.5` with no system prompt.
- [`examples/capture/false-premise-probe.ipynb`](https://github.com/asher/gmlx/blob/main/examples/capture/false-premise-probe.ipynb):
  finds which layers detect a false premise rather than surface wording by
  comparing linear probes trained on wording-mismatched vs matched-syntax
  splits, evaluated on an unseen phrasing template with per-layer AUROC plots.

For RL-trained control vectors alongside `lora`, `vera`, and `tinylora`,
see
[`examples/rl/adapter-types-and-cvec-rl.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/adapter-types-and-cvec-rl.ipynb).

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
- On NemoChonk, `gmlx capture` records the unweighted float32 mean across the
  three post-block hyper-connection streams.
- Control-vector steering supports verified autoregressive text architectures
  on the allowlist (Llama, Mixtral, Mistral 3, SmolLM3, Qwen2, Qwen3, Qwen3.5,
  Qwen3-Next, Phi-3, Gemma 1 to 4, GLM-4, DeepSeek-V3, gpt-oss, Granite 3,
  Granite 4, Granite Switch, Muse Glimmer, and Kimi K3). Multi-stream
  hyper-connection, AltUp, looped and diffusion architectures are refused
  before load.
- Control vectors apply to text models only (refused with `--mmproj` and on
  speech models) and are refused on cluster-split models (`cluster:`). With
  speculative decoding, the drafter runs unsteered while target verification
  is steered, so output stays exact though strong steering can lower draft
  acceptance.
