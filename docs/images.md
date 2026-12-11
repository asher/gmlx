# Image generation

gmlx makes images from a text prompt, and edits images you give it, with
the Z-Image-Turbo, Qwen-Image 2.1, Krea 2 Turbo, MOSS-Image, FLUX.2 klein,
FLUX.3 klein and MiniMax-H3-Image models. You can run them from the command
line, call them from an app through the OpenAI image API, or use them in
[ComfyUI](comfyui.md). Image generation needs a Mac with an M3 chip or
newer and 16 GB of memory or more, and 32 GB for
[MiniMax-H3-Image](#minimax-h3-image). On an M1 or M2, see
[Needs an M3 or newer](troubleshooting.md#needs-an-m3-or-newer) in
Troubleshooting (only Z-Image-Turbo in float16 is available there).

- [Choose a model](#choose-a-model)
- [Make your first image](#make-your-first-image)
- [Call it from an app](#call-it-from-an-app)
- [Use a LoRA](#use-a-lora)
- [Prompt upsampling](#prompt-upsampling)
- [ComfyUI](#comfyui)
- [MiniMax-H3-Image](#minimax-h3-image)
- [Models and quants](#models-and-quants)
- [Licenses](#licenses)

## Choose a model

Every model except MiniMax-H3-Image runs on a 16 GB Mac. `pull`
downloads the quant sized for your Mac's memory, so downloads are larger on
Macs with more RAM. The image size column shows the default output size
when you do not pass `--size`.

| Model | Download, 16 GB Mac | Download, 24 GB Mac | Image size | License |
|-------|---------------------|---------------------|------------|---------|
| `z-image-turbo` | 7.7 GB | 10.9 GB | 1024x1024 | Apache 2.0, any use |
| `qwen-image-turbo` | 14.4 GB | 17.5 GB | 1024x1024 | Research and evaluation only |
| `qwen-image` | 14.4 GB | 17.6 GB | 1024x1024 | Research and evaluation only |
| `krea-2-turbo` | 9.8 GB | 14.1 GB | 512x512 on 16 GB, else 1024x1024 | Free commercial use under $1M of yearly revenue |
| `moss-image` | 9.8 GB | 14.4 GB | 1024x1024 | Apache 2.0, any use |
| `moss-image-base` | 9.8 GB | 14.4 GB | 1024x1024 | Apache 2.0, any use |
| `flux-2-klein` | 6.6 GB | 8.1 GB | 1024x1024 | Apache 2.0, any use |
| `flux-2-klein-base` | 6.4 GB | 8.3 GB | 1024x1024 | Apache 2.0, any use |
| `flux-2-klein-9b` | 13.6 GB | 13.6 GB | 1024x1024 | Non-commercial only |
| `flux-2-klein-base-9b` | 13.8 GB | 13.8 GB | 1024x1024 | Non-commercial only |
| `flux-2-klein-9b-kv` | 13.6 GB | 13.6 GB | 1024x1024 | Non-commercial only |
| `flux-3-klein` | 7.3 GB | 9.8 GB | 1024x1024 | Non-commercial, and commercial use of the images under $5M of yearly revenue |
| `flux-3-klein-base` | 7.3 GB | 9.8 GB | 1024x1024 | Non-commercial, and commercial use of the images under $5M of yearly revenue |
| `minimax-h3-image` | Needs 32 GB | Needs 32 GB | 2048x2048 | No grant in the US, the EU, the UK or South Korea, and authorization from $1M of yearly revenue |

MiniMax-H3-Image needs a Mac with 32 GB or more. Its download is 33.3 GB
there, and 41.1 GB on a Mac with 64 GB or more.

`gmlx pull --list` prints the same models under Image models with the
download for this Mac, and a bare `gmlx pull` picks one from a list.

Start with Z-Image-Turbo: it is the fastest, as
[Benchmarks](benchmarks.md#image-generation) shows, and its license allows
any use. [Models and quants](#models-and-quants) lists the
[steps](glossary.md#steps) each model runs and what it edits from.

## Make your first image

Create a configuration file with [`gmlx init`](cli.md#gmlx-init) if you do
not have one yet, then download a model and generate an image:

```sh
gmlx pull z-image-turbo
gmlx image generate z-image-turbo --prompt "a lighthouse at dusk" --seed 1 --output lighthouse.png
```

An image model is three files: the [DiT](glossary.md#dit) that makes the
image, the [text encoder](glossary.md#text-encoder) that reads the prompt,
and the [VAE](glossary.md#vae) that turns the result into pixels. `pull`
shows what it will download and the license, then downloads the three and
adds the model to your configuration. On a 16 GB Mac it prints:

```text
pull z-image-turbo (Z-Image-Turbo): DiT Q4_K_M, encoder Q8_0, the default for a 16 GB Mac
  dit      z-image-turbo-Q4_K_M.gguf                  3.6 GB  download
  encoder  Qwen3-4B-Q8_0.gguf                         4.0 GB  download
  vae      vae/diffusion_pytorch_model.safetensors    0.2 GB  download, packed to z-image-vae-BF16.gguf
  ...
  the three parts: 7.7 GB, which fit this Mac's 16 GB RAM
  license: Z-Image-Turbo apache-2.0 (https://huggingface.co/Tongyi-MAI/Z-Image-Turbo); encoder apache-2.0
...
registered z-image-turbo in /Users/you/.config/gmlx/gmlx.yaml (the image default)
try it: gmlx image generate z-image-turbo --prompt "a red bicycle" --output out.png
```

`generate` writes the image to the `--output` file. Without `--output` it
writes `gmlx-<time>-<seed>.png` in the current folder. The PNG keeps the
prompt, the seed and the settings it was made with. Each `generate` loads
the model before its first step, which takes a while on every run.

[`gmlx image generate`](media-cli.md#image-generate) has the flags for size,
steps, edits from an image and several images at once. When a command
stops with an error, [Troubleshooting](troubleshooting.md#image-generation)
has the fix.

## Call it from an app

`gmlx serve` answers the OpenAI image routes using the image models in
your configuration. Start the server in the background:

```sh
gmlx serve
```

Send a request with the model id and prompt. The response returns the image
as base64, which this command decodes to a PNG:

```sh
curl -s localhost:8080/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model": "z-image-turbo", "prompt": "a lighthouse at dusk"}' \
  | jq -r '.data[0].b64_json' | base64 -d > lighthouse.png
```

The `openai` Python package, which `pip install openai` installs, works the
same way. gmlx's own fields, such as `seed` and `steps`, go in `extra_body`:

```python
import base64

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="none")
result = client.images.generate(model="z-image-turbo",
                                prompt="a lighthouse at dusk",
                                extra_body={"seed": 1, "steps": 8})
with open("lighthouse.png", "wb") as f:
    f.write(base64.b64decode(result.data[0].b64_json))
```

Leave out `size` to get the model's default size, which fits your Mac.
When the server has an API key, pass it as `api_key`, or to curl as
`-H "Authorization: Bearer KEY"`.

The model loads on its first request and shares the memory budget with
the chat models. When a chat model and an image model do not fit side by
side, the server unloads one to load the other, so the first request after
a switch waits for the load. [Image API](image-api.md) lists every field,
edits from your own images, streaming and the errors.

[`gmlx launch open-webui`](launch.md#open-webui) starts Open WebUI with its
image generation turned on, the image button in its chat box, using the
server's default image model.

## Use a LoRA

A LoRA is a small file that changes a model's style or teaches it a
subject. Hugging Face and Civitai host many. Take one made for the same
model you run, such as a Z-Image-Turbo LoRA for `z-image-turbo`, as a
`.safetensors` file:

```sh
gmlx image generate z-image-turbo --prompt "a lighthouse at dusk" \
    --adapter ~/models/loras/watercolor.safetensors:0.8 --output lighthouse.png
```

The number after the colon is the strength, 1 when you leave it out.
Repeat `--adapter` to stack LoRAs. The command applies both halves of a
LoRA that also trains the text encoder.

On the server, the LoRAs in the entry's
[`adapters`](config.md#image_modelsadapters) apply to every request, both
halves. A request adds its own in `adapters`. Each id is a path inside a
model folder, such as `loras/watercolor.safetensors` for
`~/models/loras/watercolor.safetensors`, or the file name of an entry
adapter, which sets that adapter's strength for the request:

```json
{"model": "z-image-turbo", "prompt": "a lighthouse at dusk",
 "adapters": [{"id": "loras/watercolor.safetensors", "strength": 0.8}]}
```

An absolute path returns HTTP 400, and so does a filename shared by two
entry adapters. A request LoRA with text encoder layers also returns 400.
List that adapter in the entry's `adapters` instead, where both halves
apply. LoHa, LoKr, DoRA and other non-LoRA formats are rejected with an
error, as is a LoRA built for a different model.

The server reserves memory for a request LoRA when the job runs, before
reading the file, and rejects one that does not fit with the memory
required (see [A LoRA is refused for memory](troubleshooting.md#a-lora-is-refused-for-memory)).
For ComfyUI LoRAs, see [LoRAs](comfyui.md#loras). Chat models use the same
id rules (see [Mixing adapters per request](lora.md#mixing-adapters-per-request)).

### Adapter schedules

Some LoRAs are trained for a custom sampling schedule. pDMD-2steps, a
MiniMax-H3-Image LoRA that generates an image in 2 steps, samples at noise
levels (sigmas) 1, 12/13 and 0 at 1024x1024. gmlx recognizes that file by
its sha256, applies that schedule automatically unless you override it, and
prints the adapter and schedule settings. The file is
`pytorch_lora_weights.safetensors` in the Hugging Face repository
`linoyts/MiniMax-H3-Image-pDMD-2steps`, renamed below:

```sh
gmlx image generate minimax-h3-image \
    --prompt "a log cabin in a snowy pine forest at dusk, warm light in its windows, smoke rising from the chimney, photograph" \
    --adapter ~/models/loras/minimax-h3-image-pdmd-2steps.safetensors \
    --output cabin.png
```

```text
[image] adapter schedule of pDMD-2steps (gmlx's table of known adapters, linoyts/MiniMax-H3-Image-pDMD-2steps): sigmas 1, 0.923077, 0, heads in order, default size 1024x1024
```

pDMD-2steps was trained on captions from MiniMax's prompt expander, so
give it a long, descriptive prompt or turn on the
[prompt expander](#prompt-expander): on a short prompt its image can show
ghosted shapes and white bars at its edges.

MiniMax-H3-Image has six step heads, one trained for each of its six
steps. On a custom schedule, step 1 uses head 1, step 2 uses head 2 and so
on, matching diffusers. A schedule can specify three optional fields:

| Field | Meaning |
|-------|---------|
| `sigmas` | Noise levels from first to last, one step between each pair |
| `heads` | `in_order`: step i reads head i, as `sigmas` imply. `span`: each step blends the default heads it spans, matching ComfyUI |
| `size` | Default image size (`WxH`) when the request does not set one |

Each field comes from the first source that sets it:

1. The request (`--sigmas`, `--steps`, `--size`, or `sigmas`, `steps`,
   `quality` and `size` on the server). Setting a step count runs the
   model's default schedule. An edit or init image size and the entry's
   `defaults.size` count as a request size.
2. The adapter entry under [`adapters`](config.md#image_modelsadapters),
   which accepts `sigmas`, `heads` and `size` alongside `path`.
3. The adapter's sidecar file, `<adapter>.gmlx.json` (for example,
   `pdmd-v2.safetensors.gmlx.json`).
4. gmlx's built-in table of known adapters, which includes pDMD-2steps.
5. The model's default schedule and size.

If two active adapters specify conflicting schedules, gmlx rejects the
request and lists both adapters along with the flag to override them. An
adapter at strength 0 does not contribute a schedule.

To record the schedule for a new LoRA or a new version, run it once with
`--save-adapter-schedule`. gmlx writes the sidecar from `--sigmas` and
`--size`, then generates the image, and later CLI or server runs pick up
the schedule automatically:

```sh
gmlx image generate minimax-h3-image \
    --prompt "a log cabin in a snowy pine forest at dusk, warm light in its windows, smoke rising from the chimney, photograph" \
    --adapter ~/models/loras/pdmd-v2.safetensors \
    --sigmas 1,12/13,0 --size 1024x1024 --save-adapter-schedule
```

Each sidecar records the adapter's sha256. A sidecar belonging to a
different file or containing invalid JSON is rejected with its path.
Regenerate or delete it. ComfyUI does not read sidecars. Pass the schedule
there with `ManualSigmas` and `gmlx PDD Heads`, as in the
`minimax-h3-image-pdmd-2steps-t2i` workflow.

## Prompt upsampling

Prompt upsampling turns your prompt into a long, detailed caption before
the text encoder reads it: a chat model of your choice rewrites it with a
system prompt written for that image model, and the image follows the
caption. FLUX.3 klein and FLUX.3 klein Base were trained on such captions,
not on the short prompts people type, and a prompt sent as typed gives
weaker images. On the other families the rewrite is optional, and helps
most with short prompts and with text in the image.

| Family | System prompt |
|---|---|
| FLUX.3 klein, FLUX.3 klein Base | Ships with gmlx, from Black Forest Labs |
| FLUX.2 klein, all sizes and variants | Ships with gmlx, from Black Forest Labs |
| Krea 2 | Ships with gmlx, from Krea |
| Z-Image, Z-Image-Turbo | Ships with gmlx, from the Z-Image-Turbo demo of Tongyi-MAI |
| MOSS-Image, MOSS-Image Base | Ships with gmlx, written by gmlx from the prompt-enhancer skill of OpenMOSS |
| Qwen-Image 2.1, Qwen-Image 2.1 Turbo | Your own file, as [Qwen-Image 2.1](#qwen-image-21-rewriter-prompt) describes |
| MiniMax-H3-Image | MiniMax's, as [MiniMax-H3-Image](#minimax-h3-image-prompt-expander) describes |

OpenMOSS publishes its prompt enhancer as an agent skill rather than a
system prompt, so gmlx's MOSS-Image prompt follows the skill's caption
rules and outputs prose only. It does not output layout boxes, so pass
`--no-upsample` when sending a layout JSON prompt.

Qwen3.5-9B writes captions close to BFL's own FLUX.3 upsampler, and its
Q6_K GGUF works well across families. Any chat model in your configuration
can act as an upsampler. Add it under `models` and reference it as the
`upsampler` on the image model entry:

```yaml
models:
  qwen3.5-9b:
    path: Qwen3.5-9B-Q6_K.gguf
image_models:
  flux-3-klein:
    path: flux3_image_klein_sd-Q4_K_M.gguf
    encoder: Qwen3-VL-4B-Instruct-Q8_0.gguf
    vae: flux2-vae-BF16.gguf
    upsampler: qwen3.5-9b
```

With an upsampler configured, prompts are rewritten automatically:

- `gmlx image generate flux-3-klein` loads the chat model, writes the
  caption, and unloads the chat model before loading the image model. Pass
  `--upsampler` with a GGUF path or `models` id to override it for one run.
- `gmlx serve` runs the chat model through its normal residency pool and
  returns the caption in `revised_prompt`. Repeated requests with the same
  prompt and a different seed reuse the cached caption, except on
  MiniMax-H3-Image. With the [prompt cache](config.md#prompt-cache)
  enabled, new prompts reuse the system prompt's prefill. Add `pin: true`
  on the chat model's `models` entry to keep it resident.
- The ComfyUI node pack rewrites the prompt in its text encode node and
  logs the caption in ComfyUI's output.

For most families, caption generation is deterministic: the same prompt
produces the same caption. MiniMax-H3-Image's expander samples instead,
seeded by the image seed on the CLI and server (and by a fixed seed in
ComfyUI so a graph reproduces its caption across sampler seeds). The saved
PNG embeds the caption alongside your original prompt.

Prompts with reference images or an init image are sent as typed, except on
MiniMax-H3-Image edits, and negative prompts are never rewritten. In
ComfyUI, the text encode node does not see edit references, so the server
also encodes the raw prompt for edits and negative prompts.
MiniMax-H3-Image's conditioning node passes the edit images to the
expander, so those edits use the expanded caption.

To skip rewriting for one prompt, pass `--no-upsample` or send
`"prompt_upsampling": false`. Setting `upsample: false` on the entry
disables rewriting by default while still letting a request opt in with
`"prompt_upsampling": true`. Without an upsampler configured, FLUX.3 klein
runs prompts as typed and warns unless `upsample: false` is set. Other
families run prompts as typed without a warning.

### Your own system prompt

Set `upsample_prompt` on an entry (or pass `--upsample-prompt FILE` for one
CLI run) to replace the family's system prompt with your own text file.
Relative paths resolve through `model_dirs`, just like model files. The
server reads the file on each request, so edits take effect immediately and
invalidate cached captions.

```yaml
image_models:
  krea-2-turbo:
    path: Krea-2-Turbo-Q6_K.gguf
    encoder: Qwen3-VL-4B-Instruct-Q8_0.gguf
    vae: qwen-image-vae-BF16.gguf
    upsampler: qwen3.5-9b
    upsample_prompt: prompts/krea-2-short.txt
```

gmlx strips reasoning from the upsampler's reply and extracts the caption
in the format each family expects: plain text for FLUX.3 klein and FLUX.2
klein, the last paragraph for Krea 2, `rewritten_prompt` from a JSON object
(or plain text if there is no `{`) for Qwen-Image 2.1, and plain text or a
JSON `revised_prompt` field for Z-Image. On Qwen-Image, a reply containing
`{` without `rewritten_prompt` (for example, truncated at the token limit)
returns an error. On Z-Image, `{prompt}` in your file is replaced by the
user prompt. Match the family's expected format in custom prompt files.

### Qwen-Image 2.1 rewriter prompt

Qwen publishes its text-to-image rewriter prompt as `system_prompt.txt` in
`Qwen/Qwen-Image-2.1-PE-T2I` under the Qwen Research License
(non-commercial use only). gmlx does not bundle it.

`gmlx pull qwen-image` downloads the file alongside the model weights,
prints its license, and sets `upsample_prompt` on the entry so you only
need to add an `upsampler`. If a different file with that name already
exists (such as your own prompt), `pull` leaves it untouched and prints a
warning so you can move or delete it. New entries then omit
`upsample_prompt`, while existing entries keep their current path.

If an upsampler is configured on Qwen-Image without the prompt file, gmlx
rejects the request with instructions to fetch it. Prompt rewriting keeps
the image size you requested and ignores any aspect ratio in Qwen's reply.

### MiniMax-H3-Image prompt expander

MiniMax's prompt expander (`MiniMaxAI/MiniMax-H3-Image-PE`) is a
Qwen3.8-27B fine-tune that runs as a regular chat model. Download a GGUF
from `mradermacher/MiniMax-H3-Image-PE-GGUF` with `gmlx pull hf:` (see
[Prompt expander](#prompt-expander)) and set it as the entry's `upsampler`.
Its system prompts are under the MiniMax-H3-Image Community License and are
not bundled with gmlx. `gmlx pull minimax-h3-image` downloads
`prompt/manifest.json` and the prompt files it lists, and points
`upsample_prompt` to the manifest.

For edits, the expander inspects the reference images through the vision
tower configured as `mmproj` on its `models` entry (or `--upsampler-mmproj`
for one run). The expander's mmproj and Qwen3.8-27B's mmproj are identical,
so either works. An edit with upsampling enabled and no vision tower is
rejected.

The expander samples using the image seed, so the same prompt and seed
produce the same caption while a different seed produces a new one (in
ComfyUI it uses a fixed seed). It thinks for up to 3072 tokens before
writing up to 2048 tokens of reply, and gmlx reads `expanded_caption` from
its JSON output. The image keeps the requested size and ignores any aspect
ratio in the reply.

## ComfyUI

[ComfyUI](comfyui.md) builds image workflows from nodes in a browser. The
gmlx node pack runs these image models in it, on the gmlx server.

## MiniMax-H3-Image

MiniMax-H3-Image makes large, detailed images in 6 steps, 2048x2048 when
you ask for no size, and edits up to 16 pictures. It needs a Mac with
32 GB or more. Its license grants nothing in the United States, the
European Union, the United Kingdom or South Korea without a separate
license from MiniMax, as [Licenses](#licenses) says. Download it and make
an image:

```sh
gmlx pull minimax-h3-image
gmlx image generate minimax-h3-image --seed 3 --output cabin.png \
    --prompt "a log cabin in a snowy pine forest at dusk, warm light in its windows, smoke rising from the chimney, photograph"
```

`pull` downloads the DiT, the Qwen3-VL-32B-Instruct text encoder with its
vision tower, the VAE, and MiniMax's prompts for its
[prompt expander](#prompt-expander). The model runs the 6 steps it was
distilled to, at guidance 1, and refuses another guidance, or another
step count without `--sigmas`. A LoRA such as pDMD-2steps brings steps of
its own, as [Adapter schedules](#adapter-schedules) describes.

### Larger images

`--size` sets a larger image, up to 20 megapixels, such as 4096x4096:

```sh
gmlx image generate minimax-h3-image --size 4096x4096 --seed 1 --output cabin-4096.png \
    --prompt "a log cabin in a snowy pine forest at dusk, warm light in its windows, smoke rising from the chimney, photograph"
```

A size has from 655,360 to 20,000,000 pixels, each side a multiple of 32
and at most 7712, at a shape from 1:3 to 3:1, and another size exits 2.
On a 32 GB Mac the DiT that `pull` takes makes 4096x4096 images.
`image generate` and the server refuse a size that does not fit this
Mac's memory, with the memory it needs.

### Edit pictures

`--ref` gives the model up to 16 pictures. The first is the picture to
edit, and the prompt names them as Picture 1, Picture 2 and so on:

```sh
gmlx image generate minimax-h3-image --ref sofa.png --ref cat.png --seed 1 --output edit.png \
    --prompt "Put the cat from Picture 2 on the sofa in Picture 1"
```

Without `--size` the output has the size of Picture 1, its short side
scaled into 1024 to 2048 pixels. The text encoder reads the pictures
through its vision tower, which `pull` sets as the entry's
`encoder_mmproj`. A picture outside 1:3 to 3:1 exits 2. On the server an
edit goes to the edits route, as
[Edits and variations](image-api.md#edits-and-variations) describes.

### Prompt expander

MiniMax's prompt expander is a chat model of its own that rewrites your
prompt as a detailed caption, and sees the pictures of an edit. Download
its GGUF, 17.9 GB at Q5_K_M, and its vision tower from
`mradermacher/MiniMax-H3-Image-PE-GGUF`. `pull` adds it to your
configuration as `minimax-h3-image-pe`, with the tower as its `mmproj`:

```sh
gmlx pull hf:mradermacher/MiniMax-H3-Image-PE-GGUF/MiniMax-H3-Image-PE.Q5_K_M.gguf MiniMax-H3-Image-PE.mmproj-f16.gguf
```

Then name it as the entry's `upsampler`:

```yaml
image_models:
  minimax-h3-image:
    # the rest of the entry that pull wrote
    upsampler: minimax-h3-image-pe
```

Every prompt of the entry is then rewritten, and `--no-upsample` runs one
as typed. [The prompt expander](#minimax-h3-image-prompt-expander) under
Prompt upsampling says how it reads an edit and how it samples.

### Faster images with int8

On an M5 or newer, `--int8` runs parts of the DiT in 8-bit integer math
in place of its default float math. It is off unless you set it. The image
changes: it is not the one `off` makes from the same seed.

```sh
gmlx image generate minimax-h3-image --int8 linears --prompt "..."
```

| `--int8` | Runs in int8 | DiT memory |
|---|---|---|
| `off` | Nothing (default) | Same as the GGUF file |
| `attention` | Attention layers | Same as the GGUF file |
| `linears` | Linear layers in each block | +5.9 GB on the UD-Q4_K_XL file |
| `all` | Attention and linear layers | +5.9 GB on the UD-Q4_K_XL file |

See [Benchmarks](benchmarks.md#minimax-h3-image-pruned-6-steps) for step
timings at each setting. For `linears` and `all`, gmlx converts those
layer weights when the DiT loads and includes the extra memory in its
preflight check, so a size that fits at `off` may not fit at `linears`. Set
`int8` in the entry's [`defaults`](config.md#image_modelsdefaults) to apply
it to every request. A per-request `int8` value changes attention only
because linear layers are fixed at load time, and `gmlx Model Loader` in
ComfyUI behaves the same way (see
[The model loader's int8](comfyui-reference.md#the-model-loaders-int8)).

### LoRA files

A MiniMax-H3-Image LoRA can name MiniMax's modules, such as
`blocks.0.attn.qkv_proj`, the names ComfyUI reads, or diffusers' modules,
such as `transformer_blocks.0.attn.to_q`, bare or under `transformer.`,
as pDMD-2steps does. gmlx applies both, and so do the gmlx nodes in
ComfyUI. A LoRA in DiffSynth's form, one that sets a
module's config and one that grows the output head into a bank of heads
are refused with the reason. [Use a LoRA](#use-a-lora) has the commands.

### In ComfyUI

The gmlx nodes run MiniMax-H3-Image in ComfyUI 0.45 or newer, with
workflows for 2048x2048, 4096x4096, an edit of two pictures and
pDMD-2steps, as [The example workflows](comfyui.md#the-example-workflows)
lists.

## Models and quants

| Name | Model | Steps | Edits | Text encoder |
|------|-------|-------|-------|--------------|
| `z-image-turbo` | Z-Image-Turbo | 8 | From one image | Qwen3-4B |
| `qwen-image` | Qwen-Image 2.1 | 40 | From up to 10 reference images | Qwen3-VL-8B-Instruct, with its mmproj |
| `qwen-image-turbo` | Qwen-Image 2.1 Turbo | 8 | From up to 10 reference images | Qwen3-VL-8B-Instruct, with its mmproj |
| `krea-2-turbo` | Krea 2 Turbo | 8 | From one image | Qwen3-VL-4B-Instruct |
| `moss-image` | MOSS-Image | 50 | From one image | Qwen3.5-9B |
| `moss-image-base` | MOSS-Image Base | 50 | From one image | Qwen3.5-9B |
| `flux-2-klein` | FLUX.2 klein 4B | 4, with guidance 1 only | From up to 10 reference images | Qwen3-4B |
| `flux-2-klein-base` | FLUX.2 klein Base 4B | 50 | From up to 10 reference images | Qwen3-4B |
| `flux-2-klein-9b` | FLUX.2 klein 9B, non-commercial | 4, with guidance 1 only | From up to 10 reference images | Qwen3-8B |
| `flux-2-klein-base-9b` | FLUX.2 klein Base 9B, non-commercial | 50 | From up to 10 reference images | Qwen3-8B |
| `flux-2-klein-9b-kv` | FLUX.2 klein 9B KV, non-commercial | 4, with guidance 1 only | From up to 10 reference images | Qwen3-8B |
| `flux-3-klein` | FLUX.3 klein | 16, with the `euler` sampler and guidance 1 only | From up to 10 reference images | Qwen3-VL-4B-Instruct |
| `flux-3-klein-base` | FLUX.3 klein Base | 50 | From up to 10 reference images | Qwen3-VL-4B-Instruct |
| `minimax-h3-image` | MiniMax-H3-Image | 6, with guidance 1 only | From up to 16 reference images | Qwen3-VL-32B-Instruct, with its mmproj |

FLUX.3 klein is distilled to sample without guidance, and with `euler`
alone, so a request or a flag that sets another guidance or sampler is
refused. FLUX.3 klein Base takes both. FLUX.3 klein reads its reference
images without the encoder's vision tower, so it edits with the encoder
file alone. FLUX.3 klein and Krea 2
Turbo use the same Qwen3-VL-4B-Instruct file, and `pull` downloads it once
for both.

FLUX.2 klein is distilled to sample without guidance too, so a request or
a flag that sets another guidance is refused, and it samples with `euler`
or `uni_pc_bh2`. FLUX.2 klein Base takes guidance. FLUX.2 klein also
edits with the encoder file alone, since its encoder reads the prompt and
the VAE encodes the reference images. FLUX.2 klein 4B and Z-Image-Turbo
use the same Qwen3-4B file, and FLUX.2 klein at both sizes and FLUX.3
klein decode with the same VAE, so `pull` downloads each once. The 9B
models run the 4B models' steps and edit rules, with Qwen3-8B as the text
encoder, and their license allows non-commercial use only, as
[Licenses](#licenses) says.

FLUX.2 klein 9B KV is a variant of FLUX.2 klein 9B tuned for faster edits.
Its reference images attend only to each other at time zero, so the first
step caches their keys and values in every block and later steps run on the
generated image and prompt alone. A 1024x1024 edit from two 1024x1024
references takes about half as long as on FLUX.2 klein 9B. Without
reference images it runs identically to FLUX.2 klein 9B.

MOSS-Image is OpenMOSS's fine-tuned model, and MOSS-Image Base the model
it is tuned from. Both run 50 steps at guidance 3, and leave block 22 out
of the negative pass, as OpenMOSS runs them. They read the prompt with
Qwen3.5-9B and edit from an init image, not from reference images.

MiniMax-H3-Image is the pruned release of MiniMax's image model: the
MiniMax-H3 DiT without its audio stream, distilled to 6 steps at
guidance 1 with one output head trained for each step. It reads the
prompt with Qwen3-VL-32B-Instruct, the text encoder of MiniMax-H3 video,
and the pictures of an edit with that encoder's vision tower.

`pull` picks the DiT quant for your Mac's memory class and pulls the text
encoder at Q8_0. Pass `--quant` and `--encoder-quant` to choose other
quants (see [`gmlx pull`](cli.md#gmlx-pull)).

| Model | 16 GB | 24 GB | 32 GB | 64 GB or more |
|-------|-------|-------|-------|---------------|
| `z-image-turbo` | Q4_K_M | Q8_0 | BF16 | BF16 |
| `qwen-image` | Q4_K_M | Q8_0 | Q8_0 | F16 |
| `qwen-image-turbo` | AD-Q4_K | Q8_0 | BF16 | BF16 |
| `krea-2-turbo` | Q3_K_M | Q6_K | Q8_0 | Q8_0 |
| `moss-image` | Q6_K | Q8_0 | Q8_0 | Q8_0 |
| `moss-image-base` | Q6_K | Q8_0 | Q8_0 | Q8_0 |
| `flux-2-klein` | Q4_K_M | Q8_0 | Q8_0 | Q8_0 |
| `flux-2-klein-base` | Q4_K_M | Q8_0 | Q8_0 | Q8_0 |
| `flux-2-klein-9b` | Q4_K_M | Q4_K_M | Q8_0 | Q8_0 |
| `flux-2-klein-base-9b` | Q4_K_M | Q4_K_M | Q8_0 | Q8_0 |
| `flux-2-klein-9b-kv` | Q4_K_M | Q4_K_M | Q8_0 | Q8_0 |
| `flux-3-klein` | Q4_K_M | Q8_0 | Q8_0 | Q8_0 |
| `flux-3-klein-base` | Q4_K_M | Q8_0 | Q8_0 | Q8_0 |
| `minimax-h3-image` | None | None | UD-Q4_K_XL | Q8_0 |

No Krea 2 quant fits a 1024x1024 image on 16 GB, so pulling the 16 GB
default sets the entry's default size to 512x512 (pulling with a custom
`--quant` leaves the default size unset). gmlx supports Krea 2 Turbo only
and rejects Krea 2 Raw GGUFs.

On 16 GB Macs, pulling MOSS-Image selects the Q4_K_M text encoder so the
DiT still fits in memory.

MiniMax-H3-Image always pulls the Q4_K_M text encoder. On Macs with less
than 32 GB, `pull` stops and reports the 32 GB requirement unless you pass
`--quant` explicitly. On 32 GB, the UD-Q4_K_XL DiT supports up to
4096x4096 images, while Q5_K_M supports 2048x2048.

Memory limits for FLUX.2 klein 9B edits depend on RAM and quant:

- On 16 GB, text-to-image fits at 1024x1024. Edits fit up to 768x768 with
  one 768x768 reference, or 640x640 with two. Larger edits are rejected
  with the memory required.
- On 24 GB, the Q4_K_M DiT handles 1024x1024 edits with up to four
  1024x1024 references, while Q8_0 handles one.
- FLUX.2 klein 9B KV caches reference keys and values, so edits use more
  memory. On 16 GB, it handles up to 640x640 with one reference or 512x512
  with two. On 24 GB, Q4_K_M handles up to two 1024x1024 references (Q8_0
  handles text-to-image only). On 32 GB, Q8_0 handles two.

## Licenses

| Model | License | Use |
|-------|---------|-----|
| Z-Image-Turbo | [Apache 2.0](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Any, under the license's terms |
| Qwen-Image 2.1 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) | Research and evaluation only. Commercial use needs a license from Qwen. |
| Qwen-Image 2.1 Turbo | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE) | Research and evaluation only. Commercial use needs a license from Qwen. |
| Krea 2 Turbo | [Krea 2 Community License](https://cdn.jsdelivr.net/gh/krea-ai/krea-2@db3984fbc6e13b34c0064990fc2d95ac64d00058/assets/hf_samples/LICENSE.pdf) | Free commercial use for a company, affiliates counted, under $1M of revenue in the last twelve months. A deployment must filter what it makes. |
| MOSS-Image, MOSS-Image Base | [Apache 2.0](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/main/LICENSE) | Any, under the license's terms |
| FLUX.2 klein 4B, FLUX.2 klein Base 4B | [Apache 2.0](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/main/LICENSE.md) | Any, under the license's terms |
| FLUX.2 klein 9B, FLUX.2 klein Base 9B | [FLUX Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md) | Non-commercial use only, on the terms below |
| FLUX.2 klein 9B KV | [FLUX Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-kv/blob/main/LICENSE) | Non-commercial use only, on the terms below |
| FLUX.3 klein, FLUX.3 klein Base | [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md) | Non-commercial, and commercial use of the images under $5M of yearly revenue, on the terms below |
| MiniMax-H3-Image, its VAE, its prompt expander and MiniMax's expander prompts | [MiniMax-H3-Image Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) | On the terms below |
| Qwen3-4B, Qwen3-8B, Qwen3-VL-8B-Instruct, Qwen3-VL-4B-Instruct, Qwen3-VL-32B-Instruct, Qwen3.5-9B | Apache 2.0 | Any, under the license's terms |

Under the [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md),
a user whose yearly revenue, affiliates counted, is under $5M may use
FLUX.3 klein images commercially with content filters or a review of each
image for unlawful or infringing content before it is shared, and with a
disclosure that the image is made with AI where the law requires one.
Other commercial use of FLUX.3 klein needs a license from Black Forest
Labs.

Under the [MiniMax-H3-Image Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE):

- It grants nothing in the United States, the European Union, the United
  Kingdom or South Korea without a separate license from MiniMax.
- Use above $1 million of yearly revenue, affiliates counted, and hosting
  the model for others need MiniMax's written authorization.
- A commercial user interface must show MiniMax-H3-Image.
- A service for others needs safeguards for its users.
- Images you post publicly must be marked as made by a machine.

The LoRAs published for it, such as pDMD-2steps, name the same license.

Under the [FLUX Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md),
FLUX.2 klein 9B, FLUX.2 klein Base 9B and FLUX.2 klein 9B KV may be used
for non-commercial purposes only, as the license defines them, with
content filters or a review of each image for unlawful or infringing
content before it is shared, and with a disclosure that the image is made
with AI where the law requires one. Commercial use of them needs a license
from Black Forest Labs.

The system prompts gmlx ships for [prompt upsampling](#prompt-upsampling)
are under Apache 2.0, from Black Forest Labs' flux-3-image-klein and flux2
repositories, Krea's krea-2 repository and Tongyi-MAI's Z-Image-Turbo
Space. The MOSS-Image caption prompt is gmlx's own, written from the
prompt-enhancer skill of OpenMOSS's MOSS-Image repository, which is under
Apache 2.0. Qwen's rewriter prompt, which
`gmlx pull qwen-image` downloads, is under the Qwen Research License, for
non-commercial use only. MiniMax's expander prompts, which
`gmlx pull minimax-h3-image` downloads, are under the MiniMax-H3-Image
Community License.

gmlx has no content filter of its own, so a deployment that a license
asks to filter adds its own.

The GGUF files are quantized by unsloth, the Qwen-Image 2.1 Turbo files by
AtomicChat, the Krea 2 Turbo files by Abiray, the FLUX.2 klein 9B KV files
by QuantStack, the FLUX.3 klein and MOSS-Image files by realrebelai and
the MiniMax-H3-Image prompt expander files by mradermacher, under the same
licenses. The Krea 2 VAE comes from Comfy-Org's Krea 2 repository, and
the MOSS-Image VAE from OpenMOSS-Team's MOSS-Image-SFT repository, under
Apache 2.0. The MiniMax-H3-Image VAE comes from Comfy-Org's
MiniMax-H3-Image repository, under its model's license. The
FLUX.2 VAE, which FLUX.2 klein at both sizes and FLUX.3 klein decode with,
comes from Black Forest Labs' FLUX.2 klein 4B repository, under Apache
2.0. The 9B repositories hold the same file.
