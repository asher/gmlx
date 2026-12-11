# Image and video CLI reference

Every action and flag of `gmlx image` and `gmlx video`. The guides are
[Image generation](images.md) and [Video generation](video.md), and the
other commands are in the [CLI reference](cli.md).

- [gmlx image](#gmlx-image)
- [gmlx video](#gmlx-video)

## gmlx image

`gmlx image` generates images from GGUF diffusion models, which
[Image generation](images.md) introduces. Its actions follow.

- `generate` samples images from a DiT GGUF with its text encoder and VAE.
- `bench` times whole images and their phases, with a JSON record.
- `pack-vae` writes a lossless VAE GGUF from a safetensors VAE.

```sh
gmlx image generate z-image-turbo --prompt "a red bicycle" --seed 1 --output bicycle.png
gmlx image generate z-image-turbo --prompt "a red bicycle" --init-image sketch.png --strength 0.6
gmlx image generate qwen-image-turbo --prompt "make it a watercolor" --ref photo.jpg
gmlx image pack-vae vae/diffusion_pytorch_model.safetensors --out z-image-vae-BF16.gguf
gmlx image generate z-image-turbo-Q4_K_M.gguf --encoder Qwen3-4B-Q4_K_M.gguf \
    --vae z-image-vae-BF16.gguf --prompt "a red bicycle" --seed 1 --output bicycle.png
gmlx image bench z-image-turbo-Q4_K_M.gguf --encoder Qwen3-4B-Q4_K_M.gguf \
    --vae z-image-vae-BF16.gguf --sizes 1024x1024,2048x2048 --runs 3 --json
```

Every action exits 0 on success, 1 on a refusal or a runtime failure, 2 on
a usage error and 130 on an interrupt.

### image generate

`generate` loads the DiT, the text encoder and the VAE, encodes the prompt
once and samples each image in turn, at the seed plus the image's index.
Before anything loads, it checks from the file headers that the request
fits in memory. When it does not, `generate` refuses with
[`image request does not fit`](troubleshooting.md#image-request-does-not-fit).

To fit, `generate` runs the two halves of a guided step one at a time,
releases the text encoder after encoding and decodes in tiles. Last, it
loads the text encoder alone, encodes every prompt and reference, and
releases it before the DiT loads, which gives the same image.

The variant of the DiT sets the steps, guidance and size that the flags
leave out, and a Z-Image DiT of an unknown variant needs `--steps` and
`--guidance`. The latents equal those of the Python `sample` call with the
noise of the same seed.

Each family takes the text encoder its DiT was trained with and its own
VAE. A file of another model in either place is refused by name before
the weights load.

| Family | `--encoder` | `--vae` | Defaults |
|--------|-------------|---------|----------|
| Z-Image | Qwen3-4B | The FLUX.1 autoencoder | The variant's steps and guidance. |
| Qwen-Image 2.1 | Qwen3-VL-8B, its text GGUF | The Qwen-Image 2.1 autoencoder | 40 steps and guidance 1. Turbo: 8 steps and guidance 1. |
| Krea 2 | Qwen3-VL-4B-Instruct, its text GGUF | The Qwen-Image autoencoder | Turbo: 8 steps and guidance 1. |
| MOSS-Image | Qwen3.5-9B | The MOSS-Image autoencoder | 50 steps and guidance 3, with block 22 left out of the negative pass. Base: the same. |
| FLUX.3 klein | Qwen3-VL-4B-Instruct, its text GGUF | The FLUX.2 autoencoder | 16 steps and guidance 1. Base: 50 steps and guidance 3.5. |
| FLUX.2 klein | Qwen3-4B | The FLUX.2 autoencoder | 4 steps and guidance 1, which is the only guidance it takes. Base: 50 steps and guidance 4. |
| FLUX.2 klein 9B | Qwen3-8B | The FLUX.2 autoencoder | The same as FLUX.2 klein's. Its license allows non-commercial use only. |
| MiniMax-H3-Image | Qwen3-VL-32B-Instruct, its text GGUF | The MiniMax-H3-Image autoencoder | 6 steps at 2048x2048 and guidance 1, the only guidance it takes. Other steps need `--sigmas`. |

FLUX.3 klein Base shares the distilled model's architecture, encoder and
VAE, and gmlx tells the two apart by their tensors. The distilled model
runs any step count on its own schedule.

FLUX.2 klein Base and the distilled model are told apart the same way,
at both sizes. The distilled model refuses `--guidance` other than 1 before any file
loads, as BFL's command line does, and names Base as the checkpoint that
takes guidance.

Qwen-Image 2.1 Turbo shares the base model's architecture, encoder and VAE.
gmlx tells the two apart by their weights. Turbo samples on the eight sigmas
it was distilled to, and refuses any other step count, on the command
line, in a request and in a config's `defaults.steps`. A Qwen-Image 2.1 file
that matches neither, such as a fine-tune, samples as the base model, and
the load line names its variant as unknown.

Qwen-Image 2.1 encodes the prompt in the template of its reference
pipeline, so a prompt gives the same conditioning as it does there.

A guidance other than 1 runs the DiT twice in each step, on the prompt and on
the negative prompt. With no `--negative-prompt` it guides against the
empty prompt, which is encoded like any other prompt.

`--ref` passes reference images to edit from:

- Qwen-Image 2.1 (up to 10 references): Refer to them in order in the
  prompt. Each reference scales to roughly `--ref-size` pixels per side at
  its original aspect ratio (rounded to multiples of 32), preserving alpha.
  The text encoder reads them through `--encoder-mmproj` while the VAE
  encodes them. Output size comes from `--size`, `defaults.size`, or the
  variant default rather than the references.
- FLUX.3 klein (up to 10 references, no `--encoder-mmproj`): Scales a
  single reference to at most 2048x2048 pixels and pads sides to multiples
  of 16, or scales multiple references to at most 1024x1024 and crops sides
  to multiples of 16. Without `--size`, the output uses the prepared first
  reference clamped to 4096 pixels per side and 2048x2048 total pixels
  (cropped back for a single reference). `--ref-size` exits 2.
- MiniMax-H3-Image (up to 16 references, with `--encoder-mmproj`): The
  first image is the picture to edit, referred to in the prompt as Picture
  1, Picture 2 and so on. Matching ComfyUI's `MiniMax H3 Image
  Conditioning` node, each reference produces a VAE copy (short side scaled
  to 1024 to 2048) and a vision copy (short side 1024), sides rounded to
  multiples of 32 with alpha dropped. References outside 1:3 to 3:1 exit 2.
  Without `--size`, the output matches the first reference's VAE copy.
  `--ref-size` exits 2.
- FLUX.2 klein (up to 10 references, no `--encoder-mmproj`): Scales a
  single reference to at most 2024x2024 pixels, or multiple references to
  at most 1024x1024, then center-crops sides to multiples of 16. References
  need at least 64 pixels per side and aspect ratio within 8:1. Without
  `--size`, the output uses the prepared first reference clamped to the
  size limits without cropping back (for example, 8000x1000 produces
  4096x496). `--ref-size` exits 2.

Z-Image, Krea 2 and MOSS-Image do not support reference images and exit 2
if `--ref` is passed. The memory preflight includes all references and
rejects requests that do not fit before loading weights.

`--adapter` applies a LoRA safetensors file live alongside the quantized
DiT weights without merging. It accepts kohya, diffusers, PEFT and
OneTrainer key layouts, including MiniMax-H3-Image files using either
MiniMax names (`blocks.0.attn.qkv_proj`) or diffusers names
(`transformer_blocks.0.attn.to_q`, bare or under `transformer.`). Rank and
alpha in a diffusers PEFT header scale pairs the same way diffusers does,
including rank-stabilized LoRA (gmlx warns because ComfyUI ignores that
header and applies a different strength).

Append `:STRENGTH` after the path (defaults to 1, may be negative) and
repeat `--adapter` to stack adapters additively. Text encoder LoRA pairs
apply at the same strength. Unsupported formats (LoHa, LoKr, DoRA,
full-weight, Tucker LoCon), adapters for another model family, and files
whose keys match no DiT module are rejected from the header before any
model loads.

An adapter can also provide its trained schedule from the config entry, its
sidecar file, or gmlx's built-in table (see
[Adapter schedules](images.md#adapter-schedules)). Explicit `--sigmas`,
`--steps` and `--size` flags override the adapter schedule. Conflicting
adapter schedules or unreadable/mismatched sidecars exit 2.

Unless `--no-metadata` is set, saved PNGs embed a `gmlx` text chunk
recording the prompt, seed, steps, size, sampler, scheduler, guidance,
adapters (`sha256` and `rows_sha256`), references (`sha256` and size),
custom `sigmas`/`heads`, and gmlx version. When an image is cropped back
from a single-reference canvas, `canvas` and `crop` are recorded too.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | Required | DiT GGUF path, or an `image_models` config id (which supplies encoder, mmproj, VAE and adapters). |
| `--config FILE` | First default location | Config file to read the `image_models` entry for `MODEL` from. |
| `--variant NAME` | Auto-detected, or entry `variant` | Override DiT variant (such as `turbo`) when weights match no known variant. Unrecognized Krea 2 weights require `--variant turbo`. |
| `--encoder GGUF` | Required with a DiT GGUF | Text encoder GGUF for prompt encoding. |
| `--encoder-mmproj GGUF` | None | Vision tower mmproj GGUF for `--ref` images (required with `--ref` on Qwen-Image 2.1). |
| `--vae PATH` | Required with a DiT GGUF | VAE file (GGUF or safetensors) for decoding. |
| `--prompt TEXT` | Required, or `--prompt-file` | Generation prompt. |
| `--prompt-file FILE` | None | Read the prompt from a text file. |
| `--negative-prompt TEXT` | Empty | Negative prompt when `--guidance` is above 1 (unused at guidance 1). |
| `--upsampler GGUF` | Entry `upsampler` | Chat model (GGUF or `models` id) for [prompt upsampling](images.md#prompt-upsampling). |
| `--no-upsample` | Off | Send the prompt as typed without upsampling. |
| `--upsample-prompt FILE` | Entry `upsample_prompt` | System prompt file for the upsampler. Qwen-Image 2.1 requires a downloaded file, and MiniMax-H3-Image uses `prompt/manifest.json`. |
| `--upsampler-mmproj GGUF` | Upsampler entry `mmproj` | Vision tower for `--upsampler` when editing with `--ref` on MiniMax-H3-Image. |
| `--size WxH` | First set of: init image, first `--ref`, `defaults.size`, LoRA [schedule](images.md#adapter-schedules), or variant default | Width and height, multiples of 32 on Qwen-Image 2.1 and MiniMax-H3-Image and 16 on other families. Invalid sizes exit 2. |
| `--steps N` | Variant default | Run N steps on the variant schedule, overriding any adapter schedule. |
| `--sigmas LIST` | Adapter [schedule](images.md#adapter-schedules) or variant default | Explicit noise levels such as `1,12/13,0` (one step between adjacent values). On MiniMax-H3-Image, step i reads step head i. |
| `--save-adapter-schedule` | Off | Write `--sigmas` and `--size` to `<adapter>.gmlx.json` for a single `--adapter`, then generate. Exits 2 if the folder is not writable. |
| `--seed N` | Random (printed) | Seed for the first image. |
| `--guidance CFG` | Variant default | Classifier-free guidance scale (1 disables guidance). |
| `--sampler NAME` | `euler` | Sampler: `euler` or `uni_pc_bh2`. |
| `--init-image PATH` | None | Starting image for img2img, resized to `--size`. |
| `--mask PATH` | None | Inpainting mask (modifies white pixels). Requires `--init-image`. |
| `--strength F` | `0.6` (`1` with `--mask`) | Denoising strength for img2img, 0.01 to 1. |
| `--ref PATH` | None | Reference image for Qwen-Image 2.1, FLUX.2 klein, FLUX.3 klein and MiniMax-H3-Image. Repeat in prompt order. |
| `--ref-size N` | `1024` | Target side length (256 to 1024) for Qwen-Image 2.1 `--ref` images. Requires `--ref`. |
| `--count N` | `1` | Number of images to generate. |
| `--output PATH` | `./gmlx-<time>-<seed>.<ext>` | Output file, folder, or template using `{seed}` and `{index}`. |
| `--format png/jpeg/webp` | Inferred from `--output`, or `png` | Output image format. |
| `--quality N` | `90` | JPEG/WebP quality, 1 to 100. |
| `--no-metadata` | Off | Omit the `gmlx` PNG text chunk. |
| `--background opaque/transparent` | `opaque` | `transparent` writes Qwen-Image 2.1's alpha channel to PNG or WebP. Exits 2 with JPEG or unsupported models. |
| `--save-latent PATH` | None | Also save final latents and seeds to an `.npz` file. |
| `--adapter PATH[:STRENGTH]` | None | Apply a LoRA safetensors file (default strength 1). Repeat to stack adapters. |
| `--int8 {off,attention,linears,all}` | Entry `defaults.int8`, or `off` | Run MiniMax-H3-Image attention, linears, or both in int8 on M5 or newer (works with `--adapter`). Lossy, and `linears`/`all` use more memory. |
| `--encoder-release auto/always/never` | `auto` | Release the text encoder after encoding when memory planning needs it (`auto`), always, or never (`never` exits 2 if required). |
| `--json` | Off | Print JSON metadata on stdout and progress on stderr. |

With several images, a `--output` file gains `-<seed>` before its
extension.

`--ref` takes up to 10 images, and up to 16 on MiniMax-H3-Image.

Under a `--ref-size` of 320, a reference that is not square can come out
under the 256 x 256 pixels the text encoder takes. The command then exits 2
and names the `--ref-size` that image needs.

### image bench

`bench` loads the model once and, for each size, runs `--warmup` images
untimed and then `--runs` timed ones. Each run starts with empty
conditioning caches and times the prompt encoding, with the reference
images of an edit, every step, the decode and the whole image, with the
peak of MLX memory. The summary gives the load time of each part, the
first step apart from the median and mean of the rest, and the medians of
the other phases.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | Required | DiT GGUF path, or an `image_models` config id. |
| `--config FILE` | First default location | Config file to read the `image_models` entry for `MODEL` from. |
| `--variant NAME` | Auto-detected, or entry `variant` | Override DiT variant (such as `turbo`) when weights match no known variant. Unrecognized Krea 2 weights require `--variant turbo`. |
| `--encoder GGUF` | Required with a DiT GGUF | Text encoder GGUF for prompt encoding. |
| `--vae PATH` | Required with a DiT GGUF | VAE file for decoding. |
| `--adapter PATH[:STRENGTH]` | None | Benchmark with this LoRA applied (repeat to stack adapters). |
| `--int8 {off,attention,linears,all}` | Entry `defaults.int8`, or `off` | Benchmark the DiT at this int8 setting. |
| `--prompt TEXT` | Fixed bench prompt | Prompt to encode. |
| `--ref PATH` | None | Benchmark an edit with reference images (repeat for multiple). FLUX.2 klein and FLUX.3 klein only, without `--via-steps`. |
| `--sizes LIST` | Entry `defaults.size`, variant default, or edit reference size | Comma-separated sizes to benchmark, such as `1024x1024,2048x2048`. |
| `--steps N` | The variant's | Sample for N steps. |
| `--guidance CFG` | The variant's | Set classifier-free guidance. |
| `--sampler NAME` | `euler` | Sample with `euler` or `uni_pc_bh2`. |
| `--runs N` | `2` | Time N runs per size. |
| `--warmup N` | `1` | Run N untimed images per size first. |
| `--seed N` | `0` | Seed every run. |
| `--label TEXT` | None | Record this label with the results. |
| `--via-steps` | Off | Run each step through the [image step routes](internals/image-steps.md) on a loopback port of this process. Not with `--adapter`. |
| `--json` | Off | Print one JSON record per size on stdout, and the summaries on stderr. |
| `--json-out FILE` | None | Write one JSON record per size to this file. |

A record has schema `gmlx.image.bench/1`. It holds the gmlx and MLX
versions, the machine's chip, memory and OS, the model's files with their
sizes, the settings, every run, the summary, and the transport, which is
`direct` for a run in the same process.

With `--via-steps` the transport is `steps`, and the record holds the
fields that [Timing the step routes](internals/image-steps.md#timing-the-step-routes)
describes.

### image pack-vae

`pack-vae` copies the tensors of a safetensors VAE into a GGUF under their
official names, in torch layout and their source dtype, so the file is
lossless and other GGUF readers can use it. It then reads the GGUF back
and compares every tensor bit for bit before the file replaces `--out`.

`pack-vae` supports each image family's VAE:

- FLUX.1 autoencoder for `z_image`
- Qwen-Image 2.1 autoencoder for `qwen_image21` (F32)
- Qwen-Image autoencoder for `krea2` (BF16)
- MOSS-Image autoencoder for `moss_image` (F32)
- FLUX.2 autoencoder for `flux3_klein`, `flux2_klein` and `flux2_klein_9b`
  (BFL's BF16 `flux2-klein-4B` file with config, Comfy-Org's F32
  `flux2-vae.safetensors`, or BFL's `ae.safetensors`)

The family is inferred from tensor names and shapes. A FLUX.2 autoencoder
packed without `--family` is labeled `flux3_klein` and works across all
klein families regardless of label. Files that match no supported VAE (or a
different family than `--family`, such as a video VAE) are rejected.

Qwen-Image 2.1 VAEs may omit unused `time_conv` tensors. Any `time_conv`
outside the official temporal downsample positions, or a `--source-config`
whose `temperal_downsample`, `latents_mean` or `latents_std` diverges from
the official config, is rejected.

A VAE config names its Autoencoder class in `_class_name`, as diffusers
writes it. A `config.json` beside `SRC` that is not one, such as the
pipeline config beside BFL's `ae.safetensors`, is left out with a note,
and a `--source-config` that is not one is refused.

| Flag | Default | Meaning |
|------|---------|---------|
| `SRC`, positional | Required | Pack this safetensors VAE. |
| `--out FILE.gguf` | Required | Write the GGUF here. |
| `--dtype f32/f16/bf16` | The source dtype | Store every tensor in this dtype. A narrower dtype is not lossless, and the file records that. |
| `--family NAME` | The family the file fills, `flux3_klein` for the FLUX.2 autoencoder | Pack the VAE of this image family, such as `z-image`, `qwen-image-2.1`, `krea-2`, `flux-3-klein` or `flux-2-klein`. |
| `--source-repo ID` | `unknown` | Record this repository as the source. |
| `--source-revision REV` | `unknown` | Record this revision of the source repository. |
| `--source-config FILE` | `config.json` beside `SRC`, when it is a VAE config | Record this VAE config. |
| `--force` | Off | Replace `--out` when it exists. |
| `--json` | Off | Print a JSON record of the packed file. |

## gmlx video

`gmlx video` makes short clips with sound from a text prompt, on
MiniMax-H3, as [Video generation](video.md) introduces. Its actions
follow.

- `pull` fetches a recipe's files, or finds them in your model folders,
  and adds the model to your config.
- `generate` writes an MP4 from a prompt.
- `bench` times the steps at a few clip shapes and takes their peak
  memory.

```sh
gmlx video pull h3
gmlx video generate h3 --prompt "a red bicycle rolls down a wet street, rain on the roofs" --output bicycle.mp4
gmlx video generate h3 --prompt "waves on a pebble beach" --seconds 10 --size 768x768 --seed 1
gmlx video generate h3 --prompt "the fox turns and runs into the snow" --first-frame fox.png --output fox.mp4
```

Every action exits 0 on success, 1 on a refusal or a runtime failure, 2 on
a usage error and 130 on an interrupt.

### video pull

`pull` lists each file of the recipe, where it found it or where it will
download it, the total to download and the licenses, then asks before it
downloads. A file already in a `model_dirs` folder is used where it is,
unless it is a larger copy that keeps every clip out of this Mac's memory,
such as a Q8_0 text encoder on a 32 GB Mac. `pull` then uses another
copy it finds that fits, or downloads the recipe's file.
An interrupted download resumes on the next pull. The recipe is then
added under `video_models:` in the config, with the recipe's name as its
id, or `h3-2` when another entry has that id.

| Recipe | Steps | Meaning |
|--------|-------|---------|
| `h3` | 8 | MiniMax-H3 with lightx2v's Turbo 8-step [LoRA](video.md#licenses). The default. |
| `h3-fast` | 4 | The Turbo 4-step [LoRA](video.md#licenses): faster, with softer motion. |
| `h3-base` | 20 | The base model at video shift 12, with no LoRA. |
| `fasth3` | 8 | FastVideo's FastH3 at video shift 10, with video sparse attention and no LoRA. Needs an M5 or newer. See [FastH3](video.md#fasth3). |

| Flag | Default | Meaning |
|------|---------|---------|
| `RECIPE`, positional | Required | Pull this recipe. |
| `--config FILE` | The first default location | Add the entry to this config, and search its `model_dirs`. |
| `--dir DIR` | The first `model_dirs` folder | Download into this folder. With a config, it must lie inside a `model_dirs` folder. |
| `--yes`, `-y` | Off | Download without asking. |
| `--force` | Off | Download even when the free disk space looks too small, or this Mac's chip or memory does not run the model. |
| `--dry-run` | Off | Print what the pull finds and would download, and stop. |
| `--json` | Off | Print the plan as JSON on stdout. |

### video generate

`generate` encodes the prompt, samples the clip with the DiT, decodes the
sound and the frames, and writes the MP4 through ffmpeg. Only one model is
in memory at a time.

The MP4 needs ffmpeg with the `h264_videotoolbox` encoder, which
Homebrew's build has:

```sh
brew install ffmpeg
```

Without ffmpeg, pass `--frames-dir` to get PNG frames and `audio.wav`.

Clips have `17k + 5` frames, so `--seconds` rounds up (see
[Clip length, size and memory](video.md#clip-length-size-and-memory)). Step
count and flow shift come from the config entry, or from the DiT variant.

`--first-frame` and `--last-frame` anchor the start or end of a clip to an
image (also read by the prompt). `--guide` anchors an image or a video with
audio at a frame, and `--guide-audio` anchors audio alone. ffmpeg reads
guide videos and audio, plus images when installed. `FRAME` defaults to `0`,
negative frames count from the end, and only an integer after the last `@`
is parsed as a frame index. Guide videos keep the frame counts described in
[Keyframes and guides](video.md#keyframes-and-guides) and must fit within
the clip starting at `FRAME`. Anchors are encoded one VAE at a time after
the text encoder is released.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | Required | `video_models` config id, or a DiT GGUF path. |
| `--config FILE` | First default location | Config file to read the `video_models` entry for `MODEL` from. |
| `--variant NAME` | Entry `variant`, or auto-detected | Override DiT variant (such as `fl2va-turbo4` for an unrecognized merged Turbo file). |
| `--int8 {off,attention,linears,all}` | Entry default, or `off` | Run parts of the DiT in int8 on M5 or newer. Lossy. See [Faster clips with int8](video.md#faster-clips-with-int8). |
| `--prompt TEXT` | Required, or `--prompt-file` | Generation prompt. |
| `--prompt-file FILE` | None | Read the prompt from a text file. |
| `--seconds S` | Entry default, or `5` | Target clip duration in seconds, rounded up to whole frames. |
| `--frames N` | None | Exact frame count (`17k + 5`, from 5 to 362). |
| `--size WxH` | Entry default, or `1344x768` | Output width and height in multiples of 32. |
| `--steps N` | Entry or variant default | Denoising steps. |
| `--seed N` | Random (printed) | Noise seed (integer under 2^64). |
| `--shift S` | Entry or variant default | Video flow shift. |
| `--adapter PATH[:STRENGTH]` | Entry adapters | Apply a LoRA safetensors file after the entry's adapters (repeat to stack). |
| `--first-frame IMAGE` | None | Starting frame image, stretched to the canvas. |
| `--last-frame IMAGE` | None | Ending frame image, center-cropped to the canvas aspect ratio. |
| `--guide PATH[@FRAME]` | None | Anchor an image or video (with audio) at `FRAME`, center-cropped to canvas aspect. Repeat for more. |
| `--guide-audio AUDIO[@FRAME]` | None | Anchor an audio file at `FRAME`, trimmed to clip length. Repeat for more. |
| `--guide-no-audio` | Off | Ignore audio tracks on `--guide` videos. |
| `--output PATH` | `./gmlx-<time>-<seed>.mp4` (omitted if only `--frames-dir` is set) | Output MP4 path (replaces existing file). |
| `--frames-dir DIR` | None | Write PNG frames and `audio.wav` to this folder (replacing any earlier clip). Alone, requires ffmpeg only for guide videos or audio. |
| `--preview [TAEH3]` | Off | Decode with the TAEH3 preview decoder (using the entry's file or the specified path). |
| `--save-latent PATH` | None | Also save final latents to an `.npz` file. |
| `--encoder GGUF` | Entry default | Text encoder GGUF for prompt encoding. |
| `--mmproj GGUF` | Entry `encoder_mmproj` | Vision tower for `--first-frame` and `--last-frame` (required with keyframes when `MODEL` is a DiT path). |
| `--upsampler GGUF` | Entry `upsampler` | Chat model (GGUF or `models` id) for [prompt upsampling](video.md#prompt-upsampling). |
| `--no-upsample` | Off | Send the prompt as typed without upsampling. |
| `--upsample-prompt FILE` | Entry `upsample_prompt` | Custom prompt guide file for the upsampler. |
| `--vae PATH` | Entry default | Video VAE for frame decoding and keyframe/guide encoding (required with `--preview` when using image or video anchors). |
| `--audio-vae PATH` | Entry default | Audio VAE for audio decoding and guide encoding. |
| `--json` | Off | Print a JSON record of the run on stdout. |

### video bench

`bench` runs what `generate` runs at a few clip shapes, loading each model
once. It prints the step time and the seconds of each phase for each
shape, and the peak memory of each phase beside what gmlx planned for it.

```sh
gmlx video bench h3
gmlx video bench h3 --shapes 768x768x124 --steps 2 --json-out bench.jsonl
```

Each shape gets a JSON record of schema `gmlx.video.bench/1`. It holds:

- the time of every step, with the first apart from the median and mean
  of the rest
- `summary.phases_s`, the seconds of the encode, the denoise, the audio
  decode, the video decode and the mux into an MP4, without the model
  loads, which `load_s` holds
- the peak memory of the encode, the denoise, the audio decode and the
  video decode, each with its model's load, and `predicted`, the memory
  plan of each phase beside them

The bench writes each MP4 to a temporary folder and deletes it. Without
ffmpeg it skips the mux and records its time as `null`. With
`--no-decode`, the record has no audio, decode or mux times.

A shape that does not fit in memory stops the bench before anything
loads. Drop it from `--shapes`, or set `GMLX_OVERCOMMIT=1` to measure it
anyway. A refusal that points to the text encoder or the prompt holds at
every shape, so dropping shapes does not help. When a shape fails, the
shapes that ran still get their records, each with an `error` field.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | Required | `video_models` config id, or a DiT GGUF path. |
| `--config FILE` | First default location | Config file to read the `video_models` entry for `MODEL` from. |
| `--variant NAME` | Entry `variant`, or auto-detected | Override DiT variant. |
| `--int8 {off,attention,linears,all}` | Entry default, or `off` | Benchmark the DiT at this int8 setting. |
| `--shapes LIST` | `512x512x22,768x768x124,1344x768x124` | Comma-separated `WxHxF` shapes to benchmark. |
| `--steps N` | `3` | Denoising steps per shape. |
| `--seed N` | `0` | Noise seed for each shape. |
| `--shift S` | Entry or variant default | Video flow shift. |
| `--adapter PATH[:STRENGTH]` | The entry's | Apply this LoRA after the entry's. Repeat the flag to stack adapters. |
| `--prompt TEXT` | A fixed bench prompt | Encode this prompt. |
| `--no-decode` | Off | Skip the sound and frame decodes and the mux, so no VAE loads. |
| `--encoder GGUF` | The entry's | Encode the prompt with this text encoder. |
| `--vae PATH` | The entry's | Decode the frames with this video VAE. |
| `--audio-vae PATH` | The entry's | Decode the sound with this audio VAE. |
| `--label TEXT` | None | Record this label with the results. |
| `--json` | Off | Print one JSON record per shape on stdout. |
| `--json-out FILE` | None | Write one JSON record per shape to this file. |
