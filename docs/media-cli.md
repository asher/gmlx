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

`--ref` gives Qwen-Image 2.1 a reference image to edit from. Repeat the
flag for several, up to 10, and the prompt can name them in that order, as
the first picture and the second. Each reference is resized to about
`--ref-size` pixels on a side at its own aspect ratio, with each side a
multiple of 32, and a reference keeps its alpha channel. The text encoder
reads the references through its vision tower, which `--encoder-mmproj`
loads from the encoder's mmproj GGUF, and the VAE encodes them. `--size`
sets the size of the output, which defaults to the entry's `defaults.size`
or the variant's, and not to a reference's. The fit check counts the
references, and a request that does not fit is refused before any model
loads. Z-Image, Krea 2 and MOSS-Image take no reference images, and
`--ref` exits 2 on them.

`--ref` gives FLUX.3 klein up to 10 reference images too. Its text encoder
reads the prompt alone, so it needs no `--encoder-mmproj`, and the VAE
encodes the references for the DiT. A single reference is scaled down to
at most the area of 2048x2048 pixels and padded out to sides that are
multiples of 16. Of several, each is scaled down to at most the area of
1024x1024 and cropped to sides that are multiples of 16. Without `--size`
the output has the first reference's size as prepared, scaled into 4096
pixels a side and 2048x2048 pixels at its shape when it is past them, and
the output of a single reference is cropped back to the scaled image.
FLUX.3 klein sizes its references by this rule, and `--ref-size` exits 2
on it.

`--ref` gives MiniMax-H3-Image up to 16 reference images, the first the
picture to edit, and the prompt names them as Picture 1, Picture 2 and so
on. Each reference has two copies, as ComfyUI's MiniMax H3 Image
Conditioning node makes them: the VAE's, its short side scaled into 1024
to 2048 pixels, and the vision tower's, its short side scaled to 1024,
each side a multiple of 32, and an alpha channel is dropped. The text
encoder reads the vision copies through its vision tower, which
`--encoder-mmproj` loads (`gmlx pull minimax-h3-image` fetches it), and
the VAE encodes the VAE copies. A reference outside 1:3 to 3:1 exits 2.
Without `--size` the output has the first reference's VAE copy's size.
MiniMax-H3-Image sizes its references by this rule, and `--ref-size`
exits 2 on it.

`--ref` gives FLUX.2 klein up to 10 reference images as well, read as
FLUX.3 klein reads them, with no `--encoder-mmproj`. A single reference is
scaled down to at most the area of 2024x2024 pixels, and each of several
to at most the area of 1024x1024. Each is then cropped to sides that are
multiples of 16, around the center. A reference needs sides of at least 64
pixels, and neither side more than 8 times the other. Without `--size` the
output has the first reference's size as prepared, scaled into the same
limits, and it is not cropped back, so an 8000x1000 reference, prepared at
5712x704, gives a 4096x496 output. `--ref-size` exits 2 on FLUX.2 klein
too.

`--adapter` applies a LoRA safetensors file to the DiT, live beside the
quantized weights, so the file is read once and nothing is merged. The
kohya, diffusers, PEFT and OneTrainer key spellings are read. A
MiniMax-H3-Image file may name MiniMax's modules, such as
`blocks.0.attn.qkv_proj`, or diffusers' modules, such as
`transformer_blocks.0.attn.to_q`, bare or under `transformer.`. The rank and
alpha in a diffusers file's PEFT header scale each pair as the diffusers
loader scales it, rank-stabilized LoRA included. ComfyUI does not read that
header, so such a file runs at another strength there, and gmlx warns of
it. The strength follows the path after a colon and defaults to 1, and it
may be negative. Repeat the flag to stack adapters, whose deltas add. A
LoHa, LoKr, DoRA, full-weight or Tucker LoCon file is refused by name from
its header, before any model loads. So is a file for another model family or one with keys
that match no module of the DiT, which its GGUF header names. An adapter's
text encoder pairs are applied to the text encoder at the same strength.

An adapter can bring the schedule it was trained on, from its entry in the
config, its sidecar or gmlx's table of known adapters, as
[Adapter schedules](images.md#adapter-schedules) describes. The command
then prints a line that names the adapter and what it sets.
`--sigmas`, `--steps` and `--size` win over it. Adapters that set
different values exit 2 and name the flag that chooses, as does a sidecar
that does not read or was written for another file.

A PNG holds a text chunk keyed `gmlx` with the prompt, seed, steps, size,
sampler, scheduler, guidance, adapters, file names and gmlx version, unless
`--no-metadata` is set, with the `sigmas` and `heads` of a schedule
other than the model's. Each adapter is recorded with its file name, its
strength, the `sha256` of the file, and `rows_sha256`, a digest of the
LoRA pairs gmlx applied and the layers it applied them to. Each reference
is recorded with its file name, the size it ran at and the `sha256` of the
file. The size is that of the image written. An image cropped back from the
canvas of one reference also records `canvas`, the size it was sampled at,
and `crop`, the left, top, right and bottom of the image in it.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | Required | Sample with this DiT GGUF, or with the `image_models` entry of this id, which supplies the encoder, mmproj, VAE and adapters. |
| `--config FILE` | The first default location | Read the `image_models` entry that `MODEL` names from this config. |
| `--variant NAME` | From the weights, or the entry's `variant` | Run the DiT as this variant, such as `turbo`, when its weights match no known variant. A Krea 2 file of unknown weights needs `--variant turbo`. |
| `--encoder GGUF` | Required with a DiT GGUF | Encode the prompt with this text encoder. |
| `--encoder-mmproj GGUF` | None | Read the `--ref` images with this mmproj GGUF of the text encoder. Qwen-Image 2.1 needs it with `--ref`, and it is not loaded without it. |
| `--vae PATH` | Required with a DiT GGUF | Decode with this VAE, a GGUF or safetensors file. |
| `--prompt TEXT` | Required, or `--prompt-file` | Generate from this prompt. |
| `--prompt-file FILE` | None | Read the prompt from this file. |
| `--negative-prompt TEXT` | Empty | Guide away from this prompt, or from the empty prompt without it. It is unused when `--guidance` is 1. |
| `--upsampler GGUF` | The entry's `upsampler` | Rewrite the prompt with this chat model, a GGUF or a `models` id, as [Prompt upsampling](images.md#prompt-upsampling) describes. |
| `--no-upsample` | Off | Run the prompt as typed, without the upsampler. |
| `--upsample-prompt FILE` | The entry's `upsample_prompt` | Take the upsampler's system prompt from this file. Qwen-Image 2.1 ships none and needs one; MiniMax-H3-Image reads MiniMax's `prompt/manifest.json`. |
| `--upsampler-mmproj GGUF` | The `mmproj` of the upsampler's `models` entry | Read the `--ref` images with this vision tower of `--upsampler`. MiniMax-H3-Image's upsampler sees the references, and needs it with `--ref`. |
| `--size WxH` | The init image's, else the first `--ref`'s, as above, else `defaults.size`, else a LoRA's [schedule](images.md#adapter-schedules), else the variant's | Set the width and height, each a multiple of 32 on Qwen-Image 2.1 and MiniMax-H3-Image and of 16 on the others. Another size exits 2 and names the multiple. |
| `--steps N` | The variant's | Sample for N steps on the variant's schedule, in place of an adapter's. |
| `--sigmas LIST` | An adapter's [schedule](images.md#adapter-schedules), else the variant's | Sample on these noise levels, such as `1,12/13,0`, one step between each two. On MiniMax-H3-Image step i reads step head i. |
| `--save-adapter-schedule` | Off | Write `--sigmas` and `--size` to the sidecar of the one `--adapter` file, `<file>.gmlx.json`, then generate. Exits 2 when the folder is not writable. |
| `--seed N` | Random, and printed | Seed the first image. |
| `--guidance CFG` | The variant's | Set classifier-free guidance. 1 turns it off. |
| `--sampler NAME` | `euler` | Sample with `euler` or `uni_pc_bh2`. |
| `--init-image PATH` | None | Start from this image, resized to `--size` (img2img). |
| `--mask PATH` | None | Change only where this mask is white (inpainting). It needs `--init-image`. |
| `--strength F` | `0.6`, or `1` with `--mask` | Set how far img2img moves from the init image, from 0.01 to 1. |
| `--ref PATH` | None | Edit from this reference image, on Qwen-Image 2.1, FLUX.2 klein, FLUX.3 klein and MiniMax-H3-Image. Repeat it for each image, in the prompt's order. |
| `--ref-size N` | `1024` | On Qwen-Image 2.1, resize each reference to about N x N pixels at its own aspect ratio, from 256 to 1024. It needs `--ref`. |
| `--count N` | `1` | Generate N images. |
| `--output PATH` | `./gmlx-<time>-<seed>.<ext>` | Write to this file, directory or template with `{seed}` and `{index}`. |
| `--format png/jpeg/webp` | From `--output`, else `png` | Encode the images in this format. |
| `--quality N` | `90` | Set the jpeg and webp quality, from 1 to 100. |
| `--no-metadata` | Off | Leave out the PNG text chunk. |
| `--background opaque/transparent` | `opaque` | `transparent` writes the alpha channel that Qwen-Image 2.1 decodes, as a png or a webp. It exits 2 with jpeg, and on a model that decodes no alpha channel. |
| `--save-latent PATH` | None | Also write the final latents and seeds to this `.npz` file. |
| `--adapter PATH[:STRENGTH]` | None | Apply this LoRA safetensors file at this strength, 1 when left out. Repeat the flag to stack adapters. |
| `--int8 {off,attention,linears,all}` | The entry's `defaults.int8`, else `off` | Run the DiT's attention, its linears or both in int8 on an M5 or newer, for MiniMax-H3-Image, with any `--adapter`. Lossy; `linears` and `all` hold more memory. |
| `--encoder-release auto/always/never` | `auto` | Release the text encoder after encoding when the memory plan needs it, always, or never. `never` exits 2 when the plan needs it. |
| `--json` | Off | Print a JSON record on stdout, and progress on stderr. |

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
| `MODEL`, positional | Required | Time this DiT GGUF, or the `image_models` entry of this id. |
| `--config FILE` | The first default location | Read the `image_models` entry that `MODEL` names from this config. |
| `--variant NAME` | From the weights, or the entry's `variant` | Run the DiT as this variant, such as `turbo`, when its weights match no known variant. A Krea 2 file of unknown weights needs `--variant turbo`. |
| `--encoder GGUF` | Required with a DiT GGUF | Encode the prompt with this text encoder. |
| `--vae PATH` | Required with a DiT GGUF | Decode with this VAE. |
| `--adapter PATH[:STRENGTH]` | None | Time with this LoRA safetensors file applied, as in `generate`. Repeat the flag to stack adapters. |
| `--int8 {off,attention,linears,all}` | The entry's `defaults.int8`, else `off` | Time the DiT at this int8 setting, as in `generate`. |
| `--prompt TEXT` | A fixed bench prompt | Generate from this prompt. |
| `--ref PATH` | None | Time an edit from this reference image, as in `generate`. Repeat the flag for several. FLUX.2 klein and FLUX.3 klein only, without `--via-steps`. |
| `--sizes LIST` | The entry's `defaults.size`, else the variant's size, or the size the references give an edit | Time each of these comma-separated sizes, such as `1024x1024,2048x2048`. |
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

It packs the VAE of each image family: the FLUX.1 autoencoder for
`z_image`, the Qwen-Image 2.1 autoencoder for `qwen_image21`, whose
official file is F32 and stays F32, the Qwen-Image autoencoder for
`krea2`, whose file is BF16, the MOSS-Image autoencoder for `moss_image`,
whose file is F32, and the FLUX.2 autoencoder for `flux3_klein`,
`flux2_klein` and `flux2_klein_9b`. BFL's FLUX.2 klein 4B file of that
autoencoder is BF16 with its config, and the Comfy-Org
`flux2-vae.safetensors` is F32 and needs no config. It packs from that
layout or from the original one of BFL's `ae.safetensors`. The family
follows from the tensor names and shapes. A pack of the FLUX.2
autoencoder without `--family` is labeled `flux3_klein`, and a pack of it
serves every klein family whichever one it names. A file that fills none
of them is refused with what it holds, for example another family's VAE
under `--family`, or a video VAE of the same layout.

A Qwen-Image 2.1 file may leave out its `time_conv` tensors, which one
image never reads. The places where the video layout halves time come
from the official config, so a `time_conv` tensor anywhere else is
refused by name. So is a `--source-config` whose `temperal_downsample`,
`latents_mean` or `latents_std` differs from the official one.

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

A clip has 17 k + 5 frames, so `--seconds` rounds up, as
[Clip length, size and memory](video.md#clip-length-size-and-memory)
shows. The step count and the shift come from the entry, else from the
DiT's variant.

`--first-frame` and `--last-frame` start or end the clip at an image,
which the prompt also reads. `--guide` anchors an image, or a video with
its sound, at a frame, and `--guide-audio` anchors a sound alone. ffmpeg
reads guide videos and sounds, and the images too when it is installed.
FRAME is `0` when none is given, a negative frame counts from the end,
and only an integer after the last `@` is a frame. A guide video keeps
the frames that [Keyframes and guides](video.md#keyframes-and-guides)
gives, counted from its start, and they must fit in the clip from FRAME.
The anchors are encoded after the text encoder is released, one VAE at a
time.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | Required | Generate with the `video_models` entry of this id, or this DiT GGUF. |
| `--config FILE` | The first default location | Read the `video_models` entry that `MODEL` names from this config. |
| `--variant NAME` | The entry's `variant`, else from the weights | Run the DiT as this variant, such as `fl2va-turbo4` for a merged Turbo file gmlx does not know. |
| `--int8 {off,attention,linears,all}` | The entry's, else `off` | Run parts of the DiT in int8, as [Faster clips with int8](video.md#faster-clips-with-int8) says. Lossy, on an M5 or newer. |
| `--prompt TEXT` | Required, or `--prompt-file` | Generate from this prompt. |
| `--prompt-file FILE` | None | Read the prompt from this file. |
| `--seconds S` | The entry's, else `5` | Make a clip this long, rounded up to whole frames as above. |
| `--frames N` | None | Make a clip of exactly N frames, 17 k + 5 from 5 to 362. |
| `--size WxH` | The entry's, else `1344x768` | Set the width and height, multiples of 32. |
| `--steps N` | The entry's, else the variant's | Sample for N steps. |
| `--seed N` | Random, and printed | Seed the noise with an integer under 2^64. |
| `--shift S` | The entry's, else the variant's | Set the video flow shift. |
| `--adapter PATH[:STRENGTH]` | The entry's | Apply this LoRA safetensors file after the entry's. Repeat the flag to stack adapters. |
| `--first-frame IMAGE` | None | Start the clip at this image, stretched to the canvas. |
| `--last-frame IMAGE` | None | End the clip at this image, cropped about its center to the canvas's aspect. |
| `--guide PATH[@FRAME]` | None | Anchor this image, or this video with its sound, at FRAME, cropped about its center to the canvas's aspect. Repeat the flag for more. |
| `--guide-audio AUDIO[@FRAME]` | None | Anchor the sound of this file at FRAME, cut to the clip's sound from there. Repeat the flag for more. |
| `--guide-no-audio` | Off | Anchor `--guide` videos without their sound. |
| `--output PATH` | `./gmlx-<time>-<seed>.mp4`, or none with `--frames-dir` alone | Write the MP4 here. An existing file is replaced. |
| `--frames-dir DIR` | None | Write PNG frames and `audio.wav` here, in place of an earlier clip's, after a run writing there ends. Alone, it needs ffmpeg only for a guide video or sound. |
| `--preview [TAEH3]` | Off | Decode with TAEH3, the small preview decoder: the entry's file, or this one. |
| `--save-latent PATH` | None | Also write the final latents to this `.npz` file. |
| `--encoder GGUF` | The entry's | Encode the prompt with this text encoder. |
| `--mmproj GGUF` | The entry's `encoder_mmproj` | Read `--first-frame` and `--last-frame` with this vision tower of the text encoder. Required with them when `MODEL` is a DiT GGUF. |
| `--upsampler GGUF` | The entry's `upsampler` | Rewrite the prompt with this chat model, a GGUF or a `models` id, as [Prompt upsampling](video.md#prompt-upsampling) describes. |
| `--no-upsample` | Off | Run the prompt as typed, without the upsampler. |
| `--upsample-prompt FILE` | The entry's `upsample_prompt` | The upsampler reads this prompt guide in place of the entry's. |
| `--vae PATH` | The entry's | Decode the frames with this video VAE, and encode the keyframes and guides. Required with `--preview` and a keyframe or a guide image or video. |
| `--audio-vae PATH` | The entry's | Decode the sound with this audio VAE, and encode the guides' sound. |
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
| `MODEL`, positional | Required | Bench the `video_models` entry of this id, or this DiT GGUF. |
| `--config FILE` | The first default location | Read the `video_models` entry that `MODEL` names from this config. |
| `--variant NAME` | The entry's `variant`, else from the weights | Run the DiT as this variant. |
| `--int8 {off,attention,linears,all}` | The entry's, else `off` | Run the DiT at this int8 setting, as `generate` does. |
| `--shapes LIST` | `512x512x22,768x768x124,1344x768x124` | Bench these shapes, each `WxHxF` with F frames. |
| `--steps N` | `3` | Sample each shape for N steps. |
| `--seed N` | `0` | Seed every shape. |
| `--shift S` | The entry's, else the variant's | Set the video flow shift. |
| `--adapter PATH[:STRENGTH]` | The entry's | Apply this LoRA after the entry's. Repeat the flag to stack adapters. |
| `--prompt TEXT` | A fixed bench prompt | Encode this prompt. |
| `--no-decode` | Off | Skip the sound and frame decodes and the mux, so no VAE loads. |
| `--encoder GGUF` | The entry's | Encode the prompt with this text encoder. |
| `--vae PATH` | The entry's | Decode the frames with this video VAE. |
| `--audio-vae PATH` | The entry's | Decode the sound with this audio VAE. |
| `--label TEXT` | None | Record this label with the results. |
| `--json` | Off | Print one JSON record per shape on stdout. |
| `--json-out FILE` | None | Write one JSON record per shape to this file. |
