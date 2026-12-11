# Image API

`gmlx serve` answers the OpenAI image routes with the image models of its
configuration. This page lists the routes, the fields a request takes and
the errors it can get. [Call it from an app](images.md#call-it-from-an-app)
shows a first request:

```sh
curl -s localhost:8080/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model": "z-image-turbo", "prompt": "a lighthouse at dusk", "seed": 1}' \
  | jq -r '.data[0].b64_json' | base64 -d > lighthouse.png
```

- [Routes](#routes)
- [Request fields](#request-fields)
- [Edits and variations](#edits-and-variations)
- [URL responses](#url-responses)
- [Streaming](#streaming)
- [Errors](#errors)

## Routes

| Route | Body | Makes |
|-------|------|-------|
| `POST /v1/images/generations` | JSON | Images from a prompt |
| `POST /v1/images/edits` | Multipart form or JSON | Images from a prompt and one or more images |
| `POST /v1/images/variations` | Multipart form | Images like the one given |
| `GET /v1/images/files/{name}` | None | An image that a request with `response_format: url` wrote |

Each route also works without the `/v1` prefix. In `/v1/models`, an image
model includes `"image": true`, `family`, `variant`, and `edit: true` when
it supports reference-image edits (always for FLUX.2 klein and FLUX.3
klein, and for Qwen-Image 2.1 and MiniMax-H3-Image when `encoder_mmproj` is
configured). Image models include `resident`, `pinned` and `default` (for
the default image model), and omit context-window fields.

## Request fields

| Field | Meaning |
|-------|---------|
| `prompt` | Text prompt. Required for generations and edits. |
| `model` | Image model id. `default`, an omitted model, or a name starting with `gpt-image-`, `dall-e-` or `chatgpt-image` selects the default image model. |
| `n` | Number of images to generate, 1 to 10, using seeds `seed`, `seed + 1` and so on. |
| `size` | `WxH` or `auto` for the entry's default. Multiples of the size step, up to 4096 per side and 2048x2048 pixels (models can override, see below). |
| `quality` | `low`, `medium`, `high` or `auto`, mapped to a step count. `standard` maps to `medium`, and `hd` maps to `high`. |
| `steps` | [Steps](glossary.md#steps), 1 to 200, instead of `quality`. `sigmas` accepts up to 201 values (200 steps). |
| `sigmas` | Noise schedule (`[1, 0.9230769, 0]`) instead of `quality`/`steps`. Defaults to a LoRA [schedule](images.md#adapter-schedules) or the model default. |
| `int8` | `off`, `attention`, `linears` or `all` for MiniMax-H3-Image on M5 or newer (other models accept `off` only). Defaults to `defaults.int8`, or `off`. |
| `seed` | Seed for the first image, chosen at random if omitted. |
| `guidance` | [Guidance](glossary.md#guidance), 1 to 30. Set to 1 to disable. |
| `negative_prompt` | Text to steer away from when `guidance` is above 1. Never rewritten by an upsampler. |
| `prompt_upsampling` | `false` skips rewriting on an entry with an [upsampler](images.md#prompt-upsampling). `true` enables rewriting on an entry with `upsample: false`. |
| `sampler` | [Sampler](glossary.md#sampler), `euler` or `uni_pc_bh2`. |
| `scheduler` | `default` only (the model's own schedule). |
| `strength` | How far an edit or variation departs from the source image, 0.01 to 1. |
| `adapters` | Per-request LoRAs as a list of `{"id", "strength"}` objects (see [Use a LoRA](images.md#use-a-lora)). |
| `background` | `transparent`, `opaque` or `auto`. Transparency requires Qwen-Image 2.1 with `png` or `webp`. |
| `output_format` | `png` (default), `jpeg` or `webp`. |
| `output_compression` | JPEG and WebP quality, 0 to 100 (default 100). Ignored for PNG. |
| `response_format` | `b64_json` (default) or `url`. |
| `stream` | Stream progress as server-sent events. Requires `n` of 1. |
| `partial_images` | 0 to 3 intermediate preview images sent before the final image when streaming. |
| `image`, `image[]`, `images` | Input images for edits or variations. |
| `mask` | Image with an alpha channel. Edits modify pixels whose alpha is below 128. |

Models with custom size limits use their own bounds instead of the defaults
above. MiniMax-H3-Image accepts 655,360 to 20,000,000 pixels, sides up to
7712, and aspect ratios from 1:3 to 3:1. A size below the minimum pixel
count returns HTTP 400 with the smallest valid size at that aspect ratio.

The default image model is set by
[`server.defaults.image_model`](config.md#serverdefaultsimage_model), or
falls back to the only configured image model. An unknown id returns HTTP
404. `quality: "high"` uses the model's default step count, and `auto` uses
`defaults.steps` if set or the model's default. FLUX.2 klein and FLUX.3
klein always run their default steps regardless of `quality`.

`moderation`, `style`, `input_fidelity` and `user` are accepted and ignored
with a log warning. The server never writes to client-supplied paths, so
`output_path`, `output_dir` and `response_format: "path"` return HTTP 400.

When an entry has an [upsampler](images.md#prompt-upsampling), each
returned image includes the expanded caption in `revised_prompt` (and in
the `completed` event when streaming). Edits and variations keep the prompt
as typed and ignore `prompt_upsampling`, except MiniMax-H3-Image edits,
which rewrite the prompt using its prompt expander and reference images
unless `prompt_upsampling` is `false`.

## Edits and variations

An edit takes its images as files of a multipart form, `image` for one and
`image[]` for several, which is how the `openai` package sends them. A JSON
body takes `images` as a list of `{"image_url": "data:image/..."}`, or of
base64 image data. The server never reads a local path or fetches a URL
from a JSON body, and a `file_id` gets 400. Images are PNG, JPEG, WebP or
GIF.

| Model | Edits | Variations |
|-------|-------|------------|
| Z-Image, Krea 2, MOSS-Image | One image, which the result starts from at `strength`, 0.6 by default. More images get 400. | The image with an empty prompt, at the default `strength` |
| Qwen-Image 2.1 | Up to 10 reference images, when the entry has `encoder_mmproj` | The image as a reference, with an instruction to make a variation of it |
| FLUX.2 klein | Up to 10 reference images, with no vision tower | The image as a reference, with an instruction to make a variation of it |
| FLUX.3 klein | Up to 10 reference images, with no vision tower | The image as a reference, with an instruction to make a variation of it |
| MiniMax-H3-Image | Up to 16 reference images, when the entry has `encoder_mmproj` | The image as a reference, with an instruction to make a variation of it |

When `size` is omitted, the output matches the first input image, clamped
to the model's size step and size limits. If the first image violates a
model's own limits, the server returns HTTP 400 asking for an explicit
`size`. With a `mask`, the edit starts from the first image at `strength`
1 and modifies only the masked region.

Reference-image scaling differs by family:

- FLUX.3 klein: Scales a single reference to at most 2048x2048 pixels
  and pads sides to multiples of 16. With multiple references, scales each
  to at most 1024x1024 pixels and crops sides to multiples of 16. When
  `size` is omitted, the output matches the prepared first reference
  (cropped back to the scaled dimensions for a single reference), scaled to
  fit within 4096 pixels per side and 2048x2048 total pixels (for example,
  8192x128 becomes 4096x64). If a side would shrink below 16 pixels, the
  request returns HTTP 400 and requires an explicit `size`.
- FLUX.2 klein: Scales a single reference to at most 2024x2024 pixels,
  or each of multiple references to at most 1024x1024, then center-crops
  sides to multiples of 16. References must be at least 64 pixels per side
  with aspect ratio within 8:1. Without `size`, the output uses the
  prepared first reference clamped to the size limits and is not cropped
  back (500x300 produces 496x288, and 8000x1000 produces 4096x496).
- MiniMax-H3-Image: Prepares each reference to match ComfyUI's
  `MiniMaxH3ImageConditioning` node. The VAE encodes a copy with its short
  side scaled into 1024 to 2048 pixels, and the prompt reads a copy with
  its short side scaled to 1024, with sides rounded to multiples of 32.
  Refer to images in the prompt as Picture 1, Picture 2 and so on in input
  order. Without `size`, the output matches the first image's VAE copy (so
  640x480 produces 1376x1024). Any image outside 1:3 to 3:1 returns HTTP
  400.

## URL responses

With `response_format: url` each image is written to a file under the
server's cache folder, and the answer links to
`/v1/images/files/{token}.{ext}` on the host the request was sent to. The
file route needs no API key, so that an `img` tag can show the image. The
token is 32 random bytes, and only a client that has the link can read the
file. Files expire after [`image.url_ttl_s`](config.md#image-requests), and
past [`image.url_max_bytes`](config.md#image-requests) the oldest go first.

## Streaming

With `stream: true` the answer is server-sent events. A generation sends
`image_generation.partial_image` events, then one
`image_generation.completed` event. An edit sends `image_edit.partial_image`
and `image_edit.completed`. Each partial image shows the whole image as the
model sees it at that step, and costs one VAE decode. An error during the
stream arrives as a data object with an `error` key, which the `openai`
package raises:

```python
stream = client.images.generate(model="z-image-turbo", prompt="a lighthouse at dusk",
                                stream=True, partial_images=2)
for event in stream:
    print(event.type)
```

## Errors

| Condition | Response |
|-----------|----------|
| No image model configured | 404 `model_not_found` |
| Chat model id sent to an image route | 400 `wrong_model_kind` |
| Model file missing on disk | 404 `model_file_missing` |
| Entry VAE, encoder or mmproj belongs to a different model | 400 `image_model_mismatch` |
| Requested size does not fit in memory alongside loaded models | 400 with the largest size at that aspect ratio that fits (or the model's minimum size if none fits) |
| Too many reference images to fit in memory | 400 with the maximum count and reference size that fit |
| Edit image decode estimated from header exceeds free memory | 413 with pixel count, needed memory and free memory, before decoding |
| Request `adapters` need more memory than the budget allows beside the model, shared encoder and pinned models | 413 with required and available GB |
| Request `adapters` need memory currently held by active models | 503 `server_overloaded` with `Retry-After` and recovery hints (see [A LoRA is refused for memory](troubleshooting.md#a-lora-is-refused-for-memory)) |
| Request LoRA exceeds [`image.adapter_cache_mb`](config.md#serverimageadapter_cache_mb) | 400 naming that key |
| Conflicting LoRA [schedules](images.md#adapter-schedules), unreadable or mismatched sidecar, or invalid schedule size | 400 with details |
| `sigmas` length disagrees with `steps`, over 200 steps, or more steps than MiniMax-H3-Image step heads | 400 with details |
| Invalid `int8` value, linear setting mismatch with the entry, or unsupported chip/install | 400 naming `int8` (see [Int8 refusals](troubleshooting.md#int8-refusals)) |
| FLUX.3 klein multi-reference image under 16 pixels on a side | 400 naming the image |
| FLUX.2 klein reference under 64 pixels on a side or aspect ratio over 8:1 | 400 naming the image |
| `prompt_upsampling: true` on an entry with no upsampler | 400 naming `upsampler` |
| Upsampler returns an empty caption or unparseable reply | 500 `server_error` |
| Missing `upsample_prompt` file (including Qwen-Image 2.1 with an upsampler) | 500 `server_error` with instructions to fetch the file |
| Upsampler context too small for its system prompt and caption | 500 `server_error` naming the upsampler |
| Queue exceeds [`image.max_queue`](config.md#image-requests) | 429 with `Retry-After` |
| Client disconnects | Job stops at the next step and logs `cancelled` |
| Job wait or single step exceeds [`token_queue_timeout_s`](config.md#servertoken_queue_timeout_s) | 504 and logs `timeout` |

[Troubleshooting](troubleshooting.md#image-generation) has the fix for
each message. The Responses route does not run the `image_generation`
tool: it drops the tool and logs a warning.
