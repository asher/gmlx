# Video API

`gmlx serve` answers the OpenAI video routes with the video models of its
configuration. This page lists the routes, the fields a request takes, the
job it makes and the errors it can get, for an app or a script that makes
clips through the server. A first clip:

```sh
curl -s localhost:8080/v1/videos -H "Content-Type: application/json" \
  -d '{"model": "h3", "prompt": "waves on a pebble beach at dawn", "seconds": "5", "size": "768x768", "seed": 7}'
# {"id": "video_3f...", "object": "video", "status": "queued", ...}
curl -s localhost:8080/v1/videos/video_3f...
curl -s -o beach.mp4 localhost:8080/v1/videos/video_3f.../content
```

A clip takes minutes, so `POST /v1/videos` answers at once with a job,
which runs in the background. You read the job until it is `completed`,
then download its MP4.

A server whose configuration has a [video model](config.md#video-models)
serves these routes. They need ffmpeg, which writes the MP4, as
[Video generation](video.md#make-your-first-clip) describes.

- [Routes](#routes)
- [Request fields](#request-fields)
- [Keyframes and guides](#keyframes-and-guides)
- [The job](#the-job)
- [The job store](#the-job-store)
- [Errors](#errors)

## Routes

| Route | Body | Action |
|-------|------|--------|
| `POST /v1/videos` | JSON or multipart form | Queues a video job and returns the job object |
| `GET /v1/videos/{id}` | None | Returns the job status, progress and error |
| `GET /v1/videos/{id}/content` | None | Downloads the MP4 for a completed job |
| `DELETE /v1/videos/{id}` | None | Cancels a queued or running job, or deletes a finished job and its MP4 |

## Request fields

| Field | Meaning |
|-------|---------|
| `prompt` | Visual and audio description of the clip. Required. |
| `model` | A `video_models` id. Optional when only one video model is configured. |
| `seconds` | Length up to 15 s (number or string like `"8"`), rounded up to [whole frames](video.md#clip-length-size-and-memory). Defaults to the entry's setting, or 5. |
| `size` | `WxH` in multiples of 32. Defaults to `defaults.size`, or `1344x768`. |
| `seed` | Noise seed (integer under 2^32), chosen at random if omitted. |
| `prompt_upsampling` | `false` skips rewriting on an entry with an [upsampler](video.md#prompt-upsampling). `true` enables rewriting on an entry with `upsample: false`. |
| `first_frame`, `input_reference` | Starting frame image (`input_reference` is the OpenAI field name). |
| `last_frame` | Ending frame image. |
| `guides` | Images, videos and audio anchored at specific frames, sent in a multipart form. |
| `guide_no_audio` | `true` ignores the audio track of guide videos. |
| `int8` | `off`, `attention`, `linears` or `all` for the DiT [int8 setting](video.md#faster-clips-with-int8). Defaults to `defaults.int8`, or `off`. |

A request that tries to change the entry's linear-layer int8 mode returns
HTTP 400 (see [In serve and ComfyUI](video.md#in-serve-and-comfyui)).

Steps and shifts come from the config entry, matching the CLI. Sending
`references` asks for MiniMax-H3's Ref2VA mode, which the server does not
implement, and returns HTTP 400. Other unsupported fields, including
`adapters`, are ignored with a warning in the server log.

## Keyframes and guides

A JSON body takes `first_frame` and `last_frame` as image data URLs,
`data:image/png;base64,...`. The server never reads a local path or
fetches a URL. Guides need a multipart form. Each guide is a file field,
and the `guides` field lists them as JSON, each with its field name, the
frame it starts at, from the end when below 0, and its kind, `video` for
an image or a video with its sound, or `audio` for a sound alone:

```sh
curl -s localhost:8080/v1/videos \
  -F model=h3 -F prompt="the fox turns and runs into the snow" \
  -F first_frame=@fox.png -F guide_0=@steps.wav \
  -F 'guides=[{"file": "guide_0", "frame": 48, "kind": "audio"}]'
```

The anchors work as `--first-frame`, `--last-frame`, `--guide` and
`--guide-audio` do, as [Keyframes and guides](video.md#keyframes-and-guides)
describes, and take the memory listed there. A guide video is read a few
seconds at a time when its whole encode does not fit beside the models
loaded. FastH3 runs text to video only, so it refuses them.

## The job

The job is the OpenAI video object, with a `gmlx` part:

```json
{
  "id": "video_3f...",
  "object": "video",
  "model": "h3",
  "status": "in_progress",
  "progress": 47,
  "created_at": 1762400000,
  "completed_at": null,
  "expires_at": 1762486400,
  "seconds": "5.17",
  "size": "768x768",
  "prompt": "waves on a pebble beach at dawn",
  "error": null,
  "gmlx": {"frames": 124, "seed": 7, "steps": 8, "int8": "off",
           "step": 4, "phase": "denoising", "revised_prompt": null,
           "eta_s": 210}
}
```

`status` moves from `queued` to `in_progress`, and finishes as `completed`,
`failed` or `cancelled`. `seconds` is the clip's duration (`frames / 24`).
`progress` starts at 0, reaches 5 after prompt encoding, tracks denoising
steps up to 90 and decoding after that, and reaches 100 once the MP4 is
written. `gmlx.phase` reports the active stage, `gmlx.step` the completed
steps, `gmlx.eta_s` the estimated remaining seconds, `revised_prompt` any
expanded caption, and `gmlx.int8` the active DiT int8 setting.

Jobs run one at a time, in order, on a dedicated worker thread so video
generation never blocks the image routes. Chat replies keep streaming while
a clip runs because the clip yields to them. On an M5 Max alongside a
continuous chat stream, denoising a 768x768, 22-frame clip took about 2.7x
longer at the default share, and about 1.6x longer with
[`GMLX_IMAGE_CHAT_SHARE`](env-vars.md#server) set to `0` (see
[Video jobs](internals/image-serving.md#video-jobs)).

If active models hold the memory a video job needs, the job stays
`in_progress` with `gmlx.phase` set to `waiting for memory` and retries
once they finish. A failed job populates `error` with `code`, `message` and
the HTTP `status`. A job that expires while still queued fails with
`timed_out` and keeps its record like any other failed job.

`DELETE` cancels a queued job immediately. On a running job it returns
immediately and the worker stops at the next step or decode chunk.
Cancelled jobs keep their record until expiry, and a second `DELETE`
removes the record.

## The job store

Job records, uploaded inputs and finished MP4s live under
`~/.cache/gmlx/videos/<port>/`. Finished jobs and their MP4s expire after
[`video.job_ttl_s`](config.md#video-jobs) seconds (one day by default) and
then return HTTP 404. When the store exceeds
[`video.store_max_bytes`](config.md#video-jobs), the oldest MP4s and their
job records are evicted first.

Multipart file uploads and JSON keyframe images stream straight into the
store as they arrive. Requests with a `Content-Length` header reserve space
up front, while chunked uploads reserve 64 MiB at a time. Uploads that do
not fit in the remaining quota return HTTP 413 with the space currently
held by in-flight uploads. If the server restarts, queued and running jobs
are marked failed with `server_restarted` (status 500), while finished jobs
remain available.

## Errors

| Condition | Response |
|-----------|----------|
| Server cannot run ffmpeg | 501 mentioning ffmpeg and `brew install ffmpeg` |
| Queue exceeds [`video.max_queue`](config.md#video-jobs) | 429 `queue_full` with `Retry-After` (median job time minus elapsed time, at least 2 s, or 60 s before the first clip finishes) |
| Missing `model` with multiple video models, or unknown id | 400 listing configured video models, or 404 `model_not_found` |
| Entry file is not a video DiT, chip/adapter/defaults rejected, or default clip exceeds budget | 400 `video_model_mismatch` |
| `seconds` over 15, or `size` not a multiple of 32 | 400 naming the field |
| Clip too large for the memory left beside pinned models | 413 with phase breakdown and suggested adjustments |
| JSON body read and parse exceed free memory | 413 with both figures, before parsing |
| JSON body or form text fits in free memory alone, but not beside other active uploads | 503 with `Retry-After` and in-flight upload size |
| Form text fields exceed free memory | 413 with free memory, once text exceeds the limit |
| `guides` JSON field parse exceeds free memory | 413 naming `guides` and both figures, before parsing |
| Multipart files exceed remaining job store quota | 413 with both figures, before reading the files |
| Upload sends no data for 60 s | 408, releasing any reserved job store space |
| JSON keyframe exceeds remaining job store quota | 413 naming the keyframe and both figures |
| Keyframe or guide image over 64 Mi pixels | 400 naming the field |
| Guide video frames over 64 Mi pixels | Job fails with 400 naming the guide, before decoding frames |
| Guide video extends past the clip length from its anchor frame | Job fails with 400 naming the guide |
| Guide video encoding does not fit beside loaded models, even chunked | Job fails with 400 naming the guide: "... does not fit in memory beside the models now loaded: no window fits; the clip needs NEED, and FREE is free" |
| `references` field sent | 400 noting Ref2VA is unsupported |
| Invalid `int8`, linear mismatch with entry, or unsupported chip/install | 400 naming `int8` (see [Int8 refusals](troubleshooting.md#int8-refusals)) |
| `prompt_upsampling: true` on an entry without an upsampler | 400 naming `upsampler` |
| Unknown or expired job id | 404 `not_found` |
| Downloading content for an incomplete job | 409 `not_ready` |
| Clip does not fit beside loaded models when it starts | Job fails with 400 (see [this clip does not fit in memory](troubleshooting.md#this-clip-does-not-fit-in-memory)) |
| Active models hold required memory past job expiry | Job fails with `timed_out` |
| Job still queued at expiry | Job fails with `timed_out`, "the job was still queued when it expired" |
| Upsampler returns no caption | Job fails with 500 `upsample_failed` |
| Server restarted during the job | Job fails with 500 `server_restarted` |

[Troubleshooting](troubleshooting.md#video-jobs) has the fix for each
message.
