# Speech, embeddings and rerank

Beside its chat models, the gmlx server can run four services on the same
port: speech-to-text, text-to-speech, embeddings and reranking. The voice
client [`gmlx talk`](talk.md), [RAG pipelines](rag.md) and apps such as
[Open WebUI](launch.md#open-webui) use them.

To turn a service on, set its model in the `server` block of the
[configuration file](config.md), then
[reload](config.md#changing-the-file) the server or run `gmlx restart`:

```yaml
server:
  stt: whisper-turbo
  tts: kokoro
  embeddings: qwen3-embed-0.6b
  rerank: qwen3-rerank-0.6b
```

`true` selects each service's default model, shown above. The embeddings
and rerank models are GGUF files that the server never downloads, so pull
them first (see [Embeddings](#embeddings) and [Reranking](#reranking)).

- [Speech-to-text](#speech-to-text)
- [Text-to-speech](#text-to-speech)
- [Embeddings](#embeddings)
- [Reranking](#reranking)
- [How the services run](#how-the-services-run)

## Speech-to-text

Speech-to-text turns a recording into text with
[mlx-whisper](https://pypi.org/project/mlx-whisper/). It needs the `stt`
extra, which [Optional features](installation.md#optional-features)
installs, and ffmpeg (`brew install ffmpeg`). Set `server.stt`, restart, and
send a file:

```sh
curl localhost:8080/v1/audio/transcriptions -F file=@clip.ogg -F model=whisper-1
```

`/v1/audio/translations` takes speech in any language and returns English
text:

```sh
curl localhost:8080/v1/audio/translations -F file=@japanese.ogg -F model=whisper-1
```

The optional form fields are `language` (transcriptions only), `prompt`,
`temperature` (0 by default) and `response_format`: `json`, `text`,
`verbose_json`, `srt` or `vtt`. A recording longer than the
[audio limit](api.md#limits-and-back-pressure) gets a 400, so split it.

`server.stt` takes one of these aliases, a Hugging Face repository in
MLX-Whisper format, or a local folder with a converted model:

| Alias | Repository | Notes |
|-------|------------|-------|
| `whisper-turbo` | `mlx-community/whisper-large-v3-turbo` | Default. Large-v3 quality at about six times the speed. |
| `whisper-turbo-q4` | `mlx-community/whisper-large-v3-turbo-q4` | 4-bit turbo, about 600 MB |
| `whisper-large` | `mlx-community/whisper-large-v3-mlx` | Full large-v3 |
| `whisper-medium` | `mlx-community/whisper-medium-mlx` | Smaller and faster than large-v3 |
| `whisper-small` | `mlx-community/whisper-small-mlx` | Smaller and faster than medium |
| `whisper-base` | `mlx-community/whisper-base-mlx` | Smaller and faster than small |
| `whisper-tiny` | `mlx-community/whisper-tiny` | Smallest and fastest |

### Granite Speech

The Granite Speech companion of [Granite Switch](granite-switch.md) can
serve this route too, without mlx-whisper. Name its GGUF, or use the alias
`granite-speech` for the companion a configured model pairs with:

```yaml
server:
  stt: granite-speech
```

It transcribes only, returning `json` or `text`, and ignores `language`,
`prompt` and `temperature`. Other formats and `/v1/audio/translations`
return HTTP 400. Chat models and this route share one loaded copy of the
companion.

### A served model that hears audio

A chat model with its own speech encoder, such as
[Nemotron 3.5 Transcribe](nemotron-transcribe.md), handles both routes
directly without mlx-whisper. Point `server.stt` to its id or alias:

```yaml
server:
  stt: nemotron-3.5-transcribe
```

When `server.stt` is unset, the server picks an audio-capable model
automatically: the default model if it supports audio, or the single
configured model that does. `stt: false` turns speech-to-text off.
Audio-capable models can also return speaker labels and word timestamps
(see [Transcription and translation](api.md#transcription-and-translation)).

Unlike the other service models, this one is a chat model. It loads,
counts against `server.budget_gb` and unloads like any chat model, and
transcriptions wait in the same queue as chat requests.

An [LFM3](lfm3.md) model with audio input handles both routes the same
way. It returns `json` or `text` without word timestamps or speaker labels.

## Text-to-speech

Text-to-speech reads text aloud with
[mlx-audio](https://pypi.org/project/mlx-audio/). It needs the `tts` extra.
Set `server.tts`, restart, and send a line:

```sh
curl localhost:8080/v1/audio/speech -H 'content-type: application/json' \
  -d '{"model": "tts-1", "input": "Hello from MLX.", "voice": "af_heart"}' -o out.mp3
```

The optional fields are `voice`, `speed` (0.25 to 4.0) and
`response_format`: `mp3` (the default), `wav`, `flac`, `opus` or `pcm`.
Every format except `wav` and `pcm` needs ffmpeg. The server removes
markdown and emoji from `input` before it speaks.

`voice` takes one voice name, or several joined by commas. Without it,
Kokoro speaks as `af_heart`. To list the model's voices:

```sh
curl localhost:8080/v1/audio/voices
# {"model": "mlx-community/Kokoro-82M-bf16", "voices": ["af_alloy", ...], "default": "af_heart"}
```

`server.tts` takes one of these aliases, a Hugging Face repository in
MLX-Audio format, or a local folder with a converted model:

| Alias | Repository | Notes |
|-------|------------|-------|
| `kokoro` | `mlx-community/Kokoro-82M-bf16` | Default. Small English model with many preset voices. |
| `kokoro-8bit` | `mlx-community/Kokoro-82M-8bit` | Smaller Kokoro |
| `kokoro-4bit` | `mlx-community/Kokoro-82M-4bit` | Smallest Kokoro |
| `qwen3-tts` | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` | Larger multilingual model with named voices |
| `qwen3-tts-small` | `mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16` | Smaller Qwen3-TTS |

Kokoro downloads a small English language model the first time it speaks,
so a server without internet access needs one run with access first.

A Sesame model, such as `mlx-community/csm-1b`, speaks the preset voices in
its repository, such as `conversational_a`. Set `server.tts` to the
repository, not a local folder. Sesame also needs files from two other
repositories in the Hugging Face cache:

```sh
hf download kyutai/moshiko-pytorch-bf16 tokenizer-e351c8d8-checkpoint125.safetensors
hf download unsloth/Llama-3.2-1B --include "*.json"
```

`gmlx launch open-webui` sets Open WebUI's voice to `af_heart`. With another
speech model, export Open WebUI's `AUDIO_TTS_VOICE` variable with one of
its voices before the launch.

### A served model that speaks

A chat model with speech output, such as [LFM3-Omni-2B](lfm3.md), handles
`/v1/audio/speech` directly without mlx-audio or the `tts` extra. Point
`server.tts` to its id or alias:

```yaml
server:
  tts: lfm3-omni-2b
```

When `server.tts` is unset, the server picks a speech-capable model
automatically: the default model if it speaks, or the single configured
model that does. `tts: false` turns text-to-speech off. A request that
specifies the served model in `model` routes to that model even alongside
another speech service.

The model's voices are `female` and `male`, and `speed` must be 1.0 or
left out. [Speech on the server](lfm3.md#speech-on-the-server) lists the
other fields. Like a served model that hears audio, this one loads and
queues as a chat model.

## Embeddings

Embeddings turn text, and with EmbeddingGemma 2 also images, audio and
video, into vectors for search. Video input needs ffmpeg or the
[`video` extra](installation.md#optional-features). `gmlx init` configures
EmbeddingGemma 2 (while `embeddings: true` defaults to
`qwen3-embed-0.6b`). Both are GGUF files that the server never downloads,
so pull the file and any media projector first. On M3 and later Macs:

```sh
gmlx pull hf:unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-Q8_0.gguf mmproj-BF16.gguf
```

On M1 and M2 Macs, pull `mmproj-F16.gguf` in place of `mmproj-BF16.gguf`.
Then set the model, restart, and send text:

```yaml
server:
  embeddings: embeddinggemma-2-gguf
```

```sh
curl localhost:8080/v1/embeddings -H 'content-type: application/json' \
  -d '{"model": "text-embedding-3-small", "input": ["hello", "world"]}'
```

`input` is a string or a list of strings, one vector each.
`encoding_format` is `float` (the default) or `base64`. Vectors come back
normalized to length 1. Input longer than the model's context is cut to
fit.

### Images, audio and video

EmbeddingGemma 2 puts text, images, audio and video in one vector space, so
a text query finds a matching photo or clip. Send media as content parts. A
list of parts inside `input` is one item, and it returns one vector:

```sh
curl localhost:8080/v1/embeddings -H 'content-type: application/json' -d @- <<EOF
{"input": [["A photo of my bike: ",
            {"type": "image", "base64": "$(base64 -i bike.jpg)"}]]}
EOF
```

A flat list of parts returns one vector per part, so
`"input": [{"type": "image", ...}, {"type": "text", ...}]` gives two
vectors. To index a library, send each photo, clip or passage as its own
item, and search it with text.

| Kind | Part types |
|------|------------|
| Text | `text` |
| Image | `image_url`, `input_image`, or `image` with `image`, `url`, `path` or `base64` |
| Audio | `input_audio`, `audio_url`, or `audio` with `audio`, `url`, `path` or `base64` |
| Video | `video_url`, `input_video`, or `video` with `video`, `url`, `path` or `base64` |

Send media as in chat requests, inline as base64 or as a file in the
server's media folder. See [Media in requests](api.md#media-in-requests).
One request holds up to 64 media items. A video is sampled at 1 frame per
second, up to 32 frames.

In an item with media, `<|image|>`, `<|audio|>` and `<|video|>` in the
text mark where each medium goes, in order. In an item without media they
are plain text.

### Search prompts and shorter vectors

`prompt_name` puts the model's task prompt in front of each item, as
sentence-transformers does. Use `query` for search queries and `document`
for the passages you index:

```json
{"input": "how do I fix a flat tire?", "prompt_name": "query"}
```

The names come from the model's sentence-transformers configuration.
EmbeddingGemma 1 and 2 and Qwen3-Embedding take them, and another name gets
a 400. The prompts are written for text.

`dimensions` returns a shorter vector, cut and normalized again. Shorter
vectors make a smaller index at some cost in quality:

| Model | `dimensions` |
|-------|--------------|
| EmbeddingGemma 1 and 2 | 768, 512, 256 or 128 |
| Qwen3-Embedding | 32 up to the model's width |

Other models ignore `dimensions`.

### Image detail and audio length

Each image and each video frame becomes a number of tokens, up to a budget.
One item holds 8,192 tokens, so the budget sets the detail and how much
fits. Set it per request in `mm_processor_kwargs`: `max_soft_tokens` sets
both, and `images_kwargs` or `videos_kwargs` set one.

```json
{"input": [[{"type": "image", "base64": "..."}]],
 "mm_processor_kwargs": {"images_kwargs": {"max_soft_tokens": 560}}}
```

| Budget | Square image | 16:9 image | 32-frame 16:9 video |
|--------|--------------|------------|---------------------|
| 70 | 64 | 66 | 2,178 |
| 140 | 121 | 120 | 3,906 (the video default) |
| 280 | 256 | 264 (the image default) | 8,514, too long |
| 560 | 529 | 527 | too long |
| 1120 | 1,089 | 1,100 | too long |

The budget is a maximum, because each image side rounds down to a
multiple of 48 pixels. An item whose media take more than 8,192 tokens gets a 400 that
gives its token count.

Each audio clip is cut at 30 seconds, as the model's reference code cuts
it. To embed a longer clip, up to about 5 minutes in one item, lift the cut:

```json
{"mm_processor_kwargs": {"audio_kwargs": {"truncation": false}}}
```

With the projector loaded, EmbeddingGemma 2 uses about 1.2 GB of memory. A
request at the default settings adds up to about 0.5 GB while it runs, an
image at 1120 adds about 1.1 GB, and a long clip with truncation disabled
adds about 1.6 GB.

### Chat messages and vLLM requests

EmbeddingGemma 2 also takes the request forms of vLLM's embeddings API. A
conversation in `messages`, or a list of role messages in `input`, returns
one vector. A list of conversations returns one vector each:

```json
{"messages": [{"role": "system", "content": "title: none | text: "},
              {"role": "user", "content": [
                {"type": "text", "text": "a red bike"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}]}]}
```

A few behaviors differ from vLLM:

- `add_special_tokens` is true by default on conversations too, so their
  vectors match sentence-transformers. vLLM's default there is false.
- An input longer than the context is cut whether `truncate_prompt_tokens`
  is unset or -1. vLLM refuses it when the field is unset.
- A vLLM field set to a value gmlx cannot honor, such as `embed_dtype` or
  `truncation_side: left`, returns HTTP 400 naming the unsupported field.

### Text-only EmbeddingGemma 2

The server needs the projector to embed media. It uses the preset's
projector for your Mac, or one in the model's folder that fits the model.
For another projector, set
[`server.embeddings_mmproj`](config.md#serverembeddings_mmproj) or
`--embeddings-mmproj`. To run text only and skip the 1 GB projector, set it
to `false`:

```yaml
server:
  embeddings: embeddinggemma-2-gguf
  embeddings_mmproj: false
```

When the server finds no projector, it runs text only and logs why:

```text
[server] embeddings: text only (no mmproj found; run gmlx pull hf:unsloth/embeddinggemma-2-GGUF/mmproj-BF16.gguf)
```

Media requests then get a 400 with the same reason.

### Embeddings models

`server.embeddings` takes a GGUF alias, a `*.gguf` path or an
`hf:<org>/<repo>/<file>.gguf` reference. `true` selects
`qwen3-embed-0.6b`. The dimension is the width of each vector, and the
context is the most input tokens the model reads:

| Alias | Repository, Q8_0 | Dimension | Context | Notes |
|-------|------------------|-----------|---------|-------|
| `embeddinggemma-2-gguf` | `unsloth/embeddinggemma-2-GGUF` | 768 | 8K | Text, images, audio and video, from Google. About 0.3 GB, plus 1 GB for media. |
| `qwen3-embed-0.6b` | `Qwen/Qwen3-Embedding-0.6B-GGUF` | 1024 | 32K | Small, fast and multilingual, about 0.6 GB |
| `qwen3-embed-4b` | `Qwen/Qwen3-Embedding-4B-GGUF` | 2560 | 32K | Better retrieval, about 4.3 GB |
| `qwen3-embed-8b` | `Qwen/Qwen3-Embedding-8B-GGUF` | 4096 | 32K | Best retrieval of the family and the largest index, about 8 GB |
| `embeddinggemma-gguf` | `ggml-org/embeddinggemma-300M-GGUF` | 768 | 2K | Small multilingual encoder from Google, about 0.3 GB |

`gmlx init` can pick another quant and write its full reference.

The server also runs safetensors encoders, from an alias, a Hugging Face
repository or a local folder. An MLX checkpoint, plain or quantized, runs on
the encoders built into gmlx, which cover EmbeddingGemma 1 and 2, BERT,
XLM-RoBERTa, ModernBERT and Qwen3-Embedding. These download once when they
are not in the cache:

| Alias | Repository | Dimension | Context | Notes |
|-------|------------|-----------|---------|-------|
| `embeddinggemma-2` | `mlx-community/embeddinggemma-2-8bit` | 768 | 8K | Text, images, audio and video, about 1.2 GB |
| `embeddinggemma` | `mlx-community/embeddinggemma-300m-8bit` | 768 | 2K | Small multilingual model from Google, about 0.3 GB |
| `arctic-l` | `mlx-community/snowflake-arctic-embed-l-v2.0-8bit` | 1024 | 8K | Multilingual, long inputs |
| `nomic-embed` | `mlx-community/nomicai-modernbert-embed-base-8bit` | 768 | 8K | English, long inputs |
| `bge-m3` | `mlx-community/bge-m3-mlx-8bit` | 1024 | 8K | Multilingual, long inputs |

An EmbeddingGemma 2 checkpoint carries its own media towers, so it takes no
projector setting.

Choose a GGUF embedder unless you want a specific safetensors/MLX encoder
for its size or language coverage.

### How the server checks a model

The server checks the model at startup from a safetensors encoder's
`config.json` or a GGUF header, and skips loading models that fail:

- A safetensors encoder fails if its model type is unsupported, if it is a
  Gemma 3 or Qwen3 chat model sharing an embedder model type, or if
  `config.json` or `modules.json` is unreadable or invalid JSON.
- A GGUF loads as an embedder when it is an EmbeddingGemma encoder
  architecture (with `<arch>.pooling_type` set to `1`), sets
  `<arch>.pooling_type` to `1` through `3`, or includes `embed` or
  `embedding` as a word in its file name (as Qwen3-Embedding GGUFs do).
- Rerankers (by file name or pooling type `4`), pooling types above `4`,
  other encoder architectures, and non-causal models (`<arch>.attention.causal`
  false) outside `llama`, `mistral3`, `qwen2` and `qwen3` (or with sliding
  windows) fail the check.

The server still starts, and both the log and `/v1/embeddings` responses
report the reason with HTTP 501.

A Qwen3 checkpoint is Qwen3-Embedding when its `modules.json` lists a
sentence-transformers Pooling module, or when its repository, folder name or
model card names Qwen3-Embedding, as for a conversion without `modules.json`.

An encoder pools its vectors as the sentence-transformers configuration in
its folder says. When the folder has none, BGE-M3, Arctic-Embed, the English
and Chinese BGE v1 and v1.5 models, mxbai-embed-large-v1 and
mxbai-embed-2d-large-v1 use the first token, as their upstream
configurations do. The server knows these models by the name in
`config.json` or in the model card, or by the repository or folder name.
Qwen3-Embedding uses the last token, and other models use the mean over
tokens, matching sentence-transformers. The server log records the pooling
strategy it chose.

GGUF pooling types map as follows:

| `<arch>.pooling_type` | Pooling |
|-----------------------|---------|
| Unset or `0` | Last token, appending EOS if missing (as Qwen3-Embedding does) |
| `1` | Mean over tokens |
| `2` | First token |
| `3` | Last token |

A GGUF that sets `<arch>.attention.causal` to false, such as
Nemotron-3-Embed, runs without the causal mask so each token attends to
the whole input.

EmbeddingGemma 1 and 2 never run in float16, which their model cards rule
out. They run in bfloat16, or in float32 when [`server.dtype`](config.md#serverdtype)
is set to float16.

A cached encoder loads offline when its local files or name already settle
pooling. Otherwise the server fetches any missing model card and
sentence-transformers module files at the cached commit (one try per file,
5 seconds total) and records a marker at
`models--<org>--<name>/.gmlx-fetched/<commit>` so future starts stay
offline. Delete that marker and restart to retry a fetch, or set
`HF_HUB_OFFLINE=1` to skip fetching altogether.

## Reranking

A reranker scores documents against a query more accurately than a vector
search, so a RAG pipeline runs it on the short list that the search
returns. The model is a Qwen3-Reranker GGUF, which the server never
downloads:

```sh
gmlx pull hf:mradermacher/Qwen3-Reranker-0.6B-GGUF/Qwen3-Reranker-0.6B.Q8_0.gguf
```

Set `server.rerank`, restart, and rank some documents:

```sh
curl localhost:8080/v1/rerank -H 'content-type: application/json' \
  -d '{"query": "how do I cancel?", "documents": ["Billing FAQ ...", "Setup guide ..."]}'
```

The request and response match the Cohere and Jina format, and `/rerank`
works too. The response contains `results`, best first, each with its
`index` and `relevance_score`. The score is the probability the model
assigns to yes over no, from 0 to 1, so you can drop documents below a
threshold. The fields are:

| Field | Default | Meaning |
|-------|---------|---------|
| `query` | Required | The text to rank against |
| `documents` | Required | Strings or `{"text": ...}` objects |
| `top_n` | Every document | How many results to return. `top_k` is another name for it. |
| `return_documents` | `true` | With `false`, each result has only its index and score. |
| `instruction` | "Given a web search query, retrieve relevant passages that answer the query" | The task the reranker reads with the query |

`server.rerank` takes `qwen3-rerank-0.6b`, `qwen3-rerank-4b` or
`qwen3-rerank-8b` (each at Q8_0), a `*.gguf` path, or an `hf:` reference.
The model reads each document separately, up to 8192 tokens with the query,
so send tens of documents, not thousands.

## How the services run

The server loads each service model in the background at start, and
again at a reload that changes it. Service
models do not count against [`server.budget_gb`](config.md#serverbudget_gb)
and are never unloaded for chat models, so indexing and chatting do not
push each other out. Each service runs its requests one at a time, so a
long batch of embeddings holds up the next embeddings request.

A request may leave out `model`, or send a name that OpenAI clients use.
`/v1/models` lists each running service under the first of its names:

| Service | Names accepted in `model` |
|---------|---------------------------|
| Speech-to-text | `whisper-1` |
| Text-to-speech | `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` |
| Embeddings | `text-embedding-3-small`, `text-embedding-3-large`, `text-embedding-ada-002` |
| Reranking | `reranker`, or any name |

A request never triggers a model download. Models listed in the
configuration download at startup, except GGUF models, which you pull
yourself (see [Hugging Face policy](api.md#hugging-face-policy)).

A service that is not configured returns HTTP 404 naming the config key to
set. If a configured speech service is missing its optional extra, the
server starts without that service, logs a warning (repeated by
`gmlx serve`), and returns HTTP 404 with the install command on its routes.
A config reload disables the service the same way without stopping the
server. Passing `--stt` or `--tts` on the command line with a missing extra
prevents the server from starting. When an embeddings or rerank model file
is missing, the server starts without that service. Pull the file, then
reload the server or run `gmlx restart`.

The server finds ffmpeg on its `PATH` or in the Homebrew and system
folders, so a server started by a login item finds it too. `gmlx doctor`
reports FAIL when a speech service is configured and ffmpeg is missing.
