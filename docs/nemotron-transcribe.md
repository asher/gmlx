# Nemotron 3.5 Transcribe

NVIDIA's Nemotron 3.5 Transcribe is a speech model. It reads audio through
its own speech encoder and can transcribe, translate, or answer questions
about a recording. In `gmlx serve` it also handles the OpenAI
transcription and translation routes, with word timestamps and speaker
labels.

```sh
gmlx pull nemotron-3.5-transcribe
gmlx run nemotron-3.5-transcribe --audio meeting.wav
```

`gmlx pull` downloads two files from
`AtomicChat/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF` (21.4 GB total),
and registers the model under the name `nemotron-3.5-transcribe` with the
encoder as its `mmproj`. `nemotron-transcribe` is a shorter name for the
pull. It needs a Mac with at least 32 GB of memory (48 GB or more for
speculative decoding. See [Limits](#limits)). The license is OpenMDW-1.1.

| File | Name | Size |
|------|------|------|
| Speech decoder, 30B-A4B | `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-AD-NVFP4.gguf` | 19.7 GB |
| Speech encoder | `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf` | 1.7 GB |

The encoder header names the decoder checkpoint that it belongs to. When
the two files are in the same folder, `run`, `chat`, `serve` and a
[discover](config.md#model-discovery) scan pair them with no `mmproj` key.
`--mmproj` names the encoder for a file elsewhere.

- [Transcribe a recording](#transcribe-a-recording)
- [Ask about a recording or translate it](#ask-about-a-recording-or-translate-it)
- [Chat about a recording](#chat-about-a-recording)
- [Send audio to the server](#send-audio-to-the-server)
- [Transcription and translation routes](#transcription-and-translation-routes)
- [Speakers and word timestamps](#speakers-and-word-times)
- [A voice session on one model](#a-voice-session-on-one-model)
- [Speculative decoding](#speculative-decoding)
- [Limits](#limits)

## Transcribe a recording

Pass the recording with `--audio` and no prompt:

```sh
gmlx run nemotron-3.5-transcribe --audio meeting.wav
```

`run` then applies the model card's transcription instruction with greedy
decoding, thinking off, and a token budget sized to the recording, and logs
this to stderr:

```text
[asr] transcribing: the model card's instruction, greedy, no thinking (--prompt to ask something else)
```

A flag that you pass, such as `--temp` or `--max-tokens`, keeps its value.
[Sending media](vlm.md#sending-media) lists the audio formats.

## Ask about a recording or translate it

`--prompt` replaces the transcription instruction with your own:

```sh
gmlx run nemotron-3.5-transcribe --audio interview.wav \
  --prompt "How many people speak in this recording?"
```

With a prompt of your own, the model uses its family's sampling values
and thinks before it answers. `--thinking off` turns thinking off.

To translate, use the model card's translation instruction and name the
language:

```sh
gmlx run nemotron-3.5-transcribe --audio interview.wav --thinking off \
  --prompt "Please translate the given speech to English."
```

To label the speakers in a transcript, use the card's speaker instruction:

```sh
gmlx run nemotron-3.5-transcribe --audio meeting.wav --thinking off --temp 0 \
  --prompt "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. Write numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription."
```

The transcript then marks each change of speaker with a tag:

```text
<spk:0> He had written a number of books himself, ... <spk:1> Their churches have disappeared, ...
```

## Chat about a recording

```sh
gmlx chat nemotron-3.5-transcribe
```

`/audio meeting.wav` attaches a clip to your next message. Press Enter on
an empty line to transcribe it with the card's instruction, greedy and
without thinking, or type a question about it. Later turns can ask about
the same clip. With speculation on, audio turns speculate as text turns
do.

A conversation accepts up to six clips and must fit within the model's
65,536-token context. If a message exceeds either limit, `gmlx chat` warns
you and skips sending it. `/reset` starts a new conversation. The model
does not accept images.

## Send audio to the server

The model reads `input_audio` parts on `/v1/chat/completions` and
`/v1/responses`:

```sh
curl localhost:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemotron-3.5-transcribe@instruct",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Summarize this call in two sentences."},
    {"type": "input_audio", "input_audio": {"data": "<base64 WAV>", "format": "wav"}}
  ]}]
}'
```

The `@instruct` intent decodes greedily without thinking (without it, the
model thinks first). Each clip stays at its position in the message. The
server caches recent encoded clips so follow-up turns about the same clip
skip the encoder. With the model card's speaker instruction, the reply
includes `<spk:N>` tags.

Chat completions can also return per-word timestamps (see
[Word timestamps in chat](api.md#word-timestamps-in-chat)).

## Transcription and translation routes

The server handles `/v1/audio/transcriptions` and `/v1/audio/translations`
directly with this model, without Whisper or the `stt` extra. The server
still needs ffmpeg on its PATH (`brew install ffmpeg`) to decode uploads.

```sh
curl localhost:8080/v1/audio/transcriptions -F file=@meeting.wav -F model=whisper-1
curl localhost:8080/v1/audio/translations -F file=@interview.ogg -F model=whisper-1
```

Translations always target English. At startup, the server logs the model
id handling speech-to-text:

```text
[server] stt: nemotron-3.5-transcribe  (POST /v1/audio/transcriptions, the served model itself)
```

[`server.stt`](config.md#serverstt) selects which model handles the routes:

| Value | Meaning |
|-------|---------|
| Unset | Uses the default model if it supports audio, or the single configured model that does. With two or more and neither as default, none is selected. |
| `nemotron-3.5-transcribe` | Uses the configured model with this id or alias. Choosing a model without audio support is a config error. |
| `false` | Disables speech-to-text. The routes return HTTP 404. |

Requests whose `model` is `whisper-1`, `default`,
`gpt-4o-transcribe-diarize` or empty route to `server.stt`. Requests naming
a specific audio-capable model route directly to that model.

The routes accept these form fields:

| Name | Default | Meaning |
|------|---------|---------|
| `response_format` | `json` | `json`, `text`, `verbose_json`, `srt` or `vtt`, plus `diarized_json` on transcriptions. |
| `language` | None | Transcriptions only. Codes such as `en` or `pt-BR` add a language hint when supported. |
| `diarization` | `false` | `true` labels speakers (see [Speakers and word timestamps](#speakers-and-word-times)). |
| `timestamp_granularities[]` | None | `word` adds `words` to `verbose_json`. Segments are always included. |
| `temperature` | `0` | Sampling temperature, 0 to 2. |
| `prompt` | None | Ignored. |
| `chunking_strategy` | None | Ignored. |
| `known_speaker_names[]`, `known_speaker_references[]` | None | Returns HTTP 400 (speaker enrollment is unsupported). |

Recordings of near-digital silence, or where no speech is detected, return
an empty transcript. Event and style tags are stripped from the output.
Transcriptions and translations do not stream.

## Speakers and word times

`diarization=true` switches to the model card's speaker instruction and
labels each speaker. It works with `verbose_json`, `srt`, `vtt` and
`diarized_json`, while `json` and `text` return HTTP 400:

```sh
curl localhost:8080/v1/audio/transcriptions -F file=@meeting.wav -F model=whisper-1 \
  -F response_format=verbose_json -F diarization=true -F 'timestamp_granularities[]=word'
```

```jsonc
{"task": "transcribe", "language": null, "duration": 166.144, "text": "He had written a number of books himself, ...",
 "segments": [{"id": 0, "start": 0.36, "end": 14.096, "text": "He had written a number of books himself, ... et cetera.", "speaker": 1}, ...],
 "words": [{"word": "He", "start": 0.36, "end": 0.524, "speaker": 1}, ...]}
```

Timestamps are in seconds. Each format represents speakers differently:

| Format | Speakers |
|--------|----------|
| `verbose_json` | `speaker` (numbered from 1) on each segment and word, omitted without `diarization`. |
| `srt` | `Speaker 1: ` prefix before the first cue of each turn. |
| `vtt` | Voice tag on each cue, such as `<v Speaker 1>`. |
| `diarized_json` | OpenAI diarized format: one segment per turn with speakers `A`, `B` and so on in order of first speech. |

`response_format=diarized_json` enables diarization automatically, and
passing `timestamp_granularities[]` with it returns HTTP 400. Raw speaker
tags never appear in the transcript text.

If the aligner cannot time a transcript, the request still returns HTTP
200: `verbose_json` and `diarized_json` return empty `words` and `segments`
with `alignment_error` explaining why, while `srt` and `vtt` emit one cue
spanning the whole recording. Thai transcripts do not include word
timestamps.

The model writes at most four speaker tags, `<spk:0>` to `<spk:3>`, so a
recording with more than four speakers gets at most four labels.

## A voice session on one model

[`gmlx talk`](talk.md) can use this model to hear you and to answer. The
server needs only a text-to-speech service beside it:

```yaml
server:
  tts: kokoro

talk:
  model: nemotron-3.5-transcribe@instruct
```

```sh
gmlx talk
```

With `server.stt` unset and this model the only one that hears audio, it
transcribes what you say, and `talk.model` makes it answer too.

## Speculative decoding

The decoder file carries a [native head](glossary.md#native-head) that
drafts 7 tokens a round, in `run`, `chat` and `serve`, on audio turns as
on text turns. `--no-mtp` turns it off, `--draft-block-size` sets a
smaller block, and the `GMLX_NEM_MTP_BLOCK` environment variable sets the
block of every Nemotron-H head, drafts plus one.

On a Mac with less than 48 GB, `gmlx pull` registers the model with
`speculative: false`, because the head takes memory that a long recording
needs. From 48 GB up, the pull leaves speculation on.
[Speculative decoding](speculative-decoding.md) covers the rest.

## Limits

| Limit | Value |
|-------|-------|
| Clips per request or chat conversation | 6 (a seventh is rejected with a prompt to start a new conversation) |
| Audio per request | 3600 seconds total |
| Context | 65,536 tokens (12.5 tokens per second of audio, so one hour is 45,000 tokens) |
| Speakers | 4 labels |
| Word timestamps in chat | One clip and `n` of 1 |

The server checks memory before running the encoder and returns HTTP 400 if
a request does not fit. Word timestamps use extra memory during alignment,
so on a 32 GB Mac a long recording may fit as plain text but not with
timestamps. Message text containing one of the model's control tokens also
returns HTTP 400.
