# Voice chat

`gmlx talk` is a voice client for models running on the gmlx server. It
listens for a wake phrase, sends what you say to the model and speaks the
reply as it streams. You can interrupt a reply, change settings live or run
the client from a script.

```sh
gmlx talk                            # default model, wake phrase "hey assistant"
gmlx talk qwen3.8-27b --mode ptt     # specific model, press Space to speak
```

Speech recognition, speech synthesis and the model all run in the server,
so configure the server's speech services first (see
[Setting up](#setting-up)). With a remote server, that machine handles all
inference while the microphone and speakers stay on your Mac.

- [Setting up](#setting-up)
- [One model for the whole turn](#one-model-for-the-whole-turn)
- [A session](#a-session)
- [Listening modes](#listening-modes)
- [Keys and commands](#keys-and-commands)
- [Interrupting a reply](#interrupting-a-reply)
- [The assistant by voice](#the-assistant-by-voice)
- [Settings](#settings)
- [A remote server and scripts](#a-remote-server-and-scripts)

## Setting up

1. Install the `talk` extra, which includes the audio, wake phrase and
   speech packages. A Homebrew install already has it, and
   [Optional features](installation.md#optional-features) shows how to add
   it to a uv or pip install.
2. Configure the server's [speech services](services.md) and voice settings
   in one of two ways:

   - Run `gmlx init` to walk through setting up `stt`, `tts`, the voice,
     the wake phrase, the listening mode and the menu bar app's hotkey.
     The wizard writes `gmlx.yaml` and offers to install a missing `talk`
     extra.
   - Or, if you already have a `gmlx.yaml` you want to keep, add the
     speech services to it directly:

    ```yaml
    server:
      stt: whisper-turbo
      tts: kokoro
    ```

3. Run `gmlx restart` so that the server starts the services, and then run
   `gmlx talk`.

A served model that accepts audio input, such as
[Nemotron 3.5 Transcribe](nemotron-transcribe.md#a-voice-session-on-one-model),
can listen and answer in one model. The server then needs only `tts`,
because an unset `server.stt` routes audio directly to that model. A model
that also speaks needs neither service. See
[One model for the whole turn](#one-model-for-the-whole-turn).

The first session downloads two small models, for the wake phrase and for
speech detection, into the cache folder that
[Where files are on disk](troubleshooting.md#where-files-are-on-disk)
lists.

macOS asks once for permission to use the microphone, in your terminal's
name. [The mic never works in talk](troubleshooting.md#the-mic-never-works-in-talk)
shows how to allow it later.

## One model for the whole turn

A model that hears audio and speaks, such as
[LFM3-Omni-2B](lfm3.md), runs the whole turn by itself:

```sh
gmlx pull lfm3-omni-2b
gmlx talk lfm3-omni-2b
```

The server needs no `stt` and no `tts` service (the client still needs the
`talk` extra for microphone capture and wake-phrase detection, which
Homebrew includes). The model transcribes what you say, hears the recording
directly, and speaks its reply as it generates it. `gmlx talk` selects this
mode automatically when the model's `/v1/models` entry lists both `audio`
and `speech`.

A session differs from the two-service pipeline in these ways:

| Setting | In this mode |
|---------|--------------|
| Voice | Uses the model's own voices, `female` and `male`. A configured voice from a speech service is ignored, with a notice at startup. |
| `male` voice | The model writes each reply first and then speaks it, so a long reply starts later. |
| Speed | Fixed speed. `--speed` and `/speed` are ignored. |
| Language | `--language` or `talk.language` sets the spoken language. When unset, the model detects it. |
| [The assistant](#the-assistant-by-voice) | With tools, the model writes each reply first and then speaks it. |

## A session

`gmlx talk` starts the server if it is down, and asks it to keep the model
loaded until the session ends. Without a model argument, it uses
[`talk.model`](config.md#talkmodel), then the server's default model, then
the server's only configured model. The startup line prints the model,
voice and mode:

```text
[talk] qwen3.8-27b, voice default, mode wake, say "hey assistant"  (q quits, / commands)
you: what's a good name for a gray cat?
  How about Ash?
  It suits a gray coat, and it is short enough for the cat to learn.
```

Your transcribed speech prints after `you:`, and each part of the reply
prints indented as it is spoken. A status line at the bottom shows whether
the session is idle, listening, capturing, transcribing, thinking, speaking
or muted. A rising chime means the microphone is open, and a falling chime
means it has closed.

To type a message instead, start typing. The first key opens a line editor,
Enter sends the line, and the reply is spoken as usual. Lines typed while
the model is still answering are dropped.

## Listening modes

The mode sets how a turn starts:

| Mode | How a turn starts |
|------|-------------------|
| `wake` | You say the wake phrase, and then speak. The default. |
| `vad` | Any speech starts a turn. |
| `ptt` | Space opens the microphone. The turn ends after a pause, or when you press Space again. |
| `text` | You type every message, and the replies are spoken. Needs only the text-to-speech service. |

Any English text works as the wake phrase, with no training needed. The
default is "hey assistant", and `/wake` changes it during a session. Choose a
phrase that the model is unlikely to say, because the client also hears
the speakers.

An utterance ends after 550 milliseconds of silence by default, which
[`talk.vad.silence_ms`](config.md#talkvadsilence_ms) changes. In `ptt`
mode, pressing Space before you speak closes the microphone again.

A clip of 1.5 seconds or less that transcribes to a common filler, such as
"okay", "thanks" or "bye", is dropped, because speech recognition often
hears these in silence. Say a longer phrase, such as "okay, go on".

## Keys and commands

These keys work while the status line shows:

| Key | Effect |
|-----|--------|
| Space or Esc | Stops the reply while the model transcribes, thinks or speaks. In `ptt` mode, Space also opens and closes the microphone. |
| `m` | Mutes or unmutes the microphone, at any time. |
| `q` or Ctrl-D | Quits the client when no reply is in progress. |
| Any other printable key | Opens the line editor, starting the line with that character. |

Because `q`, `m` and Space act at once, a typed message cannot start with
them. A line that starts with `/` runs a command:

| Command | Effect |
|---------|--------|
| `/voice [name]` | Lists the server's voices, or switches to one. |
| `/speed <number>` | Sets the speech speed, from 0.25 to 4. |
| `/mode wake\|vad\|ptt\|text` | Switches the listening mode. |
| `/wake [phrase]` | Shows or changes the wake phrase. |
| `/mute` | Mutes or unmutes the microphone. |
| `/system [text]` | Sets the system prompt, or clears it with no text, and starts the conversation again. |
| `/reset` | Starts the conversation again. |
| `/memory` | Shows and manages the [assistant's memory](assistant.md#memory). |
| `/devices` | Lists the audio devices. |
| `/help` | Lists the commands. |
| `/quit`, `/exit`, `/q` | Quits the client. |

## Interrupting a reply

Space or Esc stops the speech within about 150 milliseconds and cancels
the turn. In `wake` mode, the wake phrase also interrupts, because the
client keeps listening for it while the model answers. The microphone
then opens for your next turn. If you say a stop phrase such as "stop",
"cancel" or "never mind" instead, the client goes back to waiting for the
wake phrase.

The `vad` and `ptt` modes do not listen while the model answers, because
the microphone would pick up the reply and transcribe it. In these modes,
interrupt from the keyboard.

## The assistant by voice

With `talk.brain: assistant`, the [assistant](assistant.md) answers
instead of the plain model. It can call tools from MCP servers during a
turn, and it can remember facts across sessions when `server.embeddings` is
configured (memory is enabled by default once embeddings are set). This
example adds two MCP servers that need no API keys and enables memory:

```yaml
server:
  stt: whisper-turbo
  tts: kokoro
  embeddings: qwen3-embed-0.6b     # Required for memory.
  rerank: qwen3-rerank-0.6b        # Optional. Reorders recalled memories.

talk:
  model: qwen3.8-27b-ud-q6@instruct
  brain: assistant

assistant:
  mcp:
    - name: files
      command: [npx, -y, "@modelcontextprotocol/server-filesystem", "/Users/you/notes"]
    - name: web
      command: [uvx, mcp-server-fetch]
  memory:
    enabled: true
```

Use an absolute path in `command` (gmlx does not expand `~` in MCP server
commands or `env` values). The filesystem server needs Node, and the fetch
server needs uv.
[Assistant](assistant.md) covers choosing a model, the tools and the
memory store.
[Decisions as a tool](assistant.md#decisions-as-a-tool) adds a tool that
answers questions through `/v1/systemone`, and
[Granite Switch](granite-switch.md#a-voice-assistant-that-decides) can
hear, answer and decide in one model.

During a turn, the status line shows each tool as the assistant runs it,
and only the final answer is spoken. After the turn, the assistant stores
what it learned in the background, so memory does not delay the spoken
reply. When you interrupt a tool call, the conversation keeps what you
heard and drops the unfinished call.

## Settings

The [`talk`](config.md#voice) block of the configuration file sets the
model, voice, mode, wake phrase and speech detection thresholds. Most of
its keys have matching flags under [`gmlx talk`](cli.md#gmlx-talk), which
override the file. The [menu bar app](menubar.md#voice-sessions) runs the
same session without a terminal and adds a tap-to-talk hotkey.

To shorten the wait for a reply, change these settings:

| Setting | Effect |
|---------|--------|
| A lower [`talk.vad.silence_ms`](config.md#talkvadsilence_ms), such as 400 | The turn ends sooner after you stop, and a pause in a sentence ends it more often. |
| `stt: whisper-turbo-q4` | Transcription is faster. |
| A lower [`talk.max_tokens`](config.md#talkmax_tokens), such as 512 | Replies are shorter. |

## A remote server and scripts

`--base-url http://host:8080/v1` points the client at another server, and
`--api-key` gives its key. Speech recognition and synthesis then run on
that machine. Without `--base-url`, the client uses your configured
server and starts it when it is down, unless you pass
`--no-start`.

`--once` answers one utterance and exits, with no wake phrase, for scripts
and for checking a setup:

```sh
gmlx talk --once
```
