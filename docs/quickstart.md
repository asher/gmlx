# Quickstart

With gmlx [installed](installation.md), create a configuration file and
pick a model that fits your Mac:

```sh
gmlx init --models-dir ~/models
gmlx pull
```

`gmlx init` writes a [configuration file](config.md) that lists your models
and model folders. Run it with no flags for an interactive wizard that scans
the folders where you already keep models.

`gmlx pull` with no name opens a picker of recommended models sized for your
Mac's memory. You can also pull by name, such as `gmlx pull gemma-4-12b` on
a 16 GB Mac or `gmlx pull qwen3.8-27b` on 32 GB and up. `pull` registers
each model under a short alias (`qwen3.8-27b`) beside its file-derived id
(`qwen3.8-27b-ud-q6`), and every command accepts either name in place of a
file path. See [Choosing a model](#choosing-a-model) for each memory tier.

- [Running a model](#running-a-model)
- [Serving models](#serving-models)
- [Sending requests](#sending-requests)
- [Choosing a model](#choosing-a-model)
- [Connecting a client](#connecting-a-client)
- [Next steps](#next-steps)

## Running a model

Give the model a prompt, or chat with it in the terminal:

```sh
gmlx run qwen3.8-27b --prompt "Explain entropy in one paragraph."
gmlx chat qwen3.8-27b
```

In chat, type `/help` for commands, press Esc to stop a reply, and type
`/exit` to quit. Both commands also accept the path of a
[GGUF](glossary.md#gguf) file with no configuration file. See
[Chat](chat.md) for sessions, media attachment and themes.

Both start from the sampling values that the model's publisher recommends.
An intent after the id picks the values for one kind of task:

```sh
gmlx chat qwen3.8-27b@instruct
```

`gmlx profiles` lists the intents of each family.

## Serving models

A server keeps models loaded and answers requests from any app:

```sh
gmlx serve
```

The server starts in the background on port 8080, and on a Mac desktop the
[menu bar app](menubar.md) opens with it. A model you pull while it runs is
available at once. These commands manage it:

| Command | Result |
|---------|--------|
| `gmlx list` | Lists the model ids in the configuration file |
| `gmlx status` | Shows the server's process id, uptime and URL |
| `gmlx ps` | Lists the loaded models |
| `gmlx logs -n 20 -f` | Shows the last 20 log lines and follows the log |
| `gmlx stop` | Stops the server |

## Sending requests

The server answers the OpenAI Chat Completions, OpenAI Responses and
Anthropic Messages APIs on one port. Send a request with the model's id:

```sh
curl localhost:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "Explain entropy in one paragraph."}]
}'
```

Add `"stream": true` to stream the reply. Intents work here too, as in
`"model": "qwen3.8-27b@coding"`. The OpenAI Python client works
unchanged:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
reply = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "Explain entropy in one paragraph."}],
)
print(reply.choices[0].message.content)
```

Tool calls, structured output, log probabilities and images also work. See
the [HTTP API](api.md) for every route and request field.

## Choosing a model

Running `gmlx pull` with no arguments shows each recommended model's
download size, whether it reads images, and how much context it leaves room
for on your Mac. Pick one interactively, or pull by name:

```sh
gmlx pull
gmlx pull gemma-4-12b
gmlx chat gemma-4-12b
```

The first recommendation at each memory size:

| Mac memory | Model | Command |
|------------|-------|---------|
| 8 GB | Ternary Bonsai 2 9B | `gmlx pull ternary-bonsai-2-9b` |
| 16 GB | gemma-4-12B | `gmlx pull gemma-4-12b` |
| 24 GB | gemma-4-26B-A4B | `gmlx pull gemma-4-26b-a4b` |
| 32, 48, 64 or 96 GB | Qwen3.8-27B | `gmlx pull qwen3.8-27b` |
| 128, 192 or 256 GB | Qwen3.8-Flash-Next | `gmlx pull qwen3.8-flash-next` |
| 512 GB | DeepSeek-V4.1-Flash | `gmlx pull deepseek-v4.1-flash-1017` |

`gmlx pull --list` prints every recommended model with its download size
and what it is good for, and the [pull reference](cli.md#gmlx-pull) lists
them all.

A model needs memory for roughly its file size plus its
[KV cache](glossary.md#kv-cache), which grows with the conversation.
[Memory and the KV cache](memory.md) shows how to estimate and shrink it.
Mixture-of-experts models larger than RAM still run by streaming experts
from disk. See [Models larger than memory](streaming.md).

Any GGUF on Hugging Face pulls by reference. To see which files of a
repository fit your Mac before you download one:

```sh
gmlx validate hf:unsloth/Qwen3-4B-GGUF
```

Gated repositories need a Hugging Face token (see
[Troubleshooting](troubleshooting.md#a-gated-or-private-repo-will-not-download)).
Models you already have from LM Studio or llama.cpp run as they are. See
[Migrating from other tools](migrating.md) for what else carries over.

## Connecting a client

`gmlx launch` connects a coding agent or chat app to your server. For
example, install the pi coding agent and launch it against your local model:

```sh
npm install -g @earendil-works/pi-coding-agent
gmlx launch pi --model qwen3.8-27b
```

`launch` starts the server if it is not running, writes the server into
pi's settings, and starts pi. See [Agents and chat apps](launch.md) for the
other supported clients.

To run pi in an Apple container instead, pass `--container`:

```sh
gmlx launch pi --container --model qwen3.8-27b
```

The container sees only the current folder, and gmlx preinstalls pi inside
it. This requires [Apple container](installation.md#apple-container). See
[Container mode](launch-container.md) for details.

## Next steps

- [Configuration](config.md): profiles, aliases, the prompt cache and memory
  limits.
- [Voice chat](talk.md): `gmlx talk` answers spoken questions aloud.
- [Image generation](images.md): images from a text prompt, on the command
  line, from an app or in ComfyUI.
- [Video generation](video.md): clips with sound from a text prompt, on the
  command line.
- [Menu bar app](menubar.md): the server's status, models and voice
  sessions in the macOS menu bar.
- [Performance tuning](performance.md): speculative decoding, KV cache
  quantization and other speed settings.

When something fails, run `gmlx doctor`. It checks the runtime, the
configuration file, the model paths and the services, and gives a fix for
each problem. [Troubleshooting](troubleshooting.md) covers common failures.
