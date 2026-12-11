# Installation

gmlx needs an Apple Silicon Mac with macOS 26.2 or newer. It does not run on
Intel Macs or Linux. Install it with Homebrew:

```sh
brew install asher/gmlx/gmlx
```

The formula installs gmlx in its own environment with every optional feature
and ffmpeg for speech, audio and video, so no Python setup is needed.
[Image generation](images.md) needs an M3 chip or newer (16 GB of memory, or
32 GB for MiniMax-H3-Image), and [video generation](video.md) needs an M3
chip or newer and 32 GB of memory.

Each model takes several GB of disk space, and the size you can run depends
on your Mac's memory. See [Choosing a model](quickstart.md#choosing-a-model)
for recommendations, then follow the [Quickstart](quickstart.md).

- [uv](#uv)
- [pip](#pip)
- [Optional features](#optional-features)
- [Apple container](#apple-container)
- [Tab completion](#tab-completion)
- [Upgrading](#upgrading)
- [Removing gmlx](#removing-gmlx)

## uv

To install with [uv](https://docs.astral.sh/uv/) instead of the Homebrew
formula, install uv with its standalone installer (or `brew install uv`)
and then install gmlx:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install "gmlx[all]"
```

`gmlx[all]` installs every optional feature except `video` (OpenCV).
[Optional features](#optional-features) shows how to choose individual
extras.

uv puts the `gmlx` command on your PATH and downloads a Python when your
system has none. Voice, speech-to-text on the server, speech output in a
format other than WAV or PCM, and video generation also need ffmpeg
(`brew install ffmpeg` or a static macOS build on your PATH). Video input
needs ffmpeg or the `video` extra.

## pip

To call the [Python API](python.md) from an environment you manage, install
with pip. It needs Python 3.11.1 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install "gmlx[all]"
```

The `gmlx` command exists only while the environment is active. If a new
terminal cannot find it, see
[Troubleshooting](troubleshooting.md#gmlx-command-not-found-in-a-new-terminal).

## Optional features

The core install serves models, loads vision models, computes embeddings,
runs the menu bar app and provides the interactive terminal UI for
`gmlx chat`, `gmlx init` and `gmlx pull`. Optional extras add the remaining
features:

| Extra | Adds |
|-------|------|
| `chat` | Rich markdown rendering in `gmlx chat` |
| `stt` | Speech-to-text on the server, with mlx-whisper |
| `tts` | Text-to-speech on the server, with mlx-audio, for Kokoro, Qwen3-TTS and other speech models |
| `talk` | The voice client [`gmlx talk`](talk.md), with `stt` and `tts` |
| `assistant` | MCP tools for the built-in [assistant](assistant.md) |
| `video` | OpenCV, which reads video input when ffmpeg is missing, and which DeepSeek-VL image input needs. SAM 3 and a few others use it. `gmlx video` does not |
| `all` | Every extra above except `video` |

To add or remove extras with uv, install again and list every extra you
want, because uv keeps only the ones you name:

```sh
uv tool install --force "gmlx[chat,talk]"
```

With pip, `pip install "gmlx[talk]"` keeps the extras you already have. When
a feature is not installed, gmlx prints the command that adds it.

## Apple container

[Container mode](launch-container.md) needs Apple container 1.5 or newer:

```sh
brew install container
```

Apple also publishes a signed installer on its
[releases page](https://github.com/apple/container/releases). Make your
first container launch from a terminal, because it starts the container
service and asks to download its Linux kernel. `gmlx doctor` reports the
installed version.

## Tab completion

gmlx completes commands, flags, model ids and the ports of running servers.
For zsh, add this line to `~/.zshrc`:

```sh
eval "$(gmlx completion zsh)"
```

For bash, add `eval "$(gmlx completion bash)"` to `~/.bashrc`. For fish, add
`gmlx completion fish | source` to `~/.config/fish/config.fish`.

## Upgrading

| Install | Upgrade command |
|---------|-----------------|
| Homebrew | `brew upgrade gmlx` |
| uv | `uv tool upgrade gmlx` |
| pip | `pip install -U gmlx pillow` in its environment (add `opencv-python` if you installed `gmlx[video]`) |

The pip command includes `pillow` (and `opencv-python` if you installed the
`video` extra) because `pip install -U gmlx` does not upgrade existing
decoders on its own.

Before you upgrade, read the Changed, Removed and Security sections of each
newer release in the
[changelog](https://github.com/asher/gmlx/blob/main/CHANGELOG.md). They list
what may need a change to your config or scripts.

A running server keeps the old version until you run `gmlx restart`. The
next server start also updates the gmlx nodes in ComfyUI, and a running
ComfyUI loads them when you restart it. Update ffmpeg with
`brew upgrade ffmpeg`.

## Removing gmlx

1. If you used container mode, follow
   [Removing container data](launch-container.md#removing-container-data)
   first to remove its images, volumes and private homes, because those
   steps run gmlx commands.
2. If you installed the login item, run `gmlx service uninstall`.
3. If you put the gmlx nodes into ComfyUI, run `gmlx comfyui uninstall`.
4. Uninstall the package: `brew uninstall gmlx`, `uv tool uninstall gmlx`,
   or `pip uninstall gmlx mlx-kquant` in its environment.
5. Delete the files that gmlx wrote, listed in
   [Where files are on disk](troubleshooting.md#where-files-are-on-disk),
   and the models you downloaded.

Steps 2 to 4 leave your configuration, caches and models in place, so a
later install finds them again.

If you uninstalled gmlx before step 3, the gmlx nodes in ComfyUI report that
gmlx is not installed and print the two paths to delete: the `comfyui-gmlx`
link in the `custom_nodes` folder of each ComfyUI install, and
`~/.local/share/gmlx/comfyui`.
