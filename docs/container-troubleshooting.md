# Container and agent troubleshooting

Fixes for [Container mode](launch-container.md) and
[Custom agents](launch-agents.md). Run
[`gmlx doctor`](cli.md#gmlx-doctor) and `gmlx launch --list` first.
General server and model issues are in
[Troubleshooting](troubleshooting.md).

## Container mode

### A launch stops on a malformed launch block

The `launch` block of your config does not load, and the message names the
file and the problem. Fix the block, or pass `--no-container` to run the
client on the Mac meanwhile. The server ignores a broken `launch` block and
loads the rest of the file.

### Launch refuses a mount through a symbolic link

A `--mount` or [`mounts`](config.md#launchcontainermounts) path is, or passes
through, a symbolic link. Write the real path that the message gives
instead, for example `/private/tmp/x` for `/tmp/x`.

### No Mac port is free for a browser app

`no Mac port from 3100 to 3199 is free` means other projects keep every
browser app port. The message names projects you used longest ago, each with
the `--remove-home` command that frees its port. Run one, or stop another
program that uses a port, and launch again.

### Launch says Apple container has no Linux kernel

Apple container needs a Linux kernel, about 700 MB, before any container can
start. A launch in a terminal asks to download it. A launch from a script
has no terminal to ask in, so it stops and names one command to run:

- `container system start --enable-kernel-install` when the container
  service is not running.
- `container system kernel set --recommended` when it runs.

Run it, then launch again. If you answered no, or the download failed, the
next launch in a terminal asks again.

### A container command gave no answer

The container service is stuck. Run `container system stop`, then
`container system start`, and try again.

### A leftover container of another session keeps running

A launch that was killed left its container running, and the message gives
the `container stop` command. The container holds its memory until it
stops, so run that command. `gmlx launch --list` lists these containers too.

### A volume is in use

[A volume serves one container at a time](container-access.md#volumes).
Stop the other session first. To give each project its own volume, list the
volume under the client rather than directly under `launch.container`.

### Apple's image builder cannot start without Rosetta

Apple container starts its image builder with Rosetta by default, and this
Mac has no Rosetta. `launch` turns that setting off in
`~/.config/container/config.toml`. Run `container system stop` so the
service reads the change, and launch again.

### Launch refuses to build while the builder forwards your SSH agent

The image builder was started with your SSH agent, which every build could
use. Run `container builder stop`, and the next launch starts a builder
without it.

### The image build fails

One step of the image build failed, and the build output above the message
shows which. For a package in
[`packages`](config.md#launchcontainerclientspackages), check that Debian 13
has a package by that name. For a step in your own Containerfile, fix the
file. Otherwise launch again with `--rebuild`.

### The image build cannot reach the network

A VPN that sends all traffic through its tunnel is the usual cause. The Mac
stays online, but containers get no connection out. Disconnect the VPN, or
turn on its setting that allows local network access, and launch again. A
running client also has no internet while the VPN is on, but it still
reaches the gmlx server.

### An image has no `linux/arm64` variant

Container mode runs only Linux on arm64 images. Use an arm64 or
multi-platform tag, or build one with
[`build`](config.md#launchcontainerclientsbuild).

### A command is not in the image

The launch stops with one of these messages:

```text
[launch] <name> is not on the image's PATH (<search path>). Install it in the image, or set launch.container.clients.<client>.command.
[launch] <path> is not an executable file in this image. The image needs the command it runs.
```

The image lacks the client or the command in
[`command`](config.md#launchcontainerclientscommand). Install it in the
image, as [Custom container images](container-images.md) shows, or fix the
`command` list. The second form is for a command written as a path. Other
messages name a specific problem:

| Message | Fix |
|---------|-----|
| `has no execute bit` | Add `RUN chmod 755 <file>` to the Containerfile. |
| `names X in its #! line, which is not in the image` | Install the interpreter, or change the script's `#!` line. |
| `ends in a carriage return` | Convert the script to Unix line endings, for example with `dos2unix`. |
| `env receives it as one command name` | Write `#!/usr/bin/env -S tool --flag`. |
| `Exec format error` | Install an arm64 build, or add a `#!` line to the script. |
| `its #! interpreter or its program loader is not in the image` | The program is built for another system, such as glibc in a musl image. |

### Launch will not follow a file in the private home

The client can put links in its [private home](container-access.md#the-private-home),
so `launch` never follows one there. Delete the path the message names, or
remove the home with `gmlx launch <client> --remove-home`, and launch again.

### A pasted file path reaches the client unchanged

`launch` left the path as it was. The session log,
`~/.cache/gmlx/launch/last-<client>-<project>.log`, has a `paste:` line with
the reason. Folders, links, files in protected folders and paths inside
other text stay as they are, as
[Pasting files and images](container-access.md#pasting-files-and-images)
lists. If macOS denied your terminal app access to the file, allow it in
Privacy & Security in System Settings and paste again.

### The clipboard image paste fails in a container

The client read the clipboard without a press of its paste key first. Press
Ctrl-V, or Alt-V in hermes, in the session's terminal, and paste within 10
seconds. A `--shell` or a joined copy started without a terminal has no
clipboard access.

### A container launch waits with no output

macOS is asking whether the container may read a protected folder, such as
`~/Documents`. Look for the prompt behind other windows, or launch from a
folder outside the protected places.

### A request from a container gets 403 peer_not_allowed

An Apple container localhost domain sends container traffic to the Mac's
`127.0.0.1`, and the server refuses it. Launch sessions need no such domain,
so remove it with `sudo container system dns delete <domain>`.

### The Mac runs out of file handles

A session that reads a very large shared folder holds a Mac file handle for
each file. Stop the session to release them, and share a narrower folder.

### Postgres refuses the data folder on a share

Every file in a share belongs to root in the container, which Postgres does
not accept. Put the data on a volume, as the
[Postgres](container-recipes.md#postgres) recipe shows.

### Packages installed in `--shell` are gone at the next launch

Only the project folder, the private home and volumes are kept. Add the
package to the image with [`packages`](container-images.md#extra-packages).

## Custom agents

### An agent name is refused

The name breaks a rule of [`launch.agents`](config.md#launchagents), such as
being a client's name or longer than 32 characters. The message names the
rule. Rename the agent.

### An agent cannot start because the container has no command

The `command` does not match a script that uv installed. Make
[`command`](config.md#launchagentscommand) match an entry in the project's
`[project.scripts]`. If the project is not a package, uv installs no
scripts, so add a `[build-system]` table, as `uv init --package` writes it.

### A source elsewhere fails with No module named

The project is not a package, so Python cannot import it from another
folder. Add a `[build-system]` table and a `[project.scripts]` entry, as
`uv init --package` writes them, or launch from the project folder.

### A read-only source fails with Read-only file system

The message names an `.egg-info` folder:

```text
could not create 'src/<name>.egg-info': Read-only file system
```

The build backend, usually setuptools, writes this folder into the
read-only source. Switch the project's `[build-system]` to hatchling or
uv_build, or launch from the source folder.

### uv says the lockfile needs to be updated

The agent stops with one of these messages:

```text
The lockfile at `uv.lock` needs to be updated, but `UV_LOCKED=1` was provided
Unable to find lockfile at `uv.lock`, but `UV_LOCKED=1` was provided
```

The [source folder](launch-agents.md#the-source-folder) is read-only, so uv
cannot write `uv.lock`. Launch the agent once from its source folder, where
uv can write the lock, then launch it as before. You can also run `uv lock`
in a `--shell` opened from the source folder.

### An agent's first launch fails under network none

uv cannot install the environment without a network. Launch once with
`--network default` in each project folder, then turn the network off. See
[Offline launches](launch-agents.md#offline-launches).
