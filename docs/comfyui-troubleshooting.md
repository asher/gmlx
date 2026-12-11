# ComfyUI troubleshooting

Fixes for the gmlx node pack in [ComfyUI](comfyui.md). Run
`gmlx comfyui status` or [`gmlx doctor`](cli.md#gmlx-doctor) first to
check each ComfyUI install. General server and model issues are in
[Troubleshooting](troubleshooting.md).

## Video encode does not fit in memory

Triggered by `a video encode ... does not fit in memory beside the models now loaded`.

The server answers 400 when the gmlx video VAE cannot encode a first or
last frame or an image guide, or a part of a guide video, beside the
models it holds. The nodes send a long guide video in parts of up to 124
frames, and the message gives the memory the frame or the part needs,
the memory free and, for a part, the largest part that fits now. The
nodes then send the parts that remain, from the first frame of the
refused part on, in parts of that size, and stop if one is refused
again. When no part fits, unload chat models with
[`POST /unload`](api.md#endpoints) or make the clip smaller.

## `no ComfyUI found`

`gmlx comfyui install` and `gmlx launch comfyui` found no ComfyUI in the
places that [Put the gmlx nodes into ComfyUI](comfyui.md#put-the-gmlx-nodes-into-comfyui)
lists. Get ComfyUI as [Get ComfyUI](comfyui.md#get-comfyui) shows, or pass
`--comfyui-dir` with the folder that holds it.

## `found ... ComfyUI installs`

More than one ComfyUI is on this Mac. Run the command again with
`--comfyui-dir` and one of the folders it lists, once for each ComfyUI that
should have the gmlx nodes.

## `is not a ComfyUI folder`

The folder that `--comfyui-dir` names has neither ComfyUI's `main.py` nor a
`custom_nodes` folder. Pass the folder you cloned ComfyUI into, or a Comfy
Desktop install folder.

## `comfyui.json is not a JSON object`

The settings file that the gmlx nodes read, `~/.config/gmlx/comfyui.json`
or the file that `GMLX_COMFY_SETTINGS` names, does not parse, often after
a hand edit left a trailing comma. It may hold your own `base_url` and
`api_key`, so `gmlx comfyui` leaves it as it is. Fix the file, or move it
aside, and run the command again.

## `has no Python environment of its own`

`gmlx launch comfyui` runs ComfyUI on the Python of a `.venv` or `venv`
folder inside it. Create one with the commands the message prints.

## `is older than ..., the oldest the gmlx nodes run on`

The gmlx nodes need a newer ComfyUI. The message gives the steps for that
kind of ComfyUI, such as `git -C ~/ComfyUI pull` for a clone. Update it,
then run `gmlx comfyui install` again. The old ComfyUI desktop app cannot
update that far, so install Comfy Desktop in its place.

## `is older than ..., which the nodes need`

`gmlx comfyui status` and `gmlx doctor` found a ComfyUI that has the gmlx
nodes but is older than they need, such as after a gmlx upgrade raised the
oldest ComfyUI they run on. The nodes may show as `(not loaded)` there.
Update that ComfyUI as [`is older than ..., the oldest the gmlx nodes run on`](#is-older-than--the-oldest-the-gmlx-nodes-run-on) describes, then restart it.

## `the ComfyUI version in ... is unknown`

The ComfyUI folder has no `comfyui_version.py`, so `install` cannot check
the version. The nodes are installed, and they load on ComfyUI 0.37 or
newer.

## `is newer than ..., the newest this gmlx was tested on`

The nodes are installed and usually work. When a change in that ComfyUI
breaks them, they show as `(not loaded)`, as [`do not load on ComfyUI`](#do-not-load-on-comfyui-and-the-gmlx-nodes-show-not-loaded) describes.

## `carries a signed policy`

A Comfy Desktop build with a signed policy can refuse custom nodes that the
policy does not list. If the gmlx nodes do not show in ComfyUI, ask whoever
manages the build to allow them, or use a Comfy Desktop install without a
policy.

## `the folder that was there moved to`

`custom_nodes` held a folder named `comfyui-gmlx`, such as a clone of the
old ComfyUI-gmlx repository. `install` moved it into `custom_nodes/.disabled`,
where ComfyUI skips it. Delete it when you no longer need it.

## `runs its own ComfyUI, so launch does not start it`

The ComfyUI that `launch` found is a Comfy Desktop install or the old
desktop app. `launch` put the gmlx nodes into it. Start the app, or restart
it, from the Dock.

## `has no main.py, so launch cannot start ComfyUI from it`

`launch` put the gmlx nodes into that folder, but it holds no ComfyUI to
start. Start that ComfyUI the way you installed it, or pass
`--comfyui-dir` with the folder that holds `main.py`.

## `do not load on ComfyUI`, and the gmlx nodes show `(not loaded)`

A ComfyUI update changed a part of ComfyUI that this version of the nodes
uses. Running one of them gives this error, which names the change and the
command that upgrades gmlx, such as `brew upgrade gmlx`. Upgrade, run
`gmlx comfyui install` and restart ComfyUI. When the error says the nodes
need a newer ComfyUI, update ComfyUI in its place and restart it. The
terminal or log of ComfyUI holds the full error.

## Step contract mismatch between server and nodes

Triggered by `the server speaks step contract`, `the server names no step contract`, or `the server needs a client of step contract`.

The server and the gmlx nodes come from gmlx versions too far apart to
work together. The message names the step to take. When the server is the
older one, restart it with `gmlx restart`, and upgrade gmlx if it stays
older. When the nodes are older, restart ComfyUI so it loads the nodes of
the gmlx the server runs, and run `gmlx comfyui install` if they stay
older.

## `the server runs gmlx ... and these nodes are from gmlx ...`

The server and the nodes come from two gmlx versions. When the server is
newer, restart ComfyUI so it loads the new nodes, and run
`gmlx comfyui install` if they stay old. When the nodes are newer, run
`gmlx restart`.

## `the gmlx server at ... has no image model`

The loader names a model that the server's config does not have, such as
the model of an example workflow you have not pulled. Run the `gmlx pull`
command that the message gives, then run the workflow again. When the
message says the server has that model under another id, pick that id in
the loader's `model_name` list. To use a model you already have, pick it
in the list.

## `gmlx serve` failed (exit ...)

The loader started `gmlx serve` because no server answered, and the server
stopped before it was ready. The message ends with what `gmlx serve`
printed and the end of the server's log, which name the cause. A message
that says the server stopped before it answered has the same cause. Fix
that, then run the workflow again, or start the server yourself with
`gmlx serve` to see the whole output.

## `a server answers at ..., but it is not a gmlx image server`

Another server, such as llama-server, listens at the address the loader
uses and has no gmlx image step routes, or its answer to the handshake is
not a gmlx one. Set the loader's `server_url` to the gmlx server's
address, which `gmlx status` shows. When the address is a gmlx server,
its `server.image.steps_api` is off: turn it on and run `gmlx restart`.

## `the capabilities handshake was refused (401)` or `(403)`

A gmlx server answered and refused the nodes. With 401, the server has an
API key: set `GMLX_API_KEY`, or `api_key` in the nodes' settings file.
With 403, the server takes step requests from its own Mac only: run
ComfyUI there, or set `server.image.steps_remote` in the server's config.

## `gmlx is not installed`

The nodes found neither the `gmlx` command that `install` recorded nor one
on `PATH`, or the one they found does not run. Install gmlx again and run
`gmlx comfyui install`, or remove the nodes by deleting the two paths the
message names: the `comfyui-gmlx` link in `custom_nodes` and
`~/.local/share/gmlx/comfyui`.

## `the pack copy is missing` or `the pack copy is from gmlx`

`gmlx comfyui status` and `gmlx doctor` found the copy of the nodes gone or
from another gmlx version than the one that runs. Run
`gmlx comfyui install`.

## `folder missing; run gmlx comfyui install`

A ComfyUI that the record lists is gone: deleted, moved, or on a drive that
is not mounted. A drive that comes back needs nothing, since its link
points at the copy that gmlx keeps current. For a ComfyUI that is gone for
good, run `gmlx comfyui install`. It removes the folder from the record and
says so, then installs into the other ComfyUI folders it has or finds.
When it finds no other ComfyUI, it stops with `no ComfyUI found`, and when
it finds several, it lists them. The record is clean either way, so status
and `gmlx doctor` stop naming the folder. Running
`gmlx comfyui uninstall --comfyui-dir DIR` with its path removes it from
the record without installing anything. If the folder comes back, run
`gmlx comfyui install --comfyui-dir DIR` to record it again.

## Broken or replaced comfyui-gmlx link in custom_nodes

Triggered by `missing; run gmlx comfyui install`, `elsewhere; run gmlx comfyui install`, or `folder; run gmlx comfyui install`.

The `comfyui-gmlx` entry in that ComfyUI's `custom_nodes` is gone
(`missing`), links to something other than the gmlx copy (`elsewhere`), or
is a real folder (`folder`), such as one a hand copy put there.
`gmlx comfyui install` puts the link back and moves such a folder into
`custom_nodes/.disabled`.

## ComfyUI-Manager says `Not a git repository`

ComfyUI-Manager lists the gmlx nodes as an unknown pack, and updating them
there fails, since they are a link to the copy that gmlx keeps, not a git
clone. They update with gmlx: upgrade gmlx, and the next `gmlx serve`,
`gmlx launch comfyui` or `gmlx comfyui install` brings the new nodes.
Restart ComfyUI after that.

## `could not refresh the ComfyUI node pack`

The server could not replace the copy of the nodes, and it started anyway.
The message names the cause, such as a full disk. Fix it, then run
`gmlx comfyui install`.

## `replaced the gmlx nodes from gmlx ... with those of the older gmlx`

An older gmlx ran `install` or a server start after a newer one, so the
nodes are now the older version. Run the newer gmlx, or upgrade.

## `the server offers no image model`

`gmlx launch comfyui` found a server with no image model.
`gmlx pull z-image-turbo` downloads one and adds it to the running server.
