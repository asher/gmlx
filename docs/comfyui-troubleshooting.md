# ComfyUI troubleshooting

Fixes for the gmlx node pack in [ComfyUI](comfyui.md). Run
`gmlx comfyui status` or [`gmlx doctor`](cli.md#gmlx-doctor) first to
check each ComfyUI install. General server and model issues are in
[Troubleshooting](troubleshooting.md).

## Video encode does not fit in memory

Triggered by `a video encode ... does not fit in memory beside the models now loaded`.

The server returns HTTP 400 when the gmlx video VAE cannot encode a
keyframe, image guide or guide-video chunk alongside loaded models.

The nodes upload long guide videos in chunks of up to 124 frames. If a
chunk does not fit, the error reports the required memory, free memory and
the largest chunk that currently fits, and the nodes automatically retry
from that frame using the smaller chunk size. If even the minimum chunk
cannot fit, unload chat models with [`POST /unload`](api.md#endpoints) or
reduce the clip size.

## `no ComfyUI found`

`gmlx comfyui install` and `gmlx launch comfyui` found no ComfyUI in the
default locations (see
[Put the gmlx nodes into ComfyUI](comfyui.md#put-the-gmlx-nodes-into-comfyui)).
Install ComfyUI first (see [Get ComfyUI](comfyui.md#get-comfyui)), or pass
`--comfyui-dir` pointing to your ComfyUI folder.

## `found ... ComfyUI installs`

More than one ComfyUI install exists on your Mac. Run the command again
with `--comfyui-dir` for each folder you want to install the gmlx nodes
into.

## `is not a ComfyUI folder`

The folder passed to `--comfyui-dir` contains neither ComfyUI's `main.py`
nor a `custom_nodes` folder. Pass your ComfyUI clone folder or Comfy
Desktop install folder.

## `comfyui.json is not a JSON object`

The node settings file (`~/.config/gmlx/comfyui.json` or the path in
`GMLX_COMFY_SETTINGS`) failed to parse, often because of a trailing comma
from a manual edit. Because it may contain your own `base_url` and
`api_key`, `gmlx comfyui` leaves it untouched. Fix the JSON or move the
file aside, then rerun the command.

## `has no Python environment of its own`

`gmlx launch comfyui` runs ComfyUI on the Python of a `.venv` or `venv`
folder inside it. Create one with the commands the message prints.

## `is older than ..., the oldest the gmlx nodes run on`

The gmlx nodes need a newer ComfyUI. The message gives the steps for that
kind of ComfyUI, such as `git -C ~/ComfyUI pull` for a clone. Update it,
then run `gmlx comfyui install` again. The old ComfyUI desktop app cannot
update that far, so install Comfy Desktop in its place.

## `is older than ..., which the nodes need`

`gmlx comfyui status` and `gmlx doctor` found a ComfyUI install whose
version is older than the gmlx nodes require (for example after a gmlx
upgrade raised the minimum ComfyUI version). The nodes may show as
`(not loaded)`. Update ComfyUI using the steps under
[`is older than ..., the oldest the gmlx nodes run on`](#is-older-than--the-oldest-the-gmlx-nodes-run-on),
then restart it.

## `the ComfyUI version in ... is unknown`

The ComfyUI folder has no `comfyui_version.py`, so `install` cannot check
its version. The nodes still install and load on ComfyUI 0.37 or newer.

## `is newer than ..., the newest this gmlx was tested on`

The nodes install and usually work. If a ComfyUI change breaks them, they
appear as `(not loaded)` (see
[`do not load on ComfyUI`](#do-not-load-on-comfyui-and-the-gmlx-nodes-show-not-loaded)).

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

A recorded ComfyUI folder is missing because it was deleted, moved, or
lives on an unmounted drive. If the drive comes back later, nothing needs
to be done because the symlink still points to gmlx's current node copy.

If the ComfyUI install is gone permanently, run `gmlx comfyui install` to
prune it from the record and refresh any remaining installs (or run
`gmlx comfyui uninstall --comfyui-dir DIR` to remove just that entry from
the record without installing elsewhere). If you restore the folder later,
run `gmlx comfyui install --comfyui-dir DIR` to register it again.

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
