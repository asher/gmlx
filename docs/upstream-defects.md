# Upstream defects

Defects of stock dependencies that gmlx guards against in its own code. Each entry gives the
dependency and the versions seen, what goes wrong, the smallest repro, the guard and the test
that fails without the guard. An entry stays until no supported version of the dependency has
the defect.

## `mx.addmm` misreads a first argument of one column on the GPU

- Dependency: mlx 0.32.2, 0.32.3 and 0.32.5, GPU streams. The CPU stream is right.
- Affected: `mx.addmm(c, a, b)` whose result has one column and more than one row, so c is
  [..., M, 1] with M above 1, when c is a view whose M values are not consecutive in memory: a
  column of a wider array, every second row of a taller one, reversed rows, a transposed row.
  float32, float16 and bfloat16, lazy or evaluated c, with or without batch dims.
- What goes wrong: the op reads c at a fixed step from its first element that is not the row
  stride of c. For a column of a wider array it returns the elements that follow c[0, 0] in its
  row, one per output row. For a transposed row it reads past the buffer. No error is raised, and
  `a @ b` is added to the wrong values.
- Not affected: a c of two or more columns, or of one row, in any view; a dense c; a and b in
  any view; `a @ b + c`.

Smallest repro:

```python
import mlx.core as mx

wide = mx.arange(21, dtype=mx.float32).reshape(3, 7)
c = wide[:, 3:4]  # [3, 1], the values 3, 10, 17
a, b = mx.zeros((3, 2)), mx.zeros((2, 1))
print(mx.addmm(c, a, b).reshape(-1))  # GPU: [3, 4, 5]
print(mx.addmm(c, a, b, stream=mx.cpu).reshape(-1))  # [3, 10, 17]
print(mx.addmm(mx.contiguous(c), a, b).reshape(-1))  # GPU: [3, 10, 17]
```

- Where gmlx meets it: a LoRA layer adds its delta to the base output with `mx.addmm`, the base
  output as c. That is `LoRAKQuantLinear` in `gmlx/load/modules.py` for a text model and the
  pair placements of `gmlx/image/lora/install.py` for an image model, where a pair on a band of
  one output column adds into a one-column slice of the base output.
- Guard: `addmm` in `gmlx/mlx_guards.py`, which the three call sites use. A c of one column and
  more than one row goes in as `c.reshape(-1).reshape(c.shape)`, which copies a view to dense
  memory, gives a transposed row the strides of its shape and costs a dense c nothing.
  `mx.contiguous(c)` is not enough: a transposed row is consecutive in memory, so it passes
  through unchanged and is still misread. A c of two or more columns, or of one row, goes in as
  it is, so the graph of a layer wider than one output is unchanged.
- Test: `tests/test_mlx_guards.py`. It verifies the guard on each kind of view, a text LoRA layer
  of one output over a column of a wider array and an image LoRA band of one output column
  against a float64 sum, and checks that a wider c reaches the stock op as the same array.

## mlx 0.32.5 changes that are not defects

Changes of mlx 0.32.5 that move results without making them wrong. gmlx guards none of them.

- `mx.addmm`, and so a Linear with a bias, adds the bias in float32 on its gemv path, the one
  of a single row such as a decode step, and rounds once. mlx 0.32.3's gemv rounded twice; its
  GEMM path already rounded once. bfloat16 and float16 goldens of a Linear with a bias on one
  row can move. The gpt-oss MoE router is such a layer: in a raw greedy decode of gpt-oss-20b
  it flips an exact bfloat16 logit tie at step 4, and one side of the tie runs into a loop of
  " ..." that the model itself predicts. `tests/gen/test_long_context.py` decodes gpt-oss and
  beam from a chat turn for that reason.

## `mx.pad` misplaces its input past 2^31 output elements on the GPU

- Dependency: mlx 0.32.3, which mlx-kquant 0.5 pins, measured on GPU streams. 0.32.4 has the same
  code. The CPU stream is right. 0.32.5 carries the fix, afc03c5 (#4744), and the repro below is
  right there.
- Affected: `mx.pad` in the constant mode, when the output holds more than 2^31 elements, the input
  holds at most INT32_MAX, and the input's last element lands more than INT32_MAX elements past
  its first one in the output. That takes a padded axis after a non-unit one, such as the token axis
  of [B, H, S, D] keys, or the width of an image of more than one row. Any dtype.
- What goes wrong: the op fills the output and copies the input into a view of it that has the
  output's strides and the input's element count. The copy picks 32-bit offsets from that count, so
  each element whose offset from the start of the view passes INT32_MAX is written 2^32 elements
  below its place, outside the output, and its place keeps the fill. In two of gmlx's three
  measurements those writes landed on the op's own input, so a later read of the input is wrong
  too. No error is raised.
- Not affected: an output of at most 2^31 elements; an input of more than INT32_MAX elements, which
  gets 64-bit offsets; a pad of the first non-unit axis only; the edge, reflect and symmetric modes,
  which build the output from slice updates; a slice update into the output (`out[:, :16] = x`),
  which offsets from the start of the whole output.

Smallest repro (a 2 GiB output):

```python
import mlx.core as mx

rows, width = 65600, 32768
x = (mx.arange(rows) % 251).astype(mx.uint8)[:, None] + mx.zeros((1, 16), mx.uint8)
want = (mx.arange(rows) % 251).astype(mx.uint8)
out = mx.pad(x, [(0, 0), (0, width - 16)])  # [65600, 32768], 2.1e9 elements
print((out[:, 0] != want).sum())  # GPU: 64, the rows from 65536
out = mx.pad(x, [(0, 0), (0, width - 16)], stream=mx.cpu)
print((out[:, 0] != want).sum())  # 0
out = mx.zeros((rows, width), mx.uint8)
out[:, :16] = x  # a slice update
print((out[:, 0] != want).sum())  # 0
```

- Where gmlx meets it:
  - `BatchKVCache.extend` in `gmlx/cache/kv_cache.py` pads the keys and values of each side to the
    joint width when rows join a decoding batch of `gmlx serve`. With 4 KV heads of 256, as on
    Qwen3.5-4B and 9B, a row of 293,377 tokens that joins 7 rows at 293,376 is the first that
    passes. That is past the trained context, which the server admits.
  - `BatchRotatingKVCache.extend` in the same file pads the caches of sliding-window layers the same
    way. A joining row's buffer is its window plus its last prefill call, which a model that keeps
    only the last logits runs whole, so it widens with `--prefill-step-size`. On gemma-4-31B served
    text-only, with 16 KV heads of 256 in a window of 1024, `GMLX_DECODE_BATCH=32` and
    `--prefill-step-size 16384`, a prompt of 32,306 tokens that joins 31 decoding rows is the first
    that passes. At the default 8 rows gemma-4-26B-A4B passes with a step of 262,144 and a prompt of
    152,502 tokens. `--max-kv-size` does not build these caches in `gmlx serve`.
  - `BatchQuantizedKVCache.extend` in the same file pads the packed keys and values and their scales
    and biases the same way under `--kv-bits` with `--kv-quant-scheme uniform`. On gemma-4-26B-A4B
    at 8 bits, with 2 KV heads of 512 in its global layers and `GMLX_DECODE_BATCH=64`, a row of
    129,537 tokens that joins 63 decoding rows is the first that passes.
  - `Downsample` in `gmlx/image/vae/flux1_ae.py` pads the bottom and the right of the FLUX.1 VAE
    encoder's 128 channels. Up to 8192 a side, 38 canvases from 16,771,072 to 16,776,960 pixels
    pass, 4080x4112 and 4064x4128 among them. `gmlx image` reaches them with an init image, which it
    cuts down to whole multiples of the stride.
- Guard: `pad` in `gmlx/mlx_guards.py`, which all four call. Past 2^31 output elements it builds
  the output as the fill with the input written in by a slice update. At or under 2^31 it is the
  stock op, so the graph of every smaller shape is unchanged. At the tested shapes it holds the
  stock op's memory peak. It stays until an A/B on these shapes shows the stock op of 0.32.5
  right.
- Test: `test_a_row_joining_a_batch_past_2_31_elements_keeps_every_key`,
  `test_a_row_joining_sliding_window_rows_past_2_31_elements_keeps_every_key` and
  `test_a_row_joining_a_quantized_batch_past_2_31_elements_keeps_every_key` in
  `tests/cache/test_kv_past_int32.py`, and
  `test_a_vae_downsample_past_2_31_elements_keeps_every_pixel` in
  `tests/image/test_image_past_int32.py`. Each runs the caller at the first shape that passes, on
  a real Apple GPU, and checks every element of the output and of the inputs against a formula.
  With the stock op, the first leaves 12,058,624 keys of batch row 6, head 3 at the fill and writes
  as many over the 7 rows' own keys. The second leaves 48,896 keys of batch row 30, head 15 at the
  fill. The third leaves the 2,228,224 packed words of the keys of batch rows 61 and 62 at the
  fill. The fourth leaves 489,344 elements of the last image row at the fill and writes 472,960 of
  them over the start of x. `test_pad_takes_a_slice_update_only_past_the_limit` in
  `tests/test_mlx_guards.py` holds the routing on small arrays in every run, and
  `tests/cache/test_kv_guard_calls.py` and `tests/image/test_image_guard_calls.py` fail in every run
  when a caller calls the stock op instead. The past-limit tests are nightly. `tests/past_int32.py`
  runs them one at a time, on a real Apple GPU with a recommended working set of at least 39 GiB,
  twice the largest test's footprint, so `gate.py run --full` on such a Mac covers them.

## `mx.concatenate` misplaces an input past 2^31 output elements on the GPU

- Dependency: mlx 0.32.3, which mlx-kquant 0.5 pins, measured on GPU streams. 0.32.4 has the same
  code. The CPU stream is right. 0.32.5 carries the fix, df46f58 (#4758), and the repro below is
  right there. `mx.stack` on a later axis goes through concatenate.
- Affected: `mx.concatenate` when the output holds more than 2^31 elements, an input holds at most
  INT32_MAX, and that input's last element lands more than INT32_MAX elements past its first one in
  the output. That takes a joined axis after a non-unit one, such as the token axis of [B, H, S, D]
  keys or the last axis of [1, L, D] rows. Any dtype.
- What goes wrong: the op copies each input into a view of the output that has the output's strides
  and the input's element count, and picks 32-bit offsets from that count, as `mx.pad` does. Each
  element whose offset from the start of its view passes INT32_MAX is written 2^32 elements below
  its place, outside the output, and its place keeps what the memory held. In gmlx's measurements
  those writes landed on the op's own inputs, and when the copy read such an input afterwards, rows
  of the output under the limit came out wrong too. No error is raised.
- Not affected: an output of at most 2^31 elements; the first non-unit axis; an input of more than
  INT32_MAX elements, which gets 64-bit offsets, though a smaller input beside it is still
  misplaced; a slice update into the output.

Smallest repro (a 2 GiB output):

```python
import mlx.core as mx

rows, width = 65600, 32768
x = (mx.arange(rows) % 251).astype(mx.uint8)[:, None] + mx.zeros((1, 16), mx.uint8)
want = (mx.arange(rows) % 251).astype(mx.uint8)
out = mx.concatenate([x, mx.zeros((rows, width - 16), mx.uint8)], axis=1)
print((out[:, 0] != want).sum())  # GPU: 64, the rows from 65536
out = mx.concatenate([x, mx.zeros((rows, width - 16), mx.uint8)], axis=1, stream=mx.cpu)
print((out[:, 0] != want).sum())  # 0
```

- Where gmlx meets it:
  - `grow` in `gmlx/cache/kv_append.py` regrows a KV cache by concatenating zeros on the token axis.
    With 8 rows decoding and 4 KV heads of 256, as on Qwen3.5-4B and 9B, the regrow from 260,608 to
    268,800 tokens is the first that passes, inside their trained 262,144. gemma-4-26B-A4B passes at
    the same point. Plain `gmlx serve` reaches it, and the keys of batch row 7, head 3 from token
    55,808 are lost. Each later regrow writes its zeros 8 GiB below.
  - `_pad_shared_kv_seq` in `gmlx/spec/speculative.py` pads the full-attention keys and values that
    a gemma-4 assistant drafter shares, when rows join an MTP batch. Two rows of gemma-4-E4B at
    1,048,575 tokens that are padded to 1,048,577 are the first that pass, past the trained context.
  - `SingleBlock.out` in `gmlx/image/families/flux2_klein/model.py` joins a FLUX.2 klein block's
    attention and feed-forward rows on the last axis. 9B passes from 131,073 rows and 4B from
    174,763, which the ComfyUI steps route reaches with several large references and `gmlx image`
    with a large canvas.
  - `pair_halves` in `gmlx/video/rope.py` reorders the 96 rotated dims of each 128-dim head of a
    MiniMax-H3 block's queries and keys and joins the other 32 back on the last axis. With 56 heads,
    H3 and FastH3 pass from 299,594 rows of the packed sequence. A 15 s clip at 2240x1280 has
    299,600 video rows, and `gmlx video` reaches it with H3 on a 96 GB Mac and with FastH3 on a
    128 GB Mac.
  - `attend` in `gmlx/video/families/h3/model.py` joins H3's dense attention of query chunks of
    4,096 rows on the token axis of [1, 56, L, 128]. It passes from 304,966 rows. A 15 s clip at
    2304x1280 has 308,160 video rows, and `gmlx video` reaches it on a 96 GB Mac. FastH3 runs video
    sparse attention instead.
  - `MemBlock` in `gmlx/video/vae/tiny.py` joins each frame's features and those of the frame
    before on the last axis in TAEH3, the decoder of `gmlx video --preview`. The three blocks at 64
    channels, over the 10 frames that a run of 5 latents grows to at a quarter of the canvas a
    side, pass at canvases from 26,844,160 to 53,686,272 pixels, 5184x5184 and 7200x3744 among
    them, on clips of 22 frames or more. Past that range each input gets 64-bit offsets. A 128 GB
    Mac reaches canvases up to 30,450,261 pixels and a 256 GB Mac the whole range. A run of 2
    latents, the last of every clip, passes from 67,109,888 pixels and the blocks at 128 channels
    from 107,374,592, and a 512 GB Mac reaches both, up to 122,255,187 pixels.
- Guard: `concatenate` in `gmlx/mlx_guards.py`, which all six call. Past 2^31 output elements it
  builds the output as zeros with each input written in by a slice update. At or under 2^31 it is
  the stock op, so the graph of every smaller shape is unchanged. At the tested shapes it holds the
  stock op's memory peak. It stays until an A/B on these shapes shows the stock op of 0.32.5
  right.
- Test: `test_a_decode_regrow_past_2_31_elements_keeps_every_key` in
  `tests/cache/test_kv_past_int32.py`, `test_joining_rows_padded_past_2_31_elements_keep_every_key`
  in `tests/spec/test_shared_kv_past_int32.py` and
  `test_a_single_block_past_2_31_elements_keeps_every_row` in
  `tests/image/test_image_past_int32.py`. Each runs the caller at the first shape that passes, on a
  real Apple GPU, and checks every element of the output and of the inputs against a formula. With
  the stock op the regrow leaves 52,428,800 keys unwritten and writes as many over the old keys, the
  shared-KV pad 1,024, and the single block its last row of 16,384, written over its attention
  rows. `test_concatenate_takes_a_slice_update_only_past_the_limit` in `tests/test_mlx_guards.py`
  holds the routing on small arrays in every run, and `tests/cache/test_kv_guard_calls.py`,
  `test_pad_concatenates_through_the_guard` in `tests/spec/test_shared_kv_inject_merge.py`,
  `tests/image/test_image_guard_calls.py` and `tests/video/test_video_guard_calls.py` fail in every
  run when a caller calls the stock op instead. The past-limit tests run as the pad's do. The video
  sites have no past-limit test.

## A gather misreads a strided view that spans more than INT32_MAX elements on the GPU

- Dependency: mlx 0.32.3, GPU streams. The CPU stream is right. 0.32.5 fixes it in 06122f8b
  (#4724), and the repro below is right there.
- Affected: a gather, `mx.take(x, indices, axis=...)` or an index such as `x[0]` or `x[idx]`,
  when x is a strided view of at most INT32_MAX elements whose elements span more than INT32_MAX
  elements of its buffer: one part of a split of a fused product with many rows, or a band of
  columns of a wide array. Any dtype.
- What goes wrong: the gather picks 32-bit source offsets from the number of elements of x, not
  from the span of its strides, and reads each element past the 32-bit limit at a wrapped
  offset. The rows from the limit on come back wrong, and no error is raised.
- Not affected: a row-major x; a copy of the view, as `mx.contiguous` makes.

Smallest repro (a 2 GiB buffer):

```python
import mlx.core as mx

rows, width = 65600, 32768
base = (mx.arange(rows) % 251).astype(mx.uint8)[:, None] + mx.zeros((1, width), mx.uint8)
view = base[:, :16]  # [65600, 16], rows 32768 apart
want = (mx.arange(rows) % 251).astype(mx.uint8)
print((mx.take(view, mx.arange(rows), axis=0)[:, 0] != want).sum())  # GPU: 64, from row 65536
print((view[mx.arange(rows)][:, 0] != want).sum())  # GPU: 64
print((mx.take(view, mx.arange(rows), axis=0, stream=mx.cpu)[:, 0] != want).sum())  # 0
print((mx.take(mx.contiguous(view), mx.arange(rows), axis=0)[:, 0] != want).sum())  # 0
```

- Where gmlx meets it: a FastH3 block, `DiTBlock.attention` in
  `gmlx/video/families/h3/model.py`, splits its fused qkv product, so v is a view with rows
  3 x 56 x 128 apart. Its span passes INT32_MAX elements from 99,866 packed rows, which
  1344x768 reaches at 345 frames. `v[0]` on that view is a gather.
- Guard: the block hands `vsa_attention` q, k and v as views, through `squeeze(0)` and
  transposes, never through a gather. mlx-kquant's `vsa_attention` copies a view that spans past
  the limit to row-major before its own gathers (its docs/upstream-defects.md).
- Test: `test_a_sparse_block_hands_the_call_views_not_gathers` in
  `tests/video/test_video_h3_vsa.py`. It stubs the call and checks that the graph of the q, k
  and v the call receives holds no gather. It needs no kernel, so it runs on any device.

## CPU reductions lose digits over a long row

- Dependency: mlx 0.32.3 and 0.32.5, CPU streams. GPU streams are right.
- Affected: `mx.fast.layer_norm`, `mx.mean`, `mx.var` and `mx.sum` over a long float32 axis on
  the CPU stream, which is the device of gmlx's CI and of `KQUANT_FORCE_CPU=1`.
- What goes wrong: a CPU reduction adds the row in float32 one element after another, so its error
  grows with the row's length, and with its mean where the op takes the variance. Over 524,288
  values `mx.fast.layer_norm` is 4e-6 relative off float64, and 2.5e-5 when the values sit near
  16, against 5e-8 and 8e-7 on the GPU. No error is raised.
- Not affected: float64 reductions on the CPU stream, which are exact to float64 rounding; short
  rows, such as a token's hidden size.

Smallest repro:

```python
import mlx.core as mx
import numpy as np

x = np.random.default_rng(0).standard_normal((1, 1 << 19)).astype(np.float32)
want = (x - x.astype(np.float64).mean()) / x.astype(np.float64).std()
for s in (mx.cpu, mx.gpu):
    y = np.asarray(mx.fast.layer_norm(mx.array(x), None, None, 0.0, stream=s), np.float64)
    print(s, np.linalg.norm(y - want) / np.linalg.norm(want))  # cpu 2.9e-6, gpu 6e-8
```

- Where gmlx meets it: a VAE's GroupNorm normalizes each group over the whole image, so on the
  CPU a group of a large image reads a long row. The MiniMax-H3-Image encoder's fp32 self-test
  read 0.93 of its gate on the CPU against 0.53 on the GPU.
- Guard: `layer_norm` in `gmlx/mlx_guards.py`, which `group_norm` in
  `gmlx/image/vae/group_norm.py` uses. On the CPU it computes statistics in float64, and on a GPU
  stream it delegates to the stock op.
- Test: `test_layer_norm_on_the_cpu_takes_its_statistics_in_float64` in `tests/test_mlx_guards.py`.

## Integer floor division runs as eight GPU kernels

- Dependency: mlx 0.32.3, any stream. 0.32.5 builds the op as one FloorDivide primitive
  (2654664a, #4642), and the repro below counts 2 ops there, one of them a kernel.
- Affected: `a // k` and `mx.floor_divide` on integer arrays, unsigned ones included.
- What goes wrong: the op is built as a divide plus a sign fix of seven more ops (remainder,
  compares, a logical and, a cast, a subtract), each its own kernel. The values are right. For an
  unsigned array the fix never changes a value, so seven kernels per call do no work.

Smallest repro:

```python
import io
import mlx.core as mx

f = io.StringIO()
mx.export_to_dot(f, mx.array(list(range(20)), dtype=mx.uint32) // 10)
print(f.getvalue().count("shape=rectangle"))  # 14 ops, 8 of them kernels
```

- Where gmlx meets it: every sorted MoE forward computes the token row of each route as
  `order // k`, once per MoE layer.
- Guard: `floor_divide` in `gmlx/mlx_guards.py` compiles an unsigned array's floor division
  into one kernel matching the stock op's values, and delegates everything else to the stock op.
  The sorted expert paths of `gmlx/load/expert_store.py`, `gmlx/load/modules.py` and
  `gmlx/lora_rows.py` use it.
- Test: `test_floor_divide_of_sorted_route_ids_is_one_kernel` in `tests/test_mlx_guards.py`.

## Attention of head dim 72 or 80 takes its padding from the first call of the process

- Dependency: mlx 0.32.5, GPU streams of a NAX GPU, measured. mlx 0.32.3 and 0.32.4 read the
  key from the environment at each call, so each call got its own default. Fixed in mlx 0.33.0,
  which reads `MLX_SDPA_PAD_HEAD_DIM` with default `-1` (auto) so neither a short nor a long
  first call latches 0 or 1. `_pad_latches()` in `gmlx/upstream/attn_hd512.py` disables the pin
  from 0.33 on.
- Affected: `mx.fast.scaled_dot_product_attention` for full attention (more than 8 queries) of
  head dim 72 or 80 in float16 or bfloat16 with no logsumexp output, in a process that has not
  set `MLX_SDPA_PAD_HEAD_DIM` in the environment or in `mx.config`.
- What goes wrong: such a call pads the head dim to 96 to reach the NAX kernel when the key reads
  1, and reads it with a default of its own: 1 for 512 or more queries and keys with no mask, no
  causal mask and no sinks, 0 for any other. mlx 0.32.5 reads it through `mx.config`, which
  stores the value it returns for a key nobody set, so the first such call of the process sets it
  for every later one. After a short call first, a long unmasked one runs unpadded; after a long
  one first, a causal or masked one runs padded. The attention is right either way: the added
  lanes are zero and the scale is kept. The kernel and the bits change: at 1024 patches of 16
  heads in bfloat16, 13% of the outputs differ, by up to 9.8e-4 at head dim 72 and 2e-3 at 80.
- Not affected: a process that sets the key, which reads that value at every call; other head
  dims, float32, GPUs without NAX, calls of 8 queries or fewer and calls with a logsumexp output,
  none of which read the key.

Smallest repro (a NAX GPU, the key unset):

```python
import mlx.core as mx

def qkv(n):
    return [mx.random.normal((1, 16, n, 72), key=mx.random.key(n + i)).astype(mx.bfloat16)
            for i in range(3)]

mx.eval(mx.fast.scaled_dot_product_attention(*qkv(64), scale=72**-0.5))
print(mx.config.get("MLX_SDPA_PAD_HEAD_DIM", 1))  # 0: a 1024-patch call now runs unpadded
```

- Where gmlx meets it: vision towers of head dim 72, such as SigLIP's 16 heads in gemma3,
  paligemma and idefics3, and the Qwen2.5-VL tower's 16 heads of 80. The Qwen2.5-VL tower runs
  window layers of fewer than 512 patches before its first full-image layer, so its full-image
  layers never pad. A SigLIP tower takes the padding of the first such call of the process,
  from any model.
- Guard: the attention seam in `gmlx/upstream/attn_hd512.py`. When neither the environment nor
  `mx.config` holds the key, `install_hd512_sdpa` sets it to 2 (`_pin_pad_key`), a value mlx
  never pads on and a user's 0 or 1 reads apart from. Each call that goes on to stock attention
  goes through `_stock`, which pads q, k and v to 96 with zeros where mlx 0.32.3 padded by
  default (`_pads_as_0323`), keeps the caller's scale and slices the output back. A key the user
  set, before the install or after it, goes to mlx as it is. Calls with a window and calls that
  reach mlx without the seam are not padded; none of those has head dim 72 or 80 today. A held
  2 is the pin, so a reload of the module keeps it. With `GMLX_HD512=0` the seam stays off and
  the key is still pinned: head dim 72 and 80 calls then run unpadded in any order, one kernel
  each, where mlx 0.32.3 padded the long unmasked ones.
- Test: `tests/upstream/test_sdpa_pad_latch.py` runs each arm in a fresh process on a NAX GPU: a
  long call after a short first call, and a causal call after a long first call, each give the
  bits of a process whose first call is that call, and with `GMLX_HD512=0` a long call after a
  long first call gives the bits of a process that set the key to 0.
  `tests/upstream/test_sdpa_pad_pin.py` checks the pin, the calls the seam pads, a key the user
  set, the pin across a reload of the module and the pin with `GMLX_HD512=0`, on any device.

## The GPU backward of attention with sinks raises when the sinks take no gradient

- Dependency: mlx 0.32.5 and 0.33.0, GPU streams, measured. mlx 0.32.3 runs its unfused
  backward for every call with sinks, and the same 32 shapes pass on it.
- Affected: a gradient through `mx.fast.scaled_dot_product_attention` with `sinks` on a shape the
  fused kernel takes (more than 8 queries of head dim 64, 72, 80, 96, 128, 192 or 256, of head
  dim 512 on a NAX GPU, or of query and key head dim 96 with value head dim 64; no array mask, no
  window), in float32, float16 or bfloat16, when no gradient of the sinks is asked for. Frozen
  sinks, as in an adapter trained on base weights, are that case. With 8 queries or fewer the
  same calls raise `[scaled_dot_product_attention] the vector kernels do not produce a
  logsumexp` instead.
- What goes wrong: under a gradient, mlx 0.32.5 takes its fused forward with a logsumexp output
  and its fused backward whenever the dtype and the stream allow it. The fused backward has no
  sinks, and the evaluation raises `[ScaledDotProductAttentionVJP] NYI: attention sinks`.
- Not affected: a gradient of the sinks, which mlx sends to its unfused backward; calls with an
  array mask or a window; head dims without a fused kernel, such as 16; the CPU; calls outside a
  gradient.

Smallest repro (a GPU stream):

```python
import mlx.core as mx

q = mx.random.normal((1, 4, 12, 64))
k = mx.random.normal((1, 2, 12, 64))
v = mx.random.normal((1, 2, 12, 64))
sinks = mx.zeros((4,))

def f(q):
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=0.125, mask="causal", sinks=sinks).sum()

mx.eval(mx.grad(f)(q))  # RuntimeError: [ScaledDotProductAttentionVJP] NYI: attention sinks
```

- Where gmlx meets it: `gmlx train` and `gmlx distill train` on a model with sinks. A flint or
  gpt-oss step raised on the GPU. DeepSeek-V4.1 and MiMo-V2-Flash reach attention through the
  same module helper as those two. Inkling 2, Hy-V4 and Hy-V4-Flash pass an array mask with their
  sinks, which mlx sends to its unfused path under a gradient.
- Guard: `install_training_attention` in `gmlx/tune/attention.py`, the training scope that
  already takes the `scaled_dot_product_attention` helper of each model module. A training call
  with sinks goes to `unfused_attention`, the unfused attention of mlx written out in ops, whose
  gradient autodiff takes, as mlx 0.32.3 did for these calls. The route reads no shape, so it
  covers every affected head dim and query count above, head dim 512 and the (96, 64) pair
  included. It does with `GMLX_TRAIN_BLOCKED_ATTN=0` too. Calls with a cache or in eval mode go
  to the helper as before.
- Test: `tests/tune/test_training_sinks.py` takes a training step of a two layer gpt-oss with
  frozen sinks of head dim 64 on the GPU under the scope and holds its gradients to the step on
  the CPU; without the routing the step raises. `tests/tune/test_training_step.py` trains flint
  end to end, which raised the same way. `tests/tune/test_attention.py` holds `unfused_attention`
  to the unfused path of mlx on the CPU for every mask form and grouped heads, gradients of q, k,
  v and the sinks included.

## The GPU backward of attention with 8 queries or fewer raises

- Dependency: mlx 0.32.5 and 0.33.0, GPU streams, measured. mlx 0.32.3 runs its unfused
  backward for these calls, and the same 32 shapes pass on it.
- Affected: a gradient through `mx.fast.scaled_dot_product_attention` with 8 queries or fewer
  on a head dim the vector kernels take (64 and 128 measured), with or without sinks, in float32
  or bfloat16. A training step that feeds the model 8 queries or fewer is that case: under
  mlx-lm's loss, which feeds the model all but the last token, a batch 9 tokens wide or less.
- What goes wrong: under a gradient, mlx 0.32.5 takes its fused forward with a logsumexp output,
  and for 8 queries or fewer that forward is a vector kernel, which has none. The evaluation
  raises `[scaled_dot_product_attention] the vector kernels do not produce a logsumexp; the VJP
  path requires the full-attention kernel`.
- Not affected: 9 queries or more without sinks (mlx's fused backward runs); calls with an array
  mask, boolean or additive, which mlx sends to its unfused path; the CPU; calls outside a
  gradient. Head dim 512 at 8 queries passes.

Smallest repro (a GPU stream):

```python
import mlx.core as mx

q = mx.random.normal((1, 4, 8, 64))
k = mx.random.normal((1, 2, 16, 64))
v = mx.random.normal((1, 2, 16, 64))

def f(q):
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125).sum()

mx.eval(mx.grad(f)(q))  # RuntimeError: [scaled_dot_product_attention] the vector kernels ...
```

- Measured on an M5, head dim 64 and 128 over 16 keys, float32 and bfloat16, with and without
  sinks: on 0.32.5 all 24 cases of 1, 4 and 8 queries raise; at 9 queries the 4 without sinks
  pass and the 4 with sinks raise the sinks error above; all 32 pass on 0.32.3. With a boolean
  or additive array mask, 1 and 8 queries pass in all 32 cases on 0.32.5.
- Where gmlx meets it: a training step under `install_training_attention` with
  `GMLX_TRAIN_BLOCKED_ATTN=0`, which sends training calls to the stock helper, that feeds the
  model 8 queries or fewer. `gmlx train` pads each batch to one more than a multiple of 32
  tokens, capped at `--max-seq-length`, and feeds the model all but the last token, so it meets
  the bug only with `--max-seq-length` 9 or less. `gmlx distill train` pads each batch to a
  multiple of 32 tokens and does not meet it. A custom training loop under the scope meets it
  on any step of 8 queries or fewer. One LoRA step of each tiny training
  architecture on an unpadded batch 9 tokens wide (rows of 9 and 6 tokens, so 8 queries) raised
  for 14 of the 20 with the switch off and for none with it on. Of the six that passed, flint
  carries sinks, which the scope already sent to the unfused ops, and the other five send an
  array mask.
- Guard: with `GMLX_TRAIN_BLOCKED_ATTN=0`, `install_training_attention` in
  `gmlx/tune/attention.py` sends a training call of 8 queries or fewer to `unfused_attention`
  where it would reach the stock helper (`vector_queries`, which reads the query length only).
  The owned qwen3.5 attention, which does not go through that helper, does the same. With the
  switch on, training calls of any length keep the blocked attention, which has no such limit.
  Calls in eval mode, as in serving, and calls with a cache go to mlx as before.
- Test: `tests/tune/test_training_short_rows.py` takes a training step of 3 and of 8 queries with
  `GMLX_TRAIN_BLOCKED_ATTN=0` on the GPU, through the scope (a tiny llama) and through the owned
  qwen3.5 attention, and holds its gradients to the stock step on the CPU; without the route
  each step raises. `tests/tune/test_attention.py` checks the routes on the CPU: with the switch
  on a 5 query training call takes the blocked attention; with it at 0, 8 queries take the
  unfused ops and 9 reach the stock helper; eval calls reach the stock helper.

## `mx.compile(shapeless=True)` broadcasts unrelated output shapes on later calls

- Dependency: mlx 0.33.0, GPU and CPU streams, measured. mlx 0.32.5 passes the repro below.
- Affected: a function compiled with `mx.compile(shapeless=True)` that returns two or more
  elementwise outputs built from a shared broadcast input (such as a normalizer) and separate
  operands whose shapes happen to match on the first call and differ on a later call.
- What goes wrong: on the first call, when both operands share a shape, mlx 0.33.0 fuses both
  outputs into one compiled elementwise kernel. On a later call where the two operands have
  incompatible shapes (for example `[2, 2, 10, 10]` and `[2, 2, 10, 3]`), the compiled kernel
  tries to broadcast both outputs together and raises `ValueError: [broadcast_shapes]`.
- Not affected: single-output `shapeless=True` compiled functions; multi-output functions whose
  outputs always share a shape; non-shapeless `mx.compile` (which retraces per shape).

Smallest repro:

```python
from functools import partial
import mlx.core as mx

@partial(mx.compile, shapeless=True)
def f(n, a, b):
    return mx.exp(a - n), mx.exp(b - n)

mx.eval(*f(mx.zeros((2, 2, 10, 1)), mx.zeros((2, 2, 10, 4)), mx.zeros((2, 2, 10, 4))))
mx.eval(*f(mx.zeros((2, 2, 10, 1)), mx.zeros((2, 2, 10, 10)), mx.zeros((2, 2, 10, 3))))
# ValueError: [broadcast_shapes] Shapes (2,2,10,10) and (2,2,10,3) cannot be broadcast.
```

- Where gmlx meets it: `_split_softmax` in `gmlx/models/deepseek_v4/model.py` and in the copied
  `gmlx/_vendor/mlx_vlm/models/deepseek_v4/language.py`, where `local_scores` and `pooled_scores`
  can match in width on a short prompt and differ on a longer prompt.
- Guard: compile the single-output `_exp_sub(logits, log_normalizer)` with `shapeless=True` and
  call it once for each branch in `_split_softmax`.
- Test: `test_split_softmax_handles_equal_then_unequal_shapes` in
  `tests/models/test_deepseek_v41_sparse_kernel.py`.

## The diffusers single-file loader leaves a BF16 tensor outside a linear layer undecoded

- Dependency: diffusers at e0abab83, the revision the image reference scripts under
  `scripts/image_oracle/` pin. gmlx does not import diffusers: only those scripts do, to write
  the fixtures the image tests read.
- Affected: `from_single_file` on a GGUF with a BF16 tensor that is not the weight of a linear
  layer. In the Qwen-Image 2.1 Q4_K_M file that is `txt_in.text_norm.weight`, the only BF16
  vector of the file.
- What goes wrong: the loader keeps the tensor in its GGUF bytes, and only a GGUF linear layer
  decodes them, in its call. Every other module reads the parameter as a plain tensor. On the
  bytes of a BF16 vector that is a tensor of twice the length, so the forward of the model stops
  at the text norm with a shape error.
- Guard: `load_model` in `scripts/image_oracle/check3_qwen_image21.py` decodes each such
  parameter once, to the values the file holds, and refuses a codec other than BF16 there. It
  lists the names it decoded as `results.oracle.plain_decoded` in the manifest of every fixture
  it loads the DiT for.
- Test: `test_the_reference_loader_decoded_the_bf16_vectors_of_the_file` in
  `tests/image/test_image_oracle_harness.py` holds that list, in each committed manifest, to the
  BF16 vectors of the header inventory of the file. Without the guard no such fixture can be
  written.

## pytest 9.1 hides a conftest's fixtures from a directory named twice

- Dependency: pytest 9.1.1, which the test job resolves. 9.0.3 is not affected. gmlx does not
  import pytest: only its test suite does.
- Affected: a command line whose test paths name one directory, then another, then the first
  again, as in `tests/serve/a.py tests/b.py tests/serve/c.py`.
- What goes wrong: pytest collects the directory once for each run of consecutive paths in it,
  and from 9.1 a conftest's fixtures are visible only below the directory node it was collected
  for. The tests of the second node see no fixture of that conftest, its autouse fixtures
  included, so a test that requests one errors with `fixture not found` and the tests that rely
  on an autouse restore fail. A run of the whole suite names each directory once and passes.

Smallest repro:

```
pytest tests/serve/test_admit_gate.py tests/test_envflags.py \
  tests/serve/test_server_patches.py::test_the_seam_restore_lets_the_media_salt_install_again
```

- Guard: `pytest_configure` in `tests/conftest.py` orders the test paths with `grouped` in
  `tests/arg_order.py`, so the paths of each directory are consecutive, in the order of first
  appearance at every level.
- Test: `tests/test_arg_order.py` runs the repro in a child pytest and checks the grouping.

## torch logs a redirect note on every macOS import of `torch.distributed`

- Dependency: torch 2.12.1 with transformers 5.22.0. gmlx does not depend on torch: the note
  shows only in an environment that has it installed.
- Affected: every gmlx command that imports a transformers processor. transformers imports
  `torch.distributed.checkpoint` when torch is present, which imports
  `torch.distributed.elastic.multiprocessing.redirects`.
- What goes wrong: that module logs a warning at import on macOS, so the first line a command
  prints is `NOTE: Redirects are currently not supported in MacOs.` Nothing else is affected.

Smallest repro:

```
python -c "import torch.distributed.elastic.multiprocessing"
```

- Guard: `_umbrella_impl` in `gmlx/commands/cli.py` raises that logger's level to error before
  any command runs.
- Test: `test_a_command_prints_no_torch_redirect_note` in `tests/commands/test_cli_quiet.py`
  runs a command in a child process where torch is installed and reads its output.

## mlx-audio 0.6.8 hands its reader a duration and resamples every rate change through its FIR

- Dependency: mlx-audio 0.6.8, which `mlx-audio>=0.5.2` lets a fresh install resolve. 0.5.8 is
  not affected.
- Affected: the audio reader `gmlx serve` installs in place of `mlx_audio.audio_io.read`, so that
  every decode stops at the sample limit.
- What changes:
  - `mlx_audio.utils.load_audio` passes `duration=` to the reader on every call, so a reader
    without that argument raises `TypeError` on any call.
  - `read` keeps the first `round(duration * rate)` frames of a `duration`, and refuses one that
    is not a positive finite number.
  - `read` resamples WAV, MP3 and FLAC to any other rate through its chunked FIR. 0.5.8 did that
    only to a lower rate, and let miniaudio raise the rate. On a 500 Hz tone raised from 8 kHz to
    24 kHz, miniaudio's samples miss the tone by up to 0.34 of full scale, the FIR's by less
    than four 16-bit steps.
  - The private format check `_detect_format_from_bytes`, which gmlx's reader imported, returns
    None for bytes it does not know instead of raising, and names AIFF, ADTS AAC and MPEG-2 MP3.
    Audio of an unknown format in an embeddings request got a 400 that read `Unsupported format:
    None`, in a chat request a 500 with that text, and in a streamed chat request an error event
    with it.

Smallest repro, with a reader of the 0.5.8 signature in place of the stock one:

```python
import wave

import numpy as np
from mlx_audio import audio_io, utils

with wave.open("t.wav", "wb") as w:
    w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
    w.writeframes(np.zeros(800, "<i2").tobytes())


def read(file, always_2d=False, dtype="float64", sample_rate=None, nchannels=None):
    return np.zeros(2400, np.float32), sample_rate


audio_io.read = read
utils.load_audio("t.wav", sample_rate=24000)  # 0.6.8: TypeError: ... 'duration'
```

- Where gmlx meets it: no route `gmlx serve` answers calls the reader with a duration or a sample
  rate. Its own callers pass neither, its speech route takes voice names only, and the copied
  mlx-vlm speech route is removed or replaced at start. A model's own code that reads a file of
  its folder through `load_audio` reaches it.
- Guard: `read_audio` in `gmlx/serve/media_decode.py` takes `duration` as 0.6.8 does, and cuts an
  ffmpeg decode the same way in `decode` in `gmlx/serve/media_programs.py`. It resamples any rate
  change of a WAV, MP3 or FLAC file through the public `resample_audio_chunks`, and decodes a
  second and twice the filter's reach past a cut, so the cut samples are the start of a whole
  read. It names the format from the first bytes itself, past ID3 tags, and refuses bytes of no
  format it knows with its own text, so its answers do not move with the mlx-audio release.
  Its ffmpeg decode takes three more changes from 0.6.8: inline bytes decode from a private
  file, as ffmpeg cannot seek in a pipe; the audio tracks are tried in order; and a decode of no
  samples is refused.
- Test: `tests/serve/test_media_decode.py` holds the reader to fixed values: the rates, channels
  and dtypes, a tone through the FIR up and down, the rounded cut and its stop on a clip past
  the limit, the format routes and the refusal text. With the 0.5.8 signature,
  `test_stock_load_audio_reads_a_model_file_through_the_installed_reader` raises the
  `TypeError` on 0.6.8, and passes on 0.5.8 and 0.6.8 with the guard.

## A thread that ran `mx.compile` crashes the exit when it ends after finalization

- Dependency: mlx 0.32.3 and 0.32.5 with Python 3.12, macOS. Seen on the serve path only.
- Affected: a daemon thread that ran a function from `mx.compile` and is still alive when the
  interpreter finalizes. The server's generation worker is one: it compiles through the model
  code and then waits for requests with a timeout.
- What goes wrong: MLX keeps one compile cache per thread, whose entries hold Python objects,
  and empties it under the GIL as the thread ends. A daemon thread that wakes after
  `Py_FinalizeEx` returns exits on its next attempt to acquire the GIL. Thread teardown then
  destroys the cache, whose entry calls `PyGILState_Ensure` and tries to build a thread state on
  an interpreter that is gone. The process dies with SIGSEGV (exit code -11) after a clean
  shutdown, once its last log line is written. Nothing is lost, but a supervisor reads the exit
  as a crash.
- When it shows: only while the process's own teardown after the interpreter (library
  destructors, the release of a large model's memory) lasts longer than the thread's wait, so
  in a large server and not in a small script: 30 runs of a small script with such a thread
  exited cleanly. Servers of Hy4-flash with its DFly2 drafter on an M5 Ultra ended this way on
  about one shutdown in three. The crash report reads, from the faulting thread up:
  `new_threadstate`, `PyGILState_Ensure`, `CompileCache::CacheEntry::~CacheEntry`, the
  thread-local cleanup of `_pthread_exit`, `PyThread_exit_thread`, `take_gil`, a timed lock
  acquire.

Smallest repro (libc's `pause`, registered with the C `atexit`, holds the process open after
the interpreter has finalized, so the thread wakes there):

```python
import ctypes
import queue
import signal
import threading

import mlx.core as mx

mx.set_default_device(mx.cpu)


def run(jobs, ready):
    double = mx.compile(lambda x: x * 2 + 1)
    mx.eval(double(mx.ones(4)))
    ready.set()
    while True:
        try:
            if jobs.get(timeout=0.5) is None:
                return
        except queue.Empty:
            pass


jobs, ready = queue.Queue(), threading.Event()
threading.Thread(target=run, args=(jobs, ready), daemon=True).start()
ready.wait(10)
libc = ctypes.CDLL(None)
libc.atexit(ctypes.cast(libc.pause, ctypes.c_void_p))
signal.alarm(2)  # ends with SIGSEGV, where a clean exit ends with SIGALRM
```

It ended with SIGSEGV on 3 runs of 3 with the stack above. With the worker stopped and its
thread joined from an `atexit` hook (`stop_at_exit`) it ended with SIGALRM on 3 of 3. A 1 ms
poll never crashes, since the thread then wakes before the GIL state is torn down. On mlx
0.32.5 the repro ended with SIGSEGV on 3 runs of 3 as well.

- Related: `tests/test_mlx_exit.py` runs, with no guard, the exits mlx 0.32.2 fixed (a
  compiled wrapper alive at exit, worker threads that end before it). This case is a thread that
  ends after finalization, which those children do not reach.
- Guard: `stop_at_exit` in `gmlx/serve/exit_join.py` calls registered stop methods from an
  `atexit` hook before the interpreter finalizes. `ResponseGenerator` in
  `gmlx/_vendor/mlx_vlm/server/generation.py` registers `stop_and_join` so its worker returns,
  its thread joins, and its cache empties while Python still runs. The server's SIGTERM handler
  (`exit_on_sigterm`) routes `gmlx stop` through `atexit` too. Each join waits up to 10 s (12 s
  total within `gmlx stop`'s 15 s budget). Any worker that does not join is logged by name and
  shutdown continues, and a second Ctrl-C during a join exits the hook immediately. Because an
  in-flight load cannot be interrupted, when the server exits while a worker is still loading in
  the background (preload or keep-warm), `end_if_loading` stops ready workers, runs `at_exit`
  hooks (assistant memory writes first, then streamed model page-cache release) and exits with
  `os._exit` within 14 s, ahead of thread-pool teardown and interpreter finalization. That runs
  after uvicorn's graceful shutdown, which still waits for open requests (including on-demand
  loads and active streams) until `gmlx stop`'s SIGKILL at 15 s. Any other exit leaving a worker
  running terminates from the final `atexit` hook (registered when `exit_join` is imported) with
  the server's exit status.
- Test: `tests/serve/test_exit_join.py` starts a generation worker that runs a compiled function
  and waits for requests, verifying that the exit hook stops and joins it
  (`test_the_generation_worker_is_stopped_and_joined_at_exit`), that a stuck worker is logged by
  name and Ctrl-C aborts the join, that joins cap at the total budget and log remaining workers
  (`test_the_exit_joins_end_at_their_total_and_name_each_worker_left`), that ready workers stop
  before load-registered hooks (`test_a_ready_worker_stops_before_the_hooks_its_load_registered`),
  that SIGTERM exits through `atexit` (`test_a_sigterm_stop_exits_through_atexit`), that SIGTERM
  during a background load stops ready workers, runs `at_exit` hooks in order and exits 143
  before queued thread-pool work drains
  (`test_a_sigterm_during_a_load_ends_before_queued_work_drains`), that errors ending the server
  during a load are logged with tracebacks
  (`test_an_error_that_ends_the_serve_during_a_load_is_logged`), and that an exit leaving a
  worker running ends from the final hook with the server's status
  (`test_an_exit_that_leaves_a_worker_running_ends_before_finalizing`).
