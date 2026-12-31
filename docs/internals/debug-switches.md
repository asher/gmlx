# Debug switches

Debug switches are environment variables that change how gmlx builds,
routes or schedules a model, or make it report what it did, so that an A/B
run can isolate a defect or test a tuning value. The variables users set
are in [Environment variables](../env-vars.md).

The disabling switches slow the model or turn a fix off. Most logging
switches cost nothing but output, but the layer profile evaluates after
each layer part and slows the run it measures. A switch that takes a
number moves a threshold or a width, so that a run can test a component
at more than one setting. The module that reads a switch holds its
default.

## Contents

- [Server and scheduling](#server-and-scheduling)
- [Speculative decoding](#speculative-decoding)
- [Prompt cache](#prompt-cache)
- [Attention and KV cache](#attention-and-kv-cache)
- [Model kernels](#model-kernels)
- [Streaming](#streaming)
- [Pull](#pull)
- [Chat](#chat)
- [Training](#training)
- [Profiling](#profiling)

## Server and scheduling

Set these variables in the shell before the server starts. A server that
is already running does not see a variable you export later.

| Variable | Meaning |
|----------|---------|
| `GMLX_DECODE_PREFILL_RATIO` | Same as `server.decode_prefill_ratio`. |
| `GMLX_DECODE_PREFILL_FLOOR` | Decode-rate floor that `auto` pacing protects, as a share of a stream's batched rate. The default is `0.5`. |
| `GMLX_PREFILL_TICK_MS` | Same as `server.prefill_tick_ms`. |
| `GMLX_PREFILL_MIN_STEP` | Smallest chunk, in tokens, that the tick budget may halve a chunk down to. The default is `256`. |
| `GMLX_PREFILL_WAIT_S` | Seconds a prompt at `GMLX_PREFILL_MIN_STEP` waits for free memory under the macOS limit to recover before stopping. Default `2`, clamped to `0` to `60`. |
| `GMLX_MOE_WIDE_STEP` | Chunk of a sparse MoE with 20 GiB free and at most 128 tokens per expert per 2048 rows: `4096` from the M5 on, `2048` before. Set it to force a chunk. |
| `GMLX_DECODE_BATCH` | Same as in [Environment variables](../env-vars.md#server). The default is the capacity table's widest fit when that is under `8`. |
| `GMLX_SSE_KEEPALIVE_S` | Interval in seconds of the SSE keepalive comment while a stream is silent. The default is `15`, and `0` disables it. |
| `GMLX_FAITHFUL_HISTORY=0` | Restore mlx-vlm's stock chat-history rebuild, which drops `reasoning_content` from plain assistant turns, and its stock `/v1/messages` conversion. |
| `GMLX_IGNORE_EOS=1` | Never stop on end-of-sequence in `serve`, as `--ignore-eos` does. |
| `GMLX_GOV_KERNEL_FLOOR_GB` | GB of memory not wired under which memory reclaim runs to protect the kernel. The default is the lower of `4` and 10% of RAM, and `0` disables it. |
| `MLX_VLM_RESIDENT_TTL_DISABLE` | `1`, `true`, `yes` or `on` disables the idle-TTL reaper, and the re-home of a split model with it. LRU eviction still applies. |
| `MLX_VLM_RESIDENT_TTL_TICK` | Interval in seconds at which the idle reaper wakes. The default is `30`. |

## Speculative decoding

| Variable | Meaning |
|----------|---------|
| `GMLX_DSPARK_CONF=T` | Set a DSpark drafter's block-cut confidence threshold, in 0..1. |
| `GMLX_SPEC_TYPICAL_ACCEPT` | Same as in [Environment variables](../env-vars.md#server). Default `0` keeps strict rejection sampling. |
| `GMLX_SPEC_GATE=X` | Run a greedy DFlash 2 round expected to emit fewer than X tokens as one plain step, with the same output. `auto` derives X from round costs. |
| `GMLX_GDN_REPLAY=0` | Store the recurrent state after each verify position instead of records that the next step replays. Output is bit-identical. |
| `GMLX_GDN_VERIFY_V2` | `0` runs a Flash-Next verify's gated-delta layers as two kernels, `1` as one. Default `1` from M3 on, `0` on M1 and M2. Same bits. |
| `GMLX_GDN_V2_FAST` | `0` disables float4 state loads and widened groups in one-kernel gated-delta verify (default `1` for `Dk=128`, float32 state, non-float `ba_weight`). Same bits. |
| `GMLX_GDN_V2_NSG`, `GMLX_GDN_V2_RIF` | Override simdgroups (`16` on M5+, else `8`) and rows in flight (`4` if `NSG>=16`, else `2`) for `GMLX_GDN_V2_FAST`. Invalid values fall back. |
| `GMLX_GDN_STAGED_SCAN=0` | Run a Flash-Next prefill's gated-delta scan in the stock kernel, not the one that stages 16 tokens at a time. Output is bit-identical. |
| `GMLX_MTP_DEBUG=1` | Log the MTP notices, including the verify branch the first time each branch runs. |
| `GMLX_SPEC_ONE_STREAM=0` | Leave the drafter of a speculative round on the thread's default GPU stream instead of the verify's stream. Output is the same either way. |
| `GMLX_Q4_PREFILL_PIPELINE=0` | Build a whole Flash-Next prefill forward before the GPU gets any of it, not layer by layer. Output is bit-identical. |
| `GMLX_Q4_GDN_PREFILL_FUSE=0` | Run a Flash-Next prefill's gated-delta conv, norms and output gate as separate ops, not one kernel each. Output is bit-identical. |
| `GMLX_GDN_SCAN_GATES=0` | Compute a Flash-Next prefill's gated-delta decay and beta as ops before the scan, not inside it. Output is bit-identical. |
| `GMLX_Q4_PLE_PREFILL_FUSE=0` | Run a Flash-Next prefill's PLE conv and silu as separate ops, not one kernel. Output is bit-identical. |
| `GMLX_Q4_PLE_F16_CAST=0` | Leave a float16 Qwen4 PLE value projection in float32 when its GGUF weight is BF16, instead of narrowing back to float16 for the rest of prefill. |
| `GMLX_Q4_QSA_BS_STATIC_PAGES=0` | Size the page lists of a sparse prefill attention by a host read of the widest one, which stops the forward at each layer. Same bits. |
| `GMLX_Q4_PLE_EARLY=0` | Read the lookup-table rows of a Flash-Next verify, prefill chunk or decode step with the layer that uses them, not ahead of it. Output is the same either way. |
| `GMLX_Q4_LAST_LAZY=0` | Submit the last layer of a Qwen4 or Flash-Next prefill chunk too. A chunk that reads only the cache then runs it whole. Same bits, slower prefill. |
| `GMLX_SPEC_CB_FINE=0` | Run speculative rounds of a model in memory on the plain decode caps, 400 ops per command buffer. The default is 50 ops for the rounds only. |
| `GMLX_SPEC_KEEP_BUFFERS=1` | Skip the allocator clears at prefill end, every 256 round tokens and at release. Kept buffers go back at idle under memory pressure and before a load. |
| `GMLX_SPEC_CLEAR_IN_FLIGHT=0` | Run the clear due every 256 round tokens, and the first round's, at the round's end, not in the next round, and a finished batch's before its last token. |
| `GMLX_SPEC_CLEAR_AFTER_SUBMIT=0` | Clear the cache at the end of a speculative prefill chunk that waits, not after the next submit. A chunk with no wait clears at its end either way. Same output. |
| `GMLX_SPEC_LAST_IN_CHUNK` | `0` runs a speculative prompt's last token as a one-row forward after its last chunk, `1` puts it in the chunk on any target. Default: on for Flash-Next. |
| `GMLX_SPEC_L0_AFTER_FIRST=0` | With the last token in the chunk: store a new prompt's speculative prompt cache entry before its first token goes out, not after. |
| `GMLX_SPEC_FIRST_IN_PREFILL_STEP=0` | A speculative request with no other request decoding or waiting sends its first token from the step after the one that finished its prefill. |
| `GMLX_SPEC_CKPT_ASYNC=1` | A speculative prefill stores its checkpoint before the chunk's final wait and does not wait for the copies. Memory-only caches, Flash-Next layers. |
| `GMLX_SPEC_QUIET_CHUNKS=0` | A speculative prefill chunk with no checkpoint, row end, last column or drafter seed waits for its forward; by default it goes out without a wait. Same output. |
| `GMLX_SPEC_SKIP_UNREAD_HIDDEN=0` | Compute the hidden of every speculative prefill chunk for a drafter that reads only the newest chunk's (DFly2, the gemma-4 assistant). Same output. |
| `GMLX_SERVE_FIRST_YIELD_US=N` | After a step that queued a request's first token, the worker waits N microseconds so the token reaches the client first (200). `0` turns it off. |
| `GMLX_SPEC_DRAFT_EARLY=1` | Commit a B=1 speculative round and submit the next draft before its tokens go out. Same tokens; a stop inside a round is undone. |
| `GMLX_SPEC_VERIFY_ONE_SUBMIT=0` | Submit a B=1 Flash-Next, Hy4 DFly2 or Hy4-flash DFly2 verify under the decode command buffer caps, not as one submission ending buffers at kq marks. Same bits. |
| `GMLX_SPEC_VERIFY_MARKS=1,12` | Layers before which the one-submit verify ends a buffer; the rest is one buffer. Default 1,12; on DFly2, 1,2,4,8,16,32,64 (Hy4), 1,2,4,8,16,32 (Hy4-flash). |
| `GMLX_SPEC_ACCEPT_AHEAD=0` | A B=1 round runs its drafter's accept after the walk is read, not behind the verify on the tokens each row emits. Same tokens. |
| `GMLX_SPEC_ASSUME_ACCEPT=1` | B=1 round submits its commit and next draft behind the verify as if all drafts pass; a miss or a stop is undone. Same bits. |
| `GMLX_SPEC_REUSE_ROWS=1` | A verify rebuilt after a missed deferred row cut takes the table rows the whole block read (model reuse_verify_rows). Same bits. |
| `GMLX_SPEC_ACCEPT_COUNTED=0` | Read a B=1 round's accepted count on the host before its commit and next draft go out. On, DFlash 2 drafts and DFly2 on Hy4 models read it on the GPU. |
| `GMLX_DFLASH_COUNTED_F32=0` | A counted draft (GMLX_SPEC_ACCEPT_COUNTED) keeps the ring's stored dtype in its attention in place of float32. |
| `GMLX_DFLASH_COUNTED_GATHER=0` | A counted draft masks the ring buffer rows (stock attention), not reading them by row index in the plain key order or in place. A causal drafter always masks. |
| `GMLX_DFLASH_COUNTED_IN_PLACE=0` | A counted draft gathers its ring rows and joins the block, not reading the ring in place within bounds the GPU holds. Rounding differs. |
| `GMLX_DFLASH_COUNTED_ONE_TAKE=0` | A counted round the in-place layout does not fit gathers the ring rows and joins the block, not one take. Same bits on the GPU. |
| `GMLX_SPEC_VERIFY_AHEAD=N` | Submit a B=1 verify before the row cut is read: 1 after a whole round, 2 always, 0 never. The default depends on the drafter, as below the table. |
| `GMLX_SPEC_VERIFY_HEAD_START=<list>` | Start the verify while a round waits for its row cut, at these verify widths (a comma list, or `all`, the default). `0` or `none` turns it off. Same bits. |
| `GMLX_SPEC_VERIFY_PREBUILT=N` | With a counted commit and VERIFY_AHEAD=2: the next verify is built ahead for the N likeliest accept counts; the others are dropped. |
| `GMLX_SPEC_APC_LONGER=1` | A prompt both prefix cache levels hold restores the longer record; a DFlash request keeps its last hidden rows to seed that turn. |
| `GMLX_SPEC_PREBUILT_LATE_ROWS=1` | A verify built ahead for a count other than the full accept reads its table rows when it is taken up; `2` holds every build. Same bits. |
| `GMLX_SPEC_AHEAD_PREDICT=N` | With VERIFY_AHEAD=2: the verify ahead of the row cut runs the rows of the last known cut and N minus 1 more, not the whole block. 1 on a DFly2 confidence cut. |
| `GMLX_SPEC_AHEAD_DRAFT=0` | With AHEAD_PREDICT on, a Hy4 DFly2 drafter drafts every row of its block, not only the rows that verify runs and the confidence of one more. |
| `GMLX_SPEC_CUT_PREDICT=0` | A deferred cut builds the verify during the draft only after a round that kept every row. Same output. |
| `GMLX_SPEC_DRAFT_ONE_BUFFER=0` | A B=1 draft is submitted under the decode command buffer caps, not as one buffer a submission. On for Hy4 DFly2. Same bits. |
| `GMLX_SPEC_VERIFY_STREAM=0` | A B=1 one-submit verify goes to the GPU in one submit at the end, not at each mark as it is built. On for Hy4 and Hy4-flash DFly2, `1` for any model. Same bits. |
| `GMLX_SPEC_BEHIND_ONE_BUFFER=0` | Submit the block a counted round drafts behind its verify under the decode command buffer caps, not as one buffer. Same bits. |
| `GMLX_SPEC_RETIRE_AFTER_FINAL=0` | Close a B=1 speculative request's round loop and retire its KV into the prompt cache before its last token is sent, not after. |
| `GMLX_SPEC_STORE_WHEN_IDLE=0` | Store a finished speculative request in the prompt cache at once, not when the worker is idle or the next request's first token is out. |
| `GMLX_SPEC_STORE_IDLE_MS=N` | Idle time with no request on its way before a held prompt cache store runs (5). |
| `GMLX_DFLASH_COUNTED_SHORT=0` | A ring shorter than the window takes the plain draft, not the counted one with its dead rows masked. The two differ in rounding only. |
| `GMLX_DFLASH_RING_SLACK=N` | Spare rows of the DFlash ring past its window (512, at least 16): more rows, fewer compactions, which a commit ahead cannot take back. |
| `GMLX_SPEC_DEFER_CUT=0` | A DFlash 2 or Hy4 DFly2 drafter cuts its draft rows before it returns. The target then verifies the cut rows only, so output differs in rounding. |
| `GMLX_DFLASH_ROW_FLOOR=P` | Cut a DFlash 2 or DFly2 draft where the product of its untempered pick probabilities falls under P. The first draft stays. 0.3 on Flash-Next and Hy4 models. |
| `GMLX_DFLY2_CONF_FLOOR=P` | Cut a Hy4 DFly2 draft where the product of its confidence head's chances falls under P (the confidence cut). 0.5; `0` or no head cuts at the row floor. |
| `GMLX_DFLASH_RING_IN_PLACE=0` | DFlash draft attention copies the ring buffer per layer, not reading it in place. |
| `GMLX_DFLASH_QMM_MULTI=0` | Run each DFlash draft projection that shares an input (q/k/v, gate/up) as its own dispatch, not one per codec. |
| `GMLX_DFLASH_WALK_KERNEL=0` | Run the DFlash 2 selector walk (picks, proposal rows, row cut) as an op chain, not one kernel. |
| `GMLX_DFLASH_LATTICE_WALK=0` | Build the whole DFlash 2 lattice before the walk, not only the rows of the path the walk kernel takes. |
| `GMLX_DFLASH_LATTICE_TOPK=0` | Take the DFlash 2 lattice candidates from a full-width argpartition, not the hierarchical top-k. |
| `GMLX_DFLASH_SEL_OPT=0` | Run DFlash 2 walk codebook lookups through the module wrappers instead of merging predecessor lookups and keeping native float16 rows. |
| `GMLX_DFLASH_HEAD_SUBSET=0` | A DFlash 2 draft reads the whole head every round, not skipping the token ids the request has not used. |
| `GMLX_DFLASH_DRAFT_CODEC=q4_k` | Re-encode a DFlash 2 drafter's own quantized weights at load in this kq codec (q4_k, q5_k or q4_0) where they hold more bits. Other drafters ignore it. |
| `GMLX_DFLASH_COMMIT_ASYNC=0` | A verified DFlash round's commit runs ahead of the next draft, not on the GPU as soon as it is built. |
| `GMLX_DFLASH_CONV_KERNEL=0` | Run the DFlash draft's grouped conv as an op chain, not the fused kernels. |
| `GMLX_SPEC_TOKEN_TRACE=1` | With GMLX_ROUND_LOG: a note per B=1 round with drafts, tokens out and the target's top two ids and logits. Adds a head pass. |
| `GMLX_SPEC_SESSION_SEED=N` | Seeds the process RNG stream at each B=1 speculative session start, so two servers write the same sampled text for a request. |
| `GMLX_Q4_VERIFY_PIPELINE=N` | A qwen4_exp verify of two or more rows submits its layers to the GPU every N layers as it builds them (4); `0` submits the whole forward at its end. Same bits. |
| `GMLX_Q4_VERIFY_FUSED=0` | Run a qwen4_exp verify's layers as plain calls, not recorded kq graphs that replay their Metal calls. Same bits. A LoRA or streamed experts run plain anyway. |
| `GMLX_Q4_VERIFY_FUSED_QSA=0` | With `GMLX_Q4_VERIFY_FUSED` on, keep the attention layers of the verify on the plain call. |
| `GMLX_Q4_VERIFY_FUSED_CAP=0` | With `GMLX_Q4_VERIFY_FUSED` on, keep per-width record arrays in the gated-delta verify (one record layout per pair of round widths). |
| `GMLX_Q4_DECODE_FUSED=1` | Run a 1 to 16 row one-token qwen4_exp decode step as recorded kq graphs, like `GMLX_Q4_VERIFY_FUSED`. Same bits. Off by default: it slows served decode. |
| `GMLX_Q4_VERIFY_FUSED_MAX_RECORDS`, `GMLX_Q4_VERIFY_FUSED_MAX_MB` | Cap on recorded verify graphs per process (4096 handles, 256 MB of programs), evicting least recently used first. |
| `GMLX_SPEC_VERIFY_BOUND=0` | A B=1 qwen4_exp verify submitted at once goes to mlx as one graph, not encoding its records on kq command buffers of its own as they are reached. Same bits. |
| `GMLX_Q4_VERIFY_FUSED_WHOLE=0` | A qwen4_exp verify records each attention layer and PLE block in parts, not whole. Same bits. On by default where the bound verify runs, off elsewhere. |
| `GMLX_Q4_CAP_ATTN_MIX` | Capture the next layer's `hc_attn` mix (or `hc_head` on the last layer) instead of stream mean for DFlash 2. Default `1` on Qwen4, `0` on Flash-Next. |
| `GMLX_Q4_KQ_FOLD_B1=0` | Disable combined hyper-connection mix folding across layers on single-stream verifies. Same bits. |
| `GMLX_Q4_QSA_KF_B1=0` | Resolve pending hyper-connection combines before single-stream attention verifies instead of folding them inside the attention layer. Same bits. |
| `GMLX_SPEC_VERIFY_BOUND_MARKS=1,2,4,8,16,32` | With `GMLX_SPEC_VERIFY_BOUND`, the layers a bound command buffer is committed ahead of. |
| `GMLX_SPEC_VERIFY_BOUND_STATS=1` | With `GMLX_SPEC_VERIFY_BOUND`, print bound and lazy record calls and where verifies left the bound path at exit. |
| `GMLX_SPEC_VERIFY_BOUND_TRACE=PATH` | With `GMLX_SPEC_VERIFY_BOUND`, append a line per session commit and mlx submission (perf_counter seconds) to PATH. |
| `GMLX_MOE_EXPERT_STORE=0` | Keep a Flash-Next load's routed experts as zero-copy views of the GGUF instead of the kq store layout. Other models, Qwen4 included, keep views by default. |
| `GMLX_MOE_EXPERT_STORE=full` | Hold the routed experts of every fused MoE block in the kq store layout, on any model. |
| `GMLX_MOE_EXPERT_STORE=down` | Hold only the down stacks in the store. Gate and up stay mapped and run the in-place kernels with their bits. Built and limited as `full`. |
| `GMLX_MOE_EXPERT_STORE_WIDE_ROWS=160` | Full store: rows of a forward from which the block runs its wide form on the store. 0 keeps the tile kernels at every width. |
| `GMLX_MOE_WIDE_COMBINE=0` | Full store, wide form: unsort the expert rows, weigh them and sum them as three ops, not in one kernel. Output is bit-identical. |
| `GMLX_MOE_WIDE_PAIR=0` | Full store, wide form: run gate and up as two kernels and the SwiGLU as its own op, not as one kernel. Output is bit-identical. |
| `GMLX_KQ_MULTI_PREFILL=0` | Prefill past 128 rows: run projections that share an input (GDN qkv and z, attention q, k, v, shared gate and up) one call each. Same bits. |
| `GMLX_MOE_EXPERT_STORE_WARM=0` | Full store: do not build the store kernels' pipelines on a thread during the load (each builds on first use). |
| `GMLX_MOE_EXPERT_STORE_BLOCKS=N` | Build the stores of the first N blocks only (a staged memory test). |
| `GMLX_MOE_EXPERT_STORE_FILE_READ=0` | Pack the store through the file mapping, instead of reading each stack from the file past the page cache. |
| `GMLX_MOE_EXPERT_STORE_DROP_CACHE=0` | Keep the page cache's copy of the stacks the store holds. With free memory short, the kernel then compresses memory during the build. |
| `GMLX_MOE_EXPERT_STORE_PACE=0` | Do not hold the store build while free memory is short of the next block. |
| `GMLX_MOE_EXPERT_STORE=<GiB>` | Test build. A bounded store of that many GiB beside the mapped tensors, built at the first forward. |
| `GMLX_MOE_EXPERT_STORE_HOT=file.npz` | Bounded store: `counts` [blocks, experts] of use. The most used experts get the slots. Without it, the lowest ids. |
| `GMLX_MOE_EXPERT_STORE_ROWS=2,16` | Bounded store: the row counts a block serves from the store. Other widths keep the in-place kernels. |
| `GMLX_MOE_EXPERT_STORE_GLU_ROWS=8` | Bounded store: the fewest rows served by the store GLU. Below it, the in-place GLU feeds the store down. |
| `GMLX_DRAFT_HEAD` | `q8`/`q8_0`/`q4`/`q4_0`/`q4_k` quantized draft head (PI8 auto on `q4`, explicit on `q8`), `f16` stock. Default `q8` (`q4`: Hy4 DFly2, NemoChonk MTP). |
| `GMLX_DFLASH2_TREE=0` | Disable Tree-DFlash2 best-first candidate tree verification on supporting targets (NemoChonk) and fall back to linear DFlash 2 block drafting. Default `1`. |
| `GMLX_DFLASH2_TREE_MAX_NODES=N` | Max drafted nodes (excluding anchor) in Tree-DFlash2 verify, 1 to 15. Default `5` when `GMLX_DFLASH2_TREE_ZEROSYNC=1`, `15` (trimmed) when `0`. |
| `GMLX_DFLASH2_TREE_ZEROSYNC=0` | Sync draft tree to host before verify so `GMLX_DFLASH2_TREE_CAL` and `verify_costs` trim prefix length. Default `1`. |
| `GMLX_DFLASH2_TREE_CAL=F` | Probability multiplier in the Tree-DFlash2 prefix cost model (used when `GMLX_DFLASH2_TREE_ZEROSYNC=0`). Default `1.0`. |
| `GMLX_CONTEXT_COPY_ROLLING=1` | Use `RollingSuffixCopy` (prompt plus generated output) instead of prompt-only `PromptCopy` when context copy is enabled. Default `0`. |
| `GMLX_CONTEXT_COPY_KEY=N`, `GMLX_CONTEXT_COPY_MIN=N`, `GMLX_CONTEXT_COPY_FIXED_MIN=0` | Key length (8), min copy (6), and adaptive floor for `RollingSuffixCopy`. |
| `GMLX_DFLASH2_COPY=1` | Enable context copy ahead of Tree-DFlash2 rounds when `copy_prompt` is supplied (via `GMLX_CONTEXT_COPY=1`) and rollback exists. Default `0`. |
| `GMLX_DRAFT_BLOCK_SIZE` | Block size of each speculative round for `serve`, as `--draft-block-size` sets. A round drafts one token fewer. |
| `GMLX_NEM_MTP_BLOCK=N` | Block of a Nemotron-H native head, drafts plus one: 8 on Nemotron 3.5 Transcribe, 3 on the others. `--draft-block-size` cannot go deeper. |
| `GMLX_NEMOCHONK_MTP_BLOCK=N` | Block size of a NemoChonk MTP head, drafts plus one, 2 to 8. Unset sizes the block to fit `GMLX_NEMOCHONK_MTP_LADDER`. |
| `GMLX_NEMOCHONK_MTP_LADDER` | Drafts per NemoChonk MTP round by first-token confidence (`conf:drafts` steps). Default `0.9:4,0.5:2,0:1`. `0` drafts a fixed block. |
| `GMLX_NEMOCHONK_MTP_HEAD_SUBSET=0` | Run the full vocabulary head on NemoChonk MTP drafts instead of skipping the longest unused token range. |
| `GMLX_Q4_MTP_LADDER` | Drafts per round by first-token confidence (`conf:drafts` steps). Default `0.9:5,0.5:3,0:1` (Flash-Next), `0.5:2,0:1` (Qwen4). `0` drafts a fixed three. |
| `GMLX_Q4_MTP_STREAK_CAP=N` | After a Qwen3.8-Flash-Next round where the model rejected a draft, draft at most N tokens. The default is 3, and `0` lifts the cap. |
| `GMLX_HY4_MTP_LADDER` | Drafts per Hy4-flash round by first-token confidence (`conf:drafts` steps, where 0 runs a plain step). Default `0` (fixed two drafts). |
| `GMLX_HY4_MTP_STREAK_CAP=N` | With a Hy4-flash ladder, draft at most N tokens after a round where the model rejected a draft. Default `0`: no cap. |
| `GMLX_MTP_PREEMPT=0` | Make queued requests wait for a lone speculating request to finish, instead of moving it onto the batch loop so they can join. |
| `GMLX_MTP_RESUME=0` | A batch that grew past the width cap keeps speculation off after it shrinks back. A parked batch still re-arms after its cooldown. |
| `GMLX_MTP_MIXED` | `1` runs a batch past the width cap as a [mixed batch](speculative-batching.md#mixed-batches), `auto` does except on MoE targets. Default `0`, plain decode. |
| `GMLX_MTP_MIXED_BLOCK=N` | Verify blocks of N positions in a mixed batch round, instead of the size picked from the batch width. |
| `GMLX_SPEC_BATCH_PARK=0` | A batch within the width cap speculates whatever its rounds cost, and is never [parked](speculative-batching.md#parking-a-batch-that-speculates-slower). |
| `GMLX_SPEC_PARK_WINDOW=N`, `GMLX_SPEC_PARK_PROBE=N`, `GMLX_SPEC_PARK_COOLDOWN=N`, `GMLX_SPEC_PARK_MARGIN=F` | Rounds per window (12), probe steps (12), first cooldown steps (256), margin over plain (0.02). |
| `GMLX_SPEC_PARK_WARMUP=N` | Speculative rounds after a batch arms or re-arms excluded from park windows (4). |
| `GMLX_SPEC_PARK_RING=N` | Number of trailing positions per row kept by a parked batch for re-arming (128). `0` re-arms from a single position. |
| `GMLX_DFLASH_BATCH_ROWS=N` | Caps `rows * block` for multi-row Qwen4 DFlash 2 drafts to N (16), at least 2 tokens per row. |
| `GMLX_DFLASH_BATCH_BLOCK=N` | Maximum Qwen4 DFlash 2 block size for multi-row batches (4). |

`GMLX_MOE_EXPERT_STORE` loads read each stack past the page cache without
wiring the mapped copy (outputs differ slightly in rounding from views).
No store is built during training, on CPU, on sharded/over-budget loads,
with streamed experts, or on blocks with expert/shared-expert adapters
(later adapter installs drop the store).

By default a speculative round's allocator clear runs in the next round
while the GPU works, and a finished batch's after the step's responses are
queued. The same clears run as with `GMLX_SPEC_CLEAR_IN_FLIGHT=0`. A
finished batch's clear still runs before a prefill in the same step, so
before its final token, and a held round clear is dropped once another
clear has run after it was booked: another request's prefill, the step-end
release clear, or the post-prefill store's clear. That release clear waits
`GMLX_SERVE_FIRST_YIELD_US` first, so a final token goes out first, unless
the step already waited for a first token.

A speculative prefill chunk at a checkpoint, a row end or the last column,
or one that seeds the drafter, waits for its forward under any
`GMLX_SPEC_QUIET_CHUNKS`, and `GMLX_SPEC_QUIET_CHUNKS=0` has no effect with
`GMLX_SPEC_CKPT_ASYNC=1`. For a drafter that reads only the newest chunk's
hidden, a speculative prefill chunk ahead of the last evaluates only the
cache by default, as a plain prefill chunk does
(`GMLX_SPEC_SKIP_UNREAD_HIDDEN`).

On Hy4 and Hy4-flash, `GMLX_SPEC_VERIFY_ONE_SUBMIT=1` cannot force the one
submission for a drafter that does not ask for it: the switch only turns it
off. `GMLX_SPEC_VERIFY_AHEAD` defaults to 0 for a Hy4-flash DFly2 verify in
one submission, else to 2 on a DFly2 confidence cut, 1 for one submission
and 0 otherwise. `GMLX_SPEC_BEHIND_ONE_BUFFER` is on where the draft is one
buffer and the verify one submission (Hy4 and Hy4-flash DFly2), and `1`
turns it on wherever the draft is one buffer. `GMLX_DFLASH_ROW_FLOOR=0`
turns the draft cut off.

`GMLX_SPEC_VERIFY_HEAD_START` is read on Hy4-flash only. It builds the
verify's input, top and first layer's front while the round waits, and the
verify then takes up the cut's own. A deferred cut otherwise builds the
verify during the draft at the last cut's width: `GMLX_SPEC_CUT_PREDICT` is
on for Hy4 DFly2 and off for Hy4-flash DFly2, where `1` turns it on.

## Prompt cache

The switches for each prompt cache layer are read in `gmlx/spec/engine.py`
and `gmlx/cache/`, and
[Prompt cache internals](prompt-cache.md#the-cache-layers) describes the
layers.

| Variable | Meaning |
|----------|---------|
| `GMLX_SPEC_APC=0` | Turn every speculative cache layer off at once, including lookups, stores, the sidecar and the checkpoint tier. |
| `GMLX_SPEC_APC_RETIRE=0` | Turn off only the retirement store. |
| `GMLX_SPEC_APC_SIDECAR=0` | Turn off only the drafter-KV sidecar. |
| `GMLX_SPEC_APC_CKPT=0` | Turn off only the checkpoint tier, so the exact full-clone path serves those models. |
| `GMLX_SPEC_APC_ENTRIES` | Keep this many entries in the prefix layer. |
| `GMLX_SPEC_APC_SIDECAR_ENTRIES` | Keep this many entries in the drafter sidecar. |
| `GMLX_SPEC_APC_BUDGET_MB` | Keep the prefix layer within this many MB. |
| `GMLX_SPEC_APC_SIDECAR_BUDGET_MB` | Keep the drafter sidecar within this many MB. |
| `GMLX_APC_STORE_EVAL_CHUNK` | Evaluate this many blocks per step in the post-prefill store, which bounds the stall on a long prompt. |
| `GMLX_APC_CKPT_INTERVAL` | Space prefill checkpoints this many tokens apart. `0` saves only the final checkpoint. |
| `GMLX_APC_CKPT_REPLAY=0` | Disable the replay checkpoint, so an identical resend prefills cold again. |
| `GMLX_APC_CKPT_REPLAY_MIN` | Take a replay checkpoint on a recurrent model only for a prompt of at least this many tokens. The default is `32`; the system anchor's is `1024`. |
| `GMLX_APC_CKPT_SHORT_REPLAYS` | Keep this many replay checkpoints of prompts under 1024 tokens that did not become their prompt's record. The default is `8`. |
| `GMLX_APC_CKPT_TURN=0` | Disable the turn checkpoint, so next-turn reuse falls back to the interval grid. |
| `GMLX_APC_CKPT_SYS=0` | Disable the system-prompt anchor on both tiers. |
| `GMLX_APC_CKPT_SYS_MIN` | Anchor a system prompt only past this many tokens of shared prefix. |
| `GMLX_APC_ANCHOR_ENTRIES` | Keep this many system-prompt anchors on an exact-tier model. |
| `GMLX_APC_ANCHOR_BUDGET_MB` | Keep the exact-tier anchors within this many MB. The newest anchor is never evicted. |
| `GMLX_APC_CKPT_TRIPWIRE` | Warn about a model that stores nothing, or that matches but adopts nothing, after this many requests. `0` silences both warnings. |
| `GMLX_APC_CKPT_RECORDS` | Keep this many checkpoint records. |
| `GMLX_APC_CKPT_BUDGET_MB` | Keep the checkpoint payload within this many MB, counted apart from the pool. Unset, checkpoints and the pool's blocks share the pool's memory share. |
| `GMLX_APC_DECODE_CKPT` | Snapshot a checkpoint-tier model at this interval in generated tokens. `0` turns it off. |
| `GMLX_APC_RETIRE_LCP=0` | Key retirement on the forwarded ids instead of the predicted next-turn render. This also disables decode-time snapshots. |
| `GMLX_APC_FRESH_WAIT_MS` | Admit siblings that arrive together one at a time, holding each at most this many ms. `0` disables the gate. |
| `GMLX_APC_FRESH_MIN` | Hold a sibling only past this many uncovered shared-prefix tokens. |

## Attention and KV cache

These switches change how attention runs or how the KV cache is stored, or
log the attention route.

| Variable | Meaning |
|----------|---------|
| `GMLX_KVARN=0` | Disable `--kv-quant-scheme kvarn` at cache build, so the model runs fp16 KV. |
| `GMLX_KVARN_SDPA=0` | Route kvarn decode through the materialize path instead of the fused record kernels. Output differs at fp16 rounding only. |
| `GMLX_KVARN_FA=0` | Keep kvarn MTP verify on the vector kernel instead of the matrix-unit kernel. Numerics match to fp16 rounding. |
| `GMLX_ROPE_FACTORS=0` | Disable the patch that rebuilds Llama-3.1-style per-dimension rope scaling from GGUF metadata. |
| `GMLX_SPARSE_ARCHS` | Name extra architecture modules for the sparse attention route, comma separated, to quality-gate a new architecture. |
| `GMLX_SDPA_DEBUG=1` | Log the attention route of the first long calls, so a wrong route on a new architecture shows in the log. |
| `GMLX_KV_APPEND_INPLACE=0` | Append decode rows with a slice write, which copies the whole KV cache while a step still reads it, instead of writing them in place. |
| `GMLX_KV_PAGED` | Paged KV pool: `off` (default), `dense`, `window`, `kv8` (8-bit, group 64, head dim 64/128/256/512, info log on skip), `kvarn`, `all`, or a list. |
| `GMLX_KV_PAGED_HIT_POLICY` | Override paged prefix-hit restore: `copy` (private pages) or `map` (shared prefix pages). Unset copies lone rows and maps batches. |
| `GMLX_KV_PAGED_AUDIT=1` | Fill quarantined and rolled-back paged KV rows with `0xFF` (NaN) after stream sync so stale readers surface as NaN. |
| `GMLX_KV_GROW_DIV` | The KV cache grows by this fraction of its size, rounded to 256 rows. The default is `8`, and `0` grows by 256 rows. |
| `GMLX_KV_GROW_CAP` | The largest KV cache growth step, in rows. The default is `8192`, and `0` means no cap. |
| `GMLX_ROUTE_LOG=1` | Print per-route attention call counts at process exit. Models that build their own bias add their own names, such as `inkling2_dense_sliding`. |
| `KV_KEY_BITS`, `KV_VALUE_BITS` | Upstream mlx-vlm widths for kvarn keys and values, for the whole server. They override [`GMLX_KVARN_BITS`](../env-vars.md#runtime). |
| `GMLX_CASCADE_SDPA=0` | Disable the shared-prefix cascade decode route, which reads a shared prefix once per step for the whole batch. A split model follows the coordinator. |
| `GMLX_CASCADE_MIN_P` | Shortest shared prefix, in tokens, that the cascade route handles. The default is `1024`. A split model follows the coordinator. |
| `GMLX_GQA_SDPA_MINKV128` | Fewest keys at which one-row head dim 128 decode at GQA group 8 or 10, as in Flint and Ripple, takes the mlx-kquant decode kernel. The default is `1024`. |
| `GMLX_GQA_SDPA_MINKV128_MID` | Fewest keys at which one-row head dim 128 decode at GQA group 5 to 7 takes the mlx-kquant decode kernel. The default is `2048`. |
| `GMLX_GQA_SDPA_MINKV128_MASK` | Fewest keys at which head dim 128 decode takes the mlx-kquant kernel at 1 row and GQA group 2 to 4, or in a served batch at 2 to 8 or 10. Default 4096. |
| `GMLX_SWA_KQ=0` | On NAX GPUs (M5), keep sliding-window prefill (Flint, Gemma 4, Muse Glimmer, Muse Spark) on stock attention instead of the mlx-kquant window kernel. |
| `GMLX_GQA_SDPA_NAX512=0` | On NAX GPUs (M5), keep gemma-4 global-layer decode on the previous kernel instead of the faster one past 768 to 3072 keys. |
| `GMLX_MSA_GATHER_MIN` | Context length past which MiniMax-M3 prefill attends over each token's selected blocks instead of the masked full cache. The default is `16384`. |
| `GMLX_MSA_GATHER_CHUNK` | Queries per gather step in MiniMax-M3 long prefill. The default is `256`. |
| `GMLX_MSA_MAX_ELEMS` | Largest MiniMax-M3 prefill score or gather tensor, in elements. The default is `2147483647`, the GPU index limit. |
| `GMLX_MSA_F32_SCORES=1` | Keep MiniMax-M3 block-selection scores in f32, as llama.cpp does. At 128K each layer's attention runs 25 to 45 percent slower. |
| `GMLX_MSA_PREFILL_TILE` | Query rows per MiniMax-M3 masked prefill tile. The default is `2048`. |
| `GMLX_MSA_DISABLE=1` | Run MiniMax-M3 with dense attention on every layer, for A/B against sparse attention. |

## Model kernels

These switches turn off, resize or trace individual model kernels and
fusions.

| Variable | Meaning |
|----------|---------|
| `GMLX_FUSED_GDN=0` | Disable the fused gated-delta Metal kernels of the Qwen3.5 and 3.6 hybrids. The fusion affects numerics. |
| `GMLX_FUSED_DENSE=0` | Disable dense-layer fusions installed at load time (Gemma 4 sliding-window QK-norm/RoPE and prefill MLP GLU, and Qwen3 residual norm handoff). |
| `GMLX_Q4_MOE_BLOCK_ROWS=N` | Widest Flash-Next MoE call that runs the fused kq block (16). `0` keeps the stock bound of 64 gathered rows, 6 rows at top_k 10. |
| `GMLX_Q4_HC_MIX=0` | Run the Flash-Next low-rank hyper-connection mix as three ops, not one kq op. |
| `GMLX_Q4_HC_JIT=0` | Run the Qwen4 hyper-connection mix (q8_0 down, float up) as the kq op, not two kernels built for its shapes. Same bits, slower decode. |
| `GMLX_Q4_HC_FOLD=0` | A Qwen4 decode step of 1 to 16 rows adds each layer output to the streams in a kernel of its own, then runs the kq mix. Same bits, slower decode. |
| `GMLX_Q4_HC_REGROUP=0` | On tensor-op GPUs a one-row Qwen4 step folds the mix in kq's form, not the regrouped sums. Low bits change, slower decode. |
| `GMLX_Q4_QSA_CORE=0` | Run the Qwen4 decode attention of a float32 query over a float32 copy of the cache rows it reads, not in place. Same bits, slower decode. |
| `GMLX_Q4_MIXED16=0` | The Qwen4 decode mixer writes no 16-bit row copy for the GDN's k-quant rows, which cast it themselves. Same bits, slower decode. |
| `MLX_BFS_MAX_WIDTH=20` | A Qwen4 model keeps MLX's default eval tape width, not 64. Same bits, slower decode at 4 and 8 rows. Read at the process's first eval. |
| `GMLX_Q4_HC_MIX_NARROW=0` | The Qwen4 and Flash-Next one-op mix keeps its mixed row float32 at decode. Past 2,048 tokens a few selected blocks differ. |
| `GMLX_Q4_MTP_VERIFY_ROWS=N` | A Qwen4 or Flash-Next MTP batch drafts no more than keeps its verify within N rows, all rows together, and at least one token a row. Default 16. |
| `GMLX_Q4_HC_INJECT_F32=0` | Keep the inject rows of a merged Qwen4 `hc_*_down_inject` tensor as wire, not float32. The residual streams then run in half precision and decode is slower. |
| `GMLX_Q4_QSA_NORM_ROPE=0` | Run the Flash-Next indexer norm and rope as op chains, not one fused kernel. |
| `GMLX_Q4_QSA_ROWS_SDPA=0` | Qwen4 and Flash-Next sparse attention over a decode row or a block of queries gathers its pages, not reading them in place through kq paged rows. |
| `GMLX_Q4_QSA_ROWS_DECODE=0` | A Qwen4 or Flash-Next decode step past the sparse boundary keeps the paged decode kernel, not kq paged rows. Its low bits change. |
| `GMLX_Q4_QSA_ROWS_PREFILL=0` | A Flash-Next prefill chunk past the sparse boundary keeps the block-sparse kernel, not kq paged rows, on a GPU with tensor-op units. |
| `GMLX_Q4_QSA_SPLIT_ROWS=0` | A Qwen4 prefill window that crosses the sparse boundary runs one dense token mask, not causal attention then kq paged rows. Slower, low bits change. |
| `GMLX_Q4_QSA_KQ_INDEXER_TOPK=0` | Run the Qwen4 prefill indexer through the materialized score matrix and top-k, not kq streaming `dsa_indexer_topk`. Uses more memory at long contexts. |
| `GMLX_Q4_QSA_BATCH_SPARSE=0` | Run a concurrent sparse Qwen4 decode batch row by row, not through `qsa_batch_sparse_select` and `qsa_batch_sparse_attend`. Slower past 2,048 tokens. |
| `GMLX_Q4_SCORE_TAIL=0` | The Qwen4 indexer's prefill block scores run relu, the head sum, the scale, the mask and the cast as ops, not one kernel. Same bits, slower prefill. |
| `GMLX_Q4_F32_SKINNY=0` | A Qwen4 projection with a 16-bit weight reads a float32 decode row through MLX's matmul, which copies the whole weight to float32 on each call. Much slower. |
| `GMLX_Q4_ROW1_MLX=0` | A one-row Qwen4 float32 projection runs kq `skinny_matmul`, not the kernel that keeps the bits of MLX's float32 matmul. Slower, and its low bits change. |
| `GMLX_Q4_ROW1_GEMV=1` | A one-row Qwen4 float32 projection runs the multi-row gemv. Its low bits change. |
| `GMLX_Q4_GATHER_SEL=0` | A Qwen4 sparse decode gathers K and V through a row index built first, not from the block selection inside the gather kernel. Same bits. |
| `GMLX_Q4_ATTN_Q16=1` | Round a Qwen4 decode or verify query of float32 streams to the cache's 16-bit dtype before attention. Faster at 4 to 8 rows. Its low bits change. |
| `GMLX_Q4_FUSED_PAIRS=N` | Most row and expert pairs a Qwen4 MoE call keeps on the fused expert gathers. Default `GMLX_Q4_MOE_BLOCK_ROWS` times top_k, plus one. |
| `GMLX_Q4_QKVZ_ROWS=0` | A Qwen4 or Flash-Next GDN decode or prefill step runs `in_proj_qkv` and `in_proj_z` as two calls, not one on `attn_qkv_gate`. Same bits, slower. |
| `GMLX_Q4_MOE_TAIL=0` | A Qwen4 MoE layer mixes its experts and shared expert, then adds the result to the residual streams, as separate ops, not one kernel. Same bits, slower. |
| `GMLX_Q4_MOE_DOWN_TAIL=0` | A Qwen4 MoE layer of 2 to 8 rows runs its q8_0 down gather and the mix after it as two kernels, not one. Same bits, slower decode. |
| `GMLX_Q4_SILU_MUL=0` | The Qwen4 shared expert of 1 to 4 rows runs its activation and product as separate ops, not one compiled op. Same bits, slower decode. |
| `GMLX_Q4_MTP_NARROW=0` | The Qwen4 draft head's hyper-connection mixers keep float32 rows for its float projections. Slower drafts. Served tokens are the same: the target verifies them. |
| `GMLX_GDN_SPLIT_CONV=0` | The fused gated-delta decode joins the conv window into one array first, not reading the cached rows and the new row in place. Same bits. |
| `GMLX_GDN_SG=N` | Simdgroups per value head in the fused gated-delta decode kernel (1 to 16, dividing value head dim). Defaults to 8, or 16 on M3+ for small head counts. |
| `GMLX_F16_HEAD_ROWS=0` | The 2 to 16 row gemv of 16-bit weights (Qwen4 and gated-delta projections, verify heads) runs its first kernel. Same bits, slower. |
| `GMLX_FUSED_MOE_SWIGLU_OAI=0` | Run MiniMax-M3 MoE layers on the stock expert gathers, with the shared expert as its own MLP. `=1` fuses every codec, even where that is slower. |
| `GMLX_FUSED_MOE_SITU=0` | Run Kimi K3 and Inkling 2 experts on the stock gathers instead of the fused situ gate and up gather. |
| `GMLX_FUSED_MOE_SHEXP_OAI=0` | Run the MiniMax-M3 shared expert as its own MLP instead of inside the fused expert kernels. Slower. |
| `GMLX_GDN_BA_CAT=0` | Run the gated-delta b and a projections as two matmuls instead of one over their joined weight. Output is bit-identical. |
| `GMLX_HADAMARD_KERNEL=0` | Run the Hadamard-fold rotation as MLX ops instead of the mlx-kquant kernel. Numerics match to one rounding. |
| `GMLX_HADAMARD_FUSE=0` | Rotate the input of a folded down or output projection in its own dispatch instead of inside the gate kernel. |
| `GMLX_HADAMARD_TRACE=1` | Count the rotations on a folded file since the last `hadamard_modules.reset_rotation_count` call, read back through `hadamard_modules.rotation_count`. |
| `GMLX_HADAMARD_ROTATE=0` | Skip the Hadamard-fold rotation. The model produces garbage, and a benchmark measures the whole cost of the rotation. |
| `GMLX_KQ_OUT_SCALE=0` | Apply NVFP4 weight scales in a multiply after each projection instead of inside the mlx-kquant kernels. The fusions then skip the scaled projections. |
| `GMLX_KQ_ROUTER_MM=0` | Run the Qwen4 MoE router as a matmul and a router op at 1 to 16 rows, with kq's sums, not the lane form or the one mlx-kquant op. |
| `GMLX_ROUTER_ONE=0` | Run a one-row fused MoE router as kq's op, not gmlx's one-kernel copy, with the same bits. On Qwen4 it also turns the lane form off at 1 to 16 rows. |
| `GMLX_Q4_ROUTER_F32=1` | Sum Qwen4's MoE router logits at 1 to 16 rows on the float32 rows in mlx-kquant's order, not in the lane order on bfloat16 rows. Read once at load. |
| `GMLX_KQ_SKINNY=0` | Run the routers and dense projections that take the mlx-kquant skinny matmul at a few rows, and the Qwen4 one-op router at 1 to 16, on the stock matmul. |
| `GMLX_MOE_GATEUP_CONCAT=0` | Disable the prefill gate and up expert concat, which trades a second resident copy of the wire bytes for one gather. |
| `GMLX_MOE_GATEUP_CONCAT_MAX_MB` | Cap the concat copies at this many MB, stamping layers in order until the cap is reached. |
| `GMLX_MOE_GATEUP_CONCAT_HEADROOM_GB` | Skip a concat copy that would leave less than this many GB under the memory ceiling. `0` turns the check off. |
| `GMLX_MOE_MIX_BITS=0` | A sorted MoE prefill unsorts, weighs and sums its routed rows as three ops, not one kernel. Same bits, slower prefill. |
| `GMLX_MOE_MIX_PREFILL=0` | Keep the eager unsort and score mix after the sorted-prefill down gather instead of one `gather_mix` dispatch. |
| `GMLX_MOE_ROW_MAP=0` | Build the sorted copy of the activations before the sorted-prefill gate and up gathers for every expert codec. `1` maps every codec. Same bits. |
| `GMLX_GLM5_ABSORBED_MAX_L` | Run GLM-5.3-Flash MLA layers in the absorbed MQA form up to this many queries. `0` expands the latent per head everywhere. |
| `GMLX_GLM5_INDEXER_DECODE=0` | Score the GLM-5.3-Flash indexer inline instead of through the fused scorer and radix top-k. |
| `GMLX_GLM5_SPARSE_INDEXED=0` | Disable index-gathered attention for GLM-5.3-Flash sparse decode and verify. |
| `GMLX_GLM5_KDA_FUSED_MAX_T` | Run GLM-5.3-Flash KDA steps up to this width as one fused decode dispatch. `0` restores the op chain everywhere. |
| `GMLX_GLM5_KDA_CHUNK=0` | Keep GLM-5.3-Flash KDA prefill on the token-sequential kernel instead of the chunked recurrence. |
| `GMLX_GLM5_KDA_CONV=0` | Keep the eager GLM-5.3-Flash KDA prefill chain instead of the mlx-kquant glue kernels. |
| `GMLX_HC_M1_MAX_ROWS` | Run hyper-connected steps up to this many rows on the fused per-row kernels. Wider steps take the GEMM route. |
| `GMLX_HC_M1_FUSED=0` | Disable the fused per-row hyper-connection kernels, leaving every step on the GEMM route. |
| `GMLX_HC_FUSED_CYCLE=1` | Run each non-lagged hyper-connection cycle of a decode or verify step as one mlx-kquant dispatch instead of two. Bit-identical and slower. |
| `GMLX_HC_FUSED_LAG_CYCLE=0` | Run each DeepSeek-V4.1 lagged hyper-connection cycle as two dispatches instead of one mlx-kquant dispatch. |
| `GMLX_DS41_HC_FUSED=0` | Run DeepSeek-V4.1 hyper-connection cycles op by op instead of on the fused kernels. |
| `GMLX_DS41_FFN_IN_FUSED=0` | Run DeepSeek-V4.1 FFN hyper-connection collapse, FFN RMSNorm and MoE router as separate dispatches instead of one fused Metal kernel. |
| `GMLX_DS41_BOUND=0` | Run DeepSeek-V4.1 recorded layers via `fused_call` instead of bound sessions and `bound_call_chain` (also disabled by `GMLX_Q4_DECODE_BOUND=0`). |
| `GMLX_DS41_SDPA_ROPE=0` | Apply DeepSeek-V4.1 query tail-RoPE, output inverse tail-RoPE and head-group transpose outside `sdpa_sparse_decode`. |
| `GMLX_DS41_QAT_FUSED=0` | Run DeepSeek-V4.1 quantization round trips as compiled op chains instead of one kernel each. Output is bit-identical. |
| `GMLX_DS41_SPARSE_KERNEL=0` | Run DeepSeek-V4.1 decode attention as a gather and op chain instead of `sdpa_sparse_decode`. |
| `GMLX_DS41_NAX_SPARSE_DECODE` | Force DeepSeek-V4.1 window-only and small-pool decode, verify and DSpark stage steps up to 16 rows onto (`1`) or off (`0`) `sdpa_sparse_decode`. Unset uses NAX. |
| `GMLX_DS41_SPARSE_KERNEL_BLOCK=N` | Set the queries per `sdpa_sparse_decode` call in a DeepSeek-V4.1 prefill. `0` keeps prefill blocks on the op chain. |
| `GMLX_DS41_SPARSE_PREFILL=0` | Run DeepSeek-V4.1 prefill attention as `sdpa_sparse_decode` query blocks instead of one `sdpa_sparse_prefill` call per layer. |
| `GMLX_DS41_INDEXER_DECODE=0` | Compute DeepSeek-V4.1 decode indexer scores on the inline op chain instead of the fused kernel. |
| `GMLX_DS41_POOL_FP4=0` | Keep the DeepSeek-V4.1 latent pool as fp16 rows instead of FP4 codes. Output is bit-identical. |
| `GMLX_DS41_INDEXER_KV_Q8` | Pack the DeepSeek-V4.1 indexer key pool to 8-bit group-32 (`1`) or keep it fp16 (`0` or unset, including under `kv_bits`). |
| `GMLX_DS41_INDEXER_CAND=0` | Score every pooled row under a mask in the later DeepSeek-V4.1 indexer layers instead of only the candidate rows. |
| `GMLX_DS41_PREFILL_STEP=N` | Prefill DeepSeek-V4.1 in N-token chunks. `0` restores the generic default. |
| `GMLX_DS41_PREFILL_TAIL=0` | Run every DeepSeek-V4.1 layer on every prompt row instead of skipping rows no later window reaches. |
| `GMLX_DS4_PREFILL_BLOCK=N` | Set the DeepSeek-V4.1 prefill query-block width for the window, sparse and indexer scores. `0` scores the whole chunk. |
| `GMLX_DSA_INDEXER=0` | Compute DeepSeek-V4 and V4.1 indexer scores and top-k on the inline fp32 op chain instead of the mlx-kquant kernels. |
| `GMLX_GDP_FUSED=0` | Run NemoChonk Gated DeltaProduct decode and verify steps on the op chain instead of the single-dispatch fused kernel. |
| `GMLX_NEMOCHONK_HC_JIT=0` | Run NemoChonk 3-stream hyper-connection reads and writes as compiled MLX ops instead of fused Metal kernels. |
| `GMLX_DSA_INDEXER_Q=0` | Keep the indexer GEMM on fp16 operands where tensor-op hardware would run the int8 kernel. Output is bit-identical. |
| `GMLX_HY4_WPROJ_GEMV_ROWS=N` | Up to N rows (8), the Hy4 indexer's head weights take one matrix-vector product a row, the bits of one row alone; `1` takes the matmul from 2 rows. |
| `GMLX_HY4_SPARSE_DISABLE=1` | Make every Hy4-preview and Hy4-flash sparse layer attend all of its keys instead of the indexer's picks. The indexer still runs. |
| `GMLX_HY4_IHC_KERNEL=0` | Run Hy4-preview and Hy4-flash hyper-connection steps op by op instead of on the fused kernels. |
| `GMLX_HY4_IHC_FUSE=0` | Run the expand that closes a hyper-connected sublayer and the next sublayer's collapse as two dispatches instead of one. Output is bit-identical. |
| `GMLX_HY4_IHC_STAGED=0` | Run a decode step's hyper-connection collapse as one dispatch instead of the staged form that spreads a row over many threadgroups. |
| `GMLX_SENSENOVA_MHC_KERNEL=0` | Run SenseNova Loop's mHC routing and merges op by op, with no Metal kernels. Bit-identical to `GMLX_SENSENOVA_MHC_FUSED=0`. |
| `GMLX_SENSENOVA_STREAMS_F32=0` | Keep SenseNova Loop's two mHC residual streams in the activation dtype instead of float32. |
| `GMLX_SENSENOVA_MHC_FUSED=0` | Run each SenseNova Loop router as MLX ops and two kernels instead of one kernel that also does the merge before it. Router logits round differently. |
| `GMLX_HY4_IDX_KERNEL=0` | Score the Hy4-preview indexer and pick its top-k on the op chain instead of the fused kernels. |
| `GMLX_HY4_IDX_KQ=0` | Score the Hy4-flash pooled indexer and pick its top-k on the op chain instead of the mlx-kquant kernels. |
| `GMLX_HY4_SPARSE_KQ=0` | Run Hy4-flash sparse attention as a gather and op chain instead of the mlx-kquant sparse kernels. |
| `GMLX_HY4_SWA_ROLL=0` | Keep every key on Hy4-flash sliding-window layers instead of the window alone. Their memory then grows with the context. |
| `GMLX_HY4_KEYS_DENSE=0` | Expand Hy4-flash per-head keys through the K-quant gather instead of a matmul on the dequantized stack. |
| `GMLX_HY4_ROW_KERNEL=0` | Build a Hy4-flash decode step's key and query rows on the op chain instead of one kernel each. Output is bit-identical. |
| `GMLX_HY4_PICKED_KERNEL=0` | List the picked pool rows of a Hy4-flash verify block or sparse prefill chunk on the op chain instead of one kernel. Output is bit-identical. |
| `GMLX_HY4_ROUTER_ROWS=0` | Score Hy4, Hy4-flash and its drafter's MoE router logits of 2 to 8 rows on the one-row kernel, the gate read once a row. Output is bit-identical. |
| `GMLX_HY4_DRAFT_KERNELS=0` | Build each Hy4-flash DFly2 draft layer's context on the op chain instead of one kernel. Output is bit-identical. |
| `GMLX_HY4_ADD_NORM=0` | Add a Hy4-flash MoE block's shared expert output, and its DFly2 drafter's residuals, in separate dispatches instead of in the norm's. Output is bit-identical. |
| `GMLX_HY4_QA_NORM_FOLD=0` | Run a Hy4-flash decode step's query projection and its `q_a_layernorm` as two dispatches instead of kq's one. Output is bit-identical. |
| `GMLX_HY4_QKVA_PAIR=0` | Run a Hy4-flash decode step's normed query projection and its key-value projection as two dispatches instead of kq's one. Output is bit-identical. |
| `GMLX_HY4_HEAD_KERNEL=0` | Run Hy4-flash's head mix and final norm op by op after the last expand instead of in the fused expand and collapse dispatches. Output differs by one rounding. |
| `GMLX_HY4_IDX_Q_KERNEL=0` | Build the Hy4-flash indexer's query at decode widths (rope, join, cast to the pool's type) op by op instead of in one kernel. Output is bit-identical. |
| `GMLX_HY4_ENGRAM_KERNELS=0` | Run Hy4-flash's engram lookup norm and its write to the streams op by op instead of in two kernels. Output is bit-identical. |
| `GMLX_HY4_RECORDS=1` | Replay a Hy4-flash decode step or verify block of up to 8 rows as kq records around each layer's cache reads: less host time, same bits. |
| `GMLX_HY4_RECORDS_MAX=<n>` | Cap the kq record handles Hy4-flash holds (default 2048). Parts past the cap are built plain. |
| `GMLX_INKLING2_DRAFT_HEAD_BITS=<n>` | Bits of the head copy the Inkling 2 DSpark draft rows read (default 4); 0 reads the target's head. Verify keeps the target's head. |
| `GMLX_INKLING2_MIX_NORM=0` | Run an Inkling 2 depth mix and the RMS norm it feeds as two kernels instead of one. Output is bit-identical. |
| `GMLX_INKLING2_RECORDS=1` | Replay each Inkling 2 decode and verify layer visit as two kq records: less host time, same bits. Off by default: served rounds are GPU-bound and gain nothing. |
| `GMLX_INKLING2_RECORDS_MAX=<n>` | Cap the kq record handles Inkling 2 holds (default 2048). Layouts past the cap run plain. |
| `GMLX_INKLING2_ROW_KERNEL=0` | Run Inkling 2's decode and verify kernels, the fused verify attention among them, as op chains. Output matches to rounding. |
| `GMLX_INKLING2_ROW_CUT=<p>` | Keep only the leading drafts whose DSpark chance stays at or above `p`; 0 is off. Default 0.3 where every expert layer can skip or share cut rows, else 0. |
| `GMLX_INKLING2_ROW_CUT_ABSENT=0` | With `GMLX_INKLING2_ROW_CUT` on, give cut verify rows the last kept row's experts instead of no experts. |
| `GMLX_INKLING2_SKINNY_ROUTER=0` | Compute Inkling 2 router logits at 2 to 16 rows with MLX's matmul, which rounds its float32 inputs, instead of the float32 skinny kernel. |
| `GMLX_HY4_KQ_ROUTER=0` | Run a Hy4-flash decode step's expert routing as an op chain instead of one mlx-kquant dispatch. |
| `GMLX_HY4_ROUTER_SPLIT=0` | Compute Hy4-flash router logits at decode widths with the stock matmul instead of the split-sum kernel. |
| `GMLX_HY4_IDX_W_ROWS=0` | Compute Hy4-flash indexer head weights at 1 to 8 rows and in a decode batch with stock matmul, not split-sum. Picks can differ in rounding. |
| `GMLX_HY4_IMAGE_POS_1D=1` | Rotate Hy4-flash image slots at their slot index, as llama.cpp does, instead of the reference's (t, h, w) positions. |
| `GMLX_CB_PHASE=0` | Disable the per-phase command-buffer caps (same output, slower decode). `MLX_MAX_OPS_PER_BUFFER` or `MLX_MAX_MB_PER_BUFFER` set by hand holds in every phase. |
| `GMLX_CB_FINE_DECODE=1` | Decode a model in memory on 50 ops per command buffer, not 400, with no size cap, and its prefill beside a decode on 50 ops. Streamed models keep theirs. |
| `GMLX_CB_BESIDE_MB=<mb>` | Most MB per buffer of a prefill beside another engine's decode, `2048` by default. Halved to 128 MB as free memory runs short, then its prefill caps. |
| `GMLX_NATIVE_FP` | MXFP4 and NVFP4 layout. `auto`, the default, keeps the file bytes as `wire` does, and `packed` copies MoE experts into MLX's layout. |
| `GMLX_BATCH_INVARIANT=1` | Run small float `nn.Linear` layers on a row-count-invariant kernel. Raw-array routers, router calls under 64 rows and training are not covered. |
| `GMLX_BATCH_INVARIANT_MAX_OUT` | Most outputs of a float projection that the batch-invariant kernel takes. The default is `512`. |
| `GMLX_LORA_EPILOGUE` | Where a dense LoRA layer on a K-quant base adds its delta. `auto` picks the in-kernel path by GPU class, rank and row count. `always` and `never` force a path. |
| `GMLX_IMAGE_LORA_PLACEMENT` | How image LoRA pairs for q, k or v run on a fused `qkv` weight: `block` (default) as one block-diagonal pair, `slice` per band, `split` with a split base. |
| `GMLX_IMAGE_KQ_ROUTES=0` | Run the image ops that have mlx-kquant kernels on stock ops. `glu,qk` keeps those two routes; the routes are in the table below. |

`GMLX_KQ_SKINNY=0` runs a fused MoE block's router at 2 to 64 rows, the
DeepSeek-V4 dense projections at verify widths 2 to 16, and the Nemotron-H,
K2 Horizon, Flint and Beam routers at 2 to 64 rows, on the stock matmul. With
`GMLX_MOE_ROW_MAP` unset, q4_k and q6_k experts take the sorted copy and the
other codecs read the rows through the sort's row map.
`GMLX_HY4_IDX_W_ROWS=0` covers a decode step, a verify block and a short
prefill chunk.

`GMLX_HY4_RECORDS` is off by default. Under it, a block of 7 or 8 rows takes
the stock expert route, which kq does not replay, and is built plain. A
record keeps the kernels and switch values it was made with, so a switch
changed while the process runs does not reach the recorded steps.

The image routes are on when the installed mlx-kquant has the kernels, and
`GMLX_IMAGE_KQ_ROUTES` is read once, when the image pipeline is imported.
It takes `0`, `1`, or a comma list of routes to keep. Any other value
warns and keeps every route.

| Route | What runs on an mlx-kquant kernel |
|---|---|
| `qk` | The q and k norm with RoPE |
| `glu` | The gate and up products of a Z-Image feed-forward with their swiglu |
| `lora` | A K-quant layer under a LoRA with its delta |
| `resid` | The Qwen-Image 2.1 attention output and MLP output products with the gated residual add after each |
| `conv` | The 3x3 convs of the VAE on the default `kq` conv path, in bfloat16 |

An image at a fixed seed differs between the kernels and the stock ops.
The difference is rounding, not an error. mlx-kquant's own switches
(`KQ_GLU`, `KQ_GLU_MIN_ROWS`, `KQ_GLU_BK`) act below the route: when one
makes the op compose its two products, gmlx still hands the pair to the op
and its records name the kernel. `KQ_QMM_LORA` and `KQ_QMM_LORA_MIN_ROWS`
do the same below the `lora` route, `KQ_QMM_RESID` below the `resid` route
and `KQ_CONV_NAX` below the `conv` route.

The `resid` route takes a layer with no bias in `Q4_K`, `Q5_K`, `Q6_K` or
`Q8_0` on bfloat16 activations. The op rounds once over the rows of the
whole batch, so with guidance above 1 the two rows of a step can differ in
the last bit from one row run alone. With the `conv` route off, the `kq`
conv path runs as the `exact` one.

The `lora` route takes a K-quant layer under an adapter when its codec is
`Q4_K`, `Q5_K` or `Q6_K`, its input is at most 4096 wide and its output at
least 8192, the activations are bfloat16 with at least 1024 rows, and no
output takes more than 256 ranks: the fused `qkv` weight and the `w1` and
`w3` of Z-Image, and the fused gate and up weight of Qwen-Image 2.1. Every
other layer adds its delta on stock ops.
`GMLX_IMAGE_LORA_PLACEMENT=slice` or `split` keeps every layer there.

## Streaming

| Variable | Meaning |
|----------|---------|
| `GMLX_DECODE_LOOKAHEAD_PROBE=1` | Record predicted against actual expert routing per layer and print the recall table at exit, issuing no reads. |
| `GMLX_PIN_CAST_EXCLUDE=0` | Pin the file bytes of every every-token tensor, including the tensors the loader converts at load. |
| `GMLX_STREAM_PLE_COMPOSE=0` | Keep a streamable lookup table resident when the experts also stream. |
| `GMLX_RELEASE_PAGECACHE=0` | Keep a released over-RAM model's pages in the page cache at exit or unload. |
| `GMLX_STREAM_GPU_TOKENS` | On a fitting model with `stream` set, expert calls of this many tokens or more run on the GPU. The default is `1`, and `0` keeps them on the CPU. |
| `GMLX_STREAM_PREFETCH=0` | Disable sequential expert prefetch, which reads the experts of the next two layers into the page cache on prefill-sized calls. |
| `GMLX_STREAM_CACHE_GB` | MLX buffer cache of a streamed model in GiB inside the KV room (default `2`, or `4` without widths, or flat room size). |
| `GMLX_STREAM_ALLOC_LIMITS=0` | Keep the MLX allocator's default limits on a streamed model. With the file-backed weights past the MLX memory limit, each eval waits for the GPU work in flight. |
| `GMLX_STREAM_KV_WIDTH` | Concurrent streams the KV room is sized for. The default is `1`, and each extra stream takes its KV room out of the arena. |
| `GMLX_STREAM_UNMAP_STACKS=0` | Keep the expert stacks' Metal buffers after the feeders take a layer, instead of dropping them. |
| `GMLX_STREAM_PREFILL_TAIL_MERGE=0` | Keep the streamed prefill chunk exact, instead of folding a tail under an eighth of the chunk into the chunks before it. |
| `GMLX_STREAM_PLE=0` | Disable the streamable lookup-table tier. `1` or `disk` streams the tables even when the model fits, and `memory` holds and pins them. |
| `GMLX_TABLE_MAX_BUFFER` | Bytes a lookup table may hold in one GPU buffer. The default is the device limit, and a larger table is read row by row. |
| `GMLX_TABLE_PREAD_WORKERS` | Reader threads for each file-backed lookup table. The default is `32`. |
| `GMLX_TABLE_FILE_ROWS=N` | Largest row gather of a streamed mapped table read from the file by parallel reads. The default is `512`, and `0` turns it off. |
| `KQ_FILE_ROWS_CACHE_BYTES=B` | Bytes of rows each table caches from mlx-kquant file reads (Flash-Next defaults to 256 MiB, `0` disables). |
| `GMLX_TABLE_READAHEAD=0` | Stop reading a lookup table's rows a prefill chunk ahead: into the page cache for a mapped table, held in memory for a table read from its file. |
| `GMLX_TABLE_READAHEAD_WORKERS` | Reader threads for the table read-ahead. The default is `16`. A held table's drop reads ahead on 2 of them while a model load runs. |
| `GMLX_TABLE_WARM=0` | Stop reading a mapped lookup table whole into the page cache, which starts with the first prompt (done when the experts stay in memory and free memory allows). |
| `GMLX_TABLE_READAHEAD_COUNT=1` | Read a mapped table's pages ahead one by one and count the ones read from disk. Slower, and the chunk's own read then takes each page fault. |
| `GMLX_DECODE_FAST_DISK` | The `stream_fast_disk` policy, `auto`, `on` or `off`, as `--stream-fast-disk` sets. |
| `GMLX_DECODE_SEED=0` | Start the decode arena empty instead of seeding it with the prompt's most routed experts. |
| `GMLX_DECODE_ASYNC_GATHER=0` | Keep each streamed layer's expert gather in the next layer's eval instead of submitting it as soon as it is built. |
| `GMLX_DECODE_ARENA_RAM_FRAC` | Cap on the arena size as a fraction of physical RAM. Unset by default. |
| `GMLX_DECODE_ARENA_FORCE=1` | Honor an oversized `GMLX_DECODE_ARENA_GB` instead of clamping it to the memory not wired less the host floor, the KV room and the host overhead. |
| `GMLX_DECODE_KV_RESERVE_GB` | Flat KV reserve in GiB in place of the estimated KV room. The fallback is `8` when the header cannot size the KV cache. |
| `GMLX_DECODE_RAM_FLOOR_GB` | GiB that arena sizing keeps free for the rest of the machine. The default is 5% of RAM, at least `4`. |
| `GMLX_DECODE_PAGECACHE_GB` | Page-cache reserve in GiB that arena sizing adds to the host floor. The default is `2.5`. |
| `GMLX_DECODE_PROCESS_GB` | GiB of the process's own memory outside MLX that arena sizing leaves free. The default is `2`. |
| `GMLX_DECODE_RESIDENT_CACHE_GB` | GiB of file pages that stay resident under load, which arena sizing leaves free. The default is 1/16 of RAM, at most `8`. |
| `GMLX_PREFILL_NOCACHE=0` | Route prefill ring reads through the page cache, as [The lossless settings](../streaming.md#the-lossless-settings) explains. |
| `GMLX_RING_TIMESHARE=0` | Keep the prefill ring's room apart from the decode arena for the life of the process, instead of lending it between prefill and decode. |
| `GMLX_RING_FROM_ARENA=0` | Read every expert of a prefill pass from the disk, instead of copying the ones the decode arena holds. |
| `GMLX_PREFILL_RING_SLOTS` | Layer slots in the prefill ring. Each extra slot stages one more layer ahead and takes one layer's expert bytes from the arena. The default is `2`. |
| `GMLX_ARENA_STAGE_MAX_TOKENS` | Largest expert call, in tokens, that the arena serves by reading only its routed experts. The default is `64`. |
| `GMLX_ARENA_SPLIT_MAX_TOKENS` | Largest expert call, in tokens, that the arena splits when its routed set exceeds the arena. The default is `256`, and `0` disables splitting. |
| `GMLX_ARENA_SPLIT_MAX_SHARE` | Largest share of a layer's experts that a split call of 32 tokens or more may use. Above it, the prefill ring serves the call. The default is `0.5`. |
| `GMLX_ARENA_ROW_KERNELS=0` | Let multi-token arena calls pick expert kernels by width. The output then depends on the arena size. |
| `GMLX_PIN_WEIGHTS=0` | Do not lock the every-token weights of a streamed model in memory. |
| `GMLX_GPU_RESIDENT=0` | Skip wiring the every-token weights and the decode arena into the Metal residency set. |
| `GMLX_WIRE_CHUNK_GB` | GiB a MoE's resident wire commits at a time, each once the memory not wired has room. The default is `2`. A wire of at most 2 GiB is judged on the budget only. |
| `GMLX_RESIDENCY_ASYNC=0` | Commit decode arena residency changes and lock regrown arena memory on the decode thread, not on a background thread. |
| `GMLX_GPU_KEEPWARM=0` | Disable GPU keep-warm, which is on by default for streamed models with the decode feeder. |
| `GMLX_KEEPWARM_IDLE_S` | Seconds without streamed decode before the keep-warm heartbeat pauses. The default is `1`, and `0` runs it continuously. |
| `GMLX_DECODE_LOOKAHEAD=0` | Disable lookahead expert prestage on the decode feeder. |
| `GMLX_DECODE_LOOKAHEAD_K` | Ranked predictions the decode feeder considers on each call. The default is `6`. |
| `GMLX_DECODE_LOOKAHEAD_WORKERS` | Threads in the prestage read pool. The default is `6`. |
| `GMLX_DECODE_LOOKAHEAD_NORM` | Prediction input, `ratio` or `raw`. `raw` skips the norm-gain rescale. The default is `ratio`. |
| `GMLX_DECODE_LOOKAHEAD_MIN_P` | Reliability floor under which a prediction rank stops being submitted. The default is `0.5`. |
| `GMLX_DECODE_LOOKAHEAD_CANCEL=0` | Let unrouted predictions read to completion instead of canceling the unstarted ones. |
| `GMLX_DECODE_LOOKAHEAD_IOPOL=0` | Run the prestage pool at default disk priority instead of utility priority on a disk that is not fast. |

`GMLX_STREAM_PLE=1` or `disk` streams the lookup tables as
`--stream-experts` and `--stream-cpu` do. `memory` holds them in memory
when the model fits, for any arch, and pins them: a pinned table is not
reclaimed. Unset or `auto`, an arch that holds its tables (Hy4-flash) drops
them for another model's load or a cache's room, and reads them from the
file after. The model's `tables` key sets these words.

## Pull

| Variable | Meaning |
|----------|---------|
| `GMLX_PULL_RAM_GB` | `gmlx pull` recommends for a stock Mac with this much memory instead of this one, so the picker and `--list` can be read at another size. |

## Chat

| Variable | Meaning |
|----------|---------|
| `GMLX_CHAT_INPUT=readline` | `gmlx chat` reads prompts with readline and its `chat_history` file instead of prompt_toolkit. |

## Training

| Variable | Meaning |
|----------|---------|
| `GMLX_TRAIN_BLOCKED_ATTN=0` | Run training attention on MLX's own attention, not the query-block recompute. Calls with sinks, or of 8 queries or fewer, take gmlx's unfused ops instead. |
| `GMLX_TRAIN_GDN_CHUNK=0` | Run a training forward's gated delta scan on mlx-lm's per-token loop instead of the chunked rule in `gmlx.tune.gdn`. |
| `MLX_ENABLE_TF32=1` | Keep TF32 float32 matmul in `train`, `rl`, `distill`, and `kld`, which turn it off. The chunked gated delta rule then takes the loop. |

## Profiling

These switches time a run's parts and print or write the results.

| Variable | Meaning |
|----------|---------|
| `GMLX_ROUND_PROFILE=1` | Profile each speculative round, in the server process too. `GMLX_ROUND_LOG=/path.tsv` writes them to a TSV, with `copied` and speculating `rows` columns. |
| `GMLX_DECODE_PHASE_STATS=1` | Print the per-token split of a streamed decode between disk stalls and the eval and sync bucket at exit. A clock drop shows as a large sync bucket. |
| `GMLX_DECODE_PHASE_LAYERS=1` | With the phase stats, also print the split per layer and each token's arena misses. |
| `GMLX_DECODE_LAYER_PROFILE=1` | On DeepSeek-V4.1 and `qwen4exp` decode, evaluate after each layer part and print each part's wall time per token. |
| `GMLX_DECODE_LAYER_PROFILE=2` | Also evaluate inside attention (and the DeepSeek-V4.1 MoE), so each sub-step is one command buffer in a GPU trace. |
| `GMLX_DECODE_LAYER_PROFILE_LOG` | With the layer profile, write every mark to this path at exit, for aligning a Metal System Trace. |
| `GMLX_LAYER_PROFILE_PREFILL=1` | With the layer profile, also mark the prefill chunks. The per-token figures then average over forward calls. |
