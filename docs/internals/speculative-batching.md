# Speculative batching

The server runs speculative decoding and continuous batching together, with
two decode loops, a width cap, and transitions that move a request between
the loops without interrupting its token stream. What speculation is and how
to enable it are in [Speculative decoding](../speculative-decoding.md). The
cap key is
[`speculative_width_cap`](../config.md#modelsspeculative_width_cap).

## The two decode loops

A speculative generation runs in one of two loops, chosen by live batch
width. The code is in `gmlx/spec/speculative.py`, and the transitions
between the loops are in `gmlx/spec/admission.py`.

The scalar loop serves one decoding request. Its draft and target samplers
share coupled RNG streams, so a sampled draft can be accepted against a
sampled target, which gives the highest acceptance rate. That makes it the
fastest path, and it is the common case.

Two or more decoding requests run in the batch loop. For each row it
tracks the KV offset, the budget, a finished flag and the bonus token, which
is the first token a verify round accepts beyond the drafted run and the
point the next round starts from. Drafting is greedy, since coupled RNG does
not extend across rows. Under kvarn KV, each row keeps its own start and
end, so a rollback trims each row by its own rejected count.

Each round checks the per-model width cap, the widest batch that
speculates. A batch wider than the cap decodes plain, or
becomes a mixed batch, described below, when `GMLX_MTP_MIXED` turns that
on. A batch within the cap can also park, decoding plain while its
rounds are slower than plain decode, described below.

The Qwen4 DFlash 2 drafter keeps one context ring a row, as a parked
context is kept, and drafts every row in one forward: its projections,
norms, convs and MLP take all rows at once, and attention reads each
row's own ring. It holds rows times block to 16, so blocks are 4 tokens
up to 4 rows, 3 at 5 rows and 2 at 6 to 8. A row's draft is the one it
would draft alone at the same block without the row cut, to the rounding
of a wider matmul; alone, a row drafts its full block with the row cut.
Its width cap is 2 rows: at 4 rows its batch decodes prose slower than
plain decode, and at 8 rows every text measured. A
[`speculative_width_cap`](../config.md#modelsspeculative_width_cap) up to
8 widens it.

New requests join between verify rounds, when the loop drains an injection
queue. It checks the cap against the width the admission would reach,
extends the target KV cache with the new rows, and adds the rows to the
drafter while the drafter has a free row.

```mermaid
stateDiagram-v2
    [*] --> Scalar: first request
    Scalar --> [*]: request finishes, no waiters
    Scalar --> Batched: waiters arrive (preempt)
    Batched --> Gated: over the cap, or parked
    Gated --> Batched: back within the cap, or cooldown over
    Batched --> Mixed: over the cap, mixed batches on
    Mixed --> Batched: back within the cap
    Batched --> [*]: last row finishes
    Mixed --> [*]: last row finishes
    Gated --> [*]: last row finishes
```

## Mixed batches

Mixed batches are off by default. `GMLX_MTP_MIXED=1` turns them on.

A mixed batch speculates on its oldest rows, as many as the cap allows,
and decodes the other rows plain in the same verify forward. Each plain
row fills its block with copies of its bonus token. The exact-match walk
accepts a copy only where the target emits the same token, so a plain
row's output is what plain decode gives, and the target cache rolls each
row back by its own accepted count. One forward reads the weights once
for every row, where a separate plain step would read them twice.

Every row of a mixed round verifies the same number of positions, so a
plain row's padding costs as much as a draft. A mixed round therefore
verifies a shorter block, about one full block of positions across the
batch and at least three per row, and the drafter's own block size
returns once every row speculates.

The speculating rows keep their drafter state and their acceptance rule.
At temperature above zero with a cap of 1, the speculating row takes the
scalar loop's stochastic walk, and the plain rows sample the target
distribution as plain batched decode does.

When a speculating row finishes, the oldest plain row takes its drafter
row, since a row left plain would lose the speedup for the rest of its
budget. A drafter that can hold a parked context for each plain row, as
DFlash and the native MTP head can, feeds it each round's committed
positions, so the promoted row drafts at once with its full context. A
parked context costs one drafter cache per plain row. Other drafters
start the promoted row cold from the round's verify capture, as a resumed
batch does.

A mixed batch needs a drafter that holds its own per-row state and a
target that rolls back each row separately. These stay on the plain-decode
gate whatever the switch says:

- The gemma-4 assistant drafter, which reads the target's shared KV.
- gemma-4 and MiniMax-M3 models, and the MTP heads of GLM-DSA, Inkling and
  Hy-V4 models, which accept the same number of drafts for every row of a
  batch.
- Hy3, DeepSeek-V4, Muse Glimmer, Nemotron-H, Qwen3.8-Flash-Next and
  GLM-5.3-Flash models, which undo the rejected drafts of one row at a
  time.
- A quantized KV cache that cannot roll back each row separately.

On a target with routed experts, a plain row's padded block widens the set
of experts each step reads, which costs the same as speculating on every
row. `GMLX_MTP_MIXED=auto` therefore leaves such targets on the gate and
turns mixed batches on for the others, and `1` turns them on for both.

A target marks a rollback that takes each row's accept count with
`ragged_spec_rollback`. A target whose rollback takes one count gets no
mixed batch, and its width cap is 1 whatever the settings ask, since a
batched round would hand it a count per row.

## Preempting a scalar generation

The scalar loop has no injection boundary, because its speed comes from
not being a batch. Making a waiter wait for the running request to finish
is worse on both measures. Its time to first token grows to the running
request's remaining generation, and aggregate throughput drops too,
because one speculating stream is slower than the same hardware decoding
several streams plain. When waiters queue behind a live scalar generation,
the server therefore preempts it:

1. The scalar generator closes, usually in the middle of a round. The
   round's verified tokens that were not yet delivered go out first, and
   their KV stays in the cache.
2. The generation is rebuilt as an unarmed batch-loop generator that
   restarts from the round's bonus token, with its real emitted count. Single-sequence caches convert to their batch classes.
3. The rebuilt loop's first injection drain admits the waiters. If
   the new width exceeds the cap, the batch decodes plain, or as a mixed
   batch when those are on. Otherwise it arms itself with a capture round
   and keeps speculating.

At a cap of 1 with mixed batches on, the closing round commits its accepted
positions into the drafter before the rebuild. The rebuilt row keeps that
drafter and speculates from its first round, with no capture round.

## Re-arming a drained batch

A batch gated to plain decode re-arms when finishing rows bring it back
within the cap. Re-arming needs fresh hidden state and shared KV for each
surviving row, so the resume path runs the generator's cold-start
sequence again instead of reusing per-row state:

1. A gated round dispatches the next round's forward before it reads its
   own tokens, and that forward has already appended its KV. The loop
   therefore runs one more plain round without dispatching a successor.
2. The capture round runs a one-position verify forward of each row's
   pending bonus token with hidden-state and shared-KV capture on, and
   emits one token per row at plain-decode cost.
3. The drafter resets and cold-starts from the capture, and after a park
   from the positions the park kept as well (below).
4. Later rounds speculate normally at the drained width.

A batch whose rows are close to their budgets does not re-arm, since the
capture round would not pay for itself. A new admission in the same round
takes precedence over a pending resume, because the injection drain runs
first and trips the gate again, which keeps a batch from arming over the
cap.

## Parking a batch that speculates slower

A wide batch can decode faster plain than speculating: each verify row
reads more experts on a MoE target, and prose drafts are accepted less
often. A drafter whose width cap was measured on its target (the Qwen4
native head and DFlash 2 drafter) therefore parks a batch of two or more
rows while speculation does not pay:

1. Each speculative round books its wall time, from the end of the round
   before, and the tokens it emits a row. Every 12 rounds at one width
   give the batch's rate: their tokens a row over 12 times their median
   round, so a round that holds a joining prompt's prefill does not
   decide the window. The first 4 rounds after the batch arms or re-arms
   count in no window, since a drafter drafts below its steady rate for
   its first rounds after a seed.
2. The plain rate at that width is one token a row a plain step, the
   median of the last 15 plain steps the process timed at that width on
   that model. With no plain step known, the batch parks for 12 steps to
   time some.
3. A window that does not beat the plain rate by 2% parks the batch: it
   decodes plain for 256 steps, then re-arms through the capture round
   above. Each further losing window doubles the cooldown, up to 64
   times; a winning window resets it. A row left alone by the others
   finishing re-arms at once.
4. A window that parks the batch also checks whether its width can win
   at all. It compares its median round, without the time the server
   spent on other work, to the batch's next parked steps, timed the same
   way. Each row emits at most a block of tokens a round. When the round
   does not beat a block of plain steps by the same 2%, no acceptance
   rate wins at that width. On UD-Q8_K_XL, 8 rows of 2 tokens take
   31.6 ms against two plain steps of 15.6 ms.
5. Such a width decodes plain for 256 steps, for this batch and any
   later one on that model, then is judged again. Each repeat of the
   verdict doubles its length, up to 64 times. A winning window starts
   it over, and the verdict goes when the model unloads.

A parked batch re-seeds its drafter when it re-arms. On a target whose
plain step can return the capture a verify returns (Qwen4), each parked
step keeps that capture and the token it fed, for each row's last 128
positions. A row that joins a parked batch starts with its prompt's
trailing positions, and a row that finishes is dropped at once. The
re-arm seeds the drafter from those positions and the capture round's own,
so the rounds after it draft about as well as the rounds at a batch start;
seeded from the one position of the capture round, they drafted worse for
a dozen rounds.

The first two plain steps after a switch are not timed, and the median
keeps a slow step, such as the one a finishing row ends on, from moving
the plain rate. `GMLX_SPEC_BATCH_PARK=0` turns parking off, and the
[debug switches](debug-switches.md#speculative-decoding) list the window,
probe, cooldown and margin.

## What the transitions guarantee

- Token streams are continuous across both transitions. Preempt restarts
  from the round's bonus token after the verified tail goes out, and
  resume consumes the plain lookahead before capturing. Nothing is
  skipped, emitted twice or sampled again.
- A preempted request decodes under batch-loop semantics for the rest of
  its generation, including after the batch drains to a single row. It
  drafts greedily, which lowers acceptance at temperature. The next
  request starts scalar again.
- A preempted request drops its prompt-cache retirement context, so its
  prefix is not offered back to the cache when it finishes.
- The capture round emits at plain-decode rate, and the speedup returns
  on the round after.

The transitions have off switches for A/B runs, `GMLX_MTP_PREEMPT`,
`GMLX_MTP_RESUME` and `GMLX_MTP_MIXED`, which the
[debug switches](debug-switches.md#speculative-decoding) list.
