# KV Cache

## What "KV cache" means here

Two different things share the name. Keeping them apart avoids most of the
confusion.

**Within one request.** The standard transformer mechanism. Prefill computes
key and value tensors for every prompt token once; decode then appends one K/V
pair per generated token and attends over the stored set. Without it, each new
token would re-run attention across the whole sequence. This is intrinsic to
inference and is not configurable.

**Across requests.** Keeping that state alive after a response finishes, so
the next turn of the same conversation does not recompute the prefix it shares
with the previous one. This is what the rest of this document is about: the
`ContinuationCache`, and the optional on-disk tier behind `--cache-disk`.

The second is where the important subtlety lives. What SuperROC retains is **not**
literally K/V tensors. It is an opaque snapshot owned by the model runner. For
Qwen3.8-27B that payload happens to be attention KV. For Qwen3.8-Flash-Next it
also contains GDN recurrent state, the indexer, position and sampling state.
The cache cannot inspect or interpret those bytes.

That choice buys one retention, admission, eviction and persistence mechanism
that is correct for every model, including hybrid-recurrent ones. It costs the
ability to trim a checkpoint: a saved snapshot can only be reused **whole**,
and only when its tokens are an exact prefix of the new prompt.

Qwen3.8-Flash-Next no longer uses this snapshot cache: it serves through the
component cache, whose options
are described under [Flash-Next budgets](#flash-next-budgets). The rest of this
document describes the snapshot cache that the other models still use; its
Flash-Next descriptions and measurements predate the change.

## Why it exists

Prefill cost scales with prompt length. Decode cost scales with tokens
generated. Agent conversations have a large prompt and a small output, and
turn *N*'s prompt is nearly all of turn *N−1*'s prompt. Without cross-request
reuse, every turn pays for the whole conversation again and total cost grows
quadratically with conversation length.

What reuse is worth, same conversation, second turn against a cold start
**(measured)**:

| Model | Prompt | Cold | Reused |
| --- | ---: | ---: | ---: |
| Qwen3.8-27B | 101,545 | 280.4 s | 2.4 s |
| Qwen3.8-Flash-Next | 203,047 | 184.4 s | 0.7 s |

A recorded 28-turn `pi` coding session reused 95.9% of its prompt tokens. The
same session replayed with reuse broken reprocessed 9.3x the tokens and took
2.5x the wall time, at only 15k tokens **(measured)**.

## The shape of the system

```mermaid
flowchart LR
  REQ[Request] --> MEM{In-memory cache}
  MEM -->|exact prefix hit| USE[Reuse live state<br/>or restore a snapshot]
  MEM -->|miss| DISK{Disk store<br/>optional}
  DISK -->|hit| USE
  DISK -->|miss| COLD[No reuse]
  USE --> SUF[Prefill only the new suffix]
  COLD --> ALL[Prefill the whole prompt]
```

The in-memory tier is always on. The disk tier is opt-in, adds restart safety,
and can additionally *learn* boundaries between conversations that merely share
a prefix.

## Finding reuse

A request arrives with a token sequence. The cache looks for the longest
retained prefix of it, in two different forms.

```mermaid
flowchart TD
  A[New prompt] --> B{Is a live frontier<br/>a prefix of it?}
  B -->|yes| C[Reuse that session in place<br/>no restore, no copy]
  B -->|no| D{Is a retained snapshot<br/>a prefix of it?}
  D -->|yes| E[Restore the snapshot<br/>into a free session]
  D -->|no| F[Miss<br/>report reason and common prefix]
  C --> G[Prefill the suffix only]
  E --> G
  F --> H[Prefill everything]
```

A **live frontier** is where a session's state actually ended up after its last
request, including the tokens it generated. It is preferred even when a
snapshot matches the same length, because the state is already sitting there:
no restore and no device copy. This is why continuing the previous turn of a
conversation is nearly free, and why reuse can cover generated tokens and not
just prompt tokens. A request that continues no live frontier takes the least
recently used idle session (Flash-Next prefers one without a frontier), so
it does not replace the frontier of a conversation that has just replied.

A **snapshot** is an immutable retained checkpoint. Reusing one means restoring
it into a session, which costs a copy.

Both require an **exact prefix match**. The cache still computes the longest
common prefix on a miss and reports it, which is why a miss can say "we agreed
on 7,094 of your 7,103 tokens" and still re-prefill everything: it had no
checkpoint at that position to resume from.

### Worked example

A conversation with a 5,000-token system prompt, thinking off, client replaying
the assistant turn verbatim:

| Turn | Prompt | Reused | Prefilled | Why |
| --- | ---: | ---: | ---: | --- |
| 1 | 5,020 | 0 | 5,020 | nothing retained yet |
| 2 | 5,320 | 5,020 | 300 | live frontier from turn 1 |
| 3 | 5,620 | 5,320 | 300 | live frontier from turn 2 |

Now change one thing: edit the *last user message* of turn 3 and resend. The
first 5,320 tokens are byte-identical. The longest usable retained checkpoint
wins, which can be the previous turn's frontier. If the longest usable
checkpoint is instead the intermediate position at 4,096 tokens, that prefix
can be restored and only the suffix is prefilled. If earlier checkpoints have
been evicted or refused by the byte budget,
and all remaining checkpoints fall after the edit, reuse is impossible:

| Turn | Prompt | Reused | Prefilled | Common prefix |
| --- | ---: | ---: | ---: | ---: |
| 3', intermediate checkpoint retained | 5,620 | 4,096 | 1,524 | 5,599 |
| 3', no usable earlier checkpoint | 5,620 | 0 | 5,620 | 5,599 |

That gap between "common prefix" and "reused" is the signature of the
exact-prefix limitation.

## Concurrent requests sharing a prefix

Checkpoints help a request only once they exist. When several requests that
share a prefix arrive together, such as subagents started from one system
prompt or a retry sent before the first attempt returns, none of them finds a
checkpoint, and each would prefill the shared tokens again. Prefill runs one
request at a time, so the copies cost the sum of all prefills, and all
requests finish together at the end.

Instead, a cold request that shares a long prefix with a request already
prefilling it waits for that one:

```mermaid
sequenceDiagram
  participant L as Leader (resident)
  participant S as Scheduler
  participant F as Follower (arrives later)
  F->>S: arrives, shares N tokens with L
  S->>L: publish a checkpoint at N
  Note over F: parked, holds no session
  L->>L: prefill to N, capture
  S->>F: admit
  F->>F: restore N, prefill its own tail
```

1. On admission, the scheduler compares the new prompt with every resident
   request still prefilling and takes the longest exact token prefix with
   matching input identity.
2. It waits only when the shared prefix is at least 512 tokens longer than
   what the request could already restore, the resident request has not yet
   prefilled past that point, and the runner supports snapshots. A
   conversation continuing from its own retained turn therefore never waits
   for a newcomer that shares only its system prompt.
3. The resident request stops its prefill at the shared position and
   publishes a RAM checkpoint there, as for intermediate checkpoints. A
   checkpoint it already plans within 64 tokens is used instead. Identical
   prompts share up to the leader's last prompt token or its stable boundary.
4. The waiting request holds no session. Once the checkpoint is retained, or
   the leader passes the position, finishes or is cancelled, it is admitted
   ahead of newer requests and acquires its cache as usual.

Because requests are waiting for it, that checkpoint is retained with the
priority of a conversation's stable boundary: on a full cache it replaces the
least recently used checkpoint rather than being refused as an optional copy.
Waiting is still advisory, like admission: if the checkpoint does not fit at
all or the leader is cancelled, the request prefills by itself. A request
waits at most once, and at most `--sessions - 1` requests wait at a time. With
`--sessions 1` nothing waits, because a second request is never admitted
while the first prefills.

Measured on Flash-Next with `--sessions 4` and a 3.8k-token shared system
prompt, four concurrent requests took 13.4 s with each prefilling 3.9k tokens.
Prefilling the shared prefix once and restoring it took 4.6 s, each request
then prefilling 115 tokens **(measured)**. With a 242-token shared prefix the
gain was about 1 s of 9 s, which is why short prefixes do not wait.

## What gets retained

The unit of retention is a **checkpoint**, not a conversation. A single request
can retain up to four intermediate checkpoints in addition to its branching
fallback and complete prompt. Prefill stops at those positions and captures the
whole model state before advancing. Positions are chosen on a 2,048-token grid
spread across the prompt. Warm continuations skip grid positions less than
2,048 tokens beyond the reused frontier, and every request skips grid positions
within 128 tokens of its end: such a point would split the final prefill pass
for a checkpoint next to the complete prompt. Flash-Next, whose prefill passes
are 4,096 tokens wide, moves each grid position back to the end of the pass
before it, so a checkpoint does not split a pass: its intermediate checkpoints
sit on pass ends, up to 4,096 tokens apart from the grid position and from the
prompt end, and a prompt that fits in one pass has none. Capture runs
asynchronously while that session is frozen, so other
requests can continue; a single execution slot skips the extra worker. A
request whose first token is already published decodes as soon as its capture
finishes, before the next bounded prefill chunk of a peer.
Coincident RAM and disk boundaries share one copy. Admission
remains subject to the existing byte budget, and intermediate copies preserve
the original branching fallback. These intermediate checkpoints live in RAM;
the disk tier continues to retain prompt and learned shared-prefix boundaries.

### Learned divergence points

Grid checkpoints sit at fixed positions, not where conversations actually
diverge. Agents start many conversations with the same system prompt and tool
definitions, then a different task:

```text
Conversation 1:  [ shared 4,500 tokens ][ task A, 10,000 tokens ]
grid checkpoints:       ^2,048    ^6,144    ^10,240    ^14,336
```

Only the 2,048 checkpoint lies inside the shared part, so a second
conversation would restore 2,048 tokens and prefill the other 2,450 shared
tokens again. The longer the tasks, the further the grid spreads.

The point that matters, token 4,500, is unknown until a second prompt shows
where the two differ. When a request arrives, the cache compares it with the
tokens of every retained checkpoint and live frontier of the same input
identity. If the longest common prefix adds at least 512 tokens to what the
request can already restore, the request stops its prefill there and retains
an extra checkpoint. Other conversations depend on it, so it is retained like a
stable boundary, not as an optional copy, and the branch-point rule below keeps
it while it is shared. From the third conversation on, every new one restores
the whole shared prefix and prefills only its own task. A divergence within
the request's last 64 tokens, such as an edited final message, is covered by
its own stable checkpoint and takes no extra copy. The same position from the same prefix family is captured
once; records whose images differ from the prompt are not used to find it.
Without disk, this needs no configuration.

Execution and retention have separate limits. `--sessions N` allocates N
mutable execution states and controls active request concurrency. A separate
pool holds **128 immutable checkpoint records**, regardless of session count.
These records allocate no extra execution states: with `--sessions 1`, several
inactive conversations can still be remembered.

This is a checkpoint limit, not a guaranteed conversation count. One history
can occupy several records, and the byte budget may bind before all 128 are
used. The server identifies related checkpoints by exact token prefixes and
matching input identities, not a client-supplied conversation ID.

When space is needed, RAM retention prefers removing:

1. A full-prompt retry copy with a stable fallback still retained.
2. An intermediate copy with a related stable continuation retained.
3. An older stable boundary covered by a newer one. A checkpoint that two
   retained conversations extend and then diverge after is the prefix they
   share, not an older turn, and never counts as covered.
4. Remaining checkpoints, oldest-used first within each priority.

Under entry pressure, an edited branch can first replace its incompatible
tail, preserving earlier shared checkpoints. Optional history/retry copies
are skipped rather than removing another prefix family's last useful copy.
Retry copies cannot displace earlier history or stable boundaries either.
An unchanged retry then restores the stable boundary and prefills only the
assistant opening, such as `<|im_start|>assistant\n<think>\n`, again. If
the prompt ends with a text-only user turn after a tool result or another user
turn, Qwen templates place the stable boundary before that turn, so the retry
prefills it too. The server logs `event=snapshot action=skipped` with that
prompt's length.
A new stable boundary can replace its own older boundary when that avoids
removing another family's last copy. Sources are rechecked before replacement
because another request may have changed the record.

The original resume point stays protected during intermediate/retry admission.
Earlier checkpoints remain best-effort: under pressure, edits and rewind may
need more prefill. Rotation beyond the actual memory or record capacity can
still lose reuse; this is not unlimited retention.

The actual selected limits are reported at startup:

```text
event=snapshot_cache_configured sessions=1 snapshot_entries=128 capacity_bytes=34359738368 automatic_bytes=34359738368 max_bytes=42949672960 floor_bytes=21474836480 room_bytes=25769803776 basis=system_memory
```

## Invariants

These constraints are why several design choices are not preferences. Change
them deliberately or not at all.

**A checkpoint must contain the state at its exact token boundary.** Most
runners stop prefill at that boundary before capturing it. Flash-Next can
capture a text prompt's stable boundary within the final prefill pass: its
recurrent kernels retain the boundary state, convolution and PLE retain their
history, and a one-row head computes the boundary logits. Attention queries
on either side keep the grouping of separate passes. The final batch can
include up to 512 tokens beyond the normal 4,096-token chunk, so a prompt that
ends just past a chunk needs no separate tail pass (a pass of a few hundred
rows costs about 0.2 s at 24,000 tokens of context); the stable boundary must
be within eight tokens of that batch's end.
The cache reserves the full payload before enabling this capture. Disk,
image, intermediate and learned-prefix checkpoints still stop prefill at
their boundary.

**The reused frontier must be frozen before prefill.** Prefill mutates the
leased state in place, so a frontier another request might branch from has to
be captured first.

Flash-Next copies its mutable recurrent, convolution and PLE state into
private device storage at capture; the small indexer-ring, draft-residual and
kept-row regions go directly into the host payload. Committed K/V and pooled
rows remain in the live session while it appends, without a K/V copy.
A same-session rewind allocates backing blocks for only the rows it would
overwrite and copies them once for checkpoints sharing those rows. Appending
allocates no K/V backing blocks. Restore keeps the still-live prefix without
a K/V upload.
Reset leaves append-only rows intact; the first write that would overwrite
them preserves pending checkpoints. Session destruction preserves remaining
rows before releasing device buffers. Byte readers assemble a complete
payload before export. Forks copy the live prefix directly between device
buffers, including detached rows in the shared backing blocks. When both
sessions branch from a shared checkpoint, restore retains their proven shared
rows and copies only the different suffix. Equal token histories alone do not
prove identical K/V, since prefill shapes can change rounding.
A private HIP pool shared by the executor's sessions allocates and releases
snapshot storage without synchronizing peer inference streams. Each fresh
allocation commits device pages, about 4.5 ms per 111 MB on gfx1151, so a
restore into a slot whose rows other checkpoints still borrow pays that cost
for the rows it protects. A retained
Flash-Next snapshot prefers its source execution slot when
that slot is available, avoiding a full-prefix copy for a rewritten turn.
A busy source never blocks a branch into another slot; other choices use LRU.
RAM admission continues to charge the complete payload size, and the disk
byte format is unchanged. Captures intended for disk complete all device
copies before prefill resumes, so disk serialization does not introduce a
background K/V transfer during inference.

**Admission is advisory, never fatal.** A refused reservation or a failed
capture is a skipped optimisation. The request must still complete.

**Eviction cannot skip a victim.** If removing an entry fails, the eviction
loop stops rather than trying the next candidate, in both tiers **(source)**.

## Limits

Independent limits can each bind first. Payload memory is allocated only when
captured; RAM-retained snapshots and their captures in progress share the RAM budget.

| Limit | Default | Set by |
| --- | --- | --- |
| Retained snapshot bytes, RAM | 32 GiB static cap, or an explicit value up to the available host RAM minus 4 GiB; on top of either, for the model families the floor governs (see below), the cache only uses memory while the box keeps the floor free; 27B also checks HIP free memory | `--cache-ram-bytes`, `--cache-floor-bytes` |
| RAM checkpoint records | 128, independent of `--sessions` | internal safety limit |
| Disk bytes | 8 GiB, on by default: an automatic per-model directory under the user cache dir, right-sized to the free space | `--cache-disk-bytes` |
| Disk staging bytes | smaller of `MemAvailable / 8` and the disk budget | `--cache-disk-staging-bytes` |

`--cache-ram-bytes 0` selects automatic sizing. Zero does not disable reuse.
A positive value replaces the automatic budget and may exceed it: it trades the
free half of host RAM for retention, but always leaves 4 GiB to the OS and other
processes. For an 8 GiB cap, use `--cache-ram-bytes 8589934592`. The startup
line reports the selected `capacity_bytes`, the `automatic_bytes` budget and
the `max_bytes` an explicit value may claim.

Both are sampled after weights and execution states are allocated, then fixed
for the server run. Flash-Next and Qwen3.8-27B use half the available
host RAM, respecting container/cgroup limits. Inactive page cache, such as
recently read model files, counts as available because the kernel reclaims it
before failing an allocation. Dirty and writeback pages do not. 27B also clamps this to HIP's free
device memory. CPU and GPU allocations compete for the same physical RAM on
Strix Halo, so HIP's free-memory estimate alone is not enough.
For example, 44 GiB available at load gives a 22 GiB automatic RAM cache and
allows an explicit limit of up to 40 GiB, even when HIP reports more free
memory.
Memory that another process claims after startup is not subtracted. When
other GPU servers share the machine, such as an image or speech server, set an
explicit `--cache-ram-bytes` that leaves room for their peak use; starting
them first only accounts for what they hold at that moment.
The RAM payload budget excludes weights, execution states, token metadata,
disk staging and Qwen's separate CPU image-preprocessing cache (up to 128 MiB
of retained encoded/RGB vectors plus bounded metadata). It also excludes temporary
host buffers used to save checkpoints to disk; this is not a limit on total
server memory.

The 32 GiB automatic cap limits default growth on a lightly loaded machine.
It leaves room for several 27B histories: two 3.7 GB checkpoints per history
would consume about 30 GB for four conversations, before optional copies.
The 128-record safety limit bounds metadata and lookup work without requiring
more execution sessions. Neither guarantees a conversation count: roughly,
divide the byte budget by the retained checkpoint bytes per conversation.
For example, 8 GiB holds at most eight sets of two 512 MiB checkpoints, or
two sets of two 2 GiB checkpoints, before extra copies and in-flight captures.

Increasing context or sessions reduces the memory left after loading,
exactly when snapshots grow. On Flash-Next with `--sessions 2` at 262144
context, 14.8 GB remained after loading on a 128 GiB box; Flash-Next keeps
main's static budget (the floor does not govern it), so deep conversations
are retained up to that budget and a newer conversation's stable boundary
then replaces the older one's checkpoint. This is a hardware ratio, not a
cache policy: weights, execution states and the OS leave no more memory. To
keep more deep conversations:

- Raise `--cache-ram-bytes` towards the memory the box can actually spare:
  the static cap, not the floor, is what binds here.
- Run fewer `--sessions`: each Flash-Next session at 262144 context holds about
  6.3 GB of state that the cache can use instead.
- Add `--cache-disk` so checkpoints that leave RAM can still be restored from
  disk. The other models also need `--cache-disk-staging-bytes` above the
  snapshot size; Flash-Next streams any size through its default buffer.


Snapshot size scales with retained tokens and differs sharply between models:
roughly 0.5 GB at 5k tokens on Flash-Next, and 3.7 GB at 24k tokens on
Qwen3.8-27B **(measured)**. Automatic disk staging therefore has no fixed cap:
it follows available RAM and the disk budget, so `--cache-disk` keeps 27B
checkpoints at moderate depth without an explicit limit.

RAM eviction follows the checkpoint priorities above. Disk eviction remains
global least-recently-used, without conversation or rebuild-cost awareness.

### Flash-Next budgets

Flash-Next keeps the same options with these meanings:

| Option | Meaning |
| --- | --- |
| `--cache-ram-bytes` | The automatic and explicit sizing above, as a cap. Pinned 64 KiB pages for up to about 89% of it are committed as captures need them, in equal steps of about 1 GiB, and stay committed; the rest is reserved for cache metadata, which grows with use. The pages hold checkpoint state, KV rows, partial tails and idle-session spill. There is no separate spill budget. |
| `--cache-disk-bytes` | Counts referenced, temporary and orphaned files. A lower budget at startup removes temporaries and orphans, then the oldest checkpoints by creation order: use history does not survive a restart. |
| `--cache-disk-staging-bytes` | Ignored, with an `event=option_ignored` warning. Disk transfers use an internal 1 MiB pinned buffer; checkpoints of any size stream through it. Its size did not change restore or write speed, and a larger value only took pinned RAM and device heap. Earlier advice to raise staging no longer applies. |
| `--cache-disk DIR` | Owned by one Flash-Next server. A second one fails at startup, before committing its RAM budget, with an ownership error naming the directory. Other models do not take this lock. Startup removes earlier-release `*.kvc` and `.tmp-*` files from the directory, including those of another model's server sharing it. |

The 128-record limit stays internal. Each checkpoint holds about 132 MB of
private state, so below a budget of about 19 GB that state caps the checkpoint
count under 128; only larger explicit budgets can reach the record limit. The startup line
`schema=component-cache-v1 event=configured` reports `capacity_bytes`,
`automatic_bytes`, `max_bytes`, `staging_capacity_bytes` and
`disk_capacity_bytes`.

Flash-Next prepares a bounded two-segment reserve before readiness and can
prepare the next segment before a prefill with at least 512 tokens remaining
or when assigning backing to completed append rows. Private-state and partial-tail copies do not request speculative
growth; a capture still commits any backing it needs.

Backing comes from GPU driver buffers by default (`hipHostMalloc` while the
runtime's host buffers come from the driver, which the server sets). The kernel
neither migrates nor reclaims these pages, so they need no memory-lock limit,
no page pin and no huge-page layout, and compaction or swap never pauses the
process's GPU queues because of them. The server logs the path at the first
commit (`cache backing: GPU driver buffers ...`). `SUPERROC_BACKING_GTT=0`, or
any other setting of `HSA_USERPTR_FOR_PAGED_MEM`, selects the older registered
layout: anonymous pages without transparent huge pages, a Linux long-term
page pin through registered `io_uring` buffers, then GPU registration. GPU
registration alone leaves anonymous pages movable: ordinary memory compaction
can invalidate their GPU mappings and pause the process's queues. If
`io_uring` or the process's memory-lock limit refuses the pin, the registered
base-page path remains available with the same cache capacity.
`event=backing_prepared` and `event=backing_grown` report
`long_term_pinned_bytes` alongside committed bytes; driver buffers count as
pinned.

Container seccomp profiles may block `io_uring_setup` and `io_uring_register`.
An unlimited `memlock` setting alone does not enable them. Check the pin-byte
counter inside the running container: zero means the extra migration protection
is unavailable. Enabling it requires allowing these two calls in the
operator-managed syscall policy; `io_uring_enter` is not used. The registered
base-page fallback remains compatible with restrictive container policies.

A step of about 1 GiB took 56–58 ms on the capturing thread while the host had
free pages **(measured)**. Captures run on the scheduler thread, so concurrent
requests pause for that long too; an 8 GiB budget fills in eight steps. When the
kernel must first reclaim page cache, such as the model files read at load, a
step takes longer: a 157K-token turn that retained 4.8 GB right after a restart
spent about 3.5 s growing in 256 MiB steps. The eager pool paid the same reclaim at startup; at a
17 GiB budget model load took 29–39 s against 16 s now **(measured)**. Segments
cannot be joined, so a payload stays within one, and each edge strands space
that a ~140 MB private state cannot use; equal segments of about 1 GiB keep that
small. A step is skipped while the host would keep less than 4 GiB available
(`schema=component-cache-v1 event=backing_limited`); the cache then works within
what it has committed, evicting as at a full budget, and tries again a second
later. Until the cache fills, the host keeps the remaining memory, including the
page cache that holds recent disk checkpoints, so a restore soon after a
restart reads them from memory. A cache that has filled keeps its footprint, as
the old cache did; the advice above on explicit budgets for co-resident servers
still applies.

## The disk tier

`--cache-disk` is on by default: `auto` picks a per-model directory under the
user cache dir, 8 GiB, right-sized down to the free space and 0700, and falls
back to RAM only with a warning when the directory is unwritable, read-only
or too small. `--cache-disk off` turns the tier off; an explicit
`--cache-disk DIR` keeps the strict behaviour (the tier survives restarts). A
checkpoint written before a restart restored a 24,866-token prompt in 1.8 s
against about 50 s for a cold prefill **(measured)**.

A Flash-Next checkpoint is thousands of files: 157K tokens are 4.45 GB in
18,672 files, mostly 256 KiB. Four helper threads hint the files ahead of the
restore, which still reads, checks and copies them in order. That restore took
1.3–1.4 s with the files on disk and 0.85 s from the page cache, against
8.7–9.9 s when one thread hinted each file in turn **(measured, NVMe under
dm-crypt)**.

It also **learns shared-prefix boundaries** that survive restarts. RAM learns a
divergence point from the second conversation and restores it from the third
(see above); the disk index needs more conversations, and in one run its
boundary became usable from the fifth **(measured)**. When both tiers choose the
same position, one capture feeds both.

**Disk checkpoints are spaced at least 2048 tokens apart.** A conversation
advances a few hundred tokens per turn, so writing every turn serialises, fsyncs
and retains a nearly identical snapshot. A checkpoint less than 2048 tokens past
the longest stored entry that is still a prefix of it is skipped and logged as
`min_step`; the RAM tier still retains it. When RAM does not retain it either,
the device state is not copied at all, so a skipped checkpoint costs no capture
time on the request path. Learned shared-prefix boundaries are
exempt, because they sit close to a deeper entry by construction. On a
Qwen3.8-27B functional run this cut disk writes from 31 to 5 and written bytes
from 6.97 GiB to 1.37 GiB **(measured)**.

The trade-off is what a disk-only restore resumes from. After a restart, or
once RAM evicted the conversation, a request restores the nearest stored entry
and re-prefills up to 2048 tokens plus its own turn, instead of resuming
exactly at the previous frontier. The re-prefilled gap follows different chunk
shapes, as with any partial hit, so the reply can differ from a cold run of the
same prompt, at temperature 0 too wherever two candidates are nearly tied: on
Qwen4-35B-A3B a 27,402-token prompt restored from disk 4 tokens short of its end
and its reply parted from the cold one after 46 characters **(measured)**.
`SUPERROC_CANONICAL_CACHE=1` makes the reply the same (see "The same reply for
the same history"). Plain continuation from RAM is unaffected.

Disk entries are evicted by global LRU on last access, so one active run whose
checkpoints are all recent will displace every other conversation in age order
**(measured)**.

## What invalidates reuse

Anything that changes the token prefix. In practice:

- **Tool definitions** — adding, removing or reordering changes the prompt head
  and invalidates everything after it.
- **System prompt** — including anything volatile inside it, such as a
  timestamp or a working directory.
- **Response schema** — `response_format` is rendered into the prompt.
- **Images** — changing, removing or moving an earlier image invalidates
  checkpoints after it. Appending a new one does not.
- **Reasoning the client cannot replay** — thinking is on by default for Qwen
  and `reasoning_content` is not part of the OpenAI schema, so an ordinary
  client omits it when sending the conversation back. SuperROC retains each turn's
  boundary before the assistant opening, so the next turn can reuse the prior
  history and process the rewritten assistant plus new input. That boundary
  must be saved on warm hits too; retaining only the old resume point caused
  cache reuse to stop advancing for the rest of the session.

These do **not** invalidate reuse **(measured)**: changing `temperature`,
`top_p`, `seed`, `max_tokens`, penalties or `stop` between turns; streaming
versus not, which reuse identically and interoperate within one conversation.

`cache_prompt: false` on `/v1/chat/completions`, `/v1/responses`,
`/v1/completions` or `/completion` bypasses lookup for a single request. The
result can still populate the cache. `null` keeps the default, `true`.

## The same reply for the same history

By default the next turn of a conversation continues from the state the
previous reply left behind. The decode kernels produced that state one token
at a time. A server that receives the same conversation in one request (after
a restart, after the checkpoint was evicted, or because another server
answers) reads all of it through the prompt kernels instead, and it may cut
the prompt into passes at other points. The paths round differently in the
last bits. At temperature 0 that is enough to change a token wherever two
candidates are nearly tied, and from there the texts part. An agent run then
depends on what the cache happened to hold.

`SUPERROC_CANONICAL_CACHE=1` removes that dependence:

- A finished or cancelled request leaves prompt checkpoints only. The next
  request restores one and reads the previous reply's tokens as prompt,
  together with its own new tokens.
- Every prompt token goes through the prompt kernels. Without the switch a
  dense Qwen server consumes a one-token suffix that equals its own last
  prediction with a decode step.
- Dense Qwen models (Qwen3.8-27B): every prompt pass takes the same kernel
  route. Without the switch a pass of fewer than 128 rows takes the 8-bit
  activation route, which is cheaper at that size and rounds differently. A
  4-bit route file (`SUPERROC_INT4_WEIGHTS`) is not used, because that route
  takes only passes of 512 rows and more.
- Qwen3.8-Flash-Next: the state after a prompt is the same
  bits only when every pass ends on a multiple of 4 rows, the key blocks of
  its sparse attention, and holds at least 16 rows. The server therefore cuts
  and checkpoints a prompt only on multiples of 64 rows with at least 16 rows
  on both sides: one checkpoint 16 to 79 rows before the prompt end, and grid
  points on pass ends. The last pass reads the prompt to its end and freezes
  that checkpoint on the way, as the state a pass ending there leaves; the
  rows after it are computed as a pass of their own would compute them. The
  stable boundary, the complete prompt and shared-prefix points are not kept,
  and no other row is captured inside a pass. `SUPERROC_TAIL_CAPTURE=N` moves
  that one restore point N rows further from the prompt end, so a follow-up
  that changes only the closing lines still restores there; every other turn
  then reads N more rows again. Values up to 176 keep the point inside the
  last pass.
- Flash-Next projections stored in half precision (the regular K-quant files
  keep some): one kernel with one summation order for every pass size.
  Without the switch the order follows the number of rows in the pass.
- Qwen MoE models (measured on KAT-Coder-V2.5-Dev): the cache rule above is
  enough. Their prompt kernels gave the same bits for every tested split.
- Llama-family models (measured on Nanbeige4.3-33B-Base): a one-row prompt
  pass takes the batch kernels, and prompt attention reads its keys in one
  sweep. Without the switch one row runs as a decode step, and the sweep is
  divided by the number of keys.

The price: each reply is read a second time, as prompt. On Flash-Next the
last 16 to 79 prompt rows are a pass of their own only where the checkpoint
cannot be frozen inside the pass: with a `--cache-disk` directory, when the
rest of the prompt does not fit one pass, or when the checkpoint lies on a
pass boundary anyway. A step budget
(`--prefill-chunk`) is exceeded where that is needed to end a pass on an
allowed row. A `--cache-disk` directory is not shared between servers with
and without the switch: the cache identity differs.

**Measured** on a Radeon 8060S with six agent tasks of six turns each (36
turns; temperature 0, seed 1, thinking off, at most 400 tokens per reply).
Each conversation is served turn by turn; then a freshly started server gets
every turn's whole history in one request, and the two replies are compared.
"Long" adds 120 lines of notes to the system prompt, which puts the
conversations at 3,650 to 4,700 tokens, past the 2,048 tokens where
Flash-Next's attention turns sparse and across its 4,096-row pass boundary.

| Model | Context | Same reply, default | Same reply, switch |
| --- | --- | ---: | ---: |
| Qwen3.8-27B-UD-Q4_K_XL, drafting from the file's MTP block | short | 35 of 36 | 36 of 36 |
| | long | 34 of 36 | 36 of 36 |
| Qwen3.8-27B ROCmFP4, DFlash2 draft and prompt lookup | long | 31 of 36 | 36 of 36 |
| Qwen3.8-Flash-Next ROCmFP4, 7 routed experts | short | 32 of 36 | 36 of 36 |
| | long | 29 of 36 | 36 of 36 |
| Qwen3.8-Flash-Next-UD-Q4_K_XL, drafting from its MTP head | short | not measured | 36 of 36 |
| | long | 28 of 36 | 36 of 36 |
| KAT-Coder-V2.5-Dev ROCmFP4 (Qwen MoE), no drafter | short | 27 of 36 | 36 of 36 |
| | long | 29 of 36 | 36 of 36 |
| KAT-Coder-V2.5-Dev ROCmFP4, drafting from the file's MTP block | long | 29 of 36 | 36 of 36 |
| Nanbeige4.3-33B-Base Q4_K_M (llama family), no drafter | short | 33 of 36 | 36 of 36 |

What it costs was measured with an agent replay of two sessions of ten turns
(29,000 to 73,000 tokens of context, a tool result of 800 to 3,000 tokens per
turn), run alternately. On Flash-Next the median time to the first token was
1.07 and 1.13 s with the switch and 1.11 and 1.14 s without. On Qwen3.8-27B
(ROCmFP4, DFlash2 draft and prompt lookup) it was 3.92 and 3.91 s with the
switch and 3.96 and 3.98 s without. Neither model pays for the switch there.

A second test sends a raw prompt that grows by 1 to 12 tokens per request, so
every request reads only a few rows behind the cache, and compares each reply
with a fresh server's: 21 of 21 steps agree on both 27B files, on both
Flash-Next files, on KAT-Coder-V2.5-Dev (14 of 21 without the switch) and on
Nanbeige4.3-33B-Base.

Two programs check the property below the server. `qwen27b_prompt_split_test`
reads a 384-token prompt whole and in 46 other ways (every last-pass size
from 1 to 17 rows, sizes around 32, 64, 128 and 256, chains of short passes)
and a 2,304-token prompt in 12 other ways (passes on both sides of 1,024
rows), each once directly and once through a snapshot, reset and restore. It
requires the same bits in the logits after the prompt and after each of 16
decode steps. `llama_prompt_split_test` does the same for a llama-family
file (116 of 116 plans). `qwen38_flash_next_split_probe` prints the same
comparison for Flash-Next sessions, including the checkpoint frozen inside a
pass, and, with `require`, fails when a split on allowed cuts leaves another
state.

What the switch covers: one build, one set of model files and options, one
GPU model, requests served one at a time, on Qwen3.8-27B and
Qwen3.8-Flash-Next (K-quant and ROCmFP4 files of both), on Qwen MoE models
and on llama-family models. It does not cover:

- Other model families (LFM2, Flint, Glimmer). They get the cache behaviour,
  but their prompt routes can depend on the pass size. Ling-3 keeps RAM
  snapshots on the ROCm backend and, from this release, disk checkpoints; on
  the CPU backend it has no prompt snapshots and the server logs
  `event=canonical_cache_not_applied`.
- Qwen4-35B-A3B and Inkling 2 Mini: not measured with the switch.
- Sampling above temperature 0 without a fixed `seed`.

Up to release 0.22.6 Flint showed the pass-size effect without the switch.
The first serving of a prompt longer than 2,048 tokens cut the prompt pass
at checkpoint rows (multiples of 2,048 tokens) so that checkpoints could be
stored there; a repeat that found them stored read the prompt without those
cuts. The two shapes round differently (token scores differ by about 1e-4),
so the first reply could differ from later ones; both are valid. Release
0.22.7 and later cut a repeat at the same rows as its first serving, and
0.22.8 no longer adds a cut where a prompt meets a shorter stored prompt.
A stored prefix keeps the pass sizes of the request that computed it, so a
longer request that reuses it is still not bit-equal to its cold serving.
That difference is larger than the repeat case above: a 32,601-token request
reusing 6,144 tokens stored by an 8,213-token request gave generated-token
scores 0.0103 (Flint) and 0.0018 (Flint 1.1) apart at the median from its
cold serving. With the prefix stored by a request of the same size class the
reply is bit-identical.
`SUPERROC_CACHE_GRID_CHECKPOINTS=N`, read by the text model runner, sets how
many such mid-prompt checkpoints a long prompt gets (0 to 4, default 4); `0`
serves the prompt without them. Qwen4-35B-A3B, Qwen3.8-Flash-Next and
Inkling 2 Mini were tested and are not affected.

Each of those checkpoints ends a prompt pass, and a pass has a fixed cost. With
`SUPERROC_CACHE_INPASS_GRID=1` the Qwen4-35B-A3B and Flash-Next sessions that
draft with MTP copy the recurrent state, the histories and the kept rows at
the same positions while one pass runs on, up to four of them next to the
late and the stable checkpoint. A position rides in the pass when it is a
multiple of 128 rows from the pass start; any other one still ends it. The
attention queries are grouped as if the pass had ended there, so the reply
and the stored bytes do not change.

[Reproducibility](REPRODUCIBILITY.md) has the two tools that run the
36-turn and growing-prompt checks against any OpenAI-compatible server.

## Observing it

| Log line | Meaning |
| --- | --- |
| `event=snapshot_cache_configured` | retained capacity at startup, with the automatic budget and the most an explicit `--cache-ram-bytes` may claim |
| `schema=component-cache-v1 event=configured` | Flash-Next: RAM, staging and disk budgets at startup, with the automatic budget and the most an explicit `--cache-ram-bytes` may claim |
| `schema=component-cache-v1 event=backing_grown` | Flash-Next: a capture committed another segment of cache pages (about 1 GiB); reports `committed_bytes`, `segments` and the capture's `acquire_ms` |
| `schema=component-cache-v1 event=backing_limited reason=host_reserve` | Flash-Next: the cache stopped growing below its budget because the host would keep less than 4 GiB available |
| `schema=component-cache-v1 event=backing_limited reason=device_heap_reserve` | Flash-Next: the cache stopped growing because its pinned pages would leave the device heap less than its 4 GiB dispatch reserve, which would push session and scratch allocations onto managed memory |
| `schema=component-cache-v1 event=option_ignored option=--cache-disk-staging-bytes` | Flash-Next: the staging option is ignored; disk transfers use the internal buffer |
| `schema=component-cache-v1 event=disk_evicted reason=budget` | Flash-Next: startup removed the oldest checkpoints (creation order) to fit a lowered `--cache-disk-bytes` |
| `schema=component-cache-v1 event=disk_over_budget` | Flash-Next: the directory still exceeds `--cache-disk-bytes` after startup reclamation and eviction; publication is refused until it fits |
| `schema=component-cache-v1 event=published` | A checkpoint finished disk publication; `checkpoint_id` identifies the capture and `tokens` its boundary |
| `schema=component-cache-v1 event=persistence_refused reason=min_step` | A captured checkpoint is too close to an existing publication; includes `checkpoint_id` and `tokens` |
| `event=snapshot action=removed reason=entry_capacity` | a retained prefix was evicted because every entry was taken |
| `event=snapshot action=skipped reason=entry_capacity` | no checkpoint record could be replaced safely for this capture |
| `event=snapshot action=skipped reason=byte_capacity` | a checkpoint did not fit the RAM budget |
| `event=snapshot reason=host_floor` | a checkpoint was refused, or a retained copy evicted, to keep the host floor free |
| `event=snapshot_cache_floor_binds_at_load` | the box started with no room above the floor: the cache cannot grow |
| `event=snapshot_cache_floor_not_applicable` | an explicit floor on a runner whose copies share session rows: the floor does not apply, main's static budget holds |
| `event=disk_cache action=removed reason=lru` | a disk entry was evicted to stay inside `--cache-disk-bytes` |
| `event=disk_cache action=skipped reason=staging_capacity` | a checkpoint exceeded `--cache-disk-staging-bytes` and was never written |
| `event=disk_cache action=skipped reason=min_step` | a checkpoint was less than 2048 tokens past a stored prefix; RAM still retains it |
| `event=cache_disk_configured mode=<auto\|dir\|off>` | the startup resolution of `--cache-disk`: the mode, the directory, the byte budget and the reason (`ok`, `off`, `unwritable`, `read_only`, `low_space`) |
| `event=cache_disk_auto action=ram_only` | the automatic tier fell back to RAM with `reason=` `unwritable`, `read_only`, `low_space` (at startup), `no_disk_tier` (the family has no disk tier) or `owned_by_other_server` (another server owns the directory) |

Per-request outcomes appear in the completion log and in `usage.superroc`:
`cache_hit`, `cache_miss_reason`, `cache_common_prefix_tokens`,
`cache_checkpoint_tokens`, `cache_restore_bytes`, `cache_restore_ms`,
`shared_prefix_wait_ms` (time spent waiting for a concurrent request, part of
`queue_ms`), plus
`prompt_n` (newly processed) and `cache_n` (reused) in the llama.cpp-compatible
`timings` object. Miss reasons are `no_checkpoint`, `prefix_changed`,
`input_changed` and `disabled`. Flash-Next reports `no_checkpoint` when no
stored prompt shares a token with the request and `no_compatible_boundary`
when one does but no restorable boundary covers it;
`cache_common_prefix_tokens` is then the longest agreement and
`cache_checkpoint_tokens` the deepest compatible boundary.

Flash-Next also reports `usage.superroc.component_cache.captured_checkpoint_ids`.
Match these request-local IDs to `checkpoint_id` in publication/refusal logs:
an earlier request's asynchronous write may finish after the current response.
IDs belong to one server lifetime; correlate each restart separately.

Reading them:

- `cache_n` growing turn over turn while `prompt_n` stays flat is healthy
  reuse.
- Concurrent requests with a shared prefix: one has `shared_prefix_wait_ms`
  zero and prefills the prefix; the others wait, then report the prefix in
  `cache_n` and only their own tail in `prompt_n`. With `--log-level debug`,
  `event=shared_prefix_wait` and `event=shared_prefix_ready` name the leader
  and position.
- `cache_n` **pinned** at the same value while `prompt_n` grows every turn is a
  checkpoint that stopped advancing.
- A large `cache_common_prefix_tokens` on a miss means a long prefix agreed and
  could not be resumed from: a mid-history edit, or an evicted checkpoint.

## Verifying changes

- `tests/functional/` covers rotation through independent conversations, a long
  history interrupted by tiny side requests, edits/rewind, advancing boundaries,
  cancellation and disk restart. Uncached controls check the answers; CPU tests
  exercise byte and record pressure without loading models.
- `tests/functional/continuation.py` covers cancellation, reasoning replay,
  images and restart persistence against a live server. After a restart,
  greedy and exact restores must reproduce their output; sampled restores may
  re-prefill less than one disk step.
- `tests/functional/cache_disk_spacing.py`, part of the `cache` suite, checks
  disk checkpoint spacing for a growing conversation, the restore after
  restart, and that a learned branch boundary is still written.
- `tests/functional/cache_concurrency.py` (`cache-concurrency`) sends
  identical prompts, shared-system fan-out with short and long tasks, short or
  no shared prefixes, a retained conversation beside a newcomer and a
  cancelled leader at once, checking waits, prefill work and uncached answers.
  `tests/cli/text_generation_scheduler_test.cpp` covers the same cases, plus
  runners without snapshots, without loading a model.
- `tests/cli/continuation_cache_test.cpp`,
  `tests/cli/continuation_disk_store_test.cpp` and
  `tests/cli/text_model_runner_test.cpp` cover retention, admission, eviction
  and the event sinks without loading a model.
