# OpenAI-Compatible Server

Status: implemented subset, 2026-09-25

## Purpose

The optional [AMD Loom text service](LOOM.md) has its own documented endpoint
subset and delegates model execution to a local AMD SDK worker. The following
native service documentation applies to the built-in model runtimes.

The server exposes a focused OpenAI-compatible API while keeping inference,
scheduling, and device execution in the C++ process. Compatibility is a
versioned contract: supported fields behave as documented, and unsupported
fields return explicit errors.

Chat Completions is the main API, including streaming, images and tools.
Responses supports text, images and function tools with optional streaming.
Anthropic Messages supports text, images and custom tools.
The reference protocols are:

- https://developers.openai.com/api/reference/resources/responses/methods/create/
- https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/
- https://developers.openai.com/api/reference/resources/models/methods/list/
- https://platform.claude.com/docs/en/api/handling-stop-reasons
- https://developers.openai.com/api/docs/guides/streaming-responses

The local server does not need to reproduce OpenAI-hosted storage, billing,
organization, or account behavior.

The only supported production platform is Linux x86-64 on Strix Halo.

## Windows 11 + WSL2

Windows is not an officially supported platform. One community-tested path
exists: the unmodified Linux release archive runs inside WSL2 on Strix Halo
with ROCm 7.2.4 and AMD's WSL GPU bridge package (`rocdxg-roct`), with a
single environment switch: `HSA_ENABLE_DXG_DETECTION=1`. An outside tester
verified serving and the GPU allocation paths this way, but it is
community-tested, not officially supported.

## Implementation

The C++20 runtime uses bounded HTTP/1.1 requests, one connection worker per
request, and a separate inference scheduler. Connections close after each
response. Chat Completions and Responses support Server-Sent Events; socket closure
propagates cancellation to the scheduler. JSON parsing rejects duplicate keys,
invalid numbers and nesting beyond 128 containers.

Python may be used for development tools and API conformance tests, but it must
not be required to serve requests.

## Single Executable and Model Configuration

The deployed product is one `superroc` executable. Supported model graphs,
tokenizers and HIP kernels are compiled into it.

The executable provides subcommands rather than separate inference binaries:

```text
superroc serve
superroc chat
superroc prompt
superroc video
superroc transcribe
```

`chat` and `prompt` are transport adapters over the same scheduler and may
either load the runtime directly or connect to a running server. `video`
executes the direct MiniMax H3 route used by the asynchronous video worker.
`transcribe` executes the native Qwen3-ASR-1.7B route used by the synchronous
audio transcription endpoint.
Their detailed contracts are defined in [Command-Line Interface](CLI.md).

### HIP execution

Qwen HTTP requests share one immutable `QwenGpuModel` containing the mapped
weights and tokenizer. Each request leases a preallocated `QwenGpuExecutor`
with independent KV, recurrent, graph, activation, and logit state.
`--sessions N` controls the bounded execution session pool, not the number of
remembered conversations. Checkpoints have separate entry and memory limits;
see [KV cache](KV-CACHE.md#limits). The scheduler batches ready
requests when the model runner supports their execution mode.

Text serving defaults match llama.cpp for context and generation length:

| Setting | Default |
| --- | --- |
| `--context` | `0`: native context from model metadata, per session; the largest that fits when the GPU has less free memory |
| `--max-tokens` | `-1`: until EOS or remaining context is exhausted |
| `--sessions` | 2 where the memory allows, else 1 |
| Thinking and its level | The start level of the model ([table](#reasoning-controls)) |

A GPU that cannot hold the context for every session first reads long prompts in
smaller passes: 2048, 1024 or 512 tokens instead of 4096. The working memory shrinks
with the pass, long prompts take a little longer, and the log says so with
`event=prompt_pass_reduced`. `SUPERROC_PROMPT_BATCH` sets the pass by hand.

Without `--context`, a GPU that still cannot hold the whole native context for every
session gets a shorter one: the largest round context that leaves a sixteenth of
the free memory unused. It is rounded so that a restart arrives at the same context
and keeps using the conversations saved on disk. The log says so with
`event=context_reduced` and `/v1/models` reports the context in use. An explicit
`--context` is never shortened; when it does not fit, the load stops and the
error names the free memory and a context that fits. The dense and hybrid Qwen,
LFM2, Glimmer, Flint, Llama, Inkling 2, Gemma 4, Flash-Next and NemoChonk
families work this way. Another program
that uses the GPU counts as used memory. On a chip that shares memory between
processor and graphics, memory used by other programs counts too.
`SUPERROC_SESSION_MEMORY_MIB=N` keeps the
sessions and the prompt copies saved for them within N MiB on a card you want to share
(the weights come on top).

Qwen chat prompts are bounded by the session context, not a fixed size: the
rendered template may use up to 128 bytes per context token (at least 1 MiB).

Clients can set a positive `max_tokens` / `max_completion_tokens` (Chat
Completions) or `max_output_tokens` (Responses). These include reasoning tokens.
Omitting the field uses the server default. A response cannot exceed remaining
context; exhaustion reports `length` or `incomplete`, without discarding earlier
conversation tokens. Reduce `--context` or `--sessions` if their state exceeds
available memory.

Text sampling follows each model's recommended defaults in `serve`, `prompt`
and `chat`. Explicit request values override explicit server options, which
otherwise inherit the effective thinking preset. Null request values inherit
where supported; explicit zero values, including `top_p: 0`, are preserved.
The startup sampling log reports server defaults; requests can override each
setting independently, including when changing thinking mode.

| Model / mode | Temperature | Top-p | Top-k | Presence penalty |
| --- | --- | --- | --- | --- |
| DeepSeek V4 Flash 0731 (agentic) | 1.0 | 0.95 | 0 | 0 |
| Qwen3.8 27B / Flash-Next, Qwen4, thinking | 1.0 | 0.95 | 20 | 0 |
| Qwen3.8 27B / Flash-Next, Qwen4, thinking off | 0.7 | 0.8 | 20 | 1.5 |
| Agent Venus 35B, thinking on or off | 1.0 | 0.95 | 20 | 0 |
| Ling 3 | 0.6 | 0.95 | 20 | 0 |
| Raon 1 | 1.0 | 0.95 | 20 | 0 |

Every other model takes the values its file recommends (`general.sampling.temp`,
`top_k`, `top_p`, `min_p`, `penalty_repeat` and `penalty_last_n`): Gemma 4 and
Muse Glimmer files carry 1.0 / 0.95 / 64, Inkling 2 Mini 1.0 / 1.0 / 50. Files
without these keys get their makers' values for Flint (1.0 / 0.95 / 20),
NemoChonk (1.0 / 1.0 / 0, min-p 0.005), Gemma 4 and Muse Glimmer (1.0 / 0.95 / 64)
and Inkling 2 Mini (temperature 1.0), and are served greedy otherwise.
`--temperature 0` serves any model greedy.
Min-p and frequency penalty default to zero; repetition penalty is 1.0.
AR and DFlash2/MTP/DSpark use the same target defaults.
Use `--temperature 0` or request `"temperature": 0` for greedy
output; `bench` remains greedy by default. Audio and image generation retain
their own settings.
How thinking is set, and what each model makes of it, stands under
[Reasoning controls](#reasoning-controls).
A `reasoning_budget_tokens` counts from the block that a model opens itself, on every
turn of a chat and with tools offered. A reply that starts with its answer or a tool
call is not counted and not cut.
Muse Glimmer writes messages, each to itself (its thought), to the user or to a
tool. A `reasoning_budget_tokens` of 16 cuts the thought before the model has chosen
between a call and the answer: of 20 questions that need a tool and 20 that need none,
with four tools on offer at temperature 0, Glimmer 1.0 then called for 19 of the first
and for one of the others, Glimmer 1.5 for ten of ten and for three of ten. A function
named `self` is offered but its call cannot come back: what the model writes to `self`
is its thought, so a call of it stands in `reasoning_content`, and a `tool_choice` that
asks for it is refused.
With a function whose name begins with `self` (`self_check`) on offer, a model
that wants to think again after a spent budget can end up calling that function.
The [functional suite](../tests/functional/README.md) with
`--suite sampling-defaults --sampling-preset qwen38` (or
`deepseek4`) compares omitted and explicit settings, including C2 replay.

Sources: [Qwen27B](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices),
[Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices),
[DeepSeek 0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/7872f01b1d1fe23eabc4c98b48bffcef5a386062/README.md),
[DeepSeek thinking defaults](https://api-docs.deepseek.com/guides/thinking_mode).
DeepSeek's 0.95 top-p is its agentic recommendation; neutral penalties and
disabled unspecified filters are SuperROC defaults.

```sh
nix build

./result/bin/superroc serve \
  --host 127.0.0.1 \
  --port 8080 \
  --sessions 1 \
  llm \
  --model models/qwen.gguf \
  --context 4096
```

Cancellation preserves successfully executed state for continuation; failed
model operations invalidate mutable state. Model replacement is transactional,
so active requests retain their original model until their lease ends.
Generation responses include:

```text
Server-Timing: ttft;dur=<milliseconds>, inter_token;dur=<milliseconds>
```

When `stream_options.include_usage` is enabled, the terminal Chat Completions
usage chunk also includes a namespaced `usage.superroc` object. It reports
privacy-safe scheduler and stage metrics used by
`tools/serving/superroc-serving-bench.py`: queue, prefill, decode, TTFT and ITL timing;
actual prefill work; cache use; logical concurrency; physical execution width;
and the executed plan. Prompts, generated text, local paths, request IDs, and
token IDs are excluded.

DeepSeek V4 Flash batches up to eight active requests. Each request owns its
attention caches, compressor state, position, and sampling state. Dense and
expert projections share weight reads across the batch; one request uses the
single-session path.

With `--dspark-model <support.gguf>`, DSpark is selected automatically unless
`--speculative off` is explicit. Greedy and sampled requests keep independent
samplers, cache state and draft policies. C1 uses point-mass proposals and
retains seeded AR token identity; filtered sampled C>1 can use compact
probabilistic proposals with exact p/q acceptance and residual correction.
That route preserves the target distribution with its own seeded trace.
Request decoding leaves EOS and later speculative tokens out of the reusable
checkpoint. Fixed-length benchmarks may continue through EOS.

LFM2 / LFM2-MoE targets accept DSpark drafting through the same route:
`--speculative dflash2 --dflash-model <lfm2.5-DSpark.gguf> -d 7`.
LFM2 has no MTP head, so `--speculative mtp` (and the DeepSeek `dspark`
enumerator) refuse at load with `supports only --speculative dflash2`.
Verification runs the exact single-token LFM2 decode arithmetic row by
row, so greedy output is token-identical to drafter-off serving; the
short-conv state participates in save/restore by seeding the rollback
buffer, and tapped target-layer hidden states feed the drafter exactly
as on the Qwen chassis. A DSpark session's state ABI and disk-cache
identity name the drafter, so its checkpoints never restore into a
plain session (or the reverse).

Flint targets accept DFlash2 drafting through the same route
(`--speculative dflash2 --dflash-model <Flint-DFlash2.gguf> -d 3`), with copies
from the session's own text unless `--no-prompt-lookup` is given, and refuse every other
drafter at load (`flint supports only --speculative dflash2 (--dflash-model); it has no MTP head`).
The verify pass checks up to eight rows and is exact, so greedy output is
token-identical to drafter-off serving; sampled requests draft too. A long copy
from the conversation is checked in one pass of up to 48 rows with the kernels
of a prompt, which can round the last bits differently.

Hy4.1 Flash targets accept DFlash2 drafting through the same route
(`--speculative dflash2 --dflash-model <Hy4.1-Flash-DFly2.1.gguf> -d 7`),
with copies from the session's own text unless `--no-prompt-lookup` is given,
and refuse every other drafter at load (`hy_v4_flash supports only
--speculative dflash2 (--dflash-model); it has no MTP head`).
The verify pass checks up to eight rows and is exact, so greedy output is
token-identical to drafter-off serving; sampled requests draft too.
Inkling 2
Mini accepts its DSpark drafter (`--speculative dspark --dspark-model <file>
-d 7`), a DFlash2 drafter (`--speculative dflash2 --dflash-model <file> -d 7`)
and both together (`--speculative dflash2+dspark` with both files); any other
backend keeps the family's old refusal text
(`inkling2_loop has no speculative decoding yet`). Greedy output is
token-identical to drafter-off serving with the default switches and with
`--recipe family`. With `--recipe tuned` a check pass of four or more tokens
rounds differently from one-token steps once the context is longer than 1,024
tokens: a reply can differ in wording from the one without a drafter, and from
one run to the next, because the number of tokens checked at once follows the
acceptance of earlier requests. `SUPERROC_INK_DATTN_V6_MPACK=0` and
`SUPERROC_INK_DATTN_V6_WAVROW=0` restore equal replies and cost 2 to 3 % of
the generation speed. With the DFlash2 drafter sampled
requests draft too (0.26.0 and later; exact acceptance, so the output
distribution is the target's). With DSpark, sampled, penalized and constrained
requests run without drafting. Inkling 2 Mini copies from the session's own text beside one of its
drafters (`--no-prompt-lookup` turns that off), or alone with `--prompt-lookup`; up to seven copied
tokens verify in the same eight-row decode pass, a longer copy in a pass of up to 48 rows with the
kernels of a prompt. On the DFlash2
route `SUPERROC_DRAFT_CONTEXT_LIMIT=N` stops drafting from position N, and the
number of drafted slots kept per round follows the drafter's confidence
(`SUPERROC_FLINT_DFLASH_WIDTH=fixed` or `SUPERROC_INK_DFLASH_WIDTH=fixed`
keeps every slot).
With several users Inkling 2 Mini drafts for one session at a time. `SUPERROC_INK_BATCH_SESSIONS=1`
with `SUPERROC_INK_AUTO_ROWS=2` (2 to 8; off by default) lets that many or more sessions write
together, one token each per pass, and goes back to drafting when fewer are left. It needs the
DFlash2 drafter and acts on greedy text requests without a schema or log probabilities. With
`SUPERROC_INK_KV8_FULL=1`, which `--recipe tuned` sets, it acts while a conversation is shorter
than 1,024 tokens; behind that its requests run one after another as before.

A DFlash2 drafter fills blocks of the length it was trained on, 8 or 16 tokens. With
`SUPERROC_DFLASH2_BLOCK=16` a drafter for blocks of 8 fills blocks of 16 with the same weights;
together with `--draft-tokens 15` it may draft further where the text is easy to guess. The replies
stay the same. On our Qwen3.8 27B it changed the reply speed by about 1 %, so it is off by default.

Qwen4-35B-A3B (`qwen4exp`) runs on the Flash-Next engine and drafts with its
MTP sidecar (`--speculative mtp --mtp-model <file>`) or the paired DFlash2 and
MTP drafters (`--speculative dflash2+mtp --dflash-model <file> --mtp-model
<file>`, 5 draft tokens by default), at most 7 draft tokens and
`--min-draft-tokens` 1. Any other drafter is refused at load.
`--prompt-lookup` turns copy drafting on beside `mtp` and is refused beside the
pair (`this target does not support --prompt-lookup`). See its
[model card](models/qwen4-35b-a3b/README.md).

After a text model loads, the server runs one short greedy generation through
the normal request path before it starts listening (`event=warmup` in the
log). The first real request then does not pay the first-use costs: kernel
code, decode graphs, draft buffers and fresh scratch pages. The warm-up is a
raw-text prompt, so a chat request shares none of it and starts like any new
conversation; its state is dropped when it finishes, and it does not appear in
the request metrics. `--no-warmup` skips it; without it, a model that cannot
answer is refused at the start, with the reason.

A dense Qwen file that carries its own MTP block (the `nextn` block of
Qwen3.8-27B GGUFs) needs no `--mtp-model`: `--speculative mtp` binds the
block from the model file, and when no speculative option is given at all
the server drafts with it (the load line then reads `speculative=mtp-auto`).
`--speculative off` serves the model without a drafter. The block's matrices
are re-encoded as Q4_0 for the draft and the draft uses the model's own
token embedding and output head, so the drafter adds about 1.2 GiB at a
40,960-token context. Without `--draft-tokens` it drafts up to 4 tokens per
step, and a draft stops at the first token the head gives less than
`SUPERROC_MTP_PMIN` (default 0.40 on a dense block, 0 turns the gate off);
greedy output is the same with or without the drafter.

The mixture-of-experts models with their own MTP block (Agents-A1, KAT-Coder,
Cyber-Tiel, Ornith 35B and others on the `qwen35moe` architecture) draft up to 3
tokens per step without `--draft-tokens`, with a gate of 0.50. A file whose block
is stored in Q8_0 drafts when no speculative option is given; with another block
it takes `--speculative mtp`. `--speculative off` serves without a drafter.

A drafter that the server chose by itself (no speculative option) gives way: if the
context fits into the GPU memory only without it, the server starts without it and
says so (`event=speculative_auto_dropped`).

Gemma 4 drafts with its MTP file (`--speculative mtp --mtp-model <file>`): up to 5
tokens per step and a gate of 0.70 on the mixture-of-experts 26B, 7 and 0.65 on
the dense 31B. With `--draft-tokens` the gate is 0.50 and 0.40;
`SUPERROC_MTP_PMIN` sets it. A draft step scores the 32,768 most common
of the 262,144 vocabulary rows and returns to all of them while the reply keeps
leaving that list; `SUPERROC_G4_DRAFT_SHORTLIST=0` always scores all. With both
drafters loaded (`SUPERROC_G4_DRAFT_AUTO=1`) the MTP turns draft 3 tokens
without a gate and score all rows. Greedy output is the same with or without
the drafter. For a request that samples, the drafter draws each proposal from
its own distribution, and the check keeps it by probability, so that the reply
follows the target's distribution; `SUPERROC_G4_DRAFT_DRAW=0` proposes the
likeliest tokens instead.

Where a Gemma 4 reply repeats its conversation, a drafted server copies the next
tokens from there instead of asking the draft model, up to 47 per step once
copies have held. Every copied token is verified. More than 15 are read as a
prompt is, with its rounding; `SUPERROC_G4_COPY_ROWS=16` keeps every check in a
single step's arithmetic. `--no-prompt-lookup` turns copies off;
`--prompt-lookup` turns them on without a draft model.

A drafted greedy step reads the chosen tokens from the GPU, not the scores of
the whole vocabulary; `SUPERROC_G4_VERIFY_IDS=0` copies the scores again.
A request with a `response_format` copies the scores of every verify row and
lets the sampler take the masked choice, so a draft is confirmed only where the
grammar admits it.
The MTP drafter stops at the first token it is unsure of; `SUPERROC_G4_DRAFT_LOOK=0`
drafts every chain to its full length. The same tokens are checked either way.
A step finds its top tokens with a two-bit copy of the output head and computes
only those with the real head, with the same replies; `SUPERROC_G4_SPLIT_HEAD=0`
turns it off. Requests that need every value take the whole head.

Gemma 4 reads a prompt on half-precision activations, the experts of the 26B
included. The load takes the memory for it (161 MB on the 26B, 88 MB on the 31B)
and names the route (`event=gemma4_prompt_route half_precision=on
scratch_bytes=...`). Where that memory is missing the server still starts and
that part of the pass stays on 8-bit activations, as with
`SUPERROC_G4_F16_PROMPT=0`. A conversation saved to disk by one route is not
restored by the other. On the 26B the small steps between the layers run in two
launches instead of nine (`SUPERROC_G4_PROMPT_TAILS=0` keeps nine), and the whole
pass runs on one GPU queue (`SUPERROC_G4_PROMPT_QUEUE=0` uses two); neither
changes a reply.

The attention of a prompt pass computes with one half-precision number each for
queries, keys and weights. `SUPERROC_G4_LEAN_ATTENTION=0` adds a second one that
carries what the first rounds away, at twice the products.

The rows between the kernels of a prompt block of Gemma 4 26B stay in 16 bits as well; `SUPERROC_G4_HALF_ROWS=0` keeps
32 bits.

Gemma 4 31B also drafts with a block drafter
(`--speculative dflash2 --dflash-model <file>`). A turn whose whole prompt comes
from the cache, or a long chat restored after another one, runs without the
block drafter: its reply is the same, at the speed without a drafter.

A dense Qwen seat can load both drafters at once:
`--speculative dflash2+mtp --dflash-model <file> --mtp-model <file>`
(an empty `--mtp-model` binds the model file's own block, as with
`--speculative mtp`). Verification is unchanged, so greedy output matches
drafter-off serving token for token, and the pair loses DFlash2's
cross-session joint draft forward.

`SUPERROC_PAIR_CHOICE` (default `per-request`) picks how the pair chooses
its drafter. `per-request` fixes one drafter per request before its first
prompt pass: prompts of at least `SUPERROC_PAIR_MTP_MIN_PROMPT` tokens
(default 2048) use the MTP head, shorter ones DFlash2. The idle drafter
does no work for the request, and the prompt pass captures exactly what
the chosen drafter alone would capture. A later request may switch
drafters; when its prompt prefix is served from cache the switch falls
back to the drafter whose state already covers the prefix, so cache reuse
does not drop. `per-step` restores the round-1 chooser: for each draft
step a running average of accepted tokens per verified step picks one of
them, starting with DFlash2 and re-probing the other every
`SUPERROC_DRAFT_CHOICE_PROBE_STEPS` proposer steps (default 32; smoothing
`SUPERROC_DRAFT_CHOICE_EMA`, default 0.2); both drafters stay in sync with
the committed sequence and the pair needs a captured row for every prompt
token. The two modes do not share continuation-cache entries.

Qwen3.8-Flash-Next uses the same scheduler, with independent recurrent, KV,
indexer, sampling and MTP state per session. Prefix snapshots retain complete
state; `--cache-disk` adds restart-safe reuse. MTP draft length adapts within the
configured ceiling. Sampled MTP proposals use p/q acceptance and residual
correction; greedy verification follows target argmax. Draft and verification
work can batch across ready requests.

Each model chooses its prefill chunk. `--prefill-chunk` limits prompt work
between active decode rounds without changing a lone request's kernel policy.
Requests never read each other's state, but at temperature 0 a reply beside
other requests is not promised to be the reply of the same request alone, token
for token: while others generate or wait, a long prompt is read in steps of
`--prefill-chunk` tokens (512 by default) instead of whole passes, some models
add up in another order when a prompt is cut elsewhere, and the scores then
differ in their last bits, which can change a token where two candidates are
nearly tied. A prompt that fits into one step, and every Flint prompt, is cut
the same way in both cases.
A request that arrives while nothing generates and a long prompt is being read
waits for the step in progress, which is one pass of the model at most.
`SUPERROC_SHARED_PREFILL_STEP=N` (512 tokens or more) shortens that step on a
server with several sessions, at some prompt speed; 0 leaves it to the model.
Without `--sessions` the server writes two replies at once where the whole
context fits twice and 16 GB of GPU memory stay free, else one; Gemma 4 always
writes one. With one session a short question does not wait for a long prompt: while more than 4,096 tokens of a prompt are left to read, it steps
aside for one queued prompt of at most 4,096 tokens and reads on from its saved
state afterwards, up to four times. The replies stay the same word for word.
This needs the prompt cache; `SUPERROC_STEP_ASIDE=0` turns it off.

The reply to a request does not depend on the requests beside it, up to
rounding. Beside others a prompt is read in steps of 512 tokens
(`--prefill-chunk`), alone in steps of about 2,048 or as wide as the model
allows. A model whose kernels give a token the same bits in a pass of any length
predicts the first token with the same probabilities either way. Checked at
temperature 0, without a draft model, beside two generating requests, prompts of
673 to 7,496 tokens: OxCoder 9B with and without `--cache-disk`, KAT-Coder,
LFM2.5 1.2B and LFM2.5 8B-A1B without it. A model that takes other kernels for
longer passes can differ in the last bits, and now and then in a word of a greedy
reply. Seen so far: Inkling 2 with its draft model and four requests at once, one
of four replies. LFM2.5 8B-A1B and 24B-A2B run other expert kernels in passes of
fewer than 128 tokens; the server does not cut a longer prompt into such a pass,
so only a message of fewer than 128 new tokens behind a cached conversation is
read by them. Flint prompts are never read in shorter steps because others wait.
The other families were not checked.

When a session becomes free, the next request comes from the client address with
the fewest running requests; clients with equally many take turns.
`--request-timeout-ms` ends requests that take longer and changes nothing else
about how they are scheduled.

Qwen image requests reuse decoded and resized RGB pixels using a fast lookup
hash and exact encoded-byte comparison under the preprocessing version. Each
loaded Qwen runner retains up to 128 MiB of encoded bytes and resized pixel
vectors combined, evicting least-recently-used images; entry metadata is also
bounded. `cache_prompt: false` bypasses this reuse as well as continuation reuse.
Requests share immutable buffers, so eviction does not invalidate an in-flight
request. This CPU cache is separate from the snapshot budget below and is not
written to disk. A resized 1920×1080 screenshot takes about 6 MiB of RGB storage,
plus its encoded bytes. The compressible test screenshots fit 21 entries in
this budget; larger encoded files reduce that count. Warm history still pays
for prompt rendering, tokenization and the existing pixel/position identity
hash; a new screenshot still needs vision encoding and prefill. Debug logs
expose `event=image_cache` with whether reuse is enabled, entries, retained
pixel/encoded bytes, hits, misses and evictions.

`--cache-ram-bytes 0` (the default) selects an automatic snapshot budget capped
at 32 GiB and half the available host RAM after model/state allocation, respecting
container limits. Available RAM is `MemAvailable` minus `CmaFree`: free CMA
pages, such as the kernel's KHO scratch area on Ubuntu 26.04, only hold
movable pages, not GPU allocations. 27B also checks HIP free memory. A
positive value sets a byte cap that may exceed the automatic budget, up to the
available host RAM minus 4 GiB; the startup line reports both as
`automatic_bytes` and `max_bytes`.
On Flash-Next, the pinned disk staging buffer comes out of that ceiling, and
`max_bytes` excludes it. Other models' disk staging and temporary disk-save
buffers are separate from this RAM budget.
The 128 checkpoint records are independent of `--sessions`; more than one can
belong to a conversation.
Qwen3.8-Flash-Next pins pages for up to about 89% of its budget as captures
need them, about 1 GiB at a time, and keeps them; the rest covers cache metadata as
it grows. The first step runs at startup and later ones on a background thread
ahead of need. If a capture outruns the reserve, that step still grows on the
scheduler thread and concurrent requests pause; see [the KV cache](KV-CACHE.md).
Each takes about 200 ms while the host has free pages and longer
when the kernel must reclaim page cache. Segments use ordinary pages that are
registered with HIP: `hipHostMalloc` asks for high-order pages, and compacting
host memory for them stalled decode for seconds when most RAM belonged to the GPU.
Growth stops early while the host would keep less than 4 GiB available. The pages hold checkpoint state and KV rows, partial
tails and idle-session spill; there is no separate spill option.
Other models allocate payloads only when captured. Under pressure, optional
copies give way before another conversation's last useful checkpoint.

Prompt reuse is enabled by default; how the cache finds, retains and
evicts that state is described in [the KV cache](KV-CACHE.md).
`cache_prompt: false` on
`/v1/chat/completions`, `/v1/responses`, `/v1/completions` or `/completion`
bypasses memory and disk lookup for that request; the result can still
populate the cache. `null` keeps the default, `true`. DeepSeek and Qwen tool
requests retain a checkpoint before the assistant-generation suffix, including
when a client drops the interrupted assistant and appends `"."` after a tool result. DeepSeek
also accounts for tokenization changes where adjacent user/tool turns join.
Qwen requests retain this checkpoint with thinking enabled or disabled.
Warm continuations preserve the reused frontier before prefill and save the
new stable boundary too. A second full-prompt checkpoint enables exact retries
without prefill; all copies share the same snapshot-memory budget.
Exact live continuations reuse generated tokens. The server reports cached
and newly processed tokens separately; resuming from the checkpoint processes
the short suffix. System instructions, tool definitions and image identities
must match the retained prefix.

Qwen image identity is checked only for images consumed before each checkpoint.
Appending an image reuses the preceding text/image state in RAM or on disk;
changing, removing or moving an earlier image invalidates checkpoints after it.
New images get a checkpoint before assistant framing so later turns do not
encode or prefill them again.
With `preserve_thinking=false`, a new user turn removes reasoning from the
preceding tool cycle. SuperROC retains the state before that cycle and processes
its changed suffix again.

A loaded Qwen vision sidecar is prepared while the model loads, before the RAM
cache is sized and before readiness: SuperROC hashes the complete sidecar for image
cache identities and uploads the encoder weights, so neither happens in the
first image request and admission's free device memory already excludes them.
The weights stay resident even if no image arrives. Qwen3.8-27B, Flash-Next and
Qwen4-35B-A3B also find a sidecar named `mmproj-BF16.gguf` in the model's
directory or its parent on their own (`--mmproj off` leaves it out). A Qwen sidecar may be stored as
BF16, F16, F32 or Q8_0; the encoder runs it as BF16.
The startup line `event=vision_prepared` reports `resident_bytes`,
`identity_ms` and `upload_ms`. Startup fails if the upload does not fit. Image
encoding scratch is still allocated per image.

MiniCPM-o 5.5 looks beside the text GGUF for `MiniCPM-o-5_5-vision-F16.gguf`
and `MiniCPM-o-5_5-audio-F16.gguf`. Use `--mmproj PATH` to name the vision
file and look for audio in that directory. Use `--mmproj off` to disable both.
Chat content can mix text, `image_url` (data URL or public HTTPS) and
`input_audio` parts. Set `input_audio.format` to `wav` and `input_audio.data`
to a base64-encoded mono WAV at 16 kHz. By default the server returns text and lists
each available input in `/v1/models` and `/props`.

NemoChonk reads images when `--mmproj` names its projector GGUF (BF16, F16 or
F32; F16 rounds only the very smallest weights). A picture larger than 1540
pixels on its longest edge is scaled down to that, and both edges are rounded up
to multiples of 28; every 28 x 28 pixels are one prompt token, plus one per row,
so a full-size square picture takes 3,080 tokens. `"detail": "low"` in
`image_url` (Chat) or `input_image` (Responses) limits the longest edge to 560
pixels, 420 tokens at most: enough for what is on a photo, not for small print.
`"auto"`, `"high"`, `"original"` or no `detail` mean full size; other values are
refused. Transparent pixels show white, and the orientation stored in a photo
is applied. Pictures may be in user messages and tool results of any turn. All
pictures of a request, those of earlier turns included, must fit the context,
the request body (`--max-request-bytes`) and 20 MiB of files in all, and each may
have 67 megapixels at most. The token count comes from the headers of the
files; a picture is decoded when the prompt reaches it, one at a time. A file
that was cut off is refused at once. Damage inside a file shows only then: the
request fails with status 400, or with an error event if its stream has begun.
The conversation cache covers them as described above for Qwen: a changed picture
ends the reuse at its place in the prompt, and an unchanged one is neither
encoded nor read again. The encoder also keeps the results of recent pictures on
the GPU (256 MiB), so a picture that moves to another conversation is read into
the prompt without running the encoder.

What other users notice: one new picture is encoded at a time, in slices of
about 0.1 s, one of the encoder's 30 blocks at least. Between two slices every
running reply gets its next tokens, so replies slow down while a picture is read
but do not stop. With a full page (1092 x 1540) and one other stream on a Ryzen
AI Max+ 395 the longest wait for the next token was 0.6 s while the page took
14 s. New pictures of several users wait for each other. Every slice counts as
progress for `--stall-timeout-ms`, however many pictures a prompt has.
`"detail": "low"` makes a picture cheaper for everybody.

`SIGINT` and `SIGTERM` cancel active requests and drain accepted disk writes
before exiting. The pass that runs on the GPU is finished first, also during the
warm-up; while the weights load, a signal ends the process at once. A second
signal is ignored until all requests have ended. Behind the log line
`event=shutdown_finishing` it ends the process at once, and conversations that
are not on the disk by then are lost (`event=shutdown_at_once`).
`--cache-disk` is on by default (`auto`): an automatic
per-model directory under the user cache dir, falling back to RAM only with a
warning. It is sized from the loaded model, 8 to 32 GiB and at most a quarter of
the free space ([how](KV-CACHE.md#the-disk-tier)); `--cache-disk-bytes N` sets
the size by hand. `--cache-disk off` turns the tier off and an explicit `DIR` keeps the
strict behaviour. A server that starts removes the conversations that other
models and other route names left in the automatic directories and nobody used
for 30 days; `--cache-disk-expire-days N` sets another number, 0 keeps them
([what counts as used](KV-CACHE.md#the-disk-tier)).

On Flash-Next, `--cache-disk-bytes` counts every file the cache manages,
including temporary files of unfinished writes and files a crash left
unreferenced. Restarting with a lower budget removes those first, then the
oldest checkpoints by creation order, until the directory fits; use history does not
survive a restart. One Flash-Next server owns the directory: a second one fails
at startup, after loading its model but before committing its RAM budget, with
an ownership error naming the directory. The lock does not wait: a restarted
server fails if its predecessor is still draining disk writes when the new one
finishes loading its model. Other models do not take this lock.
The first start on a directory written by an earlier release removes its old
checkpoint files (`*.kvc`), and the cache refills as conversations run. Do not
share a directory between Flash-Next and other models; Flash-Next removes
their checkpoint and temporary files too, including writes in progress.
Flash-Next ignores `--cache-disk-staging-bytes` and logs
`event=option_ignored`. Writes and restores stream each checkpoint through an
internal 1 MiB pinned buffer, piece by piece; a larger buffer did not change
restore or write speed and took pinned RAM and device heap from the cache and
the sessions. Remove the option from Flash-Next command lines.

With `SUPERROC_KVC_SHARED=1` in the server's environment the other models write
the earlier rows of a growing chat only once
([how](KV-CACHE.md#the-disk-tier)). It is off by default.

For the other models, `--cache-disk-staging-bytes 0` (the default) selects the
smaller of one eighth of available host RAM after model/session loading
(including cgroup limits) and the disk budget. This bounds queued
captures/writes and each disk read separately; it allocates nothing upfront.
Live model state and retained RAM snapshots have separate budgets.
Snapshots that exceed either limit are skipped with their required size and
available budget logged; live conversation reuse remains available. Existing
files that exceed the current staging limit are preserved subject to disk LRU
eviction and can be reused after restarting with sufficient staging.
Qwen27B at full context needs larger staging and `--cache-disk-bytes` limits;
use the required size reported in the skip log. A snapshot that is still queued already counts for shared-prefix learning: a request arriving while the write is in flight stops its prefill on the queued boundary.
MTP sessions persist their target state and draft KV prefix like DFlash sessions (files are tagged by drafter; a file written without a drafter never restores into a drafter session and vice versa).

For a focused cancellation check, run
`python3 tests/functional/continuation.py --output /tmp/cache-check.json`
against a private server named `cache-test` on port 5815.
It checks interruption during reasoning and visible output, with and without
reasoning replay, and greedy/seeded sampling. Use
`--tools --discard-assistant` to exercise interrupted agent tool turns; add
`--prefix-repetitions 5500` for a roughly 50K-token prefix.
For persistence, enable `--cache-disk` before the check, restart the same server,
and add `--restore /tmp/cache-check.json`.
Use `--image /path/to/image.png` for Qwen image conversations.
Add `--append-image` to introduce the image after a cached text turn, and
`--reasoning-effort high` to check a specific thinking effort.
Each case continues for a third turn; repeat `--case NAME` to select only the
cases needed for a change.
The check requires exact snapshot and matched-history replay in memory. After a
restart, sampled output may vary when a disk restore re-prefills a gap; greedy
and zero-prefill restores still require equality. The report separates successful
validation (`status`) from observed assistant-message equality (`exact`) and its
requirement (`exact_required`). The SDK conversation suite checks cache bypass.

### Host memory the driver tracks

On an integrated Radeon the GPU driver tracks every page of process memory
that the runtime registered with it. When the kernel moves or unmaps such a
page (memory compaction, swap, a free), the driver stops all GPU queues of the
process until the range is mapped again. Nothing fails, but a load or a first
request pauses with no GPU kernel running: on a Radeon 8060S with the page
cache full, up to 0.9 s per load and up to 0.5 s on a first request.

The server keeps that memory out of the kernel's reach in three ways:

- It starts the runtime with `HSA_USERPTR_FOR_PAGED_MEM=0`, so the runtime's
  own host buffers come from the driver instead of from anonymous memory.
- It starts the runtime with `GPU_PINNED_MIN_XFER_SIZE=1048576` (MiB), so a
  copy from ordinary memory goes through the runtime's staging buffer instead
  of registering the source in 32 MiB windows.
- The runtime keeps one save area per GPU compute queue (the queue's wave
  context and debugger area, about 18.3 MiB each; a text model opens three
  queues). The server pins the areas while the model loads and until the
  warm-up is done (`event=runtime_memory_pinned`). The prompt-cache backing
  comes from driver buffers, which need no pin (docs/KV-CACHE.md).
- `SUPERROC_QUEUE_SAVE_AREAS=driver` (off by default) starts the runtime with
  `HSA_USE_SVM=0` where the model's files and 40 GiB more fit into the memory
  the driver may hand out (`ttm.pages_limit`, half of the RAM by default): the
  save areas then come from the driver too, and no locked-memory limit matters
  (`event=queue_save_areas source=driver` in the log). Where the IOMMU is on,
  this costs reply speed with a DFlash2 drafter: Flint 1.1 100.6 to 96.0 tok/s
  over two starts each, the same text; without the IOMMU nothing.

A value of any of these variables that is already in the environment is kept,
which is also how to get the runtime's defaults back
(`HSA_USERPTR_FOR_PAGED_MEM=1`, `GPU_PINNED_MIN_XFER_SIZE=128`,
`HSA_USE_SVM=1`). Pins need io_uring and a locked-memory limit
that covers them (`ulimit -l`, `LimitMEMLOCK`): the number of queues times
18.3 MiB, so 64 MiB covers a text model's three queues **(measured: 57,679,872
bytes pinned and no queue pauses over two seven-request sessions)**. A model
with a vision projector or a drafter can open a fourth queue (85 MB), so 96 MiB
is the setting to use; the server asks for one queue more than it plans. Where a
pin is refused (a container without io_uring, a small limit) the memory is
gathered into huge pages and locked against swap where the limit allows. The
kernel can still move huge pages, and each move pauses the GPU queues: 17 to
725 ms per seven-request session at an 8 MiB limit **(measured)**. The log line gives the bytes in each state: `pinned_bytes`,
`huge_bytes`, `unlocked_bytes` (huge pages whose lock was refused, so swap can
still take them) and `refused_bytes` (neither pinned nor in huge pages); the
server warns only when `refused_bytes` is not zero. With driver host buffers
the weight upload reads through the page cache, because direct I/O cannot read
into driver memory. Qwen4 leaves the file in the cache when the memory, or the
container's limit, has room for it twice and 28 GiB more; the next start then
reads most of it from memory. While the server runs, these pages give way: as
soon as less than 8 GiB are free it drops them a GiB at a time, so a growing
prompt cache does not wait for them. Without that room, and so for the
Flash-Next file on a machine with 128 GB, each chunk is dropped after use.
`SUPERROC_LOAD_CACHE=1` always keeps the file, `=0` never does.

### Hardware compute queues

The gfx1151 command processor keeps eight compute queues mapped at once,
counted across every process on the device. Past that total the firmware
scheduler time-slices them even when all of them are empty: the GPU then
reports a busy engine at its top shader clock and draws about 26 W above idle
for as long as the processes live. Queues are claimed on a process's first HIP
dispatch and never released — neither `hipStreamDestroy` nor `hipDeviceReset`
gives one back — so the count is fixed at startup, and the first dispatch costs
two queues whatever the configuration. Four HIP processes is therefore the
ceiling on one device, superroc or otherwise.

Stay under eight. In one of our test runs four programs held up to twenty
queues, the firmware stopped while it switched between them, and the driver had
to reset the GPU, which ends every program on it. Two `serve llm` processes hold
six queues; a third needs `GPU_MAX_HW_QUEUES=1` in all of them, which costs no
measured speed.

Each server reads the queues already in use from
`/sys/class/kfd/kfd/proc/*/queues/*/type`, which is world-readable and so
includes processes superroc does not own, then exports `GPU_MAX_HW_QUEUES` before
loading a model and logs a `queue_budget` event. That event is INFO-tier and
follows `--log-level` like the rest of the startup diagnostics; the
`queue_budget_exceeded` warning below is WARN-tier:

| Server | `GPU_MAX_HW_QUEUES` | Resident compute queues |
| --- | ---: | ---: |
| `serve llm` | 2 | 3 |
| `serve tts` | 1 | 2 |
| `serve asr` | 1 | 2 |
| `serve image`, `serve video` | runtime default | up to 5 |

Text and audio caps are measured to cost no throughput: `serve llm` is flat from
the runtime default down to a single queue at one and at four concurrent
requests, and both audio servers are flat within run-to-run noise. Image and
video are unmeasured, so they keep the runtime default unless the device is too
busy to hold it.

The cap is only ever lowered to fit the free slots, never raised to fill them,
so a server's throughput does not depend on the order the servers started. A
`GPU_MAX_HW_QUEUES` set by the operator is always left alone, but it is still
checked: a cap of N resolves to at most N + 1 resident queues, so a value that
will not fit is reported even though it is honoured. When a server cannot fit,
it logs a `queue_budget_exceeded` warning and starts anyway.

### Reasoning controls

A model starts at the level of the table when a request says nothing, and a request can
change it. That is the maker's default, with three exceptions: Muse Glimmer 1.5, Muse
Glimmer 1.0 and Inkling 2 Mini start at `low`, because they think long at their maker's
default. Inkling 2 Mini solved 31 of 32 coding tasks at `low` and at `high`, in 12.6 and
35.7 seconds a task. The maker of Muse Glimmer recommends `high` or `xhigh` for complex
problems, coding and agents: ask for it where the answer matters more than the time. The
levels are the ones that the maker's own chat template knows, weakest first.

| Model | Levels | Default | Can be turned off |
| --- | --- | --- | --- |
| Qwen4 | low, high, xhigh | high | yes |
| Agent Venus 35B | low, high, xhigh | xhigh | yes |
| Qwen3.8 27B, Flash-Next | low, medium, xhigh | xhigh | yes |
| Qwen3.8 files whose template has no levels | - | on | yes |
| Qwen3.5, Qwen3.6 | - | on | yes |
| Qwen3.5 27B, Qwen3.6 27B | - | on | yes |
| Qwen3.5 0.8B, 2B | - | off | yes |
| MiniCPM-V 4.7 | - | on | yes |
| MiniCPM-o 5.5 | - | off | yes |
| Gemma 4 | - | off | yes |
| Muse Glimmer 1.5 | low, medium, high, xhigh | low (maker: xhigh) | no |
| Muse Glimmer 1.0 | low, medium, high, xhigh | low (maker: high) | no |
| NemoChonk | low, high, max | high | no |
| Inkling 2 Mini | minimal, low, medium, high, xhigh, max, or a number above 0, up to 0.99 | low (maker: high) | no |
| Flint | - | the model decides | no |
| LFM2.5 24B | - | on | no |
| LFM2.5 8B, 1.2B Thinking | - | the model decides | no |
| DeepSeek V4 Flash 0731 | low, high, max | high | yes |
| Ling 3 | - | on | yes |
| Raon 1 | - | on | yes |
| Hy4.1 Flash | high | high | yes |
| Other models that think | - | on | yes |
| Models that never think | - | off | no |

- A level that the maker has reaches the model as it is.
- Any other level becomes the nearest one of the row, and the higher one of two that are
  as near. DeepSeek is the exception: its maker maps `xhigh` to `high`.
- Thinking off is thinking off where the maker has a way to say it. A model without one
  always thinks, and an application cannot turn that off: the wish has no effect, and the
  model runs as if nobody had said it. For shorter thoughts ask for a lower level. A token
  limit of 0 is thinking off as well. A limit above 0 still ends the thought of any model.
- Inkling 2 Mini also takes a number, and Muse Glimmer 1.0 any word, in
  `chat_template_kwargs.reasoning_strength`.
- Flint decides itself whether a reply starts with a thought. Where a request asks it to
  think, the prompt opens the thought.

The answer says what the model ran with, in a header that comes before the first byte of
a stream, on Chat Completions, Responses, Messages, `/api/chat` and `/api/generate`:

```
X-SuperRoc-Reasoning: applied=high; asked=high; source=request
```

`applied` is what the template got: a level, `on`, `off`, or `model` where the model
decides itself. `asked` is the word that was sent (`off` for every way to say off, `on`
for a switch, `-` for nothing). `source` says whose word counts: `request`, `server` (its
flags, or the start level of a model that starts below its maker's default) or `maker`.
Muse Glimmer 1.5 answers a request for off with `applied=low; asked=off; source=server`.
Where the two differ, the log says why, once for each pair. Responses also repeats the
level in `reasoning.effort`, where that API has a word for it. `/props` and `/api/show`
list the loaded model's row of the table:

```json
{"reasoning": {"levels": ["low", "medium", "high", "xhigh"], "default": "low", "can_turn_off": false, "maker_default": "xhigh"}}
```

`SUPERROC_FORCE_THINK_OFF=1` turns thinking off for the models without an off too: the
server closes the thought for them, at the end of the prompt and in earlier turns. Expect
worse answers. Flint 1.1 solved 19 of 30 programming tasks behind a closed thought and 44
of 45 with its own, and Inkling 2 Mini behind an empty one says that it has no such tool.
Quality comparisons must use the same reasoning mode and level.

Chat Completions, Messages, Responses and `/api` read the same settings,
whichever of the common names a client uses. A field that is absent or null
leaves its part to the server's flags, and those leave it to the model.

| Wish | Fields |
| --- | --- |
| On or off | `thinking.type` (`enabled`, `disabled`; `adaptive` and `auto` leave it to the server), `enable_thinking`, `think`, `reasoning.enabled`, and in `chat_template_kwargs`: `enable_thinking`, `thinking`, `thinking_mode`, `thinking_option` |
| Level | `reasoning_effort`, `reasoning.effort`, `think` with a level, `output_config.effort` (Messages), and in `chat_template_kwargs`: `reasoning_effort`, `reasoning_strength` (the template's own word or number) |
| Token limit | `reasoning_budget_tokens`, `thinking_budget_tokens`, `thinking.budget_tokens`, `reasoning.max_tokens`, `thinking_budget`, `thinking_token_budget`, `chat_template_kwargs.thinking_budget` |
| Words before a forced end | `reasoning_budget_message` (a string, on every endpoint; `""` for none) |

- A request wins over the server's flags, for every model. A request that names
  a level replaces the server's level; one that only says on keeps it.
- A level turns thinking on, and `none` or `off` turns it off.
  `output_config.effort` is only a level. `reasoning.max_tokens` above zero
  also turns thinking on; the other limits do not.
- A wrong value is a 400 that names the field in `reasoning_effort`,
  `thinking`, `reasoning_budget_tokens` and `thinking_budget_tokens` (Chat,
  Responses), `reasoning` (Responses, Messages), `output_config`, and
  `enable_thinking`, `thinking_mode`, `reasoning_effort`, `reasoning_strength`
  and `preserve_thinking` in `chat_template_kwargs`. `/api` refuses only a
  wrong `think`. A wrong value in another spelling is ignored, with a line in
  the log. So is a `thinking.budget_tokens` that is no number on Chat; one
  below -1 is a 400.
- A field that looks like a thinking setting and is not in the table is not an
  error. The log names it once: `request field '...' is not a thinking setting
  this server reads`.
- On a model that does not think the settings have no effect; the log says so.
- Raw prompts (`/v1/completions`, `/completion`) have no template, so thinking
  settings do nothing there: `reasoning`, `reasoning_effort`, `thinking` and
  `chat_template_kwargs` are a 400, the other names a line in the log.

Fields that contradict each other are not an error, because gateways send
several spellings at once. The log names the two fields and the choice, once for
each pair.

| Contradiction | What counts |
| --- | --- |
| Off against on, a level or a limit | Off wins where supported. Models that always think keep a positive token limit. |
| Two levels | the endpoint's own field (`reasoning_effort` on Chat, `reasoning.effort` on Responses, `output_config.effort` on Messages, `think` on `/api`), then `reasoning_effort`, `reasoning.effort`, `think`, `chat_template_kwargs.reasoning_effort` |
| A level and a `reasoning_strength` | the strength, on a model whose template has one |
| Two limits | the endpoint's own field (`reasoning.max_tokens` on Responses, `thinking.budget_tokens` on Messages), then the order of the table above |
| A task and its request | the task |
| `--chat-template-kwargs` and a flag of its own, for example `--think` | the flag |
| A recipe and the command line | the command line |

Thinking off, for each way in:

| Way in | Any one of these |
| --- | --- |
| Chat Completions (also with `n`), Responses, Messages and its `count_tokens`, `/v1/subagents`, `/v1/orchestrations` (request or task), `/api/chat`, `/api/generate` | `"reasoning_effort": "none"`, `"reasoning": {"effort": "none"}`, `"reasoning": {"enabled": false}`, `"thinking": {"type": "disabled"}`, `"enable_thinking": false`, `"think": false`, `"chat_template_kwargs": {"enable_thinking": false}` |
| `superroc serve llm`, recipe `args` | `--think off`, `--chat-template-kwargs '{"enable_thinking": false}'` |
| `superroc prompt`, `superroc chat` | `--think off` |

`--reasoning-budget N` caps reasoning at N tokens on Chat, Responses and
Messages requests, as in llama.cpp: `-1` (the default) is unlimited and `0` is
thinking off. A request overrides it with one of the limits above,
where `-1` keeps the server default, and a request with a shorter reply ends the
thought in time for an answer (see below). `thinking.budget_tokens` counts when
`thinking.type` is not `disabled`; Messages needs it positive and takes it only
with `enabled`. Once the budget is spent and the last token completes its UTF-8
character, the model's reasoning end is forced: `\n</think>` for Qwen,
`</think>` for DeepSeek. The end counts inside the budget up to its tag: for an
ASCII response that reaches the cap, N generated reasoning tokens
precede `</think>`. A natural end can use fewer tokens, and completing a UTF-8
character can require more. Where the request offers tools, a tool call that the
model writes inside its reasoning also ends it; without tools the call's tag is a
word like any other. The budget
covers the initial reasoning phase. Later `<think>` spellings remain literal
answer or tool-argument data, consistent with SuperROC's response framing.

A model whose thought is cut in the middle may go on thinking in its answer.
Words in front of the forced end prevent that: `reasoning_budget_message` in a
request, else `--reasoning-close-message TEXT` or
`SUPERROC_REASONING_CLOSE_MESSAGE`, else the model's own. Only Gemma 4 has one,
"I have enough. My answer:"; the others have none, and an empty string switches it
off. The words end where one of the model's own tags begins, so a text from a model
card that ends in `</think>` can be used as it is; any other control token in them is
plain text. They are part of the reasoning and count inside the budget: the thought is
cut that much earlier. A budget too short for them and one token of thought cuts
without them. They are not written at a budget of 0, with thinking off, or when the
model ends its thought itself.

The following controls for long thoughts are off by default.

`SUPERROC_REASONING_ANSWER_WATCH=<times>:<gap>`, for example `3:200`, ends a thought
that has its answer and goes on. The server reads the thought as it grows; when it
stated the same answer `times` times in a row, each at least `gap` characters behind
the last one that counted, the thought ends as it does at a loop: with the words above,
and never inside a character. Where the last user message offers lettered choices,
one a line (`A.` and `B.`, `A)`, `(A)`, `A:`), an answer is a letter from A to J behind a word such
as "answer is", "so", "therefore" or "option". Everywhere else it is a whole number of
up to six digits behind "answer is" or in `\boxed{}`. Another answer starts the count
again.
Nothing else is recognized, so this is for questions with a letter or a number for an
answer; the thought of a coding turn seldom states one. Only this request's own thought
is read, the words above and the reply are not. Greedy requests stay on the fast path
until the thought ends. `times` is 2 to 100 and `gap` at most 1000000; any other value
stops the start of the server. The reply's completed line in the log says
`answer_watch_fired=0|1`. A thought that is cut can miss what it would still have
found: measure the setting on your own questions before you rely on it.

`--reasoning-open-message TEXT`, or `SUPERROC_REASONING_OPEN_MESSAGE`, puts words of
yours at the very beginning of every thought, for example `I will keep this short.
First,`. They stand at the end of the prompt, behind everything a cache keeps of the
conversation, and come back as the first part of the reasoning text, so a client that
returns the thought with the next turn returns them too. Words that stop in the middle
of a sentence join best with what the model writes. They count inside a budget, and are
left out when they would use it up, at a budget of 0, with thinking off, beside
pictures, and where the client began the thought itself. They end where one of the
model's own tags begins. Only models whose prompt opens the thought take them; one that
opens it itself (Flint, NemoChonk, Muse Glimmer, Inkling, the small LFM2.5 models, and
Gemma 4 except behind a tool result) runs without them, and the log says so once.

`SUPERROC_THINK_LOG=<absolute path>` writes one JSON line for every finished reply that
held a thought: time (UTC), model, the thinking controls in force, the counts of prompt,
thought and reply tokens, how the reply finished, what ended the thought (`none` for the
model itself, `budget`, `loop_guard`, `answer_watch`, `decider`), the seconds from the first token
to the end of the thought, the thought, and the first 2,000 characters of what followed.
**The file holds the content of conversations.** It is meant for the owner of the
machine. It is created readable by its owner only and is only appended to; a link or a
file that others may use is refused: the log stays off and the server says so. The prompt is
counted, not written. A file that cannot be written never stops the server or a reply:
the log says so once.

#### Reasoning decider

For Chat Completions, `"tool_repeat_guard":["write_file"]` lets the server
answer without tools for one turn after three consecutive identical calls
and results. Only list tools whose identical results mean no progress.
Each round must have one linked, distinct call ID, identical assistant text,
the same typed arguments in the same order and a nonblank matching result.
Results containing only Unicode whitespace leave tools available.
Numbers must have identical JSON spelling, including in nested arguments.
Whitespace and equivalent string escapes may differ. When argument strings
differ and either exceeds 128 KiB, the guard leaves tools available.
The detector skips oversized history fields, images and tool results with
file attachments. Assistant messages and tool results must match part by
part, including each text part’s type and boundaries. Missing and null
assistant content both count as empty. The guard keeps the history intact
and removes all offered tools for that one response,
so avoid this option for polling or workflows that need a different tool
immediately. Forced tool use, explicit parallel requests, schemas and team
requests bypass the guard. Omit the field to keep the default behavior.

For Qwen4 and Flint, `"tool_cycle_guard":["edit","run"]` separately opts
into a one-turn reminder after the same sequence of two or three calls
and results repeats three times. Each tool in that sequence must be both
declared and listed. All six or nine call IDs must be distinct and paired
with their corresponding results. The same text, argument and request
checks apply as above. A changed result or argument breaks the match.
A sequence of identical single calls is handled only by
`tool_repeat_guard` when enabled.

The reminder asks for a different approach or a report of the blocker.
It preserves the conversation history and all offered tools. The model
can still call any of them. This option cannot stop a tool already in
progress. Leave polling and other expected repetitions off the list.
Omit the field, send `null`, or send an empty list to disable it.
Other templates do not render this reminder.
It cannot stop repetition inside one reply. For one JSON action per reply
use a matching `response_format` with a single object schema.

Recovery is off by default. Use `--think-when-stuck` to request low
effort when recovery triggers. For the previous high-effort behavior,
use `--think-when-stuck=high` or `--think-when-stuck high`.
The flag overrides `SUPERROC_THINK_WHEN_STUCK`. The explicit value `1`
still means high effort. Use `--think-when-stuck=off` to disable recovery.
The loaded model must support both thinking and a native off mode.

For Chat Completions, Responses and Messages the server checks the tool
history on each request. Two consecutive failed shell commands can override
an off or omitted thinking preference for this reply. A successful command,
an unknown exit status or a new user turn resets the count. File operations
are neutral. Each result needs a matching, nonempty call ID. If one result
in a parallel group is missing or mismatched, the group cannot trigger
recovery. The server uses its configured effort and normal answer
reserve. Positive client limits and explicit thinking levels still apply.
The `X-SuperRoc-Reasoning` response header reports `source=stuck` when the
policy intervenes. The prompt can change from the first line on models
such as Qwen4. Allow room for both cache entries and measure time to a
correct answer before enabling the option.

A request can restrict command recovery through the top-level
`superroc_recovery` field. Omit it, pass `null` or send `"default"` to use the
server policy. Use `"consecutive"` to require consecutive command failures,
or `"off"` to disable recovery on this request. The field cannot activate
a disabled server policy or increase its effort. Explicit client reasoning
settings still apply. Other values return HTTP 400.

A request without a required format keeps room for its answer: with a reply
length, the thought of a known thinking model ends after half of a reply below
512 tokens and otherwise when a quarter of it is left (at least 256 and at most
2,048 tokens). Where the request offers tools, up to 8,192 tokens are left, so
that a call which writes a file has room too. A `reasoning_budget_tokens` of
the request replaces this limit; one as long as the reply turns it off.

For other short replies the server can add
`X-SuperRoc-Reasoning-Warning: no-answer-reserve`. A known thinking model
can spend the entire output limit on reasoning when that limit is below
512 tokens and there is no smaller reasoning budget. This warning describes
the available budget before generation, including for streams. The model
may still answer. If you need a short visible reply, set a smaller
`reasoning_budget_tokens` or turn thinking off where supported. The warning
does not change the output, limits or sampling. It is omitted for team
requests and when the required format starts the answer directly.

The experimental `reasoning_decider` request field acts only on newly generated
thought tokens. Start with `observe`. Compare correct final answers and time to
answer on your own questions before enabling intervention. Early closure can
interrupt a useful correction. No mode switches thinking on or raises a budget.

| Request value | Effect |
| --- | --- |
| `off` | Default. Also overrides server observation. |
| `observe` | Reports repeated reasoning spans and stable choices. Never forces a token. |
| `loops` | Ends the thought after four consecutive, identical copies of a block of 16 to 256 tokens. |
| `close` | Ends the thought when the classifier predicts a stable multiple-choice answer. |

Set `SUPERROC_REASONING_DECIDER=observe` for server-wide observation. The
request wins. Existing operator settings `SUPERROC_REASONING_LOOP_GUARD` and
`SUPERROC_REASONING_ANSWER_WATCH` take precedence and run independently of this
request field. The decider skips tools, structured output, images, continued
conversations, messages with backticks or tilde fences, and requests with
thinking disabled. Only the generated thought can be cut. A cut uses the
model's normal closing sequence and any configured closing words. Use `off`
where repeated passages in a thought are intentional.

For example, send this body to `/v1/chat/completions` with your served model ID.

```json
{
  "model": "your-model",
  "messages": [{"role": "user", "content": "Which is even?\nA. three\nB. four\n\nAnswer: <letter>"}],
  "enable_thinking": true,
  "reasoning_decider": "observe",
  "temperature": 0
}
```

The classifier requires choices labelled `A. `, `B. ` and so on through at most
`J. `, each on its own line, and the literal final line `Answer: <letter>`.
It leaves other formats alone. The decider counts a cued letter followed by
a period or exclamation mark, optionally after "is correct", "is right" or
"is the answer". It waits for punctuation even across token boundaries.
Questions cannot close thinking. Ambiguous continuations break the streak.
A small CPU logistic regression estimates
agreement with the eventual choice using repeated statements at least 200
characters apart, earlier changes, explicit answer wording, thought length
and the span of the agreement. It cannot assess correctness. It uses a
shared vocabulary text table and needs no extra model file. Observation and
intervention may change which speculative decoding paths are available.

On eligible requests the completion log includes `decider`, `choice_at`
(first stable choice), `choice_closed` (closure started), `repeated_at`
(first exact pair), `stalled_at` (four exact copies), and `stall_period`
(block length). Positions count generated reasoning tokens from one. Zero
means no signal or that the mode did not check for it. `loop_guard_fired=1`
reports an actual loop intervention. Only `observe` adds `choice_peak`, the
longest run of spaced statements for one choice (4 means four or more), and
`choice_changed`, whether a different choice or an ambiguous continuation
broke a run. Both summarize the scan through its first signal or the end
of reasoning. These fields contain no thought text or answer letters.

On LFM2 and LFM2.5 a required tool call (`tool_choice` `required` or a named
tool) begins with the call. Such a reply has no reasoning, whatever the request
says about thinking.

The usage of a reply says how many of its tokens were reasoning, the tags not
counted: `completion_tokens_details.reasoning_tokens` on Chat,
`output_tokens_details.reasoning_tokens` on Responses and
`output_tokens_details.thinking_tokens` on Messages. It is 0 when the reply has
no reasoning.

Request budgets must fit a signed 32-bit integer. A budget of the request that is
larger than its `max_tokens` is accepted and never reached: the server does not
change what a client asks for, so a client sets a smaller budget when it needs room
for the answer. The server's own limit, from `--reasoning-budget` or a recipe, makes
that room itself. Where the reply has a length of 512 tokens or more, from the request
(`max_tokens`, `max_completion_tokens`, `max_output_tokens`, `num_predict`) or else from
`--max-tokens`, a quarter of it stays for the answer, at least 256 and at most 2048
tokens, and the thought ends that much earlier: with `--reasoning-budget 8000`, a
request with `"max_tokens": 6000` thinks for at most 4500 tokens. Its completed line in
the log then says `reasoning_budget=4500 reasoning_budget_shortened_from=8000`. A shorter
reply, one without a length and a server without a limit work as before.
In team mode each worker uses its own reply length. When the lead resumes, the
server uses the remaining length. A client-supplied thinking limit stays in effect
across all those turns.

When a model's vocabulary cannot carry out a request to turn thinking off or to
limit it, the server logs `event=reasoning_control_unavailable` once and serves
the request without it.

Keep `reasoning_effort` (Chat) or `output_config.effort` (Messages) consistent
across turns while thinking is enabled: Qwen and DeepSeek render the effort
instruction into the prompt, so changing it changes the prompt prefix and can
force a full conversation prefill.

`POST /v1/chat/completions` accepts top-level `reasoning_effort` (`none`,
`minimal`, `low`, `medium`, `high`, `xhigh`, or `max`) and Pi/llama.cpp-style
`chat_template_kwargs`:

```json
{
  "reasoning_effort": "high",
  "chat_template_kwargs": {
    "enable_thinking": true,
    "reasoning_effort": "high",
    "preserve_thinking": false
  }
}
```

Pi's native DeepSeek request shape is also accepted:

```json
{
  "thinking": {"type": "enabled"},
  "reasoning_effort": "high"
}
```

Wrong values return `invalid_reasoning`. Generated reasoning is returned as `reasoning_content` in ordinary and
streaming Chat Completions responses. Per-model effort mappings and history
policies are documented in the model cards under `docs/models/`.

The server uses compiled model-specific formatters and validates recognized
artifact template hashes during model loading. It does not accept custom Jinja;
the reasoning-token budget is enforced as described under Reasoning controls above.

Diagnostic telemetry is limited to status, token counts, timing, and
cancellation state. It must not contain prompt text, model paths, machine
identity, request IDs, or token IDs.

Pass the supported GGUF or safetensors directory through `--model`, with the
matching projector or speculative sidecar where needed. Loaders validate
tensor inventory, dimensions, quantization and tokenizer metadata. Model
artifacts supply weights and metadata; executable kernels and templates are
compiled into SuperROC. See [model cards](models/README.md) for concrete paths
and supported modes.

## Process and State Ownership

HTTP workers submit requests through `TextGenerationBackend`. The text
scheduler owns request state and serializes model execution. Model runners own
weights, tokenization, prefill/decode, speculative verification and complete
cache snapshots. HTTP handlers do not implement model kernels.

## Endpoint Set

### Text endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/models` | List loaded model aliases and capabilities |
| `GET` | `/v1/models/{id}` | One entry of that list by id; 404 `model_not_found` otherwise |
| `POST` | `/v1/responses` | Text/images, structured output, optional SSE streaming |
| `POST` | `/v1/chat/completions` | Main chat, streaming, image and tool API |
| `POST` | `/v1/completions` | Optional legacy text completion adapter |
| `POST` | `/tokenize` | Token ids of a text, optionally with each token's text |
| `POST` | `/detokenize` | Text of a list of token ids |
| `POST` | `/apply-template` | The prompt text a chat request renders to, without generating |
| `GET` | `/health` | Process liveness and GPU context (aliases: `/v1/health`, `/healthz`) |
| `GET` | `/ready` | Model and backend readiness (aliases: `/v1/ready`, `/readyz`) |
| `GET` | `/metrics` | Prometheus-format operational metrics (text LLM serving only) |

### Tokenizer and template

These three routes read the served model's tokenizer and chat template. They
generate nothing and use no GPU time.

| Route | Body | Reply |
|---|---|---|
| `POST /tokenize` | `content` (text); `add_special` (default false) adds what a raw prompt starts with; `with_pieces` (default false) | `{"tokens": [id, ...]}`, or with pieces `{"tokens": [{"id", "piece"}, ...]}` |
| `POST /detokenize` | `tokens` (ids) | `{"content"}` |
| `POST /apply-template` | a Chat Completions body: `messages`, optional `tools` and the reasoning fields | `{"prompt"}` |

A piece that is only part of a character is returned as a list of byte values,
and the pieces of a text, joined in order, are that text. `/apply-template`
prepares the request exactly as `/v1/chat/completions` would, so the reply
shows what the model is given: the template's own framing, the rendered tools
and the reasoning preamble. Tokenizing that prompt gives the prompt-token count
a real request reports. Errors use the OpenAI error shape: `invalid_content`,
`invalid_flag`, `invalid_tokens`, `token_out_of_range` (an id the vocabulary
does not hold), and 501 `tokenizer_unavailable` or `template_unavailable` for a
model whose tokenizer cannot be reached this way. A request with images has no
prompt text to show and is refused.

### Spoken answers

MiniCPM-o 5.5 can answer in a recorded voice or read a passage aloud.
Keep the audio encoder beside the text model. Put the following files in
`speech/` beside the text GGUF, or point `serve llm --voice-dir DIR` at them.

- `MiniCPM-o-5_5-tts-F16.gguf`
- `causal_hift.gguf`, `encoder.gguf`, `flow_extra.gguf`, `flow_matching.gguf`
  and `prompt_cache.gguf`
- A matching `voices/NAME.gguf` and `voices/NAME.wav` for each voice.
  Use a mono 16 kHz recording. The examples use a pair named `default`.

The server lists complete pairs at `GET /v1/audio/voices` and adds audio to
`output_modalities` at `GET /v1/models`. Speech weights load on the first
spoken turn. With no voice files, or with `--voice-dir off`, chat stays
text-only. Set `MODEL` to the model ID returned by the server.

Request a spoken answer with both modalities. The message has null
`content` and an `audio` object with an ID, base64 data, transcript and
expiry time. The server keeps no playback copy, so save the data on receipt.

```sh
curl -sS http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What makes the sky blue?"}],"modalities":["text","audio"],"audio":{"voice":"default","format":"wav"}}'
```

For streaming, set `stream` to true and choose `pcm16`. Read transcript
and data pieces from `delta.audio` by ID. Decode each data piece separately.
The last audio delta carries `expires_at`. Tools and `response_format` are
unavailable in spoken chat. Omit `modalities` or send `["text"]` for text.

To read a passage aloud, request `wav` or raw `pcm`. For server-sent events
use `stream_format` set to `sse` with `pcm`. The default transport is
`audio`. Both endpoints return 24 kHz mono signed 16-bit little-endian samples.

```sh
curl -sS http://localhost:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"input\":\"The sky is clear.\",\"voice\":\"default\",\"response_format\":\"wav\"}" \
  -o reading.wav
```

### Other model services

| Method | Path | Condition |
| --- | --- | --- |
| `POST` | `/v1/embeddings` | Not implemented (501) |
| `POST` | `/v1/audio/transcriptions` | An STT implementation is compiled and loaded |
| `POST` | `/v1/audio/speech` | A TTS implementation is compiled and loaded |
| `POST` | `/v1/images/generations` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/v1/images/edits` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/v1/videos` | A validated operator-supplied MiniMax H3 checkpoint is configured |
| `GET` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |
| `GET` | `/v1/videos/{id}/content` | The requested MiniMax H3 job completed |
| `DELETE` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |

Use `superroc serve image --model SNAPSHOT_DIR` for
[Qwen-Image-2.1](models/qwen-image-2.1/README.md). Generation accepts JSON;
editing accepts multipart PNG/JPEG references. Both return base64 PNG data
and work through llama-swap's image routes.

Qwen3-TTS serving is enabled with a dedicated model process. All three 12Hz
1.7B variants are supported; the variant is detected from the checkpoint's
`tts_model_type` and determines both the advertised model id and the request
fields that are required:

```sh
./result/bin/superroc serve --port 8080 tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

Start ASR separately with `superroc serve asr --model DIR`. Both speech
commands accept `--model`, `--context`, and `--served-model-name`, plus the
shared HTTP options. Context defaults are 4096 for TTS and 1024 per chunk
for ASR. Route separate model processes through llama-swap when one public
API URL should offer both synthesis and transcription.

| Variant | Model id | Voices | Additional required fields |
| --- | --- | --- | --- |
| CustomVoice | `qwen3-tts-12hz-1.7b-customvoice` | `talker_config.spk_id` names | `voice` |
| VoiceDesign | `qwen3-tts-12hz-1.7b-voice-design` | `voice-design` | `instructions` |
| Base | `qwen3-tts-12hz-1.7b-base` | `voice-clone` | `reference_audio`, plus `reference_text` unless `voice_clone_mode` is `speaker_embedding_only` |

`GET /v1/audio/voices` lists the advertised voices. CustomVoice exposes the
speaker names in `talker_config.spk_id`, while VoiceDesign and Base expose a
single placeholder name because their timbre comes from `instructions` or
`reference_audio` per request.

A Base checkpoint can additionally advertise operator-registered named voices,
so clients select a speaker by name instead of uploading a reference clip on
every request:

```sh
./result/bin/superroc serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav
```

`--voice NAME=PATH` is repeatable. The reference transcript comes from
`--voice-text NAME=<transcript or path>`, which is also repeatable and may
appear before or after its matching `--voice`:

```sh
./result/bin/superroc serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav \
  --voice-text "narrator_ita=Questo racconto e' cresciuto..." \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice-text narrator_eng=/persist/models/audio/clear-english-voice.txt
```

A `--voice-text` value that names an existing file is read for its contents;
anything else is used as the transcript itself. Resolution order is
`--voice-text`, then a `.txt` sidecar beside the WAV
(`clear-english-voice.txt` for the example above), and with neither the preset
falls back to `speaker_embedding_only` cloning, which needs no transcript.

`--voice-lang NAME=LANGUAGE` binds a language to a voice. It supplies the
default when a request omits `language`, so a caller naming an Italian voice
does not have to repeat it -- without this the request would fall back to the
global `english` default and synthesize the voice in the wrong language. An
explicit request `language` still wins, so a voice can be driven in another
language deliberately.

A transcript that does not match its reference audio is worse than no
transcript: synthesis runs to the `max_new_tokens` cap, so a short input can
return several minutes of unusable audio. Preset names join
`voice-clone` in `/v1/audio/voices`, and a request naming a preset must not
also send `reference_audio`, `reference_text`, or `voice_clone_mode` --- the
preset already supplies them. Presets require a Base checkpoint; CustomVoice
selects a trained embedding and VoiceDesign is driven by `instructions`, so
neither has anything to apply them to.

`POST /v1/audio/speech` accepts `model`, `input`, `voice`, `response_format`,
`speed`, `language`, `instructions`, `seed`, `max_new_tokens`, `greedy`,
`stream_format`, talker `temperature`/`top_k`/`top_p`/`repetition_penalty`, and
predictor `subtalker_dosample`/`subtalker_temperature`/`subtalker_top_k`/`subtalker_top_p`.
Base additionally accepts `reference_audio`, `reference_text`, `voice_clone_mode`.
Unknown fields are rejected. `response_format` supports buffered `wav` and
streaming `pcm`; `stream_format: "sse"` emits OpenAI audio events with base64
PCM. `speed` supports `1.0` only; input is capped at 16384 UTF-8 bytes and
`max_new_tokens` at 8192 (default 3000). Output is 24 kHz mono 16-bit PCM.

`GET /v1/audio/speech/stream` upgrades to the vLLM-Omni incremental-text
WebSocket protocol. [TTS streaming examples](models/qwen3-tts/README.md#sampling-and-streaming)
cover per-session configuration, audio events and optional sentence/clause
segmentation. Output streaming does not change model prompt construction.
HTTP/1.1 streams use chunked transfer encoding; failed generation omits the
terminal chunk so clients can detect truncated audio. SSE also reports an error
event, while WebSocket speech reports an error without `audio.done`.

Qwen3-ASR serving uses its own model process:

```sh
./result/bin/superroc serve asr \
  --model /var/llms/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/<revision>
```

`POST /v1/audio/transcriptions` accepts OpenAI-compatible multipart fields
`file`, `model`, `language`, `prompt`, `response_format`, `temperature`, and
`max_tokens`, and `stream`. The native route is deterministic (`temperature=0`)
and supports `json`, `text`, and `verbose_json`. `stream=true` with JSON emits
OpenAI transcript delta/done events. Long uploads are split within model
capacity; `max_tokens` applies per chunk. Timestamp requests are rejected.

`GET /v1/realtime?intent=transcription` upgrades to OpenAI's manual-commit
transcription WebSocket interface. [ASR streaming examples](models/qwen3-asr/README.md#streaming)
describe PCM format, append/commit/clear, event IDs and limits. WebSockets use
the same bearer authentication and connection limits as HTTP. Messages are
bounded to 4 MiB, queued input to 8 MiB/128 messages, and unconsumed output to
a five-second socket timeout. Native generation observes close/disconnect;
no per-server streaming flag or extra model is required.

The MiniMax H3 subset follows the asynchronous OpenAI-style video resource
shape and is versioned independently as `superroc.video-api.v1`. Its supported
fields, frozen presets, queue behavior, and deliberate conditioning
omissions follow the upstream model's video API.
Create requests accept both `application/json` and OpenAI-client-compatible
`multipart/form-data`; duplicate form fields, malformed boundaries, unsupported
media types, and reference-image parts fail explicitly.
H3 accepts `seconds` as a JSON number or string (including multipart), at
`512x512` or `1344x768`. Durations from 5 seconds are converted to 24-fps frames
and rounded up to the official VAE grid (`17n + 5`), within upstream's
15-second ceiling: 5 → 124 frames, 10 → 243, 14 → 345. The maximum is
`14.375` seconds (345 frames); `15` would round to 362 frames and is rejected,
as upstream does. An explicit `superroc.frames` must match the aligned duration.
The one-second/22-frame diagnostic extension remains available.
The encoder accepts at most 4,096 tokens after tokenization and normalization.
There is no 4,096-byte prompt limit. HTTP request bodies remain bounded by
`--max-request-bytes`; token-limit violations fail the asynchronous job before
prompt-encoder weights or activations are allocated.
The bounded worker retains prompt text only in volatile queued or active
request memory, persists only its SHA-256 digest, and wipes both source and
active string storage after transfer and completion. Completed MP4s are probed
for H.264/AAC codec, geometry, rates, duration, and A/V synchronization before
atomic publication.

### The `/api/*` dialect

Clients that speak the `/api/chat` dialect (newline-delimited JSON, sampling
under `options`, tool-call arguments as objects) work against the same
server with no proxy in between:

| Route | Reply |
|---|---|
| `GET /`, `HEAD /` | a line that says the server runs; needs no API key |
| `GET /api/version` | `{"version"}`; also with `HEAD` |
| `GET /api/tags` | the served model; also with `HEAD` |
| `GET /api/ps` | the served model while it is loaded and ready, else an empty list |
| `POST /api/show` | context length and capabilities (`thinking` for a model whose thinking a request can turn on and off); `NAME:latest` names the served model as `NAME` does |
| `POST /api/chat` | `messages` (text, `images`, tool calls and tool results) -> `message` lines |
| `POST /api/generate` | `prompt` (+ `system`, `images`) -> `response` lines |

Each route is a translation in front of the chat pipeline, so templates,
tools, reasoning, prompt caching and scheduling are the ones
`/v1/chat/completions` uses. A reply streams unless `"stream": false`; every
line carries `model`, `created_at` and `done`, and the last one adds
`done_reason`, `total_duration`, `prompt_eval_count` and `eval_count`.
A request without `messages`, or without a `prompt` and `images`, asks to load
the model: it is answered at once with one line without text whose
`done_reason` is `load`, also with `"keep_alive": 0`, because the server keeps
its model. `"logprobs": true` adds a `logprobs` list to the lines, one entry
for each token with `token`, `logprob` and `bytes`; `top_logprobs` (0 to 20)
adds that many likely tokens to each entry.
`options` maps `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`,
`repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`
and `num_predict` (the token limit; a negative value keeps the server's).
`format` is `"json"` or a JSON schema; `think` is `true`, `false` or an
effort word, and the other [reasoning controls](#reasoning-controls) work too.
Reasoning text arrives as `thinking`, and an assistant message sent back with
its `thinking` keeps it. Errors are
`{"error": "message"}`. Not offered: raw prompts on `/api/generate` (use
`/v1/completions`), embeddings, and model pull, push or delete.

## Internal Request Model

Text endpoints use `ChatRequest` and `SamplingConfig` at the
[backend boundary](../src/cli/serve/text_generation_backend.hpp).
Chat messages retain roles, reasoning, tool calls and image content until the
model's tokenizer and template turn them into model input. The scheduler owns
request limits, cancellation, cache accounting and completion state.

## Responses API Subset

`POST /v1/responses` accepts `model`, `input` as text or message arrays,
`instructions`, `max_output_tokens`, `stream`, `reasoning` (`effort`,
`enabled`, `max_tokens`) and the other [reasoning
controls](#reasoning-controls), `text.format`, `tools`, `tool_choice`, `parallel_tool_calls`, and the shared
sampling controls. Message content supports
`input_text` and `input_image` with an `image_url` (HTTPS or a data URL).
Image uploads accept PNG, JPEG and WebP. Base64 data URLs also accept
`image/jpg`, mixed-case media types/`base64`, and parameters such as `name=`.
Clients supply the complete conversation, including prior SuperROC `output` items
when retaining reasoning. Replay `function_call` items with their `call_id`,
then supply `function_call_output` items using the same ID. Function tools use
the flat `{type:"function",name,parameters,strict}` shape. The Responses API
also defines hosted tool types (`web_search`, `file_search`, `code_interpreter`,
`mcp`, ...) that only OpenAI can execute; they are accepted and skipped so
the function tools still reach the model. A `namespace` entry is not hosted:
it groups client-executed function tools for organization only, and its
functions are flattened into the function list. Their `function_call` items
keep the plain `name` and add the owning `namespace`, so clients can route
them. Function names that collide across namespaces or with top-level
functions are rejected. Mid-conversation `system` and `developer` message
items are accepted as in Chat Completions. Standard Responses request fields
with
no native effect are accepted and ignored so conforming clients interoperate
(for example Codex): `include`, `reasoning.summary`, `text.verbosity`,
`client_metadata` and `prompt_cache_key`.

The defaults of the API itself are accepted where they change nothing here:

| Field | Accepted | Refused |
| --- | --- | --- |
| `store` | `true` and `false`. No response is kept, and every reply says `"store": false` | |
| `truncation` | `"disabled"`: a prompt that does not fit is an error (`context_length_exceeded`) | `"auto"`: the server does not drop older items |
| `stream_options` | `{"include_obfuscation": false}` | `true`: the server adds no padding to its events |
| `background` | `false` | `true` |
| `previous_response_id`, `conversation` | `null` | any value: send the earlier items in `input` |

`top_logprobs` (0 to 20) and `include: ["message.output_text.logprobs"]` return the
log probability of every token of the answer, with that many alternatives: in
`logprobs` of the `output_text` part, and in a stream in every
`response.output_text.delta`. Either one of the two is enough; `top_logprobs: 0`, the
API's default, asks for nothing by itself. Reasoning items have
no place for them, and `NAME:team` does not return them.

Function-call output accepts either a text string or an array of `input_text`
and `input_image` parts. Images stay inside the corresponding tool result;
image-only output and interleaved text/images are supported. Historical
`custom_tool_call` items and their `custom_tool_call_output` use the same
association and output parts; the custom call's free-form `input` is retained
as literal tool-history data. This does not enable custom-tool generation.
Chat Completions also accepts `image_url` parts in `role:"tool"` content.
Existing text-string outputs keep their prompt representation. Images remain
unsupported in assistant/system/developer messages; `detail` may be `"auto"`,
`"low"`, `"high"` or `"original"` (the model's own resolution policy; NemoChonk
uses a smaller size for `"low"`), and file IDs remain unsupported. For
`input_file` see [Text files](#text-files).

Responses report `incomplete` with reason `max_output_tokens` when generation
hits its limit. Otherwise they report `completed`. `stream: true` sends typed
SSE events with consecutive `sequence_number` values: lifecycle, output items,
text/reasoning deltas and terminal status. Local reasoning is exposed as
`reasoning` items with `summary_text`; visible answers use `output_text`.
Disconnects cancel generation through the same scheduler as Chat Completions.

The official [OpenAI Python SDK](https://github.com/openai/openai-python) is
included in `nix develop`. Use the model name from `/v1/models`
(for example, `qwen` with `--served-model-name qwen`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
for event in client.responses.create(
    model="qwen", input="Hello", store=False, stream=True
):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif event.type == "response.failed":
        raise RuntimeError(event.response.error.message)
```

The other compatibility routes are deliberately limited:

| Route | Supported request | Output limit |
| --- | --- | --- |
| `/v1/completions` | Raw prompts as text or token ids, buffered or SSE completion, scoring of a given text | `max_tokens` |
| `/v1/messages` | Text, image, document (text), search result, thinking and tool blocks, optional text system instructions and custom tools; buffered or SSE | `max_tokens` |
| `/completion` | One prompt string, non-streaming completion | `n_predict` |

All four routes validate the loaded model, positive integer limits and shared
sampling controls. `/completion` rejects streaming; all reject multiple
candidates. Streamed Messages send Anthropic SSE events: `message_start`,
`content_block_start`/`content_block_delta`/`content_block_stop` for
`thinking` (`thinking_delta`), `text` (`text_delta`) and `tool_use`
(`input_json_delta`) blocks, then `message_delta` with `stop_reason` and the
complete usage, and `message_stop`. `message_start` reports zero usage because
prompt accounting is final only at the end. A failure after the headers sends
an `error` event. Responses and Messages honor the server's thinking defaults.
Messages accepts `thinking.type` (`enabled`, `adaptive` or `disabled`);
`adaptive` keeps the server's thinking default. With `enabled`,
`budget_tokens` caps the reasoning (see Reasoning controls), and the answer
follows. The effort stays the server's unless `output_config.effort`
sets it. Reasoning is returned as a `thinking` block
before the `text` block, with an empty `signature`, for every accepted
`thinking.display` (`summarized`, `omitted` or `updates`). Replay assistant
`thinking` blocks unchanged so later turns reuse the cached prompt.
`output_config.effort` (`low`, `medium`, `high`, `xhigh` or `max`) sets the
reasoning effort used while thinking is on; it never enables thinking.
`output_config.format` (`{"type":"json_schema","schema":…}`) holds the reply to a
JSON schema, with the rules of [Structured output](#structured-output): the JSON is the
text of the `text` block, and a thought before it is free. Its beta name
`output_format` is read the same way, with two differences: beside
`output_config.format` it is not read, and a schema or a model with which it cannot
be honoured does not fail the request, which is answered without it and leaves
a line in the log with the reason. Other
`output_config` members are rejected. Messages maps custom `tools`
(`input_schema`) and `tool_choice` (`auto`, `any`, `tool`, `none`, with
`disable_parallel_tool_use`) onto the Chat tool path, so framing, schema
constraints and cache reuse match Chat Completions. Calls are returned as
`tool_use` blocks with `stop_reason: "tool_use"`; replay them unchanged with
the following `tool_result` blocks. Server tools such as `web_search` are
rejected. Messages accepts `image` blocks in user turns and in `tool_result`
content, with a `base64` source (PNG, JPEG or WebP) or an HTTPS `url` source,
under the same limits and model requirements as Chat Completions images;
images in assistant turns and `file` sources are rejected.

`tool_reference` blocks in a `tool_result` (a client's search for tools) become a short
note to the model; every tool of the request stands in the prompt, also one with
`defer_loading`. `tool_addition` and `tool_removal` blocks in a system message become a
note as well, and a tool that such a block defines joins the tools of the request.

`document` blocks with a `text` or `content` source and `search_result` blocks are
read in user turns and in `tool_result` content. Their text goes into the prompt where
the block stands, with the title in front:

```text
<document>
<title>My Document</title>
<context>What the client says about it.</context>
The grass is green.
</document>
```

A `search_result` has a `<source>` line in place of `<context>`. A PDF or stored
file (`base64`, `url` or `file` source) is refused: send its text. The server
returns no citations, so `citations: {"enabled": true}` is refused as well.
`redacted_thinking` blocks in assistant turns are accepted and left out of the prompt:
only the service that wrote them can read them.
Completions routes accept `stop`;
Messages accepts `stop_sequences`. Responses has no stop-sequence field.
`POST /v1/messages/count_tokens` accepts the same text, images, system, thinking and
tool history as Messages and returns `{"input_tokens": N}` after rendering the
model's chat template. `max_tokens` is optional; `stream: true` is rejected.
The count is the `input_tokens` of the same Messages request, for every model
family, with tools and with thinking off too, and for `NAME:team` it is the
first prompt of the lead. It includes cached prompt tokens and does not
generate, prefill or change the conversation cache. Prompts may exceed the configured execution
context so clients can size them before trimming; generation still enforces
the context limit. Images use the same resizing and visual token expansion as
generation, without running the vision encoder; the matching projector must
be loaded. Models without image support reject image counts with 400.
Backends without chat counting support return 501. `/infill` still returns 501 because
suffix-conditioned infill is not implemented.

Raw Completions accepts `stream: true` and
`stream_options: {"include_usage": true}`. The final usage event reports prompt,
cached and completion token counts before the `[DONE]` sentinel. Local benchmark
clients can set `ignore_eos: true` to generate exactly `max_tokens`; context
capacity remains the hard limit. Chat Completions, Responses, Messages and
`/completion` reject `ignore_eos`: Raw Completions owns the fixed-length
contract. `GET /v1/models` reports that configured limit as `context_length` on
the loaded text model.

Raw Completions accepts `logprobs` (0 to 5, the number of alternatives per
token): the response carries `tokens`, `token_logprobs`, `top_logprobs` and
`text_offset` for the generated tokens, and a stream sends each token's entry
with the text it belongs to. A token that is not valid UTF-8 on its own is
written as `bytes:\xNN...`. With a stop sequence the lists end where the
returned text ends.

`ignore_eos` measures decode past the model's stop tokens, which speculative
backends do not accelerate: verification ends its accepted run at every EOS it
emits, so each crossing clips the draft window. Expect decode near the
autoregressive rate in that region, not the rate the same model reaches on an
ordinary continuation.

## Chat Completions Adapter

`POST /v1/chat/completions` accepts the common compatibility subset:

- `model`: may be left out; the loaded model answers. A name that is not served is refused
- `messages`: `system` and `developer` messages may appear at any position.
  Agent clients such as Codex send them mid-conversation after context
  compaction or when session settings change. Every model family keeps each
  one where it was sent, so the prompt before it does not change: the request
  that adds one reuses the earlier prompt like any other follow-up. A model
  without a developer role reads a developer message as a system message.
  Qwen3.8's own template accepts only one leading system turn. The messages
  before the first other message share that turn; each later one is written as
  a system turn of its own, as the Qwen4 template does.
  The results of parallel tool calls may come in any order: a run of `tool`
  messages is put in the order of the calls its `tool_call_id` values name. A
  run with an id that names none of those calls stays as it was sent
- `max_tokens` or `max_completion_tokens`
- `temperature`
- `top_p`
- `seed`
- `stop`: null, one string, or an array of up to 16 strings (OpenAI documents
  four). A stop string is matched in the answer only, whether the prompt or
  the model opens the reasoning: a match inside the reasoning would end the
  reply before it has any content, and the tags around it are no answer
  either. A stop string that contains such a tag (`</think>`) is matched
  everywhere. The same holds for `stop_sequences` on Messages; raw
  `/v1/completions` text has no reasoning span.
- `stream`
- `stream_options.include_usage`
- `return_progress` (see [Prompt progress](#prompt-progress))
- `continue_final_message` (boolean, default false): the model goes on with the
  text of the last message instead of beginning a reply. That message must be an
  assistant's, with text and without tool calls. The reply holds only the new
  part, so put it behind the text you sent. The prompt ends with the text as
  the model's template writes a finished message: most templates take white
  space off its ends, and its thought is closed or left out, whatever the
  request says of thinking (send the message's own thought as
  `reasoning_content`). `add_generation_prompt` changes nothing. A request is
  refused with a 400 when it also has a `response_format` or a required tool
  call, with a `:team` model, and on models that cannot do it yet:
  DeepSeek V4, Flint, Inkling 2, Ling 3, Llama, Muse Glimmer, NemoChonk,
  North and Raon 1
- `logprobs` (boolean) and `top_logprobs` (0 to 20): the log probability of each
  generated token and of the most likely alternatives. `logprobs.content` lists
  every generated token in order, reasoning tokens included, so with thinking
  on it is longer than `message.content`. A stream carries each token's entry
  in `choices[].logprobs`, beside the `delta` whose text it belongs to; the
  tokens of a tool call are listed in the non-streamed response only. With a
  stop sequence the list ends where the returned text ends: a token the stop
  sequence swallowed is not reported. A token that is not valid UTF-8 on its
  own (part of a multi-byte character) is written as U+FFFD in `token`; `bytes`
  holds its exact bytes. A request that does not ask for log probabilities does
  no extra work
- `tools` and `tool_choice` when supported. Function tools accept the nested
  Chat Completions shape and the flat Responses-style `{type,name,parameters}`
  shape. Missing or null `parameters` become `{}`. `parametersJsonSchema` is
  accepted as an alias for `parameters`. Flat definitions retain all function
  fields, including `strict`. A function name holds 1-64 printable ASCII
  characters and may use any of them except a space, `<`, `>`, `"` and `\`,
  which frame a rendered call; dotted and namespaced names such as
  `github.create_issue` are accepted. OpenAI itself documents a narrower set
  for this field, so a name outside `[A-Za-z0-9_-]` is portable to superroc but not
  to every OpenAI-compatible service. Historical names in assistant
  `tool_calls` and Responses `function_call` items are preserved verbatim,
  including Unicode and names absent from the current tools. This does not
  authorize new calls to them. History still requires a non-empty string name and
  JSON-object arguments; embedded NUL names are unsupported. Malformed history
  and invalid declarations return 400 before generation.
- shared top-k, min-p, repeat, frequency and presence sampling controls

A reply counts its prompt in `usage.prompt_tokens` and repeats the part of it
that came from the prompt cache in `usage.cached_tokens` and in
`usage.prompt_tokens_details.cached_tokens`, the field OpenAI clients read.
The Responses API reports the same two numbers as `usage.input_tokens` and
`usage.input_tokens_details.cached_tokens`. `/v1/messages` follows Anthropic:
`usage.input_tokens` counts only the new prompt and
`usage.cache_read_input_tokens` the rest. These fields come with the last
chunk of a stream when `stream_options.include_usage` is set.

Streaming objects use `chat.completion.chunk` and end with the compatibility
sentinel expected by common clients.

### Text files

A Chat Completions message may hold a part
`{"type": "file", "file": {"filename": "a.csv", "file_data": "data:text/csv;base64,..."}}`
and a Responses message or function output a part
`{"type": "input_file", "filename": "a.csv", "file_data": "..."}`. `file_data`
is base64, with or without the data URL in front. The text goes into the prompt
where the part stands, between `<document>` lines and with the file's name, as
the documents of `/v1/messages` do. Any text in UTF-8 is read: plain text,
Markdown, CSV, JSON, source code. The bytes decide, not the media type. A PDF
or another binary file is refused, and so are `file_id` and `file_url`: this
server stores and fetches no files.

### Prompts, lists and scoring a text

`prompt` on `/v1/completions` is a text, a list of token ids, or a list of up to
256 of either. Token ids are used as they are; a text gets the start token the
model's file asks for. `n` (up to 8) gives several replies to each prompt; a
`seed` goes up by one from reply to reply. `choices` follow the order of the
prompts, each with its `n` replies, and `index` counts through them. As many
run at once as the server has sessions.

`echo: true` puts the prompt in front of the reply. With `logprobs` (0 to 5) as
well, the model reads the prompt and reports its log probability for each token
of it, before temperature, penalties and `logit_bias`. The first token has
`null`, unless a start token stands in front of it. `max_tokens: 0` returns the
prompt with its numbers and nothing else, which is how evaluation tools score
an answer:

```json
{"model": "m", "prompt": "2 + 2 = 4", "max_tokens": 0, "echo": true, "logprobs": 1}
```

Score an instruction-tuned model in the form it was trained on. Gemma 4 26B is
lost in a raw text behind its start token: the same 1,100 tokens of prose cost
6.0 nats a token raw and 2.97 as the answer in a model turn, and it does not copy
a text that is repeated twelve times (3.6 nats a token), which it does without
error in a turn. A second implementation of the model gives the same numbers.
Where a model is that undecided, the rounding of a pass moves a single number a
lot: two ways of reading the raw text differ by 0.33 nats a token on average,
those in the turn by 0.05, at the same total. Gemma 4 31B copies the raw text.

Reading for the numbers is slower than an ordinary prompt, as every token needs
a row of its own from the model. The numbers of the last 65,536 tokens read are
kept, so a second answer to the same question, or the next question behind the
same examples, only reads what is new; `cache_prompt: false` reads all of it
again. `best_of` may be 1 or the same as `n`. `stream` and `return_progress`
work with one prompt, `n` 1 and no `echo`; any other combination is refused.

### How often a stream sends

A stream carries one message per token. One step of the model often gives
several tokens at once, above all with a drafter; their messages leave in one
network write. `stream_interval` on Chat Completions, Completions, Responses
and Messages, or `--stream-interval` for the whole server, joins the text of
several tokens into one message:

- `"token"` (default): one message per token;
- `"step"`: one message for all tokens of a step;
- a whole number N: one message for every N tokens, and one for the rest;
- `"end"`: one message for the whole reply. The stream stays a normal event
  stream, with keepalives while the model works.

Text, reasoning and tool calls stay messages of their own, in the order the
model wrote them, and the reply is the same in every mode. A request with log
probabilities always gets one message per token. A bad value is refused with
400 `invalid_stream_interval`.

Use `"step"` when many small messages cost a gateway or a client time. A tool
that counts messages as tokens reports too low a speed with anything but
`"token"`; read `usage` or `timings` instead.

### Prompt progress

Streaming `/v1/chat/completions`, `/v1/completions` and `/v1/responses` requests accept
llama-server's `return_progress: true`. Before the first token, the stream
carries chunks with an empty delta (Chat) or empty text (Completions) and a
top-level `prompt_progress` object:

```json
{"prompt_progress": {"total": 4096, "cache": 1024, "processed": 2048, "time_ms": 850}}
```

`processed` includes cached tokens; a full cache hit reports `processed == total`.
`time_ms` measures prompt-processing wall time. Updates follow prefill chunks;
a slow client receives only the newest pending update. Responses uses
`response.in_progress` events. Omitted, false or null disables progress;
other non-boolean values return 400. Buffered requests ignore the flag.
Disabled progress adds no progress queue updates or consumer wakeups.

The adapter must not implement a second inference path. It converts messages
into the same prompt and sampling structures used by `/v1/responses`.

Frequency and presence penalties count every committed token generated in the
current request, excluding its prompt. Repetition penalties use `repeat_last_n`
and may include prompt tokens. Setting that window to zero disables only the
repetition penalty. Speculative rejection discards tentative counts; seeded
sampling replay retains independent request histories.

API ranges: temperature `[0, 2]`, top-p/min-p `[0, 1]`, frequency/presence
penalties `[-2, 2]`. Top-p zero keeps the highest-probability token (or
`min_keep` tokens). Setting temperature to zero retains configured penalties;
omitted controls keep their model/CLI defaults.

Tool calls are emitted only for declared functions when `tool_choice` allows
calling tools. With `auto`, ordinary text and reasoning remain allowed; once a
call starts, decoding constrains its name and argument format. As in llama.cpp,
a DeepSeek call block ends the output: parallel calls share one block, and no
text follows it. Other DeepSeek output, including client call markup written in
place of a native call, is returned as content. Non-strict tools
keep optional arguments optional. Open nested objects retain native syntax and
declared requirements/types, including nested fields; unsupported schema
keywords remain guidance. Unsupported property-admitting rules, including
conditional branches, leave those objects open without discarding declared
requirements. Union and untyped arguments keep the native syntax, as in
llama.cpp: when the union admits strings the value is raw text, and its typed
alternatives (such as `null` or an object) are tried before the string, so Qwen
cannot return the literal string `"null"` for a string/null union.
A model with a native call syntax (Qwen, DeepSeek) never switches to a JSON
envelope, whatever the schema, strict flag or tool choice: as in llama.cpp
`common/parsers/qwen3-coder.cpp` and `deepseek.cpp`, every call uses the chat
template's syntax and no instruction is added to the prompt. Native tags enforce
what they can carry. A string parameter whose `pattern` cannot be enforced is
raw text; other values follow the supported parts of their schema, or any JSON
value of their types when nothing can be enforced. Qwen tags carry no type, so
Qwen generates declared parameters only; DeepSeek's `string` flag also carries
wildcard fields. A Qwen text value ends where the parser ends it: on lines of
its own at a `</parameter>` that stands on a line of its own, or that
`</function>` or `<parameter=` follows, with or without one line break between
them; on the line of its opening tag at the first `</parameter>`. Any other
`</parameter>` in a value on lines of its own is text, as in code. A value that
must contain the native closing delimiter cannot be written natively. Only
runners without a native syntax use the JSON envelope.
Historical calls render typed argument values with the chat template's
`tojson` spelling (`", "` and `": "` separators, raw UTF-8), as llama.cpp's
Jinja runtime does. Cache reuse requires identical tokens; normalizing an
assistant's formatting can require replaying that suffix.
Constrained JSON keys follow schema order, with additional
keys last. Only the arguments of an Inkling 2 call stand in alphabetical order,
as its prompt shows them. Impossible strict schemas are rejected before generation.
`tool_choice: "required"` and named choices constrain decoding to a declared
call, with the same argument syntax as `auto`. Where
the backend cannot constrain sampling, an unmet `required` choice still returns
`tool_choice_unsatisfied` (HTTP 502, or an SSE error after streaming starts).
Stops and token limits terminate normally. Responses streams may retain a partial
call with `status: "incomplete"`; clients must execute only completed calls.
With no tools or `tool_choice:"none"`, tool markers are ordinary text and do
not interrupt reasoning or delay streaming.

Stop sequences match accepted output bytes, including tool markup,
before streaming or response parsing. A match inside an unfinished reasoning
span does not stop the reply; `stop` behaves as described above. Partial prefixes are buffered;
matched sequences and subsequent text are excluded. OpenAI reports
`finish_reason: "stop"`; Messages reports `stop_reason: "stop_sequence"` and
the matched `stop_sequence`. EOS and length limits flush unmatched prefixes.
Interrupted tool calls are omitted; complete preceding calls are retained.
Usage includes the token completing the match. Each request has independent
matching state, including speculative batches; caches retain only correctly
labelled executed model state. Stops must be nonempty, at most 4 KiB each and
16 KiB combined. Messages allows up to 64 sequences.

Nullable Chat Completions defaults retain server settings, including sampling
and token limits. `logprobs: false`,
`response_format: {"type":"text"}` and `modalities: ["text"]` are accepted.
Every text endpoint accepts and ignores the extra sampler fields some clients
send (`mirostat*`, `typical_p`, `tfs_z`, `dynatemp_*`, `top_n_sigma`, `xtc_*`,
`dry_*`) when they are null or off: `mirostat`, `dynatemp_range`,
`top_n_sigma` and `xtc_probability` <= 0, `typical_p` and `tfs_z` >= 1,
`dry_multiplier` 0. A value that turns one on returns `unsupported_sampling`.
Audio output remains unsupported and returns an explicit error.

`logit_bias` works on every text endpoint: an object of token ids as strings,
each with a number from -100 to 100 that is added to the token's logit before
penalties, temperature and the other filters (`{"464": -100}` keeps a token
out, `100` leaves nearly nothing beside it). `/tokenize` gives the ids of a
text; a word often has several, with and without a space in front. It also
holds at temperature 0, for words a drafter proposed, beside a JSON schema or
tools, and in the `logprobs` of the reply. The end that a thinking budget
forces is not moved by it. A positive value costs speed, because each step
then reads the whole row of the model's output on the host; values below 0 do
so only in the steps where such a token would have won. A key that is not a
token id of the model, or a number outside the range, is refused.

### Calls written as text

Some clients declare `tools` and also describe a text form of the call in their
prompt, for example "reply with one JSON object `{"tool": ..., ...}`". A model
that thinks first tends to follow the prompt: it writes that object into its
answer, the client gets no `tool_calls`, and program code inside the object is
often not valid JSON.

`SUPERROC_TEXT_CALLS=1` (Gemma 4, off by default) turns such a text into a real
call while it is written. The server holds the first words of an answer back
until they are clear, a few tokens. When they open an object whose first key is
`tool`, `name`, `function`, `action` or `tool_name` and whose value is a
declared tool (also in a fenced block), it takes them back and lets the model go
on behind the opening of a call of its own form; the log line is
`event=text_call_opened`. Anything else is sent unchanged. It applies to chat
requests with `tools` and automatic `tool_choice`, not with `response_format`,
`logprobs` or a DFlash2 drafter, and only on Gemma 4 with its MTP drafter. A
user who asks to *see* such an object as an example gets the call instead, which
is why it has to be asked for.

### Structured output

Chat Completions accepts `response_format: {"type":"json_object"}` or
`{"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":…}}`.
Responses uses `text: {"format":{"type":"json_schema","name":"Reply","strict":true,"schema":…}}`,
Messages `output_config: {"format":{"type":"json_schema","schema":…}}`.
The official SDK supports typed parsing and streaming through
`client.chat.completions.parse/stream(response_format=Model)` and
`client.responses.parse/stream(text_format=Model)`.

Constraints apply before target sampling in AR, DFlash2, MTP and DSpark, including
streaming, images and concurrent requests. Reasoning stays separate from JSON
and counts toward the output budget. The schema stands in the prompt too, behind
the system message, so a field's `description` tells the model what belongs in it
(a unit, the meaning of an enum's values). Changing the schema changes the cache
prefix.
A model that [always thinks](#reasoning-controls) does so before the JSON too. Where such a
request names a length (`max_tokens`) and no limit for the thought, half of the reply stays
for the JSON. NemoChonk is the exception: with a format it never thinks first, and the header
says `applied=off`; asked to think, or with tools in the request, it refuses the format.
Gemma 4 thinks in its `<|channel>thought ... <channel|>` channel: the schema
holds the reply from the first token when thinking is off, and from behind
`<channel|>` when it is on. Its tool calls stay free text and are parsed after
generation as ever, so a request that offers tools beside the format is held to
the schema alone.

Every schema and tool grammar uses one token vocabulary per loaded model.
SuperROC prepares it automatically while the model loads, before readiness, and
every constrained request reuses it. This moves a one-time CPU cost from the
first constrained request to startup (Flash-Next: 248,320 tokens, about 30 ms).
The vocabulary stays resident even if no request is constrained. The startup
line `event=structured_output_prepared` reports `vocabulary_tokens`, `prepare_ms`
and `rss_delta_kib`. Runners without structured output skip preparation and
retain ordinary text serving; vocabulary build errors still fail startup.
Grammars and their masks are unchanged.

Text that a schema or a tool grammar fixes (property names, punctuation, the only
enum value left, the tags of a tool call) joins the draft: after the drafter's own
tokens, or alone where the model has no drafter. Qwen4 and Flash-Next also verify such
tokens without asking the draft head when there are as many as the head would draft, or
four (`SUPERROC_GRAMMAR_ALONE=0`: always ask it). The model still verifies every token,
so replies stay those of plain decoding, and a sampled reply keeps its distribution.
JSON whitespace is a choice; the proposal follows the style of the reply so far. The end
of a text parameter in a tool call is a guess, made at a `</` in it (in a value on lines of
its own, only where a line starts with that), and no longer after the value has closed a tag
of its own there, as an HTML file does.
Timings count this text in `draft_n` and `draft_n_accepted`, and separately as
`grammar_n` and `grammar_n_accepted`. `SUPERROC_GRAMMAR_DRAFT=0` switches it off.

This covers the Qwen, KAT-Coder, Flint, Muse Glimmer, Inkling 2 and LFM2.5 models. Ling 3,
NemoChonk, Raon 1, Gemma 4 and DeepSeek V4 Flash write such text token by token as before,
and so does MiniCPM5 without a drafter. Without a drafter, and on Qwen4 and Flash-Next, it
works while one request is generating, not while several do. So on Qwen4 and Flash-Next a
request with a temperature and a `seed` goes without it whenever the server takes more than
one request at a time (`-j`): its reply does not depend on who else is writing.

For each place in a call the server works out once which tokens may come next, a few milliseconds each, and keeps the last
16 of these masks for a set of tools. One call passes ten to twenty places, so the next call works most of them out again.
`SUPERROC_GRAMMAR_MASKS=128` keeps more (16 to 512). A mask takes one byte per token of the vocabulary, and the server
holds the masks of up to four sets of tools.

A greedy reply takes the model's best token as it is when the grammar admits it: the
masked choice would be the same, so no mask is built for it. In a pass that verifies a
draft, the rows of such tokens are not copied to the host either.
`SUPERROC_JSON_ARGMAX=0` builds a mask for every token of a schema reply.

`</think>` ends reasoning before constrained JSON. Native tools also accept an
unquoted function header as the boundary when the model omits `</think>`.
Bare marker mentions and quoted examples remain reasoning; markers inside
arguments remain data. Buffered and streamed Chat Completions and Responses
use the same boundaries.

Parse the returned content: leading whitespace is valid JSON, and stops or token
limits can leave it incomplete. `finish_reason: "stop"` includes matched stop
sequences and does not guarantee complete JSON. Token limits return `"length"`
in Chat or `status: "incomplete"` with reason `max_output_tokens` in Responses.

Supported: objects, arrays, nullable types, `enum`/`const`, `anyOf`, recursive local
`$ref`/`$defs`, numeric bounds/`multipleOf`, string patterns/lengths/formats and
array length bounds. Formats include date/time, duration, email, hostname,
IP addresses and UUID.
Annotation keywords (`title`, `description`, `$schema`, `$comment`,
`default`, `examples`, `deprecated`, `readOnly`, `writeOnly`) are accepted and
do not constrain the reply; `title`, `description`, `$schema` and `$comment` must
be strings.

The root must resolve to an object. As in llama.cpp, an object that declares
`properties` admits no other keys unless `additionalProperties` is `true` or a
schema for their values; extra keys then follow the declared properties. An
object without `properties` admits any keys unless `additionalProperties` is
`false`. Strict schemas require every property (use null for optional values).
Tool parameter schemas keep their separate rules below.
Unsupported keywords, external references and unusable cycles are rejected.
Schemas are limited to 2 MiB, 5,000 properties, 1,000 enum values and 120,000
characters in names and enum/const strings. Patterns use ECMA-262 Unicode
semantics; lookbehind, backreferences, inline flags and unbounded repetition
of assertions are unsupported. All patterns of a request together may take
about a second to compile: a date, an address or a file name takes a
millisecond, repetitions inside repetitions (`(a{1,100}){1,100}`) take the
whole of it and count as unsupported. A schema that leaves too many alternatives open
at one place of the reply (dozens of `anyOf` strings that differ only in their
patterns and lengths) ends its request with HTTP 400 `schema_too_complex`, or
with that error in the stream when the reply has begun: every other request
waits while the next tokens are looked up. A choice of 900 words needs a
seventh of what is allowed.

Function `strict:true` constrains tool arguments independently of the response
schema. Chat Completions and Responses preserve the supplied parameter schema
when `strict` is omitted, `null` or `false`, matching llama.cpp's schema
handling. Optional fields stay optional; SuperROC does not add them to `required`
or force the model to invent default values. To require every field, list them
in `required` and use `strict:true` with a closed object schema.
With `tool_choice: "auto"`, the model may call a tool or give a final answer;
the response schema constrains the latter. Use `"none"` for JSON answers only,
`"required"` to force a call, or select a named function.
With `"auto"`, a complete call whose name is not among the offered tools is
reported like any other: answer it with an error and the model can correct
itself.
`"required"` and a named function constrain decoding regardless of tool
strictness. With `parallel_tool_calls: false` (Messages:
`disable_parallel_tool_use: true`) or a named function the reply ends with its
first complete call, for every model and both transports: `finish_reason` is
`tool_calls`, and neither text nor a second call follows. The model stops there:
`usage` ends with the call, and the next turn continues from it. Only where the
model wrote the call in a quotation that is still open, or named another call in
front of it, may it write on, because what follows can make the call a part of
the text; a second call is then left out and `usage` still counts it. LFM2 writes
several calls in one list: the reply ends behind the list, the calls after the
first are left out, and `usage` counts them. Interrupted calls are omitted.

References: [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[function calling](https://developers.openai.com/api/docs/guides/function-calling),
[structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs),
[JSON Schema patterns](https://json-schema.org/draft/2020-12/json-schema-validation#name-pattern)
and [llama.cpp grammar sampling](https://github.com/ggml-org/llama.cpp/blob/68d9053afd4f4d0752ced6187585f862355a40be/common/sampling.cpp).
Verify with `tests/functional/openai_sdk.py --suite tools`,
`--suite structured` or `--suite structured-limits`
(add `--vision` for an image-capable server).

## Model Discovery

`GET /v1/models` lists the configured text model and ready audio/video
services. Entries provide `id`, `object`, `created` and `owned_by`; the text
entry also provides `context_length` and `architecture.input_modalities`: `["text"]`
for text-only serving or `["text", "image"]` when a vision encoder is loaded.
Image support reflects the loaded projector, not the model name; launching a
vision-capable model without its projector advertises text only. Audio/video
entries describe their capability. Send the returned model ID in requests.
Text requests naming another model return 404.

## Errors

Return an OpenAI-style error object:

```json
{
  "error": {
    "message": "request field 'audio' is not implemented",
    "type": "invalid_request_error",
    "code": "unsupported_field"
  }
}
```

`/v1/messages` and `/v1/messages/count_tokens` return the Anthropic shape
instead, including generation failures (queue full, backend error) and device
loss:

```json
{
  "type": "error",
  "error": {
    "type": "invalid_request_error",
    "message": "'messages' must contain text, image, thinking, tool_use or tool_result blocks",
    "code": "invalid_request"
  }
}
```

Use appropriate HTTP status codes:

- `400` invalid request or unsupported field
- `401` missing or invalid configured bearer token
- `404` unknown model or endpoint object
- `409` incompatible session state
- `413` request or prompt too large
- `429` admission queue full or rate limit exceeded
- `499` client cancellation (`request_cancelled`): the recorded internal
  cancellation, and a buffered generation cancelled before it finished
- `500` internal failure
- `503` model or backend unavailable, no memory left for this request
  (`out_of_memory`; the server goes on, and a request that fits is answered), or
  GPU context lost (`device_lost`)

Generation stops at the request budget or context capacity and reports a
length finish reason when either limit is reached.

## Authentication and Exposure

The server binds to `127.0.0.1` by default. Set `--api-key` to require:

```text
Authorization: Bearer <local-token>
```

`--api-key-file <PATH>` reads the key from the first line of PATH (surrounding
whitespace trimmed, later lines ignored); it is mutually exclusive with
`--api-key`; an unreadable file or an empty first line is a startup error
(exit status 2); the key never appears on the command line or in the logs (the
debug options line reports `api_key=set-from-file`).

Authentication covers every route, including metrics, audio, and video, except the
probes `GET /health`, `GET /ready` (with their aliases) and `GET /`. The key is checked
before the body of a request is read: without it the answer 401 comes at once.
CORS preflight (`OPTIONS`) does not require credentials. Select the listen
address with `--host`; it must be a numeric IPv4 or IPv6 address, not a host
name. `--host ::` is dual-stack: it accepts IPv6 clients and IPv4 clients, and
an IPv4 client keeps its IPv4 address as its client ID. `--host ::1` accepts
only IPv6 loopback clients. TLS termination belongs in a reverse proxy.

Request bodies, prompts, generated text and credentials are not logged.

Tool definitions and generated tool calls are treated as data. `superroc`
never executes tools, shell commands, URLs, or generated code.

No CORS headers are sent unless `--cors-origin ORIGIN` is given; then
responses allow that one origin (or any origin with `--cors-origin '*'`), and
the preflight answer allows the headers that the browser asks for.

A server with work on every connection answers new clients with 503
`overloaded`. `/health`, `/ready` and `/metrics` still answer then, so a
supervisor does not take a busy server for a dead one.

Inference and metrics share the same listener and API key.

If a reverse proxy, a tunnel or a web page under a name of its own stands in front of a
server that listens on `127.0.0.1` or `::1` without a key, start the server with
`--allowed-hosts NAME` (several names separated by commas, for example
`--allowed-hosts chat.example.com`); otherwise it answers 403 with the name to add. Without
that flag such a server refuses every request, health and metrics included, that carries
the `Origin` of an `http://` or `https://` page of another site or a `Host` that is a
foreign name, because any page open in a browser on this machine can send requests to
localhost. Let in without the flag are requests without an `Origin` (programs, SDKs,
`curl`), desktop programs (`Origin: null` or a scheme of their own), pages from
`localhost`, `*.localhost`, `127.*` and `[::1]` on any port, the page named by
`--cors-origin`, and a `Host` that is an IP address. The check is off with an API key, at
any other listen address (a container that is started with `-i 0.0.0.0`, too), with
`--cors-origin '*'` and with `--allowed-hosts '*'`. The log says at the start when it is on.

Internal failures reach the client as fixed messages ("internal server
error", "generation failed"); the cause is written to the server log only.

The prompt cache is shared by every client of one server and model. A
client that sends a prompt whose start matches an earlier prompt sees it in
`cached_tokens` (and in a faster first token), so it can tell that another
client sent that start before. The cache never returns another client's
text. If clients must not learn about each other's prompts, give each of
them its own server.

`superroc eval` and `tools/serving/superroc-serving-bench.py` send `OPENAI_API_KEY`
as the bearer credential when it is set.

## Lifecycle and limits

A prompt that is longer than the context is refused with status 400, the code
`context_length_exceeded` and the message `prompt is too long: N tokens > M
maximum`. Coding programs know these words and shorten the conversation.

Qwen and NemoChonk image inputs have no fixed image-count cap. Their expanded tokens must fit
the model context; image-byte, pixel, request-body and read-time budgets still
apply to the submitted history, including base64 images. A JPEG that is stored in
several passes (progressive) may read 134 million blocks of 8 x 8 values, all passes
together: ten times what an ordinary one of 67 megapixels needs. Above that, and at the
first damage in a JPEG, the request fails with status 400.

The HTTP transport bounds connection count and request-body size. The head of a request
has to arrive within 30 seconds. A body may take that long and one second more for every
64 KiB received so far, so a client that sends nothing is dropped after 30 seconds,
however large a body it has announced. While all connections are in use, further
clients get status 503 at once; if 32 of them wait for that answer, the next are closed
without one. The scheduler
bounds admission and output buffering and propagates client cancellation to
model runners. An in-flight GPU operation may finish before its request retires.
See [CLI.md](CLI.md) for supported configuration flags.

Admission groups text requests by the socket peer's IP address across chat and
compatibility endpoints. Caller-provided identity headers do not affect quotas;
clients behind the same proxy or NAT share a peer quota.

Cancellation retains the last successfully executed conversation frontier and
the immutable prompt snapshot. It does not execute a selected but unfinished
token to populate the cache. A failed model operation invalidates its mutable
state; the prompt snapshot remains available for safe replay. Image identity,
positions and speculative state participate in restoration and cache isolation.

`GET /health` reports process liveness. `GET /ready` returns 503 until a model
service is ready, then reports `status` and the active model. Both read the
recorded device state without performing GPU work on each poll. HTTP model replacement and persistent Responses
conversations are not implemented.

While `superroc serve llm` loads its model and walks the disk cache tier, the port
already answers every request, `/health` included, with 503
`{"error":{"message":"Loading model","type":"unavailable_error","code":"loading"}}`
and `Retry-After: 1`, as llama-server does. A refused connection therefore
means the process is not running; supervisors such as llama-swap, which treat
only a 200 health check as ready, keep waiting until the model is loaded. If
the address cannot be bound early, the port stays closed until the load ends.

A GPU reset (for example `amdgpu` recovering from a MES hang) permanently
invalidates the process's HIP context. The text scheduler checks it after five
seconds of continuous idle time, then every five seconds while idle. The probe
uses a preallocated four-byte buffer and private stream. Submission and polling
never wait for completion; an outstanding probe is reused. Arriving requests
interrupt the idle wait and execute without waiting for that probe. Active
inference performs no periodic device checks.

After a generation failure the scheduler also runs a bounded device probe
(at most 5 s), before invalidating request state.
Only a hard HIP error from the probe
marks the device lost. A probe still pending after 5 s may be queued behind
long kernels, so it logs `event=device_probe_timeout` and counts as usable. A
usable device leaves the original failure unchanged. A lost device logs
`event=device_lost remedy=restart reason=<driver error>` once and makes the
loss permanent for the process:

- the failing request reports `device_lost`: a 503 with
  `GPU context lost; restart required` and no `Retry-After` before the
  response starts, or the same code in the stream's terminal error event
  after it started. `/v1/responses` streams end with `response.failed`
  carrying the Responses `server_error` code, since that code enum is closed;
  the message names the device loss;
- `/health`, `/ready` and their aliases return 503 with
  `{"status":"device_lost","error":{...,"code":"device_lost"}}`;
- every text-backend `POST` route, including unimplemented stubs that would
  otherwise answer 501, returns 503 `device_lost` without reaching the device;
- `superroc serve` logs `event=device_lost_shutdown`, runs the `SIGTERM` shutdown
  and exits with status 75 (`EX_TEMPFAIL`), also when an external `SIGTERM`
  stops it after the loss. Teardown can block on the dead device, so the
  process exits with status 75 after 10 s regardless.

A device call that never returns is a different failure: nothing fails, so
nothing is probed, and the server keeps answering `/health` and sending stream
heartbeats while generation has stopped. `--stall-timeout-ms MS` bounds that.
Progress means a request being admitted, a work unit starting (a slice of image
encoding is one), a pending checkpoint capture completing or the idle wait
returning. When the scheduler has work but none of those happens for `MS`, it
logs
`event=device_lost remedy=restart reason=scheduler made no progress for <MS> ms`
and follows the lost-device path above, including the exit with status 75 and
the `superroc_device_lost_total` increment. This covers a hang on the scheduler
thread, in a capture the scheduler is waiting for, and in the idle device
probe. Detection takes between `MS` and about 1.5 times `MS`. Requests already
in flight end when the process exits. The default, 0, disables the check;
other values must be at least 60000, because a deep checkpoint capture or a
post-failure device probe can legitimately hold progress for tens of seconds.
An idle server and a queued request never count as stalled. While any other
request is still progressing, a hung capture is not reported; it is once
nothing else can run. A disk-cache write that never completes is not detected
while generation continues.

Text streams defer HTTP headers until the scheduler admits the request and
starts its prompt, or until the request has waited five seconds in the queue,
whichever comes first. Chat's initial role and Responses lifecycle events are
sent with them. Failures before that point return a JSON error with an
appropriate 5xx status (400 for a schema that is too complex); missing memory
is 503 `out_of_memory`, device loss 503 `device_lost`. Later failures, even
before the first token, use terminal SSE errors. Heartbeats begin once headers
commit, so long prefills and queue waits keep sending bytes. Explicit
`return_progress: true` sends headers immediately and adds live prefill
progress.

The heartbeat is sent after 15 seconds without output. On Chat Completions it
is a chunk with an empty `delta`, and on Completions a chunk with empty `text`;
other streams use an SSE comment (`: ping`). An empty chunk is not a token: a
client that times the first token should wait for the first chunk that carries
content, or read `timings.prompt_ms` from the final chunk, which is the time
the prompt took.

`/metrics` exposes `superroc_device_lost_total`, incremented once per confirmed
context loss, including idle detection. It stays unchanged for recoverable
errors and pending probes. The counter resets when the process restarts; the
fatal loss log and supervisor exit status remain useful when a metrics scrape
misses the brief period before exit.

`superroc diagnose` inspects system availability in a separate process. It cannot
validate the serving process's existing HIP context; use the serving health
endpoints and a supervisor restart policy for this failure mode.

The listener observes the sticky loss independently of response writes, so
a blocked streaming client cannot delay arming that watchdog. Failed resident
requests retain their state and snapshot workers until process exit, avoiding
HIP resets, frees and transfer joins on the lost context. The watchdog is armed
before logging or shutdown; the fatal exit bypasses model destructors and log
flushing. The operating system reclaims those resources.

Run the server under a supervisor that restarts on failure, such as systemd
`Restart=on-failure` or a container `restart: always`/`on-failure` policy;
a restart is the only recovery.

## Metrics

`/metrics` exposes total prompt/generated tokens and the latest prompt/decode
speeds. The token counters advance as each prefill chunk and generated token
executes, so their rates show live throughput; prompt tokens exclude cache
hits. `llamacpp:requests_processing` counts admitted requests, including cache
preparation and cleanup; `llamacpp:requests_deferred` counts requests waiting
for a session. The speed gauges retain the latest nonzero request rates.
When the scheduler finishes or cancels a request, whether or not the client
reads the result, it adds the request's cached prompt tokens
(`llamacpp:prompt_tokens_cached_total`), prefill and decode seconds
(`llamacpp:prompt_seconds_total`, `llamacpp:tokens_predicted_seconds_total`),
speculative verification rounds (`llamacpp:spec_decode_num_drafts_total`),
proposed and accepted draft tokens
(`llamacpp:spec_decode_num_draft_tokens_total`,
`llamacpp:spec_decode_num_accepted_tokens_total`), proposed and accepted
prompt-lookup copies (`superroc_spec_lookup_tokens_total`,
`superroc_spec_lookup_accepted_tokens_total`), and raises
`llamacpp:n_tokens_max` to its prompt plus generated tokens. A request counts
even if the client disconnects before reading it; requests that fail in the
scheduler, such as on a deadline or a runner error, add none of these.
`llamacpp:kv_cache_usage_ratio` is the in-flight prompt and generated tokens
over sessions times context; retained cache entries are not counted.
`Server-Timing`, generation `timings`, and Chat Completions `usage.superroc`
provide request-level measurements.

`GET /slots` (alias `/v1/slots`) lists one llama-server slot per `--sessions`
entry. A session is processing from admission, including cache preparation,
until the request ends, so the processing slots match
`llamacpp:requests_processing`; queued requests do not appear.
`id_task` is the request id, or -1 when idle. `n_prompt_tokens` is the whole
prompt, `n_prompt_tokens_cache` the tokens restored from cache, and
`n_prompt_tokens_processed` the uncached tokens prefilled so far, as in
`timings.prompt_n`. `next_token[0].n_decoded` counts generated tokens and
`n_remain` the remaining token budget. Idle slots report zero counts and
`n_remain` -1. `task_id` and `state` (0 idle, 1 processing) remain for older
clients; `prompt` is always empty.
Slots and metrics are separate snapshots; requests can advance between polls.

`GET /props` reports what a text server runs, in llama-server's shape, so
llama-server tooling can record which model, build and settings answered it.
`?model=` is accepted and not required. `model_alias` is the served model
name, `model_path` is `--model`, `build_info`
the version and revision `superroc --version` prints, `total_slots` the
`--sessions` count, `default_generation_settings.n_ctx` the per-session context
and `default_generation_settings.params` the sampling a request without
sampling fields gets, with `n_predict` and `max_tokens` -1 when no default
limit is set. `modalities.vision` is true only when a vision encoder
loaded. `chat_template_caps.reasoning_effort_levels` lists the
`reasoning_effort` values that change what the loaded model is told, weakest
first, for example `["low", "medium", "xhigh"]` for Qwen3.8; the other accepted
values are mapped onto these. `chat_template_caps` is absent for a model that
only switches thinking on and off.
Fields the server cannot report are omitted rather than sent as zero.
`recipe` is the applied [recipe](recipes.md): the variables, files and flags
a recipe file set and the variables it named that this build does not read,
and under `family` the built-in switches set for the model's family, with
tier `held` when they were held back for an unchecked storage layout (an empty
object with `--recipe off`). `environment` reports the GPU architecture, the
ROCm version, the kernel and whether the KFD compute-wave save/restore sizes
check out. `support` lists the request fields the Chat Completions and
Completions endpoints accept. `canonical_cache` is true when the server runs
with `SUPERROC_CANONICAL_CACHE=1`; the request log then carries
`canonical=1`. It reports the switch, not whether the loaded model family is
covered ([the cache guide](KV-CACHE.md#the-same-reply-for-the-same-history)
lists those).

Streaming terminal chunks always include llama.cpp-compatible `timings`, even
without `stream_options.include_usage`. `prompt_n` counts newly processed
tokens; `cache_n` counts reused tokens. llama-swap uses these fields on every
turn. SuperROC-specific details stay in `usage.superroc`.

Not implemented: retained-cache KV metrics, a validated administrative
reload/drain interface, and in-process recovery after a device reset or
suspend/resume.

## Troubleshooting logs

Server lifecycle and request logs go to stderr. Each request gets an
`X-Request-ID` response header matching its `request=rN` log entries. Inference
requests log receipt and completion; streaming completion is logged after the
stream ends. Successful health/metrics and video-status polls are quiet at the
default level.

Set verbosity with `--log-level <error|warn|info|debug>` (default `info`);
`-v`/`--verbose` is shorthand for `--log-level=debug` and cannot combine with
the canonical spelling — passing both is a usage error rather than a precedence
to guess at. Each tier is a threshold, not only an addition:
`--log-level error` shows ERROR lines alone, so a 5xx response or stream
failure still logs while a 4xx refusal, which logs at WARN (a 429 admission
refusal included), is filtered out.

The threshold also covers the lifecycle lines. `event=listening` (the bound
address, auth mode and connection limits), `event=shutdown_requested` (the
signal that asked for a stop) and `event=shutdown_finishing` are INFO-tier, so `--log-level=warn` and
`--log-level=error` start and stop with no output at all. Keep the default
`info` for systemd units and CI that read the startup banner, or confirm boot
with `GET /health` or `GET /ready`.

The `debug` tier adds:

- the resolved server options as `event=options` before the model opens, with
  `api_key=set` rather than the key. This line and the `event=listening` banner
  are separate on purpose: the banner only appears once the model has loaded and
  the listener is accepting, so a load that fails or hangs leaves
  `event=options` as the sole record of what was asked for;
- completion logs for the polls that are quiet by default, and `event=received`
  for GET requests;
- scheduler decisions: `event=admitted` with the pending queue depth and the
  per-client depth the request joined, `event=admission_refused` naming the limit
  that rejected it and the client, and `event=backpressure` once per stream
  naming which output budget refused a token (`request_buffer` or
  `total_buffer`) with the byte counts;
- cache candidate detail behind the summarised lines: `event=candidate_skip`
  gives the entry index, its token length and the first guard that failed
  (`unavailable`, `input_identity`, `stable_prefix_boundary` or
  `token_prefix`), and `event=capture_evicts` names the checkpoint a capture is
  about to overwrite. A request that finds every slot busy emits its skip
  records once, so a long wait does not repeat them on every 10ms poll.

Loader phases stay at INFO: the weight-mapping and session-preallocation work is
HIP-only code, so deeper sub-phases there need a GPU build to verify and are not
part of this tier. The imported DeepSeek V4 Flash runtime logs through the same
threshold rather than writing to stderr directly, so its informational startup
lines (the ROCm model-cache and managed-KV lines, DSpark attachment, the shared
batch workspace) are suppressed by `--log-level=warn`/`error` too.

Prompt text, message bodies and API keys stay unlogged at every level, and debug
lines use the same escaping and redaction as the rest of the log. Only the
opt-in [content trace](#content-trace), a separate file, records content. Client
identity is the exception: scheduler admission lines name a client by the peer
address of its socket (`client_id=127.0.0.1` on the default loopback bind), so a
public `--host` writes client IP addresses into the debug tier.

Pass `--log-progress` to `superroc serve llm` to log each prefill chunk, each
50-token decode boundary, and the final decode remainder. Each line includes the
request ID, completed and total tokens, percentage, current speed and average
speed. Speculative requests also include accepted and proposed drafts. Progress
lines are INFO-tier: `--log-level=warn` or `--log-level=error` would discard
them, so the server rejects that combination at startup instead of ignoring the
flag.

### Content trace

Some failures only show in the content itself, such as tool-call markup leaking
into `content` or a history that the template renders differently. For those,
start `superroc serve llm` with `--trace <PATH>`. The server appends one JSON
object per line to `PATH` and logs `event=trace_enabled` at WARN. A new file is
created readable and writable by its owner only; an existing file keeps its
permissions. A path that cannot be opened fails startup before the model loads.

Each request to `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/v1/messages` or `/completion` writes three records. Every record has `time`,
`event` and the `request` id shown in the `X-Request-ID` header and in the
`request=rN` log lines:

- `request`: `method`, `path` and the `body` as received.
- `generation`, written by the scheduler shared by every text model: its
  `generation` number (the `request=` value of scheduler debug and progress
  lines), `max_tokens` after clamping to the context, the effective `sampling`,
  `prompt_tokens`, `cache` (`memory`, `disk` or `miss`), `cached_tokens`, the
  miss detail the completion log also reports, `generated_tokens`, `finish`,
  `error` when generation failed, the `prompt` decoded from its tokens with
  special tokens spelled out, and the raw `output` before reasoning and
  tool-call parsing.
- `response`: `status`, `outcome`, whether the reply was a `stream`, and the
  `body` the client received. For a stream this is the event stream as
  written, keepalives included, so a difference between streaming and
  non-streaming parsing shows up in the trace.

A request that fails before generation, for example with invalid JSON, has
no `generation` record. Requests refused before routing (malformed HTTP or an
oversized body), unauthenticated requests and other routes are not traced.
Malformed UTF-8 is replaced with U+FFFD. A record that cannot be written in
full, for example on a full disk, is cut from the file and the first failure is
logged as `event=trace_write_failed`; a file that cannot be cut back, such as a
pipe, stops tracing with `event=trace_disabled`. To read one request:

```sh
jq 'select(.request == "r12")' trace.jsonl
```

The file holds prompts, tool results and generated text in full: treat it
like the conversations themselves and delete it when done. It is never
rotated or truncated.

Text completion logs include stop/length/cancellation, queue and first-token
latency, prefill/decode speed, execution width, memory/disk cache hits and reused
tokens, plus accepted/proposed drafts and acceptance percentage. These metrics
are logged even when a streaming client does not request a usage chunk.
Errors include a stable error code; disconnects and stream failures are marked.
On a cache miss, `cache_miss_reason` distinguishes a missing checkpoint, changed
token prefix, changed image input, and explicit cache bypass. Common-prefix and
nearest-checkpoint token counts report token agreement even when image
identity differs; matching image-placeholder tokens do not imply matching
pixels. Prompt text is not logged. Adding tools or editing system/developer
instructions near the beginning invalidates the later state: keep those inputs
stable during an agent conversation. A disconnected SSE stream may never
deliver its terminal usage chunk; proxy counters can then show zero despite
generated tokens.
The server's cancellation log retains the actual token counts.

Routine cache replacement is quiet; failed captures, disk corruption and cache
capacity refusals produce warnings. Cache capacity is a budget, not allocated
memory.

Loading logs report elapsed time, model, context and session capacity,
speculative mode and memory. `rss_mib` is process resident memory;
`host_available_mib` is available system memory. At load completion,
`gpu_device_used_mib` is device-wide HIP usage. These overlap on unified memory
and must not be added together.
With disk caching enabled, `phase=artifact_identity` identifies full-file
SHA-256 work. Digests are cached against the open file's identity, size and
modification/change timestamps; unchanged artifacts avoid another scan. They
live in `gguf-sha256-v1` under `$XDG_CACHE_HOME/superroc` or
`~/.cache/superroc`. When that folder belongs to another user, for example in a
container with a mounted home, the server keeps its own beside it, named
`gguf-sha256-v1.<uid>`. `event=artifact_identity_not_kept` warns when neither
can be used and every start reads the whole file.
Startup qualification measures process launch through first prefill and first
token, including work deferred until the first request.

Audio summaries include model, duration and generation/transcription timings.
Video requests log a job ID linking queue, start, throttled phase progress and
completion/failure events. Video startup validates inventory; weights load
lazily in the worker. Control characters are escaped in log lines.

## Focused checks

- `json_test`: number precision, Unicode escapes, malformed input and depth limits.
- `http_server_test`: transport framing, authentication, compatibility validation,
  sampling forwarding, request logs at the default and debug tiers, and streaming
  failures without loading a model.
- `serve_cli_test`: executable help, argument wiring and rejected configurations,
  including that `--log-level` and `-v` change the emitted log rather than only
  parsing.
- `openai_chat_test`: chat parsing, streaming, images, tools and sampling controls.
- Per-model serving tests: greedy/sampled decoding, batching, cache reuse and
  cancellation. Use the affected model's benchmark README for commands and limits.

For session-boundary changes, also run a six-turn conversation: remember a fact,
force one token-limit stop, recall the fact, update it and recall the update.
Compare greedy AR/speculative token traces and repeat each sampled mode with the
same seed. Mix EOS and token-limit stops rather than testing only fixed-length
generation. This is a session/replay check, not a capability or distribution test.

2026-09-19: six-turn greedy AR/speculative traces matched for DS4/DSpark,
Flash-Next/MTP and Qwen27B Q4/Q8 with the Q4 DFlash2 draft. Speculative runs
repeated exactly at temperature 0.6, seed 7, with a 32-token turn limit.
Two simultaneous Qwen27B Q4/DFlash2 HTTP conversations also retained independent
facts through six turns, with streaming and memory-cache reuse.

DSpark's short boundary check is available without the complete serving suite:

```sh
# Set SUPERROC_DEEPSEEK_V4_FLASH_MODEL and SUPERROC_DEEPSEEK_V4_FLASH_DSPARK_MODEL first.
nix develop -c build/gpu-test/tests/models/deepseek_v4_flash/ds4_serving_test --dspark-eos
```
