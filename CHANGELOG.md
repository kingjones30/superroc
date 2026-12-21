# Changelog

Notable user-facing changes to Super Roc are recorded here. Releases follow
[Semantic Versioning](https://semver.org/) under the compatibility policy in
[the release guide](docs/RELEASING.md).

## [Unreleased]

## [0.26.9] - 2026-12-21

### Changed

- Muse Glimmer 1.5: the 39 sliding-window layers keep a rolling 2,048-token window instead of
  every token; the 13 full-attention layers are unchanged. KV memory drops from 159,744 to
  39,936 bytes per token, so the full 1,048,576-token context fits, and a planted fact is found
  at 131K, 524K and 1M tokens. Greedy replies are identical to 0.26.8 (text and token
  probabilities), prompt cache reuse and restore from disk are unchanged, and speed is within
  1 % (prompt 604 / 537 tok/s at 8K / 32K before, 599 / 547 after; generation 36.0 / 23.3 at
  1K / 16K before, 35.6 / 23.5 after) on a Ryzen AI Max+ 395. Flint 1.1 and Qwen3.8 27B
  replies and speeds are unchanged.

## [0.26.8] - 2026-12-21

### Added

- Muse Glimmer 1.5: opt-in cross-session batched decode (`SUPERROC_GLIMMER_BATCH_SESSIONS=1`).
  Requests from different users that are generating at the same time share one verify pass,
  with the drafted length set per group size (`SUPERROC_GLIMMER_DRAFT_DEPTH_2`, `_4`, `_8`,
  default 4). Total generation with 2, 4 and 8 users rises from 33.8, 34.3 and 33.2 tok/s to
  45.4, 49.5 and 50.3 tok/s on a Ryzen AI Max+ 395; a single user is unchanged (32.3 tok/s),
  and greedy replies match the default path word for word and in their token probabilities.
  Off by default.

## [0.26.7] - 2026-12-20

### Fixed

- NemoChonk Nano 95B A7B: prompts longer than about 150,000 tokens no longer fail with
  `device prime failed: allocating the forward scratch`. Each prompt pass now covers at most
  16,384 tokens (`SUPERROC_NEMO_PREFILL_CHUNK`, at least 256, sets another size), so the
  forward scratch no longer grows with the prompt. A 161,711-token prompt is answered at
  1,862 prompt tok/s on a Ryzen AI Max+ 395; greedy replies to short prompts are unchanged.

## [0.26.6] - 2026-12-20

### Added

- NemoChonk Nano 95B A7B (Mistral 5 Nano Preview) serves: the mixture-of-experts
  architecture with ROCmFP4 and MXFP4 tensors, drafting with its embedded
  multi-token-prediction block (`--speculative mtp`), reasoning and the chat
  template. Speed settings (`SUPERROC_NEMO_*`) default off; the model's recipe file turns
  on the measured set (`--recipe auto`): on a Ryzen AI Max+ 395, 2,639 prompt
  tok/s at 16K and 32K tokens and 79.5 tok/s greedy generation. Some of them are
  approximate (expert limits for long prompts, vocabulary screening).

## [0.26.5] - 2026-12-20

0.26.4 was not published; its changes are part of this release.

### Added

- Muse Glimmer 1.5 (30B) serves with its own chat template (pinned and rendered
  natively), reasoning strength low, medium, high or xhigh, native tool calls,
  thinking off, and Meta's DFlash2 drafter (`--speculative dflash2`). The server
  restores its own reasoning into a replayed assistant turn, so turn 2 reuses
  the cached prompt even when the client drops `reasoning_content`.
- Gemma 4: `--speculative auto` picks the DFlash2 or the MTP drafter per request,
  and the conversation cache persists to disk and is found after a restart.
- The conversation cache writes its disk tier for Inkling 2 and Gemma 4, and for
  models whose sliding-window snapshots are compacted (Flint): those writes were
  skipped before.
- `SUPERROC_HIP_SPIN=1` asks the HIP runtime to spin while waiting (default off).
- Muse Glimmer 1.5 takes image input with Meta's vision projector (`--mmproj`).
- The Muse Glimmer family profile: the engine turns on Glimmer's fast settings
  itself when it loads the model (half-precision prompt route, split-K decode
  attention, an fp16 copy of the K/V cache for decode, the register-weight
  prompt path), so its recipe needs only the drafter. Each
  `SUPERROC_GLIMMER_*` switch set to `0` or `1` still overrides.
- `SUPERROC_FP4_TILE_TUNE=1` (opt-in): the dense FP4 prompt GEMM times its
  candidate tiles per GEMM shape once per device, ROCm version and build,
  caches the choice and keeps the fastest (prompt about +1-2 %). Its
  bit-for-bit check uses one measurement input, so replies can change slightly
  with it on; off by default. Tuning runs in the first prompt chunk.

### Changed

- Muse Glimmer 1.5 prompt processing is about 20 % faster on Strix Halo
  (2K prompt 585 -> 707 tok/s, 8K 553 -> 661): its projections run on a
  register-weight FP4 GEMM with the SwiGLU and post-norm steps fused in.
  `SUPERROC_GLIMMER_FAST_PROMPT=0` restores the previous path.
- Muse Glimmer 1.5 decode with long conversations is faster from the fp16
  K/V copy: +7 % at 16K and +13 % at 32K (8K prose +15 %, 8K code -3.5 %),
  perplexity unchanged. `SUPERROC_GLIMMER_KV16=0` turns it off.
- With ROCm 10.2 the dense FP4 prompt GEMM kept its stage buffers in scratch
  memory, and Glimmer's prompt ran about 22 % slower than with ROCm 7.2.4; the
  buffers now stay in registers and both compilers run at the same speed.

- A disk cache entry written by a different build is refused (logged as
  `other_build`) instead of restored, because other kernels may read the saved
  state differently. Entries from 0.26.3 are therefore not reused by 0.26.5.
- `--recipe tuned` for Inkling 2 adds the prompt-pass switches (8K prompt
  2,375 tok/s vs 2,096; replies identical, perplexity ratio 1.0000) and the
  attended-cell decode windows (generation +2-3 % from 1K to 16K; perplexity
  4.4728 -> 4.4742). `--recipe family` for Flint adds the grouped verify-row
  launches (exact); `--recipe tuned` adds the drafter's Q4_K shortlist head.
- A selector drafter's settings are read from its own GGUF keys.

### Fixed

- Recipes work with models kept as links into a Hugging Face cache: a recipe's
  drafter or overlay may resolve into the cache's blob store, and
  `--recipe auto` follows the model path's links to find the recipe.
- Muse Glimmer: thinking off and reasoning budgets hold when tools are offered,
  a thinking-off tool call can only name the user or an offered tool (tool
  names of several tokens are matched exactly), the model no longer addresses a
  tool call to itself, a one-token prompt chunk
  no longer fails with the drafter (HTTP 500), and tool and parameter names the
  1.5 template escapes reach the client decoded.
- Muse Glimmer: a race in the fused post-norm kernel of the new prompt path
  could let one thread read a reduction total after another thread had begun
  the next reduction; every thread now reads the total before the shared
  buffer is reused.
- Under ROCm 7.2.4 the Q8_0 half-precision prompt GEMM ran 2.2x slower than
  under ROCm 7.13 (register pressure); it now dequantizes at fetch: a 1K-token
  Flint prompt's kernel time 44.8 -> 23.9 ms, outputs identical.

- The Linux archive no longer carries its own `libcrypto.so.3`. On systems with
  a newer OpenSSL 3 (3.2 or later) the 0.26.3 archive stopped at start with
  "version `OPENSSL_3.x.0' not found", because the system's libcurl was given the
  older packed copy. Workaround for 0.26.3: delete `lib/libcrypto.so.3` from the
  unpacked folder. The packaging script now refuses to pack a library that a
  system library outside the archive also loads.

## [0.26.3] - 2026-12-19

### Added

- Gemma 4 dense models (31B) serve on the GPU: MTP drafting with the official
  MTP file (`--speculative mtp --mtp-model`), native tool calls (rendered by the
  model's template, parsed into OpenAI `tool_calls`, streamed, and the reply
  after a tool result), the conversation cache in RAM and on disk, and an F16
  prompt route for 4-bit dense files (`SUPERROC_G4_F16_PROMPT=2`,
  `SUPERROC_G4_DOWN_ORDER=4`, `SUPERROC_G4_F16_KERNEL=split`; opt-in).
- An official container image, `ghcr.io/kingjones30/superroc:<version>` and
  `:latest`, built from the release archive; `install.sh` checks the GPU, the
  ROCm version, memory and missing libraries and prints the fix
  ([docs/INSTALL.md](docs/INSTALL.md)).
- Muse Glimmer: native tool calls, thinking off that keeps the model's own
  channel as reasoning, and an F16 prompt route
  (`SUPERROC_GLIMMER_F16_PREFILL=1`, opt-in).

### Changed

- The conversation cache uses the disk by default (`--cache-disk auto`): a
  folder per model under the user cache directory, 8 GiB, sized to the free
  space; when it cannot write, the server keeps the RAM cache and logs a
  warning. `--cache-disk off` turns it off; an explicit directory keeps the
  strict behaviour. Ling-3 and Raon-1 gain disk checkpoints. The cache always
  leaves a tenth of the filesystem free, at least 10 GiB and at most 32 GiB.
- The release archive carries the ICU 74 and libjpeg 8 libraries in `lib/`, so
  it runs on distributions that ship other versions; only the ROCm 7.2 runtime
  (with hipBLASLt) has to be installed.
- The Qwen4-35B-A3B recipe on its card drafts with a compact MTP head (a
  rank-512 projection of the draft step's output head, posted with the model
  files) and turns on the prompt-pass switches measured on the test seats:
  checkpoints captured inside one prompt pass, cache gathers, F16 output
  projections, the matrix-instruction GDN recurrence and padded prompt rows for
  lengths that are not a multiple of 128.
- `--recipe family` for Qwen3.8-Flash-Next adds two exact decode switches
  (`SUPERROC_FN_Q8FOLD`, `SUPERROC_FN_XPERT_SLOTS`); replies are identical to
  0.26.2 (12 of 12 texts and log-probabilities). `--recipe tuned` adds the
  prompt-pass set above.
- Speed tables state the workload: thinking on or off, the number of requests
  and the prompt.

### Performance

Measured on Ryzen AI Max+ 395 systems (gfx1151, 128 GB), one request, temperature 0, thinking off, cold prompt cache unless stated;
0.26.2 in brackets.

- Qwen4-35B-A3B with the card's recipe (ROCm 7.13.0): an 11,731-token prompt 4,169 tok/s (3,402); generation after it 157.7 tok/s on
  code (158.0) and 90.6 on prose (87.5); draft acceptance 72 % in both; greedy replies identical; a second turn reuses 99.1 % of the
  prompt from the cache.
- Qwen3.8-Flash-Next with its MTP head (ROCm 7.2.4), `--recipe tuned`: an 8K prompt 2,086 tok/s (1,914), a 32K prompt 2,113 (1,973).
  `--recipe family`: 32K prompts 1,891 tok/s (1,827), alternating runs.
- Gemma 4 31B, 4-bit dense file with the F16 prompt route and MTP drafting (ROCm 7.2.4): a 4K prompt 399 tok/s; code generation
  30.6 tok/s.
- Muse Glimmer with `SUPERROC_GLIMMER_F16_PREFILL=1` (ROCm 7.2.4): a 4K prompt 585 tok/s.

## [0.26.2] - 2026-12-17

### Added

- Qwen3.8-Flash-Next and Qwen4-35B-A3B have a tuned tier: `--recipe tuned`
  adds the drafting policy, seven of Flash-Next's ten routed experts
  (`SUPERROC_FN_TUNED_EXPERTS=1`; GSM8K-200 0.815 at seven against 0.810 at
  ten) and a draft-length controller (`SUPERROC_SPEC_CTRL=1`) that sets each
  round's draft length from measured verify and draft costs. Drafts only: the
  target verifies every token. `SUPERROC_SPEC_TRACE`, `SUPERROC_SPEC_PRIOR`,
  `SUPERROC_SPEC_ACCEPT` and `SUPERROC_FN_COSTS` trace and tune the controller
  ([docs/recipes.md](docs/recipes.md)).

### Changed

- `--recipe family` turns on 22 more exact switches for Qwen3.8-Flash-Next and
  Qwen4-35B-A3B (attention, dense, hyper-connection, norm, state and head
  kernels, and the cache layout). Replies are identical to 0.26.1 (12 of 12
  texts and log-probabilities per model).
- The fast verify-expert kernels serve six routed experts as well as seven and
  ten.

### Performance

Measured on a Ryzen AI Max+ 395 (gfx1151, 128 GB, ROCm 7.2.4), one request,
temperature 0, Qwen3.8-Flash-Next with its MTP head, generation after a
13,414-token prompt; 0.26.1 in brackets, alternating runs in one session.

- Our Uncensored ROCmFP4 build with its Q8_0 overlay at six routed experts
  (its card's setting), `--recipe family`: generation 74.2 tok/s (67.6), code
  83.6 (75.9), prose 66.8 (60.7). Replies identical.
- The same file at ten experts, `--recipe family`: 65.6 (63.7), code 71.6
  (69.7). `--recipe tuned`: 72.0, code 83.5, prose 67.3 (63.4, 69.6, 53.7 with
  0.26.1's family recipe); prompt 1,848 tok/s (1,740).
- The UD-Q4_K_XL file, `--recipe tuned`: 69.0 (58.0), code 69.7 (57.8), prose
  58.0 (46.2); prompt 1,815 tok/s (1,720).
- Prompt processing with `--recipe family` is within 1.5 % of 0.26.1.

### Fixed

- Inkling 2: `response_format` requests (JSON schema) no longer fail with
  "JSON constraint vocabulary differs from logits"; ids past the tokenizer's
  vocabulary are masked off.
- Ling 3 honours a request's thinking setting (the default stays off) and
  starts in reasoning when thinking is on.
- Reasoning budgets close with each model's own tags on North, MiniCPM5 and
  Nanbeige; North's budget was ignored before.

## [0.26.1] - 2026-12-17

### Changed

- The prompt cache takes its host memory from GPU driver buffers by default,
  which the kernel never migrates, so long conversations no longer pause the
  GPU queues while memory is compacted (`SUPERROC_BACKING_GTT=0` restores the
  registered-page layout). One log line names the backing in use.
- The server raises its soft locked-memory limit at start to what its GPU
  queues need (about 18.3 MiB each, one more than planned), up to the hard
  limit; it never lowers it. A service with a lower hard limit gets one warning
  naming the setting to use (`LimitMEMLOCK=96M`)
  ([docs/SERVER.md](docs/SERVER.md)).
- Qwen3.8-Flash-Next and Qwen4-35B-A3B: the fast verify-expert kernels serve
  ten routed experts (the files' default) as well as seven, and
  `--recipe family` turns on 13 more exact switches for this family. Replies
  are identical to 0.26.0 (12 of 12 texts and log-probabilities per model).

### Performance

Measured on a Ryzen AI Max+ 395 (gfx1151, 128 GB, ROCm 7.2.4), one request,
temperature 0, `--recipe family`, no other settings, our ROCmFP4 build of
Qwen3.8-Flash-Next with its MTP head and Q8_0 overlay; 0.26.0 in brackets.

- Ten routed experts: generation 67.8 / 60.1 tok/s after prompts of 1,596 /
  13,414 tokens (60.3 / 54.0), code 77.0 tok/s (68.3), prose 55.7 (51.0).
- Seven routed experts: generation 80.8 / 81.2 (72.5 / 73.3), code 77.8
  (69.7), prose 61.6 (57.0).
- Prompt processing and Qwen4-35B-A3B are unchanged within noise.

### Fixed

- docs/KV-CACHE.md no longer claims that a disk-only restore keeps greedy
  replies unchanged; it can change them, and `SUPERROC_CANONICAL_CACHE=1`
  keeps them.
- Qwen4-35B-A3B and Flash-Next with an MTP drafter can take the checkpoints
  inside a long prompt without ending the prompt pass
  (`SUPERROC_CACHE_INPASS_GRID=1`; the default on Qwen4-35B-A3B). A
  13,400-token prompt runs as one pass instead of five, with the same
  checkpoints and the same reply.

## [0.26.0] - 2026-12-16

### Added

- Qwen4-35B-A3B drafts with a DFlash2 drafter next to its MTP head:
  `SUPERROC_FN_DFLASH_MODEL=<file>` with `--speculative mtp`. The engine picks
  the drafter per request by prompt length. The setup, with its decode and prompt switches, is
  a recipe file beside the model (`--recipe auto`); without it nothing
  changes.
- Eight requests at once on Qwen4-35B-A3B: the `eight-sessions.json` recipe
  shares prompt and verify passes between sessions and drafts in all of them.
- `POST /v1/subagents` (`--enable-subagents`, off by default): a bounded batch
  of independent tasks over one shared context, one result per task
  ([docs/API-SUBAGENTS.md](docs/API-SUBAGENTS.md)).
- `superroc serve loom` runs a local AMD Loom text package through the AMD SDK
  ([docs/LOOM.md](docs/LOOM.md)); `loom-gguf:<package>` reads the GGUF target
  weights of such a package with the native engine
  ([docs/loom-gguf.md](docs/loom-gguf.md)). Both are experimental.
- Inkling 2 Mini: sampled requests draft with the DFlash2 drafter (exact
  acceptance, the output distribution is the target's), `--prompt-lookup` is
  accepted, and `--speculative dflash2+dspark` with `--dspark-threshold N`
  picks one of two drafters by prompt length.
- Recipe files take `SUPERROC_FN_DFLASH_MODEL` as an input file.

### Performance

Measured on a Ryzen AI Max+ 395 (gfx1151, 128 GB, ROCm 7.2.4), one request,
temperature 0, cold prompt cache, 256 generated tokens.

- Qwen4-35B-A3B, ROCmFP4 file with the recipe: generation 114.3 / 123.1 /
  141.3 tok/s after prompts of 1,576 / 13,394 / 26,831 tokens (102.1 / 99.3 /
  97.9 on 0.25.0 with the MTP head alone), code 126.0 tok/s (99.5), prompt
  processing 3,255 / 3,160 / 3,202 tok/s (3,180 / 3,130 / 3,110). Replies are
  identical with and without the drafters (8 of 8).
- The same model, eight requests at once, up to 384 tokens each: 222 tok/s in
  total (168 on 0.25.0). Every reply equals the one sent alone.
- Inkling 2 Mini with the DFlash2 drafter and three drafting switches
  ([model page](docs/models/inkling-2-mini/README.md)): generation 55.5 /
  45.8 / 42.4 tok/s after prompts of 1,615 / 14,255 / 28,640 tokens, code 68.7
  tok/s (55.3 / 44.1 / 39.3 and 66.3 on 0.25.0 with the same drafter). Prompt
  processing is 1,880 / 1,986 / 1,908 tok/s (1,651 / 1,992 / 1,908). Requests
  at temperature 1.0 generate at 58.8 tok/s with the drafter and 46.7 without
  (120 replies each, same reply lengths).
- Inkling 2 Mini warms up its drafted path before the port opens, so the first
  request no longer pays for it (`SUPERROC_WARMUP=0` turns it off).

### Fixed

- Kernels use the BF16 fragment type of the matrix instructions, a device
  `memcpy` builtin and the missing `<exception>` include (contributed by
  waltercool).

With default settings, greedy replies and logprobs of Qwen4, Flash-Next,
Qwen3.8-27B, Flint, MiniCPM5, Ling, North and Inkling 2 Mini (both drafters)
are identical to 0.25.0 (12 prompts each).

## [0.25.0] - 2026-12-14

### Added

- North Mini Code 1.0 (`cohere2moe`) runs on the Flint chassis: the stock
  and ROCmFP4 files, text, tool calls, the two-turn prompt cache and a
  batched prompt pass (`SUPERROC_NORTH_PREFILL_ROWS=1` selects the
  row-by-row pass; the cache is F16, `SUPERROC_NORTH_KV_F16=0` keeps an
  fp32 plane for debugging). The
  batched pass changes prompt-side numerics slightly: perplexity 5.431
  against 5.473 on the stock file, 5.392 against 5.406 on the ROCmFP4 file.
  Speculative decoding is not offered for this family yet.
- MiniCPM5 MoE (`minicpm5_moe`) runs on the Flint chassis: full RoPE
  attention with a sigmoid output gate, top-16 sigmoid routing with a shared
  expert, its chat template and tool calls.

### Fixed

- Inkling 2 Mini with DSpark drafting kept drafting off for a whole reply
  whenever its prompt hit the prompt cache (with the tuned recipe's
  `SUPERROC_INK_DSPARK_RESUME=1`). The second turn of a short chat now
  generates at the speed of an uncached prompt (58.8-68.2 instead of
  48.4-49.0 tok/s on three prompts), a repeated prompt at 69.7-87.0 instead
  of about 49, and a 6.8K-token document's second turn at 50.5 instead of
  44.2. Replies are unchanged.
- Inkling 2 Mini: the padded tail of a verify row's logits is minus
  infinity, so the logprobs of tokens emitted from a verify row no longer
  carry a shift from 966 padded ids; drafted logprobs now equal the
  drafter-off ones. Greedy and sampled text are unchanged.

## [0.24.1] - 2026-12-14

### Performance

- Qwen3.8-27B with the 4-bit prompt route and the two-drafter mode: prompt
  processing 870 / 842 / 774 tok/s at 1,566 / 13,384 / 26,821 tokens (851 /
  830 / 766 on 0.24.0), generation 34.1 / 30.3 / 25.8 tok/s after those
  prompts (34.0 / 30.1 / 25.5), code 60.1 tok/s (59.9). The route folds the
  down projection's residual add into the GEMM store, and long prompts pack
  only each chunk's new KV rows instead of the whole prefix. Replies and
  logprobs are identical to 0.24.0.
- Flash-Next models with an odd number of routed experts keep the paired
  down path for all but the tail expert, and the expert tile quantize runs
  across the block's lanes: prompt processing 1,978 / 2,045 tok/s at 2K / 8K
  (1,939 / 1,980). Output is bit-identical.

### Fixed

- inkling2: the decode S2 done counters are per session, so two concurrent
  sessions no longer share one buffer.
- The dspark grid barrier fences after its release step.
- 4-bit route weight file reads are serialized, so concurrent sessions
  cannot interleave seeks and reads.

## [0.24.0] - 2026-12-13

### Added

- `--speculative dflash2+mtp` loads the DFlash2 block drafter and the model's
  MTP head behind one verifier and chooses one drafter per request from the
  templated prompt length: prompts of at least `SUPERROC_PAIR_MTP_MIN_PROMPT`
  tokens (default 2048) use the MTP head, shorter ones DFlash2. Greedy replies
  and logprobs are identical to a session without a drafter.
- The optional 4-bit prompt route covers the FFN down projection
  (`SUPERROC_INT4_DOWN_WEIGHTS`, `SUPERROC_INT4_DOWN_ROT`, `SUPERROC_INT4_SIGMA`),
  prepared when the session is created. The route stays off unless its
  switches are set; it changes prompt-side numerics slightly.
- `serve --draft-max-context`: past the bound a speculative session stops
  proposing and verifies single tokens, so replies stay byte-exact.
- `SUPERROC_DRAFT_STEP_TRACE` prints one line per draft step.

### Performance

- Qwen3.8-27B with the 4-bit prompt route and the two-drafter mode: prompt
  processing 851 / 830 / 766 tok/s at 1,566 / 13,384 / 26,821 tokens (623 /
  613 / 581 with release 0.22.8's DFlash2 seat line), generation 34.0 / 30.1 /
  25.5 tok/s after those prompts (30.5 / 25.6 / 24.9), code 59.9 tok/s (60.0).

## [0.23.0] - 2026-12-13

### Added

- The server accepts the `x-api-key` header as well as `Authorization: Bearer`
  when `--api-key` is set.
- Raon-1 mini and Ling 3.x seats serve JSON-schema `response_format` and
  required tool calls instead of rejecting them.
- Community quantized qwen35moe files that keep some expert tensors in types
  the expert kernels do not take (BF16, F16, Q3_K and similar) now load: those
  tensors are re-encoded to Q8_0 in memory at load, with one log line per
  tensor group, and `superroc recipe` warns which tensors will be re-encoded.
- `docs/SERVER.md` has a community-tested Windows 11 + WSL2 section.

### Fixed

- `/health` and `/ready` answer without an API key, so container and proxy
  probes work when `--api-key` is set.
- `superroc bench --speculative mtp` no longer requires `--mtp-model` on
  models with an embedded MTP block, and reports argument errors before the
  weights load.
- `superroc diagnose` prints `unknown` for fields it cannot detect instead of
  a built-in default, and reports the real ROCm version and the GPU's
  compute-unit count.
- The quantize tool knows the Q3_K and Q4_K block sizes, and the standalone
  build line in `docs/superroc-quant.md` is fixed.
- The Lemonade shim maps `--parallel` / `-np` to the engine's job count.

## [0.22.8] - 2026-12-09

### Added

- `tools/release-gate/release_gate.py` checks one or two running servers
  from outside and writes one JSON report: repeatability, reply equality
  between two servers, prompt-cache reuse, streamed against buffered
  replies, concurrent requests, sampling seeds, replies cut by
  `max_tokens`, error replies, and speed against a noise band measured on
  the same server. A stage that compared nothing fails.

### Fixed

- Reset, snapshot restore, prompt-cache capture and the end of a request
  wait for the rollback a greedy step left queued, so none of them reads or
  frees state that is still being restored.
- A new request on a session whose tokens did not change samples its first
  token with its own penalties instead of an anchor chosen for the previous
  request.
- A prompt-cache restore into a session forgets the drafter's kept selection
  row of the replaced context.
- The second recurrent state buffer stays 16-byte aligned for any head
  count; published files were not affected.
- A cycle of copied tokens without a neural draft no longer trains the draft
  length controller.
- On a server with several sessions, a greedy request decoding alone drafts
  through the small draft head, as on a one-session server.
- Requests decoded together apply the draft proposal gate
  (`LFN_MTP_P_MIN`, `LFN_MTP_P_CHAIN`) as a request decoded alone does.
- Qwen4 and Flash-Next: greedy replies of requests decoded together are now
  the same tokens as each request decoded alone; small float projections of
  a batch past eight rows used a kernel with another summation order.
- With two or more requests decoding at once, the draft head now normalizes
  its hidden rows with the same groups as a single request (per stream on
  Flash-Next), honours `LFN_MTP_DENSE`, and keeps each request's own
  selection row for chain steps past the depth gate. A reduced routed
  expert count (`SUPERROC_ROUTED_EXPERTS`) no longer changes batched drafts.
- A mixer whose inject weights are kept as a projection no longer lets the
  next combine write its partial sums over rows that other tokens still
  read. Published files are not affected.
- Prompt passes on a file whose mixer down weights are not all 8-bit
  apply the block update to the residual before they normalize it again,
  and only 8-bit down weights take the 8-bit kernel. Published files are
  not affected.
- Flash-Next prompt passes on its 4-bit file no longer save a prompt-cache
  checkpoint with linear-attention input rows the fused projection had not
  written: the fused projection now also writes the three rows before each
  checkpoint the pass saves, on both widths, so a later request resumed
  from that checkpoint starts from the right history.
- With `SUPERROC_CANONICAL_CACHE=1`, Qwen4-35B-A3B prompt passes take the
  separate hyper-connection mixer projections and the F32 residual: the
  fused mixer route needs at least 96 rows, and the short last pass of a
  resumed prompt took the other route, so a reply resumed from the cache
  could differ from the cold one.
- A 2048-wide file whose mixer down weights are in the single-scale 4-bit
  type would have run the fused mixer projection with the 2560-wide shape
  built in and read past its weights. The kernel now takes the tensor's
  own shape, 320 by 10240 or 256 by 8192, and refuses any other. Published
  files store these weights in 8 bits and were not affected.
- Qwen4 and Flash-Next prompt passes on a file whose linear-attention output
  weights are stored in the two-scale 4-bit type computed that projection
  from a buffer the pass had not written; they now take the float route.
  Published files store those weights in the single-scale type and were not
  affected.
- A held restore of an earlier snapshot keeps the right sliding-window rows
  when delta snapshots and restore skipping are on.
- Snapshots no longer fail for a KV width that is not a multiple of 32 when
  the KV cache is not int8.
- Flint 1.0 and 1.1: a prompt no longer takes an extra prompt-pass cut
  where it meets a shorter stored prompt or a waiting request, so a request
  gives the same reply whether or not shorter prompts were stored before
  it. In the release check, 6 of 8 replies that depended on earlier
  requests in 0.22.7 now equal the reply of the request served alone. A
  stored prefix keeps the pass sizes of the request that computed it, so a
  longer request that reuses it can differ from its cold serving: a
  32,601-token request reusing 6,144 tokens stored by an 8,213-token
  request gave generated-token scores that differed from the cold serving
  by 0.0103 (Flint) and 0.0018 (Flint 1.1) at the median, and its reply
  diverged after 15 and 69 tokens. With the prefix stored by a request of
  the same size class the reply is bit-identical to the cold serving. Both
  replies are valid.
- Inkling 2 replies are the same streamed and not streamed after a tool
  call, for text starting with '<', for cut tool names and for malformed
  tool calls.
- The perplexity tool fails when it cannot write its per-token loss file.
- The paired gate/up kernels refuse a K size their loop cannot handle.
- The drafter never writes more drafts than its buffer holds.
- With the canonical cache, a boundary shared with a waiting request is
  kept as a branch point.
- `SUPERROC_INK_MOE_GATE_PLAN_ROWS=0` turns the plan-fed gate off, and
  values above 8 mean 8.
- With delta snapshots, a snapshot after a rollback no longer keeps unused
  rows alive.
- A drafter snapshot shorter than its window holds only the memory it
  reports.
- The chat and prompt commands use each model's own chat template (Flint,
  Muse Glimmer, LFM2, Inkling 2).
- The benchmark allocates enough context for long generation runs.
- LFM2 with `tool_choice: "required"`: a streamed reply, and every Responses
  and Messages reply, no longer repeats the raw call text as content.
- A step that fails on a device that no longer answers is reported as device
  loss even when the request is cancelled or past its deadline at that moment.
- A failure right after a prompt-cache restore from disk no longer leaves the
  request on a half-restored state; it is served cold.
- Channel-format models with tools off: a message addressed to a tool is
  content in the stream too, as it already was in the buffered reply.
- Flint and Ling-3 tool calls: a string argument keeps its leading and
  trailing newline.
- With the disk cache on, another stored conversation no longer changes
  where a Flint prompt pass is cut.
- A request body over the size limit, and a connection over the limit, now
  get their error reply instead of a reset connection.
- Coding clients that send the sampler fields they do not use (`mirostat`,
  `typical_p`, `dry_multiplier` and their tuning fields) with their off
  values are no longer refused; a value that switches a sampler on still
  is, and a wrong-typed value returns `invalid_sampling`.
- Image parts accept `detail` `"low"`, `"high"` and `"original"` beside
  `"auto"`; an unknown value is refused with the accepted values named.
- Compatibility fields sent as `null` (`stream`, `echo`, `store`,
  `background`, `n`, `best_of`) mean unset on every text endpoint,
  Messages and `count_tokens` included.
- A buffered generation that was cancelled, because the client went away
  or the server shut down, now answers 499 `request_cancelled` instead of
  a cut-short 200 reply.
- A decoder that skipped a decode step for its prompt capture decodes as
  soon as the capture finishes, instead of waiting for another request's
  chunk.
- Tool schemas that carry annotation keywords (`$schema`, `$comment`,
  `default`, `examples`, `deprecated`, `readOnly`, `writeOnly`) keep
  their grammar in strict mode.
- Requests with more than 128 function tools are accepted; duplicate
  names are still refused.
- Speculative sampling (temperature above 0 with a drafter) no longer
  returns a wrong token or acceptance under GPU load: the draft weights no
  longer overwrite the shared slot that holds the block maximum before every
  wave has read it.
- Eleven kernels that reuse a reduced shared slot before every wave has
  read it - the layer norms of the Inkling 2 prompt path, the Qwen3-TTS
  decoder and the Ling-3 vision tower, the MiniMax H3 video encoder
  softmax, the Qwen attention fallbacks and the Flint int8 cache rows -
  now wait for their readers, so a wrong maximum or norm under load is
  gone.
- The Inkling 2 SITU remap kernel (`SUPERROC_INK_MOE_SITU_FUSED=2`, which no
  recipe sets) computed its gate exponential from a doubled reduced
  argument; its output is now byte-identical to the two-step path. Replies
  with the default and tuned recipes were not affected.
- A request that shared a decode batch with another one, on a model that
  publishes its first token early and decodes one token per step, no longer
  fails with "first-token preview disagrees with decoding": the first token
  is consumed once.
- A greedy speculative request no longer emits a word-banned token as the
  bonus token after a fully accepted draft.
- The loading responder's listener is nonblocking, so a probe connection that
  vanishes cannot hold up startup.
- Flint with more than 98,304 tokens of context: prompt attention read the
  first head group's sink values for the later heads. Shorter contexts were
  not affected.
- A drafted greedy reply with a reasoning word ban: a draft that ends
  reasoning now lifts the ban for the rest of the step, as undrafted
  decoding does, and a banned token is no longer emitted from a step that
  has no draft.
- A first token that completes a stop sequence ends the request even when
  it decodes together with another request; before, one more token could
  follow or the reply finished as a length stop.
- The int8 key/value writers refuse a head width other than 128.

### Changed

- Qwen4-35B-A3B and Qwen3.8-Flash-Next prompt passes take 16,384 rows by
  default (was 4,096), and their dense prompt GEMMs share one launch order
  in which a group of token tiles walks every row tile. Replies are
  unchanged: the prompt results do not depend on the pass size while it is
  a multiple of 128 rows. A longer pass holds more device memory for its
  scratch rows; `LFN_PREFILL_CHUNK=4096` gives the old size.
- `SUPERROC_FN_PF_RES_BF16=1` (off by default) keeps the Qwen4-35B-A3B
  prompt-pass residual in BF16 between combines; values change slightly.
- Qwen3.8 Flash-Next and Qwen4-35B-A3B decode: the mixer and
  linear-attention epilogues write the 8-bit rows the following 4-bit
  projections read, now with the same rounding as the stand-alone quantizer,
  so `SUPERROC_FN_MIX_FP4Q8` and `SUPERROC_FN_GDN_FP4Q8` are exact and on by
  default (`=0` turns each off), with fewer launches per decode pass.
- Qwen4-35B-A3B decode: one-row 8-bit projections over long rows (the mixer
  down projection, the router) load four steps of their blocks ahead;
  results are unchanged.
- A single greedy request takes its next anchor token from the device and
  no longer waits for rollback; replies are unchanged.
- Speculative verification writes the recurrent state to a second buffer
  and swaps on full acceptance instead of saving a full copy; replies are
  unchanged.
- Qwen4-35B-A3B prompt passes run the shared expert's down projection in
  eight-row-group order; results are unchanged.
- Qwen4-35B-A3B prompt passes run the shared expert's gate and up
  projections and their SwiGLU in one launch; results are unchanged.
- Qwen4-35B-A3B on the ROCmFP4 file: faster prompt passes and decode. The
  linear-attention projection runs fused with its convolution and one split
  projection writes the attention query and gate (two exact family
  switches, `SUPERROC_FN_PF_SSM_2048` and `SUPERROC_FN_PF_QSPLIT_2048`,
  replies unchanged). On a Ryzen AI Max+ 395 with the MTP drafter at
  `--draft-tokens 2`, thinking off, 0.22.7 against 0.22.8 with its defaults
  in alternating runs, new prompts of 942 / 2,112 / 9,141 / 36,061 tokens
  go from 2,533.4 / 2,720.6 / 2,545.3 / 2,470.2 to 2,917.6 / 3,255.3 /
  3,081.6 / 3,059.3 tok/s and generation after them from 88.4 / 82.8 /
  91.1 / 86.7 to 95.5 / 93.8 / 93.7 / 100.4 tok/s. On the official Q4_K_M
  file the same comparison gives 2,360.6 / 2,580.4 / 2,460.5 / 2,424.2 ->
  2,545.5 / 2,797.6 / 2,699.0 / 2,664.1 tok/s for the prompts and 93.6 /
  82.9 / 92.2 / 87.3 -> 98.3 / 88.5 / 100.9 / 92.2 tok/s for generation,
  with replies identical to 0.22.7.
- Qwen4-35B-A3B on the ROCmFP4 file: the hyper-connection mixer projections
  of a prompt pass run on the fused half-precision kernels by default
  (`SUPERROC_FN_PF_HCMIX_2048`; `=0` gives the separate projections).
  Values change slightly, so replies can differ from earlier releases (all
  six speed-check requests of 942 to 36,068 tokens did; each build gave the
  same reply on every run).
  Perplexity on the long6k corpus, prompt pass (4,096 tokens, 2 chunks):
  5.1271 with the route, 5.1037 without, 5.0726 for the official Q4_K_M
  file; on wikitext (2,048 tokens, 3 chunks) 7.3275, 7.3380 and 7.3113.
  Scored one token at a time (long6k): 5.1191 with the route, 5.1121
  without, 5.0927 for the official file. With `SUPERROC_CANONICAL_CACHE=1`
  the route is off (see Fixed).
- Qwen4-35B-A3B: the drafter proposes with a whole-row hidden-state norm and
  skips drafts below a top probability of 0.5 by default; greedy replies
  are unchanged. `LFN_MTP_HNORM_GROUPED=1` and `LFN_MTP_P_MIN=off` give the
  old behaviour.
- Flint: long prompts compute faster and replies are identical. The
  prompt-pass attention of the full-attention and sliding-window layers and
  the decode split-K combine read the key/value cache in their own forms
  (`SUPERROC_FLINT_PF_ATTN`, `SUPERROC_FLINT_PF_SWA`,
  `SUPERROC_FLINT_COMBINE_PF`, on in the exact recipe tier; per-token losses
  are identical). On a Ryzen AI Max+ 395 with `--recipe tuned`, 0.22.7
  against 0.22.8 in alternating runs, a prompt of 32,614 tokens goes from
  2,002.9 to 2,207.3 tok/s on Flint and from 2,030.2 to 2,220.3 tok/s on
  Flint 1.1, and generation after it from 51.39 to 52.87 and from 51.47 to
  53.09 tok/s; replies are identical.

## [0.22.7] - 2026-12-07

### Added

- Incremental session snapshots, off by default. With `SUPERROC_CACHE_DELTA=1`
  a snapshot of a chat copies only the key / value rows written since the last
  snapshot and shares the older rows; with `SUPERROC_CACHE_RESTORE_SKIP=1` a
  restore skips the rows the cache still holds. A later turn of a long chat
  then costs time in proportion to its new tokens instead of the whole
  conversation. The cache still counts every snapshot at its full size, and
  snapshot files on disk are unchanged. Flint 1.1 with `--recipe tuned`, a
  three-turn chat on a 26,496-token document: the first token of turns 2 and 3
  arrives after 0.555 / 0.562 s without the switches and 0.216 / 0.220 s with
  both; replies and cached token counts are identical.
- `SUPERROC_CACHE_TIMELINE=1` logs one line per cache event of a request
  (restore, prompt step, snapshot) with a monotonic time stamp in milliseconds,
  to place each event inside the request's time to first token. No change in
  behaviour.
- `qfn_ppl` (Qwen4 and Qwen3.8-Flash-Next) writes the loss of every scored
  token to a file with `QFN_PPL_NLL=FILE`, so two builds can be compared token
  by token.

### Changed

- Qwen4-35B-A3B on the official Q4_K_M file: a faster prompt pass, replies
  identical. The routed K-quant down pass skips the matrix steps past an
  expert's last token and loads each weight byte once, experts of 64 rows or
  fewer keep their weights in registers (`SUPERROC_FN_KQ_DOWN_REG`, on by
  default; `=0` turns it off), and each dense projection takes its token tile
  from a measured table. On a Ryzen AI Max+ 395 with the MTP drafter at
  `--draft-tokens 2`, thinking off, 0.22.6 against 0.22.7 in alternating runs:
  new prompts of 942 / 2,112 / 9,141 / 36,061 tokens go from 2,080.9 / 2,341.5 /
  2,276.8 / 2,255.0 to 2,368.9 / 2,576.4 / 2,449.3 / 2,403.2 tok/s; generation is
  unchanged (within 0.2 %). Replies are identical on every request and the
  per-token losses of a perplexity run are byte-identical (5.0927). The ROCmFP4
  file with its overlay is not affected (prompt and generation within 1 %).
- Inkling 2 Mini: a faster prompt pass, replies identical. Four exact changes
  join the family's exact tier: the expert down GEMM runs on 256-row blocks
  with its weights in registers (`SUPERROC_INK_MOE_DOWN_REG`), the fused expert
  gate / up GEMM runs on 256-row blocks (`SUPERROC_INK_MOE_GATE256`; it acts
  where the tuned recipe's `SUPERROC_INK_MOE_SITU_FUSED` is on), the matrix-unit
  control down reads its inputs once (`SUPERROC_INK_CTRL_ONEREAD`; it acts where
  the tuned recipe's `SUPERROC_INK_CTRL_MMA` is on), and the norms and the
  attention gate store only the F16 copy that the next step reads
  (`SUPERROC_INK_DEAD_F32`). Per-token losses are byte-identical to 0.22.6 (18
  of 18 loss files). With `--recipe tuned` and the DSpark drafter loaded, 0.22.6
  against 0.22.7 in alternating runs: new prompts of 2,166 / 9,683 / 38,543
  tokens go from 1,911.6 / 1,900.8 / 1,708.5 to 1,997.4 / 2,016.9 / 1,804.7
  tok/s, and the first token of prompts of 981 to 38,543 tokens arrives 3.0 to
  6.0 % sooner. Without `--recipe tuned` (same drafter) the prompt pass is
  0.1 % slower to 4.7 % faster on the same prompts.
- Inkling 2 Mini, drafting: the verify pass uses the plan-fed expert gate / up
  kernel for every number of drafted rows; before, rows four to eight took a
  self-planning kernel that cost more per row
  (`SUPERROC_INK_MOE_GATE_PLAN_ROWS=1..8` sets the last row count that uses the
  plan-fed kernel; `SUPERROC_INK_MOE_GATE_LEAN=0` keeps the self-planning
  kernel's pair table). Replies are identical on every request, and the
  DFlash2 drafter's drafted and accepted token counts match 0.22.6's (the
  DSpark drafter's counts vary from session to session on both builds). With
  `--recipe tuned` and the DFlash2 drafter at `-d 7`: 63.6 tok/s on nine short
  prompts, 52.7 after 2K and 48.7 after 8K tokens, against 62.7 / 52.2 / 48.2
  measured the same way on 0.22.5 (DSpark drafter: 56.4 / 51.6 / 47.5 against
  56.0 / 51.2 / 47.3).
- Flint and Flint 1.1 with the DFlash2 drafter: the drafter's prompt work
  holds up the first token less. The rows the drafter reads go to the GPU in
  one upload, snapshot copies are queued instead of waited for, the drafter
  runs on its own non-blocking stream, a spare pair of snapshot buffers is
  refilled off the request path, and later passes of a long prompt copy only
  the rows the drafter reads. `SUPERROC_FLINT_DRAFT_ASYNC=0` keeps the old
  waits. Replies and draft counts are identical. With `--recipe tuned`,
  `-d 3` and `--prompt-lookup`, 0.22.6 against 0.22.7 in alternating runs
  (mean of 3) on prompts of 845 / 1,872 / 8,226 / 32,614 tokens: the first
  token arrives 4.4 / 4.2 / 1.9 % sooner on Flint 1.1 (unchanged at 32,614)
  and 4.0 / 4.3 / 1.1 / 0.9 % sooner on Flint; without the drafter both files
  are unchanged (within 2 %). The prompt pass with the drafter loaded is still
  1 to 9 % slower than without it.

### Fixed

- Flint 1.0 and 1.1, any recipe: a repeat of a prompt longer than 2,048 tokens
  now gives the same reply as its first serving; this lifts the known limit of
  0.22.6. The prompt pass is cut at the same rows whether or not the cache
  already holds a checkpoint there. On every model, a checkpoint that cannot be
  stored for lack of memory no longer changes the shape of the prompt pass:
  the copy is dropped and the drop is logged once
  (`event=in_pass_capture_dropped`). In the release checks the same prompt of
  3K, 5K and 8K tokens served twice gave the same tokens and log
  probabilities on both Flint files, with and without `--recipe tuned`; Flint
  1.1 with `--recipe tuned`, prompts of 924 to 7,446 tokens each served twice
  gave 32 of 32 identical replies (0.22.6: 15 of 32), and a second run with
  prompts of 927 to 7,451 tokens gave 24 of 24 (0.22.6: 8 of 24).
  `SUPERROC_CACHE_GRID_CHECKPOINTS=0` is no longer needed for this.
- Inkling 2 Mini: when the token limit cut a reply exactly on the header of
  the next block, or inside the name of a tool block, the bare header went
  into the reply's content. Cut-off framing with no payload now emits nothing,
  on the buffered and on the streamed path. Every Inkling 2 release so far was
  affected.
- Qwen3.8-Flash-Next: the two kernels that build the attention selection
  masks fence their initial stores before other waves set bits in the same
  words. No failure of this kind was seen; it closes the pattern behind the
  routed-bucket fix of 0.22.6. The release checks ran both kernels 4,000 times
  per copy, alone and as two and four copies at once, with no changed mask.

### Known limits

- Flint 1.0 and 1.1: a turn that continues from a cached prefix is not
  bit-equal to a cold serving of the whole conversation. The reused prefix
  moves where the prompt pass is cut, and the two shapes round differently;
  both replies are valid results. A repeat of the same prompt is identical.

## [0.22.6] - 2026-12-07

### Fixed

- Mixture-of-experts models, prompt processing: when another program moved
  data through GPU memory at the same moment (a second model server, another
  GPU job, a desktop session on the same GPU), a few token rows of a prompt
  pass could be computed with the wrong expert, and the reply could change
  from run to run. The kernel that sorts tokens into per-expert buckets read
  its bucket starts back from global memory before the write had landed; it
  now keeps them in local memory. Affected before this release: Qwen4-35B-A3B,
  Qwen3.8-Flash-Next and Inkling 2 Mini by default, Flint and KAT with
  `--recipe tuned`, LFM2-MoE with `--recipe tuned` at large batches. One model
  server alone on a GPU was not affected, and one-token generation never was.
  Results of a single process are bit-identical to 0.22.5, so every published
  speed and quality figure stands. A new test launches the routed path on
  fixed inputs and is run as several copies at once. The release gate
  reproduces the fault on 0.22.5 (11 of 64 replies changed with two model
  servers working at once; Qwen3.8-Flash-Next changed 9 of 12 replies under
  a memory-copy load on the same GPU) and sees no changed reply on this
  release.

### Known limits

- Flint 1.0 and 1.1, any recipe: the first serving of a prompt longer than
  2,048 tokens
  can give a different reply than later servings of the same prompt. The first
  serving processes the prompt in two passes so that it can store a checkpoint
  at 2,048 tokens; a repeat finds the checkpoint stored and uses one pass, and
  the two shapes round differently (token scores differ by about 1e-4, the size
  of the difference between the default and tuned recipes). Both replies are
  valid results. This is not the fault fixed above, and every release so far
  behaves this way. Qwen4-35B-A3B, Qwen3.8-Flash-Next and Inkling 2 Mini were
  tested and are not affected. `SUPERROC_CACHE_GRID_CHECKPOINTS=0` gives the
  same reply on every serving, without the mid-prompt checkpoint. A fix
  follows in the next release.

## [0.22.5] - 2026-12-06

### Added

- Flint and Flint 1.1: DFlash2 drafting (`--speculative dflash2
  --dflash-model <file> -d 3`, with or without `--prompt-lookup`). The verify
  pass checks up to eight drafted rows at once and is exact: greedy replies
  are identical to plain serving. The published Flint DFlash2 drafter works
  with both files. On a Ryzen AI Max+ 395 with `--recipe tuned`, drafter plus
  prompt lookup against plain serving after 1K / 2K / 8K / 32K prompts
  (means over summary, prose and code requests): Flint 69.9 / 69.3 / 63.9 /
  51.1 to 79.9 / 75.0 / 67.3 / 57.2 tok/s, Flint 1.1 70.6 / 70.0 / 64.5 / 51.4
  to 83.1 / 81.8 / 64.1 / 60.1 tok/s. Single requests range from 8 % slower
  (Flint 1.1, a summary after 8K) to 36 % faster. Use it with the tuned
  recipe: without `--recipe tuned` the drafter gains 6 to 10 % up to 2K but is
  13 to 14 % slower after a 32K prompt on both files (and 6 % slower after 8K
  on Flint 1.1). `SUPERROC_DRAFT_CONTEXT_LIMIT=N` stops drafting from
  position N. The prompt pass is 3 to 8 % slower with the drafter loaded.
- Inkling 2 Mini: DFlash2 drafting with the public Inkling DFlash2 drafter
  (`--speculative dflash2 --dflash-model <file> -d 7`). Greedy replies are
  identical to `--speculative off`; sampled requests run without drafting.
  The number of drafted slots kept per round follows the drafter's confidence
  (`SUPERROC_INK_DFLASH_WIDTH=fixed` keeps every slot). On a Ryzen AI Max+ 395
  with the tuned recipe: nine short prompts 62.7 tok/s against 56.0 with the
  DSpark drafter and 46.8 with none; after 2K / 8K prompts 52.2 / 48.2
  against 51.2 / 47.3 and 43.8 / 41.8.

### Changed

- Flint and Flint 1.1: faster generation, replies identical. Four launch
  merges in the one-token step join the family recipe
  (`SUPERROC_FLINT_OPROJ_NORM`, `SUPERROC_FLINT_FFN_HEAD`,
  `SUPERROC_FLINT_FFN_TAIL`, `SUPERROC_FLINT_MOE_FOLD`). On a Ryzen AI Max+
  395, Flint 1.1 after 1K / 2K / 8K / 32K prompts goes from 66.5 / 65.8 /
  60.8 / 49.2 to 70.5 / 69.7 / 64.2 / 51.6 tok/s.
- Inkling 2 Mini with the tuned recipe: a faster prompt pass. Prompt
  attention loads keys and values once per three query heads
  (`SUPERROC_INK_ATTN_T`) and the routed-down partial sums are kept in F16
  (`SUPERROC_INK_MOE_DOWN16`). Both change rounding, so replies with
  `--recipe tuned` can differ from 0.22.4 (perplexity ratio 0.9997 and 1.0004
  on two 4K test texts; two 32K windows stay inside the spread of a 1-ulp
  noise control). `SUPERROC_INK_LOOP_FUSE2` joins the exact family recipe.
  With the DSpark drafter loaded, new prompts of 2K / 8K / 32K tokens go from
  1,702 / 1,689 / 1,473 to 1,879 / 1,864 / 1,639 tok/s.

### Fixed

- Flint and Flint 1.1 with `--prompt-lookup`: verification rows take the same
  router path as the one-token step. Before, a greedy reply with prompt
  lookup could differ from the reply without it (2 to 3 of 9 test requests).
- Flint: the block that finishes the fused router reads the other blocks'
  results after a memory fence.
- Inkling 2 Mini: `--prompt-lookup` is refused at load. It never worked for
  this model: with the tuned recipe every greedy request failed, and without
  it replies that copied text from the prompt could differ from plain
  serving.

## [0.22.4] - 2026-12-06

### Changed

- Flint and Flint 1.1: faster generation, replies identical. The q, k and v
  projections of a token run in one launch (`SUPERROC_FLINT_QKV_ONE`), and
  one-token attention reads the key and value cache in wide loads
  (`SUPERROC_FLINT_ATTN_WIDE`, `SUPERROC_FLINT_SWA_WIDEV`). All three are part
  of the family recipe. On a Ryzen AI Max+ 395, Flint 1.1 generates 2.7 %
  faster after a 3K prompt (63.2 to 64.9 tok/s); at long context the wide
  loads add more (8.6 % after a 29K prompt in a separate run).
- Inkling 2 Mini: a faster prompt pass, replies identical. The 4,096-row
  prompt pass of the tuned recipe now takes effect when serving (before, a
  served prompt pass stayed at 2,048 rows), and the attention prologue runs as
  one wave per row and head (`SUPERROC_INK_PF_PROLOGUE_WAVE`, part of the
  family recipe). With the drafter loaded, new prompts of 2K / 8K / 32K
  tokens go from 1,574 / 1,676 / 1,481 to 1,702 / 1,715 / 1,513 tok/s.
- Qwen3.8-Flash-Next on the ROCmFP4 file: generation runs with the exact
  switches of the family recipe that the Qwen4 file already had, and two
  more exact fusions join that recipe for both files
  (`SUPERROC_FN_FUSE_MOE_COMBINE`, `SUPERROC_FN_FUSE_ATTN_PREP`). Replies are
  identical; on the Qwen4 ROCmFP4 file generation is 1.2 to 1.5 % faster.
- Qwen4-35B-A3B on the official Q4_K_M file: the dense K-quant kernel picks
  its token tile from the layer's shape. Replies are identical; new prompts
  of 1K / 8K / 32K tokens are about 1.5 % faster.

### Fixed

- Qwen4-35B-A3B and Qwen3.8-Flash-Next: the weight pool no longer reserves
  290 to 350 MB of device memory for tables that are expanded at load and
  kept in their own allocation.
- Inkling 2 Mini: the expert gate that takes its pairs from a plan refuses
  a pair count above what the plan format allows.

## [0.22.3] - 2026-12-06

### Changed

- Qwen4-35B-A3B on the official Q4_K_M file: a faster prompt pass. Routed
  experts and dense projections stored as Q4_K / Q6_K run through F16 kernels
  that read the K-quant weights directly (`SUPERROC_FN_KQ_EXPERTS`,
  `SUPERROC_FN_KQ_DENSE`), and BF16 hyper-connection mixers are converted to
  Q8_0 at load (`SUPERROC_FN_HC_Q8`). All three are on by default; `=0` turns
  each off. Replies on this file change slightly (perplexity ratio 0.997
  and 1.002 against 0.22.2 on two test texts). On a Ryzen AI Max+ 395, new
  prompts of 1K / 2K / 8K / 32K tokens go from 1,580 / 1,387 / 1,366 / 1,469
  to 2,085 / 2,352 / 2,251 / 2,230 tok/s, and generation after them from
  77 / 71 / 79 / 73 to 89 / 85 / 92 / 83 tok/s.
- Qwen4-35B-A3B and Qwen3.8-Flash-Next: the n-gram table is held in host
  memory when there is room (`SUPERROC_FN_PLE_RESIDENT`: unset decides from
  free memory with a floor of `SUPERROC_FN_PLE_RESIDENT_FLOOR_GB`, default 24;
  `1` forces it, `0` reads rows from the file per prompt as before). Replies
  are unchanged. On the Qwen4 ROCmFP4 file a new 2K prompt is 32 % faster
  and a new 8K prompt 17 % faster.
- Qwen4-35B-A3B at very long context: the prompt pass no longer slows down
  past 262,144 tokens of context, with identical results. From 500,000 tokens
  of context, generation uses an exact two-stage block selection and reuses the
  drafter's selection (`SUPERROC_FN_SELECT_BOUND`,
  `SUPERROC_FN_MTP_REUSE_SELECT`, automatic; `=0` turns each off): 91.5 to
  about 96.5 tok/s at 804K tokens, replies identical. An opt-in switch,
  `SUPERROC_FN_WMMA_LONG_UNION=1`, makes the prompt pass 3 to 17 % faster past
  262,144 tokens; replies differ with it.
- Inkling 2 Mini: two exact switches for the multi-row verify pass are part of
  the family recipe (`SUPERROC_INK_MOE_PLAN`, `SUPERROC_INK_VATTN_SHARED`).
  Replies are identical; generation with the drafter is about 2 % faster.
- Ling 3: two exact prompt-pass switches are part of the family recipe
  (`SUPERROC_LING3_PF_GROUP_PAR`, `SUPERROC_LING3_PF_FUSE_SWIGLU`). Replies are
  identical; the prompt pass is 5 to 7 % faster.

### Fixed

- Ling 3: an identical repeated request is served from the prompt cache.
  Before, the whole prompt was evaluated again.
- Qwen4-35B-A3B and Qwen3.8-Flash-Next: a model still loads when the n-gram
  table cannot be held in memory in automatic mode.
- The BF16 weight conversion used by several prompt passes reports an error
  for a weight type it cannot decode instead of leaving the buffer unchanged,
  and a failed launch of the F16 K-quant kernels ends the request with an
  error.

## [0.22.2] - 2026-12-05

### Changed

- LFM2 and LFM2 MoE decode faster at long context: one-token attention reads
  each tile of the F16 key / value cache in one go (`SUPERROC_ATTN_LFM2_WIDE`,
  on by default for the LFM2.5 1.2B, 8B-A1B and 24B-A2B ROCmFP4 files,
  `--recipe off` turns it off). Token streams are identical. On a Ryzen AI
  Max+ 395, generation at 16K / 32K tokens of context goes from 165 / 135 to
  185 / 159 tok/s on the 1.2B file, 126 / 108 to 137 / 122 on 8B-A1B and
  80 / 68 to 87 / 77 on 24B-A2B.

### Added

- Lemonade model catalog: Qwen4-35B-A3B (ROCmFP4 file, vision projector, MTP
  sidecar, `--draft-tokens 2`) and Flint 1.1 (`--recipe tuned`).

### Fixed

- Lemonade shim: a model whose MTP drafter is a separate file (Qwen4-35B-A3B)
  now gets `--mtp-model FILE`; before, the engine refused to start it. A
  DFlash draft file is not passed as an MTP sidecar.
- Qwen4-35B-A3B: when a device allocation fails in the two-launch routed-expert
  path, the buffers that were already allocated are freed. Before, they were
  kept and the next call allocated over them.

## [0.22.1] - 2026-12-04

### Changed

- Faster MTP verify for Qwen4-35B-A3B ROCmFP4 files: the routed experts of a
  1- to 3-row verify batch run in two launches instead of three (gate, up and
  the quantization of their output in one, the down projection with two
  expert slots per wave), and the n-gram rows of the anchor and the first
  draft are read while the drafts are computed. Both are on by default for
  the [ROCmFP4 file](https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF)
  (`SUPERROC_FN_XPERT_FUSE`, `SUPERROC_FN_ROUND_OVERLAP`; `--recipe off`
  turns them off) and leave every value unchanged: replies, drafted and
  accepted counts and perplexity records are byte-identical. On a Ryzen AI
  Max+ 395 with `--draft-tokens 2`, the 3,231-token request is answered at
  99.9 tok/s instead of 95.7, and a mix of six shorter prompts at 90.9 instead
  of 87.2.

### Fixed

- The Qwen vision projector loads when stored as F16 or Q8_0 (the official
  Qwen4 projector is published as Q8_0); it was refused unless BF16.

## [0.22.0] - 2026-12-04

### Added

- Qwen4-35B-A3B (GGUF architecture `qwen4exp`) on the Flash-Next engine: the
  official GGUF files and ROCmFP4 builds, the MTP sidecar
  (`--speculative mtp --mtp-model FILE`), the vision projector, the `qwen4`
  pre-tokenizer and the Qwen4 chat template (thinking effort `xhigh`, `high`
  by default, `low`, `off`). Served prompt tokens equal llama.cpp's on plain,
  system, tool and multi-turn chats, and long-text perplexity on the official
  Q4_K_M is 5.0917 (llama.cpp: 5.0999 on the same windows). On a Ryzen AI
  Max+ 395 with the official Q4_K_M, its Q8_0 MTP file and
  `--draft-tokens 2`, a 3,231-token prompt is processed at 1,599 tok/s and
  answered at 72.6 tok/s; the
  [ROCmFP4 file](https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF)
  runs the same request at 2,716 and 95.5 tok/s with perplexity within 1 %
  of the Q4_K_M. `--draft-tokens 2` is the measured optimum for this model
  (the default is 7); drafted replies equal undrafted ones.
- `flint_agree` (build target, not part of `all`): teacher-forced agreement
  of a Flint-family file with a reference continuation, on the decode loop or
  in one prompt pass.

### Fixed

- Flint 1.1 with `--recipe tuned`: a 3,028-token prompt returned HTTP 500
  ("logit distribution contains no finite values"). In one layer its routed
  experts' gate x up products reach 1.2 million, which is past the F16 range
  even after the recipe's shift of 4. The F16 prompt route for routed experts
  now checks each call's output; a call that overflowed runs again at the
  next larger shift (4, 6, 8, then the grouped path). A call that stays
  finite is unchanged, so Flint 1.0 replies are byte-identical.
  `SUPERROC_MOE_F16_GUARD=0` turns the check off.
- `superroc bench` refused Flint ("flint requires the fp32 KV cache") and ran
  Glimmer, llama and LFM2 models with a different KV policy than
  `superroc serve`. Both now take the per-family policy from one place, and
  bench prints it as a `[Policy]` line.

### Changed

- The exact Flint switches now apply by default to the Flint and Flint 1.1
  PAS files (they share one storage layout): on both files the 20 greedy
  replies are byte-identical with and without them.

## [0.21.4] - 2026-12-03

### Fixed

- Inkling 2 Mini: a greedy reply could be worded differently from one run to
  the next. The decode attention's last block combined the other blocks'
  partial results without waiting for all of their waves, and read them from a
  cache that could still hold old lines. The same kernel is in every release
  since 0.21.0. At a draft width of 4 one machine changed about half of the
  replies to three of six code prompts; another changed about one drafted reply
  in 160. Replies now repeat, and a drafted reply equals the plain one (180 of
  180 on six code prompts). The speed is the same.
- Inkling 2 Mini with `SUPERROC_INK_QFOLD_USE=1` and the multi-row kernels
  turned off (`SUPERROC_INK_ROWS_MULTI=0`): verify rows read another row's
  activations.

## [0.21.3] - 2026-12-03

### Fixed

- Raon-1-mini: every reply was garbage in 0.21.0 to 0.21.2, through
  `superroc serve` (the 0.21.2 preview) and through the model's own tools. A
  merge had dropped the model's gate sign from a kernel it shares with Ling-3,
  so its decay gate was computed with the opposite sign. Replies are correct
  again, and the engine tracks its CPU reference at every block (cosine at
  least 0.998 on the quantized files; the broken builds read 0.92 after the
  first block and 0.50 at the logits). Ling-3 models were not affected and
  their arithmetic is unchanged.
- Raon-1-mini under `superroc serve` read prompts token by token unless
  `SUPERROC_RAON_BATCHED_PREFILL=1` was set (34 tok/s on a 1.9K-token prompt).
  The batched prompt pass is now the default; `=0` turns it off.
- Flint: two requests at once give the same replies as a lone request. Two
  sessions shared scratch state, and a long prompt was cut into other chunks
  when a second request waited. Two-session throughput costs about 2.7 %. Long
  prompts are now always cut the same way, so a long Flint reply can be worded
  differently from 0.21.2 (one of five test replies, the 6K-token one).
- Ling-3: `--speculative mtp` starts the server again.
- LFM2: the prompt checkpoint is taken inside the prompt pass, so a prompt no
  longer ends with a short pass of its own.
- `raon1_gpu_test` fails when the engine leaves its CPU reference and runs as
  the GPU test `raon1_engine_reference_test` (model file from
  `RAON1_TARGET_MODEL`, skipped without it). It used to print its failing rows
  and exit 0.
- The Raon-1-mini tools (`raon1_ppl`, `raon1_chat`, `raon1_dflash_bench`) link
  again.

### Changed

- Built-in recipes: a model file whose storage layout the family's exact
  switches were checked with gets them without any setting (Inkling 2 Mini
  A4H8X, Flint-M7, Ling-3.0-flash ROCmFP4). `--recipe tuned` adds the faster
  switches that are not bit-exact; see `docs/recipes.md`.
- Ling-3 with MTP on (`LING3_MTP=1`): drafting is no longer capped at 1,024
  prompt tokens. On Ling-3.2-air, 1.6K / 3K-token prose prompts decode at
  39.9 / 38.9 tok/s (33.6 / 33.1 with the cap) and code prompts up to 6.5K
  tokens about 10 % faster; prompts of 8K tokens and more are unchanged, and
  greedy texts are identical. `LING3_MTP_MAX_POS=<n>` restores a cap.
- Ling-3 and Raon-1 prompt attention packs rows across tokens and reads the
  next key slice ahead: one 512-token call at 10K keys 46 -> 23 ms (20 heads)
  and 23 -> 19 ms (32 heads), outputs byte-equal.
- Flash-Next drafts read the trunk's output head again, as the older builds
  did (3 to 4 % faster drafting; `SUPERROC_FN_DRAFT_HEAD=sidecar` keeps the MTP
  file's copy).

### Added

- Raon-1-mini under `superroc serve`: tool calls, and follow-up turns that
  reuse the prompt (2,560 of 2,624 tokens on the test conversation).
- Nanbeige 4.3 chat files: native ChatML rendering, reasoning and tool calls.
- Inkling 2 Mini: the newer DSpark drafter file loads.
- `inkling2_ppl` (perplexity) and `flint_ppl`'s per-token loss file.

In the `--recipe tuned` tier, or with their own variable; without either the
paths are unchanged:

- Inkling 2 Mini decode with the DSpark drafter: 49.3 to 56.1 tok/s on nine
  prompts (three summaries of 1K, 8K and 16K tokens, six code tasks). Wide
  expert kernels, control rows and a GPU-side drafter round
  (`SUPERROC_INK_ROWS2=13`), a draft width chosen by expected value
  (`SUPERROC_DSPARK_WIDTH=value`) and an early stop in the drafter. The verify
  pass equals the plain step bit for bit, so replies do not depend on drafting;
  against the older kernels replies can differ in wording (perplexity ratio
  0.998 and 1.0005).
- Raon-1-mini prompt pass: 1.9K / 13.6K-token prompts at 1,050 / 837 tok/s
  (Q4_K_M) and 1,100 / 880 (Q8_0), from 305 / 161 with the batched pass alone.
  Not bit-exact: perplexity within 0.15 %.
- LFM2 and LFM2 MoE prompt pass: attention on the matrix units
  (`SUPERROC_LFM2_PF_WMMA=1`) and F16 dense projections and routed experts on
  long chunks (`SUPERROC_LFM2_PF_F16DENSE=1`). 14K-token prompts, off / both:
  1.2B 3,730 / 6,870, 2.6B 2,100 / 3,510, 8B 2,910 / 6,520, 24B 1,740 / 3,725
  tok/s through the server. Not bit-exact: on 8K and 14K windows the perplexity ratio of both
  together is 1.000 on the 1.2B, 1.002 and 1.004 on the 2.6B, 1.0035 and 0.999
  on the 8B, 0.993 and 0.990 on the 24B.

Opt-in variables:

- Flash-Next: `SUPERROC_FN_COPY_VERIFY_ADAPT=1` (with
  `SUPERROC_FN_COPY_VERIFY_ROWS=N`) keeps a request's copy verify at 8 rows
  until a run of 17 accepted tokens shows it is copying, then widens it to N:
  copy-heavy edit prompts 116.7 to 190.6 tok/s with no loss on prose, texts
  identical.
- `SUPERROC_SERVE_INCREMENTAL_ADMIT=1`: a follow-up turn tokenises only its new
  tail (Flash-Next at 54K tokens: admission 21.8 -> 1.5 ms).
- Dense 27B: an 8-bit KV cache (`SUPERROC_KV8=1`) and the attention, verify and
  lookup switches of its recipes.
- Ling-3: bit-exact layouts for the prompt pass's routed experts and the decode
  step's head, dense rows and routed experts (`SUPERROC_LING3_PF_GROUP_PAR`,
  `SUPERROC_LING3_HEAD_BW`, `SUPERROC_LING3_DOWN_BW`, `SUPERROC_LING3_DENSE_BW`,
  `SUPERROC_LING3_GATEUP_FUSE`).
- LFM2: `SUPERROC_LFM2_SHORT_SPLIT=N` for the first token of short follow-ups.

### Known limits

- Raon-1-mini under `superroc serve` is still a preview.

## [0.21.2] - 2026-12-01

### Fixed

- Inkling 2 Mini image input with a drafter loaded (`--speculative dspark`,
  the setup on the model card): the prompt pass ran without the image, so the
  model read placeholder tokens and described something else. Image requests
  now see the image with the drafter loaded, on the first request, after other
  requests and in follow-up turns. Without a drafter, image input was already
  right.
- Ling-3 with MTP on (`LING3_MTP=1`): the server primed the MTP head one
  prompt row at a time, each a full head block with attention over the whole
  prefix, so served prompts slowed down with their length. The batched prime is
  now the default: 1.6K / 14K / 28K-token prompts went from 324 / 153 / 81 to
  602 / 501 / 402 tok/s with identical greedy texts. `LING3_MTP_PRIME_BATCH=0`
  keeps the old path.

### Added

All of these are opt-in; unset keeps the 0.21.1 behaviour.

- Ling-3: `SUPERROC_LING3_DECODE_FUSE=1`, exact fusions of the decode step;
  texts and perplexity identical. With all six, 1,194 to 722 kernel launches
  and 29.69 to 28.39 ms per token at 2K. `SUPERROC_LING3_DECODE_FUSE_MASK`
  selects them one by one; the default leaves out the shared-expert fusion,
  which is exact but slower on its own.
- Inkling 2 Mini: `SUPERROC_INK_BATCH_SESSIONS=1` decodes 2 to 8 concurrent
  sessions in one pass: total generation 45.3 to 54.3 / 71.0 / 84.8 tok/s at
  2 / 4 / 8 sessions, every session's text identical to the same request
  alone. With a speculative drafter loaded, sessions keep decoding one at a
  time (a one-time log line says so).
- Raon-1-mini (preview) runs under `superroc serve`, with prompt-cache reuse
  for follow-up turns. `SUPERROC_RAON1_MLA_WIDE=1` (with
  `SUPERROC_RAON1_MLA_ABSORB=1`) runs decode attention with every head in one
  workgroup per cache slice: 2K / 8K / 32K generation 36.3 / 27.5 / 14.4 to
  40.8 / 38.2 / 32.3 tok/s, texts identical. Long prompts are still slow
  (about 160 tok/s at 14K tokens).

## [0.21.1] - 2026-11-30

### Fixed

- `superroc serve -j 2` (or more) no longer routes Inkling 2 Mini, LFM2,
  Flint, Llama or attention-only Glimmer models into the Qwen batched decode
  path, which they do not have and which page-faulted the GPU. These families
  now run their sessions one at a time.
- Flint's opt-in int8 KV cache: its quantize kernel computed the cache half
  with the wrong stride, so restoring a long context wrote past the int8 cache
  (a GPU page fault at 32K positions), and the prompt pass left the values
  unquantized.

### Added

All of these are opt-in; unset keeps the 0.21.0 behaviour.

- Qwen3.8 Flash-Next: `SUPERROC_FN_COPY_VERIFY_ROWS=16|32|64|96|128` lets a
  single session's prompt lookup check up to that many copied tokens in one
  pass (8 by default). Copy-heavy edits went from 122 to 393 tok/s at 128,
  with output identical to plain decoding and general chat unchanged.
- Inkling 2 Mini: `SUPERROC_INK_DSPARK_RESUME=1` keeps DSpark drafting on
  follow-up turns after a prompt-cache restore (turn-2 decode 44.9 to
  51.7 tok/s); `SUPERROC_INK_MOE_F16_TR=128` runs the prompt-pass MoE GEMMs on
  128-token tiles (+2.3 % at 2K, outputs byte-identical);
  `SUPERROC_INK_DSPARK_SAMPLED=1` drafts for sampled requests (a measurement
  option: slower than plain decoding at temperature 1.0).
- Flint: `SUPERROC_FLINT_ATTN_SWAWIN=1`, a split-K attention partial
  specialised for the 513-token sliding window (outputs byte-identical; decode
  72.9 to 74.1 tok/s after a 1.5K-token prompt).
- Ling-3: `SUPERROC_LING3_HEAD_LAST=1` runs the LM head only for the prompt's
  last chunk and `SUPERROC_LING3_CHUNK_MAX=<n>` lifts the 512-token prompt
  chunk limit (texts and perplexity unchanged).
- DFlash: `SUPERROC_DFLASH_P_MIN=<p>` for drafters without a confidence head
  stops each draft at the first token whose top-1 probability is below `p`,
  and runs a plain step when nothing is left.

## [0.21.0] - 2026-11-30

### Added

- Inkling 2 Mini (`inkling2_loop`): the looped 26.4B-A3.4B mixture-of-experts
  model with its vision tower (`--mmproj`), DSpark drafting for greedy requests
  (`--speculative dspark`) and the template's reasoning-strength setting. Model
  card: [docs/models/inkling-2-mini](docs/models/inkling-2-mini/README.md).
- Ling-3.2-air (`bailingmoe3` with the 3.2 tensors): Q4_0, Q4_1, Q5_0, Q8_0 and
  Q6_K weights on the integer WMMA prompt GEMMs and Q8_1-integer decode dots,
  the 3.2 vision projector, NFC tokenizer normalization and MTP drafting.
- Ling-3 MTP, all opt-in: `SUPERROC_LING3_VERIFY_MULTIROW=1` checks a draft
  with every weight read once (each row byte-equal to its single-row kernel);
  `SUPERROC_LING3_MTP_CACHE=1` keeps prompt-cache reuse on with MTP (the MTP
  state is saved and restored with the cache); `SUPERROC_LING3_MTP_SAMPLED=1`
  drafts for sampled requests with lossless rejection sampling
  (`SUPERROC_MTP_SAMPLED_TOPK` sets the draft width).
- Raon-1-mini engine (`raon1`, preview): delta-rule and gated MLA layers,
  four-stream hyper-connections and a 128-expert MoE, with a batched prompt pass
  and loading of its DFlash drafter. It is not yet served by `superroc serve`.
- `qwen35moe` prompt passes can take the F16 route: `SUPERROC_MOE_F16_MIXERS=1`
  for the attention and linear-attention projections, `SUPERROC_MOE_F16_EXPERTS=1`
  for routed experts in chunks of 128 rows or more.
- Inkling 2 Mini decode and prompt switches, all opt-in and measured with
  identical greedy texts: `SUPERROC_INK_DECODE_KFAST=1` (same-order rewrites of
  six latency-bound decode kernels), `SUPERROC_INK_PREFILL_CHUNK=4096` (4,096-row
  prompt passes) and `SUPERROC_DSPARK_PRIME_BATCH=1|2` (the drafter is primed in
  batches at prefill).
- Flint decode fusions, all opt-in and byte-identical:
  `SUPERROC_FLINT_FUSE_QKROPE=1`, `SUPERROC_FLINT_FUSE_ROUTER=1`,
  `SUPERROC_FLINT_FUSE_QUANT=1` and `SUPERROC_FLINT_FUSE_RESADD=1` (1,057 to 828
  launches per token; decode 69.1 to 72.6 tok/s after a 1.5K-token prompt with all four).

### Changed

- A sampled request on a greedy-only drafter runs the plain decode step from
  the start and skips the drafter prime at prefill.
- The DSpark drafter never drafts over zeroed or stale drafter rows (skipped
  upkeep, forced tokens, cache-hit restarts) and resets its session after a
  failed inject.

## [0.20.4] - 2026-11-27

### Added

- Releases include a prebuilt Linux x86-64 archive for ROCm 7.2 on gfx1151,
  `superroc-<version>-linux-x86_64-rocm7.2-gfx1151.tar.gz`, with a
  `SHA256SUMS` file. A nightly build of `main` is published as the `nightly`
  pre-release on every night that `main` has changed. Both are built by
  `.github/workflows/binaries.yml` with `tools/release/build-linux.sh` and
  `tools/release/package-linux.sh`.
- `tools/lemonade/setup.sh` sets up Super Roc as a Lemonade backend in one
  step: it checks the machine, builds and installs Super Roc, points Lemonade
  at it and adds the Super Roc model list. `--dry-run` shows the steps and
  `--undo` switches Lemonade back to its own llama.cpp.
- The Lemonade model list adds Qwen3.5-4B-Post-Reasoning,
  XLL-Acts-Qwen3.5-9B, Qwen3.5-4B-Flexible-Chat-Template (MTP),
  Qwen3.5-4B-Kazakh-OptimizedTokenizer, Player-1-35B-A3B, Apodex 1.1 mini
  ROCmFPX Q8_0 (plain and AGENT) and Ornith-1.5-35B-A3B ROCmFPX Q8_0 AGENT.
- A project website, published from the README with GitHub Pages.

### Changed

- An installed or unpacked binary finds its data files (the evaluation suite
  and the MiniMax H3 source manifest) beside itself, under `../share`, so a
  release archive works wherever it is unpacked.
- Release builds carry no file paths of the machine that built them.

## [0.20.3] - 2026-11-24

### Added

- `qwen35moe` models with stock K-quant or Q8_0 routed experts now load and
  serve: Q4_K, Q5_K, Q6_K and Q8_0 routed experts (gate and up of one type)
  with Q8_0 shared experts, as in common Q4_K_XL MoE GGUFs, and ROCmFPX Q8 MoE
  files, whose experts convert to Q8_0 at load. Routed experts run on the mmq
  MoE kernels with expert ids kept on the GPU; the shared expert runs as one
  batched Q8_0 GEMM per prefill chunk. ROCmFP4 MoE files keep their existing
  path, and any other type mix is refused at load with every tensor's type
  named. Qwen3.6-35B-A3B UD-Q4_K_XL on a Ryzen AI Max+ 395: perplexity 7.58
  on an 11K-token technical document (context 4096; llama.cpp on the CPU:
  7.60), prompt 1,401 tok/s at 512 tokens, decode 60.5 tok/s.
- The Lemonade model list adds Rewrite3-27B, Qwen3.6-27B-Curiosity,
  Qwen3.5-9B-Post-Reasoning, Zenotron-Mini-0.5-Multilingual, Ornith-1.5-9B
  ROCmFPX AGENT, Muse-Glimmer-30B ROCmFPX Q8_0 (and AGENT), Qwen3.8-27B ROCmFPX
  Q8_0 (and AGENT) and the Qwen3.8-Flash-Next ROCmFP4-FAST builds (base,
  Uncensored and Uncensored imatrix).

## [0.20.2] - 2026-11-23

### Added

- Q8_0_ROCMFPX (GGUF type 103) files load: each block (32 int8 values and one
  UE4M3 scale byte) is converted to Q8_0 once at load, without loss, and the
  converted weights are registered with the GPU in place. A repacked model's
  artifact identity is hashed from its source file, so restarts reuse the
  cached digest.
- Qwen3.8-Flash-Next: ROCmFP4 and ROCmFP4-FAST builds whose embedding table
  and per-layer embedding table are also ROCmFP4 now load.
- Muse Glimmer accepts the pretty-printed copy of its chat template, which
  renders byte-identical to the pinned one.
- The Lemonade model list adds Qwen3.5-27B-Post-Reasoning and Summerwise-27B.

### Fixed

- The serve architecture probe reads metadata only, so a model file is no
  longer fully processed twice during load.

## [0.20.1] - 2026-11-23

### Fixed

- LFM2 family: the prompt cache now keeps the conversation up to the
  generation framing, so a follow-up turn reuses the whole previous prompt
  (a 4,818-token turn now reuses 4,815 tokens; it reused 4,096).

### Added

- LFM2-24B-A2B and LFM2-8B-A1B chat templates (the first LFM2 template's tool
  list and tool-result markers) are recognised and rendered.

## [0.20.0] - 2026-11-23

### Added

- `serve llm --accept-any-model-name`: requests may name any model, as with
  llama-server. Launchers that forward their own model name (Lemonade's
  llama.cpp slot) need it.
- `serve --cors-origin ORIGIN`: send CORS headers for ORIGIN (`*` for any).
- `SUPERROC_REASONING_LOOP_GUARD=<min>:<max>:<repeats>` (for example
  `16:512:3`): an opt-in stop for temperature-0 reasoning loops. While a
  request is still reasoning, the guard fires when the last `repeats` copies
  of one `P`-token block repeat exactly for some `P` in the range, then emits
  the same forced reasoning end a token budget would so the model answers
  instead of looping into the token cap. Unset keeps the fast argmax path
  byte-for-byte; a malformed value fails server startup, each firing logs one
  server line, and the request's completed line carries `loop_guard_fired=0|1`.
- `SUPERROC_REASONING_CLOSE_MESSAGE=<text>` (or `--reasoning-close-message
  TEXT`, which wins): when the reasoning budget or the loop guard forces the
  end of reasoning, the message tokens emit first, then the forced end, then
  the answer. Tokenized once per process with the normal tokenizer; unset
  keeps today's forced end byte for byte.
- `SUPERROC_REASONING_BAN=<word>,<word>,...` (for example
  `Wait,wait,Hmm,hmm,Alternatively,alternatively`): while a request is still
  reasoning, a banned raw argmax falls back to a masked host selection
  (greedy takes the next best, sampled requests renormalise without the
  banned tokens); answers are never affected. Unset, or a ban no token ever
  hits, keeps today's text and decode speed.
- `SUPERROC_CANONICAL_CACHE=1`: a conversation gets the same reply whether the
  server saw it turn by turn or reads the whole history in one request (after
  a restart, an evicted checkpoint, or on another server). A finished request
  leaves only its prompt checkpoints and the next request reads the previous
  reply as prompt; dense Qwen prompt passes take one kernel route at every
  size; Flash-Next prompts are cut and checkpointed only on multiples of 64
  rows with at least 16 rows on both sides, where a cut does not change the
  state, its half-precision projections keep one summation order, and the
  checkpoint before the prompt end is frozen inside the last pass, so the
  switch costs no extra pass there; llama-family models send a one-row
  prompt pass through the batch kernels and read attention keys in one
  sweep; Qwen MoE models needed the cache rule only.
  Measured on 36 agent turns at temperature 0, live against a freshly
  started server, with 3,650 to 4,700 tokens of context: Qwen3.8-27B-UD-Q4_K_XL
  36 of 36 identical replies (34 without the switch), Qwen3.8-27B ROCmFP4 36
  of 36 (31 without), Qwen3.8-Flash-Next ROCmFP4 36 of 36 (29 without),
  Qwen3.8-Flash-Next-UD-Q4_K_XL 36 of 36 (28 without), KAT-Coder-V2.5-Dev
  ROCmFP4 36 of 36 (29 without); with short contexts Nanbeige4.3-33B-Base 36
  of 36 (33 without). See "The same reply for the same
  history" in [the cache guide](docs/KV-CACHE.md).
- `tools/repro/live_vs_cold.py` and `tools/repro/growing_prompt.py` run the
  same-reply checks against Super Roc or any OpenAI-compatible server and
  exit 0 only when every reply matches. `GET /props` reports
  `canonical_cache`, and the request log carries `canonical=1` under the
  switch. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
- Flash-Next ROCmFP4 files whose attention query/key/value tensors use the
  17-byte block layout (recipe overlays do) take the fused projection and
  convolution kernel again: prompt processing 2.6 % faster at 32,000 tokens
  and 3.0 % at 4,000 on a Radeon 8060S, with the same logits bit for bit.
  `LFN_SSM_FUSED_FAST=0` restores the separate kernels.

- The server keeps GPU-registered host memory where the kernel does not move
  it. On an integrated Radeon every move of such a page (memory compaction,
  swap) stops the process's GPU queues until the range is mapped again; with
  the page cache full that cost up to 0.9 s per load and up to 0.5 s on a
  first request. The runtime now starts with `HSA_USERPTR_FOR_PAGED_MEM=0` and
  `GPU_PINNED_MIN_XFER_SIZE=1048576` unless those are already set, and the
  server pins what the runtime registers by itself while a model loads
  (`event=runtime_memory_pinned`). See "Host memory the driver tracks"
  in [the server guide](docs/SERVER.md).

- The server warms up at load: one short greedy generation runs through the
  normal request path before the server listens, so the first request does not
  pay for kernel code, decode graphs, draft buffers and fresh scratch pages.
  It is a raw-text prompt that reuses nothing, leaves no state behind and is
  not counted in the request metrics. `--no-warmup` skips it.

- A dense Qwen model file that carries its own MTP block (Qwen3.8-27B GGUFs
  with a `nextn` block) is its own draft file: `--speculative mtp` no longer
  needs `--mtp-model`, and with no speculative option the server drafts with
  the block (`speculative=mtp-auto` in the load line). `--speculative off`
  serves without a drafter. `/health` reports the mode and the p-min in force.
- The request log carries `prefill_tail_ms`: the draft catch-up and prompt
  snapshot that run after the first token.

- Model recipes: a `superroc-recipe.json` beside the model file carries a tuned
  setup (engine variables, sidecar files such as an int4 route or a tensor
  overlay, and tuning flags). `--recipe auto` loads it from the model's folder,
  `--recipe FILE` names one, `--recipe off` (the default) ignores it. Flags on the
  command line take precedence over the recipe. A recipe is limited to tuning: its
  flags are the speculative-decoding, prompt-lookup, prefill-chunk, thinking and
  sampling options only, so it cannot set the listen address, port, sessions, API
  keys, model, served name, a limit, a timeout, a cache budget, the log level, or
  the trace and disk-cache paths. It cannot set a variable that names a program
  or an output file, a diagnostic switch, or a path through a setting; its files
  must be regular files next to it, for the engine's input-file variables only,
  and the recipe itself at most 1 MiB. A variable the build does not read is
  skipped and reported. `/props` reports what the recipe
  changed. See [docs/recipes.md](docs/recipes.md).
- Responses carry llama.cpp-style `timings` (prompt and predicted token counts,
  milliseconds and tokens per second), so clients and benchmark tools written for
  llama-server read them unchanged.
- OpenAI `logprobs`: chat completions with `top_logprobs` 0–20, streamed beside
  `delta` as OpenAI does; legacy completions with `logprobs` 0–5. A token that is
  part of a multi-byte character is reported as U+FFFD with its exact `bytes`
  (chat) or as `bytes:\xNN` (completions). Requests that do not ask for log
  probabilities do no extra work per token.
- OpenAI `stop` accepts up to 16 strings.
- `/props` reports the serving environment: GPU architecture, ROCm version, kernel
  and whether compute-wave save/restore is available.
- Image input on the Qwen3.5/3.6 MoE family (35B-A3B and 122B-A10B projectors) and
  on the dense 9B and 2048-wide sizes, in addition to Qwen3.8-27B and Flash-Next.
- `SUPERROC_TAIL_CAPTURE=N` takes a second prompt checkpoint N tokens before the
  end of the prompt inside the same prefill pass, so a follow-up that changes only
  the last turn restores from it instead of re-reading the whole prompt. With
  `SUPERROC_CANONICAL_CACHE=1` there is one restore point and N moves it that
  many rows further from the prompt end.
- Streaming responses send a data-chunk heartbeat while a long prefill runs, so
  proxies with idle timeouts keep the connection open.

### Security
- Message text on the Llama, Ling 3 and DeepSeek V4 Flash chat paths can no
  longer become a control token: client text that spells one is read as
  characters, so a message cannot forge a turn or role boundary. Prompts
  without such text tokenize exactly as before.
- The same holds for a response-format description and schema, which the
  server copies into the structured-output instruction: on every chat path
  their text stays characters, while the server's own tool-call delimiters
  stay tokens.
- Streaming errors, image errors and voice websocket errors send fixed texts
  to the client; the cause is written to the server log only.
- JSON-schema intersection charges a work budget for every node it walks
  and every member it compares, so a `$ref` with wide sibling objects is
  rejected in milliseconds instead of costing close to a second each time.
- No CORS headers are sent unless `--cors-origin` is given. Before, every
  response allowed any origin, so any web page could use a local server that
  had no API key.
- A request that fails with an internal error gets the fixed message
  "internal server error"; the cause stays in the server log.
- `/props` reports file names, not absolute paths, for the model and recipe
  files.
- JSON-schema `response_format`: the work spent intersecting `$ref`/`anyOf`
  branches is capped, so a small schema can no longer expand into billions of
  nodes.

### Speed

- MTP on a dense Qwen file. The draft block's K-quant, BF16 or F32 matrices
  are re-encoded as Q4_0 at load, a quarter of the bytes each draft step reads
  (`SUPERROC_MTP_DRAFT_Q4=0` keeps BF16). When the MTP file is the model file
  the draft uses the model's token embedding and output head instead of a
  second copy of both. The draft catches up on the prompt in batches for every
  prompt length (a prompt of up to 257 tokens ran the whole block once per
  token after the first token). A draft ends at the first token the head gives
  less than `SUPERROC_MTP_PMIN` (default 0.40 on a dense block; the probability
  is computed on the device over the draft vocabulary), and without
  `--draft-tokens` a dense block drafts up to 4 tokens per step. The batched catch-up
  scratch holds 1,024 rows and the buffers of the full-block catch-up are
  allocated on first use.

- Prefill on dense ROCmFP4 Qwen3.8 models can run FFN gate and up and attention
  gate, q and qkv through the 4-bit matrix unit. Turn it on with a route weights
  file made for the model file: `SUPERROC_INT4_WEIGHTS=FILE`.
  `SUPERROC_INT4_TENSORS=ffn_gate,ffn_up,...` narrows the tensor list.
- Flash-Next prefill can run the linear-attention query/key/value and gate
  projections and the shared expert's gate and up projections through the
  4-bit matrix unit, with a route weights file made for the model file
  (`SUPERROC_INT4_WEIGHTS=FILE`). On a Radeon 8060S with 7 routed experts a
  24,850-token prompt takes 4.3 % less time and a 3,270-token prompt 3.6 %
  less; perplexity on a 32,768-token text is 6.671 with the route and 6.702
  without. The route is not loaded under `SUPERROC_CANONICAL_CACHE=1`.
- Flash-Next reads mixer down projections stored as ROCmFP4 type 101 beside
  Q8_0 up projections on the fused prompt route and with a decode kernel of
  their own: a token pass without a drafter is 2.7 % faster than with the
  Q8_0 form.
- Qwen3.8 Flash-Next greedy requests with a presence, frequency or repeat
  penalty draft through the small draft head like other greedy requests (the
  target verifies every draft with the same penalties, so the text is the
  same). On a Radeon 8060S with presence penalty 1.5 on 200 GSM8K questions:
  every reply identical, median decode 72.5 tokens per second instead of
  65.3. `LFN_MTP_SUBSET_PENALTIES=0` restores the full head.
- Flash-Next decode switches with bit-identical logits:
  `SUPERROC_FN_PREP_ATTN_SPLIT=1`, `SUPERROC_FN_FUSE_MOE_COMBINE=1`,
  `LFN_VERIFY_ATTN_SHARED=1`; together 1.4 % faster decode with the MTP head
  on a Radeon 8060S. `SUPERROC_FN_MIX_FP4Q8=1` and `SUPERROC_FN_GDN_FP4Q8=1`
  save quantization launches but change the logits slightly.
- `SUPERROC_ROUTED_EXPERTS=N` routes N experts per token in the trunk of a
  mixture-of-experts model; the draft head keeps the file's count.
- `SUPERROC_TENSOR_OVERLAY=FILE` reads the tensors in a small GGUF in place of the
  model file's copies.
- Flash-Next accepts a Q8_0 router and prices a draft row lower when a request
  decodes alone.
- MoE verification reads each expert weight row once for up to 8 rows and runs one
  launch per stage for all rows of a layer.
- Qwen3.8-27B verification shares each KV tile across rows in groups of up to eight
  and reduces every row's score of a token together (bit-identical results).
- FP4 verification rows run at the memory limit, one wave per group.
- MTP: drafts for sampled, penalized and constrained requests; the head's FP4 and
  Q8 matrices stay packed on the GPU; draft attention reads the FP16 K/V; a
  `qwen35moe` model takes a sidecar head with `--mtp-model`.
- `--prompt-lookup` copies draft tokens from the session's own text when it repeats.
- DFlash and DSpark skip prompt rows outside the drafter's window, inject context
  in one batched GEMM, and use a trimmed draft vocabulary for greedy rounds.
- LFM2 and Flint verify draft rows in one batch.
- The prompt checkpoint is taken inside the prefill pass, and the first token is
  published as soon as the pass computes it.
- Short prompt chunks read raw FP4 weights directly.
- Flash-Next takes its intermediate prompt checkpoints where a prefill pass
  already ends. A checkpoint on the 2,048-token grid used to split the pass it
  fell in, and two narrow passes with a capture between them run slower than
  one wide pass: on a Radeon 8060S a 3,252-token prompt prefilled in 1.78 s as
  2,048 + 1,204 rows and prefills in 1.61 s as one pass (2,034 tokens per
  second), a 24,832-token prompt in 13.0 s instead of 13.4 s. A prompt that
  fits in one pass has no intermediate checkpoint; the stable-prefix, tail and
  learned checkpoints are unchanged.
- Flash-Next's last prompt pass takes up to 512 rows beyond the 4,096-row
  chunk (128 before), so a prompt that ends a few hundred rows past a chunk
  has no short closing pass. Late in a long prompt a pass of a few hundred
  rows costs about 0.2 s. On a Radeon 8060S a 24,850-token prompt prefills in
  13.05 s instead of 13.32 s; a 3,270-token prompt is unchanged.

### Changed

- Chat `stop` strings (and Messages `stop_sequences`) are matched in the
  answer, not in the reasoning that precedes it. Before, a stop string that
  the model happened to write while thinking ended the reply with empty
  content. A stop string that contains the reasoning end tag is still matched
  everywhere.

- The reported prefill time (`timings.prompt_ms`, `Server-Timing`,
  `usage.superroc`) ends at the first token. Work that runs after it inside
  the prefill pass (draft catch-up, prompt snapshot) is no longer counted as
  prompt time.
- `SUPERROC_MTP_PMIN` gates on the probability of the drafted token under a
  softmax over the rows the draft head scores, and no longer turns the draft
  vocabulary trim off.

- The previous engine name is gone: its binary links, environment-variable and
  CMake-option fallbacks, Python import paths and stored-name readers are removed.
  Use the `superroc` names.
- `--spec-plain-rates` is removed.
- The upstream project's changelog, its model records for models this project
  does not ship, and its cache design notes are no longer carried. This file now
  records this project's own history; [NOTICE](NOTICE) and
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) name the upstream project.

### Fixed

- `--speculative mtp` with `--draft-tokens` above 7 on a Qwen model is refused
  at load. It was accepted, and the first request whose draft reached 8 tokens
  failed with HTTP 400 (`Qwen verification has incompatible sessions or token
  counts`).

- A Flash-Next file or overlay with ROCmFP4 mixer down projections and Q8_0
  up projections read the down projection past its buffer on prompt passes of
  96 rows or more.

- Raw `/v1/completions` adds the BOS token when the GGUF asks for it
  (`tokenizer.ggml.add_bos_token`).
- Ling-3 stop sequences match on the exact text stream.
- Ornith-1.5-122B prompts past 16K tokens: its full attention runs on the WMMA
  prefill kernel instead of the scalar fallback, whose shared memory passed the
  device limit at that depth.
- Flash-Next keeps its FP4 scratch buffers alive across captured graphs when a
  request grows the batch.
- KV casts of planes larger than 2^32 elements.
- A server started with `--prompt-lookup` and no drafter can persist its disk cache.
- The FP4 group scan no longer uses stack scratch.
- An MTP file that carries its own `token_embd` or `output` tensor of another
  size than the model's is refused at load instead of being read past its end.
- The FP4 MoE gate/up kernel launches one block per expert row; expert widths
  that are a multiple of 32 but not of 64 no longer run blocks past the last
  row.
- The DFlash selector checks its head and tail bounds before it launches.
- The Nix package source includes `tools/`, whose sources CMake names, and its
  install check no longer looks for a second binary.
- `THIRD_PARTY_NOTICES.md` names this project's license folder
  (`share/licenses/superroc`) and build option (`SUPERROC_BUILD_TOOLS`).
