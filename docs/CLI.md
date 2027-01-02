# Command-Line Interface

The `superroc` executable provides terminal interfaces for:

- Interactive conversations.
- One-shot prompt testing.
- Piped and scripted generation.
- Testing a locally loaded runtime without HTTP.
- Testing an already running OpenAI-compatible server.

Terminal generation and HTTP serving share model runtimes, tokenizers, and
sampling. The HTTP scheduler also manages concurrent requests and persistent
prompt caching.

## Functionalities

This is an exhaustive list of functionalities and features offered by the superroc cli, the mapping between features and flags is not documented here and should be discovered using the `--help` command to avoid divergences between the implementation and the documentation.

The supported modalities are LLM, image, video, and audio (TTS, ASR).
`superroc serve image` provides [Qwen-Image-2.1 generation and editing](models/qwen-image-2.1/README.md).

### LLM or text

`superroc serve loom` starts the [AMD Loom package server](LOOM.md) for a local
text program and its declared tokenizer, weights and execution preset.

**Model identity**

- `mmproj` (`--mmproj FILE`) — the vision projector of a model that reads
  images (Qwen, Qwen4-35B-A3B, Inkling 2 Mini, NemoChonk, Ling-VL). A model without
  vision input refuses it at load (for example `flint does not support
  vision`). `--mmproj off` starts without images on models that find the file
  beside the model by themselves (Qwen3.8-27B, Flash-Next, Qwen4-35B-A3B).
- `--companions auto|off` — load the drafter and tower next to the model.
  `auto` is the default for `loom-gguf:`, `off` for a plain path. A plain
  path with `auto` uses `*.gguf` files beside the model. A command-line or
  recipe drafter or tower flag wins over the bundle entry it replaces.
- `acceptAnyModelName` (`--accept-any-model-name`) — accept any `model`
  value in text requests, for launchers that forward their own model name.
- `servedModelName` — the name the server reports to clients (for example in
  `/v1/models`). In practice: what your client's "model" field should say.
  Purely cosmetic, it does not change which weights are loaded.

**Size and memory**

- `context` — maximum context capacity; memory use depends on the model and
  the number of resident sessions.
- `--no-warmup` — skip the short generation the server runs after loading a
  text model. The warm-up takes the first-use costs (kernel code, decode
  graphs, draft buffers, fresh scratch pages) off the first request; it is
  not counted in the request metrics. Without it, a model that cannot answer
  is refused at the start, with the reason.
- `--strict-warmup` — exit at the first failure of the warm-up, with no
  retry. Without it, the warm-up is tried once more, and a model that still
  cannot answer is refused at the start, with the reason.
- `prefillChunk` — prompt tokens processed between active decode steps in
  HTTP serving. Model runtimes choose their own internal prefill batch sizes.
- `maxTokens` — maximum number of tokens a request may generate. In practice:
  stops a model that rambles forever.
- `--stream-interval VALUE` — how many tokens one message of a stream carries:
  `token` (default), `step`, `end`, or a number N of at least 1. A request's
  `stream_interval` wins over it. See
  [How often a stream sends](SERVER.md#how-often-a-stream-sends).

**Sampling (how the next token is picked)**

- `temperature` — randomness of the choice. Low (for example
  0.2) gives predictable, repetitive answers; high (1.0+) gives varied,
  creative ones. Greedy decoding is the low extreme.
- `topP` — only consider the smallest set of tokens whose probabilities add
  up to P (nucleus sampling). In practice: a "keep only plausible tokens"
  filter; lower means safer output.
- `topK` — only consider the K most likely tokens. The same idea as `topP` but
  with a fixed count instead of a probability mass.
- `minP` — discard tokens whose probability is below a fraction of the best
  token's probability. A modern alternative to `topP`/`topK` that stays
  consistent across models.
- `minKeep` — always keep at least N candidates after those filters. In
  practice: prevents the filters from ever leaving just one choice, so the
  sampler keeps working as intended.
- `seed` — fixed random seed. Same seed plus same prompt gives the same output,
  which makes runs reproducible, whatever a server answered before. Compare
  only runs with the same drafter: a drafter draws more random numbers, so the
  words of a sampled reply differ. `serve` takes the drafter of the model file
  by itself, `prompt` and `chat` do not; `--speculative off` turns it off.
- `repeatPenalty` — makes tokens that already appeared less likely. In
  practice: the anti-loop knob, stops "the the the the".
- `repeatLastN` — how far back the repeat penalty looks. Larger windows catch
  loops that build up over long outputs.
- `frequencyPenalty` — a penalty that grows the more often a token has already
  been used. Reduces word-for-word repetition.
- `presencePenalty` — a flat penalty for any token used at least once. Pushes
  the model toward new words and topics even if it used each only once.

**Reasoning models**

- `think` (`"on"` / `"off"` / `"auto"`) — whether the model produces its
  visible thinking before answering. In practice: off for quick chats, on
  for hard problems. Auto uses the model default: enabled for Qwen3.8 and
  DeepSeek V4 Flash.
- `reasoningEffort` (`"auto"`, `"minimal"`, `"low"`, `"medium"`, `"high"`,
  `"xhigh"`, `"max"`) — model instructions controlling reasoning depth,
  not a token limit. Auto selects Qwen `xhigh` or DeepSeek `high`; more effort
  can increase response time and generated tokens.
- `chatTemplateKwargs` (`--chat-template-kwargs JSON`) — the same defaults
  by their chat template names, a JSON object with any of `enable_thinking`,
  `thinking`, `thinking_mode`, `thinking_option`, `reasoning_effort`,
  `reasoning_strength`, `thinking_budget` and `preserve_thinking`.
  `reasoning_strength` is the template's own level: Inkling 2 Mini takes
  `minimal`, `low`, `medium`, `high` (its maker's default; the server starts at `low`), `xhigh`, `max` or a number
  above 0, up to 0.99, and Muse Glimmer and Qwen4 read it too. `none`, `off`
  and zero turn thinking off, which has no effect on a
  [model that always thinks](SERVER.md#reasoning-controls). `--think`, `--reasoning-effort`,
  `--preserve-thinking` and `--reasoning-budget` win over a key that says
  something else. The log names such a key, a key that the server does not read
  and a wrong value, which is ignored.
- `reasoningBudget` (`--reasoning-budget N`) — reasoning tokens before the
  end of reasoning is forced: -1 (default) no limit, 0 none.
- `preserveThinking` (`"on"` / `"off"` / `"auto"`) — whether earlier turns'
  thinking is kept in the conversation history. In practice: keeping it can
  help follow-up questions that build on the previous reasoning, at the cost
  of eating context.

**Disk cache**

- `cacheRamBytes` (`--cache-ram-bytes N`) — RAM budget of the prompt cache.
  The default (0) is half of free RAM, at most 32 GiB.
- `cacheFloorBytes` (`--cache-floor-bytes N`) — host RAM the RAM cache always
  leaves free. The default is the smaller of 20 GiB and a sixth of the
  machine's memory; on NemoChonk, Gemma 4, Raon 1 and Ling 3 a container also
  keeps a sixth of its own limit free. 0 turns the floor off. Below the default
  floor the cache
  still keeps 0.5 GB while 4 GiB stay free, but not below one given here.
  By default the last 4 GiB stay with the system, even when the cache then keeps
  less.
- `cacheDisk` — an on-disk cache of computed prompt state, reused across
  requests and restarts. In practice: repeated or shared prompts get much
  faster; costs disk space. On by default (`auto`): a per-model directory
  under the user cache dir, sized from the loaded model (room for 16
  checkpoints of 24K tokens, 8 to 32 GiB, at most a quarter of the free space);
  unwritable or too small falls back to RAM only with a warning. `off` turns the tier
  off; an explicit directory keeps the strict behaviour. Give each Flash-Next
  server its own directory: one Flash-Next server owns it, and a second one
  falls back to RAM with a warning instead of failing.
- `cacheDiskBytes` — the maximum size of that cache on disk; when set, it
  replaces the automatic size. Flash-Next also
  counts unfinished writes, and lowering it removes its oldest checkpoints
  (by creation) at the next start.
- `cacheDiskStagingBytes` — RAM used to move cache entries to and from disk.
  Flash-Next streams entries of any size through a 1 MiB buffer by default;
  other models need it to hold a whole entry. See
  [the server guide](SERVER.md) for the defaults.

**Speculative decoding**

A draft model proposes tokens for the target model to verify. Greedy decoding
must reproduce the target's tokens; sampled decoding must preserve the target's
distribution, but need not match an autoregressive run's sequence for the same
seed. Speed depends on acceptance and verification cost.

- `speculative` — `dflash2`, `dspark`, `mtp`, `dflash2+mtp` or `off`.
  HTTP serving supports all four; each family accepts only some and refuses
  the others at load: `dflash2` for Qwen3.8-27B, Flint, Inkling 2, LFM2 and
  llama-family files; `dspark` for DeepSeek V4 Flash and Inkling 2; `mtp`
  for models with a supported MTP head, and for Qwen4-35B-A3B `mtp`
  with `--mtp-model`; `dflash2+mtp` for Qwen4-35B-A3B with `--dflash-model`
  and `--mtp-model`. With no value, a Qwen model file that carries its own MTP
  block is served with `mtp` (a mixture-of-experts file only when the block's
  experts are in Q8_0), and a server given `--dspark-model` uses
  `dspark`; every other model is served without a drafter.
- `dflashModel` — path to the DFlash2 companion draft.
- `dsparkModel` — path to the DSpark support GGUF (DeepSeek V4 Flash) or the
  Inkling 2 Mini DSpark drafter.
- `mtpModel` — path to the MTP draft model. Not needed when the model file
  carries the MTP block itself. Ling 3 models draft only with the MTP block
  inside the model file: `--speculative mtp` turns it on (the same as
  `LING3_MTP=1`), `--draft-tokens` pins its draft length, and `mtpModel` is
  refused.
- `draftTokens` — maximum tokens drafted per step. Wider drafts go faster
  when the guesses are accepted and waste work when they are rejected. The
  default is 7, and 5 for `dflash2+mtp`; MTP drafts 4 on dense Qwen models, 3 on
  `qwen35moe` models, 7 on Gemma 4 31B and 5 on Gemma 4 26B when no value is
  given. MTP on the Qwen family takes at most 7.
- `draftPolicy` (`"fixed"` / `"adaptive"`) — DFlash2 block-length policy;
  defaults to adaptive.
- `minDraftTokens` — minimum draft length where supported. DFlash2, the
  DeepSeek DSpark drafter and the MTP drafter of Qwen4-35B-A3B and Flash-Next
  require the default of one.
- `promptLookup` (`--prompt-lookup`) — copy draft tokens from the session's
  own text when it repeats: code that is edited, a quoted passage, a table.
  It is on by default beside a draft model for Qwen3.8-27B and the other Qwen3.5-type models, the
  35B mixtures, LFM2.5, Flint, Nanbeige, Muse Glimmer, Inkling 2 Mini, Gemma 4 and NemoChonk;
  `--no-prompt-lookup` turns it off, also where a recipe asks for it. Without a draft model it is on for
  the 35B mixtures, unless `--speculative off` is given, and has to be asked for elsewhere. A pair of drafters (`dflash2+dspark`) and MiniCPM5 do not take it.
  Qwen4-35B-A3B and Flash-Next turn copy drafting on with it beside `mtp`; beside
  `dflash2+mtp` it is refused at load. A file that the prompt shows with line numbers (a number, then
  a tab, `:`, `|` or an arrow) is copied without them; `SUPERROC_LOOKUP_NUMBERED=0` turns that off.
  A reply that writes such a file escaped also copies the prompt as inside a JSON string; `SUPERROC_LOOKUP_ESCAPED=0`
  turns that off, on by default. The text of a reply never changes.
  Requests with a temperature copy from their prompt too, with exact sampling; `SUPERROC_LOOKUP_SAMPLED=0` leaves them
  to the draft model. Requests that run together still share their draft steps and the reads of the draft model;
  `SUPERROC_LOOKUP_BATCH=0` drafts them one after another.
  Where the text ends in a short pattern that it already shows twice in full (table rules, zeros, repeated rows), the copy
  goes on with the pattern; `SUPERROC_LOOKUP_PERIODIC=0` stops it at the end of the text.
  `serve llm --help` does not list this flag; `prompt`, `chat` and `bench` do not take it.

**Recipe**

- `--recipe family|tuned|auto|PATH|off` — the engine switches a model runs
  with. `family` turns on the exact speed switches built in for the model's
  family; without `--recipe` they are on for a file whose storage layout
  they were checked with; `tuned` adds the family's quality-gated ones, which
  are also on by default for a model file that passed with them; `auto`
  also loads the recipe beside `--model`, `NAME.recipe.json` or `superroc-recipe.json` (engine variables,
  sidecar files and tuning flags) and applies what [`superroc tune`](#tune)
  stored for the model; a path loads that recipe file; `off`
  applies nothing. The command line and the environment take precedence over
  a recipe file, which takes precedence over the built-in switches.
  `superroc recipe MODEL.gguf` prints what applies to a file. See
  [Model recipes](recipes.md).

**NPU**

- `--npu off|auto|on` controls prompt processing. The default is off.
  Auto tries supported paths. On also tries preview adapters. Both keep
  the GPU fallback and firmware checks. See [NPU](NPU.md).

**Speed settings (environment variables)**

Read once when the model loads. The model cards give the values measured for
each model.

- `SUPERROC_ROUTED_EXPERTS=N` — mixture-of-experts models (`qwen35moe`,
  Qwen3.8 Flash-Next): route N experts per token in the main layers instead of
  the file's count. An MTP draft head keeps the file's count. Fewer experts
  read fewer weights per token and cost some quality: check the model's
  perplexity before relying on a value.
- `SUPERROC_EXPERT_FLOOR=SHARE` — Qwen4, Qwen3.8 Flash-Next and NemoChonk:
  a routed expert that holds less than this share of its token's routing
  weight counts as nothing (the expert with the largest probability always
  stays). In reply passes its weights are not read either, so a pass takes
  less time; NemoChonk prompt passes keep the same experts at the same
  speed, with the weight zeroed. Off by default. Replies change (and
  NemoChonk prompts too): check the model's perplexity before relying on a
  value.
- `SUPERROC_EXPERT_KEEP=N` — the same models: at most N of a token's routed
  experts count, the heaviest ones. Unlike `SUPERROC_ROUTED_EXPERTS` it leaves
  the file's number of slots alone, so every fused reply kernel still runs.
  Same quality as routing N experts.
- `SUPERROC_FN_DRAFT_RANK=N` — Qwen3.8 Flash-Next only: the drafter ranks its
  word list on the first N columns of every row (256, 512 or 768; anything else
  off), then computes the best `SUPERROC_FN_COMPACT_K` rows exactly; the first
  4096 rows and the words of the request are always exact. Drafts only, replies
  do not change. N=512 measured 80.1 against 78.3 tokens a second with the same
  accepted drafts.
- `SUPERROC_EXPERT_TAIL=SHARE` — Qwen4 and Qwen3.8 Flash-Next: the lightest
  experts of a token count as nothing while together they weigh at most this
  share of the token's sum (the first expert always stays, at most 0.5). In
  reply passes their weights are not read either, so a pass takes less time;
  prompts keep their speed. Off by default. Replies change: check the model's
  perplexity before relying on a value.
- `SUPERROC_TENSOR_OVERLAY=FILE` — read the tensors of a small GGUF in place
  of the model file's tensors of the same name and shape; their types may
  differ. Several files join with ';' (`A.gguf;B.gguf`) and apply in order, so
  the later file wins a tensor both hold. The engine cannot tell one file of
  a model from another, so use an overlay only with the file it was made for.
  Flash-Next loads
  `ffn_gate_inp` and `ffn_gate_inp_shexp` as one tensor: an overlay must give
  both the same type. The overlay is for the model file: a draft model, an MTP
  head or a vision projector in another file is read as it is.
- `SUPERROC_INT4_WEIGHTS=FILE` — run the prefill GEMMs of the dense
  K=hidden projections through the 4-bit matrix unit, with weights from a
  route file made for that model file. Dense ROCmFP4 Qwen3.8 models
  (`qwen35`): FFN gate and up and attention qkv, gate and q. Qwen3.8
  Flash-Next: the linear-attention qkv and gate projections and the shared
  expert's FFN gate and up; a projection the route holds runs on the route
  instead of the fused qkv|gate GEMM. With
  `SUPERROC_CANONICAL_CACHE=1` the route is not loaded. The engine checks
  the layer count, the width and the size of each tensor in the file, and
  refuses a file that does not fit the model; it cannot tell two model
  files of the same shape apart, so use a route file only with its own
  model file.
- `SUPERROC_INT4_TENSORS=LIST` — with `SUPERROC_INT4_WEIGHTS`: a
  comma-separated subset of `ffn_gate`, `ffn_up`, `attn_qkv`, `attn_gate`
  and `attn_q` (dense Qwen) or `ssm_qkv`, `ssm_gate`, `attn_qkv`,
  `ffn_gate_shexp` and `ffn_up_shexp` (Flash-Next); default: every tensor
  the route file holds.
- `SUPERROC_TAIL_CAPTURE=N` — also checkpoint the prompt N tokens before its
  end (rounded down to 64) when at least 512 new tokens precede that point,
  so a follow-up that changes only the closing lines restores from there.
  On Flash-Next, N up to 192 is captured inside the same prefill pass. For a raw
  completion, whose prompt ends where the conversation is saved, that is not
  always possible: the prompt is then read in two passes, and the last digits
  can differ from one pass. With
  `SUPERROC_CANONICAL_CACHE=1` there is one restore point, and N moves it
  that many rows further from the prompt end; values up to 176 keep it
  inside the last pass on Flash-Next.
- `SUPERROC_CACHE_INPASS_GRID=1` — Qwen4-35B-A3B and Flash-Next with an MTP
  drafter: the checkpoints inside a long prompt are taken without ending the
  prompt pass, so a prompt of up to 16,896 tokens runs as one pass. The
  checkpoints and the reply stay the same. On by default for Qwen4-35B-A3B;
  `0` ends a pass at each checkpoint.
- `SUPERROC_INPASS_CHECKPOINT=0` — Qwen3.8 9B and 27B, the Qwen MoE models,
  Flint, Flint 1.1, North Mini Code and MiniCPM5: a prompt pass ends at each
  position the conversation cache saves.
  By default the prompt runs in whole passes and is saved afterwards.
- `SUPERROC_CANONICAL_CACHE=1` — a conversation gets the same reply whether
  the server saw it turn by turn or reads it in one request: a finished
  request leaves only prompt checkpoints, the next one reads the previous
  reply as prompt, Qwen prompt passes take one kernel route at every size
  (for a mixture of experts the slower one, without the 16-bit experts), and Flash-Next prompts are cut only where the cut does not change
  the state. See "The same reply for the same history" in
  [the cache guide](KV-CACHE.md) for what it covers and costs.
- `SUPERROC_FN_PREP_ATTN_SPLIT=1`, `SUPERROC_FN_FUSE_MOE_COMBINE=1`,
  `LFN_VERIFY_ATTN_SHARED=1` — Qwen3.8 Flash-Next decode: prepare attention
  from split Q/K/V projections in one launch, form the MoE epilogue's result
  in the combine kernel, and let a verify batch of 2 to 8 rows read each K/V
  tile once. All three give the same logits bit for bit. Together on a
  Radeon 8060S with the shared MTP head and 5 draft tokens: 1.4 % more
  decode tokens per second (measured for release 0.20.0). Since 0.22.4 the first two (the attention prep also
  as `SUPERROC_FN_FUSE_ATTN_PREP`) are family switches: set by default for a
  file of a checked storage layout, and by `--recipe family` for any
  Flash-Next file ([Model recipes](recipes.md)). Every Flash-Next variable
  is listed in the [Flash-Next guide](models/qwen3.8-flash-next/README.md#settings).
- `SUPERROC_FN_MIX_FP4Q8=0`, `SUPERROC_FN_GDN_FP4Q8=0` — Qwen3.8 Flash-Next
  decode: the mixer (or linear-attention) epilogue writes the Q8_1 rows the
  following FP4 projections read, with the same rounding as the stand-alone
  quantizer (on by default, logits unchanged); `=0` turns each fold off and
  quantizes in a separate launch.
- `LFN_MTP_SUBSET_PENALTIES=0` — Qwen3.8 Flash-Next: greedy requests with a
  presence, frequency or repeat penalty draft through the full draft head
  again (by default they use the small one, like other greedy requests).
- `SUPERROC_REASONING_LOOP_GUARD=<min>:<max>:<repeats>|off` — stop for a
  thought that repeats itself, for example `16:512:3`. While the reply is
  still reasoning, the guard fires when the last `repeats` copies of one
  `P`-token block repeat exactly for some `P` in [`min`, `max`], counting
  only tokens this request generated, then emits the same forced reasoning
  end a token budget would so the model answers normally. Unset or empty, the
  server's own guard is on: a block of up to 512 tokens four times in a row,
  shorter blocks more often (at least 128 tokens together), and blocks without
  a letter or digit never. `off` turns it off. Greedy requests stay on the raw
  argmax path until a guard fires. A malformed value fails server startup. Each
  firing logs one server line, and the request's completed line carries
  `loop_guard_fired=0|1`.
- `SUPERROC_REASONING_DECIDER=observe` records repeated reasoning and, for
  lettered questions, when the choice appears stable. Unset, empty or `off`
  disables it. Server startup rejects any other value. Only a request can
  ask for intervention. See [Reasoning decider](SERVER.md#reasoning-decider).
- `SUPERROC_REASONING_ANSWER_WATCH=<times>:<gap>` — opt-in stop for a thought
  that has its answer and goes on, for example `3:200`: the reasoning end is
  forced when the thought stated the same letter A to J or whole number `times`
  times in a row, each at least `gap` characters apart. Beside the loop guard or
  alone; greedy requests keep their fast path as with it. A malformed value fails
  server startup, and the completed line carries `answer_watch_fired=0|1`. See
  [Reasoning controls](SERVER.md#reasoning-controls).
- `SUPERROC_TEXT_CALLS=1` — Gemma 4: a tool call that the model starts to write
  as text becomes a call of the model's own form. See
  [Function calling](SERVER.md#calls-written-as-text). Off by default.
- `SUPERROC_GLIMMER_THOUGHT_EOT=0` — Muse Glimmer: lets a turn end right behind
  its first thought, as the model wrote it. By default a reply goes on to its
  answer or call.
- `SUPERROC_GEMMA4_THOUGHT_FORM=0` — Gemma 4: leaves the token behind
  `<|channel>thought` as the model wrote it. By default it is the line break.
- `SUPERROC_REASONING_OPEN_MESSAGE=<text>` (or `--reasoning-open-message TEXT`,
  which wins) — words at the very beginning of every thought, at the end of the
  prompt, for models whose prompt opens the thought. Unset or empty writes none.
- `SUPERROC_THINK_LOG=<absolute path>` — one JSON line for every finished reply
  that held a thought, with the thought itself. It holds the content of
  conversations: for the owner of the machine, off unless it is set.
- `SUPERROC_REASONING_CLOSE_MESSAGE=<text>` (or `--reasoning-close-message
  TEXT`, which wins) — words in front of the reasoning end that the reasoning
  budget, the loop guard or the answer watch forces, counted inside the budget.
  Unset leaves it to the model (Gemma 4 has a sentence of its own, the others have
  none), empty writes none, and a request's `reasoning_budget_message` wins. See
  [Reasoning controls](SERVER.md#reasoning-controls).
- `SUPERROC_REASONING_BAN=<word>,<word>,...` — opt-in ban for reasoning, for
  example `Wait,wait,Hmm,hmm,Alternatively,alternatively`. At startup each
  word matches the vocabulary tokens whose decoded text, with leading
  whitespace removed and trailing `,.!?:;` removed, equals the word exactly
  (case-sensitive); the per-word token counts log one line each. While the
  reply is still reasoning, a banned raw argmax falls back to a masked host
  selection (greedy takes the next best, sampled renormalises without the
  banned tokens). Answer tokens are never banned, unmatched words log and
  continue, and unset keeps every request on today's path and speed.

**Server limits (protecting the machine from clients)**

- `maxPending` — maximum requests waiting in the queue. Over the limit,
  clients wait or are refused rather than exhausting memory.
- `maxPendingPerClient` — the same cap but per client IP. It defaults to
  `maxPending`; set it lower so one client cannot hog the whole queue.
- `requestTimeoutMs` — requests are killed after this many milliseconds. In
  practice: prevents stuck requests from holding GPU sessions forever.
- `stallTimeoutMs` — the server exits as `device_lost` when generation makes
  no progress for this many milliseconds, so the service manager restarts
  it. Off unless set; at least 60000.
- `maxOutputBytes` — maximum response size per request.
- `maxBufferedOutputBytes` — maximum generated-but-not-yet-delivered output
  buffered for one request; protects against slow clients.
- `maxBufferedOutputTotal` — the same buffer budget across all requests.

**Diagnostics**

- `trace` — a file that receives every text request body, the prompt as the
  model reads it, the raw generated text and the reply sent back, as JSON
  Lines. In practice: turn it on to see why a client received broken output,
  then delete the file, because it holds whole conversations. See
  [content trace](SERVER.md#content-trace).

- `logProgress` (`--log-progress`) — log live prompt and generation progress;
  needs `--log-level` `info` or `debug`.

**Hardware**

- `cpu` — CPU reference execution for supported models in `prompt` and
  `chat`; unavailable in HTTP serving.

### Video

Use `superroc serve video --model DIR` with an operator-supplied MiniMax H3
checkpoint directory. `--root DIR` is where jobs and their results are kept
(default `video-jobs`), `--ttl SEC` how long a finished result stays (default
3600) and `--manifest PATH` replaces the pinned checkpoint manifest. The
routes are listed under `/v1/videos` in the [server reference](SERVER.md).

### Audio (TTS and ASR)

Use `superroc serve tts --model DIR --context 4096` for synthesis or
`superroc serve asr --model DIR --context 1024` for transcription. Each process
loads one checkpoint; llama-swap can route both services under one API URL.
The Nix helper uses the same `modality`, `model`, `context`, and
`servedModelName` fields.

`--context` reserves the model's token capacity. ASR applies that capacity
per audio chunk, so long files do not require one enormous context. The
standalone `superroc transcribe` command also uses `--model` and `--context`;
`--prompt` supplies optional transcription hints.

**Voices**

- `voices` — named voice presets built from reference WAVs. Each entry is
  either a bare reference WAV (its transcript is read from a `.txt` sidecar
  file beside it) or the `--voice` / `--voice-text` / `--voice-lang` triple:
  the reference WAV, its transcript (inline text or a path to a file holding
  it), and an optional default language for that voice. In practice: clients
  pick a voice by name in the request, for example `{"voice":
"narrator_ita"}`, without shipping audio; the optional language means the
  caller does not need to repeat it. Voices require a TTS checkpoint.

```sh
superroc serve tts \
  --model models/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_eng=/audio/clear-english-voice.wav \
  --voice-text narrator_eng=/audio/clear-english-voice.txt \
  --voice narrator_ita=/audio/clear-italian-voice.wav \
  --voice-text narrator_ita="Questo racconto e' cresciuto..." \
  --voice-lang narrator_ita=italian
```

### Server options (all modalities)

These apply to every modality, before or after the subcommand:

- `host` / `port` — where to listen (`-i` / `-p`). In practice: set
  `--host 0.0.0.0` if you serve from inside a container, or the published
  port will not answer. Use `--host ::` to listen on IPv6 and IPv4 together.
  Without the flags the server reads `HOST` or `SUPERROC_HOST` and `PORT` or
  `SUPERROC_PORT`, then uses `127.0.0.1` and 8080.
- `sessions` (`-j`) — preallocated GPU request sessions. In practice: more
  sessions means more requests can compute at once, at the cost of memory
  per session. This option applies to LLM serving; image and speech servers
  use their own bounded queues.
- `maxConnections` — maximum simultaneous HTTP connections. In practice:
  clients beyond the limit queue or are refused instead of piling up.
- `maxRequestBytes` — maximum request body size. In practice: matters mostly
  for ASR, since requests carry whole audio files (the audio benchmark used
  32 MiB).
- `apiKey` — if set, requests require `Authorization: Bearer <key>`, except the
  probes `GET /health` and `GET /ready`. Browser CORS preflight (`OPTIONS`) remains unauthenticated.
  `--api-key-file PATH` reads the key from the first line of a file instead
  (not together with `--api-key`).
- `corsOrigin` (`--cors-origin ORIGIN`) — send CORS headers that allow
  ORIGIN (`*` for any origin); by default none are sent.
- `--allowed-hosts NAMES` — further host names, separated by commas, under which
  a server on localhost without a key answers; needed behind a reverse proxy
  that passes its own name on. `*` lets every name and every web page in
  ([details](SERVER.md#authentication-and-exposure)).
- `logLevel` (`--log-level <error|warn|info|debug>`, default `info`) — how much
  the server logs. In practice: `debug` is the level that explains a stalled
  client, because it also shows health polls, admission refusals with the limit
  that rejected them, and cache candidate decisions. `verbose` (`-v`) is
  shorthand for `--log-level=debug`; passing both is a usage error. The tier is
  a threshold all the way down, and the `event=listening` startup confirmation
  is INFO-tier, so `warn` and `error` boot and stop silently. Prompt text,
  message bodies and the API key are never logged at any level; only the
  separate, opt-in `trace` file records content. Debug admission lines do name
  the client by the peer IP address of its connection. See
  [server logs](SERVER.md#troubleshooting-logs).

## Commands

Every command takes `--runtime hip|hrx`: the GPU runtime. `hip` is the default;
`hrx` is AMD's newer, experimental one ([HRX.md](HRX.md)). `SUPERROC_RUNTIME`
sets the same.

```text
superroc serve
superroc chat
superroc prompt
superroc eval
superroc bench
superroc logits
superroc video
superroc transcribe
superroc diagnose
superroc recipe
superroc tune
```

`serve` starts the OpenAI-compatible server. `chat` maintains an interactive
conversation. `prompt` executes one request and exits. `eval` grades the pinned
DS4 capability questions through an already running OpenAI-compatible server.
`bench` measures model execution, `video` runs MiniMax H3 generation,
`transcribe` runs native Qwen3-ASR-1.7B speech recognition, `diagnose` runs
non-interactive system and hardware diagnostics, and `recipe MODEL.gguf` prints
a model file's family, tensor types and built-in switches (see
[Model recipes](recipes.md)). `tune MODEL.gguf` finds the fastest prompt kernels
for this machine (see [Tune](#tune)).

All commands support `--help`; `superroc --version` (or `-v` as the first
argument) prints the version. Inside `serve llm`, `-v` means `--verbose`.
Unknown options and invalid combinations return an error instead of being
ignored. `prompt`, `chat` and `bench` take no `--recipe`, `--context` or
`--prompt-lookup`; they apply the same default as `serve` (the exact family
switches, and the tuned ones for a model file that passed with them),
or the mode set by `SUPERROC_RECIPE`.

Ctrl-C, `SIGTERM` and `SIGHUP` end `prompt`, `chat` and `bench` when the GPU has
finished the work it already has, at most 5 seconds later. A second signal ends them
at once. The exit status names the signal, as without the wait. How the server ends
stands in [SERVER.md](SERVER.md).

### Server mode

SuperROC can be run as a server exposing OpenAI-compatible API HTTP endpoints, activated based on the model served.

```sh
superroc serve --host 0.0.0.0 --port 8080 llm --model /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
# or
superroc serve tts \
  --model ./models/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_ita=./audio/clear-italian-voice.wav \
  --voice-text "narrator_ita=Questo racconto e' cresciuto..." \
  --voice narrator_eng=./audio/clear-english-voice.wav \
  --voice-text narrator_eng=./audio/clear-english-voice.txt
```

Several flags are offered by the command, they won't be documented here to avoid having the out of sync. If you need more information please use the help command

```sh
superroc serve --help
# or
superroc serve llm --help
```

### Diagnose

SuperROC can self detect if everything is correctly configured to be able to run, such as drivers, groups, permissions, etc.

### Tune

A few prompt kernels exist in two or three forms that return the same bits. Which form is the fastest depends on the
machine: its power limit, whether an IOMMU stands before the GPU, its memory. `superroc tune` measures them once:

```sh
superroc tune MODEL.gguf               # measure and store the result
superroc tune MODEL.gguf --show        # print the stored result
superroc tune MODEL.gguf --forget      # delete it
superroc serve llm --recipe auto --model MODEL.gguf   # use it
```

It reads a prompt of 4,096 tokens three times with every form, each time in a process of its own, forth and back
(A B B A), so that a machine that slows down on the way slows down for all of them. A form replaces the default when it
is at least 1 % faster and the gain is more than three times the spread of the default's own runs. Nothing else on the
GPU may work meanwhile: the command stops and says so when another program does. `--minutes N` (10) is the time after
which it begins no further choice; the first one is always measured. One of our test machines took 2 minutes for
Muse Glimmer 1.5 and 5 for Qwen3.8 27B.

| Model family | Switch | Values tried |
|---|---|---|
| Muse Glimmer | `SUPERROC_FP4_DOWN_PAIRS` | `1`: two row tiles of the down product share the fetch of the activations |
| Qwen3.8 27B and other dense models of its family | `SUPERROC_QWEN_FP4_LANE` | `1`: the lane kernel takes products of every width, `6144`: up to 6,144 columns. The default is the first without an IOMMU and the second with one |
| the same | `SUPERROC_QWEN_FP4_LANE_ORDER` | `4,4,4` and `8,8,8`: how many blocks of tokens read the weights together (default `4,4,8`) |

These are kernels for 4-bit ROCmFP4 tensors; for other files and families there is nothing to choose.

The result stands in `$XDG_CACHE_HOME/superroc/tune` (or `~/.cache/superroc/tune`), one file for each model file. It
belongs to the GPU, the driver version, the state of the IOMMU, the engine version and the model's size and storage
layout. When one of them changes, the server says so in one line and starts with the defaults. A changed power limit is
not noticed: run the command again. `--recipe auto` applies the result with one line in the log; it then also starts a
model without a `superroc-recipe.json` beside it. A switch that you set yourself, or that the model's recipe sets, stays
as it is, here and in the measurement.

### Benchmarks and Evaluations

Two utilities are shipped with superroc to quickly verify the speed of a model (`bench`) and the accuracy of it (`eval`).

`bench` loads every text model that `serve llm` loads, and two paths measure them:

| Model families | How `bench` runs them |
|---|---|
| Qwen3.5 / 3.6 / 3.8 dense and mixture files, Flint, Muse-Glimmer, Inkling 2, LFM2, Llama, North, MiniCPM5 | the shared executor, with the policy of the family |
| Qwen4 and Qwen3.8-Flash-Next, DeepSeek V4 Flash | their own model package |
| Gemma 4, NemoChonk, Raon-1, Ling 3, and Inkling 2 with `--speculative dspark` | loaded as `serve` loads them; each row is one request of token IDs |

On the last path a `pp` row gives the prompt tokens that were computed over the prompt time, and a `tg` row the tokens
behind the first one over the decode time. The first token of a reply comes with the prompt. One uncounted run warms up
each row. For a depth (`-d`) the prompt cache holds the depth, as in a chat. When the cache of a family kept an earlier
position, the row also covers the tokens between the two, and a line on stderr says how many. `-c` above 1 and
`--validate-prefill` are refused there.

Without `--speculative` a row runs without a drafter, also for a file whose own draft block `serve` would take by
itself. `bench` never copies from the prompt; `serve` does beside a drafter (see `--no-prompt-lookup` in [SERVER.md](SERVER.md)).

```sh
superroc bench -m gemma-4-26B.gguf -p 512,2048 -n 128 -r 3
superroc bench -m gemma-4-26B.gguf --speculative mtp --mtp-model gemma-4-26B-mtp.gguf -n 256
superroc bench -m nemochonk.gguf --speculative mtp -n 256   # the file holds its own draft block
```

The prompts are a fixed pattern of token IDs, not text. A drafter guesses such a reply better or worse than real text:
compare drafted speeds with each other, and measure a drafter on requests of your own.

`bench --json` also prints the timed runs behind each row as one line of JSON.

### Logits

`superroc logits --model MODEL.gguf --ids TEXTS --out DIR` writes, for every
text, one file `window-<w>.bin` of little-endian float32 logit rows and one
file `window-<w>.ids.json` with the token ids of that text. A row is the
vocabulary of the model. By default the last id of a text gives no row, so a
text of N ids writes N-1 rows; `--all-rows` writes a row for every id.
`--path prompt` (the default) reads each text with the prompt pass.
`--path reply` reads the first token as a prompt and then one reply step per
token. `--recipe tuned` (the default), `exact` or `off` chooses the family
switches. `--context N` sets the context. `manifest.json` is written last;
its presence means the run finished.

`--ids` is a file, or `-` for standard input. The first character that is not
a space chooses the form. JSON lines are objects with an `ids` array and an
optional integer `w` (the name; otherwise the line index). Other fields are
ignored. Plain lines are `N ID ID ... ID`, and the line index is the name.

```sh
superroc logits --model model.gguf --ids texts.jsonl --out logits-out
```

With a vocabulary of 248,320, one row is 248,320 x 4 bytes = 1 MB, and a text
of 1,000 tokens is about 1 GB.

It reads Qwen4, Qwen3.8 Flash-Next and 27B, MiniCPM-V and MiniCPM-o, Muse
Glimmer, Flint, Inkling 2, Gemma 4, NemoChonk and LFM2 files. Drafting is off,
so every row comes from the model itself. A tensor overlay is taken from
`SUPERROC_TENSOR_OVERLAY`, as for every other command.
