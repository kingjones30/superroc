# Changelog

Notable user-facing changes to Super Roc are recorded here. Releases follow
[Semantic Versioning](https://semver.org/) under the compatibility policy in
[the release guide](docs/RELEASING.md).

## [0.29.0] - 2027-01-01

### Added

- MiniCPM-o 5.5 35B (OpenBMB): text, thinking, tool calls and pictures, and it hears and speaks. Recordings go in as
  `input_audio`; `modalities: ["text", "audio"]` answers with text and voice, `/v1/audio/speech` reads a text aloud. A
  voice is made from one short recording.
- Hy4.1 Flash (Tencent): text, tool calls and thinking, with the DFly2.1 drafter (`--dflash-model`). One file in ROCmFP4
  beside its word table, which stays on the disk and is read row by row.

### Improved

- Output layers in ROCmFP5 (5.25 bits) for Muse Glimmer 1.0 and 1.5 and the dense Qwen3.5 / Qwen3.8 family.
- Long chats on Qwen3.8 27B, the other dense Qwen models and Inkling 2 Mini go on at once even when the memory for
  saved chats is too small for a full copy. Second question of a 30,000-token chat in such a limit: 0.4 s to the first
  word on the 27B, before 48 s; 0.2 s on Inkling, before 14 s. The light copy lasts until another chat needs the session.
- NemoChonk reads pictures more than twice as fast (a 1600 x 1200 photo: 5.7 s to the end of the reply, before 12.4 s)
  and more exactly, with 0.28 GB less memory. `SUPERROC_VISION_FUSED=0` is the old way.
- Qwen4, Qwen3.8 and Qwen3.8 Flash-Next read large pictures faster (a 3200 x 2400 photo on Qwen4: 10.8 s to the end of
  the reply, before 13.1 s).
- Flint and the 35B-A3B models (Ornith 1.5, MiniCPM-V 4.7 and others of their family) answer prompts of every length. A
  last part of 4,097 to 5,120 tokens could end with an internal error.
- MiniCPM5 15B, which uses sixteen experts a word, answers prompts of more
  than 2,048 tokens.
- Lemonade catalog: six main models (Qwen4, Qwen3.8 27B, both Gemma 4, Flint 1.1, Inkling 2 Mini) point to their
  current files, with draft model, picture reader and the tuned settings of each file. Flint 1.1 comes from its own
  page and drafts now. (#9)
- Flint, and the Cohere MoE models that share its code: the sliding-window layers keep a rolling window instead of the
  whole context. Flint 1.1 with 131,072 tokens of context takes 18 GB instead of 44 GB, with the same replies. (#9)
- Responses API: a conversation goes on when a client sends reasoning items back without a summary, with a null or empty
  one, with the full text in `content`, or with a text only another provider can read. An input item of a type the
  server does not know is left out with one line in the log instead of refusing the request, and tools that Codex
  announces in an input item (`additional_tools`) count like the tools of the request.
- `/health`, `/ready` and `/metrics` answer while every connection is busy, so a supervisor does not restart a server
  that is only at work.
- With `--cors-origin`, a web page may send the headers its client library needs (`x-stainless-*`, `x-api-key` and
  others); before, only three were allowed and the browser stopped the request.
- A prompt that is longer than the context is refused with the words that coding programs look for (`prompt is too long:
  N tokens > M maximum`), on every route. They then shorten the conversation by themselves and go on instead of stopping.
- Qwen4 (`qwen4exp`) runs the GGUF files of others: experts in the IQ types, Q3_K and Q2_0 stay small (4.6 bits a
  weight, without loss) and take the same fast kernels as Q4_K. Unsloth Dynamic 3.5 and GSQ-RCO files were tested; the
  [model page](docs/models/qwen4-35b-a3b/README.md) lists the memory each needs. Any other readable type is converted to
  Q8_0 once at load. (#10)
- Qwen4 and Qwen3.8 Flash-Next files with an output matrix in Q8_0 or Q5_K pick the next token in two stages by
  themselves, as those in Q6_K do. A GSQ-RCO IQ2_S file replies 1.6 times as fast. `SUPERROC_FN_SPLIT_HEAD_Q8=0` reads
  the whole matrix for every token. (#10)
- The next message of a long conversation uses the saved copy also when it comes while that copy is still being written
  to the disk. On a server that holds many conversations, a program that answers at once had its whole conversation read
  again.
- A saved conversation that cannot be loaded from the disk is read again from its text, and the log names the reason.
  Before, the request could end with an internal error.
- A drafter file the `--speculative` mode never reads gets one line on stderr saying which mode would read it;
  `--speculative off` stays silent.
- Thinking models that work on code about chat formats write `</think>` also inside a thought, in quotes or as a word of
  a sentence. That no longer ends the thought: before, the rest of it reached the client as the answer, and tool calls
  that the thought only quoted could be made. (Qwen4, Qwen3.8, Qwen3.8 Flash-Next)
- A thought that shows how a tool call looks no longer makes that call. The model opens a real call with one token of its
  own; a tag spelled out in the thought is text. (Flint, Qwen4, Qwen3.8, Ling 3)
- NemoChonk drafts also while a thinking limit or the repeat guard follows the thought: such replies are about 60 %
  faster.
- NemoChonk answers in the form of any JSON schema, also about a picture. Before, it took `json_object` only.
- NemoChonk makes the tool call that a client requires: behind its thought only a call may follow. Inkling 2 no longer
  opens another thought in front of a required call by writing the tag out letter by letter.
- Inkling 2 Mini files with the finer 4-bit scales start without their recipe too.
- Our published files of Flint 1.1, Inkling 2 Mini, NemoChonk, Qwen4 and Flash-Next get their speed switches without
  `--recipe`. `--recipe auto` also finds `NAME.recipe.json` for `NAME.gguf`, and the server names a recipe that lies beside
  the model and is not used.
- Muse-Glimmer reads pictures about four times as fast (a 1600 x 1200 photo: 7.7 s, before 33.4 s) and needs 17 GB less
  memory for it. `SUPERROC_VISION_FUSED=0` is the old way.
- Muse-Glimmer makes the tool call that a client requires: it thinks once and then calls. Before, one reply in eight could
  fill up with empty thoughts.
- Gemma 4 makes the tool call that a client requires (`tool_choice` `required` or a named function). Before, it could
  answer in words and the request ended with an error.
- Qwen4, Qwen3.8 and Qwen3.8 Flash-Next read pictures faster: a photo of 3200 x 2400 takes Qwen4 13 seconds instead of 61
  to the first word, smaller ones about half as long as before, and the picture is read more exactly.
- Inkling 2: the pictures of a chat are read once, not again with every message.
- Inkling 2 reads photos of any size: one above its limit (6.5 megapixels) is made smaller instead of refused.
- Inkling 2 and Muse-Glimmer: a chat keeps its prompt cache when its first picture arrives. Before, the whole conversation
  was read again.
- A model that always thinks keeps half of a short reply for a call that the request requires (`tool_choice`), as it does
  for a required format. Before, a long thought could use up the reply.
- Two requests are written at once by default where the memory allows, so a short question no longer waits for a long
  reply: 0.3 seconds instead of 8 with Qwen4 35B. `--sessions 1` keeps it at one; Gemma 4 always writes one at a time.
- With one session a short question no longer waits until a long prompt is read: the long prompt steps aside, the
  question is answered, and reading goes on where it stopped.
- A thought that repeats itself word for word ends by itself, and the model answers. Such a loop ran on to the end of the
  reply before, unless `SUPERROC_REASONING_LOOP_GUARD` was set; `off` turns the guard off.
- A reply always keeps room for its answer: with a reply length, the thought ends in time (after half of a reply below
  512 tokens). Before, a small `max_tokens` could go to the thought alone and the answer stayed empty. With tools the
  last quarter stays, up to 8,192 tokens, so a coding program gets its call even when the model thinks for very long.
- A thought that reaches its limit ends behind a word, not behind white space, so the next turn finds the whole reply in
  the prompt cache.
- Messages API: Claude Code's tool search works (`tool_reference` blocks in a tool result), and so do its notes that tools
  came or went in the middle of a conversation (`tool_addition`, `tool_removal`). A tool that such a note defines can be
  called. Before, the request was refused.
- Gemma 4 tool calls are read in the spellings the model writes now and then: a string without its marks or with doubled
  ones, a call in the tags of a channel, and a `tool_call` wrapped around the real call.
- Qwen4, Qwen3.8 and Qwen3.8 Flash-Next write files that hold a whole tool call as text, such as notes about tool calls:
  the file arrives complete. Before, it was cut at the first closing tag inside.
- Qwen4, Qwen3.8 and Qwen3.8 Flash-Next: a `</think>` the model repeats at the start of its answer no longer shows, a
  tool call is made also when its opening line `<tool_call>` is missing, and when the reply ends right behind
  `</function>`.
- Several choices in one chat request (`n`) with `seed: -1`: every choice draws its own random seed. Before, only the
  first did and the others came out the same in every request. Thank you, @interpner! (#11)

## [0.28.5] - 2026-12-31

### Improved

- Gemma 4 in coding programs: a reply that opens a thought keeps the template's form, so the work goes on behind a tool
  result.
- Gemma 4: a prompt that is exactly an earlier prompt with its reply goes on from the word behind it, also with a drafter.
- Muse Glimmer: replies 1 to 2 % faster; a DFlash drafter in Q4_K or Q6_K is read in its own format for every round.
- Muse Glimmer: a reply that starts with a thought goes on until there is an answer or a call, also without a drafter.
- NemoChonk: a raw prompt in `/v1/completions` that carries the template's marks is read as the template means it.
- A model file the engine cannot run is refused at the start with the reason, instead of failing at the first request;
  `--no-warmup` starts it anyway.
- Qwen4 files with the older chat template start without a warning about it.
- `tools/lemonade/install.sh` copies every library of the package, also those in folders below `lib`.
- Lemonade: every catalog model that fits the machine is on the Models page right away, not only after its download
  (#8). New in the catalog: Qwen4 35B Cyber, NemoChonk Uncensored and Qwen3.8 Flash-Next Uncensored STRIX_LEAN.

## [0.28.4] - 2026-12-31

### Improved

- Muse Glimmer 1.0 and 1.5 in coding programs: a reply that starts with a thought goes on until there is an answer or a
  call.
- A recipe can name its drafter: `superroc serve --recipe FILE` finds the file beside the model or in the Hugging Face
  cache, and starts without a drafter, with one line that says so, when it is not there.
- `ollama list` and `ollama ps` work against a running Super Roc server.

## [0.28.3] - 2026-12-31

### Improved

- Muse Glimmer 1.5 and 1.0 in coding programs: the reader of tool calls also accepts a plain tool written with its own
  name in front (`read.read` for an offered `read`). The client gets the name it offered, and the values get their
  declared types.
- Muse Glimmer 1.5 and 1.0: it also accepts a call in which the piece between the tool's name and its first parameter is
  missing (`grep.pattern`), when the tool is offered and declares the parameter.
- Gemma 4 in coding programs: the reader of tool calls also accepts strings in ordinary quotes
  (`glob{pattern: "**/*.py"}`), not only in the template's own marks, and drops a stray sign behind a complete call.

## [0.28.2] - 2026-12-30

### Added

- `superroc fetch loom:OWNER/PAGE [@REVISION] [--preset NAME] [--dir DIR] [--yes]` downloads a Loom page's card and the
  weights, drafters and picture of one text preset from the origins the card names, from huggingface.co only. It shows
  the files, the total and the free space, asks before downloading, resumes interrupted files with a range request,
  checks size and sha256, and records the commit and the digests in `superroc-fetch.json`.
- `-m loom:OWNER/PAGE[#PRESET]` is accepted wherever `-m loom-gguf:` is and serves the fetched folder with the preset
  recorded there, without a network request. When the page is not fetched yet it prints the `superroc fetch` line to run.
- A Loom card that lists its model file and then an `mtp-*.gguf` now loads the first as the model and the second as its
  MTP drafter, instead of refusing the card as a bad split.
- DFlash and DSpark drafter files that the card or the folder beside the weights names are loaded when the target
  supports them, including the DSpark sidecars of the Inkling pages and the DFlash drafter of the Muse page.

### Changed

- The HRX runtime that comes with the Linux archive sends the GPU a list of recorded kernel launches instead of one
  launch at a time (`tools/hrx/launches.patch`). Replies of mixture models are faster with it and the processor does
  less work; speeds of both runtimes are in [docs/HRX.md](docs/HRX.md). HIP stays the default.

### Fixed

- Qwen3.5 and Qwen3.6 models no longer get the thoughts of earlier questions back in the prompt. Their own chat
  templates leave them out; the server kept them, as Qwen3.8 does. `preserve_thinking` in a request still brings them
  back.
- `superroc logits` works on 27B files whose chat template is not one of the known ones.
- Lemonade catalog: the six models whose file comes in several parts can be pulled again (NemoChonk Nano 95B,
  Ornith 1.5 122B, Ling 3.0 Flash, and Qwen3.8 Flash-Next in three versions). Lemonade names such a file after its
  quantization, our catalog used the file name. `tools/lemonade/check_catalog.py` now looks for the files of every entry
  the way Lemonade does.

## [0.28.1] - 2026-12-30

### Added

- DFlash2 drafters that read up to eight layers of the model work, for example those for Ornith 1.5 9B and Qwen3.5 9B
  (Ornith 1.5 9B, three programming jobs on Strix Halo at 85 W: 134 instead of 45 tok/s). Six were the limit.

### Fixed

- Files of the dense Qwen3.5 and Qwen3.8 family with ROCmFP5 attention matrices, such as Qwen3.8 27B COHERENT: passes of
  one word (no drafter, or none of its words left to check) read two small control matrices in the wrong format, and the
  answer went wrong from there. Passes of two and more words were right.
- The Linux archive is compiled with full optimization (`-O3`). The archives before it were compiled with `-O2` and
  debug data: Qwen4 35B-A3B FAST wrote tool calls 12 to 16 % slower with the 0.28.0 archive than with this one (the same
  requests on Strix Halo at 85 W), and the program was 330 MB instead of 122 MB.
- A drafter that reads more layers than the engine keeps is refused when the server starts. Before, the server started and
  every request failed.

## [0.28.0] - 2026-12-29

### Added

- `--runtime hrx` (experimental) runs the engine on AMD's HRX runtime instead of HIP, with the same model files and
  recipes. HIP stays the default. The Linux archive brings the library ([docs/HRX.md](docs/HRX.md)). It reads a
  27B prompt about 7 % faster on a chip held at 85 W; with more power HIP is as fast or faster.

### Changed

- Models with a DFlash2 drafter load its prompt kernels while the server warms up. The first long prompt no longer waits
  0.17 s for them (Qwen3.8-27B).

### Fixed

- The build without a GPU (`-DENGINE_ENABLE_HIP=OFF`) compiles again; 0.27.4 broke it. The published programs were not
  affected.

## [0.27.4] - 2026-12-29

### Fixed

- A server started without `--context` on a chip with shared memory now counts the memory that other programs use, and
  plans with a reserve of 4 GiB. Before, it could take a context that did not fit, and the system ended it.
- Gemma 4, Qwen3.8 Flash-Next and NemoChonk serve the largest round context that fits when `--context` is not given, as the
  other families do, and log what they chose. Before, they failed to start when the longest chat of the model did not fit.
- The Linux archive holds `install.sh`, the check of GPU, ROCm, libraries and memory. The instructions named it, but it was
  only in the repository.

## [0.27.3] - 2026-12-29

### Added

- Qwen4 and Qwen3.8 Flash-Next read the layout of the new FAST and COHERENT files.
- Replies report `multi_token_steps` and `multi_token_selections` in `timings` and in the usage metrics: the steps that
  chose more than one token and what they chose, also when no draft was offered.
- ROCmFP5 (5.25 bits a weight) for more models: dense matrices of Qwen3.8 27B, Muse Glimmer 1.0, Gemma 4, Flint and
  NemoChonk, the linear attention's output of Qwen3.8 Flash-Next, and the routed experts of Gemma 4 26B and Inkling 2.
- Inkling 2 reads routed experts of file type 136.
- Documents: [which file runs where](docs/COMPATIBILITY.md), [prompt caching](docs/CACHING.md), [what the model counts
  mean](docs/MODEL-COUNTS.md) and [field reports](docs/FIELD-REPORTS.md), with forms to add your own.
- The preview archives for other AMD GPUs carry the Lemonade setup: `lemonade/setup.sh` in the unpacked folder.
  `tools/lemonade/setup.sh --superroc` also takes the folder of an unpacked release or preview.
- `SUPERROC_FP5_LANE=0` goes back to the older prompt kernel for 5.25-bit matrices; the results are the same.

### Changed

- A model and a drafter whose 4-bit weights need different step sets are still refused; the message now names both sets.
- Prompts with 5.25-bit matrices: the weights stay in registers. Same bits; Qwen3.8 27B reads
  prompts 7 % faster, Gemma 4 26B 3.5 %.
- Drafters of Flint, Muse Glimmer, Gemma 4 and the dense Qwen3.8 27B keep 4-bit copies of their largest matrices. Every
  word is still checked by the model itself; a round takes a little less time.
- Inkling 2 with 8-bit experts or attention takes the fused prompt and reply kernels.
- `--recipe tuned` reads a Q8_0 output head of Qwen4 and Flash-Next files in two stages (`SUPERROC_FN_SPLIT_HEAD_Q8=0` turns
  it off): a small copy picks the candidates, the full head computes their values.

### Fixed

- Lemonade starts Inkling 2, NemoChonk, Gemma 4 and Raon 1 files through Super Roc, and its model list has them. A file of
  these families whose weight types Super Roc does not read goes to Lemonade's own server, a DFlash2 drafter is used
  without `--spec-type`, and a missing recipe file no longer stops the start
  ([7](https://github.com/kingjones30/superroc/issues/7)).
- Inkling 2 started without `--recipe tuned`: a chat of more than 65,536 tokens ended with "logit distribution contains no
  finite values", or its attention was off by a growing amount before that. A split of the saved chat now never holds
  more than the 512 tokens its kernel keeps scores for ([5](https://github.com/kingjones30/superroc/issues/5)).
- Inkling 2 on a machine with a large VRAM share keeps its weights in VRAM when there is room, instead of a second copy in
  the smaller system memory that the prompt cache needs ([6](https://github.com/kingjones30/superroc/issues/6)).
- Drafters that write 16 tokens at a time read the 4-bit output head once a round again instead of twice; a check of 33
  to 48 tokens (a long copy) no longer reads three matrices of Muse Glimmer row by row.
- Qwen3.8 27B files with 5.25-bit layers read the 8-bit matrices beside them once for a whole check.

## [0.27.2] - 2026-12-28

### Added

- Flint and Gemma 4 mixture files with experts in formats that the kernels do not read (IQ4_XS, IQ3_S, Q4_K and the
  like, as in many community files) load now: those experts go to 8 bits while the model loads, with the same values.
- ROCmFP5 (file type 141): blocks of 32 weights in 21 bytes, 5.25 bits a weight, for the experts and dense matrices of
  Qwen4 and Qwen3.8 Flash-Next files. They read prompts and write replies on kernels of their own.
- The tokens that one step of the model gives leave the server in one network write; the messages stay one per token.
  `--stream-interval` and the request field `stream_interval` join them: `step`, a number of tokens, or `end`
  ([guide](docs/SERVER.md#how-often-a-stream-sends)).
- `superroc tune MODEL` measures which forms of the prompt kernels are the fastest on this machine and stores the answer
  for `--recipe auto` ([guide](docs/CLI.md#tune)). All forms give the same words. For Muse Glimmer and Qwen3.8 27B files
  with 4-bit ROCmFP4 tensors.
- `superroc bench --json` also prints the timed runs behind each row.
- `SUPERROC_DFLASH2_BLOCK=16` (off by default) lets a DFlash2 drafter for blocks of 8 tokens draft up to 15
  ([guide](docs/SERVER.md)).
- `SUPERROC_FP4_DOWN_PAIRS=1` (off by default): Muse Glimmer's widest prompt product fetches its input once for two
  groups of rows, with the same results. Faster on one of our test machines, slower on another; `superroc tune` tells.
- `--think-when-stuck` (off by default) enables a single recovery reply when two consecutive shell commands fail; the
  bare flag uses low effort, `=high` uses high effort and `=off` disables it. It overrides `SUPERROC_THINK_WHEN_STUCK`
  ([guide](docs/SERVER.md#reasoning-decider)).
- `superroc_recovery` (off by default) lets a request restrict the server's command recovery: omit it, pass `null` or
  send `"default"` for the server policy, `"consecutive"` for consecutive failures only, `"off"` to disable it on this
  request. Other values are refused with 400 ([guide](docs/SERVER.md#reasoning-decider)).
- `"tool_cycle_guard"` (off by default) on Chat Completions for Qwen4 and Flint asks for a different approach after the
  same two or three calls repeat three times; omit it, send `null` or send an empty list to disable it
  ([guide](docs/SERVER.md#reasoning-decider)).
- The server can add `X-SuperRoc-Reasoning-Warning: no-answer-reserve` when a short reply has no room left for an
  answer after reasoning: the output limit is below 512 tokens with no smaller reasoning budget
  ([guide](docs/SERVER.md#reasoning-controls)).
- `reasoning_decider` `observe` also reports `choice_peak` and `choice_changed`: the longest run of spaced statements
  for one choice (4 means four or more) and whether a different choice broke it
  ([guide](docs/SERVER.md#reasoning-decider)).

### Changed

- A server that listens on localhost without an API key refuses requests that come from a web page of another site or
  that carry a foreign `Host` name, with 403 and the name to add. Programs, SDKs, `curl`, desktop apps and pages from
  localhost are let in as before. `--allowed-hosts NAME` lets a page or a proxy with a name of its own in
  ([guide](docs/SERVER.md)).
- `SUPERROC_QUEUE_SAVE_AREAS=driver` (off by default) takes the save areas of the GPU queues from the graphics driver
  when the model leaves room for them, so Linux cannot move them and no locked-memory limit (`LimitMEMLOCK`, `ulimit -l`)
  is needed. With the IOMMU on it costs reply speed for models with a DFlash2 drafter ([guide](docs/SERVER.md)).
- Gemma 4 26B reads a prompt in blocks of 8,192 tokens instead of 4,096, and blocks of its window attention that run
  together read the same keys: 3,324 to 3,538 tokens/s on prompts of 8,192 tokens, about 5 % at 32,000 tokens. On twelve
  chat turns the loss is the same within 0.001. `SUPERROC_G4_PASS_ROWS=4096` goes back to the smaller block.
- The server reports one decode rate everywhere: usage, timings, logs and gauges share the same tokens per second.
- A prompt read from the conversation cache reuses its saved scores on exact hits; the visible token range stays per
  request ([how](docs/KV-CACHE.md#the-disk-tier)).
- A request that sets a thinking budget keeps it when the model cannot switch thinking off; the answer's note says so
  ([guide](docs/SERVER.md#reasoning-controls)).

### Fixed

- Inkling 2 Mini and Gemma 4 26B files with 8-bit experts answer prompts of more than 4,096 tokens again: a pass that is
  wider than one call of the expert kernel takes goes through it in parts.
- Files made by others load: Muse Glimmer and Flint with one number for the layer pattern, Flint with BF16 routers, and
  Gemma 4 with dense parts in Q4_K, Q5_K, Q6_K, IQ4_NL or IQ4_XS or with more than one number format in a feed-forward.
- A model file in more than 4,096 parts, or more than 256 overlay files, is refused with a clear message; before, the
  server ran out of memory or took seconds to read them.
- A server that has no thread left reads a saved conversation from the disk with fewer threads; before, the process
  ended.
- A request that came right after a reply waited while the server fetched memory for the next saved conversations from
  the driver and gave other memory back. A thread of its own makes these calls now.
- A silent client is dropped after the usual time on systems where a connection takes over the settings of its listener.
- A `superroc logits` run whose IDs fail, or whose manifest cannot be flushed, is refused before anything is published
  ([command line](docs/CLI.md#logits)).
- A Muse Glimmer or Flint file whose layer pattern names more layers than the model has is refused.
- The input buffer of the 8-bit prompt kernels covers the whole last group of tokens that they read.
- Scores of an echoed prompt stay right after the model was loaded again, and tokenizers without a leading token get an
  empty first score.
- A reply that is cancelled counts the tokens it had already written.
- The install check refuses failed engine startups and unresolved HIP instead of passing silently
  ([guide](docs/INSTALL.md)).

## [0.27.1] - 2026-12-28

### Added

- `SUPERROC_GRAMMAR_MASKS=128` (default 16): the server keeps more of what it works out about a tool call, so the next call
  with the same tools starts faster ([guide](docs/SERVER.md)).
- `SUPERROC_FN_SPLIT_HEAD_TOPK=1` (off by default): Qwen3.8 Flash-Next and Qwen4 read less of the output head for sampled
  replies in places where many tokens are likely, with the same replies
  ([how](docs/models/qwen3.8-flash-next/README.md#two-stage-output-head)).
- Every answer says with which thinking it was made: `X-SuperRoc-Reasoning: applied=low; asked=off; source=request`, before
  the first byte of a stream, on Chat Completions, Responses, Messages and `/api`. Responses also names the level in
  `reasoning.effort`, and `/props` and `/api/show` list the levels, the default and whether thinking can be turned off
  ([guide](docs/SERVER.md#reasoning-controls)).
- `superroc logits` writes every logit row of every text, for a public score
  that reads raw logits ([command line](docs/CLI.md#logits)).
- Every release and every nightly build now comes with a preview archive for each other AMD chip: gfx1100 to gfx1103,
  gfx1150, gfx1152, gfx1200 and gfx1201 ([guide](docs/AMD-PREVIEW.md)). Only gfx1151 is tested on hardware.
- `SUPERROC_KVC_SHARED=1` (off by default): a growing chat with Gemma 4, Inkling 2, Qwen3.8 27B or a model of its family
  writes the rows it saved before to the disk only once, instead of its whole copy every 2,048 tokens
  ([how](docs/KV-CACHE.md#the-disk-tier)).
- `superroc quality-capture` runs a Qwen4 file on given token IDs and writes the probabilities that a v2 quality score reads.
- `superroc-quant --steps 4`: a fourth set of 4-bit step values (file types 134 and 135) for weights that their maker
  trained in a 4-bit floating-point format.
- Saved conversations no longer pile up on the disk: a server that starts removes those of other models and other route
  names that nobody used for 30 days ([guide](docs/KV-CACHE.md#the-disk-tier)). `--cache-disk-expire-days N` sets another
  number of days, 0 keeps everything. When the disk is too full for
  the conversation cache, the warning now says how much is free, how much stays free and how much other models hold.
- `SUPERROC_TEXT_CALLS=1` (off by default): when a client declares tools and its prompt also describes a text form of the
  call, Gemma 4 with thinking on often writes that text. The server now sees it in the first words of the answer and lets
  the model go on with a real tool call instead ([guide](docs/SERVER.md#calls-written-as-text)).
- `/v1/responses` returns log probabilities: `top_logprobs` or `include: ["message.output_text.logprobs"]` fill the
  `logprobs` of the answer, buffered and streamed. Before, the first was refused and the second had no effect.
- `/v1/messages` holds its reply to a JSON schema: `output_config.format`, with the rules of `response_format` on Chat
  Completions ([guide](docs/SERVER.md#structured-output)). Before, it was refused. The older name `output_format` now does
  the same where the schema and the model allow it.
- `continue_final_message: true` on `/v1/chat/completions`: the model goes on with the text of the last assistant message,
  and the reply is the new part ([guide](docs/SERVER.md)). Gemma 4, LFM2, MiniCPM5, Nanbeige and Qwen models do it; the
  others refuse. Before, the field was ignored and the model began a new reply.
- `/v1/messages` reads `document` blocks with text, `search_result` blocks and histories with `redacted_thinking`
  ([guide](docs/SERVER.md#responses-api-subset)). One such block made every later turn of the chat fail. PDF files stay
  refused, with a message that says what to send instead.
- Text files in a chat: `file` parts on Chat Completions and `input_file` on Responses with the bytes in `file_data` (text,
  Markdown, CSV, JSON, source code, in UTF-8). The text goes into the prompt with the file's name. A PDF, a file ID and a file
  URL are refused by name ([guide](docs/SERVER.md#text-files)).
- `/v1/completions` answers what evaluation tools send: token ids as the prompt, a list of prompts, `n` up to 8, and `echo`
  with `logprobs`, which gives the model's log probability for every token of a given text, also with `max_tokens: 0`
  ([guide](docs/SERVER.md#prompts-lists-and-scoring-a-text)). A part that two texts share is read once.
- `logit_bias` on every text endpoint: numbers from -100 to 100 for single token ids, added before sampling, at temperature
  0 and with drafters too ([guide](docs/SERVER.md#prompt-progress)). Before, any value was refused.
- `/api/chat` and `/api/generate` return log probabilities (`logprobs`, `top_logprobs`); before, both were ignored without
  a word. `GET /`, `HEAD /`, `HEAD /api/tags` and `HEAD /api/version` answer 200, for clients that ask whether a server
  is there ([guide](docs/SERVER.md#the-api-dialect)).
- `reasoning_decider` on Chat Completions (off by default): `observe` reports in the log where a thought repeats itself or
  has settled on a multiple-choice answer, `loops` ends a thought after four identical copies of a passage, `close` also
  ends one that has settled ([guide](docs/SERVER.md#reasoning-decider)). `SUPERROC_REASONING_DECIDER=observe` watches every
  request of a server.
- `tool_repeat_guard: ["name"]` on Chat Completions (off by default): after three identical calls of a listed tool with
  identical results, the model answers one turn without tools ([guide](docs/SERVER.md#reasoning-decider)).
- `--npu auto|on` (off by default) reads the prompts of Qwen3.8 27B, Muse Glimmer 1.5 and NemoChonk with the NPU beside the GPU.
  Experimental: one of our test machines logged a hardware error during such a run ([guide](docs/NPU.md)).

### Changed

- Muse Glimmer 1.5 writes code about 15 % faster: its drafter proposes up to 15 tokens at a time for one request, where
  most of them are right, instead of at most 7. The drafter's blocks always had room for them. The model still checks every
  token; a reply can differ where two tokens are almost equal. `--draft-tokens 7` brings the old limit back.
- **Every model thinks the way its maker recommends, and a request can change it** ([table](docs/SERVER.md#reasoning-controls)).
  Muse Glimmer 1.5 and 1.0 and Inkling 2 Mini start at `low`, below their maker's default: Inkling solved 31 of 32 coding
  tasks at `low` and at `high`, in 12.6 and 35.7 seconds a task. For the others the maker's default counts when nobody
  says anything (Agent Venus 35B now thinks at `xhigh`). A level that the model
  knows reaches it as it is, for example `high` on Muse Glimmer 1.5. Any other level becomes the nearest one it knows.
- Thinking off (`enable_thinking: false`, `reasoning_effort: "none"`, a budget of 0, `--think off`) no longer closes the
  thought of a model whose maker has no off. Muse Glimmer, NemoChonk, Inkling 2, Flint and LFM2.5 always think: an
  application that asks for off gets the model as its maker recommends it, and the answer's header says so. A lower level
  still shortens the thought. `SUPERROC_FORCE_THINK_OFF=1` brings the closed thought back.
- A required JSON format no longer skips the thought of Flint, Inkling 2 and the small LFM2.5 models, which always think.
  Half of a reply with a `max_tokens` stays for the JSON.
- Earlier turns are written as the model's own template writes them. With thinking off, which is its default, Gemma 4 reads
  its last reply again at the next turn. `SUPERROC_KEEP_CLOSED_THOUGHT` is gone.
- Qwen files whose own template has no levels no longer get a sentence about a reasoning effort in their prompt.
- Qwen4 and Flash-Next read long prompts faster: their sparse attention sweeps the cache once for eight rows instead of four.
  Qwen4's prompts gain 1 to 3 %, most at 32,000 tokens. The last bits of a result can differ from before.
- Flash-Next reads prompts about 4.5 % faster, measured on a build of its file that is not public yet:
  the four streams between its layers stay in 16 bits during a prompt, as
  Qwen4's do already. On 127,000 scored tokens the loss is the same within the error. `SUPERROC_FN_PF_RES_BF16=0`
  keeps 32 bits.
- Gemma 4 reads long prompts faster: its attention handles 64 rows of a prompt at a time and waits less often. On one test
  machine a prompt of 32,000 tokens of prose went from 2,274 to 2,674 tokens/s with the 26B and from 392 to 457 with the
  31B, a prompt of 4,000 tokens gained 2 to 7 %. The last bits of a result can differ from before.
- Gemma 4 26B keeps the rows between the kernels of a prompt block in 16 bits: another 13 % on the same machine, 2,941 to
  3,320 tokens/s on average over four prompts of 3,761 to 45,983 tokens. The loss of the words behind a prompt stays the
  same within its error. `SUPERROC_G4_HALF_ROWS=0` keeps 32 bits.
- Inkling 2 replies about 5 % faster with its drafter: the layers that look back 1,024 tokens read each key once for all
  rows of a draft check, on the matrix unit. The last bits of a result can differ from before.
  `SUPERROC_INK_WINDOW_ONEPASS=0` brings the old kernels back.
- The recipe of Qwen4 35B drafts with the MTP head alone, which is faster than with the DFlash2 drafter beside it (code +4 %,
  prose +4 % over twelve texts), and its prompt pass runs without `SUPERROC_Q4_PACK63`. The former recipe stays in the model's
  folder as `superroc-recipe-0.27.0.json`.
- Flash-Next with `--recipe auto` or `tuned` fills a prompt pass up to whole blocks of 128 rows
  (`SUPERROC_Q4_PAD128=1`), so that the faster aligned kernels take every row. The recipe of Qwen4 has done so since 0.26.9.
- Flash-Next's first reply after a start no longer stops for 0.15 seconds in front of its first draft: the server reads a
  prompt of 700 tokens while it starts. `SUPERROC_WARMUP=1024,4200` gives other lengths, for any model; `0` leaves it out.
- Flash-Next, and Qwen4 with `SUPERROC_Q4_PACK63=0`, read prompts about 2 % faster: the results of the attention and
  state layers go to the residual in 16 bits. The loss is the same within the error. `SUPERROC_FN_HALF_BLOCK=0` keeps
  32 bits.
- Flint 1.1 streams a long tool argument, such as the text of a file it writes, while the model writes it. Before, the whole call
  arrived in one piece at its end.
- `/api/chat` without messages and `/api/generate` without a prompt now only say that the model is loaded
  (`done_reason: "load"`), as clients of these routes expect. Before, the first was refused and the second wrote text.
- Qwen4 with two drafters: a sampled reply (temperature above 0) no longer keeps the block drafter in step, which never
  proposes there. Replies are the same, about 1 % faster; copied prose more.
- Flint 1.1 reads prompts faster: 3,361 -> 3,657 tokens per second over seven prompts (Radeon 8060S, ROCm 7.2.4). The
  router's scores come from a kernel of the engine in half precision instead of a library call, so greedy words can
  change; the perplexity over 65,000 tokens is the same (242.22 against 242.10 and 172.67 against 172.95).
- Qwen3.8 27B reads prompts 4 to 5 % faster with the same words (Radeon 8060S, ROCm 7.2.4; two rounds): 720 -> 751 tokens per
  second at 3,671 tokens and 711 -> 746 at 5,081 on a machine with an IOMMU, 674 -> 707 and 626 -> 654 on one without. The
  4-bit kernel starts its groups in an order that keeps fewer pages of the weights open, and stores its results in one piece.
  `SUPERROC_QWEN_FP4_LANE=0` brings the old kernel back.
- Inkling 2 reads prompts about 2 % faster (Radeon 8060S, ROCm 7.2.4; four prompts of 3,687 to 43,359 tokens, two runs each: 2,298
  -> 2,347 tokens per second on average): the expert router works in half precision with full-precision sums. The perplexity over
  56,434 tokens stays the same within its error (4.0347 against 4.0335). `SUPERROC_INK_ROUTER_F16=0` brings the old router back.
- Inkling 2 and Muse Glimmer tool calls are streamed while the model writes them, like those of the other families: the
  name first, then the arguments piece by piece. Before, a client saw nothing until a call was complete.
- Models with experts in our 4-bit types (Qwen3.5 / 3.6 35B, Agents-A1, Flint, LFM2 and others) take the working memory of their
  experts for long prompts while they load, not with the first long prompt. The amount was already counted when the context
  was chosen.
- A request that was refused for lack of GPU memory could make the next one read freed memory, which reset the GPU: seen with
  Inkling 2, in every release since 0.21.0. The same form is gone from the prompt passes of files with 8-bit activations, of
  stock Qwen4 and Flash-Next files and of pictures, where it was found by reading.
- A request that finds no memory ends in 503 with the code `out_of_memory` and says what to do; before it was a 500 "internal
  server error". The server goes on ([codes](docs/SERVER.md#errors)).
- The buffers that a longer prompt or the first draft needs are taken when the model loads, so a server whose GPU fills up
  later still answers: the prompt rows and score rows of Qwen, Glimmer and Inkling 2 with a drafter, the dense part of
  Gemma 4, the experts of Flint, what a check of drafts or of the fixed text of a JSON schema writes, and for Qwen4 and
  Flash-Next the rows that drafts of the set length (`--draft-tokens`) can take back. The start counts them; what does not
  fit is asked for later, as before. Longer copies from the prompt ask for more rows and stay shorter when there are none.
- The conversation cache counts rows that several saved conversations share once, and drops first what frees memory.

### Fixed

- Muse Glimmer files that name their text splitter `inkling2` (the ones of its maker do) end a reply where it ends. The
  model wrote on until the token limit.
- Inkling 2 answers a request with too many pictures for its context, or with one that cannot be read, with 400 and the
  reason instead of 500.
- A short pattern in a tool or a JSON schema could keep one server thread busy for ten seconds, a list of them for minutes.
  All patterns of a request together now get about one second; behind it a tool's pattern is dropped like an unsupported
  one, and a strict schema is refused with HTTP 400 ([limits](docs/SERVER.md#structured-output)).
- One request with an unusual JSON schema could make all other requests wait for a minute for each of its tokens. Such a
  schema now ends its own request with HTTP 400 `schema_too_complex`
  ([limits](docs/SERVER.md#structured-output)).
- The first token at each new place of a structured reply or a tool call comes sooner: the tokens that fit a text are looked
  up in half the time (150,000 tokens: 8.7 to 4.2 ms).
- A server without requests wakes up once a second instead of ten times.
- A request body with long lists of numbers takes half the memory while it is read (8 MiB of numbers: 192 instead of
  384 MiB).
- An agent with more than 16 tools waited on every turn for the grammars of its tools: they are now kept from one turn to
  the next, and the first turn builds them about 200 times as fast (100 tools: 2.3 s on every turn before, 11 ms on the
  first and under 1 ms on the next ones now).
- A web page open in a browser can no longer use a server on the same machine that listens on localhost without a key: it
  answers 403 to pages of other sites and to foreign host names. **Behind a reverse proxy** that passes its own name on,
  start the server with `--allowed-hosts NAME`; the answer 403 names the value to add
  ([guide](docs/SERVER.md#authentication-and-exposure)).
- A few silent clients can no longer keep others from the server: one that announces a request and sends nothing is dropped
  after 30 seconds instead of up to 158, without the API key it is turned away before its request is read, and clients that
  come while all connections are in use no longer wait for each other ([guide](docs/SERVER.md#lifecycle-and-limits)).
- The server goes on when the system gives it no further thread or file descriptor. Before, it ended without a thread, and
  without a descriptor it kept a processor core busy.
- With Muse Glimmer a small request with a few dozen crafted pictures could take all memory of the server. A picture kept up
  to 1 GiB while its request ran, now 37 MiB at most, and the server adds up the sizes of all pictures before it reads the
  first one: with Glimmer, Inkling 2 and Ling 3, pictures that do not fit the context are refused at once.
- With NemoChonk a crafted chat could take all memory of the server. A tool result stood in the prompt once for each call
  with its id, so several calls with one id multiplied the results; now each result stands there once.
- A chat with thousands of tool calls in one turn could keep one server thread busy for minutes, with every model. Results
  now find their calls through a sorted list: 60,000 calls take 0.1 s.
- A crafted tool list of a few megabytes could keep one server thread busy for minutes, for the same reason as the crafted
  JSON object below. The time now depends on the length of the list alone.
- A crafted PNG picture of a few megabytes could take several gigabytes of memory, enough to end the server. Texts and
  colour profiles in a PNG, which the server never used, are no longer unpacked. The same for pictures to edit with
  Qwen-Image.
- A crafted JPEG picture could keep one server thread busy for minutes. The work for a picture stored in several passes now
  has a limit, ten times what an ordinary progressive picture of the largest size needs, and a damaged JPEG is refused at
  the first damage instead of at its end ([guide](docs/SERVER.md#lifecycle-and-limits)).
- A crafted request of one megabyte could keep one server thread busy for minutes: the server's check for repeated names in
  a JSON object took far longer for some names than for others. Now its time depends on the size of the request alone, and
  large objects are read a little faster.
- `superroc bench` loads Gemma 4, NemoChonk, Raon-1 and Ling 3 files, with their drafters, and Inkling 2 with its DSpark
  drafter. Before, their load ended with an error of another model family ([guide](docs/CLI.md#benchmarks-and-evaluations)).
- `superroc bench --speculative dspark` with a Qwen, Flint, Glimmer or Inkling 2 file ran without a drafter and named the
  row `-dspark`. Inkling 2 now uses the drafter, the others refuse.
- NemoChonk reads its own earlier tool calls as it wrote them. The server sorted their fields and wrote quotes, `<`, `>`,
  `&` and every letter outside ASCII as escapes, so a model that had written code read `if a \u003c b` at the next turn.
  Tool declarations keep the order of their fields too.
- Tool lists stand in the prompt as the makers' templates write them with Flint (no line break around each tool) and Muse
  Glimmer 1.0 (spaces in the schema). A saved chat with tools of these models and NemoChonk is read once more in full.
- A server with `--reasoning-budget` gives an answer also when the length of the reply, from the request or from
  `--max-tokens`, lies below that limit. Before, the limit never acted and the thought could take the whole reply. Now the
  thought ends early enough to leave a quarter of the reply for the answer, 256 to 2,048 tokens; a limit the request sets
  itself stays as it is ([guide](docs/SERVER.md#reasoning-controls)).
- Ctrl-C and `SIGTERM` end `superroc prompt`, `chat` and `bench` behind the running pass of the GPU, at most 5 seconds
  later. Before, they ended in the middle of it. A second one ends them at once, and the exit status is the same.
- `SIGINT` and `SIGTERM` during the warm-up of `superroc serve` no longer cut a running pass of the GPU: the server ends
  behind it, with status 0. A second signal while the server writes conversations to the disk still ends it at once; the
  log now says so before and after ([guide](docs/SERVER.md#hip-execution)).
- `/v1/responses` with log probabilities and tools, not streamed: a reply that ended inside a tool call was answered with
  status 500. It now is the same reply as without log probabilities.
- Qwen4 and Flash-Next: a server that starts with the GPU memory almost full drafts fewer tokens per round instead of
  failing the request.
- A prompt continued from the cache could differ in the last digits from a cold one on mixtures of experts (Gemma 4 26B,
  KAT-Coder, Agents-A1 and others, since 0.27.0): the router's sums started at columns that depended on where a pass
  began. They now depend on the token's place in the text alone. Models with 256 experts still read prompt parts under
  384 tokens with another kernel.
- The same for Flash-Next files that keep their indexer projections in BF16; a prompt read from its start keeps its digits.
  These projections now run on our own kernel with every version of the ROCm libraries: 0.40 instead of 1.74 ms for 3,671
  tokens (512 x 2,560, Ryzen AI Max+ 395, ROCm 7.2.4). Of our published 4-bit files only the draft head has them.
- A saved-conversation directory that is a link or belongs to another user (a server started once as root) no longer stops the
  model from loading: the automatic conversation cache then stays in memory and the log says why (`reason=not_private`).
- Gemma 4: a tool call that leaves out the colon in front of a quoted argument is read; it came back as plain text before.
- `/v1/responses`, `/v1/completions` and `/v1/messages` accept `null` for every optional field, as clients send it that
  write out the options they do not use. Fields such as `truncation`, `suffix` or `previous_response_id` were refused.
- `/v1/responses` accepts the defaults of its own API: `store: true` (the reply still says `"store": false`, nothing is
  kept), `truncation: "disabled"` and `stream_options.include_obfuscation: false`. A client that sent them got an error.
- Muse Glimmer 1.0 with thinking off answers a question about pictures directly. With the picture in front of the text it
  wrote its thoughts as the answer.
- Muse Glimmer's and Qwen3.8 27B's saved prompt rows stay right when the NPU reads a prompt in two halves.
- `superroc-quant` takes the lower-case names of all 4-bit types, as its guide says.
- The previews for gfx1103, gfx1150 and gfx1152 set the GPU runtime's two switches for shared memory as the Strix Halo
  build does (`HSA_USERPTR_FOR_PAGED_MEM=0`, `GPU_PINNED_MIN_XFER_SIZE=1048576`). With 0.27.0 and older, set them by hand.
- Inkling 2 with a drafter: a sampled reply with a `seed` is the same whatever the server answered before. The accept rates
  that the drafter had learned from other replies moved the number of checked drafts, and with it the random draws.
- Gemma 4 with its small drafter: a sampled reply with a `seed` is the same whatever the server answered before. The words of
  other conversations stayed on the drafter's short word list and changed what it proposed, and with it the random draws. The
  same request asked twice gives the same words too when the second one finds its prompt in the conversation cache.
- A stop text inside a tag that has only begun ends the reply; an assistant turn with `"tool_calls": null` is accepted;
  every part of a split file is checked for its number of tensors.
- Every release and every nightly build now comes with a preview archive for each other AMD chip: gfx1100 to gfx1103,
  gfx1150, gfx1152, gfx1200 and gfx1201 ([guide](docs/AMD-PREVIEW.md)). Only gfx1151 is tested on hardware.

## [0.27.0] - 2026-12-26

### Added

- **4-bit weights with better rounding.** `superroc-quant --steps 2` and `--steps 3` write the ROCmFP4 types with two
  more sets of step values (file types 130, 131 and 132, 133), at the same size and on the same kernels. Together with
  8-bit shared experts and statistics-guided rounding, the mean divergence from the full-precision model falls from
  0.115 to 0.064 for Qwen4 35B (20 windows, 10,240 positions) and from 0.027 to 0.016 for Qwen3.8 27B (10,249
  positions). **Releases before 0.27.0 cannot read these files.** Files with the types 100 and 101 work as before.
- With thinking off, Flint, Inkling 2, Gemma 4 and Muse Glimmer (with tools) no longer read their last
  reply again at the next turn: earlier turns are written with the closed thought the reply was
  generated behind. `SUPERROC_KEEP_CLOSED_THOUGHT=0` writes them as the model's template does.
- `superroc-quant --sampling KEY=NUMBER` writes the maker's recommended sampling (`temp`, `top_k`, `top_p`,
  `min_p`, `penalty_repeat`, `penalty_last_n`) into the file, where the server finds it when a request
  sets nothing. `build_model.py` takes the values from the maker's `generation_config.json` and
  shows them in the plan. What the source file says itself stays.
- `SUPERROC_REASONING_ANSWER_WATCH=<times>:<gap>` (off by default) ends a thought once it stated the same
  answer, a letter A to J or a whole number, `times` times in a row at least `gap` characters apart. The end
  is forced like the loop guard's, greedy requests stay on the fast path until then, and the completed line
  of a reply says `answer_watch_fired=0|1`.
- `--reasoning-open-message TEXT` and `SUPERROC_REASONING_OPEN_MESSAGE` (off by default) put words of the
  operator at the beginning of every thought. They stand at the end of the prompt, so the cached
  conversation in front of them stays valid, and come back as the first part of the reasoning text. For
  models whose prompt opens the thought.
- `SUPERROC_THINK_LOG=<absolute path>` (off by default) writes one JSON line for every finished reply that
  held a thought: counts, the controls in force, what ended the thought and the thought itself. The file
  holds the content of conversations and is created readable by its owner only.
- NemoChonk reads images. Start it with its projector (`--mmproj mmproj-...gguf`; BF16, F16 or
  F32) and send PNG, JPEG or WebP pictures in Chat Completions, Responses or Messages requests:
  several per request, in earlier turns, in tool results, with or without thinking. Pictures use
  up to 1540 pixels on the longest edge (3,080 prompt tokens at most); `"detail": "low"` uses 560
  (420 tokens). A picture that was read before comes from the conversation cache, in memory and
  after a restart. Without a projector the model stays text only and says so. Other users'
  replies go on while a picture is read, and one picture at a time is decoded: counting the
  tokens of 1,400 pictures of 1540 x 1540 pixels takes 8 MB of memory.
- Copying from files that the prompt shows with line numbers, the way coding agents read them.
  Qwen4 35B rewriting a file in a 1,536-token reply (`--recipe tuned`, MTP head with `-d 2`,
  thinking off, one request, Ryzen AI Max+ 395): 175 to 229 tok/s at temperature 0 and 138 to
  217 tok/s at 0.6, with the same reply. `SUPERROC_LOOKUP_NUMBERED=0` turns it off.
- Inkling 2 Mini with its DFlash2 drafter and several users, off by default:
  `SUPERROC_INK_BATCH_SESSIONS=1 SUPERROC_INK_AUTO_ROWS=2` lets two or more sessions write
  together and goes back to drafting when one is left. Short greedy chats on a Ryzen AI Max+ 395:
  71 tok/s in total with three users and 81 with four, against 57 and 56 one after another; the
  first token of the slowest user comes after 0.29 s instead of 0.85 s with four. All 25 replies
  equal those of the same requests alone. With `--recipe tuned` it acts up to 1,024 tokens of
  conversation.
- Requests with a temperature copy from their prompt beside a draft model too; until now only
  greedy ones did. The sampling stays exact. Agents-A1 at temperature 0.6 (MTP head,
  `--prompt-lookup`, thinking off, one request, 500 tokens, three seeds, Ryzen AI Max+ 395):
  rewriting a file 121 to 218 tok/s, edits to it 115 to 165; summary, field list, new code and
  prose within 0.5 %. Flint 1.1 with its DFlash2 drafter, same test: rewriting 66 to 73 tok/s,
  the others 0 to 2 % faster. `SUPERROC_LOOKUP_SAMPLED=0` turns it off.
- Stock GGUF files from other publishers run in the same engine, in the mixes publishers ship:
  Q3_K to Q6_K, Q8_0, IQ4_NL, IQ4_XS and IQ3_S for dense projections, Q4_K, Q5_K, Q6_K, Q8_0 and
  IQ4_XS for routed experts. Covered so far: LFM2.5, Flint, Qwen4, NemoChonk and Inkling files.
  `SUPERROC_STOCK_EXPERTS=0` switches the shared expert path off.
  In replies of stock Flint, NemoChonk and Inkling files, and for the IQ4_XS gate and up experts
  of Qwen4 files, the expert kernels read only the routed rows: timed alone, a mixture layer of a
  single token takes about a third to two fifths less time with Q4_K, Q5_K, Q6_K and MXFP4
  weights than with padded row lists, with the same values. Replies of LFM2.5 files and of other
  Qwen4 files keep the kernels they had. `SUPERROC_STOCK_EXPERTS_FORMS=0` goes back to the padded
  lists.
- Stock Qwen4 files can draft with a block drafter and the draft head together
  (`--speculative dflash2+mtp`), choosing the drafter round by round.
- `superroc diagnose`, the header of `superroc bench` and the server's start log name the
  machine's power profile, with one sentence of advice when it is not `performance`.
- Qwen4 and Qwen3.8-Flash-Next find the top tokens of a step with a two-bit copy of the output
  head and compute only those with the real head, for greedy and sampled requests, one at a time:
  with a drafter about 4 to 8 % faster on Qwen4 and 1 to 3 % on Flash-Next, without one about 8 %
  on Qwen4 and 5 % on Flash-Next, with the same replies.
  `SUPERROC_FN_SPLIT_HEAD=0` turns it off.
- `--companions auto|off`: a model's drafter and image tower load with it when they sit
  beside the model file.
- Team mode: a model name ending in `:team` lets the model hand parallel parts of its reply to
  workers on the same server and continue with their results. Any OpenAI, Responses or
  Anthropic client can use it without a new integration.
- `POST /v1/orchestrations`: plans of tasks with a shared context, dependencies, references to
  earlier results, best-of selection and streaming events. A task waits for the results that its
  text names, and `"references": false` keeps the braces of somebody else's text as they are.
- `examples/orchestrator`: five programs to start from, for curl, Python with and without the
  OpenAI client, JavaScript, and a small agent that reviews a folder.
- `n` on `POST /v1/chat/completions` (2 to 8): duplicates of one request run in parallel over a
  single read of the prompt, buffered or streamed with one choice index per duplicate. On a
  Ryzen AI Max+ 395 with the published Qwen4 35B file, four duplicates over an 8,200-token
  context take 7.0 s, the same as four separate requests, with 24,654 of the 32,892 prompt
  tokens read once and shared. Not together with tools, `logprobs` or `:team`.
- The `/api/*` dialect many local-model clients speak: `GET /api/version`, `/api/tags`,
  `/api/ps`, `POST /api/show`, `/api/chat`, `/api/generate` (newline-delimited JSON, sampling
  under `options`, tool-call arguments as objects, `format`, `think`). Each route is a
  translation in front of the chat pipeline.
- `POST /tokenize`, `/detokenize` and `/apply-template`: the served model's tokenizer and chat
  template over HTTP, with no generation. The prompt `/apply-template` returns tokenizes to
  the prompt-token count a real request reports.
- `GET /v1/models/{id}`: one entry of the model list by id, 404 `model_not_found` otherwise.
- `--strict-warmup`: the server exits when its warm-up generation fails instead of reporting
  ready.
- Model factory (`tools/factory/build_model.py`, [guide](docs/FACTORY.md)): one command takes
  a model link to a quantized, verified and packaged folder with a one-page review. It reads
  families from data files, fetches at a pinned revision, converts original weights, compares
  the result tensor by tensor with the published file, runs a smoke test, and writes the
  record the release checks read. Two LFM2.5 models (one from original weights, one from a
  GGUF) take 54 s together on a 32-thread machine and are identical to the published files.
  `drafter-check` reports when a newer drafter, draft head or projector is upstream.
  `tune.py` measures a model's best drafter setting and puts it into the packaged recipe.
- `superroc-quant` 0.10: exact vectorized scale search (AVX2 and AVX-512, bit-identical to the
  scalar path), `--like FILE` to copy a file's types, `--reuse PREV` to keep unchanged
  tensors, `--input-sha256`, `--provenance KEY=VALUE`, `verify-manifest`, `types`, `--lora`.
- Quality lab (`tools/quality/`, [guide](docs/QUALITY.md)): measures what each tensor class
  costs at each type and chooses the types for a size. On a 0.8B test model the automatic
  recipes have lower divergence from the full-precision model than the hand recipes at every
  size tried, on held-out text (for example 0.089 against 0.173 at the STRIX size).
- Preview builds for eight more AMD GPU targets ([notes](docs/AMD-PREVIEW.md)). Only gfx1151
  was tested on hardware.
- Model factory: a model that takes images is ready for review only with a packaged image projector
  and a check on the running server that three pictures in a row are answered correctly, the third
  the same as the first. The smoke test loads the packaged projector by itself, and a projector that
  another repository publishes now goes into the package. Where there is no projector, or the engine
  loads none for the architecture, `plan` refuses before the download; `plan --text-only` (or
  `OWNER/NAME --text-only` in a batch list) builds the model without image input, and the verdict,
  the package's README and the records say so. Eight family records name their projector now: Ornith
  1.5 9B and 35B, BTL-4, Ling 3.0 Flash VL, MiMo-V2.6 9B, Qwen3.8-27B and its uncensored build, and
  Muse Glimmer 30B Uncensored.
- Text that a response schema or a tool grammar already fixes joins the draft
  ([details](docs/SERVER.md)): property names, punctuation, the rest of an enum value and the
  tags of a tool call follow the drafter's own tokens, or stand alone on a model without a
  drafter, and the model verifies them like any draft. On a Ryzen AI Max+ 395, schema and
  tool-call replies take 24 % less time on KAT-Coder V2.5 with its draft head. On Qwen4 35B with
  its head they take 23 % less at two drafts per pass, 5 % less at seven, and 8 % less where the
  engine picks the length (`--recipe tuned`). Replies made of long strings gain least (1 to
  6 %). Greedy replies are the same. It covers the Qwen, KAT-Coder, Flint, Muse Glimmer,
  Inkling 2 and LFM2.5 models, not Ling 3, NemoChonk, Raon 1, Gemma 4 and DeepSeek V4 Flash.
  `SUPERROC_GRAMMAR_DRAFT=0` switches it off.
- A log line, once per server, when a loaded drafter offers nothing or is never right in the first 256 tokens:
  `event=drafter_without_effect`. Replies stay correct with a drafter file that does not fit its model, so until now it
  showed only as a slow server.
- When the larger piece would leave less than 4 GiB of memory free, NemoChonk reads long prompts in
  passes of 4,096 tokens and says so once in the log; before, such a prompt failed.
  `SUPERROC_NEMO_WORK_MIB` sets a limit by hand.
- `SUPERROC_QWEN_SPLIT_HEAD=1`: the output head in two stages also for LFM, Muse Glimmer and the
  Llama forms, for one user and for several. Those keep the whole head by default.
- One line at the end of a server's log says how many passes of a two-stage output head were
  undecided and taken by the whole head. `SUPERROC_SPLIT_HEAD_CHECK=1` compares every pass with the
  whole head.

### Changed

- Replies of Qwen4 35B and Flash-Next: on gfx1151 a checking pass goes to the GPU as one command list instead of one
  packet per launch. Measured with the published recipes and fixed drafts at 4,000 tokens: Qwen4 97 to 104 tok/s
  (prose) and 163 to 178 tok/s (code), Flash-Next 60 to 62 and 93 to 97, the same tokens. `SUPERROC_DIRECT_PM4=0`
  keeps the packets.
- Prompts of files with Q8_0 matrices (Flint 1.1): the products run on a kernel that keeps the weights in registers,
  with the same bits as before. `SUPERROC_Q8_LANE=0` keeps the earlier kernels.
- Gemma 4 31B reads prompts of 500 tokens and more 5 to 7 % faster with 4-bit files, same bits: four
  blocks of tokens share each weight block. 4,082 tokens of the trained 4-bit file 8,422 -> 7,880 ms
  (Radeon 8060S, ROCm 7.13), of the plain one 8,810 -> 8,230 ms (ROCm 7.2.4).
- NemoChonk writes 1.8 % faster (78.4 -> 79.8 tok/s, twelve prompts at a fixed draft length, Ryzen AI
  Max+ 395): a check of three tokens decodes each weight of the vocabulary once for all of them. Same
  bits; `SUPERROC_NEMO_HEAD267=0` keeps the older kernel. Prompt passes launch no empty expert groups.
- Gemma 4 checks up to 47 copied tokens in one pass, which runs as a prompt does. Rewriting a file of 900
  tokens with the trained 4-bit files, greedy, same texts: 26B 258 -> 588 tok/s, 31B 124 -> 187 tok/s
  (Radeon 8060S, ROCm 7.13). `SUPERROC_G4_COPY_ROWS` from 8 to 48 lowers the length.
- Qwen3.8-27B and other dense Qwen3.5-type models check up to 47 copied tokens in one pass, multiplied in
  half precision as a prompt is. The 27B with new 4-bit weights rewrites a file of 900 tokens at 212 tok/s
  instead of 159, at 199 instead of 151 with a function added, and at 179 instead of 147 through a file tool
  (Radeon 8060S, ROCm 7.2.4, greedy, same texts). `SUPERROC_QWEN_COPY_ROWS` from 8 to 48 lowers the length.
- Inkling 2 no longer copies its whole attention window to save the state behind a turn: the rows are read
  where they are. Every turn starts about 20 ms sooner (Radeon 8060S).
- Flash-Next and Qwen4 multiply their 8-bit mixing matrices with smaller tiles in passes of 2 to 64 tokens, same
  bits: 53 us instead of 130 for 37 tokens, and the first word of a short turn of Flash-Next comes 7 ms sooner
  (Radeon 8060S). `SUPERROC_FN_W8A8_SMALL=0` keeps the wide tiles.
- Muse Glimmer checks up to 47 copied tokens in one pass, multiplied in half precision as a prompt is.
  Muse Glimmer 1.5 rewrites a file of 900 tokens at 287 tok/s instead of 215, at 286 instead of 205 with a
  function added, and at 172 instead of 148 through a file tool (Radeon 8060S, ROCm 7.2.4, greedy, same
  texts). `SUPERROC_GLIMMER_COPY_ROWS` from 8 to 48 lowers the length.
- Passes of 2 to 128 tokens read the 4-bit matrices of Muse Glimmer 1.5, Gemma 4 31B and Qwen3.8 27B row by
  row, neighbouring blocks together: same bits, 15 to 45 % less time for a matrix. The first word after a
  short turn, Radeon 8060S, ROCm 7.2.4: Muse Glimmer 1.5 with 13 / 42 new tokens 196 / 197 -> 93 / 109 ms,
  the 27B with 16 tokens 229 -> 133 ms. Rewriting a file: Gemma 4 31B (trained 4-bit file,
  ROCm 7.13) 191 -> 247 tok/s, the 27B 221 -> 247. The shapes of NemoChonk, Inkling 2, Flint 1.1, Qwen4 and
  Flash-Next take the same kernels where they are faster: 3 to 5 ms a turn of up to 20 tokens, whose time is
  mostly reading experts. `SUPERROC_FP4_SHORT_ROWS=0` keeps the older kernels.
- Messages that did not change since the last turn are not turned into tokens again: the server keeps the
  tokens of long stretches of text in memory, 32 MB by default. In a conversation of 41,000 tokens Gemma 4
  26B writes its first word 72 ms earlier: 230 -> 158 ms after a turn of 96 new tokens, 373 -> 302 after 323
  (Radeon 8060S, ROCm 7.2.4). Models with a faster tokenizer gain a few milliseconds. `SUPERROC_TOKEN_MEMO_MB`
  sets the size, 0 keeps nothing.
- NemoChonk, Gemma 4 and Muse Glimmer no longer copy the whole conversation when they save its state at a
  turn: the rows that did not change are shared between the saved states, which also take less memory
  (Muse Glimmer 169 MB instead of 948 for one more turn at 30,000 tokens). A turn of 60 new tokens and a
  reply of 12 in a conversation of 32,000 tokens, Radeon 8060S, ROCm 7.13: NemoChonk 376 -> 306 ms, Gemma 4 26B
  404 -> 352, Gemma 4 31B 1,349 -> 1,163; Muse Glimmer 1.5 with 85 new tokens at 30,000, ROCm 7.2.4: 948 ->
  905. `SUPERROC_NEMO_SHARE_PREFIX=0`, `SUPERROC_G4_SHARE_PREFIX=0` and `SUPERROC_GLIMMER_SHARE_PREFIX=0` copy
  everything as before.
- Gemma 4 with its draft head has drafts from the first pass behind a prompt; it used to write the second token
  without. Sixteen short turns, Radeon 8060S, ROCm 7.2.4, greedy: the 26B 342 -> 330 ms a turn, the
  31B 1,301 -> 1,261. `SUPERROC_G4_DRAFT_FROM_PROMPT=0` goes back.
- Conversations that share saved rows are counted by the memory they take: a piece that several saved states hold
  counts once, so more long conversations stay in memory before the oldest one goes to the disk.
- What a new turn needs before it reads its first token is made right after the reply before it, while the
  server is idle: the copy of the conversation's state it goes on from, and the memory for the copies it will
  make itself. In conversations of 20,000 to 24,000 tokens, Radeon 8060S, ROCm 7.2.4, the first word after 78 to
  95 new tokens: Flint 1.1 171 -> 155 ms, Inkling 2 200 -> 186, Qwen3.8 27B 368 -> 343, Qwen4 and Flash-Next
  2 ms. Whole turns with a short reply: Gemma 4 26B 468 -> 439 ms, Inkling 2 576 -> 563, the 27B 903 -> 887.
  `SUPERROC_IDLE_CHECKPOINT=0` makes the copy when the turn comes, as before; `SUPERROC_STATE_SPARE_MB` bounds
  the memory kept ready (3072 by default, 0 keeps none).
- NemoChonk and Gemma 4 no longer copy the whole conversation when they save its state at a turn: the rows
  that did not change are shared between the saved states, which also take less memory. A turn of 60 new
  tokens and a reply of 12 in a conversation of 32,000 tokens, Radeon 8060S, ROCm 7.13: NemoChonk 376 -> 306 ms,
  Gemma 4 26B 404 -> 352, Gemma 4 31B 1,349 -> 1,163. `SUPERROC_NEMO_SHARE_PREFIX=0` and
  `SUPERROC_G4_SHARE_PREFIX=0` copy everything as before.
- Gemma 4 with its draft head: a request that samples (the model's own setting) draws its drafts from
  the draft head's distribution and keeps each by probability, instead of proposing the likeliest
  token. The reply follows the same distribution. 31B, trained 4-bit file, eight mixed replies in two
  pairs: 24.1 -> 25.0 tok/s. `SUPERROC_G4_DRAFT_DRAW=0` proposes as before.
- Short turns of an agent wait less with 4-bit files of Gemma 4, Muse Glimmer and Inkling 2: up to
  128 new tokens the prompt pass takes narrower blocks, which fill the whole GPU, and every pass below
  512 tokens leaves out empty token places. Same bits. Radeon 8060S: Gemma 4 31B (trained 4-bit file,
  ROCm 7.13) 78 new tokens 403 -> 249 ms, 123 tokens 390 -> 285 ms; Muse Glimmer 1.5 (ROCm 7.2.4) 80
  tokens 228 -> 177 ms, 278 tokens 552 -> 487 ms. `SUPERROC_FP4_DENSE_SHORT=0` keeps the wide blocks.
- Gemma 4 answers `response_format` (`json_object` and `json_schema`) like the other families, which
  refused with "model does not support structured output" before. The vocabulary is the Gemma
  tokenizer's: a piece with the word mark shows a space, a `<0xNN>` token its byte, and the control and
  picture tokens hold no text, so a schema is satisfied by reply text alone; the thought channel keeps
  its markers, so the schema holds the reply from the first token with thinking off and from behind
  `<channel|>` with it on. Tool calls stay free text and are parsed after generation. A drafted server
  copies the scores of every verify row for such a request and takes the masked choice; other requests
  keep the argmax fast path.
- Text that a reply copies from its conversation, an edited file above all, is checked in longer passes: up
  to 128 tokens for Qwen4-35B-A3B, 47 for Inkling 2 Mini, Flint, NemoChonk, Gemma 4, Qwen3.8-27B and the
  other dense Qwen3.5-type models, 31 for Muse Glimmer, 15 for Qwen3.5-type mixtures, where it was 7. A copy
  goes that far once it has held long enough to pay for the pass, and every token is still verified.
  A long copy that breaks at an edited place goes on behind it. NemoChonk copies from its conversation too,
  and the 35B mixtures do so without a drafter as well (`--no-prompt-lookup` turns copies off).
- Gemma 4 with 4-bit weights checks drafted and copied tokens with one read of the dense feed-forward for
  up to 16 tokens, and its single steps use the same kernels: a checked token has the bits of a single
  step. The last bits of a score differ from earlier releases. `GEMMA4_DENSE_PATH=expert` brings the
  kernels of before back.
- Files whose dense 27B layers keep two scales per block in `ffn_gate` and `ffn_up` read prompts on the
  half-precision route like all others: 600 instead of 380 tokens/s for prompts of 2K and 8K tokens, with
  the same loss (KL to the BF16 weights 0.01585 and 0.01600 over 10,249 tokens).
  `SUPERROC_QWEN_FP4_F16_PREFILL=1` keeps the route of before for such files.
- Tool calls and schema replies use the two-stage output head too. A grammar used to send every step
  to the complete head: all 248,000 scores of the row computed and copied to the host. In the text of
  an argument the grammar refuses few tokens, so the top of the row decides as before the call; a row
  that it leaves open, and names and tags where most tokens are refused, still take the complete
  head. Replies are the same, draws included. Models: Qwen3.8 27B and Flash-Next, Qwen4 and the
  others with a two-stage head and a tool grammar.
- Gemma 4 and NemoChonk: a streamed tool call is sent while the model writes it, name first, as for
  the other families. Until now the whole call arrived at once when it was complete, which for a long
  file meant seconds without a sign of life. It needs the template's own call token at the start;
  text that only spells the same letters is still read when the reply is complete.
- NemoChonk: a tool call stays one when the model writes text behind it; that text is the answer's.
  It made the whole call text before. `[TOOL_CALLS]` inside a string of the arguments is data.
- Models are served with the sampling their file recommends (`general.sampling.*`: temperature,
  top-k, top-p, min-p, repetition penalty) when neither the server's flags nor the request name one.
  Until now only the Qwen 3.8, Qwen4, DeepSeek, Ling and Raon families had defaults of their own;
  Gemma 4, Muse Glimmer, Flint, NemoChonk, Inkling 2, KAT-Coder and others were served greedy, and an
  agent that sends no temperature could get the same wrong file again and again. `--temperature 0`
  brings the old behavior back. Sampled replies keep fewer drafted tokens, so they are written
  somewhat slower than greedy ones. `bench` stays greedy.
- Long prompts of the 35B mixtures (KAT-Coder V2.5, Agents-A1, Cyber, Ornith) are read with
  less waiting for memory. The router scores all experts for the rows
  of a prompt on the matrix unit, 0.67 instead of 2.0 ms per layer for 3,671 rows, and the groups of
  the large half-precision products each start at columns of their own, so that together they read
  from all channels of the memory instead of one. The GPU is busy 7 to 8 % less for that prompt with
  KAT-Coder V2.5 on a Ryzen AI Max+ 395. The router's factors enter at half precision: on 4,092
  tokens each the loss is as before (perplexity 13.53 against 13.52 on prose, 1.759 against 1.760 on code).
  Prompts under 384 rows keep the router of before. `SUPERROC_ROUTE_MATRIX=0` keeps it for all.
- The models on the Qwen runtime (Qwen3.8 27B, the 35B mixtures, KAT, Agnes, BTL-4) no longer write
  their recurrent state back with every pass. A pass reads the state once and adds what the rows
  since then changed from a log; the state is written at every eighth position, and drafted rows
  that were dropped cost nothing, where they had cost a replay. The recurrent part of a layer takes
  18 instead of 38 microseconds for three rows and 26 instead of 54 for eight. More checks per second
  with their drafters, five texts each, greedy, one request, Ryzen AI Max+ 395: Ornith 35B,
  KAT-Coder V2.5 and Agents-A1 5 %, Cyber, Qwen3.8 27B 4 %, BTL-4 and Agnes 3 to 4 %, Oxcoder 2 %.
  A reply has the same bits with and without a drafter, as before. Against earlier versions the last
  bits of a sum differ, so replies can differ in their wording; the loss on 3,066 tokens of prose and
  of code stays the same, and moving one factor by its last bit changes it as much. The new log takes
  20 MB for a 35B mixture and 42 MB for the 27B. `SUPERROC_RECURRENT_ROWS=0` keeps the state of
  before.
- Qwen4 and Qwen3.8-Flash-Next keep their recurrent state behind the same log. A pass of one, two
  and four rows over the same text takes 4, 3 and 2 % less time with Qwen4 35B (13.7, 15.9 and
  19.2 ms) and 2, 3 and 1 % less with Flash-Next (28.7, 33.3 and 46.2 ms) on a Ryzen AI Max+ 395,
  and dropped drafts no longer cost a replay of the kept rows. Drafted rows and single steps give
  the same bits, alone and in a group of requests. The copies to roll back to are gone: a drafting
  session of 4,096 tokens takes 222 instead of 276 MB with Qwen4 and 316 instead of 413 MB with
  Flash-Next. The loss on 1,000 tokens of text is 2.153 against 2.151 (Qwen4) and on 500 tokens
  2.416 against 2.434 (Flash-Next); reading the end of the prompt in single steps moves it as much.
- A check of drafted tokens starts fewer, larger steps on the GPU between the matrices of these
  models: adding a layer's result, the norm of the next one and its 8-bit copy are one step for all
  rows, with the experts' weighted sum in a mixture. The router of a mixture reads a third faster
  per row. The replies stay the same. KAT-Coder V2.5 5 %, Agents-A1 and Cyber 4 %, Ornith 35B 3 %,
  Qwen3.8 27B and Oxcoder 1 % more tok/s, measured as above. `SUPERROC_NEXT_ROWS=0` keeps the steps
  apart.
- The models on the Qwen runtime read their output head in two stages, as Flint and Inkling did
  already: a copy with 2.6 bits per weight finds the few tokens that can matter, and only those are
  computed from the head itself. Drafts of an MTP head use the same copy. The replies stay the same.
  KAT-Coder V2.5 with its MTP head, eight texts, greedy, one request, Ryzen AI Max+ 395, ROCm
  7.2.4: 9 to 13 % more tok/s, 117.3 instead of 104.5 in a short chat. The first stage itself is up
  to twice as fast, for every model that has it: 0.79 instead of 1.25 ms for four rows of a head
  with 248,320 x 2,048 weights. `SUPERROC_QWEN_SPLIT_HEAD=0` reads the whole head for every token,
  `SUPERROC_MTP_SPLIT_HEAD=0` for the drafted ones. The copy takes 2.6 bits per weight of the head
  (160 MiB here); a model without room for it runs with the whole head as before.
- Flint and Muse Glimmer reply faster, most of all in long conversations: a reply step and the
  check of drafted tokens read a layer's keys and values once for all rows, from front to back, on
  the matrix unit, in the layers that see everything and in those with a window. Flint 1.1 with its
  DFlash2 drafter: 32.8 instead of 25.5 steps per second behind 35,897 tokens of code, 42.5 instead
  of 35.4 behind 27,420 tokens of prose, 11 to 12 % more behind 3 to 4 thousand tokens and 3 to 6 %
  more in short chats. Muse Glimmer 1.5 30B (85 W): 40.8 instead of 36.8 tok/s behind 36,145 tokens
  of code, 4 to 6 % more steps per second behind 3 to 4 thousand tokens. Ryzen AI Max+ 395, ROCm
  7.2.4, one request, greedy, with the drafter's part below. The queries enter at half precision:
  replies can differ in their wording. `SUPERROC_FLINT_ATTN_MATRIX=0` keeps the kernels of before.
- DFlash2 drafters run their attention on the matrix unit: 1.8 times faster for 5 drafted tokens
  and 2.5 to 3 times for 8, behind 2,047 tokens. Inkling 2 Mini, `--recipe tuned`, greedy, 85 W:
  replies behind 3,685 / 5,080 tokens at 60.1 / 97.2 instead of 55.4 / 86.6 tok/s. Qwen3.8 27B,
  whose own pass is much longer, gains less than 1 %. `SUPERROC_DFLASH_ATTN_MATRIX=0` keeps the
  kernels of before.
- Inkling 2 replies faster in long conversations: the full-attention layers read the keys and
  values of all drafted rows in one pass on the matrix unit, from front to back. Inkling 2 Mini
  with `--recipe tuned` and its DFlash2 drafter, one request, greedy, Ryzen AI Max+ 395 at 85 W,
  ROCm 7.2.4: replies behind 3,685 / 5,080 / 31,350 / 43,357 tokens at 58.8 / 90.3 / 51.1 / 77.5
  tok/s instead of 56.2 / 86.8 / 43.6 / 62.9. The attention output differs from exact arithmetic
  as little as before; replies can differ in their wording. `SUPERROC_INK_FULL_ONEPASS=0` keeps
  the kernels of before.
- The models on the Qwen runtime (Qwen3.8 27B, the 35B mixtures, KAT, the 9B and 122B models)
  reply faster from 1,024 tokens of conversation on: the attention of drafted rows runs on the
  matrix unit and reads the cache from front to back. Qwen3.8 27B with its DFlash2 drafter behind
  43,443 tokens of code: 37.8 instead of 33.1 tok/s, with the same tokens per step (Ryzen AI
  Max+ 395, ROCm 7.2.4, one request, greedy). KAT-Coder V2.5 with its MTP head runs 6 % more steps
  per second behind 31,271 tokens and 11 % more behind 43,443 (85 W). The queries enter at half
  precision: replies can differ in their wording. `SUPERROC_ATTN_FOLDED=0` keeps the kernels of
  before. `SUPERROC_ATTN_VW_CHUNK` is gone.
- Gemma 4 with its drafter and 8-bit attention matrices: a step that checks several drafted tokens
  reads those matrices once. It read them again for every token.
- Gemma 4 replies faster in long conversations: the global attention layers check all drafted rows
  in one pass on the matrix unit. Its drafter's short list of words also takes in rare words of
  the conversation. Gemma 4 26B with its MTP drafter, one request, greedy, Ryzen AI Max+ 395, ROCm
  7.13: replies behind 4K tokens of prose and code at 79.0 and 103.7 instead of 69.7 and 93.8
  tok/s, behind 32K at 73.2 and 86.7 instead of 50.4 and 65.1, short questions about 3 % faster.
  `SUPERROC_G4_SPLIT_ATTENTION=0` keeps the attention kernels of before.
- Qwen3.8-Flash-Next: the MTP head reads a prompt in one wide pass by default, as Qwen4 already
  did with its recipe. Prompts read up to 2.6 % faster and long conversations start their reply
  sooner; `SUPERROC_FN_MTP_WIDE=0` goes back.
- Saved states of long conversations share their rows by default. A saved state copies only the
  attention rows written since the one before it, and a later turn that continues where the model
  stands copies none. Until now every saved state copied the whole conversation, two of them
  between the first and the second token of a reply. This holds for the families on the Qwen
  runtime (Qwen3.8 27B, the 35B mixtures, KAT, Flint, Inkling 2, LFM2.5 and others). Flint 1.1
  with its DFlash2 drafter, a conversation of 38,498 tokens of which 38,351 are kept, one request,
  greedy, Ryzen AI Max+ 395: the first token of the next turn after 0.23 s instead of 0.48 s, and a
  48-token reply at 56 instead of 43 tok/s, with the same text. `SUPERROC_CACHE_DELTA=0` and
  `SUPERROC_CACHE_RESTORE_SKIP=0` go back to whole copies.
- `/v1/subagents` and `/v1/orchestrations`: tasks without `max_tokens` share the total token limit
  instead of taking 4,096 tokens each. More than four such tasks were refused with
  `token_budget_exceeded` at the default limits; sixteen now get 1,024 tokens each. A server
  started with `-n` above 4,096 no longer refuses every task that names no limit.
- Qwen4's prompt attention keeps each row in one wave from its scores to its output, with the same
  results bit for bit; batches under 64 rows stay as they were. Qwen4 35B on a Ryzen AI Max+ 395
  with `--recipe tuned`, one request, no draft model: a prompt of 36,587 tokens at 3,637 instead
  of 3,570 tok/s, one of 96,398 at 3,482 instead of 3,429. `SUPERROC_FN_ATTN_ROWS=0` turns it off.
- Prompts on Qwen4 files with 4-bit ROCm weights read about 2 % faster, with the same replies
  (published Qwen4 35B file, prompts of 1,989 and 7,939 tokens, no drafts, Ryzen AI Max+ 395): the
  widest matrix kernels hold the weights in registers instead of passing them through group
  memory. `SUPERROC_FP4_LANE_GEMM=0` keeps the kernels of before.
- Prompts on Qwen3.8-Flash-Next read 0.5 to 1.0 % faster, with the same replies (published file
  with its recipe, prompts of 2,027, 3,929 and 8,504 tokens, no drafts, Ryzen AI Max+ 395, ROCm
  7.13; at 36,000 tokens the difference is within the noise of the measurement): the kernel that
  adds the result of the attention and state layers to the residual keeps its rows in registers
  instead of passing them through group memory. `SUPERROC_FN_PF_COMBINE_2560=0` keeps the kernel
  of before.
- Qwen4 files with 4-bit ROCm weights take 1.4 GiB less memory: the server no longer keeps an
  expanded second copy of 30 weight matrices, because the kernels above are as fast without it.
  A recipe file saved from an earlier release still asks for the copy; take the new one to save
  the memory.
- Flint reads prompts 6 to 8 % faster, with the same replies and log-probabilities: the small steps
  between the matrix products (residuals, norms, rotation, the sum of the experts, the cache rows)
  are part of their neighbours, and activations go from kernel to kernel at half width. Flint 1.1
  with `--recipe tuned`, no drafts, Ryzen AI Max+ 395 at 85 W, ROCm 7.2.4: prompts of 1,966 / 7,916
  / 31,516 tokens at 3,606 / 3,387 / 2,655 tok/s, before 3,366 / 3,179 / 2,465.
  `SUPERROC_FLINT_PF_FUSE=0` together with `SUPERROC_FLINT_TRAFFIC=0` goes back.
- Flint's long prompts read faster: the full-attention layers run in larger blocks that read each
  key and value once for twice as many prompt rows, with the same results bit for bit. Flint 1.1
  on a Ryzen AI Max+ 395 with `--recipe tuned`, one request, mean of three starts: a prompt of
  33,237 tokens at 2,443 instead of 2,296 tok/s, one of 69,707 at 1,834 instead of 1,647, one of
  5,421 unchanged. `SUPERROC_ATTN_ROWS=0` turns it off.
- Long prompts read faster where full attention does much of the work: each row of a prompt now
  stays in one wave from its scores to its output, with the same results bit for bit. It serves
  Qwen3.8-27B, the 2048-wide 35B models (Agents-A1, KAT-Coder, MiniCPM-V, Ornith 35B) and
  Glimmer. On a Ryzen AI Max+ 395 with `--recipe tuned`, a prompt of about 37,000 tokens reads at
  2,108 instead of 2,038 tok/s on MiniCPM-V 4.7 35B and at 535 instead of 526 on Qwen3.8-27B; at
  7,400 tokens the gain is 1 % or less. Replies are the same. `SUPERROC_ATTN_ROWS=0` turns it off.
- Requests that run at the same time on a model with a draft head share more work: they draft
  in step and read the output head once, with `--prompt-lookup` too. On files with 4-bit ROCm
  experts the check pass reads each routed expert once for up to 32 rows instead of 8; K-quant
  experts are still read once per 8. The 4-bit ROCm projections of dense and 2048-wide models
  and a dense draft head are read once for all requests as well. With `--recipe tuned`, the MTP
  head and thinking off on a Ryzen AI Max+ 395, four requests at once generate 192 tok/s together
  on Agents-A1 instead of 143 and eight 225 instead of 155 (256-token replies); on Qwen3.8-27B
  four generate 60 instead of 48 and eight 68 instead of 54 (96-token replies). Replies are
  unchanged. `SUPERROC_MTP_BATCH_DRAFT=0`, `SUPERROC_MOE_VERIFY_ROWS=8`,
  `SUPERROC_VERIFY_WAVE_ROWS=8`, `SUPERROC_VERIFY_WIDE_ROWS=0` and `SUPERROC_MTP_SHARED_FFN=0`
  restore the old steps.
- 2048-wide models with 4-bit ROCm experts (Agents-A1, KAT-Coder and others) read each expert of
  a check pass in file order. With this and a shorter draft step, Agents-A1 alone generates
  118 tok/s with its MTP head instead of 110, with the same replies.
- Qwen4-35B-A3B serves several requests at once with its standard recipe; `eight-sessions.json`
  is no longer needed. A check pass reads every weight once for all requests, their attention
  runs in one launch per step, and each request drafts what fills whole tiles of eight rows. With
  the published ROCmFP4 file and `-j 8` on a Ryzen AI Max+ 395 (one 8,200-token context for all,
  200 tokens each, greedy, thinking off), eight requests generate 249 tok/s in total (176 before),
  four 187 (168) and two 149 (138); one alone stays at 114. Greedy replies are the ones each
  request gets alone.
  [Every switch](docs/recipes.md) has a value that restores the old step.
- The batch routes `POST /v1/subagents` and `POST /v1/orchestrations` and the `NAME:team` model
  entry are on by default; `/v1/subagents` needed `--enable-subagents` before.
  `--no-orchestrator` removes the routes. The limits per request are unchanged.
- MTP drafting on `qwen35moe` models (Agents-A1, KAT-Coder, Cyber-Tiel, Ornith 35B and others)
  drafts up to 3 tokens by default (7 before) and stops at a token the head gives less than 0.50.
  On a Ryzen AI Max+ 395 the default generates 17 to 31 % faster on prose and code, 10 to 31 %
  while reasoning, and about 35 % faster with four requests at once; greedy replies are the same.
  `--draft-tokens` and `SUPERROC_MTP_PMIN` still set both.
- Gemma 4 with its MTP file stops a draft chain at a token the head is not sure of (lengths and
  gates below) and scores the 32,768 most common vocabulary rows in a draft step instead of all
  262,144. With up to 3 tokens on the 26B and 4 on the 31B (7 before), on a Ryzen AI Max+ 395, the 26B
  generates 29 to 42 % faster than before by default (87 against 61 tok/s over prose, code,
  reasoning and a 5,000-token prompt); the old default was slower than no drafter on prose and
  on the long prompt. The 31B goes from 23.8 to 27.1 tok/s in the median of twelve prompts: prose
  15 %, code 5 % and a 5,000-token prompt 19 % faster, reasoning level. Two of the twelve got
  slower, one code prompt by 7 % and one reasoning prompt by 3 %. Greedy replies are the same.
  `--draft-tokens`, `SUPERROC_MTP_PMIN` and `SUPERROC_G4_DRAFT_SHORTLIST=0` still set them. The
  draft length belongs to the identity of a saved conversation, so the ones on disk from the old
  default are read again once.
- The automatic disk cache is sized from the loaded model instead of a fixed 8 GiB: room for
  16 checkpoints of 24K tokens, at least 8 and at most 32 GiB, and at most a quarter of the
  free space. On Qwen3.8-27B 8 GiB hold nine chats of 10,061 tokens. The start line
  `event=cache_disk_sized` tells the size and the reason. What the cache already holds counts
  as its own room at a restart.
- Qwen4-35B-A3B starts faster. The packed copies of the weights are built on 16 threads beside the
  upload, and the model file stays in the page cache for the next start when there is room for it
  twice and 28 GiB more. On a Ryzen AI Max+ 395 with 128 GB a start takes 10.1 s with the file on
  the disk (15.4 before) and 4.5 to 5.6 s when it was started before (15.0). The cached file gives
  way to a growing prompt cache (`SUPERROC_LOAD_CACHE`, docs/SERVER.md).
- LFM2.5 reads long prompts faster: a new attention kernel for the prompt pass takes the place of
  the scalar one, and of the first matrix-unit one under `--recipe tuned`. On a Ryzen AI Max+ 395
  with a plain start, the 1.2B file reads 8K / 32K tokens at 6,800 / 6,070 tok/s (4,860 / 2,480
  before) and the 8B-A1B file at 4,720 / 4,340 (3,590 / 2,130 before); with `--recipe tuned` the
  1.2B file reads 32K at 7,990 (6,460 before). On a second machine of the same chip a 57,600-token
  request is answered in 10.9 s (36.8 before) and a 103,100-token one in 22.6 s (107 before). Greedy
  replies can differ in wording: the weights are rounded to half precision. Over 4,096 positions of
  four texts the mean distance (KL divergence) from the full-precision cache is 5.8e-5 for the 1.2B
  file (5.8e-5 with the scalar kernel), 2.6e-4 for the 2.6B (1.5e-4; 1.3e-4 for both without the one
  position where they differ most) and 9.7e-3 for the 8B-A1B (9.1e-3): no difference beyond the
  noise of the measurement in any of the three. For the 24B-A2B file, over 8,192 positions of eight
  texts, it is 1.2e-2 (1.3e-2 with the scalar kernel). The two mixtures were also asked for the next
  token of the text itself, at 16,384 positions: where only one of the two kernels had it as its
  first choice, it was the new one 275 times and the scalar one 317 times (p = 0.09). The first four
  texts gave 128 and 163 (p = 0.05); four more, read to decide the question, 147 and 154 (p = 0.73).
  A loss is not shown; a few tenths of a point are not excluded. For scale: until the change further
  down that gives every pass the same kernels, reading the same full-precision cache in passes of
  512 instead of 4,096 tokens moved the three files by 6.0e-4, 1.1e-3 and 1.6e-2. The attention of a
  token does not depend on where the prompt is cut into passes. `SUPERROC_LFM2_ATTN2=0` keeps the
  older kernels, and `SUPERROC_LFM2_PF_WMMA=0` alone still asks for the scalar one.
- LFM2.5 with `--recipe tuned`: prompt passes of more than 2,048 tokens are 8 to 11 % faster, with
  the same logits bit for bit. The half-precision activations are written once, by the norm itself.
  On a Ryzen AI Max+ 395 the 1.2B file reads 4K / 8K / 32K tokens at 10,040 / 9,690 / 8,180 tok/s
  (9,170 / 8,760 / 7,540 before). A file whose attention or feed-forward weights mix ROCmFP4 with
  another type reads the mixed blocks without these kernels and says so at load; until now such a
  block read rows of the wrong format. No published LFM2.5 file has one.
- LFM2.5 files in ROCmFP4 read short and middle prompts faster, without a recipe: every prompt pass,
  whatever its length, runs its dense projections on the half-precision matrix kernels, and passes
  of 128 tokens and more run the routed experts there too. Until now that took `--recipe tuned` and
  passes of more than 2,048 tokens (experts: 1,024). One pass on a Ryzen AI Max+ 395 (ROCm 7.13),
  against `--recipe tuned` before: 512 tokens at 10,120 tok/s with the 1.2B file (7,690 before) and
  6,860 with the 8B-A1B (3,790); 2,048 tokens at 10,330 (8,080) and 7,920 (7,210); 4,096 tokens as
  before to 2 % faster. Against a plain start before, 4,096 tokens too: 10,550 (6,910) and 8,350
  (4,820). A pass of 64 tokens or fewer takes longer: 17 instead of 12 ms on the 1.2B file, 41
  instead of 38 ms on the 8B-A1B. Over 65,504 positions of eight texts the perplexity of the 8B-A1B
  file is 0.9995 times the one before on average, and between 0.993 and 1.004 times it on a single
  text. What a prompt pass computes for a token no longer depends on the length of the pass: with
  passes of 512 and of 4,096 tokens the logits of the 1.2B, 2.6B, 8B-A1B and 24B-A2B files are the
  same bits. Passes of fewer than 128 tokens still run other expert kernels on the two mixtures, and
  the server no longer leaves such a rest behind the widest pass.
  `SUPERROC_LFM2_PF_F16DENSE=0` takes 8-bit activations and the grouped experts instead, also at any
  length.
- LFM2.5 files in K-quant formats read long prompts faster: they keep their 8-bit activations in
  passes of more than 2,048 tokens. A 1.2B test file in Q4_K, converted from the ROCmFP4 one, reads
  4,096 tokens at 9,750 tok/s (6,950 before) and 12,000 at 9,320 (6,650) in `superroc bench` on a
  Ryzen AI Max+ 395 (ROCm 7.2.4); over 4,094 positions of each of four texts its perplexity is 0.998
  to 1.002 times the one with 16-bit activations, and with a published Q4_K_M file 0.995 to 1.003
  times over eight texts (the mean is 1.000). Every attention or feed-forward block chooses for
  itself, so a few weights in Q8_0 or F16 no longer take the rest of the file off these kernels.
  Blocks with Q8_0 weights keep 16-bit activations: 8-bit ones would nearly double their speed on
  short prompts, but cost 0.2 % of perplexity on average, and up to 0.6 %, over eight texts with a
  published Q8_0 file. `GLIMMER_W8A8_MAX_BATCH=2048` brings the old limit back.
- Routed experts in 16-bit floats (Qwen MoE and LFM2.5 files): when the values of a token are too
  large even for the smallest scale, only that token goes to the grouped kernels. Until now its
  whole pass did, so the results of its neighbours depended on it. In 60,000 tokens of five files no
  token needed it.
- Prompts on seven published ROCmFP4 files are read with the routed experts in 16-bit floats by
  default: KAT-Coder V2.5 Dev, its abliterated version, Cyber-Tiel Coder and Agents-A1 (of the last
  three the files with 8-bit draft tensors), Nex-N2.5-mini (STRIX_LEAN), MiniCPM-V 4.7 35B
  (LEAN-Q6K-trunk) and Ornith 1.5 35B (LEAN-v1); all but Ornith with the mixers in 16-bit floats
  too. On a Ryzen AI Max+ 395 (ROCm 7.2.4) the first five read prompts of about 3,000 tokens at
  3,220 to 3,290 instead of 1,880 to 1,890 tokens per second and of about 11,000 at 2,960 to 3,020
  instead of 1,840 to 1,870. MiniCPM-V reads them at 2,730 instead of 1,930 and 2,580 instead of
  1,900, and Ornith about a third faster. The perplexity of the prompt pass is at most 0.4 % higher
  on each of three texts, but a greedy reply can differ. The pass needs less memory: 257 instead of
  582 MB of scratch for 4,096-token passes. Other `qwen35moe` files keep the pass they had.
  `--recipe family` keeps the old pass for these as well, and `SUPERROC_MOE_F16_EXPERTS=0` or
  `SUPERROC_MOE_F16_MIXERS=0` turns one half off. A conversation saved with the other pass is read
  again once. A file is recognized by its storage layout and by the model names in its header:
  another model that is only stored alike keeps its pass, and the log says
  how to turn the faster one on (`--recipe tuned`).
- A prompt read with the 16-bit experts gets the same prompt passes whether or not other requests
  run. Steps of 512 tokens beside a running reply could leave a last pass under 128 rows, which
  takes other kernels, so a greedy reply could differ from the one the same request gets alone.
- With `SUPERROC_CANONICAL_CACHE=1` a Qwen mixture of experts reads every prompt pass on one expert
  route. The 16-bit experts take passes of 128 rows and more only, so a short turn and the same
  text read in one request could end in different replies.
- A kernel launch that the GPU runtime refuses during a dense Qwen step fails the request. For some
  widths the engine tried the same launch again without end and the server crashed.
- Prompt processing on 2048-wide models is faster, stock files included: the prompt projection
  is fused with its convolution, and K-quant expert tiles no longer compute unused tails.
- The 4-bit generation kernels that ran out of registers at several rows no longer park values in
  memory: the attention output of the 2560-wide models and the packed output of the 2048-wide ones.
- Qwen4 35B generates faster with the same replies: with its draft head 96.4 to 98.8 tokens per
  second in prose and 142.9 to 145.0 in code on a Ryzen AI Max+ 395, and without a drafter 77.0
  instead of 70.8 (eight replies of 120 tokens, two starts each). A step of one to four tokens
  loads the weights of the shared input projection before it uses them (`SUPERROC_Q4_DENSE_ROWS4=0`
  goes back), the router and the shared expert run as one launch (`SUPERROC_Q4_SHARED20=0` goes
  back), and a step of one token reads its experts with the kernels of two and three.
- Generation on 2048-wide models launches three pairs of steps as one each, and recorded
  generation passes run straight on a GPU queue.
- A card that does not match the build is refused only when a GPU is needed, so `--help`, CPU
  runs and the evaluation client work on a machine without one.

- With several clients, a free session goes to the client address with the fewest running
  requests. Clients took turns before, whatever they already held.
- A server with several sessions can read a long prompt in shorter steps while nothing else
  runs, so that a request arriving meanwhile starts sooner: `SUPERROC_SHARED_PREFILL_STEP=N`.
- Qwen4 files with 8-bit experts read prompts about 20 % faster: on a Ryzen AI Max+ 395 a 44 GB file
  with 24 layers of 8-bit gate and up experts goes from 2,990 to 3,590 tok/s at 2,048 tokens and from
  3,140 to 3,810 at 8,192. Perplexity on two texts is 0.999 and 1.003 times the value before; replies
  can be worded differently. `SUPERROC_FN_Q8_EXPERT_TILES=0` keeps the old pass.
- The prompt tiles for BF16 weights and one optional 64-token tile no longer keep values in
  memory in builds made with ROCm 7.2.4 (up to 47 registers did not fit before). Results are
  unchanged.
- Inkling 2 Mini reads prompts faster with `--recipe tuned`: +1.6 % at 2,200 tokens, +2.5 % at
  8,000 to 10,000 and +5 % at 34,000 (2,076 to 2,181 tok/s), measured on a Ryzen AI Max+ 395 with a
  ROCm 7.2.4 build, old and new kernel in turns on the same texts. The attention kernel needs
  7 to 29 % less time: it kept values in memory in 7.2.4 builds, and with 7.2.4 and 7.13 it used so
  many registers that only half of its groups could run at once. Replies are identical.
- Gemma 4 writes replies about 2 % faster without a drafter: 60.2 to 61.3 tok/s with the 26B model
  in a ROCm 7.2.4 build on a Ryzen AI Max+ 395, old and new kernels in turns on 16 replies, all
  texts equal. The attention kernels of a decode step and of a pass over drafted tokens no longer
  keep values in memory and need 8 to 30 % less time.
- A greedy reply under a response schema takes the model's best token as it is when the schema
  admits it, instead of building a mask for every token, and in a pass that verifies a draft
  without copying the logits of such tokens. The replies are the same; on Qwen4 35B with its
  draft head a pass takes about 2.5 ms less.
  `SUPERROC_JSON_ARGMAX=0` returns to the masks.
- Drafts on Qwen4 and Qwen3.8-Flash-Next read the smaller of the two output heads when the MTP file has
  one of its own; until now they always read the model's. That is faster with a 4-bit head in the MTP
  file; files whose own head is the larger one run as before, and replies do not change. The start log
  names the head; `SUPERROC_FN_DRAFT_HEAD=trunk` keeps the model's.
- A mixture-of-experts file on the `qwen35moe` architecture that carries its own MTP block (Cyber-Tiel,
  KAT-Coder, Agents-A1, Ornith 35B and others) drafts with it when no speculative option is given, if the
  block is stored in Q8_0. Until now it needed `--speculative mtp`. Cyber-Tiel 35B on a Ryzen
  AI Max+ 395 (ROCm 7.2.4, temperature 0.7, two starts each): text 76.7 to 94.2 tok/s, code 76.7 to 123.6,
  two requests at once 108.9 to 144.6 together, four 154.3 to 189.4; KAT-Coder text 76.6 to 102.0, code
  76.6 to 117.1, two requests 99.4 to 147.1, four 148.7 to 193.9; the same replies; 0.9 GB more GPU
  memory. `--speculative off` serves without the drafter.
- A drafter that the server chose by itself gives way: if the context fits into the GPU memory only
  without it, the server starts without it and says so. The same holds for the block of a dense file.
- Copies from the session's own text go along with a draft model without `--prompt-lookup`: for
  Qwen3.8-27B and the other Qwen3.5-type models, the 35B mixtures, LFM2.5, Flint, Nanbeige, Muse
  Glimmer and Inkling 2 Mini. `--no-prompt-lookup` turns them off. One request on a Ryzen AI Max+ 395,
  temperature 0, thinking off, one run each: editing a file 74.5 to 82.1 tok/s on Muse Glimmer 1.5 and
  101.2 to 118.8 on Inkling 2 Mini, quoting a passage 72.8 to 76.9 and 109.8 to 119.6; essay, new code
  and chat the same speed; every reply the same.
- A copy goes on with a pattern that the text already shows twice in full (table rules, zeros,
  repeated rows) instead of ending with the text. `SUPERROC_LOOKUP_PERIODIC=0` turns it off.
- Pictures may have up to 67 megapixels (33.5 before) for every model that reads images, so the
  48 and 50 megapixel photos of phones are read. Decoding one takes 740 MB of memory at most.
  The reference pictures of an image edit share the same limit.
- Finding the best token of a greedy step takes 8 instead of 118 microseconds over 262,144 scores and 3
  instead of 19 over 32,768 (the launch timed alone on a Ryzen AI Max+ 395, ROCm 7.2.4). The same token,
  also between equal scores. All families that pick tokens on the GPU use it.
- Chat Completions answers a request that names no model with the loaded one, as Responses, Messages
  and Completions do. It was refused with 400 `missing_model`. A wrong name is still refused.
- Ling 3 computes the output values of a prompt only in its last pass; the passes before it left
  theirs unread. Replies, saved conversations and restored ones are the same.
- A DFlash-2 drafter for Inkling 2 that carries no copy of the model's embedding norm gets the model's own. Such files
  drafted nothing that was kept: 50.7 instead of 37.7 tokens per second over nine texts with a third-party drafter
  file. Files with a copy draft as before. The start prints which token rows a drafter gets, and
  `SUPERROC_DFLASH_TOKEN_ROWS=raw` or `=target` overrules the choice.
- Gemma 4, Raon 1 and Ling 3 keep long conversations in RAM. The cache in RAM had a fixed size: a
  conversation of more than 166,000 tokens on Gemma 4, 43,000 on Raon 1 or 67,000 on Ling 3 never
  fitted, and a few short ones pushed out a long one that did. Without the disk cache its next turn
  was then read again, from its start or an early point. The cache now takes up to 32 GiB of free
  memory and keeps at least the old amount as long as 4 GiB stay free. `--cache-ram-bytes` and
  `--cache-floor-bytes` work for Raon 1 and Ling 3, which ignored them, and `--cache-ram-bytes` can
  also raise the size on Gemma 4. For these models and NemoChonk the cache in RAM stays below the
  memory limit of a container and leaves a sixth of it free there, beside the floor on the machine.
- Gemma 4: the next turn of a long chat reads only what is new. The saved prompt was cut down to a
  multiple of 2,048 tokens, so every turn read up to 2,047 tokens of the chat again.
- Qwen3.8 9B and 27B, the Qwen MoE models, Flint, Flint 1.1, North Mini Code and MiniCPM5 read a
  prompt in one piece, up to 4,096 tokens at a time. Each place that the conversation cache saves
  ended a pass, and the tokens behind it ran as a short, slower one. The same places are now saved
  after the first token is out. On Qwen3.8 27B with the disk cache the first token comes after 645
  instead of 781 ms at 300 tokens, 1.52 instead of 1.69 s at 1,000 and 3.74 instead of 4.03 s at
  2,400 (Ryzen AI Max+ 395, ROCm 7.2.4, medians). A reply after a saved place is now the one of a
  prompt read in one piece; it could differ in its rounding. `SUPERROC_INPASS_CHECKPOINT=0` cuts the
  prompt as before.
- LFM2.5 and Inkling 2 Mini no longer read the last tokens of a prompt in a pass of their own when
  the conversation cache writes to disk, which it does by default. The state near the end of the
  chat is copied inside the last pass, as it already was without the disk.
- Several users: a long prompt is no longer read in steps of 512 tokens because another long
  prompt waits for a copy of its own state. The short steps stay where somebody waits for a token.
- Gemma 4 reads a prompt of up to 2,048 tokens in one pass. Its last few tokens were a pass of
  their own, so that the chat could be saved in front of them. The first token of a new chat comes
  after 221 instead of 295 ms at 300 tokens and after 556 instead of 671 ms at 1,000 (26B, Ryzen
  AI Max+ 395, ROCm 7.2.4, disk cache on, medians).
- ROCmFP4 models check nine or more tokens in one pass faster, with the same results: Muse Glimmer
  1.5 takes 135 instead of 182 ms for 16 tokens at a depth of 4,096. Qwen3.8 27B with its DFlash2
  drafter and two users together writes code at 76.5 instead of 63.3 tok/s and prose at 42.9
  instead of 42.1 (Ryzen AI Max+ 395, ROCm 7.2.4). `SUPERROC_FP4_CHECK_TILES=0` turns it off.
- Muse Glimmer copies a repeated passage 15 tokens at a time once the first seven were right; it
  copied seven. Muse Glimmer 1.5 writing 128 tokens that stand in its prompt: 86.7 to 105.2 tok/s
  after 4,000 tokens of prose and 69.0 to 105.2 after code, with the same replies. Eight short chats
  are 2 % faster on average (`--recipe tuned`, DFlash2 drafter, temperature 0, one request, Ryzen AI
  Max+ 395, ROCm 7.2.4). Requests that share a pass still copy seven. `SUPERROC_LOOKUP_DEPTH=7`
  keeps it at seven for all.
- **Gemma 4 with its drafter copies what a reply repeats.** Where the reply repeats the
  conversation, up to seven tokens per step come from there instead of the draft model. Gemma 4 26B
  A4B rewriting, renaming and filling in given text: 110 to 133 tok/s before, 166 to 178 now. It also
  reads the chosen tokens from the GPU instead of the scores of the whole vocabulary: prose 70 and 72
  to 72 and 74 tok/s, code 90 and 106 to 94 and 110. All eight replies are the same as before
  (temperature 0, short prompts, one request, Ryzen AI Max+ 395, ROCm 7.2.4). `--no-prompt-lookup`
  turns the copies off.
- Inkling 2 Mini checks drafted tokens faster: the parts of an activation that nine lanes read at once no longer lie in
  the same bank of shared memory, and up to four rows share one read of an expert's down weights (two before). In a
  kernel test the routed experts of a pass over 8 rows take 33.6 ms instead of 41.8, over 4 rows 23.4 instead of 26.1;
  a plain step is unchanged. All outputs are the same bytes.
- Inkling 2 Mini with its DFlash2 drafter, one greedy request: the number of drafted tokens checked per round follows
  the measured time of each further row and the measured accept rates of this drafter. Before, it used the prices of the
  other drafter and never checked more than five of seven. Together with the faster expert reads, on Ryzen AI Max+ 395
  with the published command, two rounds: prose after a prompt of 3,718 tokens 46 -> 52 tok/s, code after 5,113 tokens
  72 -> 80, eight chat prompts 66 -> 73 on average, none slower. `SUPERROC_INK_DFLASH_WIDTH=table` brings the older rule
  back. Several requests at a time keep the older rule.
- Inkling 2 Mini with its DFlash2 drafter, one sampled request (temperature above 0): only as many drafted tokens are
  checked per round as pay for themselves, or none; before, all seven were checked every round, which on text that is
  hard to guess was slower than no drafter. At temperature 1 on Ryzen AI Max+ 395, one run: prose after a prompt of
  3,718 tokens 32 -> 47 tok/s (45 without a drafter), code after 5,113 tokens 43 -> 72, eight chat prompts 55 -> 66 on
  average (48 without). The choice is made from the drafter's certainty before a token is drawn, so the distribution of
  the replies stays the model's own.
- NemoChonk prompts, builds with ROCm 7.13 or 10.2 only: the expert matrix products take 14 to 16 %
  less GPU time and a whole prompt of 2,100 to 28,700 tokens 2 to 5 % less, with the same replies
  (one request, Ryzen AI Max+ 395). The newer compiler (LLVM 23) copied the running sums at every
  skipped block and used so many registers that half as many work groups ran at once. The release
  package is built with ROCm 7.2.4, whose compiler does not do that: it gains nothing from this
  change and keeps the same machine code.
- NemoChonk takes the working memory of its prompt passes in two steps instead of growing with every
  longer prompt: 1.7 GiB for each session when the model loads, 6.2 GiB from its first prompt pass
  above 4,096 tokens on (the log says which). Growing stopped the GPU for about 80 to 110 ms in the
  first longer prompts after a start; now at most the first prompt above 4,096 tokens pays for a step.
  The key scores of the sparse attention are worked out in blocks of rows, so this memory no longer
  grows with the context.
  A machine that keeps 32 GiB free beside it gets the larger piece when the server starts, so the
  first long prompt no longer waits for it: a first prompt of 5,257 tokens on the 95B model takes
  1.88 s, like the later ones, instead of 2.49 s (Ryzen AI Max+ 395, one request).
- NemoChonk prompts of 2,100 to 28,700 tokens give their first token 8 to 14 % sooner with the
  release package (ROCm 7.2.4) and 13 to 20 % sooner in builds with ROCm 7.13. The replies are the
  same, probabilities included (six requests
  at temperature 0, two starts each, the model's recipe, Ryzen AI Max+ 395; measured together with
  the changes to the expert products and the working memory). The fast form of the dense projections
  now serves prompts of any length from 1,024 tokens, not only multiples of 256; the router uses it
  too; and rows that are only read as half-precision numbers are written that way at once.
- Gemma 4 26B: the routed experts of a prompt pass run in kernels built for its two matrix sizes,
  and the lists of rows per expert are formed by all threads of a block instead of one. Same
  values. The speed is part of the entry on Gemma 4 prompts below.
- Gemma 4: the attention of the full layers rotates the keys of a prompt chunk once and reads them
  formed; the small steps between the layers of the 26B run in two launches instead of nine; the
  whole prompt pass runs on one GPU queue, with one conversion of its input for queries, keys and
  values. Same values. `SUPERROC_G4_PROMPT_TAILS=0` and `SUPERROC_G4_PROMPT_QUEUE=0` go back to
  the separate steps and to two queues.
- Gemma 4 reads prompts on half-precision activations by default, the routed experts of the 26B
  included. Prompt speed on a Ryzen AI Max+ 395 (published ROCMFP4 files, one request, a fresh
  prose prompt, two rounds in swapped order, tok/s), together with the two entries above:
  26B 2,049 tokens 1,749 to 3,058, 8,193 tokens 1,620 to 2,660, 32,001 tokens 1,175 to 1,877;
  31B 2,049 tokens 222 to 458, 6,001 tokens 217 to 448. Replies can differ from those of earlier
  versions, since the activations are rounded less. The memory for it (161 MB on the 26B, 88 MB
  on the 31B) is taken at the load and named in the log; where it is missing the server starts
  all the same and stays on 8-bit activations. `SUPERROC_G4_F16_PROMPT=0` goes back to them.
  Conversations that an earlier version saved to disk are read anew once.
- The attention of a Gemma 4 prompt pass computes with one half-precision number each for queries,
  keys and weights instead of two, at half the products. Same tests as in the entry above: 26B
  3,187 tok/s at 2,049 tokens, 2,845 at 8,193 and 2,150 at 32,001; 31B 465 at 2,049 and 463 at
  6,001. Perplexity of six texts inside a model turn on the 26B (2,047 scored tokens each), against
  the 8-bit prompt pass of before: 0.999 times on average. `SUPERROC_G4_LEAN_ATTENTION=0` brings
  the second number back.
- Ling 3.2 air reads long prompts three to four times as fast: 2,127 tokens per second instead of
  607 on a prompt of 2,063 tokens, 2,325 instead of 551 on 8,192. With `--recipe tuned` the
  published file takes 2,048 tokens per pass, on half-precision rows and the matrix cores. Two
  sessions at once wait less, too: the longest wait for a first token while a long prompt is read
  fell from 1.14 to 0.88 seconds. The server needs about 1.5 GiB more memory. Perplexity stays
  where it was (ratio 0.997 and 1.002 over two sets of texts); replies can differ in wording. Other
  files of this model keep the earlier route; `LING3_PREFILL_CHUNK=512 SUPERROC_LING3_PF16=0`
  brings it back for this one.
- Ling 3.2 air drafts one token ahead with the model's own draft layer when the server is started
  without speculative options, the published file is loaded and no picture projector is. The replies
  are the same; code comes 9 to 18 % faster, prose 4 to 9 %. The draft layer needs 3.5 GiB of memory
  and takes 2 to 7 % of the prompt speed. `--speculative off` turns it off. The check of the drafted
  tokens shares its work between the rows of a pass, which is what makes drafting pay for this
  model; `SUPERROC_LING3_VERIFY_MT=0` keeps the earlier check.
- Qwen4 and Flash-Next: past 2,048 cached rows, each attention layer picks the blocks it reads in
  fewer launches. The index entry of the new rows (query projection norm, rotary, store, pool) is
  one launch instead of four, the marks and lists one instead of two, and they work in memory of
  their own, so they no longer hold up the rest of the layer. Greedy replies are the same. On a
  Ryzen AI Max+ 395 with prompts of 3,700 to 4,000 tokens (one code, one prose), Qwen4 35B writes
  0.8 to 0.9 % faster without drafts (73.95 to 74.58 and 74.21 to 74.82 tok/s) and 0.7 to 0.8 %
  faster with its published recipe at a fixed draft length (156.5 to 157.8 and 103.0 to 103.7);
  Flash-Next without drafts gains 0.4 and 1.1 % (39.53 to 39.70 and 39.02 to 39.44). Shorter
  contexts do not change. `SUPERROC_FN_NARROW_SELECT=0` keeps the older launches.
- Models of the Qwen 3.5/3.6 35B kind write a little faster with a drafter: +2 % on code and about
  +1 % on prose, with the same replies. The step that sorts the chosen experts of a check pass took
  7 to 64 microseconds in each layer, more with each drafted token, and now takes 2.4 at most.
- Gemma 4 26B writes a little faster with its drafter: +2 % on code and about +1 % on prose, with
  the same replies. It is the same step of the check pass as for the 35B models.
- Gemma 4, Flint 1.1 and Inkling 2 find the top tokens of a step with a two-bit copy of the output
  head and compute only those with the real head, as Qwen4 does. With their drafters, seven short
  chats and two texts of 4,000 tokens, the same replies: Gemma 4 26B +2.8 %, Flint 1.1 +3.0 %,
  Inkling 2 Mini +3.5 % (`--recipe tuned`, temperature 0, one request, Ryzen AI Max+ 395, ROCm 7.2.4).
  Requests that need every value (log probabilities, frequency and repeat penalties, grammar masks,
  top-p without top-k) take the whole head. `SUPERROC_G4_SPLIT_HEAD=0` and
  `SUPERROC_QWEN_SPLIT_HEAD=0` turn it off.
- Checking 9 to 32 drafted or copied tokens, or a step for 9 to 32 users, multiplies ROCmFP4 weights
  on the matrix unit, with the same bits: 16 tokens on Muse Glimmer 1.5 take 96 instead of 146 ms
  behind 4,096 tokens and 119 instead of 166 ms behind 32,768 (Ryzen AI Max+ 395, ROCm 7.2.4).
  `SUPERROC_FP4_CHECK_MATRIX=0` turns it off.
- The one-token step of dense ROCmFP4 models runs merged launches, and tall weight matrices are read
  in tiles, with the same replies. Without a drafter: Muse Glimmer 1.5 13.9 to 15.1 tok/s, Qwen3.8 27B
  14.1 to 14.8, Gemma 4 31B 10.5 to 10.8 (128 tokens behind 2,500 to 2,800, temperature 0, one
  request, Ryzen AI Max+ 395, ROCm 7.2.4). `SUPERROC_STEP_FUSE=0` and `SUPERROC_FP4_TALL=0` turn
  them off.
- The norms of one to 64 rows keep the row in registers instead of reading it twice, for every model
  whose width is a multiple of 256: 2.6 instead of 8 microseconds at 6,656 values, same bits.
  `SUPERROC_HELD_NORM=0` turns it off.
- Flint and Flint 1.1 check two to four drafted tokens with the merged launches of the one-token
  step (`SUPERROC_FLINT_ROWS_FUSED`), and their query, key and value projections finish each head as
  soon as its values are there (`SUPERROC_FLINT_QKV_HEADS`). Every weight is read once for all rows
  and every logit keeps its bytes. Both are on in the tuned recipe.
- Qwen4 and Qwen3.8-Flash-Next files with ROCmFP4 weights read prompts faster, with the same replies
  and log probabilities. The half-precision rows that the prompt kernels gather lie 128 or 256 bytes
  further apart than their width; rows exactly 4, 5 or 8 KiB apart meet in a few memory channels and
  wait for each other. Qwen4 35B, prompts of 2,048 / 8,192 / 32,768 tokens: 4,255 / 4,290 / 4,283 to
  4,398 / 4,599 / 4,428 tok/s with ROCm 7.13; about 2 % with the release package (ROCm 7.2.4).
  `SUPERROC_FN_HALF_PITCH=0` packs the rows as before.
- NemoChonk prompts: the matrix products of the routed experts keep the weights in registers, decoded
  once for two products, from 1,536 prompt rows on (first half) and 3,584 (second half), with the same
  bytes. The first half takes 13 to 14 % less time at 2,048 and 4,096 rows (ROCm 7.13).
- NemoChonk with the published ROCmFP4 files makes `--draft-tokens` drafts in every round, because two
  drafts pay on every kind of text there; docs/recipes.md has the switches that the published recipe
  sets on top.
- Gemma 4's draft model stops at the first token it is unsure of, instead of drafting every chain to
  its full length and dropping the rest. The same tokens are checked, so the replies stay the same.
  `SUPERROC_G4_DRAFT_LOOK=0` drafts the whole chain again.
- Inkling 2 with its DSpark drafter waits longer after each draft that did not pay, up to eight plain
  steps; one that paid ends the wait.
- Flash-Next with `SUPERROC_SPEC_CTRL=1` (the tuned recipe sets it) prices the length of its drafts by the
  clock for sampled requests too, not for greedy ones only. It serves a request that decodes alone; one
  with a seed keeps the lengths that repeat.
- The first word of a short turn comes sooner on Qwen3.8 27B, Flint and the 35B mixtures. A prompt pass whose
  last 256-token tile is only partly filled spreads its work over the whole GPU, and passes of 2 to 127
  tokens take the half-precision kernels too, which before began at 128. On a Strix Halo 76 new tokens of the
  27B are read in 241 ms instead of 402, 101 new tokens of Flint 1.1 in 120 ms instead of 176, and an answer
  of a tool with 10 to 30 new tokens starts after 45 to 72 ms instead of 90 to 129 on Flint 1.1, after 148 to
  156 ms instead of 203 to 223 on the 27B, after 76 ms instead of 113 (12 tokens) on Flash-Next.
  `SUPERROC_F16_MIN_ROWS=128` and `SUPERROC_MOE_F16_ROWS=128` give the old limits back.
- Inkling 2 with thinking off and without tools starts its answer with the first token it writes. Until now it
  opened a thought every time and the engine closed it, five tokens that nobody saw. The prompt now ends with
  them, so `prompt_tokens` is five higher and `completion_tokens` five lower for the same answer.
- Gemma 4 drafts longer chains and stops them earlier: up to 5 tokens with a gate of 0.70 on the 26B (3 and
  0.50 at first), 7 and 0.65 on the 31B (4 and 0.40), when `--draft-tokens` is not given. Greedy replies of the
  26B come 6 % faster than with 2 tokens and a gate of 0.50, sampled ones 2 %.

### Fixed

- Inkling 2 Mini calls tools with thinking off. It used to say that it had no such tool in every second
  request; its prompt now ends in a short closed thought when tools are on offer. A reasoning budget of 0
  counts as thinking off for it as well.
- A reply that writes a file inside a tool call copies unchanged lines from the prompt although line ends and
  quotes are escaped there: one 1,200-token file went from 99 to 174 tok/s on NemoChonk, one of 1,700
  tokens from 105 to 255 on Inkling 2 Mini. The text does not change. `SUPERROC_LOOKUP_ESCAPED=0` turns it off.
- NemoChonk copies drafts from the conversation where a reply repeats it, as the other families do: up
  to seven tokens in one check pass. `--no-prompt-lookup` turns it off.
- NemoChonk: where a reply opens a tool call, the engine lets it write the name of an offered tool only.
  In 5 of 288 calls the model put another word there (`function_calls`, `functionget_weather?`)
  and the call was lost in the answer. Arguments and everything else are written as freely and as fast
  as before. `SUPERROC_NEMO_CALL_NAMES=0` turns it off. A name with `function.` or `functions.` in
  front, from any source, is read as that call.
- Flint: a request that asks for thinking by name (`enable_thinking`, `reasoning_effort` and the
  like) always gets it. The prompt opens the thought then; the model alone left the opening tag
  out before many math problems and thought in the visible answer. Requests that say nothing about
  thinking are unchanged.
- Streamed orchestrations send the end of a task, with its result, when it ends. Until now all of
  them came after the last task, behind the text of the final reply. Each result now stands in
  front of everything that is made from it.
- `/v1/orchestrations` and `/v1/subagents`: a task that used up its `max_tokens` before the first
  word of its text, mostly on a thought, is `failed` with the code `no_text` instead of completed
  with an empty text. The same holds when the context was full before that, and the message names
  which of the two it was. Its thought, finish reason and usage are still in the result, and tasks
  that wait for it are skipped. With `best_of` such a candidate is never the best one. Chat with
  `n` above one is unchanged: the choice has `finish_reason: "length"`.
- `{{id}}` is replaced only in what a plan writes for one task. Braces in the shared `messages`, and
  in the conversation of a `NAME:team` request, stay as they are.
- `POST /v1/messages/count_tokens` gives the `input_tokens` of the same Messages request for
  every model family. Glimmer and LFM2 chats were counted with another family's chat template, so
  a client that trims or compacts by the count decided on a wrong number. Ling requests with a
  picture are counted instead of refused, and `NAME:team` is counted instead of answered with
  404: its count is the first prompt of the lead, the tool for handing over tasks included.
- `parallel_tool_calls: false` (Messages: `disable_parallel_tool_use: true`) and a named function
  give at most one call with every model, streamed and buffered. Glimmer, Gemma 4, Ling, North
  Mini Code, NemoChonk and Raon could return several, LFM2 and Inkling too when the model was
  free to call or answer. The model now stops behind its first complete call, so it writes no
  second one that the client would not get, `usage` does not count one, and the next turn
  continues from the call instead of reading the conversation again from an earlier point. With
  such a call the finish reason is `tool_calls`, also when the token limit fell behind it. LFM2 is
  the exception where it writes several calls in one list: it stops behind the list, the calls after
  the first are left out, and `usage` counts them.
- NemoChonk and Gemma 4: a second call that the token limit cut, in its arguments or in its name,
  is no longer shown as text beside the complete first one.
- NemoChonk: a call of a tool that the request does not offer stays in the answer as text, as with
  the other models. It was dropped without a word.
- An answer that shows a call in quotation marks and then makes one keeps all of its text in a
  streamed reply. Ling, Raon and NemoChonk lost what followed the opening mark.
- LFM2.5: text that the model writes behind a call reaches a streamed reply too. A call that the
  answer only shows, in backticks or in a code block, stays text as with the other models; it was
  cut out of the answer and returned as a call. A buffered reply keeps the line break in front of
  a call, as the streamed one does.
- Models that run without a draft model and with `--cache-disk off`: a prompt of 513 to 2,048
  tokens read beside other requests no longer ends in an extra pass of its last few tokens. The
  server keeps a copy of the conversation shortly before the end of a prompt. For a prompt read
  alone, the copy is taken inside the last pass; beside other requests the prompt was cut there,
  and the short pass rounded differently. The log probabilities of the first token were up to 0.27
  (OxCoder 9B) and 0.22 (KAT-Coder) away from those of the same prompt read alone, and are now
  equal: prompts of 699 to 7,496 tokens beside two requests at temperature 0. With the disk cache,
  the default, a prompt is cut at the copy in both cases, as before. What can still differ beside
  other requests is in docs/SERVER.md.
- A thinking setting works under the names clients use, on Chat Completions, Messages and
  Responses alike. `reasoning`, `enable_thinking`, `think`, `thinking_budget`,
  `thinking.budget_tokens` on Chat, the token limits on Messages and `thinking` or `thinking_option`
  in `chat_template_kwargs` were dropped without a word, so a model thought after an "off" or
  without its limit. A field that only looks like a thinking setting is named in the log. See
  [reasoning controls](docs/SERVER.md#reasoning-controls).
- Thinking fields that contradict each other no longer refuse a request: off wins, else the
  endpoint's own field, and one log line names the two and the choice. `reasoning_effort` "high"
  beside `enable_thinking: false` was a 400, on Inkling 2 a `reasoning_strength` beside it was a
  thought, and Qwen4 refused it. A `reasoning_strength` of `none`, `off` or zero turns thinking off
  on every model; on Qwen4 it was refused.
- A field with the value null counts as not sent. `thinking: null` was a 400.
- A request wins over the server's `reasoning_strength` on every endpoint and model. On Messages and
  Responses, Inkling 2 kept the server's level when a client said on, off or named an effort; Qwen4
  answered an off with an error, and Qwen4 and Muse Glimmer ignored the request's effort.
- `--chat-template-kwargs '{"enable_thinking": false}'` turns thinking off. The server read only
  `reasoning_strength` from that flag and ignored `enable_thinking`, `reasoning_effort` and
  `preserve_thinking`. A flag of its own wins over a key there, and the log names a key that does not
  count or that the server does not read.
- `/v1/subagents`, `/v1/orchestrations` and chat with `n` above one read the same thinking fields. A
  task's wish wins over the request's under any name: before, a request `reasoning_effort` and a
  task `enable_thinking` were a conflict that failed the task, a task's own `chat_template_kwargs`
  dropped the request's off, and `n: 2` ignored every name but five. A wrong value is a 400 before
  any task runs.
- A thinking flag on the command line wins over a recipe's under another name. `--think off` beside
  a recipe with `--reasoning-effort low` stopped the start.
- NemoChonk thinks when a Messages or Responses request names a low effort, and when the server is
  started with `--think on --reasoning-effort low`. Both were taken for thinking off.
- Ling 3 thinks unless a request or `--think off` says otherwise, as its own chat template and its
  model card do. The server left thinking off when nobody asked for it, and a thinking budget
  without a switch did nothing.
- `/api/chat` and `/api/generate` read every thinking field, not only `think`, and `/api/chat` keeps
  the `thinking` of an earlier assistant message, which it dropped. `/api/show` lists `thinking`.
- `superroc prompt` and `superroc chat` follow a Qwen4 file's own effort levels. The model got the
  Qwen3.8 instruction instead of "Reasoning effort is set to high.", and with an image
  `--reasoning-effort medium` ended in an error.
- The log says at the start when the loaded model's thinking cannot be turned on or off.
- The start line `event=defaults` says `thinking=auto` for Inkling 2 and NemoChonk, which open their
  thoughts themselves. It said `off`, although both think unless they are told not to.
- A streamed thought has no white space at its ends where the same reply without streaming has none.
  On the models that write think tags `reasoning_content` began or ended with blank lines.
- Flint and MiniCPM5: every prompt route fills the half-width and 8-bit copies of the cache that
  `SUPERROC_FLINT_KV16_DECODE=1` and the 8-bit switch read. With those switches and some prompt
  routes the reply was nonsense; the defaults were not affected.
- Flint: the switch values `SUPERROC_FLINT_SIDE=1` and `moe` are gone. They ran library matrix
  products on two queues at once, which could change results from run to run. A server started
  with one says so in its log and runs `1` as `attn`, the default, and `moe` as `0`.
- Glimmer with `SUPERROC_GLIMMER_KV16=0`, `SUPERROC_GLIMMER_KV8_FULL=1` or
  `SUPERROC_GLIMMER_SPLITK=0`: the prompt of a second turn no longer reads half-width cache rows
  that the reply before had not written. The second turn now reads the same as a prompt read cold.
- Inkling with a block drafter and two or more requests at once: a check pass waits for the last
  reads of its features of every request, not only of one.
- DFlash2 drafters with `SUPERROC_DFLASH_SHORTLIST=2`, `SUPERROC_DFLASH_RADIX=0` and a shortlist cap
  of 128 or more: the short list of one draft row could be overwritten while the next row was moved
  up. Rows now move one after another.
- The counters of prompt-lookup copies (`superroc_spec_lookup_tokens_total` and
  `superroc_spec_lookup_accepted_tokens_total` on `/metrics`, `lookup_n` and `lookup_n_accepted`
  in a reply's `timings`, and the request log) work for every model that takes `--prompt-lookup`.
  They stayed at 0 except on Qwen3.8 Flash Next and Qwen4, although the copies were made.
  Ling 3 counts its drafting rounds too; they stayed at 0 beside drafts that were counted.
- Flint: thinking off and `reasoning_budget_tokens` hold with tools too. A request that offered
  tools got a full thought back whatever it asked for. With thinking off, or a budget of 0, the
  prompt ends in the closed thought "No thinking needed.": behind an empty one the model did its
  thinking in the answer, up to a stray `</think>`.
- Inkling 2: a request that turns thinking off gets no thought; 0.26.9 thought all the same.
  Without a thought this model announces a tool call and does not make it: agents that send
  thinking off need `reasoning_effort` `minimal`, or `tool_choice` `required`.
- NemoChonk: a request with a `reasoning_budget_tokens` gets its answer in `content` when the
  model answers without a thought, and its direct tool calls. They came back as reasoning, cut at
  the budget, and the tool call was lost. The budget now counts the thought the model opens, on
  every turn of a chat, and thinking off holds when the model opens a thought all the same.
- NemoChonk: the effort `low` thinks, shortly, whoever asks for it: `--reasoning-effort low` and
  Responses or Messages requests with a low effort turned thinking off. Servers that used it for
  that need `--think off`. `preserve_thinking: false` leaves out the thoughts of earlier turns; it
  did nothing.
- Gemma 4: `reasoning_budget_tokens` and `--reasoning-budget` work; they did nothing. With thinking
  on, an answer or a tool call without a thought is an answer or a tool call: it came back as
  reasoning with empty `content`, and the call was lost. Thinking off, which is this model's
  default, also holds on the turn after a tool result.
- Gemma 4 with a drafter and a repetition, presence or frequency penalty: the first token of a
  drafted step was missing from the history the penalty reads.
- Muse Glimmer with thinking off and tools calls a tool when the question needs one, and answers the
  others. It called a tool for every question, "Say hello in French" too, or repeated the question.
  `tool_choice` `required` or a named tool ended in error 502; the reply is now a call to an offered
  tool, or to the named one. After a spent `reasoning_budget_tokens` the model can still call a
  tool: the cut had always opened the answer. A budget of 0 with tools is thinking off.
- Muse Glimmer: with thinking off the "Reasoning strength" line of the prompt is the template's own,
  whatever level the request or `--reasoning-effort` names. It had said "low" (8 on Glimmer 1.5),
  which made the plain answers of 1.5 longer and not better. A chat that names no level keeps its
  stored conversation when thinking is turned off in the middle of it.
- Muse Glimmer: a call of a function named `user` or `commentary` comes back as a call. The model
  writes its answer and its progress text to these names too, so the call came back as text, and a
  required one as error 502. A `tool_choice` that asks for a function named `self` is refused.
- Muse Glimmer with thinking off and tools: the next turn of a chat reads only what is new. The
  saved prompt ended in tokens the history spells differently, so a turn after a tool result read
  the whole conversation again, or all behind the last mark at 2,048 tokens.
- Muse Glimmer 1.5 reads a tool result whose call is no longer in the history, as every other model
  does. A client that drops old messages got an error. Muse Glimmer 1.0 names such a result by its
  call's id, as the model's own template does; it wrote no name.
- Muse Glimmer: `reasoning_budget_tokens` ends the thought and an answer or a tool call follows. The
  count began before the message's header, so a small budget cut the header, and a call that came
  without a thought was cut like one.
- LFM2.5 8B-A1B and 1.2B Thinking: thinking off holds when the model opens a thought all the same.
  The thought came back in `content`. With thinking off the prompt ends in the closed thought "No
  thinking needed.": behind an empty one 8B-A1B left out most of the tool calls a question needed.
  Of 40 questions that need a tool it called one for 15 to 22 before and for 36 now; of 40 that need
  none, one got a call, as before (two boxes, temperature 0).
- `response_format`: the schema of the answer, with the descriptions of its fields, and the request
  for JSON reach Flint, Muse Glimmer 1.0 and 1.5, LFM2, MiniCPM5, Inkling 2, Ling 3 and Raon 1. Their
  prompts left both out: the reply had the right fields, but the model filled them without having seen
  what they mean. Muse Glimmer 1.0 also lost its default system text and the date with a
  `response_format` and no system message.
- Flint and the small LFM2.5 models with a `response_format`: with thinking on the model thinks first
  and the JSON follows; the format left no room for a thought. With thinking off, or no word on it,
  the reply is the JSON alone as before, but the model may open its thought, which is closed at
  once: with its opening tag refused, Flint wrote damaged keys.
- Inkling 2: a required or named tool call is held to a call of an offered tool with the arguments
  it declares, from the first token on. With thinking off the model said that it would call and
  ended there, and the request failed with a 502.
- Inkling 2: with `response_format` the model thinks before the JSON when the request or the
  server's flags ask for it, and beside a JSON answer it can call the offered tools; it had no way
  to write a call. A streamed JSON answer keeps the model's own message tags inside its strings;
  they were cut out as framing.
- Inkling 2: a tool call whose argument quotes the model's own end tag, such as a file with a chat
  template, is read whole. It was cut at the tag and came back as text, or as an error 502 where the
  call was required.
- LFM2.5 with thinking off no longer sends a line break as reasoning.
- Gemma 4: a streamed answer no longer begins or ends in blank lines that the whole reply leaves out.
  With `logprobs`, the token of a blank behind a thought was reported with the first word of the
  answer; such tokens are left out with their text.
- LFM2.5 (24B, 8B): a row of tool calls whose thoughts the client sends back is read once. Each step
  read every earlier call of the question again, because the stored prompt ended in front of the
  first one.
- Nanbeige: `reasoning_budget_tokens` works on the published GGUF files; it did nothing.
- A thinking budget with tools: a call that the model writes without closing its thought first is
  complete. DeepSeek, MiniCPM5, Nanbeige, Raon and Ling had the end of the thought written into
  it. Without tools, a `<tool_call>` that a thought only mentions no longer ends the budget.
- Ling 3: the call that a tool result belongs to is part of the prompt of the next turn. It was
  missing.
- Flint, NemoChonk and Gemma 4: a reply that starts with its answer cannot open a thought later,
  so no thinking tag is left in the text, and none is forced into it by a budget.
- Thinking off or a budget that a model's vocabulary cannot carry out is a warning in the server
  log (`event=reasoning_control_unavailable`). It was dropped without a word.
- `SUPERROC_REASONING_LOOP_GUARD` and `SUPERROC_REASONING_BAN` also work for models that open their
  thought themselves (Flint, Inkling, NemoChonk, Gemma 4 and the small LFM2.5 models).
- The closing message of `SUPERROC_REASONING_CLOSE_MESSAGE` is no longer written into a reply with
  thinking off.
- Muse Glimmer: an answer or a call that quotes the start of a message to the model itself no longer
  counts as a further thought for a reasoning budget, the loop guard and the word ban. A spent budget
  cut the quote.
- Gemma 4: a thought that a reasoning budget cuts ends with the words "I have enough. My answer:".
  Without them 26B went on thinking in its answer after 6 of 26 cuts at temperature 0, with them
  after 2.
  `reasoning_budget_message` in a request or `--reasoning-close-message` sets other words, for any
  model; an empty string writes none.
- The words of `--reasoning-close-message` count inside the budget, and so does the line break in
  front of `</think>`: a thought was longer than its budget by them, on LFM2.5 by one token without
  any words. They stand behind a space where the thought ends in a word. A budget that has no room
  for them writes none.
- Two or more requests at once on a 35B mixture file with K-quant experts from another publisher
  (UD-Q4_K_XL and the like): a part of a long prompt returned while its last layers were still
  queued, and the next step of another request wrote over the memory they read. Requests could
  fail with "logit distribution contains no finite values" or crash the GPU. A part of a prompt
  now ends when its work is done, after a cancellation too. The same wait closes the gap for
  Inkling with `--recipe tuned`. One request at a time was safe,
  and files with 4-bit ROCm experts were never seen to fail.
- Ling 3.0 and 3.2 with their recipe: the norm of a generated token no longer has eight work groups
  wait for one another. The values were right, but beside another program running groups could spin
  for ones that had not started yet, and with less than one work group processor for the process
  they could spin for ever. Same results bit for bit.
- NemoChonk keeps long conversations in memory. Its cache in memory had a fixed size of 0.5 GB,
  too small for one conversation of more than 40,000 to 45,000 tokens, and ignored
  `--cache-ram-bytes` and `--cache-floor-bytes`. It now takes up to 32 GiB of free memory, like
  that of other models, and both options work. What it changes when two long chats take turns:
  with the disk cache, the default, one of two chats of 48,000 tokens read 25,600 of them again on
  every further turn, because an early copy in memory went before the whole one on disk; the other
  came from disk. Now every further turn of two chats of 64,000 tokens reads only what is new.
  With `--cache-disk off` the same 25,600 tokens were read again; now a further question about a
  document of 63,800 tokens reads 350.
- The conversation cache no longer empties itself on a small or busy machine. Where less than the
  default floor (20 GiB or a sixth of the memory) was free, dense and mixture models kept no
  copies: only a turn that continued the last reply was read from there, every other one from its
  start. They now keep at least 0.5 GB, or one conversation of 8,192 tokens when that is larger,
  as long as 4 GiB stay free. A floor given with `--cache-floor-bytes` is kept exactly. At startup
  the server says when it runs this way, and when a conversation that fills the context does not
  fit into the cache twice.
- Qwen3.8 Flash Next and Qwen4 with their MTP head and two or more requests at once: beside
  another program on the GPU, a draft step could overwrite part of its own input. Such a step
  proposed wrong drafts. All releases since 0.20.0 have this fault. The kernels now refuse a
  launch whose output lies in its input.
- Gemma 4 with a block drafter (`--speculative dflash2`) answers the second turn of a chat, an
  edited message and another chat with the same start. These requests failed with "gemma4 DFlash
  prompt prime failed" as soon as a part of the prompt came from the cache, and kept failing when
  they were sent again. The drafter now also drafts in such turns. A turn whose whole prompt comes
  from the cache, or a long chat restored after another one, runs without the block drafter.
- Gemma 4 with a block drafter keeps only the part of a prompt that the drafter can still read,
  2,048 tokens and about 220 MB on the 31B. It kept about 100 KB for every token of the prompt
  and never gave them back.
- The disk cache no longer deletes stored conversations for a save that fails all the same: one
  whose description does not fit into the RAM set aside for it even alone, and one that finds
  no free transfer stream. The second waits for a stream now and is saved.
- Gemma 4 reads a tool result after the name of its tool when a system or developer message was
  sent between the call and the result. It read `unknown` there, in a turn that did not end.
- Qwen3.8 with `--preserve-thinking off` keeps the reasoning of the first reply when the history
  starts with that reply and has no user message.
- Model factory: READY FOR REVIEW counts only a test of the very files in the package. The smoke
  test and the drafter measurement write down the hashes of what they served, and a rebuilt or
  changed model, projector or drafter needs a new test. The check command gets the packaged file, so
  a model in parts is tested as it ships.
- Model factory: `batch.json` lists only the builds that are ready, an older one is set aside, and
  `batch` with a check command exits 0 only when all of them are.
- Model factory: a fine-tune is published under its own name instead of its base model's, and two
  models of one name in a batch no longer share a work folder.
- Model factory: the plan in use is kept in the work folder, so a plan file elsewhere no longer
  drops the image check.
- Model factory: families whose file name repeated the model's name (Ornith 1.5 and six others)
  give it once, and the family of a model without one of its own is the one with the nearest name.
- Model factory: a quantizer or importance matrix that is replaced while the source downloads makes
  the build again instead of recording the new file for the old one's work.
- Every start of the server drafts at the same pace. The tuned tier chooses the length of a draft
  from measured times, and one slow round at the start could shut a length out until the server
  ended: the same Qwen4 35B file gave 114 to 124 tok/s from start to start. The price of a length
  is now the middle one of its last nine rounds without the first, and a length that was not used
  for a while is tried again. Nine starts, `--recipe tuned`, MTP head, three replies of up to 300
  tokens at temperature 0, thinking off, one request, Ryzen AI Max+ 395: 122 to 125 tok/s, and 117
  with a fixed draft policy (`SUPERROC_SPEC_CTRL=0`); the texts are the same. After a
  slow minute (another program on the machine) a length that is tried again starts without its old
  prices. The same rules now hold for Flash-Next, for Inkling 2 with its DSpark drafter and for the
  draft length of several requests at once. NemoChonk's choice of one or two drafts
  (`SUPERROC_NEMO_ADAPT=1`, off by default) has a rule of its own: a slow round counts there for
  twice the usual one at most.
- `--request-timeout-ms` no longer turns off the shared prompt passes and the short-request
  order of a server with several sessions. The limit gave every request a deadline, and requests
  with a deadline stay out of both.
- Gemma 4 and Raon 1 read a long prompt in a few steps that nothing could interrupt, each many
  passes long. A request that arrives, or a cancellation, now waits for one pass: 2,048 tokens
  on Gemma 4 and 512 on Raon 1.
- A cancelled request and a finished prompt copy wake an idle server at once instead of at its
  next look, up to a millisecond later.
- A request that ends on a stop string, or whose client goes away, right after a copied draft
  keeps its conversation cache with a DFlash2 drafter. The next turn read its whole prompt again.
- Restoring a saved conversation on a model with window attention clears the old rows in the
  session's own queue. The clear ran beside it before and nothing waited for it.
- On a dedicated card, the saved prompt copies of dense and MoE Qwen, LFM2, Muse Glimmer, Flint,
  Llama and Inkling 2 models are limited by GPU memory only. Low system memory no longer drops
  them or stops new ones, and no copy outside that limit is made for the disk cache. A copy the
  disk cache is still writing counts against the limit until it is done.
- When the memory left for saved prompts is smaller than one storage block, Flash-Next and
  Qwen4-35B-A3B start without saved prompts in the default setup too. The automatic disk cache
  stopped them before.
- The model factory quantizes a GGUF source while it is still being downloaded, and hashes every
  file as it arrives. A build of a 5.4 GB source up to its verify stage took 27.4 s instead of
  31.3 s, with the same bytes. A piece of a download that breaks off goes on behind its last
  chunk instead of starting again.
- Conversation cache on disk (Flash-Next family): a conversation that was restored from disk or
  from RAM writes only its new rows. The first save after a server restart wrote the whole
  conversation again: 26.6K tokens of Qwen4-35B-A3B wrote 748 MB, now 136 MB. Saving no longer
  stops for good when the RAM set aside for the list of stored checkpoints is full, and a
  capture that cannot fit in RAM no longer pushes out every other saved prompt first.
- The model factory knows LFM2.5-24B-A2B, Gemma 4 26B and 31B, and Ornith 1.5 35B. A link to
  one of the first three, or to a fine-tune of them, was refused. `family-from --file` names the
  reference file in a repository with more than one.
- The model factory takes a GGUF source that its publisher cut into parts
  (`-00001-of-00002.gguf`), as the hub's file size limit forces for most full-precision files
  above 50 GB. It was refused before. Planning reads the headers of several files side by side:
  a repository with two 48 GB files took 9 s and takes 2 s.
- The model factory compares the whole tokenizer, chat template and architecture values of a
  build with its source. It looked at the first 8 entries of a list before, and at nothing
  when the header was larger than 16 MiB.
- Replies of LFM2.5-1.2B-Instruct and LFM2-24B-A2B no longer start with a broken word when the
  request turns thinking off (`enable_thinking: false`). These models never think, and the engine
  put an empty think block in front of the reply. LFM2.5-1.2B-Thinking carries the same chat
  template as the Instruct model and keeps the block; its name tells them apart. The factory's
  smoke test now fails on broken characters.
- `--mmproj off` starts Qwen3.8-27B, Flash-Next and Qwen4-35B-A3B without the image file they find
  beside the model. The Lemonade launcher passes it for `--no-mmproj`, and hands a model over to
  the stock server when Super Roc does not read images for it, instead of failing at load.
- Qwen image files stored as F16 or F32, such as `mmproj-F16.gguf`, load. Only BF16 and Q8_0 did.
- The memory estimate that picks the context counts the buffers of expert models and stops
  counting caches that Inkling 2 and the draft head never allocate, so both serve a longer
  context on the same card.
- When a context does not fit into the GPU memory, prompts are read in smaller passes first
  (down to 512 tokens instead of 4096), which frees most of the working memory. A shorter
  context, or the error for an explicit `--context`, comes only after that. The estimate now
  counts all buffers of a draft model and those a session allocates with its first long prompt.
- Inkling 2 sessions share one copy of the block drafter's weights, and the drafter reads the
  vocabulary matrices the model already holds: 5.4 GiB less GPU memory with 4 sessions and
  0.7 GiB with one.
- Inkling 2 with a drafter keeps 31 MB per session for checking drafts instead of 245 MB, and Flint
  no longer allocates 64 MB per prompt pass that only stock files need.
- A server started without `--context` on a GPU that cannot hold the model's whole native
  context serves the largest context that fits and logs it, instead of stopping with
  "request-state claim exceeds state capacity". When nothing fits, or an explicit
  `--context` does not, the error names the free memory and a context that does. The load
  log now shows free GPU memory at each phase, and `SUPERROC_SESSION_MEMORY_MIB` caps what
  the sessions may use on a shared card.
- `--cache-disk-bytes` works with the automatic cache directory. It was ignored without a
  word, and the cache took 8 GiB.
- LFM2.5: `reasoning_budget_tokens` is honored. The budget was counted against a tool-call tag
  these models do not have, so it was dropped without a word.
- Lemonade: models no longer move to the stock server because of the flags the current release
  adds (`--no-kv-unified` for parallel requests, sampler and template defaults per
  architecture); a hand-over is one log line that names the flag, and `/props` lists a
  model's thinking levels.
- Inkling 2: thinking off is off, and `reasoning_budget_tokens` is honored. The template only
  lowers the effort, and the model went on thinking at the lowest level; budgets were ignored
  because the model opens its thoughts itself.
- A reasoning budget no longer keeps a greedy-only drafter off: it drafts up to the forced end
  and goes on behind it. The replies are the same.
- `SUPERROC_REASONING_LOOP_GUARD`: a guard that fired inside a drafted step lost its forced end
  and the model went on looping. The step now ends where the guard fires, as without a drafter.
- `SUPERROC_REASONING_BAN` in a batch: words stayed banned for the first tokens of the answer
  when the reasoning ended between two chunks of a drafted step.
- DeepSeek V4 Flash with DSpark: a token left over from a sampled step could be sent twice when
  greedy steps ran in between.
- The quantizer takes a type table with file type 100 (`--like` without a recipe).
- Stock Flint files: the shared down projection now runs for stock experts, and the expert
  lists stay alive until they are on the device.
- Stock LFM2.5 files that mix Q4_K with Q8_0 dense projections take the right prompt path.
- The shared stock-expert path scales rows by powers of two, so half precision cannot
  overflow on large activations.
- A restored conversation restarts the block drafter.
- A system or developer message in the middle of a chat, such as an agent's reminder, stays where
  the client sent it on the Qwen3.5 to Qwen3.8 family (KAT-Coder, Flash-Next, Cyber-Tiel and others).
  It moved to the top of the prompt before, so the server read the whole chat again and the model
  often ignored it. KAT-Coder with a 20,000-token chat on a Ryzen AI Max+ 395, thinking off: the
  turn that adds a reminder reads 42 tokens instead of 20,148 and answers after 0.19 s instead of
  8.8 s. Of 180 test reminders it follows 158 instead of 73, Flash-Next 68 of 80 instead of 35.
- System and developer messages at any place work on every model family. MiniCPM5 left developer
  messages out of the prompt without a word, Inkling 2 refused them, LFM2.5 refused a later one
  and Nanbeige a later system message; clients such as Codex send both. A developer message
  counts as a system message where a model has no developer role, and a later one stays in its
  place. Muse Glimmer repeated the whole tool list with every later system message; it does not
  any more.
- Results of parallel tool calls reach the model in the order of the calls, on the Chat,
  Responses and Messages APIs. Most chat templates write a result without its id, so a client
  that sent results in the order its tools finished had them read as each other's: with two
  tools and swapped results KAT-Coder and Qwen3.8-27B gave 0 of 24 correct answers.
- Gemma 4 reads every tool result after the name of its tool; results came without a name
  (`unknown`) before. A result whose call is missing from the history now reaches the model
  instead of being dropped.
- North keeps the text a reply wrote beside its tool call.
- Qwen3.8 and Ornith answer a chat that has no user message, such as a system message alone;
  such a request was refused.
- `--speculative off` works with a recipe that names a second drafter, as the published Qwen4 recipe
  does. The server stopped with an error before.
- Tool calls in the Qwen format: a value that closes on its last line
  (`<parameter=city>`, line break, `Oslo</parameter>`) or stands on the line of its tag ends there.
  The call never ended before: the rest of the reply became part of the value until `max_tokens`, and
  the client got no call. Models trained on several call formats write it when a sentence comes before
  the call. A value that holds `</parameter>` inside a line, as code can, is kept whole.
- Replies under a grammar (tool calls, JSON): the list of allowed tokens is reused through a long
  value. The cache dropped the one it needed next, so a long tool argument built the list again
  several times per line.
- Responses: a tool call that follows a text reply and a developer item no longer joins that reply.
  The developer item keeps its place when the next request repeats the history.
- Flash-Next and Qwen4: when a drafted step crosses the first 2,048 tokens of a conversation, its
  tokens before that point are computed exactly like tokens decoded one at a time. The sparse
  attention started for the whole step before, so the reply could depend on where the drafted
  steps fell.
- Flash-Next and Qwen4: a drafter file with 16-bit mixers no longer changes how the model itself
  reads a prompt. Qwen4 took another route for its attention output with such a drafter, and its
  replies differed from those without a drafter.
- Flash-Next and Qwen4: a reply that ends at its token limit leaves the same stored conversation with
  and without a drafter. A drafted last step stored one token more, so the next turn went on from
  another place and could be worded differently.
- Flint, and 35B Qwen expert models with `SUPERROC_MOE_F16_EXPERTS=1`: when a token's values pass the
  half-precision range, only that token is computed again with a larger scale. The whole prompt
  pass was before, so a token's result could depend on which tokens shared its pass.
- Muse Glimmer with a response format and thinking on: the answer follows the schema and the reply
  ends with it. It ran on until `max_tokens`, nothing held it to the schema, and a buffered reply had
  an empty `content` with everything, control tags included, in `reasoning_content`.
- Muse Glimmer with thinking off, tools and a response format in one request: the answer follows the
  schema, and `content` no longer begins with `<|start|>assistant to=user<|message|>`.
- Muse Glimmer with a small thinking budget: the reply holds the answer only. The buffered one began
  with control tags, or was empty when tools were offered, and a streamed one began with a piece of a
  header such as ` to=`.
- Muse Glimmer with thinking off no longer shows a thought that the model writes later in the reply,
  after a tool call or a first answer.
- Muse Glimmer: text that the model writes for the user before a tool call ("One moment.") reaches the
  client. It was dropped whenever tools were offered. It is a paragraph of its own in `content`.
- NemoChonk: a reply that begins with the end of an empty thought no longer shows `[/THINK]`.
- Stop strings no longer end a reply inside the thought when the model opens the thought itself, as
  Flint, Inkling and Muse Glimmer do. A stop such as a blank line or a full stop left the answer
  empty. A stop string also no longer matches the tags around a thought.
- Stop strings and thinking counts: a tool-call tag that the model only mentions while thinking no
  longer counts as the end of the thought when the request offers no tools.
- Chat Completions say how many tokens were thinking, in
  `usage.completion_tokens_details.reasoning_tokens`, and Messages in
  `usage.output_tokens_details.thinking_tokens`. Neither said it before. Team and `n` above 1 replies
  sum it over all runs.
- The thinking count is right for every model family. Responses reported 0 for families whose model
  opens the thought itself, and the whole reply for families that do not close it with `</think>`.
- Orchestrations with `best_of`: the judge picks a candidate again when the model thinks. It spent
  its 8 tokens on a thought, so candidate 1 always won and was reported as chosen. The judge now runs
  with thinking off, without the task's response format and stop strings, and with 32 tokens.
- Chat Completions with `n` above 1 and `stream`, and streamed orchestrations: the thought reaches the
  client while it is written, as `reasoning_content` and as the new event `task.reasoning_delta`. It
  was billed and dropped, and the stream stayed silent until the answer began.
- Streamed orchestrations end with the same reply as buffered ones. A task that was cancelled or ran
  into the deadline after its first text was reported as completed, with the text cut and no tokens
  counted; a task refused before its first text said `generation_failed` instead of `queue_full`,
  `context_length_exceeded` or `invalid_prompt`. Chat with `n` above 1 streams through the same code.
- A task that the deadline of an orchestration stops while it writes has the code
  `deadline_exceeded`. It said `cancelled` and "request cancelled", as if the client had left.
- Chat Completions with `n` above 1 takes `{{name}}` in a message as text, as `n: 1` does. It was a
  400 `bad_reference`. The chunks of such a stream carry `created`.
- Orchestrations: a task's `system` is added to a shared system message given as text parts. It
  replaced the parts. It is also added to a shared `developer` message, which is the same turn, where
  it was put in front of it as a second one.
- Orchestrations with `best_of`: candidates and the judge count against `max_concurrency`. Four tasks
  with `best_of` 4 and a limit of 4 ran 16 generations at once. On a server with more `--sessions`
  than the limit such a plan now takes longer; `--subagents-max-concurrency` raises the limit. A
  limit below `best_of` no longer means one candidate at a time.
- Orchestrations with `best_of` say in the new field `judged` whether the judge chose. A judge that
  failed, ran into the deadline or named no candidate left candidate 1 "chosen", as if it had been
  judged, and so did a "10" when there were four candidates. A task whose client left while the
  judge ran was reported as completed; it is cancelled now.
- Muse Glimmer past 2,048 tokens of conversation with a drafter: when a client hung up, the tokens of
  the last drafted step stayed in the attention window in place of older ones, and the next request
  went on from there. They are taken back now.
- WebP photos are turned the way their EXIF orientation says, like JPEG and PNG.
- `--companions auto` no longer picks a Q8_0 projector for NemoChonk, which reads BF16, F16 and
  F32 only.
- The model factory's picture check reads the last four colour words of a reply, so a model that
  reasons aloud before a right answer passes.
- The 4-bit prompt route's start line said "prefill int4: on" as soon as its file was read, also for a model whose
  weights the file could not serve: nothing ran on the route then. The line now ends with the number of products of a
  prompt pass that take the route, or says "off" with the reason, for example that a scale file (`SUPERROC_INT4_SIGMA`)
  rounds ROCmFP4 weights only.
- A client on a slow connection reads the 413 when its request is too large. The server waited half a second for the
  rest of the body and then closed, so a longer upload saw a reset connection instead of the answer. It now waits
  while bytes arrive, up to ten seconds.
- When memory runs out while the state of a chat is copied inside the last prompt pass, the reply
  goes on and only the copy is left out. The request failed before.
- Copying from the prompt stays in the passage it is in. In a text with many similar parts it lost
  its place or jumped to another part and had to start again. The figures for Muse Glimmer above
  include this; Qwen4 and Flash-Next use the same search.
- **Starts in a container with a mounted home** keep the digest of the model file. The cache folder
  belonged to another user there, so every start with the disk cache read the whole file again (8 s
  for a 15 GB file that was in memory already, more from the disk).
- **Gemma 4: a cancelled prompt ends inside its pass.** The engine went on with up to 2,048 tokens
  nobody waited for. A short request to Gemma 4 31B behind a 4,000-token prompt cancelled after half
  a second now takes 0.8 s; it took 9.5 s (0.6 s on an idle server; Ryzen AI Max+ 395, ROCm 7.13).
- Qwen4 35B: about one prompt length in ten ended with a pass of 64 to 70 tokens, because two saved
  places were too close to share the last pass. The earlier one now moves back by 64 tokens.
- **A long chat that memory holds only in part is taken from the disk.** Any hit in memory, however
  short, ended the search, so the longer copy on disk was never used and the rest of the chat was
  read again on every turn. The disk copy is now read where that is faster than reading the missing
  tokens, by what this server has measured; a read that turns out slow is given up.
- Ling 3.2 air and Ling 3.0 flash VL place pictures as the model was trained: rows and columns are
  counted from the middle of the picture, a picture takes one position of the text, and height
  and width share the first 24 of the 32 rotary pairs, every other one each. Until now all three
  were different, so replies about pictures can change; replies without a picture do not.
  Conversations saved by an earlier version are read again once.
- Inkling 2: a file whose experts change their weight type from block to block (4-bit blocks, then
  Q8_0 blocks) gave wrong answers with the tuned recipe. In the prompt pass a Q8_0 block took over
  partial results of the 4-bit block before it. A block whose two expert matrices have different
  packed types is now refused instead of read wrong. The published ROCmFP4 file has one type
  throughout and was not affected.
- Gemma 4 with a DFlash2 drafter follows `--draft-policy fixed`: every round then drafts the full
  `--draft-tokens`. Until now the option was accepted and the drafts stayed adaptive. A
  `--draft-tokens` above what the drafter can give in one round is named once at the start as
  `draft_limit_reduced`, with the limit that is used; before, it was shortened without a word.
- Matrix-core kernels on RDNA 4 built for waves of 64 lanes put transposed values into the right registers
  again; waves of 32 were right. `tools/amd/check-matrix.sh gfx1201` runs both GPU probes without building
  the engine.
- Stock Inkling 2 files whose gate and up experts are NVFP4 or Q5_K may keep Q8_0 down experts again. A layer
  that pairs Q8_0 or ROCmFP4 with another type is still refused.
- A saved conversation of the 35B mixtures records which prompt pass wrote it, so a server with the
  half-precision expert pass no longer continues one the grouped pass saved.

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
