# Benchmark methodology

Build with `nix build` and measure binaries under `result/bin`.

## Results through Lemonade's benchmark (Strix Halo)

Measured with [Lemonade](https://github.com/lemonade-sdk/lemonade)'s own harness, the command Lemonade's engine entries are measured with:

```sh
lemonade bench <model> --scenarios context-4k context-32k chat-long-output --ctx-size 40960 --runs 2
```

Every request has temperature 0. Hardware: AMD Ryzen AI Max+ 395 (gfx1151), 128 GB; ROCm 7.13 on the host. Each row is the
mean of 2 runs. The context scenarios generate about 20 tokens, so their decode figure is short-run; chat-long-output
generates 256.

### Qwen3.8-27B, release 0.20.0, one model file for every engine (2026-11-23)

File: `Qwen3.8-27B-UD-Q4_K_XL.gguf` (unsloth/Qwen3.8-27B-GGUF). Decode and prefill in tokens per second, mean of 2 runs,
one Ryzen AI Max+ 395 (128 GB) for every row; each engine through Lemonade with its default settings for this file.

| Engine and setup | Decode chat / 4K / 32K | Prefill 4K / 32K |
| --- | --- | --- |
| Super Roc 0.20.0, defaults (MTP drafts from the model file) | 26.1 / 33.8 / 30.3 | 664.9 / 593.9 |
| Super Roc 0.20.0, DFlash2 draft and prompt lookup | 27.4 / 38.2 / 43.4 | 599.1 / 561.1 |
| llama.cpp b12223 ROCm (Lemonade's build), default (its automatic MTP drafts) | 23.2 / 26.8 / 29.4 | 377.6 / 329.9 |
| llama.cpp b12233 Vulkan (Lemonade's build), default | 21.9 / 26.6 / 28.2 | 288.6 / 265.9 |

### Qwen3.8-Flash-Next, each engine on its own files (build of 2026-11-20 that became 0.20.0)

Super Roc on `Qwen3.8-Flash-Next-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32.gguf` (a later build of the STRIX_LEAN
recipe that is not published yet; kingjones777/Qwen3.8-Flash-Next-ROCmFP4-STRIX_LEAN-GGUF holds the earlier three-part
build) with 7 routed experts and the shared Q8_0 MTP head; the other
engine through its own Lemonade entry for this model. Same machine, same command, mean of 2 runs.

| Engine and setup | Decode chat / 4K / 32K | Prefill 4K / 32K |
| --- | --- | --- |
| Super Roc, 7 routed experts, shared MTP head | 60.7 / 61.9 / 58.1 | 2,013.2 / 1,908.7 |
| Other engine, its Lemonade entry for this model | 64.4 / 40.3 / 39.2 | 2,025.2 / 2,189.3 |

The other engine leads chat decode and prefill at 32K, and prefill at 4K is level; Super Roc leads decode with 4K and
32K of context.

### Qwen3.8-27B, one model file for every engine (2026-11-19 build)

File: `Qwen3.8-27B-UD-Q4_K_XL.gguf` (unsloth/Qwen3.8-27B-GGUF). Decode and prefill in tokens per second.

| Engine and setup | Decode chat / 4K / 32K | Prefill 4K / 32K |
| --- | --- | --- |
| llama.cpp b12109 ROCm, default (its automatic MTP drafts) | 23.3 / 27.0 / 29.2 | 376.5 / 323.4 |
| llama.cpp b12109 ROCm, `--spec-type none` | 12.2 / 12.0 / 10.6 | 393.3 / 336.5 |
| llama.cpp b12109 Vulkan, default | 21.5 / 26.3 / 27.2 | 320.1 / 285.6 |
| Super Roc, no speculation | 12.5 / 12.3 / 11.4 | 638.0 / 594.5 |
| Super Roc, MTP from the same file (3-token drafts) | 20.2 / 24.2 / 29.3 | 625.8 / 587.6 |
| Super Roc, recipe (prompt lookup) + DFlash2 draft | 26.2 / 34.3 / 38.9 | 639.5 / 600.6 |

Speculation of the same kind: llama.cpp's MTP decodes faster than Super Roc's MTP row at chat and 4K and equal at 32K;
Super Roc's decode lead comes from the recipe with the DFlash2 draft. Prefill is ahead in every Super Roc row. GSM8K (first
200 questions, chat template, thinking on, temperature 0, lm-evaluation-harness through Lemonade): Super Roc 0.810 with and
without speculation, llama.cpp 0.805.

## Release 0.22.7 measurements (Strix Halo)

From the 0.22.7 release checks of 2026-12-07 on one AMD Ryzen AI Max+ 395 (gfx1151), 128 GB, ROCm 7.2.4, through the HTTP
server: one request at a time, temperature 0, cold prompt cache, prompt and generation rates from the client's own timing.
Tokens per second. The requests, files and serve commands are those of the 0.22.5 measurements below, so the two
releases can be compared row by row; the 0.22.5 rows that were not repeated stay in that section.

### Qwen4-35B-A3B, release 0.22.7

MTP drafter `mtp-Qwen4-35B-A3B-Q8_0.gguf`, `--draft-tokens 2`, `--context 65536`, thinking off, 256 generated tokens per
request, mean of 2 runs. The ROCmFP4 file runs with its shared-expert overlay (`SUPERROC_TENSOR_OVERLAY`). The 2,119- and
36,068-token rows are a different request on the same document files as the 2,112- and 36,061-token rows.

| Prompt tokens | Official Q4_K_M: prompt | generation | ROCmFP4 file + overlay: prompt | generation |
| ---: | ---: | ---: | ---: | ---: |
| 942 | 2,368.9 | 87.3 | 2,514.5 | 89.6 |
| 2,112 | 2,576.4 | 84.4 | 2,694.9 | 82.1 |
| 2,119 | 2,385.3 | 78.5 | 2,480.3 | 80.6 |
| 9,141 | 2,449.3 | 84.3 | 2,511.1 | 86.4 |
| 36,061 | 2,403.2 | 87.6 | 2,445.2 | 87.3 |
| 36,068 | 2,371.7 | 79.3 | 2,416.0 | 77.9 |

Release 0.22.6 ran the same requests in alternating runs on the same day. Official file, prompt: 2,080.9, 2,341.5,
2,192.9, 2,276.8, 2,255.0 and 2,234.8 (0.22.7 is 6 to 14 % faster); generation within 0.2 %. ROCmFP4 file: prompt and
generation within 1 % of 0.22.7. Replies were identical on every request.

### Inkling 2 Mini, release 0.22.7

ROCmFP4 A4H8X file, `--recipe tuned`, `--context 65536`, reasoning strength `none`, greedy. Drafters at `-d 7`: DSpark
Q8_0, and DFlash2 Q8_0 (`dflash2-inco-Q8_0.gguf`). Generation, mean of 3 runs per request:

| Prompts | No drafter | DSpark | DFlash2 |
| --- | ---: | ---: | ---: |
| nine short prompts, 25 to 32 tokens, up to 512 generated (mean over the nine) | 46.8 | 56.4 | 63.6 |
| summary, prose and code requests on 2,153 to 2,182 tokens, 256 generated | 43.8 | 51.6 | 52.7 |
| the same three on 9,670 to 9,699 tokens, 256 generated | 42.0 | 47.5 | 48.7 |

Greedy replies were identical with either drafter and without one (15 of 15 requests).

Prompt processing with the DSpark drafter loaded, one request per size, 256 generated tokens, mean of 2 runs: 1,997.4 at
2,166 tokens, 2,016.9 at 9,683 and 1,804.7 at 38,543 (release 0.22.6 in alternating runs on the same requests: 1,911.6,
1,900.8 and 1,708.5).

### Flint 1.1 and Flint, release 0.22.7

ROCmFP4 COHERENT-PAS files, `--context 65536 --recipe tuned`. DFlash2: `--speculative dflash2 --dflash-model
Flint-DFlash2-Q8_0.gguf --draft-policy fixed -d 3 --prompt-lookup`. A summary, a prose and a code request per size, 256
generated tokens, 2 runs each; per-size means.

| File | Prompt tokens | Prompt, no drafter | Prompt, DFlash2 | Generation, no drafter | Generation, DFlash2 |
| --- | --- | ---: | ---: | ---: | ---: |
| Flint 1.1 | 832 to 857 | 2,549 | 2,480 | 70.5 | 83.3 |
| Flint 1.1 | 1,859 to 1,884 | 2,825 | 2,723 | 69.9 | 81.3 |
| Flint 1.1 | 8,213 to 8,238 | 2,661 | 2,444 | 64.4 | 63.5 |
| Flint 1.1 | 32,601 to 32,626 | 1,570 | 1,470 | 51.5 | 60.0 |
| Flint | 832 to 857 | 2,470 | 2,474 | 69.8 | 79.8 |
| Flint | 1,859 to 1,884 | 2,753 | 2,763 | 69.2 | 75.1 |
| Flint | 8,213 to 8,238 | 2,600 | 2,567 | 63.9 | 67.3 |
| Flint | 32,601 to 32,626 | 1,540 | 1,399 | 51.0 | 55.9 |

Greedy replies were identical with and without the drafter (12 of 12 requests per file). Single requests range from
8.7 % slower (Flint 1.1, summary after 8K) to 36.0 % faster (Flint 1.1, summary after 2K).

### Incremental session snapshots, release 0.22.7

Flint 1.1, `--recipe tuned`, `--context 65536`: a three-turn chat on a document of 26,496 tokens (turns of 26,496,
26,508 and 26,522 prompt tokens, the earlier turns cached). Time to first token in seconds, one run per server, the
default server run before and after the one with the switches:

| Server | Turn 1 | Turn 2 | Turn 3 |
| --- | ---: | ---: | ---: |
| default | 11.79 | 0.555 | 0.562 |
| `SUPERROC_CACHE_DELTA=1 SUPERROC_CACHE_RESTORE_SKIP=1` | 11.63 | 0.216 | 0.220 |
| default, second run | 11.94 | 0.548 | 0.550 |

Replies and cached token counts were identical on all three servers.

## Release 0.22.5 measurements (Strix Halo)

From the 0.22.5 release checks of 2026-12-06 on one AMD Ryzen AI Max+ 395 (gfx1151), 128 GB, ROCm 7.2.4, through the HTTP
server: one request at a time, temperature 0, cold prompt cache, prompt and generation rates from the client's own timing.
Tokens per second.

### Qwen4-35B-A3B, release 0.22.5

MTP drafter `mtp-Qwen4-35B-A3B-Q8_0.gguf`, `--draft-tokens 2`, `--context 65536`, thinking off, 256 generated tokens per
request, mean of 2 runs. The ROCmFP4 file runs with its shared-expert overlay (`SUPERROC_TENSOR_OVERLAY`). The 2,119- and
36,068-token rows are a different request on the same document files as the 2,112- and 36,061-token rows.

| Prompt tokens | Official Q4_K_M: prompt | generation | ROCmFP4 file + overlay: prompt | generation |
| ---: | ---: | ---: | ---: | ---: |
| 942 | 2,084.9 | 88.5 | 2,525.8 | 88.7 |
| 2,112 | 2,350.0 | 83.2 | 2,708.3 | 85.5 |
| 2,119 | 2,195.3 | 79.6 | 2,504.1 | 79.5 |
| 9,141 | 2,278.5 | 88.1 | 2,524.6 | 88.4 |
| 36,061 | 2,259.9 | 87.2 | 2,462.2 | 92.4 |
| 36,068 | 2,229.7 | 77.7 | 2,440.8 | 79.5 |

### Qwen4-35B-A3B against other engines

**Another engine for this chip and Super Roc 0.22.2, 2026-12-05.** Same machine, same day, client timing, thinking off, 256
generated tokens, median of 3 runs. The other engine on the official Q4_K_M with its own MTP head at draft depth 3; Super Roc with the
MTP drafter at `--draft-tokens 2`. Release 0.22.3 later changed the official file's prompt pass (see the
[changelog](../CHANGELOG.md)); this comparison has not been repeated on 0.22.5.

| Prompt tokens | Other engine, official file: prompt / generation | Super Roc, official file | Super Roc, ROCmFP4 file |
| --- | --- | --- | --- |
| 958 to 963 | 2,517.1 / 81.5 | 1,567.4 / 75.5 | 2,516.7 / 87.4 |
| 2,127 to 2,133 | 2,085.6 / 81.2 | 1,384.9 / 69.2 | 2,053.5 / 84.2 |
| 9,156 to 9,159 | 2,550.6 / 79.0 | 1,364.4 / 78.9 | 2,163.1 / 87.7 |
| 36,075 to 36,081 | 2,207.7 / 65.0 | 1,474.1 / 76.3 | 2,452.8 / 88.6 |

The same day without a drafter (one run per engine and size; the other engine with its package preset at draft depth 0, the second
of two runs because the first still drafted):

| Prompt tokens | Other engine, official file: prompt / generation | Super Roc, official file | Super Roc, ROCmFP4 file |
| --- | --- | --- | --- |
| 2,133 to 2,140 | 2,340.1 / 56.3 | 1,603.1 / 51.2 | 2,552.4 / 58.0 |
| 9,157 to 9,162 | 2,524.9 / 54.2 | 1,350.4 / 51.4 | 2,120.4 / 58.3 |
| 36,083 to 36,089 | 2,277.2 / 42.4 | 1,523.6 / 51.1 | 2,604.1 / 57.9 |

**llama.cpp `1579b02` and Super Roc 0.22.0, 2026-12-04**, before the 0.22.5 checks. `bench`, no drafter, 128 generated
tokens, 2 repetitions:

| Engine, file | pp512 | pp2048 | pp8192 | tg128 | tg128 at 8K context | tg128 at 32K context |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Super Roc 0.22.0, ROCmFP4 file + overlay | 2,575.7 | 2,873.3 | 2,804.3 | 59.89 | 58.31 | 57.97 |
| Super Roc 0.22.0, official Q4\_K\_M (first upload) | 1,517.5 | 1,669.0 | 1,607.7 | 53.14 | 51.57 | 51.41 |
| llama.cpp `1579b02` Vulkan, official Q4\_K\_M (first upload) | 1,005.7 | 1,014.3 | 965.4 | 53.07 | 49.74 | 47.26 |
| llama.cpp `1579b02` ROCm, official Q4\_K\_M (first upload) | 1,254.3 | 1,268.0 | 1,206.4 | 45.27 | 42.48 | 37.56 |

### Inkling 2 Mini, release 0.22.5

ROCmFP4 A4H8X file, `--recipe tuned`, `--context 65536`, reasoning strength `none`, greedy. Drafters at `-d 7`: DSpark
Q8_0, and DFlash2 Q8_0 (`dflash2-inco-Q8_0.gguf`). Generation, mean of 3 runs per request:

| Prompts | No drafter | DSpark | DFlash2 |
| --- | ---: | ---: | ---: |
| nine short prompts, 25 to 32 tokens, up to 512 generated (mean over the nine) | 46.8 | 56.0 | 62.7 |
| summary, prose and code requests on 2,153 to 2,182 tokens, 256 generated | 43.8 | 51.2 | 52.2 |
| the same three on 9,670 to 9,699 tokens, 256 generated | 41.8 | 47.3 | 48.2 |

Greedy replies were identical with either drafter and without one (15 of 15 requests). Without `--recipe tuned`, one
run on the nine short prompts: 46.8 to 60.3 tok/s per prompt with the DFlash2 drafter against 45.3 to 45.7 without it.

Prompt processing with the DSpark drafter loaded, one request per size, 256 generated tokens, mean of 2 runs: 1,878.5 at
2,166 tokens, 1,863.6 at 9,683 and 1,638.5 at 38,543 (release 0.22.4 on the same requests: 1,701.7, 1,689.0 and 1,472.8).

### Flint 1.1 and Flint, release 0.22.5

ROCmFP4 COHERENT-PAS files, `--context 65536 --recipe tuned`. DFlash2: `--speculative dflash2 --dflash-model
Flint-DFlash2-Q8_0.gguf --draft-policy fixed -d 3 --prompt-lookup`. A summary, a prose and a code request per size, 256
generated tokens, 2 runs each; per-size means.

| File | Prompt tokens | Prompt, no drafter | Prompt, DFlash2 | Generation, no drafter | Generation, DFlash2 |
| --- | --- | ---: | ---: | ---: | ---: |
| Flint 1.1 | 832 to 857 | 2,567 | 2,401 | 70.6 | 83.1 |
| Flint 1.1 | 1,859 to 1,884 | 2,834 | 2,655 | 70.0 | 81.8 |
| Flint 1.1 | 8,213 to 8,238 | 2,676 | 2,531 | 64.5 | 64.1 |
| Flint 1.1 | 32,601 to 32,626 | 1,584 | 1,537 | 51.4 | 60.1 |
| Flint | 832 to 857 | 2,554 | 2,375 | 69.9 | 79.9 |
| Flint | 1,859 to 1,884 | 2,821 | 2,651 | 69.3 | 75.0 |
| Flint | 8,213 to 8,238 | 2,674 | 2,456 | 63.9 | 67.3 |
| Flint | 32,601 to 32,626 | 1,584 | 1,537 | 51.1 | 57.2 |

Greedy replies were identical with and without the drafter (12 of 12 requests per file). Single requests range from
7.6 % slower (Flint 1.1, summary after 8K) to 36.2 % faster (Flint 1.1, summary after 2K).

The same requests without `--recipe tuned` (`--context 40960`), generation without / with the drafter:

| File | 832 to 857 | 1,859 to 1,884 | 8,213 to 8,238 | 32,601 to 32,626 |
| --- | --- | --- | --- | --- |
| Flint 1.1 | 66.4 / 72.5 | 64.4 / 68.1 | 53.7 / 50.2 | 35.5 / 30.4 |
| Flint | 65.7 / 71.9 | 63.8 / 70.2 | 53.1 / 57.4 | 35.1 / 30.4 |

Without the tuned recipe the drafter is slower than plain serving after a 32K prompt on both files; use it with
`--recipe tuned`.

## Release 0.22.6 measurements (Strix Halo)

### Qwen3.8-Flash-Next, release 0.22.6

Measured 2026-12-07 on one AMD Ryzen AI Max+ 395 (gfx1151), 128 GB, ROCm 7.2.4, with the released 0.22.6 package
through the HTTP server, nothing else on the GPU: one request at a time, temperature 0, streaming, rates from the
client's own timing (the engine's prefill rate in brackets). File: the Unsloth UD-Q4_K_XL shards of
unsloth/Qwen3.8-Flash-Next-GGUF at revision `38bb39ee`; drafter `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` at its
default draft limit; `--context 65536 --think on --reasoning-effort low`; no `--recipe` (the family switches are held for
this file's layout). Three new prompts per size, each a different slice of a long mixed technical text (this
repository's documentation and C++ source) with a request for a detailed summary, 256 generated tokens; medians of
the three. The same requests ran on one server with the drafter and one without.

| Prompt tokens | Prompt, MTP drafter loaded | Prompt, no drafter | Generation, MTP drafter | Generation, no drafter |
| --- | ---: | ---: | ---: | ---: |
| 1,626 / 2,045 / 2,484 | 1,469.6 (1,585.8) | 1,560.2 (1,616.0) | 52.4 | 28.5 |
| 7,181 / 7,264 / 8,308 | 1,633.1 (1,636.1) | 1,672.6 (1,675.6) | 52.2 | 28.4 |
| 27,461 / 32,692 / 34,728 | 1,556.6 (1,558.1) | 1,646.0 (1,647.6) | 49.5 | 28.3 |

All 18 replies of each server were HTTP 200 with text (the seven short turn requests ended inside the reasoning), and
byte for byte the same with and without the drafter;
an identical repeat request gave the same reply from the prompt cache. Follow-up turns, memory after load and the
serve command are in the [Flash-Next guide](models/qwen3.8-flash-next/README.md#speed-on-release-0226).

## Model benchmark driver

`tools/bench/model-bench.py` measures the tables of a model's `BENCHMARKS.md`
over HTTP for SuperROC and for the reference project of its category (llama.cpp
for Qwen; antirez/ds4 for DeepSeek), writes per-table artifacts, and renders the tables
and SVG charts between the `<!-- bench:<id> -->` markers. Workloads and table
layouts are declared in `docs/models/<model>/artifacts/bench.json`.

Reference runtimes are explicitly selected Nix packages, excluded from SuperROC,
the normal development shell and hosted checks:

| Reference | Package | Executable |
| --- | --- | --- |
| Qwen AR / DFlash2 | `.#llama-cpp-reference` | `llama-server` |
| Flash-Next MTP | `.#llama-cpp-mtp-reference` | `llama-server-mtp` |
| DeepSeek AR / DSpark | `.#ds4-reference` | `ds4-server`, `ds4-bench` |

For example, enter the development shell and add only the needed baseline:

```sh
nix develop
nix shell .#llama-cpp-reference .#llama-cpp-mtp-reference
python3 tools/bench/model-bench.py --model qwen3.8-flash-next --gguf "$MODEL" \
  --mtp "$MTP" run --target reference --table single-mtp
```

DeepSeek's HTTP payload omits pp/tg durations. The driver reads the pinned
server's existing stage timers from its log and checks them against HTTP token
counts. Native `ds4-bench` also supports single-session AR/DSpark, but not
concurrency. The pinned ROCm server disables DSpark when batching, so C>1
DSpark comparisons are **N/A**.

New or refreshed text-model cards use the same pp2048 prose/copying prompts
for single-user d0 and concurrency, with tg128. The driver shares their prompt
generator and records prompt hashes. C1 should cross-check d0; investigate
input, cache, controller and timing differences before attributing a gap to
batching. Short repeated-word corpora remain useful quality probes, but their
rates cannot replace these matched workloads.

For decode comparisons, set `prefill_first: true` in the concurrency table.
Prepare every session with the full prompt and one output token, wait for all
preparations, then time identical tg128 requests with prefix reuse. The driver
pins llama.cpp slots and rejects replay exceeding four prompt tokens. This keeps
peers' long prefills outside llama.cpp's elapsed generation timer; SuperROC reports
active decode time. Preserve a separate fresh AR completion-hash control.

## Direct and serving measurements

`superroc bench` measures the model path. Keep model artifact, prompt length,
generation length, context depth, speculative mode, and sampling controls
fixed when comparing runs. `pp2048` means 2,048 new prompt tokens; context
depth is separate from the amount of new prefill work.

`tools/serving/superroc-serving-bench.py` measures HTTP serving with synchronized
requests. It distinguishes server-stage prefill/decode throughput, scheduler
and client TTFT, token ITL, whole-request throughput, and aggregate concurrency
throughput. C1 serving and a direct single-user benchmark are comparable only
when prompt, cache state, sampling, speculation, and timed scope match.

Model tables report the **sum of individual request decode rates** in each
concurrent group, averaged across measured groups. Prefill and queue time
remain in the latency diagnostics. Pending measurements are **TODO**;
comparisons prevented by missing reference features are **N/A**, with a reason.
Whole-request throughput is not a substitute for decode timings.

`--endpoint-profile openai` supports other OpenAI-compatible servers. Missing
server-stage metrics remain null. `--reference-report` compares completion
hashes against an existing C1 reference; category filters select a focused
subset. Qualify acceptance with a fresh server so prompt-cache hits do not
hide work. See [serving benchmark commands](PERFORMANCE.md) for invocation.

`tools/bench/speculative-corpus.py` compares direct autoregressive and
speculative token traces. Request correctness, acceptance, and end-to-end
speed are separate requirements.

## Quality method (matched-token, per position)

Use the independent references and model-owned limits described in
[testing](TESTING.md). Tokenize once and feed teacher and candidate the same
predetermined history. Compare full next-token distributions before appending
the next evaluation token. Free-running text cannot isolate numerical error
after the first differing choice.

```text
p_t = softmax(teacher_logits)
p_c = softmax(candidate_logits)
KL  = sum_v p_t[v] * (log p_t[v] - log p_c[v])
NLL = -log(p_c[target_token])
```

Record non-finite counts, normalized-logit error, KL, teacher-token
NLL/perplexity, top-1 agreement, and top-k overlap as applicable. Aggregates
are over scored positions. A changed tokenizer, template, suite, or history
changes the comparison identity.

Capability evaluation is separate: [superroc eval](CLI.md#benchmarks-and-evaluations) grades free-running
answers through the OpenAI-compatible server.

## Focused kernel measurements

Build development tools with `cmake --preset gpu-test` and
`cmake --build --preset gpu-test --target superroc-kernel-bench tune_hipblaslt`.
They are omitted from the production package.

`superroc-kernel-bench` exercises production HIP entry points without loading a
model. Correctness sentinels run outside the timed interval:

```sh
./build/gpu-test/superroc-kernel-bench --help
./build/gpu-test/superroc-kernel-bench \
  --case decode-attention --context 4096,8192,12288,16384 \
  --warmup 5 --repetitions 30 --json
```

Standalone microbenchmarks under `tools/bench` and model-specific tool folders
report component correctness alongside timing. Their numbers do not replace
end-to-end model measurements. Collect profiler traces separately and use
[the performance guide](PERFORMANCE.md) to identify the limiting operation.

## Reporting and artifact retention

Record model/engine revisions, artifact hashes, hardware/software fingerprint,
power profile and CPU/GPU temperatures, input identity, context, output count,
sampling, concurrency, cache state, oracle identity, and the exact timed scope.
A numerical mismatch or device failure is not a passing result. Add repetitions
when timing noise or a suspected regression requires them.

Checked-in JSON retains fixtures, model provenance, controller calibration,
and bounded result summaries. Serving summaries preserve aggregate metrics,
per-case completion hashes, and the original report digest. Raw samples,
profiler traces, generated tuning databases, and full-logit captures stay in
ignored `artifacts/`, except for independent reference data needed by a
maintained correctness test.

Serving reports exclude endpoint hosts, prompts, generated text, model paths,
raw token IDs, and timestamps. The canonical machine fingerprint excludes
hostnames, usernames, secrets, timestamps, and private paths.
`superroc diagnose --validate-artifact` validates its supported diagnostic schema;
each model/tool owns the validation of its own result schema.

Downloaded tokenizer files and `.direnv` shell state are local artifacts.
Count tracked source, including HIP translation units, with:

```sh
nix run nixpkgs#cloc -- --vcs=git --force-lang=C++,hip
```
