<h1 align="center">
  <img src="docs/assets/brand/README-banner-original.png" alt="Super Roc — Roc-Solid AI Performance" width="100%">
</h1>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-0066FF?style=flat-square&labelColor=0A1324"></a>
  <a href="https://github.com/kingjones30/superroc/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/kingjones30/superroc?style=flat-square&labelColor=0A1324&color=0066FF"></a>
  <img alt="Target: gfx1151 (Strix Halo)" src="https://img.shields.io/badge/target-gfx1151%20Strix%20Halo-00E5FF?style=flat-square&labelColor=0A1324">
  <img alt="APIs: OpenAI and Anthropic" src="https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic-0066FF?style=flat-square&labelColor=0A1324">
  <a href="https://github.com/kingjones30/superroc/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/kingjones30/superroc/actions/workflows/ci.yml/badge.svg"></a>
</p>

<p align="center">
  <a href="#newest-models"><b>Newest models</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#top-performers"><b>Top performers</b></a> &nbsp;·&nbsp;
  <a href="#models"><b>Models</b></a> &nbsp;·&nbsp;
  <a href="#build-from-source"><b>Build</b></a> &nbsp;·&nbsp;
  <a href="#run"><b>Run</b></a> &nbsp;·&nbsp;
  <a href="#anthropic-api-and-claude-code"><b>API</b></a> &nbsp;·&nbsp;
  <a href="#lineage-and-credits"><b>Lineage</b></a>
</p>

Super Roc is an LLM inference engine for AMD Strix Halo: Ryzen AI Max+ 395 systems with the Radeon 8060S GPU (`gfx1151`)
and up to 128 GB of unified memory. It serves GGUF models, including 4-bit ROCmFP4 builds, through an OpenAI- and
Anthropic-compatible server with MTP and DSpark drafting and a prompt cache that can resume from any earlier
conversation state.
A [preview build](https://github.com/kingjones30/superroc/releases?q=amd-preview)
for other RDNA 3, 3.5 and 4 GPUs is available to try.

Super Roc is its own engine project. Issues, pull requests and forks are welcome.

## Newest models

Our ten newest models on one Ryzen AI Max+ 395 (128 GB). *Up to* is the best speed we measured on public texts, on programming
tasks or in Lemonade; every model page shows all texts, the files, the start command and the setup. *Same next word* is how
often our closest file picks the same next word as the full-precision model. *Lead* compares averages with averages: our mean
over four public texts against the fastest numbers other engines posted for the same model on this chip, read up to
2026-12-29. For Qwen4, Muse Glimmer 1.5 and NemoChonk the other numbers were made on the same texts, for the rest on texts of
their own. The test machine runs the "performance" power profile, about 140 W for the whole chip; with a lower power limit it
is slower.

| | Model | Prompt tok/s, up to | Generation tok/s, up to | Same next word | Lead over the best other number |
|---|---|---:|---:|---:|---|
| [<img src="docs/media/newest/qwen4-35b-a3b.png" width="300" alt="">](https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF) | **[Qwen4 35B-A3B](https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF)**<br>35B-A3B MoE, vision | 4,688 | 203 | 92.4 % | first in both, by less than 1 % |
| [<img src="docs/media/newest/muse-glimmer-1.5-30b.png" width="300" alt="">](https://huggingface.co/kingjones777/Muse-Glimmer-1.5-30B-ROCmFP4-GGUF) | **[Muse Glimmer 1.5 30B](https://huggingface.co/kingjones777/Muse-Glimmer-1.5-30B-ROCmFP4-GGUF)**<br>30B dense, vision<br>[Uncensored](https://huggingface.co/kingjones777/Muse-Glimmer-1.5-30B-Uncensored-ROCmFP4-GGUF) | 704 | 159.4 | 93.1 % | **1.12×** generation |
|  | **[Gemma 4 26B-A4B](https://huggingface.co/kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF)**<br>26B-A4B MoE | 4,027 | 166 | 96.4 % | **1.74×** prompt, **1.12×** generation |
|  | **[Gemma 4 31B](https://huggingface.co/kingjones777/Gemma-4-31B-it-ROCmFP4-GGUF)**<br>31B dense | 563 | 55 | 96.1 % | **1.42×** prompt, **1.52×** generation |
| [<img src="docs/media/newest/muse-glimmer-30b.png" width="300" alt="">](https://huggingface.co/kingjones777/Muse-Glimmer-30B-ROCmFP4-Strix-Halo-DFlash-GGUF) | **[Muse Glimmer 30B](https://huggingface.co/kingjones777/Muse-Glimmer-30B-ROCmFP4-Strix-Halo-DFlash-GGUF)**<br>30B dense, vision<br>[Uncensored](https://huggingface.co/kingjones777/Muse-Glimmer-30B-Uncensored-ROCmFP4-GGUF) | 712 | 121.2 | 96.3 % | **1.3×** prompt, **3.5×** generation |
| [<img src="docs/media/newest/flint-1.1-40b-a2.5b.png" width="300" alt="">](https://huggingface.co/kingjones777/Flint-1.1-40B-A2.5B-ROCmFP4-GGUF) | **[Flint 1.1 40B-A2.5B](https://huggingface.co/kingjones777/Flint-1.1-40B-A2.5B-ROCmFP4-GGUF)**<br>40B-A2.5B MoE<br>[Uncensored](https://huggingface.co/kingjones777/Flint-1.1-Uncensored-40B-A2.5B-ROCmFP4-GGUF) | 4,273 | 140.0 | 94.7 % | **1.05×** prompt |
| [<img src="docs/media/newest/qwen3.8-27b.png" width="300" alt="">](https://huggingface.co/kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF) | **[Qwen3.8 27B](https://huggingface.co/kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF)**<br>27B dense, vision<br>[Uncensored](https://huggingface.co/kingjones777/Qwen3.8-27B-Uncensored-ROCmFP4-STRIX-MTP-GGUF) | 753 | 78.9 | 96.5 % | **1.07×** prompt |
| [<img src="docs/media/newest/inkling-2-mini.png" width="300" alt="">](https://huggingface.co/kingjones777/Inkling-2-Mini-ROCmFP4-GGUF) | **[Inkling 2 Mini](https://huggingface.co/kingjones777/Inkling-2-Mini-ROCmFP4-GGUF)**<br>26.4B-A3.4B MoE, vision | 2,651 | 107 | 98.0 % | **1.02×** prompt |
| [<img src="docs/media/newest/nemochonk-nano-95b-a7b.png" width="300" alt="">](https://huggingface.co/kingjones777/NemoChonk-Nano-95B-A7B-Preview-ROCmFP4-GGUF) | **[NemoChonk Nano 95B-A7B](https://huggingface.co/kingjones777/NemoChonk-Nano-95B-A7B-Preview-ROCmFP4-GGUF)**<br>95B-A7B MoE, vision<br>[Uncensored](https://huggingface.co/kingjones777/NemoChonk-Nano-95B-A7B-Uncensored-ROCmFP4-GGUF) | 2,799 | 95.9 | 96.8 % | **1.10×** generation |
| [<img src="docs/media/newest/qwen3.8-flash-next.png" width="300" alt="">](https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-ROCmFP4-STRIX_LEAN-GGUF) | **[Qwen3.8 Flash-Next](https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-ROCmFP4-STRIX_LEAN-GGUF)**<br>177B MoE, frontier<br>[Uncensored](https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-Uncensored-ROCmFP4-STRIX_LEAN-imatrix-GGUF) | 2,263 | 113 | 94.4 % | **1.06×** prompt |

## Quick start

On a Strix Halo machine running Linux with ROCm and [Lemonade](https://github.com/lemonade-sdk/lemonade), install the
packages listed under [Without Nix](#without-nix), then:

```sh
git clone https://github.com/kingjones30/superroc.git
cd superroc
tools/lemonade/setup.sh
lemonade pull LFM2.5-1.2B-Instruct
lemonade chat LFM2.5-1.2B-Instruct
```

`tools/lemonade/setup.sh` is optional: it checks the machine, builds Super Roc, installs it in `/opt/superroc` (with
sudo for that step only when needed), points Lemonade at it and adds the Super Roc model list, keeping any model
lists you already have. Run it again at any time. `--dry-run` shows what it would do, `--undo` switches Lemonade back
to its own llama.cpp, and `--help` lists the options. The same steps by hand are in [docs/LEMONADE.md](docs/LEMONADE.md).
Models Super Roc does not run keep running on Lemonade's own llama.cpp.

Without Lemonade, build it ([Build from source](#build-from-source)) and serve a model directly ([Run](#run)).

## What Super Roc adds

- **ROCmFP4 / ROCmFPX tensor types** (GGUF types 100 and above) in the loader, the kernels and the serving path, including
  spill-free dense prefill and decode kernels for the 4-bit types.
- **`superroc-quant`**, a standalone GGUF quantizer for the ROC recipes (STRIX, STRIX_LEAN, LEAN, COHERENT, FAST and the G4
  variants) with protect rules, a tensor census, manifests and streaming output. For the ROC recipes its output is byte
  for byte the same as the ROCmFPX `llama-quantize`. See [docs/superroc-quant.md](docs/superroc-quant.md).
- **More model families**: `qwen35` / `qwen35moe` ROC builds (Qwen3.8, KAT-Coder, Ornith, MiniCPM-V, OxCoder, Agnes,
  Nex, BTL-4, MiMo), `qwen4exp` (Qwen4-35B-A3B on the Flash-Next engine, with its MTP sidecar and vision projector),
  `bailingmoe3` (Ling-3.0-flash, Ling-3.0-flash-VL and Ling-3.2-air), `lfm2` / `lfm2moe` (LFM2.5), `flint`
  (Flint 40B-A2.5B and Flint 1.1: sliding-window and position-free attention layers with attention sinks), `cohere2moe`
  (North Mini Code 1.0) and `minicpm5_moe` (MiniCPM5 MoE) on the Flint chassis, `llama`
  (Nanbeige4.3-33B-Base, serve-only: [limits](docs/models/llama/README.md)) and Muse Glimmer.
- **Drafting**: embedded and sidecar MTP heads with a per-request draft depth and exact verification, the DSpark
  and DFlash2 drafters, and [prompt-cache snapshots](docs/CACHING.md) that keep working while a drafter is on.
- **Stock MoE GGUFs**: `qwen35moe` files with Q4_K, Q5_K, Q6_K or Q8_0 routed experts, such as common Q4_K_XL
  builds and ROCmFPX Q8 files, run on the mixture-of-experts kernels with the expert choice kept on the GPU.
- **Speed settings**: a 4-bit prefill route for dense ROCmFP4 files, a tensor overlay and a routed-expert count for
  mixture-of-experts files, and prompt-lookup drafting ([options](docs/CLI.md#llm-or-text)).
- **Tool calls** in each model's native format (Qwen, GLM-style, Ling, Flint), constrained by a grammar built from the
  request's tools where the format allows it.
- **Hardening**: HTTP header and body read deadlines and size caps, constant-time API key comparison, checked HIP kernel
  launches, and validation in the GGUF reader, configuration and weight binders.

## Top performers

Release 0.26.2 and 0.26.1 figures for Qwen3.8-Flash-Next (2026-12-17), release 0.26.0 figures for Qwen4-35B-A3B (2026-12-16), release 0.22.8 figures for its official file (release checks of
2026-12-09) and release 0.22.7 figures for Inkling 2 Mini,
Flint 1.1 and Flint (release checks of 2026-12-07), on a Ryzen AI Max+ 395 with 128 GB and ROCm 7.2.4: one request at a time, temperature 0, cold prompt cache, prompt and
generation rates from the client's own timing. Each table names its prompt sizes, drafter and recipe. Older comparisons
keep their own release and date. Rows where another engine is faster stay in.

### Qwen4-35B-A3B

Release 0.26.3, measured 2026-12-18 on a Ryzen AI Max+ 395 (128 GB, ROCm 7.13.0): the recipe on the
[card](docs/models/qwen4-35b-a3b/README.md) against the 0.26.2 recipe, one request (`-j 1`), thinking off, temperature 0, cold
cache. An 11,731-token prompt runs at **4,169** prompt tok/s (3,402 on 0.26.2); generation after it is 157.7 tok/s on code
(158.0) and 90.6 on prose (87.5), 512 tokens each, with 72 % of drafted tokens accepted in both. Greedy replies are identical.

Release 0.26.0, measured 2026-12-16: the ROCmFP4 file + overlay with the recipe on its
[card](docs/models/qwen4-35b-a3b/README.md#recipe) (DFlash2 and MTP drafting), against release
0.25.0 with the MTP head alone. One request (`-j 1`), temperature 0, cold cache, thinking on (the model's default), 256
generated tokens, which are mostly reasoning; each prompt is a long technical document followed by a request for a
five-sentence summary.

| Prompt tokens | 0.25.0: prompt tok/s | generation tok/s | 0.26.0: prompt tok/s | generation tok/s |
|---:|---:|---:|---:|---:|
| 1,576 | 3,180.0 | 102.1 | 3,255.0 | **114.3** |
| 13,394 | 3,130.1 | 99.3 | 3,159.9 | **123.1** |
| 26,831 | 3,109.6 | 97.9 | 3,202.3 | **141.3** |
| six coding prompts, mean | — | 99.5 | — | **126.0** |

Eight requests at once with `-j 8` and the card's `eight-sessions.json` (thinking off, up to 384 tokens each, prompts
cached) generate **222 tok/s** in total, 168 on 0.25.0: about 28 tok/s per request. That recipe sets aside memory for eight
sessions when it loads; for one user, serve with the default recipe.

Release 0.22.8, both files: MTP drafter `mtp-Qwen4-35B-A3B-Q8_0.gguf` with `--draft-tokens 2`, thinking off, 256 generated tokens, mean of 2 runs. From the 0.22.8
release checks of 2026-12-09, on the requests of the 0.22.5 checks, with the 0.22.8 defaults.

| Prompt tokens | Official Q4_K_M: prompt tok/s | generation tok/s | ROCmFP4 file + overlay: prompt tok/s | generation tok/s |
|---:|---:|---:|---:|---:|
| 942 | 2,545.5 | 98.3 | 2,917.6 | 95.5 |
| 2,112 | 2,797.6 | 88.5 | 3,255.3 | 93.8 |
| 9,141 | 2,699.0 | 100.9 | 3,081.6 | 93.7 |
| 36,061 | 2,664.1 | 92.2 | 3,059.3 | 100.4 |

Same model against another engine for this chip on 2026-12-05, before release 0.22.3 sped up the official file's prompt pass
(same machine, same day, client timing, thinking off, 256 generated tokens, median of 3; the other engine on the official Q4_K_M with
its own MTP head at draft depth 3, Super Roc 0.22.2 with the MTP drafter at `--draft-tokens 2`).

| Prompt tokens | Other engine, official file: prompt / generation | Super Roc 0.22.2, official file | Super Roc 0.22.2, ROCmFP4 file |
|---:|---:|---:|---:|
| about 960 | **2,517.1** / 81.5 | 1,567.4 / 75.5 | 2,516.7 / **87.4** |
| about 2,130 | **2,085.6** / 81.2 | 1,384.9 / 69.2 | 2,053.5 / **84.2** |
| about 9,160 | **2,550.6** / 79.0 | 1,364.4 / 78.9 | 2,163.1 / **87.7** |
| about 36,080 | 2,207.7 / 65.0 | 1,474.1 / 76.3 | **2,452.8** / **88.6** |

On the official file the other engine processed prompts faster at every size and generated faster up to about 9K tokens; Super Roc
generated faster after the 36K prompt. The no-drafter runs and an earlier synthetic comparison with llama.cpp are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#qwen4-35b-a3b-against-other-engines).

### Inkling 2 Mini

Release 0.26.0, measured 2026-12-16: `--recipe tuned`, the DFlash2 drafter and the three drafting switches on the
[card](docs/models/inkling-2-mini/README.md#measured-on-super-roc), against release 0.25.0 with the same drafter.
Reasoning strength `none`, one request, temperature 0, cold cache, 256 generated tokens.

| Prompt tokens | 0.25.0: prompt tok/s | generation tok/s | 0.26.0: prompt tok/s | generation tok/s |
|---:|---:|---:|---:|---:|
| 1,615 | 1,651.2 | 55.3 | 1,879.5 | **55.5** |
| 14,255 | 1,992.2 | 44.1 | 1,985.6 | **45.8** |
| 28,640 | 1,908.2 | 39.3 | 1,908.4 | **42.4** |
| six coding prompts, mean | — | 66.3 | — | **68.7** |

With the DSpark drafter release 0.25.0 generated 46.2 / 41.9 / 39.6 tok/s after these prompts and 59.6 on code.

Earlier measurements: ROCmFP4 A4H8X file, `--recipe tuned`, reasoning strength `none`, greedy, mean of 3 runs. From the 0.22.7 release checks
of 2026-12-07. Generation tok/s:

| Prompts | No drafter | DSpark drafter | DFlash2 drafter |
|---|---:|---:|---:|
| nine short prompts (25 to 32 tokens, up to 512 generated) | 46.8 | 56.4 | 63.6 |
| three prompts of 2,153 to 2,182 tokens (256 generated) | 43.8 | 51.6 | 52.7 |
| three prompts of 9,670 to 9,699 tokens (256 generated) | 42.0 | 47.5 | 48.7 |

Prompt processing with the DSpark drafter loaded (one prompt per size, mean of 2): 1,997.4 tok/s at 2,166 tokens,
2,016.9 at 9,683 and 1,804.7 at 38,543.

### Flint 1.1 and Flint

ROCmFP4 COHERENT-PAS files, `--recipe tuned`; *DFlash2* is the published Flint DFlash2 drafter at `-d 3` with
`--prompt-lookup`. From the 0.22.7 release checks of 2026-12-07. Means over a summary, a prose and a code request per
size, 256 generated tokens, 2 runs each; prompt tok/s without the drafter.

| Prompt tokens | Flint 1.1: prompt tok/s | generation, no drafter | generation, DFlash2 | Flint: prompt tok/s | generation, no drafter | generation, DFlash2 |
|---:|---:|---:|---:|---:|---:|---:|
| 832 to 857 | 2,549 | 70.5 | 83.3 | 2,470 | 69.8 | 79.8 |
| 1,859 to 1,884 | 2,825 | 69.9 | 81.3 | 2,753 | 69.2 | 75.1 |
| 8,213 to 8,238 | 2,661 | 64.4 | 63.5 | 2,600 | 63.9 | 67.3 |
| 32,601 to 32,626 | 1,570 | 51.5 | 60.0 | 1,540 | 51.0 | 55.9 |

### Qwen3.8-Flash-Next

Release 0.22.6, 2026-12-07, on one Ryzen AI Max+ 395 (128 GB), ROCm 7.2.4: the stock UD-Q4_K_XL file (revision `38bb39ee`) with the shared MTP
Q8_0 drafter, `--context 65536`, thinking on at `low` effort, 256 generated tokens per request. Medians of three new
prompts per size (a long mixed technical text, asked for a summary); prompt tok/s with the drafter loaded. The replies
are the same with and without the drafter.

| Prompt tokens | Prompt tok/s | Generation, no drafter | Generation, MTP drafter |
|---:|---:|---:|---:|
| 1,626 to 2,484 | 1,470 | 28.5 | 52.4 |
| 7,181 to 8,308 | 1,633 | 28.4 | 52.2 |
| 27,461 to 34,728 | 1,557 | 28.3 | 49.5 |

Release 0.26.2, 2026-12-17, same machine, MTP head, one request at a time, generation after a 13,414-token prompt;
0.26.1 and 0.26.2 measured in one session with alternating runs. `family` replies are identical to 0.26.1; `tuned` routes
seven of the ten experts, so its replies differ (GSM8K-200 0.815 at seven against 0.810 at ten).

| File | Recipe | Generation tok/s, 0.26.1 → 0.26.2 | Code, six prompts | Prose | Prompt tok/s |
|---|---|---:|---:|---:|---:|
| Uncensored ROCmFP4 + Q8_0 overlay, six experts | family | 67.6 → **74.2** | 75.9 → **83.6** | 60.7 → **66.8** | 1,940 → 1,938 |
| Uncensored ROCmFP4 | family | 63.7 → **65.6** | 69.7 → **71.6** | 53.6 → **55.1** | 1,748 → 1,740 |
| Uncensored ROCmFP4 | tuned | 63.4 → **72.0** | 69.6 → **83.5** | 53.7 → **67.3** | 1,740 → **1,848** |
| UD-Q4_K_XL | family | 57.8 → **58.8** | 57.8 → **58.6** | 46.2 → **47.2** | 1,717 → 1,693 |
| UD-Q4_K_XL | tuned | 58.0 → **69.0** | 57.8 → **69.7** | 46.2 → **58.0** | 1,720 → **1,815** |

0.26.1 has no tuned tier for this family; its `tuned` rows are its family recipe at ten experts.

Release 0.26.1, 2026-12-17, same machine: our ROCmFP4 build with its MTP head and Q8_0 overlay, `--recipe family`, no
other settings, 256 generated tokens, one request at a time. Replies are identical to 0.26.0.

| Routed experts | Prompt tokens | 0.26.0: generation tok/s | 0.26.1: generation tok/s |
|---|---:|---:|---:|
| 10 (the file's default) | 1,596 | 60.3 | **67.8** |
| 10 | 13,414 | 54.0 | **60.1** |
| 10 | six coding prompts, mean | 68.3 | **77.0** |
| 7 | 1,596 | 72.5 | **80.8** |
| 7 | 13,414 | 73.3 | **81.2** |
| 7 | six coding prompts, mean | 69.7 | **77.8** |

Commands, settings, memory and follow-up turn times are in the [Flash-Next guide](docs/models/qwen3.8-flash-next/README.md).
The ROCmFP4 builds have no 0.22.x measurement yet; the figures below and in [Models](#models) carry their own release
and date.

### Earlier: through Lemonade's benchmark (release 0.20.0)

Models where Super Roc measured fastest among the engines we ran on the same machine. Measured with `lemonade bench`, the public
benchmark harness of AMD's [Lemonade](https://github.com/lemonade-sdk/lemonade), which drives every engine through Lemonade with
the same requests (greedy decoding; a fresh model load before each run, mean of two runs) on a Ryzen AI Max+ 395 with
128 GB. *4K* and *32K* are the harness's long-context scenarios (about 3,250 and 24,800 prompt tokens). Each engine runs with
the speculative decoding it turns on by default for the model.

Each cell reads *Super Roc* vs *the fastest other engine*, in tokens per second; only the tests where Super Roc
measured fastest are listed.

| Model | Category | Prompt, 4K | Prompt, 32K | Generation, 4K | Generation, 32K |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B ¹ | 27B dense | **664.9** vs 377.6 | **593.9** vs 329.9 | **33.8** vs 26.8 | **43.4** vs 29.4 ² |
| Qwen3.8-Flash-Next ³ | 177B MoE | | | **61.9** vs 40.3 | **58.1** vs 39.2 |

¹ [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), the same file for every engine.

² With the DFlash2 drafter and prompt lookup; with the defaults, 30.3 vs 29.4.

³ Super Roc on a later ROCmFP4 STRIX_LEAN build of this model (imatrix, 8-bit hyper-connection tensors; not published
yet) with 7 routed experts and its shared MTP head; the public
[STRIX_LEAN repository](https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-ROCmFP4-STRIX_LEAN-GGUF) holds the earlier
three-part build, which has no Super Roc measurement. The other engines on their own files for this model.

Qwen3.8-27B was measured with the 0.20.0 release on 2026-11-23, Qwen3.8-Flash-Next with the build of 2026-11-20 that
became 0.20.0. Every scenario and setup of both runs, including the tests where another engine is faster, is in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#results-through-lemonades-benchmark-strix-halo).

## Models

There are 193 public model repositories, 120 of them ROCmFP4 builds; 35 have a measured speed on Super Roc in the table
below ([what each number counts](docs/MODEL-COUNTS.md)).

Which file runs where, and since which version: [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md).

Measured with this repository's code on Ryzen AI Max+ 395 systems (128 GB, ROCm 7.2.4 or 7.13.0, named in each card):
one request at a time, temperature 0, cold prompt cache, drafter as in the card's serve command. *Prompt* is prompt
processing on a document question of 1,517 to 1,641 tokens (depending on the tokenizer); *Generation* is the speed of the answer to that prompt (up to
256 tokens); *Code* is the mean generation speed over six coding prompts (up to 256 tokens each). Rows marked ¹, ² and ³
were measured differently (see the notes under the table). Each card has the
exact files, the serve command, more measurements, quality numbers where they exist, and known limits.

| Model | Size | File (Hugging Face) | Drafter | Prompt tok/s | Generation tok/s | Code tok/s | Card |
|---|---|---|---|---:|---:|---:|---|
| KAT-Coder-V2.5-Dev Abliterated | 35B-A3B MoE | [STRIX_LEAN, MTP block Q8_0](https://huggingface.co/kingjones777/KAT-Coder-V2.5-Dev-Abliterated-MTP-ROCmFP4-GGUF) | embedded MTP | 1,713.1 | 84.7 | 107.3 | [card](docs/models/kat-coder-v2.5/README.md) |
| Ornith-1.5-35B-A3B | 35B-A3B MoE | [LEAN v1](https://huggingface.co/kingjones777/Ornith-1.5-35B-A3B-ROCmFP4-STRIX-LEAN-GGUF) | embedded MTP | 1,773.7 | 74.6 | 96.4 | [card](docs/models/ornith-1.5-35b/README.md) |
| MiniCPM-V-4.7-35B-A3B | 35B-A3B MoE, vision | [LEAN, Q6_K trunk](https://huggingface.co/kingjones777/MiniCPM-V-4.7-35B-A3B-ROCmFP4-GGUF) | none | 1,876.3 | 65.2 | 65.7 | [card](docs/models/minicpm-v-4.7-35b-a3b/README.md) |
| Agents-A1 Abliterated | 35B-A3B MoE | [STRIX_LEAN, MTP block Q8_0](https://huggingface.co/kingjones777/Agents-A1-Abliterated-MTP-ROCmFP4-GGUF) | embedded MTP | 1,703.8 ⁵ | 86.7 ⁵ | 123.5 ⁵ | [card](docs/models/agents-a1/README.md) |
| Cyber-Tiel-Coder-35B-A3B | 35B-A3B MoE, vision | [STRIX_LEAN, MTP block Q8_0](https://huggingface.co/kingjones777/Cyber-Tiel-Coder-35B-A3B-MTP-ROCmFP4-STRIX_LEAN-GGUF) | embedded MTP | 1,750.5 ⁵ | 91.6 ⁵ | 119.6 ⁵ | [card](docs/models/cyber-tiel-coder/README.md) |
| BTL-4 | MoE (qwen35moe) | [STRIX_LEAN](https://huggingface.co/kingjones777/BTL-4-ROCmFP4-STRIX_LEAN-GGUF) | none | 1,771.0 | 80.6 | 81.4 | [card](docs/models/btl-4/README.md) |
| Nex-N2.5-mini | MoE (qwen35moe) | [STRIX_LEAN](https://huggingface.co/kingjones777/Nex-N2.5-mini-ROCmFP4-GGUF) | none | 1,753.1 | 77.1 | 78.0 | [card](docs/models/nex-n2.5-mini/README.md) |
| Qwen3.8-Flash-Next Uncensored | 177B MoE | [STRIX_LEAN imatrix, hc tensors Q8_0](https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-Uncensored-ROCmFP4-STRIX_LEAN-imatrix-GGUF) | MTP head Q8_0 | 2,171.4 ¹⁰ | 86.5 ¹⁰ | — | [card](docs/models/qwen3.8-flash-next/SUPERROC.md) |
| Qwen3.8-Flash-Next | 177B MoE | [STRIX_LEAN](https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-ROCmFP4-STRIX_LEAN-GGUF) | MTP head | 2,171.4 ¹⁰ | 86.5 ¹⁰ | — | [card](docs/models/qwen3.8-flash-next/SUPERROC.md) |
| Qwen3.8-Flash-Next | 177B MoE | [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | shared MTP Q8_0 | 1,469.6 ³ | 52.4 ³ | — | [guide](docs/models/qwen3.8-flash-next/README.md) |
| Qwen3.8-27B | 27B dense | [STRIX imatrix, head/embedding Q6_K](https://huggingface.co/kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF) | DFlash2 | 680.0 ⁵ | 31.0 ⁵ | 64.0 ⁵ | [card](docs/models/qwen3.8-27b/SUPERROC.md) |
| Qwen3.8-27B | 27B dense, vision | [FAST-w2](https://huggingface.co/kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF) | DFlash2 | 685.4 ¹² | 25.4 ¹² | 46.0 ¹² | [card](docs/models/qwen3.8-27b/SUPERROC.md) |
| Qwen3.8-27B | 27B dense | [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | DFlash2 | 545.6 | 27.2 | 44.3 | [card](docs/models/qwen3.8-27b/SUPERROC.md) |
| Qwen3.8-27B Uncensored | 27B dense | [STRIX_LEAN](https://huggingface.co/kingjones777/Qwen3.8-27B-Uncensored-ROCmFP4-STRIX-MTP-GGUF) | MTP Q4_0 + lookup | 720.2 ¹¹ | 44.4 ¹¹ | — | [card](docs/models/qwen3.8-27b-uncensored/README.md) |
| Qwen3.8-27B Fable Cold Fusion Heretic | 27B dense, vision | [FAST imatrix](https://huggingface.co/kingjones777/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-Heretic-ROCmFP4-FAST-imatrix-GGUF) | MTP Q4_0 | 657.2 ⁵ | 28.7 ⁵ | 43.0 ⁵ | [card](docs/models/qwen3.8-27b-fable-heretic/README.md) |
| Muse Glimmer 1.5 | 30B dense, vision | [ROCmFP4 FAST](https://huggingface.co/kingjones777/Muse-Glimmer-1.5-30B-ROCmFP4-GGUF) | DFlash2 (Meta) | 658.4 ¹² | 100.1 ¹² | 137.6 ¹² | [card](docs/models/muse-glimmer-1.5/README.md) |
| Muse Glimmer 1.5 Uncensored | 30B dense, vision | [ROCmFP4 FAST](https://huggingface.co/kingjones777/Muse-Glimmer-1.5-30B-Uncensored-ROCmFP4-GGUF) | DFlash2 (Meta) | 706 ⁸ | 43.2 ¹¹ | — | [card](docs/models/muse-glimmer-1.5/README.md) |
| Muse Glimmer 30B | 30B dense, vision | [ROCmFP4 FAST](https://huggingface.co/kingjones777/Muse-Glimmer-30B-ROCmFP4-Strix-Halo-DFlash-GGUF) | DFlash2 Q4_K | 663.2 ¹² | 65.3 ¹² | 78.9 ¹² | [model page](https://huggingface.co/kingjones777/Muse-Glimmer-30B-ROCmFP4-Strix-Halo-DFlash-GGUF) |
| Gemma 4 26B-A4B | 26B-A4B MoE, text only here | [ROCmFP4 COHERENT](https://huggingface.co/kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF) | MTP sidecar Q8_0 | 3,337.6 ¹² | 74.8 ¹² | 100.7 ¹² | [model page](https://huggingface.co/kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF) |
| Gemma 4 31B | 31B dense, text only here | [ROCmFP4 COHERENT](https://huggingface.co/kingjones777/Gemma-4-31B-it-ROCmFP4-GGUF) | MTP sidecar Q8_0 | 497.2 ¹² | 18.4 ¹² | 32.4 ¹² | [model page](https://huggingface.co/kingjones777/Gemma-4-31B-it-ROCmFP4-GGUF) |
| NemoChonk Nano 95B A7B (Mistral 5 Nano Preview) | 95B-A7B MoE | [ROCmFP4 FAST + MXFP4](https://huggingface.co/kingjones777/NemoChonk-Nano-95B-A7B-Preview-ROCmFP4-GGUF) | embedded MTP | 2,608.3 ¹² | 75.3 ¹² | 81.1 ¹² | [card](docs/models/nemochonk-nano-95b-a7b/README.md) |
| Agnes-3.0-Flash-Preview | 33B dense | [STRIX_LEAN](https://huggingface.co/kingjones777/Agnes-3.0-Flash-Preview-MTP-ROCmFP4-GGUF) | MTP sidecar Q8_0 | 423.0 | 21.5 | 29.2 | [card](docs/models/agnes-3.0-flash/README.md) |
| OxCoder-9B | 9B dense | [STRIX_LEAN](https://huggingface.co/kingjones777/OxCoder-9B-MTP-ROCmFP4-GGUF) | MTP (own block) | 1,437.7 | 51.8 | 76.4 | [card](docs/models/oxcoder-9b/README.md) |
| Ornith-1.5-9B | 9B dense | [STRIX_LEAN](https://huggingface.co/kingjones777/Ornith-1.5-9B-ROCmFP4-STRIX-LEAN-GGUF) | none | 1,703.1 | 42.3 | 42.7 | [card](docs/models/ornith-1.5-9b/README.md) |
| MiMo-V2.6-Distill-Qwen-9B | 9B dense | [STRIX_LEAN](https://huggingface.co/kingjones777/MiMo-V2.6-Distill-Qwen-9B-ROCmFP4-GGUF) | none | 2,005.0 ⁵ | 42.0 ⁵ | 42.4 ⁵ | [card](docs/models/mimo-v2.6-9b/README.md) |
| Ling-3.0-flash-VL | 124B-A5.5B MoE, vision | [STRIX_LEAN](https://huggingface.co/kingjones777/Ling-3.0-flash-VL-MTP-ROCmFP4-GGUF) | none | 569.2 | 38.4 | 37.4 | [card](docs/models/ling-3.0-flash-vl/README.md) |
| Ling-3.2-air | 124B-A5.5B MoE, vision | [ROCmFP4 STRIX imatrix](https://huggingface.co/kingjones777/Ling-3.2-air-ROCmFP4-STRIX-GGUF) | none (`--recipe tuned`) | 597.3 ⁶ | 44.7 ⁶ | 42.8 ⁶ | [card](docs/models/ling-3.2-air/README.md) |
| LFM2.5-24B-A2B | 24B-A2B MoE | [LEAN (from the QAD 4-bit file)](https://huggingface.co/kingjones777/LFM2.5-24B-A2B-ROCmFP4-GGUF) | none | 2,459.2 | 97.8 | 101.8 | [card](docs/models/lfm2.5/README.md) |
| LFM2.5-8B-A1B | 8B-A1B MoE | [LEAN](https://huggingface.co/kingjones777/LFM2.5-8B-A1B-ROCmFP4-LEAN-GGUF) | none | 4,037.2 | 153.4 | 158.5 | [card](docs/models/lfm2.5/README.md) |
| LFM2.5-2.6B | 2.6B dense | [LEAN](https://huggingface.co/kingjones777/LFM2.5-2.6B-ROCmFP4-LEAN-GGUF) | none | 3,317.9 | 104.9 | 108.6 | [card](docs/models/lfm2.5/README.md) |
| LFM2.5-1.2B-Instruct | 1.2B dense | [LEAN](https://huggingface.co/kingjones777/LFM2.5-1.2B-Instruct-ROCmFP4-GGUF) | none | 6,992.6 | 210.7 | 223.3 | [card](docs/models/lfm2.5/README.md) |
| Qwen4-35B-A3B | 35B-A3B MoE, vision | [ROCmFP4 STRIX_LEAN-w2](https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF) | MTP (recipe file) | 4,542.5 ¹² | 95.9 ¹² | 189.2 ¹² | [card](docs/models/qwen4-35b-a3b/README.md) |
| Qwen4-35B-A3B-Cyber | 35B-A3B MoE, vision | [ROCmFP4 STRIX_LEAN imatrix + shared-expert overlay](https://huggingface.co/kingjones777/Qwen4-35B-A3B-Cyber-ROCmFP4-GGUF) | DFlash2 + MTP (recipe file) | 3,293.8 ⁷ | 118.7 ⁷ | 121.6 ⁷ | [model page](https://huggingface.co/kingjones777/Qwen4-35B-A3B-Cyber-ROCmFP4-GGUF) |
| Qwen4-35B-A3B | 35B-A3B MoE, vision | [official Q4_K_M](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | MTP Q8_0, 2 draft tokens | 2,797.6 ⁴ | 88.5 ⁴ | — | [card](docs/models/qwen4-35b-a3b/README.md) |
| North Mini Code 1.0 | 49-layer MoE, 128 experts | [ROCmFP4 STRIX](https://huggingface.co/kingjones777/North-Mini-Code-1.0-ROCmFP4-STRIX-GGUF) | none | 2,504.8 ⁶ | 67.1 ⁶ | 71.5 ⁶ | [card](docs/models/north-mini-code/README.md) |
| Flint 1.1 40B-A2.5B | 40B-A2.5B MoE | [COHERENT-PAS](https://huggingface.co/kingjones777/Flint-1.1-40B-A2.5B-ROCmFP4-GGUF) | Flint DFlash2 (`--recipe tuned`) | 3,335.7 ¹² | 106.8 ¹² | 97.6 ¹² | [card](docs/models/flint-1.1/README.md) |
| Flint 1.1 40B-A2.5B Uncensored | 40B-A2.5B MoE | [COHERENT-PAS](https://huggingface.co/kingjones777/Flint-1.1-Uncensored-40B-A2.5B-ROCmFP4-GGUF) | Flint DFlash2 (`--recipe tuned`) | 3,271.9 ¹¹ | 100.2 ¹¹ | — | [card](docs/models/flint-1.1/README.md) |
| Flint 1.1 40B-A2.5B | 40B-A2.5B MoE | [COHERENT-PAS](https://huggingface.co/kingjones777/Flint-1.1-40B-A2.5B-ROCmFP4-GGUF) | none (`--recipe tuned`) | 2,825 ¹ | 69.9 ¹ | — | [card](docs/models/flint-1.1/README.md) |
| Flint 40B-A2.5B | 40B-A2.5B MoE | [COHERENT-PAS](https://huggingface.co/kingjones777/Flint-40B-A2.5B-ROCmFP4-GGUF) | none (`--recipe tuned`) | 2,753 ¹ | 69.2 ¹ | — | [card](docs/models/flint/README.md) |
| Inkling 2 Mini | 26.4B-A3.4B MoE, vision | [ROCmFP4 A4H8X](https://huggingface.co/kingjones777/Inkling-2-Mini-ROCmFP4-GGUF) | DSpark Q8_0, 7 draft tokens | 2,426.9 ¹¹ | 69.9 ¹¹ | — | [card](docs/models/inkling-2-mini/README.md) |
| Inkling 2 Mini | 26.4B-A3.4B MoE, vision | [ROCmFP4 A4H8X](https://huggingface.co/kingjones777/Inkling-2-Mini-ROCmFP4-GGUF) | DFlash2 Q8_0 (`--recipe tuned`) | 2,505.1 ¹² | 93.3 ¹² | 92.3 ¹² | [card](docs/models/inkling-2-mini/README.md) |
| Inkling 2 Mini | 26.4B-A3.4B MoE, vision | [ROCmFP4 A4H8X](https://huggingface.co/kingjones777/Inkling-2-Mini-ROCmFP4-GGUF) | DSpark Q8_0 (`--recipe tuned`) | 1,997.4 ¹ | 51.6 ¹ | — | [card](docs/models/inkling-2-mini/README.md) |
| Inkling 2 Mini | 26.4B-A3.4B MoE, vision | [ROCmFP4 A4H8X](https://huggingface.co/kingjones777/Inkling-2-Mini-ROCmFP4-GGUF) | DSpark Q8_0 | 1,592.2 ² | 42.0 ² | 49.2 ² | [card](docs/models/inkling-2-mini/README.md) |

¹ Release 0.22.7, 2026-12-07, the release checks, on the requests of the 0.22.5 checks: *Prompt* and *Generation* on
prompts of 1,859 to 1,884 tokens (Flint, mean of a summary, a prose and a code request, 2 runs), and *Generation* on
prompts of 2,153 to 2,182 tokens (Inkling, the same three kinds, mean of 3 runs), 256 generated tokens; reasoning strength
`none` for Inkling. Inkling's *Prompt* rate is the one
measured with the DSpark drafter loaded on a request of 2,166 tokens (mean of 2 runs); this release did not measure
prompt processing with the DFlash2 drafter loaded. No *Code* measurement on this release.
[Top performers](#top-performers) has the other prompt sizes.

⁴ Release 0.22.8, 2026-12-09, the release checks: *Prompt* and *Generation* on a prompt of 2,112 tokens (Qwen4), mean of
2 runs, 256 generated tokens, thinking off, the 0.22.8 defaults.

⁵ Release 0.22.8, measured 2026-12-13 with the requests and method of the unmarked rows (the document question, its
answer, six coding prompts), the serve command in the card.

⁶ Release 0.25.0, measured 2026-12-14 with the requests and method of the unmarked rows (the document question, its
answer, six coding prompts), the serve command in the card.

⁷ Release 0.26.0, measured 2026-12-16 with the requests and method of the unmarked rows (the document question, its
answer, six coding prompts), the recipe file or the switches in the card.

⁸ Release 0.26.5, measured 2026-12-20 with the method of its card: *Prompt* on a 2,786-token prompt; *Generation* and
*Code* after an 881- or 903-token prose or code prompt, 256 generated tokens; server-reported, mean of 3 runs, the recipe
file (DFlash2, 4 draft tokens).

¹⁰ *Prompt*: release 0.22.8, measured 2026-12-11 on a Ryzen AI Max+ 395 (ROCm 7.13 build), the engine benchmark on an
8,192-token prompt (2,063.1 tok/s on 2,048 tokens). *Generation*: release 0.26.6 code, measured 2026-12-20 in Lemonade (engine
built with ROCm 10.2, power profile set to performance), median of three first-run short coding requests, nothing from the
prompt cache, as Lemonade reports it; Lemonade's own prompt figure on 14,400- to 22,200-token prompts was 1,909.4 tok/s. Both
on a STRIX_LEAN imatrix build with 8-bit hyper-connection tensors and its multi-token-prediction head; the files in these rows
use the same recipe family. Built with ROCm 10.2, this family's prompt processing is currently about 8 % lower (1,909.4 vs
2,062.1 tok/s in Lemonade); use a ROCm 7.13 build until that is fixed.

¹¹ Release 0.26.6 code, measured 2026-12-20 in Lemonade on a Ryzen AI Max+ 395 (engine built with ROCm 10.2, power profile
set to performance): medians of three first-run requests, nothing from the prompt cache, as Lemonade reports them. *Prompt* on
prompts of 13,600 to 22,400 tokens; *Generation* on three short coding requests. Flint's *Prompt* figures are the engine's own
instead: release 0.26.6 (ROCm 7.2.4 build), a 2,020-token prompt, median of 3, with the drafter and `--recipe tuned`. Inkling's *Prompt* figure was measured
the same way in Lemonade with Super Roc built with ROCm 7.13.

¹² Release 0.27.1, measured 2026-12-28 on a Ryzen AI Max+ 395 (128 GB; engine built with ROCm 7.2.4): four texts of 3,200 to 46,000
tokens (prose and code), one request, temperature 0, cold prompt cache, 128 tokens written, median of two server starts. The
prompt column is the mean of the four texts, the generation columns the mean of the two prose and of the two code texts.
Thinking: off for Qwen3.8 27B and Gemma 4, effort `high` for Muse Glimmer and `low` for NemoChonk; Flint and Inkling 2
always think; Qwen4 got the bare text without a chat form. NemoChonk ran with `SUPERROC_NEMO_PREFILL_MASS=2`,
`SUPERROC_NEMO_GDP_HALF=1` and `SUPERROC_NEMO_HC_BF16=1`; the last two are off by default ([guide](docs/models/nemochonk-nano-95b-a7b/README.md)).

² Release 0.21.2, 2026-12-01: a 1,617-token prompt, 256 generated tokens, the DSpark serve command in the card.

³ Release 0.22.6, 2026-12-07: median of three new prompts of 1,626 to 2,484 tokens, 256 generated tokens, prompt rate
with the drafter loaded, `--context 65536`; the serve command in the [guide](docs/models/qwen3.8-flash-next/README.md).
The earlier figures of this file (2026-10-23, 1,594-token prompt: 1,369.1 / 47.6 / 59.9) are on the
[card](docs/models/qwen3.8-flash-next/SUPERROC.md#measured-on-super-roc).

Rows without a mark were measured on the 2026-10-25 build (the Qwen3.8-Flash-Next Uncensored row on 2026-10-23). Earlier speed settings, each measured on the card's file
with the setting off and on in alternating runs on one build (method and serve command in each card):

| Model | Setting | Prompt tok/s | Generation tok/s | Perplexity |
|---|---|---:|---:|---:|
| Qwen3.8-27B, ROCmFP4 STRIX imatrix | 4-bit prefill route | 586 → 782 (1K), 577 → 754 (8K) | 30.2 → 31.4 | 4.641 → 4.645 |
| Qwen3.8-Flash-Next Uncensored | tensor overlay, 6 of 10 experts | 1,393 → 1,523 | 52.4 → 58.2 | 5.128 → 5.046 |
| KAT-Coder-V2.5-Dev Abliterated | 6 of 8 experts | 2,101 → 2,315 | 98.5 → 105.4 | 6.402 → 6.512 |

Also supported, with the upstream project's guides (its measurements, not re-measured here):
[DeepSeek V4 Flash](docs/models/deepseek-v4-flash/README.md), [Qwen3-ASR 1.7B](docs/models/qwen3-asr/README.md),
[Qwen3-TTS 1.7B](docs/models/qwen3-tts/README.md), [Qwen-Image-2.1](docs/models/qwen-image-2.1/README.md) and
[MiniMax H3](docs/models/minimax-h3/README.md). The upstream usage guide for
[Qwen3.8 27B](docs/models/qwen3.8-27b/README.md) is kept next to the Super Roc card for that model; the
[Qwen3.8 Flash-Next guide](docs/models/qwen3.8-flash-next/README.md) covers running that model with this release.

### DeepSeek V4.1 Flash 1214 Uncensored · Strix Halo compatibility build

[Model card and setup](docs/models/deepseek-v4.1-flash-1214-uncensored/README.md) · [Weights and optional drafters](https://huggingface.co/kingjones777/DeepSeek-V4.1-Flash-1214-Uncensored-Super-Roc-Strix-Halo-GGUF)

On one Ryzen AI Max+ 395 with 128 GB, the Super Roc P62 files ran at **162.1 tok/s prefill** near 2K
and **20.2 tok/s on prose** without drafting. The Q8 head brought two completed coding answers from
**19.5 to 26.2 tok/s**. These results use **ROCmFPX on Vulkan** with one session and an 8K context.
This build requires that separate runtime and both GGUF parts on local NVMe (212.74 GB total).
See the card for memory requirements, the different test method and the output-format caveat.

## New in 0.27

Release notes with every measured figure are in [CHANGELOG.md](CHANGELOG.md); the short version:

- **A start without `--context`** (0.27.4) picks a chat length that fits into the memory other programs leave free, for every
  model family, and says which one it took.
- **Long Inkling 2 chats** (0.27.3): a chat of more than 65,536 tokens works without `--recipe tuned` too, and Inkling keeps
  its weights in VRAM when a large share of the memory is set aside for it.
- **Lemonade** (0.27.3) starts Inkling 2, NemoChonk, Gemma 4 and Raon 1 through Super Roc, and every preview archive has
  the setup script inside.
- **Which file runs where** (0.27.3): [one table](docs/COMPATIBILITY.md) of weight types, model families and programs, and
  a page that shows [what the prompt cache does](docs/CACHING.md).
- **5.25-bit weights for eight model families** (0.27.3) instead of two, with prompts 7 % faster for Qwen3.8 27B,
  and new LEAN, FAST and COHERENT files for our newest models.
- **Harder to upset** (0.27.2): a server on localhost no longer answers web pages of other sites (`--allowed-hosts` lets
  your own in), refuses broken or oversized model files with a clear message, and goes on when the system has no thread
  or memory left. Long prompts work again on files with 8-bit experts.
- **5.25-bit weights** (0.27.2, file type 141) for the experts and dense matrices of Qwen4 and Flash-Next.
- **Help for a stuck model** (0.27.2, off by default): `--think-when-stuck` gives a model one round of thinking after two
  shell commands in a row failed.
- **Every model thinks the way its maker recommends** (0.27.1), and a request can change it. Muse Glimmer, NemoChonk,
  Inkling 2, Flint and LFM2.5 have no off: an app that asks for it gets the model as its maker made it, and the header
  `X-SuperRoc-Reasoning` of every answer says what was applied.
- **Faster prompts** (0.27.1): Gemma 4 26B 2,941 to 3,320 tok/s over four prompts of 3,761 to 45,983 tokens, Qwen3.8
  27B 4 to 5 %, and Flash-Next about 4.5 % on a build of its file that is not public yet.
- **A GPU reset is fixed** (0.27.1): a request refused for lack of GPU memory could make the next one read freed memory.
- **Better 4-bit files at the same size**: more step sets (file types 130 to 133), 8-bit small parts and
  statistics-guided rounding. The mean divergence from the full-precision model falls from 0.115 to 0.064 for Qwen4 35B
  (10,240 positions). Older releases cannot read these files.
- **Faster replies for Qwen4 35B and Flash-Next**, words unchanged: the launches of a reply step go to the GPU as one
  list (Qwen4 35B 97.0 to 104.5 tok/s in prose, 163.2 to 178.1 in code).
- **Gemma 4 26B reads prompts faster**: 2,049 tokens at 3,187 tok/s (was 1,749), 32,001 at 2,150 (was 1,175).
- **NemoChonk reads images**, and **stock GGUF files** of LFM2.5, Flint, Qwen4, NemoChonk and Inkling run in the same
  engine.
- **Workers on one server**: a model name with `:team` hands parallel parts of a reply to workers;
  `POST /v1/orchestrations` runs plans of tasks with shared context, dependencies and best-of selection.
- **The model factory** builds a checked model folder from a model link.
- Read "Before you upgrade" in the [release notes](https://github.com/kingjones30/superroc/releases/tag/v0.27.0):
  several defaults changed.

## New in 0.23 to 0.26

Release notes with every measured figure are in [CHANGELOG.md](CHANGELOG.md); the short version:

- **Muse Glimmer 1M context** (0.26.9): a quarter of the KV memory per token (39,936 B), so the full 1,048,576-token
  context fits; replies and speed are unchanged.
- **Muse Glimmer several users at once** (0.26.8, opt-in `SUPERROC_GLIMMER_BATCH_SESSIONS=1`): 8 users share
  50.3 tok/s of generation, up from 33.2; one user is unchanged.
- **NemoChonk long prompts** (0.26.7): prompts past about 150,000 tokens work; a 161,711-token prompt is answered at
  1,862 prompt tok/s.
- **NemoChonk Nano 95B A7B** (0.26.6): Mistral 5 Nano Preview with its embedded multi-token-prediction block; the recipe
  file holds the measured settings: 2,639 prompt tok/s at 16K and 32K tokens and 79.5 tok/s generation
  ([card](docs/models/nemochonk-nano-95b-a7b/README.md)).
- **Muse Glimmer 1.5** (0.26.5): its own chat template, reasoning strengths, thinking off, native tool calls, image input
  and Meta's DFlash2 drafter; the engine picks the family's fast settings itself, so the recipe file holds only the
  drafter. 719 prompt tok/s on a 2,786-token prompt, 38-43 tok/s generation ([card](docs/models/muse-glimmer-1.5/README.md)).
- **Qwen4-35B-A3B drafts with DFlash2 and MTP** (0.26.0): a recipe file beside the model turns it on (`--recipe auto`);
  generation after a prompt is 12 to 44 % faster than 0.25.0, code 27 %, and replies are the same with and without the
  drafters. A second recipe serves eight requests at once at 222 tok/s in total (168 on 0.25.0).
- **Inkling 2 Mini** (0.26.0): sampled requests draft with the DFlash2 drafter, `--prompt-lookup` is accepted, and the
  server warms up before the port opens.
- **Sub-agent endpoint** (0.26.0): `POST /v1/subagents` runs a bounded batch of tasks over one shared context; opt-in
  with `--enable-subagents` until 0.27.0, which serves it by default ([docs/API-SUBAGENTS.md](docs/API-SUBAGENTS.md)).
- **AMD HRX runtime** (0.28.0, experimental): `--runtime hrx` runs the same models on AMD's new GPU runtime instead of HIP
  ([docs/HRX.md](docs/HRX.md)).
- **AMD Loom packages** (0.26.0, experimental): `superroc serve loom` ([docs/LOOM.md](docs/LOOM.md)) and `loom-gguf:`
  model paths ([docs/loom-gguf.md](docs/loom-gguf.md)).
- **North Mini Code 1.0 and MiniCPM5 MoE** (0.25.0): two new families on the Flint chassis
  ([North card](docs/models/north-mini-code/README.md)).
- **Inkling 2 Mini keeps drafting after a prompt-cache hit** (0.25.0): the second turn of a chat generates at the speed
  of an uncached prompt, and drafted logprobs equal the drafter-off ones. Replies unchanged.
- **Qwen3.8-27B** (0.24.0, 0.24.1): `--speculative dflash2+mtp` picks one drafter per request by prompt length; an
  optional 4-bit route for the FFN down projection; long prompts pack only new KV rows. Replies unchanged by 0.24.1.
- **Server** (0.23.0): `x-api-key` accepted, `/health` and `/ready` answer without a key, community qwen35moe files with
  BF16 / F16 / Q3_K expert tensors load (re-encoded to Q8_0 at load), Raon-1 mini and Ling 3.x serve JSON-schema
  replies and required tool calls.
- **Prebuilt package**: `superroc-0.28.1-linux-x86_64-rocm7.2-gfx1151.tar.gz` on the
  [0.28.1 release](https://github.com/kingjones30/superroc/releases/tag/v0.28.1) (see [Prebuilt binaries](#prebuilt-binaries)).

## New in 0.22

Release notes with every measured figure are in [CHANGELOG.md](CHANGELOG.md); the short version:

- **Qwen4-35B-A3B** (`qwen4exp`, 0.22.0 and later): the official GGUF files and ROCmFP4 builds with the MTP sidecar
  (`--speculative mtp --mtp-model FILE`) and the vision projector. `--draft-tokens 2` is the measured best setting for
  this model (the default is 7).
- **Flint and Flint 1.1, DFlash2 drafting** (0.22.5): `--speculative dflash2 --dflash-model Flint-DFlash2-Q8_0.gguf -d 3`,
  with or without `--prompt-lookup`. The published
  [Flint DFlash2 drafter](https://huggingface.co/incoai/Flint-DFlash2-GGUF) works with both files, and greedy replies are
  identical to plain serving. Use it with `--recipe tuned`: without the tuned recipe the drafter is slower than plain
  serving after a 32K prompt. `SUPERROC_DRAFT_CONTEXT_LIMIT=N` stops drafting from position N.
- **Inkling 2 Mini, DFlash2 drafting** (0.22.5): `--speculative dflash2 --dflash-model <file> -d 7` with the public
  [Inkling DFlash2 drafter](https://huggingface.co/loom-fun/Inkling-2-Mini-inco-dflash2-GGUF). Greedy replies are
  identical to `--speculative off`, except with `--recipe tuned`, which rounds check passes of four or more tokens
  differently: a reply can then differ in wording, also from run to run
  ([how to switch that off](docs/models/inkling-2-mini/README.md)). Sampled requests draft from 0.26.0 on.
- **Qwen3.8-Flash-Next** (0.22.3 to 0.22.6): the n-gram table is held in host memory only when at least 24 GiB of host
  memory stay free after the table and one full-context session are counted; otherwise it is read from the model file
  per prompt (`SUPERROC_FN_PLE_RESIDENT`); the ROCmFP4 STRIX_LEAN
  imatrix layout gets the family's exact switches by default (0.22.4), and the weight pool reserves 290 to 350 MB less
  device memory. Settings, memory and 0.22.6 speed of the stock UD-Q4_K_XL file are in the [Flash-Next
  guide](docs/models/qwen3.8-flash-next/README.md).
- **Use 0.22.6 or later** when anything else shares the GPU with a mixture-of-experts model (a second model server,
  another GPU job, a desktop session): earlier releases could compute a few token rows of a prompt pass with the wrong
  expert in that case. Results of a single process are bit-identical to 0.22.5, so the 0.22.5 figures on this page stand.
- **Faster prompt passes, replies identical** (0.22.7): Qwen4-35B-A3B on the official Q4_K_M file 6 to 14 % faster
  on new prompts of 942 to 36,068 tokens, Inkling 2 Mini 4 to 6 % faster on 2,166 to 38,543 tokens with
  `--recipe tuned`; with the DFlash2 drafter, Flint's first token arrives up to 4.4 % sooner.
- **Flint, first serving equals repeat** (0.22.7): a repeat of a prompt longer than 2,048 tokens gives the same reply as
  its first serving, on both files and every recipe.
- **Incremental session snapshots** (0.22.7; on by default since 0.27.0, before that with
  `SUPERROC_CACHE_DELTA=1 SUPERROC_CACHE_RESTORE_SKIP=1`)
  make a later turn of a long chat cost time in proportion to its new tokens (Flint 1.1, 26,496-token chat: first token
  of turns 2 and 3 after 0.22 s instead of 0.56 s).
- **Qwen4-35B-A3B, faster prompt passes and decode** (0.22.8, defaults): the ROCmFP4 file is 15 to 24 % faster on new
  prompts of 942 to 36,068 tokens and generates 1 to 16 % faster; the official Q4_K_M file 8 to 11 % and 3 to 9 %, with
  replies identical to 0.22.7 on the official file.
- **Qwen4-35B-A3B, three new defaults** (0.22.8): the fused hyper-connection mixer route in prompt passes on the ROCmFP4
  file (values change slightly; `SUPERROC_FN_PF_HCMIX_2048=0` turns it off), prompt passes of 16,384 rows
  (`LFN_PREFILL_CHUNK=4096` gives the old size and memory), and the drafter's whole-row norm with a 0.5 proposal gate
  (`LFN_MTP_HNORM_GROUPED=1 LFN_MTP_P_MIN=off` give the old drafter). See [CHANGELOG.md](CHANGELOG.md) for the
  perplexity figures.
- **Requests decoded together** (0.22.8): Qwen4 and Flash-Next greedy replies of requests decoded at once are the same
  tokens as each request decoded alone.

## Build from source

Linux x86-64 on AMD Strix Halo (`gfx1151`) is the supported target.

Other AMD GPUs (RDNA 3 `gfx1100`-`gfx1103`, RDNA 3.5 `gfx1150`/`gfx1152`, RDNA 4 `gfx1200`/`gfx1201`) get a preview of
every release: take the archive for your chip from the
[AMD previews](https://github.com/kingjones30/superroc/releases?q=amd-preview). They are untested on those chips
by us and have no published speeds ([guide](docs/AMD-PREVIEW.md)); report results in
[issue #4](https://github.com/kingjones30/superroc/issues/4).

### Prebuilt binaries

Every [release](https://github.com/kingjones30/superroc/releases/latest) has a Linux x86-64 archive for ROCm 7.2,
`superroc-<version>-linux-x86_64-rocm7.2-gfx1151.tar.gz`, with a `SHA256SUMS` file. A
[nightly build](https://github.com/kingjones30/superroc/releases/tag/nightly) of `main` is published the same way
every night that `main` has changed. The archive runs where it is unpacked; its `INSTALL.md` lists the ROCm and
system packages it needs:

```sh
sha256sum -c SHA256SUMS
tar -xzf superroc-*-linux-x86_64-rocm7.2-gfx1151.tar.gz
./superroc-*-linux-x86_64-rocm7.2-gfx1151/bin/superroc diagnose
```

### With Nix

```sh
nix build
./result/bin/superroc diagnose
./result/bin/superroc serve llm --model /path/to/model.gguf
```

### Without Nix

Install a C++20 compiler, CMake 3.21+, Ninja, pkg-config and the ROCm HIP development libraries (ROCm normally installs
under `/opt/rocm`), then:

```sh
sudo apt install build-essential cmake ninja-build pkg-config \
  libicu-dev libcurl4-openssl-dev libssl-dev libpng-dev libjpeg-dev libwebp-dev ffmpeg

# ROCm libraries, named as AMD's repository ships them.
sudo apt install hipblas-dev hipblaslt-dev rocblas-dev \
  hipcub-dev rocprim-dev rocwmma-dev

cmake --preset release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build --preset release --parallel 4
./build/release/superroc diagnose
```

`cmake --install build/release` installs Super Roc, its runtime data and the license notices.

## Run

Use [`superroc serve loom`](docs/LOOM.md) for a trusted AMD Loom text package with
the local AMD SDK. Run `superroc serve loom --help` for options.

Serve a model (here KAT-Coder-V2.5-Dev Abliterated with its embedded MTP drafter, see its card):

```sh
./build/release/superroc serve --host 127.0.0.1 --port 8080 llm \
  --model /path/to/KAT-Coder-V2.5-Dev-Abliterated-MTPq8-Q4_0_ROCMFP4_STRIX_LEAN.gguf \
  --served-model-name kat-coder --context 131072 --think off --speculative mtp -d 3 --min-draft-tokens 1
```

Then ask it something through the OpenAI-compatible API:

```sh
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "kat-coder", "messages": [{"role": "user", "content": "Write a Python function that reverses a list."}]}'
```

### Recipes

A tuned setup can travel with the model file as `superroc-recipe.json`: engine variables, sidecar files (such as an int4
prefill route or a tensor overlay) and tuning flags. Put the recipe and its sidecars next to the model and start with
`--recipe auto`; flags on the command line still take precedence:

```sh
./build/release/superroc serve --host 127.0.0.1 --port 8080 llm \
  --model /path/to/Qwen3.8-27B-UD-Q4_K_XL.gguf --dflash-model /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --speculative dflash2 --recipe auto
```

The recipe for that file is on Hugging Face at
[kingjones777/Qwen3.8-27B-SuperROC-Recipe](https://huggingface.co/kingjones777/Qwen3.8-27B-SuperROC-Recipe). The format
and its rules are in [docs/recipes.md](docs/recipes.md); measured results are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Anthropic API and Claude Code

The same server speaks the Anthropic Messages API:

```sh
curl http://localhost:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -H "x-api-key: none" \
  -d '{"model": "kat-coder", "max_tokens": 64, "messages": [{"role": "user", "content": "Write a Python function that reverses a list."}]}'
```

It supports streaming SSE, system prompts, tools with `tool_result` round trips, thinking blocks, `count_tokens`,
and prompt-cache usage fields. The request and response shapes are in [docs/SERVER.md](docs/SERVER.md#responses-api-subset).

Claude Code works against the server with these variables:

```sh
export ANTHROPIC_BASE_URL=http://localhost:8080
export ANTHROPIC_AUTH_TOKEN=none
export ANTHROPIC_MODEL=kat-coder
export ANTHROPIC_SMALL_FAST_MODEL=kat-coder
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
claude
```

`ANTHROPIC_MODEL` is the name the server was started with (`--served-model-name`).
`CLAUDE_CODE_ATTRIBUTION_HEADER=0` leaves out a line with a prompt fingerprint at the start of the system prompt.
That line can differ between conversations (before version 2.1.181 between requests), and the server can only
reuse a cached prompt up to the first difference.

For Open WebUI, VS Code, the OpenAI SDK and Responses-API clients, set the API base URL to `http://localhost:8080/v1`.
Anthropic SDK clients and Claude Code use `http://localhost:8080` as the base URL.
Chat Completions and Responses support text, images, function tools, structured output and streaming. The server uses
the model's native context by default; `--context N` sets the context per session and `--max-tokens N` a default
response limit that clients can override (reasoning tokens count toward it). The full API contract is in
[docs/SERVER.md](docs/SERVER.md) and the command line in [docs/CLI.md](docs/CLI.md).

### Lemonade

Super Roc runs inside a stock [Lemonade](https://github.com/lemonade-sdk/lemonade) install today: point
Lemonade's llama.cpp ROCm slot at the Super Roc launcher and add the Super Roc model list.

```sh
tools/lemonade/setup.sh                # build, install and configure in one step
```

or by hand:

```sh
tools/lemonade/install.sh --superroc ./build/release/superroc --prefix /opt/superroc
lemonade config set llamacpp.rocm_bin=/opt/superroc/lemonade
```

Models that Super Roc does not run go to the stock llama-server unchanged. Setup, the model list and
troubleshooting: [docs/LEMONADE.md](docs/LEMONADE.md).

## Known gaps

- Several GPU tests and tools read a model file; they take its path from an environment variable, and the tests skip (exit 77) without it.
- The Flint DFlash2 drafter without `--recipe tuned` gains 6 to 10 % up to 2K tokens of prompt but is 13 to 14 % slower
  than plain serving after a 32K prompt on both Flint files (and 6 % slower after 8K on Flint 1.1).
- Flint 1.0 and 1.1: since 0.22.7 a repeat of a prompt gives the same reply as its first serving, but a turn that
  continues from a cached prefix is still not bit-equal to a cold serving of the whole conversation: the reused prefix
  keeps the prompt-pass sizes of the request that computed it (0.22.8, a 32K-token request reusing 6,144 tokens stored by
  an 8K-token request: generated-token scores differ by 0.002 to 0.010 at the median; both replies are valid).

## Lineage and credits

Super Roc began as a fork of an MIT-licensed ROCm inference engine. The code is released under the MIT License in
[LICENSE](LICENSE). [NOTICE](NOTICE) names the upstream project; it and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) list the code that came from that project, from llama.cpp / ggml and
from other projects, with their licenses. Model weights are not included; each Hugging Face card states
the license of its weights.

Thanks to the ROCmFPX team, Carlo Pasquale ([@charlie12345](https://github.com/charlie12345)) and the
[ROCmFPX](https://github.com/charlie12345/ROCmFPX) contributors, for the ROCm-FP4 formats and the llama.cpp work they
started from, and to Donato Capitella ([@kyuz0](https://github.com/kyuz0)) for the ROCmFPX builds in his Strix Halo
toolboxes.

## Feedback

Open a [field report or benchmark result](https://github.com/kingjones30/superroc/issues/new/choose) with the hardware (CPU/GPU,
memory, ROCm version), the model file, the exact command and the server log. Measurements on other Strix Halo systems, new
model families and kernel improvements are welcome as pull requests. [Field reports](docs/FIELD-REPORTS.md) lists who uses and
repairs Super Roc so far.

---

<p align="center">
  <img src="docs/assets/brand/icon-256.png" alt="" width="64"><br>
  <sub><b>Super Roc</b> · MIT License · the executable is <code>superroc</code></sub>
</p>
