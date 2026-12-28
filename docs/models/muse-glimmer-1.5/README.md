# Muse Glimmer 1.5 30B — ROCmFP4 GGUF — AMD Ryzen AI Max+ 395 / gfx1151

> **Muse Glimmer 1.5 Uncensored on Strix Halo** (Ryzen AI Max+ 395, gfx1151, 128 GiB): prompt processing **706 tok/s** on a 2,786-token prompt (0.26.5)
> and generation **43.2 tok/s** in Lemonade (0.26.6, median of three first-run requests, nothing from the prompt cache), with
> Meta's DFlash2 drafter.

> **Super Roc 0.26.5** (2026-12-20, Ryzen AI Max+ 395, gfx1151, ROCm 7.2.4, 128 GiB): prompt processing **719 tok/s** on a
> 2,786-token prompt and **672 tok/s** on 10,312 tokens; generation **38-43 tok/s** after a 1K-token prompt and **22-23 tok/s** at 32K, with Meta's
> DFlash2 drafter and `--recipe auto`.

A 4-bit **ROCmFP4** build of [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
(dense, 52 layers, 1M-token training context, reasoning, tool calling) for AMD "Strix Halo" machines, with Meta's own
DFlash2 drafter, measured on one Ryzen AI Max+ 395 (gfx1151, ROCm 7.2.4, 128 GiB unified memory). Text and image input.

Every number on this page was measured on a Ryzen AI Max+ 395 machine, on this file or, in the comparison rows, on the
file and engine named there. Nothing is estimated.

## Speed: Super Roc 0.26.5

Prompt processing (server-reported prompt tok/s, mean of 3 runs, prompt cache cold):

| prompt tokens | 2,786 | 10,312 | 30,612 |
|---|---:|---:|---:|
| tok/s | 719.4 | 672.2 | 631.4 |

Generation (server-reported tok/s, 256 generated tokens, DFlash2 drafter with 4 draft tokens, mean of 3 runs), after a prompt of
881-903 (1K), 7,972-7,994 (8K), 15,048-15,070 (16K) and 30,612-30,634 (32K) tokens:

| content | 1K | 8K | 16K | 32K |
|---|---:|---:|---:|---:|
| code | 42.9 | 24.6 | 25.9 | 22.7 |
| prose | 38.1 | 29.6 | 26.8 | 22.3 |

Image input (Meta's vision projector): 2.9-4.3 s per image, including the reply.

## The same chip, other engines

Nobody had posted Muse Glimmer 1.5 numbers for this chip when this page went up (2026-12-19). The best posted numbers
for the previous version, Muse Glimmer 1.0 (30B), on a Ryzen AI Max+ 395:

| engine, file, date | prompt 2K | prompt 8K | generation, short prompt | generation, 32K |
|---|---:|---:|---:|---:|
| another engine, Q4\_K\_M + DFlash2 (depth 3), 2026-12-01 | 526.6 | 524.2 | 28.2 | 23.3 |
| llama.cpp ROCm, Q4\_K\_M + DFlash2, 2026-11-13 | 369.7 | 379.2 | 21.0 | 21.0 |
| llama.cpp ROCm b10362, 17 GB quant, 2026-08-11 | 427.9 | — | 12.4 (no drafter) | — |

Sources: the other engine's published measurement report for Muse Glimmer 1.0 (its 2026-12-01 run) and the llama.cpp rows
it reports; [a published Strix Halo measurement of llama.cpp](https://www.soothill.io/blog/2026/08/11/muse-glimmer-30b-strix-halo-rocm-vulkan/).
These are a different model version and file, so they are a reference, not a matched comparison.

## ⚠️ Runtime: Super Roc 0.26.5 or later

- The file uses **ROCmFP4 tensor types (GGUF type 101)**, which stock llama.cpp does not know.
- `general.architecture` is `muse-glimmer`. [Super ROC](https://github.com/kingjones30/superroc) serves it from release
  **0.26.5** on: OpenAI-compatible HTTP server, the Muse Glimmer 1.5 chat template (pinned and rendered natively),
  reasoning, thinking off, native tool calls, the conversation cache in RAM and on disk, and DFlash2 drafting with exact
  verification (every drafted token is checked against the model's own next token before it is kept). Greedy replies
  with the drafter are not always word for word those without it: checking several tokens at once rounds slightly
  differently.

## Files

| file | contents | size |
|---|---|---:|
| `Muse-Glimmer-1.5-30B-Q4_0-ROCmFP4-FAST.gguf` ⭐ | the model: every weight matrix ROCmFP4 (type 101), norms F32 | 14.82 GB |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | Meta's DFlash2 drafter, unchanged from [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (revision `916bf4e673`) | 1.88 GB |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | Meta's vision projector (image input), unchanged from [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (revision `916bf4e673`) | 1.66 GB |
| `superroc-recipe.json` | the setup for `--recipe auto` | 1 KB |

sha256: model `b49c7131d5c821219f6d3273eb8f531958d777ebd752b9e7b3c50d0c9bd389e7`, drafter
`f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`, vision projector
`7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827`.

## Usage

Download the folder and start the server on the model file; `--recipe auto` reads `superroc-recipe.json` beside it:

```
superroc serve llm -m Muse-Glimmer-1.5-30B-Q4_0-ROCmFP4-FAST.gguf --recipe auto
```

The same setup without the recipe:

```
superroc serve llm -m Muse-Glimmer-1.5-30B-Q4_0-ROCmFP4-FAST.gguf \
  --speculative dflash2 --dflash-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --draft-tokens 4 \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --context 32768
```

- Reasoning strength follows the model's template: `low`, `medium`, `high`, `xhigh` (the template's default; the server starts at `low`), per
  request `reasoning_effort` or `--reasoning-effort` on the server. Thinking off: `"chat_template_kwargs":
  {"enable_thinking": false}`. Give `max_tokens` room for the reasoning as well as the answer.
- `--draft-tokens 4` is the setup measured on this page.
- Checked on this build: thinking at every strength and thinking off, each with and without a tool offered (50 of 50 cases answered correctly); tool calls with thinking off name only the user or an offered tool (30 of 30); two-call tool turns and the follow-up; 48 of 48 repeated requests identical; 3 of 3 image questions.
- `SUPERROC_QWEN_SPLIT_HEAD=1` reads the output head in two stages: a short copy names the few rows that can hold the best tokens, and only those are computed in full. The replies are the same.

## Quality

On a fixed 27-question reasoning set (math, science, multiple choice), this file with the drafter answered 26 of 27
correctly (96.3 %); the previous Super Roc release recipe answered 25 of 27.

## Recipe

`superroc-quant` from the BF16 GGUF converted from [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
(revision `4bc2b4050e`): every 2-D weight (attention, feed-forward, output head and token embedding) in ROCmFP4 type 101,
norms F32.

```
superroc-quant Muse-Glimmer-1.5-30B-BF16.gguf Muse-Glimmer-1.5-30B-Q4_0-ROCmFP4-FAST.gguf Q4_0_ROCMFP4_STRIX_LEAN 16
```

## Credits

Base model: [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), Apache-2.0. DFlash2
drafter: [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), redistributed
unchanged under Apache-2.0. Quantized and measured by **kingjones777**; the files on this page inherit Apache-2.0.
