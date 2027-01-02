# Qwen4-35B-A3B, ROCmFP4 STRIX_LEAN imatrix

> **ROCm version:** these numbers come from Super Roc built with ROCm 7.13. Built with ROCm 10.2, this model's prompt
> processing is currently about 9 % lower (3,644 vs 4,009 tok/s in Lemonade, 2026-12-20; generation about the same). Use
> a ROCm 7.13 build until that is fixed.

Qwen4-35B-A3B is a 35B mixture-of-experts model (about 3B active) with vision and tool calling. Super Roc serves it on the
Flash-Next engine (`qwen4exp`), with its MTP drafter and vision projector, from release 0.22.0 on. This page covers the
ROCmFP4 build and the official Q4_K_M file; both run with the same drafter and command. The numbers below were measured
with the code in this repository.

| | |
|---|---|
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| License | apache-2.0 |
| Architecture | `qwen4exp`, 35B total / about 3B active, MoE with hyper-connection tensors and a per-layer token embedding table, vision through `--mmproj`, MTP drafter in a separate file |

## Files

| File | Role | Size | Repository |
|---|---|---:|---|
| `Qwen4-35B-A3B-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32.gguf` | model: ROCmFP4 experts, attention and shared experts, hyper-connection tensors Q8_0, SSM mixing F32, output head Q6_K | 34.51 GB | [kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF) |
| `Qwen4-35B-A3B-overlay-shared-experts-Q8_0.gguf` | optional tensor overlay: shared experts, router and shared-expert gate at Q8_0 | 0.16 GB | [kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF) |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | vision projector, BF16 | 0.90 GB | [kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF) |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` | MTP drafter | 2,006,806,176 bytes | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) |
| `Qwen4-35B-A3B-Q4_K_M.gguf` | the official Q4_K_M (first upload, one 36.0 GB file) | 36.0 GB | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) |

sha256: model `7084cbf2393915860ee3149834d7af58b53b40060444fe24c1229187c1bfeea4`, overlay
`4434448f196b4971f0abfc789dc6f862e43a711bb427ec7ea32fef59e5b16bcb`, projector
`1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab`.

- The official repository was re-converted later on 2026-12-04 (split files, another tensor mix); its new files are not
  measured here. It now carries only a Q8_0 projector (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`): 0.22.1 and later load it, 0.22.0
  refuses it. The BF16 projector above works on every release.
- The 0.22.5 figures were measured with that repository's first MTP upload (2,018,664,448 bytes, no longer published); on
  2026-12-04 (release 0.22.0, the 3,231-token request, one run each) the current file gave 94.8 tok/s and the first upload
  96.5 tok/s.

Use release 0.22.6 or later: earlier releases could compute part of a prompt wrongly when another program used the GPU at
the same time. 0.22.6 changes no figure on this page.

## Quant types

`qwen4exp` runs these GGUF tensor types as they are: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K (and the
ROCmFP4/ROCmFP5 family builds). Experts in Q3_K, Q2_0, IQ1, IQ2, IQ3 and IQ4_XS are laid out anew once at load, without
loss, at 4.6 bits a weight; the log says so in one `[load] packed ...` line. What is left (Q2_K, and IQ4_XS outside the
experts), and an output matrix in Q5_K, is converted to Q8_0, with one `[load] converted ...` line.
`SUPERROC_PACKED16=0` converts the experts to Q8_0 too.

Files of others that were loaded and tested, with the memory they need on top of their size:

| File | Extra memory |
| --- | --- |
| [Unsloth Dynamic 3.5](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-Q4_K_XL | none |
| Unsloth Dynamic 3.5 UD-IQ3_S | 2.8 GiB |
| [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) IQ2_S | 9.2 GiB |
| GSQ-RCO Q4_K_S | 1.9 GiB |
| GSQ-RCO Q3_K_XXS (87 of its tensors are Q2_K) | 25.2 GiB |

## Serve

```sh
SUPERROC_TENSOR_OVERLAY=/path/to/Qwen4-35B-A3B-overlay-shared-experts-Q8_0.gguf \
superroc serve --host 127.0.0.1 --port 8080 llm \
  -m /path/to/Qwen4-35B-A3B-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32.gguf \
  --mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf --served-model-name qwen4-35b-a3b \
  --speculative mtp --mtp-model /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf --draft-tokens 2 \
  --context 65536
```

- `--draft-tokens 2` is the measured best setting on this hardware (table below); the default is 7. Every drafted token is
  checked against the model's own next token before it is kept.
- The overlay is optional (quality table below). For the official Q4_K_M file leave out the overlay line. Leave out
  `--mmproj` for text-only use and the `--speculative` line to run without a drafter.
- `qwen4exp` accepts the MTP drafter (`--speculative mtp --mtp-model`) and the paired
  DFlash2+MTP drafters (`--speculative dflash2+mtp --dflash-model --mtp-model`, which sets the
  recipe's DFlash2 environment with command-line values winning; default 5 draft tokens) on the command line; any other
  `--speculative` value is refused at load, `--mtp-model` is required with `mtp` and both models with the pair, at
  most 7 draft tokens are allowed and `--min-draft-tokens` must stay 1. `--prompt-lookup` turns copy drafting on beside
  `mtp`; beside the pair it is refused at load.
- Thinking effort follows the Qwen4 chat template: `xhigh`, `high` (default), `low`, `off` (per request
  `reasoning_effort`, or `--think` / `--reasoning-effort` on the server). At the default effort a short creative prompt can
  spend more than 900 tokens thinking; give sampled requests room.
- Checked with this command on 0.22.5 (release checks, 2026-12-06): a follow-up turn reused 3,231 of 3,295 prompt tokens
  (98 %), tool calls (required and auto) and image input with a follow-up question passed with the drafter loaded.

### Recipe

From release 0.27.1 on, the recipe file [`superroc-recipe.json`](superroc-recipe.json), also in the Hugging Face repository,
drafts with the MTP head alone. The replies come faster without the second drafter than with it: over twelve texts at
temperature 0, code 169.8 to 177.1 tok/s and prose 111.1 to 115.7 tok/s (2026-12-27, release candidate of 0.27.1). The
prompt pass no longer packs its two 4-bit tables (`SUPERROC_Q4_PACK63=0`), which is faster with the kernels of 0.27.

Releases 0.26.0 to 0.27.0 drafted with two drafters and picked one per request: a DFlash2 drafter for shorter prompts and
the MTP head for longer ones. That setup stays available as [`superroc-recipe-0.27.0.json`](superroc-recipe-0.27.0.json)
(`--recipe /path/to/superroc-recipe-0.27.0.json`). Put these files in one folder:

| File | Repository |
|---|---|
| the ROCmFP4 model, the overlay, `mmproj-Qwen4-35B-A3B-BF16.gguf`, `superroc-recipe.json` | [kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF) |
| `mtp-Qwen4-35B-A3B-Q8_0-ROCmFP4-head-compact512.gguf`, the same MTP file plus a compact draft head (a rank-512 projection of the draft step's output head; 1,764,486,944 bytes), used by the recipe from release 0.26.3 | the same repository |
| `mtp-Qwen4-35B-A3B-Q8_0-ROCmFP4-head.gguf`, the official Q8_0 MTP file with its output head stored in ROCmFP4 (1,736,634,016 bytes), used by `eight-sessions.json` and by the recipes of releases 0.26.0 to 0.26.2 | the same repository |
| `Qwen4-35B-A3B-DFlash2-Agent-Q4_K_M.gguf`, the DFlash2 drafter, only for `superroc-recipe-0.27.0.json` (336,753,056 bytes, revision `d52abbfb`) | [agentionai/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/agentionai/Qwen4-35B-A3B-DFlash2-GGUF) |

```sh
superroc serve --host 127.0.0.1 --port 8080 llm --recipe auto \
  -m /path/to/folder/Qwen4-35B-A3B-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32.gguf \
  --served-model-name qwen4-35b-a3b --context 65536
```

The official `mtp-Qwen4-35B-A3B-Q8_0.gguf` works in place of the ROCmFP4-head file (change the name in the recipe);
it generated 4 to 11 % slower after the three prompts below and at the same speed on code. The official Q4_0 MTP file does
not load (`hc_ffn_down_inject` in Q4_0 is not supported).

For several users at once, add `-j 8` to the same command. After release 0.26.9 the standard recipe is the right one
for one user and for eight:

```sh
superroc serve --host 127.0.0.1 --port 8080 -j 8 llm --recipe auto \
  -m /path/to/folder/Qwen4-35B-A3B-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32.gguf \
  --served-model-name qwen4-35b-a3b --context 65536
```

The server then sets aside memory for eight sessions when it loads. Each request runs slower than it would alone, all of them together faster (see the table
below). Releases 0.26.0 to 0.26.9 need [`eight-sessions.json`](eight-sessions.json) in place of the standard recipe for
several users, with `--context 4096`; the file still works.

## Memory

The model reads rows of a per-layer n-gram table for every prompt. From 0.22.3 on the server holds that table in host
memory when there is room (it adds about 15 s to the load), so prompts of new text run at the rates below; 0.22.1 and 0.22.2
read the rows from the file for every prompt. The rule: the table is held when the memory available after loading, minus
one session of the full `--context` and minus the table, stays at or above a floor of 24 GiB
(`SUPERROC_FN_PLE_RESIDENT_FLOOR_GB`). The server logs the decision (`SUPERROC_FN_PLE_RESIDENT auto: ...`).
`SUPERROC_FN_PLE_RESIDENT=1` always holds it, `=0` never does; replies are the same either way.

## Measured on Super Roc

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. One request at a time, temperature 0, cold prompt cache.

Release 0.26.3 (2026-12-18, ROCm 7.13.0), the recipe above against the 0.26.2 recipe, one request (`-j 1`), thinking off,
temperature 0: an 11,731-token prompt 4,169 prompt tok/s (3,402); generation 157.7 tok/s on a short code request, 53-token prompt (158.0), and 90.6 on a short request in
prose (87.5), up to 512 tokens each; 72 % of drafted tokens accepted in both; greedy replies identical; a second turn reuses 99.1 % of
the prompt from the cache. The new prompt switches round some values differently from 0.26.2 (prompt-logit RMSE against the
reference 0.45 at 2,000 and 9,138 tokens, 0.44 and 0.41 on 0.26.2).

Release 0.26.0 (2026-12-16), the recipe above, the template's default thinking effort (thinking on: the 256 generated tokens are mostly reasoning),
one request (`-j 1`), each prompt a long technical document followed by a request for a five-sentence summary, against
release 0.25.0 with the official Q8_0 MTP head of 2026-12-04 and `--draft-tokens 2`, same prompts:

| prompt tokens | 0.25.0: prompt | generation | 0.26.0: prompt | generation |
|---:|---:|---:|---:|---:|
| 1,576 | 3,180.0 tok/s | 102.1 tok/s | 3,255.0 tok/s | 114.3 tok/s |
| 13,394 | 3,130.1 tok/s | 99.3 tok/s | 3,159.9 tok/s | 123.1 tok/s |
| 26,831 | 3,109.6 tok/s | 97.9 tok/s | 3,202.3 tok/s | 141.3 tok/s |
| six coding prompts, mean (range) | | 99.5 tok/s (91.4-104.6) | | 126.0 tok/s (106.6-159.8) |

The 0.25.0 column is its published setup; with the official MTP file of 2026-12-13 and 5 draft tokens, 0.25.0 generated
97.4 / 102.0 / 115.3 tok/s after the same prompts and 106.6 on code.
Generation speed depends on how many drafted tokens a reply accepts (1,014 of 1,546 on the coding prompts). With thinking
off, eight greedy replies of up to 400 tokens were identical with the drafters and without any.

Several requests at once, development version after release 0.26.9 (2026-12-23, ROCm 7.13.0) against the one just before
the change, the standard recipe with `-j 8`, thinking off, temperature 0, 200 tokens each. All requests share one long
context that is already cached and ask different things about it. The figures are the tokens of all replies over the time
until the last one ends:

| requests at once | before | after |
|---:|---:|---:|
| 1 | 114 tok/s | 114 tok/s |
| 2 | 138 tok/s | 149 tok/s |
| 4 | 168 tok/s | 187 tok/s |
| 8 | 176 tok/s | 249 tok/s |

The means of three bursts over a document of 8,200 tokens. Every reply was the one the same request gets alone. The total
depends on how many drafts the text accepts: with a code file as the context, an earlier build of the change gave eight
requests 207 tok/s where the document gave 239.

Release 0.26.0, eight requests at once with `eight-sessions.json` and thinking off, prompts already cached, three bursts each:

| up to | 0.25.0, `-j 8`, MTP head | 0.26.0, `eight-sessions.json` | replies equal to the same request sent alone |
|---:|---:|---:|---:|
| 96 tokens | 161 to 165 tok/s in total | 219 to 220 tok/s in total | 8 of 8 |
| 384 tokens | 166 to 170 tok/s in total | 221 to 222 tok/s in total | 8 of 8 |

Release 0.22.8 (2026-12-09), the release checks, the first command, thinking off, 256 generated tokens, mean of 2 runs, on
prompts of new text, with the 0.22.8 defaults:

| prompt tokens | ROCmFP4 file + overlay: prompt | generation | official Q4_K_M: prompt | generation |
|---:|---:|---:|---:|---:|
| 942 | 2,917.6 tok/s | 95.5 tok/s | 2,545.5 tok/s | 98.3 tok/s |
| 2,112 | 3,255.3 tok/s | 93.8 tok/s | 2,797.6 tok/s | 88.5 tok/s |
| 9,141 | 3,081.6 tok/s | 93.7 tok/s | 2,699.0 tok/s | 100.9 tok/s |
| 36,061 | 3,059.3 tok/s | 100.4 tok/s | 2,664.1 tok/s | 92.2 tok/s |

Perplexity of the ROCmFP4 file + overlay on the long6k corpus with the fused mixer route (the 0.22.8 default) against
`SUPERROC_FN_PF_HCMIX_2048=0`: 5.1271 against 5.1037 through the prompt pass, 5.1191 against 5.1121 scored one token at
a time; the official Q4_K_M file 5.0726 and 5.0927.

In the 0.22.5 checks (2026-12-06), on a 3,231-token prompt that repeats one paragraph (a short reply: 63 tokens on the ROCmFP4 file, 88 on the official file),
mean of 2 runs: ROCmFP4 file + overlay 2,798 tok/s prompt and 101.3 tok/s generation; official Q4_K_M 2,485 and 87.2.
Replies of both files were identical in 0.22.4 and 0.22.5.

Draft length, release 0.22.1 package (2026-12-04), the command above without the overlay, a 3,231-token document question
(median of 2 rounds) and ten mixed prompts of 256 tokens each, generation tok/s:

| `--draft-tokens` | document question | ten mixed prompts |
|---:|---:|---:|
| 7 (default) | 83.6 | 83.8 |
| 1 | 87.2 | 85.0 |
| **2** | **95.6** | **86.2** |
| 3 | 86.8 | 85.0 |

Greedy texts were identical in every row (22 of 22). Comparisons with other engines on this model are in
[BENCHMARKS.md](../../BENCHMARKS.md#qwen4-35b-a3b-against-other-engines).

## Quality

Perplexity, token-by-token decode path, second half of each window scored, same tool for every row, release 0.22.0:

| file | long mixed technical text (2 × 4,096 tokens) | WikiText-2 test (3 × 2,048 tokens) |
|---|---:|---:|
| official Q4_K_M (first upload) | 5.0827 | 7.3517 |
| ROCmFP4 file | 5.1338 (1.010 ×) | 7.3001 (0.993 ×) |
| ROCmFP4 file + overlay | 5.1121 (1.006 ×) | 7.3155 (0.995 ×) |

On the 0.22.5 release build (2026-12-06) the same long-text windows score 5.0927 for the official Q4_K_M (its kernels
changed in 0.22.3) and 5.1121 for the ROCmFP4 file + overlay (unchanged).

## Switches

The `qwen4exp` family's exact switches ([Model recipes](../../recipes.md)) change speed only and are on by default for the
ROCmFP4 file's storage layout: the fused small-batch FP4 expert route (`SUPERROC_FN_XPERT_FUSE`), the n-gram reads started
during drafting (`SUPERROC_FN_ROUND_OVERLAP`), the MoE epilogue folded into the following combine
(`SUPERROC_FN_FUSE_MOE_COMBINE`) and the Q/K/V attention prep in one launch (`SUPERROC_FN_FUSE_ATTN_PREP`). These four act in
the token-by-token steps, not in the prompt pass: `SUPERROC_FN_ROUND_OVERLAP` only while the MTP drafter drafts, the
other three also in plain one-token decode. Two more act in the prompt pass of this model's 2048-wide layers: the
linear-attention projection fused with its convolution (`SUPERROC_FN_PF_SSM_2048`) and the attention query and gate written
by one split projection (`SUPERROC_FN_PF_QSPLIT_2048`). A Q4_K_M file gets none of the six by default (`--recipe family`
applies them); the family has no tuned tier.

Prompt passes also run the hyper-connection mixer projections on the fused half-precision kernels by default
(`SUPERROC_FN_PF_HCMIX_2048`). That route is not exact against the separate projections and was checked for quality
instead; set it to `0` to use the separate projections.

Decode and verify steps of one session find the top tokens with a two-bit copy of the output head and compute only those
with the real head: the same replies with less memory read per step. `SUPERROC_FN_SPLIT_HEAD=0` turns it off. See
[Two-stage output head](../qwen3.8-flash-next/README.md#two-stage-output-head).

On a stock K-quant file such as the official Q4_K_M, wide batches run three routes by default that are not
exact against the slower reference routes and were checked for quality instead: routed experts and dense projections on the
F16 matrix-core K-quant kernels (`SUPERROC_FN_KQ_EXPERTS`, `SUPERROC_FN_KQ_DENSE`), and BF16 hyper-connection mixer
projections converted to Q8_0 at load (`SUPERROC_FN_HC_Q8`). Set one to `0` to use the reference route.

## Recipe

`superroc-quant` STRIX_LEAN from the BF16 GGUF with the importance matrix, both as first published in
[ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF):

- routed experts, shared experts, attention projections, SSM output, indexer and per-layer embedding key/value
  projections: ROCmFP4 (types 100 / 101);
- hyper-connection tensors (`hc_*_down_inject`, `hc_*_up`, `output_hc_*`): Q8_0; `ssm_beta_alpha`, router and `ssm_conv1d`:
  F32; `ple_conv1d`: BF16;
- output head Q6_K, token embedding Q5_K, per-layer token embedding table Q5_1.

```sh
superroc-quant --imatrix imatrix-Qwen4-35B-A3B.gguf --output-tensor-type Q6_K \
  --tensor-type 'blk.*.hc_attn_down_inject.weight=Q8_0' --tensor-type 'blk.*.hc_ffn_down_inject.weight=Q8_0' \
  --tensor-type 'blk.*.hc_attn_up.weight=Q8_0' --tensor-type 'blk.*.hc_ffn_up.weight=Q8_0' \
  --tensor-type '=output_hc_down.weight=Q8_0' --tensor-type '=output_hc_up.weight=Q8_0' \
  --tensor-type 'blk.*.ssm_beta_alpha.weight=F32' --tensor-type 'blk.*.attn_qkv_gate.weight=Q4_0_ROCMFP4' \
  --tensor-type '=per_layer_token_embd.weight=Q5_1' --tensor-type 'blk.*.ffn_gate_inp.weight=F32' \
  --tensor-type 'blk.*.ple_conv1d.weight=BF16' \
  Qwen4-35B-A3B-BF16.gguf Qwen4-35B-A3B-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32.gguf STRIX_LEAN 32
```
