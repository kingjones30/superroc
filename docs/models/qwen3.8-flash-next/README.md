# Qwen3.8 Flash-Next

> **Super Roc on Strix Halo** (Ryzen AI Max+ 395, gfx1151, 128 GiB): prompt processing **2,171 tok/s** on an 8,192-token
> prompt (release 0.22.8, engine benchmark) and generation **86.5 tok/s** in Lemonade (Super Roc 0.26.6, median of three
> first-run requests, nothing from the prompt cache). Both measured with the STRIX_LEAN imatrix build (8-bit hyper-connection
> tensors) and its multi-token-prediction head. Also measured: 2,063 tok/s on a 2,048-token prompt (same benchmark) and
> 1,909 tok/s through Lemonade on 14,400- to 22,200-token prompts. Earlier measurements below keep their own release and setup.
>
> **ROCm version:** the prompt figure comes from Super Roc built with ROCm 7.13. Built with ROCm 10.2, this model family's
> prompt processing is currently about 8 % lower (1,909 vs 2,062 tok/s in Lemonade, 2026-12-20; generation about the same).
> Use a ROCm 7.13 build until that is fixed.

Qwen3.8-Flash-Next is a 176.9B mixture-of-experts model (GGUF architecture `qwen4exp`) with hybrid recurrent and full
attention layers, an n-gram embedding table, an MTP draft head in a separate file and image input through a vision
projector. Super Roc runs it on AMD Strix Halo (`gfx1151`). This page covers how to run it, its settings, its memory, its
speed on release 0.22.6 and its limits. The ROCmFP4 builds and their earlier measurements are on the
[model card](SUPERROC.md).

**Use release 0.22.6 or later** when anything else uses the GPU at the same time (a second model server, another GPU job,
a desktop session). Earlier releases could compute a few token rows of a prompt pass with the wrong expert in that case,
and Flash-Next was affected by default. A server alone on the GPU gives the same results on 0.22.5 and 0.22.6.

## Files

| File | Role | Repository |
|---|---|---|
| `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf` (+ 00002 to 00004) | model, stock 4-bit (111.3 GB) | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), revision `38bb39ee97821de2c9009abb7e93950eec396e66` |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | MTP drafter (2.8 GB) | the same repository |
| `mmproj-BF16.gguf` | vision projector | the same repository |
| ROCmFP4 STRIX_LEAN builds, their MTP heads and projector | see the [model card](SUPERROC.md) | |

The measurements below use the four UD-Q4_K_XL shards of revision `38bb39ee` (sha256 `4448186216b3...`,
`3f342f1c1580...`, `56758f40269c...`, `753bda48b98b...`). The repository's main branch holds newer UD-Q4_K_XL shards
that have not been measured with Super Roc. To get the measured files:

```sh
hf download unsloth/Qwen3.8-Flash-Next-GGUF --revision 38bb39ee97821de2c9009abb7e93950eec396e66 \
  --include "UD-Q4_K_XL/*" "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf" "mmproj-BF16.gguf" \
  --local-dir models/qwen3.8-flash-next
```

## Run

With the prebuilt package of release 0.22.6 or later (see
[Prebuilt binaries](../../../README.md#prebuilt-binaries)), or `./result/bin/superroc` after `nix build`:

```sh
superroc serve --host 127.0.0.1 --port 8080 llm \
  -m models/qwen3.8-flash-next/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --served-model-name qwen3.8-flash-next --context 65536 --think on --reasoning-effort low \
  --speculative mtp --mtp-model models/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
```

This is the command the 0.22.6 figures below were measured with. The loader finds the other three shards. Without
`--mmproj` the server loads a file named `mmproj-BF16.gguf` from the model's folder or the folder above it, so with the
download above this command also loads the vision projector; `--mmproj FILE` names another projector. The 0.22.6
measurements on this page ran without a projector. Leave out the two `--speculative` options to run without the drafter. `--context` sets the longest session;
the model's own limit is 262,144 tokens, the default when `--context` is left out. `superroc chat --model FILE` runs it
in the terminal.

## Settings

Command-line options that matter for this model:

| Option | Default | What it does |
|---|---|---|
| `--speculative mtp --mtp-model FILE` | no drafter | Drafts with an MTP head. The model verifies every drafted token, so greedy replies are the same with and without it. With the drafter on, copies of earlier text are proposed as drafts too (see [Copies from the context](#copies-from-the-context)). |
| `--draft-tokens N` | 7 | The most tokens drafted per step (1 to 7). The length controller drafts fewer while drafts are rejected. |
| `--recipe family` | see below | Applies the family's exact switches to any Flash-Next file; `--recipe off` applies none. |
| `--context N` | 262,144 | The longest session. Memory for sessions is planned from it. |
| `--think on` or `off`, `--reasoning-effort LEVEL` | the template's: thinking on, `xhigh` | Thinking and its effort; see [reasoning controls](../../SERVER.md#reasoning-controls). |
| `--mmproj FILE` | `mmproj-BF16.gguf` in the model's folder or the folder above it | Image input. |

**The family recipe.** Flash-Next and Qwen4 share the `qwen4exp` family. It has an exact tier only: switches that
change speed and leave every value bit for bit the same (`SUPERROC_FN_XPERT_FUSE`, `SUPERROC_FN_ROUND_OVERLAP`,
`SUPERROC_FN_FUSE_MOE_COMBINE`, `SUPERROC_FN_FUSE_ATTN_PREP`, and two that act only on Qwen4's 2048-wide layers,
`SUPERROC_FN_PF_SSM_2048` and `SUPERROC_FN_PF_QSPLIT_2048`). Without `--recipe` they are set only for a file whose
storage layout they were checked on; for Flash-Next that is the ROCmFP4 STRIX_LEAN imatrix layout `31bb41d035763276`,
which the Uncensored ROCmFP4 build has (read from its single-file form). The UD-Q4_K_XL file has layout `0c3a663962f4c3cc`, so the server holds
them (`GET /props` reports `"tier": "held"`) and `--recipe family` applies them. On release 0.22.6 with the MTP drafter,
`--recipe family` on the UD-Q4_K_XL file gave the same 18 replies and drafts as without it, and generation of 52.5 /
53.1 / 50.2 tok/s against 52.4 / 52.2 / 49.5 at the three prompt sizes below (one server each, so within run-to-run
variation). `superroc recipe FILE` prints a file's layout and what applies. See [Model recipes](../../recipes.md).

Environment variables, each read once per process (at load or at its first use): restart the server to change one. A variable set in the environment wins over the recipe.

| Variable | Default | What it does |
|---|---|---|
| `SUPERROC_ROUTED_EXPERTS=N` | the file's count, 10 | Routes N experts per token in the main layers; the MTP head keeps the file's count. Fewer experts run faster and cost quality: check perplexity before relying on a value. |
| `SUPERROC_EXPERT_FLOOR=SHARE` | off | A routed expert below this share of its token's routing weight counts as nothing, and reply passes do not read its weights. Replies change. Measured on this model with ten experts: 0.05 costs nothing measurable, 0.07 costs clearly. |
| `SUPERROC_FN_TUNED_EXPERTS=1` | tuned tier | Routes seven of the file's ten experts in the main layers. Acts only on a 512-expert, ten-routed file and never overrides `SUPERROC_ROUTED_EXPERTS`. Replies change (quality-checked: GSM8K-200 0.815 at seven, 0.810 at ten). |
| `SUPERROC_SPEC_CTRL=1` | tuned tier | A request that decodes alone with the MTP drafter, greedy or sampled without a seed: picks each round's draft length, up to seven, from measured verify and draft costs (a cost prior for six, seven, eight and ten routed experts; other counts keep the default policy). Requests that share a pass, and sampled ones with a seed, keep the default policy and `--draft-tokens`. Drafts only: the same greedy replies, and the same odds for sampled ones. |
| `SUPERROC_TENSOR_OVERLAY=FILE` | none | Reads the tensors of a small GGUF in place of the model's tensors of the same name and shape. Use an overlay only with the model file it was made for. |
| `SUPERROC_FN_PLE_RESIDENT` | automatic | Where the n-gram table lives: `1` in host memory, `0` read from the model file for each prompt, unset decides at load (see [Memory](#memory)). Replies are the same either way. |
| `SUPERROC_FN_PLE_RESIDENT_FLOOR_GB=N` | 24 | The memory floor of the automatic rule, in GiB. |
| `SUPERROC_FN_XPERT_FUSE=1` | family switch | Batches of 1 to 3 rows (one-token decode and short verify batches) run ROCmFP4 routed experts in two launches instead of three. Same values. |
| `SUPERROC_FN_NARROW_SELECT=0` | on | Past 2,048 cached rows each attention layer first picks the blocks it reads. By default the index entry of the new rows is one launch, the marks and lists another, and both run beside the layer's other work. `0` keeps the older seven launches; replies are the same. Qwen4 uses the same code. |
| `SUPERROC_FN_ROUND_OVERLAP=1` | family switch | Starts reading the n-gram rows of the verify rows while the drafts are computed. Same values. |
| `SUPERROC_FN_FUSE_MOE_COMBINE=1` | family switch | Forms the MoE epilogue's result in the following combine kernel. Same values. |
| `SUPERROC_FN_FUSE_ATTN_PREP=1` | family switch | Prepares attention from split Q/K/V projections in one launch (also read as `SUPERROC_FN_PREP_ATTN_SPLIT=1`). Same values. |
| `SUPERROC_FN_PF_SSM_2048=1`, `SUPERROC_FN_PF_QSPLIT_2048=1` | family switch | Qwen4 prompt passes: the linear-attention projection runs fused with its convolution, and one split projection writes the attention query and gate. Same values. No effect on Flash-Next, whose prompt pass always runs both. |
| `SUPERROC_FN_PF_HCMIX_2048` | on | Qwen4 prompt passes: the hyper-connection mixer projections run on the fused half-precision kernels Flash-Next always uses. Values change slightly against the separate projections (quality-checked); `=0` turns it off. |
| `LFN_VERIFY_ATTN_SHARED=1` | off | A verify batch of 2 to 8 rows reads each key/value tile once. Same values. |
| `SUPERROC_FN_SPLIT_HEAD` | on | Decode and verify steps find the top tokens with a small copy of the head and compute only those with the real head. Same replies; `=0` computes the whole vocabulary on every step. See [Two-stage output head](#two-stage-output-head). |
| `SUPERROC_FN_SPLIT_HEAD_TOPK=1` | off | Sampled requests with top-k up to 32: the two-stage head computes fewer tokens where many are nearly as good as the best one, and needs the full head less often there. Same replies. |
| `SUPERROC_FN_DRAFT_COARSE_HEAD=1` | off | With the two-stage head, a drafter that reads the model's own head ranks its tokens by the two-bit copy and computes the best 64 exactly. No effect with the compact or the sidecar draft head. Drafts only. |
| `SUPERROC_FN_KQ_EXPERTS`, `SUPERROC_FN_KQ_DENSE` | on | Stock K-quant files (such as UD-Q4_K_XL): prompt passes run Q4_K and Q6_K experts and dense projections through F16 matrix kernels. Values change slightly against the older route (quality-checked); `=0` turns each off. |
| `SUPERROC_STOCK_EXPERTS_FORMS` | on | Stock files, IQ4_XS gate and up experts (and the shared expert path of Flint, LFM2.5, NemoChonk and Inkling files): the row lists hold only the routed rows, the kernel follows the rows per expert, and up reuses the lists of gate. Same values; `=0` pads every list to 64 rows on one kernel. |
| `SUPERROC_FN_KQ_DOWN_REG` | on | Small K-quant down projections in prompt passes run on the register-weight kernel. Same values; `=0` turns it off. |
| `SUPERROC_FN_KQ_REG_AHEAD` | on | The same kernel loads Q5_K and IQ4_XS weights one superblock ahead. Same values; `=0` keeps the version that loads them as it needs them. |
| `SUPERROC_FN_Q8_EXPERT_TILES` | on | Prompt passes of 128 rows and more run Q8_0 gate and up experts on 64-row tiles in half precision, so an expert's weights are read once per tile. The down experts may be Q8_0, Q5_1 or a K-quant type. `=0` keeps the integer kernels; the values differ by rounding. |
| `SUPERROC_FN_HC_Q8` | on | Hyper-connection mixers stored as BF16 are converted to Q8_0 at load. Values change slightly (quality-checked); `=0` keeps BF16. |
| `SUPERROC_FN_MIX_FP4Q8`, `SUPERROC_FN_GDN_FP4Q8` | on | ROCmFP4 files, decode: the epilogues write the 4-bit projections' input rows (fewer launches); same values. `=0` turns each off. |
| `SUPERROC_FN_SELECT_BOUND`, `SUPERROC_FN_MTP_REUSE_SELECT` | automatic from 500,000 tokens of context | An exact two-stage block selection for decode and verify steps of 1 to 4 rows, and drafter steps that reuse the previous step's selection (drafts only). `0` never, `1` always. |
| `SUPERROC_FN_WMMA_LONG_UNION=1` | off | Sparse prompt passes past 262,144 tokens stay on the matrix tiles. Values change. |
| `LFN_PREFILL_CHUNK=N` | 16384 | Rows per prompt pass, 1024 to 65536. Prompt results do not depend on it while it is a multiple of 128. |
| `LFN_MTP_P_MIN=P` | unset on Qwen3.8-Flash-Next, 0.5 on Qwen4-35B-A3B | Skips a draft whose top token has a probability below P (0 to 1), computed as a softmax over the draft head's 10 highest logits. |
| `LFN_MTP_P_CHAIN=P` | unset | With `LFN_MTP_P_MIN`: a draft chain also ends when the product of its drafts' top probabilities falls below P. |
| `LFN_MTP_SUBSET_PENALTIES=0` | on | Greedy requests with a presence, frequency or repeat penalty draft over the full head again instead of the smaller one. |
| `SUPERROC_FN_DRAFT_HEAD` | the smaller head | When the MTP file has its own output head, drafts read whichever of the two has fewer bytes per row; the start log names it. `sidecar` = the MTP file's head, `trunk` = the model's. Replies do not change. |
| `SUPERROC_FN_DRAFT_RANK=N` | off | Flash-Next only. The drafter ranks its word list on the first N columns of every row (256, 512 or 768; anything else off), then computes the best `SUPERROC_FN_COMPACT_K` rows exactly; the first 4096 rows and the words of the request are always exact. Drafts only, replies do not change. N=512 measured 80.1 against 78.3 tokens a second with the same accepted drafts. |
| `SUPERROC_FN_COPY_VERIFY_ROWS=N` | 8 rows | N = 16, 32, 64, 96 or 128. One session: a copy from the context may propose up to N − 1 tokens plus the anchor in one verify. |
| `SUPERROC_FN_COPY_VERIFY_ADAPT=1` | off | With the row switch above: a request starts at 8 rows and widens only after a long accepted copy run. |
| `SUPERROC_FN_COPY_VERIFY_ADAPT=cost` | off; on in the Qwen4-35B-A3B recipe | Single-session copies choose a length from recent acceptance and estimated verification time, up to 128 rows unless the row switch above says less. Sampled requests copy behind their neural draft by the same rule; one with a fixed seed does so only on a server for one request at a time. Batches and mixed greedy proposals stay within 8 rows. |
| `SUPERROC_FN_COPY_WIDE=0` | on | Copies stop at the `--draft-tokens` limit like neural drafts. |
| `LFN_FP4_PREFILL=w8a8` | F16 matrix kernel | Dense ROCmFP4 prompt projections on the int8 W8A8 route instead. |
| `LFN_MOE_R=N` | 2 | Row grouping of the ROCmFP4 routed experts, set up at load (1 keeps them row-major). |
| `LFN_SSM_FUSED_FAST=0` | on | Keeps the linear-attention qkv and gate projections separate for files whose qkv tensor is stored as FAST. |
| `SUPERROC_FN_XPERT_GU_ROWS=N` | 2 | Rows per wave of the fused gate/up kernel, 1, 2 or 4. Speed only. |
| `LFN_MTP_HNORM_GROUPED=0` | one RMS per stream on Qwen3.8-Flash-Next, the whole row on Qwen4-35B-A3B | Draft-head hidden-state norm: `=0` pools it over the whole row, `=1` takes one RMS per hyper-connection stream. |
| `LFN_MTP_DENSE=1`, `SUPERROC_FN_LAST_ONLY_ROWS=0`, `LFN_FP4_PREFILL_W8A8=0` | | Older or reference forms of the draft attention, the last-only attention fallback and the W8A8 GEMM, for diagnosis. |
| `LFN_MTP_TRACE`, `LFN_MTP_DRAFT_TRACE`, `LFN_MTP_DUMP`, `LFN_PROMPT_DUMP`, `LFN_ROUTE_TRACE`, `LFN_DECODE_PROFILE`, `LFN_MOE_R_CHECK`, `SUPERROC_FN_COPY_TRACE` | off | Diagnostic output on stderr. |

The general cache and speed variables (`SUPERROC_TAIL_CAPTURE`, `SUPERROC_CANONICAL_CACHE`, `SUPERROC_INT4_WEIGHTS`)
are in the [CLI guide](../../CLI.md#llm-or-text).

## Memory

Measured on release 0.22.6, 2026-12-07, with the serve command above (`--context 65536`, MTP drafter, one session, no vision projector), on a
Ryzen AI Max+ 395 with 128 GB:

| | |
|---|---:|
| GPU memory in use after load (GTT) | 90.9 GB |
| the same after 18 requests of up to 34,728 prompt tokens | 91.0 GB |
| GPU memory in use after load without the drafter (the same command without `--speculative`) | 87.8 GB |
| Server process in host memory after load (RSS) | 2.4 GiB, of which 2.2 GiB pinned prompt-cache pages |
| the same after the 18 requests | 11.2 GiB, of which 10.8 GiB pinned prompt-cache pages |
| Host memory available (MemAvailable): before start / after load / after the requests | 121.0 GiB / 33.8 GiB / 24.6 GiB |
| Load time, process start to the first healthy reply | 20.8 s |

The prompt cache in host memory was sized at 25.1 GB at load and grows in steps of about 1 GiB as checkpoints need it;
`--cache-ram-bytes` sets its limit ([cache guide](../../KV-CACHE.md#flash-next-budgets)).

**The n-gram table.** The UD-Q4_K_XL file holds a 26.8 GiB n-gram embedding table (one IQ4_NL tensor). Each new prompt
needs many of its rows: in the run above, 24,762 rows read from the file for a 1,626-token prompt and 298,606 for a
27,461-token prompt. Since 0.22.3 the table is held in host memory only when the memory left
after loading stays large enough: with `SUPERROC_FN_PLE_RESIDENT` unset, the engine keeps it in memory when available
memory, minus one session planned at the full `--context`, minus the table, stays at or above 24 GiB
(`SUPERROC_FN_PLE_RESIDENT_FLOOR_GB`). Otherwise it reads the rows a prompt needs from the model file. The server log
prints the decision; in the run above:

```text
SUPERROC_FN_PLE_RESIDENT auto: MemAvailable 38.5 GiB - session plan 2.0 GiB (context 65536) - table 26.8 GiB < floor 24 GiB -> rows read from the file per prompt
```

On a 128 GB machine with this command the rule reads the table from the file. Forcing it into memory
(`SUPERROC_FN_PLE_RESIDENT=1`, the same command and requests, release 0.22.6, 2026-12-07):

| | Read from the file (automatic) | Held in memory (`=1`) |
|---|---:|---:|
| Prompt tok/s, 1,626 to 2,484 tokens (median of 3) | 1,469.6 | 1,576.1 (+7.2 %) |
| Prompt tok/s, 7,181 to 8,308 tokens | 1,633.1 | 1,664.4 (+1.9 %) |
| Prompt tok/s, 27,461 to 34,728 tokens | 1,556.6 | 1,597.1 (+2.6 %) |
| Generation tok/s, the same three sizes | 52.4 / 52.2 / 49.5 | 52.7 / 53.1 / 50.4 |
| Host memory available after load / after the 18 requests | 33.8 GiB / 24.6 GiB | 7.1 GiB / 4.2 GiB |
| Prompt cache in host memory, sized at load | 25.1 GB | 5.7 GB |
| Load time | 20.8 s | 30.4 s |

The 18 replies were the same in both runs. With the table in memory the prompt cache was sized at less than a quarter and
stopped growing when the host had less than 4 GiB to spare (`event=backing_limited reason=host_reserve`); an identical
repeat of a 1,626-token request then found nothing in the cache and took 1,153 ms to its first token instead of 83 ms,
while the follow-up turns still reused their first turn. Keep the automatic rule unless prompts are mostly new text and
nothing else needs the host memory.

## Speed on release 0.22.6

Measured 2026-12-07 on a Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`), 128 GB, ROCm 7.2.4, with the released 0.22.6 package
and the serve command above, nothing else running on the GPU. One request at a time, temperature 0, thinking on at `low`
effort, streaming; every reply HTTP 200 with text. Prompts are new text (a long mixed technical text: this
repository's documentation and C++ source), a different slice for each request, asked for a detailed summary; 256
generated tokens. Prompt tok/s is prompt tokens divided by the time to the first streamed token (the engine's own
prefill figure in brackets); generation tok/s is generated tokens divided by the time from the first token to the end of the stream.
Medians of three requests per size; with and without the MTP drafter on identical requests.

| Prompt tokens (three requests) | Prompt tok/s, MTP drafter loaded | Prompt tok/s, no drafter | Generation tok/s, MTP drafter | Generation tok/s, no drafter |
|---|---:|---:|---:|---:|
| 1,626 / 2,045 / 2,484 | 1,469.6 (1,585.8) | 1,560.2 (1,616.0) | 52.4 | 28.5 |
| 7,181 / 7,264 / 8,308 | 1,633.1 (1,636.1) | 1,672.6 (1,675.6) | 52.2 | 28.4 |
| 27,461 / 32,692 / 34,728 | 1,556.6 (1,558.1) | 1,646.0 (1,647.6) | 49.5 | 28.3 |

The drafter makes generation 1.75 to 1.84 times as fast; 1,624 of 2,823 drafted tokens were accepted (58 %) over the nine
requests. With the drafter loaded the prompt pass is 2 to 6 % slower. The 18 replies, reasoning included, are byte for
byte the same with and without the drafter. The family's exact switches are held for this file (see
[Settings](#settings)). The Uncensored ROCmFP4 file has no 0.22.x measurement; its figures of 2026-10-23 are on the
[model card](SUPERROC.md#measured-on-super-roc).

## Prompt cache

A follow-up turn reuses the cached state of the turns before it. In the run above, a first turn of 9,565 prompt tokens
was followed by six follow-ups, each sent after that same first turn, that each added a short passage and a question:
every follow-up found 9,560 tokens in the cache and evaluated only the new ones. The first turn (64 tokens) and the
follow-ups (16 tokens each) ended inside the reasoning, so their answer text was empty.

| New tokens in the follow-up (three turns) | Time to first token (server log), MTP drafter | Time to first token (server log), no drafter |
|---|---:|---:|
| 130 / 163 / 188 (a 380-character passage) | 299 ms | 299 ms |
| 263 / 285 / 298 (an 820-character passage) | 385 ms | 379 ms |

Medians of three; each follow-up had 9,690 to 9,858 prompt tokens, of which 9,560 came from the cache. The new tokens
include the closing of the first turn and the chat wrapper of the new one.

An identical repeat of a 1,626-token request was answered from the cache (1,626 of 1,626 tokens cached, first token
after 83 ms) with the same reply bytes. How the cache is sized, kept on disk and shared is in the
[cache guide](../../KV-CACHE.md#flash-next-budgets); one Flash-Next server owns a `--cache-disk` directory.

## MTP drafting

Adaptive MTP is the default, with `--draft-tokens` capping 1 to 7 proposals. Eligible requests draft over the first
98,304 token IDs plus a 1,024-row table holding special tokens and other tokens the request has already used. The full
head remains the fallback when the anchor or two of the last 32 committed tokens fall outside this vocabulary.

Single-session sampling, including the default thinking-on and thinking-off presets, can use this smaller head with
the acceptance and length controller and AR backoff. Greedy requests can use it in C1 and in jointly planned batches,
including greedy requests with a presence, frequency or repeat penalty (`LFN_MTP_SUBSET_PENALTIES=0` restores the full
head for those). Greedy requests with a constraint (structured output, tool grammar) and unplanned C>1 requests keep the
full head.

The length controller and AR backoff apply to every request. The model always verifies with its full vocabulary,
including exact sampled acceptance and residual correction. Sampled text can differ across builds when proposals
change. All-greedy C>1 batches keep their shared planner and may use measured cycle costs. Each request keeps private
caches, rollback and RNG; snapshots preserve the learned acceptance history. Sessions without a drafter allocate no
predictor state, even when a shared model has MTP loaded.

## Two-stage output head

The output head multiplies every logit row by the whole vocabulary to find the few tokens near the top. For a Q6_K head
the server derives a copy with two bits per weight at load. A decode or verify step of one session (1 to 8 rows) first
reads that copy, which gives every token an estimate and an upper bound, and then computes with the real head only the
tokens whose bound reaches a floor. The floor is the best token's exact logit less a margin that covers the request's
temperature, top-k, top-p, min-p and presence penalty, so the kept tokens include every token the sampler can draw, with
the same values bit for bit. A row they do not decide is computed again with the full head.
`SUPERROC_FN_SPLIT_HEAD=0` turns it off.

At temperature 1 the margin is wide (about 10 logits with top-k 20 and top-p 0.95). In a row where the model is unsure, a
quarter of the vocabulary can lie inside it, and then the full head runs after all. With
`SUPERROC_FN_SPLIT_HEAD_TOPK=1` the floor also rises to the last of the request's top-k tokens: the real logits of about
1.5 k candidates give a value that at least k tokens reach, and top-k never draws a token below the k-th best. The draw,
its odds and the random state stay the same. Penalties leave the floor where the margin puts it.

The bound is a probability, not a certainty: the copy is rounded with a random offset per column, and a token that
belongs above the floor is lost with a probability below 1.3e-14.

| Request | Head |
|---|---|
| Greedy; top-k with top-p up to about temperature 1; min-p without top-p | two-stage |
| The same with a presence penalty above 0, a thinking budget, banned reasoning words or the reasoning loop guard | two-stage |
| `logprobs`, `top_logprobs` | full |
| `top_k` 0 without min-p, top-k alone without top-p or min-p | full |
| Temperature so high that the margin passes 12 logits (top-k 20 and top-p 0.95: above 1.2) | full |
| Repeat or frequency penalty, a presence penalty below 0 | full |
| A JSON schema or grammar that rules tokens out, and a tool call from its first token on | full |
| `logit_bias` | full |
| Steps that serve several sessions together, copies of more than 8 rows | full |

The copy and a pass's scratch take 178 MB on Qwen4-35B-A3B and 220 MB on
Qwen3.8-Flash-Next, made in less than 0.1 s at load and counted with the model's weights when the server plans its
sessions. A card with memory of its own gets the copy only when one session of the full context still fits beside it;
otherwise, and when the memory is refused, the server says so and runs the full head. At load it also compares 1,024
rows of both heads for every pass size and keeps the full head if a value differs. On exit it logs how many passes used
the copy and how many rows needed the full head.

## Copies from the context

MTP decoding also proposes copies from the context, with one to eight sessions. The context (committed tokens plus the
chain so far) is matched against the session's own earlier tokens by its last three tokens; when the best of the 16
most recent occurrences matches at least 12 tokens back for greedy requests or 24 for sampled requests, the tokens that
followed it fill the rest of the chain and drafting stops. Greedy requests can bypass the neural head when a match
supplies at least three copies. Sampled requests first make a neural proposal, then look for a copy extending it; a
repeated prefix alone can poorly predict new code or field values. Their copy sources end at the request's starting
context. Earlier parts of the same new answer are not indexed for sampled copying; they become eligible context on the
next request. Greedy requests can also copy their current answer.

The request's first speculative step skips lookup to avoid delaying its first token and records the start of generated
text. Later matches cannot extend back into the prompt's chat wrapper; a common tool header alone must not qualify as a
long matching answer. Copies are verified like any draft: greedy text is byte-identical, and sampled requests treat each
copied token as a point-mass proposal under the same rejection sampling, so outputs keep the model's distribution (a
seeded sampled stream differs from one without copies, because random draws are consumed at different points). Shorter
matches propose nothing; at temperature 1 an ungated 3-token rule displaced accepted MTP drafts and was slower on every
workload measured. A recently accepted passage can resume after an edit with a five-token match; fewer than half of the
copied tokens being accepted disables that shorter gate, including after a full match. Copies stop at EOS when the
request enables it.

The index is private to the session and rebuilt after reset or snapshot restore. Snapshots retain the request boundary
and copy-resume cursor. Lookup cycles and their following catch-up are excluded from the batch planner's neural cost
measurements. The planner measures short neural chains before probing longer ones after copying. In all-greedy batches
mixing copies with new text, copied suffixes are bounded to half the verifier or the planner's chosen width, whichever
is larger, to limit pauses for other requests. All-copy batches keep full width; sampled proposal streams are
unchanged. Timings report `lookup_n` / `lookup_n_accepted`. For edits that re-emit a long file, the
`SUPERROC_FN_COPY_VERIFY_ROWS` switch lets one verify check more copied tokens (one session; measurements on the
[model card](SUPERROC.md#notes)).

## Thinking

The official template defaults to thinking on, `xhigh` effort and preserving prior reasoning. Use the
[reasoning controls](../../SERVER.md#reasoning-controls) for explicit effort and thinking overrides. With thinking on,
the model writes its reasoning before the answer, so a small token budget can end before the answer starts.

## Images

Use this model's `mmproj-BF16.gguf`, found beside the model or selected with `--mmproj`. PNG and JPEG requests from the
CLI and over HTTP use the [same image interface](../qwen3.8-27b/README.md#images). Image state takes part in prefill,
decoding, verification, multi-turn reuse and disk cache identity. The drafter embeds shifted text IDs; visual
information comes from the model's hidden states and mRoPE. Image snapshots require a matching prompt attachment.
Without a projector the model serves text only. Image input was not part of the 0.22.6 measurements on this page.

## Tool calls

Tool calls use Qwen's native format, constrained by a grammar built from the request's tools where the format allows
it. Tool-call counts measured on 2026-10-23 are on the [model card](SUPERROC.md).

## Known limits

- Context: 262,144 tokens at most; YaRN extension is unsupported. Memory grows with the context in use and the selected
  rollback depth; admission reserves the configured capacity before creating sessions.
- Releases before 0.22.6 could change a reply when another program used the GPU at the same time (see the top of this
  page).
- One Flash-Next server owns a `--cache-disk` directory; a second one fails at startup.
- The original unquantized model and the GGUF conversion are not compared with Super Roc here.
- Greedy requests with a constraint, and unplanned C>1 requests, draft over the full head (slower drafting, same text).

## Tests and microbenchmarks

Model tests are in `tests/models/qwen38_flash_next`, focused microbenchmarks in `tools/qwen-flash`. Build a
microbenchmark with `nix develop -c tools/bench/build.sh tools/qwen-flash/projection_plans.hip`;
`dense_blaslt_sweep.hip` times hipBLASLt on the dense prefill shapes. New retained result summaries belong in
`artifacts/`; generated traces stay in the ignored top-level `artifacts/` tree.
