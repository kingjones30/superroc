# Flint 40B-A2.5B, ROCmFP4 COHERENT-PAS

Flint is a 40B mixture-of-experts coding-agent model (about 2.5B active) with 256 experts and a sliding-window attention stack. This file is a ROCmFP4 COHERENT-PAS quantization for Strix Halo with embedding, output, all attention, layers 0-1 and shared experts at 8-bit. The numbers below were measured with the code in this repository.

Flint 1.1 (same architecture and pretrained base, newly post-trained, built with the same recipe) has its own card:
[Flint 1.1](../flint-1.1/README.md). Everything on this page about serving, switches and limits applies to both files.

| | |
|---|---|
| Base model | [RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint) |
| License | apache-2.0 |
| Architecture | `flint`, 39.8B total / 2.5B active, 49 layers (14 full-attention without positional encoding, 35 sliding-window of 513 tokens) |

## Files

| File | Role | Repository |
|---|---|---|
| `Flint-40B-A2.5B-Q4_0-ROCmFP4-COHERENT-PAS.gguf` | model (23.43 GB) | [kingjones777/Flint-40B-A2.5B-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Flint-40B-A2.5B-ROCmFP4-GGUF) |
| `Flint-DFlash2-Q8_0.gguf` | DFlash2 drafter for Flint and Flint 1.1 (0.22.5 and later) | [the published Flint DFlash2 drafter](https://huggingface.co/incoai/Flint-DFlash2-GGUF) |

Use release 0.22.6 or later: earlier releases could compute part of a prompt wrongly with `--recipe tuned` when another
program used the GPU at the same time. 0.22.6 changes no figure on this page.

## Serve

```sh
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Flint-40B-A2.5B-Q4_0-ROCmFP4-COHERENT-PAS.gguf --served-model-name flint --context 32768
```

With release 0.22.7, the measured setup: the tuned recipe, and the DFlash2 drafter with prompt lookup:

```sh
GPU_MAX_HW_QUEUES=2 superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Flint-40B-A2.5B-Q4_0-ROCmFP4-COHERENT-PAS.gguf --served-model-name flint --context 65536 \
  --recipe tuned --speculative dflash2 --dflash-model /path/to/Flint-DFlash2-Q8_0.gguf --draft-policy fixed -d 3 --prompt-lookup
```

- Use the drafter with `--recipe tuned`: without it the drafter is slower than plain serving after a 32K prompt.
  `SUPERROC_DRAFT_CONTEXT_LIMIT=N` stops drafting from position N. Greedy replies are identical with and without the
  drafter (12 of 12 requests per file in the 0.22.5 release checks); sampled requests draft too.
- The number of drafted slots kept per round follows the drafter's confidence and Flint's verify cost;
  `SUPERROC_FLINT_DFLASH_WIDTH=fixed` keeps every slot.
- Flint accepts only `--speculative dflash2`; any other drafter is refused at load (`flint supports only --speculative
  dflash2 (--dflash-model); it has no MTP head`). It has no vision input: `--mmproj` is refused at load.
- `GPU_MAX_HW_QUEUES=2` is the value `serve llm` sets by itself ([queue budget](../../SERVER.md#hardware-compute-queues)); the measured command
  sets it explicitly, which keeps it there.

## Measured on Super Roc

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. One request at a time, temperature 0, cold prompt cache.

Release 0.22.7 (2026-12-07), `--recipe tuned`, a summary, a prose and a code request per size, 256 generated tokens, 2
runs each, per-size means. DFlash2 as in the second serve command. All rates in tok/s.

| prompt tokens | prompt, no drafter | prompt, DFlash2 | generation, no drafter | generation, DFlash2 |
|---:|---:|---:|---:|---:|
| 832 to 857 | 2,470 | 2,474 | 69.8 | 79.8 |
| 1,859 to 1,884 | 2,753 | 2,763 | 69.2 | 75.1 |
| 8,213 to 8,238 | 2,600 | 2,567 | 63.9 | 67.3 |
| 32,601 to 32,626 | 1,540 | 1,399 | 51.0 | 55.9 |

With the drafter, single requests range from 0.9 % to 33.3 % faster. That range and the default-recipe runs below are
release 0.22.5 figures (2026-12-06); 0.22.7 did not repeat them. The same requests with the default recipe (no
`--recipe tuned`, `--context 40960`), generation without / with the drafter: 65.7 / 71.9, 63.8 / 70.2, 53.1 / 57.4 and
35.1 / 30.4 tok/s. Flint 1.1's figures are on [its card](../flint-1.1/README.md); both files side by side are in
[BENCHMARKS.md](../../BENCHMARKS.md#flint-11-and-flint-release-0225).

Flint, build of 2026-10-24:

| prompt tokens | prompt processing | generation (128 tokens after the prompt) |
|---:|---:|---:|
| 512 | 1119 tok/s | 58.9 tok/s |
| 4096 | 1734 tok/s | 52.7 tok/s |
| 16384 | 1539 tok/s | 41.6 tok/s |

## Quality

| check | this file | BF16 reference |
|---|---:|---:|
| teacher-forced agreement, Python continuation (48 tokens) | 46/48 (95.8 %) | — |
| teacher-forced agreement, chat answer with reasoning (160 tokens) | 150/160 (93.8 %) | — |
| perplexity, Python code (3 × 2048-token windows, 2nd half scored) | 6.57 (token by token) / 6.59 (batched prompt) | 7.48 |
| perplexity, long mixed technical text (2 × 4096-token windows) | 44.97 | 47.04 |

## Switches

The Flint family's built-in switches ([Model recipes](../../recipes.md)) apply to both files. The exact ones change speed
only and are on by default for the PAS layout of Flint and Flint 1.1 (and for `Flint-M7`): the sliding-window attention
kernel and its wide value reads (`SUPERROC_FLINT_ATTN_SWAWIN`, `SUPERROC_FLINT_SWA_WIDEV`), the wide-read split-K kernel for
the other attention layers (`SUPERROC_FLINT_ATTN_WIDE`), launch merges in the one-token step (`SUPERROC_FLINT_QKV_ONE`,
`SUPERROC_FLINT_OPROJ_NORM`, `SUPERROC_FLINT_FFN_HEAD`, `SUPERROC_FLINT_FFN_TAIL`, `SUPERROC_FLINT_MOE_FOLD`,
`SUPERROC_FLINT_FUSE_QKROPE`, `SUPERROC_FLINT_FUSE_QUANT`, `SUPERROC_FLINT_FUSE_RESADD`, `SUPERROC_FLINT_FUSE_ROUTER`),
the same merges for the check of drafted words (`SUPERROC_FLINT_ROWS_FUSED`, two to four rows), heads that are
finished inside the projections' launch (`SUPERROC_FLINT_QKV_HEADS`),
the output head in two stages, where a two-bit copy finds the top tokens and only those are computed with the real head
(`SUPERROC_QWEN_SPLIT_HEAD`),
the fastest bit-identical tile for each dense prompt GEMM shape (`SUPERROC_FLINT_DENSE_TILE`), the prompt-pass side stream
for the key/value projections (`SUPERROC_FLINT_SIDE=attn`), half-width activations that go from kernel to kernel without a
full-width copy (`SUPERROC_FLINT_TRAFFIC`), the small steps of a prompt pass merged into their neighbours
(`SUPERROC_FLINT_PF_FUSE`), window-compact cache snapshots (`SUPERROC_SNAPSHOT_SWA_COMPACT`) and the mirrored ring that
stores each sliding-window layer in 2R rows instead of the full context (`SUPERROC_FLINT_RING`, same replies). The side stream and the two
prompt switches act only together with the tuned `SUPERROC_FLINT_F16_DENSE`. Set one to `0` to turn it off.

`attn` is the only side stream there is: the former values `1` and `moe` of `SUPERROC_FLINT_SIDE` ran library matrix
products on two queues at once, which could change results from run to run. They are refused with a line in the log; `1`
runs as `attn` and `moe` as `0`.

`--recipe tuned` adds the F16 prompt route for dense projections and routed experts (`SUPERROC_FLINT_F16_DENSE`,
`SUPERROC_MOE_F16_EXPERTS`, `SUPERROC_MOE_F16_SHIFT=4`), prompt-pass router logits from the half copy of the gate weights
(`SUPERROC_FLINT_ROUTER_F16_PF`), the F16 key/value plane for one-token attention (`SUPERROC_FLINT_KV16_DECODE`), a split-K
count for the full-attention layers that follows the context at 512 keys per split (`SUPERROC_FLINT_SPLITS_AUTO=512`) and
`SUPERROC_ATTN_FASTEDGE`. These move logits inside the family's quality gate. With `SUPERROC_FLINT_SPLITS_AUTO` set
the one-token step runs without HIP graphs unless `SUPERROC_FLINT_GRAPH_AUTO=1` is also set; that combination has not
been measured on these files. An F16 routed-expert call that overflows runs again at a larger shift (0.22.0 and later;
`SUPERROC_MOE_F16_GUARD=0` turns the check off).

## Notes

- The chat template is embedded; stop on all four stop tokens (end-of-text, user, observation, developer) because the single end-of-text id alone is not enough.
- Constrain tool calls with a grammar limited to the request's tool names and argument keys; unconstrained calls can invent argument names.
- Sampling at temperature 1.0, top-p 0.95, top-k 20 is recommended; set a sensible output limit because a single turn can run to the 8192-token cap.
- The model opens its own reasoning block when it decides to reason.
- Up to release 0.22.6 the first serving of a prompt longer than 2,048 tokens could give a different reply than later
  servings of the same prompt: the first serving cut the prompt pass at checkpoint rows (multiples of 2,048 tokens), a
  repeat that found the checkpoints stored did not, and the two round differently (token scores differ by about 1e-4);
  both replies are valid. Release 0.22.7 and later cut a repeat at the same rows as its first serving, and from this
  release on neither is cut: whole passes read a prompt, and it is saved afterwards. On 0.22.6 and earlier,
  `SUPERROC_CACHE_GRID_CHECKPOINTS=0` gives the same reply on every serving, without the mid-prompt checkpoints.
- Earlier opt-in measurements, now part of the default switches: the four decode fusions raised decode from 69.1 to 72.6
  tok/s and `SUPERROC_FLINT_ATTN_SWAWIN=1` from 72.9 to 74.1 tok/s after a 1.5K-token prompt, outputs byte-identical.
