# Which file runs where

## Which program do I need?

| Your file | Runs in |
|---|---|
| Only standard types (`Q4_K`, `Q8_0`, `BF16`, ...) | Super Roc for the families below, llama.cpp, and the ROCmFPX fork of llama.cpp |
| ROCmFP4 types 100 and 101, or type 103 | Super Roc and the ROCmFPX fork; not llama.cpp |
| ROCmFP4 with newer step sets, types 130 to 136 | Super Roc only |
| 5.25-bit parts (ROCmFP5), type 141 | Super Roc only |
| A drafter file | Beside its model, with `--mtp-model`, `--dflash-model` or `--dspark-model`; never alone |

To see what a file holds, run `superroc recipe FILE.gguf`. It reads only the header and prints the architecture, whether
Super Roc knows the family, and every weight type with its count ([more](recipes.md)).

## Model families

"K-quants" are `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` and `Q8_K`; "I-quants" are `IQ4_NL`, `IQ4_XS`, `IQ3_S` and `IQ3_XXS`. ROCmFP4
includes its newer step sets, ROCmFP5 is type 141. Every family also reads `F32`.

| Architecture | Example file | Accepted weight types | Drafters | Pictures | Since |
|---|---|---|---|---|---|
| `qwen` | Qwen3.8-27B | K-quants, Q8_0, I-quants, ROCmFP4, ROCmFP5, BF16 | MTP, DFlash2, both together, lookup | yes | 0.20.0 |
| `qwen35moe` | KAT-Coder, MiniCPM-V 4.7 35B, MiniCPM-o 5.5 (also hears and speaks, 0.29.0) | K-quants, Q8_0, I-quants, ROCmFP4, BF16 | MTP, DFlash2, lookup | yes, on models 2,048 or 3,072 wide | 0.20.0 |
| `qwen4exp` | Qwen4-35B-A3B | Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, ROCmFP4, ROCmFP5 | MTP, MTP with DFlash2 | yes | 0.22.0 |
| `deepseek4` | V4-Flash | Q8_0, Q2_K, Q4_K, IQ2_XXS experts, I32 | DSpark | no | 0.20.0 |
| `bailingmoe3` | Ling-3-flash | ROCmFP4, Q8_0, Q4_0, Q4_1, Q5_0, Q5_K, Q6_K, F16, BF16 | MTP | yes | 0.20.0 |
| `muse-glimmer` | Glimmer-1.5 | K-quants, Q8_0, I-quants, ROCmFP4, ROCmFP5, BF16 | DFlash2 | yes | 0.20.2 |
| `lfm2` | LFM2.5-1.2B | K-quants, Q8_0, I-quants, ROCmFP4, BF16 | DFlash2 | no | 0.20.0 |
| `lfm2moe` | LFM2.5-8B-A1B | K-quants, Q8_0, I-quants, ROCmFP4, BF16 | DFlash2 | no | 0.20.0 |
| `flint` | Flint-M7 | K-quants, Q8_0, I-quants, ROCmFP4, ROCmFP5, BF16 | DFlash2 | no | 0.20.0 |
| `inkling2_loop` | Inkling-2-Mini | ROCmFP4, ROCmFP5, NVFP4, Q8_0, Q5_K; experts also IQ4_NL | DSpark, DFlash2, lookup | yes | 0.21.0 |
| `llama` | Nanbeige-33B | Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, BF16 | DFlash2, lookup | no | 0.20.0 |
| `raon1` | Raon-1-mini | Q8_0, Q4_K, Q6_K, Q5_0, BF16 | none | no | 0.21.0 |
| `minicpm5_moe` | MiniCPM5 MoE | K-quants, Q8_0, I-quants, ROCmFP4, BF16 | none | no | 0.25.0 |
| `cohere2moe` | North-Mini | K-quants, Q8_0, I-quants, ROCmFP4, BF16 | none | no | 0.25.0 |
| `gemma4` | Gemma-4-31B | Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS, ROCmFP4, ROCmFP5 | MTP, DFlash2 | no | 0.26.3 |
| `nemochonk` | NemoChonk-95B | MXFP4, NVFP4, ROCmFP4, ROCmFP5, Q8_0, Q4_K, Q5_K, Q6_K, Q4_0, Q4_1, Q5_0, Q5_1 | built-in MTP | yes | 0.26.6 |
| `hy_v4_flash` | Hy4.1-Flash | ROCmFP4 experts, Q8_0 dense matrices | DFlash2 (DFly2.1), lookup | no | 0.29.0 |

`qwen` stands for every architecture whose name starts with it and has no row of its own. Experts stored in another type
are turned into `Q8_0` while the file loads; `superroc recipe` names them.

## Weight types

"From the start" means that no release note names the type.

| Type | Number in the file | Bits a weight | Super Roc since | llama.cpp | ROCmFPX fork |
|---|---|---|---|---|---|
| F32 | 0 | 32 | 0.20.0 | yes | yes |
| F16 | 1 | 16 | 0.21.0 | yes | yes |
| Q4_0 | 2 | 4.5 | 0.20.0 | yes | yes |
| Q4_1 | 3 | 5 | 0.21.0 | yes | yes |
| Q5_0 | 6 | 5.5 | 0.21.0 | yes | yes |
| Q5_1 | 7 | 6 | from the start | yes | yes |
| Q8_0 | 8 | 8.5 | 0.20.0 | yes | yes |
| Q8_1 | 9 | 9 | 0.21.0 | yes | yes |
| Q2_K | 10 | 2.625 | from the start | yes | yes |
| Q3_K | 11 | 3.4375 | 0.23.0 | yes | yes |
| Q4_K | 12 | 4.5 | 0.20.3 | yes | yes |
| Q5_K | 13 | 5.5 | 0.20.3 | yes | yes |
| Q6_K | 14 | 6.5625 | 0.20.3 | yes | yes |
| Q8_K | 15 | 9.125 | from the start | yes | yes |
| IQ2_XXS | 16 | 2.0625 | from the start | yes | yes |
| IQ2_XS | 17 | 2.3125 | 0.29.0 | yes | yes |
| IQ3_XXS | 18 | 3.0625 | from the start | yes | yes |
| IQ1_S | 19 | 1.5625 | 0.29.0 | yes | yes |
| IQ4_NL | 20 | 4.5 | 0.27.0 | yes | yes |
| IQ3_S | 21 | 3.4375 | 0.27.0 | yes | yes |
| IQ2_S | 22 | 2.5625 | 0.29.0 | yes | yes |
| IQ4_XS | 23 | 4.25 | 0.27.0 | yes | yes |
| I32 | 26 | 32 | from the start | yes | yes |
| IQ1_M | 29 | 1.75 | 0.29.0 | yes | yes |
| BF16 | 30 | 16 | 0.20.0 | yes | yes |
| MXFP4 | 39 | 4.25 | 0.26.6 | yes | yes |
| NVFP4 | 40 | 4.5 | 0.27.0 | yes | yes |
| Q2_0 | 42 | 2.25 | 0.29.0 | yes | no |
| E4M3 | 43 | 8 | 0.29.0 | yes | no |
| Q4_0_ROCMFP4 | 100 | 4.5 | 0.20.0 | no | yes |
| Q4_0_ROCMFP4_FAST | 101 | 4.25 | 0.20.0 | no | yes |
| Q8_0_ROCMFPX | 103 | 8.25 | 0.20.2 | no | yes |
| Q4_0_ROCMFP4_STEPS2 | 130 | 4.5 | 0.27.0 | no | no |
| Q4_0_ROCMFP4_FAST_STEPS2 | 131 | 4.25 | 0.27.0 | no | no |
| Q4_0_ROCMFP4_STEPS3 | 132 | 4.5 | 0.27.0 | no | no |
| Q4_0_ROCMFP4_FAST_STEPS3 | 133 | 4.25 | 0.27.0 | no | no |
| Q4_0_ROCMFP4_STEPS4 | 134 | 4.5 | 0.27.1 | no | no |
| Q4_0_ROCMFP4_FAST_STEPS4 | 135 | 4.25 | 0.27.1 | no | no |
| Q4_0_ROCMFP4_FINE | 136 | 4.5 | 0.27.3 | no | no |
| Q5_0_ROCMFP5 | 141 | 5.25 | 0.27.2 | no | no |

A file uses one 4-bit step set: 100 and 101, or one of the pairs 130/131, 132/133 and 134/135. A file that mixes two is
refused at load with the name of the tensor. Type 103 is read as `Q8_0` without loss.

## Where this comes from

Weight types: `enum class GgmlType` in `src/core/gguf_reader.hpp` and the block sizes in `src/core/quant`. Families: the
function of each loader that accepts a type (`weights.cpp` in `src/models/*`). The llama.cpp and ROCmFPX columns compare
number and block layout in `ggml/include/ggml.h` at llama.cpp `2342220a6218` and ROCmFPX `fb08d7cdb670`, read on 2026-12-29.
`tools/docs/check_compatibility.py` fails when a type or a family of the source has no row here.
