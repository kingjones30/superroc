# Cyber-Tiel-Coder-35B-A3B (MTP), ROCmFP4 STRIX_LEAN with an 8-bit MTP head

Cyber-Tiel-Coder-35B-A3B is a 40-layer `qwen35moe` mixture-of-experts coding model (35B total / 3B active, 256 routed experts with 8 active). This card serves it as a single ROCmFP4 `STRIX_LEAN` file whose embedded MTP block (`blk.40`) is stored at 8-bit (`Q8_0`) precision, so the model drafts for itself. No separate draft file is needed.

| | |
|---|---|
| Source GGUF (MTP + chat template) | [peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP) (revision `04b28a94b55965c0124c87c4096e141017116338`, `Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q8_K_XL.gguf`) |
| Base model | [huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated](https://huggingface.co/huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated), derived from [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) |
| License | MIT |
| Architecture | `qwen35moe`, 35B total / 3B active |

## Files

| File | Role | Size | SHA-256 | Repository |
|---|---|---:|---|---|
| `Cyber-Tiel-Coder-35B-A3B-MTP-Q4_0_ROCMFP4_STRIX_LEAN.gguf` | model with embedded MTP (8-bit block) | 18.29 GiB (19,643,376,160 B) | `edbf14d8d105742c6fb05691b22876a7b386ae8a31798aa9a28743834af8d702` | [kingjones777/Cyber-Tiel-Coder-35B-A3B-MTP-ROCmFP4-STRIX_LEAN-GGUF](https://huggingface.co/kingjones777/Cyber-Tiel-Coder-35B-A3B-MTP-ROCmFP4-STRIX_LEAN-GGUF) |
| `mmproj-BF16.gguf` | vision projector (optional) | 0.84 GiB (902,822,016 B) | `d9ce31026d1cb1f3f8d5152e2e2a014d9d2b302b6c93a7dc07bb0a0487f52837` | same repository |

## Serve

```sh
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Cyber-Tiel-Coder-35B-A3B-MTP-Q4_0_ROCMFP4_STRIX_LEAN.gguf --served-model-name cyber-tiel-coder --context 131072 --think off --speculative mtp -d 2 --min-draft-tokens 1 --prompt-lookup
```

Without a drafter:

```sh
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Cyber-Tiel-Coder-35B-A3B-MTP-Q4_0_ROCMFP4_STRIX_LEAN.gguf --served-model-name cyber-tiel-coder --context 131072 --think off --speculative off
```

## Measured on Super Roc

AMD Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`), 128 GB, ROCm 7.2.4. Release `0.22.8`, measured 2026-12-13. One request at a time, temperature 0, cold prompt cache, drafter as listed in each column.

| Measurement | Drafter on (`-d 2`) | Drafter on (`-d 3`) | No drafter (`--speculative off`) |
|---|---:|---:|---:|
| Prompt processing, 1,566-token prompt | 1,750.5 tok/s | 1,761.6 tok/s | 1,751.4 tok/s |
| Generation after that prompt (195 tokens) | 91.6 tok/s | 88.4 tok/s | 75.8 tok/s |
| Prompt processing, 13,384-token prompt | 1,815.5 tok/s | 1,836.7 tok/s | 1,860.5 tok/s |
| Generation after that prompt (199 tokens) | 75.5 tok/s | 80.2 tok/s | 68.5 tok/s |
| Prompt processing, 26,821-token prompt | 1,769.5 tok/s | 1,773.4 tok/s | 1,779.9 tok/s |
| Generation after that prompt (228 tokens) | 79.5 tok/s | 78.8 tok/s | 63.1 tok/s |
| Code generation, 6 prompts, up to 256 tokens each, mean (range) | 119.6 tok/s (117.0-122.6) | 119.5 tok/s (115.9-125.2) | 75.7 tok/s (75.6-75.7) |
| Drafted tokens accepted on those prompts | 934/1167 (80.0 %) | 1007/1455 (69.2 %) | no drafter |
| Tool calls correct, `tool_choice` required / auto | 7/7 / 7/7 | 7/7 / 7/7 | 7/7 / 7/7 |

On twelve test prompts at temperature 0 (6 code, 3 prose, 3 short) the replies with `--speculative mtp -d 2 --min-draft-tokens 1 --prompt-lookup` are byte-identical to the replies with `--speculative off`. Two-turn prompt-cache reuse measured 1,090 of 1,115 tokens (97.8 %).

## Quality

Perplexity on `long6k` (`n_ctx` 4096, 4,094 scored tokens, `add_bos=0`) on the Super Roc 0.22.8-line `qwen35_ppl` tool: **8.28668** (argmax hits 2,384/4,094) for this 4.42 BPW `STRIX_LEAN` file against **8.21256** (argmax hits 2,376/4,094) for the `Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q8_K_XL.gguf` source (with its 9 BF16 expert tensors mapped to `Q8_0` via tensor overlay for the 8-bit MoE kernel): +0.07412 (+0.90 %).

## Notes

- Built with `superroc-quant 0.9.1` (`STRIX_LEAN`, no imatrix, `output.weight` at `Q6_K`, `token_embd.weight` at `Q5_K`, and all ten MTP-block weight matrices plus `blk.40.nextn.eh_proj.weight` at `Q8_0`).
- `-d 2` is the recommended draft depth: it matches or leads `-d 3` on 1.5K decode, 26K decode and code generation while keeping draft acceptance at 80.0 % vs 69.2 %.
- Image input: add `--mmproj /path/to/mmproj-BF16.gguf` (same repository). The image check (cold, cached repeat, warm text+image, multi-turn follow-up, system+image, sampled) passed on release `0.22.8` with the `-d 2` drafter loaded.
- This checkpoint is derived from an abliterated model; review the upstream usage warnings on the source repository and sandbox autonomous code execution.
