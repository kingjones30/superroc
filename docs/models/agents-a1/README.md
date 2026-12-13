# Agents-A1 Abliterated, ROCmFP4 STRIX_LEAN with an 8-bit MTP head

Agents-A1 is a 40-layer Qwen3.5-35B-A3B mixture-of-experts model. This card serves the abliterated checkpoint as a single ROCmFP4 STRIX_LEAN file whose grafted MTP block is stored at 8-bit precision, so the model drafts for itself. No separate draft file is needed.

| | |
|---|---|
| Base model | [InternScience/Agents-A1](https://huggingface.co/InternScience/Agents-A1); abliterated checkpoint [huihui-ai/Huihui-Agents-A1-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Agents-A1-abliterated-GGUF); MTP block from [SC117/Agents-A1-Uncensored-MTP-APEX-GGUF](https://huggingface.co/SC117/Agents-A1-Uncensored-MTP-APEX-GGUF) |
| License | apache-2.0 |
| Architecture | `qwen35moe`, 35B total / 3B active |

## Files

| File | Role | Repository |
|---|---|---|
| `Agents-A1-Uncensored-MTPq8-Q4_0_ROCMFP4_STRIX_LEAN.gguf` | model with embedded MTP (8-bit block) | [kingjones777/Agents-A1-Abliterated-MTP-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Agents-A1-Abliterated-MTP-ROCmFP4-GGUF) |
| `Agents-A1-Uncensored-MTP-Q4_0_ROCMFP4_STRIX_LEAN.gguf` | the earlier file: the same weights with the MTP block at 4 bits; serves without a drafter | same repository |

## Serve

```sh
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Agents-A1-Uncensored-MTPq8-Q4_0_ROCMFP4_STRIX_LEAN.gguf --served-model-name agents-a1 --context 131072 --think off --speculative mtp -d 2 --min-draft-tokens 1 --prompt-lookup
```

The earlier file, without a drafter:

```sh
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Agents-A1-Uncensored-MTP-Q4_0_ROCMFP4_STRIX_LEAN.gguf --served-model-name agents-a1 --context 131072 --think off
```

## Measured on Super Roc

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. Release 0.22.8, measured 2026-12-13. One request at a time, temperature 0, cold prompt cache, drafter as in the serve command.

| Measurement | MTPq8 file, drafter on | Earlier file, no drafter |
|---|---:|---:|
| Prompt processing, 1566-token prompt | 1703.8 tok/s | 1808.1 tok/s |
| Generation after that prompt (up to 256 tokens) | 86.7 tok/s | 75.9 tok/s |
| Code generation, 6 prompts, up to 256 tokens each, mean (range) | 123.5 tok/s (121.5-125.9) | 75.6 tok/s (75.6-75.6) |
| Drafted tokens accepted on those prompts | 954/1141 | no drafter |
| Tool calls correct, tool_choice required / auto | 7/7 / 7/7 | 7/7 / 7/7 |

On twelve test prompts at temperature 0 the replies with the drafter are identical to the replies without it.

### The same file on llama.cpp

| Measurement | llama.cpp (ROCmFPX build) | Super Roc 0.22.8 | Difference |
|---|---:|---:|---:|
| Prompt processing, 2,048 tokens | 1,319.63 tok/s | 1,971.22 tok/s | +49 % |
| Prompt processing, 8,192 tokens | 1,180.51 tok/s | 2,032.97 tok/s | +72 % |
| Generation, 256 tokens | 63.25 tok/s | 75.84 tok/s | +20 % |

The earlier STRIX_LEAN file on both engines, the same machine, no drafter on either side. Each engine's own benchmark program (`llama-bench -p 2048,8192 -n 256 -r 3 -ngl 999` and `superroc bench -p 2048,8192 -n 256 -r 3`), mean of three runs, 2026-12-13.

## Quality

Perplexity on long6k (n_ctx 4096): 8.08751 on Super Roc against 8.1080 ± 0.36500 on llama.cpp (ROCmFPX build) of the same file. The MTPq8 file differs from that file only in the ten tensors of the MTP block, which a perplexity run does not use; its other 743 tensors are byte-identical.

## Notes

- The MTP block is embedded in the model file with its weights at Q8_0. This release drafts only with an 8-bit block, so the earlier file (block at 4 bits) is served without a drafter.
- The drafter pays most on code. The measured numbers use temperature 0.
- With thinking on, the model returns an empty answer on most non-code prompts; the serve flags disable thinking.
- Image input: add `--mmproj /path/to/mmproj-Agents-A1-Abliterated-BF16.gguf` (same repository). The image check passed on release 0.22.8 with the drafter loaded.
