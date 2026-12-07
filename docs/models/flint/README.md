# Flint 40B-A2.5B and Flint 1.1, ROCmFP4 COHERENT-PAS

Flint is a 40B mixture-of-experts coding-agent model (about 2.5B active) with 256 experts and a sliding-window attention stack. These files are ROCmFP4 COHERENT-PAS quantizations for Strix Halo with embedding, output, all attention, layers 0-1 and shared experts at 8-bit. Flint 1.1 ([RecursiveSI/flint-v1.1](https://huggingface.co/RecursiveSI/flint-v1.1)) has the same architecture and pretrained base, newly post-trained, and is built with the same recipe. The numbers below were measured with the code in this repository.

| | |
|---|---|
| Base model | [RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint) |
| License | apache-2.0 |
| Architecture | `flint`, 39.8B total / 2.5B active, 49 layers (14 full-attention without positional encoding, 35 sliding-window of 513 tokens) |

## Files

| File | Role | Repository |
|---|---|---|
| `Flint-40B-A2.5B-Q4_0-ROCmFP4-COHERENT-PAS.gguf` | model | [kingjones777/Flint-40B-A2.5B-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Flint-40B-A2.5B-ROCmFP4-GGUF) |
| `Flint-1.1-40B-A2.5B-Q4_0-ROCmFP4-COHERENT-PAS.gguf` | model (Flint 1.1) | [kingjones777/Flint-1.1-40B-A2.5B-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Flint-1.1-40B-A2.5B-ROCmFP4-GGUF) |
| `Flint-DFlash2-Q8_0.gguf` | DFlash2 drafter for both files (0.22.5 and later) | [incoai/Flint-DFlash2-GGUF](https://huggingface.co/incoai/Flint-DFlash2-GGUF) |

## Serve

```sh
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Flint-40B-A2.5B-Q4_0-ROCmFP4-COHERENT-PAS.gguf --served-model-name flint --context 32768
```

With release 0.22.5, the measured setup: the tuned recipe, and the DFlash2 drafter with prompt lookup (the same command
serves the Flint 1.1 file):

```sh
GPU_MAX_HW_QUEUES=2 superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Flint-40B-A2.5B-Q4_0-ROCmFP4-COHERENT-PAS.gguf --served-model-name flint --context 65536 \
  --recipe tuned --speculative dflash2 --dflash-model /path/to/Flint-DFlash2-Q8_0.gguf --draft-policy fixed -d 3 --prompt-lookup
```

Use the drafter with `--recipe tuned`: without it the drafter is slower than plain serving after a 32K prompt.
`SUPERROC_DRAFT_CONTEXT_LIMIT=N` stops drafting from position N. Greedy replies are identical with and without the drafter.

## Measured on Super Roc

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. One request at a time, temperature 0, cold prompt cache.

Release 0.22.5 (2026-12-06), `--recipe tuned`, a summary, a prose and a code request per size, 256 generated tokens, 2
runs each, per-size means; prompt rates without the drafter (3 to 8 % lower with it loaded). DFlash2 as in the second
serve command.

| prompt tokens | Flint 1.1: prompt processing | generation | generation, DFlash2 | Flint: prompt processing | generation | generation, DFlash2 |
|---:|---:|---:|---:|---:|---:|---:|
| 832 to 857 | 2,567 tok/s | 70.6 tok/s | 83.1 tok/s | 2,554 tok/s | 69.9 tok/s | 79.9 tok/s |
| 1,859 to 1,884 | 2,834 tok/s | 70.0 tok/s | 81.8 tok/s | 2,821 tok/s | 69.3 tok/s | 75.0 tok/s |
| 8,213 to 8,238 | 2,676 tok/s | 64.5 tok/s | 64.1 tok/s | 2,674 tok/s | 63.9 tok/s | 67.3 tok/s |
| 32,601 to 32,626 | 1,584 tok/s | 51.4 tok/s | 60.1 tok/s | 1,584 tok/s | 51.1 tok/s | 57.2 tok/s |

The drafter's prompt rates and the same requests without the tuned recipe: [BENCHMARKS.md](../../BENCHMARKS.md#flint-11-and-flint-release-0225).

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

## Notes

- The chat template is embedded; stop on all four stop tokens (end-of-text, user, observation, developer) because the single end-of-text id alone is not enough.
- Constrain tool calls with a grammar limited to the request's tool names and argument keys; unconstrained calls can invent argument names.
- Sampling at temperature 1.0, top-p 0.95, top-k 20 is recommended; set a sensible output limit because a single turn can run to the 8192-token cap.
- The model opens its own reasoning block when it decides to reason.
- Optional decode fusions: `SUPERROC_FLINT_FUSE_QKROPE=1 SUPERROC_FLINT_FUSE_ROUTER=1 SUPERROC_FLINT_FUSE_QUANT=1 SUPERROC_FLINT_FUSE_RESADD=1` keep the outputs byte-identical and raised decode from 69.1 to 72.6 tok/s after a 1.5K-token prompt.
- `SUPERROC_FLINT_ATTN_SWAWIN=1` adds a sliding-window attention kernel with byte-identical outputs: decode 72.9 to 74.1 tok/s after a 1.5K-token prompt.
