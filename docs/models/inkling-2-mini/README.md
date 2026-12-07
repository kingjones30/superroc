# Inkling 2 Mini, ROCmFP4 A4H8X

Inkling 2 Mini is a 26.4B mixture-of-experts model (about 3.4B active) with a looped core: a shared block of layers runs several times per token, and each pass has its own controller, norms and router. It reads images through its vision tower. This file is a ROCmFP4 quantization for Strix Halo: ROCmFP4 for the experts and attention projections, Q8_0 for the embedding and output head, F32 for the loop controllers and the router. The numbers below were measured with the code in this repository.

| | |
|---|---|
| Base model | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| License | apache-2.0 |
| Architecture | `inkling2_loop`, 26.4B total / 3.4B active, looped MoE with sliding-window and full attention, vision through `--mmproj` |

## Files

| File | Role | Repository |
|---|---|---|
| `Inkling-2-Mini-Q4_0-ROCmFP4-A4H8X.gguf` | model | [kingjones777/Inkling-2-Mini-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Inkling-2-Mini-ROCmFP4-GGUF) |
| `mmproj-F16.gguf` | vision projector | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) |
| `dspark-Inkling-2-Mini-Q8_0_Old.gguf` | DSpark drafter (the 402 MB file) | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) |
| `dflash2-inco-Q8_0.gguf` | DFlash2 drafter (0.22.5 and later) | [loom-fun/Inkling-2-Mini-inco-dflash2-GGUF](https://huggingface.co/loom-fun/Inkling-2-Mini-inco-dflash2-GGUF) |

## Serve

```sh
SUPERROC_INK_CTRL_MMA=1 SUPERROC_INK_ATTN_FASTEDGE=1 SUPERROC_INK_DATTN_QKPAR=1 SUPERROC_INK_MOE_SITU_FUSED=1 \
SUPERROC_INK_DATTN_COMBINE_WIDE=1 SUPERROC_INK_LOOP_FUSE=1 SUPERROC_INK_QFOLD_USE=1 SUPERROC_INK_QFOLD_MOE=1 \
SUPERROC_INK_QFOLD_ATTN=1 SUPERROC_INK_DATTN_SWZ=1 SUPERROC_INK_DECODE_KFAST=1 SUPERROC_INK_PREFILL_CHUNK=4096 \
SUPERROC_INK_DSPARK_RESUME=1 SUPERROC_INK_MOE_F16_TR=128 \
SUPERROC_DSPARK_P_MIN=0.8 SUPERROC_DSPARK_RING=1 SUPERROC_DSPARK_GOVERN=1.0:64 SUPERROC_DSPARK_PRIME_BATCH=2 \
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Inkling-2-Mini-Q4_0-ROCmFP4-A4H8X.gguf \
  --mmproj /path/to/mmproj-F16.gguf --served-model-name inkling-2-mini --context 32768 \
  --speculative dspark --dspark-model /path/to/dspark-Inkling-2-Mini-Q8_0_Old.gguf -d 7
```

The DSpark drafter drafts for greedy requests (temperature 0). Sampled requests run the plain decode step.

With release 0.22.5, the measured setup: the tuned recipe in place of the switches above, and either drafter
(replace the last line with `--speculative dspark --dspark-model /path/to/dspark-Inkling-2-Mini-Q8_0_Old.gguf -d 7` for
DSpark):

```sh
GPU_MAX_HW_QUEUES=2 superroc serve --host 127.0.0.1 --port 8080 llm --recipe tuned -m /path/to/Inkling-2-Mini-Q4_0-ROCmFP4-A4H8X.gguf \
  --served-model-name inkling-2-mini --context 65536 \
  -t 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 --chat-template-kwargs '{"reasoning_strength":"none"}' \
  --speculative dflash2 --dflash-model /path/to/dflash2-inco-Q8_0.gguf -d 7 --min-draft-tokens 1 --draft-policy fixed
```

Add `--mmproj /path/to/mmproj-F16.gguf` for image input; the 0.22.5 release checks passed the image check with the
tuned recipe and a drafter loaded. Greedy replies are identical with either drafter and without one; sampled requests run
without drafting. `--prompt-lookup` is refused at load for this model.

## Measured on Super Roc

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. One request at a time, temperature 0, cold prompt cache.

Release 0.22.5 (2026-12-06), the second serve command (`--recipe tuned`, reasoning strength `none`), greedy. Generation
tok/s, mean of 3 runs per request:

| Prompts | No drafter | DSpark | DFlash2 |
|---|---:|---:|---:|
| nine short prompts, 25 to 32 tokens, up to 512 generated (mean over the nine) | 46.8 | 56.0 | 62.7 |
| summary, prose and code requests on 2,153 to 2,182 tokens, 256 generated | 43.8 | 51.2 | 52.2 |
| the same three on 9,670 to 9,699 tokens, 256 generated | 41.8 | 47.3 | 48.2 |

Prompt processing with the DSpark drafter loaded, one request per size, mean of 2: 1,878.5 tok/s at 2,166 tokens,
1,863.6 at 9,683 and 1,638.5 at 38,543.

Release 0.21.2 (2026-12-01), the first serve command, the template's default reasoning strength:

| Measurement | Result |
|---|---:|
| Prompt processing, 1,617-token prompt | 1,592.2 tok/s |
| Generation after that prompt (256 tokens) | 42.0 tok/s |
| Prompt processing, 14,257-token prompt | 1,674.7 tok/s |
| Generation after that prompt (256 tokens) | 38.7 tok/s |
| Prompt processing, 28,642-token prompt | 1,599.2 tok/s |
| Generation after that prompt (256 tokens) | 36.1 tok/s |
| Code generation, 6 prompts, 256 tokens each, mean (range) | 49.2 tok/s (47.2-53.1) |
| Drafted tokens accepted on those prompts | 462 of 596 (78 %) |
| Tool calls correct, tool_choice required / auto | 6/7 / 6/7 |

## Quality

| check | this file (Super Roc) | BF16 (llama.cpp) | UD-Q4_K_XL (llama.cpp) |
|---|---:|---:|---:|
| perplexity, the same 8 × 512-token chunks of English text, positions 256-510 scored | 7.745 | 7.654 | 7.662 |

## Notes

- The chat template is embedded. The reasoning strength is one of `none`, `minimal`, `low`, `medium`, `high` (the default), `xhigh` and `max`, or a number from 0.0 to 0.99; `--chat-template-kwargs '{"reasoning_strength":"none"}'` sets the server default.
- Every `SUPERROC_*` switch in the serve command is opt-in; the command above is the measured setup.
- Follow-up turns: `SUPERROC_INK_DSPARK_RESUME=1` (in the command above) keeps the drafter running after a prompt-cache restore; on a two-turn chat the second turn's generation went from 44.9 to 51.7 tok/s with the same text.
- Image input with the drafter loaded needs 0.21.2 or later. Earlier releases read images correctly only without `--speculative`.
