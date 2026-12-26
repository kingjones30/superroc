# Inkling 2 Mini, ROCmFP4 A4H8X

> **Super Roc 0.26.6 in Lemonade on Strix Halo** (Ryzen AI Max+ 395, gfx1151, 128 GiB): prompt processing **2,427 tok/s** (ROCm 7.13 build) on 15,900- to 22,400-token
> prompts and generation **69.9 tok/s**, medians of three first-run requests (nothing from the prompt cache), with the DSpark
> drafter (7 draft tokens) and the full 1,048,576-token context. Earlier measurements below keep their own release and setup.

Inkling 2 Mini is a 26.4B mixture-of-experts model (about 3.4B active) with a looped core: a shared block of layers runs several times per token, and each pass has its own controller, norms and router. It reads images through its vision tower. This file is a ROCmFP4 quantization for Strix Halo: ROCmFP4 for the experts and attention projections, Q8_0 for the embedding and output head, F32 for the loop controllers and the router. The numbers below were measured with the code in this repository.

| | |
|---|---|
| Base model | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| License | apache-2.0 |
| Architecture | `inkling2_loop`, 26.4B total / 3.4B active, looped MoE with sliding-window and full attention, vision through `--mmproj` |

## Files

| File | Role | Size | Repository |
|---|---|---:|---|
| `Inkling-2-Mini-Q4_0-ROCmFP4-A4H8X.gguf` | model | 15.26 GB | [kingjones777/Inkling-2-Mini-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Inkling-2-Mini-ROCmFP4-GGUF) |
| `mmproj-F16.gguf` | vision projector | 639,348,160 bytes | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) |
| `dspark-Inkling-2-Mini-Q8_0_Old.gguf` | DSpark drafter (the 402 MB file) | 402,278,560 bytes | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) |
| `dflash2-inco-Q8_0.gguf` | DFlash2 drafter (0.22.5 and later) | 537,695,136 bytes | [the published Inkling 2 Mini DFlash2 drafter](https://huggingface.co/loom-fun/Inkling-2-Mini-inco-dflash2-GGUF) |

Model sha256 `a0e30fb56ca742a32413832316c53497676018ff4cd9e6463f365d4c0fee66e4`. Use release 0.22.6 or later: earlier
releases could compute part of a prompt wrongly when another program used the GPU at the same time. 0.22.6 changes no
figure on this page.

## Serve

The measured setup of release 0.22.7: the tuned recipe and a drafter. For the DSpark drafter, replace the last line with
`--speculative dspark --dspark-model /path/to/dspark-Inkling-2-Mini-Q8_0_Old.gguf -d 7`.

```sh
GPU_MAX_HW_QUEUES=2 superroc serve --host 127.0.0.1 --port 8080 llm --recipe tuned -m /path/to/Inkling-2-Mini-Q4_0-ROCmFP4-A4H8X.gguf \
  --served-model-name inkling-2-mini --context 65536 \
  -t 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 --chat-template-kwargs '{"reasoning_strength":"none"}' \
  --speculative dflash2 --dflash-model /path/to/dflash2-inco-Q8_0.gguf -d 7 --min-draft-tokens 1 --draft-policy fixed
```

Add `--mmproj /path/to/mmproj-F16.gguf` for image input; the 0.22.5 release checks passed the image check with the
tuned recipe and a drafter loaded.

- From 0.26.0 on the DFlash2 drafter drafts for sampled requests as well as greedy ones: each drafted token is accepted
  with the probability that keeps the model's own output distribution. The DSpark drafter drafts for greedy requests
  (temperature 0) only, as both drafters did before 0.26.0.
  Greedy replies are identical with either drafter and without one with the default switches and with `--recipe family`
  (15 of 15 greedy requests with each drafter in the 0.22.5 release checks).
- With `--recipe tuned` and a drafter, greedy replies can differ in wording from those without a drafter and from run to
  run. Once the context is longer than 1,024 tokens, a check pass of four or more tokens uses a faster attention kernel
  that adds the same numbers in another order, and the number of tokens checked at once follows the acceptance of earlier
  requests. `SUPERROC_INK_DATTN_V6_MPACK=0 SUPERROC_INK_DATTN_V6_WAVROW=0` restores equal replies and costs 2 to 3 % of
  the generation speed.
- Inkling 2 Mini accepts `--speculative dspark`, `--speculative dflash2` and the pair `--speculative dflash2+dspark`;
  any other drafter is refused at load
  (`inkling2_loop has no speculative decoding yet`). `--prompt-lookup` is accepted from 0.26.0 on, alone or with either
  drafter; releases before 0.26.0 refuse it.
- With the DFlash2 drafter a request checks as many of the seven drafted slots as pay for themselves: the drafter's
  confidence, how often it was right at that confidence, and the measured time of each further row decide. For sampled
  requests that confidence is read before a token is drawn, so the choice leaves the output distribution as it is.
  `SUPERROC_INK_DFLASH_WIDTH=table` keeps the older prices for greedy requests (sampled ones then check every slot),
  `SUPERROC_INK_DFLASH_WIDTH=fixed` checks every slot.
- A step finds its top tokens with a two-bit copy of the output head and computes only those with the real head, with the
  same replies. `SUPERROC_QWEN_SPLIT_HEAD=0` turns it off; requests that need every value take the whole head.
- This model normalizes its token table, and a DFlash2 drafter needs the same rows it was trained on. The start prints
  which ones it gets (`dflash loader token rows: ...`): the file's own copy of the norm, the model's norm when the file has
  none, or the raw table for files that also draft from the anchor row or tap layer 0. `SUPERROC_DFLASH_TOKEN_ROWS=raw` or
  `=target` overrules this for a file that breaks the rule. The choice changes the speed, not the replies.
- With `--recipe tuned`, release 0.22.5 changed rounding in the prompt pass, so replies can differ from 0.22.4
  (perplexity ratio 0.9997 and 1.0004 on two 4K test texts).
- `GPU_MAX_HW_QUEUES=2` is the value `serve llm` sets by itself ([queue budget](../../SERVER.md#hardware-compute-queues)); the measured command
  sets it explicitly, which keeps it there.

Before the tuned recipe existed (release 0.21.2), the serve command set each switch by hand. It is kept here because the
0.21.2 figures below were measured with it:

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

It is not the same as `--recipe tuned`: the tuned recipe also sets `SUPERROC_INK_ATTN_T`, `SUPERROC_INK_MOE_DOWN16`,
`SUPERROC_INK_DSPARK_SHORTLIST`, `SUPERROC_INK_ROWS2=13` and `SUPERROC_DSPARK_WIDTH=value`, and does not set
`SUPERROC_DSPARK_GOVERN` (the `value` width rule makes its own decision when to pause drafting).

## Measured on Super Roc

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. One request at a time, temperature 0, cold prompt cache.

Release 0.26.0 (2026-12-16): `--recipe tuned`, reasoning strength `none`, the DFlash2 drafter with `-d 7 --draft-policy
fixed --prompt-lookup`, and `SUPERROC_DFLASH_SHORTLIST=2 SUPERROC_DFLASH_ATTN_ROWS=1 SUPERROC_INK_KV8_FULL=1`; 256 generated
tokens, greedy. Release 0.25.0 ran the same drafter at the same settings without the three switches and prompt lookup:

| prompt tokens | 0.25.0: prompt | generation | 0.26.0: prompt | generation |
|---:|---:|---:|---:|---:|
| 1,615 | 1,651.2 tok/s | 55.3 tok/s | 1,879.5 tok/s | 55.5 tok/s |
| 14,255 | 1,992.2 tok/s | 44.1 tok/s | 1,985.6 tok/s | 45.8 tok/s |
| 28,640 | 1,908.2 tok/s | 39.3 tok/s | 1,908.4 tok/s | 42.4 tok/s |
| six coding prompts, mean (range) | | 66.3 tok/s (60.6-72.6) | | 68.7 tok/s (63.1-75.8) |

The 1,615-token prompt was each server's first long request: 0.26.0 warms up the drafted path before the port opens. With the
DSpark drafter release 0.25.0 ran these prompts at 1,892.5 / 2,042.3 / 1,937.5 tok/s and generated 46.2 / 41.9 / 39.6 tok/s, 59.6 on
code.

Requests at temperature 1.0 (120 short replies per setup, the drafter without the three switches): 58.8 tok/s with the DFlash2
drafter, 46.7 without; reply lengths did not differ.

Six greedy replies were identical in the 0.25.0 DSpark run and the 0.26.0 run. Tool calls were right in 6 of 8 cases in both.

Release 0.22.7 (2026-12-07), the first serve command (`--recipe tuned`, reasoning strength `none`), greedy. Generation
tok/s, mean of 3 runs per request:

| Prompts | No drafter | DSpark | DFlash2 |
|---|---:|---:|---:|
| nine short prompts, 25 to 32 tokens, up to 512 generated (mean over the nine) | 46.8 | 56.4 | 63.6 |
| summary, prose and code requests on 2,153 to 2,182 tokens, 256 generated | 43.8 | 51.6 | 52.7 |
| the same three on 9,670 to 9,699 tokens, 256 generated | 42.0 | 47.5 | 48.7 |

Prompt processing with the DSpark drafter loaded, one request per size, mean of 2: 1,997.4 tok/s at 2,166 tokens,
2,016.9 at 9,683 and 1,804.7 at 38,543 (release 0.22.6 in alternating runs on the same requests: 1,911.6, 1,900.8 and
1,708.5).

Release 0.21.2 (2026-12-01), the second serve command, the template's default reasoning strength:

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

## Switches

The Inkling 2 family's built-in switches ([Model recipes](../../recipes.md)) change speed only and are on by default for
this file's storage layout: `SUPERROC_INK_CTRL_ONEREAD`, `SUPERROC_INK_DATTN_COMBINE_WIDE`, `SUPERROC_INK_DATTN_SWZ`,
`SUPERROC_INK_DEAD_F32`, `SUPERROC_INK_DECODE_KFAST`, `SUPERROC_INK_LOOP_FUSE`, `SUPERROC_INK_LOOP_FUSE2`,
`SUPERROC_INK_MOE_DOWN_REG`, `SUPERROC_INK_MOE_F16_TR=128`, `SUPERROC_INK_MOE_GATE256`, `SUPERROC_INK_MOE_PLAN`,
`SUPERROC_INK_PF_PROLOGUE_WAVE`, `SUPERROC_INK_PREFILL_CHUNK=4096`, `SUPERROC_INK_QFOLD_ATTN`, `SUPERROC_INK_QFOLD_MOE`,
`SUPERROC_INK_QFOLD_USE` and `SUPERROC_INK_VATTN_SHARED`. Set one to `0` to turn it off. `SUPERROC_INK_CTRL_ONEREAD` acts
only with the tuned `SUPERROC_INK_CTRL_MMA`, and `SUPERROC_INK_MOE_GATE256` only with the tuned
`SUPERROC_INK_MOE_SITU_FUSED`.

`--recipe tuned` adds the switches that move logits inside the family's quality gate (`SUPERROC_INK_ATTN_FASTEDGE`,
`SUPERROC_INK_ATTN_T`, `SUPERROC_INK_MOE_DOWN16`, `SUPERROC_INK_CTRL_MMA`, `SUPERROC_INK_DATTN_QKPAR`,
`SUPERROC_INK_MOE_SITU_FUSED`, `SUPERROC_INK_ROWS2=13`) and the drafting policy: `SUPERROC_INK_DSPARK_RESUME`,
`SUPERROC_INK_DSPARK_SHORTLIST`, `SUPERROC_DSPARK_P_MIN=0.8`, `SUPERROC_DSPARK_PRIME_BATCH=2`, `SUPERROC_DSPARK_RING` and
`SUPERROC_DSPARK_WIDTH=value` (the draft width is chosen by expected gain per round, learned per request, and drafting
pauses while recent gains are low).

## Notes

- The chat template is embedded. The reasoning strength is one of `none`, `minimal`, `low`, `medium`, `high` (the default), `xhigh` and `max`, or a number from 0.0 to 0.99; `--chat-template-kwargs '{"reasoning_strength":"none"}'` sets the server default. At `none` (also `0`, `"reasoning_effort": "none"` and `"enable_thinking": false`) the reply holds no thinking: the model would still think at this level, so the engine closes the thought it opens and lets no other open; tool calls keep working. Let such a request show its working when the question needs steps: on 25 school math questions (greedy, one run) it had 23 right when it could, and 6 right when only the final number was allowed, where thinking at the lowest level had 22 and 25. `reasoning_budget_tokens` limits thinking instead of removing it.
- Follow-up turns: `SUPERROC_INK_DSPARK_RESUME=1` (part of the tuned recipe) keeps the drafter running after a prompt-cache restore; on a two-turn chat the second turn's generation went from 44.9 to 51.7 tok/s with the same text.
- Image input with the drafter loaded needs 0.21.2 or later. Earlier releases read images correctly only without `--speculative`.
- The DSpark drafter of this model runs under `superroc serve` only: `superroc prompt --speculative dspark` stops with
  `Unknown speculative backend: dspark`.
