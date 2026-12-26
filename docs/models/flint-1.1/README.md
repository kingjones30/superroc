# Flint 1.1 40B-A2.5B, ROCmFP4 COHERENT-PAS

> **Super Roc 0.26.6 on Strix Halo** (Ryzen AI Max+ 395, gfx1151, 128 GiB): Flint 1.1 prompt processing **3,318 tok/s** on a 2,020-token prompt
> (median of 3, Flint DFlash2 drafter and `--recipe tuned`) and generation **106.1 tok/s** in Lemonade (median of three first-run
> requests, nothing from the prompt cache). Flint 1.1 Uncensored: 3,272 tok/s and 100.2 tok/s the same ways. Earlier measurements
> below keep their own release and setup.

Flint 1.1 is a 39.8B mixture-of-experts coding-agent model (about 2.5B active). It has the same architecture and
pretrained base as Flint and is newly post-trained. This file is a ROCmFP4 quantization for Strix Halo, built with the same
COHERENT-PAS recipe as the [Flint 1.0 file](../flint/README.md): experts in ROCmFP4, embedding, output, all attention,
layers 0-1 and the shared experts at 8-bit. The numbers below were measured with the code in this repository.

| | |
|---|---|
| Base model | [RecursiveSI/flint-v1.1](https://huggingface.co/RecursiveSI/flint-v1.1), revision `db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469` |
| License | apache-2.0 |
| Architecture | `flint`, 39.8B total / 2.5B active, 49 layers (14 full-attention without positional encoding, 35 sliding-window of 513 tokens with RoPE, attention sinks on every layer), 256-expert sigmoid-routed MoE with an ungated shared expert |

## Files

| File | Role | Size | Repository |
|---|---|---:|---|
| `Flint-1.1-40B-A2.5B-Q4_0-ROCmFP4-COHERENT-PAS.gguf` | model | 23.43 GB | [kingjones777/Flint-1.1-40B-A2.5B-ROCmFP4-GGUF](https://huggingface.co/kingjones777/Flint-1.1-40B-A2.5B-ROCmFP4-GGUF) |
| `Flint-DFlash2-Q8_0.gguf` | DFlash2 drafter (0.22.5 and later) | 433,467,072 bytes | [the published Flint DFlash2 drafter](https://huggingface.co/incoai/Flint-DFlash2-GGUF) |

Model sha256 `3312e974c20a5dfd43963ac40866db41e2ed50314f70808c1972ac5d940c87b1`. The GGUF header is the same as Flint 1.0's:
same tensors, shapes, tokenizer and chat template. The file uses ROCmFP4 tensor types and the `flint` architecture, so it
needs Super Roc.

Use release 0.22.6 or later: earlier releases could compute part of a prompt wrongly with `--recipe tuned` when another
program used the GPU at the same time. 0.22.6 changes no figure on this page.

## Serve

The measured setup of release 0.22.7: the tuned recipe, and the DFlash2 drafter with prompt lookup.

```sh
GPU_MAX_HW_QUEUES=2 superroc serve --host 127.0.0.1 --port 8080 llm \
  -m /path/to/Flint-1.1-40B-A2.5B-Q4_0-ROCmFP4-COHERENT-PAS.gguf --served-model-name flint-1.1 --context 65536 \
  --recipe tuned --speculative dflash2 --dflash-model /path/to/Flint-DFlash2-Q8_0.gguf --draft-policy fixed -d 3 --prompt-lookup
```

- Leave out the `--speculative ...` options to serve without the drafter. Every drafted token is checked against the
  model's own next token: greedy replies are identical to plain serving (12 of 12 requests).
- Use the drafter with `--recipe tuned`: without it the drafter is slower than plain serving after a 32K prompt (second
  table below). `SUPERROC_DRAFT_CONTEXT_LIMIT=N` stops drafting from position N.
- Flint accepts only `--speculative dflash2`; any other drafter is refused at load (`flint supports only --speculative
  dflash2 (--dflash-model); it has no MTP head`). It has no vision input: `--mmproj` is refused at load.
- `GPU_MAX_HW_QUEUES=2` is the value `serve llm` sets by itself ([queue budget](../../SERVER.md#hardware-compute-queues)); the measured command
  sets it explicitly, which keeps it there.

## Measured on Super Roc

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. One request at a time, temperature 0, cold prompt cache.

Release 0.22.7 (2026-12-07), the release checks, the command above (*DFlash2* = the drafter with `--prompt-lookup`). A
summary, a prose and a code request per size, 256 generated tokens, 2 runs each, per-size means. All rates in tok/s.

| prompt tokens | prompt, no drafter | prompt, DFlash2 | generation, no drafter | generation, DFlash2 |
|---:|---:|---:|---:|---:|
| 832 to 857 | 2,549 | 2,480 | 70.5 | 83.3 |
| 1,859 to 1,884 | 2,825 | 2,723 | 69.9 | 81.3 |
| 8,213 to 8,238 | 2,661 | 2,444 | 64.4 | 63.5 |
| 32,601 to 32,626 | 1,570 | 1,470 | 51.5 | 60.0 |

With the drafter, single requests range from 8.7 % slower (the summary after 8K) to 36.0 % faster (the summary after 2K).

The same requests with the default recipe (no `--recipe tuned`, `--context 40960`), generation tok/s without / with the
drafter (release 0.22.5, 2026-12-06; not re-measured on 0.22.7):

| 832 to 857 | 1,859 to 1,884 | 8,213 to 8,238 | 32,601 to 32,626 |
|---:|---:|---:|---:|
| 66.4 / 72.5 | 64.4 / 68.1 | 53.7 / 50.2 | 35.5 / 30.4 |

Release 0.22.0 (2026-12-04), `--recipe tuned`, through the HTTP server (`/v1/completions`, one warm-up, then the timed prompt
and 128 greedy tokens, 2 runs each):

| prompt tokens | prompt processing | generation |
|---:|---:|---:|
| 425 | 2,080 / 2,088 tok/s | 65.1 / 64.4 tok/s |
| 3,859 | 3,267 / 3,266 tok/s | 62.0 / 62.0 tok/s |
| 15,969 | 2,676 / 2,667 tok/s | 50.7 / 50.7 tok/s |

`superroc bench -m FILE -p 512,4096 -n 128` (0.22.0): pp512 2,478, pp4096 3,313, tg128 69.6 tok/s. A follow-up turn on a
3,028-token conversation reused 3,028 of 3,079 prompt tokens (98 %).

## Quality

Reference: a float32 PyTorch implementation of the authors' model code, run on the BF16 weights. Teacher-forced agreement is
the share of positions where this file's argmax equals the reference's greedy token (engine with `--recipe tuned`).

| check | this file (token by token / one prompt pass) |
|---|---:|
| Python continuation, `def fibonacci(n):` (48 tokens) | 43/48 / 43/48 |
| chat answer with reasoning (160 tokens) | 146/160 / 149/160 |
| prose continuation, `The capital of France is` (48 tokens) | 31/48 / 33/48 |

Perplexity on a long mixed technical text (2 × 1024-token windows, second half of each window scored, no BOS): this file
410.97 (token by token) / 410.94 (one prompt pass), BF16 reference 442.25. Flint 1.1 is a chat and agent model and reads
raw prose with a high perplexity at every precision; through the chat template the answers are normal. A lighter variant
(attention of layers 2-48 at 4-bit) decoded 9-13 % faster but agreed with the reference on fewer positions in every check
(40/48, 130/160, 27/48) and was not kept.

## Notes

- The authors recommend temperature 1.0, top-p 0.95, top-k 20 and an output budget of at least 32,768 tokens. Flint 1.1
  reasons longer than Flint 1.0: at temperature 0 a four-line poem request had not finished its reasoning after 3,000
  tokens.
- The chat template is embedded. Roles `<|system|>`, `<|developer|>`, `<|user|>`, `<|assistant|>`, `<|observation|>`; the
  model opens its reasoning block itself when it decides to reason.
- Stop on all four stop tokens: `<|end_of_text|>` (150001), `<|user|>` (150003), `<|observation|>` (150005) and
  `<|developer|>` (150018). The file's single end-of-text id (150001) alone is not enough.
- Tool calls use `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`. Constrain them with a grammar
  limited to the request's tool names and argument keys; unconstrained calls can invent argument names.
- In one layer Flint 1.1's routed-expert products reach 1.2 million, past the F16 range of the tuned prompt path. Since
  0.22.0 such a call is detected and runs again at the next larger shift (`SUPERROC_MOE_F16_GUARD=0` turns the check off);
  earlier releases returned non-finite logits on some long prompts with `--recipe tuned`.
- Up to release 0.22.6 the first serving of a prompt longer than 2,048 tokens could give a different reply than later
  servings of the same prompt: the first serving cut the prompt pass at checkpoint rows (multiples of 2,048 tokens), a
  repeat that found the checkpoints stored did not, and the two round differently (token scores differ by about 1e-4);
  both replies are valid. Release 0.22.7 and later cut a repeat at the same rows as its first serving, and from this
  release on neither is cut: whole passes read a prompt, and it is saved afterwards. On 0.22.6 and earlier,
  `SUPERROC_CACHE_GRID_CHECKPOINTS=0` gives the same reply on every serving, without the mid-prompt checkpoints.
- The engine switches are the Flint family's: see [the Flint card](../flint/README.md#switches).

## Reproduction

The recipe is the one of the Flint 1.0 file:

```text
convert   safetensors -> GGUF arch "flint" (BF16 tensors written raw, F32 norms / sinks / router), streamed
quant     superroc-quant <bf16> <out> COHERENT 24 \
            --tensor-type =token_embd.weight=Q8_0 --tensor-type =output.weight=Q8_0 \
            --tensor-type attn_q.weight$=Q8_0 --tensor-type attn_k.weight$=Q8_0 --tensor-type attn_v.weight$=Q8_0 \
            --tensor-type attn_output.weight$=Q8_0 --tensor-type _shexp.weight$=Q8_0 \
            --tensor-type =blk.0.ffn_gate.weight=Q8_0 --tensor-type =blk.0.ffn_up.weight=Q8_0 \
            --tensor-type =blk.0.ffn_down.weight=Q8_0 --tensor-type =blk.1.ffn_gate.weight=Q8_0 \
            --tensor-type =blk.1.ffn_up.weight=Q8_0 --tensor-type =blk.1.ffn_down.weight=Q8_0
ppl       windows of n_ctx tokens from the start of the corpus, positions n_ctx/2 .. n_ctx-2 score the next token, no BOS
speed     one warm-up, then the timed prompt and 128 greedy tokens
```
