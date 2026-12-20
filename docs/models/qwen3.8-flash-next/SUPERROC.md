# Qwen3.8-Flash-Next on Super Roc (Uncensored ROCmFP4 and stock 4-bit, MTP drafter)

> **Super Roc on Strix Halo** (Ryzen AI Max+ 395, gfx1151, 128 GiB): prompt processing **2,171 tok/s** on an 8,192-token
> prompt (release 0.22.8, engine benchmark) and generation **86.5 tok/s** in Lemonade (Super Roc 0.26.6, median of three
> first-run requests, nothing from the prompt cache). Both measured with the STRIX_LEAN imatrix build (8-bit hyper-connection
> tensors) and its multi-token-prediction head. Also measured: 2,063 tok/s on a 2,048-token prompt (same benchmark) and
> 1,909 tok/s through Lemonade on 14,400- to 22,200-token prompts. Earlier measurements below keep their own release and setup.
>
> **ROCm version:** the prompt figure comes from Super Roc built with ROCm 7.13. Built with ROCm 10.2, this model family's
> prompt processing is currently about 8 % lower (1,909 vs 2,062 tok/s in Lemonade, 2026-12-20; generation about the same).
> Use a ROCm 7.13 build until that is fixed.

Qwen3.8-Flash-Next is a 176.9B mixture-of-experts model. This card covers two file sets: an uncensored ROCmFP4 STRIX_LEAN build with importance-matrix weighting (`hc_attn` / `hc_ffn` down and up matrices at Q8_0, `hc` inject and SSM alpha/beta at F32, three shards) and the stock Unsloth UD-Q4_K_XL file in four shards. Both setups draft with a Q8_0 MTP head and run with thinking on at low effort.

Use release 0.22.6 or later when anything else uses the GPU at the same time: earlier releases could compute a few
token rows of a prompt pass with the wrong expert in that case. How to run the model, every setting, its memory and the
0.22.6 measurements of the stock UD-Q4_K_XL file are in the [usage guide](README.md).

| | |
|---|---|
| Base model | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next); Uncensored variant [orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) |
| License | see the Hugging Face cards |
| Architecture | `qwen4exp`, 176.9B total (mixture-of-experts) |

## Files

| File | Role | Repository |
|---|---|---|
| `Qwen3.8-Flash-Next-Uncensored-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32-00001-of-00003.gguf (+ 00002, 00003)` | model | [kingjones777/Qwen3.8-Flash-Next-Uncensored-ROCmFP4-STRIX_LEAN-imatrix-GGUF](https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-Uncensored-ROCmFP4-STRIX_LEAN-imatrix-GGUF) |
| `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` | drafter | [kingjones777/Qwen3.8-Flash-Next-MTP-Heads-GGUF](https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-MTP-Heads-GGUF) |
| `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf` | model | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | drafter | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) |

## Serve

### Uncensored ROCmFP4 STRIX_LEAN imatrix, hc tensors Q8_0, SSM alpha/beta F32 (3 shards)

```sh
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Qwen3.8-Flash-Next-Uncensored-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32-00001-of-00003.gguf --served-model-name qwen3.8-flash-next --context 32768 --think on --reasoning-effort low --speculative mtp --mtp-model /path/to/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --draft-tokens 3
```

### Unsloth UD-Q4_K_XL (stock 4-bit GGUF, 4 shards) + shared MTP Q8_0

```sh
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf --served-model-name qwen3.8-flash-next --context 32768 --think on --reasoning-effort low --speculative mtp --mtp-model /path/to/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
```

The Uncensored ROCmFP4 build has the storage layout the family's exact switches were checked on (`31bb41d035763276`,
read from the single-file form of the build), so
since 0.22.4 the server applies them by default: `SUPERROC_FN_XPERT_FUSE`, `SUPERROC_FN_ROUND_OVERLAP`,
`SUPERROC_FN_FUSE_MOE_COMBINE` and `SUPERROC_FN_FUSE_ATTN_PREP`, which leave every value unchanged (the family's two
prompt-pass switches for 2048-wide layers are set as well and do nothing on this model). The stock UD-Q4_K_XL file's
layout (`0c3a663962f4c3cc`) was not checked, so the server holds them for it; `--recipe family` applies them
([settings](README.md#settings)). For a prompt of 32K tokens raise `--context` above 32768.

## Speed settings

For the Uncensored ROCmFP4 file above: a tensor overlay and six routed experts per token (the
file routes ten). Download the overlay next to the model shards and add two variables to its serve command.

| File | Role | Repository |
|---|---|---|
| `Qwen3.8-Flash-Next-Uncensored-overlay.gguf` | tensor overlay for this model file (518 MB) | [kingjones777/Qwen3.8-Flash-Next-Uncensored-ROCmFP4-STRIX_LEAN-imatrix-GGUF](https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-Uncensored-ROCmFP4-STRIX_LEAN-imatrix-GGUF) |

```sh
SUPERROC_TENSOR_OVERLAY=/path/to/Qwen3.8-Flash-Next-Uncensored-overlay.gguf SUPERROC_ROUTED_EXPERTS=6 \
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/Qwen3.8-Flash-Next-Uncensored-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32-00001-of-00003.gguf --served-model-name qwen3.8-flash-next --context 32768 --think on --reasoning-effort low --speculative mtp --mtp-model /path/to/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --draft-tokens 3
```

| Measurement | File as published | Overlay, 6 experts |
|---|---:|---:|
| Generation, 16 prose prompts, 256 tokens each | 52.4 tok/s | 58.2 tok/s (+11.1 %) |
| Prompt processing, those 2,041-token prompts | 1,392.7 tok/s | 1,523.4 tok/s (+9.4 %) |
| Perplexity, 4,096-token held-out text | 5.1276 | 5.0456 (lower is better) |

AMD Ryzen AI Max+ 395, 128 GB, ROCm 7.2.4; one build, the two settings in alternating runs, temperature 0, the serve command
above. The overlay belongs to this model file. The engine replaces tensors by name and shape, so an overlay used
with another Flash-Next file still loads and changes that model. The repository's file list (read 2026-12-07) does not
hold the overlay file yet, so these two variables cannot be used as written until it is published.

## Measured on Super Roc

The Uncensored table is from release 0.22.8 (measured 2026-12-13, the serve command above). The UD-Q4_K_XL table comes
from the card measurements of 2026-10-23, before release 0.20.0; that stock file was measured again on release 0.22.6
(2026-12-07), with a 65,536-token context and new prompts of about 2K, 8K and 32K tokens: see
[Speed on release 0.22.6](README.md#speed-on-release-0226). Changes to this model in 0.22.x are in the
[changelog](../../../CHANGELOG.md).

### Uncensored ROCmFP4 STRIX_LEAN imatrix, hc tensors Q8_0, SSM alpha/beta F32 (3 shards)

Release 0.22.8, measured 2026-12-13. AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. One request at a time, temperature 0, cold prompt cache, drafter as in the serve command.

| Measurement | Result |
|---|---:|
| Prompt processing, 1594-token prompt | 1587.4 tok/s |
| Generation after that prompt (up to 256 tokens) | 64.1 tok/s |
| Prompt processing, 13412-token prompt | 1734.8 tok/s |
| Generation after that prompt | 56.7 tok/s |
| Prompt processing, 26849-token prompt | 1753.9 tok/s |
| Generation after that prompt | 58.0 tok/s |
| Code generation, 6 prompts, up to 256 tokens each, mean (range) | 65.8 tok/s (62.6-70.0) |
| Drafted tokens accepted on those prompts | 1048/1407 |
| Tool calls correct, tool_choice required / auto | 7/7 / 6/7 |

### Unsloth UD-Q4_K_XL (stock 4-bit GGUF, 4 shards) + shared MTP Q8_0

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. One request at a time, temperature 0, cold prompt cache, drafter as in the serve command.

| Measurement | Result |
|---|---:|
| Prompt processing, 1594-token prompt | 1369.1 tok/s |
| Generation after that prompt (up to 256 tokens) | 47.6 tok/s |
| Code generation, 6 prompts, up to 256 tokens each, mean (range) | 59.9 tok/s (50.8-64.7) |
| Drafted tokens accepted on those prompts | 1080/1480 |
| Tool calls correct, tool_choice required / auto | 7/7 / 6/7 |

## Quality

Perplexity on a 6K-token long-text corpus (context 4096), measured with Super Roc on an earlier build: 5.97374 for the
Uncensored file with the `hc` tensors at Q8_0 and F32 and SSM alpha/beta at F32, against 6.18385 for the STRIX_LEAN imatrix
file it was built from (3.4 % lower). No quality measurement for the stock Unsloth file is recorded yet.

## Notes

- The Uncensored variant has its refusal behavior removed; the architecture is unchanged.
- `--draft-tokens 3` is the measured setting for the ROCmFP4 setup; depth 1 was slower and depth 7 no better.
- With thinking on, the model writes its reasoning before the answer; a small token budget can leave the answer empty.
- Without the vision projector the model serves text only.
- The drafter also proposes copies of earlier text of the session; no option is needed
  ([copies from the context](README.md#copies-from-the-context)).
- Copy-heavy edits (opt-in, one session at a time): `SUPERROC_FN_COPY_VERIFY_ROWS=128` lets prompt lookup check up to 128 copied tokens in one pass instead of 8. On two edit prompts that re-emit a code file and a JSON document with small changes, generation went from 122 to 393 tok/s with output identical to plain decoding; ten general prompt kinds stayed at 68.1 tok/s. Measured with the ROCmFP4 STRIX_LEAN imatrix file, its MTP drafter and prompt lookup on; the wide check uses about 119 MiB more device memory. Measured for release 0.21.1 (2026-11-30), when the switch was added.
  `SUPERROC_FN_COPY_VERIFY_ADAPT=1` with it starts each request at 8 rows and widens only after a long accepted copy
  run.
