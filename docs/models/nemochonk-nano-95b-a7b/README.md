# Mistral 5 Nano Preview · NemoChonk 95B A7B · Super Roc ROCmFP4 GGUF

> **Super Roc 0.26.6 on Strix Halo** (Ryzen AI Max+ 395, gfx1151, 128 GiB): prompt processing **2,639 tok/s** on 16,384-
> and 32,768-token prompts (ROCm 10.2 build with its performance profile); generation **91.9 tok/s** in Lemonade (median of
> three first-run requests, nothing from the prompt cache). With the model's own multi-token-prediction block and the
> recipe settings.
>
> Also measured: generation 79.5 tok/s greedy and 79.8 tok/s sampled directly on the engine (ROCm 10.2 build); prompt
> processing 2,285 tok/s through Lemonade on 14,600- to 17,300-token prompts (its engine is the ROCm 7.13 build).

A **49.70 GiB** quantization of [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(NemoChonk, mixture of experts: 95.2B total and 6.7B active parameters) for AMD Ryzen AI Max+ ("Strix Halo") machines with
128 GiB of unified memory. Text in, text out: chat with reasoning. The model's embedded multi-token-prediction
block drafts two tokens per step.

Every number on this page was measured on this file, with the NemoChonk code that ships in Super Roc 0.26.6 and the
settings in `superroc-recipe.json`. Nothing is estimated.

## 1. Install Super Roc 0.26.6 or later

This file uses custom **ROCmFP4** tensors (GGUF type 101) beside MXFP4 tensors. Other GGUF readers do not load it.

**Container (simplest).** The image holds Super Roc and the ROCm 7.2 runtime it needs:

```bash
podman pull ghcr.io/kingjones30/superroc:0.26.6
```

**Or the release archive** for Linux x86-64 (Ubuntu 24.04 and other distributions):
[Super Roc 0.26.6 release](https://github.com/kingjones30/superroc/releases/tag/v0.26.6). Unpack it and run
`./install.sh bin` to check the GPU, the ROCm 7.2 runtime and memory before you start
([install guide](https://github.com/kingjones30/superroc/blob/main/docs/INSTALL.md)).

## 2. Download the model

```bash
pip install -U huggingface_hub
hf download kingjones777/NemoChonk-Nano-95B-A7B-Preview-ROCmFP4-GGUF --local-dir models/nemochonk
```

| File | What it is | Size |
|---|---|---:|
| `NemoChonk-Nano-95B-A7B-Q4_ROCMFP4_FAST-MXFP4-00001-of-00002.gguf` ⭐ | the model, part 1 (all metadata) | 44.41 GB |
| `NemoChonk-Nano-95B-A7B-Q4_ROCMFP4_FAST-MXFP4-00002-of-00002.gguf` | the model, part 2 | 8.95 GB |
| `superroc-recipe.json` | the measured settings, read by `--recipe auto` | 1 KB |
| `LICENSE.md` | the Mistral 5 Ecosystem Open-Weight License | 3 KB |

The model is stored in two parts because a single file would exceed the Hub's file size limit. Keep both parts in one
folder and give Super Roc the first one; it loads the second by itself.

sha256: part 1 `12c0975d61c6fa605b91ca2b85daf62255aaba7320f105c971d66958a6cbbfb9`, part 2
`11423dd22ace57985fb944be9748e9a81b64fb20265fa196bbab7a8ed5cccb2c`.

## 3. Start the server

With the container (rootless podman; the model folder from step 2 in `./models`):

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --userns=keep-id --security-opt label=disable \
  -p 127.0.0.1:8080:8080 -v ./models:/models:Z \
  ghcr.io/kingjones30/superroc:0.26.6 \
  serve -i 0.0.0.0 -p 8080 llm \
  -m /models/nemochonk/NemoChonk-Nano-95B-A7B-Q4_ROCMFP4_FAST-MXFP4-00001-of-00002.gguf --recipe auto
```

`-i 0.0.0.0` is the address inside the container; `-p 127.0.0.1:8080:8080` keeps the port on this computer only.

With the release archive:

```bash
bin/superroc serve -p 8080 llm \
  -m models/nemochonk/NemoChonk-Nano-95B-A7B-Q4_ROCMFP4_FAST-MXFP4-00001-of-00002.gguf --recipe auto
```

Ask it something (the server names the model `nemochonk`; `GET /v1/models` lists it):

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"Compute 23 times 14 minus 29."}]}'
```

Docker instead of podman: see the [install guide](https://github.com/kingjones30/superroc/blob/main/docs/INSTALL.md).

`--recipe auto` reads `superroc-recipe.json` beside the model: drafting with the embedded multi-token-prediction block
(2 tokens), a 65,536-token context and the speed settings measured on this page. The model reasons before it answers; the
measurements below used `"reasoning_effort": "low"` in each request, which keeps the reasoning short. To serve several
users at once add `-j 8` (eight sessions); the measurements below say what that gives.

The server speaks the OpenAI chat API at `http://127.0.0.1:8080/v1`. First check: ask "Compute 23 times 14 minus 29.
Return only the integer." The answer is `293`. Give `max_tokens` room for the reasoning as well as the answer.

## Measured performance

The tests used an AMD Ryzen AI Max+ 395 with Radeon 8060S graphics, the code built with ROCm 10.2, and the power
profile set to performance. The release package and container are built with ROCm 7.2. Results vary with the runtime,
power settings, prompt mix and reasoning effort.

| Single request | Median tok/s | What was timed |
|---|---:|---|
| Cold prompt, 16,384 tokens | 2,639.48 | Time to first stream output |
| Cold prompt, 32,768 tokens | 2,639.34 | Time to first stream output |
| Greedy generation | 79.54 | Reasoning tokens after the first token |
| Sampled generation | 79.78 | Reasoning tokens after the first token |

Each prompt rate divides the uncached input length by the time to first output, median of three runs. Generation rates
are the median of three pairs of requests with 255 timed tokens each, low reasoning effort; the whole output budget went
to reasoning, so they do not measure visible prose or finished code.

### Eight simultaneous requests (`-j 8`)

| Workload | Aggregate completion tok/s | Median time to first visible answer |
|---|---:|---:|
| Fresh prompts, two runs | 82.73–84.92 | 5.97–6.20 s |
| Repeated prompts with caching enabled, two runs | 97.94–98.56 | 4.95–4.98 s |
| Mixed tasks, one run | 79.11 | 5.30 s |

Each run started with the model loaded. Throughput is the sum of all eight completion counts, reasoning included, divided
by the time from the first request to the last completion, prompt processing included. The eight users share this
capacity: in this version the sessions take turns on the GPU rather than running as one batch. The mixed test covered
arithmetic, Python, SQL and extraction; all eight answers matched the expected results.

## Quality and limitations

With these settings the model passed 60 of 60 structured cases across five templates and six of six retrieval and
calculation tasks with prompts of roughly 14K-29K tokens. Seven of eight open-ended replies finished within 512 tokens;
the remaining SQL example needed a larger budget.

The recipe's speed settings are approximate: in prompt passes of at least 4,096 tokens a token may skip up to five of its
ten experts when their combined routing weight is at most 40 % (the last 256 tokens of each pass keep full routing);
checking drafted tokens uses each token's six strongest experts; and the vocabulary is screened with the 4-bit output head
before the full head scores the leaders. Answers can therefore differ from the full
computation. These checks are small and do not establish general accuracy or equivalence to the upstream model; verify
consequential answers. Image input was not evaluated.

## Attribution and license

**Attribution notice: 2026 - Mistral**

Mistral AI created the base model ([pinned source revision](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07)).
This repository is a quantized conversion for Super Roc. The
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/kingjones777/NemoChonk-Nano-95B-A7B-Preview-ROCmFP4-GGUF/blob/main/LICENSE.md) (included with the model files, unchanged from the source revision) applies to these
files; review its redistribution conditions and the commercial licensing provisions for model service providers and
organizations meeting its revenue threshold.
