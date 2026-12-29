# Super Roc in Lemonade

This runs Super Roc models inside a stock Lemonade install — no Lemonade
rebuild, no fork.

## What it does

Lemonade can be pointed at a custom server for its llama.cpp backend
(`llamacpp.rocm_bin`). The installer puts a small shim there in place of
`llama-server`. When Lemonade loads a model, the shim reads the GGUF
header:

- a model family Super Roc runs is served by `superroc serve`;
- anything else — another architecture, embeddings, reranking, a flag the
  shim does not map — is handed to the stock `llama-server` with the
  original arguments, unchanged. The shim says so in one line of Lemonade's
  log and names the reason.

So one Lemonade keeps serving every model it served before; Super Roc
models just run on the faster engine.

What Lemonade passes (checked with release 2026.52.0) and what becomes of it:

| Lemonade's argument | On Super Roc |
| --- | --- |
| `--parallel`/`-np N` | `-j N`, the pool of parallel request sessions |
| `--ctx-size C` | `-c C`, the context of each session |
| `--ctx-size C` with `--no-kv-unified` | `-c C/N`: C is the total for N requests |
| `--spec-type`, `--model-draft`, `--spec-draft-n-max` | `--speculative`, the drafter file, `-d` |
| `--mmproj` | `--mmproj`; `--no-mmproj` leaves the image file out. A model whose images Super Roc does not read runs on the stock server. Use the launcher and the `superroc` binary of the same release |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--presence-penalty` (also `--frequency-penalty`, `--repeat-last-n`, `--seed`) | the same setting, as the default of requests that send none |
| `--chat-template-kwargs` with `preserve_thinking`, `enable_thinking`, `reasoning_effort` or `reasoning_strength` | `--preserve-thinking`, `--think`, `--reasoning-effort`, `--chat-template-kwargs` |
| `--jinja`, `--metrics`, `--device`, `-lv`, and tuning of the stock server (`--threads`, `--batch-size`, `--gpu-layers`, `--flash-attn`, `--load-mode`, `--no-mmap` …) | accepted, no effect |
| `-hf`, `--lora`, `--embeddings`, `--pooling`, `--reranking`, any other flag | stock server, with a line in the log |

Lemonade adds sampler settings of its own for some architectures. Where
`superroc-models.json` or `SUPERROC_EXTRA_ARGS` sets the same option for a
model, that value is used, and the log names the ones left out. Values in a
request always win over both.

Super Roc runs these GGUF architectures: `qwen35`, `qwen35moe`, `qwen4exp`,
`deepseek4`, `bailingmoe3`, `muse-glimmer`, `lfm2`, `lfm2moe`, `flint`,
`llama`, `inkling2_loop`, `nemochonk`, `gemma4` and `raon1`. Image files
(`--mmproj`) are read for `qwen35`, `qwen35moe`, `qwen4exp`,
`bailingmoe3`, `muse-glimmer`, `inkling2_loop` and `nemochonk`. A K-quant
file of `inkling2_loop`, `nemochonk`, `gemma4` or `raon1` that the engine
cannot read runs on the stock server instead of failing.

## Large VRAM share

To let the server use most of the device memory for weights, set
`SUPERROC_WEIGHT_MIB=auto` (with no `SUPERROC_GPU_LAYERS`). The server
then keeps one quarter of free memory (at least 1 GiB) for cache and
activations and loads the rest of the weights on the device
(`src/core/hip/layer_placement.hpp`). Families without split placement
load fully on the device.

## Requirements

- AMD Strix Halo (gfx1151) machine with ROCm installed.
- Lemonade, stock release.
- A `superroc` binary (build below).
- `python3` (the shim is a single stdlib-only script).

## One-step setup (optional)

`tools/lemonade/setup.sh` does everything below in one run, with Lemonade
running:

```sh
tools/lemonade/setup.sh
```

1. Checks the machine: Linux x86-64, the AMD GPU the program is built for
   (`gfx1151`, or the chip of a preview), the build tools.
2. Builds Super Roc with the `release` preset (skipped with `--superroc PATH`,
   a program or the folder of an unpacked release or preview).
3. Installs it under `/opt/superroc` (`--prefix DIR` for another place); it
   uses sudo for this step only when that folder is not writable.
4. Points the running Lemonade at the launcher and adds the Super Roc model
   list, keeping any model lists already configured.
5. With `--model NAME`, downloads that model through Lemonade.

A preview archive for another AMD GPU has the same script inside. Unpack it, start
Lemonade and run `lemonade/setup.sh` in that folder.

Every step is safe to repeat. Options:

| Option | Effect |
| --- | --- |
| `--dry-run` | Print the steps; change nothing. |
| `--undo` | Switch Lemonade back to its own llama-server and remove the Super Roc model list. |
| `--lemonade-url URL` | Lemonade server to configure (default `http://localhost:13305`). |
| `--no-lemonade` | Build and install only. |
| `--jobs N` | Parallel build jobs (default 4). |
| `--force` | Continue when no `gfx1151` GPU is found. |

A Lemonade server that requires a key: set `LEMONADE_ADMIN_API_KEY` (or
`LEMONADE_API_KEY`) first. If Lemonade is not running, the script finishes the
build and install and prints the command that completes the setup later.

## Install by hand

Build Super Roc (see the README for toolchain details):

```sh
cmake --preset release
cmake --build --preset release --parallel 4
```

Install the binary and the shim:

```sh
tools/lemonade/install.sh --superroc ./build/release/superroc --prefix /opt/superroc
```

This copies the binary to `/opt/superroc/bin/superroc` and the shim to
`/opt/superroc/lemonade/llama-server`, then prints the next two commands:

```sh
lemonade config set llamacpp.rocm_bin=/opt/superroc/lemonade
```

Add the Super Roc model list, either in Lemonade's `config.json`:

```json
"model_catalogs": [
  {"id": "superroc", "url": "https://raw.githubusercontent.com/kingjones30/superroc/main/docs/lemonade/catalog.json"}
]
```

or with the running server:

```sh
curl -X POST http://localhost:13305/internal/set \
  -H 'Content-Type: application/json' \
  -d '{"model_catalogs": [{"id": "superroc", "url": "https://raw.githubusercontent.com/kingjones30/superroc/main/docs/lemonade/catalog.json"}]}'
```

## Run a model

```sh
lemonade pull LFM2.5-1.2B-Instruct
lemonade chat LFM2.5-1.2B-Instruct
```

Chat, completions and streaming go through Lemonade as usual. Load the
model with the ROCm backend and the shim routes it to Super Roc.

Per-model `superroc serve` options live in
`/opt/superroc/lemonade/superroc-models.json` (GGUF file name → argument
list); edit and reload the model to change them. This file is
operator-trusted configuration: anyone who can edit it chooses serve
options, so the shim drops its listener/model/auth options (`--host`,
`--port`, `--api-key`, `-m` and friends) and warns — those stay under
Lemonade's and the shim's control.

## Switch back

```sh
lemonade config set llamacpp.rocm_bin=builtin
```

or `tools/lemonade/setup.sh --undo`, which also removes the Super Roc model list.

That returns Lemonade to its bundled `llama-server` for every model.

## Notes

A native Super Roc backend for Lemonade is proposed upstream. Until it
lands, this shim route works with stock Lemonade today.

Embeddings and reranking models always use the stock server, as do models
whose GGUF architecture Super Roc does not list.

## Troubleshooting

See what the shim would run, without running it:

```sh
SUPERROC_SHIM_DRYRUN=1 /opt/superroc/lemonade/llama-server -m MODEL.gguf --port 8080
```

It prints one JSON line: `{"mode": "superroc" | "fallback", "reason": ...,
"argv": [...]}`.

Useful environment variables:

- `SUPERROC_BIN` — the `superroc` binary (default: `../bin/superroc`
  relative to the shim, then `PATH`).
- `SUPERROC_FALLBACK_LLAMA_SERVER` — the stock `llama-server` (default:
  the ROCm/Vulkan server in Lemonade's cache, then `PATH`).
- `SUPERROC_EXTRA_ARGS` — extra arguments appended to every
  `superroc serve` command.

The shim writes to Lemonade's log (`log_level` `info` or `debug`; at other
levels Lemonade discards what its servers print). A model that runs on the
stock server although Super Roc has its architecture shows this line:

```
super-roc shim: not running on Super Roc: unknown flag --lora. Starting the stock llama-server ...
```

Take the named flag out of the model's `llamacpp_args`, or out of Lemonade's
global ones, and load the model again.

`super-roc shim: no stock llama-server for ...` means a model Super Roc
does not run was requested but no stock server was found; let Lemonade
install its llama.cpp backend once, or set
`SUPERROC_FALLBACK_LLAMA_SERVER`.
