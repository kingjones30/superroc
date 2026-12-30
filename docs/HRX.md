# AMD HRX as the GPU runtime

Super Roc runs on AMD's HIP runtime. [HRX](https://github.com/ROCm/hrx-system)
is a newer runtime from AMD. Its library answers the same HIP calls, but it
talks to the kernel driver itself, without the ROCr layer in between. AMD calls
it experimental and does not ship it with ROCm yet.

Super Roc can run on either one. HIP stays the default. The program, the model
files and the recipes are the same for both.

## Use it

```sh
superroc serve --runtime hrx llm -m model.gguf --recipe auto
```

`SUPERROC_RUNTIME=hrx` does the same; the option wins over the variable. The
Linux archive for gfx1151 brings the library in `lib/hrx`; the preview archives
for other chips do not. `SUPERROC_HRX_LIBRARY` names another copy of
`libamdhip64.so.7`.

The log says which runtime answers:

```
[runtime] hrx library=/opt/superroc/lib/hrx/libamdhip64.so.7
```

The program never changes the runtime without telling you: when the library is
missing or does not load, it stops with a message and does not go on with HIP.

ROCm must still be installed, for hipBLASLt and rocBLAS.

## Speed

Measured with Super Roc 0.28.2 on Strix Halo (Ryzen AI Max+ 395, 128 GB, about 140 W for the whole chip). Same files,
same questions, thinking off, temperature 0, one request at a time, each model's own recipe with its drafter: a prompt
of 5,000 to 5,800 tokens (the best of its cold runs), then the average of 16 replies on a warm server. HRX was started
twice, before and after HIP; the better start is shown.

| Tokens per second, HIP / HRX | Prompt | Reply |
|---|---:|---:|
| Gemma 4 26B FAST | 3,376 / **3,467** | 138 / **147** |
| NemoChonk 95B FAST | 2,714 / **2,802** | 86.1 / **90.6** |
| Inkling 2 Mini LEAN | 2,632 / **2,719** | 95.0 / **98.9** |
| Muse Glimmer 1.0 30B FAST | 656 / **664** | 49.4 / **51.3** |
| Muse Glimmer 1.5 30B | 655 / **666** | 46.2 / **47.2** |
| Qwen3.8-27B FAST | 581 / **586** | 56.4 / **57.5** |
| Gemma 4 31B FAST | 530 / **550** | 47.1 / **48.0** |
| Flint 1.1 40B FAST | 4,214 / **4,435** | 128 / **130** |
| Qwen4-35B-A3B FAST | **4,553** / 4,502 | **182.2** / 181.6 |
| Qwen3.8 Flash-Next FAST | **2,114** / 2,108 | **91.7** / 90.4 |

Models that send many small kernels gain most: HRX hands the GPU a recorded list of launches, which costs the processor
less than one launch at a time. Differences of about one percent come and go between two starts.

## Build the library

```sh
tools/hrx/build.sh
```

The script fetches a pinned commit of HRX, applies three patches and builds the
library with the clang of ROCm 7.2. `tools/hrx/constants.patch` lets a program
write the constants of its kernels, as HIP does; Super Roc writes the step table
of its 4-bit formats there when a model loads. `tools/hrx/completion.patch` lets
the worker that waits for the GPU sleep, which frees a processor core.
`tools/hrx/launches.patch` records kernel launches and sends them in parts, the
first 16 at once and then up to 128 at a time. `SUPERHRX_RECORD=0` sends each
launch by itself, for comparison.

## What differs from HIP

- Super Roc's own launch queue is built on ROCr, so on HRX the passes run as
  recorded graphs of the runtime.
- `HSA_*` and `ROCR_*` variables have no effect on HRX.
