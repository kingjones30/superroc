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

Measured on two Strix Halo machines (Ryzen AI Max+ 395, 128 GB), one with a
limit of 85 W for the whole chip and one with about 140 W. Same files, same
words; averages of several long prompts and 160-token replies.

| Tokens per second, HIP / HRX | Prompt, 85 W | Reply, 85 W | Prompt, 140 W | Reply, 140 W |
|---|---:|---:|---:|---:|
| Qwen3.8-27B LEAN | 595 / **636** | 39.1 / 39.5 | 697 / 701 | 41.2 / 40.6 |
| Qwen4-35B-A3B FAST | 3,927 / 3,965 | **144** / 142 | **4,492** / 4,367 | **140** / 136 |

HRX helps where power is short: at 85 W the GPU runs about 2.5 % faster on it
while it reads a 27B prompt. With more power, stay with HIP.

## Build the library

```sh
tools/hrx/build.sh
```

The script fetches a pinned commit of HRX, applies two patches and builds the
library with the clang of ROCm 7.2. `tools/hrx/constants.patch` lets a program
write the constants of its kernels, as HIP does; Super Roc writes the step table
of its 4-bit formats there when a model loads. `tools/hrx/completion.patch` lets
the worker that waits for the GPU sleep, which frees a processor core.

## What differs from HIP

- Super Roc's own launch queue is built on ROCr, so on HRX the passes run as
  recorded graphs of the runtime.
- `HSA_*` and `ROCR_*` variables have no effect on HRX.
