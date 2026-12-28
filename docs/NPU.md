# The NPU in the prompt pass

## Optional prompt acceleration

**Experimental, and off unless you turn it on.** On one of our test machines the kernel log recorded a hardware error of
the memory fabric (a machine check) during a run with the NPU and the GPU working together. Its cause is not known.
Leave the NPU off on a machine you depend on, and look at the kernel log (`dmesg`) after the first runs.

The native text server accepts `--npu off` (default), `--npu auto` or
`--npu on`. An explicit flag overrides SUPERROC_NPU. Auto tries compatible
dense Qwen, Glimmer and NemoChonk paths. On also tries dense Llama and dense LFM2
preview paths. All modes keep the hardware checks. Unsupported families,
including routed experts without an adapter, stay on GPU.

The previews require half precision prompt rows, compatible ROCmFP4 FAST
feed-forward tensors and the matching level program and manifest. The
dense Qwen program cannot substitute for that program. Short chunks stay on
GPU: below 1,024 rows for a prompt that runs in pairs of layers (dense Qwen,
Glimmer), below 1,536 for one that does not (dense Llama, dense LFM2). Do not
assume the same split or prompt size is optimal across architectures.

With auto or on, inspect the target's `npu_prefill` in `GET /v1/models`.
The state is gpu_only, simulation, device_open, device_observed or
quarantined. Only completed real device waits increment
`completed_device_waits`. Compare the counter before and after a single
uncached long prompt with no other traffic or process restart. An increase
indicates device activity in the process. It cannot establish a speedup,
correctness or the share of layers accelerated. Check logs for fallback.
Use separate hot processes with disk cache disabled for timing comparisons.

## Dense Qwen scheduling

Ryzen AI processors have a second compute unit beside the GPU, the NPU. With
`superroc serve --npu auto` the NPU takes a part of the work of reading a
prompt: the last columns of the two projections that share the input of a
feed-forward block (gate and up), 1024 columns at a time. The GPU does the rest
at the same time. Replies are written by the GPU alone.

A long prompt is read in pieces of 4,096 tokens. While the NPU takes part, two
neighbouring pieces run half a layer apart: the NPU works on the feed-forward
block of one piece while the GPU works on the attention of the other. The order
in which each piece passes through the layers stays the same. Prompts below
2,048 tokens are read as one piece, and pieces below 1,536 tokens without a
partner by the GPU alone.

How many columns the NPU gets depends on the machine. The engine starts with
three quarters of them, measures the first three pairs of full pieces, moves the
split so that neither unit waits for the other, and gives the memory of the rest
back. From then on the split stands. `SUPERROC_NPU_FFN_SLICES` sets it instead.

## NemoChonk

The NPU computes six of the nine blocks of 1,024 key columns of every delta-rule
layer while the GPU computes the other three and the layer's five other products
of the same rows. In the expert layers it computes the shared expert, both
products, while the GPU computes the routed experts. A pass of more than 4,096
tokens goes over in pieces of 4,096; passes below 1,536 tokens stay on the GPU.
Prompts of 6,400 to 13,400 tokens are read 5 to 6 % faster, one of 4,400 tokens 2 %
(Radeon 8060S, ROCm 7.13, two rounds). The programs are those of the widths 3,072
and 4,096 (`tools/npu/array/build.sh npu-programs 3072 4096`), the NPU's copy of
the weights takes about 2 GiB. `SUPERROC_NPU_FFN_SLICES` sets the number of key
blocks, `SUPERROC_NEMO_NPU_SHARED=0` keeps the shared experts on the GPU.

## What it changes

The NPU computes with eight-bit numbers that share an exponent in groups of
eight, so its results differ from the GPU's by about one percent. The replies
can differ from the ones without the NPU. It is off unless you ask for it.

## What it needs

- The `amdxdna` kernel driver and the XRT library of version 2.
- Firmware with AMD's fix for the NPU and the GPU working together: GPU power
  management firmware 10.100.8.0 or newer and, where it can be read, AGESA
  StrixHaloPI-FP11 1.0.0.2b or newer. **On older firmware the two together can
  freeze the machine.** The engine reads the versions before it touches the NPU
  and leaves it alone when they are older or unknown. No setting overrides this.
- `libsuperroc_npu.so` beside the program (`-DSUPERROC_ENABLE_NPU=ON` builds
  it), or named by `SUPERROC_NPU_PLUGIN`.
- The NPU's programs in a directory `npu-programs` beside the program, or named
  by `SUPERROC_NPU_DIR`. `tools/npu/array/build.sh npu-programs 5120` makes them
  for models with a hidden width of 5,120; it needs AMD's `mlir_aie` and
  `llvm-aie` Python packages, but no NPU. A program whose checksum is not the one
  in the directory's list is not used.
- Room for locked memory: the NPU's copy of the weights is locked. Raise the
  limit (`ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in a service).
- Memory: the NPU reads its columns in its own number format, so it needs a copy
  of them on top of the model. For a 27B model that is up to 9.4 GiB while the
  model loads. The NPU gets only what leaves 20 GiB free
  (`SUPERROC_NPU_KEEP_FREE_GIB`): fewer columns, or none, when there is not
  enough. The GPU keeps its own copy, since it writes the replies and reads
  short prompts alone.

## Which models

Dense Qwen models whose hidden width is a multiple of 64 and whose prompt
pass runs in half precision, in the K-quant, Q8_0, Q4_0 and ROCmFP4 formats. A
model that does not fit runs on the GPU as before.

## Is it working?

The server says so when the model has loaded, or why not:

```
superroc: npu prefill on: gate and up of 64 layers, 13 of 17 slices, 9.4 GiB of memory
superroc: npu prefill: 10 slices keep the NPU as long as the GPU, 2.2 GiB of memory given back
superroc: npu prefill off: this machine can freeze when ...
```

`SUPERROC_NPU_TRACE=1` prints one line for every prompt pass with the number of
runs on the NPU. When a run fails or does not end within
`SUPERROC_NPU_TIMEOUT_MS` (8,000), its prompt fails with an error and the NPU
stays off until the server is started again.

| Variable | Meaning |
|---|---|
| `SUPERROC_NPU` | the same as `--npu` |
| `SUPERROC_NPU_FFN_SLICES` | columns for the NPU, in units of 1,024; without it the engine measures |
| `SUPERROC_NPU_KEEP_FREE_GIB` | memory that stays free, 20 without it |
| `SUPERROC_PROMPT_PAIR` | `0`: one piece of the prompt at a time |
