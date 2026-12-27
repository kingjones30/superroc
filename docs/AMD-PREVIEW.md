# Super Roc for additional AMD GPUs

This is a Linux x86-64 text inference preview. Strix Halo (gfx1151) was tested on hardware. The other eight targets were cross-compiled and need device testing. Reuse a GGUF that the same Super Roc version already reads. Keep the original file, tokenizer and any compatible draft model. There is no conversion step. The bundle does not add model architectures or expose a server by default.

Every release has a preview for these chips: one archive per chip in the pre-release `amd-preview-X.Y.Z` on the [releases page](https://github.com/kingjones30/superroc/releases?q=amd-preview), built from the same commit. The nightly pre-release carries them too.

## Run a local bundle

Use a compatible ROCm runtime, kernel driver and device permissions. These binaries were built on Ubuntu 24.04 using ROCm 7.2.4. The archive includes ICU and image libraries. You still need compatible ROCm, glibc, libcurl and system dependencies. They dynamically link the ROCm libraries. Check locally with `ldd gfx1100/superroc` using your target directory. A compiler accepting a chip name does not establish that a given driver, OS or library supports the device.

```bash
sha256sum -c SHA256SUMS
./superroc --list-targets
./superroc --gpu-report
./superroc --weight-budget-mib auto prompt -m /path/to/existing.gguf --plan-weights
./superroc --weight-budget-mib auto prompt -m /path/to/existing.gguf -p "What is 17 times 23?"
```

The GPU report prints only local results. Review the output before sharing it. If a check fails, stop before loading the model. The answer to the sample is 391. A wrong answer alone does not establish a GPU fault. Compare with the same GGUF and sampling settings on a known working device. For a multi-GPU system, set `HIP_VISIBLE_DEVICES` to the desired card before launching. The detected device is HIP device zero after visibility filtering. Keep the top-level launcher next to the chip directories. It selects the matching binary and checks wave32 and wave64 arithmetic before experimental inference. Both tests must pass. A missing binary, architecture mismatch or wrong numerical result is a stop condition. Do not spoof the architecture. No model files, prompts or test data are uploaded by the launcher.

The normal target remains gfx1151. The optional targets are gfx1150, gfx1152, gfx1100, gfx1101, gfx1102, gfx1103, gfx1200 and gfx1201. See [AMD GPU specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html) for device names. Some gfx1103 devices are integrated. RX 9070 and RX 9060 families use different targets. Instinct is excluded from this build.

## Fitting an existing model on a smaller card

Start with `./superroc --weight-budget-mib auto prompt -m /path/to/existing.gguf -p "Name the capital of France."`. Use the launcher supplied with this build. No option changes the file. Use `prompt -m FILE --plan-weights` to see the planned CPU, GPU and mapped weight bytes before allocating those GPU buffers. Without placement flags the estimate uses auto. To reproduce the estimate for inference, include `--weight-budget-mib auto` explicitly. Preflight still opens and validates the GGUF and may repack tensors in host RAM. It skips GPU weight upload, KV allocation and generation. Without placement flags the original loader is used.

| Option | Effect |
| --- | --- |
| `--weight-budget-mib auto` before prompt or serve | Uses free HIP memory minus the larger of 1 GiB and 25% for a conservative weight budget. |
| `--weight-budget-mib 8192` before prompt or serve | Caps GPU-resident primary weights at 8192 MiB or free HIP memory, whichever is lower. |
| `--gpu-layers 8` before prompt or serve | Keeps the last eight transformer blocks and fitting shared weights on the GPU. Zero maps all weights into system RAM while still using GPU kernels. |
| `prompt --cpu-layers 4` | Executes the first four transformer blocks on CPU for dense qwen35 text. Leaves at least one GPU block. May be combined with one weight option. |

Use one weight option at a time. The GPU still computes on mapped weights over the system memory link. This can be much slower on discrete cards. Look for the placement line on stderr. It reports layer counts and byte totals for device-resident, mapped and CPU-only weights. The model, pinned host buffers, OS and caches must fit available RAM. KV, scratch, sidecars, other processes and any extra repacking need separate space. Lower the weight budget or shorten the context if those do not fit. Automatic budgeting is a heuristic and does not retry after failure. The planner keeps whole blocks together. An oversized expert block can leave unused space. Both modes prioritize the contiguous suffix of blocks. The shared group (including embeddings and output) stays in host RAM when no block fits or the group exceeds the remaining budget. A single integrated GPU shares physical memory with the host, so moving weights to host RAM cannot create additional physical capacity.

The weight controls target text models using the shared Qwen GPU loader. Coverage depends on the command and model. Separate loaders including Gemma, DeepSeek, Flash-Next and NemoChonk are outside this feature. CPU execution is limited to dense qwen35, single-request text prompts with no speculative backend, image input or cache restore. It uses CPU reference math, so rounding and generated wording can change. Its state is local to the executor. HIP graphs are bypassed for those requests.

```bash
./superroc --help-placement
./superroc --weight-budget-mib 2048 prompt -m /path/to/model.gguf -t 0 -p "Name the capital of France."
./superroc --weight-budget-mib 2048 prompt --cpu-layers 4 -m /path/to/qwen35.gguf -t 0 -p "What is 17 times 23?"
./superroc --weight-budget-mib auto serve -i 127.0.0.1 -p 8080 -j 1 llm -m /path/to/model.gguf -c 2048
```

To compare outputs on a model that already fits with the normal loader, run `bash check-split.sh /path/to/model.gguf`. It compares three short greedy outputs after confirming nonzero overflow. Set TEST_WEIGHT_MIB to adjust the test budget. This checks agreement, not answer correctness. Use a known answer separately. Keep logs private if they include local file paths.


## Build from the source tree

Install the ordinary Super Roc build dependencies. Use a separate build directory per target. From the root, for example

```bash
JOBS=8 bash tools/amd/build.sh gfx1100 gfx1201
build/amd/bundle/superroc --list-targets
```

The builder uses ROCm under `/opt/rocm` unless ROCM_PATH is set. BUILD_ROOT and BUNDLE_DIR select output directories. Choose an empty bundle directory on each run. For the Ubuntu 24.04 release package set BUNDLE_SYSTEM_LIBS=1 to include the ICU and image dependencies. For an offline packaging check run `bash tools/amd/check-bundle.sh build/amd/bundle`. An individual CMake build uses `-DSUPERROC_EXPERIMENTAL_AMD=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DGPU_TARGETS=gfx1100`. The normal installer and release presets remain unchanged. No model weights are needed to compile or to run the matrix checks.

## What needs verification

- Run the numerical checks on each real device, including the small integrated variants. A passing check validates a subset of the instruction paths. It does not validate an entire model.
- Compare the same model and draft hashes, prompt token IDs, greedy output, top logits, cache reload and streaming on representative dense, mixture-of-experts and recurrent models. Include multi-turn resets, short and long contexts and multiple sessions. Use separate cache directories for each architecture.
- A discrete device needs VRAM for resident weights, working memory, KV cache and any drafter. Only the default Qwen upload checks whole shards. The split path packs the referenced tensors. A file that barely fits may still run out of memory during inference. Shorter contexts and fewer simultaneous sequences reduce working memory. If the weights alone do not fit, choose an existing smaller quantization. The optional split modes above support the shared loader.
- Video, voice and model-specific accelerator features can retain separate restrictions. MiniMax H3 and the Qwen3-TTS speech decoder keep their original hardware checks. No NPU or Instinct support is implied.
- For a useful test report include the chip ID, OS, ROCm version, GPU memory, file hash, context length, both check results and the first mismatch. Exclude prompts with private data, local paths and credentials.

To roll back, run your previous executable with the original model and its original cache. The preview requires no replacement of the installed engine.
