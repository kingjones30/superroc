# DeepSeek V4.1 Flash 1214 Uncensored · Super Roc for Strix Halo

> **One Ryzen AI Max+ 395, 128 GB, Linux, Vulkan RADV.** I measured **162.1 tok/s prompt processing** around 2K and **20.2 tok/s on prose** with the model by itself. Adding the Q8 head took coding from **19.5 to 26.2 tok/s** across two completed Python answers. Same model files either way.

I like giving people options. If you mostly chat, download the two model parts and start there. If you write code, I’d add the **Q8 head**. You can try both on your own prompts without downloading the model twice.

**Check the runtime before you download.** This Super Roc build of [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) uses ROCmIQ expert tensors and a large on-disk Engram table. I ran it with the **ROCmFPX fork of llama.cpp on Vulkan**. It needs that compatibility path. The standard Super Roc 0.26.6 HIP runner and ordinary GGUF readers aren’t supported for this release.

## 1. Pick your setup

| Setup | Download beyond the two model parts | Prompt tok/s | Prose tok/s | Code tok/s | Lowest system memory available |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model by itself | None | **162.1** | 20.2 | 19.5 | 23.1 GiB |
| Model + DSpark Q8 ⭐ | 7.91 GB | 160.8 | **20.5** | **26.2** | 15.1 GiB |
| Same Q8 head with confidence enabled | Same file | 160.9 | 19.2 | 25.8 | 15.1 GiB |

The Q8 run finished the two coding turns in **42.3 seconds total**, down from **58.7 seconds** without drafting. It generated 1,060 tokens versus 1,105. The 34.6% gain is in coding tokens per second. Prompt processing was about even. I wouldn’t download the head just for prose.

**Smaller option.** I also included Harsha001’s 3.98 GB DStrix IQ2 head. On a separate short test with confidence enabled, I measured 160.1 tok/s on a 1,634-token prompt, 15.2 on prose and 23.5 on a code response that hit the 512-token limit. That code run was cut short, so I kept it out of the table above. You only need one head at a time.

## 2. Check the hardware

| Item | Details |
| --- | --- |
| Test system | AMD Ryzen AI Max+ 395, gfx1151, 128 GB unified memory, Linux, Vulkan RADV |
| Model | Super Roc E312-P62, mixed-precision GGUF, 40 layers, 312 retained routed experts per layer, 6 selected per token plus 1 shared |
| Part 1 | 102.13 GB (95.12 GiB), model weights |
| Part 2 | 110.60 GB (103.01 GiB), Engram table read on demand from local NVMe |
| Disk space | 212.74 GB for both parts, 220.64 GB with Q8. Allow extra room for the build, cache and temporary files. |
| Q8 head | Xylolabs DSpark, 14.23B total parameters, 3 layers, 5,120 hidden width, 64 attention heads, 128 routed experts with 3 selected plus 1 shared. Q8_0, MXFP4 experts and FP32 tensors. |
| Tested profile | 1 session, 8,192-token context, 2,048-token microbatch, temperature 0, thinking off, text and tool calls |

**Keep both parts together on a local NVMe filesystem that supports direct I/O.** The second part stays on disk and the runtime fetches rows as needed. The launcher checks for 113 GiB of available system memory before starting. Leave room for the OS and make sure your GPU can use roughly 100 GiB of shared memory. Do not force the whole model into memory or use ordinary mmap in place of the supplied load settings.

## 3. Install and download

On Linux with the AMD Vulkan driver, Vulkan development headers, glslc, CMake, Ninja, Git and a C++ compiler installed, build the [ROCmFPX revision used here](https://github.com/HV3002/ROCmFPX/tree/9bd077873963e573347feda2c10d50b9e8aee3db).

```bash
git clone https://github.com/HV3002/ROCmFPX.git
git -C ROCmFPX checkout 9bd077873963e573347feda2c10d50b9e8aee3db
cmake -S ROCmFPX -B ROCmFPX/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_HIP=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build ROCmFPX/build --target llama-server -j 5
export LLAMA_SERVER="$PWD/ROCmFPX/build/bin/llama-server"
```

Download [the model on Hugging Face](https://huggingface.co/kingjones777/DeepSeek-V4.1-Flash-1214-Uncensored-Super-Roc-Strix-Halo-GGUF). Run the following from the directory where you want the files. The first command downloads both parts without either head.

```bash
python3 -m pip install -U huggingface_hub
repo=kingjones777/DeepSeek-V4.1-Flash-1214-Uncensored-Super-Roc-Strix-Halo-GGUF
hf download "$repo" --include 'model/*.gguf' 'run.sh' 'SHA256SUMS' 'LICENSE' --local-dir .
sha256sum -c --ignore-missing SHA256SUMS
bash run.sh plain --check
bash run.sh plain
```

The check verifies file sizes and direct I/O before loading. On startup look for lazy reading enabled for `per_layer_token_embd.weight`. Stop if the runtime tries to load that whole table into memory. My test build included an extra check for lazy loading. The public launcher checks the filesystem before starting the upstream server.

## 4. Add a drafter when you want one

Stop the first server with Ctrl+C. Run one of these from the same directory with the same shell variables.

**Q8 for coding**

```bash
hf download "$repo" --include 'draft/*Q8_0.gguf' --local-dir .
sha256sum -c --ignore-missing SHA256SUMS
bash run.sh q8
```

The measured Q8 setup drafts up to three tokens. To try the same head with a confidence cutoff of 0.4 and a maximum of five, stop the server and run `bash run.sh q8-confidence`.

**Compact IQ2**

```bash
hf download "$repo" --include 'draft/*IQ2*.gguf' --local-dir .
sha256sum -c --ignore-missing SHA256SUMS
bash run.sh compact
```

Connect an OpenAI-compatible client to `http://127.0.0.1:8080/v1` and select `sr-1214`. For a quick check in another terminal, try

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sr-1214","messages":[{"role":"user","content":"Write a Python function to merge two sorted lists in linear time."}],"temperature":0,"max_tokens":1024,"chat_template_kwargs":{"thinking_mode":"chat","enable_thinking":false}}'
```

## 5. What I tested and where it can differ

- I ran each setup once on the same machine on 20 December 2026. Rates are total tokens divided by server time for each pair of prompts. Prefill used 2,047 and 2,046 tokens with no cached input. The generation tests used two prose requests and two Python requests. All four long answers finished in each setup in the table.
- Each setup passed **11 of 12** strict checks, including warm-up, retrieval, JSON and a tool call. The miss was the same every time. It answered 369 correctly but showed the calculation when asked for just the integer. Validate exact formats before passing answers to another program.
- The Q8 run changed two code explanations and one prose answer. Both Python functions matched reviewed implementations that passed 15,876 sorted-list pairs and 29,524 strings. That’s a check of these two problems. Your workload and wording can differ.
- This is an experimental uncensored derivative. Responses may differ from the original model’s behavior. The included launcher is text-only and binds to localhost. Larger contexts, multiple simultaneous users and other hardware weren’t measured here.

## Credits and license

- [DeepSeek AI](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) created the original model. [Piecrust](https://huggingface.co/Piecrust/DeepSeek-V4.1-Flash-1214-Abliterated/tree/c0e40dc1261420661da49d8df8aac7057584ffb1) supplied the edited native weights.
- [Harsha001](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF/tree/e985dfca930fdc1059ce02aa6f781bd2f3e9d150) supplied the E312 GGUF foundation, retained expert set, Engram table, calibration data and compact DStrix head. Thanks to [blueandhack](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF/discussions/2) for the dense-weight configuration and Strix Halo measurements and [cstrutt](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1214-Uncensored-1-DGX-StrixHalo-GGUF/discussions/3) for additional hardware testing.
- [Xylolabs](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF/tree/2d522581a8c8208ddcc85f1c73c022b2e26ccc0b) supplied the DSpark Q8 head. Both optional heads are redistributed unchanged.
- Thanks to [HV3002 and the ROCmFPX contributors](https://github.com/HV3002/ROCmFPX) for ROCmIQ and runtime support, [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Daniel Han](https://github.com/ggml-org/llama.cpp/pull/30817) for DeepSeek V4.1 support. The upstream build also credits REAP, IST-DASLab’s GSQ-RCO work and Unsloth’s dynamic quantization work.
- **Super Roc / kingjones777** rebuilt the edited projections from native weights, packaged this derivative and measured the configurations here. [Super Roc on GitHub](https://github.com/kingjones30/superroc).

Original weights copyright © 2023 DeepSeek. [MIT license](https://huggingface.co/kingjones777/DeepSeek-V4.1-Flash-1214-Uncensored-Super-Roc-Strix-Halo-GGUF/blob/main/LICENSE). Keep the license and copyright notice with the files.
