# Third-party notices

Super Roc's source, and the Gufo source it was forked from, are MIT licensed; this
does not relicense dependencies or model weights. This inventory covers direct dependencies, adapted code and
acknowledged optimization references.
Transitive system/toolchain dependencies retain their upstream licenses.
`flake.lock` pins Nixpkgs revision `2fcb964de67fcf60b43471c55d5d99e61a9ccb5a`;
its package expressions record source revisions, patches and build options.
Non-Nix builds must retain the notices of the versions they actually distribute.

## Runtime and compiled code

| Component Name | Relationship | License (SPDX) | Pinned Revision / Version | Upstream Source / Location |
| --- | --- | --- | --- | --- |
| ROCm / HIP | Linked runtime | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/clr](https://github.com/ROCm/clr) |
| AMD HRX (libhrx) | Optional runtime library, `lib/hrx` in the Linux archive; built with the two patches in `tools/hrx` | `Apache-2.0` | `ca2bea57ff07ab64cc8ec3b6ce21e08dd39e349b` | [ROCm/hrx-system](https://github.com/ROCm/hrx-system) |
| hipBLAS | Linked | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/hipBLAS](https://github.com/ROCm/hipBLAS) |
| hipBLASLt | Linked | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/hipBLASLt](https://github.com/ROCm/hipBLASLt) |
| rocBLAS | Linked | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/rocBLAS](https://github.com/ROCm/rocBLAS) |
| HIP (`libamdhip64.so.7`) | Included in the standalone archive only | `MIT` | ROCm 7.2 | [ROCm/clr](https://github.com/ROCm/clr) |
| rocBLAS (`librocblas.so.5`) | Included with kernel files in the standalone archive only | `MIT` and bundled notices | ROCm 7.2 | [ROCm/rocBLAS](https://github.com/ROCm/rocBLAS) |
| hipBLASLt (`libhipblaslt.so.1`) | Included with kernel files in the standalone archive only | `MIT` | ROCm 7.2 | [ROCm/hipBLASLt](https://github.com/ROCm/hipBLASLt) |
| rocRoller (`librocroller.so.1`) | Included in the standalone archive only | `MIT` | ROCm 7.2 | [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries/tree/develop/shared/rocroller) |
| ROCtx (`libroctx64.so.4`) | Included in the standalone archive only | `MIT` | ROCm 7.2 | [ROCm/roctracer](https://github.com/ROCm/roctracer) |
| AMD Code Object Manager (`libamd_comgr.so.3`) | Included in the standalone archive only | `Apache-2.0 WITH LLVM-exception` | ROCm 7.2 | [ROCm/llvm-project](https://github.com/ROCm/llvm-project) |
| ROCprofiler Register (`librocprofiler-register.so.0`) | Included in the standalone archive only | `MIT` | ROCm 7.2 | [ROCm/rocprofiler-register](https://github.com/ROCm/rocprofiler-register) |
| ROCr HSA runtime (`libhsa-runtime64.so.1`) | Included in the standalone archive only | `NCSA` | ROCm 7.2 | [ROCm/ROCR-Runtime](https://github.com/ROCm/ROCR-Runtime) |
| Super Roc hipBLAS adapter (`libhipblas.so.3`) | Forwards calls to rocBLAS in the standalone archive only | `MIT` | Built against ROCm 7.2 | [Adapter source](tools/release/hipblas_small.cpp) and [hipBLAS headers](https://github.com/ROCm/hipBLAS) |
| hipCUB | Headers compiled into kernels | `BSD-3-Clause` | ROCm 7.2.3; flake.lock | [ROCm/hipCUB](https://github.com/ROCm/hipCUB) |
| rocPRIM | Headers compiled into kernels | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries) |
| rocWMMA | Headers compiled into kernels | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/rocWMMA](https://github.com/ROCm/rocWMMA) |
| Composable Kernel | Adapted short-attention arithmetic; no library/header dependency | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/composable_kernel](https://github.com/ROCm/composable_kernel) |
| ICU | Linked; Unicode normalization/tokenization | `Unicode-3.0` | 78.3; flake.lock | [unicode-org/icu](https://github.com/unicode-org/icu) |
| curl / libcurl | Linked; image HTTPS and evaluation client | `curl` | 8.21.0; flake.lock | [curl/curl](https://github.com/curl/curl) |
| OpenSSL | Linked; cryptographic hashes and HTTPS dependency | `Apache-2.0` | 3.6.3; flake.lock | [openssl/openssl](https://github.com/openssl/openssl) |
| libpng | Linked; image decoding | `libpng-2.0` | 1.6.58; flake.lock | [pnggroup/libpng](https://github.com/pnggroup/libpng) |
| libjpeg-turbo | Linked; JPEG decoding | `IJG AND BSD-3-Clause AND Zlib` | 3.1.4.1; flake.lock | [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo) |
| libwebp | Linked; WebP decoding | `BSD-3-Clause` | 1.6.0; flake.lock | [webmproject/libwebp](https://chromium.googlesource.com/webm/libwebp) |
| FFmpeg | Separate ffmpeg/ffprobe executables for media | `GPL-3.0-or-later` (Nix build with GPL/version3 components) | 8.1.2; flake.lock | [FFmpeg](https://github.com/FFmpeg/FFmpeg) |
| GNU C/C++/OpenMP runtimes | System runtime libraries; no source import | `LGPL-2.1-or-later AND (GPL-3.0-or-later WITH GCC-exception-3.1)` | glibc/GCC packages in flake.lock | [GNU](https://www.gnu.org/software/) |
| llama.cpp / ggml | Adapted quantization, attention and model-private HIP kernels; the IQ2_XXS, IQ2_XS, IQ2_S and IQ1 codebooks and the Q2_0 block layout in `src/core/quant/ggml_dequant.cpp` | `MIT` | `5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a`; attention `e9fa0781f1c25fc4fe8c86be1edc6970661ad6f0`; ggml codebooks `35ee9cb2f6a42c94b52353c685e1a9cebede04fb` | [llama.cpp](https://github.com/ggml-org/llama.cpp), [ggml](https://github.com/ggml-org/ggml) |
| ROCmFPX (llama.cpp fork with the ROCm-FP4 formats) | ROCm-FP4 formats (GGML types 100/101): Ling-3.0-flash FP4 kernels; `tools/superroc-quant` encoder, recipe ladder and k-quant reference routines ported verbatim | `MIT` | a local ROCmFPX tree (2026-10); ggml authors' notice in [licenses/llama.cpp.txt](licenses/llama.cpp.txt) | [ROCmFPX](https://github.com/charlie12345/ROCmFPX) |
| mikealanni/gufo | Adapted Flash-Next GDN row reuse and SSM stride optimization | `MIT` | `f450218743bcaf77e3e1f8fab78f4cd4e4aafae3` | [gufo fork](https://github.com/mikealanni/gufo/tree/f450218743bcaf77e3e1f8fab78f4cd4e4aafae3) |
| Qwen chat templates | Reference Jinja and adapted renderer behavior | `Apache-2.0` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (27B), `de4b8e4d43b917e7706784d8bb445c9af86a3540` (Flash-Next) | [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B) |
| DS4 | Adapted loader, tokenizer, sessions and HIP kernels | `MIT` | `84cc882352757baf628a1776badf7cc54d584e28` | [antirez/ds4](https://github.com/antirez/ds4) |
| DS4 GB10/GX10 fork | Adapted paired MoE launch code, now HIP | `MIT` | `910501e` | [xangel82/DS4](https://github.com/xangel82/DS4-GB10-GX10-DSpark-CUDA) |
| mlir-aie (AMD) | Adapted array design and core kernel of the NPU's matrix product, `tools/npu/array/` | `Apache-2.0 WITH LLVM-exception` | `4fda975b80a`, `programming_examples/ml/block_datatypes/gemm_asymmetric_tile_buffering/config3` | [Xilinx/mlir-aie](https://github.com/Xilinx/mlir-aie) |
| FastFlowLM (AMD) | Adapted array design, core kernel and instruction-stream generator of the NPU's product with 4-bit weights ([license](licenses/fastflowlm.txt)): `tools/npu/array4/`, `src/npu/level_stream.cpp` | `MIT`; `lut_based_ops.h`: `Apache-2.0 WITH LLVM-exception` | 1.0.17, `4ea2b6c7`, `flm-dev-kit/FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024` and `host_common/npu_utils` | [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM) |
| XRT (AMD) | Linked by the optional `libsuperroc_npu.so` only; the system's library, not shipped | `Apache-2.0` | 2.21 | [Xilinx/XRT](https://github.com/Xilinx/XRT) |
| h3.c | Adapted H3 geometry, scheduling and sampler; implementation reference | `MIT` | `8974cc055ea9c02fcd14cc27dfda3e1027c05153` | [antirez/h3.c](https://github.com/antirez/h3.c) |
| ccv TensorOps ancestry | Attribution retained through h3.c | `BSD-3-Clause` | h3.c pin above | [liuliu/ccv](https://github.com/liuliu/ccv) |

Upstream license texts are retained in `licenses/` and
[src/models/deepseek_v4_flash/LICENSE.ds4](src/models/deepseek_v4_flash/LICENSE.ds4).
CMake installs these with `LICENSE`, `NOTICE` and this inventory under
`share/licenses/superroc`. Preserve embedded copyright notices when modifying
adapted code. Model-private changes and import boundaries are recorded in the
[DS4 provenance](src/models/deepseek_v4_flash/UPSTREAM.md),
[DS4 HIP import](src/models/deepseek_v4_flash/kernels/rocm/mmq/VENDOR.md),
[Flash-Next HIP import](src/models/qwen38_flash_next/kernels/rocm/mmq/VENDOR.md).

This software is based in part on the work of the Independent JPEG Group.

The mikealanni/gufo fork retains the same Copyright (c) 2026 gufo contributors
notice and MIT text as the root `LICENSE`.

FFmpeg is invoked as a separate process, not linked into Super Roc. The pinned Nix
build enables GPL/version3 components; a system FFmpeg build can have different
terms. Redistributors bundling FFmpeg or other copyleft dependencies must also
provide their applicable license texts and corresponding source/build materials,
not just this MIT license. The pinned Nixpkgs expressions and `flake.lock`
identify those sources and build recipes; a source URL alone is not a substitute
for fulfilling the applicable distribution terms.

The official 0731 DeepSeek continuations in
`tests/models/deepseek_v4_flash/fixtures/official-0731.json` come from DS4 revision
`6289c516273979173abbc062209a81dd3706b804`; the fixture retains source hashes and
its upstream MIT notice. External model files are never part of the binary package.

## Optimization inspiration

The following projects informed the Strix Halo optimization work:

- [LaurentZuijdwijk/llama.cpp](https://github.com/LaurentZuijdwijk/llama.cpp) — [MIT license](https://github.com/LaurentZuijdwijk/llama.cpp/blob/11bfe8a633fa02bac251db6cf21bd5ddab282a64/LICENSE).
- [Nathanw1014/strix-halo-llamacpp](https://github.com/Nathanw1014/strix-halo-llamacpp) — [MIT license](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/ce15ecca66e5e5a9aefa1ebc82357cb901330c86/LICENSE).
- [gaetan-puleo/llama-cpp-strix-halo](https://github.com/gaetan-puleo/llama-cpp-strix-halo) — [MIT license](https://github.com/gaetan-puleo/llama-cpp-strix-halo/blob/860c828363988d3e4b3d5c2b701dcba3d7b9f26c/LICENSE).

License links pin the notices reviewed for these inspiration credits.
The two llama.cpp forks share the
ggml authors' notice in [licenses/llama.cpp.txt](licenses/llama.cpp.txt);
Nathan Wilson's notice is retained in
[licenses/strix-halo-llamacpp.txt](licenses/strix-halo-llamacpp.txt).

## Build and development only

| Component Name | Relationship | License (SPDX) | Pinned Revision / Version | Upstream Source / Location |
| --- | --- | --- | --- | --- |
| LLVM/Clang | HIP build toolchain | `Apache-2.0 WITH LLVM-exception` | ROCm LLVM from flake.lock | [ROCm/llvm-project](https://github.com/ROCm/llvm-project) |
| ROCprofiler SDK / ROCTx | Development profiling and benchmark markers only | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/rocprofiler-sdk](https://github.com/ROCm/rocprofiler-sdk) |
| PyTorch ROCm | Independent evaluation; not shipped | `BSD-3-Clause` | 2.12.0; flake.lock | [pytorch/pytorch](https://github.com/pytorch/pytorch) |
| Torchvision | Evaluation; not shipped | `BSD-3-Clause` | 0.27.0; flake.lock | [pytorch/vision](https://github.com/pytorch/vision) |
| LPIPS | Evaluation; not shipped | `BSD-2-Clause` | 0.1.4; flake.lock | [PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) |
| Transformers / Accelerate / Safetensors / Hugging Face Hub | Evaluation, artifact inspection and model acquisition | `Apache-2.0` | flake.lock | [Hugging Face](https://github.com/huggingface) |
| NumPy / SciPy | Evaluation arrays and signal analysis | `BSD-3-Clause` | flake.lock | [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy) |
| Requests | Evaluation HTTP client | `Apache-2.0` | flake.lock | [Requests](https://github.com/psf/requests) |
| OpenAI Python SDK | Local API compatibility checks; not shipped | `Apache-2.0` | 2.41.1; flake.lock | [openai-python](https://github.com/openai/openai-python) |
| SoX | Development audio utility | `GPL-2.0-or-later` | flake.lock | [SoX](https://sourceforge.net/projects/sox/) |
| antirez/ds4 | Optional benchmark package; not shipped with Super Roc | `MIT` | `0aaea5a238fb41a35106a551e73c8409dfb751ac` | [Nix recipe](.devops/nix/ds4-reference.nix) |
| llama.cpp reference builds | Optional benchmark packages; not shipped with Super Roc | `MIT` | Release `68d9053a`; Flash-Next MTP `6fcaa16f` | [Nix recipes](.devops/nix/llama-cpp-reference.nix) |
| Torchvision AlexNet weights | Evaluation data only; not shipped | `NOASSERTION` | SHA-256 `7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02` | [PyTorch model distribution](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) |

Python/PyTorch and reference scripts are not installed with Super Roc. Their own
transitive dependencies, including Triton and MIOpen, remain development-only. Kernel/tuning
executables are built only with `SUPERROC_BUILD_TOOLS=ON`; ROCprofiler is supplied
by the development shell. Ordinary build tools (CMake, Ninja, pkg-config,
and the host compiler) retain their own licenses and are not Super Roc code.

The LPIPS evaluator checks the AlexNet digest above and calibration digest
`df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0`, records the
loaded module hash and library versions, and requires locally available weights.

## External Model Artifacts (Non-Distributed)

Model checkpoints are not part of the Super Roc source or binary
distribution. Operators obtain them directly from their publisher and remain
responsible for the terms governing their location and use.

### Qwen-Image-2.1

- **Artifact**: [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1),
  revision `b3179ad355be050328e483a9dfdd9e60cd62adfa`; separate BF16
  safetensors, tokenizer and model configuration.
- **License**: [Qwen Research License Agreement, September 20, 2026](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/b3179ad355be050328e483a9dfdd9e60cd62adfa/LICENSE).
  The granted use is non-commercial; commercial use requires a separate license.
  Super Roc neither ships nor automatically downloads these weights.
- **Reference implementation**: Diffusers and Transformers, Apache-2.0.
  Native inference follows the [pinned operator contract](src/models/qwen_image_21/UPSTREAM.md);
  Python reference dependencies are development-only.
- **Publisher notice**: “Qwen is licensed under the Qwen RESEARCH LICENSE
  AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd.
  All Rights Reserved.”

### MiniMax H3 FL2VA

- **Component Name**: MiniMax H3 Base FL2VA checkpoint
- **Upstream URL**: https://huggingface.co/MiniMaxAI/MiniMax-H3
- **Pinned Revision**: `42ed227ee7df40d41602854ae760620d6eb651fe`
- **Component Used**: Locally supplied BF16 text encoder, Omni Transformer,
  VisualVAE, AudioVAE, tokenizer, scheduler configuration, and metadata under
  `FL2VA/`
- **License**: MiniMax H3 Community License Agreement dated August 2, 2026, or
  separate operator-specific authorization where required
- **License File SHA-256 at Pinned Revision**:
  `59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44`
- **Copyright / Notice Source**: Copyright © 2026 MiniMax. All Rights Reserved.
- **Relationship**: External, access-controlled, operator-supplied runtime
  artifact. It is never committed, packaged, mirrored, automatically
  downloaded, or redistributed by Super Roc.
- **Operational Boundary**: Every operator must independently obtain access
  from MiniMax, accept or obtain the terms applicable to that operator, and
  configure a local checkpoint path. Possession of the Super Roc source
  does not grant model rights.
- **Serving Boundary**: The engine supplies numerical execution only. Anyone
  exposing H3 through an API is responsible for the publisher's user terms,
  acceptable-use, safeguards, disclosures, reporting, attribution, and
  territorial requirements.

The project records an operator attestation that the dedicated development
machine is authorized for this work. The repository does not contain private
license correspondence or credentials and does not independently make a legal
determination about a downstream operator.

### Qwen3-VL-32B Encoder Component

- **Component Name**: Qwen3-VL-32B encoder weights used by MiniMax H3
- **Upstream URL**: https://github.com/QwenLM/Qwen3-VL
- **Pinned Revision**: Supplied as part of the pinned MiniMax H3 FL2VA package
- **Component Used**: H3 prompt encoder through layer 50
- **SPDX License Identifier**: `Apache-2.0`
- **Relationship**: External model component within the operator-supplied H3
  checkpoint; not distributed by Super Roc

See [the MiniMax H3 guide](docs/models/minimax-h3/README.md) for the acquisition, release, and
runtime boundary.
