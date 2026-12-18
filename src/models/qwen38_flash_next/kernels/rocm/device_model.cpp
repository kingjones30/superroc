#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>

#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip/weight_upload.hpp"
#include "src/core/rocm_fp4/q4_down91.hpp"
#include "src/core/rocm_fp4/q4_ssm78.hpp"
#include "src/core/rocm_fp4/q4_ssm86.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc48.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc56.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc85.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/q4mix62.hpp"
// FLASHNEXT: host dequantisation for the formats the ROC artifact carries on
// tensors whose device kernels read floats only (Q5_K/Q6_K/F16).
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fn_dense47.hpp"
#include "src/core/rocm_fp4/q4_dense69.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen38_flash_next/kernels/rocm/q4route74.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/xpert_moe.hpp"

namespace superroc::models::qwen38_flash_next::rocm {
namespace {

/// The quantized GEMM tier reads whole 256-element k-iterations, so a row
/// whose length is only a multiple of 32 over-reads into the next row and,
/// on the last row, past the tensor. Every upload carries this tail so the
/// over-read stays inside the allocation (the extra bytes meet zeroed
/// activation padding and contribute nothing).
constexpr std::size_t kTailMargin = 4096;

// FLASHNEXT: Super Roc's ROC quantizer ROCmFP4 pair (ggml types 100/101). The
// device side reads these raw; the dense GEMV/GEMM kernels decode them.
constexpr bool IsRocmFp4(core::GgmlType type) {
  return type == core::GgmlType::kQ4_0_ROCMFP4 ||
         type == core::GgmlType::kQ4_0_ROCMFP4_FAST;
}

// Bytes of one row of the device tensor an upload produced. The embedding
// table and the LM head are the roles copy_embedding may expand to F32 on the
// host; every other tensor keeps the file's encoded row size. The draft table
// and the row-addressing reads built on output_row_bytes() address device
// memory, so they need this size rather than the file's.
std::size_t DeviceRowBytes(const TensorRef& file, const DeviceTensor& device) {
  if (device.type == core::GgmlType::kF32 &&
      file.type != core::GgmlType::kF32) {
    return static_cast<std::size_t>(device.cols) * sizeof(float);
  }
  return file.RowBytes();
}

// The ROC artifact's Q6_K output.weight stays quantized on device
// and the LM head runs through the Q6_K GEMV (Executor::Dense). Default
// on; LFX_Q6K_HEAD=0 restores the F32 host expand for A/B runs.
bool LfxQ6KHead() {
  static const bool on = [] {
    const char* env = std::getenv("LFX_Q6K_HEAD");
    const bool set =
        env == nullptr || env[0] == '\0' || (env[0] == '1' && env[1] == '\0');
    std::fprintf(
        stderr, "LFX_Q6K_HEAD %d (Q6_K output %s)\n", set ? 1 : 0,
        set ? "stays quantized on device" : "expands to F32 on upload");
    return set;
  }();
  return on;
}

// SUPERROC_FN_HC_Q8 (default on; =0 turns it off): hyper-connection mixer
// projections stored as BF16 (Qwen4 Q4_K_M) are quantized to Q8_0 on upload,
// so wide batches take the mixer route of the Q8_0 files (F16 norm, W8A8
// down, F16 epilogues) instead of the BF16 GEMMs. Not exact against BF16;
// quality gated. Files that already store the group as Q8_0 are untouched.
bool HcQ8On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FN_HC_Q8");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

// SUPERROC_FN_KQ_DENSE (default on; =0 turns it off), read the same way as
// in the executor: the K-quant dense route stages F16 rows.
bool KqDenseInputs() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FN_KQ_DENSE");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

/// ggml's reference Q8_0 row quantization: per 32 values d = amax / 127
/// (stored as F16), q = round(x / d).
void QuantizeRowQ8_0(const float* x, std::uint8_t* out, std::size_t k) {
  for (std::size_t b = 0; b < k / 32; ++b) {
    const float* v = x + b * 32;
    float amax = 0.0F;
    for (int i = 0; i < 32; ++i) {
      amax = std::max(amax, std::fabs(v[i]));
    }
    const float d = amax / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    std::uint8_t* blk = out + b * 34;
    const std::uint16_t dh = superroc::quant::FloatToFp16(d);
    std::memcpy(blk, &dh, 2);
    for (int i = 0; i < 32; ++i) {
      const auto q = static_cast<std::int8_t>(std::lroundf(v[i] * id));
      std::memcpy(blk + 2 + i, &q, 1);
    }
  }
}

// FLASHNEXT: expand one tensor's rows to plain F32 on the host. Covers the
// ROC artifact's Q5_K token_embd, Q6_K output and F16 ple_conv1d; the device
// tensors then carry kF32 and every existing float-reading kernel works.
bool HostF32Rows(const TensorRef& t, std::vector<float>* rows) {
  if (t.empty() || rows == nullptr) {
    return false;
  }
  const std::size_t cols = static_cast<std::size_t>(t.cols);
  const std::size_t count = cols * static_cast<std::size_t>(t.rows);
  rows->assign(count, 0.0F);
  const auto* base = static_cast<const std::uint8_t*>(t.data);
  switch (t.type) {
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K: {
      const std::size_t row_bytes = t.RowBytes();
      for (std::size_t r = 0; r < static_cast<std::size_t>(t.rows); ++r) {
        if (t.type == core::GgmlType::kQ4_K) {
          // Qwen4 Q4_K_M embedding table.
          superroc::quant::DequantizeQ4_K(base + r * row_bytes,
                                          rows->data() + r * cols, cols);
        } else if (t.type == core::GgmlType::kQ5_K) {
          superroc::quant::DequantizeQ5_K(base + r * row_bytes,
                                          rows->data() + r * cols, cols);
        } else {
          superroc::quant::DequantizeQ6_K(base + r * row_bytes,
                                          rows->data() + r * cols, cols);
        }
      }
      return true;
    }
    case core::GgmlType::kQ4_0_ROCMFP4:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST: {
      const std::size_t row_bytes = t.RowBytes();
      for (std::size_t r = 0; r < static_cast<std::size_t>(t.rows); ++r) {
        if (t.type == core::GgmlType::kQ4_0_ROCMFP4) {
          superroc::quant::DequantizeROCMFP4_Dual(
              base + r * row_bytes, rows->data() + r * cols, cols);
        } else {
          superroc::quant::DequantizeROCMFP4_Fast(
              base + r * row_bytes, rows->data() + r * cols, cols);
        }
      }
      return true;
    }
    case core::GgmlType::kF16: {
      const auto* bits =
          static_cast<const std::uint16_t*>(static_cast<const void*>(base));
      for (std::size_t i = 0; i < count; ++i) {
        (*rows)[i] = superroc::quant::Fp16ToFloat(bits[i]);
      }
      return true;
    }
    case core::GgmlType::kQ8_0: {
      const std::size_t row_bytes = t.RowBytes();
      for (std::size_t r = 0; r < static_cast<std::size_t>(t.rows); ++r) {
        superroc::quant::DequantizeQ8_0(base + r * row_bytes,
                                        rows->data() + r * cols, cols);
      }
      return true;
    }
    case core::GgmlType::kBF16: {
      // Qwen4 stores ple_conv1d as BF16: exact widening to F32.
      for (std::size_t i = 0; i < count; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, base + 2 * i, sizeof(bits));
        const std::uint32_t f = static_cast<std::uint32_t>(bits) << 16;
        std::memcpy(rows->data() + i, &f, sizeof(float));
      }
      return true;
    }
    default:
      return false;
  }
}

// Rows per group of the trunk's routed FP4 experts. LFN_MOE_R=1 keeps them
// row-major; the grouped prefill route (LFN_FP4_PREFILL=w8a8) reads row-major.
std::uint32_t MoeRowGroup() {
  const char* route = std::getenv("LFN_FP4_PREFILL");
  if (route != nullptr && std::strcmp(route, "w8a8") == 0) {
    return 1;
  }
  const char* e = std::getenv("LFN_MOE_R");
  if (e == nullptr || e[0] == '\0') {
    return 2;
  }
  const int v = std::atoi(e);
  return v >= 2 && v <= 64 && (v & (v - 1)) == 0 ? static_cast<std::uint32_t>(v)
                                                 : 1;
}

// Compares a grouped tensor with its file bytes (LFN_MOE_R_CHECK=1).
bool RowGroupMatches(const DeviceTensor& d, const TensorRef& t) {
  const std::size_t size = t.SizeBytes();
  std::vector<std::uint8_t> host(size);
  if (hipMemcpy(host.data(), d.data, size, hipMemcpyDeviceToHost) !=
      hipSuccess) {
    return false;
  }
  const auto* file = static_cast<const std::uint8_t*>(t.data);
  const std::size_t tsz =
      t.type == core::GgmlType::kQ4_0_ROCMFP4_FAST ? 17 : 18;
  const std::size_t nb = t.cols / 32;
  const std::size_t rb = nb * tsz;
  const std::size_t rows = size / rb;
  const std::size_t group = d.row_group;
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t b = 0; b < nb; ++b) {
      const std::uint8_t* from = file + r * rb + b * tsz;
      const std::uint8_t* to = host.data() + (r / group) * group * rb +
                               b * group * tsz + (r % group) * tsz;
      if (std::memcmp(from, to, tsz) != 0) {
        return false;
      }
    }
  }
  return true;
}

struct Conversion {
  void* source;
  void* destination;
  std::size_t count;
};

/// Bytes of one device row. The LM heads keep their file format (Q8_0, Q6_K,
/// ROCmFP4) or are expanded to F32 on upload, so the device tensor -- not the
/// file it came from -- decides the row size. Unknown formats return 0.
std::size_t DeviceRowBytes(const DeviceTensor& t) noexcept {
  switch (t.type) {
    case core::GgmlType::kF32:
      return static_cast<std::size_t>(t.cols) * 4;
    case core::GgmlType::kF16:
    case core::GgmlType::kBF16:
      return static_cast<std::size_t>(t.cols) * 2;
    case core::GgmlType::kQ8_0:
      return static_cast<std::size_t>(t.cols / 32) * 34;
    case core::GgmlType::kQ4_K:
      return static_cast<std::size_t>(t.cols / 256) * 144;
    case core::GgmlType::kQ5_K:
      return static_cast<std::size_t>(t.cols / 256) * 176;
    case core::GgmlType::kQ6_K:
      return static_cast<std::size_t>(t.cols / 256) * 210;
    case core::GgmlType::kQ4_0_ROCMFP4:
      return static_cast<std::size_t>(t.cols / 32) * 18;
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
      return static_cast<std::size_t>(t.cols / 32) * 17;
    default:
      return 0;
  }
}

/// The trunk and the optional MTP block as one traversal's output.
struct Uploaded {
  DeviceTensor token_embd;
  DeviceTensor output;
  DeviceTensor mtp_output;
  DeviceTensor mtp_compact_proj;
  DeviceTensor mtp_compact_head;
  DeviceMixer hc_head;
  std::vector<DeviceLayer> layers;
  DeviceLayer mtp;
};

/// Walks the model's tensors in upload order. With `weights` null the walk
/// only measures: it sums the bytes every allocation would request and does
/// no device work, so the weight placement can be decided from the tensors.
struct Uploader {
  hip::WeightUpload& stager;
  const hip::WeightAllocator* weights;
  std::vector<Conversion>& conversions;
  std::vector<void*>& allocations;
  std::size_t& bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  bool ok{true};
  std::uint32_t shard_base{0};
  std::uint64_t requested{0};

  [[nodiscard]] bool Measuring() const noexcept { return weights == nullptr; }

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t size) {
    requested += size;
    if (Measuring()) {
      return hipSuccess;
    }
    return weights->Allocate(pointer, size);
  }

  DeviceTensor Copy(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok) {
      return d;
    }
    const std::size_t size = t.SizeBytes();
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes)");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    if (!stager.Copy(shard_base + t.shard, t.file_offset, size, ptr, error)) {
      Fail("upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return d;
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    if (t.type == core::GgmlType::kBF16 || t.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);
    }
    if (t.type == core::GgmlType::kQ8_0 && t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    // FP4 dense projections that take the int8 route
    // (ssm_out/attn_output at k=6144) stage their tiled Q8 activations in
    // s_.x_q8t, so their widths size it exactly like Q8_0's (+17.7 MB on
    // ROC: 2048x10240 tiled vs 2048x2560).
    if (IsRocmFp4(t.type) && t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    // The F16 K-quant dense route (SUPERROC_FN_KQ_DENSE) stages its rows in
    // the F16 input buffer.
    if ((t.type == core::GgmlType::kQ6_K || t.type == core::GgmlType::kQ4_K) &&
        t.experts == 1 && KqDenseInputs()) {
      max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);
    }
    // A Q6_K head kept on device (see copy_embedding) quantizes
    // its activations through the same Q8_1 slots, so its width sizes
    // them. The head gate is by role, so only the trunk/sidecar LM heads
    // reach Copy as Q6_K.
    if ((t.type == core::GgmlType::kQ6_K || t.type == core::GgmlType::kQ5_K ||
         t.type == core::GgmlType::kQ4_K) &&
        t.experts == 1) {
      // Qwen4's K-quant dense projections read the same Q8_1 slots.
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
  }

  // FLASHNEXT: upload rows already dequantised to F32 on the host (see
  // HostF32Rows). Same contract as Copy -- tail margin included so the
  // 256-wide GEMM tier's row over-read stays inside the allocation -- but
  // the payload comes from host memory instead of a mapped shard.
  DeviceTensor CopyHostF32(const TensorRef& t, const float* rows) {
    DeviceTensor d;
    if (t.empty() || !ok) {
      return d;
    }
    const std::size_t count =
        static_cast<std::size_t>(t.rows) * static_cast<std::size_t>(t.cols);
    const std::size_t size = count * sizeof(float);
    void* ptr = nullptr;
    if (hipMalloc(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("hipMalloc failed for host-converted " + std::string(t.name));
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    if (hipMemcpy(ptr, rows, size, hipMemcpyHostToDevice) != hipSuccess) {
      Fail("host-converted upload failed for " + std::string(t.name));
      return d;
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  // GGUF packs [fc_embedding | fc_hidden] across each row. Split on a
  // quantization-block boundary without dequantizing or changing any weight.
  void SplitMtpProjection(const TensorRef& t, DeviceTensor& embedding,
                          DeviceTensor& hidden) {
    if (t.empty() || !ok)
      return;
    // FLASHNEXT: the 2D split copies whole quantisation blocks per half-row;
    // an FP4 row splits byte-exactly only when each half starts on a
    // 32-value block boundary. (The shipped sidecar is Q8_0; this keeps a
    // future FP4 sidecar from splitting mid-block.)
    if (IsRocmFp4(t.type) && (t.cols / 2) % 32 != 0) {
      Fail("MTP projection split needs 32-aligned FP4 halves");
      return;
    }
    const auto combined = Copy(t);
    if (!ok || (!Measuring() && !stager.Finish(error))) {
      Fail("MTP projection upload failed");
      return;
    }
    const std::size_t row_bytes = t.SizeBytes() / t.rows / 2;
    const std::size_t part_bytes = row_bytes * t.rows;
    for (std::uint32_t part = 0; part < 2; ++part) {
      auto& dst = part == 0 ? embedding : hidden;
      dst = combined;
      dst.cols /= 2;
      if (Allocate(&dst.data, part_bytes + kTailMargin) != hipSuccess) {
        Fail("MTP split projection allocation failed");
        return;
      }
      if (Measuring()) {
        continue;
      }
      allocations.push_back(dst.data);
      bytes += part_bytes + kTailMargin;
      const auto* src =
          static_cast<const std::uint8_t*>(combined.data) + part * row_bytes;
      if (hipMemcpy2D(dst.data, row_bytes, src, 2 * row_bytes, row_bytes,
                      t.rows, hipMemcpyDeviceToDevice) != hipSuccess ||
          hipMemset(static_cast<std::uint8_t*>(dst.data) + part_bytes, 0,
                    kTailMargin) != hipSuccess) {
        Fail("MTP split projection copy failed");
        return;
      }
    }
    if (Measuring()) {
      return;
    }
    std::erase(allocations, combined.data);
    (void)hipFree(combined.data);
    bytes -= t.SizeBytes() + kTailMargin;
  }

  /// Uploads matrices of one type stacked along rows; every input shares
  /// `cols`. An F32 stack (router logits, GDN alpha/beta: the only
  /// unquantized projections) is narrowed to F16, which the wide-batch GEMM
  /// tier runs at speed. A Q8_0 stack merges projections of one input into
  /// a single decode GEMV.
  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    std::size_t rows = 0;
    std::size_t size = 0;
    const core::GgmlType type = (*parts.begin())->type;
    for (const TensorRef* t : parts) {
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0 &&
           type != core::GgmlType::kBF16 && !IsRocmFp4(type))) {
        Fail(
            "stacked upload needs F32, BF16, Q8_0 or ROCmFP4 tensors of one "
            "shape");
        return d;
      }
      rows += t->rows;
      size += t->SizeBytes();
    }
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (!Measuring()) {
      allocations.push_back(ptr);
      bytes += size + kTailMargin;
      std::size_t offset = 0;
      for (const TensorRef* t : parts) {
        if (!stager.Copy(shard_base + t->shard, t->file_offset, t->SizeBytes(),
                         static_cast<std::uint8_t*>(ptr) + offset, error)) {
          Fail("upload failed for " + std::string(t->name));
          return d;
        }
        offset += t->SizeBytes();
      }
    }
    if (type == core::GgmlType::kQ8_0 || type == core::GgmlType::kBF16 ||
        IsRocmFp4(type)) {
      if (Measuring()) {
        return d;
      }
      (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0,
                           kTailMargin, nullptr);
      d.data = ptr;
      d.type = type;
      d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
      d.rows = static_cast<std::uint32_t>(rows);
      // FLASHNEXT: FP4 stacks stay raw -- no half conversion, no Q8 GEMV
      // tier bookkeeping. Rows are whole blocks, so concatenation is
      // byte-exact and the executor's FP4 Dense reads the pair as one
      // matrix whose output rows split alpha|beta.
      if (type == core::GgmlType::kQ8_0) {
        max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      }
      // Qwen4's BF16 beta|alpha rows stack raw, like the Q8_0 pairs.
      if (type == core::GgmlType::kBF16) {
        max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
      }
      return d;
    }
    const std::size_t count = size / sizeof(float);
    void* half = nullptr;
    if (Allocate(&half, count * sizeof(std::uint16_t) + kTailMargin) !=
        hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(half);
    bytes += count * sizeof(std::uint16_t) + kTailMargin;
    // Keep the small F32 stacks until the disk pipeline drains. Converting
    // each router immediately would serialize every layer's uploads.
    conversions.push_back({ptr, half, count});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(half) + count * 2, 0,
                         kTailMargin, nullptr);
    d.data = half;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
    d.rows = static_cast<std::uint32_t>(rows);
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    return d;
  }

  // A BF16 projection quantized to Q8_0 on the host (SUPERROC_FN_HC_Q8).
  DeviceTensor CopyHostQ8_0(const TensorRef& t) {
    if (t.empty() || !ok || t.cols % 32 != 0 || t.experts > 1) {
      return Copy(t);
    }
    if (Measuring()) {
      // The converted copy gets its own allocation below, outside the
      // measured weight pool: the measuring pass counts nothing for it.
      return DeviceTensor{};
    }
    std::vector<float> rows;
    if (!HostF32Rows(t, &rows)) {
      Fail("host dequantisation failed for " + std::string(t.name));
      return DeviceTensor{};
    }
    const std::size_t row_bytes = static_cast<std::size_t>(t.cols) / 32 * 34;
    const std::size_t size = row_bytes * static_cast<std::size_t>(t.rows);
    std::vector<std::uint8_t> q(size);
    for (std::size_t r = 0; r < static_cast<std::size_t>(t.rows); ++r) {
      QuantizeRowQ8_0(rows.data() + r * t.cols, q.data() + r * row_bytes,
                      t.cols);
    }
    DeviceTensor d;
    void* ptr = nullptr;
    if (hipMalloc(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("hipMalloc failed for Q8_0-converted " + std::string(t.name));
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    if (hipMemcpy(ptr, q.data(), size, hipMemcpyHostToDevice) != hipSuccess) {
      Fail("Q8_0-converted upload failed for " + std::string(t.name));
      return d;
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    d.type = core::GgmlType::kQ8_0;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = 1;
    max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    return d;
  }

  // Set from the trunk before any mixer is uploaded: only a trunk whose own
  // mixers are BF16 converts, and then its MTP block's mixers convert with
  // it. A file that stores the trunk's mixers as Q8_0 keeps every mixer
  // (the MTP sidecar's included) exactly as stored.
  bool mixers_q8 = false;

  DeviceTensor MixerProjection(const TensorRef& t) {
    if (!mixers_q8 || t.type != core::GgmlType::kBF16) {
      return Copy(t);
    }
    static bool said = false;
    if (!said && !Measuring()) {
      said = true;
      std::fprintf(stderr,
                   "SUPERROC_FN_HC_Q8 on (BF16 mixer projections quantized to "
                   "Q8_0 on upload; =0 keeps BF16)\n");
    }
    return CopyHostQ8_0(t);
  }

  // Optional side views. Charge every allocation in the normal two-pass pool.
  // SUPERROC_Q4_ATTN91=1: attention layers pack their output projection
  // (2048 x 4096 FAST, the SSM output's shape) for the same int8 route.
  static bool AttnOut91() {
    static const bool on = [] {
      const char* e = std::getenv("SUPERROC_Q4_ATTN91");
      const bool set = e != nullptr && e[0] == '1' && e[1] == '\0';
      if (set)
        std::fprintf(stderr,
                     "SUPERROC_Q4_ATTN91 1 (attention output on the packed "
                     "int8 route)\n");
      return set;
    }();
    return on;
  }

  void Upload91(const TensorRef& t, const void*& dest, bool hc) {
    if (!ok || t.empty() || t.experts != 1 ||
        t.type !=
            (hc ? core::GgmlType::kQ8_0 : core::GgmlType::kQ4_0_ROCMFP4_FAST) ||
        t.rows != (hc ? 256u : 2048u) || t.cols != (hc ? 8192u : 4096u) ||
        t.RowBytes() != (hc ? 8704u : 2176u) ||
        t.SizeBytes() != t.rows * t.RowBytes())
      return;
    const auto size = core::down91::Bytes(hc);
    void* ptr = nullptr;
    if (Allocate(&ptr, size) != hipSuccess) {
      Fail("Q4_DOWN91 allocation failed");
    } else if (!Measuring()) {
      allocations.push_back(ptr);
      bytes += size;
      std::vector<std::uint8_t> packed(size);
      core::down91::Pack(packed.data(), t.data, hc);
      if (hipMemcpy(ptr, packed.data(), size, hipMemcpyHostToDevice) !=
          hipSuccess)
        Fail("Q4_DOWN91 upload failed");
      else
        dest = ptr;
    }
  }

  unsigned hc48_count = 0;
  unsigned q4up62_count = 0;
  unsigned q4inject85_count = 0;
  DeviceMixer Mixer(const HcMixer& m) {
    DeviceMixer d{
        Copy(m.norm), MixerProjection(m.down), MixerProjection(m.up), {}};
    const int mode = hc48::Mode();
    const bool pack56 = hc56::Mode() && !mode && !m.inject.empty() &&
                        m.inject.type == core::GgmlType::kF32 &&
                        m.inject.rows == 4 && m.inject.cols == 10240;
    if (ok && (mode || pack56) && shard_base == 0 &&
        hc48_count < hc48::kLimit && !m.down.empty() && !m.up.empty() &&
        m.down.type == core::GgmlType::kQ8_0 && m.up.type == m.down.type &&
        m.down.experts == 1 && m.up.experts == 1 && m.down.rows == 320 &&
        m.down.cols == 10240 && m.up.rows == 10240 && m.up.cols == 320 &&
        m.down.SizeBytes() == hc48::kBytes &&
        m.up.SizeBytes() == hc48::kBytes) {
      ++hc48_count;
      const auto upload = [&](const TensorRef& tensor, const void*& dest) {
        if (!ok)
          return;
        void* ptr = nullptr;
        if (Allocate(&ptr, hc48::kBytes) != hipSuccess) {
          Fail(pack56 ? "FUSE56 mixer allocation failed"
                      : "HC48 mixer allocation failed");
        } else if (!Measuring()) {
          allocations.push_back(ptr);
          bytes += hc48::kBytes;
          std::vector<std::uint8_t> packed(hc48::kBytes);
          if (pack56)
            hc56::Pack(packed.data(), tensor.data);
          else
            hc48::Pack(packed.data(), tensor.data);
          if (hipMemcpy(ptr, packed.data(), packed.size(),
                        hipMemcpyHostToDevice) != hipSuccess)
            Fail(pack56 ? "FUSE56 mixer upload failed"
                        : "HC48 mixer upload failed");
          else
            dest = ptr;
        }
      };
      if (mode & 1)
        upload(m.down, d.down48);
      if (mode & 2)
        upload(m.up, d.up48);
      if (pack56)
        upload(m.up, d.up56);
    }
    static const bool enable85 = hc85::Mode('m') || hc85::Mode('v');
    if (ok && enable85 && shard_base == 0 && q4inject85_count < 80 &&
        !m.down.empty() && !m.up.empty() && !m.inject.empty() &&
        m.down.type == core::GgmlType::kQ8_0 && m.up.type == m.down.type &&
        m.inject.type == m.down.type && m.down.experts == 1 &&
        m.up.experts == 1 && m.inject.experts == 1 && m.down.rows == 256 &&
        m.down.cols == 8192 && m.up.rows == 8192 && m.up.cols == 256 &&
        m.inject.rows == 4 && m.inject.cols == 8192 &&
        m.inject.SizeBytes() == hc85::kBytes) {
      ++q4inject85_count;
      void* ptr = nullptr;
      if (Allocate(&ptr, hc85::kBytes) != hipSuccess) {
        Fail("Q4_HC85 view allocation failed");
      } else if (!Measuring()) {
        allocations.push_back(ptr);
        bytes += hc85::kBytes;
        std::vector<std::uint8_t> packed(hc85::kBytes);
        if (!hc85::Pack(packed.data(), m.inject.data)) {
          Fail("Q4_HC85 non-finite scale");
        } else if (hipMemcpy(ptr, packed.data(), packed.size(),
                             hipMemcpyHostToDevice) != hipSuccess) {
          Fail("Q4_HC85 upload failed");
        } else {
          d.inject85 = ptr;
        }
      }
    }
    // Native Qwen4 stores the last four rows of the down tensor as
    // Q8_0 inject rows. Keep the original F32 expansion below.
    if (ok && (q4mix62::Mode() & 1) && shard_base == 0 && q4up62_count < 80 &&
        !m.down.empty() && !m.up.empty() && !m.inject.empty() &&
        m.down.type == core::GgmlType::kQ8_0 && m.up.type == m.down.type &&
        m.inject.type == m.down.type && m.down.experts == 1 &&
        m.up.experts == 1 && m.down.cols == 8192 && m.down.rows == 256 &&
        m.up.cols == 256 && m.up.rows == 8192 && m.inject.rows == 4 &&
        m.inject.cols == 8192 && m.up.SizeBytes() == q4mix62::kBytes) {
      ++q4up62_count;
      void* ptr = nullptr;
      if (Allocate(&ptr, q4mix62::kBytes) != hipSuccess) {
        Fail("Q4MIX62 allocation failed");
      } else if (!Measuring()) {
        allocations.push_back(ptr);
        bytes += q4mix62::kBytes;
        std::vector<std::uint8_t> packed(q4mix62::kBytes);
        q4mix62::Pack(packed.data(), m.up.data);
        if (hipMemcpy(ptr, packed.data(), packed.size(),
                      hipMemcpyHostToDevice) != hipSuccess)
          Fail("Q4MIX62 upload failed");
        else
          d.up62 = ptr;
      }
    }
    // Qwen4 GGUFs merge the inject rows into the down projection, so they
    // arrive as BF16 or Q8_0 views. Four rows: expand them to F32 so the
    // combines apply them like Flash-Next's F32 inject (exact widening).
    if (!m.inject.empty() && m.inject.type != core::GgmlType::kF32 &&
        (m.inject.type == core::GgmlType::kBF16 ||
         m.inject.type == core::GgmlType::kQ8_0)) {
      // The expanded rows get their own allocation in the real pass, so the
      // measure pass plans no pool bytes for them.
      if (Measuring()) {
        return d;
      }
      std::vector<float> rows;
      if (!HostF32Rows(m.inject, &rows)) {
        Fail("inject expansion failed for " + std::string(m.inject.name));
        return d;
      }
      d.inject = CopyHostF32(m.inject, rows.data());
      return d;
    }
    d.inject = Copy(m.inject);
    return d;
  }

  DeviceLayer Layer(const LayerWeights& l, unsigned mask48 = 0,
                    unsigned mode69 = 0) {
    DeviceLayer d;
    d.linear = l.linear;
    d.hc_attn = Mixer(l.hc_attn);
    d.hc_ffn = Mixer(l.hc_ffn);
    // Projections of one input are stacked into one Q8_0 GEMV where the
    // quantization allows; otherwise they stay separate.
    const auto stackable = [](std::initializer_list<const TensorRef*> parts) {
      for (const TensorRef* t : parts) {
        if (t->empty() || t->type != core::GgmlType::kQ8_0 ||
            t->cols != (*parts.begin())->cols) {
          return false;
        }
      }
      return true;
    };
    // Qwen4 GGUFs merge qkv and gate into one K-quant tensor whose two views
    // are adjacent in the file: upload it whole as the stacked input (one
    // projection, rows qkv then gate, exactly as Stack lays them out).
    const bool merged_kquant =
        l.linear && !l.ssm_qkv.empty() && !l.ssm_gate.empty() &&
        l.ssm_qkv.type == l.ssm_gate.type &&
        (l.ssm_qkv.type == core::GgmlType::kQ4_K ||
         l.ssm_qkv.type == core::GgmlType::kQ5_K ||
         l.ssm_qkv.type == core::GgmlType::kQ6_K) &&
        l.ssm_qkv.cols == l.ssm_gate.cols && l.ssm_qkv.experts == 1 &&
        l.ssm_qkv.shard == l.ssm_gate.shard &&
        l.ssm_gate.file_offset ==
            l.ssm_qkv.file_offset + l.ssm_qkv.SizeBytes() &&
        static_cast<const std::uint8_t*>(l.ssm_gate.data) ==
            static_cast<const std::uint8_t*>(l.ssm_qkv.data) +
                l.ssm_qkv.SizeBytes();
    // The Qwen4 pair shares one FP4 encoding and both row counts are
    // whole two-row GEMV groups. Keep the per-matrix views for every other
    // consumer. The measurement walk must request this same allocation.
    static const bool verify_reuse = [] {
      const char* e = std::getenv("SUPERROC_FN_VERIFY_REUSE");
      return e && e[0] == '1' && e[1] == '\0';
    }();
    if (verify_reuse && l.linear && !l.ssm_qkv.empty() && !l.ssm_gate.empty() &&
        l.ssm_qkv.cols == 2048 && l.ssm_gate.cols == 2048 &&
        l.ssm_qkv.rows == 8192 && l.ssm_gate.rows == 4096 &&
        l.ssm_qkv.experts == 1 && l.ssm_gate.experts == 1 &&
        l.ssm_qkv.type == l.ssm_gate.type && IsRocmFp4(l.ssm_qkv.type)) {
      d.ssm_verify = Stack({&l.ssm_qkv, &l.ssm_gate});
      if (!d.ssm_verify.empty()) {
        d.ssm_qkv = d.ssm_gate = d.ssm_verify;
        d.ssm_qkv.rows = static_cast<std::uint32_t>(l.ssm_qkv.rows);
        d.ssm_gate.rows = static_cast<std::uint32_t>(l.ssm_gate.rows);
        d.ssm_gate.data = static_cast<std::uint8_t*>(d.ssm_verify.data) +
                          l.ssm_qkv.SizeBytes();
        max_q8_cols = std::max<std::size_t>(max_q8_cols, d.ssm_verify.cols);
      }
    } else if (l.linear && stackable({&l.ssm_qkv, &l.ssm_gate})) {
      d.ssm_in = Stack({&l.ssm_qkv, &l.ssm_gate});
    } else if (merged_kquant) {
      TensorRef both = l.ssm_qkv;
      both.rows += l.ssm_gate.rows;
      d.ssm_in = Copy(both);
    } else {
      d.ssm_qkv = Copy(l.ssm_qkv);
      d.ssm_gate = Copy(l.ssm_gate);
    }
    if (mode69 && l.linear) {
      const auto upload69 = [&](const void*& target, bool input) {
        if (!ok)
          return;
        void* ptr = nullptr;
        const auto size =
            input ? core::q4dense69::kBytes : core::q4dense69::kOutBytes;
        if (Allocate(&ptr, size) != hipSuccess) {
          Fail("allocation failed for Qwen4 DENSE69");
        } else if (!Measuring()) {
          allocations.push_back(ptr);
          bytes += size;
          std::vector<std::uint8_t> packed(size);
          if (input)
            core::q4dense69::Pack(packed.data(), l.ssm_qkv.data,
                                  l.ssm_gate.data);
          else
            core::attn48::Pack(packed.data(), l.ssm_out.data, 2048 * 128,
                               false);
          if (hipMemcpy(ptr, packed.data(), size, hipMemcpyHostToDevice) !=
              hipSuccess)
            Fail("upload failed for Qwen4 DENSE69");
          else
            target = ptr;
        }
      };
      if ((mode69 & 1) && !l.ssm_qkv.empty() && !l.ssm_gate.empty() &&
          l.ssm_qkv.type == core::GgmlType::kQ4_0_ROCMFP4 &&
          l.ssm_gate.type == l.ssm_qkv.type && l.ssm_qkv.experts == 1 &&
          l.ssm_gate.experts == 1 && l.ssm_qkv.cols == 2048 &&
          l.ssm_gate.cols == 2048 && l.ssm_qkv.rows == 8192 &&
          l.ssm_gate.rows == 4096 && l.ssm_qkv.RowBytes() == 1152 &&
          l.ssm_gate.RowBytes() == 1152)
        upload69(d.dense69, true);
      if ((mode69 & 2) && !l.ssm_out.empty() &&
          l.ssm_out.type == core::GgmlType::kQ4_0_ROCMFP4_FAST &&
          l.ssm_out.experts == 1 && l.ssm_out.rows == 2048 &&
          l.ssm_out.cols == 4096 && l.ssm_out.RowBytes() == 2176)
        upload69(d.out69, false);
    }
    static const bool dense47 = [] {
      for (const char* key : {"SUPERROC_FN_DENSE47", "SUPERROC_FN_DENSE31",
                              "SUPERROC_FN_ALPHA32"}) {
        const char* v = std::getenv(key);
        if (!v || v[0] != '1' || v[1])
          return false;
      }
      return true;
    }();
    if (ok && dense47 && l.linear && !l.ssm_qkv.empty() &&
        !l.ssm_gate.empty() &&
        l.ssm_qkv.type == core::GgmlType::kQ4_0_ROCMFP4_FAST &&
        l.ssm_gate.type == l.ssm_qkv.type && l.ssm_qkv.experts == 1 &&
        l.ssm_gate.experts == 1 && l.ssm_qkv.cols == 2560 &&
        l.ssm_gate.cols == 2560 && l.ssm_qkv.rows == 10240 &&
        l.ssm_gate.rows == 6144 && l.ssm_qkv.RowBytes() == 1360 &&
        l.ssm_gate.RowBytes() == 1360) {
      // Charge the copy to the normal pool in both measurement and upload.
      // Keep the original files and resident prefill views intact.
      void* ptr = nullptr;
      constexpr auto size = core::dense47::kBytes;
      if (Allocate(&ptr, size) != hipSuccess) {
        Fail("allocation failed for dense47 linear projection");
      } else if (!Measuring()) {
        allocations.push_back(ptr);
        bytes += size;
        std::vector<std::uint8_t> packed(size);
        core::dense47::Pack(packed.data(), l.ssm_qkv.data, l.ssm_gate.data);
        if (hipMemcpy(ptr, packed.data(), size, hipMemcpyHostToDevice) !=
            hipSuccess)
          Fail("upload failed for dense47 linear projection");
        else
          d.dense47 = ptr;
      }
    }
    d.ssm_conv1d = Copy(l.ssm_conv1d);
    if (l.linear) {
      d.ssm_alpha_beta = Stack({&l.ssm_alpha, &l.ssm_beta});
    }
    d.ssm_dt = Copy(l.ssm_dt);
    d.ssm_a = Copy(l.ssm_a);
    d.ssm_norm = Copy(l.ssm_norm);
    d.ssm_out = Copy(l.ssm_out);
    if (!l.linear && stackable({&l.attn_q, &l.attn_k, &l.attn_v})) {
      d.attn_qkv = Stack({&l.attn_q, &l.attn_k, &l.attn_v});
    } else {
      d.attn_q = Copy(l.attn_q);
      d.attn_k = Copy(l.attn_k);
      d.attn_v = Copy(l.attn_v);
    }
    d.attn_out = Copy(l.attn_out);
    if (mask48) {
      auto upload48 = [&](const TensorRef& t, const void*& dst, bool q8,
                          unsigned cols, unsigned rows) {
        const auto type =
            q8 ? core::GgmlType::kQ8_0 : core::GgmlType::kQ4_0_ROCMFP4_FAST;
        if (!ok || t.empty() || t.type != type || t.experts != 1 ||
            t.cols != cols || t.rows != rows ||
            t.RowBytes() != cols / 32 * (q8 ? 34 : 17))
          return;
        const std::size_t size = t.RowBytes() * rows;
        void* ptr = nullptr;
        if (Allocate(&ptr, size) != hipSuccess) {
          Fail("allocation failed for ATTN48 projection");
        } else if (!Measuring()) {
          allocations.push_back(ptr);
          bytes += size;
          std::vector<std::uint8_t> packed(size);
          core::attn48::Pack(packed.data(), t.data, rows * (cols / 32), q8);
          if (hipMemcpy(ptr, packed.data(), size, hipMemcpyHostToDevice) !=
              hipSuccess)
            Fail("upload failed for ATTN48 projection");
          else
            dst = ptr;
        }
      };
      if (l.linear) {
        if (mask48 & 1)
          upload48(l.ssm_out, d.ssm48, false, 6144, 2560);
      } else {
        if (mask48 & 4)
          upload48(l.attn_out, d.out48, true, 6144, 2560);
        if (!stackable({&l.attn_q, &l.attn_k, &l.attn_v})) {
          if (mask48 & 2)
            upload48(l.attn_q, d.q48, false, 2560, 12288);
          if (mask48 & 8) {
            upload48(l.attn_k, d.k48, true, 2560, 512);
            upload48(l.attn_v, d.v48, true, 2560, 512);
          }
        }
      }
    }
    d.attn_q_norm = Copy(l.attn_q_norm);
    d.attn_k_norm = Copy(l.attn_k_norm);
    d.indexer_q = Copy(l.indexer_q);
    d.indexer_k = Copy(l.indexer_k);
    d.indexer_q_norm = Copy(l.indexer_q_norm);
    d.indexer_k_norm = Copy(l.indexer_k_norm);
    d.ple_key = Copy(l.ple_key);
    d.ple_value = Copy(l.ple_value);
    d.ple_norm_key = Copy(l.ple_norm_key);
    d.ple_norm_query = Copy(l.ple_norm_query);
    d.ple_norm_conv = Copy(l.ple_norm_conv);
    // FLASHNEXT: the ROC artifact stores ple_conv1d as F16 but the conv
    // kernel reads float taps; expand on the host before uploading.
    if ((l.ple_conv1d.type == core::GgmlType::kF16 ||
         l.ple_conv1d.type == core::GgmlType::kBF16) &&
        !l.ple_conv1d.empty()) {
      std::vector<float> conv;
      if (!HostF32Rows(l.ple_conv1d, &conv)) {
        Fail("ple_conv1d F16/BF16 conversion failed");
      } else {
        d.ple_conv1d = CopyHostF32(l.ple_conv1d, conv.data());
      }
    } else {
      d.ple_conv1d = Copy(l.ple_conv1d);
    }
    d.router = Stack({&l.router, &l.shexp_gate_inp});
    d.ffn_gate_exps = Copy(l.ffn_gate_exps);
    d.ffn_up_exps = Copy(l.ffn_up_exps);
    d.ffn_down_exps = Copy(l.ffn_down_exps);
    d.shexp_gate = Copy(l.shexp_gate);
    d.shexp_up = Copy(l.shexp_up);
    d.shexp_down = Copy(l.shexp_down);
    d.nextn_enorm = Copy(l.nextn_enorm);
    d.nextn_hnorm = Copy(l.nextn_hnorm);
    SplitMtpProjection(l.nextn_eh_proj, d.nextn_fc_embedding,
                       d.nextn_fc_hidden);
    d.nextn_head = Mixer(l.nextn_head);
    return d;
  }

  Uploaded Model(const ModelWeights& w, const MtpWeights* mtp,
                 std::uint32_t trunk_shards) {
    Uploaded u;
    std::vector<float> host_rows;
    // FLASHNEXT: host-dequantise the ROC artifact's Q5_K embedding (and any
    // Q6_K tensor the head gate below declines) into F32 device tensors; the
    // tied-weight shortcut keys on the host refs, before any conversion.
    // A Q6_K output.weight otherwise stays quantized on
    // device and the head runs through the Q6_K GEMV. The gate is by role —
    // only the trunk/sidecar LM heads keep Q6_K, every token_embd expands
    // exactly as before — and by shape (K a multiple of 256), else the old
    // F32 expand runs as a fallback. The Q8_0 head path is untouched.
    const auto copy_embedding = [&](const TensorRef& t, bool is_head) {
      if (LfxKeepQ6KHead(t.type, t.cols, is_head, LfxQ6KHead())) {
        return Copy(t);
      }
      // A ROCmFP4 table is expanded only in its embedding role: an FP4
      // output head stays packed and runs through the FP4 head readers.
      const bool fp4_embedding =
          !is_head && (t.type == core::GgmlType::kQ4_0_ROCMFP4 ||
                       t.type == core::GgmlType::kQ4_0_ROCMFP4_FAST);
      if (t.type == core::GgmlType::kQ4_K || t.type == core::GgmlType::kQ5_K ||
          t.type == core::GgmlType::kQ6_K || fp4_embedding) {
        // The real pass expands the table to host F32 and uploads it into
        // its own allocation: the measure pass plans no pool bytes for it.
        if (Measuring()) {
          return DeviceTensor{};
        }
        if (!HostF32Rows(t, &host_rows)) {
          Fail("host dequantisation failed for " + std::string(t.name));
          return DeviceTensor{};
        }
        return CopyHostF32(t, host_rows.data());
      }
      return Copy(t);
    };
    u.token_embd = copy_embedding(w.token_embd, false);
    u.output = w.output.data == w.token_embd.data
                   ? u.token_embd
                   : copy_embedding(w.output, true);
    mixers_q8 = HcQ8On() && !w.layers.empty() &&
                w.layers[0].hc_ffn.down.type == core::GgmlType::kBF16;
    u.hc_head = Mixer(w.hc_head);
    // Measure and reserve the same optional view on both upload passes.
    // It is filled from the original grouped tensors after staging completes.
    const auto exact = [](const char* key, const char* value) {
      const char* e = std::getenv(key);
      return e && std::strcmp(e, value) == 0;
    };
    static const unsigned requested74 = []() -> unsigned {
      const char* v = std::getenv("SUPERROC_Q4_ROUTE74");
      return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0] - '0' : 0;
    }();
    const unsigned mode74 =
        requested74 && MoeRowGroup() == 2 && w.layers.size() == 40 &&
                w.config.hidden_size == 2048 && w.config.num_experts == 256 &&
                w.config.expert_ff == 512
            ? requested74
            : 0;
    // The optional 40-layer view adds 15.9375 GiB. Require the entire
    // fixed shape and dispatch policy before reserving any extra memory.
    constexpr std::size_t blocks129 = std::size_t{256} * 512 * 2048 / 32;
    constexpr std::size_t bytes129 = blocks129 * 17;
    const auto eligible129 = [](const TensorRef& t, unsigned rows,
                                unsigned cols) {
      return !t.empty() && t.type == core::GgmlType::kQ4_0_ROCMFP4_FAST &&
             t.experts == 256 && t.rows == rows && t.cols == cols &&
             t.RowBytes() == (cols / 32) * 17 && t.SizeBytes() == bytes129;
    };
    const bool panel129 =
        exact("SUPERROC_Q4_PANEL129", "1") &&
        exact("SUPERROC_Q4_BATCH_EXPERT128", "1") &&
        exact("SUPERROC_Q4_WIDE65", "3") &&
        exact("SUPERROC_Q4_VERIFY83", "2") &&
        !std::getenv("SUPERROC_MOE_ONCE_MIN_ROWS") &&
        (!std::getenv("SUPERROC_MOE_READ_ONCE") ||
         exact("SUPERROC_MOE_READ_ONCE", "1")) &&
        MoeRowGroup() == 2 && w.layers.size() == 40 &&
        w.config.hidden_size == 2048 && w.config.num_experts == 256 &&
        w.config.expert_ff == 512 && w.config.num_experts_used == 8 &&
        w.config.num_experts_file >= 8 &&
        std::all_of(w.layers.begin(), w.layers.end(), [&](const auto& l) {
          return eligible129(l.ffn_gate_exps, 512, 2048) &&
                 eligible129(l.ffn_up_exps, 512, 2048) &&
                 eligible129(l.ffn_down_exps, 2048, 512);
        });
    std::vector<std::uint8_t> plane129;
    const auto upload129 = [&](const TensorRef& t, const void*& dest) {
      if (!ok)
        return;
      void* ptr = nullptr;
      if (Allocate(&ptr, bytes129) != hipSuccess) {
        Fail("Q4_PANEL129 allocation failed for " + std::string(t.name));
        return;
      }
      if (Measuring())
        return;
      allocations.push_back(ptr);
      bytes += bytes129;
      // Mapped type-101 blocks are in file order, before device row
      // grouping. Copy all 16 code bytes verbatim and keep the original
      // UE4M3 scale at the same linear block index in the second plane.
      plane129.resize(bytes129);
      const auto* src = static_cast<const std::uint8_t*>(t.data);
      auto* codes = plane129.data();
      auto* scales = codes + blocks129 * 16;
      for (std::size_t i = 0; i < blocks129; ++i) {
        std::memcpy(codes + i * 16, src + i * 17, 16);
        scales[i] = src[i * 17 + 16];
      }
      if (hipMemcpy(ptr, codes, bytes129, hipMemcpyHostToDevice) !=
          hipSuccess) {
        Fail("Q4_PANEL129 upload failed for " + std::string(t.name));
        return;
      }
      dest = ptr;
    };
    const bool expert48 = exact("SUPERROC_FN_EXPERT48", "1") &&
                          exact("SUPERROC_FN_HALF37", "3") &&
                          exact("SUPERROC_FN_ROUTED31", "1") &&
                          exact("SUPERROC_FN_PACK32", "1") &&
                          exact("SUPERROC_FN_XPERT_THIN", "1") &&
                          MoeRowGroup() == 2;
    constexpr std::size_t view_bytes = std::size_t{512} * 640 * 80 * 34;
    constexpr std::size_t max_views = 10;
    static_assert(view_bytes == 850 * 1024 * 1024);
    std::size_t views = 0;
    // Trunk only. Restrict the model and layer counts to bound extra memory.
    static const unsigned bits48 = []() -> unsigned {
      const char* p = std::getenv("SUPERROC_FN_ATTN48");
      if (!p || *p < '1' || *p > '9')
        return 0;
      unsigned bits = 0;
      for (; *p; ++p) {
        if (*p < '0' || *p > '9')
          return 0;
        bits = bits * 10 + (*p - '0');
        if (bits > 15)
          return 0;
      }
      return bits;
    }();
    static const unsigned requested69 = []() -> unsigned {
      const char* p = std::getenv("SUPERROC_Q4_DENSE69");
      return p && p[0] >= '1' && p[0] <= '3' && !p[1] ? p[0] - '0' : 0;
    }();
    bool view78 = false;
    const bool expand86 = core::ssm86::Mode() != 0;
    if ((expand86 || core::ssm78::Mode()) && w.config.hidden_size == 2048 &&
        w.config.num_experts == 256 && w.layers.size() == 40) {
      unsigned linear = 0;
      for (const auto& layer : w.layers)
        linear += layer.linear;
      view78 = linear == 30;
    }
    unsigned count78 = 0;
    unsigned mode69 = 0;
    if (requested69 && w.config.hidden_size == 2048 &&
        w.config.num_experts == 256 && w.layers.size() == 40) {
      unsigned linear = 0;
      for (const auto& layer : w.layers)
        linear += layer.linear;
      if (linear == 30)
        mode69 = requested69;
    }
    unsigned mask48 = 0;
    if (bits48 && w.config.hidden_size == 2560 && w.config.num_experts == 512 &&
        w.layers.size() == 48) {
      int linear = 0;
      for (const auto& layer : w.layers)
        linear += layer.linear;
      if (linear == 36)
        mask48 = bits48;
    }
    unsigned mask91 = 0;
    if (core::down91::Mode() && shard_base == 0 &&
        w.config.hidden_size == 2048 && w.config.num_experts == 256 &&
        w.layers.size() == 40) {
      unsigned linear = 0;
      for (const auto& l : w.layers)
        linear += l.linear;
      if (linear == 30)
        mask91 = core::down91::Mode();
    }
    u.layers.reserve(w.layers.size());
    for (const auto& l : w.layers) {
      u.layers.push_back(Layer(l, mask48, mode69));
      if ((mask91 & 1u) && l.linear)
        Upload91(l.ssm_out, u.layers.back().down91, false);
      if ((mask91 & 1u) && !l.linear && AttnOut91())
        Upload91(l.attn_out, u.layers.back().down91, false);
      if (mask91 & 2u) {
        Upload91(l.hc_attn.down, u.layers.back().hc_attn.down91, true);
        Upload91(l.hc_ffn.down, u.layers.back().hc_ffn.down91, true);
      }
      if (ok && view78 && l.linear && !l.ssm_qkv.empty() &&
          !l.ssm_gate.empty() &&
          l.ssm_qkv.type == core::GgmlType::kQ4_0_ROCMFP4 &&
          l.ssm_gate.type == l.ssm_qkv.type && l.ssm_qkv.experts == 1 &&
          l.ssm_gate.experts == 1 && l.ssm_qkv.cols == 2048 &&
          l.ssm_gate.cols == 2048 && l.ssm_qkv.rows == 8192 &&
          l.ssm_gate.rows == 4096 && l.ssm_qkv.RowBytes() == 1152 &&
          l.ssm_gate.RowBytes() == 1152 &&
          l.ssm_qkv.SizeBytes() == 8192u * 1152 &&
          l.ssm_gate.SizeBytes() == 4096u * 1152) {
        void* ptr = nullptr;
        const auto size = expand86 ? core::ssm86::kSize : core::ssm78::kSize;
        if (Allocate(&ptr, size) != hipSuccess) {
          Fail(expand86 ? "allocation failed for Q4_SSM86"
                        : "allocation failed for Q4_SSM78");
        } else if (!Measuring()) {
          allocations.push_back(ptr);
          bytes += size;
          std::vector<std::uint8_t> packed(size);
          if (expand86)
            core::ssm86::Pack(packed.data(), l.ssm_qkv.data, l.ssm_gate.data);
          else
            core::ssm78::Pack(packed.data(), l.ssm_qkv.data, l.ssm_gate.data);
          if (hipMemcpy(ptr, packed.data(), size, hipMemcpyHostToDevice) !=
              hipSuccess) {
            Fail(expand86 ? "upload failed for Q4_SSM86"
                          : "upload failed for Q4_SSM78");
          } else {
            u.layers.back().ssm78 = ptr;
            ++count78;
          }
        }
      }
      const auto& g = l.ffn_gate_exps;
      const auto& up = l.ffn_up_exps;
      const auto& down = l.ffn_down_exps;
      if (panel129) {
        auto& layer = u.layers.back();
        upload129(g, layer.gate129);
        upload129(up, layer.up129);
        upload129(down, layer.down129);
      }
      if (ok && mode74 && !g.empty() && !up.empty() && !down.empty() &&
          g.type == core::GgmlType::kQ4_0_ROCMFP4_FAST && g.type == up.type &&
          down.type == g.type && g.experts == 256 && up.experts == 256 &&
          down.experts == 256 && g.rows == 512 && up.rows == 512 &&
          down.rows == 2048 && g.cols == 2048 && up.cols == 2048 &&
          down.cols == 512 && g.SizeBytes() == route74::kOne &&
          up.SizeBytes() == route74::kOne &&
          down.SizeBytes() == route74::kOne) {
        const auto allocate74 = [&](void*& dst, std::size_t size) {
          void* ptr = nullptr;
          if (!ok)
            return;
          if (Allocate(&ptr, size) != hipSuccess) {
            Fail("Q4_ROUTE74 prefill view allocation failed");
          } else if (!Measuring()) {
            allocations.push_back(ptr);
            bytes += size;
            dst = ptr;
          }
        };
        if (mode74 & 1)
          allocate74(u.layers.back().pair74, 2 * route74::kOne);
        if (mode74 & 2)
          allocate74(u.layers.back().down74, route74::kOne);
      }
      if (ok && expert48 && views < max_views && !g.empty() && !up.empty() &&
          !down.empty() && g.type == core::GgmlType::kQ4_0_ROCMFP4_FAST &&
          up.type == g.type && down.type == g.type && g.experts == 512 &&
          up.experts == 512 && down.experts == 512 && g.rows == 640 &&
          up.rows == 640 && down.rows == 2560 && g.cols == 2560 &&
          up.cols == 2560 && down.cols == 640 && g.RowBytes() == 1360 &&
          up.RowBytes() == 1360) {
        void* ptr = nullptr;
        if (Allocate(&ptr, view_bytes) != hipSuccess) {
          Fail("EXPERT48 gate and up allocation failed");
        } else {
          ++views;
          if (!Measuring()) {
            allocations.push_back(ptr);
            bytes += view_bytes;
            u.layers.back().gu48 = ptr;
          }
        }
      }
      if (!ok) {
        return u;
      }
    }
    if (panel129 && !Measuring())
      std::fprintf(stderr, "SUPERROC_Q4_PANEL129 layers=%zu bytes=%zu\n",
                   u.layers.size(), u.layers.size() * 3 * bytes129);
    if (q4inject85_count && !Measuring())
      std::fprintf(stderr, "Q4_HC85 views=%u bytes=%zu\n", q4inject85_count,
                   hc85::kBytes * q4inject85_count);
    if (count78)
      std::fprintf(
          stderr, "%s layers=%u bytes=%zu\n",
          expand86 ? "Q4_SSM86" : "Q4_SSM78", count78,
          count78 * (expand86 ? core::ssm86::kSize : core::ssm78::kSize));
    if (!Measuring() && views) {
      std::fprintf(stderr, "SUPERROC_FN_EXPERT48 layers=%zu bytes=%zu\n", views,
                   views * view_bytes);
    }
    if (mtp != nullptr) {
      shard_base = trunk_shards;
      u.mtp = Layer(mtp->block);
      // A sidecar that carries its own LM head gives the draft a smaller
      // copy to read (see PlanDraftHead). The stock sidecar leaves it empty
      // and drafts borrow the trunk head. Upload it by the head gate so a
      // Q6_K/ROCmFP4 head stays quantized exactly like the trunk's.
      if (!mtp->output.empty()) {
        u.mtp_output = copy_embedding(mtp->output, true);
      }
      // Bound only under SUPERROC_FN_COMPACT_HEAD=1 (weights.cpp).
      u.mtp_compact_proj = Copy(mtp->compact_proj);
      u.mtp_compact_head = Copy(mtp->compact_head);
    }
    return u;
  }
};

}  // namespace

DeviceModel::~DeviceModel() {
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

bool DeviceModel::SetDraftVocab(std::uint32_t prefix_rows,
                                std::vector<std::int32_t> specials,
                                std::string* error_msg) {
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  if (draft_head().empty() || draft_head().rows == 0 || draft_row_bytes_ == 0)
    return fail("draft vocabulary needs a row-addressable output head");
  if (prefix_rows == 0 || prefix_rows >= draft_head().rows)
    return fail("draft vocabulary prefix must leave rows out");
  for (const auto id : specials) {
    if (id < static_cast<std::int32_t>(prefix_rows) ||
        static_cast<std::uint32_t>(id) >= draft_head().rows)
      return fail("draft special tokens must lie above the prefix");
  }
  // The prefix is the head's own leading rows: no copy.
  draft_output_ = draft_head();
  draft_output_.rows = prefix_rows;
  draft_specials_ = std::move(specials);
  return true;
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const core::GgufReader& reader,
    const MtpWeights* mtp, const core::GgufReader* mtp_reader,
    std::string* error_msg) {
  // FLASHNEXT: token_embd (Q5_K) and output (Q6_K) from the ROC artifact
  // are dequantised to F32 on the host below, so Q6_K is rejected only
  // where the routed expert kernels still cannot read it.
  const auto supported = [&](const TensorRef& t) {
    // Qwen4 Q4_K_M down experts are Q6_K: the vector and tiled expert
    // paths both read it (qfn_mmq_moe_vec, qfn_mmq_q6_K_moe_raw).
    if (t.type != core::GgmlType::kQ6_K || t.experts > 1)
      return true;
    if (error_msg != nullptr)
      *error_msg = "unsupported HIP tensor format Q6_K: " + std::string(t.name);
    return false;
  };
  const auto layer_supported = [&](const LayerWeights& l) {
    return supported(l.ffn_gate_exps) && supported(l.ffn_up_exps) &&
           supported(l.ffn_down_exps);
  };
  if (!std::all_of(w.layers.begin(), w.layers.end(), layer_supported) ||
      (mtp != nullptr && !layer_supported(mtp->block))) {
    return nullptr;
  }
  // A sidecar head, when present, must be the trunk head's shape. Drafts
  // only propose and the target verifies over the trunk's row set, so a
  // mismatched copy is refused rather than silently scored.
  const bool has_mtp_head = mtp != nullptr && !mtp->output.empty();
  const DraftHeadPlan head_plan = PlanDraftHead(
      has_mtp_head, w.output.rows, w.output.cols,
      has_mtp_head ? mtp->output.rows : 0, has_mtp_head ? mtp->output.cols : 0);
  if (!head_plan.valid) {
    if (error_msg != nullptr) {
      *error_msg = "MTP output head is " + std::to_string(mtp->output.rows) +
                   " rows x " + std::to_string(mtp->output.cols) +
                   " cols; the trunk head is " + std::to_string(w.output.rows) +
                   " rows x " + std::to_string(w.output.cols) +
                   " cols -- a draft head must match it";
    }
    return nullptr;
  }
  std::unique_ptr<DeviceModel> m(new DeviceModel());
  m->config_ = w.config;
  const auto regions = reader.GetMappedRegions();
  std::vector<core::GgufMappedRegion> shards(regions.begin(), regions.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    if (mtp_reader == nullptr) {
      if (error_msg)
        *error_msg = "MTP weights require their bound reader";
      return nullptr;
    }
    const auto extra = mtp_reader->GetMappedRegions();
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  auto stager = hip::WeightUpload::Create(shards, error_msg);
  if (!stager) {
    return nullptr;
  }
  // Measure first: the placement is decided once, from the bytes this walk
  // will request of the device heap.
  std::uint64_t measured = 0;
  {
    std::vector<Conversion> conversions;
    std::vector<void*> allocations;
    std::size_t bytes = 0;
    std::size_t max_half_cols = 1;
    std::size_t max_q8_cols = 32;
    Uploader measure{*stager, nullptr,       conversions, allocations,
                     bytes,   max_half_cols, max_q8_cols, error_msg};
    (void)measure.Model(w, mtp, shard_count);
    if (!measure.ok) {
      return nullptr;
    }
    measured = measure.requested;
  }
  const hip::WeightAllocator weights(measured);
  std::vector<Conversion> conversions;
  Uploader up{*stager,   &weights,          conversions,     m->allocations_,
              m->bytes_, m->max_half_cols_, m->max_q8_cols_, error_msg};
  Uploaded uploaded = up.Model(w, mtp, shard_count);
  // By role, not by type — the embedding tables above
  // always expand, so a Q6_K device tensor in an embedding role is a bug.
  // Only the LM heads may stay quantized (Executor::Dense reads them).
  if (uploaded.token_embd.type == core::GgmlType::kQ6_K ||
      m->mtp_token_embd_.type == core::GgmlType::kQ6_K) {
    up.Fail(
        "Q6_K embedding table left quantized; only the LM head may "
        "stay Q6_K");
  }
  if (!up.ok || !stager->Finish(error_msg)) {
    return nullptr;
  }
  if (up.requested != measured) {
    std::fprintf(stderr,
                 "weight pool plan: measured %llu B, requested %llu B\n",
                 static_cast<unsigned long long>(measured),
                 static_cast<unsigned long long>(up.requested));
  }
  assert(up.requested == measured);
  // The draft block quantizes hc_count rows per token (its hidden-stream
  // projection) through the same batched Q8 staging. Flash-Next's Q8_0
  // mixers already size it past hc_count x hidden; Qwen4 Q4_K_M has no Q8_0
  // trunk tensor that wide, so a prompt chunk's catch-up overran it.
  if (mtp != nullptr && m->max_q8_cols_ < w.config.HcDim()) {
    m->max_q8_cols_ = w.config.HcDim();
  }
  m->token_embd_ = uploaded.token_embd;
  m->output_ = uploaded.output;
  m->output_row_bytes_ = DeviceRowBytes(m->output_);
  if (m->output_row_bytes_ == 0) {
    if (error_msg != nullptr) {
      *error_msg = "unsupported output head format " +
                   std::string(core::ToString(m->output_.type));
    }
    return nullptr;
  }
  m->hc_head_ = uploaded.hc_head;
  m->layers_ = std::move(uploaded.layers);
  m->mtp_ = uploaded.mtp;
  m->mtp_output_ = uploaded.mtp_output;
  m->compact_proj_ = uploaded.mtp_compact_proj;
  m->compact_head_ = uploaded.mtp_compact_head;
  m->draft_row_bytes_ = (m->mtp_output_.empty() || !DraftHeadSidecar())
                            ? m->output_row_bytes_
                            : DeviceRowBytes(m->mtp_output_);
  if (m->draft_row_bytes_ == 0) {
    if (error_msg != nullptr) {
      *error_msg = "unsupported MTP output head format " +
                   std::string(core::ToString(m->mtp_output_.type));
    }
    return nullptr;
  }
  if (!m->mtp_output_.empty()) {
    std::fprintf(stderr,
                 "LFN_MTP draft head %s row_bytes=%zu (trunk head %zu); "
                 "drafts read the %s copy\n",
                 std::string(core::ToString(m->mtp_output_.type)).c_str(),
                 m->draft_row_bytes_, m->output_row_bytes_,
                 DraftHeadSidecar() ? "sidecar" : "trunk");
  }
  m->has_mtp_ = mtp != nullptr;
  for (const auto& c : conversions) {
    NarrowActivations(static_cast<const float*>(c.source), c.destination, false,
                      c.count, nullptr);
  }
  const auto status = hipDeviceSynchronize();
  if (status != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg =
          "weight conversion failed: " + std::string(hipGetErrorString(status));
    }
    return nullptr;
  }
  for (const auto& c : conversions) {
    std::erase(m->allocations_, c.source);
    (void)hipFree(c.source);
    m->bytes_ -= c.count * sizeof(float) + kTailMargin;
  }
  // The MTP block stays row-major: its short catch-up batches take the grouped
  // prefill route.
  if (const std::uint32_t group = MoeRowGroup(); group > 1) {
    const auto t0 = std::chrono::steady_clock::now();
    std::size_t moved = 0;
    for (auto& l : m->layers_) {
      DeviceTensor* parts[] = {&l.ffn_gate_exps, &l.ffn_up_exps,
                               &l.ffn_down_exps};
      bool groupable = true;
      for (const DeviceTensor* t : parts) {
        groupable = groupable && !t->empty() && IsRocmFp4(t->type) &&
                    t->type == l.ffn_gate_exps.type && t->experts > 1 &&
                    t->rows % group == 0 && t->cols % 64 == 0;
      }
      if (!groupable) {
        continue;
      }
      for (DeviceTensor* t : parts) {
        const std::size_t rows = static_cast<std::size_t>(t->rows) * t->experts;
        if (superroc_fp4_group_rows(t->data, static_cast<int>(t->type), rows,
                                    static_cast<int>(t->cols),
                                    static_cast<int>(group),
                                    nullptr) != SUPERROC_FP4_OK) {
          if (error_msg != nullptr) {
            *error_msg = "row grouping of routed FP4 experts failed";
          }
          return nullptr;
        }
        t->row_group = group;
        ++moved;
      }
      if ((l.pair74 && !Q4Pack74(l.ffn_gate_exps.data, l.ffn_up_exps.data,
                                 l.pair74, nullptr)) ||
          (l.down74 &&
           !Q4Pack74(l.ffn_down_exps.data, nullptr, l.down74, nullptr))) {
        if (error_msg)
          *error_msg = "Q4_ROUTE74 prefill tile packing failed";
        return nullptr;
      }
      if (l.gu48 &&
          superroc_xpert_pack48(l.ffn_gate_exps.data, l.ffn_up_exps.data,
                                l.gu48, 512, nullptr) != 0) {
        if (error_msg)
          *error_msg = "EXPERT48 tile packing failed";
        return nullptr;
      }
    }
    const auto grouped = hipDeviceSynchronize();
    if (grouped != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg =
            "row grouping failed: " + std::string(hipGetErrorString(grouped));
      }
      return nullptr;
    }
    std::fprintf(
        stderr, "LFN_MOE_R %u: %zu tensors in %.2f s\n", group, moved,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count());
    const char* check = std::getenv("LFN_MOE_R_CHECK");
    if (check != nullptr && check[0] == '1' && moved != 0) {
      for (std::size_t i : {std::size_t{0}, m->layers_.size() - 1}) {
        const auto& d = m->layers_[i];
        const auto& t = w.layers[i];
        if (!RowGroupMatches(d.ffn_gate_exps, t.ffn_gate_exps) ||
            !RowGroupMatches(d.ffn_up_exps, t.ffn_up_exps) ||
            !RowGroupMatches(d.ffn_down_exps, t.ffn_down_exps)) {
          if (error_msg != nullptr) {
            *error_msg =
                "row grouping changed bytes in layer " + std::to_string(i);
          }
          return nullptr;
        }
        std::fprintf(stderr, "LFN_MOE_R_CHECK layer %zu matches the file\n", i);
      }
    }
  }
  return m;
}

}  // namespace superroc::models::qwen38_flash_next::rocm
