// Hy4.1 Flash DFly2.1 drafter: loader, kernels, one Propose call.
#if defined(ENGINE_ENABLE_HIP)

#include "src/models/hy4_flash/dfly.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/hy4_flash/kernels/rocm/dfly.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "src/models/qwen/hip/ops/token.hpp"

namespace superroc::models::hy4_flash {
namespace {

using core::GgmlType;
namespace dfly_rocm = superroc::models::hy4_flash::rocm;

constexpr std::uint32_t kHidden = 3072;
constexpr std::uint32_t kFfnWidth = 9216;
constexpr std::uint32_t kQaWidth = 1024;
constexpr std::uint32_t kKvWidth = 576;
constexpr std::uint32_t kKvNorm = 512;
constexpr std::uint32_t kHeadMla = 256;
constexpr std::uint32_t kVocab = 120832;
constexpr std::uint32_t kPadToken = 120009;
constexpr float kRmsEps = 1e-5f;
constexpr const char* kPrefix = "hy_v4_next_dfly.";

[[nodiscard]] std::string HipError(hipError_t error) {
  const char* text = hipGetErrorString(error);
  return text != nullptr ? text : "unknown HIP error";
}

// A launch-time check: catches bad parameters now; the pass-end sync catches
// execution errors before the host reads.
bool Ran(const char* step, bool done, std::string* error_msg) {
  const hipError_t error = hipGetLastError();
  if (done && error == hipSuccess) {
    return true;
  }
  if (error_msg != nullptr) {
    *error_msg = std::string("hy4_dfly ") + step + ": " +
                 (error == hipSuccess ? "refused" : HipError(error));
  }
  return false;
}

bool SyncStream(hipStream_t stream, std::string* error_msg) {
  const hipError_t error = hipStreamSynchronize(stream);
  if (error != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = std::string("hy4_dfly propose failed: ") + HipError(error);
    }
    return false;
  }
  return Ran("propose sync", true, error_msg);
}

// One dense projection y[rows][m] = x[rows][k] . A[m][k]: one row by GEMV,
// 2 to 7 rows by the shared-rows GEMV. The drafter never runs wider.
bool Dense(GgmlType type, const void* a, const float* x, float* y,
           std::uint32_t rows, std::size_t m, std::size_t k, hipStream_t stream,
           const char* step, std::string* error_msg) {
  if (type == GgmlType::kBF16 || type == GgmlType::kF16 ||
      type == GgmlType::kF32) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      superroc::hip::LaunchGEMV(a, type, x + r * k, y + r * m, m, k, stream);
      if (!Ran(step, true, error_msg)) {
        return false;
      }
    }
    return true;
  }
  if (rows == 1) {
    superroc::hip::LaunchGEMV(a, type, x, y, m, k, stream);
    return Ran(step, true, error_msg);
  }
  if (rows <= kDflySlots) {
    superroc::hip::LaunchSharedRowsGEMV(a, type, x, y, rows, m, k, stream);
    return Ran(step, true, error_msg);
  }
  if (error_msg != nullptr) {
    *error_msg = std::string("hy4_dfly ") + step + ": too many rows";
  }
  return false;
}

bool Rms(const float* x, const float* w, float* out, std::uint32_t rows,
         std::size_t dim, hipStream_t stream, const char* step,
         std::string* error_msg) {
  superroc::hip::LaunchBatchedRMSNorm(x, w, out, nullptr, rows, dim, kRmsEps,
                                      stream);
  return Ran(step, true, error_msg);
}

bool Add(const float* a, const float* b, float* out, std::uint32_t rows,
         std::size_t dim, hipStream_t stream, const char* step,
         std::string* error_msg) {
  superroc::hip::LaunchBatchedResidualAdd(a, b, out, rows, dim, stream);
  return Ran(step, true, error_msg);
}

struct BoundTensor {
  const void* data{nullptr};
  GgmlType type{GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{1};
  std::uint64_t experts{1};
};

struct BindCursor {
  const core::GgufReader& gguf;
  std::string* error{nullptr};
  bool ok{true};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  BoundTensor Get(const std::string& name, std::uint64_t cols,
                  std::uint64_t rows, std::uint64_t experts, bool matrix) {
    BoundTensor out;
    const auto* info = gguf.FindTensor(name);
    if (info == nullptr) {
      Fail("hy4_dfly missing tensor " + name);
      return out;
    }
    if (matrix && info->type != GgmlType::kQ8_0) {
      Fail("hy4_dfly tensor " + name + " has type " +
           std::string(core::ToString(info->type)) + ", expected Q8_0");
      return out;
    }
    if (!matrix && info->type != GgmlType::kF32) {
      Fail("hy4_dfly tensor " + name + " has type " +
           std::string(core::ToString(info->type)) + ", expected F32");
      return out;
    }
    std::size_t file_dims = info->dimensions.size();
    while (file_dims > 1 && info->dimensions[file_dims - 1] == 1) {
      --file_dims;
    }
    std::uint64_t want_v[3] = {cols, rows, experts};
    std::size_t want_dims = 3;
    while (want_dims > 1 && want_v[want_dims - 1] == 1) {
      --want_dims;
    }
    if (file_dims != want_dims) {
      Fail("hy4_dfly tensor " + name + " has " +
           std::to_string(info->dimensions.size()) + " dimensions, expected " +
           std::to_string(want_dims));
      return out;
    }
    for (std::size_t i = 0; i < want_dims; ++i) {
      if (info->dimensions[i] != want_v[i]) {
        Fail("hy4_dfly tensor " + name + " dimension " + std::to_string(i) +
             " is " + std::to_string(info->dimensions[i]) + ", expected " +
             std::to_string(want_v[i]));
        return out;
      }
    }
    if (matrix && quant::EncodedSizeBytes(
                      info->type, static_cast<std::size_t>(cols)) == 0) {
      Fail("hy4_dfly tensor " + name +
           " has a row width that is not block aligned");
      return out;
    }
    out.data = info->data;
    out.type = info->type;
    out.cols = cols;
    out.rows = rows;
    out.experts = experts;
    return out;
  }

  BoundTensor Matrix(const std::string& name, std::uint64_t cols,
                     std::uint64_t rows) {
    return Get(name, cols, rows, 1, true);
  }

  BoundTensor Matrix3(const std::string& name, std::uint64_t cols,
                      std::uint64_t rows, std::uint64_t experts) {
    return Get(name, cols, rows, experts, true);
  }

  BoundTensor Vector(const std::string& name, std::uint64_t n) {
    return Get(name, n, 1, 1, false);
  }
};

[[nodiscard]] std::size_t EncodedBytes(const BoundTensor& t) {
  if (t.data == nullptr) {
    return 0;
  }
  if (t.type == GgmlType::kF32) {
    return static_cast<std::size_t>(t.cols * t.rows * t.experts) * 4;
  }
  return quant::EncodedSizeBytes(t.type, static_cast<std::size_t>(t.cols)) *
         static_cast<std::size_t>(t.rows * t.experts);
}

struct DflyWeights {
  BoundTensor fusion_enorm, fusion_hnorm, fusion_gate, fusion_gate1,
      fusion_gate2, fusion_eh;
  BoundTensor correction_enorm, correction_hnorm, correction_gate,
      correction_up, correction_down, correction_scale, correction_out;
  BoundTensor confidence_weight, confidence_bias, output_norm;
  struct Layer {
    BoundTensor attn_norm, attn_sinks, attn_q_a, attn_q_a_norm, attn_kv_a_mqa,
        attn_kv_a_norm, attn_k_b, attn_v_b, attn_gate, attn_q_b, attn_output,
        post_attention_norm, ffn_norm, ffn_gate, ffn_up, ffn_down;
  };
  std::array<Layer, kDflyLayers> blk{};
};

struct DflyWork {
  float *e{nullptr}, *f{nullptr}, *pair{nullptr}, *x{nullptr}, *a{nullptr};
  float *qa{nullptr}, *qr{nullptr}, *ka{nullptr};
  float *q{nullptr}, *query{nullptr}, *lat{nullptr}, *g{nullptr}, *o{nullptr};
  float *u{nullptr}, *tmp{nullptr}, *w0{nullptr}, *w1{nullptr}, *h{nullptr};
  float *base{nullptr}, *corr{nullptr}, *c6{nullptr}, *cg{nullptr},
      *cu{nullptr};
  float *d128{nullptr}, *prev{nullptr}, *conf_d{nullptr};
  std::int32_t* drafts_d{nullptr};
  std::uint32_t* tok_d{nullptr};
  std::int32_t* pos_d{nullptr};
  void* pick{nullptr};
};

}  // namespace

struct Hy4Drafter::Impl {
  DflyWeights w;
  DflyTarget target;
  float scales[kDflySlots]{};
  std::uint8_t* arena{nullptr};
  std::size_t arena_bytes{0};
  std::uint8_t* work{nullptr};
  std::size_t work_bytes{0};
  DflyWork b{};

  ~Impl() {
    if (work != nullptr) {
      hipFree(work);
    }
    if (arena != nullptr) {
      hipFree(arena);
    }
  }
};

Hy4Drafter::Hy4Drafter() : impl_(new Impl()) {}
Hy4Drafter::~Hy4Drafter() = default;

std::size_t Hy4Drafter::device_bytes() const {
  return impl_ != nullptr ? impl_->arena_bytes + impl_->work_bytes : 0;
}

namespace {

bool CheckU32(const core::GgufReader& gguf, const std::string& key,
              std::uint32_t want, std::string* error) {
  const auto got = gguf.GetMetadataUint32(key);
  if (!got.has_value() || *got != want) {
    if (error != nullptr) {
      *error = "hy4_dfly key " + key +
               (got.has_value() ? " is " + std::to_string(*got) +
                                      ", expected " + std::to_string(want)
                                : " is missing");
    }
    return false;
  }
  return true;
}

bool CheckU64Array(const core::GgufReader& gguf, const std::string& key,
                   const std::vector<std::uint64_t>& want, std::string* error) {
  const auto got = gguf.GetMetadataUintArray(key);
  if (got != want) {
    if (error != nullptr) {
      *error = "hy4_dfly key " + key + " is wrong, expected" +
               (want.empty() ? " an empty array" : "") + " [" +
               [&]() {
                 std::string s;
                 for (std::size_t i = 0; i < want.size(); ++i) {
                   s += (i == 0 ? "" : ",") + std::to_string(want[i]);
                 }
                 return s;
               }() +
               "]";
    }
    return false;
  }
  return true;
}

bool CheckString(const core::GgufReader& gguf, const std::string& key,
                 std::string_view want, std::string* error) {
  const auto got = gguf.GetMetadataString(key);
  if (!got.has_value() || *got != want) {
    if (error != nullptr) {
      *error = "hy4_dfly key " + key +
               (got.has_value() ? " is " + std::string(*got) + ", expected " +
                                      std::string(want)
                                : " is missing");
    }
    return false;
  }
  return true;
}

std::size_t Place(std::size_t offset, std::size_t bytes, std::size_t* at) {
  const std::size_t aligned = (offset + 63) & ~std::size_t{63};
  *at = aligned;
  return aligned + bytes;
}

}  // namespace

std::unique_ptr<Hy4Drafter> Hy4Drafter::Load(const std::string& path,
                                             const DflyTarget& target,
                                             std::string* error) {
  if (target.embed == nullptr || target.output == nullptr ||
      !std::isfinite(target.theta)) {
    if (error != nullptr) {
      *error = "hy4_dfly target pointers or theta are unusable";
    }
    return nullptr;
  }
  for (GgmlType t : {target.embed_type, target.output_type}) {
    if (t != GgmlType::kQ8_0 && t != GgmlType::kF32 && t != GgmlType::kBF16 &&
        t != GgmlType::kF16) {
      if (error != nullptr) {
        *error = "hy4_dfly target type is not Q8_0, F32, BF16 or F16";
      }
      return nullptr;
    }
  }
  std::string fail;
  // The drafter is a sidecar: the tensor overlay replaces tensors of the
  // model file only and must never touch the drafter's own blk.N names
  // (their shapes differ from the trunk's, so an overlay meant for the
  // trunk would refuse the load). See GgufReader::FileRole.
  auto reader = core::GgufReader::OpenFile(
      path, &fail, core::GgufReader::FileRole::kSidecar);
  if (reader == nullptr) {
    if (error != nullptr) {
      *error = "hy4_dfly open failed: " + fail;
    }
    return nullptr;
  }
  const auto arch = reader->GetMetadataString("general.architecture");
  if (!arch.has_value() || *arch != "hy_v4_next_dfly") {
    if (error != nullptr) {
      *error = "hy4_dfly key general.architecture is not hy_v4_next_dfly";
    }
    return nullptr;
  }
  const std::string p = kPrefix;
  if (!CheckU32(*reader, p + "block_size", 8, error) ||
      !CheckU32(*reader, p + "block_count", kDflyLayers, error) ||
      !CheckU32(*reader, p + "embedding_length", kHidden, error) ||
      !CheckU32(*reader, p + "feed_forward_length", kFfnWidth, error) ||
      !CheckU32(*reader, p + "attention.head_count", dfly_rocm::kDflyHeads,
                error) ||
      !CheckU64Array(*reader, p + "target_kv_layers", {25, 29, 33, 37, 41},
                     error) ||
      !CheckU64Array(*reader, p + "target_index_layers", {25, 29, 33, 37, 41},
                     error) ||
      !CheckU32(*reader, p + "target_index_top_k", dfly_rocm::kDflyMaxList,
                error) ||
      !CheckU32(*reader, p + "logit_correction_rank", 128, error) ||
      !CheckString(*reader, p + "mtp_fusion", "fuse012", error)) {
    return nullptr;
  }

  BindCursor b{*reader, error, true};
  DflyWeights w;
  const auto W = [&](const std::string& n) { return n + ".weight"; };
  w.fusion_enorm = b.Vector(W("dfly_fusion_enorm"), kHidden);
  w.fusion_hnorm = b.Vector(W("dfly_fusion_hnorm"), kHidden);
  w.fusion_gate = b.Vector(W("dfly_fusion_gate"), kHidden);
  w.fusion_gate1 = b.Vector(W("dfly_fusion_gate1"), kHidden);
  w.fusion_gate2 = b.Vector(W("dfly_fusion_gate2"), kHidden);
  w.fusion_eh = b.Matrix(W("dfly_fusion_eh"), 6144, kHidden);
  w.correction_enorm = b.Vector(W("dfly_correction_enorm"), kHidden);
  w.correction_hnorm = b.Vector(W("dfly_correction_hnorm"), kHidden);
  w.correction_gate = b.Matrix(W("dfly_correction_gate"), 6144, kHidden);
  w.correction_up = b.Matrix(W("dfly_correction_up"), 6144, kHidden);
  w.correction_down = b.Matrix(W("dfly_correction_down"), kHidden, 128);
  w.correction_scale = b.Vector(W("dfly_correction_scale"), kDflySlots);
  w.correction_out = b.Matrix(W("dfly_correction_out"), 128, kVocab);
  // Kept in F32 in the file, like the vectors.
  w.confidence_weight = b.Get("dfly_confidence.weight", 3200, 1, 1, false);
  w.confidence_bias = b.Get("dfly_confidence.bias", 1, 1, 1, false);
  w.output_norm = b.Vector(W("output_norm"), kHidden);
  for (std::uint32_t l = 0; l < kDflyLayers; ++l) {
    const std::string q = "blk." + std::to_string(l) + ".";
    auto& L = w.blk[l];
    L.attn_norm = b.Vector(q + "attn_norm.weight", kHidden);
    L.attn_sinks = b.Vector(q + "attn_sinks.weight", dfly_rocm::kDflyHeads);
    L.attn_q_a = b.Matrix(q + "attn_q_a.weight", kHidden, kQaWidth);
    L.attn_q_a_norm = b.Vector(q + "attn_q_a_norm.weight", kQaWidth);
    L.attn_q_b =
        b.Matrix(q + "attn_q_b.weight", kQaWidth, dfly_rocm::kDflyHeads * 256);
    L.attn_kv_a_mqa = b.Matrix(q + "attn_kv_a_mqa.weight", kHidden, kKvWidth);
    L.attn_kv_a_norm = b.Vector(q + "attn_kv_a_norm.weight", kKvNorm);
    L.attn_k_b = b.Matrix3(q + "attn_k_b.weight", 192, 512, 32);
    L.attn_v_b = b.Matrix3(q + "attn_v_b.weight", 512, 256, 32);
    L.attn_gate =
        b.Matrix(q + "attn_gate.weight", kHidden, dfly_rocm::kDflyHeads * 256);
    L.attn_output = b.Matrix(q + "attn_output.weight",
                             dfly_rocm::kDflyHeads * 256, kHidden);
    L.post_attention_norm = b.Vector(q + "post_attention_norm.weight", kHidden);
    L.ffn_norm = b.Vector(q + "ffn_norm.weight", kHidden);
    L.ffn_gate = b.Matrix(q + "ffn_gate.weight", kHidden, kFfnWidth);
    L.ffn_up = b.Matrix(q + "ffn_up.weight", kHidden, kFfnWidth);
    L.ffn_down = b.Matrix(q + "ffn_down.weight", kFfnWidth, kHidden);
  }
  if (!b.ok) {
    return nullptr;
  }
  // The scales are read on the host during Propose; keep a copy before the
  // device pointers replace the mapped ones below.
  float scales[kDflySlots];
  std::memcpy(scales, w.correction_scale.data, sizeof(scales));

  // One device allocation; every tensor starts at a multiple of 64 bytes.
  std::vector<const BoundTensor*> order;
  order.reserve(100);
  order.insert(
      order.end(),
      {&w.fusion_enorm, &w.fusion_hnorm, &w.fusion_gate, &w.fusion_gate1,
       &w.fusion_gate2, &w.fusion_eh, &w.correction_enorm, &w.correction_hnorm,
       &w.correction_gate, &w.correction_up, &w.correction_down,
       &w.correction_scale, &w.correction_out, &w.confidence_weight,
       &w.confidence_bias, &w.output_norm});
  for (const auto& L : w.blk) {
    order.insert(
        order.end(),
        {&L.attn_norm, &L.attn_sinks, &L.attn_q_a, &L.attn_q_a_norm,
         &L.attn_q_b, &L.attn_kv_a_mqa, &L.attn_kv_a_norm, &L.attn_k_b,
         &L.attn_v_b, &L.attn_gate, &L.attn_output, &L.post_attention_norm,
         &L.ffn_norm, &L.ffn_gate, &L.ffn_up, &L.ffn_down});
  }
  std::vector<std::size_t> at(order.size());
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < order.size(); ++i) {
    bytes = Place(bytes, EncodedBytes(*order[i]), &at[i]);
  }
  std::uint8_t* arena = nullptr;
  if (bytes == 0 ||
      hipMalloc(reinterpret_cast<void**>(&arena), bytes) != hipSuccess) {
    if (error != nullptr) {
      *error = "hy4_dfly has no room for the weight arena";
    }
    return nullptr;
  }
  for (std::size_t i = 0; i < order.size(); ++i) {
    const std::size_t n = EncodedBytes(*order[i]);
    if (hipMemcpy(arena + at[i], order[i]->data, n, hipMemcpyHostToDevice) !=
        hipSuccess) {
      hipFree(arena);
      if (error != nullptr) {
        *error = "hy4_dfly upload failed";
      }
      return nullptr;
    }
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    hipFree(arena);
    if (error != nullptr) {
      *error = "hy4_dfly upload failed: device error";
    }
    return nullptr;
  }
  for (std::size_t i = 0; i < order.size(); ++i) {
    const_cast<BoundTensor*>(order[i])->data = arena + at[i];
  }

  auto drafter = std::unique_ptr<Hy4Drafter>(new Hy4Drafter());
  drafter->impl_->w = w;
  drafter->impl_->target = target;
  drafter->impl_->arena = arena;
  drafter->impl_->arena_bytes = bytes;
  std::memcpy(drafter->impl_->scales, scales, sizeof(scales));

  // Work buffers for 7 rows, one more device allocation.
  constexpr std::uint32_t S = kDflySlots;
  const std::size_t f32 = sizeof(float);
  std::size_t wb = 0, pos = 0;
  auto carve = [&](std::size_t n) {
    wb = Place(wb, n, &pos);
    return pos;
  };
  const std::size_t o_e = carve(S * kHidden * f32);
  const std::size_t o_f = carve(kHidden * f32);
  const std::size_t o_pair = carve(6144 * f32);
  const std::size_t o_x = carve(S * kHidden * f32);
  const std::size_t o_a = carve(S * kHidden * f32);
  const std::size_t o_qa = carve(S * kQaWidth * f32);
  const std::size_t o_qr = carve(S * kQaWidth * f32);
  const std::size_t o_ka = carve(S * kKvWidth * f32);
  const std::size_t o_q = carve(S * dfly_rocm::kDflyHeads * 256 * f32);
  const std::size_t o_query = carve(S * dfly_rocm::kDflyHeads * 576 * f32);
  const std::size_t o_lat = carve(S * dfly_rocm::kDflyHeads * 512 * f32);
  const std::size_t o_g = carve(S * dfly_rocm::kDflyHeads * 256 * f32);
  const std::size_t o_o = carve(S * dfly_rocm::kDflyHeads * 256 * f32);
  const std::size_t o_u = carve(S * kHidden * f32);
  const std::size_t o_tmp = carve(S * kHidden * f32);
  const std::size_t o_w0 = carve(S * kFfnWidth * f32);
  const std::size_t o_w1 = carve(S * kFfnWidth * f32);
  const std::size_t o_h = carve(S * kHidden * f32);
  const std::size_t o_base = carve(S * kVocab * f32);
  const std::size_t o_corr = carve(kVocab * f32);
  const std::size_t o_c6 = carve(6144 * f32);
  const std::size_t o_cg = carve(kHidden * f32);
  const std::size_t o_cu = carve(kHidden * f32);
  const std::size_t o_d = carve(128 * f32);
  const std::size_t o_prev = carve(kHidden * f32);
  const std::size_t o_confd = carve(S * f32);
  const std::size_t o_draftsd = carve(S * sizeof(std::int32_t));
  const std::size_t o_tokd = carve(S * sizeof(std::uint32_t));
  const std::size_t o_posd = carve(S * 3 * sizeof(std::int32_t));
  const std::size_t o_pick = carve(dfly_rocm::kDflyPickScratchBytes);
  std::uint8_t* work = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&work), wb) != hipSuccess) {
    if (error != nullptr) {
      *error = "hy4_dfly has no room for the work buffers";
    }
    return nullptr;
  }
  drafter->impl_->work = work;
  drafter->impl_->work_bytes = wb;
  DflyWork& k = drafter->impl_->b;
  k.e = reinterpret_cast<float*>(work + o_e);
  k.f = reinterpret_cast<float*>(work + o_f);
  k.pair = reinterpret_cast<float*>(work + o_pair);
  k.x = reinterpret_cast<float*>(work + o_x);
  k.a = reinterpret_cast<float*>(work + o_a);
  k.qa = reinterpret_cast<float*>(work + o_qa);
  k.qr = reinterpret_cast<float*>(work + o_qr);
  k.ka = reinterpret_cast<float*>(work + o_ka);
  k.q = reinterpret_cast<float*>(work + o_q);
  k.query = reinterpret_cast<float*>(work + o_query);
  k.lat = reinterpret_cast<float*>(work + o_lat);
  k.g = reinterpret_cast<float*>(work + o_g);
  k.o = reinterpret_cast<float*>(work + o_o);
  k.u = reinterpret_cast<float*>(work + o_u);
  k.tmp = reinterpret_cast<float*>(work + o_tmp);
  k.w0 = reinterpret_cast<float*>(work + o_w0);
  k.w1 = reinterpret_cast<float*>(work + o_w1);
  k.h = reinterpret_cast<float*>(work + o_h);
  k.base = reinterpret_cast<float*>(work + o_base);
  k.corr = reinterpret_cast<float*>(work + o_corr);
  k.c6 = reinterpret_cast<float*>(work + o_c6);
  k.cg = reinterpret_cast<float*>(work + o_cg);
  k.cu = reinterpret_cast<float*>(work + o_cu);
  k.d128 = reinterpret_cast<float*>(work + o_d);
  k.prev = reinterpret_cast<float*>(work + o_prev);
  k.conf_d = reinterpret_cast<float*>(work + o_confd);
  k.drafts_d = reinterpret_cast<std::int32_t*>(work + o_draftsd);
  k.tok_d = reinterpret_cast<std::uint32_t*>(work + o_tokd);
  k.pos_d = reinterpret_cast<std::int32_t*>(work + o_posd);
  k.pick = work + o_pick;
  return drafter;
}

bool Hy4Drafter::Propose(const DflyView& view, std::uint32_t anchor,
                         std::uint32_t slots, std::int32_t* drafts,
                         float* confidence, std::string* error) {
  Impl& m = *impl_;
  const DflyTarget& t = m.target;
  DflyWork& k = m.b;
  if (view.hidden == nullptr || view.stream == nullptr || drafts == nullptr ||
      confidence == nullptr) {
    if (error != nullptr) {
      *error = "hy4_dfly propose needs hidden, stream, drafts and confidence";
    }
    return false;
  }
  if (slots == 0 || slots > kDflySlots) {
    if (error != nullptr) {
      *error = "hy4_dfly propose takes 1 to 7 slots";
    }
    return false;
  }
  if (anchor >= kVocab) {
    if (error != nullptr) {
      *error = "hy4_dfly anchor is outside the vocabulary";
    }
    return false;
  }
  for (std::uint32_t l = 0; l < kDflyLayers; ++l) {
    if (view.rows[l] == nullptr ||
        (view.list[l] == nullptr) != (view.count[l] == nullptr)) {
      if (error != nullptr) {
        *error = "hy4_dfly propose needs cache rows and a list with a count";
      }
      return false;
    }
  }
  const std::uint32_t W = slots;
  const std::uint32_t p = view.position;
  hipStream_t stream = view.stream;
  const DflyWeights& w = m.w;

  std::uint32_t toks[kDflySlots];
  std::int32_t poss[kDflySlots * 3];
  for (std::uint32_t j = 0; j < W; ++j) {
    toks[j] = j == 0 ? anchor : kPadToken;
    poss[3 * j] = static_cast<std::int32_t>(p + j);
    poss[3 * j + 1] = static_cast<std::int32_t>(p + j);
    poss[3 * j + 2] = static_cast<std::int32_t>(p + j);
  }
  if (hipMemcpyAsync(k.tok_d, toks, W * sizeof(std::uint32_t),
                     hipMemcpyHostToDevice, stream) != hipSuccess ||
      hipMemcpyAsync(k.pos_d, poss, W * 3 * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    if (error != nullptr) {
      *error = "hy4_dfly propose ids upload failed";
    }
    return false;
  }

  // 1-2. Embed rows and the fusion row.
  superroc::hip::LaunchBatchedEmbeddingLookup(t.embed, t.embed_type, k.tok_d,
                                              k.e, W, kHidden, stream);
  if (!Ran("embed", true, error)) {
    return false;
  }
  if (!Ran("pair",
           dfly_rocm::DflyPair(
               k.e, static_cast<const float*>(w.fusion_enorm.data), view.hidden,
               static_cast<const float*>(w.fusion_hnorm.data), k.pair, stream),
           error)) {
    return false;
  }
  if (!Dense(w.fusion_eh.type, w.fusion_eh.data, k.pair, k.f, 1, kHidden, 6144,
             stream, "fusion", error)) {
    return false;
  }
  if (!Ran("fuse",
           dfly_rocm::DflyFuse(
               k.e, k.f, static_cast<const float*>(w.fusion_gate.data),
               static_cast<const float*>(w.fusion_gate1.data),
               static_cast<const float*>(w.fusion_gate2.data), W, k.x, stream),
           error)) {
    return false;
  }

  // 3. The five draft layers.
  for (std::uint32_t l = 0; l < kDflyLayers; ++l) {
    const auto& L = w.blk[l];
    if (!Rms(k.x, static_cast<const float*>(L.attn_norm.data), k.a, W, kHidden,
             stream, "attn norm", error) ||
        !Dense(L.attn_q_a.type, L.attn_q_a.data, k.a, k.qa, W, kQaWidth,
               kHidden, stream, "q_a", error) ||
        !Dense(L.attn_kv_a_mqa.type, L.attn_kv_a_mqa.data, k.a, k.ka, W,
               kKvWidth, kHidden, stream, "kv_a", error)) {
      return false;
    }
    if (!Rms(k.qa, static_cast<const float*>(L.attn_q_a_norm.data), k.qr, W,
             kQaWidth, stream, "q norm", error) ||
        !Dense(L.attn_q_b.type, L.attn_q_b.data, k.qr, k.q, W,
               dfly_rocm::kDflyHeads * kHeadMla, kQaWidth, stream, "q_b",
               error)) {
      return false;
    }
    auto* rows = static_cast<__half*>(view.rows[l]) +
                 static_cast<std::size_t>(p) * dfly_rocm::kMlaRow;
    if (!Ran("query",
             dfly_rocm::MlaQueryRows(L.attn_k_b.type, L.attn_k_b.data, k.q,
                                     k.pos_d, t.theta, dfly_rocm::kDflyHeads,
                                     k.query, W, stream),
             error) ||
        !Ran("cache",
             dfly_rocm::MlaCacheRows(
                 k.ka, static_cast<const float*>(L.attn_kv_a_norm.data),
                 k.pos_d, t.theta, rows, W, stream),
             error) ||
        !Ran("attend",
             dfly_rocm::DflyAttend(k.query, static_cast<__half*>(view.rows[l]),
                                   static_cast<const float*>(L.attn_sinks.data),
                                   view.list[l], view.count[l], p, W, k.lat,
                                   stream),
             error)) {
      return false;
    }
    if (!Dense(L.attn_gate.type, L.attn_gate.data, k.a, k.g, W,
               dfly_rocm::kDflyHeads * kHeadMla, kHidden, stream, "gate",
               error)) {
      return false;
    }
    if (!Ran(
            "value",
            dfly_rocm::MlaValueRows(L.attn_v_b.type, L.attn_v_b.data, k.lat,
                                    k.g, dfly_rocm::kDflyHeads, k.o, W, stream),
            error) ||
        !Dense(L.attn_output.type, L.attn_output.data, k.o, k.u, W, kHidden,
               dfly_rocm::kDflyHeads * kHeadMla, stream, "output", error) ||
        !Rms(k.u, static_cast<const float*>(L.post_attention_norm.data), k.tmp,
             W, kHidden, stream, "post norm", error) ||
        !Add(k.x, k.tmp, k.x, W, kHidden, stream, "attn add", error)) {
      return false;
    }
    if (!Rms(k.x, static_cast<const float*>(L.ffn_norm.data), k.a, W, kHidden,
             stream, "ffn norm", error) ||
        !Dense(L.ffn_gate.type, L.ffn_gate.data, k.a, k.w0, W, kFfnWidth,
               kHidden, stream, "ffn gate", error) ||
        !Dense(L.ffn_up.type, L.ffn_up.data, k.a, k.w1, W, kFfnWidth, kHidden,
               stream, "ffn up", error)) {
      return false;
    }
    superroc::hip::LaunchBatchedSwiGLUActivation(
        k.w0, k.w1, k.w0, nullptr, static_cast<std::size_t>(W) * kFfnWidth,
        stream);
    if (!Ran("swiglu", true, error) ||
        !Dense(L.ffn_down.type, L.ffn_down.data, k.w0, k.u, W, kHidden,
               kFfnWidth, stream, "ffn down", error) ||
        !Add(k.x, k.u, k.x, W, kHidden, stream, "ffn add", error)) {
      return false;
    }
  }

  // 4. The base logits of all rows in one shared GEMV.
  if (!Rms(k.x, static_cast<const float*>(w.output_norm.data), k.h, W, kHidden,
           stream, "head norm", error) ||
      !Dense(t.output_type, t.output, k.h, k.base, W, kVocab, kHidden, stream,
             "head", error)) {
    return false;
  }

  // 5. One correction and pick a row.
  for (std::uint32_t j = 0; j < W; ++j) {
    if (j == 0) {
      if (hipMemcpyAsync(k.prev, k.e, kHidden * sizeof(float),
                         hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        if (error != nullptr) {
          *error = "hy4_dfly propose previous copy failed";
        }
        return false;
      }
    } else {
      superroc::hip::LaunchEmbeddingLookup(
          t.embed, t.embed_type,
          reinterpret_cast<const std::uint32_t*>(k.drafts_d + (j - 1)), k.prev,
          kHidden, stream);
      if (!Ran("previous", true, error)) {
        return false;
      }
    }
    if (!Ran("correct pair",
             dfly_rocm::DflyPair(
                 k.h + static_cast<std::size_t>(j) * kHidden,
                 static_cast<const float*>(w.correction_hnorm.data), k.prev,
                 static_cast<const float*>(w.correction_enorm.data), k.c6,
                 stream),
             error) ||
        !Dense(w.correction_gate.type, w.correction_gate.data, k.c6, k.cg, 1,
               kHidden, 6144, stream, "correct gate", error) ||
        !Dense(w.correction_up.type, w.correction_up.data, k.c6, k.cu, 1,
               kHidden, 6144, stream, "correct up", error)) {
      return false;
    }
    superroc::hip::LaunchBatchedSwiGLUActivation(k.cg, k.cu, k.cg, nullptr,
                                                 kHidden, stream);
    if (!Ran("correct silu", true, error) ||
        !Dense(w.correction_down.type, w.correction_down.data, k.cg, k.d128, 1,
               128, kHidden, stream, "correct down", error) ||
        !Dense(w.correction_out.type, w.correction_out.data, k.d128, k.corr, 1,
               kVocab, 128, stream, "correct out", error)) {
      return false;
    }
    if (!Ran("pick",
             dfly_rocm::DflyPick(
                 k.base + static_cast<std::size_t>(j) * kVocab, k.corr,
                 m.scales[j], k.h + static_cast<std::size_t>(j) * kHidden,
                 k.d128, static_cast<const float*>(w.confidence_weight.data),
                 static_cast<const float*>(w.confidence_bias.data),
                 k.drafts_d + j, k.conf_d + j, k.pick, stream),
             error)) {
      return false;
    }
  }

  if (hipMemcpyAsync(drafts, k.drafts_d, W * sizeof(std::int32_t),
                     hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipMemcpyAsync(confidence, k.conf_d, W * sizeof(float),
                     hipMemcpyDeviceToHost, stream) != hipSuccess) {
    if (error != nullptr) {
      *error = "hy4_dfly propose readback failed";
    }
    return false;
  }
  return SyncStream(stream, error);
}

}  // namespace superroc::models::hy4_flash

#endif  // defined(ENGINE_ENABLE_HIP)
