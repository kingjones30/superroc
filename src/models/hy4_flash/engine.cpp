// Hy4 Flash device engine. The pass is the contract's One block list,
// straight, with no fusing beyond the Hc4WriteRead junction the kernel
// header defines.
#if defined(ENGINE_ENABLE_HIP)

#include "src/models/hy4_flash/engine.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fp5_dense.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/hy4_flash/engram_table.hpp"
#include "src/models/hy4_flash/kernels/rocm/band.hpp"
#include "src/models/hy4_flash/kernels/rocm/engram.hpp"
#include "src/models/hy4_flash/kernels/rocm/hc4.hpp"
#include "src/models/hy4_flash/kernels/rocm/heads.hpp"
#include "src/models/hy4_flash/kernels/rocm/kpool.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"
#include "src/models/hy4_flash/kernels/rocm/moe.hpp"
#include "src/models/hy4_flash/weights.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace superroc::models::hy4_flash {
namespace {

using rocm::EngramWeights;
using rocm::Hc4Site;
using rocm::KpoolWeights;
using rocm::MoeStacks;

// Rows of one working pass; a longer prompt is cut into passes of these.
constexpr std::uint32_t kPassRows = 2048;
// Rows the head returns at once; keeps the device logits slice small.
constexpr std::uint32_t kHeadSlice = 256;
// Window blocks keep 512 + 2048 + 64 cache rows of 576 halves.
constexpr std::uint32_t kWindowRows = 512 + 2048 + 64;
// Token keys kept per sparse block: the last 16 positions plus the pass.
constexpr std::uint32_t kKeyRows = 16 + kPassRows;
// Snapshot magic and version.
constexpr std::uint32_t kSnapshotMagic = 0x59344846U;
constexpr std::uint32_t kSnapshotVersion = 1;
// The widest dense input (attn_output reads 64 heads of 256).
constexpr std::uint32_t kDenseCols = 64 * 256;

[[nodiscard]] std::string HipError(hipError_t error) {
  const char* text = hipGetErrorString(error);
  return text != nullptr ? text : "unknown HIP error";
}

// Device data as floats. Only called on tensors the loader guarantees are
// F32 (norms, biases, sinks, the hc mixers, the compressor ape and norm,
// the router, the engram biases and gates).
inline const float* Flt(const TensorRef& t) {
  return static_cast<const float*>(t.data);
}
inline const float* Flt(const VectorRef& v) {
  return static_cast<const float*>(v.tensor.data);
}

// Index of `block` among blocks of its attention kind (window or sparse).
std::uint32_t SlotOf(const Hy4FlashConfig& c, std::uint32_t block) {
  std::uint32_t slot = 0;
  for (std::uint32_t b = 0; b < block; ++b) {
    if (c.layers[b].sparse == c.layers[block].sparse) {
      ++slot;
    }
  }
  return slot;
}

// A launch-time check: catches bad parameters now; pass-end syncs catch
// execution errors before host reads.
bool CheckLaunch(std::string* error_msg) {
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = std::string("hy4_flash launch failed: ") + HipError(error);
    }
    return false;
  }
  return true;
}

// What a kernel launcher of this package answers: false when it refuses its
// arguments or the launch itself fails.
bool Ran(const char* step, bool done, std::string* error_msg) {
  const hipError_t error = hipGetLastError();
  if (done && error == hipSuccess) {
    return true;
  }
  if (error_msg != nullptr) {
    *error_msg = std::string("hy4_flash ") + step + ": " +
                 (error == hipSuccess ? "refused" : HipError(error));
  }
  return false;
}

bool SyncStream(hipStream_t stream, const char* what, std::string* error_msg) {
  const hipError_t error = hipStreamSynchronize(stream);
  if (error != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg =
          std::string("hy4_flash ") + what + " failed: " + HipError(error);
    }
    return false;
  }
  return CheckLaunch(error_msg);
}

bool CopyToDevice(void* dst, const void* src, std::size_t bytes,
                  hipStream_t stream, const char* what,
                  std::string* error_msg) {
  if (hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream) !=
      hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = std::string("hy4_flash upload of ") + what + " failed";
    }
    return false;
  }
  return true;
}

bool CopyToHost(void* dst, const void* src, std::size_t bytes,
                hipStream_t stream, const char* what, std::string* error_msg) {
  if (hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream) !=
      hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = std::string("hy4_flash readback of ") + what + " failed";
    }
    return false;
  }
  return true;
}

struct UploadCursor {
  std::uint8_t* base{nullptr};
  std::size_t offset{0};
  std::uint64_t tensors{0};
  std::uint64_t file_bytes{0};
  std::string* error{nullptr};
  bool ok{true};

  void Fail(std::string message) {
    if (ok && error != nullptr) {
      *error = std::move(message);
    }
    ok = false;
  }

  std::size_t Place(std::size_t bytes) {
    const std::size_t at = (offset + 63) & ~std::size_t{63};
    offset = at + bytes;
    return at;
  }

  // Uploads one tensor; Q8_0/BF16 small matrices go up decoded to F32.
  TensorRef Tensor(const TensorRef& src, bool small_f32) {
    TensorRef out = src;
    const std::size_t elements = static_cast<std::size_t>(src.ElementCount());
    const bool packed_f32 = small_f32 && (src.type == core::GgmlType::kQ8_0 ||
                                          src.type == core::GgmlType::kBF16);
    std::size_t file_size = 0;
    if (src.type == core::GgmlType::kF32) {
      file_size = elements * 4;
    } else if (src.type == core::GgmlType::kF16 ||
               src.type == core::GgmlType::kBF16) {
      file_size = elements * 2;
    } else {
      file_size = superroc::quant::EncodedSizeBytes(src.type, elements);
    }
    if (file_size == 0) {
      Fail("hy4_flash cannot size " + std::string(src.name));
      return {};
    }
    file_bytes += file_size;
    if (packed_f32) {
      std::vector<float> decoded(elements);
      if (src.type == core::GgmlType::kQ8_0) {
        superroc::quant::DequantizeQ8_0(src.data, decoded.data(), elements);
      } else {
        const auto* halves = static_cast<const std::uint16_t*>(src.data);
        for (std::size_t i = 0; i < elements; ++i) {
          const std::uint32_t wide = static_cast<std::uint32_t>(halves[i])
                                     << 16;
          std::memcpy(decoded.data() + i, &wide, sizeof(float));
        }
      }
      const std::size_t at = Place(elements * 4);
      if (base != nullptr && hipMemcpy(base + at, decoded.data(), elements * 4,
                                       hipMemcpyHostToDevice) != hipSuccess) {
        Fail("hy4_flash upload of " + std::string(src.name) + " failed");
        return {};
      }
      out.data = base + at;
      out.type = core::GgmlType::kF32;
    } else {
      const std::size_t at = Place(file_size);
      if (base != nullptr && hipMemcpy(base + at, src.data, file_size,
                                       hipMemcpyHostToDevice) != hipSuccess) {
        Fail("hy4_flash upload of " + std::string(src.name) + " failed");
        return {};
      }
      out.data = base + at;
    }
    ++tensors;
    return out;
  }

  VectorRef Vec(const VectorRef& src, bool small_f32 = false) {
    VectorRef out;
    out.tensor = Tensor(src.tensor, small_f32);
    return out;
  }
};

}  // namespace

struct Hy4FlashModel::Impl {
  Hy4FlashConfig config;
  ModelOptions options;
  LoadReport report{};
  std::uint8_t* arena{nullptr};
  std::size_t arena_bytes{0};
  DeviceWeights device;
  std::unique_ptr<EngramTable> table;
};

struct Hy4FlashSession::Impl {
  std::shared_ptr<Hy4FlashModel> model;
  hipStream_t stream{nullptr};
  std::uint32_t max_context{0};
  std::uint32_t position{0};
  Hy4FlashSession::BlockTap tap;
  std::vector<std::uint32_t> id_log;
  // Per window block: position of cache row 0.
  std::vector<std::uint32_t> first;
  // Per sparse block: leading pooled groups, key buffer base position.
  std::vector<std::uint32_t> pooled;
  std::vector<std::uint32_t> kbase;
  std::vector<void*> window_cache;
  std::vector<void*> sparse_cache;
  std::vector<void*> sparse_groups;
  std::vector<void*> sparse_keys;
  std::vector<float*> host_scratch;
  // Working buffers for one pass.
  float *x{nullptr}, *post{nullptr}, *a{nullptr};
  float *qa{nullptr}, *qr{nullptr}, *ka{nullptr};
  float *g{nullptr}, *q{nullptr}, *query{nullptr}, *lat{nullptr}, *o{nullptr};
  // Wide passes keep the queries and latents in halves; the band kernels
  // read them directly. Row-list passes keep the float path.
  __half* query_h{nullptr};
  __half* lat_h{nullptr};
  void* band_work{nullptr};
  // Wide passes over FP5 matrices read the input in halves.
  __half* dense_h{nullptr};
  float *u{nullptr}, *wide0{nullptr}, *wide1{nullptr};
  float *z{nullptr}, *r{nullptr}, *kv{nullptr}, *n{nullptr};
  float *buf_a{nullptr}, *buf_b{nullptr};
  float *h{nullptr}, *logits{nullptr};
  void* acts{nullptr};  // inputs rounded for the 8-bit matrices
  std::int32_t *ids_d{nullptr}, *pos_d{nullptr}, *moe_ids{nullptr};
  float* moe_w{nullptr};
  void* moe_work{nullptr};
  std::int32_t* kpool_index{nullptr};
  std::int32_t* kpool_counts{nullptr};
  float* kpool_work{nullptr};
  std::size_t kpool_work_floats{0};
  // Which positions the rows of s.h stand for: Forward keeps the last one,
  // Verify all of them.
  std::uint32_t hidden_first{0};
  std::uint32_t hidden_rows{0};
  // The drafter's row lists: [5][8][2048] rows and [5][8] counts for the
  // target layers 25, 29, 33, 37, 41, copied behind KpoolSelect.
  bool drafter_armed{false};
  std::int32_t* draft_lists{nullptr};
  std::int32_t* draft_counts{nullptr};
  std::uint32_t draft_list_first{0};
  std::uint32_t draft_list_rows{0};
  float* e_d{nullptr};
  std::uint8_t* live_d{nullptr};
  std::uint32_t* token_d{nullptr};
  float* keys_stage{nullptr};
  std::int32_t* grp_pos_d{nullptr};
  void* move_stage{nullptr};
  std::vector<void*> dev;
  std::size_t dev_bytes{0};
  std::vector<std::int32_t> host_pos;
  std::vector<std::uint8_t> host_live;
  std::vector<float> host_e;
  // Two sets of per-layer Engram gathers so the next pass reads while the
  // current one runs on the device. Each set holds four layers (blocks 1,
  // 11, 21, 31): rows are T x 16 ids, host T x 16 x 96 floats, one ticket
  // a layer. The device keeps one pass of rows at most besides this host.
  static constexpr std::size_t kEngramSets = 2;
  static constexpr std::size_t kEngramLayers = 4;
  std::vector<std::uint32_t> engram_rows[kEngramSets][kEngramLayers];
  std::vector<float> engram_host[kEngramSets][kEngramLayers];
  EngramTable::Ticket engram_tick[kEngramSets][kEngramLayers];
  int engram_cur = 0;
  bool engram_live[kEngramSets] = {false, false};
  std::uint32_t engram_pos[kEngramSets] = {0, 0};
  std::uint32_t engram_n[kEngramSets] = {0, 0};
  std::vector<std::uint32_t> engram_tok[kEngramSets];

  void WaitEngramSet(int set, EngramTable* table) {
    if (set < 0 || set >= static_cast<int>(kEngramSets)) {
      return;
    }
    if (!engram_live[set]) {
      return;
    }
    if (table != nullptr) {
      for (std::size_t l = 0; l < kEngramLayers; ++l) {
        table->Wait(&engram_tick[set][l]);
      }
    }
    engram_live[set] = false;
  }

  void WaitAllEngram(EngramTable* table) {
    WaitEngramSet(0, table);
    WaitEngramSet(1, table);
  }

  ~Impl() {
    EngramTable* table = nullptr;
    if (model != nullptr && model->impl_ != nullptr) {
      table = model->impl_->table.get();
    }
    WaitAllEngram(table);
    if (kpool_work != nullptr) {
      hipFree(kpool_work);
    }
    for (void* p : dev) {
      hipFree(p);
    }
    if (stream != nullptr) {
      hipStreamDestroy(stream);
    }
  }

  // Device allocation tracked for the destructor.
  bool Alloc(void** out, std::size_t bytes, const char* what,
             std::string* error_msg) {
    void* p = nullptr;
    if (bytes != 0 && hipMalloc(&p, bytes) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = std::string("hy4_flash has no room for ") + what;
      }
      return false;
    }
    *out = p;
    if (p != nullptr) {
      dev.push_back(p);
      dev_bytes += bytes;
    }
    return true;
  }
};

// Step-4 switches, each read once; 1 takes the new path, anything else (or
// unset) keeps the old one. The first box run measures the band and the
// drafter with all three off, then one after the other.
bool ExpertTilesWide() {
  static const bool on = [] {
    const char* v = core::GetEnv("SUPERROC_HY4_EXPERT_TILES");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return on;
}

bool HcFused() {
  static const bool on = [] {
    const char* v = core::GetEnv("SUPERROC_HY4_HC_FUSED");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return on;
}

bool RoundShared() {
  static const bool on = [] {
    const char* v = core::GetEnv("SUPERROC_HY4_ROUND_SHARED");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return on;
}

// Expert-row recording for offline error-feedback rounding (xq, ROUTED=1).
// Only active when SUPERROC_HY4_EXPERT_ROWS names a directory: per MoE block
// it appends blk.N.exps.h16 (the latent rows the experts read, f16),
// blk.N.route.id (int32 top-16 ids) and blk.N.route.w (f32 shares), in pass
// order. Unset, it costs one cached pointer check per block.
const char* ExpertRowsDir() {
  static const char* dir = core::GetEnv("SUPERROC_HY4_EXPERT_ROWS");
  return dir;
}

std::uint16_t FloatToHalf(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000U;
  const int exp = static_cast<int>((bits >> 23) & 0xffU) - 127;
  const std::uint32_t mant = bits & 0x7fffffU;
  if (exp == 128) {
    return static_cast<std::uint16_t>(sign | 0x7c00U | (mant ? 0x0200U : 0U));
  }
  if (exp > 15) {
    return static_cast<std::uint16_t>(sign | 0x7c00U);
  }
  if (exp < -14) {
    if (exp < -24) {
      return static_cast<std::uint16_t>(sign);
    }
    const std::uint32_t m = mant | 0x800000U;
    const int shift = -14 - exp;
    std::uint32_t half_m = m >> (13 + shift);
    const std::uint32_t rem = m & ((1U << (13 + shift)) - 1U);
    const std::uint32_t halfway = 1U << (12 + shift);
    if (rem > halfway || (rem == halfway && (half_m & 1U) != 0)) {
      ++half_m;
    }
    return static_cast<std::uint16_t>(sign | half_m);
  }
  std::uint32_t half =
      sign | (static_cast<std::uint32_t>(exp + 15) << 10) | (mant >> 13);
  const std::uint32_t rem = mant & 0x1fffU;
  if (rem > 0x1000U || (rem == 0x1000U && (half & 1U) != 0)) {
    ++half;
  }
  return static_cast<std::uint16_t>(half);
}

bool AppendRowsFile(const std::string& path, const void* data,
                    std::size_t bytes, const char* what,
                    std::string* error_msg) {
  std::FILE* file = std::fopen(path.c_str(), "ab");
  if (file == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = std::string("hy4_flash cannot open expert rows ") + path;
    }
    return false;
  }
  const bool ok = bytes == 0 || std::fwrite(data, 1, bytes, file) == bytes;
  std::fclose(file);
  if (!ok && error_msg != nullptr) {
    *error_msg = std::string("hy4_flash cannot write expert rows ") + what;
  }
  return ok;
}

bool RecordExpertRows(std::uint32_t block, std::uint32_t tokens, const float* z,
                      const std::int32_t* ids, const float* weights,
                      hipStream_t stream, std::string* error_msg) {
  const char* dir = ExpertRowsDir();
  if (dir == nullptr || dir[0] == '\0') {
    return true;
  }
  const std::size_t z_count =
      static_cast<std::size_t>(tokens) * rocm::kMoeWidth;
  const std::size_t route_count =
      static_cast<std::size_t>(tokens) * rocm::kMoeUsed;
  std::vector<float> z_host(z_count);
  std::vector<std::int32_t> id_host(route_count);
  std::vector<float> w_host(route_count);
  if (!CopyToHost(z_host.data(), z, z_count * sizeof(float), stream,
                  "expert rows", error_msg) ||
      !CopyToHost(id_host.data(), ids, route_count * sizeof(std::int32_t),
                  stream, "expert route ids", error_msg) ||
      !CopyToHost(w_host.data(), weights, route_count * sizeof(float), stream,
                  "expert route weights", error_msg) ||
      hipStreamSynchronize(stream) != hipSuccess) {
    if (error_msg != nullptr && error_msg->empty()) {
      *error_msg = "hy4_flash expert rows readback failed";
    }
    return false;
  }
  std::vector<std::uint16_t> half(z_count);
  for (std::size_t i = 0; i < z_count; ++i) {
    half[i] = FloatToHalf(z_host[i]);
  }
  const std::string base = std::string(dir) + "/blk." + std::to_string(block);
  return AppendRowsFile(base + ".exps.h16", half.data(),
                        half.size() * sizeof(std::uint16_t), "rows",
                        error_msg) &&
         AppendRowsFile(base + ".route.id", id_host.data(),
                        id_host.size() * sizeof(std::int32_t), "route ids",
                        error_msg) &&
         AppendRowsFile(base + ".route.w", w_host.data(),
                        w_host.size() * sizeof(float), "route weights",
                        error_msg);
}

// The input of 8-bit matrices for a pass of more than eight rows: x[rows][k]
// rounded into `acts`, where several matrices read it.
bool RoundInput(const float* x, std::uint32_t rows, std::size_t k, void* acts,
                hipStream_t stream, std::string* error_msg) {
  superroc::hip::LaunchQuantizeActivationQ8_1FromFp32(x, acts, rows, k, stream);
  return CheckLaunch(error_msg);
}

// One dense projection y[rows][m] = x[rows][k] . A[m][k]: one row by
// GEMV, 2 to 8 rows by the shared-rows GEMV, more through the rounded input.
// Matrices that read the same x share one rounding: they pass the same
// `rounded`, false before the first, and whichever of them rounds x first sets
// it. The other types leave `acts` and `rounded` alone. BF16, F16 and F32
// matrices go row by row through GEMV. Overlay matrices in ROCmFP5 read the
// input rounded to 8 bits for 8 rows or fewer and in halves above that, as the
// Flash-Next executor does; `halves` is the session's dense_h buffer.
bool Dense(const TensorRef& a, const float* x, float* y, std::uint32_t rows,
           void* acts, __half* halves, hipStream_t stream,
           std::string* error_msg, bool* rounded = nullptr) {
  const auto m = static_cast<std::size_t>(a.rows);
  const auto k = static_cast<std::size_t>(a.cols);
  if (a.type == core::GgmlType::kBF16 || a.type == core::GgmlType::kF16 ||
      a.type == core::GgmlType::kF32) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      superroc::hip::LaunchGEMV(a.data, a.type, x + r * k, y + r * m, m, k,
                                stream);
      if (!CheckLaunch(error_msg)) {
        return false;
      }
    }
    return true;
  }
  if (a.type == core::GgmlType::kQ5_0_ROCMFP5) {
    if (rows <= 8) {
      const std::int8_t* codes = nullptr;
      const float* scales = nullptr;
      if (superroc_fp4_quant_m(x, static_cast<int>(rows), static_cast<int>(k),
                               stream, &codes, &scales) != SUPERROC_FP4_OK ||
          !core::Fp5DenseRows(a.data, codes, scales, y, static_cast<int>(k),
                              static_cast<int>(m), static_cast<int>(rows),
                              stream)) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash fp5 dense rows failed";
        }
        return false;
      }
      return CheckLaunch(error_msg);
    }
    if (k > kDenseCols || halves == nullptr) {
      if (error_msg != nullptr) {
        *error_msg = "hy4_flash fp5 dense input is too wide";
      }
      return false;
    }
    qwen38_flash_next::rocm::NarrowActivations(
        x, halves, false, static_cast<std::size_t>(rows) * k, stream);
    if (!CheckLaunch(error_msg) ||
        !core::Fp5DenseGemm(a.data, halves, y, nullptr, rows, m, k, 0, 1U,
                            stream)) {
      if (error_msg != nullptr) {
        *error_msg = "hy4_flash fp5 dense gemm failed";
      }
      return false;
    }
    return CheckLaunch(error_msg);
  }
  if (rows == 1) {
    superroc::hip::LaunchGEMV(a.data, a.type, x, y, m, k, stream);
    return CheckLaunch(error_msg);
  }
  if (rows <= 8) {
    superroc::hip::LaunchSharedRowsGEMV(a.data, a.type, x, y, rows, m, k,
                                        stream);
    return CheckLaunch(error_msg);
  }
  if (rounded == nullptr || !*rounded) {
    if (!RoundInput(x, rows, k, acts, stream, error_msg)) {
      return false;
    }
    if (rounded != nullptr) {
      *rounded = true;
    }
  }
  superroc::hip::LaunchBatchedQuantGEMMPreQuantized(a.type, a.data, acts, y,
                                                    rows, m, k, stream);
  return CheckLaunch(error_msg);
}

// One trunk block of one pass (the contract's One block list). X holds
// T rows of 4 streams; caches and pools advance. `s` carries the session
// buffers, `d` the device weights, `c` the config.
bool Hy4FlashModel::BlockPass(Hy4FlashSession::Impl& s,
                              const Hy4FlashModel::Impl& m,
                              const DeviceWeights& d, const Hy4FlashConfig& c,
                              std::uint32_t block, std::uint32_t pos,
                              std::uint32_t T, const std::int32_t* pos_d,
                              std::string* error_msg) {
  hipStream_t stream = s.stream;
  const LayerWeights& w = d.layers[block];
  const float theta =
      c.layers[block].sparse ? c.rope_freq_base : c.rope_freq_base_swa;
  const std::uint32_t heads = c.layers[block].heads;

  if (c.layers[block].engram) {
    if (!Ran("EngramNorm",
             rocm::EngramNorm(s.e_d, Flt(w.engram_lookup_norm), s.n, T, stream),
             error_msg)) {
      return false;
    }
    if (!Dense(w.engram_kv, s.n, s.kv, T, s.acts, s.dense_h, stream,
               error_msg)) {
      return false;
    }
    const EngramWeights ew{Flt(w.engram_kv_b), Flt(w.engram_gate),
                           Flt(w.engram_pre_gamma), Flt(w.engram_hc_scale)};
    if (!Ran("EngramApply",
             rocm::EngramApply(s.x, s.kv, ew, s.live_d, T, stream),
             error_msg)) {
      return false;
    }
  }

  const Hc4Site attn_site{Flt(w.hc_attn_fn), Flt(w.hc_attn_base),
                          Flt(w.hc_attn_scale), Flt(w.attn_norm)};
  // With fusing on, the previous block ended with this block's read already
  // done (its write and this read in one pass over the rows); the Engram
  // blocks are never a fusion target, so s.a and s.post stand as read here.
  const bool fuse_in = HcFused() && block > 0 && !c.layers[block].engram;
  if (!fuse_in &&
      !Ran("Hc4Read", rocm::Hc4Read(s.x, attn_site, s.a, s.post, T, stream),
           error_msg)) {
    return false;
  }
  // The matrices that read the block's input share one rounding of it.
  bool attn_rounded = false;
  if (!Dense(w.attn_q_a, s.a, s.qa, T, s.acts, s.dense_h, stream, error_msg,
             &attn_rounded) ||
      !Dense(w.attn_kv_a_mqa, s.a, s.ka, T, s.acts, s.dense_h, stream,
             error_msg, &attn_rounded) ||
      !Dense(w.attn_gate, s.a, s.g, T, s.acts, s.dense_h, stream, error_msg,
             &attn_rounded) ||
      (c.layers[block].sparse &&
       !Dense(w.indexer_attn_k, s.a, s.keys_stage, T, s.acts, s.dense_h, stream,
              error_msg, &attn_rounded))) {
    return false;
  }
  superroc::hip::LaunchBatchedRMSNorm(s.qa, Flt(w.attn_q_a_norm), s.qr, nullptr,
                                      T, c.q_lora_rank, c.rms_eps, stream);
  if (!CheckLaunch(error_msg)) {
    return false;
  }
  {
    // rows[t] is this pass's compressed key/value at its absolute position.
    const std::uint32_t slot = SlotOf(c, block);
    __half* rows = nullptr;
    if (c.layers[block].sparse) {
      rows = static_cast<__half*>(s.sparse_cache[slot]) +
             static_cast<std::size_t>(pos) * 576;
    } else {
      rows = static_cast<__half*>(s.window_cache[slot]) +
             static_cast<std::size_t>(pos - s.first[slot]) * 576;
    }
    if (!Ran("MlaCacheRows",
             rocm::MlaCacheRows(s.ka, Flt(w.attn_kv_a_norm), pos_d, theta, rows,
                                T, stream),
             error_msg)) {
      return false;
    }
  }
  bool qr_rounded = false;
  if (!Dense(w.attn_q_b, s.qr, s.q, T, s.acts, s.dense_h, stream, error_msg,
             &qr_rounded)) {
    return false;
  }
  // The indexer projection reads these same rows below. With sharing on and
  // the same width it reuses this rounding; nothing between the two calls
  // touches the input or the rounded buffer.
  bool qr_shared =
      RoundShared() && w.attn_q_b.cols == w.indexer_attn_q_b.cols && qr_rounded;
  const bool kWide = T > 8 && w.attn_k_b.type == core::GgmlType::kQ8_0 &&
                     w.attn_v_b.type == core::GgmlType::kQ8_0;
  const bool kHasList = c.layers[block].sparse && pos + T > 2048;
  const bool kUseBand = kWide && !kHasList;
  if (kUseBand) {
    // Wide passes hold the queries in halves for the band kernels.
    if (!Ran("MlaHeadQueries",
             rocm::MlaHeadQueries(w.attn_k_b.data, s.q, pos_d, theta, heads,
                                  s.query_h, T, stream),
             error_msg)) {
      return false;
    }
  } else if (!Ran("MlaQueryRows",
                  rocm::MlaQueryRows(w.attn_k_b.type, w.attn_k_b.data, s.q,
                                     pos_d, theta, heads, s.query, T, stream),
                  error_msg)) {
    return false;
  }

  if (c.layers[block].sparse) {
    // Token keys of this pass join the ring; groups that became complete
    // are pooled. The ring holds the last 16 positions plus the pass.
    const std::uint32_t slot = SlotOf(c, block);
    // NOTE: the ring base moves in RunPass before the blocks run, so the
    // ring slice of this pass is contiguous at this offset.
    float* keys = static_cast<float*>(s.sparse_keys[slot]) +
                  static_cast<std::size_t>(pos - s.kbase[slot]) * 128;
    if (!Ran("KpoolTokenKeys",
             rocm::KpoolTokenKeys(s.keys_stage, Flt(w.indexer_k_norm), keys, T,
                                  stream),
             error_msg)) {
      return false;
    }
    // Pool every group that became complete, in one call: the groups are
    // consecutive, so their keys are one contiguous slice of the ring.
    const std::uint32_t g0 = s.pooled[slot];
    std::uint32_t g1 = g0;
    while (g1 * 4 + 4 <= pos + T) {
      ++g1;
    }
    if (g1 > g0) {
      const KpoolWeights kw{
          Flt(w.indexer_compressor_value), Flt(w.indexer_compressor_gate),
          Flt(w.indexer_compressor_ape), Flt(w.indexer_compressor_norm)};
      auto* groups = static_cast<__half*>(s.sparse_groups[slot]);
      std::vector<std::int32_t> gpos((g1 - g0) * 3);
      for (std::uint32_t gi = g0; gi < g1; ++gi) {
        gpos[(gi - g0) * 3] = static_cast<std::int32_t>(4 * gi);
        gpos[(gi - g0) * 3 + 1] = static_cast<std::int32_t>(4 * gi);
        gpos[(gi - g0) * 3 + 2] = static_cast<std::int32_t>(4 * gi);
      }
      const float* gkeys =
          static_cast<const float*>(s.sparse_keys[slot]) +
          (static_cast<std::size_t>(4 * g0) - s.kbase[slot]) * 128;
      if (!CopyToDevice(s.grp_pos_d, gpos.data(),
                        gpos.size() * sizeof(std::int32_t), stream,
                        "group positions", error_msg) ||
          !Ran("KpoolGroups",
               rocm::KpoolGroups(gkeys, kw, s.grp_pos_d, theta, groups, g0,
                                 g1 - g0, stream),
               error_msg)) {
        return false;
      }
      s.pooled[slot] = g1;
    }
    auto* cache = static_cast<__half*>(s.sparse_cache[slot]);
    auto* groups = static_cast<__half*>(s.sparse_groups[slot]);
    if (pos + T > 2048) {
      // With room to grow, so that a reply does not ask again every few tokens.
      const std::size_t need =
          (static_cast<std::size_t>(pos + T) / 4 + 1) * T;  // floats
      const std::size_t room = need + need / 2 + 4096;
      if (need > s.kpool_work_floats) {
        if (s.kpool_work != nullptr) {
          hipFree(s.kpool_work);
          s.kpool_work = nullptr;
          s.kpool_work_floats = 0;
        }
        if (hipMalloc(reinterpret_cast<void**>(&s.kpool_work),
                      room * sizeof(float)) != hipSuccess) {
          if (error_msg != nullptr) {
            *error_msg = "hy4_flash has no room for the kpool work buffer";
          }
          return false;
        }
        s.kpool_work_floats = room;
      }
      if (!Dense(w.indexer_attn_q_b, s.qr, s.q, T, s.acts, s.dense_h, stream,
                 error_msg, &qr_shared) ||
          !Ran("KpoolQueryRows",
               rocm::KpoolQueryRows(s.q, pos_d, theta, T, stream), error_msg) ||
          !Ran("KpoolWeightRows",
               rocm::KpoolWeightRows(Flt(w.indexer_proj), s.a, s.buf_a, T,
                                     stream),
               error_msg)) {
        return false;
      }
      if (!Ran("KpoolSelect",
               rocm::KpoolSelect(s.q, s.buf_a, groups, pos, T, s.kpool_work,
                                 s.kpool_index, s.kpool_counts, stream),
               error_msg)) {
        return false;
      }
      if (s.drafter_armed && block >= 25 && block <= 41 &&
          (block - 25) % 4 == 0) {
        // The drafter's lists: every row of a pass of up to 8, the last
        // row only for wider passes.
        const std::uint32_t kept = T <= 8 ? T : 1;
        const std::uint32_t first_kept = T <= 8 ? 0 : T - 1;
        const std::uint32_t l = (block - 25) / 4;
        for (std::uint32_t r = 0; r < kept; ++r) {
          const std::size_t src_row = first_kept + r;
          if (hipMemcpyAsync(s.draft_lists + (l * 8 + r) * 2048,
                             s.kpool_index + src_row * 2048,
                             2048 * sizeof(std::int32_t),
                             hipMemcpyDeviceToDevice, stream) != hipSuccess ||
              hipMemcpyAsync(s.draft_counts + l * 8 + r,
                             s.kpool_counts + src_row, sizeof(std::int32_t),
                             hipMemcpyDeviceToDevice, stream) != hipSuccess) {
            if (error_msg != nullptr) {
              *error_msg = "hy4_flash draft list copy failed";
            }
            return false;
          }
        }
        s.draft_list_first = pos + first_kept;
        s.draft_list_rows = kept;
      }
      if (!Ran("MlaAttendRows",
               rocm::MlaAttendRows(s.query, cache, Flt(w.attn_sinks), heads,
                                   s.kpool_index, s.kpool_counts, pos, T, s.lat,
                                   stream),
               error_msg)) {
        return false;
      }
    } else if (kUseBand) {
      if (!Ran("MlaBandAttend",
               rocm::MlaBandAttend(s.query_h, cache, Flt(w.attn_sinks), heads,
                                   pos, T, 0, s.band_work, s.lat_h, stream),
               error_msg)) {
        return false;
      }
    } else {
      if (!Ran("MlaAttendRows",
               rocm::MlaAttendRows(s.query, cache, Flt(w.attn_sinks), heads,
                                   nullptr, nullptr, pos, T, s.lat, stream),
               error_msg)) {
        return false;
      }
    }
  } else if (kUseBand) {
    const std::uint32_t slot = SlotOf(c, block);
    auto* cache = static_cast<__half*>(s.window_cache[slot]);
    if (!Ran("MlaBandAttend",
             rocm::MlaBandAttend(s.query_h, cache, Flt(w.attn_sinks), heads,
                                 pos - s.first[slot], T, 1, s.band_work,
                                 s.lat_h, stream),
             error_msg)) {
      return false;
    }
  } else {
    const std::uint32_t slot = SlotOf(c, block);
    auto* cache = static_cast<__half*>(s.window_cache[slot]);
    if (!Ran("MlaAttendWindow",
             rocm::MlaAttendWindow(s.query, cache, Flt(w.attn_sinks), heads,
                                   pos - s.first[slot], T, s.lat, stream),
             error_msg)) {
      return false;
    }
  }

  if (kUseBand) {
    if (!Ran("MlaHeadValues",
             rocm::MlaHeadValues(w.attn_v_b.data, s.lat_h, s.g, heads, s.o, T,
                                 stream),
             error_msg)) {
      return false;
    }
  } else if (!Ran("MlaValueRows",
                  rocm::MlaValueRows(w.attn_v_b.type, w.attn_v_b.data, s.lat,
                                     s.g, heads, s.o, T, stream),
                  error_msg)) {
    return false;
  }
  if (!Dense(w.attn_output, s.o, s.u, T, s.acts, s.dense_h, stream,
             error_msg)) {
    return false;
  }
  const Hc4Site ffn_site{Flt(w.hc_ffn_fn), Flt(w.hc_ffn_base),
                         Flt(w.hc_ffn_scale), Flt(w.ffn_norm)};
  if (!Ran("Hc4WriteRead",
           rocm::Hc4WriteRead(s.x, s.post, s.u, Flt(w.post_attention_norm),
                              ffn_site, s.a, T, stream),
           error_msg)) {
    return false;
  }

  if (block == 0) {
    bool ffn_rounded = false;
    if (!Dense(w.ffn_gate, s.a, s.wide0, T, s.acts, s.dense_h, stream,
               error_msg, &ffn_rounded) ||
        !Dense(w.ffn_up, s.a, s.wide1, T, s.acts, s.dense_h, stream, error_msg,
               &ffn_rounded)) {
      return false;
    }
    superroc::hip::LaunchBatchedSwiGLUActivation(
        s.wide0, s.wide1, s.wide0, nullptr,
        static_cast<std::size_t>(T) * c.feed_forward_length, stream);
    if (!CheckLaunch(error_msg) || !Dense(w.ffn_down, s.wide0, s.u, T, s.acts,
                                          s.dense_h, stream, error_msg)) {
      return false;
    }
  } else {
    bool ffn_rounded = false;
    if (!Dense(w.ffn_routed_down, s.a, s.z, T, s.acts, s.dense_h, stream,
               error_msg, &ffn_rounded) ||
        !Dense(w.ffn_gate_shexp, s.a, s.buf_a, T, s.acts, s.dense_h, stream,
               error_msg, &ffn_rounded) ||
        !Dense(w.ffn_up_shexp, s.a, s.buf_b, T, s.acts, s.dense_h, stream,
               error_msg, &ffn_rounded)) {
      return false;
    }
    if (!Ran("MoeRouter",
             rocm::MoeRouter(s.a, Flt(w.ffn_gate_inp), Flt(w.exp_probs_b),
                             s.moe_ids, s.moe_w, T, stream),
             error_msg)) {
      return false;
    }
    if (!RecordExpertRows(block, T, s.z, s.moe_ids, s.moe_w, stream,
                          error_msg)) {
      return false;
    }
    const MoeStacks stacks{w.ffn_gate_exps.type, w.ffn_gate_exps.data,
                           w.ffn_up_exps.data, w.ffn_down_exps.data};
    if (T <= 8) {
      if (!Ran("MoeExpertsRows",
               rocm::MoeExpertsRows(stacks, s.z, s.moe_ids, s.moe_w, s.r, T,
                                    stream),
               error_msg)) {
        return false;
      }
    } else {
      // Wide tiles read each expert's weights once per up to 128 rows; the
      // gathered rows and their order are unchanged, so the products match.
      const bool wide = ExpertTilesWide();
      if (!Ran("MoeExpertsPrompt",
               wide
                   ? rocm::MoeExpertsPromptWide(stacks, s.z, s.moe_ids, s.moe_w,
                                                s.r, T, s.moe_work, stream)
                   : rocm::MoeExpertsPrompt(stacks, s.z, s.moe_ids, s.moe_w,
                                            s.r, T, s.moe_work, stream),
               error_msg)) {
        return false;
      }
    }
    if (!Dense(w.ffn_routed_up, s.r, s.u, T, s.acts, s.dense_h, stream,
               error_msg)) {
      return false;
    }
    superroc::hip::LaunchBatchedSwiGLUActivation(
        s.buf_a, s.buf_b, s.buf_a, nullptr,
        static_cast<std::size_t>(T) * c.expert_latent_length, stream);
    if (!CheckLaunch(error_msg) ||
        !Dense(w.ffn_down_shexp, s.buf_a, s.buf_b, T, s.acts, s.dense_h, stream,
               error_msg)) {
      return false;
    }
    superroc::hip::LaunchBatchedResidualAdd(s.u, s.buf_b, s.u, T, c.hidden_size,
                                            stream);
    if (!CheckLaunch(error_msg)) {
      return false;
    }
  }
  // With fusing on and a plain block behind this one, the write and the
  // next block's read merge into one pass over the rows; that block then
  // skips its read. The kernel keeps the write-then-read values bit for
  // bit, and the tap below still sees the written streams.
  const bool fuse_out = HcFused() && block + 1 < c.trunk_block_count &&
                        !c.layers[block + 1].engram;
  if (fuse_out) {
    const LayerWeights& next = d.layers[block + 1];
    const Hc4Site next_site{Flt(next.hc_attn_fn), Flt(next.hc_attn_base),
                            Flt(next.hc_attn_scale), Flt(next.attn_norm)};
    if (!Ran("Hc4WriteRead",
             rocm::Hc4WriteRead(s.x, s.post, s.u, Flt(w.post_ffw_norm),
                                next_site, s.a, T, stream),
             error_msg)) {
      return false;
    }
  } else if (!Ran("Hc4Write",
                  rocm::Hc4Write(s.x, s.post, s.u, Flt(w.post_ffw_norm), T,
                                 stream),
                  error_msg)) {
    return false;
  }
  return true;
}

// Starts the four per-layer Engram gathers of one pass into `set`: layer l
// holds the 16 rows a token of that layer uses, so the four tickets start
// in block order and each layer waits just before its block. The caller
// keeps the token span alive until the pass waits.
bool Hy4FlashModel::StartEngramSet(Hy4FlashSession::Impl& s,
                                   const Hy4FlashModel::Impl& m,
                                   std::span<const std::uint32_t> tokens,
                                   std::uint32_t pos, int set,
                                   std::string* error_msg) {
  const Hy4FlashConfig& c = m.config;
  if (set < 0 || set >= static_cast<int>(Hy4FlashSession::Impl::kEngramSets)) {
    return false;
  }
  s.WaitEngramSet(set, m.table.get());
  const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
  for (const std::uint32_t id : tokens) {
    if (id >= c.token_map.size()) {
      if (error_msg != nullptr) {
        *error_msg = "hy4_flash token id is outside the token map";
      }
      return false;
    }
  }
  for (std::size_t l = 0; l < Hy4FlashSession::Impl::kEngramLayers; ++l) {
    s.engram_rows[set][l].resize(static_cast<std::size_t>(T) * 16);
    s.engram_host[set][l].resize(static_cast<std::size_t>(T) * 16 * 96);
  }
  for (std::uint32_t t = 0; t < T; ++t) {
    const auto mapped = [&](std::uint32_t back) {
      if (back <= t) {
        return c.token_map[tokens[t - back]];
      }
      const std::uint32_t before = back - t;
      return c
          .token_map[pos >= before ? s.id_log[pos - before] : c.engram_pad_id];
    };
    const std::uint32_t c0 = mapped(0);
    const std::uint32_t c1 = mapped(1);
    const std::uint32_t c2 = mapped(2);
    std::array<std::uint32_t, 64> out{};
    EngramTable::RowsOf(c0, c1, c2, c.engram_multipliers, c.engram_head_offsets,
                        c.engram_head_sizes, out);
    for (std::size_t l = 0; l < Hy4FlashSession::Impl::kEngramLayers; ++l) {
      std::memcpy(s.engram_rows[set][l].data() + t * 16, out.data() + l * 16,
                  16 * sizeof(std::uint32_t));
    }
  }
  for (std::size_t l = 0; l < Hy4FlashSession::Impl::kEngramLayers; ++l) {
    if (!m.table->ReadAsync(s.engram_rows[set][l], s.engram_host[set][l],
                            &s.engram_tick[set][l])) {
      for (std::size_t p = 0; p < l; ++p) {
        m.table->Wait(&s.engram_tick[set][p]);
      }
      if (error_msg != nullptr) {
        *error_msg = "hy4_flash engram read failed";
      }
      return false;
    }
  }
  s.engram_pos[set] = pos;
  s.engram_n[set] = T;
  s.engram_tok[set].assign(tokens.begin(), tokens.end());
  s.engram_live[set] = true;
  s.engram_cur = set;
  return true;
}

// One pass of up to 2048 rows at absolute position `pos`: embed, run every
// block, advance the position and the id log.
bool Hy4FlashModel::RunPass(Hy4FlashSession::Impl& s,
                            const Hy4FlashModel::Impl& m,
                            std::span<const std::uint32_t> tokens,
                            std::string* error_msg) {
  const Hy4FlashConfig& c = m.config;
  const DeviceWeights& d = m.device;
  hipStream_t stream = s.stream;
  const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
  const std::uint32_t pos = s.position;
  if (T == 0 || T > kPassRows) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash pass has no room for this row count";
    }
    return false;
  }
  if (pos + T > s.max_context) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash pass runs past the session context";
    }
    return false;
  }

  // Window buffers that would run over the end compact first.
  for (std::uint32_t b = 0, n = 0; b < c.trunk_block_count; ++b) {
    if (c.layers[b].sparse) {
      continue;
    }
    const std::uint32_t slot = n++;
    if (pos - s.first[slot] + T > kWindowRows) {
      // Overlapping ranges: stage the last 512 rows, then move them front.
      auto* cache = static_cast<std::uint8_t*>(s.window_cache[slot]);
      constexpr std::size_t kRow = 576 * 2;
      const std::size_t src = (pos - 512 - s.first[slot]) * kRow;
      if (hipMemcpyAsync(s.move_stage, cache + src, 512 * kRow,
                         hipMemcpyDeviceToDevice, stream) != hipSuccess ||
          hipMemcpyAsync(cache, s.move_stage, 512 * kRow,
                         hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash window compact failed";
        }
        return false;
      }
      s.first[slot] = pos - 512;
    }
  }
  // Key rings that would run over the end keep their last 16 rows.
  for (std::uint32_t b = 0, n = 0; b < c.trunk_block_count; ++b) {
    if (!c.layers[b].sparse) {
      continue;
    }
    const std::uint32_t slot = n++;
    if (pos - s.kbase[slot] + T > kKeyRows) {
      auto* keys = static_cast<std::uint8_t*>(s.sparse_keys[slot]);
      constexpr std::size_t kRow = 128 * 4;
      const std::size_t src = (pos - 16 - s.kbase[slot]) * kRow;
      if (hipMemcpyAsync(s.move_stage, keys + src, 16 * kRow,
                         hipMemcpyDeviceToDevice, stream) != hipSuccess ||
          hipMemcpyAsync(keys, s.move_stage, 16 * kRow, hipMemcpyDeviceToDevice,
                         stream) != hipSuccess) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash key compact failed";
        }
        return false;
      }
      s.kbase[slot] = pos - 16;
    }
  }

  // Reuse a prefetched next-pass gather when it names this pass, else start
  // the four per-layer gathers now so they run while the embedding below
  // launches. Each layer waits just before its block.
  {
    int use_set = -1;
    for (int cand = 0; cand < static_cast<int>(s.kEngramSets); ++cand) {
      if (!s.engram_live[cand] || s.engram_pos[cand] != pos ||
          s.engram_n[cand] != T || s.engram_tok[cand].size() != tokens.size()) {
        continue;
      }
      bool same = true;
      for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (s.engram_tok[cand][i] != tokens[i]) {
          same = false;
          break;
        }
      }
      if (same) {
        use_set = cand;
        break;
      }
    }
    if (use_set >= 0) {
      s.engram_cur = use_set;
    } else {
      int set = -1;
      for (int cand = 0; cand < static_cast<int>(s.kEngramSets); ++cand) {
        if (!s.engram_live[cand]) {
          set = cand;
          break;
        }
      }
      if (set < 0) {
        s.WaitEngramSet(s.engram_cur, m.table.get());
        set = s.engram_cur;
      }
      if (!StartEngramSet(s, m, tokens, pos, set, error_msg)) {
        s.WaitEngramSet(set, m.table.get());
        return false;
      }
    }
  }

  // Ids, positions and the live mask of this pass.
  s.host_pos.resize(static_cast<std::size_t>(T) * 3);
  s.host_live.resize(T);
  for (std::uint32_t t = 0; t < T; ++t) {
    const std::int32_t p = static_cast<std::int32_t>(pos + t);
    s.host_pos[3 * t] = p;
    s.host_pos[3 * t + 1] = p;
    s.host_pos[3 * t + 2] = p;
    s.host_live[t] = tokens[t] == c.pad_token_id ? 0 : 1;
  }
  if (!CopyToDevice(s.token_d, tokens.data(), static_cast<std::size_t>(T) * 4,
                    stream, "token ids", error_msg) ||
      !CopyToDevice(s.pos_d, s.host_pos.data(), s.host_pos.size() * 4, stream,
                    "positions", error_msg) ||
      !CopyToDevice(s.live_d, s.host_live.data(), T, stream, "live mask",
                    error_msg)) {
    s.WaitEngramSet(s.engram_cur, m.table.get());
    return false;
  }

  // X[t][st] is the token row for all four streams. The four gathers above
  // already run on the pool while these launches queue.
  if (d.token_embd.type == core::GgmlType::kQ8_0) {
    qwen38_flash_next::rocm::EmbedTokens(
        d.token_embd.data, qwen38_flash_next::rocm::WeightType::kQ8_0,
        reinterpret_cast<const std::int32_t*>(s.token_d), s.x, T, c.hidden_size,
        4, stream);
    if (!CheckLaunch(error_msg)) {
      s.WaitEngramSet(s.engram_cur, m.table.get());
      return false;
    }
  } else {
    for (std::uint32_t row = 0; row < T * 4; ++row) {
      superroc::hip::LaunchEmbeddingLookup(
          d.token_embd.data, d.token_embd.type, s.token_d + row / 4,
          s.x + static_cast<std::size_t>(row) * c.hidden_size, c.hidden_size,
          stream);
      if (!CheckLaunch(error_msg)) {
        s.WaitEngramSet(s.engram_cur, m.table.get());
        return false;
      }
    }
  }

  if (s.tap) {
    std::vector<float> host(static_cast<std::size_t>(T) * 4 * c.hidden_size);
    if (!CopyToHost(host.data(), s.x, host.size() * sizeof(float), stream,
                    "streams", error_msg) ||
        !SyncStream(stream, "streams", error_msg)) {
      return false;
    }
    // Block id trunk_block_count marks the embedding output, the input
    // of block 0; real blocks report their own id after BlockPass.
    s.tap(c.trunk_block_count, pos, host);
  }

  for (std::uint32_t b = 0; b < c.trunk_block_count; ++b) {
    if (c.layers[b].engram) {
      // This layer's 16 rows of every token's 64, waited just before use.
      std::uint32_t k = 0;
      for (const std::uint32_t e : c.engram_blocks) {
        if (e == b) {
          break;
        }
        ++k;
      }
      if (k >= s.kEngramLayers ||
          !m.table->Wait(&s.engram_tick[s.engram_cur][k])) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash engram read failed";
        }
        s.WaitEngramSet(s.engram_cur, m.table.get());
        return false;
      }
      const std::vector<float>& layer_e = s.engram_host[s.engram_cur][k];
      if (!CopyToDevice(s.e_d, layer_e.data(), layer_e.size() * 4, stream,
                        "engram rows", error_msg)) {
        s.WaitEngramSet(s.engram_cur, m.table.get());
        return false;
      }
    }
    if (!BlockPass(s, m, d, c, b, pos, T, s.pos_d, error_msg)) {
      s.WaitEngramSet(s.engram_cur, m.table.get());
      return false;
    }
    if (s.tap) {
      std::vector<float> host(static_cast<std::size_t>(T) * 4 * c.hidden_size);
      if (!CopyToHost(host.data(), s.x, host.size() * sizeof(float), stream,
                      "streams", error_msg) ||
          !SyncStream(stream, "streams", error_msg)) {
        return false;
      }
      s.tap(b, pos, host);
    }
  }

  s.WaitEngramSet(s.engram_cur, m.table.get());
  s.position = pos + T;
  s.id_log.insert(s.id_log.end(), tokens.begin(), tokens.end());
  return true;
}

// The head rows of X rows [first, first + count): Hc4Head plus the output
// projection, one Device row a host row.
bool Hy4FlashModel::HeadRows(Hy4FlashSession::Impl& s,
                             const Hy4FlashModel::Impl& m, std::uint32_t first,
                             std::uint32_t count, std::string* error_msg) {
  const Hy4FlashConfig& c = m.config;
  const DeviceWeights& d = m.device;
  hipStream_t stream = s.stream;
  const float* x = s.x + static_cast<std::size_t>(first) * 4 * c.hidden_size;
  if (!Ran("Hc4Head",
           rocm::Hc4Head(x, Flt(d.output_hc_fn), Flt(d.output_hc_base),
                         Flt(d.output_hc_scale), Flt(d.output_norm), s.h, count,
                         stream),
           error_msg)) {
    return false;
  }
  return Dense(d.output, s.h, s.logits, count, s.acts, s.dense_h, stream,
               error_msg);
}

bool Hy4FlashModel::ForwardSlice(Hy4FlashSession::Impl& s,
                                 const Hy4FlashModel::Impl& m,
                                 std::span<const std::uint32_t> tokens,
                                 std::vector<float>* logits, bool all_rows,
                                 std::string* error_msg) {
  const Hy4FlashConfig& c = m.config;
  if (tokens.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash forward takes at least one token";
    }
    return false;
  }
  logits->clear();
  std::size_t done = 0;
  std::uint32_t last_n = 0;
  while (done < tokens.size()) {
    const std::size_t n =
        std::min<std::size_t>(kPassRows, tokens.size() - done);
    if (!RunPass(s, m, tokens.subspan(done, n), error_msg)) {
      s.WaitAllEngram(m.table.get());
      return false;
    }
    // When the prompt holds more passes, the next pass reads while this
    // pass runs on the device, into the second host set.
    if (done + n < tokens.size()) {
      const std::size_t nn =
          std::min<std::size_t>(kPassRows, tokens.size() - done - n);
      const int next_set = (s.engram_cur + 1) % static_cast<int>(s.kEngramSets);
      std::string ignored;
      StartEngramSet(s, m, tokens.subspan(done + n, nn), s.position, next_set,
                     &ignored);
    }
    last_n = static_cast<std::uint32_t>(n);
    if (all_rows) {
      std::size_t hdone = 0;
      while (hdone < n) {
        const std::size_t hn = std::min<std::size_t>(kHeadSlice, n - hdone);
        if (!HeadRows(s, m, static_cast<std::uint32_t>(hdone),
                      static_cast<std::uint32_t>(hn), error_msg) ||
            !SyncStream(s.stream, "head", error_msg)) {
          s.WaitAllEngram(m.table.get());
          return false;
        }
        const std::size_t was = logits->size();
        logits->resize(was + hn * c.vocab_size);
        if (!CopyToHost(logits->data() + was, s.logits,
                        hn * c.vocab_size * sizeof(float), s.stream, "logits",
                        error_msg) ||
            !SyncStream(s.stream, "logits readback", error_msg)) {
          s.WaitAllEngram(m.table.get());
          return false;
        }
        hdone += hn;
      }
    }
    done += n;
  }
  if (!all_rows) {
    // X still holds the last pass; the last row is its prediction.
    if (!HeadRows(s, m, last_n - 1, 1, error_msg) ||
        !SyncStream(s.stream, "head", error_msg)) {
      s.WaitAllEngram(m.table.get());
      return false;
    }
    logits->resize(c.vocab_size);
    if (!CopyToHost(logits->data(), s.logits,
                    static_cast<std::size_t>(c.vocab_size) * sizeof(float),
                    s.stream, "logits", error_msg) ||
        !SyncStream(s.stream, "logits readback", error_msg)) {
      s.WaitAllEngram(m.table.get());
      return false;
    }
  }
  const bool synced = SyncStream(s.stream, "forward", error_msg);
  s.WaitAllEngram(m.table.get());
  return synced;
}

// Uploads every tensor except the table into the cursor's arena. Small F32
// matrices stored as Q8_0 or BF16 go up decoded to F32; everything else
// keeps its stored packed form.
bool UploadAll(UploadCursor& cu, const Weights& w, DeviceWeights& d) {
  d.token_embd = cu.Tensor(w.token_embd, false);
  d.output = cu.Tensor(w.output, false);
  d.output_norm = cu.Vec(w.output_norm);
  d.output_hc_base = cu.Vec(w.output_hc_base);
  d.output_hc_fn = cu.Tensor(w.output_hc_fn, true);
  d.output_hc_scale = cu.Vec(w.output_hc_scale);
  d.layers.resize(w.layers.size());
  for (std::size_t i = 0; i < w.layers.size(); ++i) {
    const LayerWeights& src = w.layers[i];
    LayerWeights& out = d.layers[i];
    out.sparse = src.sparse;
    out.heads = src.heads;
    out.attn_norm = cu.Vec(src.attn_norm);
    out.attn_q_a = cu.Tensor(src.attn_q_a, false);
    out.attn_q_a_norm = cu.Vec(src.attn_q_a_norm);
    out.attn_kv_a_mqa = cu.Tensor(src.attn_kv_a_mqa, false);
    out.attn_kv_a_norm = cu.Vec(src.attn_kv_a_norm);
    out.attn_k_b = cu.Tensor(src.attn_k_b, false);
    out.attn_v_b = cu.Tensor(src.attn_v_b, false);
    out.attn_gate = cu.Tensor(src.attn_gate, false);
    out.attn_q_b = cu.Tensor(src.attn_q_b, false);
    out.attn_output = cu.Tensor(src.attn_output, false);
    out.attn_sinks = cu.Vec(src.attn_sinks);
    out.post_attention_norm = cu.Vec(src.post_attention_norm);
    out.ffn_norm = cu.Vec(src.ffn_norm);
    out.post_ffw_norm = cu.Vec(src.post_ffw_norm);
    out.hc_attn_fn = cu.Tensor(src.hc_attn_fn, true);
    out.hc_attn_base = cu.Vec(src.hc_attn_base);
    out.hc_attn_scale = cu.Vec(src.hc_attn_scale);
    out.hc_ffn_fn = cu.Tensor(src.hc_ffn_fn, true);
    out.hc_ffn_base = cu.Vec(src.hc_ffn_base);
    out.hc_ffn_scale = cu.Vec(src.hc_ffn_scale);
    if (src.sparse) {
      out.indexer_attn_k = cu.Tensor(src.indexer_attn_k, false);
      out.indexer_attn_q_b = cu.Tensor(src.indexer_attn_q_b, false);
      out.indexer_k_norm = cu.Vec(src.indexer_k_norm);
      out.indexer_proj = cu.Tensor(src.indexer_proj, true);
      out.indexer_compressor_ape = cu.Tensor(src.indexer_compressor_ape, false);
      out.indexer_compressor_gate =
          cu.Tensor(src.indexer_compressor_gate, true);
      out.indexer_compressor_value =
          cu.Tensor(src.indexer_compressor_value, true);
      out.indexer_compressor_norm = cu.Vec(src.indexer_compressor_norm);
    }
    if (i == 0) {
      out.ffn_gate = cu.Tensor(src.ffn_gate, false);
      out.ffn_up = cu.Tensor(src.ffn_up, false);
      out.ffn_down = cu.Tensor(src.ffn_down, false);
    } else {
      out.ffn_gate_inp = cu.Tensor(src.ffn_gate_inp, false);
      out.exp_probs_b = cu.Vec(src.exp_probs_b);
      out.ffn_gate_exps = cu.Tensor(src.ffn_gate_exps, false);
      out.ffn_up_exps = cu.Tensor(src.ffn_up_exps, false);
      out.ffn_down_exps = cu.Tensor(src.ffn_down_exps, false);
      out.ffn_routed_down = cu.Tensor(src.ffn_routed_down, false);
      out.ffn_routed_up = cu.Tensor(src.ffn_routed_up, false);
      out.ffn_gate_shexp = cu.Tensor(src.ffn_gate_shexp, false);
      out.ffn_up_shexp = cu.Tensor(src.ffn_up_shexp, false);
      out.ffn_down_shexp = cu.Tensor(src.ffn_down_shexp, false);
    }
    if (!src.engram_kv.empty()) {
      out.engram_kv = cu.Tensor(src.engram_kv, false);
      out.engram_kv_b = cu.Tensor(src.engram_kv_b, false);
      out.engram_gate = cu.Tensor(src.engram_gate, false);
      out.engram_hc_scale = cu.Tensor(src.engram_hc_scale, false);
      out.engram_lookup_norm = cu.Tensor(src.engram_lookup_norm, false);
      out.engram_pre_gamma = cu.Vec(src.engram_pre_gamma);
    }
    if (!cu.ok) {
      return false;
    }
  }
  return cu.ok;
}

bool Hy4FlashModel::Init(const std::string& model_path,
                         const ModelOptions& options, std::string* error_msg) {
  std::string error;
  auto reader = core::GgufReader::OpenFile(model_path, &error);
  if (reader == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash open failed: " + error;
    }
    return false;
  }
  auto config = ParseHy4FlashConfig(*reader, &error);
  if (!config.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash config failed: " + error;
    }
    return false;
  }
  auto weights = Weights::Bind(*reader, *config, &error);
  if (!weights.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash bind failed: " + error;
    }
    return false;
  }
  const std::uint32_t max_context =
      options.max_context != 0 ? options.max_context : config->context_length;
  if (max_context == 0 || max_context > config->context_length) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash context is outside the artifact's context";
    }
    return false;
  }

  // Measure, allocate one arena, then fill it.
  UploadCursor measure{nullptr, 0, 0, 0, &error, true};
  DeviceWeights sized;
  if (!UploadAll(measure, *weights, sized)) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash sizing failed: " + error;
    }
    return false;
  }
  std::uint8_t* arena = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&arena), measure.offset) !=
      hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash has no room for the weight arena";
    }
    return false;
  }
  UploadCursor fill{arena, 0, 0, 0, &error, true};
  DeviceWeights device;
  if (!UploadAll(fill, *weights, device)) {
    hipFree(arena);
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash upload failed: " + error;
    }
    return false;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    hipFree(arena);
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash upload failed: device error";
    }
    return false;
  }

  // The table stays in the file: dup the shard's descriptor for preads.
  const auto regions = reader->GetMappedRegions();
  if (weights->table.shard >= regions.size() ||
      regions[weights->table.shard].file_descriptor < 0) {
    hipFree(arena);
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash table has no file behind it";
    }
    return false;
  }
  auto table = EngramTable::Open(
      regions[weights->table.shard].file_descriptor, weights->table.file_offset,
      weights->table.rows, weights->config.engram_row_dim, weights->table.type,
      &error);
  if (table == nullptr) {
    hipFree(arena);
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash table open failed: " + error;
    }
    return false;
  }

  impl_ = std::make_unique<Impl>();
  impl_->config = *config;
  impl_->options = options;
  impl_->options.max_context = max_context;
  impl_->report.tensors = fill.tensors;
  impl_->report.tensor_bytes = fill.file_bytes;
  impl_->report.device_bytes = fill.offset;
  impl_->arena = arena;
  impl_->arena_bytes = fill.offset;
  impl_->device = device;
  impl_->table = std::move(table);
  return true;
}

std::shared_ptr<Hy4FlashModel> Hy4FlashModel::Load(
    const std::string& model_path, const ModelOptions& options,
    std::string* error_msg) {
  auto model = std::shared_ptr<Hy4FlashModel>(new Hy4FlashModel());
  if (!model->Init(model_path, options, error_msg)) {
    return nullptr;
  }
  return model;
}

Hy4FlashModel::~Hy4FlashModel() {
  if (impl_ != nullptr && impl_->arena != nullptr) {
    hipFree(impl_->arena);
  }
}

const Hy4FlashConfig& Hy4FlashModel::config() const noexcept {
  return impl_->config;
}

const LoadReport& Hy4FlashModel::load_report() const noexcept {
  return impl_->report;
}

std::uint32_t Hy4FlashModel::MaxContext() const noexcept {
  return impl_->options.max_context;
}

std::shared_ptr<Hy4FlashSession> Hy4FlashModel::CreateSession(
    std::uint32_t max_context, std::string* error_msg) {
  const std::uint32_t mc =
      max_context != 0 ? max_context : impl_->options.max_context;
  if (mc == 0 || mc > impl_->config.context_length) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash session context is outside the artifact's";
    }
    return nullptr;
  }
  const Hy4FlashConfig& c = impl_->config;
  auto session = std::shared_ptr<Hy4FlashSession>(new Hy4FlashSession());
  session->impl_ = std::make_unique<Hy4FlashSession::Impl>();
  Hy4FlashSession::Impl& s = *session->impl_;
  s.model = shared_from_this();
  s.max_context = mc;
  if (hipStreamCreate(&s.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash cannot create a session stream";
    }
    return nullptr;
  }
  const auto alloc = [&](void** out, std::size_t bytes, const char* what) {
    return s.Alloc(out, bytes, what, error_msg);
  };
  std::uint32_t windows = 0;
  std::uint32_t sparses = 0;
  for (std::uint32_t b = 0; b < c.trunk_block_count; ++b) {
    if (c.layers[b].sparse) {
      ++sparses;
    } else {
      ++windows;
    }
  }
  s.first.assign(windows, 0);
  s.pooled.assign(sparses, 0);
  s.kbase.assign(sparses, 0);
  s.window_cache.assign(windows, nullptr);
  s.sparse_cache.assign(sparses, nullptr);
  s.sparse_groups.assign(sparses, nullptr);
  s.sparse_keys.assign(sparses, nullptr);
  for (std::uint32_t i = 0; i < windows; ++i) {
    if (!alloc(&s.window_cache[i], kWindowRows * 576 * 2, "window cache")) {
      return nullptr;
    }
  }
  for (std::uint32_t i = 0; i < sparses; ++i) {
    if (!alloc(&s.sparse_cache[i], static_cast<std::size_t>(mc) * 576 * 2,
               "sparse cache") ||
        !alloc(&s.sparse_groups[i],
               (static_cast<std::size_t>(mc) / 4 + 1) * 128 * 2,
               "sparse groups") ||
        !alloc(&s.sparse_keys[i], static_cast<std::size_t>(kKeyRows) * 128 * 4,
               "sparse token keys")) {
      return nullptr;
    }
  }
  const auto f32 = [&](float** out, std::size_t n, const char* what) {
    return alloc(reinterpret_cast<void**>(out), n * 4, what);
  };
  const std::size_t H = c.hidden_size;
  const std::size_t V = c.vocab_size;
  if (!f32(&s.x, kPassRows * 4 * H, "streams") ||
      !f32(&s.post, kPassRows * 8, "stream posts") ||
      !f32(&s.a, kPassRows * H, "attention input") ||
      !f32(&s.qa, kPassRows * c.q_lora_rank, "queries") ||
      !f32(&s.qr, kPassRows * c.q_lora_rank, "normed queries") ||
      !f32(&s.ka, kPassRows * c.key_length, "compressed keys") ||
      !f32(&s.g, kPassRows * 64 * 256, "gates") ||
      !f32(&s.q, kPassRows * 64 * 256, "head queries") ||
      !f32(&s.query, kPassRows * 64 * 576, "mla queries") ||
      !f32(&s.lat, kPassRows * 64 * 512, "latents") ||
      !f32(&s.o, kPassRows * 64 * 256, "head outputs") ||
      !f32(&s.u, kPassRows * H, "branch outputs") ||
      !f32(&s.wide0, kPassRows * 64 * 256, "wide scratch 0") ||
      !f32(&s.wide1, kPassRows * 64 * 256, "wide scratch 1") ||
      !f32(&s.z, kPassRows * c.expert_latent_length, "routed inputs") ||
      !f32(&s.r, kPassRows * c.expert_latent_length, "expert outputs") ||
      !f32(&s.kv, kPassRows * 5 * H, "engram projections") ||
      !f32(&s.n, kPassRows * c.expert_latent_length, "engram rows") ||
      !f32(&s.buf_a, kPassRows * c.expert_latent_length, "ffn scratch a") ||
      !f32(&s.buf_b, kPassRows * H, "ffn scratch b") ||
      !f32(&s.h, kPassRows * H, "head rows") ||
      !f32(&s.logits, kHeadSlice * V, "logits slice")) {
    return nullptr;
  }
  if (!alloc(&s.acts,
             superroc::hip::QuantizedActivationBytes(kPassRows, 64 * 256),
             "rounded inputs") ||
      !alloc(reinterpret_cast<void**>(&s.query_h),
             static_cast<std::size_t>(kPassRows) * 64 * 576 * 2,
             "half queries") ||
      !alloc(reinterpret_cast<void**>(&s.lat_h),
             static_cast<std::size_t>(kPassRows) * 64 * 512 * 2,
             "half latents") ||
      !alloc(&s.band_work, rocm::MlaBandWorkBytes(kPassRows, 64),
             "band work") ||
      !alloc(reinterpret_cast<void**>(&s.dense_h),
             static_cast<std::size_t>(kPassRows) * kDenseCols * 2,
             "half dense inputs") ||
      !alloc(reinterpret_cast<void**>(&s.e_d), kPassRows * 16 * 96 * 4,
             "engram device rows") ||
      !alloc(reinterpret_cast<void**>(&s.live_d), kPassRows, "live mask") ||
      !alloc(reinterpret_cast<void**>(&s.token_d), kPassRows * 4,
             "token ids") ||
      !alloc(reinterpret_cast<void**>(&s.pos_d), kPassRows * 3 * 4,
             "positions") ||
      !alloc(reinterpret_cast<void**>(&s.moe_ids), kPassRows * 16 * 4,
             "expert ids") ||
      !alloc(reinterpret_cast<void**>(&s.moe_w), kPassRows * 16 * 4,
             "expert weights") ||
      !alloc(&s.moe_work, rocm::MoePromptWorkBytes(kPassRows),
             "expert prompt work") ||
      !alloc(reinterpret_cast<void**>(&s.kpool_index), kPassRows * 2048 * 4,
             "selected rows") ||
      !alloc(reinterpret_cast<void**>(&s.kpool_counts), kPassRows * 4,
             "selected counts") ||
      !alloc(reinterpret_cast<void**>(&s.keys_stage), kPassRows * 128 * 4,
             "token key staging") ||
      !alloc(reinterpret_cast<void**>(&s.grp_pos_d), 513 * 3 * 4,
             "group positions") ||
      !alloc(reinterpret_cast<void**>(&s.draft_lists),
             static_cast<std::size_t>(5) * 8 * 2048 * 4, "draft row lists") ||
      !alloc(reinterpret_cast<void**>(&s.draft_counts),
             static_cast<std::size_t>(5) * 8 * 4, "draft row counts") ||
      !alloc(&s.move_stage, 512 * 576 * 2, "compact staging")) {
    return nullptr;
  }
  session->max_context_ = mc;
  return session;
}

bool Hy4FlashSession::Forward(std::span<const std::uint32_t> tokens,
                              std::vector<float>* logits_of_last,
                              std::string* error_msg) {
  if (logits_of_last == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash forward needs a logits output";
    }
    return false;
  }
  if (!Hy4FlashModel::ForwardSlice(*impl_, *impl_->model->impl_, tokens,
                                   logits_of_last, false, error_msg)) {
    return false;
  }
  // s.h holds the last row only.
  impl_->hidden_first = impl_->position - 1;
  impl_->hidden_rows = 1;
  return true;
}

bool Hy4FlashSession::ForwardAllRows(std::span<const std::uint32_t> tokens,
                                     std::vector<float>* logits_of_every_row,
                                     std::string* error_msg) {
  if (logits_of_every_row == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash forward needs a logits output";
    }
    return false;
  }
  return Hy4FlashModel::ForwardSlice(*impl_, *impl_->model->impl_, tokens,
                                     logits_of_every_row, true, error_msg);
}

bool Hy4FlashSession::Verify(std::span<const std::uint32_t> tokens,
                             std::vector<float>* logits_of_every_row,
                             std::string* error_msg) {
  if (tokens.size() < 1 || tokens.size() > 8) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash verify takes 1 to 8 rows";
    }
    return false;
  }
  if (!ForwardAllRows(tokens, logits_of_every_row, error_msg)) {
    return false;
  }
  // s.h holds every row of the pass.
  impl_->hidden_first =
      impl_->position - static_cast<std::uint32_t>(tokens.size());
  impl_->hidden_rows = static_cast<std::uint32_t>(tokens.size());
  return true;
}

bool Hy4FlashSession::TakeBack(std::uint32_t n, std::string* error_msg) {
  Hy4FlashSession::Impl& s = *impl_;
  const Hy4FlashConfig& c = impl_->model->impl_->config;
  if (n > s.position) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash cannot take back past the start";
    }
    return false;
  }
  const std::uint32_t next = s.position - n;
  // Window rows before a block's first are compacted away: taking back
  // past them would need rows the device no longer holds.
  for (std::uint32_t b = 0, slot = 0; b < c.trunk_block_count; ++b) {
    if (c.layers[b].sparse) {
      continue;
    }
    const std::uint32_t need = next > 511 ? next - 511 : 0;
    if (s.first[slot] > need) {
      if (error_msg != nullptr) {
        *error_msg =
            "hy4_flash cannot take back past the compacted window rows";
      }
      return false;
    }
    ++slot;
  }
  // Sparse groups at and after the first changed position are pooled again
  // when complete; their straddling keys must still be in the ring.
  for (std::uint32_t b = 0, slot = 0; b < c.trunk_block_count; ++b) {
    if (!c.layers[b].sparse) {
      continue;
    }
    const std::uint32_t keep = next / 4;
    if (s.kbase[slot] > 4 * keep) {
      if (error_msg != nullptr) {
        *error_msg = "hy4_flash cannot take back past the pooled key horizon";
      }
      return false;
    }
    s.pooled[slot] = std::min(s.pooled[slot], keep);
    ++slot;
  }
  EngramTable* table = s.model != nullptr && s.model->impl_ != nullptr
                           ? s.model->impl_->table.get()
                           : nullptr;
  s.WaitAllEngram(table);
  s.position = next;
  s.id_log.resize(next);
  return true;
}

std::uint32_t Hy4FlashSession::Position() const noexcept {
  return impl_->position;
}

std::uint32_t Hy4FlashSession::MaxContext() const noexcept {
  return max_context_;
}

namespace {

// The drafter's target layers and the slot list each one reads.
constexpr std::uint32_t kDraftBlocks[5] = {25, 29, 33, 37, 41};

// True when the buffered row lists cover absolute position `row`.
bool DraftListCovers(std::uint32_t first, std::uint32_t rows,
                     std::uint32_t row) {
  return rows != 0 && row >= first && row - first < rows;
}

}  // namespace

std::uint32_t Hy4FlashSession::DraftMaxSlots() const noexcept {
  const Hy4FlashSession::Impl& s = *impl_;
  if (s.position == 0) {
    return 0;
  }
  const std::uint32_t anchor = s.position - 1;
  if (anchor < s.hidden_first || anchor - s.hidden_first >= s.hidden_rows) {
    return 0;
  }
  if (s.position + kDflySlots <= 2048) {
    return kDflySlots;
  }
  if (DraftListCovers(s.draft_list_first, s.draft_list_rows, anchor)) {
    return kDflySlots;
  }
  if (s.position >= 2048) {
    return 0;
  }
  return 2048 - s.position;
}

bool Hy4FlashSession::Drafts(DflyView* view) {
  if (view == nullptr) {
    return false;
  }
  Hy4FlashSession::Impl& s = *impl_;
  if (DraftMaxSlots() == 0) {
    return false;
  }
  const Hy4FlashSession::Impl& cs = s;
  const Hy4FlashConfig& c = impl_->model->impl_->config;
  const std::uint32_t anchor = s.position - 1;
  const std::size_t hidden_rows = c.hidden_size;
  view->stream = s.stream;
  view->hidden =
      s.h + static_cast<std::size_t>(anchor - s.hidden_first) * hidden_rows;
  view->position = s.position;
  // Without lists the anchor sees rows 0 .. position - 1; with them the
  // buffered selection of the anchor's own row.
  const bool has_lists =
      DraftListCovers(cs.draft_list_first, cs.draft_list_rows, anchor);
  for (std::uint32_t l = 0; l < kDflyLayers; ++l) {
    const std::uint32_t slot = SlotOf(c, kDraftBlocks[l]);
    view->rows[l] = static_cast<__half*>(s.sparse_cache[slot]);
    if (!has_lists) {
      view->list[l] = nullptr;
      view->count[l] = nullptr;
    } else {
      const std::uint32_t r = anchor - s.draft_list_first;
      view->list[l] = s.draft_lists + (l * 8 + r) * 2048;
      view->count[l] = s.draft_counts + l * 8 + r;
    }
  }
  return true;
}

DflyTarget Hy4FlashModel::DrafterTarget() const {
  const DeviceWeights& d = impl_->device;
  DflyTarget target;
  target.embed_type = d.token_embd.type;
  target.embed = d.token_embd.data;
  target.output_type = d.output.type;
  target.output = d.output.data;
  target.theta = impl_->config.rope_freq_base;
  return target;
}

void Hy4FlashSession::Reset() {
  Hy4FlashSession::Impl& s = *impl_;
  EngramTable* table = nullptr;
  if (s.model != nullptr && s.model->impl_ != nullptr) {
    table = s.model->impl_->table.get();
  }
  s.WaitAllEngram(table);
  s.position = 0;
  s.id_log.clear();
  std::fill(s.first.begin(), s.first.end(), 0);
  std::fill(s.pooled.begin(), s.pooled.end(), 0);
  std::fill(s.kbase.begin(), s.kbase.end(), 0);
  s.hidden_first = 0;
  s.hidden_rows = 0;
  s.draft_list_first = 0;
  s.draft_list_rows = 0;
}

void Hy4FlashSession::ArmDrafter() {
  impl_->drafter_armed = true;
}

std::size_t Hy4FlashSession::AllocatedBytes() const noexcept {
  return impl_->dev_bytes;
}

void Hy4FlashSession::TapBlocks(BlockTap tap) {
  impl_->tap = std::move(tap);
}

Hy4FlashSession::~Hy4FlashSession() = default;

namespace {

// Snapshot layout: header (magic, version, position, last two ids), then
// per block in order: sparse blocks carry the pooled group count, the
// cache rows and group keys up to the position, the key base and kept
// count, and the last token keys; window blocks carry the base position,
// the kept row count, and the last cache rows.
std::size_t SnapshotBytes(const Hy4FlashConfig& c, std::uint32_t position,
                          const std::vector<std::uint32_t>& pooled) {
  std::size_t bytes = 5 * 4;
  std::uint32_t sparse = 0;
  for (std::uint32_t b = 0; b < c.trunk_block_count; ++b) {
    if (c.layers[b].sparse) {
      const std::uint32_t groups = pooled[sparse++];
      const std::uint32_t kept = position < 16 ? position : 16;
      bytes += 4 + static_cast<std::size_t>(position) * 576 * 2 +
               static_cast<std::size_t>(groups) * 128 * 2 + 4 + 4 +
               static_cast<std::size_t>(kept) * 128 * 4;
    } else {
      const std::uint32_t count = position < 512 ? position : 512;
      bytes += 4 + 4 + static_cast<std::size_t>(count) * 576 * 2;
    }
  }
  return bytes;
}

void PutU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  const std::size_t at = out.size();
  out.resize(at + 4);
  std::memcpy(out.data() + at, &v, 4);
}

bool GetU32(std::span<const std::uint8_t>& in, std::uint32_t* v) {
  if (in.size() < 4) {
    return false;
  }
  std::memcpy(v, in.data(), 4);
  in = in.subspan(4);
  return true;
}

}  // namespace

std::size_t Hy4FlashModel::SessionBytes(const Hy4FlashSession& session) const {
  return SnapshotBytes(impl_->config, session.impl_->position,
                       session.impl_->pooled);
}

std::size_t Hy4FlashModel::SessionBytesAt(std::uint32_t position) const {
  return SnapshotBytes(impl_->config, position,
                       std::vector<std::uint32_t>(
                           impl_->config.trunk_block_count, position / 4));
}

bool Hy4FlashModel::SaveSession(const Hy4FlashSession& session,
                                std::span<std::uint8_t> image,
                                std::string* error_msg) const {
  const Hy4FlashSession::Impl& s = *session.impl_;
  if (image.size() != SessionBytes(session)) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash snapshot image has the wrong size";
    }
    return false;
  }
  const std::uint32_t pos = s.position;
  const std::uint32_t id0 = pos > 0 ? s.id_log[pos - 1] : 0;
  const std::uint32_t id1 = pos > 1 ? s.id_log[pos - 2] : 0;
  std::vector<std::uint8_t> head;
  PutU32(head, kSnapshotMagic);
  PutU32(head, kSnapshotVersion);
  PutU32(head, pos);
  PutU32(head, id0);
  PutU32(head, id1);
  std::memcpy(image.data(), head.data(), head.size());
  std::size_t at = head.size();
  hipStream_t stream = s.stream;
  std::uint32_t sparse = 0;
  std::uint32_t window = 0;
  for (std::uint32_t b = 0; b < impl_->config.trunk_block_count; ++b) {
    if (impl_->config.layers[b].sparse) {
      const std::uint32_t slot = sparse++;
      const std::uint32_t groups = s.pooled[slot];
      const std::uint32_t kept = pos < 16 ? pos : 16;
      // The saved key base is the first saved key, so base + kept is the
      // position however far back the live ring reaches.
      const std::uint32_t kbase = pos - kept;
      std::memcpy(image.data() + at, &groups, 4);
      at += 4;
      if (!CopyToHost(image.data() + at, s.sparse_cache[slot],
                      static_cast<std::size_t>(pos) * 576 * 2, stream,
                      "snapshot rows", error_msg) ||
          !CopyToHost(image.data() + at + pos * 576 * 2, s.sparse_groups[slot],
                      static_cast<std::size_t>(groups) * 128 * 2, stream,
                      "snapshot groups", error_msg)) {
        return false;
      }
      at += static_cast<std::size_t>(pos) * 576 * 2 +
            static_cast<std::size_t>(groups) * 128 * 2;
      const auto* keys = static_cast<const std::uint8_t*>(s.sparse_keys[slot]);
      const std::size_t key_off = (kbase - s.kbase[slot]) * 128 * 4;
      std::memcpy(image.data() + at, &kbase, 4);
      std::memcpy(image.data() + at + 4, &kept, 4);
      at += 8;
      if (!CopyToHost(image.data() + at, keys + key_off,
                      static_cast<std::size_t>(kept) * 128 * 4, stream,
                      "snapshot keys", error_msg)) {
        return false;
      }
      at += static_cast<std::size_t>(kept) * 128 * 4;
    } else {
      const std::uint32_t slot = window++;
      const std::uint32_t count = pos < 512 ? pos : 512;
      const std::uint32_t base = pos - count;
      const auto* cache =
          static_cast<const std::uint8_t*>(s.window_cache[slot]);
      const std::size_t off = (base - s.first[slot]) * 576 * 2;
      std::memcpy(image.data() + at, &base, 4);
      std::memcpy(image.data() + at + 4, &count, 4);
      at += 8;
      if (!CopyToHost(image.data() + at, cache + off,
                      static_cast<std::size_t>(count) * 576 * 2, stream,
                      "snapshot window rows", error_msg)) {
        return false;
      }
      at += static_cast<std::size_t>(count) * 576 * 2;
    }
  }
  return SyncStream(stream, "snapshot save", error_msg);
}

bool Hy4FlashModel::RestoreSession(Hy4FlashSession& session,
                                   std::span<const std::uint8_t> image,
                                   std::string* error_msg) const {
  Hy4FlashSession::Impl& s = *session.impl_;
  std::span<const std::uint8_t> in = image;
  std::uint32_t magic = 0;
  std::uint32_t version = 0;
  std::uint32_t pos = 0;
  std::uint32_t id0 = 0;
  std::uint32_t id1 = 0;
  if (!GetU32(in, &magic) || !GetU32(in, &version) || !GetU32(in, &pos) ||
      !GetU32(in, &id0) || !GetU32(in, &id1) || magic != kSnapshotMagic ||
      version != kSnapshotVersion || pos > s.max_context ||
      id0 >= impl_->config.vocab_size || id1 >= impl_->config.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash snapshot header is not this model";
    }
    return false;
  }
  // Block geometry comes from this model's config; the byte counts must
  // match it exactly, else the image is from another geometry.
  std::uint32_t sparse = 0;
  std::uint32_t window = 0;
  struct Piece {
    std::uint32_t block;
    std::uint32_t groups;
    std::uint32_t kbase;
    std::uint32_t kept;
    std::uint32_t base;
    std::uint32_t count;
  };
  std::vector<Piece> pieces;
  for (std::uint32_t b = 0; b < impl_->config.trunk_block_count; ++b) {
    Piece piece{b, 0, 0, 0, 0, 0};
    if (impl_->config.layers[b].sparse) {
      if (!GetU32(in, &piece.groups)) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash snapshot ends early";
        }
        return false;
      }
      if (piece.groups > pos / 4 + 1) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash snapshot groups are past the position";
        }
        return false;
      }
      const std::size_t prefix =
          static_cast<std::size_t>(pos) * 576 * 2 +
          static_cast<std::size_t>(piece.groups) * 128 * 2 + 8;
      if (in.size() < prefix) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash snapshot ends early";
        }
        return false;
      }
      std::uint32_t file_kbase = 0;
      std::uint32_t file_kept = 0;
      std::memcpy(&file_kbase,
                  in.data() + pos * 576 * 2 + piece.groups * 128 * 2, 4);
      std::memcpy(&file_kept,
                  in.data() + pos * 576 * 2 + piece.groups * 128 * 2 + 4, 4);
      if (file_kept > 16 || file_kbase + file_kept != pos) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash snapshot keys do not end at the position";
        }
        return false;
      }
      const std::size_t need =
          prefix + static_cast<std::size_t>(file_kept) * 128 * 4;
      if (in.size() < need) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash snapshot ends early";
        }
        return false;
      }
      piece.kbase = file_kbase;
      piece.kept = file_kept;
      in = in.subspan(need);
      ++sparse;
    } else {
      if (in.size() < 8) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash snapshot ends early";
        }
        return false;
      }
      std::memcpy(&piece.base, in.data(), 4);
      std::memcpy(&piece.count, in.data() + 4, 4);
      const std::uint32_t want = pos < 512 ? pos : 512;
      if (piece.count != want || piece.base + piece.count != pos) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash snapshot window is not the last rows";
        }
        return false;
      }
      const std::size_t need =
          8 + static_cast<std::size_t>(piece.count) * 576 * 2;
      if (in.size() < need) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash snapshot ends early";
        }
        return false;
      }
      in = in.subspan(need);
      ++window;
    }
    pieces.push_back(piece);
  }
  if (!in.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash snapshot has trailing bytes";
    }
    return false;
  }

  session.Reset();
  in = image.subspan(20);
  hipStream_t stream = s.stream;
  for (const Piece& piece : pieces) {
    const std::uint32_t b = piece.block;
    if (impl_->config.layers[b].sparse) {
      const std::uint32_t slot = SlotOf(impl_->config, b);
      const std::uint8_t* rows = in.data() + 4;  // behind the group count
      const std::uint8_t* groups =
          rows + static_cast<std::size_t>(pos) * 576 * 2;
      const std::uint8_t* keys =
          groups + static_cast<std::size_t>(piece.groups) * 128 * 2 + 8;
      if (hipMemcpyAsync(s.sparse_cache[slot], rows,
                         static_cast<std::size_t>(pos) * 576 * 2,
                         hipMemcpyHostToDevice, stream) != hipSuccess ||
          hipMemcpyAsync(s.sparse_groups[slot], groups,
                         static_cast<std::size_t>(piece.groups) * 128 * 2,
                         hipMemcpyHostToDevice, stream) != hipSuccess ||
          hipMemcpyAsync(s.sparse_keys[slot], keys,
                         static_cast<std::size_t>(piece.kept) * 128 * 4,
                         hipMemcpyHostToDevice, stream) != hipSuccess) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash snapshot restore copy failed";
        }
        return false;
      }
      s.pooled[slot] = piece.groups;
      s.kbase[slot] = piece.kbase;
      in = in.subspan(4 + pos * 576 * 2 + piece.groups * 128 * 2 + 8 +
                      piece.kept * 128 * 4);
    } else {
      const std::uint32_t slot = SlotOf(impl_->config, b);
      const std::uint8_t* rows = in.data() + 8;
      if (hipMemcpyAsync(s.window_cache[slot], rows,
                         static_cast<std::size_t>(piece.count) * 576 * 2,
                         hipMemcpyHostToDevice, stream) != hipSuccess) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash snapshot restore copy failed";
        }
        return false;
      }
      s.first[slot] = piece.base;
      in = in.subspan(8 + piece.count * 576 * 2);
    }
  }
  s.position = pos;
  s.id_log.assign(pos, impl_->config.pad_token_id);
  if (pos > 0) {
    s.id_log[pos - 1] = id0;
  }
  if (pos > 1) {
    s.id_log[pos - 2] = id1;
  }
  return SyncStream(stream, "snapshot restore", error_msg);
}

}  // namespace superroc::models::hy4_flash

#endif  // defined(ENGINE_ENABLE_HIP)