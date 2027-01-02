#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/executor.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/hip/direct_step.hpp"
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/glimmer/glimmer_profile.hpp"
#include "src/models/glimmer/hip/glimmer_attention.hpp"
#include "src/models/glimmer/hip/glimmer_decode.hpp"
#include "src/models/glimmer/hip/glimmer_fp5.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/next_rows.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/models/qwen/hip/ops/step_fuse.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "src/models/qwen/hip/ops/token.hpp"

namespace superroc::hip {
namespace {

void CheckGpu(const char* what) {
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(what);
  }
}

// Copy the sliding-window ring rows [stage_base, start_pos) into the stage's
// linear positions [0, old_rows), head-major fp32 and token-major fp16.
void GatherGlimmerRingToStage(const core::ModelConfig& config,
                              std::uint32_t stage_base,
                              std::uint32_t old_rows, std::uint32_t stage_rows,
                              std::uint32_t ring_rows, const float* ring_k,
                              const float* ring_v, const void* ring_kf16,
                              const void* ring_vf16, float* stage_k,
                              float* stage_v, void* stage_kf16,
                              void* stage_vf16, bool gather_fp16,
                              hipStream_t stream) {
  if (old_rows == 0) {
    return;
  }
  const std::uint32_t nkv = config.num_key_value_heads;
  const std::uint32_t hd = config.head_dim;
  const std::uint32_t start_pos = stage_base + old_rows;
  const std::uint32_t ring_begin =
      start_pos >= ring_rows ? start_pos - ring_rows : 0U;
  const std::uint32_t avail_abs =
      stage_base > ring_begin ? stage_base : ring_begin;
  const std::uint32_t lead = avail_abs - stage_base;
  const std::uint32_t avail = old_rows - lead;
  const bool have_f16 = gather_fp16 && ring_kf16 != nullptr &&
                        ring_vf16 != nullptr && stage_kf16 != nullptr &&
                        stage_vf16 != nullptr;
  if (lead != 0) {
    // Rows older than the ring only cover masked window positions; zero them
    // so the aligned tile phase stays deterministic and finite.
    const std::size_t f32_width =
        static_cast<std::size_t>(lead) * hd * sizeof(float);
    const std::size_t f32_pitch =
        static_cast<std::size_t>(stage_rows) * hd * sizeof(float);
    if (hipMemset2DAsync(stage_k, f32_pitch, 0, f32_width, nkv, stream) !=
            hipSuccess ||
        hipMemset2DAsync(stage_v, f32_pitch, 0, f32_width, nkv, stream) !=
            hipSuccess) {
      throw std::runtime_error("glimmer stage ring fp32 zero fill failed");
    }
    if (have_f16) {
      const std::size_t f16_bytes = static_cast<std::size_t>(lead) *
                                    nkv * hd * sizeof(std::uint16_t);
      if (hipMemsetAsync(stage_kf16, 0, f16_bytes, stream) != hipSuccess ||
          hipMemsetAsync(stage_vf16, 0, f16_bytes, stream) != hipSuccess) {
        throw std::runtime_error("glimmer stage ring fp16 zero fill failed");
      }
    }
  }
  if (avail == 0) {
    return;
  }
  const std::uint32_t slot0 = avail_abs % ring_rows;
  const std::uint32_t first = std::min(avail, ring_rows - slot0);
  const std::uint32_t second = avail - first;
  auto copy_f32 = [&](const float* source, float* dest,
                      std::uint32_t src_slot, std::uint32_t dst_row,
                      std::uint32_t run) {
    if (run == 0) {
      return;
    }
    if (hipMemcpy2DAsync(
            dest + static_cast<std::size_t>(dst_row) * hd,
            static_cast<std::size_t>(stage_rows) * hd * sizeof(float),
            source + static_cast<std::size_t>(src_slot) * hd,
            static_cast<std::size_t>(ring_rows) * hd * sizeof(float),
            static_cast<std::size_t>(run) * hd * sizeof(float), nkv,
            hipMemcpyDeviceToDevice, stream) != hipSuccess) {
      throw std::runtime_error("glimmer stage ring fp32 gather failed");
    }
  };
  auto copy_f16 = [&](const void* source, void* dest,
                      std::uint32_t src_slot, std::uint32_t dst_row,
                      std::uint32_t run) {
    if (run == 0) {
      return;
    }
    const std::size_t kv =
        static_cast<std::size_t>(nkv) * static_cast<std::size_t>(hd);
    const auto* src = static_cast<const std::uint16_t*>(source) +
                      static_cast<std::size_t>(src_slot) * kv;
    auto* dst = static_cast<std::uint16_t*>(dest) +
                static_cast<std::size_t>(dst_row) * kv;
    if (hipMemcpyAsync(dst, src, static_cast<std::size_t>(run) * kv * 2U,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess) {
      throw std::runtime_error("glimmer stage ring fp16 gather failed");
    }
  };
  copy_f32(ring_k, stage_k, slot0, lead, first);
  copy_f32(ring_k, stage_k, 0, lead + first, second);
  copy_f32(ring_v, stage_v, slot0, lead, first);
  copy_f32(ring_v, stage_v, 0, lead + first, second);
  if (have_f16) {
    copy_f16(ring_kf16, stage_kf16, slot0, lead, first);
    copy_f16(ring_kf16, stage_kf16, 0, lead + first, second);
    copy_f16(ring_vf16, stage_vf16, slot0, lead, first);
    copy_f16(ring_vf16, stage_vf16, 0, lead + first, second);
  }
}

std::size_t WeightScratchElems(const core::ModelConfig& config) {
  const std::size_t hidden = config.hidden_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection = 2 * attention;
  return hidden * std::max<std::size_t>(
                      {q_projection, kv, attention, config.intermediate_size,
                       config.SsmQkvSize(), config.ssm_inner_size,
                       config.ssm_time_step_rank});
}

// GLIMMER_W8A8=0 keeps the BF16 dequant path. Anything else, including
// unset, uses the 27B prequantized W8A8 route.
bool UseW8A8() {
  static const bool on = [] {
    const char* env = std::getenv("GLIMMER_W8A8");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();
  return on;
}

// The W8A8 WMMA route wins on short prefill chunks and
// loses once a chunk approaches the arena batch. Measured on one machine with
// GLIMMER_PROF per-chunk GEMM ms, 103 GGUF (chunk rows -> BF16 / W8A8):
//   1447 -> 4221.8 / 3602.9 (-15%), 1777 -> 4872.8 / 4274.7 (-12%),
//   4096 -> 9253.7..9496.7 / 9756.9..10120.6 (+5..7%),
//   4056 -> 9472.6 / 11512.6 (+22%).
// The cost is flat in start position, so route on chunk rows alone.
// GLIMMER_W8A8_MAX_BATCH overrides the threshold; GLIMMER_W8A8=0 still wins.
std::size_t W8A8MaxBatch() {
  static const std::size_t rows = [] {
    const char* env = std::getenv("GLIMMER_W8A8_MAX_BATCH");
    if (env != nullptr && env[0] != '\0') {
      return static_cast<std::size_t>(std::strtoul(env, nullptr, 10));
    }
    return std::size_t{2048};
  }();
  return rows;
}

bool UseW8A8ForChunk(std::size_t batch) {
  return UseW8A8() && batch <= W8A8MaxBatch();
}

// The W8A8 branch reads every projection below through the prequantized WMMA
// kernels, which only take native block-quant types. Gating on one layer's q
// let a later layer with another type through to a mid-prompt throw, so every
// projection of every layer must read native before the route switches on.
bool GlimmerAllProjectionsNative(const models::QwenModelWeights& weights) {
  for (const auto& layer : weights.layers) {
    const models::QwenTensorRef* refs[] = {
        &layer.attn_q, &layer.attn_k,     &layer.attn_v,   &layer.attn_gate,
        &layer.attn_output, &layer.ffn_gate, &layer.ffn_up, &layer.ffn_down};
    for (const models::QwenTensorRef* ref : refs) {
      if (!ref->empty() && !detail::IsNativeWmmaQuant(ref->type)) {
        return false;
      }
    }
  }
  return true;
}

// The F16 prompt route: activations in F16, ROCmFP4 weights (types 100/101)
// dequantized to F16 in LDS inside the WMMA GEMM, every other quant type
// through the stock F16 launcher. Output stays F32, so the residual stream,
// attention and every norm downstream are untouched. Off by default; the
// route also wins over the W8A8 route whenever it is on, so the two never
// mix inside one chunk.
// Row threshold, master switch and fast-prompt path come from the Glimmer
// family profile (src/models/glimmer/glimmer_profile.hpp): on by default,
// from 16 rows, fast prompt on; SUPERROC_GLIMMER_F16_MIN_ROWS,
// SUPERROC_GLIMMER_F16_PREFILL and SUPERROC_GLIMMER_FAST_PROMPT still
// override (0 or 1). Read once, so a change still needs a restart.
std::size_t F16PrefillMinRows() {
  static const std::size_t rows =
      ::superroc::models::glimmer::ResolveProfileRows(
          "SUPERROC_GLIMMER_F16_MIN_ROWS",
          ::superroc::models::glimmer::kGlimmerFamilyProfile.f16_min_rows);
  return rows;
}

bool F16PrefillOn() {
  static const bool on =
      ::superroc::models::glimmer::ResolveProfileBool(
          "SUPERROC_GLIMMER_F16_PREFILL",
          ::superroc::models::glimmer::kGlimmerFamilyProfile.f16_prefill);
  return on;
}

bool UseF16ForChunk(std::size_t batch) {
  return F16PrefillOn() && batch >= F16PrefillMinRows();
}

// Fast prompt path on the F16 route: register-weight FP4 GEMMs
// (bit-identical results), the SwiGLU epilogue, fused norms and the warp
// QK norm (in one pass with the rotation); SUPERROC_GLIMMER_FAST_PROMPT=0
// restores the LDS-staged kernels and separate norm launches.
bool FastGemmOn() {
  static const bool on =
      ::superroc::models::glimmer::ResolveProfileBool(
          "SUPERROC_GLIMMER_FAST_PROMPT",
          ::superroc::models::glimmer::kGlimmerFamilyProfile.fast_prompt);
  return on;
}

bool ProfOn() {
  static const bool on = [] {
    const char* env = std::getenv("GLIMMER_PROF");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return on;
}

// Same byte count arena.cpp reserves for d_scratch_q8_act at this batch.
std::size_t ArenaQ8ScratchBytes(std::size_t batch, std::size_t row_elems) {
  const std::size_t q8_rows = ((batch + 15) / 16) * 16;
  return ((((q8_rows * row_elems) + 31) / 32) * sizeof(float) * 10) + 4096;
}

std::uint64_t CausalPairs(std::uint32_t start, std::uint32_t n,
                          std::uint32_t window) {
  std::uint64_t pairs = 0;
  for (std::uint32_t i = 0; i < n; ++i) {
    const std::uint32_t keys = start + i + 1;
    pairs += window == 0 ? keys : std::min(keys, window);
  }
  return pairs;
}

struct ProfSpan {
  hipEvent_t start{};
  hipEvent_t stop{};
};

struct ProfAcc {
  double gemm_ms = 0;
  double attn_swa_ms = 0;
  double attn_full_ms = 0;
  double wall_ms = 0;
  std::uint64_t pairs_swa = 0;
  std::uint64_t pairs_full = 0;
};

double FlopPerPair(const core::ModelConfig& config) {
  return static_cast<double>(config.num_attention_heads) * 4.0 *
         static_cast<double>(config.head_dim);
}

double NanosPerPair(std::uint64_t pairs, double ms) {
  if (pairs == 0 || ms <= 0) {
    return 0;
  }
  return ms * 1.0e6 / static_cast<double>(pairs);
}

double Teraflops(std::uint64_t pairs, double ms, double flop_per_pair) {
  if (pairs == 0 || ms <= 0) {
    return 0;
  }
  const double flops = static_cast<double>(pairs) * flop_per_pair;
  return flops / (ms * 1.0e-3) / 1.0e12;
}

// GPU spans. attn_* starts after QK-norm and ends at o_proj, so it includes
// RoPE and the KV write as well as attention. Those two are linear in the
// chunk; the quadratic cost is the attention kernel.
struct Prof {
  bool on = false;
  hipStream_t stream = nullptr;
  std::vector<ProfSpan> gemm;
  std::vector<ProfSpan> swa;
  std::vector<ProfSpan> full;
  hipEvent_t wall0{};
  hipEvent_t wall1{};
  std::uint64_t pairs_swa = 0;
  std::uint64_t pairs_full = 0;

  void Arm(hipStream_t in_stream) {
    on = ProfOn();
    stream = in_stream;
    if (!on) {
      return;
    }
    if (hipEventCreate(&wall0) != hipSuccess ||
        hipEventCreate(&wall1) != hipSuccess ||
        hipEventRecord(wall0, stream) != hipSuccess) {
      throw std::runtime_error("glimmer prof arm failed");
    }
  }

  void Begin(std::vector<ProfSpan>& bucket) {
    if (!on) {
      return;
    }
    ProfSpan span;
    if (hipEventCreate(&span.start) != hipSuccess ||
        hipEventCreate(&span.stop) != hipSuccess ||
        hipEventRecord(span.start, stream) != hipSuccess) {
      throw std::runtime_error("glimmer prof begin failed");
    }
    bucket.push_back(span);
  }

  void End(std::vector<ProfSpan>& bucket) {
    if (!on) {
      return;
    }
    if (hipEventRecord(bucket.back().stop, stream) != hipSuccess) {
      throw std::runtime_error("glimmer prof end failed");
    }
  }

  void MarkWall() {
    if (!on) {
      return;
    }
    if (hipEventRecord(wall1, stream) != hipSuccess) {
      throw std::runtime_error("glimmer prof wall failed");
    }
  }

  static double Drain(std::vector<ProfSpan>& bucket) {
    double ms = 0;
    for (auto& span : bucket) {
      if (hipEventSynchronize(span.stop) != hipSuccess) {
        throw std::runtime_error("glimmer prof sync failed");
      }
      float dt = 0;
      if (hipEventElapsedTime(&dt, span.start, span.stop) != hipSuccess) {
        throw std::runtime_error("glimmer prof elapsed failed");
      }
      ms += static_cast<double>(dt);
      hipEventDestroy(span.start);
      hipEventDestroy(span.stop);
    }
    bucket.clear();
    return ms;
  }

  void Finish(ProfAcc& total, std::uint32_t start, std::size_t batch,
              bool last, bool w8, double flop_per_pair) {
    if (!on) {
      return;
    }
    if (hipEventSynchronize(wall1) != hipSuccess) {
      throw std::runtime_error("glimmer prof wall sync failed");
    }
    float wall_dt = 0;
    if (hipEventElapsedTime(&wall_dt, wall0, wall1) != hipSuccess) {
      throw std::runtime_error("glimmer prof wall elapsed failed");
    }
    const double gemm_ms = Drain(gemm);
    const double swa_ms = Drain(swa);
    const double full_ms = Drain(full);
    const double wall_ms = static_cast<double>(wall_dt);
    const double rest_ms = wall_ms - gemm_ms - swa_ms - full_ms;
    hipEventDestroy(wall0);
    hipEventDestroy(wall1);
    total.gemm_ms += gemm_ms;
    total.attn_swa_ms += swa_ms;
    total.attn_full_ms += full_ms;
    total.wall_ms += wall_ms;
    total.pairs_swa += pairs_swa;
    total.pairs_full += pairs_full;
    std::fprintf(
        stderr,
        "GLIMMER_PROF chunk start=%u batch=%zu w8a8=%d gemm_ms=%.3f "
        "attn_swa_ms=%.3f attn_full_ms=%.3f rest_ms=%.3f wall_ms=%.3f "
        "pairs_swa=%llu pairs_full=%llu swa_ns=%.2f full_ns=%.2f "
        "swa_tflops=%.2f full_tflops=%.2f note=attn_includes_rope_kv\n",
        start, batch, w8 ? 1 : 0, gemm_ms, swa_ms, full_ms, rest_ms, wall_ms,
        static_cast<unsigned long long>(pairs_swa),
        static_cast<unsigned long long>(pairs_full),
        NanosPerPair(pairs_swa, swa_ms), NanosPerPair(pairs_full, full_ms),
        Teraflops(pairs_swa, swa_ms, flop_per_pair),
        Teraflops(pairs_full, full_ms, flop_per_pair));
    if (last) {
      const double total_rest =
          total.wall_ms - total.gemm_ms - total.attn_swa_ms - total.attn_full_ms;
      std::fprintf(
          stderr,
          "GLIMMER_PROF total w8a8=%d gemm_ms=%.3f attn_swa_ms=%.3f "
          "attn_full_ms=%.3f rest_ms=%.3f wall_ms=%.3f pairs_swa=%llu "
          "pairs_full=%llu swa_ns=%.2f full_ns=%.2f swa_tflops=%.2f "
          "full_tflops=%.2f note=attn_includes_rope_kv\n",
          w8 ? 1 : 0, total.gemm_ms, total.attn_swa_ms, total.attn_full_ms,
          total_rest, total.wall_ms,
          static_cast<unsigned long long>(total.pairs_swa),
          static_cast<unsigned long long>(total.pairs_full),
          NanosPerPair(total.pairs_swa, total.attn_swa_ms),
          NanosPerPair(total.pairs_full, total.attn_full_ms),
          Teraflops(total.pairs_swa, total.attn_swa_ms, flop_per_pair),
          Teraflops(total.pairs_full, total.attn_full_ms, flop_per_pair));
    }
    std::fflush(stderr);
    pairs_swa = 0;
    pairs_full = 0;
  }
};

// Batch 1 uses the decode GEMV so a one-token chunk matches ForwardToken.
// Longer chunks either dequantize FP4 to BF16 and run hipBLAS, or (the
// default) quantize the activation once and run the 27B W8A8 WMMA GEMM.
void Project(QwenGpuArena& arena, const models::QwenTensorRef& weight,
             const float* fp32, const void* bf16, float* y, std::size_t batch,
             std::size_t m, std::size_t k, std::size_t weight_elems) {
  if (m == 0 || k == 0 || batch == 0) {
    throw std::runtime_error("glimmer prefill projection is empty");
  }
  if (IsGlimmerFp5(weight.type)) {
    // Only the attention output of a one-row image chunk comes here.
    GlimmerFp5Rows(weight.data, fp32, y, batch, m, k, arena.stream,
                   "attn_output");
    CheckGpu("glimmer prefill fp5 rows failed");
    return;
  }
  if (batch == 1) {
    LaunchGEMV(weight.data, weight.type, fp32, y, m, k, arena.stream);
    CheckGpu("glimmer prefill gemv failed");
    return;
  }
  if (m * k > weight_elems) {
    throw std::runtime_error("glimmer prefill weight scratch is short");
  }
  LaunchDequantizeToBf16(weight.type, weight.data, arena.d_weights_bf16, m * k,
                         arena.stream);
  CheckGpu("glimmer prefill dequant failed");
  bool ran = false;
  DirectStepYield();
  if (arena.hipblaslt_gemm != nullptr && m >= 1024 && k >= 1024) {
    ran = arena.hipblaslt_gemm->RunBf16(arena.d_weights_bf16, bf16, y, batch, m,
                                        k, arena.stream);
  }
  if (!ran) {
    LaunchHipblasGEMMBF16(arena.hipblas_handle, arena.d_weights_bf16, bf16, y,
                          batch, m, k, arena.stream);
  }
  CheckGpu("glimmer prefill bf16 gemm failed");
}

// Prequantized activation, no weight dequant.
void ProjectQ8(QwenGpuArena& arena, const models::QwenTensorRef& weight,
               const void* q8, float* y, std::size_t batch, std::size_t m,
               std::size_t k) {
  if (m == 0 || k == 0 || batch == 0 || q8 == nullptr) {
    throw std::runtime_error("glimmer prefill w8a8 projection is empty");
  }
  if (!detail::IsNativeWmmaQuant(weight.type)) {
    throw std::runtime_error("glimmer prefill w8a8 weight is not native quant");
  }
  LaunchBatchedQuantGEMMPreQuantized(weight.type, weight.data, q8, y, batch, m,
                                     k, arena.stream);
  CheckGpu("glimmer prefill w8a8 gemm failed");
}

// F16-activation projection of the F16 prompt route. ROCmFP4 weights (types
// 100/101) decode in LDS inside the F16 WMMA kernel; every other quant type
// the F16 launcher supports goes there. Output is F32 as today.
namespace fp4w = ::superroc::models::qwen38_flash_next::rocm;

void ProjectF16(QwenGpuArena& arena, const models::QwenTensorRef& weight,
                const void* f16, float* y, std::size_t batch, std::size_t m,
                std::size_t k, const char* role = "matrix") {
  if (m == 0 || k == 0 || batch == 0 || f16 == nullptr) {
    throw std::runtime_error("glimmer prefill f16 projection is empty");
  }
  if (IsGlimmerFp5(weight.type)) {
    GlimmerFp5Prompt(weight.data, static_cast<const __half*>(f16), y, batch,
                     m, k, arena.stream, role);
    CheckGpu("glimmer prefill f16 fp5 gemm failed");
    return;
  }
  if (weight.type == core::GgmlType::kQ4_0_ROCMFP4 ||
      weight.type == core::GgmlType::kQ4_0_ROCMFP4_FAST) {
    const bool fast = weight.type == core::GgmlType::kQ4_0_ROCMFP4_FAST;
    // The register tile is 256 rows wide; narrow projections (the KV
    // pair) leave most of the grid empty at small batches and keep the
    // stock routing there, but win from 4096 rows up.
    if (FastGemmOn() && (m >= 2048 || batch >= 4096) &&
        fp4w::Fp4RegWF16Gemm(weight.data, static_cast<const __half*>(f16), y,
                             batch, m, k, fast, arena.stream)) {
      CheckGpu("glimmer prefill f16 fp4 gemm failed");
      return;
    }
    if (!fp4w::Fp4DenseF16Gemm(weight.data, static_cast<const __half*>(f16), y,
                               batch, m, k, fast, arena.stream)) {
      throw std::runtime_error("glimmer prefill f16 fp4 gemm declined");
    }
    CheckGpu("glimmer prefill f16 fp4 gemm failed");
    return;
  }
  LaunchBatchedQuantGEMMFp16(weight.type, weight.data, f16, y, batch, m, k,
                             arena.stream);
  CheckGpu("glimmer prefill f16 gemm failed");
}

// FFN gate/up/down on the fast switch: gate to F32, up with the
// SwiGLU-to-F16 epilogue over those gate rows, down from the F16
// activations. Returns false without launching when either weight is
// not ROCmFP4, so the caller keeps the separate-projection path.
bool ProjectFfnFast(QwenGpuArena& arena, const models::QwenLayerWeights& layer,
                    const void* f16, float* gate_out, float* down_out,
                    std::size_t batch, std::size_t intermediate,
                    std::size_t hidden) {
  const auto is_fp4 = [](core::GgmlType t) {
    return t == core::GgmlType::kQ4_0_ROCMFP4 ||
           t == core::GgmlType::kQ4_0_ROCMFP4_FAST;
  };
  if (!is_fp4(layer.ffn_gate.type) || !is_fp4(layer.ffn_up.type) ||
      !is_fp4(layer.ffn_down.type)) {
    return false;
  }
  const bool fast_gate =
      layer.ffn_gate.type == core::GgmlType::kQ4_0_ROCMFP4_FAST;
  const bool fast_up = layer.ffn_up.type == core::GgmlType::kQ4_0_ROCMFP4_FAST;
  // The F16 activations cannot land in d_scratch_bf16: the up kernel is
  // still reading its input rows there. The F32 up scratch is dead on
  // this path and twice the size needed.
  auto* act = reinterpret_cast<__half*>(arena.d_ffn_up);
  if (!fp4w::Fp4RegWF16Gemm(layer.ffn_gate.data,
                            static_cast<const __half*>(f16), gate_out, batch,
                            intermediate, hidden, fast_gate, arena.stream) ||
      !fp4w::Fp4RegWUpSwiGLUGemm(layer.ffn_up.data,
                                 static_cast<const __half*>(f16), gate_out,
                                 act, batch, intermediate, hidden, fast_up,
                                 arena.stream)) {
    return false;
  }
  CheckGpu("glimmer prefill f16 ffn fast gemm failed");
  ProjectF16(arena, layer.ffn_down, act, down_out, batch, hidden,
             intermediate);
  return true;
}

// Fused post-norm + residual add (+ optional pre-norm to F16) for the
// F16 prompt route. One 256-thread block per token row, the same
// per-thread accumulation order and tree reduction as
// LaunchBatchedRMSNorm / LaunchBatchedRMSNormFp16, with the row held in
// registers between the phases: hidden += RMSNorm(x) * w_post, then
// optionally f16_out = F16(RMSNorm(hidden) * w_pre).
template<int kItems>
__global__ void GlimmerPostAddNormKernel(const float* __restrict__ x,
                                         const float* __restrict__ w_post,
                                         float* __restrict__ hidden,
                                         const float* __restrict__ w_pre,
                                         __half* __restrict__ f16_out,
                                         float eps_post, float eps_pre) {
  constexpr std::size_t dim = static_cast<std::size_t>(kItems) * 256;
  const std::size_t row = blockIdx.x;
  const std::size_t tid = threadIdx.x;
  const std::size_t base = row * dim;
  float vals[kItems];
  float sum_sq = 0.0F;
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const std::size_t i = tid + static_cast<std::size_t>(item) * 256;
    const float v = x[base + i];
    vals[item] = v;
    sum_sq += v * v;
  }
  __shared__ float s_sum[256];
  const auto reduce = [&](float partial) {
    s_sum[tid] = partial;
    __syncthreads();
    for (std::size_t stride = 128; stride > 0; stride /= 2) {
      if (tid < stride) {
        s_sum[tid] += s_sum[tid + stride];
      }
      __syncthreads();
    }
    // Every thread reads the total before any thread starts the next
    // reduction, which rewrites s_sum[0].
    const float total = s_sum[0];
    __syncthreads();
    return total;
  };
  const float inv_post =
      rsqrtf(reduce(sum_sq) / static_cast<float>(dim) + eps_post);
  float sum_sq2 = 0.0F;
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const std::size_t i = tid + static_cast<std::size_t>(item) * 256;
    const float normed = (vals[item] * inv_post) * w_post[i];
    const float s = hidden[base + i] + normed;
    vals[item] = s;
    hidden[base + i] = s;
    sum_sq2 += s * s;
  }
  if (w_pre != nullptr) {
    const float inv_pre =
        rsqrtf(reduce(sum_sq2) / static_cast<float>(dim) + eps_pre);
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
      const std::size_t i = tid + static_cast<std::size_t>(item) * 256;
      float normed = __fmul_rn(vals[item] * inv_pre, w_pre[i]);
      asm volatile("" : "+v"(normed));
      f16_out[base + i] = __float2half_rn(normed);
    }
  }
}

bool LaunchPostAddNorm(const float* x, const float* w_post, float* hidden,
                       const float* w_pre, void* f16_out, std::size_t batch,
                       std::size_t dim, float eps_post, float eps_pre,
                       hipStream_t stream) {
  // One instantiation for the 6656-wide rows; other widths keep the
  // separate norm + residual launches.
  if (dim != 6656) {
    return false;
  }
  GlimmerPostAddNormKernel<26><<<static_cast<unsigned int>(batch), 256, 0,
                                 stream>>>(
      x, w_post, hidden, w_pre, static_cast<__half*>(f16_out), eps_post,
      eps_pre);
  return hipGetLastError() == hipSuccess;
}

// exact-verify integer path. Copied from the 27B's
// batched_decode.cpp anonymous-ns helpers (TryLaunchChunkedVerifyM,
// TryLaunchVerifyInteger, TryLaunchVerifyIntegerGroup), which live in a TU
// this lane's zone excludes. FP4 projections that decode runs through
// TryLaunchRocmFp4Gemv take superroc_fp4_gemv_verify_m here (+_xq for members
// sharing one input); anything else runs decode's literal per-row LaunchGEMV.

[[nodiscard]] bool GlimmerVerifyNoChunk() {
  const char* env = std::getenv("SUPERROC_VERIFY_NO_CHUNK");
  const bool on = env != nullptr && env[0] == '1';
  if (on) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      std::fprintf(stderr,
                   "SUPERROC_VERIFY_NO_CHUNK=1: test hook, >8-row verify runs "
                   "per-row integer GEMV (slower)\n");
    }
  }
  return on;
}

// Rows that read an FP4 weight together. SUPERROC_VERIFY_NO_CHUNK=1 sends more
// than eight through the per-row loop, for tests.
[[nodiscard]] bool GlimmerReadsOnceForAllRows(std::size_t rows) {
  return rows >= 2 && rows <= kGlimmerVerifyRows &&
         (rows <= 8 || !GlimmerVerifyNoChunk());
}

/// Rows one launch of superroc_fp4_gemv_verify_m takes.
constexpr std::size_t kFp4RowsPerRead = 32;

bool TryLaunchGlimmerChunkedVerifyM(core::GgmlType type, const void* weights,
                                    const float* input, float* output,
                                    std::size_t batch_size,
                                    std::size_t output_size,
                                    std::size_t input_size,
                                    hipStream_t stream) {
  std::size_t row = 0;
  while (row < batch_size) {
    const std::size_t left = batch_size - row;
    if (left < 2) {
      return TryLaunchRocmFp4Gemv(type, weights, input + row * input_size,
                                  output + row * output_size, output_size,
                                  input_size, stream);
    }
    // Pieces of about the same length: 33 rows are 17 and 16, not 32 and one
    // that reads the matrix alone.
    const std::size_t pieces = (left + kFp4RowsPerRead - 1) / kFp4RowsPerRead;
    const auto m = static_cast<int>((left + pieces - 1) / pieces);
    if (superroc_fp4_gemv_verify_m(RocmFp4Qtype(type), weights,
                               input + row * input_size,
                               output + row * output_size,
                               static_cast<int>(input_size),
                               static_cast<int>(output_size), m,
                               stream) != SUPERROC_FP4_OK) {
      return false;
    }
    row += static_cast<std::size_t>(m);
  }
  return true;
}

bool TryLaunchGlimmerVerifyInteger(const models::QwenTensorRef& weight,
                                   const float* input, float* output,
                                   std::size_t batch_size,
                                   std::size_t output_size,
                                   std::size_t input_size,
                                   hipStream_t stream) {
  if (batch_size <= kFp4RowsPerRead && GlimmerReadsOnceForAllRows(batch_size)) {
    const int rc = superroc_fp4_gemv_verify_m(
        RocmFp4Qtype(weight.type), weight.data, input, output,
        static_cast<int>(input_size), static_cast<int>(output_size),
        static_cast<int>(batch_size), stream);
    if (rc == SUPERROC_FP4_OK) {
      return true;
    }
    static int nwarn = 0;
    if (nwarn++ < 6) {
      std::fprintf(stderr,
                   "GLIMMER_VERIFY_M_FALLBACK rc=%d n=%zu k=%zu warm=%zu "
                   "batch=%zu\n",
                   rc, output_size, input_size, RocmFp4WarmedK(), batch_size);
    }
  } else if (batch_size > kFp4RowsPerRead && !GlimmerVerifyNoChunk()) {
    if (TryLaunchGlimmerChunkedVerifyM(weight.type, weight.data, input, output,
                                       batch_size, output_size, input_size,
                                       stream)) {
      return true;
    }
    static int nwarn_chunk = 0;
    if (nwarn_chunk++ < 6) {
      std::fprintf(stderr,
                   "GLIMMER_VERIFY_M_CHUNK_FALLBACK n=%zu k=%zu warm=%zu "
                   "batch=%zu\n",
                   output_size, input_size, RocmFp4WarmedK(), batch_size);
    }
  }
  for (std::size_t row = 0; row < batch_size; ++row) {
    if (!TryLaunchRocmFp4Gemv(weight.type, weight.data,
                              input + (row * input_size),
                              output + (row * output_size), output_size,
                              input_size, stream)) {
      return false;
    }
  }
  return true;
}

struct GlimmerVerifyGroupMember {
  const models::QwenTensorRef* weight;
  float* output;
  std::size_t output_size;
};

bool GlimmerVerifyQ8ReuseOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_VERIFY_Q8_REUSE");
    return !(e != nullptr && e[0] == '0');
  }();
  return on;
}

// `coded`: the Q8 rows of `input` are already there, see MapRocmFp4Rows.
bool TryLaunchGlimmerVerifyIntegerGroup(
    std::initializer_list<GlimmerVerifyGroupMember> members, const float* input,
    std::size_t batch_size, std::size_t input_size, hipStream_t stream,
    bool coded = false) {
  if (GlimmerVerifyQ8ReuseOn() && batch_size <= kFp4RowsPerRead &&
      GlimmerReadsOnceForAllRows(batch_size)) {
    bool first = !coded;
    bool ok = true;
    for (const auto& member : members) {
      const auto launch =
          first ? superroc_fp4_gemv_verify_m : superroc_fp4_gemv_verify_m_xq;
      ok = launch(RocmFp4Qtype(member.weight->type), member.weight->data,
                  input, member.output, static_cast<int>(input_size),
                  static_cast<int>(member.output_size),
                  static_cast<int>(batch_size), stream) == SUPERROC_FP4_OK;
      first = false;
      if (!ok) {
        break;
      }
    }
    if (ok) {
      return true;
    }
  }
  for (const auto& member : members) {
    if (!TryLaunchGlimmerVerifyInteger(*member.weight, input, member.output,
                                       batch_size, member.output_size,
                                       input_size, stream)) {
      return false;
    }
  }
  return true;
}

// Block-quantized files other than FP4: these kernels read a weight row once
// for up to sixteen check rows and keep the one-token kernel's sum order, so
// every row has decode's bits.
[[nodiscard]] bool GlimmerSharesQuantRows(core::GgmlType type,
                                          std::size_t rows) {
  return rows >= 2 && !IsRocmFp4(type) &&
         (type == core::GgmlType::kQ8_0 || detail::IsNativeWmmaQuant(type));
}

// Single projection: decode runs per-tensor LaunchGEMV, which takes the
// integer path exactly when IsRocmFp4 && RocmFp4ShapeOk. FP4 takes the
// verify_m integer path above, other block-quantized types the shared read;
// everything else runs decode's literal per-row call (bit-identical by
// construction).
void GlimmerVerifyProjection(const models::QwenTensorRef& weight,
                             const float* input, float* output,
                             std::size_t batch_size, std::size_t output_size,
                             std::size_t input_size, hipStream_t stream,
                             bool coded = false,
                             const char* role = "matrix") {
  // This path keeps no F16 copy of its input: every length goes in pieces.
  if (IsGlimmerFp5(weight.type)) {
    GlimmerFp5Rows(weight.data, input, output, batch_size, output_size,
                   input_size, stream, role);
    return;
  }
  if (IsRocmFp4(weight.type) && RocmFp4ShapeOk(output_size, input_size)) {
    if (coded &&
        superroc_fp4_gemv_verify_m_xq(
            RocmFp4Qtype(weight.type), weight.data, input, output,
            static_cast<int>(input_size), static_cast<int>(output_size),
            static_cast<int>(batch_size), stream) == SUPERROC_FP4_OK) {
      return;
    }
    if (TryLaunchGlimmerVerifyInteger(weight, input, output, batch_size,
                                      output_size, input_size, stream)) {
      return;
    }
  }
  if (GlimmerSharesQuantRows(weight.type, batch_size)) {
    LaunchBatchedQuantGEMMFp32(weight.type, weight.data, input, output,
                               batch_size, output_size, input_size, stream);
    return;
  }
  for (std::size_t row = 0; row < batch_size; ++row) {
    LaunchGEMV(weight.data, weight.type, input + (row * input_size),
               output + (row * output_size), output_size, input_size, stream);
  }
}

// FFN gate/up: decode runs them through the fused SwiGLU GEMV, which takes
// the integer path exactly when both are FP4 with an acceptable shape and
// ready scratch. Both-integer runs the verify_m group + the same batched
// activation decode uses. Two other block-quantized matrices share each weight
// read, then the same activation; anything else runs decode's literal fused
// call per row (which declines to decode's path exactly as decode would).
// `coded`: the Q8 rows of the normed input are already there. True when those
// of the activation, for the down projection, are there as well.
bool GlimmerVerifyFfn(const models::QwenLayerWeights& layer,
                      const QwenGpuScratchView& scratch, std::size_t batch_size,
                      std::size_t intermediate_size, std::size_t hidden_size,
                      hipStream_t stream, bool coded = false) {
  const auto& gate = layer.ffn_gate;
  const auto& up = layer.ffn_up;
  if (IsRocmFp4(gate.type) && IsRocmFp4(up.type) &&
      RocmFp4ShapeOk(intermediate_size, hidden_size) &&
      RocmFp4SwigluScratchReady(intermediate_size, stream) &&
      TryLaunchGlimmerVerifyIntegerGroup(
          {{&gate, scratch.ffn.gate.data(), intermediate_size},
           {&up, scratch.ffn.up.data(), intermediate_size}},
          scratch.decode.normed.data(), batch_size, hidden_size, stream,
          coded)) {
    if (IsRocmFp4(layer.ffn_down.type)) {
      const auto down = MapRocmFp4Rows(scratch.ffn.activation.data(),
                                       intermediate_size, batch_size, stream);
      if (down.codes != nullptr) {
        LaunchSwiGLUWithCodes(scratch.ffn.gate.data(), scratch.ffn.up.data(),
                              scratch.ffn.activation.data(), down.codes,
                              down.scales, batch_size * intermediate_size,
                              stream);
        return true;
      }
    }
    LaunchBatchedSwiGLUActivation(scratch.ffn.gate.data(),
                                  scratch.ffn.up.data(),
                                  scratch.ffn.activation.data(), nullptr,
                                  batch_size * intermediate_size, stream);
    return false;
  }
  // Decode runs such a layer one projection at a time.
  if (IsGlimmerFp5(gate.type) || IsGlimmerFp5(up.type) ||
      IsGlimmerFp5(layer.ffn_down.type)) {
    const float* const x = scratch.decode.normed.data();
    if (IsGlimmerFp5(gate.type) && IsGlimmerFp5(up.type)) {
      GlimmerFp5Pair(gate.data, scratch.ffn.gate.data(), "ffn_gate", up.data,
                     scratch.ffn.up.data(), "ffn_up", x, batch_size,
                     intermediate_size, hidden_size, stream);
    } else {
      GlimmerVerifyProjection(gate, x, scratch.ffn.gate.data(), batch_size,
                              intermediate_size, hidden_size, stream, coded,
                              "ffn_gate");
      GlimmerVerifyProjection(up, x, scratch.ffn.up.data(), batch_size,
                              intermediate_size, hidden_size, stream, false,
                              "ffn_up");
    }
    LaunchBatchedSwiGLUActivation(scratch.ffn.gate.data(),
                                  scratch.ffn.up.data(),
                                  scratch.ffn.activation.data(), nullptr,
                                  batch_size * intermediate_size, stream);
    return false;
  }
  if (GlimmerSharesQuantRows(gate.type, batch_size) &&
      GlimmerSharesQuantRows(up.type, batch_size)) {
    GlimmerVerifyProjection(gate, scratch.decode.normed.data(),
                            scratch.ffn.gate.data(), batch_size,
                            intermediate_size, hidden_size, stream);
    GlimmerVerifyProjection(up, scratch.decode.normed.data(),
                            scratch.ffn.up.data(), batch_size,
                            intermediate_size, hidden_size, stream);
    LaunchBatchedSwiGLUActivation(scratch.ffn.gate.data(),
                                  scratch.ffn.up.data(),
                                  scratch.ffn.activation.data(), nullptr,
                                  batch_size * intermediate_size, stream);
    return false;
  }
  for (std::size_t row = 0; row < batch_size; ++row) {
    LaunchFusedSwiGLUGEMV(gate.data, gate.type, up.data, up.type,
                          scratch.decode.normed.data() + row * hidden_size,
                          scratch.ffn.activation.data() +
                              row * intermediate_size,
                          intermediate_size, hidden_size, stream);
  }
  return false;
}

// Whether a check of `rows` rows multiplies in half precision (see
// kGlimmerHalfRows). It needs the 4-bit types whose kernels keep a row's sums
// the same whatever the number of rows.
bool HalfVerify(const models::QwenModelWeights& weights, std::size_t rows) {
  if (rows < kGlimmerHalfRows || !F16PrefillOn() || weights.layers.empty())
    return false;
  return std::ranges::all_of(weights.layers, [](const auto& l) {
    return IsRocmFp4(l.attn_q.type) && IsRocmFp4(l.attn_k.type) &&
           IsRocmFp4(l.attn_v.type) && IsRocmFp4(l.attn_gate.type) &&
           IsRocmFp4(l.attn_output.type) && IsRocmFp4(l.ffn_gate.type) &&
           IsRocmFp4(l.ffn_up.type) && IsRocmFp4(l.ffn_down.type);
  });
}

}  // namespace

detail::PromptPass QwenGpuExecutor::GlimmerPromptPass(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits, std::optional<int> half) {
  CheckReset();
  const auto& config = weights_.config;
  if (!config.attention_only) {
    throw std::runtime_error("glimmer prefill called for a qwen config");
  }
  if (arena_.d_kv_cache == nullptr) {
    throw std::runtime_error("muse-glimmer requires fp32 KV");
  }
  const std::size_t batch = prompt_tokens.size();
  if (batch == 0) {
    co_return 0;
  }
  if (batch > arena_.GetMaxBatch()) {
    throw std::length_error("prompt chunk exceeds the GPU batch length");
  }
  const std::size_t end_pos = static_cast<std::size_t>(start_pos) + batch;
  if (end_pos > arena_.GetMaxContext()) {
    throw std::length_error("prompt exceeds the GPU context length");
  }
  // One token is the decode step, so ForwardPromptBatch of one id matches
  // ForwardToken. The fused SwiGLU GEMV is not the same kernel as two GEMVs.
  // A placeholder inside an image span takes the general path below instead:
  // its embedding row replaces the token embedding, which the fused decode
  // step cannot do.
  if (batch == 1 && !glimmer_vision_input_.Overlaps(start_pos, 1)) {
    last_hidden_offset_ = 0;
    ExecuteGlimmerDecodeStep(arena_, weights_, prompt_tokens[0], start_pos,
                             compute_logits, nullptr);
    // The one-token step stores its taps in d_target_layer_features; the
    // batched branch fills h_prompt_hidden_ per layer instead, so copy the
    // whole row into the host capture here in the same [tap][hidden] layout.
    const std::size_t target_layer_count =
        arena_.GetTargetLayerCapture().size();
    if (capture_prompt_hidden_ && target_layer_count > 0) {
      const std::size_t prompt_capture_offset = h_prompt_hidden_.size();
      h_prompt_hidden_.resize(prompt_capture_offset +
                              target_layer_count * config.hidden_size);
      if (hipMemcpyAsync(h_prompt_hidden_.data() + prompt_capture_offset,
                         arena_.d_target_layer_features,
                         target_layer_count * config.hidden_size *
                             sizeof(float),
                         hipMemcpyDeviceToHost, arena_.stream) != hipSuccess) {
        throw std::runtime_error("glimmer target-layer tap copy failed");
      }
    }
    if (!compute_logits) {
      if (hipStreamSynchronize(arena_.stream) != hipSuccess) {
        throw std::runtime_error("glimmer prefill synchronize failed");
      }
      co_return 0;
    }
    std::uint32_t next_token_id = 0;
    if (hipMemcpyAsync(&next_token_id, arena_.d_alpha_buf, sizeof(std::uint32_t),
                       hipMemcpyDeviceToHost, arena_.stream) != hipSuccess ||
        hipStreamSynchronize(arena_.stream) != hipSuccess) {
      throw std::runtime_error("glimmer prefill token read failed");
    }
    co_return CheckedSampleToken(next_token_id, config.vocab_size);
  }

  const std::size_t hidden = config.hidden_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv = static_cast<std::size_t>(config.num_key_value_heads) *
                         config.head_dim;
  const std::size_t intermediate = config.intermediate_size;
  const std::size_t weight_elems = WeightScratchElems(config);
  const std::size_t plane = arena_.GetAttentionKvPlaneElements();
  const bool paired = half.has_value();
  const int half_index = half.value_or(0);
  // The F16 route keeps its activations in the same scratch the BF16 route
  // uses (2 bytes per element there too); every write lands after the
  // previous reader is done, per layer. The first of a pair keeps its own:
  // the other half's block runs between this one's writes and reads.
  void* act_f16 = paired && half_index == 0 ? d_glimmer_pair_rows_[1].get()
                                            : arena_.d_scratch_bf16;
  auto* bf16 = static_cast<hip_bfloat16*>(act_f16);
  // A file with ROCmFP5 matrices takes the F16 route at every length.
  const bool f16 =
      UseF16ForChunk(batch) || (F16PrefillOn() && GlimmerHasFp5(weights_));
  const bool w8 = !f16 && UseW8A8ForChunk(batch) &&
                  !weights_.layers.empty() &&
                  GlimmerAllProjectionsNative(weights_);
  if (w8) {
    const std::size_t q_projection = 2 * attention;
    const std::size_t ssm_qkv = config.SsmQkvSize();
    const std::size_t projection_width = std::max(q_projection, ssm_qkv);
    const std::size_t row = std::max<std::size_t>(
        {intermediate, hidden, projection_width,
         ssm_qkv + config.ssm_inner_size +
             (2 * static_cast<std::size_t>(config.ssm_time_step_rank))});
    const std::size_t have = ArenaQ8ScratchBytes(arena_.GetMaxBatch(), row);
    const std::size_t need =
        QuantizedActivationBytes(arena_.GetMaxBatch(), intermediate);
    if (need > have) {
      throw std::runtime_error("glimmer prefill q8 scratch is short");
    }
  }
  static ProfAcc prof_total;
  if (start_pos == 0) {
    prof_total = {};
  }
  Prof prof;
  prof.Arm(arena_.stream);
  const double flop_per_pair = FlopPerPair(config);

  std::vector<std::uint32_t> host_tokens(prompt_tokens.begin(),
                                         prompt_tokens.end());
  if (hipMemcpyAsync(arena_.d_prompt_tokens, host_tokens.data(),
                     batch * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                     arena_.stream) != hipSuccess) {
    throw std::runtime_error("glimmer prefill token copy failed");
  }
  LaunchBatchedEmbeddingLookup(weights_.token_embd.data, weights_.token_embd.type,
                               arena_.d_prompt_tokens, arena_.d_hidden, batch,
                               hidden, arena_.stream);
  CheckGpu("glimmer prefill embedding failed");
  // Image placeholders take the projector's rows in place of their token
  // embeddings; the pre-LN norm below then covers every row as in the
  // reference server.
  glimmer_vision_input_.Inject(arena_.d_hidden, start_pos,
                               static_cast<std::uint32_t>(batch), hidden, 1,
                               arena_.stream);
  CheckGpu("glimmer prefill vision injection failed");
  LaunchBatchedRMSNorm(arena_.d_hidden, nullptr, arena_.d_hidden, bf16, batch,
                       hidden, config.norm_eps_pre, arena_.stream);
  CheckGpu("glimmer prefill embed norm failed");

  // target-layer taps ([token][tap][hidden] rows for the drafter),
  // laid out exactly as the Flint/Qwen prefill capture the verifier
  // primes from.
  const std::size_t target_layer_count =
      arena_.GetTargetLayerCapture().size();
  const std::size_t prompt_capture_offset = h_prompt_hidden_.size();
  if (capture_prompt_hidden_ && target_layer_count > 0) {
    h_prompt_hidden_.resize(prompt_capture_offset +
                            batch * target_layer_count * hidden);
  }

  // Set when the previous layer's fused FFN post-norm already wrote
  // this layer's F16 attention activations.
  bool attn_act_ready = false;
  for (std::uint32_t layer_index = 0; layer_index < config.num_layers;
       ++layer_index) {
    PrefillLayerCheckpoint(layer_index);
    const auto& layer = weights_.layers[layer_index];
    if (layer.attn_q_norm.data == nullptr || layer.attn_k_norm.data == nullptr ||
        layer.attn_post_norm.data == nullptr ||
        layer.ffn_post_norm.data == nullptr) {
      throw std::runtime_error("glimmer prefill layer is missing a norm tensor");
    }
    if (attn_act_ready) {
      attn_act_ready = false;
    } else if (f16) {
      LaunchBatchedRMSNormFp16(arena_.d_hidden, nullptr,
                               static_cast<const float*>(layer.attn_norm.data),
                               nullptr, act_f16, batch, hidden,
                               config.norm_eps_pre, arena_.stream);
    } else {
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.attn_norm.data),
                           arena_.d_normed, bf16, batch, hidden,
                           config.norm_eps_pre, arena_.stream);
    }
    CheckGpu("glimmer prefill attn norm failed");
    // One Q8_1 activation shared by q/k/v/gate.
    prof.Begin(prof.gemm);
    if (f16) {
      ProjectF16(arena_, layer.attn_q, act_f16, arena_.d_q, batch, attention,
                 hidden);
      ProjectF16(arena_, layer.attn_k, act_f16, arena_.d_k, batch, kv, hidden);
      ProjectF16(arena_, layer.attn_v, act_f16, arena_.d_v, batch, kv, hidden);
      ProjectF16(arena_, layer.attn_gate, act_f16, arena_.d_ssm_gate, batch,
                 attention, hidden);
    } else if (w8) {
      LaunchQuantizeActivationQ8_1(bf16, arena_.d_scratch_q8_act, batch, hidden,
                                   arena_.stream);
      CheckGpu("glimmer prefill attn q8 failed");
      ProjectQ8(arena_, layer.attn_q, arena_.d_scratch_q8_act, arena_.d_q, batch,
                attention, hidden);
      ProjectQ8(arena_, layer.attn_k, arena_.d_scratch_q8_act, arena_.d_k, batch,
                kv, hidden);
      ProjectQ8(arena_, layer.attn_v, arena_.d_scratch_q8_act, arena_.d_v, batch,
                kv, hidden);
      ProjectQ8(arena_, layer.attn_gate, arena_.d_scratch_q8_act,
                arena_.d_ssm_gate, batch, attention, hidden);
    } else {
      Project(arena_, layer.attn_q, arena_.d_normed, bf16, arena_.d_q, batch,
              attention, hidden, weight_elems);
      Project(arena_, layer.attn_k, arena_.d_normed, bf16, arena_.d_k, batch, kv,
              hidden, weight_elems);
      Project(arena_, layer.attn_v, arena_.d_normed, bf16, arena_.d_v, batch, kv,
              hidden, weight_elems);
      Project(arena_, layer.attn_gate, arena_.d_normed, bf16, arena_.d_ssm_gate,
              batch, attention, hidden, weight_elems);
    }
    prof.End(prof.gemm);
    // The warp variant reduces in a different order (last-bit diffs);
    // it rides the same fast switch as the GEMM change.
    const bool warp_qk = f16 && FastGemmOn();
    // On a rotating layer the fast route norms and rotates Q and K in one pass
    // (the same bytes as the two launches).
    const bool norm_rope =
        warp_qk && config.head_dim == 128U && config.LayerUsesRope(layer_index);
    if (norm_rope) {
      const auto q_status = LaunchGlimmerBatchedQkNormRope(
          arena_.d_q, static_cast<const float*>(layer.attn_q_norm.data),
          arena_.d_q, config.num_attention_heads, config.head_dim,
          config.rotary_dim, start_pos, static_cast<std::uint32_t>(batch),
          config.rope_theta, config.norm_eps_pre, arena_.stream);
      const auto k_status = LaunchGlimmerBatchedQkNormRope(
          arena_.d_k, static_cast<const float*>(layer.attn_k_norm.data),
          arena_.d_k, config.num_key_value_heads, config.head_dim,
          config.rotary_dim, start_pos, static_cast<std::uint32_t>(batch),
          config.rope_theta, config.norm_eps_pre, arena_.stream);
      if (!q_status.ok || !k_status.ok) {
        throw std::runtime_error(q_status.ok ? k_status.error : q_status.error);
      }
    } else if (warp_qk) {
      LaunchBatchedPerHeadRMSNormWarp(
          arena_.d_q, static_cast<const float*>(layer.attn_q_norm.data),
          arena_.d_q, batch, config.num_attention_heads, config.head_dim,
          config.norm_eps_pre, arena_.stream);
      LaunchBatchedPerHeadRMSNormWarp(
          arena_.d_k, static_cast<const float*>(layer.attn_k_norm.data),
          arena_.d_k, batch, config.num_key_value_heads, config.head_dim,
          config.norm_eps_pre, arena_.stream);
    } else {
      LaunchBatchedPerHeadRMSNorm(
          arena_.d_q, static_cast<const float*>(layer.attn_q_norm.data),
          arena_.d_q, batch, config.num_attention_heads, config.head_dim,
          config.norm_eps_pre, arena_.stream);
      LaunchBatchedPerHeadRMSNorm(
          arena_.d_k, static_cast<const float*>(layer.attn_k_norm.data),
          arena_.d_k, batch, config.num_key_value_heads, config.head_dim,
          config.norm_eps_pre, arena_.stream);
    }
    CheckGpu("glimmer prefill qk norm failed");
    // Attention region. The launch below is unchanged.
    const bool full_layer = config.LayerSwaWindow(layer_index) == 0;
    const std::uint64_t layer_pairs = CausalPairs(
        start_pos, static_cast<std::uint32_t>(batch),
        full_layer ? 0U : config.LayerSwaWindow(layer_index));
    if (full_layer) {
      prof.pairs_full += layer_pairs;
      prof.Begin(prof.full);
    } else {
      prof.pairs_swa += layer_pairs;
      prof.Begin(prof.swa);
    }
    if (!norm_rope && config.LayerUsesRope(layer_index)) {
      const auto q_rope = LaunchGlimmerBatchedNormRope(
          arena_.d_q, config.num_attention_heads, config.head_dim,
          config.rotary_dim, start_pos, static_cast<std::uint32_t>(batch),
          config.rope_theta, arena_.stream);
      const auto k_rope = LaunchGlimmerBatchedNormRope(
          arena_.d_k, config.num_key_value_heads, config.head_dim,
          config.rotary_dim, start_pos, static_cast<std::uint32_t>(batch),
          config.rope_theta, arena_.stream);
      if (!q_rope.ok || !k_rope.ok) {
        throw std::runtime_error(q_rope.ok ? k_rope.error : q_rope.error);
      }
    }
    const std::uint32_t batch32 = static_cast<std::uint32_t>(batch);
    const std::uint32_t end_pos32 = static_cast<std::uint32_t>(end_pos);
    const bool ring_layer = arena_.LayerKvRing(layer_index);
    const std::uint32_t layer_rows = arena_.LayerKvRows(layer_index);
    const std::size_t layer_base = arena_.LayerKvBase(layer_index);
    float* const layer_k = arena_.d_kv_cache + layer_base;
    float* const layer_v = layer_k + plane;
    const std::uint32_t window = config.LayerSwaWindow(layer_index);
    void* const k_f16 = arena_.d_glimmer_kv_f16;
    void* const layer_kf16 =
        k_f16 == nullptr
            ? nullptr
            : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                 layer_base);
    void* const layer_vf16 =
        k_f16 == nullptr
            ? nullptr
            : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                 layer_base + plane);
    const bool fp16_plane = GlimmerSharedAttnOn() && k_f16 != nullptr;
    GlimmerLaunchStatus attn{false, nullptr};
    if (ring_layer) {
      // Align the stage origin down to a 16-row key tile so the windowed
      // WMMA sweep groups keys exactly like the linear full-cache layout.
      const std::uint32_t raw_base =
          start_pos >= layer_rows ? start_pos + 1U - layer_rows : 0U;
      const std::uint32_t stage_base = raw_base & ~15U;
      const std::uint32_t stage_rows = end_pos32 - stage_base;
      const std::uint32_t old_rows = start_pos - stage_base;
      const std::size_t stage_plane_stride =
          arena_.GlimmerStagePlaneElements();
      float* const stage_k = arena_.GlimmerStageFp32();
      float* const stage_v = stage_k + stage_plane_stride;
      void* const stage_kf16 = arena_.GlimmerStageFp16();
      void* const stage_vf16 =
          stage_kf16 == nullptr
              ? nullptr
              : static_cast<void*>(static_cast<std::uint16_t*>(stage_kf16) +
                                   stage_plane_stride);
      if (stage_k == nullptr || stage_rows == 0 ||
          stage_rows > arena_.glimmer_stage_rows_) {
        throw std::runtime_error("glimmer prompt stage buffer is short");
      }
      GatherGlimmerRingToStage(
          config, stage_base, old_rows, stage_rows, layer_rows, layer_k,
          layer_v, layer_kf16, layer_vf16, stage_k, stage_v, stage_kf16,
          stage_vf16, fp16_plane, arena_.stream);
      const auto wrote = LaunchGlimmerBatchedWriteKv(
          arena_.d_k, arena_.d_v, stage_k, stage_v, /*layer=*/0U, old_rows,
          batch32, stage_rows, config.num_key_value_heads, config.head_dim,
          batch * kv, stage_plane_stride, arena_.stream);
      if (!wrote.ok) {
        throw std::runtime_error(wrote.error);
      }
      if (fp16_plane) {
        const auto cast = LaunchGlimmerCastKvRing(
            stage_k, stage_kf16, config.num_key_value_heads, config.head_dim,
            stage_rows, stage_plane_stride, old_rows, stage_rows, 0U,
            arena_.stream);
        if (!cast.ok) {
          throw std::runtime_error(
              cast.error != nullptr ? cast.error
                                    : "glimmer prefill fp16 kv cast failed");
        }
      }
      if (fp16_plane) {
        const auto wmma_workspace =
            arena_.GetScratchView(arena_.GetMaxBatch()).ffn;
        attn = LaunchGlimmerWmmaPrefillAttention(
            arena_.d_q, arena_.d_ssm_gate, stage_kf16, stage_vf16,
            arena_.d_ssm_out, /*layer=*/0U, old_rows, batch32, window,
            stage_rows, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, batch * attention,
            batch * attention, stage_plane_stride, batch * attention,
            wmma_workspace.gate, wmma_workspace.up, arena_.stream);
        if (!attn.ok) {
          attn = LaunchGlimmerSharedAttention(
              arena_.d_q, arena_.d_ssm_gate, stage_kf16, stage_vf16,
              arena_.d_ssm_out, /*layer=*/0U, old_rows, batch32, window,
              stage_rows, config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, batch * attention,
              batch * attention, stage_plane_stride, batch * attention,
              arena_.stream);
        }
      } else {
        attn = LaunchGlimmerPrefillAttention(
            arena_.d_q, arena_.d_ssm_gate, stage_k, stage_v,
            arena_.d_ssm_out, /*layer=*/0U, old_rows, batch32, window,
            stage_rows, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, batch * attention,
            batch * attention, stage_plane_stride, batch * attention,
            arena_.stream);
      }
      const std::uint32_t commit_count =
          static_cast<std::uint32_t>(std::min<std::size_t>(batch, layer_rows));
      const std::uint32_t commit_start = end_pos32 - commit_count;
      const std::uint32_t stage_row_begin =
          old_rows + static_cast<std::uint32_t>(batch - commit_count);
      const auto commit = LaunchGlimmerCommitKvRing(
          stage_k, layer_k, fp16_plane ? layer_kf16 : nullptr,
          config.num_key_value_heads, config.head_dim, stage_rows,
          layer_rows, stage_plane_stride, plane, commit_start, commit_count,
          stage_row_begin, arena_.stream);
      if (!commit.ok) {
        throw std::runtime_error(
            commit.error != nullptr ? commit.error
                                    : "glimmer prefill kv ring commit failed");
      }
    } else {
      const auto wrote = LaunchGlimmerBatchedWriteKv(
          arena_.d_k, arena_.d_v, layer_k, layer_v, /*layer=*/0U, start_pos,
          batch32, layer_rows, config.num_key_value_heads, config.head_dim,
          batch * kv, plane, arena_.stream);
      if (!wrote.ok) {
        throw std::runtime_error(wrote.error);
      }
      if (fp16_plane) {
        const auto cast = LaunchGlimmerCastKvRing(
            layer_k, layer_kf16, config.num_key_value_heads, config.head_dim,
            layer_rows, plane, start_pos, end_pos32, 0U, arena_.stream);
        if (!cast.ok) {
          throw std::runtime_error(
              cast.error != nullptr ? cast.error
                                    : "glimmer prefill fp16 kv cast failed");
        }
      }
      if (GlimmerKv8Layer(weights_, layer_index, arena_)) {
        const std::size_t legacy_plane =
            arena_.GetLegacyAttentionKvPlaneElements();
        const auto quant = LaunchFlintKv8QuantLocal(
            layer_k, layer_v, arena_.d_flint_kv8_values,
            arena_.d_flint_kv8_scales, layer_index, layer_rows, layer_rows,
            config.num_key_value_heads, config.head_dim, start_pos, end_pos32,
            legacy_plane, legacy_plane / config.head_dim, arena_.stream);
        if (!quant.ok) {
          throw std::runtime_error(
              quant.error != nullptr ? quant.error
                                     : "glimmer prefill int8 kv quant failed");
        }
      }
      if (fp16_plane) {
        const auto wmma_workspace =
            arena_.GetScratchView(arena_.GetMaxBatch()).ffn;
        attn = LaunchGlimmerWmmaPrefillAttention(
            arena_.d_q, arena_.d_ssm_gate, layer_kf16, layer_vf16,
            arena_.d_ssm_out, /*layer=*/0U, start_pos, batch32, window,
            layer_rows, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, batch * attention,
            batch * attention, plane, batch * attention,
            wmma_workspace.gate, wmma_workspace.up, arena_.stream);
        if (!attn.ok) {
          attn = LaunchGlimmerSharedAttention(
              arena_.d_q, arena_.d_ssm_gate, layer_kf16, layer_vf16,
              arena_.d_ssm_out, /*layer=*/0U, start_pos, batch32, window,
              layer_rows, config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, batch * attention,
              batch * attention, plane, batch * attention, arena_.stream);
        }
      } else {
        attn = LaunchGlimmerPrefillAttention(
            arena_.d_q, arena_.d_ssm_gate, layer_k, layer_v,
            arena_.d_ssm_out, /*layer=*/0U, start_pos, batch32, window,
            layer_rows, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, batch * attention,
            batch * attention, plane, batch * attention, arena_.stream);
      }
    }
    if (!attn.ok) {
      throw std::runtime_error(attn.error);
    }
    prof.End(full_layer ? prof.full : prof.swa);
    if (batch == 1) {
      Project(arena_, layer.attn_output, arena_.d_ssm_out, bf16, arena_.d_attn_out,
              batch, hidden, attention, weight_elems);
    } else if (f16) {
      prof.Begin(prof.gemm);
      LaunchFloatToFp16(arena_.d_ssm_out, act_f16, batch * attention,
                        arena_.stream);
      CheckGpu("glimmer prefill attn f16 cast failed");
      ProjectF16(arena_, layer.attn_output, act_f16, arena_.d_attn_out, batch,
                 hidden, attention, "attn_output");
      prof.End(prof.gemm);
    } else if (w8) {
      // Quantize the fp32 attention output. No bf16 cast.
      prof.Begin(prof.gemm);
      LaunchQuantizeActivationQ8_1FromFp32(arena_.d_ssm_out, arena_.d_scratch_q8_act,
                                           batch, attention, arena_.stream);
      CheckGpu("glimmer prefill attn-out q8 failed");
      ProjectQ8(arena_, layer.attn_output, arena_.d_scratch_q8_act,
                arena_.d_attn_out, batch, hidden, attention);
      prof.End(prof.gemm);
    } else {
      prof.Begin(prof.gemm);
      LaunchFloatToBfloat16(arena_.d_ssm_out, bf16, batch * attention,
                            arena_.stream);
      CheckGpu("glimmer prefill attn bf16 cast failed");
      Project(arena_, layer.attn_output, arena_.d_ssm_out, bf16, arena_.d_attn_out,
              batch, hidden, attention, weight_elems);
      prof.End(prof.gemm);
    }
    const bool fused_attn_norm =
        f16 && FastGemmOn() &&
        LaunchPostAddNorm(
            arena_.d_attn_out,
            static_cast<const float*>(layer.attn_post_norm.data),
            arena_.d_hidden, static_cast<const float*>(layer.ffn_norm.data),
            act_f16, batch, hidden, config.norm_eps_post,
            config.norm_eps_pre, arena_.stream);
    if (!fused_attn_norm) {
      LaunchBatchedRMSNorm(arena_.d_attn_out,
                           static_cast<const float*>(layer.attn_post_norm.data),
                           arena_.d_normed, nullptr, batch, hidden,
                           config.norm_eps_post, arena_.stream);
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_normed,
                               arena_.d_hidden, batch, hidden, arena_.stream);
    }
    CheckGpu("glimmer prefill attn residual failed");
    if (fused_attn_norm) {
      // The FFN pre-norm already produced the F16 activations.
    } else if (f16) {
      LaunchBatchedRMSNormFp16(arena_.d_hidden, nullptr,
                               static_cast<const float*>(layer.ffn_norm.data),
                               nullptr, act_f16, batch, hidden,
                               config.norm_eps_pre, arena_.stream);
    } else {
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.ffn_norm.data),
                           arena_.d_normed, bf16, batch, hidden,
                           config.norm_eps_pre, arena_.stream);
    }
    CheckGpu("glimmer prefill ffn norm failed");
    if (paired) {
      co_yield layer_index;
    }
    // One Q8_1 activation, dual gate/up, fused SwiGLU-quantize, then down.
    prof.Begin(prof.gemm);
    const bool npu_began =
        f16 && glimmer_npu_ &&
        glimmer_npu_->Begin(half_index, paired, layer_index, act_f16,
                            arena_.d_ffn_gate, arena_.d_ffn_up,
                            arena_.d_ffn_out, batch);
    if (npu_began) {
      // The GPU's part is queued; Finish adds the NPU's after the stop.
    } else if (
        f16 && FastGemmOn() &&
        ProjectFfnFast(arena_, layer, act_f16, arena_.d_ffn_gate,
                       arena_.d_ffn_out, batch, intermediate, hidden)) {
      // gate/up/down done; SwiGLU and the F16 cast are in the epilogue.
    } else if (f16) {
      ProjectF16(arena_, layer.ffn_gate, act_f16, arena_.d_ffn_gate, batch,
                 intermediate, hidden, "ffn_gate");
      ProjectF16(arena_, layer.ffn_up, act_f16, arena_.d_ffn_up, batch,
                 intermediate, hidden, "ffn_up");
      // SwiGLU stays F32, then the batched F16 cast ffn_down reads.
      LaunchBatchedSwiGLUActivation(arena_.d_ffn_gate, arena_.d_ffn_up,
                                    arena_.d_ffn_act, nullptr,
                                    batch * intermediate, arena_.stream);
      CheckGpu("glimmer prefill swiglu failed");
      LaunchFloatToFp16(arena_.d_ffn_act, act_f16, batch * intermediate,
                        arena_.stream);
      CheckGpu("glimmer prefill swiglu f16 cast failed");
      ProjectF16(arena_, layer.ffn_down, act_f16, arena_.d_ffn_out, batch,
                 hidden, intermediate, "ffn_down");
    } else if (w8) {
      LaunchQuantizeActivationQ8_1(bf16, arena_.d_scratch_q8_act, batch, hidden,
                                   arena_.stream);
      CheckGpu("glimmer prefill ffn q8 failed");
      if (layer.ffn_gate.type == layer.ffn_up.type) {
        LaunchBatchedDualQuantGEMMPreQuantized(
            layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
            arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up, batch,
            intermediate, hidden, arena_.stream);
        CheckGpu("glimmer prefill dual ffn gemm failed");
      } else {
        ProjectQ8(arena_, layer.ffn_gate, arena_.d_scratch_q8_act,
                  arena_.d_ffn_gate, batch, intermediate, hidden);
        ProjectQ8(arena_, layer.ffn_up, arena_.d_scratch_q8_act, arena_.d_ffn_up,
                  batch, intermediate, hidden);
      }
      LaunchBatchedFusedSwiGLUQuantizeQ8_1(
          arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act, batch,
          intermediate, arena_.stream);
      CheckGpu("glimmer prefill swiglu q8 failed");
      ProjectQ8(arena_, layer.ffn_down, arena_.d_scratch_q8_act, arena_.d_ffn_out,
                batch, hidden, intermediate);
    } else {
      Project(arena_, layer.ffn_gate, arena_.d_normed, bf16, arena_.d_ffn_gate,
              batch, intermediate, hidden, weight_elems);
      Project(arena_, layer.ffn_up, arena_.d_normed, bf16, arena_.d_ffn_up, batch,
              intermediate, hidden, weight_elems);
      LaunchBatchedSwiGLUActivation(arena_.d_ffn_gate, arena_.d_ffn_up,
                                    arena_.d_ffn_act,
                                    batch == 1 ? nullptr : static_cast<void*>(bf16),
                                    batch * intermediate, arena_.stream);
      CheckGpu("glimmer prefill swiglu failed");
      Project(arena_, layer.ffn_down, arena_.d_ffn_act, bf16, arena_.d_ffn_out,
              batch, hidden, intermediate, weight_elems);
    }
    if (paired) {
      co_yield layer_index;
    }
    if (npu_began) {
      (void)glimmer_npu_->Finish(half_index, arena_.d_ffn_out, batch);
      CheckGpu("glimmer prefill ffn with the npu failed");
    }
    prof.End(prof.gemm);
    const float* next_attn_norm =
        layer_index + 1 < config.num_layers
            ? static_cast<const float*>(
                  weights_.layers[layer_index + 1].attn_norm.data)
            : nullptr;
    attn_act_ready =
        f16 && FastGemmOn() && next_attn_norm != nullptr &&
        LaunchPostAddNorm(arena_.d_ffn_out,
                          static_cast<const float*>(layer.ffn_post_norm.data),
                          arena_.d_hidden, next_attn_norm, act_f16, batch,
                          hidden, config.norm_eps_post, config.norm_eps_pre,
                          arena_.stream);
    if (!attn_act_ready &&
        !(f16 && FastGemmOn() &&
          LaunchPostAddNorm(arena_.d_ffn_out,
                            static_cast<const float*>(layer.ffn_post_norm.data),
                            arena_.d_hidden, nullptr, nullptr, batch, hidden,
                            config.norm_eps_post, config.norm_eps_pre,
                            arena_.stream))) {
      LaunchBatchedRMSNorm(arena_.d_ffn_out,
                           static_cast<const float*>(layer.ffn_post_norm.data),
                           arena_.d_normed, nullptr, batch, hidden,
                           config.norm_eps_post, arena_.stream);
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_normed,
                               arena_.d_hidden, batch, hidden, arena_.stream);
    }
    CheckGpu("glimmer prefill ffn residual failed");
    if (capture_prompt_hidden_ && target_layer_count > 0) {
      if (const auto tap =
              arena_.GetTargetLayerCaptureIndex(layer_index);
          tap.has_value()) {
        float* destination = h_prompt_hidden_.data() +
                             prompt_capture_offset + (*tap * hidden);
        if (hipMemcpy2DAsync(
                destination, target_layer_count * hidden * sizeof(float),
                arena_.d_hidden, hidden * sizeof(float), hidden * sizeof(float),
                batch, hipMemcpyDeviceToHost, arena_.stream) != hipSuccess) {
          throw std::runtime_error("glimmer target-layer tap copy failed");
        }
      }
    }
    if (paired) {
      co_yield layer_index;
    }
  }

  last_hidden_offset_ = (batch - 1) * hidden;
  if (!compute_logits) {
    prof.MarkWall();
    if (hipStreamSynchronize(arena_.stream) != hipSuccess) {
      throw std::runtime_error("glimmer prefill synchronize failed");
    }
    prof.Finish(prof_total, start_pos, batch, false, w8, flop_per_pair);
    co_return 0;
  }
  const float* final_hidden = arena_.d_hidden + last_hidden_offset_;
  LaunchRMSNorm(final_hidden, static_cast<const float*>(weights_.output_norm.data),
                arena_.d_normed, hidden, config.norm_eps_pre, arena_.stream);
  if (IsGlimmerFp5(weights_.output.type)) {
    GlimmerFp5Rows(weights_.output.data, arena_.d_normed, arena_.d_logits, 1,
                   config.vocab_size, hidden, arena_.stream, "output.weight");
  } else {
    LaunchGEMV(weights_.output.data, weights_.output.type, arena_.d_normed,
               arena_.d_logits, config.vocab_size, hidden, arena_.stream);
  }
  const auto cap = LaunchGlimmerScaleSoftcap(
      arena_.d_logits, config.vocab_size, config.logit_scale, config.final_softcap,
      arena_.stream);
  if (!cap.ok) {
    throw std::runtime_error(cap.error);
  }
  LaunchBatchedGPUArgmax(
      arena_.d_logits, reinterpret_cast<std::uint32_t*>(arena_.d_alpha_buf), 1,
      config.vocab_size,
      std::span<float>(arena_.d_ffn_out, arena_.GetMaxBatch() * hidden),
      arena_.stream);
  std::uint32_t next_token_id = 0;
  prof.MarkWall();
  if (hipMemcpyAsync(&next_token_id, arena_.d_alpha_buf, sizeof(std::uint32_t),
                     hipMemcpyDeviceToHost, arena_.stream) != hipSuccess ||
      hipStreamSynchronize(arena_.stream) != hipSuccess) {
    throw std::runtime_error("glimmer prefill token read failed");
  }
  prof.Finish(prof_total, start_pos, batch, true, w8, flop_per_pair);
  co_return CheckedSampleToken(next_token_id, config.vocab_size);
}

tokenization::TokenId QwenGpuExecutor::ForwardGlimmerPromptChunk(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  return GlimmerPromptPass(prompt_tokens, start_pos, compute_logits,
                           std::nullopt)
      .Finish();
}

// Two neighbouring pieces of the prompt, half a layer apart, as in
// ForwardPromptPair: the second piece's attention of a layer reads the keys
// and values the first piece wrote in that layer, so the first stays one
// half-layer ahead. Every value is the one two passes in a row compute.
tokenization::TokenId QwenGpuExecutor::ForwardGlimmerPromptPair(
    std::span<const tokenization::TokenId> prompt_tokens, std::size_t first,
    std::uint32_t start_pos, bool compute_logits) {
  CheckReset();
  float* const last_hidden = arena_.d_hidden;
  void* const last_scratch = arena_.d_scratch_bf16;
  struct RestoreRows {
    ~RestoreRows() {
      arena.d_hidden = hidden;
      arena.d_scratch_bf16 = scratch;
    }
    QwenGpuArena& arena;
    float* hidden;
    void* scratch;
  } restore{arena_, last_hidden, last_scratch};
  // The second half works on the arena's own rows and scratch: what follows
  // the prompt reads its last hidden state there.
  const auto select = [&](int half) {
    arena_.d_hidden =
        half == 0 ? static_cast<float*>(d_glimmer_pair_rows_[0].get())
                  : last_hidden;
    arena_.d_scratch_bf16 =
        half == 0 ? d_glimmer_pair_rows_[1].get() : last_scratch;
  };
  detail::PromptPass a =
      GlimmerPromptPass(prompt_tokens.first(first), start_pos, false, 0);
  detail::PromptPass b = GlimmerPromptPass(
      prompt_tokens.subspan(first),
      start_pos + static_cast<std::uint32_t>(first), compute_logits, 1);
  const char* pair_env = ::superroc::core::GetEnv("SUPERROC_PROMPT_PAIR");
  if (pair_env != nullptr && std::string_view(pair_env) == "turn") {
    select(0);
    (void)a.Finish();
    select(1);
    return b.Finish();
  }
  // Per layer each pass stops after its attention, after its block begins
  // and after it ends. The order below is the one the halves need: the
  // first begins, the second's attention runs while the NPU works, the
  // first finishes, the second begins, the first's next attention runs.
  select(0);
  (void)a.Resume();  // the first half's embedding and first attention
  const std::uint32_t layers = weights_.config.num_layers;
  for (std::uint32_t layer = 0; layer < layers; ++layer) {
    select(0);
    (void)a.Resume();  // the first half's block begins
    select(1);
    (void)b.Resume();  // the second half's attention of this layer
    select(0);
    (void)a.Resume();  // the first half's block ends
    select(1);
    (void)b.Resume();  // the second half's block begins
    select(0);
    (void)a.Resume();  // the first half's next attention, or its tail
    select(1);
    (void)b.Resume();  // the second half's block ends
  }
  select(1);
  return b.Finish();
}

std::size_t QwenGpuExecutor::GlimmerPairableRows(std::size_t rows,
                                                 std::uint32_t start_pos) {
  constexpr std::size_t kPairRows = 2048;
  const std::size_t whole = std::min<std::size_t>(rows / kPairRows, 2) * kPairRows;
  return whole != 0 && whole != rows &&
                 GlimmerPairedFirstRows(whole, start_pos) != 0
             ? whole
             : rows;
}

std::size_t QwenGpuExecutor::GlimmerPairedFirstRows(std::size_t rows,
                                                    std::uint32_t start_pos) {
  const char* pair_env = ::superroc::core::GetEnv("SUPERROC_PROMPT_PAIR");
  if (pair_env != nullptr && std::string_view(pair_env) == "0") {
    return 0;
  }
  if (glimmer_npu_ == nullptr || !glimmer_npu_->Paired() ||
      !weights_.config.attention_only || cpu_prefix_ ||
      !glimmer_vision_input_.Empty()) {
    return 0;
  }
  // Each half takes whole runs of 1,024 rows on the NPU (its runs are
  // multiples of 512, and a shorter half gains nothing), so the first half
  // is the prompt's first whole runs of that size.
  constexpr std::size_t kHalfRows = 1024;
  if (rows < 2 * kHalfRows || rows > 4096) {
    return 0;
  }
  const std::size_t first = rows / 2 / kHalfRows * kHalfRows;
  const std::size_t second = rows - first;
  if (first < kHalfRows || second < kHalfRows || second % kHalfRows != 0 ||
      !UseF16ForChunk(first) || !UseF16ForChunk(second)) {
    return 0;
  }
  // A row to be saved inside the first half needs that half's own last row,
  // which only a pass of its own computes at its end.
  if (prompt_checkpoint_position_ > start_pos &&
      prompt_checkpoint_position_ < start_pos + first) {
    return 0;
  }
  for (const PromptRow& row : prompt_rows_) {
    if (row.position > start_pos && row.position < start_pos + first) {
      return 0;
    }
  }
  if (d_glimmer_pair_rows_[0] != nullptr) {
    return first;
  }
  // The copies: the first half's hidden rows, and its activation scratch at
  // the arena's own per-row width, for at most 2,048 rows.
  const std::size_t half_rows = 2048;
  const std::size_t scratch_view =
      arena_.GetScratchView(arena_.GetMaxBatch()).decode.bf16.size();
  const std::size_t row_elems =
      scratch_view / std::max<std::size_t>(arena_.GetMaxBatch(), 1);
  const std::array<std::size_t, 2> bytes = {
      half_rows * weights_.config.hidden_size * sizeof(float),
      half_rows * row_elems * sizeof(hip_bfloat16)};
  std::array<std::unique_ptr<void, HipFreeDeleter>, 2> buffers;
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    void* p = nullptr;
    if (hipMalloc(&p, bytes[i]) != hipSuccess) {
      return 0;
    }
    buffers[i].reset(p);
  }
  d_glimmer_pair_rows_ = std::move(buffers);
  return first;
}

void QwenGpuExecutor::MaterializeGlimmerRowLogits(std::size_t row) {
  CheckReset();
  const auto& config = weights_.config;
  if (!config.attention_only) {
    throw std::runtime_error("glimmer row logits called for a qwen config");
  }
  if (row >= arena_.GetMaxBatch()) {
    throw std::runtime_error("glimmer row logits row is past the batch");
  }
  const std::size_t hidden = config.hidden_size;
  const float* src = arena_.d_hidden + row * hidden;
  LaunchRMSNorm(src, static_cast<const float*>(weights_.output_norm.data),
                arena_.d_normed, hidden, config.norm_eps_pre, arena_.stream);
  if (IsGlimmerFp5(weights_.output.type)) {
    GlimmerFp5Rows(weights_.output.data, arena_.d_normed, arena_.d_logits, 1,
                   config.vocab_size, hidden, arena_.stream, "output.weight");
  } else {
    LaunchGEMV(weights_.output.data, weights_.output.type, arena_.d_normed,
               arena_.d_logits, config.vocab_size, hidden, arena_.stream);
  }
  const auto cap = LaunchGlimmerScaleSoftcap(
      arena_.d_logits, config.vocab_size, config.logit_scale, config.final_softcap,
      arena_.stream);
  if (!cap.ok) {
    throw std::runtime_error(cap.error);
  }
  if (hipStreamSynchronize(arena_.stream) != hipSuccess) {
    throw std::runtime_error("glimmer row logits synchronize failed");
  }
}

// muse-glimmer verification chunk. Every op is the decode
// step's exact kernel (ExecuteGlimmerDecodeStep): FP4 projections share
// weight reads through superroc_fp4_gemv_verify_m (bitwise the per-row integer
// GEMVs decode runs); norms, RoPE, KV write, attention, residuals, the tap
// copies and the embedding gather run per row with decode's kernels; the
// softcap is elementwise and the argmax is the same batched kernel decode
// uses. Each row writes its KV at its final position in row order, so the
// attention_only CommitVerificationChunk branch (bookkeeping only) applies.
std::vector<tokenization::TokenId>
QwenGpuExecutor::ForwardGlimmerVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_logits) {
  CheckReset();
  const auto& config = weights_.config;
  if (!config.attention_only) {
    throw std::runtime_error("glimmer verify called for a qwen config");
  }
  if (arena_.d_kv_cache == nullptr) {
    throw std::runtime_error("muse-glimmer requires fp32 KV");
  }
  glimmer_ring_backup_valid_ = false;
  const std::size_t rows = candidate_tokens.size();
  if (start_pos > arena_.GetMaxContext() ||
      rows > arena_.GetMaxContext() - start_pos) {
    throw std::length_error("glimmer verify exceeds the GPU context length");
  }
  last_verification_rows_ = rows;
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  verification_kept_.Clear();
  replaying_ssm_state_ = false;
  arena_.DisableSsmReplayCapture();
  if (rows == 0) {
    return {};
  }
  EnsureVerificationLogits(rows);
  std::optional<DirectStep> direct_step;
  if (rows <= 16) direct_step.emplace(arena_.stream);

  const std::size_t H = config.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t I = config.intermediate_size;
  const float eps = config.norm_eps_pre;
  const auto scratch = arena_.GetScratchView(rows);
  if (scratch.decode.hidden.size() < rows * H ||
      scratch.decode.normed.size() < rows * H ||
      scratch.attention.q.size() < rows * attn ||
      scratch.attention.k.size() < rows * kv ||
      scratch.attention.v.size() < rows * kv ||
      scratch.ssm.gate.size() < rows * attn ||
      scratch.ssm.out.size() < rows * attn ||
      scratch.attention.output.size() < rows * H ||
      scratch.ffn.gate.size() < rows * I ||
      scratch.ffn.up.size() < rows * I ||
      scratch.ffn.activation.size() < rows * I ||
      scratch.ffn.out.size() < rows * H ||
      scratch.decode.prompt_tokens.size() < rows) {
    throw std::runtime_error("glimmer verify scratch is short");
  }

  const std::size_t vocab_size = config.vocab_size;
  const std::size_t captured_layer_count =
      arena_.GetTargetLayerCapture().size();
  const std::size_t feature_width = captured_layer_count * H;
  const std::size_t feature_elements =
      capture_prompt_hidden_ ? rows * feature_width : 0;
  const std::size_t feature_rows = feature_elements / vocab_size +
                                   (feature_elements % vocab_size != 0);
  // The head writes the rows' logits into the same buffer that held the
  // drafter features, exactly as ForwardLfm2VerificationRows does: the
  // features leave for the host and the tap plane before it runs.
  if (capture_prompt_hidden_) {
    EnsureVerificationLogits(std::max(rows, feature_rows));
    h_verification_hidden_.resize(rows * (feature_width ? feature_width : H));
  }
  auto* const feature_buffer = d_verification_logits_;
  auto* const logits_buffer = d_verification_logits_;

  std::vector<std::uint32_t> host_rows(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    host_rows[r] = static_cast<std::uint32_t>(candidate_tokens[r]);
  }
  if (hipMemcpyAsync(scratch.decode.prompt_tokens.data(), host_rows.data(),
                     rows * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                     arena_.stream) != hipSuccess) {
    throw std::runtime_error("glimmer verify token copy failed");
  }
  LaunchBatchedEmbeddingLookup(weights_.token_embd.data,
                               weights_.token_embd.type,
                               scratch.decode.prompt_tokens.data(),
                               scratch.decode.hidden.data(), rows, H,
                               arena_.stream);
  // Glimmer: the decode step norms the embedded row before layer 0.
  // one batched launch over the rows (bitwise 0 vs the per-row loop).
  LaunchBatchedRMSNorm(scratch.decode.hidden.data(), nullptr,
                       scratch.decode.hidden.data(), nullptr, rows, H,
                       config.norm_eps_pre, arena_.stream);

  const std::uint32_t max_ctx = arena_.GetMaxContext();
  const std::uint32_t heads = config.num_attention_heads;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const std::uint32_t rotary_dim = config.rotary_dim;
  const float rope_theta = config.rope_theta;
  const std::size_t plane = arena_.GetAttentionKvPlaneElements();
  const std::size_t legacy_plane = arena_.GetLegacyAttentionKvPlaneElements();
  void* const k_f16 = arena_.d_glimmer_kv_f16;
  std::vector<const void*> ring_backup_k16(
      static_cast<std::size_t>(config.num_layers), nullptr);
  std::vector<const void*> ring_backup_v16(
      static_cast<std::size_t>(config.num_layers), nullptr);
  // Muse Glimmer ring rollback: speculative verification writes every
  // candidate row into its sliding-window slot; remember the slots it
  // overwrites so CommitVerificationChunk can restore rejected rows. One
  // batched launch covers every ring layer (a per-layer launch costs more
  // than the copy on this GPU).
  if (rows > 1U) {
    std::uint32_t ring_layers = 0;
    for (std::uint32_t l = 0; l < config.num_layers; ++l) {
      if (arena_.LayerKvRing(l)) {
        ++ring_layers;
      }
    }
    if (ring_layers != 0U) {
      const std::size_t backup_row_elems = rows * kv;
      const std::size_t backup_layer_bytes =
          backup_row_elems *
          (2U * sizeof(float) + 2U * sizeof(std::uint16_t));
      const std::size_t backup_need =
          static_cast<std::size_t>(ring_layers) * backup_layer_bytes;
      if (glimmer_ring_backup_bytes_ < backup_need) {
        void* backup = nullptr;
        if (hipMalloc(&backup, backup_need) != hipSuccess) {
          throw std::runtime_error("glimmer ring backup allocation failed");
        }
        d_glimmer_ring_backup_.reset(backup);
        glimmer_ring_backup_bytes_ = backup_need;
      }
      const std::size_t descriptor_bytes =
          static_cast<std::size_t>(ring_layers) *
          sizeof(GlimmerRingBackupLayer);
      if (glimmer_ring_backup_layers_bytes_ < descriptor_bytes) {
        void* descriptors = nullptr;
        if (hipMalloc(&descriptors, descriptor_bytes) != hipSuccess) {
          throw std::runtime_error(
              "glimmer ring backup descriptor allocation failed");
        }
        d_glimmer_ring_backup_layers_.reset(descriptors);
        glimmer_ring_backup_layers_bytes_ = descriptor_bytes;
      }
      std::vector<GlimmerRingBackupLayer> ring_descriptors;
      ring_descriptors.reserve(ring_layers);
      for (std::uint32_t l = 0; l < config.num_layers; ++l) {
        if (!arena_.LayerKvRing(l)) {
          continue;
        }
        const std::uint32_t layer_rows = arena_.LayerKvRows(l);
        const std::size_t layer_base = arena_.LayerKvBase(l);
        float* const layer_k = arena_.d_kv_cache + layer_base;
        float* const layer_v = layer_k + plane;
        void* const layer_kf16 =
            k_f16 == nullptr
                ? nullptr
                : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                     layer_base);
        void* const layer_vf16 =
            k_f16 == nullptr
                ? nullptr
                : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                     layer_base + plane);
        const bool backup_f16 = GlimmerKeepsHalfPlane(arena_) &&
                                layer_kf16 != nullptr && layer_vf16 != nullptr;
        char* const layer_backup =
            static_cast<char*>(d_glimmer_ring_backup_.get()) +
            ring_descriptors.size() * backup_layer_bytes;
        float* const backup_k = reinterpret_cast<float*>(layer_backup);
        float* const backup_v = backup_k + backup_row_elems;
        std::uint16_t* const backup_k16 =
            reinterpret_cast<std::uint16_t*>(backup_v + backup_row_elems);
        std::uint16_t* const backup_v16 = backup_k16 + backup_row_elems;
        ring_backup_k16[l] = backup_f16 ? backup_k16 : nullptr;
        ring_backup_v16[l] = backup_f16 ? backup_v16 : nullptr;
        GlimmerRingBackupLayer desc{};
        desc.ring_k_f32 = layer_k;
        desc.ring_v_f32 = layer_v;
        desc.ring_k_f16 = backup_f16 ? layer_kf16 : nullptr;
        desc.ring_v_f16 = backup_f16 ? layer_vf16 : nullptr;
        desc.backup_k_f32 = backup_k;
        desc.backup_v_f32 = backup_v;
        desc.backup_k_f16 =
            backup_f16 ? static_cast<void*>(backup_k16) : nullptr;
        desc.backup_v_f16 =
            backup_f16 ? static_cast<void*>(backup_v16) : nullptr;
        desc.ring_rows = layer_rows;
        desc.reserved = 0U;
        ring_descriptors.push_back(desc);
      }
      if (ring_descriptors.size() != ring_layers) {
        throw std::runtime_error("glimmer ring backup layer count mismatch");
      }
      if (hipMemcpyAsync(d_glimmer_ring_backup_layers_.get(),
                         ring_descriptors.data(), descriptor_bytes,
                         hipMemcpyHostToDevice, arena_.stream) != hipSuccess) {
        throw std::runtime_error("glimmer ring backup descriptor copy failed");
      }
      const auto saved = LaunchGlimmerRingBackupSave(
          static_cast<const GlimmerRingBackupLayer*>(
              d_glimmer_ring_backup_layers_.get()),
          ring_layers, kv_heads, head_dim, start_pos,
          static_cast<std::uint32_t>(rows), /*backup_row_offset=*/0U,
          arena_.stream);
      if (!saved.ok) {
        throw std::runtime_error(saved.error != nullptr
                                     ? saved.error
                                     : "glimmer verify ring backup failed");
      }
      glimmer_ring_backup_start_ = start_pos;
      glimmer_ring_backup_rows_ = static_cast<std::uint32_t>(rows);
      glimmer_ring_backup_kv_ = static_cast<std::uint32_t>(kv);
      glimmer_ring_backup_layers_ = ring_layers;
      glimmer_ring_backup_valid_ = true;
    }
  }

  // the split-K kernel reads the position from device memory. Rows'
  // positions (start_pos + r) are layer-independent, so copy them once here
  // (one H2D of rows words) instead of once per row per layer. The buffer
  // holds kGlimmerVerifyRows words; wider verifies keep the per-row copy path.
  const bool pos_batched =
      rows <= kGlimmerVerifyRows && arena_.d_glimmer_split_pos != nullptr;
  if (pos_batched) {
    std::uint32_t host_pos[kGlimmerVerifyRows];
    for (std::size_t r = 0; r < rows; ++r) {
      host_pos[r] = start_pos + static_cast<std::uint32_t>(r);
    }
    if (hipMemcpyAsync(arena_.d_glimmer_split_pos, host_pos,
                       rows * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                       arena_.stream) != hipSuccess) {
      throw std::runtime_error("glimmer verify split-K pos copy failed");
    }
  }

  // A longer check multiplies in half precision, as a prompt does: its rows
  // fill the matrix unit's tiles, and 48 of them cost little more than 32.
  const bool half = HalfVerify(weights_, rows);
  auto* const act_f16 = arena_.d_scratch_bf16;

  // hidden += RMSNorm(add), then the norm that the next product reads. False =
  // the second norm is still to do. `coded` says whether the Q8 rows of the
  // normed ones, for the FP4 matrices of type `next`, came with it.
  const auto close = [&](const float* add, const void* add_weight,
                         const void* weight, core::GgmlType next, bool* coded) {
    const auto q8 = !half && StepFuseEnabled() && HasNextRows(rows, H) &&
                            IsRocmFp4(next)
                        ? MapRocmFp4Rows(scratch.decode.normed.data(), H, rows,
                                         arena_.stream)
                        : RocmFp4Rows{};
    *coded = q8.codes != nullptr;
    if (LaunchResidualNorm(
            {.hidden = scratch.decode.hidden.data(),
             .sum = scratch.decode.hidden.data(),
             .add = add,
             .add_weight = static_cast<const float*>(add_weight),
             .weight = static_cast<const float*>(weight),
             .out = scratch.decode.normed.data(),
             .dim = H,
             .add_eps = config.norm_eps_post,
             .eps = config.norm_eps_pre,
             .slot = -1,
             .rows = rows,
             .codes = q8.codes,
             .scales = q8.scales},
            arena_.stream)) {
      return true;
    }
    LaunchBatchedRMSNorm(add, static_cast<const float*>(add_weight),
                         scratch.decode.normed.data(), nullptr, rows, H,
                         config.norm_eps_post, arena_.stream);
    LaunchResidualAdd(scratch.decode.hidden.data(),
                      scratch.decode.normed.data(),
                      scratch.decode.hidden.data(), rows * H, arena_.stream);
    return false;
  };
  bool normed_ready = false;
  bool normed_coded = false;
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const auto& layer = weights_.layers[l];
    if (layer.attn_q_norm.data == nullptr ||
        layer.attn_k_norm.data == nullptr ||
        layer.attn_post_norm.data == nullptr ||
        layer.ffn_post_norm.data == nullptr) {
      throw std::runtime_error("glimmer layer is missing a norm tensor");
    }
    // one batched launch over the rows (bitwise 0 vs the per-row loop).
    if (!normed_ready) {
      LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                           static_cast<const float*>(layer.attn_norm.data),
                           scratch.decode.normed.data(), nullptr, rows, H,
                           config.norm_eps_pre, arena_.stream);
    }
    // q/k/v/gate share the normed rows: one Q8 quant, four integer matvecs.
    if (half) {
      LaunchFloatToFp16(scratch.decode.normed.data(), act_f16, rows * H,
                        arena_.stream);
      ProjectF16(arena_, layer.attn_q, act_f16, scratch.attention.q.data(),
                 rows, attn, H);
      ProjectF16(arena_, layer.attn_k, act_f16, scratch.attention.k.data(),
                 rows, kv, H);
      ProjectF16(arena_, layer.attn_v, act_f16, scratch.attention.v.data(),
                 rows, kv, H);
      ProjectF16(arena_, layer.attn_gate, act_f16, scratch.ssm.gate.data(),
                 rows, attn, H);
    } else if (!(IsRocmFp4(layer.attn_q.type) && IsRocmFp4(layer.attn_k.type) &&
          IsRocmFp4(layer.attn_v.type) && IsRocmFp4(layer.attn_gate.type) &&
          RocmFp4ShapeOk(attn, H) && RocmFp4ShapeOk(kv, H) &&
          TryLaunchGlimmerVerifyIntegerGroup(
              {{&layer.attn_q, scratch.attention.q.data(), attn},
               {&layer.attn_k, scratch.attention.k.data(), kv},
               {&layer.attn_v, scratch.attention.v.data(), kv},
               {&layer.attn_gate, scratch.ssm.gate.data(), attn}},
              scratch.decode.normed.data(), rows, H, arena_.stream,
              normed_coded))) {
      GlimmerVerifyProjection(layer.attn_q, scratch.decode.normed.data(),
                              scratch.attention.q.data(), rows, attn, H,
                              arena_.stream);
      GlimmerVerifyProjection(layer.attn_k, scratch.decode.normed.data(),
                              scratch.attention.k.data(), rows, kv, H,
                              arena_.stream);
      GlimmerVerifyProjection(layer.attn_v, scratch.decode.normed.data(),
                              scratch.attention.v.data(), rows, kv, H,
                              arena_.stream);
      GlimmerVerifyProjection(layer.attn_gate, scratch.decode.normed.data(),
                              scratch.ssm.gate.data(), rows, attn, H,
                              arena_.stream);
    }
    // per-head q/k norms are row-local, so one batched launch each over
    // the rows (bitwise 0 vs the per-row loop).
    LaunchBatchedPerHeadRMSNorm(scratch.attention.q.data(),
                                static_cast<const float*>(layer.attn_q_norm.data),
                                scratch.attention.q.data(), rows, heads,
                                head_dim, eps, arena_.stream);
    LaunchBatchedPerHeadRMSNorm(scratch.attention.k.data(),
                                static_cast<const float*>(layer.attn_k_norm.data),
                                scratch.attention.k.data(), rows, kv_heads,
                                head_dim, eps, arena_.stream);
    // ALL rows' K/V land before any row's attention, so the one-launch
    // rows form covers every row (row r's causal end start_pos + r
    // excludes later rows). Rope and the fp32 write are row-local, so
    // one batched launch each covers every row with the same per-element
    // math as the per-row loop. The int8 shadow has no batched write
    // and stays per row.
    const bool kv8_layer = GlimmerKv8Layer(weights_, l, arena_);
    bool out_coded = false;  // the Q8 rows of the attention's output
    if (config.LayerUsesRope(l)) {
      const auto rope_q = LaunchGlimmerBatchedNormRope(
          scratch.attention.q.data(), heads, head_dim, rotary_dim, start_pos,
          static_cast<std::uint32_t>(rows), rope_theta, arena_.stream);
      if (!rope_q.ok) {
        throw std::runtime_error(rope_q.error != nullptr
                                     ? rope_q.error
                                     : "glimmer verify q rope failed");
      }
      const auto rope_k = LaunchGlimmerBatchedNormRope(
          scratch.attention.k.data(), kv_heads, head_dim, rotary_dim,
          start_pos, static_cast<std::uint32_t>(rows), rope_theta,
          arena_.stream);
      if (!rope_k.ok) {
        throw std::runtime_error(rope_k.error != nullptr
                                     ? rope_k.error
                                     : "glimmer verify k rope failed");
      }
    }
    const std::uint32_t window = config.LayerSwaWindow(l);
    const bool ring_layer = arena_.LayerKvRing(l);
    const std::uint32_t layer_rows = arena_.LayerKvRows(l);
    const std::size_t layer_base = arena_.LayerKvBase(l);
    float* const layer_k = arena_.d_kv_cache + layer_base;
    float* const layer_v = layer_k + plane;
    void* const layer_kf16 =
        k_f16 == nullptr
            ? nullptr
            : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                 layer_base);
    void* const layer_vf16 =
        k_f16 == nullptr
            ? nullptr
            : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                 layer_base + plane);
    const bool kv16_layer = GlimmerKv16Layer(weights_, l, arena_);
    const std::uint32_t ring_rows = ring_layer ? layer_rows : 0U;
    const std::uint32_t layer_splits =
        window == 0U
            ? (kv16_layer ? FlintSplitsFullKv16() : FlintSplitsFull())
            : FlintSplitsSwa();
    if (ring_layer) {
      const bool ring_rows_form =
          rows >= 2 && rows <= kGlimmerVerifyRows &&
          rows * layer_splits <= kFlintAttnPartialSplits && !kv8_layer &&
          GlimmerVerifyAttnRowsOn() &&
          GlimmerUseSplitK(weights_) && kv16_layer && pos_batched &&
          arena_.d_lfm2_attn_partial != nullptr &&
          glimmer_ring_backup_valid_ &&
          glimmer_ring_backup_start_ == start_pos &&
          glimmer_ring_backup_rows_ == static_cast<std::uint32_t>(rows) &&
          ring_backup_k16[l] != nullptr && ring_backup_v16[l] != nullptr;
      if (ring_rows_form) {
        // Batched ring write and cast, then one rows-form split/combine
        // attention over all rows; overwritten ring rows come from backup.
        const auto wrote = LaunchGlimmerBatchedWriteKv(
            scratch.attention.k.data(), scratch.attention.v.data(), layer_k,
            layer_v, /*layer=*/0U, start_pos, static_cast<std::uint32_t>(rows),
            layer_rows, kv_heads, head_dim, rows * kv, plane, arena_.stream,
            ring_rows);
        if (!wrote.ok) {
          throw std::runtime_error(wrote.error != nullptr
                                       ? wrote.error
                                       : "glimmer verify kv ring write failed");
        }
        const auto cast = LaunchGlimmerCastKvRing(
            layer_k, layer_kf16, kv_heads, head_dim, layer_rows, plane,
            start_pos, start_pos + static_cast<std::uint32_t>(rows), ring_rows,
            arena_.stream);
        if (!cast.ok) {
          throw std::runtime_error(
              cast.error != nullptr ? cast.error
                                    : "glimmer verify fp16 kv ring cast failed");
        }
        const auto split = LaunchFlintDecodeAttentionF16Rows(
            scratch.attention.q.data(), layer_kf16, layer_vf16,
            scratch.ssm.out.data(), /*layer=*/0U, arena_.d_glimmer_split_pos,
            static_cast<std::uint32_t>(rows), window, layer_rows, heads,
            kv_heads, head_dim, layer_splits, arena_.d_lfm2_attn_partial,
            nullptr, arena_.stream, ring_backup_k16[l], ring_backup_v16[l],
            start_pos, static_cast<std::uint32_t>(rows));
        if (!split.ok) {
          throw std::runtime_error(split.error != nullptr
                                       ? split.error
                                       : "glimmer verify rows attention failed");
        }
        const auto q8 = !half && IsRocmFp4(layer.attn_output.type)
                            ? MapRocmFp4Rows(scratch.ssm.out.data(), attn, rows,
                                             arena_.stream)
                            : RocmFp4Rows{};
        out_coded = q8.codes != nullptr;
        const auto gated = LaunchGlimmerBatchedApplyAttnGate(
            scratch.ssm.out.data(), scratch.ssm.gate.data(),
            static_cast<std::uint32_t>(rows), heads, head_dim, arena_.stream,
            q8.codes, q8.scales);
        if (!gated.ok) {
          throw std::runtime_error(gated.error != nullptr
                                       ? gated.error
                                       : "glimmer verify attn gate failed");
        }
      } else {
      // Sliding ring: process rows ascending; each row's write and fp16
      // cast complete before the next row may overwrite its oldest slot.
      for (std::size_t r = 0; r < rows; ++r) {
        const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(r);
        const auto wrote = LaunchGlimmerWriteKv(
            scratch.attention.k.data() + r * kv,
            scratch.attention.v.data() + r * kv, layer_k, layer_v,
            /*layer=*/0U, pos, layer_rows, kv_heads, head_dim, kv, plane,
            arena_.stream, ring_rows);
        if (!wrote.ok) {
          throw std::runtime_error(wrote.error != nullptr
                                       ? wrote.error
                                       : "glimmer verify kv ring write failed");
        }
        if (GlimmerKeepsHalfPlane(arena_)) {
          const auto cast = LaunchGlimmerCastKvRing(
              layer_k, layer_kf16, kv_heads, head_dim, layer_rows, plane, pos,
              pos + 1U, ring_rows, arena_.stream);
          if (!cast.ok) {
            throw std::runtime_error(
                cast.error != nullptr ? cast.error
                                      : "glimmer verify fp16 kv ring cast failed");
          }
        }
        float* const q = scratch.attention.q.data() + r * attn;
        float* const gate_row = scratch.ssm.gate.data() + r * attn;
        if (GlimmerUseSplitK(weights_) &&
            arena_.d_glimmer_split_pos != nullptr &&
            arena_.d_lfm2_attn_partial != nullptr) {
          std::uint32_t* d_pos = arena_.d_glimmer_split_pos;
          if (!pos_batched) {
            if (hipMemcpyAsync(arena_.d_glimmer_split_pos, &pos, sizeof(pos),
                               hipMemcpyHostToDevice,
                               arena_.stream) != hipSuccess) {
              throw std::runtime_error(
                  "glimmer verify split-K pos copy failed");
            }
          } else {
            d_pos = arena_.d_glimmer_split_pos + r;
          }
          FlintLaunchStatus split{false, nullptr};
          if (kv16_layer) {
            split = LaunchFlintDecodeAttentionF16(
                q, layer_kf16, layer_vf16,
                scratch.ssm.out.data() + r * attn, /*layer=*/0U, d_pos, window,
                layer_rows, heads, kv_heads, head_dim, layer_splits,
                arena_.d_lfm2_attn_partial, nullptr, arena_.stream);
          } else {
            split = LaunchFlintDecodeAttention(
                q, layer_k, layer_v, scratch.ssm.out.data() + r * attn,
                /*layer=*/0U, d_pos, window, layer_rows, heads, kv_heads,
                head_dim, layer_splits, arena_.d_lfm2_attn_partial, nullptr,
                arena_.stream);
          }
          if (!split.ok) {
            throw std::runtime_error(split.error != nullptr
                                         ? split.error
                                         : "glimmer verify split-K failed");
          }
          const auto gated = LaunchGlimmerApplyAttnGate(
              scratch.ssm.out.data() + r * attn, gate_row, heads, head_dim,
              arena_.stream);
          if (!gated.ok) {
            throw std::runtime_error(gated.error != nullptr
                                         ? gated.error
                                         : "glimmer verify attn gate failed");
          }
        } else {
          const auto attended = LaunchGlimmerWindowAttention(
              q, gate_row, layer_k, layer_v,
              scratch.ssm.out.data() + r * attn, /*layer=*/0U, pos, window,
              layer_rows, heads, kv_heads, head_dim, attn, attn, plane, attn,
              arena_.stream, nullptr, ring_rows);
          if (!attended.ok) {
            throw std::runtime_error(
                attended.error != nullptr ? attended.error
                                          : "glimmer verify attention failed");
          }
        }
      }
      }
    } else {
      const auto wrote = LaunchGlimmerBatchedWriteKv(
          scratch.attention.k.data(), scratch.attention.v.data(), layer_k,
          layer_v, /*layer=*/0U, start_pos, static_cast<std::uint32_t>(rows),
          layer_rows, kv_heads, head_dim, rows * kv, plane, arena_.stream);
      if (!wrote.ok) {
        throw std::runtime_error(wrote.error != nullptr
                                     ? wrote.error
                                     : "glimmer verify kv write failed");
      }
      if (kv8_layer) {
        for (std::size_t r = 0; r < rows; ++r) {
          const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(r);
          const auto wrote8 = LaunchFlintWriteKvI8(
              scratch.attention.k.data() + r * kv,
              scratch.attention.v.data() + r * kv, arena_.d_flint_kv8_values,
              arena_.d_flint_kv8_scales, l, pos, max_ctx, kv_heads, head_dim,
              legacy_plane, legacy_plane / head_dim, arena_.stream);
          if (!wrote8.ok) {
            throw std::runtime_error(wrote8.error != nullptr
                                         ? wrote8.error
                                         : "glimmer verify int8 kv write failed");
          }
        }
      }
      if (GlimmerKeepsHalfPlane(arena_)) {
        const auto cast = LaunchGlimmerCastKvRing(
            layer_k, layer_kf16, kv_heads, head_dim, layer_rows, plane,
            start_pos, start_pos + static_cast<std::uint32_t>(rows), 0U,
            arena_.stream);
        if (!cast.ok) {
          throw std::runtime_error(cast.error != nullptr
                                       ? cast.error
                                       : "glimmer verify fp16 kv cast failed");
        }
      }
      const bool rows_form = rows >= 2 && rows <= kGlimmerVerifyRows &&
                             (kv16_layer || rows <= 8) &&
                             rows * layer_splits <= kFlintAttnPartialSplits &&
                             !kv8_layer &&
                             GlimmerVerifyAttnRowsOn() &&
                             GlimmerUseSplitK(weights_) &&
                             arena_.d_lfm2_attn_partial != nullptr &&
                             (!kv16_layer || pos_batched);
      if (rows_form) {
        FlintLaunchStatus split{false, nullptr};
        if (kv16_layer) {
          split = LaunchFlintDecodeAttentionF16Rows(
              scratch.attention.q.data(), layer_kf16, layer_vf16,
              scratch.ssm.out.data(), /*layer=*/0U, arena_.d_glimmer_split_pos,
              static_cast<std::uint32_t>(rows), window, layer_rows, heads,
              kv_heads, head_dim, layer_splits, arena_.d_lfm2_attn_partial,
              nullptr, arena_.stream);
        } else {
          split = LaunchFlintDecodeAttentionRows(
              scratch.attention.q.data(), layer_k, layer_v,
              scratch.ssm.out.data(), /*layer=*/0U, start_pos,
              static_cast<std::uint32_t>(rows), window, layer_rows, heads,
              kv_heads, head_dim, layer_splits, arena_.d_lfm2_attn_partial,
              nullptr, arena_.stream);
        }
        if (!split.ok) {
          throw std::runtime_error(split.error != nullptr
                                       ? split.error
                                       : "glimmer verify rows attention failed");
        }
        const auto q8 = !half && IsRocmFp4(layer.attn_output.type)
                            ? MapRocmFp4Rows(scratch.ssm.out.data(), attn, rows,
                                             arena_.stream)
                            : RocmFp4Rows{};
        out_coded = q8.codes != nullptr;
        const auto gated = LaunchGlimmerBatchedApplyAttnGate(
            scratch.ssm.out.data(), scratch.ssm.gate.data(),
            static_cast<std::uint32_t>(rows), heads, head_dim, arena_.stream,
            q8.codes, q8.scales);
        if (!gated.ok) {
          throw std::runtime_error(gated.error != nullptr
                                       ? gated.error
                                       : "glimmer verify attn gate failed");
        }
      } else {
        for (std::size_t r = 0; r < rows; ++r) {
          const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(r);
          float* q = scratch.attention.q.data() + r * attn;
          if (GlimmerUseSplitK(weights_) &&
              arena_.d_glimmer_split_pos != nullptr &&
              arena_.d_lfm2_attn_partial != nullptr) {
            std::uint32_t* d_pos = arena_.d_glimmer_split_pos;
            if (!pos_batched) {
              if (hipMemcpyAsync(arena_.d_glimmer_split_pos, &pos,
                                 sizeof(pos), hipMemcpyHostToDevice,
                                 arena_.stream) != hipSuccess) {
                throw std::runtime_error(
                    "glimmer verify split-K pos copy failed");
              }
            } else {
              d_pos = arena_.d_glimmer_split_pos + r;
            }
            FlintLaunchStatus split{false, nullptr};
            if (kv16_layer) {
              split = LaunchFlintDecodeAttentionF16(
                  q, layer_kf16, layer_vf16,
                  scratch.ssm.out.data() + r * attn, /*layer=*/0U, d_pos,
                  window, layer_rows, heads, kv_heads, head_dim, layer_splits,
                  arena_.d_lfm2_attn_partial, nullptr, arena_.stream);
            } else if (kv8_layer) {
              const void* k_i8 = arena_.d_flint_kv8_values;
              const void* v_i8 =
                  static_cast<const std::int8_t*>(k_i8) + legacy_plane;
              const float* k_sc = arena_.d_flint_kv8_scales;
              const float* v_sc = k_sc + legacy_plane / head_dim;
              split = LaunchFlintDecodeAttentionI8(
                  q, k_i8, k_sc, v_i8, v_sc, scratch.ssm.out.data() + r * attn,
                  l, d_pos, window, max_ctx, heads, kv_heads, head_dim,
                  layer_splits, arena_.d_lfm2_attn_partial, nullptr,
                  arena_.stream);
            } else {
              split = LaunchFlintDecodeAttention(
                  q, layer_k, layer_v, scratch.ssm.out.data() + r * attn,
                  /*layer=*/0U, d_pos, window, layer_rows, heads, kv_heads,
                  head_dim, layer_splits, arena_.d_lfm2_attn_partial, nullptr,
                  arena_.stream);
            }
            if (!split.ok) {
              throw std::runtime_error(split.error != nullptr
                                           ? split.error
                                           : "glimmer verify split-K failed");
            }
            const auto gated = LaunchGlimmerApplyAttnGate(
                scratch.ssm.out.data() + r * attn,
                scratch.ssm.gate.data() + r * attn, heads, head_dim,
                arena_.stream);
            if (!gated.ok) {
              throw std::runtime_error(gated.error != nullptr
                                           ? gated.error
                                           : "glimmer verify attn gate failed");
            }
          } else {
            const auto attended = LaunchGlimmerWindowAttention(
                q, scratch.ssm.gate.data() + r * attn, layer_k, layer_v,
                scratch.ssm.out.data() + r * attn, /*layer=*/0U, pos, window,
                layer_rows, heads, kv_heads, head_dim, attn, attn, plane, attn,
                arena_.stream, nullptr, 0U);
            if (!attended.ok) {
              throw std::runtime_error(
                  attended.error != nullptr ? attended.error
                                            : "glimmer verify attention failed");
            }
          }
        }
      }
    }
    if (half) {
      LaunchFloatToFp16(scratch.ssm.out.data(), act_f16, rows * attn,
                        arena_.stream);
      ProjectF16(arena_, layer.attn_output, act_f16,
                 scratch.attention.output.data(), rows, H, attn);
    } else {
      GlimmerVerifyProjection(layer.attn_output, scratch.ssm.out.data(),
                              scratch.attention.output.data(), rows, H, attn,
                              arena_.stream, out_coded, "attn_output");
    }
    bool ffn_coded = false;
    if (!close(scratch.attention.output.data(), layer.attn_post_norm.data,
               layer.ffn_norm.data, layer.ffn_gate.type, &ffn_coded)) {
      LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                           static_cast<const float*>(layer.ffn_norm.data),
                           scratch.decode.normed.data(), nullptr, rows, H,
                           config.norm_eps_pre, arena_.stream);
    }
    if (half) {
      LaunchFloatToFp16(scratch.decode.normed.data(), act_f16, rows * H,
                        arena_.stream);
      if (!ProjectFfnFast(arena_, layer, act_f16, arena_.d_ffn_gate,
                          scratch.ffn.out.data(), rows, I, H)) {
        throw std::runtime_error("glimmer verify half products declined");
      }
    } else {
      const bool down_coded = GlimmerVerifyFfn(layer, scratch, rows, I, H,
                                               arena_.stream, ffn_coded);
      GlimmerVerifyProjection(layer.ffn_down, scratch.ffn.activation.data(),
                              scratch.ffn.out.data(), rows, H, I,
                              arena_.stream, down_coded, "ffn_down");
    }
    const bool more = l + 1 < config.num_layers;
    const auto* const next = more ? &weights_.layers[l + 1] : nullptr;
    normed_ready =
        close(scratch.ffn.out.data(), layer.ffn_post_norm.data,
              more ? next->attn_norm.data : weights_.output_norm.data,
              more ? next->attn_q.type : core::GgmlType::kF32, &normed_coded);
    // DFlash2 target-layer tap: the layer output, same point as the decode
    // step. The 2D copy matches the flint/lfm2 capture layout.
    if (capture_prompt_hidden_) {
      if (const auto tap = arena_.GetTargetLayerCaptureIndex(l);
          tap.has_value()) {
        float* const destination = feature_buffer + (*tap * H);
        if (hipMemcpy2DAsync(destination, feature_width * sizeof(float),
                             scratch.decode.hidden.data(), H * sizeof(float),
                             H * sizeof(float), rows, hipMemcpyDeviceToDevice,
                             arena_.stream) != hipSuccess) {
          throw std::runtime_error("glimmer verify tap copy failed");
        }
      }
    }
  }

  if (capture_prompt_hidden_) {
    if (captured_layer_count > 0) {
      if (hipMemcpyAsync(h_verification_hidden_.data(), feature_buffer,
                         rows * feature_width * sizeof(float),
                         hipMemcpyDeviceToHost, arena_.stream) != hipSuccess ||
          hipMemcpyAsync(arena_.d_target_layer_features,
                         feature_buffer + (rows - 1) * feature_width,
                         feature_width * sizeof(float), hipMemcpyDeviceToDevice,
                         arena_.stream) != hipSuccess) {
        throw std::runtime_error("glimmer verify feature copy failed");
      }
    } else {
      if (hipMemcpyAsync(h_verification_hidden_.data(),
                         scratch.decode.hidden.data(), rows * H * sizeof(float),
                         hipMemcpyDeviceToHost, arena_.stream) != hipSuccess) {
        throw std::runtime_error("glimmer verify hidden copy failed");
      }
    }
  }
  // one batched launch over the rows (bitwise 0 vs the per-row loop).
  if (!normed_ready) {
    LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                         static_cast<const float*>(weights_.output_norm.data),
                         scratch.decode.normed.data(), nullptr, rows, H,
                         config.norm_eps_pre, arena_.stream);
  }
  // As for the single row, a short copy of the head names the few rows that
  // can win, and only those are computed in full.
  const bool two_stage = !capture_logits && WantsTwoStageHead();
  bool whole_ready = false;
  if (two_stage) {
    std::vector<tokenization::TokenId> two_stage_predictions(rows);
    const HeadPart part{this, rows};
    if (RunTwoStageHead({&part, 1}, true, scratch.decode.normed.data(),
                        two_stage_predictions, arena_.stream,
                        kGlimmerVerifyRows)) {
      last_hidden_offset_ = (rows - 1) * H;
      return two_stage_predictions;
    }
    if (rows <= static_cast<std::size_t>(split_head::kInputs)) {
      two_stage_->Whole(scratch.decode.normed.data(), logits_buffer,
                        arena_.stream, rows);
      whole_ready = true;
    }
  }
  if (!whole_ready) {
    if (half && IsRocmFp4(weights_.output.type)) {
      LaunchFloatToFp16(scratch.decode.normed.data(), act_f16, rows * H,
                        arena_.stream);
      ProjectF16(arena_, weights_.output, act_f16, logits_buffer, rows,
                 vocab_size, H);
    } else {
      GlimmerVerifyProjection(weights_.output, scratch.decode.normed.data(),
                              logits_buffer, rows, vocab_size, H,
                              arena_.stream);
    }
    const auto capped = LaunchGlimmerScaleSoftcap(
        logits_buffer, rows * vocab_size, config.logit_scale,
        config.final_softcap, arena_.stream);
    if (!capped.ok) {
      throw std::runtime_error(capped.error != nullptr
                                   ? capped.error
                                   : "glimmer verify softcap failed");
    }
  }
  auto* const d_out_tokens = scratch.decode.prompt_tokens.data();
  LaunchBatchedGPUArgmax(logits_buffer, d_out_tokens, rows, vocab_size,
                         scratch.ffn.out, arena_.stream);
  std::vector<std::uint32_t> host_predictions(rows, 0);
  if (hipMemcpyAsync(host_predictions.data(), d_out_tokens,
                     rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                     arena_.stream) != hipSuccess) {
    throw std::runtime_error("glimmer verify token read failed");
  }
  if (capture_logits) {
    h_verification_logits_.resize(rows * vocab_size);
    if (hipMemcpyAsync(h_verification_logits_.data(), logits_buffer,
                       rows * vocab_size * sizeof(float), hipMemcpyDeviceToHost,
                       arena_.stream) != hipSuccess) {
      throw std::runtime_error("glimmer verify logits copy failed");
    }
  }
  if (hipStreamSynchronize(arena_.stream) != hipSuccess) {
    throw std::runtime_error("glimmer verify synchronize failed");
  }
  std::vector<tokenization::TokenId> predictions;
  predictions.reserve(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    predictions.push_back(CheckedSampleToken(host_predictions[r], vocab_size));
  }
  last_hidden_offset_ = (rows - 1) * H;
  return predictions;
}

// Cross-session form of the chunk above: the items' tokens concatenated
// into one rows pass on the coordinator (items.front(), its stream and
// scratch). The stateless stages (embedding, norms, projections, FFN,
// head, argmax) run once over all rows through the chunk's exact launches,
// so one weight read serves every session. Rope, KV writes, the fp16
// cast and attention run per item against that session's own arena, KV
// plane and start position, with the chunk's per-item launches, so each
// item lands exactly where its single-session verification lands it: KV
// at the same positions, logits in its own verification scratch, last
// hidden row where its own readers look. Split counts follow the
// single-session dispatcher per item: 2..8 rows take the verification
// splits the chunk takes, 1 or wider items take the decode splits the
// per-token loop takes.
std::vector<std::vector<tokenization::TokenId>>
QwenGpuExecutor::ForwardGlimmerVerificationBatch(
    std::span<const QwenGpuVerificationItem> items) {
  for (const auto& item : items) {
    if (item.executor) {
      item.executor->CheckReset();
    }
  }
  if (items.empty() || items.size() > 8 || items.front().executor == nullptr) {
    throw std::invalid_argument(
        "glimmer verification requires one to eight sessions");
  }
  auto& coordinator = *items.front().executor;
  const auto& weights = coordinator.weights_;
  const auto& config = weights.config;
  if (!config.attention_only) {
    throw std::runtime_error("glimmer verify called for a qwen config");
  }
  const auto policy = coordinator.policy_.Fingerprint();
  const bool capture_hidden = coordinator.capture_prompt_hidden_;
  const auto coordinator_capture = coordinator.arena_.GetTargetLayerCapture();
  std::array<std::size_t, 8> offsets{};
  std::size_t total = 0;
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    const auto* executor = item.executor;
    bool capture_equal = executor != nullptr;
    if (executor != nullptr) {
      const auto capture = executor->arena_.GetTargetLayerCapture();
      capture_equal = capture.size() == coordinator_capture.size() &&
                      std::equal(capture.begin(), capture.end(),
                                 coordinator_capture.begin());
    }
    if (executor == nullptr || executor->model_ != coordinator.model_ ||
        executor->policy_.Fingerprint() != policy ||
        executor->capture_prompt_hidden_ != capture_hidden || !capture_equal ||
        item.tokens.empty() || item.tokens.size() > kGlimmerVerifyRows) {
      throw std::invalid_argument(
          "glimmer verification has incompatible sessions or token counts");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (items[previous].executor == executor) {
        throw std::invalid_argument("glimmer verification repeats a session");
      }
    }
    if (executor->arena_.d_kv_cache == nullptr) {
      throw std::runtime_error("muse-glimmer requires fp32 KV");
    }
    if (item.position > executor->arena_.GetMaxContext() ||
        item.tokens.size() >
            executor->arena_.GetMaxContext() - item.position) {
      throw std::length_error("glimmer verify exceeds the GPU context length");
    }
    offsets[index] = total;
    total += item.tokens.size();
  }
  if (total > coordinator.arena_.GetMaxBatch()) {
    throw std::length_error(
        "glimmer verification exceeds coordinator scratch capacity");
  }
  auto& arena = coordinator.arena_;
  const hipStream_t stream = arena.stream;
  std::optional<DirectStep> direct_step;
  if (total <= 16) direct_step.emplace(stream);
  for (const auto& item : items) {
    auto& executor = *item.executor;
    if (&executor != &coordinator) {
      if (hipStreamSynchronize(executor.arena_.stream) != hipSuccess) {
        throw std::runtime_error("glimmer verify synchronize failed");
      }
    }
    executor.last_verification_rows_ = item.tokens.size();
    executor.h_verification_hidden_.clear();
    executor.h_verification_logits_.clear();
    executor.replaying_ssm_state_ = false;
    executor.arena_.DisableSsmReplayCapture();
  }

  const std::size_t H = config.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t I = config.intermediate_size;
  const float eps = config.norm_eps_pre;
  const auto scratch = arena.GetScratchView(total);
  if (scratch.decode.hidden.size() < total * H ||
      scratch.decode.normed.size() < total * H ||
      scratch.attention.q.size() < total * attn ||
      scratch.attention.k.size() < total * kv ||
      scratch.attention.v.size() < total * kv ||
      scratch.ssm.gate.size() < total * attn ||
      scratch.ssm.out.size() < total * attn ||
      scratch.attention.output.size() < total * H ||
      scratch.ffn.gate.size() < total * I ||
      scratch.ffn.up.size() < total * I ||
      scratch.ffn.activation.size() < total * I ||
      scratch.ffn.out.size() < total * H ||
      scratch.decode.bf16.size() < total * I ||
      scratch.decode.prompt_tokens.size() < total) {
    throw std::runtime_error("glimmer verify scratch is short");
  }
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t captured_layer_count = coordinator_capture.size();
  const std::size_t feature_width = captured_layer_count * H;
  const std::size_t feature_elements =
      capture_hidden ? total * feature_width : 0;
  const std::size_t feature_rows = feature_elements / vocab_size +
                                   (feature_elements % vocab_size != 0);
  coordinator.EnsureVerificationLogits(std::max(total, feature_rows));
  for (const auto& item : items) {
    if (item.executor != &coordinator) {
      item.executor->EnsureVerificationLogits(item.tokens.size());
    }
    if (capture_hidden) {
      item.executor->h_verification_hidden_.resize(
          item.tokens.size() * (feature_width ? feature_width : H));
    }
  }
  auto* const feature_buffer = coordinator.d_verification_logits_;
  auto* const logits_buffer = coordinator.d_verification_logits_;

  std::vector<std::uint32_t> host_rows(total);
  for (std::size_t index = 0; index < items.size(); ++index) {
    for (std::size_t r = 0; r < items[index].tokens.size(); ++r) {
      host_rows[offsets[index] + r] =
          static_cast<std::uint32_t>(items[index].tokens[r]);
    }
  }
  if (hipMemcpyAsync(scratch.decode.prompt_tokens.data(), host_rows.data(),
                     total * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                     stream) != hipSuccess) {
    throw std::runtime_error("glimmer verify token copy failed");
  }
  LaunchBatchedEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                               scratch.decode.prompt_tokens.data(),
                               scratch.decode.hidden.data(), total, H, stream);
  LaunchBatchedRMSNorm(scratch.decode.hidden.data(), nullptr,
                       scratch.decode.hidden.data(), nullptr, total, H,
                       config.norm_eps_pre, stream);

  const std::uint32_t heads = config.num_attention_heads;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const std::uint32_t rotary_dim = config.rotary_dim;
  const float rope_theta = config.rope_theta;

  // Each session's split-K position words, staged once per item of at most
  // kGlimmerVerifyRows rows (the buffer holds that many words); wider items
  // keep the per-row copy in the attention loop, as the chunk does.
  std::array<bool, 8> pos_batched{};
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& item_arena = item.executor->arena_;
    pos_batched[index] =
        item.tokens.size() <= kGlimmerVerifyRows &&
        item_arena.d_glimmer_split_pos != nullptr;
    if (!pos_batched[index]) {
      continue;
    }
    std::uint32_t host_pos[kGlimmerVerifyRows];
    for (std::size_t r = 0; r < item.tokens.size(); ++r) {
      host_pos[r] = item.position + static_cast<std::uint32_t>(r);
    }
    if (hipMemcpyAsync(item_arena.d_glimmer_split_pos, host_pos,
                       item.tokens.size() * sizeof(std::uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      throw std::runtime_error("glimmer verify split-K pos copy failed");
    }
  }

  // Muse Glimmer ring rollback per session: verification with more than one
  // candidate row writes every row into its sliding-window slot; remember
  // the slots each session overwrites so CommitVerificationChunk can restore
  // rejected rows. Single-row items (batched decode) commit their row and
  // need no backup.
  std::array<std::vector<const void*>, 8> ring_backup_k16;
  std::array<std::vector<const void*>, 8> ring_backup_v16;
  for (std::size_t index = 0; index < items.size(); ++index) {
    auto& executor = *items[index].executor;
    auto& item_arena = executor.arena_;
    executor.glimmer_ring_backup_valid_ = false;
    ring_backup_k16[index].assign(
        static_cast<std::size_t>(config.num_layers), nullptr);
    ring_backup_v16[index].assign(
        static_cast<std::size_t>(config.num_layers), nullptr);
    const std::size_t count = items[index].tokens.size();
    if (count <= 1U) {
      continue;
    }
    std::uint32_t ring_layers = 0;
    for (std::uint32_t l = 0; l < config.num_layers; ++l) {
      if (item_arena.LayerKvRing(l)) {
        ++ring_layers;
      }
    }
    if (ring_layers == 0U) {
      continue;
    }
    const std::size_t backup_row_elems = count * kv;
    const std::size_t backup_layer_bytes =
        backup_row_elems *
        (2U * sizeof(float) + 2U * sizeof(std::uint16_t));
    const std::size_t backup_need =
        static_cast<std::size_t>(ring_layers) * backup_layer_bytes;
    if (executor.glimmer_ring_backup_bytes_ < backup_need) {
      void* backup = nullptr;
      if (hipMalloc(&backup, backup_need) != hipSuccess) {
        throw std::runtime_error("glimmer ring backup allocation failed");
      }
      executor.d_glimmer_ring_backup_.reset(backup);
      executor.glimmer_ring_backup_bytes_ = backup_need;
    }
    const std::size_t descriptor_bytes =
        static_cast<std::size_t>(ring_layers) *
        sizeof(GlimmerRingBackupLayer);
    if (executor.glimmer_ring_backup_layers_bytes_ < descriptor_bytes) {
      void* descriptors = nullptr;
      if (hipMalloc(&descriptors, descriptor_bytes) != hipSuccess) {
        throw std::runtime_error(
            "glimmer ring backup descriptor allocation failed");
      }
      executor.d_glimmer_ring_backup_layers_.reset(descriptors);
      executor.glimmer_ring_backup_layers_bytes_ = descriptor_bytes;
    }
    const std::size_t plane = item_arena.GetAttentionKvPlaneElements();
    void* const k_f16 = item_arena.d_glimmer_kv_f16;
    std::vector<GlimmerRingBackupLayer> ring_descriptors;
    ring_descriptors.reserve(ring_layers);
    for (std::uint32_t l = 0; l < config.num_layers; ++l) {
      if (!item_arena.LayerKvRing(l)) {
        continue;
      }
      const std::uint32_t layer_rows = item_arena.LayerKvRows(l);
      const std::size_t layer_base = item_arena.LayerKvBase(l);
      float* const layer_k = item_arena.d_kv_cache + layer_base;
      float* const layer_v = layer_k + plane;
      void* const layer_kf16 =
          k_f16 == nullptr
              ? nullptr
              : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                   layer_base);
      void* const layer_vf16 =
          k_f16 == nullptr
              ? nullptr
              : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                   layer_base + plane);
      const bool backup_f16 = GlimmerKeepsHalfPlane(item_arena) &&
                              layer_kf16 != nullptr && layer_vf16 != nullptr;
      char* const layer_backup =
          static_cast<char*>(executor.d_glimmer_ring_backup_.get()) +
          ring_descriptors.size() * backup_layer_bytes;
      float* const backup_k = reinterpret_cast<float*>(layer_backup);
      float* const backup_v = backup_k + backup_row_elems;
      std::uint16_t* const backup_k16 =
          reinterpret_cast<std::uint16_t*>(backup_v + backup_row_elems);
      std::uint16_t* const backup_v16 = backup_k16 + backup_row_elems;
      ring_backup_k16[index][l] = backup_f16 ? backup_k16 : nullptr;
      ring_backup_v16[index][l] = backup_f16 ? backup_v16 : nullptr;
      GlimmerRingBackupLayer desc{};
      desc.ring_k_f32 = layer_k;
      desc.ring_v_f32 = layer_v;
      desc.ring_k_f16 = backup_f16 ? layer_kf16 : nullptr;
      desc.ring_v_f16 = backup_f16 ? layer_vf16 : nullptr;
      desc.backup_k_f32 = backup_k;
      desc.backup_v_f32 = backup_v;
      desc.backup_k_f16 =
          backup_f16 ? static_cast<void*>(backup_k16) : nullptr;
      desc.backup_v_f16 =
          backup_f16 ? static_cast<void*>(backup_v16) : nullptr;
      desc.ring_rows = layer_rows;
      desc.reserved = 0U;
      ring_descriptors.push_back(desc);
    }
    if (ring_descriptors.size() != ring_layers) {
      throw std::runtime_error("glimmer ring backup layer count mismatch");
    }
    if (hipMemcpyAsync(executor.d_glimmer_ring_backup_layers_.get(),
                       ring_descriptors.data(), descriptor_bytes,
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      throw std::runtime_error("glimmer ring backup descriptor copy failed");
    }
    const auto saved = LaunchGlimmerRingBackupSave(
        static_cast<const GlimmerRingBackupLayer*>(
            executor.d_glimmer_ring_backup_layers_.get()),
        ring_layers, kv_heads, head_dim, items[index].position,
        static_cast<std::uint32_t>(count), /*backup_row_offset=*/0U, stream);
    if (!saved.ok) {
      throw std::runtime_error(saved.error != nullptr
                                   ? saved.error
                                   : "glimmer verify ring backup failed");
    }
    executor.glimmer_ring_backup_start_ = items[index].position;
    executor.glimmer_ring_backup_rows_ = static_cast<std::uint32_t>(count);
    executor.glimmer_ring_backup_kv_ = static_cast<std::uint32_t>(kv);
    executor.glimmer_ring_backup_layers_ = ring_layers;
    executor.glimmer_ring_backup_valid_ = true;
  }

  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const auto& layer = weights.layers[l];
    if (layer.attn_q_norm.data == nullptr ||
        layer.attn_k_norm.data == nullptr ||
        layer.attn_post_norm.data == nullptr ||
        layer.ffn_post_norm.data == nullptr) {
      throw std::runtime_error("glimmer layer is missing a norm tensor");
    }
    LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                         static_cast<const float*>(layer.attn_norm.data),
                         scratch.decode.normed.data(), nullptr, total, H,
                         config.norm_eps_pre, stream);
    if (!(IsRocmFp4(layer.attn_q.type) && IsRocmFp4(layer.attn_k.type) &&
          IsRocmFp4(layer.attn_v.type) && IsRocmFp4(layer.attn_gate.type) &&
          RocmFp4ShapeOk(attn, H) && RocmFp4ShapeOk(kv, H) &&
          TryLaunchGlimmerVerifyIntegerGroup(
              {{&layer.attn_q, scratch.attention.q.data(), attn},
               {&layer.attn_k, scratch.attention.k.data(), kv},
               {&layer.attn_v, scratch.attention.v.data(), kv},
               {&layer.attn_gate, scratch.ssm.gate.data(), attn}},
              scratch.decode.normed.data(), total, H, stream))) {
      GlimmerVerifyProjection(layer.attn_q, scratch.decode.normed.data(),
                              scratch.attention.q.data(), total, attn, H,
                              stream);
      GlimmerVerifyProjection(layer.attn_k, scratch.decode.normed.data(),
                              scratch.attention.k.data(), total, kv, H,
                              stream);
      GlimmerVerifyProjection(layer.attn_v, scratch.decode.normed.data(),
                              scratch.attention.v.data(), total, kv, H,
                              stream);
      GlimmerVerifyProjection(layer.attn_gate, scratch.decode.normed.data(),
                              scratch.ssm.gate.data(), total, attn, H, stream);
    }
    LaunchBatchedPerHeadRMSNorm(scratch.attention.q.data(),
                                static_cast<const float*>(layer.attn_q_norm.data),
                                scratch.attention.q.data(), total, heads,
                                head_dim, eps, stream);
    LaunchBatchedPerHeadRMSNorm(scratch.attention.k.data(),
                                static_cast<const float*>(layer.attn_k_norm.data),
                                scratch.attention.k.data(), total, kv_heads,
                                head_dim, eps, stream);
    // K/V writes land per item against its own plane and layout; sliding
    // layers address their ring and run attention with the row's own write
    // ordered ahead of it, full layers batch all items then attend.
    const std::uint32_t window = config.LayerSwaWindow(l);
    std::array<bool, 8> kv8_layer{};
    std::array<bool, 8> kv16_layer{};
    for (std::size_t index = 0; index < items.size(); ++index) {
      const auto& item = items[index];
      auto& item_arena = item.executor->arena_;
      const std::size_t offset = offsets[index];
      const std::size_t count = item.tokens.size();
      const std::uint32_t start_pos = item.position;
      const std::uint32_t item_max_ctx = item_arena.GetMaxContext();
      const std::size_t plane = item_arena.GetAttentionKvPlaneElements();
      const std::size_t legacy_plane =
          item_arena.GetLegacyAttentionKvPlaneElements();
      const bool ring_layer = item_arena.LayerKvRing(l);
      const std::uint32_t layer_rows = item_arena.LayerKvRows(l);
      const std::size_t layer_base = item_arena.LayerKvBase(l);
      float* const layer_k = item_arena.d_kv_cache + layer_base;
      float* const layer_v = layer_k + plane;
      void* const k_f16 = item_arena.d_glimmer_kv_f16;
      void* const layer_kf16 =
          k_f16 == nullptr
              ? nullptr
              : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                   layer_base);
      void* const layer_vf16 =
          k_f16 == nullptr
              ? nullptr
              : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                   layer_base + plane);
      const std::uint32_t ring_rows = ring_layer ? layer_rows : 0U;
      kv8_layer[index] = GlimmerKv8Layer(weights, l, item_arena);
      kv16_layer[index] = GlimmerKv16Layer(weights, l, item_arena);
      if (config.LayerUsesRope(l)) {
        const auto rope_q = LaunchGlimmerBatchedNormRope(
            scratch.attention.q.data() + offset * attn, heads, head_dim,
            rotary_dim, start_pos, static_cast<std::uint32_t>(count),
            rope_theta, stream);
        if (!rope_q.ok) {
          throw std::runtime_error(rope_q.error != nullptr
                                       ? rope_q.error
                                       : "glimmer verify q rope failed");
        }
        const auto rope_k = LaunchGlimmerBatchedNormRope(
            scratch.attention.k.data() + offset * kv, kv_heads, head_dim,
            rotary_dim, start_pos, static_cast<std::uint32_t>(count),
            rope_theta, stream);
        if (!rope_k.ok) {
          throw std::runtime_error(rope_k.error != nullptr
                                       ? rope_k.error
                                       : "glimmer verify k rope failed");
        }
      }
      if (ring_layer) {
        const bool ring_rows_form =
            count >= 2U && count <= kGlimmerVerifyRows &&
            count * FlintSplitsSwa() <= kFlintAttnPartialSplits &&
            !kv8_layer[index] &&
            GlimmerVerifyAttnRowsOn() && GlimmerUseSplitK(weights) &&
            kv16_layer[index] && pos_batched[index] &&
            item_arena.d_lfm2_attn_partial != nullptr &&
            item.executor->glimmer_ring_backup_valid_ &&
            item.executor->glimmer_ring_backup_start_ == start_pos &&
            item.executor->glimmer_ring_backup_rows_ ==
                static_cast<std::uint32_t>(count) &&
            ring_backup_k16[index][l] != nullptr &&
            ring_backup_v16[index][l] != nullptr;
        const std::uint32_t layer_splits =
            window == 0U
                ? (kv16_layer[index] ? FlintSplitsFullKv16()
                                     : FlintSplitsFull())
                : FlintSplitsSwa();
        if (ring_rows_form) {
          // Batched ring write and cast, then one rows-form split/combine
          // attention over all rows; overwritten ring rows come from backup.
          const auto wrote = LaunchGlimmerBatchedWriteKv(
              scratch.attention.k.data() + offset * kv,
              scratch.attention.v.data() + offset * kv, layer_k, layer_v,
              /*layer=*/0U, start_pos, static_cast<std::uint32_t>(count),
              layer_rows, kv_heads, head_dim, count * kv, plane, stream,
              ring_rows);
          if (!wrote.ok) {
            throw std::runtime_error(
                wrote.error != nullptr ? wrote.error
                                       : "glimmer verify kv ring write failed");
          }
          const auto cast = LaunchGlimmerCastKvRing(
              layer_k, layer_kf16, kv_heads, head_dim, layer_rows, plane,
              start_pos, start_pos + static_cast<std::uint32_t>(count),
              ring_rows, stream);
          if (!cast.ok) {
            throw std::runtime_error(
                cast.error != nullptr
                    ? cast.error
                    : "glimmer verify fp16 kv ring cast failed");
          }
          const auto split = LaunchFlintDecodeAttentionF16Rows(
              scratch.attention.q.data() + offset * attn, layer_kf16,
              layer_vf16, scratch.ssm.out.data() + offset * attn,
              /*layer=*/0U, item_arena.d_glimmer_split_pos,
              static_cast<std::uint32_t>(count), window, layer_rows, heads,
              kv_heads, head_dim, layer_splits, item_arena.d_lfm2_attn_partial,
              nullptr, stream, ring_backup_k16[index][l],
              ring_backup_v16[index][l], start_pos,
              static_cast<std::uint32_t>(count));
          if (!split.ok) {
            throw std::runtime_error(
                split.error != nullptr
                    ? split.error
                    : "glimmer verify rows attention failed");
          }
          const auto gated = LaunchGlimmerBatchedApplyAttnGate(
              scratch.ssm.out.data() + offset * attn,
              scratch.ssm.gate.data() + offset * attn,
              static_cast<std::uint32_t>(count), heads, head_dim, stream);
          if (!gated.ok) {
            throw std::runtime_error(gated.error != nullptr
                                         ? gated.error
                                         : "glimmer verify attn gate failed");
          }
        } else {
          // Sliding ring: process rows ascending; each row's write and fp16
          // cast complete before the next row may overwrite its oldest slot.
          for (std::size_t r = 0; r < count; ++r) {
            const std::uint32_t pos =
                start_pos + static_cast<std::uint32_t>(r);
            const auto wrote = LaunchGlimmerWriteKv(
                scratch.attention.k.data() + (offset + r) * kv,
                scratch.attention.v.data() + (offset + r) * kv, layer_k,
                layer_v, /*layer=*/0U, pos, layer_rows, kv_heads, head_dim, kv,
                plane, stream, ring_rows);
            if (!wrote.ok) {
              throw std::runtime_error(
                  wrote.error != nullptr
                      ? wrote.error
                      : "glimmer verify kv ring write failed");
            }
            if (GlimmerKeepsHalfPlane(item_arena)) {
              const auto cast = LaunchGlimmerCastKvRing(
                  layer_k, layer_kf16, kv_heads, head_dim, layer_rows, plane,
                  pos, pos + 1U, ring_rows, stream);
              if (!cast.ok) {
                throw std::runtime_error(
                    cast.error != nullptr
                        ? cast.error
                        : "glimmer verify fp16 kv ring cast failed");
              }
            }
            const std::size_t row = offset + r;
            float* const q = scratch.attention.q.data() + row * attn;
            float* const gate_row = scratch.ssm.gate.data() + row * attn;
            if (GlimmerUseSplitK(weights) &&
                item_arena.d_glimmer_split_pos != nullptr &&
                item_arena.d_lfm2_attn_partial != nullptr) {
              std::uint32_t* d_pos = item_arena.d_glimmer_split_pos;
              if (!pos_batched[index]) {
                if (hipMemcpyAsync(item_arena.d_glimmer_split_pos, &pos,
                                   sizeof(pos), hipMemcpyHostToDevice,
                                   stream) != hipSuccess) {
                  throw std::runtime_error(
                      "glimmer verify split-K pos copy failed");
                }
              } else {
                d_pos = item_arena.d_glimmer_split_pos + r;
              }
              FlintLaunchStatus split{false, nullptr};
              if (kv16_layer[index]) {
                split = LaunchFlintDecodeAttentionF16(
                    q, layer_kf16, layer_vf16,
                    scratch.ssm.out.data() + row * attn, /*layer=*/0U, d_pos,
                    window, layer_rows, heads, kv_heads, head_dim,
                    layer_splits, item_arena.d_lfm2_attn_partial, nullptr,
                    stream);
              } else {
                split = LaunchFlintDecodeAttention(
                    q, layer_k, layer_v,
                    scratch.ssm.out.data() + row * attn, /*layer=*/0U, d_pos,
                    window, layer_rows, heads, kv_heads, head_dim,
                    layer_splits, item_arena.d_lfm2_attn_partial, nullptr,
                    stream);
              }
              if (!split.ok) {
                throw std::runtime_error(
                    split.error != nullptr
                        ? split.error
                        : "glimmer verify split-K failed");
              }
              const auto gated = LaunchGlimmerApplyAttnGate(
                  scratch.ssm.out.data() + row * attn, gate_row, heads,
                  head_dim, stream);
              if (!gated.ok) {
                throw std::runtime_error(
                    gated.error != nullptr
                        ? gated.error
                        : "glimmer verify attn gate failed");
              }
            } else {
              const auto attended = LaunchGlimmerWindowAttention(
                  q, gate_row, layer_k, layer_v,
                  scratch.ssm.out.data() + row * attn, /*layer=*/0U, pos,
                  window, layer_rows, heads, kv_heads, head_dim, attn, attn,
                  plane, attn, stream, nullptr, ring_rows);
              if (!attended.ok) {
                throw std::runtime_error(
                    attended.error != nullptr
                        ? attended.error
                        : "glimmer verify attention failed");
              }
            }
          }
        }
        continue;
      }
      const auto wrote = LaunchGlimmerBatchedWriteKv(
          scratch.attention.k.data() + offset * kv,
          scratch.attention.v.data() + offset * kv, layer_k, layer_v,
          /*layer=*/0U, start_pos, static_cast<std::uint32_t>(count),
          layer_rows, kv_heads, head_dim, count * kv, plane, stream);
      if (!wrote.ok) {
        throw std::runtime_error(wrote.error != nullptr
                                     ? wrote.error
                                     : "glimmer verify kv write failed");
      }
      if (kv8_layer[index]) {
        for (std::size_t r = 0; r < count; ++r) {
          const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(r);
          const auto wrote8 = LaunchFlintWriteKvI8(
              scratch.attention.k.data() + (offset + r) * kv,
              scratch.attention.v.data() + (offset + r) * kv,
              item_arena.d_flint_kv8_values, item_arena.d_flint_kv8_scales, l,
              pos, item_max_ctx, kv_heads, head_dim, legacy_plane,
              legacy_plane / head_dim, stream);
          if (!wrote8.ok) {
            throw std::runtime_error(
                wrote8.error != nullptr ? wrote8.error
                                         : "glimmer verify int8 kv write failed");
          }
        }
      }
      if (GlimmerKeepsHalfPlane(item_arena)) {
        const auto cast = LaunchGlimmerCastKvRing(
            layer_k, layer_kf16, kv_heads, head_dim, layer_rows, plane,
            start_pos, start_pos + static_cast<std::uint32_t>(count), 0U,
            stream);
        if (!cast.ok) {
          throw std::runtime_error(cast.error != nullptr
                                       ? cast.error
                                       : "glimmer verify fp16 kv cast failed");
        }
      }
    }
    for (std::size_t index = 0; index < items.size(); ++index) {
      const auto& item = items[index];
      auto& item_arena = item.executor->arena_;
      if (item_arena.LayerKvRing(l)) {
        continue;
      }
      const std::size_t offset = offsets[index];
      const std::size_t count = item.tokens.size();
      const std::uint32_t start_pos = item.position;
      const std::uint32_t item_max_ctx = item_arena.GetMaxContext();
      const std::size_t plane = item_arena.GetAttentionKvPlaneElements();
      const std::size_t legacy_plane =
          item_arena.GetLegacyAttentionKvPlaneElements();
      const std::uint32_t layer_rows = item_arena.LayerKvRows(l);
      const std::size_t layer_base = item_arena.LayerKvBase(l);
      float* const layer_k = item_arena.d_kv_cache + layer_base;
      float* const layer_v = layer_k + plane;
      void* const k_f16 = item_arena.d_glimmer_kv_f16;
      void* const layer_kf16 =
          k_f16 == nullptr
              ? nullptr
              : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                   layer_base);
      void* const layer_vf16 =
          k_f16 == nullptr
              ? nullptr
              : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                   layer_base + plane);
      const bool item_kv8 = kv8_layer[index];
      const bool item_kv16 = kv16_layer[index];
      const bool verify_sized = count >= 2 && count <= kGlimmerVerifyRows &&
                                count <= item_arena.GetMaxBatch();
      const std::uint32_t layer_splits =
          window == 0U
              ? (verify_sized && item_kv16 ? FlintSplitsFullKv16()
                                            : FlintSplitsFull())
              : FlintSplitsSwa();
      const bool rows_form = verify_sized && (item_kv16 || count <= 8) &&
                             count * layer_splits <= kFlintAttnPartialSplits &&
                             !item_kv8 &&
                             GlimmerVerifyAttnRowsOn() &&
                             GlimmerUseSplitK(weights) &&
                             item_arena.d_lfm2_attn_partial != nullptr &&
                             (!item_kv16 || pos_batched[index]);
      if (rows_form) {
        FlintLaunchStatus split{false, nullptr};
        if (item_kv16) {
          split = LaunchFlintDecodeAttentionF16Rows(
              scratch.attention.q.data() + offset * attn, layer_kf16,
              layer_vf16, scratch.ssm.out.data() + offset * attn,
              /*layer=*/0U, item_arena.d_glimmer_split_pos,
              static_cast<std::uint32_t>(count), window, layer_rows, heads,
              kv_heads, head_dim, layer_splits, item_arena.d_lfm2_attn_partial,
              nullptr, stream);
        } else {
          split = LaunchFlintDecodeAttentionRows(
              scratch.attention.q.data() + offset * attn, layer_k, layer_v,
              scratch.ssm.out.data() + offset * attn, /*layer=*/0U, start_pos,
              static_cast<std::uint32_t>(count), window, layer_rows, heads,
              kv_heads, head_dim, layer_splits, item_arena.d_lfm2_attn_partial,
              nullptr, stream);
        }
        if (!split.ok) {
          throw std::runtime_error(split.error != nullptr
                                       ? split.error
                                       : "glimmer verify rows attention failed");
        }
        const auto gated = LaunchGlimmerBatchedApplyAttnGate(
            scratch.ssm.out.data() + offset * attn,
            scratch.ssm.gate.data() + offset * attn,
            static_cast<std::uint32_t>(count), heads, head_dim, stream);
        if (!gated.ok) {
          throw std::runtime_error(gated.error != nullptr
                                       ? gated.error
                                       : "glimmer verify attn gate failed");
        }
        continue;
      }
      for (std::size_t r = 0; r < count; ++r) {
        const std::size_t row = offset + r;
        const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(r);
        float* const q = scratch.attention.q.data() + row * attn;
        if (GlimmerUseSplitK(weights) &&
            item_arena.d_glimmer_split_pos != nullptr &&
            item_arena.d_lfm2_attn_partial != nullptr) {
          std::uint32_t* d_pos = item_arena.d_glimmer_split_pos;
          if (!pos_batched[index]) {
            if (hipMemcpyAsync(item_arena.d_glimmer_split_pos, &pos,
                               sizeof(pos), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
              throw std::runtime_error(
                  "glimmer verify split-K pos copy failed");
            }
          } else {
            d_pos = item_arena.d_glimmer_split_pos + r;
          }
          FlintLaunchStatus split{false, nullptr};
          if (item_kv16) {
            split = LaunchFlintDecodeAttentionF16(
                q, layer_kf16, layer_vf16,
                scratch.ssm.out.data() + row * attn, /*layer=*/0U, d_pos,
                window, layer_rows, heads, kv_heads, head_dim, layer_splits,
                item_arena.d_lfm2_attn_partial, nullptr, stream);
          } else if (item_kv8) {
            const void* k_i8 = item_arena.d_flint_kv8_values;
            const void* v_i8 =
                static_cast<const std::int8_t*>(k_i8) + legacy_plane;
            const float* k_sc = item_arena.d_flint_kv8_scales;
            const float* v_sc = k_sc + legacy_plane / head_dim;
            split = LaunchFlintDecodeAttentionI8(
                q, k_i8, k_sc, v_i8, v_sc, scratch.ssm.out.data() + row * attn,
                l, d_pos, window, item_max_ctx, heads, kv_heads, head_dim,
                layer_splits, item_arena.d_lfm2_attn_partial, nullptr, stream);
          } else {
            split = LaunchFlintDecodeAttention(
                q, layer_k, layer_v, scratch.ssm.out.data() + row * attn,
                /*layer=*/0U, d_pos, window, layer_rows, heads, kv_heads,
                head_dim, layer_splits, item_arena.d_lfm2_attn_partial, nullptr,
                stream);
          }
          if (!split.ok) {
            throw std::runtime_error(split.error != nullptr
                                         ? split.error
                                         : "glimmer verify split-K failed");
          }
          const auto gated = LaunchGlimmerApplyAttnGate(
              scratch.ssm.out.data() + row * attn,
              scratch.ssm.gate.data() + row * attn, heads, head_dim, stream);
          if (!gated.ok) {
            throw std::runtime_error(gated.error != nullptr
                                         ? gated.error
                                         : "glimmer verify attn gate failed");
          }
        } else {
          const auto attended = LaunchGlimmerWindowAttention(
              q, scratch.ssm.gate.data() + row * attn, layer_k, layer_v,
              scratch.ssm.out.data() + row * attn, /*layer=*/0U, pos, window,
              layer_rows, heads, kv_heads, head_dim, attn, attn, plane, attn,
              stream, nullptr, 0U);
          if (!attended.ok) {
            throw std::runtime_error(
                attended.error != nullptr ? attended.error
                                          : "glimmer verify attention failed");
          }
        }
      }
    }
    GlimmerVerifyProjection(layer.attn_output, scratch.ssm.out.data(),
                            scratch.attention.output.data(), total, H, attn,
                            stream, false, "attn_output");
    LaunchBatchedRMSNorm(scratch.attention.output.data(),
                         static_cast<const float*>(layer.attn_post_norm.data),
                         scratch.decode.normed.data(), nullptr, total, H,
                         config.norm_eps_post, stream);
    LaunchResidualAdd(scratch.decode.hidden.data(), scratch.decode.normed.data(),
                      scratch.decode.hidden.data(), total * H, stream);
    LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                         static_cast<const float*>(layer.ffn_norm.data),
                         scratch.decode.normed.data(), nullptr, total, H,
                         config.norm_eps_pre, stream);
    GlimmerVerifyFfn(layer, scratch, total, I, H, stream);
    GlimmerVerifyProjection(layer.ffn_down, scratch.ffn.activation.data(),
                            scratch.ffn.out.data(), total, H, I, stream,
                            false, "ffn_down");
    LaunchBatchedRMSNorm(scratch.ffn.out.data(),
                         static_cast<const float*>(layer.ffn_post_norm.data),
                         scratch.decode.normed.data(), nullptr, total, H,
                         config.norm_eps_post, stream);
    LaunchResidualAdd(scratch.decode.hidden.data(), scratch.decode.normed.data(),
                      scratch.decode.hidden.data(), total * H, stream);
    if (capture_hidden) {
      if (const auto tap = arena.GetTargetLayerCaptureIndex(l);
          tap.has_value()) {
        float* const destination = feature_buffer + (*tap * H);
        if (hipMemcpy2DAsync(destination, feature_width * sizeof(float),
                             scratch.decode.hidden.data(), H * sizeof(float),
                             H * sizeof(float), total, hipMemcpyDeviceToDevice,
                             stream) != hipSuccess) {
          throw std::runtime_error("glimmer verify tap copy failed");
        }
      }
    }
  }

  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& executor = *item.executor;
    const std::size_t offset = offsets[index];
    if (capture_hidden && captured_layer_count > 0) {
      if (hipMemcpyAsync(executor.h_verification_hidden_.data(),
                         feature_buffer + offset * feature_width,
                         item.tokens.size() * feature_width * sizeof(float),
                         hipMemcpyDeviceToHost, stream) != hipSuccess ||
          hipMemcpyAsync(
              executor.arena_.d_target_layer_features,
              feature_buffer + (offset + item.tokens.size() - 1) * feature_width,
              feature_width * sizeof(float), hipMemcpyDeviceToDevice,
              stream) != hipSuccess) {
        throw std::runtime_error("glimmer verify feature copy failed");
      }
    } else if (capture_hidden) {
      if (hipMemcpyAsync(executor.h_verification_hidden_.data(),
                         scratch.decode.hidden.data() + offset * H,
                         item.tokens.size() * H * sizeof(float),
                         hipMemcpyDeviceToHost, stream) != hipSuccess) {
        throw std::runtime_error("glimmer verify hidden copy failed");
      }
    }
    if (&executor == &coordinator) {
      executor.last_hidden_offset_ =
          (offset + item.tokens.size() - 1) * H;
    } else {
      if (hipMemcpyAsync(executor.arena_.d_hidden,
                         scratch.decode.hidden.data() +
                             (offset + item.tokens.size() - 1) * H,
                         H * sizeof(float), hipMemcpyDeviceToDevice,
                         stream) != hipSuccess) {
        throw std::runtime_error("glimmer verify hidden copy failed");
      }
      executor.last_hidden_offset_ = 0;
    }
  }
  LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                       static_cast<const float*>(weights.output_norm.data),
                       scratch.decode.normed.data(), nullptr, total, H,
                       config.norm_eps_pre, stream);
  GlimmerVerifyProjection(weights.output, scratch.decode.normed.data(),
                          logits_buffer, total, vocab_size, H, stream);
  const auto capped = LaunchGlimmerScaleSoftcap(
      logits_buffer, total * vocab_size, config.logit_scale,
      config.final_softcap, stream);
  if (!capped.ok) {
    throw std::runtime_error(capped.error != nullptr
                                 ? capped.error
                                 : "glimmer verify softcap failed");
  }
  auto* const d_out_tokens = scratch.decode.prompt_tokens.data();
  LaunchBatchedGPUArgmax(logits_buffer, d_out_tokens, total, vocab_size,
                         scratch.ffn.out, stream);
  std::vector<std::uint32_t> host_predictions(total, 0);
  if (hipMemcpyAsync(host_predictions.data(), d_out_tokens,
                     total * sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                     stream) != hipSuccess) {
    throw std::runtime_error("glimmer verify token read failed");
  }
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& executor = *item.executor;
    const std::size_t count = item.tokens.size() * vocab_size;
    const auto* logits = logits_buffer + offsets[index] * vocab_size;
    if (logits != executor.d_verification_logits_) {
      if (hipMemcpyAsync(executor.d_verification_logits_, logits,
                         count * sizeof(float), hipMemcpyDeviceToDevice,
                         stream) != hipSuccess) {
        throw std::runtime_error("glimmer verify logits copy failed");
      }
    }
    if (item.capture_logits) {
      executor.h_verification_logits_.resize(count);
      if (hipMemcpyAsync(executor.h_verification_logits_.data(), logits,
                         count * sizeof(float), hipMemcpyDeviceToHost,
                         stream) != hipSuccess) {
        throw std::runtime_error("glimmer verify logits copy failed");
      }
    }
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    throw std::runtime_error("glimmer verify synchronize failed");
  }
  std::vector<std::vector<tokenization::TokenId>> predictions;
  predictions.reserve(items.size());
  for (std::size_t index = 0; index < items.size(); ++index) {
    auto& item_predictions = predictions.emplace_back();
    item_predictions.reserve(items[index].tokens.size());
    for (std::size_t r = 0; r < items[index].tokens.size(); ++r) {
      item_predictions.push_back(
          CheckedSampleToken(host_predictions[offsets[index] + r], vocab_size));
    }
  }
  return predictions;
}

void QwenGpuExecutor::RestoreGlimmerRingVerificationBackup(
    std::size_t committed_count, std::uint32_t verification_start_pos) {
  if (!glimmer_ring_backup_valid_ || d_glimmer_ring_backup_ == nullptr) {
    return;
  }
  const auto& config = weights_.config;
  const std::uint32_t backup_start = glimmer_ring_backup_start_;
  const std::uint32_t backup_rows = glimmer_ring_backup_rows_;
  const std::uint32_t backup_kv = glimmer_ring_backup_kv_;
  const std::uint64_t backup_end =
      static_cast<std::uint64_t>(backup_start) + backup_rows;
  const std::uint64_t committed_abs =
      static_cast<std::uint64_t>(verification_start_pos) + committed_count;
  // The backup outlives the commit: a request that is cancelled gives up the
  // rows it had kept, too (AbandonVerification).
  if (backup_kv == 0U || backup_rows == 0U || committed_abs >= backup_end) {
    return;
  }
  const std::uint64_t restore_begin64 =
      committed_abs > backup_start ? committed_abs
                                   : static_cast<std::uint64_t>(backup_start);
  const std::uint32_t restore_begin = static_cast<std::uint32_t>(restore_begin64);
  const std::uint32_t restore_count =
      static_cast<std::uint32_t>(backup_end - restore_begin64);
  const std::uint32_t backup_row_offset =
      restore_begin - backup_start;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim);
  if (kv != backup_kv) {
    throw std::runtime_error("glimmer verify ring backup geometry changed");
  }
  const std::size_t plane = arena_.GetAttentionKvPlaneElements();
  void* const k_f16 = arena_.d_glimmer_kv_f16;
  const std::size_t backup_row_elems =
      static_cast<std::size_t>(backup_rows) * backup_kv;
  const std::size_t backup_layer_bytes =
      backup_row_elems *
      (2U * sizeof(float) + 2U * sizeof(std::uint16_t));
  std::vector<GlimmerRingBackupLayer> ring_descriptors;
  ring_descriptors.reserve(glimmer_ring_backup_layers_);
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    if (!arena_.LayerKvRing(l)) {
      continue;
    }
    const std::uint32_t layer_rows = arena_.LayerKvRows(l);
    const std::size_t layer_base = arena_.LayerKvBase(l);
    float* const layer_k = arena_.d_kv_cache + layer_base;
    float* const layer_v = layer_k + plane;
    void* const layer_kf16 =
        k_f16 == nullptr
            ? nullptr
            : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                 layer_base);
    void* const layer_vf16 =
        k_f16 == nullptr
            ? nullptr
            : static_cast<void*>(static_cast<std::uint16_t*>(k_f16) +
                                 layer_base + plane);
    const bool kept_f16 = layer_kf16 != nullptr && layer_vf16 != nullptr &&
                          GlimmerKeepsHalfPlane(arena_);
    char* const layer_backup =
        static_cast<char*>(d_glimmer_ring_backup_.get()) +
        ring_descriptors.size() * backup_layer_bytes;
    float* const backup_k = reinterpret_cast<float*>(layer_backup);
    float* const backup_v = backup_k + backup_row_elems;
    std::uint16_t* const backup_k16 =
        reinterpret_cast<std::uint16_t*>(backup_v + backup_row_elems);
    std::uint16_t* const backup_v16 = backup_k16 + backup_row_elems;
    GlimmerRingBackupLayer desc{};
    desc.ring_k_f32 = layer_k;
    desc.ring_v_f32 = layer_v;
    desc.ring_k_f16 = kept_f16 ? layer_kf16 : nullptr;
    desc.ring_v_f16 = kept_f16 ? layer_vf16 : nullptr;
    desc.backup_k_f32 = backup_k;
    desc.backup_v_f32 = backup_v;
    desc.backup_k_f16 =
        kept_f16 ? static_cast<void*>(backup_k16) : nullptr;
    desc.backup_v_f16 =
        kept_f16 ? static_cast<void*>(backup_v16) : nullptr;
    desc.ring_rows = layer_rows;
    desc.reserved = 0U;
    ring_descriptors.push_back(desc);
  }
  if (ring_descriptors.size() != glimmer_ring_backup_layers_) {
    throw std::runtime_error("glimmer verify ring backup layer count changed");
  }
  if (ring_descriptors.empty()) {
    glimmer_ring_backup_valid_ = false;
    return;
  }
  const std::size_t descriptor_bytes =
      ring_descriptors.size() * sizeof(GlimmerRingBackupLayer);
  if (glimmer_ring_backup_layers_bytes_ < descriptor_bytes ||
      d_glimmer_ring_backup_layers_ == nullptr) {
    throw std::runtime_error(
        "glimmer verify ring backup descriptor buffer is short");
  }
  if (hipMemcpyAsync(d_glimmer_ring_backup_layers_.get(),
                     ring_descriptors.data(), descriptor_bytes,
                     hipMemcpyHostToDevice, arena_.stream) != hipSuccess) {
    throw std::runtime_error("glimmer verify ring restore descriptor copy failed");
  }
  const auto restored = LaunchGlimmerRingBackupRestore(
      static_cast<const GlimmerRingBackupLayer*>(
          d_glimmer_ring_backup_layers_.get()),
      static_cast<std::uint32_t>(ring_descriptors.size()), kv_heads, head_dim,
      restore_begin, restore_count, backup_row_offset, arena_.stream);
  if (!restored.ok) {
    throw std::runtime_error(
        restored.error != nullptr ? restored.error
                                  : "glimmer verify ring restore failed");
  }
}

void QwenGpuExecutor::AbandonVerification(std::uint32_t start_pos) {
  CheckReset();
  if (!weights_.config.attention_only)
    return;
  RestoreGlimmerRingVerificationBackup(0U, start_pos);
  glimmer_ring_backup_valid_ = false;
  if (hipStreamSynchronize(arena_.stream) != hipSuccess) {
    throw std::runtime_error("glimmer ring restore synchronize failed");
  }
}

}  // namespace superroc::hip
#endif
