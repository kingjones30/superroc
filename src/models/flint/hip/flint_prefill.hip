// Flint batched prefill. Batch >= 2; caller handles 1. // LFM2
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/flint/flint_capture.hpp"
#include "src/models/qwen/hip/executor.hpp"  // LFM2

#include <algorithm>  // LFM2
#include <cmath>  // (fabsf/isfinite)
#include <hip/hip_fp16.h>  // (__half2float)
#include <cstddef>  // LFM2
#include <cstdint>  // LFM2
#include <cstdio>  // LFM2
#include <cstdlib>  // LFM2
#include <cstring>
#include <mutex>
#include <span>  // LFM2
#include <stdexcept>  // LFM2
#include <unordered_map>
#include <vector>  // LFM2

#include "src/core/hip/hip_utils.hpp"  // (HIPBLAS_CHECK)
#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/flint/hip/flint_fp5.hpp"
#include "src/models/glimmer/hip/glimmer_attention.hpp"
#include "src/models/glimmer/hip/glimmer_decode.hpp"  // LFM2 (fp32 KV + attention)
#include "src/models/lfm2/hip/lfm2_kernels.hpp"  // LFM2
#include "src/models/llama/hip/llama_rope.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"  // LFM2
#include "src/models/qwen/hip/ops/norm_residual.hpp"  // LFM2
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"  // (F16 dense route)
#include "src/models/qwen/hip/ops/swiglu.hpp"  // LFM2
#include "src/models/qwen/hip/ops/token.hpp"  // LFM2
#include "src/models/qwen/moe/qwen_moe_prefill.hpp"  // LFM2 (grouped experts)
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace superroc::hip {
namespace {

// LFM2: Glimmer's CheckGpu renamed. // LFM2
void FlintCheckGpu(const char* what) {  // LFM2
  const hipError_t err = hipGetLastError();  // LFM2
  if (err != hipSuccess) {  // LFM2
    throw std::runtime_error(what);  // LFM2
  }
}  // LFM2

// LFM2: Glimmer's WeightScratchElems renamed. // LFM2
std::size_t FlintWeightScratchElems(const core::ModelConfig& config) {  // LFM2
  const std::size_t hidden = config.hidden_size;  // LFM2
  const std::size_t attention = config.AttentionSize();  // LFM2
  const std::size_t kv =  // LFM2
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;  // LFM2
  const std::size_t q_projection = 2 * attention;  // LFM2
  return hidden * std::max<std::size_t>(  // LFM2
                      {q_projection, kv, attention, config.intermediate_size,  // LFM2
                       config.SsmQkvSize(), config.ssm_inner_size,  // LFM2
                       config.ssm_time_step_rank});  // LFM2
}  // LFM2

// LFM2: Glimmer's W8A8 decision renamed. // LFM2
bool FlintUseW8A8() {  // LFM2
  static const bool on = [] {  // LFM2
    const char* env = std::getenv("GLIMMER_W8A8");  // LFM2
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');  // LFM2
  }();  // LFM2
  return on;  // LFM2
}  // LFM2

// LFM2: Glimmer's W8A8MaxBatch renamed. // LFM2
std::size_t FlintW8A8MaxBatch() {  // LFM2
  static const std::size_t rows = [] {  // LFM2
    const char* env = std::getenv("GLIMMER_W8A8_MAX_BATCH");  // LFM2
    if (env != nullptr && env[0] != '\0') {  // LFM2
      return static_cast<std::size_t>(std::strtoul(env, nullptr, 10));  // LFM2
    }  // LFM2
    return std::size_t{2048};  // LFM2
  }();  // LFM2
  return rows;  // LFM2
}  // LFM2

// LFM2: Glimmer's UseW8A8ForChunk renamed. // LFM2
bool FlintUseW8A8ForChunk(std::size_t batch) {  // LFM2
  return FlintUseW8A8() && batch <= FlintW8A8MaxBatch();  // LFM2
}  // LFM2

// Opt-in W8A8 for Q8_0 projections. Read once; default 0 (off) for this
// step. Lets the W8A8 branch (which handles Q8_0 itself via the blocked
// WMMA kernels) run on this file, whose attn_k (all layers) and every
// projection of layers 0-1 are Q8_0.
bool FlintW8A8Q8Enabled() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_FLINT_W8A8_Q8");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return on;
}

// LFM2 (Super ROC): W8A8 needs every projection the w8 branches touch to be
// a native WMMA quant. Layer 0 is short-conv (no attn_q), so look at all.
// With SUPERROC_FLINT_W8A8_Q8=1, Q8_0 also passes (the w8 kernels take
// Q8_0 directly); default 0 keeps today's gate exactly.
bool FlintAllProjectionsNative(const models::QwenModelWeights& weights) {
  const bool q8ok = FlintW8A8Q8Enabled();
  for (const auto& layer : weights.layers) {
    const models::QwenTensorRef* refs[] = {
        &layer.attn_q, &layer.attn_k, &layer.attn_v, &layer.attn_output,
        &layer.ffn_gate, &layer.ffn_up, &layer.ffn_down,
        &layer.ffn_gate_shexp, &layer.ffn_up_shexp, &layer.ffn_down_shexp};
    for (const models::QwenTensorRef* ref : refs) {
      if (!ref->empty() && !detail::IsNativeWmmaQuant(ref->type) &&
          !(q8ok && ref->type == core::GgmlType::kQ8_0)) {
        return false;
      }
    }
  }
  return true;
}

// LFM2: Glimmer's ArenaQ8ScratchBytes renamed. // LFM2
std::size_t FlintArenaQ8ScratchBytes(std::size_t batch,  // LFM2
                                    std::size_t row_elems) {  // LFM2
  const std::size_t q8_rows = ((batch + 15) / 16) * 16;  // LFM2
  return ((((q8_rows * row_elems) + 31) / 32) * sizeof(float) * 10) + 4096;  // LFM2
}  // LFM2

// LFM2: Glimmer's Require pattern for LFM2 launch status. // LFM2
void FlintRequire(const Lfm2LaunchStatus& status) {  // LFM2
  if (!status.ok) {  // LFM2
    throw std::runtime_error(status.error != nullptr ? status.error  // LFM2
                                                     : "flint launch failed");  // LFM2
  }  // LFM2
}  // LFM2

// LFM2: Glimmer's Require pattern for Glimmer launch status. // LFM2
void FlintRequire(const GlimmerLaunchStatus& status) {  // LFM2
  if (!status.ok) {  // LFM2
    throw std::runtime_error(status.error != nullptr ? status.error  // LFM2
                                                     : "glimmer launch failed");  // LFM2
  }  // LFM2
}  // LFM2

// Same Require pattern for Flint launch status (int8 quant range).
void FlintRequire(const FlintLaunchStatus& status) {
  if (!status.ok) {
    throw std::runtime_error(status.error != nullptr ? status.error
                                                     : "flint launch failed");
  }
}

bool FlintWmmaEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("FLINT_WMMA");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

// Router logits via F32 GEMM for wide prefill batches. The per-token dot
// kernel re-reads the whole gate matrix for every token (measured 21% of
// 2K-prefill kernel time); the GEMM reads it once. Logits differ in last
// bits from the dot kernel (different accumulation), so this is a numeric
// change on the prefill path only; narrow batches keep the exact kernel.
bool FlintRouterGemmEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_ROUTER_GEMM");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

// Warp-per-head Q/K norms in prefill (reduction order differs from the
// block kernel; numeric change on the prefill path only).
bool FlintWarpNormEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_WARP_NORM");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

// Persistent BF16 copies of the projection weights. Opt-in with
// SUPERROC_FLINT_BF16_CACHE=1 (read once; default off for this step).
// One device copy per weight tensor, keyed by weight.data, filled by the
// same dequantize call on first use; later calls run the same GEMM call on
// the stored copy. Batch-1 calls keep the GEMV path and never touch the
// map, so decode is unchanged.
bool FlintBf16CacheEnabled() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_FLINT_BF16_CACHE");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return on;
}

struct FlintBf16CacheEntry {
  hip_bfloat16* ptr = nullptr;
  std::size_t elems = 0;
};

std::unordered_map<const void*, FlintBf16CacheEntry>& FlintBf16CacheMap() {
  static std::unordered_map<const void*, FlintBf16CacheEntry> cache;
  return cache;
}

std::mutex& FlintBf16CacheMutex() {
  static std::mutex mtx;
  return mtx;
}

std::size_t& FlintBf16CacheTotalBytes() {
  static std::size_t total = 0;
  return total;
}

bool& FlintBf16CacheLogged() {
  static bool logged = false;
  return logged;
}

// Reports the total once (one stderr line). Called with the map lock held
// when the full projection set is first complete, and again at exit as a
// fallback in case the set never completes; the flag keeps it to one line.
void FlintBf16CacheReportLocked() {
  if (FlintBf16CacheLogged()) {
    return;
  }
  FlintBf16CacheLogged() = true;
  std::fprintf(stderr, "flint bf16 cache: %zu bytes in %zu copies\n",
               FlintBf16CacheTotalBytes(), FlintBf16CacheMap().size());
}

void FlintBf16CacheReportAtExit() {
  std::lock_guard<std::mutex> lock(FlintBf16CacheMutex());
  if (!FlintBf16CacheLogged() && FlintBf16CacheTotalBytes() > 0) {
    FlintBf16CacheReportLocked();
  }
}

// Dense projections on the F16 WMMA route. Opt-in with
// SUPERROC_FLINT_F16_DENSE=1 (read once; default off).
// The "=2" alias and scaled-down/attn_output bypass are removed;
// =1 means the dense F16 route again, anything else is off.
int FlintF16DenseMode() {
  static const int mode = [] {
    const char* env = std::getenv("SUPERROC_FLINT_F16_DENSE");
    if (env != nullptr && env[0] == '1' && env[1] == '\0') return 1;
    return 0;
  }();
  return mode;
}
bool FlintF16DenseEnabled() {
  return FlintF16DenseMode() == 1;
}

// Whether a pass of `batch` rows runs its dense projections in F16: from the
// row on that its routed experts do.
bool FlintF16DensePass(std::size_t batch) {
  return FlintF16DenseEnabled() &&
         batch >= static_cast<std::size_t>(MoeF16MinRows());
}

// Per-session F16 activation scratch (batch x k __half). hipMalloc on
// first use, grown when batch*k exceeds it; never freed. This lived
// in a process-global pointer shared by every session's stream; two
// sessions' prompt chunks on the device at once raced on its contents.
void* FlintF16DenseScratch(QwenGpuArena& arena, std::size_t elems) {
  void*& p = arena.d_flint_f16_scratch;
  std::size_t& have = arena.flint_f16_scratch_elems;
  if (p == nullptr || have < elems) {
    if (p != nullptr) {
      hipFree(p);
      p = nullptr;
      have = 0;
    }
    void* fresh = nullptr;
    if (hipMalloc(&fresh, elems * sizeof(__half)) != hipSuccess ||
        fresh == nullptr) {
      throw std::runtime_error("flint prefill f16 scratch alloc failed");
    }
    p = fresh;
    have = elems;
  }
  return p;
}

// Skip repeat F16 casts of the same fp32 source (exact, default
// on with the switch; SUPERROC_FLINT_CAST_ONCE=0 restores the old
// cast-every-call behavior). The F16 branch casts fp32 batch*k to half
// once per call, but q / k / v share one source (d_normed) and the shared
// expert's gate / up share it too (dense gate / up likewise); the calls in
// each group are consecutive with no writer of the source between them
// (q/k/v lines are consecutive, as are gate/up), so reusing the scratch
// bytes is bit-identical. The cache records (source, batch, elems) on
// every FlintProject call and is cleared by any non-F16 path (e.g. the
// down projections, which read d_ffn_act and sit between one layer's up
// and the next layer's q), by the router cast (it reuses the same
// scratch), and at each ForwardFlintPromptBatch entry (prompt chunks
// share the same arena pointers with new contents), so a hit always means
// the scratch still holds this exact cast.
bool FlintCastOnceOff() {
  static const bool off = [] {
    const char* e = std::getenv("SUPERROC_FLINT_CAST_ONCE");
    return e != nullptr && e[0] == '0' && e[1] == '\0';
  }();
  return off;
}
// The cast-once record lived in process-global statics next to the
// scratch; one session's hit test could read another session's source
// pointer. It now rides the arena with the scratch it describes.
void FlintCastOnceInvalidate(QwenGpuArena& arena) {
  arena.flint_cast_valid = false;
  arena.flint_cast_src = nullptr;
  arena.flint_cast_batch = 0;
  arena.flint_cast_elems = 0;
}

// Prefill router logits from a half copy of the gate weights
// (opt-in with SUPERROC_FLINT_ROUTER_F16_PF=1; quality-gated, not exact).
// Decode already routes from arena.d_flint_router_f16 (half, per-layer
// [n_expert][hidden], built at load unless declined); the GEMM below is
// the same (T, N) geometry as today's F32 LaunchHipblasGEMM call, so the
// logits layout (row-major [batch][n_expert]) is identical and only the
// accumulation precision differs.
bool FlintRouterF16PfEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FLINT_ROUTER_F16_PF");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

// SUPERROC_FLINT_ROUTER=blas keeps the library product. Unset takes the
// engine's F16 GEMM: each output keeps two K16 chains in K order, so a
// row's scores do not depend on the pass length. The 64-row library gate
// would mix that kernel with the per-token dots, so the kernel runs at
// every length the F16 copy can feed.
bool FlintRouterOwnEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FLINT_ROUTER");
    return e == nullptr || std::strcmp(e, "blas") != 0;
  }();
  return on;
}

bool FlintTrafficF16Projected(const models::QwenTensorRef& weight,
                              std::size_t batch);

// LFM2: Glimmer's Project renamed (BF16 dequant + hipBLAS, batch 1 via GEMV). // LFM2
void FlintProject(QwenGpuArena& arena, const models::QwenTensorRef& weight,  // LFM2
                 const float* fp32, const void* bf16, float* y,  // LFM2
                 std::size_t batch, std::size_t m, std::size_t k,  // LFM2
                 std::size_t weight_elems, bool allow_f16 = true) {  // (LFM2)
  hipStream_t stream = arena.stream;
  if (m == 0 || k == 0 || batch == 0) {  // LFM2
    throw std::runtime_error("flint prefill projection is empty");  // LFM2
  }  // LFM2
  // ROCmFP5 reads F16 rows at every batch length.
  const bool fp5 = IsFlintFp5(weight.type);
  if (batch == 1 && !fp5) {  // LFM2
    FlintCastOnceInvalidate(arena);  // keeps the cast-once cache sound
    LaunchGEMV(weight.data, weight.type, fp32, y, m, k, stream);  // LFM2
    FlintCheckGpu("flint prefill gemv failed");  // LFM2
    return;  // LFM2
  }  // LFM2
  if (fp5 || (allow_f16 && FlintTrafficF16Projected(weight, batch))) {
    const std::size_t elems = batch * k;
    const bool cast_hit =
        !FlintCastOnceOff() && arena.flint_cast_valid &&
        arena.flint_cast_src == fp32 &&
        arena.flint_cast_batch == batch &&
        arena.flint_cast_elems == elems;
    void* f16 = FlintF16DenseScratch(arena, elems);  // (grown as needed)
    if (!cast_hit) {
      LaunchFloatToFp16(fp32, f16, elems, stream);
      FlintCheckGpu("flint prefill f16 cast failed");
      if (!FlintCastOnceOff()) {
        arena.flint_cast_src = fp32;
        arena.flint_cast_batch = batch;
        arena.flint_cast_elems = elems;
        arena.flint_cast_valid = true;
      }
    }
    if (fp5) {
      FlintFp5Prompt(weight.data, static_cast<const __half*>(f16), y, batch, m,
                     k, stream, "attention");
    } else {
      LaunchBatchedQuantGEMMFp16(weight.type, weight.data, f16, y, batch, m, k,
                                 stream);
    }
    FlintCheckGpu("flint prefill f16 gemm failed");
    return;
  }
  FlintCastOnceInvalidate(arena);  // (non-F16 path: down, BF16, cached BF16)
  if (m * k > weight_elems) {  // LFM2
    throw std::runtime_error("flint prefill weight scratch is short");  // LFM2
  }  // LFM2
  if (FlintBf16CacheEnabled()) {
    static const bool at_exit_armed = [] {
      std::atexit(FlintBf16CacheReportAtExit);
      return true;
    }();
    (void)at_exit_armed;
    constexpr std::size_t kFullSet = 343;  // 7 projections x 49 layers
    constexpr std::size_t kLimit = std::size_t{16} << 30;  // 16 GiB ceiling
    hip_bfloat16* use = nullptr;
    {  // fast path under the map lock.
      std::lock_guard<std::mutex> lock(FlintBf16CacheMutex());
      auto& cache = FlintBf16CacheMap();
      const auto it = cache.find(weight.data);
      if (it != cache.end() && it->second.ptr != nullptr &&
          it->second.elems == m * k) {
        use = it->second.ptr;
        if (!FlintBf16CacheLogged() && cache.size() >= kFullSet) {
          FlintBf16CacheReportLocked();
        }
      }
    }
    if (use == nullptr) {  // first use of this tensor.
      const std::size_t bytes = m * k * sizeof(hip_bfloat16);
      bool over_budget = false;
      {  // recheck under the lock (a concurrent first use may have won).
        std::lock_guard<std::mutex> lock(FlintBf16CacheMutex());
        auto& cache = FlintBf16CacheMap();
        const auto it = cache.find(weight.data);
        if (it != cache.end() && it->second.ptr != nullptr &&
            it->second.elems == m * k) {
          use = it->second.ptr;
        } else if (FlintBf16CacheTotalBytes() + bytes > kLimit) {
          over_budget = true;  // keep per-call conversion for this tensor.
        }
      }
      if (use == nullptr && !over_budget) {
        hip_bfloat16* fresh = nullptr;
        if (hipMalloc(&fresh, bytes) == hipSuccess && fresh != nullptr) {
          LaunchDequantizeToBf16(weight.type, weight.data, fresh,
                                 m * k, stream);
          FlintCheckGpu("flint prefill dequant failed");  // LFM2
          std::lock_guard<std::mutex> lock(FlintBf16CacheMutex());
          auto& cache = FlintBf16CacheMap();
          const auto it = cache.find(weight.data);
          if (it == cache.end()) {  // we won; publish the copy.
            cache[weight.data] = FlintBf16CacheEntry{fresh, m * k};
            FlintBf16CacheTotalBytes() += bytes;
            use = fresh;
            if (!FlintBf16CacheLogged() && cache.size() >= kFullSet) {
              FlintBf16CacheReportLocked();
            }
          } else if (it->second.ptr != nullptr &&
                     it->second.elems == m * k) {
            use = it->second.ptr;  // lost the race; use the winner.
            hipFree(fresh);
          } else {  // shape changed; stay on per-call conversion.
            hipFree(fresh);
          }
        }  // alloc failure falls through to per-call conversion.
      }
    }
    if (use != nullptr) {  // same GEMM call, on the stored copy.
      bool ran = false;  // LFM2
      if (arena.hipblaslt_gemm != nullptr && m >= 1024 && k >= 1024) {  // LFM2
        ran = arena.hipblaslt_gemm->RunBf16(use, bf16, y, batch,
                                            m, k, stream);  // LFM2
      }  // LFM2
      if (!ran) {  // LFM2
        LaunchHipblasGEMMBF16(arena.hipblas_handle, use, bf16,
                              y, batch, m, k, stream);  // LFM2
      }  // LFM2
      FlintCheckGpu("flint prefill bf16 gemm failed");  // LFM2
      return;
    }
  }
  LaunchDequantizeToBf16(weight.type, weight.data, arena.d_weights_bf16,  // LFM2
                         m * k, stream);  // LFM2
  FlintCheckGpu("flint prefill dequant failed");  // LFM2
  bool ran = false;  // LFM2
  if (arena.hipblaslt_gemm != nullptr && m >= 1024 && k >= 1024) {  // LFM2
    ran = arena.hipblaslt_gemm->RunBf16(arena.d_weights_bf16, bf16, y, batch,  // LFM2
                                        m, k, stream);  // LFM2
  }  // LFM2
  if (!ran) {  // LFM2
    LaunchHipblasGEMMBF16(arena.hipblas_handle, arena.d_weights_bf16, bf16,  // LFM2
                          y, batch, m, k, stream);  // LFM2
  }  // LFM2
  FlintCheckGpu("flint prefill bf16 gemm failed");  // LFM2
}  // LFM2

// LFM2: Glimmer's ProjectQ8 renamed (prequantized W8A8 WMMA). // LFM2
void FlintProjectQ8(QwenGpuArena& arena, const models::QwenTensorRef& weight,  // LFM2
                    const void* q8, float* y, std::size_t batch,  // LFM2
                    std::size_t m, std::size_t k) {  // LFM2
  if (m == 0 || k == 0 || batch == 0 || q8 == nullptr) {  // LFM2
    throw std::runtime_error("flint prefill w8a8 projection is empty");  // LFM2
  }  // LFM2
  // With SUPERROC_FLINT_W8A8_Q8=1 the launch below takes Q8_0
  // directly (blocked WMMA path), so let it through; default 0 keeps
  // today's throw exactly.
  if (!detail::IsNativeWmmaQuant(weight.type) &&
      !(FlintW8A8Q8Enabled() &&
        weight.type == core::GgmlType::kQ8_0)) {
    throw std::runtime_error("flint prefill w8a8 weight is not native quant");  // LFM2
  }  // LFM2
  LaunchBatchedQuantGEMMPreQuantized(weight.type, weight.data, q8, y, batch,  // LFM2
                                     m, k, arena.stream);  // LFM2
  FlintCheckGpu("flint prefill w8a8 gemm failed");  // LFM2
}  // LFM2

// Diagnosis only, same stats shape as the qwen F16 check. Behind
// SUPERROC_MOE_F16_CHECK=1 (read once): scan one buffer for max |v| over
// finite values and the count of non-finite values.
bool FlintMoeF16CheckOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_MOE_F16_CHECK");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

__global__ void FlintCheckStats(const void* p, bool half, long long n,
                                float* out2) {
  const long long tid =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride =
      static_cast<long long>(blockDim.x) * gridDim.x;
  for (long long idx = tid; idx < n; idx += stride) {
    float v = 0.0F;
    if (half) {
      v = __half2float(static_cast<const __half*>(p)[idx]);
    } else {
      v = static_cast<const float*>(p)[idx];
    }
    const float a = fabsf(v);
    if (!isfinite(a)) {
      atomicAdd(&out2[1], 1.0F);
    } else {
      int bits = 0;
      __builtin_memcpy(&bits, &a, sizeof(bits));
      atomicMax(reinterpret_cast<int*>(out2), bits);
    }
  }
}

// The two-float diagnosis buffer was a process-global two sessions
// could memset/kernel/sync over each other; it now rides the arena.
float* FlintCheckDevOut(QwenGpuArena& arena) {
  float*& p = arena.d_flint_check;
  if (p == nullptr) {
    if (hipMalloc(&p, 2 * sizeof(float)) != hipSuccess) return nullptr;
  }
  return p;
}

// One stats pass over (p, half, n) on stream; writes finite max and the
// non-finite count. Returns false on HIP failure (caller keeps its rc).
bool FlintCheckOne(QwenGpuArena& arena, const void* p, bool half, long long n,
                   hipStream_t stream, float* max_out, long long* nf_out) {
  float* d = FlintCheckDevOut(arena);
  if (d == nullptr || p == nullptr || n <= 0) return false;
  if (hipMemsetAsync(d, 0, 2 * sizeof(float), stream) != hipSuccess) {
    return false;
  }
  long long blocks = (n + 255) / 256;
  if (blocks < 1) blocks = 1;
  if (blocks > 4096) blocks = 4096;
  FlintCheckStats<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(p, half,
                                                                      n, d);
  if (hipGetLastError() != hipSuccess) return false;
  if (hipStreamSynchronize(stream) != hipSuccess) return false;
  float h[2] = {0.0F, 0.0F};
  if (hipMemcpy(h, d, 2 * sizeof(float), hipMemcpyDeviceToHost) !=
      hipSuccess) {
    return false;
  }
  *max_out = h[0];
  *nf_out = static_cast<long long>(h[1] + 0.5F);
  return true;
}

// SUPERROC_FLINT_SIDE=attn (read once; needs the F16 dense switch and batch >=
// 128): the k and v projections run beside q on a stream of their own. Same
// kernels, same inputs, same outputs as one after the other. The shared
// experts ran beside the router and the routed experts too ("moe", or "1" for
// both): replies then changed from run to run, so that part is gone.
bool FlintSideOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FLINT_SIDE");
    if (e == nullptr) return false;
    if (std::strcmp(e, "attn") == 0) return true;
    const bool both = std::strcmp(e, "1") == 0;
    if (both || std::strcmp(e, "moe") == 0) {
      std::fprintf(stderr,
                   "SUPERROC_FLINT_SIDE=%s refused, runs as %s: the shared "
                   "experts beside the router gave other replies from run to "
                   "run\n",
                   e, both ? "attn" : "0");
    }
    return both;
  }();
  return on;
}
// One stream plus two reusable events (timing disabled) per session, created
// lazily; a creation failure disables the side stream (the sequential path
// below runs instead).
hipStream_t FlintSideStream(QwenGpuArena& arena) {
  if (arena.flint_side_stream == nullptr) {
    if (hipStreamCreateWithFlags(&arena.flint_side_stream,
                                 hipStreamNonBlocking) != hipSuccess) {
      arena.flint_side_stream = nullptr;
    }
  }
  return arena.flint_side_stream;
}
hipEvent_t FlintSideEvent(QwenGpuArena& arena, int i) {
  if (i < 0 || i > 1) {
    throw std::runtime_error("flint side event index is out of range");
  }
  if (arena.flint_side_event[i] == nullptr) {
    if (hipEventCreateWithFlags(&arena.flint_side_event[i],
                                hipEventDisableTiming) != hipSuccess) {
      arena.flint_side_event[i] = nullptr;
    }
  }
  return arena.flint_side_event[i];
}
// ROCmFP5 has its own F16 product (FlintFp5Prompt).
bool FlintF16RouteCapable(core::GgmlType t) {
  return t == core::GgmlType::kQ8_0 || detail::IsNativeWmmaQuant(t) ||
         IsFlintFp5(t);
}

// SUPERROC_FLINT_TRAFFIC=1 (read once; one of the family's exact switches):
// skip activation packing/conversion writes whose bytes no later kernel reads
// on the F16 path (dead BF16 copies, one repeated F16 cast). Same kernels,
// same outputs.
bool FlintTrafficEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FLINT_TRAFFIC");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

// True when FlintProject would take its F16-dense branch for this weight at
// this batch. The down projections keep allow_f16=false and never satisfy a
// TRAFFIC skip; every TRAFFIC site below pairs with an allow_f16=true call.
bool FlintTrafficF16Projected(const models::QwenTensorRef& weight,
                              std::size_t batch) {
  return FlintF16DensePass(batch) &&
         FlintF16RouteCapable(weight.type);
}

// SUPERROC_FLINT_PF_FUSE=1 (read once; one of the family's exact switches):
// the residual add, the RMS norm that follows it and its F16 rows are one
// launch, and so are the sum of the routed experts, the shared expert and the
// residual with the next layer's norm (QwenMoeRowTail), and the q/k norms with
// the rotation and the cache rows (LaunchFlintPromptQkKv). Rows nobody reads
// are not written. Same values.
bool FlintPfFuseEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FLINT_PF_FUSE");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

// Active for a chunk: the switch is on, the batch is large enough that
// the F16 route is taken, the stream + events exist, and no dump/check hook
// is armed (the checkers synchronize the stream, which would serialize the
// legs and hide the overlap).
bool FlintSideActive(QwenGpuArena& arena, std::size_t batch) {
  if (!FlintSideOn() || !FlintF16DensePass(batch)) {
    return false;
  }
  if (FlintMoeF16CheckOn()) {
    return false;
  }
  if (FlintSideStream(arena) == nullptr) {
    return false;
  }
  for (int i = 0; i < 2; ++i) {
    if (FlintSideEvent(arena, i) == nullptr) {
      return false;
    }
  }
  return true;
}
void FlintSideCheck(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(what);
  }
}
// Same GEMM call as FlintProject's branch, on an explicit stream, from an
// already-cast F16 copy.
void FlintGemmFromF16(const models::QwenTensorRef& weight, const void* f16,
                      float* y, std::size_t batch, std::size_t m,
                      std::size_t k, hipStream_t stream) {
  if (IsFlintFp5(weight.type)) {
    FlintFp5Prompt(weight.data, static_cast<const __half*>(f16), y, batch, m,
                   k, stream, "attention");
  } else {
    LaunchBatchedQuantGEMMFp16(weight.type, weight.data, f16, y, batch, m, k,
                               stream);
  }
  FlintCheckGpu("flint prefill side f16 gemm failed");
}

// North Mini Code grouped experts (stock file): row gather and weighted
// scatter-add for the per-expert GEMM groups. Each token appears at most
// once in a group, and groups run in sequence on one stream, so the add
// needs no atomics.
__global__ void FlintCohereGatherKernel(const float* __restrict__ x,
                                        const int* __restrict__ idx,
                                        float* __restrict__ out,
                                        std::uint32_t rows,
                                        std::uint32_t hidden) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = static_cast<std::size_t>(rows) * hidden;
  if (i >= n) {
    return;
  }
  out[i] = x[static_cast<std::size_t>(idx[i / hidden]) * hidden + (i % hidden)];
}

__global__ void FlintCohereScatterAddKernel(const float* __restrict__ down,
                                            const int* __restrict__ idx,
                                            const float* __restrict__ wts,
                                            float* __restrict__ y,
                                            std::uint32_t rows,
                                            std::uint32_t hidden) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = static_cast<std::size_t>(rows) * hidden;
  if (i >= n) {
    return;
  }
  const std::size_t r = i / hidden;
  y[static_cast<std::size_t>(idx[r]) * hidden + (i % hidden)] +=
      wts[r] * down[i];
}

// Owns one device allocation for the cohere expert scratch. A failed later
// hipMalloc and any later throw free the buffers through this destructor.
struct FlintCohereScratch {
  void* p = nullptr;
  FlintCohereScratch() = default;
  FlintCohereScratch(const FlintCohereScratch&) = delete;
  FlintCohereScratch& operator=(const FlintCohereScratch&) = delete;
  ~FlintCohereScratch() {
    if (p != nullptr) {
      (void)hipFree(p);
    }
  }
};

}  // namespace

// LFM2: batched prefill for flint, batch >= 2 (caller handles 1). // LFM2
tokenization::TokenId QwenGpuExecutor::ForwardFlintPromptBatch(  // LFM2
    std::span<const tokenization::TokenId> prompt_tokens,  // LFM2
    std::uint32_t start_pos, bool compute_logits) {  // LFM2
  CheckReset();  // LFM2
  if (vision_input_.Bytes() != 0) {  // LFM2
    throw std::runtime_error("flint vision is not supported");  // LFM2
  }  // LFM2
  const auto& config = weights_.config;  // LFM2
  if (!config.flint) {
    throw std::runtime_error("flint prefill called for a non-flint config");  // LFM2
  }  // LFM2
  if (arena_.d_kv_cache == nullptr) {
    throw std::runtime_error("flint requires the fp32 KV cache");
  }  // LFM2
  const std::size_t batch = prompt_tokens.size();  // LFM2
  if (batch == 0) {  // LFM2
    return 0;  // LFM2
  }  // LFM2
  if (batch < 2) {  // LFM2 (caller handles 1)
    throw std::runtime_error("flint batched prefill needs batch >= 2");  // LFM2
  }  // LFM2
  if (batch > arena_.GetMaxBatch()) {  // LFM2
    throw std::length_error("prompt chunk exceeds the GPU batch length");  // LFM2
  }  // LFM2
  const std::size_t end_pos = static_cast<std::size_t>(start_pos) + batch;  // LFM2
  if (end_pos > arena_.GetMaxContext()) {  // LFM2
    throw std::length_error("prompt exceeds the GPU context length");  // LFM2
  }  // LFM2

  const std::size_t H = config.hidden_size;  // LFM2
  const std::size_t attn =  // LFM2
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;  // LFM2
  const std::size_t kv =  // LFM2
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;  // LFM2
  const std::size_t I = config.intermediate_size;  // LFM2
  const float eps = config.norm_eps_pre;  // LFM2
  const std::uint32_t heads = config.num_attention_heads;  // LFM2
  const std::uint32_t kv_heads = config.num_key_value_heads;  // LFM2
  const std::uint32_t head_dim = config.head_dim;  // LFM2
  const float rope_theta = config.rope_theta;  // LFM2
  const std::uint32_t n_expert = config.expert_count;  // LFM2
  const std::uint32_t n_used = config.expert_used_count;  // LFM2
  const std::uint32_t expert_ff = config.expert_feed_forward_length;  // LFM2
  const std::size_t shexp_ff = config.expert_shared_feed_forward_length;
  const std::size_t weight_elems = FlintWeightScratchElems(config);  // LFM2
  const std::size_t plane = arena_.GetAttentionKvPlaneElements();  // LFM2
  auto* bf16 = static_cast<hip_bfloat16*>(arena_.d_scratch_bf16);  // LFM2
  const bool w8 =  // LFM2
      FlintUseW8A8ForChunk(batch) && !weights_.layers.empty() &&  // LFM2
      FlintAllProjectionsNative(weights_);  // LFM2
  if (w8) {  // LFM2
    const std::size_t q_projection = 2 * attn;  // LFM2
    const std::size_t ssm_qkv = config.SsmQkvSize();  // LFM2
    const std::size_t projection_width = std::max(q_projection, ssm_qkv);  // LFM2
    const std::size_t row = std::max<std::size_t>(  // LFM2
        {I, H, projection_width,  // LFM2
         ssm_qkv + config.ssm_inner_size +  // LFM2
             (2 * static_cast<std::size_t>(config.ssm_time_step_rank))});  // LFM2
    const std::size_t have =  // LFM2
        FlintArenaQ8ScratchBytes(arena_.GetMaxBatch(), row);  // LFM2
    const std::size_t need =  // LFM2
        QuantizedActivationBytes(arena_.GetMaxBatch(), I);  // LFM2
    if (need > have) {  // LFM2
      throw std::runtime_error("flint prefill q8 scratch is short");  // LFM2
    }  // LFM2
  }  // LFM2

  const std::size_t max_batch = arena_.GetMaxBatch();  // LFM2
  if (arena_.d_hidden == nullptr || arena_.d_normed == nullptr ||  // LFM2
      arena_.d_q == nullptr || arena_.d_k == nullptr ||  // LFM2
      arena_.d_v == nullptr || arena_.d_attn_out == nullptr ||  // LFM2
      arena_.d_ffn_gate == nullptr || arena_.d_ffn_up == nullptr ||  // LFM2
      arena_.d_ffn_act == nullptr || arena_.d_ffn_out == nullptr ||  // LFM2
      arena_.d_ssm_out == nullptr || arena_.d_prompt_tokens == nullptr ||  // LFM2
      arena_.d_logits == nullptr || arena_.d_alpha_buf == nullptr ||  // LFM2
      arena_.d_scratch_bf16 == nullptr ||  // LFM2
      arena_.d_weights_bf16 == nullptr ||  // LFM2
      arena_.d_kv_cache == nullptr) {
    throw std::runtime_error("flint prefill scratch is short");  // LFM2
  }  // LFM2
  if (max_batch * H < batch * H || max_batch * attn < batch * attn ||  // LFM2
      max_batch * kv < batch * kv || max_batch * I < batch * I) {  // LFM2
    throw std::runtime_error("flint prefill scratch is short");  // LFM2
  }  // LFM2
  if (config.is_moe || n_expert > 0) {  // LFM2
    if (arena_.d_moe_logits == nullptr || arena_.d_moe_ids == nullptr ||  // LFM2
        arena_.d_moe_weights == nullptr) {  // LFM2
      throw std::runtime_error("flint prefill moe scratch is short");  // LFM2
    }  // LFM2
    if (max_batch * static_cast<std::size_t>(n_expert) <  // LFM2
            batch * static_cast<std::size_t>(n_expert) ||  // LFM2
        max_batch * static_cast<std::size_t>(n_used) <  // LFM2
            batch * static_cast<std::size_t>(n_used)) {  // LFM2
      throw std::runtime_error("flint prefill moe scratch is short");  // LFM2
    }  // LFM2
  }  // LFM2

  const bool cohere = config.cohere2moe;
  // Only ordinary Flint has the audited shared-expert and router layout.
  const bool plain_flint =
      !cohere && !config.minicpm5 && !w8 &&
      batch >= static_cast<std::size_t>(MoeF16MinRows());
  // Every reader of a norm in this pass takes its F16 rows.
  const bool fused = plain_flint && FlintPfFuseEnabled() &&
                     !FlintMoeF16CheckOn() && QwenMoeRowTailFits(H) &&
                     std::ranges::all_of(
                         std::span(weights_.layers).first(config.num_layers),
                         [&](const models::QwenLayerWeights& w) {
    const auto f16 = [&](const models::QwenTensorRef& ref) {
      return FlintTrafficF16Projected(ref, batch);
    };
    if (!f16(w.attn_q) || !f16(w.attn_k) || !f16(w.attn_v)) {
      return false;
    }
    if (!w.is_moe) {
      return f16(w.ffn_gate) && f16(w.ffn_up);
    }
    return f16(w.ffn_gate_shexp) && f16(w.ffn_up_shexp) &&
           FlintRouterGemmEnabled() && FlintRouterF16PfEnabled() &&
           arena_.d_flint_router_f16 != nullptr &&
           arena_.hipblas_handle != nullptr && MoeF16ExpertsOn() &&
           IsRocmFp4(w.ffn_gate_exps.type) &&
           w.ffn_gate_exps.type == w.ffn_up_exps.type &&
           w.ffn_gate_exps.type == w.ffn_down_exps.type;
  });
  const bool traffic = plain_flint && (fused || FlintTrafficEnabled());
  if (traffic) {
    static const bool logged = [] {
      std::fprintf(stderr, "SUPERROC_FLINT_TRAFFIC 1 (FP16 prompt path)\n");
      return true;
    }();
    (void)logged;
  }
  // Stock-file experts: per-expert group scratch, allocated by the first layer
  // that needs it and owned until the prompt pass returns or throws.
  FlintCohereScratch cohere_idx;
  FlintCohereScratch cohere_wts;
  FlintCohereScratch cohere_gather;
  FlintCohereScratch cohere_down;
  int* d_cohere_idx = nullptr;
  float* d_cohere_wts = nullptr;
  float* d_cohere_gather = nullptr;
  float* d_cohere_down = nullptr;
  const auto prepare_group_scratch = [&] {
    if (d_cohere_down != nullptr)
      return;
    const std::size_t slots = batch * static_cast<std::size_t>(n_used);
    if (hipMalloc(&cohere_idx.p, slots * sizeof(int)) != hipSuccess ||
        hipMalloc(&cohere_wts.p, slots * sizeof(float)) != hipSuccess ||
        hipMalloc(&cohere_gather.p, batch * H * sizeof(float)) != hipSuccess ||
        hipMalloc(&cohere_down.p, batch * H * sizeof(float)) != hipSuccess) {
      throw std::runtime_error("flint prefill cohere scratch alloc failed");
    }
    d_cohere_idx = static_cast<int*>(cohere_idx.p);
    d_cohere_wts = static_cast<float*>(cohere_wts.p);
    d_cohere_gather = static_cast<float*>(cohere_gather.p);
    d_cohere_down = static_cast<float*>(cohere_down.p);
  };

  FlintCastOnceInvalidate(arena_);  // (chunks share arena pointers, new contents)
  // Pre-size the F16 activation scratch once at the arena's max batch, before
  // the first prefill. The grower hipFrees an in-flight buffer when a chunk
  // exceeds all previous maxima; the side stream reads the scratch while the
  // main thread frees it (page fault under load). Pre-sized, the grower never
  // fires again. The scratch is per session (an arena member), so this also
  // needs no cross-session coordination.
  {
    const std::size_t pre_max =
        static_cast<std::size_t>(arena_.GetMaxBatch());
    const std::size_t pre_k = std::max<std::size_t>(
        {H, attn, I, shexp_ff});  // (every batch*k request)
    (void)FlintF16DenseScratch(arena_, pre_max * pre_k);  // F8c (48 MB at 4096)
  }

  // LFM2: copy tokens to arena_.d_prompt_tokens. // LFM2
  std::vector<std::uint32_t> host_tokens(prompt_tokens.begin(),  // LFM2
                                         prompt_tokens.end());  // LFM2
  if (hipMemcpyAsync(arena_.d_prompt_tokens, host_tokens.data(),  // LFM2
                     batch * sizeof(std::uint32_t), hipMemcpyHostToDevice,  // LFM2
                     arena_.stream) != hipSuccess) {  // LFM2
    throw std::runtime_error("flint prefill token copy failed");  // LFM2
  }  // LFM2
  LaunchBatchedEmbeddingLookup(weights_.token_embd.data,  // LFM2
                               weights_.token_embd.type,  // LFM2
                               arena_.d_prompt_tokens, arena_.d_hidden, batch,  // LFM2
                               H, arena_.stream);  // LFM2
  FlintCheckGpu("flint prefill embedding failed");  // LFM2
  // LFM2: NO norm after the embedding. // LFM2

  // DSpark taps: [token][tap][hidden] rows for the drafter, laid out
  // exactly as the Qwen prefill capture the verifier primes from.
  const std::size_t target_layer_count =
      arena_.GetTargetLayerCapture().size();  // LFM2
  const std::size_t prompt_capture_offset = h_prompt_hidden_.size();  // LFM2
  if (capture_prompt_hidden_ && target_layer_count > 0) {  // LFM2
    h_prompt_hidden_.resize(prompt_capture_offset +
                            batch * target_layer_count * H);  // LFM2
  }  // LFM2
  // Rows before the drafter's first consumed row (absolute position
  // prompt_hidden_first_row_) are never read: copy only the rows after it.
  const std::size_t tap_skip = models::flint::FlintTapSkipRows(
      prompt_hidden_first_row_, start_pos, batch);

  // Fused: d_hidden += rows, with the norm that reads the sum as F16.
  const auto add_rows = [&](const float* rows, const float* norm, void* half) {
    QwenMoeRowTail tail;
    tail.hidden = arena_.d_hidden;
    tail.next_norm = norm;
    tail.next_half = half;
    tail.eps = eps;
    if (LaunchQwenMoeRowTail(rows, tail, static_cast<int>(batch),
                             static_cast<int>(H), arena_.stream) != 0) {
      throw std::runtime_error("flint prefill residual and norm failed");
    }
  };

  for (std::uint32_t l = 0; l < config.num_layers; ++l) {  // LFM2
    PrefillLayerCheckpoint(l);  // LFM2
    const auto& layer = weights_.layers[l];  // LFM2
    // TRAFFIC: the Flint q/k/v projections read fp32 d_normed through the
    // F16 cast (side overlap or the F16-dense FlintProject branch), never the
    // BF16 copy, so skip writing it. The W8A8 leg quantises from BF16.
    const bool traffic_attn_nobf16 =
        traffic &&
        FlintTrafficF16Projected(layer.attn_q, batch) &&
        FlintTrafficF16Projected(layer.attn_k, batch) &&
        FlintTrafficF16Projected(layer.attn_v, batch);
    void* attn_bf16 = traffic_attn_nobf16 ? nullptr : bf16;
    // Fused: the F16 rows of the attention norm come from the end of the layer
    // before, those of the second norm lie in d_normed, which holds no F32
    // rows then.
    void* attn_half =
        fused ? FlintF16DenseScratch(arena_, batch * H) : nullptr;
    void* const ffn_half = fused ? arena_.d_normed : nullptr;
    if (fused) {
      FlintCastOnceInvalidate(arena_);
    }
    if (!fused) {
      LaunchBatchedRMSNorm(arena_.d_hidden,  // LFM2
                           static_cast<const float*>(layer.attn_norm.data),  // LFM2
                           arena_.d_normed, attn_bf16, batch, H, eps,  // LFM2
                           arena_.stream);  // LFM2
      FlintCheckGpu("flint prefill attn norm failed");  // LFM2
    } else if (l == 0) {
      LaunchBatchedRMSNormFp16(arena_.d_hidden, nullptr,
                               static_cast<const float*>(layer.attn_norm.data),
                               nullptr, attn_half, batch, H, eps,
                               arena_.stream);
      FlintCheckGpu("flint prefill attn norm failed");
    }
    if (w8) {  // LFM2 (like Glimmer, no attn_gate)
      LaunchQuantizeActivationQ8_1(bf16, arena_.d_scratch_q8_act, batch, H,  // LFM2
                                   arena_.stream);  // LFM2
      FlintCheckGpu("flint prefill attn q8 failed");  // LFM2
      FlintProjectQ8(arena_, layer.attn_q, arena_.d_scratch_q8_act,  // LFM2
                    arena_.d_q, batch, attn, H);  // LFM2
      FlintProjectQ8(arena_, layer.attn_k, arena_.d_scratch_q8_act,  // LFM2
                    arena_.d_k, batch, kv, H);  // LFM2
      FlintProjectQ8(arena_, layer.attn_v, arena_.d_scratch_q8_act,  // LFM2
                    arena_.d_v, batch, kv, H);  // LFM2
      if (config.minicpm5) {  // (minicpm5_moe attention gate)
        FlintProjectQ8(arena_, layer.attn_gate, arena_.d_scratch_q8_act,
                      arena_.d_ssm_gate, batch, attn, H);
      }
    } else if (!cohere && FlintSideActive(arena_, batch) &&  // overlap k/v
               FlintF16RouteCapable(layer.attn_q.type) &&
               FlintF16RouteCapable(layer.attn_k.type) &&
               FlintF16RouteCapable(layer.attn_v.type)) {
      // Cast d_normed to F16 ONCE on the main stream; the side stream
      // runs k and v from that copy while the main stream runs q; the main
      // stream waits for k/v before the q/k norms. Same kernels, same
      // inputs, same outputs as the sequential leg.
      void* f16 = FlintF16DenseScratch(arena_, batch * H);
      if (!fused) {
        LaunchFloatToFp16(arena_.d_normed, f16, batch * H,
                          arena_.stream);
        FlintCheckGpu("flint prefill side cast failed");
      }
      hipStream_t side = FlintSideStream(arena_);
      FlintSideCheck(hipEventRecord(FlintSideEvent(arena_, 0), arena_.stream),
                     "flint prefill side record E0 failed");
      FlintSideCheck(hipStreamWaitEvent(side, FlintSideEvent(arena_, 0)),
                     "flint prefill side wait E0 failed");
      FlintGemmFromF16(layer.attn_k, f16, arena_.d_k, batch, kv, H,
                       side);
      FlintGemmFromF16(layer.attn_v, f16, arena_.d_v, batch, kv, H,
                       side);
      FlintSideCheck(hipEventRecord(FlintSideEvent(arena_, 1), side),
                     "flint prefill side record E1 failed");
      FlintGemmFromF16(layer.attn_q, f16, arena_.d_q, batch, attn, H,
                       arena_.stream);
      if (config.minicpm5) {  // (minicpm5_moe attention gate, same F16 input)
        FlintGemmFromF16(layer.attn_gate, f16, arena_.d_ssm_gate, batch, attn,
                         H, arena_.stream);
      }
      FlintSideCheck(hipStreamWaitEvent(arena_.stream, FlintSideEvent(arena_, 1)),
                     "flint prefill side wait E1 failed");
    } else if (fused) {
      FlintGemmFromF16(layer.attn_q, attn_half, arena_.d_q, batch, attn, H,
                       arena_.stream);
      FlintGemmFromF16(layer.attn_k, attn_half, arena_.d_k, batch, kv, H,
                       arena_.stream);
      FlintGemmFromF16(layer.attn_v, attn_half, arena_.d_v, batch, kv, H,
                       arena_.stream);
    } else {  // LFM2
      FlintProject(arena_, layer.attn_q, arena_.d_normed, bf16,  // LFM2
                  arena_.d_q, batch, attn, H, weight_elems);  // LFM2
      FlintProject(arena_, layer.attn_k, arena_.d_normed, bf16,  // LFM2
                  arena_.d_k, batch, kv, H, weight_elems);  // LFM2
      FlintProject(arena_, layer.attn_v, arena_.d_normed, bf16,  // LFM2
                  arena_.d_v, batch, kv, H, weight_elems);  // LFM2
      if (config.minicpm5) {  // (minicpm5_moe attention gate)
        FlintProject(arena_, layer.attn_gate, arena_.d_normed, bf16,
                    arena_.d_ssm_gate, batch, attn, H, weight_elems);
      }
    }  // LFM2
    // Decode steps read the half or int8 plane when their switch is on. So
    // every prompt route writes it, not only the WMMA route below, which reads
    // the half plane itself. K2 int8 takes precedence over KV16 for the
    // decode reader; both maintain the F16 plane.
    const bool prompt_kv8 = FlintKv8DecodeEnabled() &&
                            arena_.d_flint_kv8_values != nullptr &&
                            arena_.d_flint_kv8_scales != nullptr;
    const bool prompt_kv16 =
        arena_.d_glimmer_kv_f16 != nullptr &&
        (prompt_kv8 || FlintKv16DecodeEnabled() ||
         (cohere && Cohere2MoeKvF16Enabled()));
    // Fused: the norms, the rotation and the cache rows are one launch.
    const bool fused_qk =
        fused && FlintWarpNormEnabled() && head_dim == 128U &&
        layer.attn_q_norm.data != nullptr && layer.attn_k_norm.data != nullptr;
    // Flint mirrored ring: a ringed window layer stores at its slot range
    // with its own base pointers (the device slot word is only staged for
    // decode; prefill passes the host-computed slot).
    const auto cache = arena_.FlintRingCache(l, nullptr, nullptr);
    const std::uint32_t slot_start =
        cache.ring_rows != 0U ? arena_.FlintRingSlot(start_pos) : start_pos;
    // Mirrored ring: a later pass reads at most `window` rows before its own
    // start plus its own rows, and a refused draft steps back at most 64
    // rows, so this pass mirrors only its last window + 64 rows. Older rows'
    // mirrors no later pass reads. Decode, verify and restore keep 0.
    const std::uint32_t prompt_window = config.LayerSwaWindow(l);
    const std::uint32_t prompt_tail =
        std::min(static_cast<std::uint32_t>(batch), prompt_window + 64U);
    const std::uint32_t mirror_from =
        slot_start + static_cast<std::uint32_t>(batch) - prompt_tail;
    if (fused_qk) {
      FlintRequire(LaunchFlintPromptQkKv(
          arena_.d_q, arena_.d_k, arena_.d_v,
          static_cast<const float*>(layer.attn_q_norm.data),
          static_cast<const float*>(layer.attn_k_norm.data), cache.k,
          prompt_kv16 ? cache.f16 : nullptr, cache.plane, cache.layer,
          start_pos, static_cast<std::uint32_t>(batch), cache.max_context,
          heads, kv_heads, head_dim, config.LayerUsesRope(l), rope_theta, eps,
          arena_.stream, slot_start, cache.ring_rows, mirror_from));
    } else if (!config.minicpm5 && !cohere) {  // (no q/k norms there)
      if (FlintWarpNormEnabled() && batch >= 64) {
        LaunchBatchedPerHeadRMSNormWarp(
            arena_.d_q, static_cast<const float*>(layer.attn_q_norm.data),
            arena_.d_q, batch, heads, head_dim, eps, arena_.stream);
        LaunchBatchedPerHeadRMSNormWarp(
            arena_.d_k, static_cast<const float*>(layer.attn_k_norm.data),
            arena_.d_k, batch, kv_heads, head_dim, eps, arena_.stream);
      } else {
        LaunchBatchedPerHeadRMSNorm(  // LFM2
            arena_.d_q, static_cast<const float*>(layer.attn_q_norm.data),  // LFM2
            arena_.d_q, batch, heads, head_dim, eps, arena_.stream);  // LFM2
        LaunchBatchedPerHeadRMSNorm(  // LFM2
            arena_.d_k, static_cast<const float*>(layer.attn_k_norm.data),  // LFM2
            arena_.d_k, batch, kv_heads, head_dim, eps, arena_.stream);  // LFM2
      }
    }
    FlintCheckGpu("flint prefill qk norm failed");  // LFM2
    if (!fused_qk && config.LayerUsesRope(l)) {
      if (cohere) {
        // Adjacent-pair RoPE, the batched form of the one-token step's
        // LaunchRoPENorm (Flint's LaunchBatchedRoPE pairs half-split dims).
        LaunchBatchedRoPENorm(arena_.d_q, arena_.d_k, batch, heads, kv_heads,
                              head_dim, config.rotary_dim, start_pos,
                              rope_theta, arena_.stream);
      } else {
        LaunchBatchedRoPE(arena_.d_q, arena_.d_k, batch, heads, kv_heads,  // LFM2
                          head_dim, head_dim, start_pos, rope_theta,  // LFM2
                          arena_.stream, nullptr);  // LFM2 (NEOX, positions start_pos..)
      }
      FlintCheckGpu("flint prefill rope failed");  // LFM2
    }
    if (!fused_qk) {
      FlintRequire(LaunchGlimmerBatchedWriteKv(
          arena_.d_k, arena_.d_v, cache.k, cache.v, cache.layer, slot_start,
          static_cast<std::uint32_t>(batch), cache.max_context, kv_heads,
          head_dim, batch * kv, plane, arena_.stream, 0, cache.ring_rows));
    }
    if (prompt_kv8 || prompt_kv16) {
      // layer_base is cache.layer: 0 with the ring (per-layer base pointers),
      // l without it (whole-plane pointers, the layout of today).
      if (prompt_kv8) {
        FlintRequire(LaunchFlintKv8QuantRange(
            cache.k, cache.i8, cache.scales, /*layers=*/1, cache.max_context,
            kv_heads, head_dim, slot_start,
            slot_start + static_cast<std::uint32_t>(batch), arena_.stream,
            cache.layer, 0, cache.ring_rows, cache.plane, cache.scale_plane,
            mirror_from));
      }
      if (prompt_kv16 && !fused_qk) {
        FlintRequire(LaunchGlimmerCastKvFp16Range(
            cache.k, cache.f16, /*layers=*/1, cache.max_context, kv_heads,
            head_dim, slot_start,
            slot_start + static_cast<std::uint32_t>(batch), arena_.stream,
            cache.layer, 0, cache.ring_rows, cache.plane, mirror_from));
      }
    }
    bool wmma_ok = false;
    // Fused: the attention kernel stores the F16 rows its output product reads,
    // in the scratch the q/k/v products are done with.
    bool attn_out_half = false;
    void* k_f16 = cache.f16;
    void* v_f16 =
        k_f16 == nullptr ? nullptr
                         : static_cast<std::uint16_t*>(k_f16) + cache.plane;
    // minicpm5_moe: the WMMA kernel's folded-GQA shapes give wrong attention at
    // GQA group 16 (32 q / 2 kv heads: long prompts loop); it takes the fp32
    // kernel below until a group-16 shape is checked.
    if (FlintWmmaEnabled() && !config.minicpm5 && k_f16 != nullptr) {
      if (!prompt_kv16) {
        if (arena_.FlintRingHalf() != 0U) {
          FlintRequire(LaunchGlimmerCastKvFp16Range(
              cache.k, k_f16, /*layers=*/1, cache.max_context,
              config.num_key_value_heads, config.head_dim, slot_start,
              slot_start + static_cast<std::uint32_t>(batch), arena_.stream,
              cache.layer, 0, cache.ring_rows, cache.plane, mirror_from));
        } else {
          const std::size_t per_layer =
              static_cast<std::size_t>(arena_.GetMaxContext()) *
              config.num_key_value_heads * config.head_dim;
          const std::uint32_t plane_layers =
              per_layer == 0 ? 0U
                             : static_cast<std::uint32_t>(plane / per_layer);
          FlintRequire(LaunchGlimmerCastKvFp16(
              arena_.d_kv_cache, k_f16, /*layers=*/1, arena_.GetMaxContext(),
              config.num_key_value_heads, config.head_dim,
              static_cast<std::uint32_t>(end_pos), arena_.stream, l,
              plane_layers));
        }
      }
      const auto ws = arena_.GetScratchView(arena_.GetMaxBatch()).ffn;
      const std::uint32_t pf_window = config.LayerSwaWindow(l);
      if (batch >= 256 && ((pf_window == 0U && FlintPfAttnEnabled()) ||
                           (pf_window != 0U && FlintPfSwaEnabled()))) {
        // Same bytes as the shared kernel below (fast-edge arithmetic),
        // scheduled for this geometry; a refusal falls through to it.
        const bool half_out =
            fused && FlintTrafficF16Projected(layer.attn_output, batch);
        void* attn_rows = half_out ? attn_half : arena_.d_ssm_out;
        wmma_ok =
            LaunchFlintFullAttnPrefill(
                arena_.d_q, k_f16, v_f16, attn_rows, cache.layer, slot_start,
                static_cast<std::uint32_t>(batch), cache.max_context, heads,
                kv_heads, head_dim, pf_window,
                cohere ? nullptr
                       : static_cast<const float*>(layer.attn_sinks.data),
                arena_.stream, half_out)
                .ok;
        attn_out_half = wmma_ok && half_out;
      }
      if (!wmma_ok) {
        wmma_ok = LaunchQwenWmmaAttention(
            arena_.d_q, nullptr, nullptr, nullptr, nullptr, nullptr, k_f16,
            v_f16, arena_.d_ssm_out, cache.layer, slot_start, batch,
            cache.max_context, heads, kv_heads, head_dim, arena_.stream,
            nullptr, 0,
            /*skip_kv_write=*/true, ws.gate, ws.up, config.LayerSwaWindow(l),
            cohere ? nullptr
                   : static_cast<const float*>(layer.attn_sinks.data));
      }
      if (!wmma_ok) {
        static bool logged = false;
        if (!logged) {
          std::fprintf(stderr,
                       "flint prefill: WMMA attention unavailable, using "
                       "fp32\n");
          logged = true;
        }
      }
    }
    if (!wmma_ok) {
      FlintRequire(LaunchGlimmerPrefillAttention(
          arena_.d_q, nullptr, cache.k, cache.v, arena_.d_ssm_out,
          cache.layer, slot_start, static_cast<std::uint32_t>(batch),
          config.LayerSwaWindow(l), cache.max_context, heads, kv_heads,
          head_dim, batch * attn, 0, cache.plane, batch * attn, arena_.stream,
          (config.minicpm5 || cohere)  // (these families have no sinks)
              ? nullptr
              : static_cast<const float*>(layer.attn_sinks.data)));
    }
    if (config.minicpm5) {  // (gated attention: out *= sigmoid(gate))
      FlintRequire(LaunchSigmoidMulInPlace(arena_.d_ssm_out, arena_.d_ssm_gate,
                                          batch * attn, arena_.stream));
    }
    if (w8) {  // LFM2
      LaunchQuantizeActivationQ8_1FromFp32(  // LFM2
          arena_.d_ssm_out, arena_.d_scratch_q8_act, batch, attn,  // LFM2
          arena_.stream);  // LFM2
      FlintCheckGpu("flint prefill attn-out q8 failed");  // LFM2
      FlintProjectQ8(arena_, layer.attn_output, arena_.d_scratch_q8_act,  // LFM2
                    arena_.d_attn_out, batch, H, attn);  // LFM2
    } else if (attn_out_half) {
      FlintGemmFromF16(layer.attn_output, attn_half, arena_.d_attn_out, batch,
                       H, attn, arena_.stream);
    } else {  // LFM2
      // TRAFFIC: the attention-output projection reads fp32 d_ssm_out
      // through the F16 cast on its F16-dense branch, never this BF16 copy
      // (this leg is already non-W8A8), so skip writing it.
      const bool traffic_attnout_nobf16 =
          traffic && FlintTrafficF16Projected(layer.attn_output, batch);
      if (!traffic_attnout_nobf16) {
        LaunchFloatToBfloat16(arena_.d_ssm_out, bf16, batch * attn,  // LFM2
                              arena_.stream);  // LFM2
        FlintCheckGpu("flint prefill attn bf16 cast failed");  // LFM2
      }
      FlintProject(arena_, layer.attn_output, arena_.d_ssm_out, bf16,  // LFM2
                  arena_.d_attn_out, batch, H, attn, weight_elems);  // LFM2
    }  // LFM2
    if (fused) {
      add_rows(arena_.d_attn_out,
               static_cast<const float*>(layer.ffn_norm.data), ffn_half);
    } else if (!cohere) {
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_attn_out,  // LFM2
                               arena_.d_hidden, batch, H, arena_.stream);  // LFM2
      FlintCheckGpu("flint prefill attn residual failed");  // LFM2
      // TRAFFIC: gate/up read fp32 d_normed through the F16 cast (side
      // overlap or the F16-dense branch), never the BF16 copy, so skip
      // writing it. The W8A8 leg quantises from BF16; the down projection
      // keeps its BF16 temp (allow_f16=false) and is untouched.
      const models::QwenTensorRef& traffic_gate_w =
          layer.is_moe ? layer.ffn_gate_shexp : layer.ffn_gate;
      const models::QwenTensorRef& traffic_up_w =
          layer.is_moe ? layer.ffn_up_shexp : layer.ffn_up;
      const bool traffic_ffn_nobf16 =
          traffic &&
          FlintTrafficF16Projected(traffic_gate_w, batch) &&
          FlintTrafficF16Projected(traffic_up_w, batch);
      void* ffn_bf16 = traffic_ffn_nobf16 ? nullptr : bf16;
      LaunchBatchedRMSNorm(arena_.d_hidden,  // LFM2
                           static_cast<const float*>(layer.ffn_norm.data),  // LFM2
                           arena_.d_normed, ffn_bf16, batch, H, eps,  // LFM2
                           arena_.stream);  // LFM2
      FlintCheckGpu("flint prefill ffn norm failed");  // LFM2
    }
    const float* next_norm =
        l + 1 < config.num_layers
            ? static_cast<const float*>(weights_.layers[l + 1].attn_norm.data)
            : nullptr;
    // North Mini Code: the parallel block has no second norm; the FFN below
    // reads the attention norm output (d_normed) directly, and both branch
    // outputs are added to d_hidden after the FFN.
    if (!layer.is_moe) {  // LFM2 dense lead layer (Glimmer FFN verbatim)
      if (w8) {  // LFM2
        LaunchQuantizeActivationQ8_1(bf16, arena_.d_scratch_q8_act, batch, H,  // LFM2
                                     arena_.stream);  // LFM2
        FlintCheckGpu("flint prefill ffn q8 failed");  // LFM2
        if (layer.ffn_gate.type == layer.ffn_up.type) {  // LFM2
          LaunchBatchedDualQuantGEMMPreQuantized(  // LFM2
              layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,  // LFM2
              arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,  // LFM2
              batch, I, H, arena_.stream);  // LFM2
          FlintCheckGpu("flint prefill dual ffn gemm failed");  // LFM2
        } else {  // LFM2
          FlintProjectQ8(arena_, layer.ffn_gate, arena_.d_scratch_q8_act,  // LFM2
                        arena_.d_ffn_gate, batch, I, H);  // LFM2
          FlintProjectQ8(arena_, layer.ffn_up, arena_.d_scratch_q8_act,  // LFM2
                        arena_.d_ffn_up, batch, I, H);  // LFM2
        }  // LFM2
        LaunchBatchedFusedSwiGLUQuantizeQ8_1(  // LFM2
            arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act,  // LFM2
            batch, I, arena_.stream);  // LFM2
        FlintCheckGpu("flint prefill swiglu q8 failed");  // LFM2
        FlintProjectQ8(arena_, layer.ffn_down, arena_.d_scratch_q8_act,  // LFM2
                      arena_.d_ffn_out, batch, H, I);  // LFM2
      } else {  // LFM2
        if (cohere) {
          // The attention output projection wrote batch * attn BF16 values
          // into bf16. The F16-dense route casts d_normed itself; the BF16
          // projections read bf16, so restore the attention-norm output.
          const bool gate_f16 =
              FlintF16DensePass(batch) &&
              FlintF16RouteCapable(layer.ffn_gate.type);
          const bool up_f16 =
              FlintF16DensePass(batch) &&
              FlintF16RouteCapable(layer.ffn_up.type);
          if (!gate_f16 || !up_f16) {
            LaunchFloatToBfloat16(arena_.d_normed, bf16, batch * H,
                                  arena_.stream);
            FlintCheckGpu("flint prefill cohere dense cast failed");
          }
        }
        if (fused) {
          FlintGemmFromF16(layer.ffn_gate, ffn_half, arena_.d_ffn_gate, batch,
                           I, H, arena_.stream);
          FlintGemmFromF16(layer.ffn_up, ffn_half, arena_.d_ffn_up, batch, I,
                           H, arena_.stream);
        } else {
          FlintProject(arena_, layer.ffn_gate, arena_.d_normed, bf16,  // LFM2
                      arena_.d_ffn_gate, batch, I, H, weight_elems);  // LFM2
          FlintProject(arena_, layer.ffn_up, arena_.d_normed, bf16,  // LFM2
                      arena_.d_ffn_up, batch, I, H, weight_elems);  // LFM2
        }
        LaunchBatchedSwiGLUActivation(  // LFM2
            arena_.d_ffn_gate, arena_.d_ffn_up,  // LFM2
            fused ? nullptr : arena_.d_ffn_act,  // (the down reads bf16)
            batch == 1 ? nullptr : static_cast<void*>(bf16),  // LFM2
            batch * I, arena_.stream);  // LFM2
        FlintCheckGpu("flint prefill swiglu failed");  // LFM2
        FlintProject(arena_, layer.ffn_down, arena_.d_ffn_act, bf16,  // LFM2
                    arena_.d_ffn_out, batch, H, I, weight_elems,
                    false);  // (DOWN stays on today's path)
      }  // LFM2
    } else if (cohere) {  // North Mini Code MoE layer (no shared expert)
      const void* gate_f16_n =
          arena_.d_flint_router_f16 != nullptr
              ? static_cast<const void*>(
                    static_cast<const char*>(arena_.d_flint_router_f16) +
                    static_cast<std::size_t>(l) * n_expert * H * 2U)
              : nullptr;
      if (gate_f16_n == nullptr) {
        throw std::runtime_error(
            "cohere2moe prefill requires the F16 router copy");
      }
      if (arena_.hipblas_handle != nullptr && batch >= 64) {
        // Router logits for the whole chunk in one GEMM (the F32 gate
        // matrix read once), then the family's batched pick.
        LaunchHipblasGEMM(arena_.hipblas_handle, layer.ffn_gate_inp.data,
                          false, arena_.d_normed, arena_.d_moe_logits, batch,
                          n_expert, H, nullptr, arena_.stream);
        FlintCheckGpu("flint prefill cohere router gemm failed");
        FlintRequire(LaunchCohere2MoePickBatch(
            arena_.d_moe_logits, n_expert, static_cast<std::uint32_t>(batch),
            n_used, arena_.d_moe_ids, arena_.d_moe_weights, arena_.stream));
      } else {
        for (std::size_t off = 0; off < batch;) {
          const std::size_t rows_sub =
              models::flint::NorthRowsSubChunk(batch - off);
          FlintRequire(LaunchCohere2MoeRouterF16Rows(
              arena_.d_normed + off * H, gate_f16_n,
              static_cast<std::uint32_t>(H), n_expert, n_used,
              static_cast<std::uint32_t>(rows_sub),
              arena_.d_moe_logits + off * n_expert,
              arena_.d_moe_ids + off * n_used,
              arena_.d_moe_weights + off * n_used, arena_.stream));
          off += rows_sub;
        }
      }
      const bool fp4_separate =
          !layer.ffn_gate_exps.empty() && IsRocmFp4(layer.ffn_gate_exps.type) &&
          IsRocmFp4(layer.ffn_up_exps.type) &&
          IsRocmFp4(layer.ffn_down_exps.type) &&
          layer.ffn_gate_exps.type == layer.ffn_up_exps.type &&
          layer.ffn_gate_exps.type == layer.ffn_down_exps.type;
      bool experts_done = false;
      int grouped_rc = 0;
      if (fp4_separate) {
        // Half-precision activations for the routed experts are this
        // family's default: faster than the 8-bit grouped route and level
        // with the rows pass on perplexity. SUPERROC_MOE_F16_EXPERTS=0
        // selects the grouped route.
        const char* f16_env = std::getenv("SUPERROC_MOE_F16_EXPERTS");
        const bool f16_experts = f16_env == nullptr || f16_env[0] != '0';
        if (f16_experts) {
          const int f16_rc = LaunchQwenMoeRoutedF16(
              static_cast<int>(layer.ffn_gate_exps.type),
              layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
              layer.ffn_down_exps.data, arena_.d_normed, arena_.d_moe_ids,
              arena_.d_moe_weights, static_cast<int>(batch),
              static_cast<int>(n_used), static_cast<int>(n_expert),
              static_cast<int>(H), static_cast<int>(expert_ff),
              arena_.d_ffn_out, arena_.stream);
          if (f16_rc == 0) {
            experts_done = true;
          } else if (f16_rc != 1) {
            throw QwenMoePassError("flint F16 routed experts failed", f16_rc);
          }
        }
        if (!experts_done &&
            (grouped_rc = LaunchKatMoeRoutedGrouped(
                static_cast<int>(layer.ffn_gate_exps.type),
                layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                layer.ffn_down_exps.data, arena_.d_normed, arena_.d_moe_ids,
                arena_.d_moe_weights, static_cast<int>(batch),
                static_cast<int>(n_used), static_cast<int>(n_expert),
                static_cast<int>(H), static_cast<int>(expert_ff),
                arena_.d_ffn_out, arena_.stream)) != 0) {
          throw QwenMoePassError("flint grouped prefill experts failed", grouped_rc);
        }
        experts_done = true;
      }
      if (!experts_done) {
        // Stock file: group the chunk's slots by expert on the host, then
        // one GEMM group per expert over its gathered rows.
        std::vector<std::int32_t> h_ids(
            batch * static_cast<std::size_t>(n_used));
        std::vector<float> h_weights(
            batch * static_cast<std::size_t>(n_used));
        HIP_CHECK(hipMemcpyAsync(
            h_ids.data(), arena_.d_moe_ids,
            h_ids.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost,
            arena_.stream));
        HIP_CHECK(hipMemcpyAsync(
            h_weights.data(), arena_.d_moe_weights,
            h_weights.size() * sizeof(float), hipMemcpyDeviceToHost,
            arena_.stream));
        HIP_CHECK(hipStreamSynchronize(arena_.stream));
        HIP_CHECK(hipMemsetAsync(arena_.d_ffn_out, 0,
                                 batch * H * sizeof(float), arena_.stream));
        // One permuted copy for the whole layer: slots grouped by expert,
        // in token order inside each group. Per-expert launches then only
        // offset into these buffers (no host copies inside the loop).
        std::vector<std::int32_t> all_idx;
        std::vector<float> all_wts;
        std::vector<std::size_t> expert_off(n_expert + 1, 0);
        all_idx.reserve(batch * static_cast<std::size_t>(n_used));
        all_wts.reserve(batch * static_cast<std::size_t>(n_used));
        for (std::uint32_t e = 0; e < n_expert; ++e) {
          expert_off[e] = all_idx.size();
          for (std::size_t t = 0; t < batch; ++t) {
            for (std::uint32_t j = 0; j < n_used; ++j) {
              if (h_ids[t * n_used + j] == static_cast<std::int32_t>(e)) {
                all_idx.push_back(static_cast<std::int32_t>(t));
                all_wts.push_back(h_weights[t * n_used + j]);
              }
            }
          }
        }
        expert_off[n_expert] = all_idx.size();
        if (!all_idx.empty()) {
          prepare_group_scratch();
          HIP_CHECK(hipMemcpyAsync(d_cohere_idx, all_idx.data(),
                                   all_idx.size() * sizeof(std::int32_t),
                                   hipMemcpyHostToDevice, arena_.stream));
          HIP_CHECK(hipMemcpyAsync(d_cohere_wts, all_wts.data(),
                                   all_wts.size() * sizeof(float),
                                   hipMemcpyHostToDevice, arena_.stream));
          // The vectors above end with this block; the copies must not.
          HIP_CHECK(hipStreamSynchronize(arena_.stream));
        }
        for (std::uint32_t e = 0; !experts_done && e < n_expert; ++e) {
          const std::size_t group_off = expert_off[e];
          const std::size_t count = expert_off[e + 1] - group_off;
          if (count == 0) {
            continue;
          }
          int* d_group_idx = d_cohere_idx + group_off;
          float* d_group_wts = d_cohere_wts + group_off;
          const std::size_t elems = count * H;
          FlintCohereGatherKernel<<<
              static_cast<unsigned>((elems + 255) / 256), 256, 0,
              arena_.stream>>>(arena_.d_normed, d_group_idx, d_cohere_gather,
                               static_cast<std::uint32_t>(count),
                               static_cast<std::uint32_t>(H));
          FlintCheckGpu("flint prefill cohere gather failed");
          const void* gate_ptr = nullptr;
          const void* up_ptr = nullptr;
          const void* down_ptr = nullptr;
          core::GgmlType gate_type = layer.ffn_gate_exps.type;
          core::GgmlType up_type = layer.ffn_up_exps.type;
          if (!layer.ffn_gate_exps.empty()) {
            const std::size_t expert_bytes = superroc::quant::EncodedSizeBytes(
                layer.ffn_gate_exps.type,
                static_cast<std::size_t>(H) * expert_ff);
            gate_ptr = static_cast<const std::uint8_t*>(
                           layer.ffn_gate_exps.data) +
                       e * expert_bytes;
            up_ptr = static_cast<const std::uint8_t*>(
                         layer.ffn_up_exps.data) +
                     e * expert_bytes;
          } else {
            const std::size_t half_bytes = superroc::quant::EncodedSizeBytes(
                layer.ffn_gate_up_exps.type,
                static_cast<std::size_t>(H) * expert_ff);
            const auto* base = static_cast<const std::uint8_t*>(
                layer.ffn_gate_up_exps.data);
            gate_ptr = base + e * half_bytes * 2U;
            up_ptr = base + e * half_bytes * 2U + half_bytes;
            gate_type = layer.ffn_gate_up_exps.type;
            up_type = layer.ffn_gate_up_exps.type;
          }
          const std::size_t down_bytes = superroc::quant::EncodedSizeBytes(
              layer.ffn_down_exps.type,
              static_cast<std::size_t>(expert_ff) * H);
          down_ptr = static_cast<const std::uint8_t*>(
                         layer.ffn_down_exps.data) +
                     e * down_bytes;
          models::QwenTensorRef gate_ref;
          gate_ref.data = gate_ptr;
          gate_ref.type = gate_type;
          gate_ref.num_elements = static_cast<std::size_t>(H) * expert_ff;
          models::QwenTensorRef up_ref;
          up_ref.data = up_ptr;
          up_ref.type = up_type;
          up_ref.num_elements = static_cast<std::size_t>(H) * expert_ff;
          models::QwenTensorRef down_ref;
          down_ref.data = down_ptr;
          down_ref.type = layer.ffn_down_exps.type;
          down_ref.num_elements = static_cast<std::size_t>(expert_ff) * H;
          LaunchFloatToBfloat16(d_cohere_gather, bf16, count * H,
                                arena_.stream);
          FlintCheckGpu("flint prefill cohere gather cast failed");
          FlintProject(arena_, gate_ref, d_cohere_gather, bf16,
                       arena_.d_ffn_gate, count, expert_ff, H, weight_elems);
          FlintProject(arena_, up_ref, d_cohere_gather, bf16,
                       arena_.d_ffn_up, count, expert_ff, H, weight_elems);
          LaunchBatchedSwiGLUActivation(
              arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_ffn_act,
              count == 1 ? nullptr : static_cast<void*>(bf16),
              count * expert_ff, arena_.stream);
          FlintCheckGpu("flint prefill cohere swiglu failed");
          FlintProject(arena_, down_ref, arena_.d_ffn_act, bf16, d_cohere_down,
                       count, H, expert_ff, weight_elems);
          FlintCohereScatterAddKernel<<<
              static_cast<unsigned>((elems + 255) / 256), 256, 0,
              arena_.stream>>>(d_cohere_down, d_group_idx, d_group_wts,
                               arena_.d_ffn_out,
                               static_cast<std::uint32_t>(count),
                               static_cast<std::uint32_t>(H));
          FlintCheckGpu("flint prefill cohere scatter failed");
        }
      }
    } else {  // LFM2 MoE layer
      if (w8) {
        LaunchQuantizeActivationQ8_1(bf16, arena_.d_scratch_q8_act, batch, H,
                                     arena_.stream);
        FlintCheckGpu("flint prefill shexp q8 failed");
        if (layer.ffn_gate_shexp.type == layer.ffn_up_shexp.type) {
          LaunchBatchedDualQuantGEMMPreQuantized(
              layer.ffn_gate_shexp.type, layer.ffn_gate_shexp.data,
              layer.ffn_up_shexp.data, arena_.d_scratch_q8_act,
              arena_.d_ffn_gate, arena_.d_ffn_up, batch, shexp_ff, H,
              arena_.stream);
          FlintCheckGpu("flint prefill dual shexp gemm failed");
        } else {
          FlintProjectQ8(arena_, layer.ffn_gate_shexp, arena_.d_scratch_q8_act,
                        arena_.d_ffn_gate, batch, shexp_ff, H);
          FlintProjectQ8(arena_, layer.ffn_up_shexp, arena_.d_scratch_q8_act,
                        arena_.d_ffn_up, batch, shexp_ff, H);
        }
        LaunchBatchedFusedSwiGLUQuantizeQ8_1(
            arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act, batch,
            shexp_ff, arena_.stream);
        FlintCheckGpu("flint prefill shexp swiglu q8 failed");
        FlintProjectQ8(arena_, layer.ffn_down_shexp, arena_.d_scratch_q8_act,
                      arena_.d_attn_out, batch, H, shexp_ff);
      } else {
        if (fused) {
          FlintGemmFromF16(layer.ffn_gate_shexp, ffn_half, arena_.d_ffn_gate,
                           batch, shexp_ff, H, arena_.stream);
          FlintGemmFromF16(layer.ffn_up_shexp, ffn_half, arena_.d_ffn_up,
                           batch, shexp_ff, H, arena_.stream);
        } else {
          FlintProject(arena_, layer.ffn_gate_shexp, arena_.d_normed, bf16,
                      arena_.d_ffn_gate, batch, shexp_ff, H, weight_elems);
          FlintProject(arena_, layer.ffn_up_shexp, arena_.d_normed, bf16,
                      arena_.d_ffn_up, batch, shexp_ff, H, weight_elems);
        }
        LaunchBatchedSwiGLUActivation(
            arena_.d_ffn_gate, arena_.d_ffn_up,
            fused ? nullptr : arena_.d_ffn_act,  // (the down reads bf16)
            batch == 1 ? nullptr : static_cast<void*>(bf16), batch * shexp_ff,
            arena_.stream);
        FlintCheckGpu("flint prefill shexp swiglu failed");
        FlintProject(arena_, layer.ffn_down_shexp, arena_.d_ffn_act, bf16,
                    arena_.d_attn_out, batch, H, shexp_ff, weight_elems,
                    false);  // (DOWN stays on today's path)
      }
      // The fused pass left the normed rows in F16; LaunchLfm2MoeRouteBatch
      // reads F32 rows.
      const bool own_router =
          FlintRouterOwnEnabled() && FlintRouterGemmEnabled() &&
          FlintRouterF16PfEnabled() &&
          arena_.d_flint_router_f16 != nullptr && n_expert != 0 &&
          (H % 32U) == 0;
      if (own_router ||
          (FlintRouterGemmEnabled() && (fused || batch >= 64) &&
           arena_.hipblas_handle != nullptr)) {
        const char* router_f16_layer = nullptr;
        if (FlintRouterF16PfEnabled() &&
            arena_.d_flint_router_f16 != nullptr) {
          router_f16_layer =
              static_cast<const char*>(arena_.d_flint_router_f16) +
              static_cast<std::size_t>(l) * n_expert * H * 2U;
        }
        if (router_f16_layer != nullptr) {
          // Same (T, N) geometry as today's F32 call below: A is
          // [n_expert][H] half, X is [batch][H] half, Y is row-major
          // [batch][n_expert] F32; only the accumulation differs.
          void* x_f16 =
              fused ? ffn_half : FlintF16DenseScratch(arena_, batch * H);
          // TRAFFIC: the shared-expert gate/up just cast this exact source
          // into this exact scratch on this stream (same batch and H, so no
          // regrow; the swiglu and the shared down between them touch only
          // d_ffn_act, the BF16 scratch and d_weights_bf16, and d_normed is
          // not rewritten), so the bytes are already here: skip the second
          // cast. The W8A8 leg never casts here: excluded.
          const bool traffic_router_reuse =
              traffic &&
              FlintTrafficF16Projected(layer.ffn_gate_shexp, batch) &&
              FlintTrafficF16Projected(layer.ffn_up_shexp, batch);
          if (!fused && !traffic_router_reuse) {
            LaunchFloatToFp16(arena_.d_normed, x_f16, batch * H,
                              arena_.stream);
            FlintCheckGpu("flint prefill router f16 cast failed");
          }
          bool ran = false;
          if (FlintRouterOwnEnabled()) {
            ran = ::superroc::models::qwen38_flash_next::rocm::
                UnquantizedF16Gemm(
                    router_f16_layer,
                    static_cast<const __half*>(x_f16),
                    arena_.d_moe_logits, batch, n_expert, H,
                    arena_.stream);
          }
          if (!ran) {
            if (arena_.hipblas_handle == nullptr) {
              throw std::runtime_error(
                  "flint prefill router gemm failed");
            }
            const float one = 1.0F;
            const float zero = 0.0F;
            HIPBLAS_CHECK(hipblasSetStream(arena_.hipblas_handle,
                                           arena_.stream));
            HIPBLAS_CHECK(hipblasGemmEx(
                arena_.hipblas_handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
                static_cast<int>(n_expert), static_cast<int>(batch),
                static_cast<int>(H), &one, router_f16_layer, HIP_R_16F,
                static_cast<int>(H), x_f16, HIP_R_16F,
                static_cast<int>(H), &zero, arena_.d_moe_logits,
                HIP_R_32F, static_cast<int>(n_expert),
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
          }
          FlintCastOnceInvalidate(arena_);  // (scratch holds the router cast now)
        } else {
          LaunchHipblasGEMM(arena_.hipblas_handle, layer.ffn_gate_inp.data,
                            false, arena_.d_normed, arena_.d_moe_logits, batch,
                            n_expert, H, nullptr, arena_.stream);
        }
        FlintCheckGpu("flint prefill router gemm failed");
        FlintRequire(LaunchLfm2MoePickBatch(
            arena_.d_moe_logits,
            static_cast<const float*>(layer.exp_probs_b.data), n_expert,
            static_cast<std::uint32_t>(batch), n_used, arena_.d_moe_ids,
            arena_.d_moe_weights, arena_.stream));
      } else {
        FlintRequire(LaunchLfm2MoeRouteBatch(  // LFM2
            arena_.d_normed,  // LFM2
            static_cast<const float*>(layer.ffn_gate_inp.data),  // LFM2
            static_cast<const float*>(layer.exp_probs_b.data),  // LFM2
            static_cast<std::uint32_t>(H), n_expert,  // LFM2
            static_cast<std::uint32_t>(batch), n_used, arena_.d_moe_logits,  // LFM2
            arena_.d_moe_ids, arena_.d_moe_weights, arena_.stream));  // LFM2
      }
      if (config.minicpm5) {  // (routed weights scaled by expert_weights_scale)
        FlintRequire(LaunchScaleInPlace(arena_.d_moe_weights,
                                       config.expert_weights_scale,
                                       batch * static_cast<std::size_t>(n_used),
                                       arena_.stream));
      }
      const bool flint_stock =
          !IsRocmFp4(layer.ffn_gate_exps.type) ||
          !IsRocmFp4(layer.ffn_up_exps.type) ||
          !IsRocmFp4(layer.ffn_down_exps.type);
      bool expert_y_written = false;
      bool grouped_ran = false;
      int grouped_rc = 0;
      QwenMoeRowTail tail;
      if (fused) {
        tail.x_half = ffn_half;
        tail.shared = arena_.d_attn_out;
        tail.hidden = arena_.d_hidden;
        tail.next_norm = next_norm;
        tail.next_half = attn_half;
        tail.eps = eps;
        const int rc = LaunchQwenMoeRoutedF16(
            static_cast<int>(layer.ffn_gate_exps.type),
            layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
            layer.ffn_down_exps.data, nullptr, arena_.d_moe_ids,
            arena_.d_moe_weights, static_cast<int>(batch),
            static_cast<int>(n_used), static_cast<int>(n_expert),
            static_cast<int>(H), static_cast<int>(expert_ff), nullptr,
            arena_.stream, &tail);
        if (rc == 1) {
          // Not taken, or tokens past the largest shift: the residual rows
          // still to do are as the second norm left them.
          LaunchBatchedRMSNorm(arena_.d_hidden,
                               static_cast<const float*>(layer.ffn_norm.data),
                               arena_.d_normed, nullptr, batch, H, eps,
                               arena_.stream);
          if ((grouped_rc = LaunchKatMoeRoutedGrouped(
                  static_cast<int>(layer.ffn_gate_exps.type),
                  layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                  layer.ffn_down_exps.data, arena_.d_normed, arena_.d_moe_ids,
                  arena_.d_moe_weights, static_cast<int>(batch),
                  static_cast<int>(n_used), static_cast<int>(n_expert),
                  static_cast<int>(H), static_cast<int>(expert_ff),
                  arena_.d_ffn_out, arena_.stream)) != 0 ||
              LaunchQwenMoeRowTail(arena_.d_ffn_out, tail,
                                   static_cast<int>(batch),
                                   static_cast<int>(H), arena_.stream) != 0) {
            throw QwenMoePassError("flint grouped prefill experts failed", grouped_rc);
          }
        } else if (rc != 0) {
          throw QwenMoePassError("flint F16 routed experts failed", rc);
        }
        expert_y_written = true;
      } else if (flint_stock) {
        const bool stock_helper_served =
            layer.ffn_gate_exps.type == layer.ffn_up_exps.type &&
            quant::StockExpertsTypeServed(layer.ffn_gate_exps.type, expert_ff,
                                          H) &&
            quant::StockExpertsTypeServed(layer.ffn_up_exps.type, expert_ff,
                                          H) &&
            quant::StockExpertsTypeServed(layer.ffn_down_exps.type, H,
                                          expert_ff);
        if (stock_helper_served) {
          std::string stock_error;
          if (!quant::StockExpertsEnsure(
                  &arena_.stock_experts, arena_.GetMaxBatch(), n_used,
                  n_expert, static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(expert_ff),
                  static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(expert_ff),
                  quant::StockActivation::kSwiGlu, arena_.stream,
                  &stock_error)) {
            throw std::runtime_error("flint stock experts failed: " +
                                     stock_error);
          }
          quant::StockExpertsRunArgs stock_args;
          stock_args.up.data = layer.ffn_up_exps.data;
          stock_args.up.type = layer.ffn_up_exps.type;
          stock_args.up.rows = expert_ff;
          stock_args.up.cols = H;
          stock_args.gate.data = layer.ffn_gate_exps.data;
          stock_args.gate.type = layer.ffn_gate_exps.type;
          stock_args.gate.rows = expert_ff;
          stock_args.gate.cols = H;
          stock_args.down.data = layer.ffn_down_exps.data;
          stock_args.down.type = layer.ffn_down_exps.type;
          stock_args.down.rows = H;
          stock_args.down.cols = expert_ff;
          stock_args.ids_device = arena_.d_moe_ids;
          stock_args.weights_device = arena_.d_moe_weights;
          stock_args.rows_device = arena_.d_normed;
          stock_args.rows = static_cast<std::uint32_t>(batch);
          stock_args.slots = n_used;
          stock_args.n_experts = n_expert;
          stock_args.out_device = arena_.d_ffn_out;
          stock_args.activation = quant::StockActivation::kSwiGlu;
          stock_args.stream = arena_.stream;
          if (!quant::StockExpertsRun(&arena_.stock_experts, stock_args,
                                      &stock_error)) {
            throw std::runtime_error("flint stock experts failed: " +
                                     stock_error);
          }
          expert_y_written = true;
        } else {
        std::vector<std::int32_t> h_ids(batch * n_used);
        std::vector<float> h_weights(batch * n_used);
        HIP_CHECK(hipMemcpyAsync(h_ids.data(), arena_.d_moe_ids,
                                 h_ids.size() * sizeof(std::int32_t),
                                 hipMemcpyDeviceToHost, arena_.stream));
        HIP_CHECK(hipMemcpyAsync(h_weights.data(), arena_.d_moe_weights,
                                 h_weights.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, arena_.stream));
        HIP_CHECK(hipStreamSynchronize(arena_.stream));
        HIP_CHECK(hipMemsetAsync(arena_.d_ffn_out, 0,
                                 batch * H * sizeof(float), arena_.stream));
        std::vector<std::int32_t> all_idx;
        std::vector<float> all_wts;
        std::vector<std::size_t> expert_off(n_expert + 1, 0);
        all_idx.reserve(batch * n_used);
        all_wts.reserve(batch * n_used);
        for (std::uint32_t e = 0; e < n_expert; ++e) {
          expert_off[e] = all_idx.size();
          for (std::size_t t = 0; t < batch; ++t) {
            for (std::uint32_t j = 0; j < n_used; ++j) {
              if (h_ids[t * n_used + j] == static_cast<std::int32_t>(e)) {
                all_idx.push_back(static_cast<std::int32_t>(t));
                all_wts.push_back(h_weights[t * n_used + j]);
              }
            }
          }
        }
        expert_off[n_expert] = all_idx.size();
        if (!all_idx.empty()) {
          prepare_group_scratch();
          HIP_CHECK(hipMemcpyAsync(d_cohere_idx, all_idx.data(),
                                   all_idx.size() * sizeof(std::int32_t),
                                   hipMemcpyHostToDevice, arena_.stream));
          HIP_CHECK(hipMemcpyAsync(d_cohere_wts, all_wts.data(),
                                   all_wts.size() * sizeof(float),
                                   hipMemcpyHostToDevice, arena_.stream));
          // The vectors above end with this block; the copies must not.
          HIP_CHECK(hipStreamSynchronize(arena_.stream));
        }
        for (std::uint32_t e = 0; e < n_expert; ++e) {
          const std::size_t group_off = expert_off[e];
          const std::size_t count = expert_off[e + 1] - group_off;
          if (count == 0) {
            continue;
          }
          int* d_group_idx = d_cohere_idx + group_off;
          float* d_group_wts = d_cohere_wts + group_off;
          const std::size_t elems = count * H;
          FlintCohereGatherKernel<<<
              static_cast<unsigned>((elems + 255) / 256), 256, 0,
              arena_.stream>>>(arena_.d_normed, d_group_idx, d_cohere_gather,
                               static_cast<std::uint32_t>(count),
                               static_cast<std::uint32_t>(H));
          FlintCheckGpu("flint prefill stock gather failed");
          const std::size_t gate_bytes = superroc::quant::EncodedSizeBytes(
              layer.ffn_gate_exps.type, H * expert_ff);
          const std::size_t down_bytes = superroc::quant::EncodedSizeBytes(
              layer.ffn_down_exps.type,
              static_cast<std::size_t>(expert_ff) * H);
          const void* gate_ptr =
              static_cast<const std::uint8_t*>(layer.ffn_gate_exps.data) +
              e * gate_bytes;
          const void* up_ptr =
              static_cast<const std::uint8_t*>(layer.ffn_up_exps.data) +
              e * gate_bytes;
          const void* down_ptr =
              static_cast<const std::uint8_t*>(layer.ffn_down_exps.data) +
              e * down_bytes;
          models::QwenTensorRef gate_ref;
          gate_ref.data = gate_ptr;
          gate_ref.type = layer.ffn_gate_exps.type;
          gate_ref.num_elements = H * expert_ff;
          models::QwenTensorRef up_ref;
          up_ref.data = up_ptr;
          up_ref.type = layer.ffn_up_exps.type;
          up_ref.num_elements = H * expert_ff;
          models::QwenTensorRef down_ref;
          down_ref.data = down_ptr;
          down_ref.type = layer.ffn_down_exps.type;
          down_ref.num_elements = static_cast<std::size_t>(expert_ff) * H;
          LaunchFloatToBfloat16(d_cohere_gather, bf16, count * H,
                                arena_.stream);
          FlintCheckGpu("flint prefill stock gather cast failed");
          FlintProject(arena_, gate_ref, d_cohere_gather, bf16,
                       arena_.d_ffn_gate, count, expert_ff, H, weight_elems);
          FlintProject(arena_, up_ref, d_cohere_gather, bf16,
                       arena_.d_ffn_up, count, expert_ff, H, weight_elems);
          LaunchBatchedSwiGLUActivation(
              arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_ffn_act,
              count == 1 ? nullptr : static_cast<void*>(bf16),
              count * expert_ff, arena_.stream);
          FlintCheckGpu("flint prefill stock swiglu failed");
          FlintProject(arena_, down_ref, arena_.d_ffn_act, bf16, d_cohere_down,
                       count, H, expert_ff, weight_elems);
          FlintCohereScatterAddKernel<<<
              static_cast<unsigned>((elems + 255) / 256), 256, 0,
              arena_.stream>>>(d_cohere_down, d_group_idx, d_group_wts,
                               arena_.d_ffn_out,
                               static_cast<std::uint32_t>(count),
                               static_cast<std::uint32_t>(H));
          FlintCheckGpu("flint prefill stock scatter failed");
        }
        expert_y_written = true;
        }
      } else {
      if (MoeF16ExpertsOn() &&
          layer.ffn_gate_exps.type == layer.ffn_up_exps.type &&
          layer.ffn_gate_exps.type == layer.ffn_down_exps.type) {
        const int f16_rc = LaunchQwenMoeRoutedF16(
            static_cast<int>(layer.ffn_gate_exps.type),
            layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
            layer.ffn_down_exps.data, arena_.d_normed, arena_.d_moe_ids,
            arena_.d_moe_weights, static_cast<int>(batch),
            static_cast<int>(n_used), static_cast<int>(n_expert),
            static_cast<int>(H), static_cast<int>(expert_ff),
            arena_.d_ffn_out, arena_.stream);
        if (f16_rc == 0) {
          expert_y_written = true;
        } else if (f16_rc != 1) {
          throw QwenMoePassError("flint F16 routed experts failed", f16_rc);
        }
      }
      if (!expert_y_written &&
          (grouped_rc = LaunchKatMoeRoutedGrouped(
              static_cast<int>(layer.ffn_gate_exps.type),
              layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
              layer.ffn_down_exps.data, arena_.d_normed, arena_.d_moe_ids,
              arena_.d_moe_weights, static_cast<int>(batch),
              static_cast<int>(n_used), static_cast<int>(n_expert),
              static_cast<int>(H), static_cast<int>(expert_ff),
              arena_.d_ffn_out, arena_.stream)) != 0) {
        throw QwenMoePassError("flint grouped prefill experts failed", grouped_rc);
      }
      }
      if (!expert_y_written) {
        grouped_ran = true;
      }
      if (grouped_ran && FlintMoeF16CheckOn()) {
        static int grpcheck_call = 0;
        const int my_grp = ++grpcheck_call;
        const long long nxy =
            static_cast<long long>(batch) * static_cast<long long>(H);
        float gx_max = -1.0F;
        long long gx_nf = -1;
        float gy_max = -1.0F;
        long long gy_nf = -1;
        if (!FlintCheckOne(arena_, arena_.d_normed, false, nxy,
                           arena_.stream, &gx_max, &gx_nf)) {
          gx_max = -1.0F;
          gx_nf = -1;
        }
        if (!FlintCheckOne(arena_, arena_.d_ffn_out, false, nxy,
                           arena_.stream, &gy_max, &gy_nf)) {
          gy_max = -1.0F;
          gy_nf = -1;
        }
        std::fprintf(stderr, "grpcheck call=%d x=%.6g/%lld y=%.6g/%lld\n",
                     my_grp, gx_max, gx_nf, gy_max, gy_nf);
        std::fflush(stderr);
      }
      if (!fused) {
        LaunchBatchedResidualAdd(arena_.d_ffn_out, arena_.d_attn_out,
                                 arena_.d_ffn_out, batch, H, arena_.stream);
      }
      FlintCheckGpu("flint prefill shexp residual failed");
    }  // LFM2
    if (cohere) {
      // Parallel block: hidden + attention + FFN.
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_attn_out,
                               arena_.d_hidden, batch, H, arena_.stream);
      FlintCheckGpu("flint prefill attn residual failed");
    }
    if (fused) {
      if (!layer.is_moe) {
        add_rows(arena_.d_ffn_out, next_norm, attn_half);
      }
    } else {
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_ffn_out,  // LFM2
                               arena_.d_hidden, batch, H, arena_.stream);  // LFM2
    }
    FlintCheckGpu("flint prefill ffn residual failed");  // LFM2
    if (capture_prompt_hidden_ && target_layer_count > 0 &&
        tap_skip < batch) {  // LFM2
      if (const auto tap = arena_.GetTargetLayerCaptureIndex(l);  // LFM2
          tap.has_value()) {  // LFM2
        float* destination = h_prompt_hidden_.data() + prompt_capture_offset +
                             (tap_skip * target_layer_count + *tap) * H;
        if (hipMemcpy2DAsync(  // LFM2
                destination, target_layer_count * H * sizeof(float),
                arena_.d_hidden + tap_skip * H, H * sizeof(float),
                H * sizeof(float), batch - tap_skip, hipMemcpyDeviceToHost,
                arena_.stream) != hipSuccess) {
          throw std::runtime_error("flint target-layer tap copy failed");
        }
        if (cohere && arena_.d_target_layer_features != nullptr) {
          // Same device tap buffer the one-token step and the rows pass
          // fill: the last prompt row's tap for this layer.
          if (hipMemcpyAsync(arena_.d_target_layer_features + (*tap * H),
                             arena_.d_hidden + (batch - 1) * H,
                             H * sizeof(float), hipMemcpyDeviceToDevice,
                             arena_.stream) != hipSuccess) {
            throw std::runtime_error("flint target-layer tap copy failed");
          }
        }
      }  // LFM2
    }  // LFM2
  }  // LFM2

  // LFM2: tail exactly as Glimmer's but WITHOUT the scale/softcap call. // LFM2
  last_hidden_offset_ = (batch - 1) * H;  // LFM2
  if (!compute_logits) {  // LFM2
    if (hipStreamSynchronize(arena_.stream) != hipSuccess) {  // LFM2
      throw std::runtime_error("flint prefill synchronize failed");  // LFM2
    }  // LFM2
    return 0;  // LFM2
  }  // LFM2
  const float* final_hidden = arena_.d_hidden + last_hidden_offset_;  // LFM2
  LaunchRMSNorm(final_hidden,  // LFM2
                static_cast<const float*>(weights_.output_norm.data),  // LFM2
                arena_.d_normed, H, eps, arena_.stream);  // LFM2
  LaunchGEMV(weights_.output.data, weights_.output.type, arena_.d_normed,  // LFM2
             arena_.d_logits, config.vocab_size, H, arena_.stream);  // LFM2
  // LFM2: NO scale/softcap call. // LFM2
  LaunchBatchedGPUArgmax(  // LFM2
      arena_.d_logits, reinterpret_cast<std::uint32_t*>(arena_.d_alpha_buf),  // LFM2
      1, config.vocab_size,  // LFM2
      std::span<float>(arena_.d_ffn_out, arena_.GetMaxBatch() * H),  // LFM2
      arena_.stream);  // LFM2
  std::uint32_t next_token_id = 0;  // LFM2
  if (hipMemcpyAsync(&next_token_id, arena_.d_alpha_buf,  // LFM2
                     sizeof(std::uint32_t), hipMemcpyDeviceToHost,  // LFM2
                     arena_.stream) != hipSuccess ||  // LFM2
      hipStreamSynchronize(arena_.stream) != hipSuccess) {  // LFM2
    throw std::runtime_error("flint prefill token read failed");  // LFM2
  }  // LFM2
  return CheckedSampleToken(next_token_id, config.vocab_size);  // LFM2
}  // LFM2

void QwenGpuExecutor::MaterializeFlintRowLogits(std::size_t row) {  // LFM2
  CheckReset();  // LFM2
  last_kept_.Clear();
  const auto& config = weights_.config;  // LFM2
  if (!config.flint) {
    throw std::runtime_error("flint row logits called for a non-flint config");
  }  // LFM2
  if (row >= arena_.GetMaxBatch()) {  // LFM2
    throw std::runtime_error("flint row logits row is past the batch");  // LFM2
  }  // LFM2
  const std::size_t hidden = config.hidden_size;  // LFM2
  const float* src = arena_.d_hidden + row * hidden;  // LFM2
  LaunchRMSNorm(src, static_cast<const float*>(weights_.output_norm.data),  // LFM2
                arena_.d_normed, hidden, config.norm_eps_pre, arena_.stream);  // LFM2
  LaunchGEMV(weights_.output.data, weights_.output.type, arena_.d_normed,  // LFM2
             arena_.d_logits, config.vocab_size, hidden, arena_.stream);  // LFM2
  // LFM2: NO scale/softcap call. // LFM2
  if (hipStreamSynchronize(arena_.stream) != hipSuccess) {  // LFM2
    throw std::runtime_error("flint row logits synchronize failed");  // LFM2
  }  // LFM2
}  // LFM2

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
