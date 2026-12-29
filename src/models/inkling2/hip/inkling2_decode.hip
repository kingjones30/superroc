// Inkling 2 Loop decode step: embedding + token norm, then every cache slot
// of the walk — depth-mixed attention inputs, relative-bias attention with a
// zero sink, short convolutions against the slot state, the sigmoid-routed
// SITU MoE, the block residual and the cross-pass control — then the output
// head with its block mix and logit softcap.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/inkling2/hip/inkling2_decode.hpp"

#include <hip/hip_runtime.h>

#include "src/models/inkling2/hip/inkling2_profile.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/hip/direct_step.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/inkling2/hip/inkling2_bf16_shadow.hpp"
#include "src/models/inkling2/hip/inkling2_ctrl_fused.hpp"
#include "src/models/inkling2/hip/inkling2_decode_attention.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/inkling2/hip/inkling2_prefill.hpp"
#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"
#include "src/models/inkling2/hip/inkling2_router_fused.hpp"
#include "src/models/inkling2/dspark/dspark_tap_fence.hpp"
#include "src/models/inkling2/inkling2_state.hpp"
#include "src/models/inkling2/vision/image_rows.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"

namespace superroc::hip {
namespace {

constexpr float kControlRmsEps = 1e-6F;
/// The router's weight normalization epsilon (llama.cpp's
/// expert_weights_norm_eps).
constexpr float kExpertNormEps = 1e-20F;

/// How many experts the FFN runs. Unset keeps the file's expert_used_count.
/// SUPERROC_INK_EXPERTS_USED=<k> keeps the top k of that ranking. The router
/// is still called with the file count, so the denominator is the file's
/// top-k sum and the kept weights are not scaled up. That is KAT's fewer-
/// expert rule: the trunk routes expert_used_count while the weights stay a
/// share of ExpertsInFile() (src/core/gguf_reader.cpp:1038, the
/// SUPERROC_ROUTED_EXPERTS branch; src/core/model_config.hpp:49;
/// src/models/qwen/hip/decode_step.cpp:330 passes ExpertsInFile() as
/// n_select; src/models/qwen/moe/qwen_moe_route.hpp:24 and
/// qwen_moe_route.hip:168 sum over n_select and write only n_used).
std::uint32_t InklingExpertsExecuted(std::uint32_t file_used) {
  const char* env = std::getenv("SUPERROC_INK_EXPERTS_USED");
  if (env == nullptr || env[0] == '\0') {
    return file_used;
  }
  errno = 0;
  char* end = nullptr;
  const long k = std::strtol(env, &end, 10);
  if (errno != 0 || end == env || *end != '\0' || k < 1 ||
      static_cast<unsigned long>(k) > file_used) {
    throw std::runtime_error(
        "SUPERROC_INK_EXPERTS_USED must be an integer from 1 through "
        "expert_used_count");
  }
  return static_cast<std::uint32_t>(k);
}

// TRANSIENT i32 probe (revert after the run): device-side corner print.
// ids: 0 slot_block, 1 ffn_res_query, 2 attn post-conv (s.proj),
// 3 FFN mix output (s.in0), 4 FFN norm+gamma output (s.in0),
// 5 K, 6 V, 7 kqv.
__global__ void Inkling2ProbeKernel(int id, const float* v) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && v != nullptr) {
    printf("INKPROBE %d %f %f %f ... %f %f %f\n", id, v[0], v[1], v[2],
           v[2301], v[2302], v[2303]);
  }
}

// TRANSIENT i32 probe: tagged corners (slot, pos, id) for multi-slot joins.
__global__ void Inkling2ProbeTagKernel(int slot, int pos, int id,
                                       const float* v) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && v != nullptr) {
    printf("INKTAG %d %d %d %f %f %f ... %f %f %f\n", slot, pos, id, v[0],
           v[1], v[2], v[2301], v[2302], v[2303]);
  }
}

// TRANSIENT i32 probe (revert after the run): per-step full-vector sums for
// slot 0 (ids 10 slot_block, 12 attn post-conv, 13 FFN mix, 14 FFN norm).
__global__ void Inkling2ProbeSumKernel(int slot, int pos, int id, const float* v,
                                       int n) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && v != nullptr) {
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
      acc += v[i];
    }
    printf("INKSUM %d %d %d %f\n", slot, pos, id, (float)acc);
  }
}

// one launch per staging site instead of one copy per row (exact by
// construction: each thread copies one element, same bytes, same stream order).
// Pointer tables are passed BY VALUE as kernel arguments (8 * 8 = 64 bytes).
struct Inkling2RowPtrs8 {
  const float* p[8];
};
struct Inkling2RowDst8 {
  float* p[8];
};
struct Inkling2RowPtrs8I {
  const int* p[8];
};
struct Inkling2RowDst8I {
  int* p[8];
};
__global__ void Inkling2GatherRowsKernel(Inkling2RowPtrs8 src, float* dst,
                                         std::uint32_t rows,
                                         std::uint32_t n) {
  const std::uint32_t total = rows * n;
  const std::uint32_t idx =
      static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::uint32_t r = idx / n;
  const std::uint32_t i = idx % n;
  dst[static_cast<std::size_t>(r) * n + i] = src.p[r][i];
}
__global__ void Inkling2ScatterRowsKernel(const float* src, Inkling2RowDst8 dst,
                                          std::uint32_t rows,
                                          std::uint32_t n) {
  const std::uint32_t total = rows * n;
  const std::uint32_t idx =
      static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::uint32_t r = idx / n;
  const std::uint32_t i = idx % n;
  dst.p[r][i] = src[static_cast<std::size_t>(r) * n + i];
}
__global__ void Inkling2GatherRowsIKernel(Inkling2RowPtrs8I src, int* dst,
                                          std::uint32_t rows,
                                          std::uint32_t n) {
  const std::uint32_t total = rows * n;
  const std::uint32_t idx =
      static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::uint32_t r = idx / n;
  const std::uint32_t i = idx % n;
  dst[static_cast<std::size_t>(r) * n + i] = src.p[r][i];
}
__global__ void Inkling2ScatterRowsIKernel(const int* src, Inkling2RowDst8I dst,
                                           std::uint32_t rows,
                                           std::uint32_t n) {
  const std::uint32_t total = rows * n;
  const std::uint32_t idx =
      static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::uint32_t r = idx / n;
  const std::uint32_t i = idx % n;
  dst.p[r][i] = src[static_cast<std::size_t>(r) * n + i];
}
static void Inkling2LaunchGatherRows(const Inkling2RowPtrs8& src, float* dst,
                                     std::uint32_t rows, std::uint32_t n,
                                     hipStream_t stream) {
  if (rows == 0 || n == 0) {
    return;
  }
  const std::uint32_t total = rows * n;
  const std::uint32_t block = 256;
  const std::uint32_t grid = (total + block - 1) / block;
  Inkling2GatherRowsKernel<<<dim3(grid), dim3(block), 0, stream>>>(src, dst,
                                                                   rows, n);
}
static void Inkling2LaunchScatterRows(const float* src, const Inkling2RowDst8& dst,
                                      std::uint32_t rows, std::uint32_t n,
                                      hipStream_t stream) {
  if (rows == 0 || n == 0) {
    return;
  }
  const std::uint32_t total = rows * n;
  const std::uint32_t block = 256;
  const std::uint32_t grid = (total + block - 1) / block;
  Inkling2ScatterRowsKernel<<<dim3(grid), dim3(block), 0, stream>>>(src, dst,
                                                                    rows, n);
}
static void Inkling2LaunchGatherRowsI(const Inkling2RowPtrs8I& src, int* dst,
                                      std::uint32_t rows, std::uint32_t n,
                                      hipStream_t stream) {
  if (rows == 0 || n == 0) {
    return;
  }
  const std::uint32_t total = rows * n;
  const std::uint32_t block = 256;
  const std::uint32_t grid = (total + block - 1) / block;
  Inkling2GatherRowsIKernel<<<dim3(grid), dim3(block), 0, stream>>>(src, dst,
                                                                    rows, n);
}
static void Inkling2LaunchScatterRowsI(const int* src, const Inkling2RowDst8I& dst,
                                       std::uint32_t rows, std::uint32_t n,
                                       hipStream_t stream) {
  if (rows == 0 || n == 0) {
    return;
  }
  const std::uint32_t total = rows * n;
  const std::uint32_t block = 256;
  const std::uint32_t grid = (total + block - 1) / block;
  Inkling2ScatterRowsIKernel<<<dim3(grid), dim3(block), 0, stream>>>(src, dst,
                                                                     rows, n);
}

bool Inkling2DumpEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_INK_DUMP");
    return env != nullptr && std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

// SUPERROC_INK_PROJ_ONCE defaults on (=0 keeps today's LaunchGEMV).
// SUPERROC_INK_PROJ_ONCE_PARTS lists which of a,b,c stay on (unset = all).
bool InkProjOncePart(char part) {
  static const int mask = [] {
    const char* once = std::getenv("SUPERROC_INK_PROJ_ONCE");
    if (once != nullptr && once[0] == '0' && once[1] == '\0') {
      return 0;
    }
    const char* parts = std::getenv("SUPERROC_INK_PROJ_ONCE_PARTS");
    if (parts == nullptr || parts[0] == '\0') {
      return 7;
    }
    int bits = 0;
    for (const char* p = parts; *p != '\0'; ++p) {
      if (*p == 'a' || *p == 'A') {
        bits |= 1;
      } else if (*p == 'b' || *p == 'B') {
        bits |= 2;
      } else if (*p == 'c' || *p == 'C') {
        bits |= 4;
      }
    }
    return bits;
  }();
  if (part == 'a') {
    return (mask & 1) != 0;
  }
  if (part == 'b') {
    return (mask & 2) != 0;
  }
  if (part == 'c') {
    return (mask & 4) != 0;
  }
  return false;
}

// One matrix that can take the slot GEMV. Callers sum these and prepare
// only when the sum is >= 2; a single consumer keeps today's LaunchGEMV.
bool InkFp4Consumer(core::GgmlType type, std::size_t n, std::size_t k) {
  return IsRocmFp4(type) && RocmFp4ShapeOk(n, k);
}

// SUPERROC_INKLING2_Q8_LIST=1: the F2 projections in one launch when they are
// Q8_0. Off by default: 2.4 times faster with the weights in the cache, but no
// gain in a reply step, which waits for the memory (40.5 against 41.1 ms).
bool InkQ8ListOn() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_INKLING2_Q8_LIST");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return on;
}

// One F2 projection the rows Q8 list can read: Q8_0 with the same shape rule
// as the FP4 consumers (warmed k, 32-divisible, sane n).
bool InkQ8ListConsumer(core::GgmlType type, std::size_t n, std::size_t k) {
  return type == core::GgmlType::kQ8_0 && RocmFp4ShapeOk(n, k);
}

void InkProjTraceNotePrepare();

// One quant kernel, counted in whichever profile group the caller has open.
// False means no launch: the caller uses LaunchGEMV.
bool InkPrepareAct(const float* x, std::size_t k, int slot, hipStream_t stream,
                   InkDecodeProfile* profile) {
  if (!PrepareRocmFp4Act(x, k, slot, stream)) {
    return false;
  }
  InkProfKern(profile);
  InkProjTraceNotePrepare();
  return true;
}

// Q8_1 of a norm output, written by that norm kernel. on is false when the
// slot cannot be mapped: the caller keeps InkPrepareAct.
struct InkQ8Fold {
  std::int8_t* qs = nullptr;
  float* ds = nullptr;
  bool on = false;
};

InkQ8Fold InkQ8FoldOf(bool want, int slot, std::size_t k, hipStream_t stream) {
  InkQ8Fold fold;
  if (!want || k == 0 || (k % 32) != 0 || k > 0x7fffffffU) {
    return fold;
  }
  if (superroc_fp4_slot_map(slot, static_cast<int>(k), stream, &fold.qs,
                            &fold.ds) == 0 &&
      fold.qs != nullptr && fold.ds != nullptr) {
    fold.on = true;
  }
  return fold;
}

// SUPERROC_INK_PROJ_TRACE=1 counts slot GEMVs, slot fallbacks, and prepares.
// Off unless the value is exactly "1". One line per process: the profiled
// token prints its own counts (cleared when that step starts); a run with
// no profile position prints the process total at exit.
struct InkProjTraceState {
  int slot = 0;
  int fallback = 0;
  int prepares = 0;
  bool enabled = false;
  bool printed = false;
};

InkProjTraceState& InkProjTrace();
void InkProjTraceEmit();

void InkProjTraceAtExit() { InkProjTraceEmit(); }

InkProjTraceState& InkProjTrace() {
  static InkProjTraceState state = [] {
    InkProjTraceState s;
    const char* env = std::getenv("SUPERROC_INK_PROJ_TRACE");
    s.enabled = env != nullptr && env[0] == '1' && env[1] == '\0';
    if (s.enabled) {
      std::atexit(InkProjTraceAtExit);
    }
    return s;
  }();
  return state;
}

void InkProjTraceNote(bool slot_ok) {
  InkProjTraceState& t = InkProjTrace();
  if (!t.enabled) {
    return;
  }
  if (slot_ok) {
    ++t.slot;
  } else {
    ++t.fallback;
  }
}

void InkProjTraceNotePrepare() {
  InkProjTraceState& t = InkProjTrace();
  if (!t.enabled) {
    return;
  }
  ++t.prepares;
}

void InkProjTraceResetForProfileToken() {
  InkProjTraceState& t = InkProjTrace();
  if (!t.enabled) {
    return;
  }
  t.slot = 0;
  t.fallback = 0;
  t.prepares = 0;
}

void InkProjTraceEmit() {
  InkProjTraceState& t = InkProjTrace();
  if (!t.enabled || t.printed) {
    return;
  }
  t.printed = true;
  std::printf("INKPROJ slot=%d fallback=%d prepares=%d\n", t.slot, t.fallback,
              t.prepares);
  std::fflush(stdout);
}

// Slot GEMV when `prepared` and the matrix is ROCmFP4 with an accepted shape.
// Otherwise LaunchGEMV with the same arguments as the old call site.
void InkGemvShared(const void* weights, core::GgmlType type, const float* x,
                   float* y, std::size_t n, std::size_t k, int slot,
                   bool prepared, hipStream_t stream
                   ) {
  if (prepared &&
      TryLaunchRocmFp4GemvSlot(type, weights, slot, y, n, k, stream)) {
    InkProjTraceNote(true);
    return;
  }
  // Unprepared: today's LaunchGEMV, not a slot attempt. A prepared call that
  // the slot GEMV declines is the fallback.
  LaunchGEMV(weights, type, x, y, n, k, stream);
  if (prepared) {
    InkProjTraceNote(false);
  }
}

// SUPERROC_INK_PROJ_LIST defaults on. =0 keeps one slot GEMV (or LaunchGEMV)
// per matrix, which is the path the projections profile compares against.
bool InkProjListOn() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_INK_PROJ_LIST");
    return env == nullptr || env[0] == '\0' ||
           !(env[0] == '0' && env[1] == '\0');
  }();
  return on;
}

struct InkListMat {
  const void* weights;
  core::GgmlType type;
  float* y;
  std::size_t n;
  std::size_t k;
  int slot;
};

// One launch for 2..6 prepared ROCmFP4 matrices that share k. False queues
// nothing. A success counts one profile kernel (one device launch) and one
// slot hit per matrix.
bool InkGemvList(const InkListMat* mats, int count, hipStream_t stream,
                 InkDecodeProfile* profile) {
  if (!InkProjListOn() || SuperROCFp4ForceRefuse() || mats == nullptr ||
      count < 2 || count > 6) {
    return false;
  }
  superroc_fp4_gemv_list_item items[6];
  for (int i = 0; i < count; ++i) {
    if (mats[i].k != mats[0].k ||
        !InkFp4Consumer(mats[i].type, mats[i].n, mats[i].k) ||
        mats[i].weights == nullptr || mats[i].y == nullptr) {
      return false;
    }
    items[i].qtype = RocmFp4Qtype(mats[i].type);
    items[i].w = mats[i].weights;
    items[i].slot = mats[i].slot;
    items[i].y = mats[i].y;
    items[i].n = static_cast<int>(mats[i].n);
  }
  if (superroc_fp4_gemv_fp4_q8_list(count, items, static_cast<int>(mats[0].k),
                                   stream) != SUPERROC_FP4_OK) {
    return false;
  }
  InkProfKern(profile);
  for (int i = 0; i < count; ++i) {
    InkProjTraceNote(true);
  }
  return true;
}

/// tau = 1 + alpha * log(max(1, (pos + 1) / floor)) — the full-attention
/// layers' scale on q and r.
float Inkling2Tau(std::uint32_t pos, float alpha, float floor_value) {
  const float scaled = static_cast<float>(pos + 1U) / floor_value;
  return 1.0F + alpha * std::log(std::max(scaled, 1.0F));
}

/// The depth-mix state list: the block starts, then the current stream.
Inkling2MixArgs Inkling2MixOf(const std::vector<float*>& states,
                              const float* current) {
  Inkling2MixArgs args{};
  std::uint32_t count = 0;
  for (const float* state : states) {
    if (count >= 6) {
      throw std::runtime_error("inkling2: depth mix takes at most 6 states");
    }
    args.state[count++] = state;
  }
  if (current != nullptr && count < 6) {
    args.state[count++] = current;
  }
  args.count = count;
  return args;
}

/// gate = ctrl_down x concat(rms_norm(cur), rms_norm(msg)); then
/// (cur - tanh(forget x gate) * cur) + tanh(gain x gate) * msg, all in place.
void Inkling2Control(const models::QwenTensorRef& down,
                     const models::QwenTensorRef& gain_ref,
                     const models::QwenTensorRef& forget_ref, float* cur,
                     const float* message, float* gate_pair,
                     float* gate_ranked, float* gain, float* forget,
                     std::uint32_t gate_rank, std::size_t hidden,
                     hipStream_t stream, InkDecodeProfile* profile
                     ) {
  LaunchInkling2RmsNorm(cur, gate_pair, static_cast<std::uint32_t>(hidden),
                        kControlRmsEps, stream);
  InkProfKern(profile);
  LaunchInkling2RmsNorm(message, gate_pair + hidden,
                        static_cast<std::uint32_t>(hidden), kControlRmsEps,
                        stream);
  InkProfKern(profile);
  LaunchGEMV(down.data, down.type, gate_pair, gate_ranked, gate_rank,
             2 * hidden, stream, models::qwen::QwenGemmMode::kHipDecode);
  InkProfKern(profile);
  // Part c: gain and forget both read this gate_ranked. MOE_H is not written
  // between the two reads (host marker only). Prepare only when both are
  // ROCmFP4 with an accepted shape; one or none stays LaunchGEMV.
  const int ctrl_fp4 =
      (InkFp4Consumer(gain_ref.type, hidden, gate_rank) ? 1 : 0) +
      (InkFp4Consumer(forget_ref.type, hidden, gate_rank) ? 1 : 0);
  const bool gate_ready =
      ctrl_fp4 >= 2 && InkProjOncePart('c') &&
      InkPrepareAct(gate_ranked, gate_rank, SUPERROC_FP4_Q8_SLOT_MOE_H, stream,
                    profile);
  InkGemvShared(gain_ref.data, gain_ref.type, gate_ranked, gain, hidden,
                gate_rank, SUPERROC_FP4_Q8_SLOT_MOE_H, gate_ready, stream);
  InkProfKern(profile);
  InkGemvShared(forget_ref.data, forget_ref.type, gate_ranked, forget, hidden,
                gate_rank, SUPERROC_FP4_Q8_SLOT_MOE_H, gate_ready, stream);
  InkProfKern(profile);
  LaunchInkling2ControlCombine(cur, message, gain, forget, cur,
                               static_cast<std::uint32_t>(hidden), stream);
  InkProfKern(profile);
}

bool InkCtrlTensorOk(const models::QwenTensorRef& ref) {
  return ref.type == core::GgmlType::kF32 && ref.data != nullptr &&
         (reinterpret_cast<std::uintptr_t>(ref.data) & 15u) == 0u;
}

bool InkPtr16(const void* p) {
  return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

}  // namespace

void ResetInkling2Dump(QwenGpuArena& arena) {
  auto scratch = arena.GetInkling2Scratch();
  HIP_CHECK(hipMemsetAsync(
      scratch.dump, 0,
      (kInkling2DumpPerSlot * arena.Config().LoopSlotCount() + 2) *
          sizeof(float),
      arena.stream));
}

namespace {
// Q3 slot profile: device buffer written per walk entry, or null.
float* g_slot_trace = nullptr;
// Q4 per-op dump sink (copied on arm) and op-group profiler sink.
Inkling2OpDumpSink g_op_dump{};
Inkling2ProfileSink g_profile{};
int g_profile_count = 0;
}  // namespace

void SetInkling2SlotTrace(float* dst_or_null) {
  g_slot_trace = dst_or_null;
}

float* GetInkling2SlotTrace() { return g_slot_trace; }

void SetInkling2OpDumpSink(const Inkling2OpDumpSink* sink_or_null) {
  if (sink_or_null == nullptr) {
    g_op_dump = Inkling2OpDumpSink{};
  } else {
    g_op_dump = *sink_or_null;
  }
}

Inkling2OpDumpSink GetInkling2OpDumpSink() { return g_op_dump; }

void SetInkling2ProfileSink(const Inkling2ProfileSink* sink_or_null) {
  if (sink_or_null == nullptr) {
    g_profile = Inkling2ProfileSink{};
  } else {
    g_profile = *sink_or_null;
  }
  g_profile_count = 0;
}

int Inkling2ProfileBegin(hipStream_t stream) {
  if (g_profile.start == nullptr || g_profile_count >= g_profile.capacity) {
    return -1;
  }
  if (hipEventRecord(g_profile.start[g_profile_count], stream) !=
      hipSuccess) {
    return -1;
  }
  return g_profile_count;
}

void Inkling2ProfileEnd(int token, int group, hipStream_t stream) {
  if (token < 0 || g_profile.start == nullptr) {
    return;
  }
  if (hipEventRecord(g_profile.stop[token], stream) != hipSuccess) {
    return;
  }
  g_profile.group[token] = static_cast<std::uint8_t>(group);
  g_profile_count = token + 1;
}

int Inkling2ProfileSpanCount() { return g_profile_count; }

namespace {
// Q4 per-op dump: one snapshot stage of the armed slot. No-op unless the
// walk reached the armed slot.
inline void SnapOpStage(const Inkling2OpDumpSink& sink, bool armed, int stage,
                        const float* src, std::uint32_t count,
                        hipStream_t stream) {
  if (!armed) {
    return;
  }
  LaunchInkling2OpSnap(
      src, count, 0,
      sink.base + static_cast<std::size_t>(stage) * sink.stage_dim, count,
      stream);
}

inline void SnapOpIdsStage(const Inkling2OpDumpSink& sink, bool armed,
                           int stage, const int* src, std::uint32_t count,
                           hipStream_t stream) {
  if (!armed) {
    return;
  }
  LaunchInkling2OpSnapIds(
      src, count, 0,
      sink.base + static_cast<std::size_t>(stage) * sink.stage_dim, count,
      stream);
}
}  // namespace


/// The per-row walk state of one decode step. ExecuteInkling2DecodeStep
/// runs one row; ExecuteInkling2DecodeRows runs rows 1..8 through the same
/// RunInkling2Visit arithmetic in visit order.
struct Inkling2RowState {
  models::inkling2::Scratch s{};
  std::uint32_t pos = 0;
  std::vector<float*> blocks;
  std::vector<float*> prelude_blocks;
  bool bank_out_ready = false;
  bool prelude_saved = false;
  std::uint32_t block_cap = 0;
  std::uint32_t block_hw = 0;
  float* bank_live = nullptr;
  std::uint32_t visit = 0;
  // Cross-slice per-visit state. attn_in holds the normed attention
  // inputs (in0/1/2); slot_block the block-start pool row (or null).
  // in*_ready gate the single-row slot GEMVs; gate_done says this visit's
  // gate already sits in s.gate; ffn_q8/qs/ds carry the MoE quant mapping.
  float* attn_in[3] = {nullptr, nullptr, nullptr};
  float* slot_block = nullptr;
  bool in0_ready = false;
  bool in1_ready = false;
  bool in2_ready = false;
  bool gate_done = false;
  bool ffn_q8 = false;
  int8_t* ffn_qs = nullptr;
  float* ffn_ds = nullptr;
  bool conv_proj_done = false;
  // QFOLD_ATTN: the G3 attention kernel wrote this row's s.attn into the
  // GENERIC Q8_1 slot, so F3's attn_output GEMV can skip its quant launch.
  bool attn_q8_ready = false;
};

/// The per-step constants the visit body reads (computed once per step,
/// shared by every row of a multi-row verify).
struct Inkling2StepCtx {
  std::size_t hidden = 0;
  std::uint32_t heads = 0;
  std::uint32_t kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::size_t attn = 0;
  std::size_t kv = 0;
  std::uint32_t n_expert = 0;
  std::uint32_t n_route = 0;
  std::uint32_t n_exec = 0;
  bool qfold = false;
  // QFOLD_ATTN (SUPERROC_INK_QFOLD_ATTN=1): S4 + S6 quant folds.
  bool qfold_attn = false;
  bool mixnorm = false;
  bool copyfold = false;
  std::size_t expert_ff = 0;
  std::uint32_t width = 0;
  std::uint32_t extent = 0;
  std::uint32_t window = 0;
  std::uint32_t max_context = 0;
  float eps = 0.0F;
  float inv_static = 0.0F;
  float inv_dynamic = 0.0F;
  const models::inkling2::KvGeometry* geometry = nullptr;
  __half* k_full = nullptr;
  __half* v_full = nullptr;
  __half* k_local = nullptr;
  __half* v_local = nullptr;
  std::size_t full_slot_plane = 0;
  std::size_t local_slot_plane = 0;
  std::uint32_t local_rows = 0;
  float* conv_state_base = nullptr;
  std::size_t conv_slot_floats = 0;
  InkDecodeProfile* profile = nullptr;
  bool dump = false;
  /// Multi-row verify: dump/op-dump/slot-trace hooks stay off; the op-group
  /// profile is armed separately through ctx.profile (SUPERROC_INK_PROFILE).
  bool hooks_off = false;
  /// True inside ExecuteInkling2DecodeRows (sliced row loops share the
  /// quant slots, so single-row slot consumers must use slot-free paths).
  bool rows_mode = false;
  /// launches the rows path already ran for all rows (kRowsSkip* bits);
  /// the per-row visit keeps its state mutations and skips those launches.
  std::uint32_t rows_skip = 0;
  // Rows of this pass. The producers of every row run before the consumers of
  // any row, so a slot shared by the rows holds only the last one's bytes.
  std::uint32_t pass_rows = 1;
  /// Cross-session batch (SUPERROC_INK_BATCH_SESSIONS=1): row r is session
  /// r's next token, so the KV / conv bases and the position come per row
  /// instead of one arena's base plus pos0 + r. False for the single-session
  /// verify rows (the arrays below stay empty and every helper uses the
  /// singleton fields above).
  bool multi_rows = false;
  std::uint32_t pos_row[8] = {};
  __half* k_full_row[8] = {};
  __half* v_full_row[8] = {};
  __half* k_local_row[8] = {};
  __half* v_local_row[8] = {};
  float* conv_base_row[8] = {};
  /// Multi-row verify: this row's [tap_count][hidden] host tap region (null
  /// selects the single-row device tap path).
  float* tap_host_row = nullptr;
  /// Device-drafter-round device taps (SUPERROC_INK_ROWS2 bit 8): this row's
  /// [tap_count][hidden] device tap region; a D2D replaces the blocking host
  /// copy. Null keeps today's path (host row when set, else single-row).
  float* tap_dev_row = nullptr;
};

static void RunInkling2Visit(QwenGpuArena& arena,
                             const models::QwenModelWeights& weights,
                             const models::inkling2::WalkEntry& entry,
                             Inkling2RowState& row,
                             const Inkling2StepCtx& ctx);

static void RunInkling2Head(QwenGpuArena& arena,
                            const models::QwenModelWeights& weights,
                            Inkling2RowState& row, const Inkling2StepCtx& ctx,
                            float* logits_row);


/// Rows-multi switch (SUPERROC_INK_ROWS_MULTI=<bitmask>, 0 = all off).
/// Bit 0 MoE, 1 q/kv projections, 2 attn_out, 3 LM head, 4 sink+conv-taps,
/// 5 (32) R-row conv, 6 (64) R-row attention, 7 (128) R-row control/norms/
/// router, 8 (256) R-row depth mixes, 9 (512) MoE union, 10 (1024) R-row
/// softcap. Unset/empty selects the default (kept families); an explicit "0"
/// keeps the single-row verify path.
/// Read fresh on every site call so one test run can compare every case.
static constexpr std::uint32_t kInkRowsDefault = 2047u;
static std::uint32_t Inkling2RowsMulti() {
  const char* e = std::getenv("SUPERROC_INK_ROWS_MULTI");
  if (e == nullptr || e[0] == '\0') {
    return kInkRowsDefault;
  }
  char* end = nullptr;
  const long v = std::strtol(e, &end, 0);
  if (end == e || v < 0 || v > 2047) {
    return 0;
  }
  return static_cast<std::uint32_t>(v);
}

// Rows kernels take base + stride instead of a gathered copy or pointer
// list when SUPERROC_INK_ROWS2 bit 4 is on. Read fresh on every use so one
// test run can compare both arms.
static bool Inkling2Rows2NoGather() {
  return (models::inkling2::Inkling2Rows2Mask() &
          models::inkling2::kInkling2Rows2Control) != 0u;
}

/// Per-launch skip flags for ExecuteInkling2DecodeRows (ctx.rows_skip): the
/// rows launcher already ran that site for all rows, so the per-row visit
/// keeps its state mutations but skips the single-row launch.
static constexpr std::uint32_t kRowsSkipG1Conv = 1u << 0;
static constexpr std::uint32_t kRowsSkipG4Conv = 1u << 1;
static constexpr std::uint32_t kRowsSkipG5Conv = 1u << 2;
static constexpr std::uint32_t kRowsSkipG0BankMix = 1u << 3;
static constexpr std::uint32_t kRowsSkipG0AttnMix = 1u << 4;
static constexpr std::uint32_t kRowsSkipG0Control = 1u << 5;
static constexpr std::uint32_t kRowsSkipG0Norms = 1u << 6;
static constexpr std::uint32_t kRowsSkipG2Prologue = 1u << 7;
static constexpr std::uint32_t kRowsSkipG3Attn = 1u << 8;
static constexpr std::uint32_t kRowsSkipG4Mix = 1u << 9;
static constexpr std::uint32_t kRowsSkipG4Control = 1u << 10;
static constexpr std::uint32_t kRowsSkipG4Norm = 1u << 11;
static constexpr std::uint32_t kRowsSkipG4Router = 1u << 12;
static constexpr std::uint32_t kRowsSkipHeadMix = 1u << 13;

// Which Q8_1 slots the norm producer wrote for this visit, so the attention can skip
// the duplicate InkPrepareAct. This mirrors RunInkling2Visit's producer branch
// selection exactly (same swa/loop/ctrl_fused/attn_res_query/mixnorm inputs),
// and only when the producer launch actually ran: a rows-mode skip bit means
// the rows launcher owns that site, so the attention keeps its prepare. Off = all false.
struct InkQ8FoldPlan {
  bool slot0 = false;
  bool slot1 = false;
  bool slot2 = false;
};

static InkQ8FoldPlan InkQ8FoldPlanForG0(bool qfold_use,
                                        const models::QwenModelWeights& weights,
                                        const models::inkling2::WalkEntry& entry,
                                        const Inkling2StepCtx& ctx) {
  InkQ8FoldPlan plan;
  if (!qfold_use || !Inkling2CtrlFusedEnabled() || ctx.pass_rows >= 2) {
    return plan;
  }
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const bool loop = entry.pass >= 1;
  const bool has_res = !layer.attn_res_query.empty();
  // Branches of RunInkling2Visit with ctrl_fused on:
  //  a1 has_res && swa && !loop             -> DepthMixRms, slots 0/1/2
  //  a4 has_res && !swa && !loop && mixnorm -> DepthMixRmsRows, slots 0/1/2
  //  b1 swa && !loop (slot 0: no res query) -> RMSNormQ8, slot 0 only
  //  b2 swa && loop                         -> RmsNormRows, slots 0/1/2
  //  b4 !swa (and not a4)                   -> RmsNormRows, slots 0/1/2
  const bool a1 = has_res && swa && !loop;
  const bool a4 = has_res && !swa && !loop && ctx.mixnorm;
  const bool b1 = swa && !loop && !a1;
  const bool b2 = swa && loop;
  const bool b4 = !swa && !a4;
  if (a1 || a4) {
    if ((ctx.rows_skip & kRowsSkipG0AttnMix) == 0) {
      plan.slot0 = true;
      plan.slot1 = true;
      plan.slot2 = true;
    }
    return plan;
  }
  if ((b1 || b2 || b4) && (ctx.rows_skip & kRowsSkipG0Norms) == 0) {
    plan.slot0 = true;
    if (!b1) {
      plan.slot1 = true;
      plan.slot2 = true;
    }
  }
  return plan;
}

// Debug check (SUPERROC_INK_QFOLD_CHECK=1): the folded Q8_1 slot must hold the
// bytes the standalone quant writes for the same floats. The reference quant
// goes to the GENERIC slot, which nothing reads at the F2 point (its next
// writer is this layer's attn-out prepare), then both rows are copied back
// and memcmp'd. One stderr line per slot.
static void InkQ8FoldSlotCheck(const float* x, std::size_t k, int slot,
                               hipStream_t stream) {
  if (!Inkling2QfoldCheck() || x == nullptr || k == 0 || (k % 32) != 0 ||
      k > 0x7fffffffU) {
    return;
  }
  const int kk = static_cast<int>(k);
  const std::size_t nb = k / 32;
  if (superroc_fp4_quant_q8(x, kk, SUPERROC_FP4_Q8_SLOT_GENERIC, stream) !=
      SUPERROC_FP4_OK) {
    std::fprintf(stderr, "INKQFOLD check slot=%d k=%d quant-failed\n", slot,
                 kk);
    return;
  }
  int8_t* a_qs = nullptr;
  float* a_ds = nullptr;
  int8_t* b_qs = nullptr;
  float* b_ds = nullptr;
  if (superroc_fp4_slot_map(slot, kk, stream, &a_qs, &a_ds) !=
          SUPERROC_FP4_OK ||
      superroc_fp4_slot_map(SUPERROC_FP4_Q8_SLOT_GENERIC, kk, stream, &b_qs,
                            &b_ds) != SUPERROC_FP4_OK ||
      a_qs == nullptr || a_ds == nullptr || b_qs == nullptr || b_ds == nullptr) {
    std::fprintf(stderr, "INKQFOLD check slot=%d k=%d map-failed\n", slot, kk);
    return;
  }
  std::vector<int8_t> aq(k);
  std::vector<int8_t> bq(k);
  std::vector<float> ad(nb);
  std::vector<float> bd(nb);
  HIP_CHECK(hipMemcpyAsync(aq.data(), a_qs, k, hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipMemcpyAsync(bq.data(), b_qs, k, hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipMemcpyAsync(ad.data(), a_ds, nb * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipMemcpyAsync(bd.data(), b_ds, nb * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  const bool q_eq = std::memcmp(aq.data(), bq.data(), k) == 0;
  const bool d_eq =
      std::memcmp(ad.data(), bd.data(), nb * sizeof(float)) == 0;
  std::fprintf(stderr, "INKQFOLD check slot=%d k=%d qs_eq=%d ds_eq=%d\n", slot,
               kk, q_eq ? 1 : 0, d_eq ? 1 : 0);
}

// Debug check (SUPERROC_INK_QFOLD_CHECK=1): a rows fold buffer row must hold
// the bytes the standalone quant writes for the same floats. Reference goes
// to a static temp (nothing reads it); both rows are copied back and
// memcmp'd. One stderr line per (tag, row) on mismatch only.
static void InkRowsQ8FoldCheck(const float* x, const std::int8_t* fqs,
                               const float* fds, std::size_t k,
                               hipStream_t stream, const char* tag, int row) {
  if (!Inkling2QfoldCheck() || x == nullptr || fqs == nullptr ||
      fds == nullptr || k == 0 || (k % 32) != 0 || k > 8192) {
    return;
  }
  const int kk = static_cast<int>(k);
  const std::size_t nb = k / 32;
  static std::int8_t* t_qs = nullptr;
  static float* t_ds = nullptr;
  static std::size_t t_cap = 0;
  if (t_cap < k) {
    t_cap = 0;
    if (t_qs != nullptr) {
      HIP_CHECK(hipFree(t_qs));
      t_qs = nullptr;
    }
    if (t_ds != nullptr) {
      HIP_CHECK(hipFree(t_ds));
      t_ds = nullptr;
    }
    HIP_CHECK(hipMalloc(&t_qs, 8192 * sizeof(std::int8_t)));
    HIP_CHECK(hipMalloc(&t_ds, 8192 / 32 * sizeof(float)));
    t_cap = 8192;
  }
  if (superroc_fp4_quant_to(x, 1, kk, t_qs, t_ds, stream) != SUPERROC_FP4_OK) {
    std::fprintf(stderr, "INKQFOLD check %s row=%d k=%d quant-failed\n", tag,
                 row, kk);
    return;
  }
  std::vector<int8_t> aq(k);
  std::vector<int8_t> bq(k);
  std::vector<float> ad(nb);
  std::vector<float> bd(nb);
  HIP_CHECK(hipMemcpyAsync(aq.data(), fqs, k, hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipMemcpyAsync(bq.data(), t_qs, k, hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipMemcpyAsync(ad.data(), fds, nb * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipMemcpyAsync(bd.data(), t_ds, nb * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  if (std::memcmp(aq.data(), bq.data(), k) != 0 ||
      std::memcmp(ad.data(), bd.data(), nb * sizeof(float)) != 0) {
    std::size_t first = k;
    for (std::size_t i = 0; i < k; ++i) {
      if (aq[i] != bq[i]) {
        first = i;
        break;
      }
    }
    std::size_t firstd = nb;
    for (std::size_t i = 0; i < nb; ++i) {
      if (ad[i] != bd[i]) {
        firstd = i;
        break;
      }
    }
    std::fprintf(stderr,
                 "INKQFOLD check %s row=%d k=%d MISMATCH first_q=%zu "
                 "first_d=%zu\n",
                 tag, row, kk, first, firstd);
  }
}

// rows folds: row-independent decisions shared by the rows producers
// (which write per-row Q8_1) and the rows consumers (which read it). Each
// mirrors its single-row want/plan logic exactly; the only differences are
// that the producer runs as an R-row launch (family bits checked) instead of
// the single launch, and the Q8_1 lands in a per-row buffer instead of a
// shared slot. nrows < 2 always returns false (the single-row path owns it).
// With every QFOLD switch off every helper returns false and the rows path
// is today's launches exactly.
// (Inkling2QFoldAttn / Inkling2UseAttnFuse / Inkling2UseDattnV2 are defined
// further below.)
static bool Inkling2QFoldAttn();
static bool Inkling2UseAttnFuse();
static bool Inkling2UseDattnV2();
struct InkRowsFoldF2 {
  bool in0 = false;
  bool in1 = false;
  bool in2 = false;
};

// All five F2 input projections (q, rel, gate, k, v) are Q8_0 with listable
// shapes: the rows Q8 list reads them in one launch from the three fold
// buffers. False keeps today's launches (and the FP4 rule untouched).
bool InkQ8List5For(const models::QwenModelWeights& weights,
                   const models::inkling2::WalkEntry& entry,
                   const Inkling2StepCtx& ctx) {
  if (!InkQ8ListOn()) {
    return false;
  }
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::size_t rel_n =
      static_cast<std::size_t>(config.relative_dims) * ctx.heads;
  return InkQ8ListConsumer(layer.attn_q.type, ctx.attn, hidden) &&
         InkQ8ListConsumer(layer.attn_rel.type, rel_n, hidden) &&
         InkQ8ListConsumer(layer.attn_gate.type, ctx.attn, hidden) &&
         InkQ8ListConsumer(layer.attn_k.type, ctx.kv, hidden) &&
         InkQ8ListConsumer(layer.attn_v.type, ctx.kv, hidden);
}

static InkRowsFoldF2 InkRowsFoldF2For(
    const models::QwenModelWeights& weights,
    const models::inkling2::WalkEntry& entry, const Inkling2StepCtx& ctx,
    std::uint32_t nrows) {
  InkRowsFoldF2 out;
  if (nrows < 2) {
    return out;
  }
  const bool qfold_use = Inkling2QfoldUse();
  if (!qfold_use || !Inkling2CtrlFusedEnabled()) {
    return out;
  }
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const bool loop = entry.pass >= 1;
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t heads = ctx.heads;
  const std::size_t attn = ctx.attn;
  const std::size_t rel_n =
      static_cast<std::size_t>(config.relative_dims) * heads;
  const std::size_t conv_n =
      static_cast<std::size_t>(ctx.width) * ctx.kv_heads;
  int in0_fp4 = 0;
  if (InkFp4Consumer(layer.attn_q.type, attn, hidden)) {
    ++in0_fp4;
  }
  if (InkFp4Consumer(layer.attn_rel.type, rel_n, hidden)) {
    ++in0_fp4;
  }
  if (InkFp4Consumer(layer.attn_sink_proj.type, heads, hidden)) {
    ++in0_fp4;
  }
  if (InkFp4Consumer(layer.attn_gate.type, attn, hidden)) {
    ++in0_fp4;
  }
  int in1_fp4 = 0;
  if (InkFp4Consumer(layer.attn_k.type, ctx.kv, hidden)) {
    ++in1_fp4;
  }
  if (!swa && InkFp4Consumer(layer.attn_k_conv_proj.type, conv_n, hidden)) {
    ++in1_fp4;
  }
  int in2_fp4 = 0;
  if (InkFp4Consumer(layer.attn_v.type, ctx.kv, hidden)) {
    ++in2_fp4;
  }
  if (!swa && InkFp4Consumer(layer.attn_v_conv_proj.type, conv_n, hidden)) {
    ++in2_fp4;
  }
  const bool k_fp4 = InkFp4Consumer(layer.attn_k.type, ctx.kv, hidden);
  const bool v_fp4 = InkFp4Consumer(layer.attn_v.type, ctx.kv, hidden);
  const bool kv_list =
      InkProjListOn() && InkProjOncePart('b') && k_fp4 && v_fp4;
  const bool qfold = ctx.qfold;
  // The Q8 list reads the same three fold buffers, so an all-Q8_0 F2 group
  // produces all three (the FP4 counts above stay the 4-bit rule: a file
  // with 4-bit attention takes exactly today's branches).
  const bool q8_list5 = InkQ8List5For(weights, entry, ctx);
  const bool want0 =
      qfold && (in0_fp4 >= 2 || q8_list5) && InkProjOncePart('a');
  const bool want1 = qfold && ((in1_fp4 >= 2 || q8_list5) &&
                                   InkProjOncePart('b') ||
                               kv_list);
  const bool want2 = qfold && ((in2_fp4 >= 2 || q8_list5) &&
                                   InkProjOncePart('b') ||
                               kv_list);
  // Branch selection mirrors InkQ8FoldPlanForG0 exactly.
  const bool has_res = !layer.attn_res_query.empty();
  const bool a1 = has_res && swa && !loop;
  const bool a4 = has_res && !swa && !loop && ctx.mixnorm;
  const bool b1 = swa && !loop && !a1;
  const bool b2 = swa && loop;
  const bool b4 = !swa && !a4;
  const std::uint32_t mask = Inkling2RowsMulti();
  const bool rows_mix = (mask & 256u) != 0u && nrows >= 2;
  const bool rows_g0 = rows_mix || (((mask & 128u) != 0u) && nrows >= 2);
  const bool want_rows = (mask & 128u) != 0u;
  if ((a1 || a4) && rows_mix) {
    // MixG0's rows depth-mix writes all three Q8 rows.
    out.in0 = want0;
    out.in1 = want1;
    out.in2 = want2;
    return out;
  }
  if (!rows_g0 || !want_rows) {
    // The per-row shared-slot lines own this case (today's behaviour).
    return out;
  }
  if (b1) {
    // NormsG0's rows norm writes in0's Q8 row.
    out.in0 = want0;
    return out;
  }
  if (b2 || b4) {
    // NormsG0's rows norms write all three Q8 rows.
    out.in0 = want0;
    out.in1 = want1;
    out.in2 = want2;
  }
  return out;
}

// the G4 FFN fold (decode: the mix/norm writes FFN_X, the expert FFN
// reads it via _xq, no switch). Rows-aware: the rows mix (MixG4) or the rows
// norm (NormG4) writes the per-row FFN Q8, and the rows MoE reads it via
// the batch/union _xq entries.
static bool InkRowsFoldFfnFor(const models::QwenModelWeights& weights,
                              const models::inkling2::WalkEntry& entry,
                              const Inkling2StepCtx& ctx,
                              std::uint32_t nrows) {
  if (nrows < 2) {
    return false;
  }
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const bool use_ref_experts = [] {
    const char* env = std::getenv("SUPERROC_INK_EXPERTS");
    return env != nullptr && std::strcmp(env, "ref") == 0;
  }();
  const bool situ_experts =
      !use_ref_experts &&
      (layer.ffn_gate_up_exps.type == core::GgmlType::kQ8_0 ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4 ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FAST ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FINE ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ5_0_ROCMFP5);
  if (!situ_experts || (hidden % 32) != 0 || hidden == 5120) {
    return false;
  }
  const bool ffn_mix_rms = Inkling2CtrlFusedEnabled() && entry.pass < 1;
  const std::uint32_t mask = Inkling2RowsMulti();
  const bool rows_mix = (mask & 256u) != 0u && nrows >= 2;
  const bool rows_g4 = rows_mix || (((mask & 128u) != 0u) && nrows >= 2);
  const bool want_rows = (mask & 128u) != 0u;
  if (rows_mix && ffn_mix_rms) {
    return true;  // MixG4's rows mix writes the FFN Q8 row.
  }
  if (!ffn_mix_rms && rows_g4 && want_rows) {
    return true;  // NormG4's rows norm writes the FFN Q8 row.
  }
  return false;
}

// QFOLD_ATTN S4: the rows attention (V2Rows) writes the per-row S4 Q8
// exactly when the single row's fused V2 attention folds, and F3 reads it
// via verify_m_q. Only the rows-attention path folds (the per-row single
// path keeps today's shared-slot behaviour). Reads the switch directly:
// the rows step ctx forces qfold_attn off (no shared-slot folds
// multi-row), but the rows-aware per-row fold is safe to honor.
static bool InkRowsFoldS4For(const Inkling2StepCtx& ctx, std::uint32_t nrows) {
  // The rows (>1) attention now runs the EXACT single-step V2 decode attention
  // once per row (see Inkling2RowsAttn) instead of the batched rows kernels,
  // which were NOT byte-identical to the single launcher under the served setup env
  // (DATTN_QKPAR reduces the score dot in a different FP order; the strict
  // rows-vs-single test fails for bit 64 only). That path writes no rows S4
  // fold buffer, so F3 must take its standalone-quant branch; reading the fold
  // slot here would be stale. The standalone quant is byte-identical to the
  // folded slot (proven: masks 31/63/159/287 pass rows-vs-single under served).
  (void)ctx;
  (void)nrows;
  return false;
}

// QFOLD_ATTN S6: the head norm writes the per-row S6 Q8 and the head GEMV
// reads it via verify_m_q (FP4 head only; the Q8_0 head keeps its batch).
static bool InkRowsFoldS6For(const Inkling2StepCtx& ctx, std::uint32_t nrows) {
  if (nrows < 2) {
    return false;
  }
  // Same direct-switch read as the S4 helper above.
  if (!Inkling2QFoldAttn()) {
    return false;
  }
  const std::uint32_t mask = Inkling2RowsMulti();
  if ((mask & 256u) == 0u) {
    return false;
  }
  if (ctx.hidden == 5120 || (ctx.hidden % 32) != 0) {
    return false;
  }
  return true;
}

static void Inkling2VerifyMReserveOnce() {
  static bool done = false;
  if (done) {
    return;
  }
  done = true;
  (void)superroc_fp4_verify_m_reserve(8 * 8192);
}

static void Inkling2RowsFallbackOnce(std::uint32_t family, const char* why) {
  static bool printed[11] = {false, false, false, false, false, false,
                             false, false, false, false, false};
  if (family < 11 && !printed[family]) {
    printed[family] = true;
    std::fprintf(stderr, "P2B_FALLBACK family=%u reason=%s\n", family, why);
  }
}

// ---------------------------------------------------------------------------
// SUPERROC_INK_DLC=1: no-MALL-allocate (DLC) buffer loads on the F3
// attn_output weight reads. The kernels below are Inkling-only
// copies of the two generic FP4 GEMV forms the F3 call sites run today --
// the CTA-per-row single form (superroc_fp4_k_gemv_wide_q8_cta64) and the
// wave-per-pair verify form (superroc_fp4_k_gemv_verify_mt), both in
// src/core/rocm_fp4 -- with the same walk, the same per-thread accumulation
// order and the same reductions, so every output is bit-identical to the
// generic launch of the same Q8_1 input. The only change is how the weight
// bytes arrive: two (rarely three) aligned 16-byte DLC buffer loads per
// block instead of plain byte loads, the same policy as
// the wide expert path. The generic LaunchGEMV and every core kernel are
// untouched: each wrapper below declines (and the caller keeps today's
// call) on any shape it does not serve, and the default (env off) launches
// nothing. SUPERROC_INK_DLC_F3=0 turns this lever off alone for A/B.
// ---------------------------------------------------------------------------
static bool Inkling2DlcOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_DLC");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

static bool Inkling2DlcF3() {
  static const bool on = [] {
    if (!Inkling2DlcOn()) {
      return false;
    }
    const char* e = std::getenv("SUPERROC_INK_DLC_F3");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

// Says so once per process, so a bench log proves the lever engaged.
static void Inkling2DlcNote() {
  static bool printed = false;
  if (!printed) {
    printed = true;
    std::fprintf(stderr,
                 "SUPERROC_INK_DLC: F3 attn_output reads on DLC (no-allocate) "
                 "loads\n");
  }
}

constexpr int kInkDlcPolicy = 4;  // cache policy: DLC (no MALL allocation)

__device__ __forceinline__ __amdgpu_buffer_rsrc_t InkDlcRsrc(const void* base) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), (short)0,
                                           0x7FFFFFFF, 0x31004000);
}

__device__ __forceinline__ uint4 InkDlcLoad16(__amdgpu_buffer_rsrc_t r,
                                              int off) {
  return __builtin_bit_cast(
      uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, kInkDlcPolicy));
}

// The core codebook expansion (ls1_fp4_codebook16), copied so this file
// needs nothing from the core translation unit.
__device__ __forceinline__ int2 InkDlcCodebook16(std::uint32_t q4) {
  const std::uint32_t values0 = SUPERROC_FP4_STEPS.code[0];
  const std::uint32_t values1 = SUPERROC_FP4_STEPS.code[1];
  const std::uint32_t values2 = SUPERROC_FP4_STEPS.code[2];
  const std::uint32_t values3 = SUPERROC_FP4_STEPS.code[3];
  const std::uint32_t q_even = q4;
  const std::uint32_t q_odd = q4 >> 4;
  const std::uint32_t v_even_low =
      __builtin_amdgcn_perm(values1, values0, q_even & 0x07070707u);
  const std::uint32_t v_odd_low =
      __builtin_amdgcn_perm(values1, values0, q_odd & 0x07070707u);
  const std::uint32_t v_even_high =
      __builtin_amdgcn_perm(values3, values2, q_even & 0x07070707u);
  const std::uint32_t v_odd_high =
      __builtin_amdgcn_perm(values3, values2, q_odd & 0x07070707u);
  const std::uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
  const std::uint32_t mask_odd = 0x03020100u | ((q_odd & 0x08080808u) >> 1);
  return make_int2(
      __builtin_amdgcn_perm(v_even_high, v_even_low, mask_even),
      __builtin_amdgcn_perm(v_odd_high, v_odd_low, mask_odd));
}

// One FP4 weight block (32 values), decoded once: the two packed int8
// halves and the two ue4m3 scales, the layout of the core ls1_blk32. The
// bytes are cut out of the two (rarely three) aligned 16-byte DLC loads
// that cover the block's 18 (17 for FAST) bytes; the cut is the moe_wide
// cut8 ladder generalised to any block alignment inside the 32-byte
// window. `bo` is the block's byte offset in the tensor; the host refuses
// shapes whose rows do not start 16-byte aligned.
struct InkDlcBlk32 {
  std::int32_t vx[4];
  std::int32_t vy[4];
  float slo;
  float shi;
};

__device__ __forceinline__ InkDlcBlk32 InkDlcLoadBlk32(
    int qtype, __amdgpu_buffer_rsrc_t r, int bo) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const std::uint32_t off16 = static_cast<std::uint32_t>(bo & ~15);
  const uint4 qa = InkDlcLoad16(r, static_cast<int>(off16));
  const uint4 qb = InkDlcLoad16(r, static_cast<int>(off16) + 16);
  std::uint32_t w[9] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w, 0u};
  const int rpos = bo & 15;
  if (rpos == 15) {
    // The block's second scale byte sits past the second quad.
    const uint4 qc = InkDlcLoad16(r, static_cast<int>(off16) + 32);
    w[8] = qc.x;
  }
  const int kk = rpos >> 2;
  const int sh = rpos & 3;
  std::uint32_t a, b, c, d, s;
  if (sh == 0) {
    a = w[kk];
    b = w[kk + 1];
    c = w[kk + 2];
    d = w[kk + 3];
    s = w[kk + 4] & 0xffffu;
  } else {
    const int lo = 8 * sh;
    const int hi = 32 - lo;
    a = (w[kk] >> lo) | (w[kk + 1] << hi);
    b = (w[kk + 1] >> lo) | (w[kk + 2] << hi);
    c = (w[kk + 2] >> lo) | (w[kk + 3] << hi);
    d = (w[kk + 3] >> lo) | (w[kk + 4] << hi);
    s = ((w[kk + 4] >> lo) | (w[kk + 5] << hi)) & 0xffffu;
  }
  InkDlcBlk32 out;
  const int2 v0 = InkDlcCodebook16(a);
  const int2 v1 = InkDlcCodebook16(b);
  const int2 v2 = InkDlcCodebook16(c);
  const int2 v3 = InkDlcCodebook16(d);
  out.vx[0] = v0.x;
  out.vy[0] = v0.y;
  out.vx[1] = v1.x;
  out.vy[1] = v1.y;
  out.vx[2] = v2.x;
  out.vy[2] = v2.y;
  out.vx[3] = v3.x;
  out.vy[3] = v3.y;
  out.slo = superroc_fp4_ue4m3_half((std::uint8_t)(s & 0xffu));
  out.shi = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4)
                ? superroc_fp4_ue4m3_half((std::uint8_t)((s >> 8) & 0xffu))
                : out.slo;
  return out;
}

// The decoded block dotted with one activation block: the core
// ls1_dot_blk32, same sudot4 order, same float combine.
__device__ __forceinline__ float InkDlcDotBlk32(const InkDlcBlk32& cblk,
                                                const std::int8_t* xq32,
                                                float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int* q8 = (const int*)xq32;
  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    sumi0 = (int)__builtin_amdgcn_sudot4(true, cblk.vx[l], true, q8[l + 0],
                                         sumi0, false);
    sumi1 = (int)__builtin_amdgcn_sudot4(true, cblk.vy[l], true, q8[l + 4],
                                         sumi1, false);
  }
  return xd * (cblk.slo * (float)sumi0 + cblk.shi * (float)sumi1);
}

// The core ls1_warp_sum / ls1_block_sum, copied verbatim (the CTA-wide
// reduction of the single-row form).
__device__ __forceinline__ float InkDlcWarpSum(float s) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s += __shfl_down(s, off);
  }
  return s;
}

__device__ __forceinline__ float InkDlcBlockSum(float s, float* red) {
  const int nw = (int)blockDim.x >> 5;
  s = InkDlcWarpSum(s);
  if ((int)(threadIdx.x & 31) == 0) {
    red[threadIdx.x >> 5] = s;
  }
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; ++i) {
    t += red[i];
  }
  __syncthreads();
  return t;
}

// The core ls1_lane0_sum: the 32-lane tree with lane permutes, copied
// verbatim (the per-lane tree of the verify form).
__device__ __forceinline__ float InkDlcLane0Sum(float s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  union Bits {
    float f;
    unsigned u;
  };
  Bits a;
  Bits b;
  a.f = s;
  b.u = __builtin_amdgcn_permlanex16(0u, a.u, 0x76543210u, 0xfedcba98u, false,
                                     false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xfedcba98u, 0x76543210u, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xba987654u, 0x3210fedcu, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x98765432u, 0x10fedcbau, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x87654321u, 0x0fedcba9u, false,
                                    false);
  a.f = a.f + b.f;
  return a.f;
}

// The m = 1 form: one 64-thread CTA per output row, the walk of
// superroc_fp4_k_gemv_wide_q8_cta64 with DLC weight reads.
__global__ void InkDlcGemvCta64(int qtype, const std::uint8_t* W,
                                std::size_t row_bytes, const std::int8_t* xq,
                                const float* xd, float* y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int row = (int)blockIdx.x;
  if (row >= n) {
    return;
  }
  const int tsz = superroc_fp4_type_size(qtype);
  const int nblk = k / 32;
  __shared__ float red[32];
  const __amdgpu_buffer_rsrc_t r = InkDlcRsrc(W);
  const int base = (int)((std::size_t)row * row_bytes);
  float s = 0.f;
  for (int qb = (int)threadIdx.x; qb < nblk; qb += (int)blockDim.x) {
    const InkDlcBlk32 cblk = InkDlcLoadBlk32(qtype, r, base + qb * tsz);
    s += InkDlcDotBlk32(cblk, xq + (std::size_t)qb * 32, xd[qb]);
  }
  s = InkDlcBlockSum(s, red);
  if (threadIdx.x == 0) {
    y[row] = s;
  }
}

// The verify form: the walk of superroc_fp4_k_gemv_verify_mt, one wave per
// pair of rows, the same even/odd step accumulators, the same two trees and
// the same odd-row tail. bo0/bo1 are the pair's row-base byte offsets.
template <int M>
__device__ __forceinline__ void InkDlcVerifyDot2(
    int qtype, __amdgpu_buffer_rsrc_t r, int bo0, int bo1, bool has1,
    const std::int8_t* xq, const float* xd, int k, int nblk, int tsz, int qb,
    float* s0, float* s1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  {
    const InkDlcBlk32 cblk = InkDlcLoadBlk32(qtype, r, bo0 + qb * tsz);
    const std::size_t xo = (std::size_t)qb * 32;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      s0[t] += InkDlcDotBlk32(
          cblk, xq + (std::size_t)t * (std::size_t)k + xo,
          xd[(std::size_t)t * (std::size_t)nblk + (std::size_t)qb]);
    }
  }
  if (has1) {
    const InkDlcBlk32 cblk = InkDlcLoadBlk32(qtype, r, bo1 + qb * tsz);
    const std::size_t xo = (std::size_t)qb * 32;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      s1[t] += InkDlcDotBlk32(
          cblk, xq + (std::size_t)t * (std::size_t)k + xo,
          xd[(std::size_t)t * (std::size_t)nblk + (std::size_t)qb]);
    }
  }
}

template <int M>
__device__ __forceinline__ void InkDlcWaveWalk2(int qtype,
                                                __amdgpu_buffer_rsrc_t r,
                                                int bo0, int bo1, bool has1,
                                                const std::int8_t* xq,
                                                const float* xd, int k,
                                                int nblk, int tsz, int lane,
                                                float* even0, float* even1,
                                                float* odd0, float* odd1) {
  const int nsteps = nblk >> 5;
  const int tail = nblk & 31;
  int c = 0;
  for (; c + 1 < nsteps; c += 2) {
    InkDlcVerifyDot2<M>(qtype, r, bo0, bo1, has1, xq, xd, k, nblk, tsz,
                        lane + (c << 5), even0, even1);
    InkDlcVerifyDot2<M>(qtype, r, bo0, bo1, has1, xq, xd, k, nblk, tsz,
                        lane + ((c + 1) << 5), odd0, odd1);
  }
  if (c < nsteps) {
    InkDlcVerifyDot2<M>(qtype, r, bo0, bo1, has1, xq, xd, k, nblk, tsz,
                        lane + (c << 5), even0, even1);
    ++c;
  }
  if (tail != 0 && lane < tail) {
    if ((c & 1) == 0) {
      InkDlcVerifyDot2<M>(qtype, r, bo0, bo1, has1, xq, xd, k, nblk, tsz,
                          lane + (c << 5), even0, even1);
    } else {
      InkDlcVerifyDot2<M>(qtype, r, bo0, bo1, has1, xq, xd, k, nblk, tsz,
                          lane + (c << 5), odd0, odd1);
    }
  }
}

template <int M>
__global__ void InkDlcVerifyMt(int qtype, const std::uint8_t* W,
                               std::size_t row_bytes, const std::int8_t* xq,
                               const float* xd, float* y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int tsz = superroc_fp4_type_size(qtype);
  const int nblk = k >> 5;
  const int lane = (int)threadIdx.x;
  float even0[M];
  float even1[M];
  float odd0[M];
  float odd1[M];
  const __amdgpu_buffer_rsrc_t r = InkDlcRsrc(W);
  const int npair = M <= 6 ? (n >> 1) : ((n + 1) >> 1);
  for (int pair = (int)blockIdx.x; pair < npair; pair += (int)gridDim.x) {
    const int row0 = pair << 1;
    const int row1 = row0 + 1;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      even0[t] = 0.f;
      even1[t] = 0.f;
      odd0[t] = 0.f;
      odd1[t] = 0.f;
    }
    const int bo0 = (int)((std::size_t)row0 * row_bytes);
    if (M <= 6) {
      InkDlcWaveWalk2<M>(qtype, r, bo0, bo0 + (int)row_bytes, true, xq, xd, k,
                         nblk, tsz, lane, even0, even1, odd0, odd1);
    } else {
      const bool has1 = row1 < n;
      InkDlcWaveWalk2<M>(qtype, r, bo0,
                         has1 ? bo0 + (int)row_bytes : bo0, has1, xq, xd, k,
                         nblk, tsz, lane, even0, even1, odd0, odd1);
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const float r0 =
          (0.f + InkDlcLane0Sum(even0[t])) + InkDlcLane0Sum(odd0[t]);
      if (lane == 0) {
        y[(std::size_t)t * (std::size_t)n + (std::size_t)row0] = r0;
      }
      if (M <= 6 || row1 < n) {
        const float r1 =
            (0.f + InkDlcLane0Sum(even1[t])) + InkDlcLane0Sum(odd1[t]);
        if (lane == 0) {
          y[(std::size_t)t * (std::size_t)n + (std::size_t)row1] = r1;
        }
      }
    }
  }
  if (M <= 6) {
    const int last = n >> 1;
    if ((n & 1) != 0 && (last % (int)gridDim.x) == (int)blockIdx.x) {
#pragma unroll
      for (int t = 0; t < M; ++t) {
        even0[t] = 0.f;
        even1[t] = 0.f;
        odd0[t] = 0.f;
        odd1[t] = 0.f;
      }
      const int row0 = last << 1;
      const int bo0 = (int)((std::size_t)row0 * row_bytes);
      InkDlcWaveWalk2<M>(qtype, r, bo0, bo0, false, xq, xd, k, nblk, tsz, lane,
                         even0, even1, odd0, odd1);
#pragma unroll
      for (int t = 0; t < M; ++t) {
        const float r0 =
            (0.f + InkDlcLane0Sum(even0[t])) + InkDlcLane0Sum(odd0[t]);
        if (lane == 0) {
          y[(std::size_t)t * (std::size_t)n + (std::size_t)row0] = r0;
        }
      }
    }
  }
}

// The standalone Q8_1 quant of the rows path: the core
// superroc_fp4_k_q8_1_quant, copied verbatim so the rows input can be
// quantised into this file's own scratch (the core verify pair has no
// public mapping). Same per-block arithmetic, so the codes are bit-identical
// and the GEMV over them is too.
__global__ void InkDlcQ8Quant(const float* x, std::int8_t* qs, float* ds,
                              int nb) {
  const int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= nb) {
    return;
  }
  const float* xb = x + (std::size_t)b * 32;
  float amax = 0.f;
  float max = 0.f;
  for (int j = 0; j < 32; ++j) {
    const float v = xb[j];
    const float a = fabsf(v);
    if (a > amax) {
      amax = a;
      max = v;
    }
  }
  const float d = max / 127.f;
  const float id = d != 0.f ? 1.0f / d : 0.f;
  ds[b] = d;
  std::int8_t* qb = qs + (std::size_t)b * 32;
  for (int j = 0; j < 32; ++j) {
    qb[j] = (std::int8_t)roundf(xb[j] * id);
  }
}

// The rows path's [8][k] Q8_1 scratch, allocated once on first use (the
// target decode step is never graph-captured; the file's other rows
// scratch buffers follow the same pattern).
static std::int8_t* g_ink_dlc_qs = nullptr;
static float* g_ink_dlc_ds = nullptr;

static bool InkDlcScratchEnsure(std::size_t k) {
  static std::size_t kept = 0;
  if (g_ink_dlc_qs != nullptr && kept >= k) {
    return true;
  }
  if (k > (std::size_t)0x7FFFFFFF || (k % 32) != 0) {
    return false;
  }
  const std::size_t codes = 8 * k;
  const std::size_t scales = 8 * (k / 32);
  std::int8_t* qs = nullptr;
  float* ds = nullptr;
  if (hipMalloc(&qs, codes + 64) != hipSuccess) {
    return false;
  }
  if (hipMalloc(&ds, scales * sizeof(float) + 64) != hipSuccess) {
    (void)hipFree(qs);
    return false;
  }
  g_ink_dlc_qs = qs;
  g_ink_dlc_ds = ds;
  kept = k;
  return true;
}

// Shape gate of every DLC GEMV below: refuse (caller keeps the generic
// call) unless the tensor is a warmed FP4 form whose rows start 16-byte
// aligned and whose DLC byte offsets stay below 2^31.
static bool InkDlcShapeOk(core::GgmlType type, const void* w, std::size_t n,
                          std::size_t k) {
  if (SuperROCFp4ForceRefuse() || !IsRocmFp4(type) || !RocmFp4ShapeOk(n, k) ||
      w == nullptr || n == 0) {
    return false;
  }
  const int qtype = RocmFp4Qtype(type);
  // Only the 18-byte Q4_0_ROCMFP4 form: its block offsets are always even,
  // so the block ladder never takes the rpos==15 third quad, and every DLC
  // load stays inside the row (the last block of a row ends exactly on the
  // row's last byte). The 17-byte FAST form is refused (the generic call
  // keeps serving it): its last-row rpos==15 block would read 16 bytes past
  // the tensor, and the core pads FAST buffers only by contract.
  if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4) {
    return false;
  }
  const std::size_t rb = superroc_fp4_row_bytes(qtype, (int)k);
  return rb != 0 && (rb % 16) == 0 && n * rb <= (std::size_t)0x7FFFFFFF;
}

// m = 1 against a Q8_1 pair the caller already holds.
static bool Inkling2DlcGemv1Q(core::GgmlType type, const void* w,
                              const std::int8_t* qs, const float* ds, float* y,
                              std::size_t n, std::size_t k,
                              hipStream_t stream) {
  if (!Inkling2DlcF3() || qs == nullptr || ds == nullptr || y == nullptr ||
      !InkDlcShapeOk(type, w, n, k) || n > 8192) {
    return false;
  }
  Inkling2DlcNote();
  const int qtype = RocmFp4Qtype(type);
  InkDlcGemvCta64<<<(unsigned)n, 64, 0, stream>>>(
      qtype, (const std::uint8_t*)w, superroc_fp4_row_bytes(qtype, (int)k),
      qs, ds, y, (int)k, (int)n);
  return hipGetLastError() == hipSuccess;
}

// m = 1 against the GENERIC slot's Q8_1 pair, when the attention kernel
// already wrote it.
static bool Inkling2DlcGemv1Slot(core::GgmlType type, const void* w, float* y,
                                 std::size_t n, std::size_t k,
                                 hipStream_t stream) {
  if (!Inkling2DlcF3()) {
    return false;
  }
  std::int8_t* qs = nullptr;
  float* ds = nullptr;
  if (superroc_fp4_slot_map(SUPERROC_FP4_Q8_SLOT_GENERIC, (int)k, stream, &qs,
                            &ds) != SUPERROC_FP4_OK) {
    return false;
  }
  return Inkling2DlcGemv1Q(type, w, qs, ds, y, n, k, stream);
}

// m = 1 from a float input: the GENERIC-slot quant (the same launch the
// generic path would run), then the DLC CTA form.
static bool Inkling2DlcGemv1(core::GgmlType type, const void* w, const float* x,
                              float* y, std::size_t n, std::size_t k,
                              hipStream_t stream) {
  if (!Inkling2DlcF3() || x == nullptr || y == nullptr ||
      !InkDlcShapeOk(type, w, n, k) || n > 8192) {
    return false;
  }
  if (superroc_fp4_quant_q8(x, (int)k, SUPERROC_FP4_Q8_SLOT_GENERIC,
                            stream) != SUPERROC_FP4_OK) {
    return false;
  }
  return Inkling2DlcGemv1Slot(type, w, y, n, k, stream);
}

// Rows 2..8 against a caller-held contiguous [rows][k] Q8_1 pair (the
// fold form of the rows path).
static bool Inkling2DlcVerifyRowsQ(core::GgmlType type, const void* w,
                                   const std::int8_t* xq, const float* xd,
                                   float* y, std::size_t n, std::size_t k,
                                   std::uint32_t rows, hipStream_t stream) {
  if (!Inkling2DlcF3() || rows < 2 || rows > 8 || xq == nullptr ||
      xd == nullptr || y == nullptr || !InkDlcShapeOk(type, w, n, k)) {
    return false;
  }
  Inkling2DlcNote();
  const int qtype = RocmFp4Qtype(type);
  const int rb = (int)superroc_fp4_row_bytes(qtype, (int)k);
  const int npair = ((int)n + 1) >> 1;
  const int grid = npair < 8192 ? npair : 8192;
  switch (rows) {
    case 2:
      InkDlcVerifyMt<2><<<(unsigned)grid, 32, 0, stream>>>(
          qtype, (const std::uint8_t*)w, (std::size_t)rb, xq, xd, y, (int)k,
          (int)n);
      break;
    case 3:
      InkDlcVerifyMt<3><<<(unsigned)grid, 32, 0, stream>>>(
          qtype, (const std::uint8_t*)w, (std::size_t)rb, xq, xd, y, (int)k,
          (int)n);
      break;
    case 4:
      InkDlcVerifyMt<4><<<(unsigned)grid, 32, 0, stream>>>(
          qtype, (const std::uint8_t*)w, (std::size_t)rb, xq, xd, y, (int)k,
          (int)n);
      break;
    case 5:
      InkDlcVerifyMt<5><<<(unsigned)grid, 32, 0, stream>>>(
          qtype, (const std::uint8_t*)w, (std::size_t)rb, xq, xd, y, (int)k,
          (int)n);
      break;
    case 6:
      InkDlcVerifyMt<6><<<(unsigned)grid, 32, 0, stream>>>(
          qtype, (const std::uint8_t*)w, (std::size_t)rb, xq, xd, y, (int)k,
          (int)n);
      break;
    case 7:
      InkDlcVerifyMt<7><<<(unsigned)grid, 32, 0, stream>>>(
          qtype, (const std::uint8_t*)w, (std::size_t)rb, xq, xd, y, (int)k,
          (int)n);
      break;
    case 8:
      InkDlcVerifyMt<8><<<(unsigned)grid, 32, 0, stream>>>(
          qtype, (const std::uint8_t*)w, (std::size_t)rb, xq, xd, y, (int)k,
          (int)n);
      break;
    default:
      return false;
  }
  return hipGetLastError() == hipSuccess;
}

// Rows 2..8 from a float input: the standalone quant into this file's
// scratch, then the DLC verify form. Bit-identical to the generic
// verify_m of the same floats (same quant arithmetic, same GEMV walk).
static bool Inkling2DlcVerifyRows(core::GgmlType type, const void* w,
                                  const float* x, float* y, std::size_t n,
                                  std::size_t k, std::uint32_t rows,
                                  hipStream_t stream) {
  if (!Inkling2DlcF3() || rows < 2 || rows > 8 || x == nullptr ||
      y == nullptr || !InkDlcShapeOk(type, w, n, k)) {
    return false;
  }
  if (!InkDlcScratchEnsure(k)) {
    return false;
  }
  const int nb = (int)(((std::size_t)rows * k) / 32);
  InkDlcQ8Quant<<<(unsigned)((nb + 255) / 256), 256, 0, stream>>>(
      x, g_ink_dlc_qs, g_ink_dlc_ds, nb);
  if (hipGetLastError() != hipSuccess) {
    return false;
  }
  return Inkling2DlcVerifyRowsQ(type, w, g_ink_dlc_qs, g_ink_dlc_ds, y, n, k,
                                rows, stream);
}

// Staged MoE router outputs for the batched expert FFN. The rows'
// scratch ids stride (the sampled/qact union tail) is wider than n_used,
// so ids and weights are gathered into [8][8] staging before the batch call.
static int* g_ink_rows_ids = nullptr;
static float* g_ink_rows_weights = nullptr;
// The rows FFN fold pair (rows-contiguous [8][hidden] Q8_1), moved up so
// the wide expert step can read it directly. Row r lives at qs + r * hidden
// codes and ds + r * (hidden / 32) scales.
static std::int8_t* g_ink_rows_q8qs = nullptr;
static float* g_ink_rows_q8ds = nullptr;
static std::size_t g_ink_rows_q8_hidden = 0;

// Staged contiguous row inputs for the multi-row GEMVs. The rows'
// attn inputs (in0/1/2) are strided slices of each row's [3][hidden] mix
// buffer, so they are gathered into [8][hidden] staging before a batch call.
// g_ink_rows_temp is one [8][temp_floats] block for strided multi-row
// outputs (gate's [rows][2*hidden] home, the conv taps' interleaved halves),
// reused sequentially within a visit.
static float* g_ink_rows_stage[3] = {nullptr, nullptr, nullptr};
static std::size_t g_ink_rows_stage_hidden = 0;
static float* g_ink_rows_temp = nullptr;
static std::size_t g_ink_rows_temp_floats = 0;

static void Inkling2RowsStageEnsure(std::size_t hidden, std::size_t temp_floats) {
  if (g_ink_rows_temp_floats < temp_floats) {
    // The widest use from the first one on, eight rows of three times the
    // hidden size (2304), so that no later request has to ask for more.
    temp_floats = std::max<std::size_t>(temp_floats, 8 * 3 * 2304);
    // No size while the buffer is missing: the request after one that found no
    // memory must not take it for present.
    g_ink_rows_temp_floats = 0;
    HIP_CHECK(hipFree(std::exchange(g_ink_rows_temp, nullptr)));
    HIP_CHECK(hipMalloc(&g_ink_rows_temp, temp_floats * sizeof(float)));
    g_ink_rows_temp_floats = temp_floats;
  }
  if (hidden == 0) {
    return;
  }
  if (g_ink_rows_stage[0] != nullptr && g_ink_rows_stage_hidden >= hidden) {
    return;
  }
  g_ink_rows_stage_hidden = 0;
  for (int j = 0; j < 3; ++j) {
    HIP_CHECK(hipFree(std::exchange(g_ink_rows_stage[j], nullptr)));
    HIP_CHECK(hipMalloc(&g_ink_rows_stage[j], 8 * hidden * sizeof(float)));
  }
  g_ink_rows_stage_hidden = hidden;
}

static const float* Inkling2StageRowsInput(int j, Inkling2RowState* rows,
                                           std::uint32_t nrows,
                                           std::size_t hidden,
                                           hipStream_t stream
                                           ) {
  Inkling2RowPtrs8 src = {};
  for (std::uint32_t r = 0; r < nrows; ++r) {
    src.p[r] = rows[r].attn_in[j];
  }
  Inkling2LaunchGatherRows(src, g_ink_rows_stage[j], nrows,
                           static_cast<std::uint32_t>(hidden), stream);
  return g_ink_rows_stage[j];
}

static void Inkling2RowsStageEnsure() {
  if (g_ink_rows_ids == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_rows_ids, 8 * 8 * sizeof(int)));
  }
  if (g_ink_rows_weights == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_rows_weights, 8 * 8 * sizeof(float)));
  }
}

// Buffers of the wide expert step (gate + up, down, combine), sized for the
// kernels' fixed geometry (k = 2304, n_ff = 1152, 8 rows of 8 experts);
// RunF1Wide refuses anything else. The gate reads the producers' buffers
// directly and the combine writes rows[0].s.ffn_out directly, so there is no
// gather, no separate quant and no readback in the step.
static int8_t* g_ink_wide_hq = nullptr;
static float* g_ink_wide_hd = nullptr;
static int* g_ink_wide_plan = nullptr;
static float* g_ink_wide_part = nullptr;
static int* g_ink_wide_rc = nullptr;

static void Inkling2WideEnsure() {
  if (g_ink_wide_hq == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_wide_hq, 64 * 1152 * sizeof(int8_t)));
  }
  if (g_ink_wide_hd == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_wide_hd, 64 * 36 * sizeof(float)));
  }
  if (g_ink_wide_plan == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_wide_plan, (129 + 64 * 64) * sizeof(int)));
  }
  if (g_ink_wide_part == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_wide_part, 64 * 2304 * sizeof(float)));
  }
  if (g_ink_wide_rc == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_wide_rc, sizeof(int)));
  }
}

// The router's rows output is live only when the rows router ran this visit
// (the same condition as there); its stride is 8, so n_exec must be 8.
static bool InkWideRouterRowsLive(std::uint32_t nrows, std::uint32_t n_route) {
  const std::uint32_t mask = Inkling2RowsMulti();
  const bool rows_g4 =
      ((mask & 256u) != 0u || (mask & 128u) != 0u) && nrows >= 2;
  return rows_g4 && Inkling2RouterFusedEnabled() && ((mask & 128u) != 0u) &&
         n_route >= 1 && n_route <= 8;
}

// SUPERROC_INK_Q8_FUSED=0 restores the old Q8_0 expert routes (the unfused
// F16 GEMM on prompts, the non-wide decode path on replies). Default on.
// Separate TU from inkling2_prefill.hip, so a local copy.
static bool InkQ8FusedOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_Q8_FUSED");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

// The routed experts of one visit as one gate + up launch, a plan, one down
// launch and the combine, reading each distinct expert's weights once for all
// rows (SUPERROC_INK_ROWS2 bit 1). One arithmetic for the plain step and for
// 2..8 rows, so a verify pass equals the plain steps bit for bit. Inputs:
//   1 row:  the row's FFN_X slot (the norm wrote the expert input's Q8_1
//           there) and its router ids and weights;
//   2..8:   the rows FFN fold and the router's rows output.
// Returns false when the switch is off or the shapes do not fit; the caller
// then runs its own path.
static bool RunF1Wide(QwenGpuArena& arena,
                      const models::QwenModelWeights& weights,
                      const models::inkling2::WalkEntry& entry,
                      Inkling2RowState* rows, std::uint32_t nrows,
                      const Inkling2StepCtx& ctx) {
  // The wide expert kernels serve the plain step and the rows pass with one
  // arithmetic. A partial rows switch runs other kernels for the rows, so the
  // wide form is used only with every rows family on (the default).
  if ((models::inkling2::Inkling2Rows2Mask() & 1u) == 0u ||
      Inkling2RowsMulti() != kInkRowsDefault) {
    return false;
  }
  if (nrows < 1 || nrows > 8) {
    return false;
  }
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t n_exec = ctx.n_exec;
  if (hidden != 2304 || ctx.expert_ff != 1152) {
    return false;
  }
  if (config.expert_used_count != n_exec || n_exec == 0 || n_exec > 8) {
    return false;
  }
  const auto type = layer.ffn_gate_up_exps.type;
  // Q8_0 experts ride the plan-fed Q8_0 wide kernels (gate + up and down
  // read 34-byte blocks); SUPERROC_INK_Q8_FUSED=0 keeps them on the old
  // per-row route below (RunF1Single).
  const bool is_q8 = type == core::GgmlType::kQ8_0 &&
                     layer.ffn_down_exps.type == core::GgmlType::kQ8_0;
  const bool is_fine = type == core::GgmlType::kQ4_0_ROCMFP4_FINE &&
                       layer.ffn_down_exps.type ==
                           core::GgmlType::kQ4_0_ROCMFP4_FINE;
  // ROCmFP5 (file type 141): the same wide shapes with 21-byte blocks, so a
  // gate or up row is 1,512 bytes and a down row 756.
  const bool is_five = type == core::GgmlType::kQ5_0_ROCMFP5 &&
                       layer.ffn_down_exps.type == core::GgmlType::kQ5_0_ROCMFP5;
  if (is_q8 && !InkQ8FusedOn()) {
    Inkling2RowsFallbackOnce(9, "wide-type");
    return false;
  }
  if (!is_q8 && !is_fine && !is_five &&
      (type != core::GgmlType::kQ4_0_ROCMFP4 ||
       layer.ffn_down_exps.type != core::GgmlType::kQ4_0_ROCMFP4)) {
    Inkling2RowsFallbackOnce(9, "wide-type");
    return false;
  }
  const int qtype = RocmFp4Qtype(type);
  const auto beta = config.situ_beta;
  const auto lb = config.situ_linear_beta;
  const std::uint32_t n_expert = ctx.n_expert;
  Inkling2WideEnsure();
  hipStream_t stream = arena.stream;
  InkProfOpen(ctx.profile, InkProfGroup::kExperts,
              static_cast<int>(entry.slot));
  InkProfSplit(ctx.profile, "experts-situ");
  const int8_t* wide_xq = nullptr;
  const float* wide_xd = nullptr;
  const int* wide_ids = nullptr;
  const float* wide_wts = nullptr;
  if (nrows == 1) {
    // The plain step's slot: the norm wrote the final expert input's Q8_1
    // into the row's FFN_X slot, and the single-row router wrote its ids.
    if (!rows[0].ffn_q8 || rows[0].ffn_qs == nullptr ||
        rows[0].ffn_ds == nullptr) {
      Inkling2RowsFallbackOnce(9, "wide-noslot");
      return false;
    }
    wide_xq = rows[0].ffn_qs;
    wide_xd = rows[0].ffn_ds;
    wide_ids = rows[0].s.ids;
    wide_wts = rows[0].s.weights;
  } else {
    // The rows FFN fold (same buffers the union _xq path reads) and the
    // router's rows output (scattered to the rows afterwards).
    if (!InkRowsFoldFfnFor(weights, entry, ctx, nrows)) {
      Inkling2RowsFallbackOnce(9, "wide-nofold");
      return false;
    }
    if (n_exec != 8 ||
        !InkWideRouterRowsLive(nrows, ctx.n_route)) {
      Inkling2RowsFallbackOnce(9, "wide-norouterrows");
      return false;
    }
    wide_xq = g_ink_rows_q8qs;
    wide_xd = g_ink_rows_q8ds;
    wide_ids = g_ink_rows_ids;
    wide_wts = g_ink_rows_weights;
  }
  const int rb_qtype =
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FINE
          ? SUPERROC_FP4_Q4_0_ROCMFP4
          : qtype;
  const size_t rb_k =
      superroc_fp4_row_bytes(rb_qtype, static_cast<int>(hidden));
  const std::size_t rb_ff = superroc_fp4_row_bytes(rb_qtype, 1152);
  // Q8_0 has no self-planning kernel, so it always takes the plan-fed path
  // (byte-equal to the default form for the FP4 types). The fine type does
  // the same: only the plan-fed kernels decode its scales. ROCmFP5 takes it
  // too, so a 141 layer runs the same arithmetic as a 136 one.
  if (is_fine || is_five || is_q8 ||
      models::inkling2::Inkling2MoePlanEnabled()) {
    // The union plan first (one thread per pair), then a gate + up that
    // reads it, for every row count: equal at 4..5 rows and faster from 6
    // (at 8 rows the pair-table form of the self-planning kernel holds 2
    // blocks per WGP; its lean form is still slower than this one).
    // SUPERROC_INK_MOE_GATE_PLAN_ROWS=0..8 keeps the plan-fed kernel up to
    // that many rows and the self-planning one above (0: the self-planning
    // gate for every row count; above 8 means 8). Outputs equal the default
    // order's byte for byte.
    if (superroc_ink_moe_wide_plan(
            wide_ids, static_cast<int>(nrows), static_cast<int>(n_exec),
            static_cast<int>(n_expert), g_ink_wide_plan, g_ink_wide_rc,
            stream) != SUPERROC_FP4_OK) {
      Inkling2RowsFallbackOnce(9, "wide-plan-first");
      return false;
    }
    static const std::uint32_t plan_rows = [] {
      const char* e = std::getenv("SUPERROC_INK_MOE_GATE_PLAN_ROWS");
      if (e == nullptr || e[0] == '\0') {
        return 8U;
      }
      // Not a whole number, or negative: the default.
      char* end = nullptr;
      const long v = std::strtol(e, &end, 10);
      if (end == e || *end != '\0' || v < 0) {
        return 8U;
      }
      return v > 8 ? 8U : static_cast<std::uint32_t>(v);
    }();
    // Q8_0 has no self-planning kernel: it always takes the plan-fed
    // gate (rb 2448 selects the Q8_0 form inside). The fine type does the
    // same (qtype 136 selects its form inside), and so does ROCmFP5
    // (qtype 141).
    const int gate_rc =
        (nrows <= plan_rows || is_q8 || is_fine || is_five)
            ? superroc_ink_moe_wide_gate_plan(
                  layer.ffn_gate_up_exps.data, rb_k, g_ink_wide_plan,
                  static_cast<int>(nrows), wide_xq, wide_xd, g_ink_wide_hq,
                  g_ink_wide_hd, static_cast<int>(ctx.expert_ff),
                  static_cast<int>(n_exec), static_cast<int>(hidden), beta,
                  lb, qtype, stream)
            : superroc_ink_moe_wide_gate(
                  layer.ffn_gate_up_exps.data, rb_k, wide_ids,
                  static_cast<int>(nrows), wide_xq, wide_xd, g_ink_wide_hq,
                  g_ink_wide_hd, static_cast<int>(ctx.expert_ff),
                  static_cast<int>(n_exec), static_cast<int>(n_expert),
                  static_cast<int>(hidden), beta, lb, g_ink_wide_rc, stream);
    if (gate_rc != SUPERROC_FP4_OK) {
      Inkling2RowsFallbackOnce(9, "wide-gate-plan-fed");
      return false;
    }
    static bool said = false;
    if (!said) {
      said = true;
      std::fprintf(stderr,
                   "inkling2: plan-fed routed experts on (plan-fed gate up "
                   "to %u rows)\n",
                   static_cast<unsigned>(plan_rows));
    }
  } else {
    if (superroc_ink_moe_wide_gate(
            layer.ffn_gate_up_exps.data, rb_k, wide_ids,
            static_cast<int>(nrows), wide_xq, wide_xd, g_ink_wide_hq,
            g_ink_wide_hd, static_cast<int>(ctx.expert_ff),
            static_cast<int>(n_exec), static_cast<int>(n_expert),
            static_cast<int>(hidden), beta, lb, g_ink_wide_rc,
            stream) != SUPERROC_FP4_OK) {
      Inkling2RowsFallbackOnce(9, "wide-gate");
      return false;
    }
    if (superroc_fp4_moe_union_plan_only(
            wide_ids, static_cast<int>(nrows), static_cast<int>(n_exec),
            static_cast<int>(n_expert), g_ink_wide_plan, g_ink_wide_rc,
            stream) != SUPERROC_FP4_OK) {
      Inkling2RowsFallbackOnce(9, "wide-plan");
      return false;
    }
  }
  // The combine writes every row's ffn_out directly (rows[0].s.ffn_out spans
  // all rows contiguously, as the union path already relies on). The down
  // grid covers the largest possible distinct count; blocks beyond the plan's
  // count return at once, so the host never reads the count back.
  if (superroc_ink_moe_wide_down(
          qtype, layer.ffn_down_exps.data, rb_ff, g_ink_wide_hq, g_ink_wide_hd,
          g_ink_wide_part, g_ink_wide_plan, static_cast<int>(nrows * n_exec),
          stream) != SUPERROC_FP4_OK ||
      superroc_fp4_moe_union_combine_only(
          g_ink_wide_part, wide_wts, rows[0].s.ffn_out,
          static_cast<int>(nrows), static_cast<int>(n_exec), 2304,
          stream) != SUPERROC_FP4_OK) {
    Inkling2RowsFallbackOnce(9, "wide-down");
    return false;
  }
  InkProfKern(ctx.profile);
  static const bool wide_count = [] {
    const char* e = std::getenv("SUPERROC_INK_BENCH_WIDE_COUNT");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  if (wide_count) {
    // Bench-only distinct-expert readback: plan[0] holds this visit's
    // distinct count; the copy writes no device state, so outputs are
    // unchanged with it on, only slower (one sync per visit).
    int d = -1;
    if (hipStreamSynchronize(stream) == hipSuccess &&
        hipMemcpy(&d, g_ink_wide_plan, sizeof(int),
                  hipMemcpyDeviceToHost) == hipSuccess) {
      std::fprintf(stderr, "WIDE_COUNT slot=%u phys=%u rows=%u distinct=%d\n",
                   static_cast<unsigned>(entry.slot),
                   static_cast<unsigned>(entry.physical),
                   static_cast<unsigned>(nrows), d);
      std::fflush(stderr);
    }
  }
  if (ctx.dump && nrows == 1) {
    // The plain step's dump sums, as in RunF1Single.
    LaunchInkling2AccumulateSum(rows[0].s.weights, rows[0].s.dump,
                               kInkling2DumpPerSlot * entry.slot + 12,
                               n_exec, stream);
    LaunchInkling2AccumulateIdSum(rows[0].s.ids, rows[0].s.dump,
                                  kInkling2DumpPerSlot * entry.slot + 16,
                                  n_exec, stream);
    LaunchInkling2AccumulateSum(rows[0].s.in0, rows[0].s.dump,
                               kInkling2DumpPerSlot * entry.slot + 17,
                               static_cast<std::uint32_t>(hidden), stream);
    LaunchInkling2AccumulateSum(rows[0].s.ffn_out, rows[0].s.dump,
                               kInkling2DumpPerSlot * entry.slot + 9,
                               static_cast<std::uint32_t>(hidden), stream);
  }
  return true;
}

// per-row taus for the attention prologue, the decode-attention
// rows `done` counters, and one device array of Inkling2MixArgs reused by
// every rows depth-mix (each launch copies its rows' args before launching).
// The Q8 scratch holds the rows norm kernels' Q8_1 outputs (the shared slots
// stay untouched: in rows mode no consumer reads them).
static float* g_ink_rows_tau = nullptr;
static std::uint32_t* g_ink_rows_done = nullptr;
static Inkling2MixArgs* g_ink_rows_mixargs = nullptr;
static void Inkling2RowsQ8Ensure(std::size_t hidden) {
  if (g_ink_rows_q8_hidden >= hidden && g_ink_rows_q8qs != nullptr) {
    return;
  }
  g_ink_rows_q8_hidden = 0;
  if (g_ink_rows_q8qs != nullptr) {
    HIP_CHECK(hipFree(g_ink_rows_q8qs));
    g_ink_rows_q8qs = nullptr;
  }
  if (g_ink_rows_q8ds != nullptr) {
    HIP_CHECK(hipFree(g_ink_rows_q8ds));
    g_ink_rows_q8ds = nullptr;
  }
  HIP_CHECK(hipMalloc(&g_ink_rows_q8qs, 8 * hidden * sizeof(std::int8_t)));
  HIP_CHECK(hipMalloc(&g_ink_rows_q8ds,
                      8 * (hidden / 32) * sizeof(float)));
  g_ink_rows_q8_hidden = hidden;
}

// rows folds: one Q8_1 copy per row for each folded activation stream
// (F2 inputs in0/in1/in2, the S4 attention out, the S6 head norm). Row r
// lives at qs + r * dim codes and ds + r * (dim / 32) scales: the same
// token-major [rows][dim] layout the verify_m_q entry consumes, so the rows
// producers' per-row writes feed the rows GEMVs with no gather and no
// standalone quant launch. The FFN stream keeps the g_ink_rows_q8 pair.
struct InkRowsQ8Buf {
  std::int8_t* qs = nullptr;
  float* ds = nullptr;
  std::size_t dim = 0;
};
static InkRowsQ8Buf g_ink_rows_q8_in[3];
static InkRowsQ8Buf g_ink_rows_q8_attn;
static InkRowsQ8Buf g_ink_rows_q8_head;

static void InkRowsQ8BufEnsure(InkRowsQ8Buf& b, std::size_t dim) {
  if (b.dim >= dim && b.qs != nullptr && b.ds != nullptr) {
    return;
  }
  b.dim = 0;
  if (b.qs != nullptr) {
    HIP_CHECK(hipFree(b.qs));
    b.qs = nullptr;
  }
  if (b.ds != nullptr) {
    HIP_CHECK(hipFree(b.ds));
    b.ds = nullptr;
  }
  HIP_CHECK(hipMalloc(&b.qs, 8 * dim * sizeof(std::int8_t)));
  HIP_CHECK(hipMalloc(&b.ds, 8 * (dim / 32) * sizeof(float)));
  b.dim = dim;
}

static void Inkling2RowsP2cEnsure(hipStream_t stream) {
  if (g_ink_rows_tau == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_rows_tau, 8 * sizeof(float)));
  }
  if (g_ink_rows_done == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_rows_done, 64 * 8 * sizeof(std::uint32_t)));
  }
  if (g_ink_rows_mixargs == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_rows_mixargs, 8 * sizeof(Inkling2MixArgs)));
  }
  (void)stream;
}

// Cross-session batch staging (SUPERROC_INK_BATCH_SESSIONS=1): per-row
// positions (attention mask / ring / tau) plus the per-row KV-plane and conv
// state bases of each session, uploaded once per rows pass and read by the
// rows kernels.
static std::uint32_t* g_ink_rows_pos = nullptr;
static __half** g_ink_rows_kbase = nullptr;
static __half** g_ink_rows_vbase = nullptr;
static float** g_ink_rows_convstate = nullptr;

static void Inkling2RowsSessionEnsure(hipStream_t stream) {
  Inkling2RowsP2cEnsure(stream);
  if (g_ink_rows_pos == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_rows_pos, 8 * sizeof(std::uint32_t)));
  }
  if (g_ink_rows_kbase == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_rows_kbase, 8 * sizeof(__half*)));
  }
  if (g_ink_rows_vbase == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_rows_vbase, 8 * sizeof(__half*)));
  }
  if (g_ink_rows_convstate == nullptr) {
    HIP_CHECK(hipMalloc(&g_ink_rows_convstate, 8 * sizeof(float*)));
  }
}

// Row stride (in floats) between row 0 and row 1 of a per-row scratch
// buffer. ScratchAtRows carves every buffer as [8][n], so all rows share
// the stride; the pointer difference states it without size tables.
static std::uint32_t Inkling2RowsStride(const float* r1, const float* r0) {
  return static_cast<std::uint32_t>(r1 - r0);
}

// Rows-multi families 2/3: one FP4 weight GEMV over `rows` rows, or false (the
// caller runs the per-row singles). The first matrix of an input group
// quantizes (`reuse_quant` false); later group members reuse that quant.
// Never reuses across groups: every _xq follows a successful same-call quant
// on the same (x, m, k), so a refused quant can never alias stale state.
static bool Inkling2GemmVerifyRows(core::GgmlType type, const void* w,
                                   const float* x, float* y, std::size_t n,
                                   std::size_t k, std::uint32_t rows,
                                   bool reuse_quant, std::uint32_t family,
                                   hipStream_t stream
                                   ) {
  if (rows < 2 || !IsRocmFp4(type) || !RocmFp4ShapeOk(n, k) || w == nullptr ||
      x == nullptr || y == nullptr) {
    return false;
  }
  Inkling2VerifyMReserveOnce();
  const int qtype = RocmFp4Qtype(type);
  const int ik = static_cast<int>(k);
  const int in = static_cast<int>(n);
  const int im = static_cast<int>(rows);
  const int rc =
      reuse_quant ? superroc_fp4_gemv_verify_m_xq(qtype, w, x, y, ik, in, im,
                                                 stream)
                  : superroc_fp4_gemv_verify_m(qtype, w, x, y, ik, in, im,
                                               stream);
  if (rc != SUPERROC_FP4_OK) {
    Inkling2RowsFallbackOnce(family, reuse_quant ? "verify_m_xq" : "verify_m");
    return false;
  }
  // A fresh group quantizes its input (quant + GEMV); a reusing group only
  // runs the GEMV against the matching earlier quant.
  return true;
}

// rows folds: the verify_m GEMV against a caller-held per-row Q8_1 copy
// (the rows producer's fold buffer). Same ls1 rows kernels, so bit-identical
// to Inkling2GemmVerifyRows of the same floats; no quantisation launch.
static bool Inkling2GemmVerifyRowsQ(core::GgmlType type, const void* w,
                                    const int8_t* xq, const float* xd, float* y,
                                    std::size_t n, std::size_t k,
                                    std::uint32_t rows, std::uint32_t family,
                                    hipStream_t stream
                                    ) {
  if (rows < 2 || !IsRocmFp4(type) || !RocmFp4ShapeOk(n, k) || w == nullptr ||
      xq == nullptr || xd == nullptr || y == nullptr) {
    return false;
  }
  Inkling2VerifyMReserveOnce();
  const int qtype = RocmFp4Qtype(type);
  const int rc = superroc_fp4_gemv_verify_m_q(
      qtype, w, xq, xd, y, static_cast<int>(k), static_cast<int>(n),
      static_cast<int>(rows), stream);
  if (rc != SUPERROC_FP4_OK) {
    Inkling2RowsFallbackOnce(family, "verify_m_q");
    return false;
  }
  // No quantisation launch: the rows producer's fold buffer feeds the GEMV.
  return true;
}

// Strided verify GEMVs, no staging launch.
// x holds rows*k floats at stride x_stride; y holds rows*n floats at stride
// y_stride (Q variant: xq/xd are the contiguous fold buffers, y strided).
// Bit-identical to the contiguous variants.
static bool Inkling2GemmVerifyRowsStrided(core::GgmlType type, const void* w,
                                          const float* x,
                                          std::uint32_t x_stride, float* y,
                                          std::uint32_t y_stride,
                                          std::size_t n, std::size_t k,
                                          std::uint32_t rows,
                                          std::uint32_t family,
                                          hipStream_t stream
                                          ) {
  if (rows < 2 || rows > 8 || !IsRocmFp4(type) || !RocmFp4ShapeOk(n, k) ||
      w == nullptr || x == nullptr || y == nullptr) {
    return false;
  }
  Inkling2VerifyMReserveOnce();
  const int qtype = RocmFp4Qtype(type);
  const int rc = superroc_fp4_gemv_verify_m_strided(
      qtype, w, x, static_cast<int>(x_stride), y,
      static_cast<int>(y_stride), static_cast<int>(k), static_cast<int>(n),
      static_cast<int>(rows), stream);
  if (rc != SUPERROC_FP4_OK) {
    Inkling2RowsFallbackOnce(family, "verify_m_strided");
    return false;
  }
  return true;
}

static bool Inkling2GemmVerifyRowsQStrided(
    core::GgmlType type, const void* w, const int8_t* xq, const float* xd,
    float* y, std::uint32_t y_stride, std::size_t n, std::size_t k,
    std::uint32_t rows, std::uint32_t family, hipStream_t stream
    ) {
  if (rows < 2 || rows > 8 || !IsRocmFp4(type) || !RocmFp4ShapeOk(n, k) ||
      w == nullptr || xq == nullptr || xd == nullptr || y == nullptr) {
    return false;
  }
  Inkling2VerifyMReserveOnce();
  const int qtype = RocmFp4Qtype(type);
  const int rc = superroc_fp4_gemv_verify_m_q_strided(
      qtype, w, xq, xd, y, static_cast<int>(y_stride), static_cast<int>(k),
      static_cast<int>(n), static_cast<int>(rows), stream);
  if (rc != SUPERROC_FP4_OK) {
    Inkling2RowsFallbackOnce(family, "verify_m_q_strided");
    return false;
  }
  return true;
}

// Rows-multi families 4/5: one Q8_0 weight GEMV over `rows` rows through the
// small-batch exact kernel, or false (the caller runs the per-row singles).
static bool Inkling2GemmQ80Rows(core::GgmlType type, const void* w,
                                const float* x, float* y, std::size_t m,
                                std::size_t k, std::uint32_t rows,
                                std::uint32_t family, hipStream_t stream
                                ) {
  if (rows < 2 || type != core::GgmlType::kQ8_0 || w == nullptr ||
      x == nullptr || y == nullptr || m == 0 || k == 0) {
    if (rows >= 2 && type != core::GgmlType::kQ8_0) {
      Inkling2RowsFallbackOnce(family, "not-q8_0");
    }
    return false;
  }
  LaunchBatchedQuantGEMMFp32(type, w, x, y, rows, m, k, stream);
  // One small-batch exact kernel over all rows.
  return true;
}

// Strided Q8_0 GEMV, no staging launch. A BF16 matrix (stock sink/conv
// projections) declines here and runs the per-row LaunchGEMV instead.
static bool Inkling2GemmQ80RowsStrided(
    core::GgmlType type, const void* w, const float* x, std::size_t x_stride,
    float* y, std::size_t y_stride, std::size_t m, std::size_t k,
    std::uint32_t rows, std::uint32_t family, hipStream_t stream) {
  if (type != core::GgmlType::kQ8_0) {
    if (rows >= 2) {
      Inkling2RowsFallbackOnce(family, "not-q8_0");
    }
    return false;
  }
  if (rows < 2 || rows > 8 || w == nullptr || x == nullptr || y == nullptr ||
      m == 0 || k == 0 || x_stride < k || y_stride < m) {
    if (rows >= 2) {
      Inkling2RowsFallbackOnce(family, "q8-strided-shape");
    }
    return false;
  }
  LaunchBatchedQuantGEMMFp32Strided(w, x, x_stride, y, y_stride, rows, m, k,
                                    stream);
  return true;
}

// One Q8_0 matrix over 2..8 rows that lie at a constant distance, read once for
// all of them, or false: the caller goes row by row.
static bool InkQ80Rows(core::GgmlType type, const void* w,
                       const float* const (&x)[2], float* const (&y)[2],
                       std::size_t m, std::size_t k, std::uint32_t rows,
                       hipStream_t stream) {
  if (type != core::GgmlType::kQ8_0 || rows < 2 || rows > 8 || w == nullptr) {
    return false;
  }
  const std::uint32_t x_stride = Inkling2RowsStride(x[1], x[0]);
  const std::uint32_t y_stride = Inkling2RowsStride(y[1], y[0]);
  if (x_stride < k || y_stride < m) {
    return false;
  }
  LaunchBatchedQuantGEMMFp32Strided(w, x[0], x_stride, y[0], y_stride, rows, m,
                                    k, stream);
  return true;
}

// Rows-multi family 1: the batched SITU expert FFN over `rows` rows (quantize_x = 1,
// the same Q8_1 quant the single-row situ path applies), or false (the caller
// runs the per-row singles).
static bool Inkling2MoeBatchRows(core::GgmlType type, const void* gate_up,
                                 const void* down, const float* x,
                                 const int* ids, const float* weights,
                                 std::uint32_t rows, std::uint32_t n_used,
                                 std::uint32_t n_expert, std::size_t k,
                                 std::size_t n_ff, float beta, float lb,
                                 float* y, hipStream_t stream) {
  if (rows < 2 || gate_up == nullptr || down == nullptr || x == nullptr ||
      ids == nullptr || weights == nullptr || y == nullptr) {
    return false;
  }
  if (!IsRocmFp4(type) && type != core::GgmlType::kQ8_0) {
    Inkling2RowsFallbackOnce(0, "moe-type");
    return false;
  }
  if ((k % 32) != 0 || (n_ff % 64) != 0) {
    Inkling2RowsFallbackOnce(0, "moe-shape");
    return false;
  }
  const int rc = superroc_fp4_expert_ffn_dev_batch_situ(
      RocmFp4Qtype(type), gate_up, down, x, ids, weights,
      static_cast<int>(rows), static_cast<int>(n_used),
      static_cast<int>(n_expert), static_cast<int>(k),
      static_cast<int>(n_ff), beta, lb, y, stream, 1 /* quantize_x */);
  if (rc != SUPERROC_FP4_OK) {
    Inkling2RowsFallbackOnce(0, "batch_situ");
    return false;
  }
  return true;
}

// FFN fold: the batch SITU entry against the caller-held per-row FFN Q8_1
// (the rows mix/norm wrote it); no x-quant launch, bit-identical y.
static bool Inkling2MoeBatchRowsXq(core::GgmlType type, const void* gate_up,
                                   const void* down, const int8_t* xq,
                                   const float* xd, const int* ids,
                                   const float* weights, std::uint32_t rows,
                                   std::uint32_t n_used,
                                   std::uint32_t n_expert, std::size_t k,
                                   std::size_t n_ff, float beta, float lb,
                                   float* y, hipStream_t stream) {
  if (rows < 2 || gate_up == nullptr || down == nullptr || xq == nullptr ||
      xd == nullptr || ids == nullptr || weights == nullptr || y == nullptr) {
    return false;
  }
  if (!IsRocmFp4(type) && type != core::GgmlType::kQ8_0) {
    Inkling2RowsFallbackOnce(0, "moe-type");
    return false;
  }
  if ((k % 32) != 0 || (n_ff % 64) != 0) {
    Inkling2RowsFallbackOnce(0, "moe-shape");
    return false;
  }
  const int rc = superroc_fp4_expert_ffn_dev_batch_situ_xq(
      RocmFp4Qtype(type), gate_up, down, xq, xd, ids, weights,
      static_cast<int>(rows), static_cast<int>(n_used),
      static_cast<int>(n_expert), static_cast<int>(k),
      static_cast<int>(n_ff), beta, lb, y, stream);
  if (rc != SUPERROC_FP4_OK) {
    Inkling2RowsFallbackOnce(0, "batch_situ_xq");
    return false;
  }
  return true;
}

// FFN fold: the union SITU entry against the caller-held per-row FFN Q8_1;
// no x-quant launch, bit-identical y.
static bool Inkling2MoeUnionRowsXq(core::GgmlType type, const void* gate_up,
                                    const void* down, const int8_t* xq,
                                    const float* xd, const int* ids,
                                    const float* weights, std::uint32_t rows,
                                    std::uint32_t n_used,
                                    std::uint32_t n_expert, std::size_t k,
                                    std::size_t n_ff, float beta, float lb,
                                    float* y, hipStream_t stream) {
  if (rows < 2 || gate_up == nullptr || down == nullptr || xq == nullptr ||
      xd == nullptr || ids == nullptr || weights == nullptr || y == nullptr) {
    return false;
  }
  if (!IsRocmFp4(type) && type != core::GgmlType::kQ8_0) {
    Inkling2RowsFallbackOnce(9, "moe-type");
    return false;
  }
  const int rc = superroc_fp4_expert_ffn_dev_union_situ_xq(
      RocmFp4Qtype(type), gate_up, down, xq, xd, ids, weights,
      static_cast<int>(rows), static_cast<int>(n_used),
      static_cast<int>(n_expert), static_cast<int>(k),
      static_cast<int>(n_ff), beta, lb, y, stream);
  if (rc != SUPERROC_FP4_OK) {
    Inkling2RowsFallbackOnce(9, "moe-union-xq");
    return false;
  }
  return true;
}

static void RunVisit_G0(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row, const Inkling2StepCtx& ctx);
static void RunSite_F2(QwenGpuArena& arena,
                       const models::QwenModelWeights& weights,
                       const models::inkling2::WalkEntry& entry,
                       Inkling2RowState* rows, std::uint32_t nrows,
                       const Inkling2StepCtx& ctx);
// Debug compare (SUPERROC_INK_KV8_CHECK=1, read once): one token at
// d > 32768 runs the F16 V6 reference and the int8 V6 back to back and prints
// max abs / rel diff of the attention out.
bool Inkling2Kv8CheckEnabled() {
  static const bool kOn = [] {
    const char* e = std::getenv("SUPERROC_INK_KV8_CHECK");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return kOn;
}
static void RunVisit_G1(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row, const Inkling2StepCtx& ctx);
static void RunSite_F5a(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState* rows, std::uint32_t nrows,
                        const Inkling2StepCtx& ctx);
static void RunVisit_G2(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row, const Inkling2StepCtx& ctx);
static void RunSite_F5b(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState* rows, std::uint32_t nrows,
                        const Inkling2StepCtx& ctx);
static void RunVisit_G3(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row, const Inkling2StepCtx& ctx);
static void RunSite_F3(QwenGpuArena& arena,
                       const models::QwenModelWeights& weights,
                       const models::inkling2::WalkEntry& entry,
                       Inkling2RowState* rows, std::uint32_t nrows,
                       const Inkling2StepCtx& ctx);
static void RunVisit_G4(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row, const Inkling2StepCtx& ctx);
static void RunSite_F1(QwenGpuArena& arena,
                       const models::QwenModelWeights& weights,
                       const models::inkling2::WalkEntry& entry,
                       Inkling2RowState* rows, std::uint32_t nrows,
                       const Inkling2StepCtx& ctx);
static void RunVisit_G5(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row, const Inkling2StepCtx& ctx);
static void RunInkling2HeadProd(QwenGpuArena& arena,
                                const models::QwenModelWeights& weights,
                                Inkling2RowState& row,
                                const Inkling2StepCtx& ctx);


static bool Inkling2UseAttnFuse() {
  static const bool fuse = [] {
    const char* e = std::getenv("SUPERROC_INK_ATTN_FUSE");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  return fuse;
}

// QFOLD_ATTN: fold the S4 attn-out and S6 head Q8_1 into their producer
// kernels (bit-identical, the wave/CTA already owns each 32-element block),
// then skip those two standalone quant launches. Read once, exact "1" only;
// unset = today's separate quant launches.
static bool Inkling2QFoldAttn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_QFOLD_ATTN");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

// Split-K decode attention (V2) is the default; SUPERROC_INK_DATTN_V2=0
// selects the V1 oracle kernel instead. Shared by RunVisit_G3 and the 
// rows attention path.
static bool Inkling2UseDattnV2() {
  static const bool v2 = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_V2");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  return v2;
}
static void RunVisit_G0(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row,
                        const Inkling2StepCtx& ctx) {
  models::inkling2::Scratch& s = row.s;
  std::vector<float*>& blocks = row.blocks;
  std::vector<float*>& prelude_blocks = row.prelude_blocks;
  bool& bank_out_ready = row.bank_out_ready;
  bool& prelude_saved = row.prelude_saved;
  const std::uint32_t block_cap = row.block_cap;
  std::uint32_t& block_hw = row.block_hw;
  float*& bank_live = row.bank_live;
  std::uint32_t& visit = row.visit;
  const std::uint32_t pos = row.pos;
  const auto& config = weights.config;
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t heads = ctx.heads;
  const std::uint32_t kv_heads = ctx.kv_heads;
  const std::uint32_t head_dim = ctx.head_dim;
  const std::size_t attn = ctx.attn;
  const std::size_t kv = ctx.kv;
  const std::uint32_t n_expert = ctx.n_expert;
  const std::uint32_t n_route = ctx.n_route;
  const std::uint32_t n_exec = ctx.n_exec;
  const bool qfold = ctx.qfold;
  const bool mixnorm = ctx.mixnorm;
  const bool copyfold = ctx.copyfold;
  const std::size_t expert_ff = ctx.expert_ff;
  const std::uint32_t width = ctx.width;
  const std::uint32_t extent = ctx.extent;
  const std::uint32_t window = ctx.window;
  const std::uint32_t max_context = ctx.max_context;
  const float eps = ctx.eps;
  const float inv_static = ctx.inv_static;
  const float inv_dynamic = ctx.inv_dynamic;
  const models::inkling2::KvGeometry& geometry = *ctx.geometry;
  __half* k_full = ctx.k_full;
  __half* v_full = ctx.v_full;
  __half* k_local = ctx.k_local;
  __half* v_local = ctx.v_local;
  const std::size_t full_slot_plane = ctx.full_slot_plane;
  const std::size_t local_slot_plane = ctx.local_slot_plane;
  const std::uint32_t local_rows = ctx.local_rows;
  float* conv_state_base = ctx.conv_state_base;
  const std::size_t conv_slot_floats = ctx.conv_slot_floats;
  InkDecodeProfile* profile = ctx.profile;
  const bool dump = ctx.dump;
    const auto& layer = weights.layers[entry.physical];
    const bool swa = config.LayerIsInklingSwa(entry.physical);
    const bool loop = entry.pass >= 1;
    // Q4 per-op dump: armed only at the target slot.
    const Inkling2OpDumpSink op_sink = GetInkling2OpDumpSink();
    const bool op_armed = !ctx.hooks_off &&
                          op_sink.base != nullptr &&
                          entry.slot == op_sink.slot;
    const std::uint32_t hidden32 = static_cast<std::uint32_t>(hidden);
    const std::uint32_t attn32 = static_cast<std::uint32_t>(attn);
    const std::uint32_t kv32 = static_cast<std::uint32_t>(kv);
    const std::uint32_t rel32 = static_cast<std::uint32_t>(
        static_cast<std::size_t>(config.relative_dims) * heads);

    // A re-entered pass restarts from the prelude output and takes the bank of
    // the previous pass: its block starts after the first core block start,
    // and the previous pass's final stream. The bank is copied out before the
    // block list is reset, because this pass overwrites those buffers.
    if (loop && entry.ip == config.loop_start) {
      if (blocks.size() < prelude_blocks.size() + 2 || !bank_out_ready) {
        throw std::runtime_error(
            "inkling2: re-entered pass has no bank (blocks=" +
            std::to_string(blocks.size()) + " prelude_blocks=" +
            std::to_string(prelude_blocks.size()) + " bank_out=" +
            std::to_string(bank_out_ready ? 1 : 0) + " slot=" +
            std::to_string(entry.slot) + " ip=" + std::to_string(entry.ip) +
            " pass=" + std::to_string(entry.pass) + ")");
      }
      // Copy-fold keeps the bank row itself (the pool does not reuse it) and
      // lets this slot's pre-attention readers use the prelude row. The
      // working stream s.hidden is overwritten later by the block-start
      // residual, which does not read the old values.
      if (copyfold) {
        bank_live = blocks.back();
      } else {
        InkProfOpen(profile, InkProfGroup::kOther, static_cast<int>(entry.slot));
        InkProfSplit(profile, "copy-bank");
        HIP_CHECK(hipMemcpyAsync(s.bank, blocks.back(), hidden * sizeof(float),
                                 hipMemcpyDeviceToDevice, arena.stream));
        InkProfCopy(profile);
        InkProfSplit(profile, "copy-hidden-prelude");
        HIP_CHECK(hipMemcpyAsync(s.hidden, s.prelude, hidden * sizeof(float),
                                 hipMemcpyDeviceToDevice, arena.stream));
        InkProfCopy(profile);
      }
      blocks = prelude_blocks;
    }
    // The cross-pass message is mixed per layer from the pass-fixed bank and
    // the previous pass output with THIS layer's message query (the reference
    // re-runs the bank mix inside every core layer of a re-entered pass).
    if (loop) {
      if (layer.loop_msg_query.empty()) {
        throw std::runtime_error("inkling2: loop layer has no message query");
      }
      float* bank_ptr = s.bank;
      if (copyfold && bank_live != nullptr) {
        bank_ptr = bank_live;
      }
      const Inkling2MixArgs bank_args = Inkling2MixOf({bank_ptr}, s.bank_out);
      InkProfOpen(profile, InkProfGroup::kNormsMix, static_cast<int>(entry.slot));
      InkProfSplit(profile, "mix-bank");
      if ((ctx.rows_skip & kRowsSkipG0BankMix) == 0) {
        LaunchInkling2DepthMix(bank_args,
                               static_cast<const float*>(layer.loop_msg_query.data),
                               s.msg, hidden, 4, kControlRmsEps, arena.stream);
      }
      InkProfKern(profile);
    }

    const bool restart = copyfold && loop && entry.ip == config.loop_start;
    if (restart && layer.attn_res_query.empty()) {
      throw std::runtime_error(
          "inkling2 copyfold: a loop-start layer has no attention mix query");
    }
    float* cur = s.hidden;
    float* inp_sa = restart ? s.prelude : s.hidden;
    // Debug tap: the residual entering this visit, before this slot's
    // in-place norms (inp_sa is that stream, including the copy-folded
    // loop restart). This is the hidden-state capture point; CopyLastHidden reads
    // arena.d_target_layer_features after the step.
    if (const auto tap_index = arena.GetTargetLayerCaptureIndex(visit);
        tap_index.has_value()) {
      if (ctx.tap_host_row != nullptr) {
        HIP_CHECK(hipMemcpyAsync(
            ctx.tap_host_row + (*tap_index * hidden), inp_sa,
            hidden * sizeof(float), hipMemcpyDeviceToHost, arena.stream));
      } else if (ctx.tap_dev_row != nullptr) {
        HIP_CHECK(hipMemcpyAsync(
            ctx.tap_dev_row + (*tap_index * hidden), inp_sa,
            hidden * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
      } else {
        HIP_CHECK(hipMemcpyAsync(
            arena.d_target_layer_features + (*tap_index * hidden), inp_sa,
            hidden * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
      }
    }
    ++visit;
    // A block start saves the stream before anything writes over it: the
    // attention-input norms below run in place on `cur`, and the reference
    // keeps the un-normed stream as the block candidate.
    const bool block_start = entry.ip % config.mix_block_size == 0;
    float* slot_block = nullptr;
    if (block_start) {
      if (blocks.size() >= 5) {
        throw std::runtime_error("inkling2: too many block starts");
      }
      if (copyfold) {
        if (block_hw >= block_cap) {
          throw std::runtime_error(
              "inkling2: block pool is short (hw=" + std::to_string(block_hw) +
              " cap=" + std::to_string(block_cap) + ")");
        }
        slot_block = s.blocks + static_cast<std::size_t>(block_hw) * hidden;
        ++block_hw;
      } else {
        slot_block = s.blocks + blocks.size() * hidden;
      }
      InkProfOpen(profile, InkProfGroup::kOther, static_cast<int>(entry.slot));
      InkProfSplit(profile, "copy-blockstart");
      HIP_CHECK(hipMemcpyAsync(slot_block, inp_sa, hidden * sizeof(float),
                               hipMemcpyDeviceToDevice, arena.stream));
      InkProfCopy(profile);
      // TRANSIENT i32 probe (revert after the run): corner print only now;
      // the table sums use dump index 18.
      if (dump) {
        if (entry.slot == 0 && (pos <= 2 || pos == 26)) {
          Inkling2ProbeKernel<<<1, 1, 0, arena.stream>>>(
              0, slot_block);
          Inkling2ProbeKernel<<<1, 1, 0, arena.stream>>>(
              1, static_cast<const float*>(layer.ffn_res_query.data));
        }
        // TRANSIENT i32 probe: per-step sums at every prefill position.
        if (entry.slot == 0) {
          Inkling2ProbeSumKernel<<<1, 1, 0, arena.stream>>>(
              0, pos, 10, slot_block, 2304);
        }
      }
    }
    // Which norm outputs a prepare would quantize. Computed before the mix
    // so that kernel can write the Q8 rows and the prepare launch is skipped.
    const std::size_t rel_n =
        static_cast<std::size_t>(config.relative_dims) * heads;
    const std::size_t conv_n = static_cast<std::size_t>(width) * kv_heads;
    int in0_fp4 = 0;
    if (InkFp4Consumer(layer.attn_q.type, attn, hidden)) {
      ++in0_fp4;
    }
    if (InkFp4Consumer(layer.attn_rel.type, rel_n, hidden)) {
      ++in0_fp4;
    }
    if (InkFp4Consumer(layer.attn_sink_proj.type, heads, hidden)) {
      ++in0_fp4;
    }
    if (InkFp4Consumer(layer.attn_gate.type, attn, hidden)) {
      ++in0_fp4;
    }
    int in1_fp4 = 0;
    if (InkFp4Consumer(layer.attn_k.type, kv, hidden)) {
      ++in1_fp4;
    }
    if (!swa && InkFp4Consumer(layer.attn_k_conv_proj.type, conv_n, hidden)) {
      ++in1_fp4;
    }
    int in2_fp4 = 0;
    if (InkFp4Consumer(layer.attn_v.type, kv, hidden)) {
      ++in2_fp4;
    }
    if (!swa && InkFp4Consumer(layer.attn_v_conv_proj.type, conv_n, hidden)) {
      ++in2_fp4;
    }
    const bool k_fp4 = InkFp4Consumer(layer.attn_k.type, kv, hidden);
    const bool v_fp4 = InkFp4Consumer(layer.attn_v.type, kv, hidden);
    const bool kv_list =
        InkProjListOn() && InkProjOncePart('b') && k_fp4 && v_fp4;
    const bool want0 = qfold && in0_fp4 >= 2 && InkProjOncePart('a');
    const bool want1 =
        qfold && ((in1_fp4 >= 2 && InkProjOncePart('b')) || kv_list);
    const bool want2 =
        qfold && ((in2_fp4 >= 2 && InkProjOncePart('b')) || kv_list);
    bool folded0 = false;
    bool folded1 = false;
    bool folded2 = false;
    auto take_fold = [&](bool want, int slot) {
      return InkQ8FoldOf(want, slot, hidden, arena.stream);
    };
    float* inputs[3] = {cur, cur, cur};
    bool attn_norm_done = false;
    const bool ctrl_fused = Inkling2CtrlFusedEnabled();
    const std::uint32_t hidden_u = static_cast<std::uint32_t>(hidden);
    if (!layer.attn_res_query.empty()) {
      // A local layer carries one query column and llama.cpp copies its mix
      // three times; a full layer carries three and mixes one per input. The
      // columns are separate buffers either way, because the cross-pass
      // control of a re-entered pass writes each input in place.
      // On a copy-folded loop start, inp_sa is the prelude row (same values
      // the hidden copy used to hold) and cur stays the writable stream.
      const Inkling2MixArgs mix_args = Inkling2MixOf(blocks, inp_sa);
      const float* res_query =
          static_cast<const float*>(layer.attn_res_query.data);
      InkProfOpen(profile, InkProfGroup::kNormsMix, static_cast<int>(entry.slot));
      if (swa && ctrl_fused && !loop) {
        // The physical pass norms the one mix and aliases the other two
        // inputs onto it, so the extra two mixes are not read. The three
        // Q8 slots are that one row (k/v prepares read the same values).
        const InkQ8Fold f0 =
            take_fold(want0, SUPERROC_FP4_Q8_SLOT_ATTN_NORM);
        const InkQ8Fold f1 = take_fold(want1, SUPERROC_FP4_Q8_SLOT_FFN_X);
        const InkQ8Fold f2 = take_fold(want2, SUPERROC_FP4_Q8_SLOT_FFN_H);
        InkProfSplit(profile, "mix-attn-rms");
        if ((ctx.rows_skip & kRowsSkipG0AttnMix) == 0) {
          LaunchInkling2DepthMixRms(
              mix_args, res_query, s.mix_out,
              static_cast<const float*>(layer.attn_norm.data), hidden_u, eps,
              arena.stream, f0.qs, f0.ds, f1.qs, f1.ds, f2.qs, f2.ds);
        }
        InkProfKern(profile);
        inputs[0] = inputs[1] = inputs[2] = s.mix_out;
        attn_norm_done = true;
        folded0 = f0.on;
        folded1 = f1.on;
        folded2 = f2.on;
      } else if (swa && ctrl_fused) {
        // Loop slots: control writes these three rows before the norm, so
        // the norm stays a later launch (fusing it here would norm the
        // pre-control values).
        InkProfSplit(profile, "mix-attn-copies");
        if ((ctx.rows_skip & kRowsSkipG0AttnMix) == 0) {
          LaunchInkling2DepthMixCopies(mix_args, res_query, s.mix_out, hidden_u, 3,
                                       eps, arena.stream);
        }
        InkProfKern(profile);
        for (std::uint32_t j = 0; j < 3; ++j) {
          inputs[j] = s.mix_out + static_cast<std::size_t>(j) * hidden;
        }
      } else if (swa) {
        for (std::uint32_t j = 0; j < 3; ++j) {
          LaunchInkling2DepthMix(mix_args, res_query,
                                 s.mix_out + static_cast<std::size_t>(j) * hidden,
                                 hidden, 1, eps, arena.stream);
          InkProfKern(profile);
        }
        for (std::uint32_t j = 0; j < 3; ++j) {
          inputs[j] = s.mix_out + static_cast<std::size_t>(j) * hidden;
        }
      } else if (!loop && mixnorm && ctrl_fused) {
        const InkQ8Fold f0 =
            take_fold(want0, SUPERROC_FP4_Q8_SLOT_ATTN_NORM);
        const InkQ8Fold f1 = take_fold(want1, SUPERROC_FP4_Q8_SLOT_FFN_X);
        const InkQ8Fold f2 = take_fold(want2, SUPERROC_FP4_Q8_SLOT_FFN_H);
        InkProfSplit(profile, "mix-norm-rows");
        if ((ctx.rows_skip & kRowsSkipG0AttnMix) == 0) {
          LaunchInkling2DepthMixRmsRows(
              mix_args, res_query, s.mix_out,
              static_cast<const float*>(layer.attn_q_inp_norm.data),
              static_cast<const float*>(layer.attn_k_inp_norm.data),
              static_cast<const float*>(layer.attn_v_inp_norm.data), 3, hidden_u,
              eps, arena.stream, f0.qs, f0.ds, f1.qs, f1.ds, f2.qs, f2.ds);
        }
        InkProfKern(profile);
        for (std::uint32_t j = 0; j < 3; ++j) {
          inputs[j] = s.mix_out + static_cast<std::size_t>(j) * hidden;
        }
        attn_norm_done = true;
        folded0 = f0.on;
        folded1 = f1.on;
        folded2 = f2.on;
      } else {
        // Loop full slots keep mix and norm apart: control is between them.
        InkProfSplit(profile, "mix-attn");
        if ((ctx.rows_skip & kRowsSkipG0AttnMix) == 0) {
          LaunchInkling2DepthMix(mix_args, res_query, s.mix_out, hidden, 3, eps,
                                 arena.stream);
        }
        InkProfKern(profile);
        for (std::uint32_t j = 0; j < 3; ++j) {
          inputs[j] = s.mix_out + static_cast<std::size_t>(j) * hidden;
        }
      }
    }
    SnapOpStage(op_sink, op_armed, 0, inputs[0], hidden32, arena.stream);
    SnapOpStage(op_sink, op_armed, 1, inputs[1], hidden32, arena.stream);
    SnapOpStage(op_sink, op_armed, 2, inputs[2], hidden32, arena.stream);
    if (loop) {
      InkProfOpen(profile, InkProfGroup::kControl, static_cast<int>(entry.slot));
      const bool distinct = inputs[0] != inputs[1] && inputs[0] != inputs[2] &&
                            inputs[1] != inputs[2];
      const bool fuse_ctrl =
          ctrl_fused && distinct &&
          Inkling2ControlFusedShapeOk(hidden_u, config.loop_gate_rank) &&
          InkPtr16(s.gate) && InkPtr16(s.ctrl_gate) && InkPtr16(s.ctrl_gain) &&
          InkPtr16(s.ctrl_forget) && InkPtr16(s.msg) && InkPtr16(inputs[0]) &&
          InkPtr16(inputs[1]) && InkPtr16(inputs[2]) &&
          InkCtrlTensorOk(layer.loop_ctrl_down[0]) &&
          InkCtrlTensorOk(layer.loop_ctrl_down[1]) &&
          InkCtrlTensorOk(layer.loop_ctrl_down[2]) &&
          InkCtrlTensorOk(layer.loop_ctrl_gain[0]) &&
          InkCtrlTensorOk(layer.loop_ctrl_gain[1]) &&
          InkCtrlTensorOk(layer.loop_ctrl_gain[2]) &&
          InkCtrlTensorOk(layer.loop_ctrl_forget[0]) &&
          InkCtrlTensorOk(layer.loop_ctrl_forget[1]) &&
          InkCtrlTensorOk(layer.loop_ctrl_forget[2]);
      if (fuse_ctrl) {
        const float* down_p[3];
        const float* gain_p[3];
        const float* forget_p[3];
        float* cur_p[3];
        const float* msg_p[3];
        for (std::uint32_t j = 0; j < 3; ++j) {
          down_p[j] = static_cast<const float*>(layer.loop_ctrl_down[j].data);
          gain_p[j] = static_cast<const float*>(layer.loop_ctrl_gain[j].data);
          forget_p[j] =
              static_cast<const float*>(layer.loop_ctrl_forget[j].data);
          cur_p[j] = inputs[j];
          msg_p[j] = s.msg + static_cast<std::size_t>(j) * hidden;
        }
        InkProfSplit(profile, "control-fused");
        if ((ctx.rows_skip & kRowsSkipG0Control) == 0) {
          LaunchInkling2ControlFused(
              down_p, gain_p, forget_p, cur_p, msg_p, 3, s.gate, s.ctrl_gate,
              s.ctrl_gain, s.ctrl_forget, config.loop_gate_rank, hidden_u,
              kControlRmsEps, arena.stream);
        }
        InkProfKern(profile, 3);
      } else {
        for (std::uint32_t j = 0; j < 3; ++j) {
          Inkling2Control(layer.loop_ctrl_down[j], layer.loop_ctrl_gain[j],
                          layer.loop_ctrl_forget[j], inputs[j],
                          s.msg + static_cast<std::size_t>(j) * hidden, s.gate,
                          s.ctrl_gate, s.ctrl_gain, s.ctrl_forget,
                          config.loop_gate_rank, hidden, arena.stream, profile);
        }
      }
      SnapOpStage(op_sink, op_armed, 28, inputs[0], hidden32, arena.stream);
    }

    // Attention input norms. A local layer of the physical pass normalizes
    // once and reuses; everywhere else the three inputs differ.
    if (!attn_norm_done) {
      InkProfOpen(profile, InkProfGroup::kNormsMix, static_cast<int>(entry.slot));
      if (swa && !loop) {
        const InkQ8Fold f0 = take_fold(want0, SUPERROC_FP4_Q8_SLOT_ATTN_NORM);
        if (f0.on) {
          if ((ctx.rows_skip & kRowsSkipG0Norms) == 0) {
            LaunchRMSNormQ8(inputs[0],
                            static_cast<const float*>(layer.attn_norm.data),
                            inputs[0], f0.qs, f0.ds, hidden, eps, arena.stream);
          }
          folded0 = true;
        } else {
          LaunchRMSNorm(inputs[0],
                        static_cast<const float*>(layer.attn_norm.data),
                        inputs[0], hidden, eps, arena.stream);
        }
        InkProfKern(profile);
        inputs[1] = inputs[2] = inputs[0];
      } else if (swa && ctrl_fused) {
        const float* gamma = static_cast<const float*>(layer.attn_norm.data);
        const InkQ8Fold f0 = take_fold(want0, SUPERROC_FP4_Q8_SLOT_ATTN_NORM);
        const InkQ8Fold f1 = take_fold(want1, SUPERROC_FP4_Q8_SLOT_FFN_X);
        const InkQ8Fold f2 = take_fold(want2, SUPERROC_FP4_Q8_SLOT_FFN_H);
        InkProfSplit(profile, "norm-attn-rows-swa");
        if ((ctx.rows_skip & kRowsSkipG0Norms) == 0) {
          LaunchInkling2RmsNormRows(inputs[0], gamma, inputs[1], gamma, inputs[2],
                                    gamma, 3, hidden_u, eps, arena.stream, f0.qs,
                                    f0.ds, f1.qs, f1.ds, f2.qs, f2.ds);
        }
        InkProfKern(profile);
        folded0 = f0.on;
        folded1 = f1.on;
        folded2 = f2.on;
      } else if (swa) {
        for (std::uint32_t j = 0; j < 3; ++j) {
          LaunchRMSNorm(inputs[j], static_cast<const float*>(layer.attn_norm.data),
                        inputs[j], hidden, eps, arena.stream);
          InkProfKern(profile);
        }
      } else if (ctrl_fused) {
        const InkQ8Fold f0 = take_fold(want0, SUPERROC_FP4_Q8_SLOT_ATTN_NORM);
        const InkQ8Fold f1 = take_fold(want1, SUPERROC_FP4_Q8_SLOT_FFN_X);
        const InkQ8Fold f2 = take_fold(want2, SUPERROC_FP4_Q8_SLOT_FFN_H);
        InkProfSplit(profile, "norm-attn-rows");
        if ((ctx.rows_skip & kRowsSkipG0Norms) == 0) {
          LaunchInkling2RmsNormRows(
              inputs[0], static_cast<const float*>(layer.attn_q_inp_norm.data),
              inputs[1], static_cast<const float*>(layer.attn_k_inp_norm.data),
              inputs[2], static_cast<const float*>(layer.attn_v_inp_norm.data), 3,
              hidden_u, eps, arena.stream, f0.qs, f0.ds, f1.qs, f1.ds, f2.qs,
              f2.ds);
        }
        InkProfKern(profile);
        folded0 = f0.on;
        folded1 = f1.on;
        folded2 = f2.on;
      } else {
        LaunchRMSNorm(inputs[0],
                      static_cast<const float*>(layer.attn_q_inp_norm.data),
                      inputs[0], hidden, eps, arena.stream);
        InkProfKern(profile);
        LaunchRMSNorm(inputs[1],
                      static_cast<const float*>(layer.attn_k_inp_norm.data),
                      inputs[1], hidden, eps, arena.stream);
        InkProfKern(profile);
        LaunchRMSNorm(inputs[2],
                      static_cast<const float*>(layer.attn_v_inp_norm.data),
                      inputs[2], hidden, eps, arena.stream);
        InkProfKern(profile);
      }
    }
    SnapOpStage(op_sink, op_armed, 3, inputs[0], hidden32, arena.stream);
    SnapOpStage(op_sink, op_armed, 4, inputs[1], hidden32, arena.stream);
    SnapOpStage(op_sink, op_armed, 5, inputs[2], hidden32, arena.stream);
    float* in0 = inputs[0];
    float* in1 = inputs[1];
    float* in2 = inputs[2];

  row.attn_in[0] = in0;
  row.attn_in[1] = in1;
  row.attn_in[2] = in2;
  row.slot_block = slot_block;
  row.gate_done = false;
  row.conv_proj_done = false;
}

static void RunF2Single(QwenGpuArena& arena,
                       const models::QwenModelWeights& weights,
                       const models::inkling2::WalkEntry& entry,
                       Inkling2RowState& row,
                       const Inkling2StepCtx& ctx) {
  models::inkling2::Scratch& s = row.s;
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t heads = ctx.heads;
  const std::size_t attn = ctx.attn;
  const std::size_t kv = ctx.kv;
  const std::uint32_t kv_heads = ctx.kv_heads;
  const std::uint32_t width = ctx.width;
  const bool qfold = ctx.qfold;
  InkDecodeProfile* profile = ctx.profile;
  float* in0 = row.attn_in[0];
  float* in1 = row.attn_in[1];
  float* in2 = row.attn_in[2];
    // Which norm outputs a prepare would quantize. Computed before the mix
    // so that kernel can write the Q8 rows and the prepare launch is skipped.
    const std::size_t rel_n =
        static_cast<std::size_t>(config.relative_dims) * heads;
    const std::size_t conv_n = static_cast<std::size_t>(width) * kv_heads;
    int in0_fp4 = 0;
    if (InkFp4Consumer(layer.attn_q.type, attn, hidden)) {
      ++in0_fp4;
    }
    if (InkFp4Consumer(layer.attn_rel.type, rel_n, hidden)) {
      ++in0_fp4;
    }
    if (InkFp4Consumer(layer.attn_sink_proj.type, heads, hidden)) {
      ++in0_fp4;
    }
    if (InkFp4Consumer(layer.attn_gate.type, attn, hidden)) {
      ++in0_fp4;
    }
    int in1_fp4 = 0;
    if (InkFp4Consumer(layer.attn_k.type, kv, hidden)) {
      ++in1_fp4;
    }
    if (!swa && InkFp4Consumer(layer.attn_k_conv_proj.type, conv_n, hidden)) {
      ++in1_fp4;
    }
    int in2_fp4 = 0;
    if (InkFp4Consumer(layer.attn_v.type, kv, hidden)) {
      ++in2_fp4;
    }
    if (!swa && InkFp4Consumer(layer.attn_v_conv_proj.type, conv_n, hidden)) {
      ++in2_fp4;
    }
    const bool k_fp4 = InkFp4Consumer(layer.attn_k.type, kv, hidden);
    const bool v_fp4 = InkFp4Consumer(layer.attn_v.type, kv, hidden);
    const bool kv_list =
        InkProjListOn() && InkProjOncePart('b') && k_fp4 && v_fp4;
    const bool want0 = qfold && in0_fp4 >= 2 && InkProjOncePart('a');
    const bool want1 =
        qfold && ((in1_fp4 >= 2 && InkProjOncePart('b')) || kv_list);
    const bool want2 =
        qfold && ((in2_fp4 >= 2 && InkProjOncePart('b')) || kv_list);
    bool folded0 = false;
    bool folded1 = false;
    bool folded2 = false;
    auto take_fold = [&](bool want, int slot) {
      return InkQ8FoldOf(want, slot, hidden, arena.stream);
    };
    // The producer already wrote these slots with the same per-block
    // quant (superroc_fp4_q8_1_quant_block), so a prepare would re-write
    // identical bytes. Only take the fold where the producer actually ran.
    const bool qfold_use = Inkling2QfoldUse();
    const InkQ8FoldPlan g0_fold =
        InkQ8FoldPlanForG0(qfold_use, weights, entry, ctx);
    if (g0_fold.slot0) {
      folded0 = take_fold(want0, SUPERROC_FP4_Q8_SLOT_ATTN_NORM).on;
    }
    if (g0_fold.slot1) {
      folded1 = take_fold(want1, SUPERROC_FP4_Q8_SLOT_FFN_X).on;
    }
    if (g0_fold.slot2) {
      folded2 = take_fold(want2, SUPERROC_FP4_Q8_SLOT_FFN_H).on;
    }
    if (folded0) {
      InkQ8FoldSlotCheck(in0, hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM,
                         arena.stream);
    }
    InkProfOpen(profile, InkProfGroup::kProjections, static_cast<int>(entry.slot));
    // Prepare an input only when >= 2 of its consumers are ROCmFP4 with an
    // accepted shape. Otherwise every matrix of that input is LaunchGEMV.
    // in0: q, rel, sink, gate. in1: k, and k_conv_proj only when this slot
    // runs it. in2: v, and v_conv_proj the same way.
    // rel_n, conv_n, the fp4 counts and kv_list were computed before the mix
    // so the norm kernel could write those Q8 rows. folded* means that write
    // already happened with the same quant arithmetic; skip InkPrepareAct.
    const bool in0_ready =
        in0_fp4 >= 2 && InkProjOncePart('a') &&
        (folded0 ||
         InkPrepareAct(in0, hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM, arena.stream,
                       profile));
    // Bit 4 moves the k/v prepares up so q+rel+gate+k+v can share one
    // list launch instead of two. Nothing between them and the launch
    // writes ATTN_NORM, FFN_X or FFN_H: the in0 prepare writes ATTN_NORM
    // only, the in0 list only reads it, and the fold checks only read
    // the slots (their reference quant writes GENERIC, whose next writer
    // is this layer's attn-out prepare).
    const bool list5bit = Inkling2Rows2NoGather();
    bool in1_ready = false;
    bool in2_ready = false;
    bool k5_ready = false;
    bool v5_ready = false;
    if (list5bit && kv_list) {
      k5_ready = folded1 || InkPrepareAct(in1, hidden, SUPERROC_FP4_Q8_SLOT_FFN_X,
                                          arena.stream, profile);
      v5_ready = folded2 || InkPrepareAct(in2, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                                          arena.stream, profile);
      if (in1_fp4 >= 2) {
        in1_ready = k5_ready;
      }
      if (in2_fp4 >= 2) {
        in2_ready = v5_ready;
      }
      if (folded1) {
        InkQ8FoldSlotCheck(in1, hidden, SUPERROC_FP4_Q8_SLOT_FFN_X,
                           arena.stream);
      }
      if (folded2) {
        InkQ8FoldSlotCheck(in2, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                           arena.stream);
      }
    }
    // q, rel, and gate read only in0. s.gate is not read until the sigmoid
    // after attention, and nothing before that sigmoid writes it, so gate
    // can share this launch. Sink stays at its old call.
    bool q_done = false;
    bool rel_done = false;
    bool gate_done = false;
    bool kv_done = false;
    // Bit 4: q+rel+gate+k+v in one list call instead of two (q+rel+gate,
    // then k+v). Biggest matrices first, the small ones last.
    bool five_done = false;
    if (list5bit && in0_ready && k5_ready && v5_ready) {
      InkListMat five[5];
      int nfive = 0;
      bool take5_q = false;
      bool take5_gate = false;
      bool take5_rel = false;
      if (InkFp4Consumer(layer.attn_q.type, attn, hidden)) {
        five[nfive++] =
            InkListMat{layer.attn_q.data, layer.attn_q.type, s.q, attn,
                       hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM};
        take5_q = true;
      }
      if (InkFp4Consumer(layer.attn_gate.type, attn, hidden)) {
        five[nfive++] =
            InkListMat{layer.attn_gate.data, layer.attn_gate.type, s.gate,
                       attn, hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM};
        take5_gate = true;
      }
      five[nfive++] = InkListMat{layer.attn_k.data, layer.attn_k.type, s.k, kv,
                                 hidden, SUPERROC_FP4_Q8_SLOT_FFN_X};
      five[nfive++] = InkListMat{layer.attn_v.data, layer.attn_v.type, s.v, kv,
                                 hidden, SUPERROC_FP4_Q8_SLOT_FFN_H};
      if (InkFp4Consumer(layer.attn_rel.type, rel_n, hidden)) {
        five[nfive++] =
            InkListMat{layer.attn_rel.data, layer.attn_rel.type, s.rel, rel_n,
                       hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM};
        take5_rel = true;
      }
      if (take5_q && take5_gate && take5_rel && nfive == 5 &&
          InkGemvList(five, 5, arena.stream, profile)) {
        five_done = true;
        q_done = true;
        rel_done = true;
        gate_done = true;
        kv_done = true;
        in1_ready = true;
        in2_ready = true;
      }
    }
    if (!five_done && in0_ready) {
      InkListMat mats[3];
      int nmat = 0;
      bool take_q = false;
      bool take_rel = false;
      bool take_gate = false;
      if (InkFp4Consumer(layer.attn_q.type, attn, hidden)) {
        mats[nmat++] = InkListMat{layer.attn_q.data, layer.attn_q.type, s.q,
                                  attn, hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM};
        take_q = true;
      }
      if (InkFp4Consumer(layer.attn_rel.type, rel_n, hidden)) {
        mats[nmat++] =
            InkListMat{layer.attn_rel.data, layer.attn_rel.type, s.rel, rel_n,
                       hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM};
        take_rel = true;
      }
      if (InkFp4Consumer(layer.attn_gate.type, attn, hidden)) {
        mats[nmat++] =
            InkListMat{layer.attn_gate.data, layer.attn_gate.type, s.gate, attn,
                       hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM};
        take_gate = true;
      }
      InkProfSplit(profile, "proj-list");
      if (nmat >= 2 && InkGemvList(mats, nmat, arena.stream, profile)) {
        q_done = take_q;
        rel_done = take_rel;
        gate_done = take_gate;
      }
    }
    if (!q_done) {
      InkProfSplit(profile, "proj-q-endpoint");
      InkGemvShared(layer.attn_q.data, layer.attn_q.type, in0, s.q, attn, hidden,
                    SUPERROC_FP4_Q8_SLOT_ATTN_NORM, in0_ready, arena.stream);
      InkProfKern(profile);
    }
    // k and v are different inputs. Fuse them only when both are ROCmFP4:
    // prepare FFN_X and FFN_H, then one launch with a slot index per matrix.
    // LIST=0 keeps today's order (prepare-if-count>=2, then one GEMV each).
    // kv_list, in1_fp4 and in2_fp4 were computed with the fold flags above.
    if (!five_done && !kv_list) {
      if (in1_fp4 >= 2 && InkProjOncePart('b')) {
        in1_ready = folded1 ||
                    InkPrepareAct(in1, hidden, SUPERROC_FP4_Q8_SLOT_FFN_X,
                                  arena.stream, profile);
      }
      if (folded1) {
        InkQ8FoldSlotCheck(in1, hidden, SUPERROC_FP4_Q8_SLOT_FFN_X,
                           arena.stream);
      }
      InkGemvShared(layer.attn_k.data, layer.attn_k.type, in1, s.k, kv, hidden,
                    SUPERROC_FP4_Q8_SLOT_FFN_X, in1_ready, arena.stream);
      InkProfKern(profile);
      if (in2_fp4 >= 2 && InkProjOncePart('b')) {
        in2_ready = folded2 ||
                    InkPrepareAct(in2, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                                  arena.stream, profile);
      }
      if (folded2) {
        InkQ8FoldSlotCheck(in2, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                           arena.stream);
      }
      InkGemvShared(layer.attn_v.data, layer.attn_v.type, in2, s.v, kv, hidden,
                    SUPERROC_FP4_Q8_SLOT_FFN_H, in2_ready, arena.stream);
      InkProfKern(profile);
    } else if (!five_done) {
      // Nothing between these prepares and the launch writes FFN_X or FFN_H.
      // The in0 list only reads ATTN_NORM. A q that missed the list is a slot
      // read of ATTN_NORM or a LaunchGEMV, and LaunchGEMV's quant uses GENERIC.
      // folded1/folded2 already wrote those slots inside the norm kernel.
      // Bit 4 already ran the prepares and checks up front; reuse them.
      const bool k_ready =
          list5bit ? k5_ready
                   : (folded1 || InkPrepareAct(in1, hidden,
                                               SUPERROC_FP4_Q8_SLOT_FFN_X,
                                               arena.stream, profile));
      const bool v_ready =
          list5bit ? v5_ready
                   : (folded2 || InkPrepareAct(in2, hidden,
                                               SUPERROC_FP4_Q8_SLOT_FFN_H,
                                               arena.stream, profile));
      if (in1_fp4 >= 2) {
        in1_ready = k_ready;
      }
      if (in2_fp4 >= 2) {
        in2_ready = v_ready;
      }
      if (folded1 && !list5bit) {
        InkQ8FoldSlotCheck(in1, hidden, SUPERROC_FP4_Q8_SLOT_FFN_X,
                           arena.stream);
      }
      if (folded2 && !list5bit) {
        InkQ8FoldSlotCheck(in2, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                           arena.stream);
      }
      if (k_ready && v_ready) {
        const InkListMat kv_mats[2] = {
            {layer.attn_k.data, layer.attn_k.type, s.k, kv, hidden,
             SUPERROC_FP4_Q8_SLOT_FFN_X},
            {layer.attn_v.data, layer.attn_v.type, s.v, kv, hidden,
             SUPERROC_FP4_Q8_SLOT_FFN_H},
        };
        kv_done = InkGemvList(kv_mats, 2, arena.stream, profile);
        if (!kv_done) {
          InkGemvShared(layer.attn_k.data, layer.attn_k.type, in1, s.k, kv,
                        hidden, SUPERROC_FP4_Q8_SLOT_FFN_X, true, arena.stream);
          InkProfKern(profile);
          InkGemvShared(layer.attn_v.data, layer.attn_v.type, in2, s.v, kv,
                        hidden, SUPERROC_FP4_Q8_SLOT_FFN_H, true,
                        arena.stream);
          InkProfKern(profile);
          kv_done = true;
        }
      }
      if (!kv_done) {
        InkGemvShared(layer.attn_k.data, layer.attn_k.type, in1, s.k, kv,
                      hidden, SUPERROC_FP4_Q8_SLOT_FFN_X, in1_ready,
                      arena.stream);
        InkProfKern(profile);
        InkGemvShared(layer.attn_v.data, layer.attn_v.type, in2, s.v, kv,
                      hidden, SUPERROC_FP4_Q8_SLOT_FFN_H, in2_ready,
                      arena.stream);
        InkProfKern(profile);
      }
    }
    if (!rel_done) {
      InkGemvShared(layer.attn_rel.data, layer.attn_rel.type, in0, s.rel,
                    static_cast<std::size_t>(config.relative_dims) * heads,
                    hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM, in0_ready,
                    arena.stream);
      InkProfKern(profile);
    }

  row.in0_ready = in0_ready;
  row.in1_ready = in1_ready;
  row.in2_ready = in2_ready;
  row.gate_done = gate_done;
}

static void RunF2Readys(QwenGpuArena& arena,
                            const models::QwenModelWeights& weights,
                            const models::inkling2::WalkEntry& entry,
                            Inkling2RowState& row,
                            const Inkling2StepCtx& ctx,
                            const InkRowsFoldF2& rows_fold) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t heads = ctx.heads;
  const std::size_t attn = ctx.attn;
  const std::size_t kv = ctx.kv;
  const std::uint32_t kv_heads = ctx.kv_heads;
  const std::uint32_t width = ctx.width;
  const bool qfold = ctx.qfold;
  InkDecodeProfile* profile = ctx.profile;
  float* in0 = row.attn_in[0];
  float* in1 = row.attn_in[1];
  float* in2 = row.attn_in[2];
    // Which norm outputs a prepare would quantize. Computed before the mix
    // so that kernel can write the Q8 rows and the prepare launch is skipped.
    const std::size_t rel_n =
        static_cast<std::size_t>(config.relative_dims) * heads;
    const std::size_t conv_n = static_cast<std::size_t>(width) * kv_heads;
    int in0_fp4 = 0;
    if (InkFp4Consumer(layer.attn_q.type, attn, hidden)) {
      ++in0_fp4;
    }
    if (InkFp4Consumer(layer.attn_rel.type, rel_n, hidden)) {
      ++in0_fp4;
    }
    if (InkFp4Consumer(layer.attn_sink_proj.type, heads, hidden)) {
      ++in0_fp4;
    }
    if (InkFp4Consumer(layer.attn_gate.type, attn, hidden)) {
      ++in0_fp4;
    }
    int in1_fp4 = 0;
    if (InkFp4Consumer(layer.attn_k.type, kv, hidden)) {
      ++in1_fp4;
    }
    if (!swa && InkFp4Consumer(layer.attn_k_conv_proj.type, conv_n, hidden)) {
      ++in1_fp4;
    }
    int in2_fp4 = 0;
    if (InkFp4Consumer(layer.attn_v.type, kv, hidden)) {
      ++in2_fp4;
    }
    if (!swa && InkFp4Consumer(layer.attn_v_conv_proj.type, conv_n, hidden)) {
      ++in2_fp4;
    }
    const bool k_fp4 = InkFp4Consumer(layer.attn_k.type, kv, hidden);
    const bool v_fp4 = InkFp4Consumer(layer.attn_v.type, kv, hidden);
    const bool kv_list =
        InkProjListOn() && InkProjOncePart('b') && k_fp4 && v_fp4;
    const bool want0 = qfold && in0_fp4 >= 2 && InkProjOncePart('a');
    const bool want1 =
        qfold && ((in1_fp4 >= 2 && InkProjOncePart('b')) || kv_list);
    const bool want2 =
        qfold && ((in2_fp4 >= 2 && InkProjOncePart('b')) || kv_list);
    bool folded0 = false;
    bool folded1 = false;
    bool folded2 = false;
    auto take_fold = [&](bool want, int slot) {
      return InkQ8FoldOf(want, slot, hidden, arena.stream);
    };
    // The producer already wrote these slots with the same per-block
    // quant (superroc_fp4_q8_1_quant_block), so a prepare would re-write
    // identical bytes. Only take the fold where the producer actually ran.
    const bool qfold_use = Inkling2QfoldUse();
    const InkQ8FoldPlan g0_fold =
        InkQ8FoldPlanForG0(qfold_use, weights, entry, ctx);
    if (g0_fold.slot0) {
      folded0 = take_fold(want0, SUPERROC_FP4_Q8_SLOT_ATTN_NORM).on;
    }
    if (g0_fold.slot1) {
      folded1 = take_fold(want1, SUPERROC_FP4_Q8_SLOT_FFN_X).on;
    }
    if (g0_fold.slot2) {
      folded2 = take_fold(want2, SUPERROC_FP4_Q8_SLOT_FFN_H).on;
    }
    // The slot check reads the shared slot, which the rows fold leaves
    // invalid (its Q8 lives per row); skip it for rows-folded inputs.
    if (folded0 && !rows_fold.in0) {
      InkQ8FoldSlotCheck(in0, hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM,
                         arena.stream);
    }
    // rows folds: a folded input's Q8 lives in its per-row fold buffer
    // (the rows GEMV reads it via verify_m_q), so no shared-slot prepare
    // launches. The shared slot is left invalid, hence inJ_ready = false:
    // every fallback slot consumer then takes its unprepared (own-quant)
    // launch, which is always correct.
    if (rows_fold.in0) {
      folded0 = true;
    }
    if (rows_fold.in1) {
      folded1 = true;
    }
    if (rows_fold.in2) {
      folded2 = true;
    }
    const bool in0_ready =
        !rows_fold.in0 && in0_fp4 >= 2 && InkProjOncePart('a') &&
        (folded0 ||
         InkPrepareAct(in0, hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM, arena.stream,
                       profile));
    bool in1_ready = false;
    bool in2_ready = false;
    if (!rows_fold.in1 && !rows_fold.in2) {
    if (!kv_list) {
      if (in1_fp4 >= 2 && InkProjOncePart('b')) {
        in1_ready = folded1 ||
                    InkPrepareAct(in1, hidden, SUPERROC_FP4_Q8_SLOT_FFN_X,
                                  arena.stream, profile);
      }
      if (in2_fp4 >= 2 && InkProjOncePart('b')) {
        in2_ready = folded2 ||
                    InkPrepareAct(in2, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                                  arena.stream, profile);
      }
    }
    else {
      const bool k_ready =
          folded1 || InkPrepareAct(in1, hidden, SUPERROC_FP4_Q8_SLOT_FFN_X,
                                   arena.stream, profile);
      const bool v_ready =
          folded2 || InkPrepareAct(in2, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                                   arena.stream, profile);
      if (in1_fp4 >= 2) {
        in1_ready = k_ready;
      }
      if (in2_fp4 >= 2) {
        in2_ready = v_ready;
      }
    }
    }
    if (folded1 && !rows_fold.in1) {
      InkQ8FoldSlotCheck(in1, hidden, SUPERROC_FP4_Q8_SLOT_FFN_X,
                         arena.stream);
    }
    if (folded2 && !rows_fold.in2) {
      InkQ8FoldSlotCheck(in2, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                         arena.stream);
    }
  row.in0_ready = in0_ready;
  row.in1_ready = in1_ready;
  row.in2_ready = in2_ready;
}

static void RunSite_F2(QwenGpuArena& arena,
                         const models::QwenModelWeights& weights,
                         const models::inkling2::WalkEntry& entry,
                         Inkling2RowState* rows, std::uint32_t nrows,
                         const Inkling2StepCtx& ctx) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t heads = ctx.heads;
  const std::size_t attn = ctx.attn;
  const std::size_t kv = ctx.kv;
  const std::size_t rel_n =
      static_cast<std::size_t>(config.relative_dims) * heads;
  hipStream_t stream = arena.stream;
  InkDecodeProfile* profile = ctx.profile;
  const std::uint32_t mask = Inkling2RowsMulti();
  if ((mask & 2u) == 0u || nrows < 2) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
      RunF2Single(arena, weights, entry, rows[r], ctx);
    }
    return;
  }
  // QFOLD_USE: row-independent fold decision shared with the rows G0
  // producers (which wrote the per-row fold buffers when this is set).
  const InkRowsFoldF2 fold = InkRowsFoldF2For(weights, entry, ctx, nrows);
  for (std::uint32_t r = 0; r < nrows; ++r) {
    RunF2Readys(arena, weights, entry, rows[r], ctx, fold);
  }
  const bool no_gather = Inkling2Rows2NoGather();
  const std::uint32_t x_stride_nc =
      no_gather && nrows >= 2 && !fold.in0
          ? Inkling2RowsStride(rows[1].attn_in[0], rows[0].attn_in[0])
          : 0;
  // The rows' attn inputs are strided mix-buffer slices; gather contiguous
  // unless ROWS2 bit 4 gives the rows kernels base + stride directly.
  // Folded groups skip the staging: their Q8 already sits token-major in
  // the per-row fold buffers.
  if (!no_gather) {
    Inkling2RowsStageEnsure(hidden, static_cast<std::size_t>(nrows) * attn);
  }
  const float* x0 = fold.in0
                        ? nullptr
                        : (no_gather ? rows[0].attn_in[0]
                                     : Inkling2StageRowsInput(0, rows, nrows,
                                                              hidden, stream));
  const float* x1 = fold.in1
                        ? nullptr
                        : (no_gather ? rows[0].attn_in[1]
                                     : Inkling2StageRowsInput(1, rows, nrows,
                                                              hidden, stream));
  const float* x2 = fold.in2
                        ? nullptr
                        : (no_gather ? rows[0].attn_in[2]
                                     : Inkling2StageRowsInput(2, rows, nrows,
                                                              hidden, stream));
  const std::int8_t* q0 =
      fold.in0 ? g_ink_rows_q8_in[0].qs : nullptr;
  const float* d0 = fold.in0 ? g_ink_rows_q8_in[0].ds : nullptr;
  const std::int8_t* q1 =
      fold.in1 ? g_ink_rows_q8_in[1].qs : nullptr;
  const float* d1 = fold.in1 ? g_ink_rows_q8_in[1].ds : nullptr;
  const std::int8_t* q2 =
      fold.in2 ? g_ink_rows_q8_in[2].qs : nullptr;
  const float* d2 = fold.in2 ? g_ink_rows_q8_in[2].ds : nullptr;
  bool have_quant = false;
  // An 8-bit matrix takes none of the 4-bit forms below: it is read once for
  // all rows here, or once per row where that does not fit.
  const auto q80 = [&](const auto& mat, int in, float* y0, float* y1,
                       std::size_t m) {
    return InkQ80Rows(mat.type, mat.data,
                      {rows[0].attn_in[in], rows[1].attn_in[in]}, {y0, y1}, m,
                      hidden, nrows, stream);
  };
  // One launch for the five independent input projections (q, rel, gate,
  // k, v): same per-pair arithmetic as the five calls below, only the
  // launch is shared. Biggest matrices first. Falls back to the five
  // calls when the fold is partial, a matrix is not 100/101, or the gate
  // stride cannot express the strided write.
  const std::uint32_t list5_gate_stride =
      (no_gather && nrows >= 2)
          ? Inkling2RowsStride(rows[1].s.gate, rows[0].s.gate)
          : 0;
  bool list5_ok = false;
  // The second case is five Q8_0 projections: same items in the same order,
  // qtype 8, one superroc_q8_gemv_verify_list_q launch. Either case keeps
  // the other file's launches exactly as today.
  const bool fp4_five = InkFp4Consumer(layer.attn_q.type, attn, hidden) &&
                        InkFp4Consumer(layer.attn_rel.type, rel_n, hidden) &&
                        InkFp4Consumer(layer.attn_gate.type, attn, hidden) &&
                        InkFp4Consumer(layer.attn_k.type, kv, hidden) &&
                        InkFp4Consumer(layer.attn_v.type, kv, hidden);
  const bool q8_five = InkQ8List5For(weights, entry, ctx);
  if (Inkling2Rows2NoGather() && fold.in0 && fold.in1 && fold.in2 &&
      nrows >= 2 && nrows <= 8 && q0 != nullptr && d0 != nullptr &&
      q1 != nullptr && d1 != nullptr && q2 != nullptr && d2 != nullptr &&
      (fp4_five || q8_five)) {
    const int lq = RocmFp4Qtype(layer.attn_q.type);
    const int lr = RocmFp4Qtype(layer.attn_rel.type);
    const int lg = RocmFp4Qtype(layer.attn_gate.type);
    const int lk = RocmFp4Qtype(layer.attn_k.type);
    const int lv = RocmFp4Qtype(layer.attn_v.type);
    const int lik = static_cast<int>(hidden);
    const int lin_q = static_cast<int>(attn);
    const int lin_rel = static_cast<int>(rel_n);
    const int lin_kv = static_cast<int>(kv);
    const int lgs = static_cast<int>(list5_gate_stride);
    const bool fp4_types = (lq == 100 || lq == 101) &&
                             (lr == 100 || lr == 101) &&
                             (lg == 100 || lg == 101) &&
                             (lk == 100 || lk == 101) &&
                             (lv == 100 || lv == 101);
    const bool q8_types = q8_five && lq == SUPERROC_FP4_Q8_0 &&
                          lr == SUPERROC_FP4_Q8_0 && lg == SUPERROC_FP4_Q8_0 &&
                          lk == SUPERROC_FP4_Q8_0 && lv == SUPERROC_FP4_Q8_0;
    if ((fp4_types || q8_types) && lgs >= lin_q) {
      const superroc_fp4_verify_list_item mq = {lq,
                                                layer.attn_q.data,
                                                0,
                                                q0,
                                                d0,
                                                rows[0].s.q,
                                                lik,
                                                lin_q,
                                                lin_q};
      const superroc_fp4_verify_list_item mg = {lg,
                                                layer.attn_gate.data,
                                                0,
                                                q0,
                                                d0,
                                                rows[0].s.gate,
                                                lik,
                                                lin_q,
                                                lgs};
      const superroc_fp4_verify_list_item mk = {lk,
                                                layer.attn_k.data,
                                                0,
                                                q1,
                                                d1,
                                                rows[0].s.k,
                                                lik,
                                                lin_kv,
                                                lin_kv};
      const superroc_fp4_verify_list_item mv = {lv,
                                                layer.attn_v.data,
                                                0,
                                                q2,
                                                d2,
                                                rows[0].s.v,
                                                lik,
                                                lin_kv,
                                                lin_kv};
      const superroc_fp4_verify_list_item mr = {lr,
                                                layer.attn_rel.data,
                                                0,
                                                q0,
                                                d0,
                                                rows[0].s.rel,
                                                lik,
                                                lin_rel,
                                                lin_rel};
      superroc_fp4_verify_list_item mats[5];
      int nmat = 0;
      if (lin_rel >= lin_q) mats[nmat++] = mr;
      mats[nmat++] = mq;
      mats[nmat++] = mg;
      if (lin_rel < lin_q && lin_rel >= lin_kv) mats[nmat++] = mr;
      mats[nmat++] = mk;
      mats[nmat++] = mv;
      if (lin_rel < lin_kv) mats[nmat++] = mr;
      // Same items in the same order; only the entry differs by type.
      const int list_rc =
          q8_types ? superroc_q8_gemv_verify_list_q(5, mats,
                                                    static_cast<int>(nrows),
                                                    stream)
                   : superroc_fp4_gemv_verify_list_q(5, mats,
                                                     static_cast<int>(nrows),
                                                     stream);
      if (list_rc == SUPERROC_FP4_OK) {
        list5_ok = true;
      } else {
        Inkling2RowsFallbackOnce(1, q8_types ? "verify_list5_q8" : "verify_list5");
      }
    }
  }
  if (list5_ok) {
  }
  // in0 group (q, rel, gate share this input): the first FP4 member
  // quantizes, later members reuse. Order matches the single path's list.
  // Folded: every member reads the same per-row fold buffer.
  bool q_ok = list5_ok || (fold.in0 ? Inkling2GemmVerifyRowsQ(
                                  layer.attn_q.type, layer.attn_q.data, q0, d0,
                                  rows[0].s.q, attn, hidden, nrows, 1, stream)
                              : (no_gather
                                     ? Inkling2GemmVerifyRowsStrided(
                                           layer.attn_q.type,
                                           layer.attn_q.data, x0, x_stride_nc,
                                           rows[0].s.q,
                                           static_cast<std::uint32_t>(attn),
                                           attn, hidden, nrows, 1, stream)
                                     : Inkling2GemmVerifyRows(
                                           layer.attn_q.type,
                                           layer.attn_q.data, x0, rows[0].s.q,
                                           attn, hidden, nrows, have_quant, 1,
                                           stream)));
  if (q_ok) {
    have_quant = true;
  } else if (!q80(layer.attn_q, 0, rows[0].s.q, rows[1].s.q, attn)) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
      InkGemvShared(layer.attn_q.data, layer.attn_q.type, rows[r].attn_in[0],
                    rows[r].s.q, attn, hidden,
                    SUPERROC_FP4_Q8_SLOT_ATTN_NORM, rows[r].in0_ready, stream);
      InkProfKern(profile);
    }
  }
  bool rel_ok = list5_ok ||
      (fold.in0 ? Inkling2GemmVerifyRowsQ(
                     layer.attn_rel.type, layer.attn_rel.data, q0, d0,
                     rows[0].s.rel, rel_n, hidden, nrows, 1, stream)
               : (no_gather
                      ? Inkling2GemmVerifyRowsStrided(
                            layer.attn_rel.type, layer.attn_rel.data, x0,
                            x_stride_nc, rows[0].s.rel,
                            static_cast<std::uint32_t>(rel_n), rel_n, hidden,
                            nrows, 1, stream)
                      : Inkling2GemmVerifyRows(
                            layer.attn_rel.type, layer.attn_rel.data, x0,
                            rows[0].s.rel, rel_n, hidden, nrows, have_quant, 1,
                            stream)));
  if (rel_ok) {
    have_quant = true;
  } else if (!q80(layer.attn_rel, 0, rows[0].s.rel, rows[1].s.rel, rel_n)) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
      InkGemvShared(layer.attn_rel.data, layer.attn_rel.type,
                    rows[r].attn_in[0], rows[r].s.rel, rel_n, hidden,
                    SUPERROC_FP4_Q8_SLOT_ATTN_NORM, rows[r].in0_ready, stream);
      InkProfKern(profile);
    }
  }
  // s.gate rows stride 2*hidden (shared with the control path): ROWS2 bit 4
  // writes base + stride directly, no temp and no scatter launch.
  const std::uint32_t gate_stride_nc =
      no_gather ? Inkling2RowsStride(rows[1].s.gate, rows[0].s.gate) : 0;
  bool gate_ok = list5_ok;
  if (!list5_ok && no_gather) {
    gate_ok =
        fold.in0
            ? Inkling2GemmVerifyRowsQStrided(
                  layer.attn_gate.type, layer.attn_gate.data, q0, d0,
                  rows[0].s.gate, gate_stride_nc, attn, hidden, nrows, 1,
                  stream)
            : Inkling2GemmVerifyRowsStrided(
                  layer.attn_gate.type, layer.attn_gate.data, x0, x_stride_nc,
                  rows[0].s.gate, gate_stride_nc, attn, hidden, nrows, 1,
                  stream);
  } else if (!list5_ok) {
    gate_ok =
        fold.in0
            ? Inkling2GemmVerifyRowsQ(layer.attn_gate.type,
                                      layer.attn_gate.data, q0, d0,
                                      g_ink_rows_temp, attn, hidden, nrows, 1,
                                      stream)
            : Inkling2GemmVerifyRows(
                  layer.attn_gate.type, layer.attn_gate.data, x0,
                  g_ink_rows_temp, attn, hidden, nrows, have_quant, 1, stream);
  }
  if (gate_ok && !no_gather) {
    Inkling2RowDst8 dst = {};
    for (std::uint32_t r = 0; r < nrows; ++r) {
      dst.p[r] = rows[r].s.gate;
    }
    Inkling2LaunchScatterRows(g_ink_rows_temp, dst, nrows,
                              static_cast<std::uint32_t>(attn), stream);
  }
  if (gate_ok && no_gather && !list5_ok) {
  } else if (!gate_ok &&
             !q80(layer.attn_gate, 0, rows[0].s.gate, rows[1].s.gate, attn)) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
      InkGemvShared(layer.attn_gate.data, layer.attn_gate.type,
                    rows[r].attn_in[0], rows[r].s.gate, attn, hidden,
                    SUPERROC_FP4_Q8_SLOT_ATTN_NORM, rows[r].in0_ready, stream);
      InkProfKern(profile);
    }
  }
  for (std::uint32_t r = 0; r < nrows; ++r) {
    rows[r].gate_done = true;  // by one of the forms above
  }
  // k and v are solo groups (own inputs): quantize or per-row singles.
  // Folded: read the per-row fold buffer. ROWS2 bit 4 gives base + stride.
  const std::uint32_t x1_stride_nc =
      no_gather && !fold.in1 && nrows >= 2
          ? Inkling2RowsStride(rows[1].attn_in[1], rows[0].attn_in[1])
          : 0;
  const std::uint32_t x2_stride_nc =
      no_gather && !fold.in2 && nrows >= 2
          ? Inkling2RowsStride(rows[1].attn_in[2], rows[0].attn_in[2])
          : 0;
  auto f2_k_rows = [&]() -> bool {
    if (fold.in1) {
      return Inkling2GemmVerifyRowsQ(
          layer.attn_k.type, layer.attn_k.data, q1, d1, rows[0].s.k, kv,
          hidden, nrows, 1, stream);
    }
    if (no_gather) {
      return Inkling2GemmVerifyRowsStrided(
          layer.attn_k.type, layer.attn_k.data, x1, x1_stride_nc,
          rows[0].s.k, static_cast<std::uint32_t>(kv), kv, hidden, nrows, 1,
          stream);
    }
    return Inkling2GemmVerifyRows(layer.attn_k.type, layer.attn_k.data, x1,
                                  rows[0].s.k, kv, hidden, nrows, false, 1,
                                  stream);
  };
  if (!list5_ok && !f2_k_rows() &&
      !q80(layer.attn_k, 1, rows[0].s.k, rows[1].s.k, kv)) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
      InkGemvShared(layer.attn_k.data, layer.attn_k.type, rows[r].attn_in[1],
                    rows[r].s.k, kv, hidden, SUPERROC_FP4_Q8_SLOT_FFN_X,
                    rows[r].in1_ready, stream);
      InkProfKern(profile);
    }
  }
  auto f2_v_rows = [&]() -> bool {
    if (fold.in2) {
      return Inkling2GemmVerifyRowsQ(
          layer.attn_v.type, layer.attn_v.data, q2, d2, rows[0].s.v, kv,
          hidden, nrows, 1, stream);
    }
    if (no_gather) {
      return Inkling2GemmVerifyRowsStrided(
          layer.attn_v.type, layer.attn_v.data, x2, x2_stride_nc,
          rows[0].s.v, static_cast<std::uint32_t>(kv), kv, hidden, nrows, 1,
          stream);
    }
    return Inkling2GemmVerifyRows(layer.attn_v.type, layer.attn_v.data, x2,
                                  rows[0].s.v, kv, hidden, nrows, false, 1,
                                  stream);
  };
  if (!list5_ok && !f2_v_rows() &&
      !q80(layer.attn_v, 2, rows[0].s.v, rows[1].s.v, kv)) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
      InkGemvShared(layer.attn_v.data, layer.attn_v.type, rows[r].attn_in[2],
                    rows[r].s.v, kv, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                    rows[r].in2_ready, stream);
      InkProfKern(profile);
    }
  }
}

static void RunVisit_G1(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row,
                        const Inkling2StepCtx& ctx) {
  models::inkling2::Scratch& s = row.s;
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t kv_heads = ctx.kv_heads;
  const std::uint32_t head_dim = ctx.head_dim;
  const std::size_t kv = ctx.kv;
  const std::uint32_t width = ctx.width;
  const float inv_static = ctx.inv_static;
  const float inv_dynamic = ctx.inv_dynamic;
  float* conv_state_base = ctx.conv_state_base;
  const std::size_t conv_slot_floats = ctx.conv_slot_floats;
  InkDecodeProfile* profile = ctx.profile;
  const std::size_t conv_n = static_cast<std::size_t>(width) * kv_heads;
  const bool in1_ready = row.in1_ready;
  const bool in2_ready = row.in2_ready;
  float* in1 = row.attn_in[1];
  float* in2 = row.attn_in[2];
    const float* k_conv = static_cast<const float*>(layer.attn_k_conv.data);
    const float* v_conv = static_cast<const float*>(layer.attn_v_conv.data);
    float* slot_conv = conv_state_base + entry.slot * conv_slot_floats;
    // K+V in one launch per slot (same per-channel operations in the
    // same order; disjoint state and outputs). The two dynamic taps live
    // side by side in the doubled s.conv_tap buffer: the k projection
    // writes the first half, the v projection the second, so the fused
    // launch reads the same tap values the sequential launches saw.
    // SUPERROC_INK_CONV_FUSE=0 keeps the two separate launches. The fused
    // launch stays multi-block (8 blocks for the 2048 K+V channels).
    const bool conv_fuse = Inkling2ConvFuseEnabled();
    float* conv_tap_v = s.conv_tap + conv_n;
    if (swa) {
      InkProfOpen(profile, InkProfGroup::kConvs, static_cast<int>(entry.slot));
      if (conv_fuse) {
        if ((ctx.rows_skip & kRowsSkipG1Conv) == 0) {
          LaunchInkling2ConvKV(s.k, s.v, slot_conv,
                               models::inkling2::ConvSegK(),
                               models::inkling2::ConvSegV(config), k_conv,
                               v_conv, nullptr, nullptr, head_dim, s.k, s.v,
                               kv, width, inv_static, arena.stream);
        }
      } else {
        if ((ctx.rows_skip & kRowsSkipG1Conv) == 0) {
          LaunchInkling2Conv(s.k, slot_conv, models::inkling2::ConvSegK(),
                             k_conv, nullptr, head_dim, s.k, kv, width,
                             inv_static, arena.stream);
        }
        InkProfKern(profile);
        if ((ctx.rows_skip & kRowsSkipG1Conv) == 0) {
          LaunchInkling2Conv(s.v, slot_conv, models::inkling2::ConvSegV(config),
                             v_conv, nullptr, head_dim, s.v, kv, width,
                             inv_static, arena.stream);
        }
      }
      InkProfKern(profile);
    } else {
      if (!row.conv_proj_done) {
      InkProfOpen(profile, InkProfGroup::kProjections, static_cast<int>(entry.slot));
      InkGemvShared(layer.attn_k_conv_proj.data, layer.attn_k_conv_proj.type, in1,
                   s.conv_tap, width * kv_heads, hidden,
                   SUPERROC_FP4_Q8_SLOT_FFN_X, in1_ready, arena.stream);
      InkProfKern(profile);
      }
      if (conv_fuse) {
        // Both taps first: the fused K+V conv reads the V tap too, and the
        // v projection writes a different half of the doubled tap buffer
        // than the k projection, so the two GEMVs stay independent and the
        // fused launch sees this token's taps. Same values, same GEMV order
        // as the old path (k proj then v proj).
      if (!row.conv_proj_done) {
        InkProfOpen(profile, InkProfGroup::kProjections,
                    static_cast<int>(entry.slot));
        InkGemvShared(layer.attn_v_conv_proj.data,
                      layer.attn_v_conv_proj.type, in2, conv_tap_v,
                      width * kv_heads, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                      in2_ready, arena.stream);
        InkProfKern(profile);
      }
        InkProfOpen(profile, InkProfGroup::kConvs,
                    static_cast<int>(entry.slot));
        if ((ctx.rows_skip & kRowsSkipG1Conv) == 0) {
          LaunchInkling2ConvKV(s.k, s.v, slot_conv,
                               models::inkling2::ConvSegK(),
                               models::inkling2::ConvSegV(config), k_conv,
                               v_conv, s.conv_tap, conv_tap_v, head_dim, s.k,
                               s.v, kv, width, inv_dynamic, arena.stream);
        }
        InkProfKern(profile);
      } else {
        InkProfOpen(profile, InkProfGroup::kConvs,
                    static_cast<int>(entry.slot));
        if ((ctx.rows_skip & kRowsSkipG1Conv) == 0) {
          LaunchInkling2Conv(s.k, slot_conv, models::inkling2::ConvSegK(),
                             k_conv, s.conv_tap, head_dim, s.k, kv, width,
                             inv_dynamic, arena.stream);
        }
        InkProfKern(profile);
      if (!row.conv_proj_done) {
        InkProfOpen(profile, InkProfGroup::kProjections,
                    static_cast<int>(entry.slot));
        InkGemvShared(layer.attn_v_conv_proj.data,
                      layer.attn_v_conv_proj.type, in2, conv_tap_v,
                      width * kv_heads, hidden, SUPERROC_FP4_Q8_SLOT_FFN_H,
                      in2_ready, arena.stream);
        InkProfKern(profile);
      }
        InkProfOpen(profile, InkProfGroup::kConvs,
                    static_cast<int>(entry.slot));
        if ((ctx.rows_skip & kRowsSkipG1Conv) == 0) {
          LaunchInkling2Conv(s.v, slot_conv, models::inkling2::ConvSegV(config),
                             v_conv, conv_tap_v, head_dim, s.v, kv, width,
                             inv_dynamic, arena.stream);
        }
        InkProfKern(profile);
      }
    }
}

static void RunSite_F5a(QwenGpuArena& arena,
                           const models::QwenModelWeights& weights,
                           const models::inkling2::WalkEntry& entry,
                           Inkling2RowState* rows, std::uint32_t nrows,
                           const Inkling2StepCtx& ctx) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t kv_heads = ctx.kv_heads;
  const std::uint32_t width = ctx.width;
  const std::size_t conv_n = static_cast<std::size_t>(width) * kv_heads;
  hipStream_t stream = arena.stream;
  InkDecodeProfile* profile = ctx.profile;
  if (swa) {
    return;
  }
  const std::uint32_t mask = Inkling2RowsMulti();
  if ((mask & 16u) == 0u || nrows < 2) {
    return;
  }
  // ROWS2 bit 4: base + stride directly, no gather and no scatter.
  // s.conv_tap rows stride 2*conv_n (doubled tap buffer).
  const bool no_gather = Inkling2Rows2NoGather();
  const std::size_t x_stride_f5a =
      no_gather && nrows >= 2
          ? Inkling2RowsStride(rows[1].attn_in[1], rows[0].attn_in[1])
          : 0;
  const std::size_t tap_stride_f5a =
      no_gather && nrows >= 2
          ? Inkling2RowsStride(rows[1].s.conv_tap, rows[0].s.conv_tap)
          : 0;
  const float* x1 = nullptr;
  const float* x2 = nullptr;
  if (!no_gather) {
    Inkling2RowsStageEnsure(hidden, static_cast<std::size_t>(nrows) * conv_n);
    x1 = Inkling2StageRowsInput(1, rows, nrows, hidden, stream);
    x2 = Inkling2StageRowsInput(2, rows, nrows, hidden, stream);
  }
  // k_conv_proj.
  bool f5a_k_ok = false;
  if (no_gather) {
    f5a_k_ok = Inkling2GemmQ80RowsStrided(
        layer.attn_k_conv_proj.type, layer.attn_k_conv_proj.data,
        rows[0].attn_in[1], x_stride_f5a, rows[0].s.conv_tap, tap_stride_f5a,
        conv_n, hidden, nrows, 4, stream);
  } else {
    f5a_k_ok = Inkling2GemmQ80Rows(
        layer.attn_k_conv_proj.type, layer.attn_k_conv_proj.data, x1,
        g_ink_rows_temp, conv_n, hidden, nrows, 4, stream);
  }
  if (f5a_k_ok && !no_gather) {
    Inkling2RowDst8 dst = {};
    for (std::uint32_t r = 0; r < nrows; ++r) {
      dst.p[r] = rows[r].s.conv_tap;
    }
    Inkling2LaunchScatterRows(g_ink_rows_temp, dst, nrows,
                              static_cast<std::uint32_t>(conv_n), stream);
  }
  if (!f5a_k_ok) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
      InkGemvShared(layer.attn_k_conv_proj.data,
                    layer.attn_k_conv_proj.type, rows[r].attn_in[1],
                    rows[r].s.conv_tap, conv_n, hidden,
                    SUPERROC_FP4_Q8_SLOT_FFN_X, rows[r].in1_ready, stream);
      InkProfKern(profile);
    }
  }
  // v_conv_proj (second half of the doubled tap buffer).
  bool f5a_v_ok = false;
  if (no_gather) {
    const std::size_t x2_stride =
        nrows >= 2 ? Inkling2RowsStride(rows[1].attn_in[2], rows[0].attn_in[2])
                   : 0;
    f5a_v_ok = Inkling2GemmQ80RowsStrided(
        layer.attn_v_conv_proj.type, layer.attn_v_conv_proj.data,
        rows[0].attn_in[2], x2_stride, rows[0].s.conv_tap + conv_n,
        tap_stride_f5a, conv_n, hidden, nrows, 4, stream);
  } else {
    f5a_v_ok = Inkling2GemmQ80Rows(
        layer.attn_v_conv_proj.type, layer.attn_v_conv_proj.data, x2,
        g_ink_rows_temp, conv_n, hidden, nrows, 4, stream);
  }
  if (f5a_v_ok && !no_gather) {
    Inkling2RowDst8 dst = {};
    for (std::uint32_t r = 0; r < nrows; ++r) {
      dst.p[r] = rows[r].s.conv_tap + conv_n;
    }
    Inkling2LaunchScatterRows(g_ink_rows_temp, dst, nrows,
                              static_cast<std::uint32_t>(conv_n), stream);
  }
  if (!f5a_v_ok) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
      InkGemvShared(layer.attn_v_conv_proj.data,
                    layer.attn_v_conv_proj.type, rows[r].attn_in[2],
                    rows[r].s.conv_tap + conv_n, conv_n, hidden,
                    SUPERROC_FP4_Q8_SLOT_FFN_H, rows[r].in2_ready, stream);
      InkProfKern(profile);
    }
  }
  for (std::uint32_t r = 0; r < nrows; ++r) {
    rows[r].conv_proj_done = true;
  }
}

static void RunVisit_G2(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row,
                        const Inkling2StepCtx& ctx) {
  models::inkling2::Scratch& s = row.s;
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t heads = ctx.heads;
  const std::uint32_t kv_heads = ctx.kv_heads;
  const std::uint32_t head_dim = ctx.head_dim;
  const std::size_t attn = ctx.attn;
  const std::size_t kv = ctx.kv;
  const std::uint32_t extent = ctx.extent;
  const std::uint32_t window = ctx.window;
  const std::uint32_t max_context = ctx.max_context;
  const float eps = ctx.eps;
  InkDecodeProfile* profile = ctx.profile;
  const bool dump = ctx.dump;
  const std::uint32_t pos = row.pos;
  const Inkling2OpDumpSink op_sink = GetInkling2OpDumpSink();
  const bool op_armed = !ctx.hooks_off &&
                        op_sink.base != nullptr &&
                        entry.slot == op_sink.slot;
  const std::uint32_t hidden32 = static_cast<std::uint32_t>(hidden);
  const std::uint32_t attn32 = static_cast<std::uint32_t>(attn);
  const std::uint32_t kv32 = static_cast<std::uint32_t>(kv);
  const std::uint32_t rel32 = static_cast<std::uint32_t>(
      static_cast<std::size_t>(config.relative_dims) * heads);
    SnapOpStage(op_sink, op_armed, 10, s.k, kv32, arena.stream);
    SnapOpStage(op_sink, op_armed, 11, s.v, kv32, arena.stream);

    // Fused attention prologue (clips + tau) and the fused norm/kv/table
    // kernel, with the gate GEMV moved ahead of the attention kernel so the
    // V2 combine can apply the sigmoid. Every fused kernel runs the
    // same operations in the same order, so all buffer bits are identical;
    // the fusions still stay off when the probes are on because the gate changes
    // what is stored in s.attn, which the dump sums read.
    // SUPERROC_INK_ATTN_FUSE=0 keeps the old launches.
    const bool kUseAttnFuse = Inkling2UseAttnFuse();
    const bool fuse = kUseAttnFuse && !dump;
    const float tau =
        (!swa || fuse)
            ? Inkling2Tau(pos, config.log_scale_alpha, config.log_scale_floor)
            : 1.0F;
    InkProfOpen(profile, InkProfGroup::kAttention, static_cast<int>(entry.slot));
    if (fuse) {
      if ((ctx.rows_skip & kRowsSkipG2Prologue) == 0) {
        LaunchInkling2AttnPrologue(
            s.q, static_cast<const float*>(layer.attn_q_clip.data), s.k, s.rel,
            static_cast<const float*>(layer.attn_rel_clip.data), heads, kv_heads,
            head_dim, config.relative_dims, config.qk_clip,
            config.relative_clip, tau, !swa, arena.stream);
      }
      InkProfKern(profile);
    } else {
      LaunchInkling2L2Clip(s.q, static_cast<const float*>(layer.attn_q_clip.data),
                           s.q, heads, head_dim, config.qk_clip, arena.stream);
      InkProfKern(profile);
      LaunchInkling2L2Clip(s.k, nullptr, s.k, kv_heads, head_dim, config.qk_clip,
                           arena.stream);
      InkProfKern(profile);
      InkProfOpen(profile, InkProfGroup::kNormsMix, static_cast<int>(entry.slot));
      LaunchInkling2PerHeadRmsNorm(s.v, s.v, kv_heads, head_dim, eps,
                                   arena.stream);
      InkProfKern(profile);
      InkProfOpen(profile, InkProfGroup::kAttention, static_cast<int>(entry.slot));
      LaunchInkling2L2Clip(s.rel,
                           static_cast<const float*>(layer.attn_rel_clip.data),
                           s.rel, heads, config.relative_dims,
                           config.relative_clip, arena.stream);
      InkProfKern(profile);
    }
    // TRANSIENT i32 probe (revert after the run): K/V/kqv corners for all
    // slots at pos 0..2 (slot 0 keeps its extra pos-26 probes elsewhere).
    if (dump && pos <= 2) {
      Inkling2ProbeTagKernel<<<1, 1, 0, arena.stream>>>(
          entry.slot, pos, 5, s.k);
      Inkling2ProbeTagKernel<<<1, 1, 0, arena.stream>>>(
          entry.slot, pos, 6, s.v);
    }
    if (!swa && !fuse) {
      LaunchInkling2ScaleBy(s.q, static_cast<std::uint32_t>(attn), tau,
                            arena.stream);
      InkProfKern(profile);
      LaunchInkling2ScaleBy(
          s.rel, static_cast<std::uint32_t>(config.relative_dims) * heads, tau,
          arena.stream);
      InkProfKern(profile);
    }
    SnapOpStage(op_sink, op_armed, 12, s.q, attn32, arena.stream);
    SnapOpStage(op_sink, op_armed, 13, s.k, kv32, arena.stream);
    SnapOpStage(op_sink, op_armed, 14, s.v, kv32, arena.stream);
    SnapOpStage(op_sink, op_armed, 15, s.rel, rel32, arena.stream);

}

static void RunSite_F5b(QwenGpuArena& arena,
                           const models::QwenModelWeights& weights,
                           const models::inkling2::WalkEntry& entry,
                           Inkling2RowState* rows, std::uint32_t nrows,
                           const Inkling2StepCtx& ctx) {
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t heads = ctx.heads;
  hipStream_t stream = arena.stream;
  InkDecodeProfile* profile = ctx.profile;
  const std::uint32_t mask = Inkling2RowsMulti();
  const bool no_gather = Inkling2Rows2NoGather();
  if ((mask & 16u) != 0u && nrows >= 2 && no_gather) {
    const std::size_t x_stride =
        Inkling2RowsStride(rows[1].attn_in[0], rows[0].attn_in[0]);
    const std::size_t y_stride =
        Inkling2RowsStride(rows[1].s.sinks, rows[0].s.sinks);
    if (Inkling2GemmQ80RowsStrided(
            layer.attn_sink_proj.type, layer.attn_sink_proj.data,
            rows[0].attn_in[0], x_stride, rows[0].s.sinks, y_stride, heads,
            hidden, nrows, 4, stream)) {
      return;
    }
  }
  Inkling2RowsStageEnsure(hidden, 0);
  const float* x0 = (mask & 16u) != 0u && nrows >= 2 && !no_gather
                        ? Inkling2StageRowsInput(0, rows, nrows, hidden, stream)
                        : rows[0].attn_in[0];
  if ((mask & 16u) != 0u && nrows >= 2 && !no_gather &&
      Inkling2GemmQ80Rows(layer.attn_sink_proj.type,
                          layer.attn_sink_proj.data, x0,
                          rows[0].s.sinks, heads, hidden, nrows, 4, stream)) {
    return;
  }
  if ((mask & 16u) != 0u && nrows >= 2) {
    Inkling2RowsFallbackOnce(4, "sink-single");
  }
  for (std::uint32_t r = 0; r < nrows; ++r) {
    InkProfOpen(profile, InkProfGroup::kProjections,
                static_cast<int>(entry.slot));
    InkGemvShared(layer.attn_sink_proj.data, layer.attn_sink_proj.type,
                  rows[r].attn_in[0], rows[r].s.sinks, heads, hidden,
                  SUPERROC_FP4_Q8_SLOT_ATTN_NORM, rows[r].in0_ready, stream);
    InkProfKern(profile);
  }
}

static void RunVisit_G3(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row,
                        const Inkling2StepCtx& ctx) {
  models::inkling2::Scratch& s = row.s;
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t heads = ctx.heads;
  const std::uint32_t kv_heads = ctx.kv_heads;
  const std::uint32_t head_dim = ctx.head_dim;
  const std::size_t attn = ctx.attn;
  const std::uint32_t extent = ctx.extent;
  const std::uint32_t window = ctx.window;
  const std::uint32_t max_context = ctx.max_context;
  const float eps = ctx.eps;
  InkDecodeProfile* profile = ctx.profile;
  const bool dump = ctx.dump;
  const std::uint32_t pos = row.pos;
  const models::inkling2::KvGeometry& geometry = *ctx.geometry;
  __half* k_full = ctx.k_full;
  __half* v_full = ctx.v_full;
  __half* k_local = ctx.k_local;
  __half* v_local = ctx.v_local;
  const std::size_t full_slot_plane = ctx.full_slot_plane;
  const std::size_t local_slot_plane = ctx.local_slot_plane;
  const std::uint32_t local_rows = ctx.local_rows;
  const bool in0_ready = row.in0_ready;
  float* in0 = row.attn_in[0];
  const bool loop = entry.pass >= 1;
  const bool copyfold = ctx.copyfold;
  float* cur = s.hidden;
  const bool restart = copyfold && loop && entry.ip == config.loop_start;
  float* inp_sa = restart ? s.prelude : s.hidden;
  const bool fuse = Inkling2UseAttnFuse() && !dump;
  // QFOLD_ATTN: this visit's attention rewrites s.attn and, when it could,
  // the GENERIC Q8_1 slot. Clear the flag; the launch below sets it.
  row.attn_q8_ready = false;
  const std::uint32_t hidden32 = static_cast<std::uint32_t>(hidden);
  const std::uint32_t attn32 = static_cast<std::uint32_t>(attn);
  const std::uint32_t rel32 = static_cast<std::uint32_t>(
      static_cast<std::size_t>(config.relative_dims) * heads);
    // The slot's own cache: full slots keep a linear row per position, local
    // slots a ring of window + one prompt chunk (F16 planes shared with
    // prefill; 2048, or 4096 via SUPERROC_INK_PREFILL_CHUNK).
    const bool is_local =
        geometry.local_ordinal[entry.slot] != 0xff;
    const std::uint32_t ordinal = is_local
                                      ? geometry.local_ordinal[entry.slot]
                                      : geometry.full_ordinal[entry.slot];
    if (ordinal == 0xff) {
      throw std::runtime_error("inkling2: cache slot has no plane ordinal");
    }
    const std::uint32_t plane_rows = is_local ? local_rows : max_context;
    const std::size_t slot_plane = is_local ? local_slot_plane : full_slot_plane;
    __half* k_base = (is_local ? k_local : k_full) +
                     static_cast<std::size_t>(ordinal) * slot_plane;
    __half* v_base = (is_local ? v_local : v_full) +
                     static_cast<std::size_t>(ordinal) * slot_plane;
    if (fuse) {
      // The gate is a 3072-wide projection of the q input: it scales the
      // attention output BEFORE the row projection (llama.cpp gates kqv, then
      // applies wo). It moves ahead of the attention kernel here so the V2
      // combine can apply the sigmoid at its final write (F3); the GEMV
      // itself is independent of everything between, so the move is exact.
      if (!row.gate_done) {  // the list launch may have computed it with q/rel
        InkProfOpen(profile, InkProfGroup::kProjections, static_cast<int>(entry.slot));
        InkGemvShared(layer.attn_gate.data, layer.attn_gate.type, in0, s.gate, attn,
                      hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM, in0_ready,
                      arena.stream);
        InkProfKern(profile);
      }
      InkProfOpen(profile, InkProfGroup::kAttention, static_cast<int>(entry.slot));
      if ((ctx.rows_skip & kRowsSkipG3Attn) == 0) {
        LaunchInkling2RelNormKv(
            s.v, s.k, k_base, v_base,
            static_cast<const float*>(layer.attn_rel_bias.data), s.rel,
            s.sinks, s.table, kv_heads, head_dim, config.relative_dims, extent,
            heads, plane_rows, is_local ? pos % local_rows : pos, eps,
            arena.stream);
      }
      InkProfKern(profile);
    } else {
      InkProfOpen(profile, InkProfGroup::kAttention, static_cast<int>(entry.slot));
      LaunchInkling2RelTable(static_cast<const float*>(layer.attn_rel_bias.data),
                             s.rel, s.sinks, s.table, config.relative_dims,
                             extent, heads, arena.stream);
      InkProfKern(profile);
      // TRANSIENT i32 probe: rel-table sums (never gate-compared).
      if (dump) {
        LaunchInkling2AccumulateSum(
            s.table, s.dump, kInkling2DumpPerSlot * entry.slot + 18,
            static_cast<std::uint32_t>(config.relative_dims) * 0u +
                static_cast<std::uint32_t>(extent + 1) * heads,
            arena.stream);
      }
      LaunchInkling2KvWriteF16(s.k, s.v, k_base, v_base, kv_heads, head_dim,
                               plane_rows, is_local ? pos % local_rows : pos,
                               arena.stream);
      InkProfKern(profile);
    }
    const std::uint32_t n_cells =
        is_local ? std::min(pos + 1U, window) : std::min(pos + 1U, plane_rows);
    // Split-K decode attention (V2) is the default; SUPERROC_INK_DATTN_V2=0
    // selects the V1 oracle kernel instead.
    const bool kUseDattnV2 = Inkling2UseDattnV2();
    if (kUseDattnV2) {
      if ((ctx.rows_skip & kRowsSkipG3Attn) == 0) {
        // QFOLD_ATTN: the kernel that writes s.attn also writes its Q8_1
        // bytes into the GENERIC slot when it can, so F3's attn_output GEMV
        // can skip the standalone quant launch. Only with the fused gate
        // epilogue: the non-fused path rewrites s.attn with SigmoidMul after
        // this launch, which would invalidate the folded bytes.
        InkQ8Fold fold;
        if (ctx.qfold_attn && fuse) {
          fold = InkQ8FoldOf(true, SUPERROC_FP4_Q8_SLOT_GENERIC, attn,
                             arena.stream);
        }
        // Lazy int8 catch-up, right before this slot's V6 launch.
        // The shadow holds full-slot plane rows [0, q_s); quantize the rows
        // committed since ([q_s, n_cells) are already written to the F16
        // planes on this stream) and advance q_s. The switch is off (null
        // shadow) unless SUPERROC_INK_KV8_FULL=1; local slots keep reading
        // F16, and a V6s opt-in falls back to the F16 V6 kernel.
        const std::int8_t* k8 = nullptr;
        const std::int8_t* v8 = nullptr;
        const float* k8_scales = nullptr;
        const float* v8_scales = nullptr;
        if (arena.d_inkling_kv8 != nullptr && !is_local &&
            Inkling2DattnV2UsesKv8(n_cells, head_dim)) {
          const std::uint32_t qs = arena.inkling_kv8_rows[entry.slot];
          const std::uint32_t q_rows = qs < n_cells ? qs : n_cells;
          const std::size_t slot_scale =
              static_cast<std::size_t>(kv_heads) * max_context;
          std::int8_t* const slot_k8 =
              arena.d_inkling_kv8 +
              static_cast<std::size_t>(ordinal) * slot_plane;
          std::int8_t* const slot_v8 =
              arena.d_inkling_kv8 + geometry.full_plane_elements +
              static_cast<std::size_t>(ordinal) * slot_plane;
          float* const slot_k8s =
              arena.d_inkling_kv8_scales +
              static_cast<std::size_t>(ordinal) * slot_scale;
          float* const slot_v8s =
              arena.d_inkling_kv8_scales +
              static_cast<std::size_t>(geometry.full_slots) * slot_scale +
              static_cast<std::size_t>(ordinal) * slot_scale;
          LaunchInkling2FullKvQuantRows(
              k_base, v_base, slot_k8, slot_v8, slot_k8s, slot_v8s, kv_heads,
              head_dim, plane_rows, q_rows, n_cells, arena.stream);
          arena.inkling_kv8_rows[entry.slot] = n_cells;
          k8 = slot_k8;
          v8 = slot_v8;
          k8_scales = slot_k8s;
          v8_scales = slot_v8s;
        }
        // Debug check (SUPERROC_INK_KV8_CHECK=1): one token at
        // d > 32768, run the F16 V6 reference first, keep its out, then run
        // the int8 launch and report max |diff| and max rel diff (denominator
        // max(|ref|, 1e-6)).
        float* kv8_ref_dev = nullptr;
        static bool kv8_check_done = false;
        if (!kv8_check_done && k8 != nullptr && n_cells > 32768U &&
            Inkling2Kv8CheckEnabled()) {
          kv8_check_done = true;
          const std::size_t kv8_bytes =
              static_cast<std::size_t>(attn32) * sizeof(float);
          HIP_CHECK(hipMalloc(&kv8_ref_dev, kv8_bytes));
          (void)LaunchInkling2DecodeAttentionV2(
              s.q, k_base, v_base, s.table, s.scores, max_context, s.attn,
              s.dattn_partials, heads, kv_heads, head_dim, n_cells, plane_rows,
              is_local ? 1U : 0U, pos, extent, arena.stream,
              fuse ? s.gate : nullptr, fold.on ? fold.qs : nullptr,
              fold.on ? fold.ds : nullptr, nullptr, nullptr, nullptr, nullptr,
              arena.d_inkling_s2_done);
          HIP_CHECK(hipMemcpyAsync(kv8_ref_dev, s.attn, kv8_bytes,
                                   hipMemcpyDeviceToDevice, arena.stream));
        }
        row.attn_q8_ready = LaunchInkling2DecodeAttentionV2(
            s.q, k_base, v_base, s.table, s.scores, max_context, s.attn,
            s.dattn_partials, heads, kv_heads, head_dim, n_cells, plane_rows,
            is_local ? 1U : 0U, pos, extent, arena.stream,
            fuse ? s.gate : nullptr, fold.on ? fold.qs : nullptr,
            fold.on ? fold.ds : nullptr, k8, v8, k8_scales, v8_scales,
            arena.d_inkling_s2_done);
        if (kv8_ref_dev != nullptr) {
          const std::size_t kv8_bytes =
              static_cast<std::size_t>(attn32) * sizeof(float);
          std::vector<float> ref(attn32);
          std::vector<float> got(attn32);
          HIP_CHECK(hipMemcpyAsync(ref.data(), kv8_ref_dev, kv8_bytes,
                                   hipMemcpyDeviceToHost, arena.stream));
          HIP_CHECK(hipMemcpyAsync(got.data(), s.attn, kv8_bytes,
                                   hipMemcpyDeviceToHost, arena.stream));
          HIP_CHECK(hipStreamSynchronize(arena.stream));
          float max_abs = 0.0F;
          float max_rel = 0.0F;
          float ref_absmax = 0.0F;
          for (std::uint32_t i = 0; i < attn32; ++i) {
            const float diff = std::fabs(got[i] - ref[i]);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(std::fabs(ref[i]),
                                                        1e-6F));
            ref_absmax = std::max(ref_absmax, std::fabs(ref[i]));
          }
          std::fprintf(stderr,
                       "INK_KV8_CHECK pos=%u n_cells=%u max_abs=%.9g "
                       "max_rel=%.9g ref_absmax=%.9g\n",
                       pos, n_cells, max_abs, max_rel, ref_absmax);
          HIP_CHECK(hipFree(kv8_ref_dev));
        }
      }
    } else {
      LaunchInkling2DecodeAttentionF16(s.q, k_base, v_base, s.table, s.scores,
                                       max_context, s.attn, heads, kv_heads,
                                       head_dim, n_cells, plane_rows,
                                       is_local ? 1U : 0U, pos, extent,
                                       arena.stream);
    }
    InkProfKern(profile);

    if (dump) {
      if (pos <= 2) {
        Inkling2ProbeTagKernel<<<1, 1, 0, arena.stream>>>(
            entry.slot, pos, 7, s.attn);
      }
      LaunchInkling2AccumulateSum(s.attn, s.dump, kInkling2DumpPerSlot * entry.slot + 7,
                                  static_cast<std::uint32_t>(attn),
                                  arena.stream);
    }
    if (!fuse) {
      // The gate is a 3072-wide projection of the q input: it scales the
      // attention output BEFORE the row projection (llama.cpp gates kqv, then
      // applies wo).
      if (!row.gate_done) {  // the list launch may have computed it with q/rel
        InkProfOpen(profile, InkProfGroup::kProjections, static_cast<int>(entry.slot));
        InkGemvShared(layer.attn_gate.data, layer.attn_gate.type, in0, s.gate, attn,
                      hidden, SUPERROC_FP4_Q8_SLOT_ATTN_NORM, in0_ready,
                      arena.stream);
        InkProfKern(profile);
      }
      InkProfOpen(profile, InkProfGroup::kAttention, static_cast<int>(entry.slot));
      LaunchInkling2SigmoidMul(s.attn, s.gate, static_cast<std::uint32_t>(attn),
                               arena.stream);
      InkProfKern(profile);
    } else if (!kUseDattnV2) {
      // Fused path with the V1 oracle: the V1 kernel has no gate epilogue,
      // so the separate multiply stays.
      InkProfOpen(profile, InkProfGroup::kAttention, static_cast<int>(entry.slot));
      LaunchInkling2SigmoidMul(s.attn, s.gate, static_cast<std::uint32_t>(attn),
                               arena.stream);
      InkProfKern(profile);
    }
    if (dump) {
      LaunchInkling2AccumulateSum(s.attn, s.dump, kInkling2DumpPerSlot * entry.slot + 10,
                                  static_cast<std::uint32_t>(attn),
                                  arena.stream);
    }
}

static void RunF3Single(QwenGpuArena& arena,
                       const models::QwenModelWeights& weights,
                       const models::inkling2::WalkEntry& entry,
                       Inkling2RowState& row,
                       const Inkling2StepCtx& ctx) {
  models::inkling2::Scratch& s = row.s;
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::size_t attn = ctx.attn;
  InkDecodeProfile* profile = ctx.profile;
  const bool dump = ctx.dump;
    InkProfOpen(profile, InkProfGroup::kProjections, static_cast<int>(entry.slot));
    // SUPERROC_INK_DLC: the DLC form first; a refusal keeps today's call.
    if (!Inkling2DlcGemv1(layer.attn_output.type, layer.attn_output.data,
                          s.attn, s.proj, hidden, attn, arena.stream)) {
      LaunchGEMV(layer.attn_output.data, layer.attn_output.type, s.attn, s.proj,
                 hidden, attn, arena.stream);
    }
    InkProfKern(profile);
    if (dump) {
      LaunchInkling2AccumulateSum(s.proj, s.dump, kInkling2DumpPerSlot * entry.slot + 11,
                                  static_cast<std::uint32_t>(hidden),
                                  arena.stream);
    }
}

static void RunSite_F3(QwenGpuArena& arena,
                         const models::QwenModelWeights& weights,
                         const models::inkling2::WalkEntry& entry,
                         Inkling2RowState* rows, std::uint32_t nrows,
                         const Inkling2StepCtx& ctx) {
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::size_t attn = ctx.attn;
  hipStream_t stream = arena.stream;
  InkDecodeProfile* profile = ctx.profile;
  const std::uint32_t mask = Inkling2RowsMulti();
  // QFOLD_ATTN S4: the rows attention wrote each row's S4 Q8_1 into the
  // per-row fold buffer; read it via verify_m_q (no standalone quant).
  const bool fold_s4 = InkRowsFoldS4For(ctx, nrows);
  if ((mask & 4u) != 0u && nrows >= 2 && fold_s4) {
    // Q8_0 attn_output on its coded S4 input: the same new entry with
    // count 1. Only where the 4-bit case codes the input (this block);
    // otherwise the calls below stay today's.
    if (InkQ8ListOn() &&
        InkQ8ListConsumer(layer.attn_output.type, hidden, attn)) {
      const superroc_fp4_verify_list_item out = {
          SUPERROC_FP4_Q8_0, layer.attn_output.data, 0,
          g_ink_rows_q8_attn.qs, g_ink_rows_q8_attn.ds, rows[0].s.proj,
          static_cast<int>(attn), static_cast<int>(hidden),
          static_cast<int>(hidden)};
      if (superroc_q8_gemv_verify_list_q(1, &out, static_cast<int>(nrows),
                                        stream) == SUPERROC_FP4_OK) {
        return;
      }
      Inkling2RowsFallbackOnce(2, "verify_list1_q8");
    }
    // SUPERROC_INK_DLC: the DLC form first; a refusal keeps today's call.
    if (Inkling2DlcVerifyRowsQ(layer.attn_output.type,
                               layer.attn_output.data,
                               g_ink_rows_q8_attn.qs, g_ink_rows_q8_attn.ds,
                               rows[0].s.proj, hidden, attn, nrows, stream)) {
      return;
    }
    if (Inkling2GemmVerifyRowsQ(layer.attn_output.type,
                                layer.attn_output.data,
                                g_ink_rows_q8_attn.qs, g_ink_rows_q8_attn.ds,
                                rows[0].s.proj, hidden, attn, nrows, 2,
                                stream)) {
      return;
    }
  }
  if ((mask & 4u) != 0u && nrows >= 2) {
    // SUPERROC_INK_DLC: the DLC form first; a refusal keeps today's call.
    if (Inkling2DlcVerifyRows(layer.attn_output.type, layer.attn_output.data,
                             rows[0].s.attn, rows[0].s.proj, hidden, attn,
                             nrows, stream) ||
        Inkling2GemmVerifyRows(layer.attn_output.type, layer.attn_output.data,
                               rows[0].s.attn, rows[0].s.proj, hidden, attn,
                               nrows, false, 2, stream)) {
      return;
    }
  }
  if ((mask & 4u) != 0u && nrows >= 2 &&
      InkQ80Rows(layer.attn_output.type, layer.attn_output.data,
                 {rows[0].s.attn, rows[1].s.attn},
                 {rows[0].s.proj, rows[1].s.proj}, hidden, attn, nrows,
                 stream)) {
    return;
  }
  if ((mask & 4u) != 0u && nrows >= 2) {
    Inkling2RowsFallbackOnce(2, "attn_out-single");
  }
  for (std::uint32_t r = 0; r < nrows; ++r) {
    InkProfOpen(profile, InkProfGroup::kProjections,
                static_cast<int>(entry.slot));
    // QFOLD_ATTN: the G3 attention kernel already wrote this row's s.attn
    // Q8_1 bytes into the GENERIC slot, so take the slot GEMV and skip the
    // standalone quant LaunchGEMV would run. If the slot GEMV declines
    // (non-FP4 matrix, force-refuse) the full LaunchGEMV re-quantises
    // identically, so both paths are correct.
    bool q8_done = false;
    if (rows[r].attn_q8_ready) {
      rows[r].attn_q8_ready = false;
      // SUPERROC_INK_DLC: the DLC form first; a refusal keeps today's call.
      q8_done = Inkling2DlcGemv1Slot(layer.attn_output.type,
                                      layer.attn_output.data,
                                      rows[r].s.proj, hidden, attn, stream) ||
                TryLaunchRocmFp4GemvSlot(
                    layer.attn_output.type, layer.attn_output.data,
                    SUPERROC_FP4_Q8_SLOT_GENERIC, rows[r].s.proj, hidden, attn,
                    stream);
      if (q8_done) {
      }
    }
    if (!q8_done) {
      if (!Inkling2DlcGemv1(layer.attn_output.type, layer.attn_output.data,
                            rows[r].s.attn, rows[r].s.proj, hidden, attn,
                            stream)) {
        LaunchGEMV(layer.attn_output.data, layer.attn_output.type,
                   rows[r].s.attn, rows[r].s.proj, hidden, attn, stream,
                   models::qwen::QwenGemmMode::kHipDecode);
      }
    }
    InkProfKern(profile);
  }
}

static void RunVisit_G4(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row,
                        const Inkling2StepCtx& ctx) {
  models::inkling2::Scratch& s = row.s;
  std::vector<float*>& blocks = row.blocks;
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const bool loop = entry.pass >= 1;
  const bool conv_fuse = Inkling2ConvFuseEnabled();
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t heads = ctx.heads;
  const std::size_t attn = ctx.attn;
  const std::uint32_t n_expert = ctx.n_expert;
  const std::uint32_t n_route = ctx.n_route;
  const std::uint32_t n_exec = ctx.n_exec;
  const std::size_t expert_ff = ctx.expert_ff;
  const std::uint32_t width = ctx.width;
  const float eps = ctx.eps;
  const float inv_static = ctx.inv_static;
  InkDecodeProfile* profile = ctx.profile;
  const bool dump = ctx.dump;
  const std::uint32_t pos = row.pos;
  const bool copyfold = ctx.copyfold;
  float* cur = s.hidden;
  const std::uint32_t hidden_u = static_cast<std::uint32_t>(hidden);
  const bool ctrl_fused = Inkling2CtrlFusedEnabled();
  const bool restart = copyfold && loop && entry.ip == config.loop_start;
  float* inp_sa = restart ? s.prelude : s.hidden;
  float* conv_state_base = ctx.conv_state_base;
  const std::size_t conv_slot_floats = ctx.conv_slot_floats;
  float* slot_conv = conv_state_base + entry.slot * conv_slot_floats;
  float* slot_block = row.slot_block;
  const bool block_start = entry.ip % config.mix_block_size == 0;
  const std::uint32_t head_dim = ctx.head_dim;
  const std::size_t kv = ctx.kv;
  const float inv_dynamic = ctx.inv_dynamic;
  (void)swa;
    // The attn-out conv folded into its consumer (the residual add, or
    // the block-start copy): one 9-block launch instead of conv + resid.
    // The fused kernel writes s.proj too, so the dump sums below read the
    // same values. Counted in kOther: it is the residual step now.
    if (conv_fuse) {
      InkProfOpen(profile, InkProfGroup::kOther, static_cast<int>(entry.slot));
      if (block_start) {
        blocks.push_back(slot_block);
        if ((ctx.rows_skip & kRowsSkipG4Conv) == 0) {
          LaunchInkling2ConvResid(
              s.proj, slot_conv, models::inkling2::ConvSegAttnOut(config),
              static_cast<const float*>(layer.attn_post_conv.data), s.proj,
              hidden, width, inv_static, nullptr, cur, false, arena.stream);
        }
      } else {
        if ((ctx.rows_skip & kRowsSkipG4Conv) == 0) {
          LaunchInkling2ConvResid(
              s.proj, slot_conv, models::inkling2::ConvSegAttnOut(config),
              static_cast<const float*>(layer.attn_post_conv.data), s.proj,
              hidden, width, inv_static, inp_sa, cur, true, arena.stream);
        }
      }
      InkProfKern(profile);
    } else {
      InkProfOpen(profile, InkProfGroup::kConvs,
                  static_cast<int>(entry.slot));
      if ((ctx.rows_skip & kRowsSkipG4Conv) == 0) {
        LaunchInkling2Conv(s.proj, slot_conv,
                           models::inkling2::ConvSegAttnOut(config),
                           static_cast<const float*>(layer.attn_post_conv.data),
                           nullptr, head_dim, s.proj, hidden, width, inv_static,
                           arena.stream);
      }
      InkProfKern(profile);
    }
    if (dump) {
      if (entry.slot == 0 && (pos <= 2 || pos == 26)) {
        Inkling2ProbeKernel<<<1, 1, 0, arena.stream>>>(2, s.proj);
      }
      // TRANSIENT i32 probe: per-step sums at every prefill position.
      if (entry.slot == 0) {
        Inkling2ProbeSumKernel<<<1, 1, 0, arena.stream>>>(
            0, pos, 12, s.proj, 2304);
      }
      LaunchInkling2AccumulateSum(s.proj, s.dump, kInkling2DumpPerSlot * entry.slot + 0,
                                  static_cast<std::uint32_t>(hidden),
                                  arena.stream);
      LaunchInkling2AccumulateSum(s.q, s.dump, kInkling2DumpPerSlot * entry.slot + 3,
                                  static_cast<std::uint32_t>(attn),
                                  arena.stream);
      LaunchInkling2AccumulateSum(s.k, s.dump, kInkling2DumpPerSlot * entry.slot + 4,
                                  static_cast<std::uint32_t>(kv),
                                  arena.stream);
      LaunchInkling2AccumulateSum(s.v, s.dump, kInkling2DumpPerSlot * entry.slot + 5,
                                  static_cast<std::uint32_t>(kv),
                                  arena.stream);
      LaunchInkling2AccumulateSum(s.rel, s.dump, kInkling2DumpPerSlot * entry.slot + 6,
                                  static_cast<std::uint32_t>(config.relative_dims) *
                                      heads,
                                  arena.stream);
    }

    // The first slot of a block starts a new residual stream; the earlier
    // stream (saved before the norms) joins the mixed blocks instead.
    // With conv_fuse the fused launch above already did conv + resid/copy.
    if (!conv_fuse) {
      if (block_start) {
        blocks.push_back(slot_block);
        InkProfOpen(profile, InkProfGroup::kOther,
                    static_cast<int>(entry.slot));
        HIP_CHECK(hipMemcpyAsync(cur, s.proj, hidden * sizeof(float),
                                 hipMemcpyDeviceToDevice, arena.stream));
        InkProfCopy(profile);
      } else {
        InkProfOpen(profile, InkProfGroup::kOther,
                    static_cast<int>(entry.slot));
        LaunchResidualAdd(inp_sa, s.proj, cur, hidden, arena.stream);
        InkProfKern(profile);
      }
    }

    InkProfOpen(profile, InkProfGroup::kNormsMix, static_cast<int>(entry.slot));
    // Dump index 8 reads the mix before the gamma RMS. Fuse those two only
    // when the probe is off and no control sits between them.
    const bool ffn_mix_rms = ctrl_fused && !loop && !dump;
    const bool use_ref_experts = [] {
      const char* env = std::getenv("SUPERROC_INK_EXPERTS");
      return env != nullptr && std::strcmp(env, "ref") == 0;
    }();
    const bool situ_experts =
        !use_ref_experts &&
        (layer.ffn_gate_up_exps.type == core::GgmlType::kQ8_0 ||
         layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4 ||
         layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FAST ||
         layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FINE ||
         layer.ffn_gate_up_exps.type == core::GgmlType::kQ5_0_ROCMFP5);
    int8_t* ffn_qs = nullptr;
    float* ffn_ds = nullptr;
    bool ffn_q8 = false;
    // The kernel that writes the final expert input also writes its Q8_1
    // into the FFN_X slot, so the expert FFN skips superroc_fp4_k_q8_1_quant.
    auto map_ffn_q8 = [&]() {
      if (!situ_experts || (hidden % 32) != 0 || hidden == 5120) {
        return;
      }
      if (superroc_fp4_ffn_x_map(static_cast<int>(hidden), arena.stream,
                                 &ffn_qs, &ffn_ds) == 0 &&
          ffn_qs != nullptr && ffn_ds != nullptr) {
        ffn_q8 = true;
      }
    };
    if (ffn_mix_rms) {
      map_ffn_q8();
      InkProfSplit(profile, "mix-ffn-rms");
      if ((ctx.rows_skip & kRowsSkipG4Mix) == 0) {
        LaunchInkling2DepthMixRms(
            Inkling2MixOf(blocks, cur),
            static_cast<const float*>(layer.ffn_res_query.data), s.in0,
            static_cast<const float*>(layer.ffn_norm.data), hidden_u, eps,
            arena.stream, ffn_q8 ? ffn_qs : nullptr, ffn_q8 ? ffn_ds : nullptr);
      }
      InkProfKern(profile);
    } else {
      InkProfSplit(profile, "mix-ffn");
      if ((ctx.rows_skip & kRowsSkipG4Mix) == 0) {
        LaunchInkling2DepthMix(Inkling2MixOf(blocks, cur),
                               static_cast<const float*>(layer.ffn_res_query.data),
                               s.in0, hidden, 1, eps, arena.stream);
      }
      InkProfKern(profile);
    }
    if (dump) {
      if (entry.slot == 0 && (pos <= 2 || pos == 26)) {
        Inkling2ProbeKernel<<<1, 1, 0, arena.stream>>>(3, s.in0);
      }
      // TRANSIENT i32 probe: per-step sums at every prefill position.
      if (entry.slot == 0) {
        Inkling2ProbeSumKernel<<<1, 1, 0, arena.stream>>>(
            0, pos, 13, s.in0, 2304);
      }
      LaunchInkling2AccumulateSum(s.in0, s.dump, kInkling2DumpPerSlot * entry.slot + 8,
                                  static_cast<std::uint32_t>(hidden),
                                  arena.stream);
    }
    if (loop) {
      InkProfOpen(profile, InkProfGroup::kControl, static_cast<int>(entry.slot));
      const float* ffn_msg = s.msg + 3 * hidden;
      const bool fuse_ffn =
          ctrl_fused &&
          Inkling2ControlFusedShapeOk(hidden_u, config.loop_gate_rank) &&
          InkPtr16(s.gate) && InkPtr16(s.ctrl_gate) && InkPtr16(s.ctrl_gain) &&
          InkPtr16(s.ctrl_forget) && InkPtr16(s.in0) && InkPtr16(ffn_msg) &&
          InkCtrlTensorOk(layer.loop_ctrl_down[3]) &&
          InkCtrlTensorOk(layer.loop_ctrl_gain[3]) &&
          InkCtrlTensorOk(layer.loop_ctrl_forget[3]);
      if (fuse_ffn) {
        const float* down_p[1] = {
            static_cast<const float*>(layer.loop_ctrl_down[3].data)};
        const float* gain_p[1] = {
            static_cast<const float*>(layer.loop_ctrl_gain[3].data)};
        const float* forget_p[1] = {
            static_cast<const float*>(layer.loop_ctrl_forget[3].data)};
        float* cur_p[1] = {s.in0};
        const float* msg_p[1] = {ffn_msg};
        InkProfSplit(profile, "control-ffn");
        if ((ctx.rows_skip & kRowsSkipG4Control) == 0) {
          LaunchInkling2ControlFused(
              down_p, gain_p, forget_p, cur_p, msg_p, 1, s.gate, s.ctrl_gate,
              s.ctrl_gain, s.ctrl_forget, config.loop_gate_rank, hidden_u,
              kControlRmsEps, arena.stream);
        }
        InkProfKern(profile, 3);
      } else {
        Inkling2Control(layer.loop_ctrl_down[3], layer.loop_ctrl_gain[3],
                        layer.loop_ctrl_forget[3], s.in0, s.msg + 3 * hidden,
                        s.gate, s.ctrl_gate, s.ctrl_gain, s.ctrl_forget,
                        config.loop_gate_rank, hidden, arena.stream, profile);
      }
    }
    if (!ffn_mix_rms) {
      InkProfOpen(profile, InkProfGroup::kNormsMix, static_cast<int>(entry.slot));
      map_ffn_q8();
      if (ffn_q8) {
        InkProfSplit(profile, "norm-ffn-q8");
        if ((ctx.rows_skip & kRowsSkipG4Norm) == 0) {
          LaunchRMSNormQ8(s.in0, static_cast<const float*>(layer.ffn_norm.data),
                          s.in0, ffn_qs, ffn_ds, hidden, eps, arena.stream);
        }
      } else {
        InkProfSplit(profile, "norm-ffn");
        LaunchRMSNorm(s.in0, static_cast<const float*>(layer.ffn_norm.data),
                      s.in0, hidden, eps, arena.stream);
      }
      InkProfKern(profile);
    }
    // TRANSIENT i32 probe (revert after the run).
    if (dump && entry.slot == 0 && (pos <= 2 || pos == 26)) {
      Inkling2ProbeKernel<<<1, 1, 0, arena.stream>>>(4, s.in0);
    }
    // TRANSIENT i32 probe: per-step sums at every prefill position.
    if (dump && entry.slot == 0) {
      Inkling2ProbeSumKernel<<<1, 1, 0, arena.stream>>>(
          0, pos, 14, s.in0, 2304);
    }

    InkProfOpen(profile, InkProfGroup::kRouter, static_cast<int>(entry.slot));
    InkProfSplit(profile, "router-fused");
    const float* route_gate =
        static_cast<const float*>(layer.ffn_gate_inp.data);
    const float* route_bias =
        layer.exp_probs_b.empty()
            ? nullptr
            : static_cast<const float*>(layer.exp_probs_b.data);
    if (Inkling2RouterFusedEnabled()) {
      if ((ctx.rows_skip & kRowsSkipG4Router) == 0) {
        LaunchInkling2MoeRouteFused(
            s.in0, route_gate, route_bias, s.ids, s.weights,
            static_cast<std::uint32_t>(hidden), n_expert, n_route,
            config.expert_weights_scale, kExpertNormEps, arena.stream);
      }
    } else {
      LaunchInkling2MoeRoute(
          s.in0, route_gate, route_bias, s.ids, s.weights,
          static_cast<std::uint32_t>(hidden), n_expert, n_route,
          config.expert_weights_scale, kExpertNormEps, arena.stream);
    }
    InkProfKern(profile);
    if (Inkling2RouterCaptureActive()) {
      Inkling2RouterCaptureRecord(
          s.in0, route_gate, route_bias, s.ids, s.weights,
          static_cast<std::uint32_t>(hidden), n_expert, n_route,
          config.expert_weights_scale, kExpertNormEps,
          static_cast<int>(entry.slot), arena.stream);
    }

  row.ffn_q8 = ffn_q8;
  row.ffn_qs = ffn_qs;
  row.ffn_ds = ffn_ds;
}

static void RunF1Single(QwenGpuArena& arena,
                       const models::QwenModelWeights& weights,
                       const models::inkling2::WalkEntry& entry,
                       Inkling2RowState& row,
                       const Inkling2StepCtx& ctx) {
  models::inkling2::Scratch& s = row.s;
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t n_expert = ctx.n_expert;
  const std::uint32_t n_route = ctx.n_route;
  const std::uint32_t n_exec = ctx.n_exec;
  const std::size_t expert_ff = ctx.expert_ff;
  InkDecodeProfile* profile = ctx.profile;
  const bool dump = ctx.dump;
  const bool ffn_q8 = row.ffn_q8;
  int8_t* ffn_qs = row.ffn_qs;
  float* ffn_ds = row.ffn_ds;
  const bool use_ref_experts = [] {
    const char* env = std::getenv("SUPERROC_INK_EXPERTS");
    return env != nullptr && std::strcmp(env, "ref") == 0;
  }();
  const bool situ_experts =
      !use_ref_experts &&
      (layer.ffn_gate_up_exps.type == core::GgmlType::kQ8_0 ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4 ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FAST ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FINE ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ5_0_ROCMFP5);
    InkProfOpen(profile, InkProfGroup::kExperts, static_cast<int>(entry.slot));
    InkProfSplit(profile, "experts-situ");
    // I5A.1: the merged gate_up + SITU expert FFN from the qwen35moe ROCmFP4
    // path (also covers Q8_0 experts). SUPERROC_INK_EXPERTS=ref keeps the old
    // grouped-Q8 path; anything the fused entry refuses falls back to it too.
    int expert_rc = -1;
    if (situ_experts &&
        (layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FINE ||
         layer.ffn_gate_up_exps.type == core::GgmlType::kQ5_0_ROCMFP5)) {
      // The fine and the ROCmFP5 types decode their own scale bytes: one row
      // is a union of one.
      expert_rc =
          ffn_q8 && !ctx.rows_mode
              ? superroc_fp4_expert_ffn_dev_union_situ_xq(
                    static_cast<int>(layer.ffn_gate_up_exps.type),
                    layer.ffn_gate_up_exps.data, layer.ffn_down_exps.data,
                    ffn_qs, ffn_ds, s.ids, s.weights, 1,
                    static_cast<int>(n_exec), static_cast<int>(n_expert),
                    static_cast<int>(hidden), static_cast<int>(expert_ff),
                    config.situ_beta, config.situ_linear_beta, s.ffn_out,
                    arena.stream)
              : superroc_fp4_expert_ffn_dev_union_situ(
                    static_cast<int>(layer.ffn_gate_up_exps.type),
                    layer.ffn_gate_up_exps.data, layer.ffn_down_exps.data,
                    s.in0, s.ids, s.weights, 1, static_cast<int>(n_exec),
                    static_cast<int>(n_expert), static_cast<int>(hidden),
                    static_cast<int>(expert_ff), config.situ_beta,
                    config.situ_linear_beta, s.ffn_out, arena.stream);
    } else if (situ_experts) {
      // In rows mode the FFN_X slot holds the last row's Q8 (all rows'
      // norms ran before the expert loop), so never consume it here; situ
      // quantizes the row's own s.in0 identically.
      if (ffn_q8 && !ctx.rows_mode) {
        expert_rc = superroc_fp4_expert_ffn_dev_situ_xq(
            static_cast<int>(layer.ffn_gate_up_exps.type),
            layer.ffn_gate_up_exps.data, layer.ffn_down_exps.data, s.in0,
            s.ids, s.weights, static_cast<int>(n_exec),
            static_cast<int>(n_expert), static_cast<int>(hidden),
            static_cast<int>(expert_ff), config.situ_beta,
            config.situ_linear_beta, s.ffn_out, arena.stream);
      } else {
        expert_rc = superroc_fp4_expert_ffn_dev_situ(
            static_cast<int>(layer.ffn_gate_up_exps.type),
            layer.ffn_gate_up_exps.data, layer.ffn_down_exps.data, s.in0,
            s.ids, s.weights, static_cast<int>(n_exec),
            static_cast<int>(n_expert), static_cast<int>(hidden),
            static_cast<int>(expert_ff), config.situ_beta,
            config.situ_linear_beta, s.ffn_out, arena.stream);
      }
    }
    bool stock_mix = false;
    if (expert_rc != 0) {
      const bool both_q8 =
          layer.ffn_gate_up_exps.type == core::GgmlType::kQ8_0 &&
          layer.ffn_down_exps.type == core::GgmlType::kQ8_0 &&
          layer.ffn_gate_up_exps_scale.empty() &&
          layer.ffn_down_exps_scale.empty();
      const bool up_ok = quant::StockExpertsTypeServed(
          layer.ffn_gate_up_exps.type, 2 * expert_ff, hidden);
      const bool down_ok = quant::StockExpertsTypeServed(
          layer.ffn_down_exps.type, hidden, expert_ff);
      stock_mix = !both_q8 && up_ok && down_ok;
      if (!both_q8 && !stock_mix) {
        throw std::runtime_error(
            std::string("inkling2: ") +
            (up_ok ? "ffn_down_exps" : "ffn_gate_up_exps") + " stores " +
            std::string(core::ToString(
                up_ok ? layer.ffn_down_exps.type
                      : layer.ffn_gate_up_exps.type)) +
            "; routed experts run as Q8_0, ROCmFP4, NVFP4 or Q5_K");
      }
      if (stock_mix) {
        // A stock NVFP4 / Q5_K / Q8_0 mix through the stock helper: the
        // merged gate/up rows run through the routed kernels, then the
        // SITU halves, the down rows, and the weighted sum with the
        // file's per-expert scales applied.
        const std::uint32_t ff32 = static_cast<std::uint32_t>(expert_ff);
        const std::uint32_t hidden32 = static_cast<std::uint32_t>(hidden);
        if (!arena.stock_experts_ready) {
          std::string stock_error;
          if (!quant::StockExpertsInit(
                  &arena.stock_experts, 2048, config.expert_used_count,
                  n_expert, hidden32, 2 * ff32, hidden32, ff32, true,
                  arena.stream, &stock_error)) {
            throw std::runtime_error(
                "inkling2: stock expert scratch failed: " + stock_error);
          }
          arena.stock_experts_ready = true;
        }
        if (hipStreamSynchronize(arena.stream) != hipSuccess) {
          throw std::runtime_error("inkling2: stock expert ids failed");
        }
        std::vector<std::int32_t> host_ids(n_exec);
        std::vector<float> host_weights(n_exec);
        if (hipMemcpy(host_ids.data(), s.ids,
                      static_cast<std::size_t>(n_exec) * sizeof(std::int32_t),
                      hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(host_weights.data(), s.weights,
                      static_cast<std::size_t>(n_exec) * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) {
          throw std::runtime_error("inkling2: stock expert ids failed");
        }
        quant::StockExpertsRunArgs stock_args;
        stock_args.up.data = layer.ffn_gate_up_exps.data;
        stock_args.up.type = layer.ffn_gate_up_exps.type;
        stock_args.up.rows = 2 * expert_ff;
        stock_args.up.cols = hidden;
        stock_args.down.data = layer.ffn_down_exps.data;
        stock_args.down.type = layer.ffn_down_exps.type;
        stock_args.down.rows = hidden;
        stock_args.down.cols = expert_ff;
        stock_args.ids_host = host_ids.data();
        stock_args.weights_host = host_weights.data();
        stock_args.rows_device = s.in0;
        stock_args.rows = 1;
        stock_args.slots = n_exec;
        stock_args.n_experts = n_expert;
        stock_args.up_scales_device = static_cast<const float*>(
            layer.ffn_gate_up_exps_scale.data);
        stock_args.down_scales_device = static_cast<const float*>(
            layer.ffn_down_exps_scale.data);
        stock_args.out_device = s.ffn_out;
        stock_args.activation = quant::StockActivation::kMergedSitu;
        stock_args.situ.beta = config.situ_beta;
        stock_args.situ.linear_beta = config.situ_linear_beta;
        stock_args.stream = arena.stream;
        std::string stock_error;
        if (!quant::StockExpertsRun(&arena.stock_experts, stock_args,
                                    &stock_error)) {
          throw std::runtime_error("inkling2: stock experts failed: " +
                                   stock_error);
        }
      } else {
        // Packed gate and up: one grouped GEMM with 2 * n_ff output rows,
        // then the SITU halves (gate rows first, up rows after them).
        LaunchInkling2ExpertQ8(layer.ffn_gate_up_exps.data, s.in0, s.ids,
                               s.gate_up, n_exec,
                               static_cast<std::uint32_t>(2 * expert_ff),
                               static_cast<std::uint32_t>(hidden), 0,
                               arena.stream);
        LaunchInkling2Situ(s.gate_up, s.mid, n_exec,
                           static_cast<std::uint32_t>(expert_ff),
                           config.situ_beta, config.situ_linear_beta,
                           arena.stream);
        // The down projection's slot rows are independent inputs, so every
        // slot reads its own activation row.
        LaunchInkling2ExpertQ8(layer.ffn_down_exps.data, s.mid, s.ids, s.down,
                               n_exec, static_cast<std::uint32_t>(hidden),
                               static_cast<std::uint32_t>(expert_ff), expert_ff,
                               arena.stream);
      }
    }
    InkProfKern(profile);
    if (dump) {
      LaunchInkling2AccumulateSum(s.weights, s.dump, kInkling2DumpPerSlot * entry.slot + 12,
                                  n_exec, arena.stream);
      if (expert_rc != 0 && !stock_mix) {
        LaunchInkling2AccumulateSum(s.gate_up, s.dump, kInkling2DumpPerSlot * entry.slot + 13,
                                    n_exec * static_cast<std::uint32_t>(2 * expert_ff),
                                    arena.stream);
        LaunchInkling2AccumulateSum(s.mid, s.dump, kInkling2DumpPerSlot * entry.slot + 14,
                                    n_exec * static_cast<std::uint32_t>(expert_ff),
                                    arena.stream);
        LaunchInkling2AccumulateSum(s.down, s.dump, kInkling2DumpPerSlot * entry.slot + 15,
                                    n_exec * static_cast<std::uint32_t>(hidden),
                                    arena.stream);
      }
      // The router input after its norm+gamma and the selected expert ids:
      // a different id sum means the FFN input or the router differs, equal
      // ids mean the expert math differs.
      LaunchInkling2AccumulateSum(s.in0, s.dump, kInkling2DumpPerSlot * entry.slot + 17,
                                  static_cast<std::uint32_t>(hidden),
                                  arena.stream);
      LaunchInkling2AccumulateIdSum(s.ids, s.dump, kInkling2DumpPerSlot * entry.slot + 16, n_exec,
                                    arena.stream);
    }
    // The fused entry already wrote the weighted expert sum into s.ffn_out;
    // only the grouped-Q8 fallback needs the separate weighted sum. The
    // stock helper writes the combined rows itself, so it skips this too.
    if (expert_rc != 0 && !stock_mix) {
      LaunchInkling2MoeSum(s.down, s.weights, s.ffn_out, n_exec,
                           static_cast<std::uint32_t>(hidden), arena.stream);
    }
    InkProfKern(profile);
    if (dump) {
      LaunchInkling2AccumulateSum(s.ffn_out, s.dump, kInkling2DumpPerSlot * entry.slot + 9,
                                  static_cast<std::uint32_t>(hidden),
                                  arena.stream);
    }
}

static void RunSite_F1(QwenGpuArena& arena,
                         const models::QwenModelWeights& weights,
                         const models::inkling2::WalkEntry& entry,
                         Inkling2RowState* rows, std::uint32_t nrows,
                         const Inkling2StepCtx& ctx) {
  if (RunF1Wide(arena, weights, entry, rows, nrows, ctx)) {
    return;
  }
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t n_expert = ctx.n_expert;
  const std::uint32_t n_exec = ctx.n_exec;
  const std::size_t expert_ff = ctx.expert_ff;
  hipStream_t stream = arena.stream;
  InkDecodeProfile* profile = ctx.profile;
  const std::uint32_t mask = Inkling2RowsMulti();
  const bool use_ref_experts = [] {
    const char* env = std::getenv("SUPERROC_INK_EXPERTS");
    return env != nullptr && std::strcmp(env, "ref") == 0;
  }();
  const bool situ_experts =
      !use_ref_experts &&
      (layer.ffn_gate_up_exps.type == core::GgmlType::kQ8_0 ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4 ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FAST ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FINE ||
       layer.ffn_gate_up_exps.type == core::GgmlType::kQ5_0_ROCMFP5);
  const std::size_t used = config.expert_used_count;
  const bool want_union = (mask & 512u) != 0u;
  bool multi_ok = ((mask & 1u) != 0u || want_union) && nrows >= 2 &&
                  situ_experts && used == static_cast<std::size_t>(n_exec);
  if (multi_ok) {
    Inkling2RowsStageEnsure();
    {
      Inkling2RowPtrs8I src_i = {};
      Inkling2RowPtrs8 src_f = {};
      for (std::uint32_t r = 0; r < nrows; ++r) {
        src_i.p[r] = rows[r].s.ids;
        src_f.p[r] = rows[r].s.weights;
      }
      Inkling2LaunchGatherRowsI(src_i, g_ink_rows_ids, nrows, n_exec, stream);
      Inkling2LaunchGatherRows(src_f, g_ink_rows_weights, nrows, n_exec,
                               stream);
    }
    // FFN fold: when the rows mix/norm wrote the per-row FFN Q8, the _xq
    // entries read it (no x-quant launch); the gate fold inside still
    // applies under its own switch. Refusals fall through to today's path.
    const bool fold_ffn = InkRowsFoldFfnFor(weights, entry, ctx, nrows);
    const std::int8_t* ffn_qs = fold_ffn ? g_ink_rows_q8qs : nullptr;
    const float* ffn_ds = fold_ffn ? g_ink_rows_q8ds : nullptr;
    // The batch helper (with the rows input or the _xq fold copy).
    const auto try_batch = [&](bool use_xq) {
      if (use_xq) {
        return Inkling2MoeBatchRowsXq(
            layer.ffn_gate_up_exps.type, layer.ffn_gate_up_exps.data,
            layer.ffn_down_exps.data, ffn_qs, ffn_ds, g_ink_rows_ids,
            g_ink_rows_weights, nrows, n_exec, n_expert, hidden, expert_ff,
            config.situ_beta, config.situ_linear_beta, rows[0].s.ffn_out,
            stream);
      }
      return Inkling2MoeBatchRows(
          layer.ffn_gate_up_exps.type, layer.ffn_gate_up_exps.data,
          layer.ffn_down_exps.data, rows[0].s.in0, g_ink_rows_ids,
          g_ink_rows_weights, nrows, n_exec, n_expert, hidden, expert_ff,
          config.situ_beta, config.situ_linear_beta, rows[0].s.ffn_out,
          stream);
    };
    // Family 10 (bit 512): the union entry reads each expert once for all
    // rows; on refusal the batch entry (bit 0) still runs, then the singles.
    // The _xq union/batch read the per-row fold copy when it exists.
    if (want_union) {
      if (fold_ffn) {
        multi_ok = Inkling2MoeUnionRowsXq(
            layer.ffn_gate_up_exps.type, layer.ffn_gate_up_exps.data,
            layer.ffn_down_exps.data, ffn_qs, ffn_ds, g_ink_rows_ids,
            g_ink_rows_weights, nrows, n_exec, n_expert, hidden, expert_ff,
            config.situ_beta, config.situ_linear_beta, rows[0].s.ffn_out,
            stream);
        if (!multi_ok) {
          Inkling2RowsFallbackOnce(9, "moe-union-xq");
        }
      } else {
        multi_ok =
            (superroc_fp4_expert_ffn_dev_union_situ(
                 RocmFp4Qtype(layer.ffn_gate_up_exps.type),
                 layer.ffn_gate_up_exps.data, layer.ffn_down_exps.data,
                 rows[0].s.in0, g_ink_rows_ids, g_ink_rows_weights, nrows,
                 n_exec, n_expert, hidden, expert_ff, config.situ_beta,
                 config.situ_linear_beta, rows[0].s.ffn_out, stream,
                 1 /* quantize_x */) == SUPERROC_FP4_OK);
        if (!multi_ok) {
          Inkling2RowsFallbackOnce(9, "moe-union");
        }
      }
      if (!multi_ok && (mask & 1u) != 0u) {
        multi_ok = try_batch(fold_ffn);
        if (!multi_ok && fold_ffn) {
          multi_ok = try_batch(false);
        }
      }
    } else {
      multi_ok = try_batch(fold_ffn);
      if (!multi_ok && fold_ffn) {
        multi_ok = try_batch(false);
      }
    }
  }
  if (!multi_ok) {
    if ((mask & 1u) != 0u && nrows >= 2) {
      Inkling2RowsFallbackOnce(0, "moe-single");
    }
    for (std::uint32_t r = 0; r < nrows; ++r) {
      RunF1Single(arena, weights, entry, rows[r], ctx);
    }
  }
}

static void RunVisit_G5(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const models::inkling2::WalkEntry& entry,
                        Inkling2RowState& row,
                        const Inkling2StepCtx& ctx) {
  models::inkling2::Scratch& s = row.s;
  std::vector<float*>& blocks = row.blocks;
  std::vector<float*>& prelude_blocks = row.prelude_blocks;
  bool& bank_out_ready = row.bank_out_ready;
  bool& prelude_saved = row.prelude_saved;
  float* slot_block = row.slot_block;
  const std::uint32_t pos = row.pos;
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t head_dim = ctx.head_dim;
  const std::uint32_t width = ctx.width;
  const float inv_static = ctx.inv_static;
  float* conv_state_base = ctx.conv_state_base;
  const std::size_t conv_slot_floats = ctx.conv_slot_floats;
  InkDecodeProfile* profile = ctx.profile;
  const bool dump = ctx.dump;
  const bool copyfold = ctx.copyfold;
  const bool loop = entry.pass >= 1;
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  float* cur = s.hidden;
  const bool block_start = entry.ip % config.mix_block_size == 0;
  const bool restart = copyfold && loop && entry.ip == config.loop_start;
  float* inp_sa = restart ? s.prelude : s.hidden;
  float* slot_conv = conv_state_base + entry.slot * conv_slot_floats;
  const bool conv_fuse = Inkling2ConvFuseEnabled();
  (void)swa;
    // The ffn-out conv folded into its consumer (the FFN residual):
    // one 9-block launch instead of conv + resid. Writes s.ffn_out too so
    // the dump sums below read the same values. Counted in kOther.
    if (conv_fuse) {
      InkProfOpen(profile, InkProfGroup::kOther,
                  static_cast<int>(entry.slot));
      InkProfSplit(profile, "convresid-ffn");
      if ((ctx.rows_skip & kRowsSkipG5Conv) == 0) {
        LaunchInkling2ConvResid(
            s.ffn_out, slot_conv, models::inkling2::ConvSegFfnOut(config),
            static_cast<const float*>(layer.ffn_post_conv.data), s.ffn_out,
            hidden, width, inv_static, cur, cur, true, arena.stream);
      }
      InkProfKern(profile);
    } else {
      InkProfOpen(profile, InkProfGroup::kConvs,
                  static_cast<int>(entry.slot));
      if ((ctx.rows_skip & kRowsSkipG5Conv) == 0) {
        LaunchInkling2Conv(s.ffn_out, slot_conv,
                           models::inkling2::ConvSegFfnOut(config),
                           static_cast<const float*>(layer.ffn_post_conv.data),
                           nullptr, head_dim, s.ffn_out, hidden, width,
                           inv_static, arena.stream);
      }
      InkProfKern(profile);
    }
    if (dump) {
      LaunchInkling2AccumulateSum(s.ffn_out, s.dump, kInkling2DumpPerSlot * entry.slot + 1,
                                  static_cast<std::uint32_t>(hidden),
                                  arena.stream);
    }
    if (!conv_fuse) {
      InkProfOpen(profile, InkProfGroup::kOther,
                  static_cast<int>(entry.slot));
      LaunchResidualAdd(cur, s.ffn_out, cur, hidden, arena.stream);
      InkProfKern(profile);
    }
    if (dump) {
      LaunchInkling2AccumulateSum(cur, s.dump, kInkling2DumpPerSlot * entry.slot + 2,
                                  static_cast<std::uint32_t>(hidden),
                                  arena.stream);
    }
    // Q3 slot profile: layer-out after the FFN residual, last write wins.
    if (g_slot_trace != nullptr && !ctx.hooks_off) {
      HIP_CHECK(hipMemcpyAsync(
          g_slot_trace + static_cast<std::size_t>(entry.slot) * hidden, cur,
          hidden * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
    }

    // The prelude output and its block starts seed every re-entered pass; the
    // last core slot of a pass hands its stream to the next pass as bank_out.
    if (!prelude_saved && entry.ip + 1 == config.loop_start) {
      InkProfOpen(profile, InkProfGroup::kOther, static_cast<int>(entry.slot));
      InkProfSplit(profile, "copy-prelude");
      HIP_CHECK(hipMemcpyAsync(s.prelude, cur, hidden * sizeof(float),
                               hipMemcpyDeviceToDevice, arena.stream));
      InkProfCopy(profile);
      prelude_blocks = blocks;
      prelude_saved = true;
    }
    if (entry.ip + 1 == config.loop_end) {
      // The last core slot of every pass hands its stream to the next pass.
      InkProfOpen(profile, InkProfGroup::kOther, static_cast<int>(entry.slot));
      InkProfSplit(profile, "copy-bankout");
      HIP_CHECK(hipMemcpyAsync(s.bank_out, cur, hidden * sizeof(float),
                               hipMemcpyDeviceToDevice, arena.stream));
      InkProfCopy(profile);
      bank_out_ready = true;
    }
}

static void RunInkling2HeadProd(QwenGpuArena& arena,
                                const models::QwenModelWeights& weights,
                                Inkling2RowState& row,
                                const Inkling2StepCtx& ctx) {
  // Body below is RunInkling2Head's mix/norm/tap prefix verbatim (it carries
  // its own row/ctx aliases).
  models::inkling2::Scratch& s = row.s;
  const std::vector<float*>& blocks = row.blocks;
  const auto& config = weights.config;
  const std::size_t hidden = ctx.hidden;
  const float eps = ctx.eps;
  InkDecodeProfile* profile = ctx.profile;
  // Output head: the block mix, the final norm, the untied head and the
  // softcap, over the unpadded vocabulary only.
  InkProfOpen(profile, InkProfGroup::kHead, -1);
  if ((ctx.rows_skip & kRowsSkipHeadMix) == 0) {
    LaunchInkling2DepthMix(Inkling2MixOf(blocks, s.hidden),
                           static_cast<const float*>(weights.output_res_query.data),
                           s.normed, hidden, 1, eps, arena.stream);
  }
  InkProfKern(profile);
  if ((ctx.rows_skip & kRowsSkipHeadMix) != 0) {
    return;  // rows path: the norm + tap run after the rows mix.
  }
  LaunchRMSNorm(s.normed, static_cast<const float*>(weights.output_norm.data),
                s.normed, hidden, eps, arena.stream);
  InkProfKern(profile);
  // Debug tap LoopSlotCount(): the final-norm row.
  if (const auto tap_index =
          arena.GetTargetLayerCaptureIndex(config.LoopSlotCount());
      tap_index.has_value()) {
    if (ctx.tap_host_row != nullptr) {
      HIP_CHECK(hipMemcpyAsync(
          ctx.tap_host_row + (*tap_index * hidden), s.normed,
          hidden * sizeof(float), hipMemcpyDeviceToHost, arena.stream));
    } else if (ctx.tap_dev_row != nullptr) {
      HIP_CHECK(hipMemcpyAsync(
          ctx.tap_dev_row + (*tap_index * hidden), s.normed,
          hidden * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
    } else {
      HIP_CHECK(hipMemcpyAsync(
          arena.d_target_layer_features + (*tap_index * hidden), s.normed,
          hidden * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
    }
  }
}

// the output-head norm + tap per row, after the rows mix (same launches
// as the second half of RunInkling2HeadProd, which early-returns above when
// the rows mix path is on).
static void Inkling2RowsHeadNormTap(QwenGpuArena& arena,
                                    const models::QwenModelWeights& weights,
                                    Inkling2RowState& row,
                                    const Inkling2StepCtx& ctx,
                                    std::int8_t* fold_qs = nullptr,
                                    float* fold_ds = nullptr) {
  models::inkling2::Scratch& s = row.s;
  const auto& config = weights.config;
  const std::size_t hidden = ctx.hidden;
  const float eps = ctx.eps;
  InkDecodeProfile* profile = ctx.profile;
  InkProfOpen(profile, InkProfGroup::kHead, -1);
  // QFOLD_ATTN S6: with fold slices the norm also writes the row's S6
  // Q8_1 (same kernel body + the per-block quant, identical float output).
  if (fold_qs != nullptr && fold_ds != nullptr) {
    LaunchRMSNormQ8(s.normed,
                    static_cast<const float*>(weights.output_norm.data),
                    s.normed, fold_qs, fold_ds, hidden, eps, arena.stream);
  } else {
    LaunchRMSNorm(s.normed, static_cast<const float*>(weights.output_norm.data),
                  s.normed, hidden, eps, arena.stream);
  }
  InkProfKern(profile);
  if (const auto tap_index =
          arena.GetTargetLayerCaptureIndex(config.LoopSlotCount());
      tap_index.has_value()) {
    if (ctx.tap_host_row != nullptr) {
      HIP_CHECK(hipMemcpyAsync(
          ctx.tap_host_row + (*tap_index * hidden), s.normed,
          hidden * sizeof(float), hipMemcpyDeviceToHost, arena.stream));
    } else if (ctx.tap_dev_row != nullptr) {
      HIP_CHECK(hipMemcpyAsync(
          ctx.tap_dev_row + (*tap_index * hidden), s.normed,
          hidden * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
    } else {
      HIP_CHECK(hipMemcpyAsync(
          arena.d_target_layer_features + (*tap_index * hidden), s.normed,
          hidden * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
    }
  }
}

static void RunInkling2Visit(QwenGpuArena& arena,
                             const models::QwenModelWeights& weights,
                             const models::inkling2::WalkEntry& entry,
                             Inkling2RowState& row,
                             const Inkling2StepCtx& ctx) {
  RunVisit_G0(arena, weights, entry, row, ctx);
  RunSite_F2(arena, weights, entry, &row, 1, ctx);
  RunVisit_G1(arena, weights, entry, row, ctx);
  RunSite_F5a(arena, weights, entry, &row, 1, ctx);
  RunVisit_G2(arena, weights, entry, row, ctx);
  RunSite_F5b(arena, weights, entry, &row, 1, ctx);
  RunVisit_G3(arena, weights, entry, row, ctx);
  RunSite_F3(arena, weights, entry, &row, 1, ctx);
  RunVisit_G4(arena, weights, entry, row, ctx);
  RunSite_F1(arena, weights, entry, &row, 1, ctx);
  RunVisit_G5(arena, weights, entry, row, ctx);
}

static void RunInkling2Head(QwenGpuArena& arena,
                            const models::QwenModelWeights& weights,
                            Inkling2RowState& row,
                            const Inkling2StepCtx& ctx,
                            float* logits_row) {
  models::inkling2::Scratch& s = row.s;
  const std::vector<float*>& blocks = row.blocks;
  const auto& config = weights.config;
  const std::size_t hidden = ctx.hidden;
  const float eps = ctx.eps;
  InkDecodeProfile* profile = ctx.profile;
  // Output head: the block mix, the final norm, the untied head and the
  // softcap, over the unpadded vocabulary only.
  InkProfOpen(profile, InkProfGroup::kHead, -1);
  LaunchInkling2DepthMix(Inkling2MixOf(blocks, s.hidden),
                         static_cast<const float*>(weights.output_res_query.data),
                         s.normed, hidden, 1, eps, arena.stream);
  InkProfKern(profile);
  // QFOLD_ATTN (S6): RMSNormQ8Kernel is the RMSNormKernel<> body followed by
  // the same per-block q8_1 quant (identical float output), writing the
  // GENERIC slot, so the head GEMV can skip its standalone quant launch.
  InkQ8Fold head_fold;
  if (ctx.qfold_attn && hidden != 5120 && (hidden % 32) == 0) {
    head_fold = InkQ8FoldOf(true, SUPERROC_FP4_Q8_SLOT_GENERIC, hidden,
                            arena.stream);
  }
  if (head_fold.on) {
    LaunchRMSNormQ8(s.normed,
                    static_cast<const float*>(weights.output_norm.data),
                    s.normed, head_fold.qs, head_fold.ds, hidden, eps,
                    arena.stream);
  } else {
    LaunchRMSNorm(s.normed,
                  static_cast<const float*>(weights.output_norm.data),
                  s.normed, hidden, eps, arena.stream);
  }
  InkProfKern(profile);
  // Debug tap LoopSlotCount(): the final-norm row.
  if (const auto tap_index =
          arena.GetTargetLayerCaptureIndex(config.LoopSlotCount());
      tap_index.has_value()) {
    if (ctx.tap_host_row != nullptr) {
      HIP_CHECK(hipMemcpyAsync(
          ctx.tap_host_row + (*tap_index * hidden), s.normed,
          hidden * sizeof(float), hipMemcpyDeviceToHost, arena.stream));
    } else if (ctx.tap_dev_row != nullptr) {
      HIP_CHECK(hipMemcpyAsync(
          ctx.tap_dev_row + (*tap_index * hidden), s.normed,
          hidden * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
    } else {
      HIP_CHECK(hipMemcpyAsync(
          arena.d_target_layer_features + (*tap_index * hidden), s.normed,
          hidden * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
    }
  }
  if (arena.defer_output_head) {
    return;  // the two-stage head reads s.normed after the step
  }
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  // QFOLD_ATTN (S6): the norm kernel already quantised s.normed into the
  // GENERIC slot; take the slot GEMV and skip LaunchGEMV's quant. A declined
  // slot GEMV falls back to the full LaunchGEMV (identical re-quant).
  if (!(head_fold.on &&
        TryLaunchRocmFp4GemvSlot(weights.output.type, weights.output.data,
                                 SUPERROC_FP4_Q8_SLOT_GENERIC, logits_row,
                                 vocab, hidden, arena.stream))) {
    LaunchGEMV(weights.output.data, weights.output.type, s.normed, logits_row,
               vocab, hidden, arena.stream);
  }
  InkProfKern(profile);
  LaunchInkling2Softcap(logits_row, vocab, config.final_softcap, arena.stream);
  if (config.final_softcap != 0.0F) {
    InkProfKern(profile);
  }
}

void ExecuteInkling2DecodeStep(QwenGpuArena& arena,
                               const models::QwenModelWeights& weights,
                               tokenization::TokenId token_id,
                               std::uint32_t pos, bool compute_logits,
                               models::qwen::vision::DeviceInput* image_input,
                               const float* step_row) {
  if (image_input != nullptr && image_input->Bytes() != 0) {
    throw std::runtime_error("inkling2 vision is not supported yet (I6)");
  }
  const auto& config = weights.config;
  if (!config.inkling2) {
    throw std::runtime_error("inkling2 decode called for a non-inkling2 config");
  }
  if (arena.d_inkling_kv == nullptr || arena.d_inkling_conv == nullptr ||
      arena.d_inkling_scratch == nullptr) {
    throw std::runtime_error("inkling2 requires the loop caches");
  }
  if (pos >= arena.GetMaxContext()) {
    throw std::runtime_error("inkling2 token position exceeds the GPU context");
  }
  const DirectStep step(arena.stream);

  const std::size_t hidden = config.hidden_size;
  const std::uint32_t heads = config.num_attention_heads;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const std::size_t attn = static_cast<std::size_t>(heads) * head_dim;
  const std::size_t kv = static_cast<std::size_t>(kv_heads) * head_dim;
  const std::uint32_t n_expert = config.expert_count;
  // n_route is the file's expert_used_count (the weight denominator). n_exec
  // is how many of that ranking the FFN runs.
  const std::uint32_t n_route = config.expert_used_count;
  const std::uint32_t n_exec = InklingExpertsExecuted(n_route);
  static bool ink_config_printed = false;  // once per process, not per request
  const bool qfold = Inkling2FuseQFold();
  const bool qfold_attn = Inkling2QFoldAttn();
  const bool mixnorm = Inkling2FuseMixNorm();
  const bool copyfold = Inkling2FuseCopyFold();
  if (pos == 0 && !ink_config_printed) {
    ink_config_printed = true;
    std::fprintf(stderr,
                 "INK_CTRL fused=%d INK_EXPERTS file=%u exec=%u wave=%d conv=%d "
                 "qfold=%d mixnorm=%d copyfold=%d\n",
                 Inkling2CtrlFusedEnabled() ? 1 : 0, n_route, n_exec,
                 superroc_fp4_moe_wave_mode(),
                 Inkling2ConvFuseEnabled() ? 1 : 0, qfold ? 1 : 0,
                 mixnorm ? 1 : 0, copyfold ? 1 : 0);
  }
  const std::size_t expert_ff = config.expert_feed_forward_length;
  const std::uint32_t width = config.conv_width;
  const std::uint32_t extent = config.relative_extent;
  const std::uint32_t window = arena.GetInkling2Window();
  const std::uint32_t max_context = arena.GetMaxContext();
  const float eps = config.norm_eps_pre;
  const float inv_static = 1.0F / std::sqrt(static_cast<float>(width) + 1.0F);
  const float inv_dynamic =
      1.0F / std::sqrt(static_cast<float>(2 * width) + 1.0F);

  const auto& geometry = arena.GetInkling2KvGeometry();
  // I5A.2: the KV planes are F16 (element counts unchanged, bytes halve in
  // the arena). The F32 kernels keep their contracts for the prefill
  // attention tests; decode uses the F16 variants (exact vs F32 on
  // f16-rounded planes).
  // Local (sliding-window) rings hold window + one prompt chunk (2048, or
  // 4096 via SUPERROC_INK_PREFILL_CHUNK) so a batched prompt
  // chunk can write its keys before attending (KvLocalPlaneRows); decode
  // writes and reads them at pos % local_rows and attends the last `window`.
  const std::uint32_t local_rows = models::inkling2::KvLocalPlaneRows(window);
  __half* k_full = static_cast<__half*>(
      static_cast<void*>(arena.d_inkling_kv));
  __half* v_full = k_full + geometry.full_plane_elements;
  __half* k_local = v_full + geometry.full_plane_elements;
  __half* v_local = k_local + geometry.local_plane_elements;
  const std::size_t full_slot_plane =
      static_cast<std::size_t>(kv_heads) * max_context * head_dim;
  const std::size_t local_slot_plane =
      static_cast<std::size_t>(kv_heads) * local_rows * head_dim;

  if (arena.d_inkling_scratch_elements <
      models::inkling2::ScratchElements(config, max_context)) {
    throw std::runtime_error("inkling2 scratch is short");
  }
  auto s = arena.GetInkling2Scratch();
  const bool dump = Inkling2DumpEnabled();
  float* conv_state_base = arena.d_inkling_conv;
  const std::size_t conv_slot_floats = models::inkling2::ConvStateFloats(config);

  const int profile_pos = InkProfilePos();
  InkProfileHold profile_hold(
      arena.stream, profile_pos >= 0 &&
                        pos == static_cast<std::uint32_t>(profile_pos));
  InkDecodeProfile* profile = profile_hold.get();
  if (profile != nullptr) {
    profile->Begin();
    InkProjTraceResetForProfileToken();
    superroc_fp4_expert_split_arm(1);
  }

  InkProfOpen(profile, InkProfGroup::kOther, -1);
  if (step_row != nullptr) {
    // Raw image row. llama.cpp normalizes only token batches
    // (inkling2.cpp build_inputs, ubatch.token), so this row skips the norm.
    HIP_CHECK(hipMemcpyAsync(s.hidden, step_row, hidden * sizeof(float),
                             hipMemcpyDeviceToDevice, arena.stream));
    InkProfCopy(profile);
  } else {
    LaunchEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                          static_cast<std::uint32_t>(token_id), s.hidden, hidden,
                          arena.stream);
    InkProfKern(profile);
    InkProfOpen(profile, InkProfGroup::kNormsMix, -1);
    LaunchRMSNorm(s.hidden, static_cast<const float*>(weights.token_embd_norm.data),
                  s.hidden, hidden, eps, arena.stream);
    InkProfKern(profile);
  }

  const models::inkling2::Walk walk = models::inkling2::WalkOrder(config);
  Inkling2RowState row;
  row.s = s;
  row.pos = pos;
  row.block_cap = static_cast<std::uint32_t>(
      models::inkling2::Inkling2BlockRows(config));
  Inkling2StepCtx ctx;
  ctx.hidden = hidden;
  ctx.heads = heads;
  ctx.kv_heads = kv_heads;
  ctx.head_dim = head_dim;
  ctx.attn = attn;
  ctx.kv = kv;
  ctx.n_expert = n_expert;
  ctx.n_route = n_route;
  ctx.n_exec = n_exec;
  ctx.qfold = qfold;
  ctx.qfold_attn = qfold_attn;
  ctx.mixnorm = mixnorm;
  ctx.copyfold = copyfold;
  ctx.expert_ff = expert_ff;
  ctx.width = width;
  ctx.extent = extent;
  ctx.window = window;
  ctx.max_context = max_context;
  ctx.eps = eps;
  ctx.inv_static = inv_static;
  ctx.inv_dynamic = inv_dynamic;
  ctx.geometry = &geometry;
  ctx.k_full = k_full;
  ctx.v_full = v_full;
  ctx.k_local = k_local;
  ctx.v_local = v_local;
  ctx.full_slot_plane = full_slot_plane;
  ctx.local_slot_plane = local_slot_plane;
  ctx.local_rows = local_rows;
  ctx.conv_state_base = conv_state_base;
  ctx.conv_slot_floats = conv_slot_floats;
  ctx.profile = profile;
  ctx.dump = dump;
  for (const auto& entry : walk) {
    RunInkling2Visit(arena, weights, entry, row, ctx);
  }
  RunInkling2Head(arena, weights, row, ctx, s.logits);
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  // TRANSIENT i32 probe: result_norm corners for the last prefill step.
  if (dump && pos == 26) {
    Inkling2ProbeKernel<<<1, 1, 0, arena.stream>>>(20, s.normed);
  }
  if (dump) {
    LaunchInkling2AccumulateSum(s.normed, s.dump,
                                kInkling2DumpPerSlot * config.LoopSlotCount(),
                                static_cast<std::uint32_t>(hidden),
                                arena.stream);
    if (!arena.defer_output_head) {
      LaunchInkling2AccumulateSum(
          s.logits, s.dump, kInkling2DumpPerSlot * config.LoopSlotCount() + 1,
          vocab, arena.stream);
    }
  }
  if (!compute_logits || arena.defer_output_head) {
    InkProfEnd(profile);
    superroc_fp4_expert_split_flush();
    if (profile != nullptr) {
      InkProjTraceEmit();
    }
    return;
  }
  LaunchGPUArgmax(s.logits, s.sampled, vocab, arena.stream);
  InkProfKern(profile);
  InkProfEnd(profile);
  superroc_fp4_expert_split_flush();
  if (profile != nullptr) {
    InkProjTraceEmit();
  }
}

// One device block of 8 x ScratchElements floats holding the per-row
// scratch of ExecuteInkling2DecodeRows (each buffer carved as [8][n], so a
// row's buffers are contiguous for the multi-row kernels). Allocated on
// first use and kept for the process; grown when a larger config arrives.
static float* g_inkling_rows_scratch = nullptr;
static std::size_t g_inkling_rows_scratch_elements = 0;

static float* Inkling2RowsScratchBase(const core::ModelConfig& config,
                                      std::uint32_t max_context) {
  const std::size_t need =
      8 * models::inkling2::ScratchElements(config, max_context);
  if (g_inkling_rows_scratch == nullptr ||
      g_inkling_rows_scratch_elements < need) {
    g_inkling_rows_scratch_elements = 0;
    HIP_CHECK(hipFree(std::exchange(g_inkling_rows_scratch, nullptr)));
    HIP_CHECK(hipMalloc(&g_inkling_rows_scratch, need * sizeof(float)));
    g_inkling_rows_scratch_elements = need;
  }
  return g_inkling_rows_scratch;
}

// ----  rows launches (verify path only; the single-row step is untouched).
//
// Each Inkling2Rows* function below runs one visit's launches for all rows
// through the exact R-row (1..8) kernels whose tests prove them bit-identical
// to R single-row launches. The driver calls them around the per-row visit
// loops: the loops keep their state mutations (blocks vectors, tap copies,
// resid adds, prelude/bank_out copies) and skip the matching single-row
// launches (ctx.rows_skip bits). Row r's inputs always come from the stage
// the single-row order would have produced (F-sites before G-loops, gates
// before attention, mixes before norms), and every row's outputs land in
// that row's own ScratchAtRows buffers, so the arithmetic is R sequential
// decode steps'. Shared Q8 slots are never used here (nullptr Q8): in rows
// mode no consumer reads them (RunF2Readys re-prepares per row; RunF1Single
// self-quantizes), so the float rows stay bit-identical without the writes.

// Stage one shared query (nq floats) for nrows rows into g_ink_rows_temp;
// row r reads base + r * nq.
static const float* Inkling2RowsStageQuery(const float* query, std::size_t nq,
                                           std::uint32_t nrows,
                                           hipStream_t stream) {
  Inkling2RowsStageEnsure(0, static_cast<std::size_t>(nrows) * nq);
  Inkling2RowPtrs8 src = {};
  for (std::uint32_t r = 0; r < nrows; ++r) {
    src.p[r] = query;
  }
  Inkling2LaunchGatherRows(src, g_ink_rows_temp, nrows,
                           static_cast<std::uint32_t>(nq), stream);
  return g_ink_rows_temp;
}

// Build the device Inkling2MixArgs array for nrows rows (each row's blocks
// plus its current stream row). All rows carry the same count: every row
// runs the same walk, so the block vectors grow identically. A mismatch
// throws like Inkling2MixOf itself does (unreachable; loud, never silent).
// The rows depth-mix arguments on the host, shared by the upload below and
// the by-value launches.
static void Inkling2RowsFillHostArgs(Inkling2RowState* rows,
                                      std::uint32_t nrows,
                                      float* const* currents,
                                      Inkling2MixArgs* host_args) {
  std::size_t count = 0;
  for (std::uint32_t r = 0; r < nrows; ++r) {
    const Inkling2MixArgs a = Inkling2MixOf(rows[r].blocks, currents[r]);
    if (r == 0) {
      count = a.count;
    } else if (a.count != count) {
      throw std::runtime_error("inkling2: rows mix arg counts differ");
    }
    host_args[r] = a;
  }
}

static void Inkling2RowsBuildArgs(Inkling2RowState* rows, std::uint32_t nrows,
                                  float* const* currents, hipStream_t stream) {
  static Inkling2MixArgs host_args[8];
  Inkling2RowsFillHostArgs(rows, nrows, currents, host_args);
  HIP_CHECK(hipMemcpyAsync(
      g_ink_rows_mixargs, host_args,
      static_cast<std::size_t>(nrows) * sizeof(Inkling2MixArgs),
      hipMemcpyHostToDevice, stream));
}

// The same arguments packed by value for the launches that take them in
// their kernel arguments (control rows form, SUPERROC_INK_ROWS2 bit 4).
inline Inkling2MixArgs8 Inkling2RowsPackArgs8(Inkling2RowState* rows,
                                              std::uint32_t nrows,
                                              float* const* currents) {
  Inkling2MixArgs8 packed = {};
  Inkling2RowsFillHostArgs(rows, nrows, currents, packed.a);
  return packed;
}

// Cross-session batch: the per-session conv state base for `slot`, uploaded
// as a device array of row pointers (null outside multi-row batches, where the
// rows kernel uses the single shared `state`). One upload per rows launch.
static float* const* Inkling2RowsConvStates(const Inkling2StepCtx& ctx,
                                            std::uint32_t slot,
                                            std::uint32_t nrows,
                                            hipStream_t stream) {
  if (!ctx.multi_rows) {
    return nullptr;
  }
  static float* host[8];
  for (std::uint32_t r = 0; r < nrows; ++r) {
    host[r] = ctx.conv_base_row[r] +
              static_cast<std::size_t>(slot) * ctx.conv_slot_floats;
  }
  Inkling2RowsSessionEnsure(stream);
  HIP_CHECK(hipMemcpyAsync(
      g_ink_rows_convstate, host,
      static_cast<std::size_t>(nrows) * sizeof(float*), hipMemcpyHostToDevice,
      stream));
  return g_ink_rows_convstate;
}

// Family 6 (bit 32): the G1 K/V short convolution for all rows, writing the
// full per-row conv snapshots (the driver skips its segment copies). The two
// non-SWA conv-projection GEMVs already ran in the per-row loop (row taps),
// so the inputs match the single-row order exactly.
static void Inkling2RowsConvG1(QwenGpuArena& arena,
                               const models::QwenModelWeights& weights,
                               const models::inkling2::WalkEntry& entry,
                               Inkling2RowState* rows, std::uint32_t nrows,
                               const Inkling2StepCtx& ctx,
                               float* row_conv_out) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const std::uint32_t kv_heads = ctx.kv_heads;
  const std::size_t kv = ctx.kv;
  const std::uint32_t width = ctx.width;
  const std::uint32_t head_dim = ctx.head_dim;
  const std::uint32_t kv32 = static_cast<std::uint32_t>(kv);
  const std::size_t conv_n = static_cast<std::size_t>(width) * kv_heads;
  const std::size_t row_conv_stride =
      static_cast<std::size_t>(config.LoopSlotCount()) *
      ctx.conv_slot_floats;
  float* slot_conv = ctx.conv_state_base +
                     static_cast<std::size_t>(entry.slot) *
                         ctx.conv_slot_floats;
  const float* k_conv = static_cast<const float*>(layer.attn_k_conv.data);
  const float* v_conv = static_cast<const float*>(layer.attn_v_conv.data);
  const bool conv_fuse = Inkling2ConvFuseEnabled();
  hipStream_t stream = arena.stream;
  float* const* state_rows =
      Inkling2RowsConvStates(ctx, entry.slot, nrows, stream);
  const std::uint32_t tap_stride = Inkling2RowsStride(rows[1].s.conv_tap,
                                                      rows[0].s.conv_tap);
  if (swa) {
    if (conv_fuse) {
      LaunchInkling2ConvKVRows(
          rows[0].s.k, kv32, rows[0].s.v, kv32, slot_conv,
          models::inkling2::ConvSegK(), models::inkling2::ConvSegV(config),
          k_conv, v_conv, nullptr, 0, nullptr, 0, head_dim, rows[0].s.k, kv32,
          rows[0].s.v, kv32, kv32, nrows, width, ctx.inv_static, row_conv_out,
          row_conv_stride, stream, state_rows);
    } else {
      LaunchInkling2ConvRows(rows[0].s.k, kv32, slot_conv,
                             models::inkling2::ConvSegK(), k_conv, nullptr, 0,
                             head_dim, rows[0].s.k, kv32, kv32, nrows, width,
                             ctx.inv_static, row_conv_out, row_conv_stride,
                             stream, state_rows);
      LaunchInkling2ConvRows(rows[0].s.v, kv32, slot_conv,
                             models::inkling2::ConvSegV(config), v_conv,
                             nullptr, 0, head_dim, rows[0].s.v, kv32, kv32,
                             nrows, width, ctx.inv_static, row_conv_out,
                             row_conv_stride, stream, state_rows);
    }
    return;
  }
  if (conv_fuse) {
    LaunchInkling2ConvKVRows(
        rows[0].s.k, kv32, rows[0].s.v, kv32, slot_conv,
        models::inkling2::ConvSegK(), models::inkling2::ConvSegV(config),
        k_conv, v_conv, rows[0].s.conv_tap, tap_stride,
        rows[0].s.conv_tap + conv_n, tap_stride, head_dim, rows[0].s.k, kv32,
        rows[0].s.v, kv32, kv32, nrows, width, ctx.inv_dynamic, row_conv_out,
        row_conv_stride, stream, state_rows);
    return;
  }
  LaunchInkling2ConvRows(rows[0].s.k, kv32, slot_conv,
                         models::inkling2::ConvSegK(), k_conv,
                         rows[0].s.conv_tap, tap_stride, head_dim, rows[0].s.k,
                         kv32, kv32, nrows, width, ctx.inv_dynamic,
                         row_conv_out, row_conv_stride, stream, state_rows);
  LaunchInkling2ConvRows(rows[0].s.v, kv32, slot_conv,
                         models::inkling2::ConvSegV(config), v_conv,
                         rows[0].s.conv_tap + conv_n, tap_stride, head_dim,
                         rows[0].s.v, kv32, kv32, nrows, width, ctx.inv_dynamic,
                         row_conv_out, row_conv_stride, stream, state_rows);
}

// Family 6 (bit 32): the G4 attn-out convolution for all rows. Fused: one
// ConvResidRows (conv + residual/copy, like the single fused launch).
// Unfused: one ConvRows; the residual/copy stays in the per-row loop.
static void Inkling2RowsConvG4(QwenGpuArena& arena,
                               const models::QwenModelWeights& weights,
                               const models::inkling2::WalkEntry& entry,
                               Inkling2RowState* rows, std::uint32_t nrows,
                               const Inkling2StepCtx& ctx,
                               float* row_conv_out) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t hidden_u = static_cast<std::uint32_t>(hidden);
  const std::uint32_t width = ctx.width;
  const std::size_t row_conv_stride =
      static_cast<std::size_t>(config.LoopSlotCount()) *
      ctx.conv_slot_floats;
  float* slot_conv = ctx.conv_state_base +
                     static_cast<std::size_t>(entry.slot) *
                         ctx.conv_slot_floats;
  const bool conv_fuse = Inkling2ConvFuseEnabled();
  const bool block_start = entry.ip % config.mix_block_size == 0;
  const bool restart =
      ctx.copyfold && entry.pass >= 1 && entry.ip == config.loop_start;
  hipStream_t stream = arena.stream;
  float* const* state_rows =
      Inkling2RowsConvStates(ctx, entry.slot, nrows, stream);
  const std::uint32_t proj_stride =
      Inkling2RowsStride(rows[1].s.proj, rows[0].s.proj);
  const float* add_base = nullptr;
  std::uint32_t add_stride = 0;
  if (!block_start) {
    add_base = restart ? rows[0].s.prelude : rows[0].s.hidden;
    add_stride = Inkling2RowsStride(restart ? rows[1].s.prelude : rows[1].s.hidden,
                                    restart ? rows[0].s.prelude : rows[0].s.hidden);
  }
  const std::uint32_t out_stride =
      Inkling2RowsStride(rows[1].s.hidden, rows[0].s.hidden);
  if (conv_fuse) {
    LaunchInkling2ConvResidRows(
        rows[0].s.proj, proj_stride, slot_conv,
        models::inkling2::ConvSegAttnOut(config),
        static_cast<const float*>(layer.attn_post_conv.data), rows[0].s.proj,
        proj_stride, hidden_u, nrows, width, ctx.inv_static, add_base,
        add_stride, rows[0].s.hidden, out_stride, !block_start, row_conv_out,
        row_conv_stride, stream, state_rows);
    return;
  }
  LaunchInkling2ConvRows(rows[0].s.proj, proj_stride, slot_conv,
                         models::inkling2::ConvSegAttnOut(config),
                         static_cast<const float*>(layer.attn_post_conv.data),
                         nullptr, 0, ctx.head_dim, rows[0].s.proj, proj_stride,
                         hidden_u, nrows, width, ctx.inv_static, row_conv_out,
                         row_conv_stride, stream, state_rows);
}

// Family 6 (bit 32): the G5 ffn-out convolution for all rows (fused or plain;
// the plain residual stays in the per-row loop).
static void Inkling2RowsConvG5(QwenGpuArena& arena,
                               const models::QwenModelWeights& weights,
                               const models::inkling2::WalkEntry& entry,
                               Inkling2RowState* rows, std::uint32_t nrows,
                               const Inkling2StepCtx& ctx,
                               float* row_conv_out) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t hidden_u = static_cast<std::uint32_t>(hidden);
  const std::uint32_t width = ctx.width;
  const std::size_t row_conv_stride =
      static_cast<std::size_t>(config.LoopSlotCount()) *
      ctx.conv_slot_floats;
  float* slot_conv = ctx.conv_state_base +
                     static_cast<std::size_t>(entry.slot) *
                         ctx.conv_slot_floats;
  const bool conv_fuse = Inkling2ConvFuseEnabled();
  hipStream_t stream = arena.stream;
  float* const* state_rows =
      Inkling2RowsConvStates(ctx, entry.slot, nrows, stream);
  const std::uint32_t ffn_stride =
      Inkling2RowsStride(rows[1].s.ffn_out, rows[0].s.ffn_out);
  const std::uint32_t out_stride =
      Inkling2RowsStride(rows[1].s.hidden, rows[0].s.hidden);
  if (conv_fuse) {
    LaunchInkling2ConvResidRows(
        rows[0].s.ffn_out, ffn_stride, slot_conv,
        models::inkling2::ConvSegFfnOut(config),
        static_cast<const float*>(layer.ffn_post_conv.data), rows[0].s.ffn_out,
        ffn_stride, hidden_u, nrows, width, ctx.inv_static, rows[0].s.hidden,
        out_stride, rows[0].s.hidden, out_stride, true, row_conv_out,
        row_conv_stride, stream, state_rows);
    return;
  }
  LaunchInkling2ConvRows(rows[0].s.ffn_out, ffn_stride, slot_conv,
                         models::inkling2::ConvSegFfnOut(config),
                         static_cast<const float*>(layer.ffn_post_conv.data),
                         nullptr, 0, ctx.head_dim, rows[0].s.ffn_out,
                         ffn_stride, hidden_u, nrows, width, ctx.inv_static,
                         row_conv_out, row_conv_stride, stream, state_rows);
}

// Family 7 (bit 64): the G2 fused attention prologue for all rows (fuse path
// only; the unfused clips/norms have no R-row form and stay per-row).
static void Inkling2RowsPrologue(QwenGpuArena& arena,
                                 const models::QwenModelWeights& weights,
                                 const models::inkling2::WalkEntry& entry,
                                 Inkling2RowState* rows, std::uint32_t nrows,
                                 const Inkling2StepCtx& ctx) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  hipStream_t stream = arena.stream;
  // taus pre-uploaded once per ExecuteInkling2DecodeRows step (same pos
  // every visit); the device buffer already holds this step's values.
  Inkling2RowsP2cEnsure(stream);
  LaunchInkling2AttnPrologueRows(
      rows[0].s.q, Inkling2RowsStride(rows[1].s.q, rows[0].s.q),
      static_cast<const float*>(layer.attn_q_clip.data), rows[0].s.k,
      Inkling2RowsStride(rows[1].s.k, rows[0].s.k), rows[0].s.rel,
      Inkling2RowsStride(rows[1].s.rel, rows[0].s.rel),
      static_cast<const float*>(layer.attn_rel_clip.data), ctx.heads,
      ctx.kv_heads, ctx.head_dim, config.relative_dims, config.qk_clip,
      config.relative_clip, g_ink_rows_tau, !swa, nrows, stream);
}

// Family 7 (bit 64): the G3 fused attention for all rows: one RelNormKvRows
// (value norm + KV write + rel table; all rows' KV lands before any row's
// attention) then one DecodeAttentionV2Rows (row r attends positions <=
// pos0 + r). Fuse + V2 path only; anything else stays per-row.
static void Inkling2RowsAttn(QwenGpuArena& arena,
                             const models::QwenModelWeights& weights,
                             const models::inkling2::WalkEntry& entry,
                             Inkling2RowState* rows, std::uint32_t nrows,
                             const Inkling2StepCtx& ctx) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t heads = ctx.heads;
  const std::uint32_t kv_heads = ctx.kv_heads;
  const std::uint32_t head_dim = ctx.head_dim;
  const std::size_t attn = ctx.attn;
  const std::uint32_t extent = ctx.extent;
  const std::uint32_t window = ctx.window;
  const std::uint32_t max_context = ctx.max_context;
  const float eps = ctx.eps;
  const auto& geometry = *ctx.geometry;
  const std::uint32_t local_rows = ctx.local_rows;
  const bool is_local =
      geometry.local_ordinal[entry.slot] != 0xff;
  const std::uint32_t ordinal = is_local
                                    ? geometry.local_ordinal[entry.slot]
                                    : geometry.full_ordinal[entry.slot];
  if (ordinal == 0xff) {
    throw std::runtime_error("inkling2: cache slot has no plane ordinal");
  }
  const std::uint32_t plane_rows = is_local ? local_rows : max_context;
  const std::size_t slot_plane = is_local ? ctx.local_slot_plane
                                          : ctx.full_slot_plane;
  __half* k_base = (is_local ? ctx.k_local : ctx.k_full) +
                   static_cast<std::size_t>(ordinal) * slot_plane;
  __half* v_base = (is_local ? ctx.v_local : ctx.v_full) +
                   static_cast<std::size_t>(ordinal) * slot_plane;
  hipStream_t stream = arena.stream;
  Inkling2RowsP2cEnsure(stream);
  // Cross-session batch: row r writes/reads its own session's KV plane at its
  // own position. Upload the per-row plane bases; positions were staged by the
  // driver. Outside a batch the rows kernels use k_base/v_base/pos0.
  __half* const* k_rows_mut = nullptr;
  __half* const* v_rows_mut = nullptr;
  const __half* const* k_rows_dev = nullptr;
  const __half* const* v_rows_dev = nullptr;
  const std::uint32_t* pos_dev = nullptr;
  const std::uint32_t* pos_host = nullptr;
  // Per-row KV plane base pointers (host copy). Populated for a cross-session
  // batch so the per-row single-step V2 attention below can be handed each
  // session's own plane; also uploaded (g_ink_rows_kbase/vbase) for the rows
  // RelNormKv kernel.
  static __half* host_k[8];
  static __half* host_v[8];
  if (ctx.multi_rows) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
      host_k[r] = (is_local ? ctx.k_local_row[r] : ctx.k_full_row[r]) +
                  static_cast<std::size_t>(ordinal) * slot_plane;
      host_v[r] = (is_local ? ctx.v_local_row[r] : ctx.v_full_row[r]) +
                  static_cast<std::size_t>(ordinal) * slot_plane;
    }
    Inkling2RowsSessionEnsure(stream);
    HIP_CHECK(hipMemcpyAsync(g_ink_rows_kbase, host_k,
                             static_cast<std::size_t>(nrows) * sizeof(__half*),
                             hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(g_ink_rows_vbase, host_v,
                             static_cast<std::size_t>(nrows) * sizeof(__half*),
                             hipMemcpyHostToDevice, stream));
    k_rows_mut = g_ink_rows_kbase;
    v_rows_mut = g_ink_rows_vbase;
    k_rows_dev = reinterpret_cast<const __half* const*>(g_ink_rows_kbase);
    v_rows_dev = reinterpret_cast<const __half* const*>(g_ink_rows_vbase);
    pos_dev = g_ink_rows_pos;
    pos_host = ctx.pos_row;
  }
  const std::uint32_t table_stride =
      Inkling2RowsStride(rows[1].s.table, rows[0].s.table);
  LaunchInkling2RelNormKvRows(
      rows[0].s.v, Inkling2RowsStride(rows[1].s.v, rows[0].s.v), rows[0].s.k,
      Inkling2RowsStride(rows[1].s.k, rows[0].s.k), k_base, v_base,
      static_cast<const float*>(layer.attn_rel_bias.data), rows[0].s.rel,
      Inkling2RowsStride(rows[1].s.rel, rows[0].s.rel), rows[0].s.sinks,
      Inkling2RowsStride(rows[1].s.sinks, rows[0].s.sinks), rows[0].s.table,
      table_stride, kv_heads, head_dim, config.relative_dims, heads, extent,
      plane_rows, is_local ? 1U : 0U, rows[0].pos, nrows, eps, stream,
      k_rows_mut, v_rows_mut, pos_dev);
  // Lazy int8 catch-up for the rows pass, exactly as the plain V6 site
  // (the G3 V2 launch below): the shadow holds full-slot plane rows
  // [0, q_s); quantize the rows committed since — [q_s, n_cells_last)
  // were just written by the RelNormKv rows launch above on this stream —
  // and advance q_s. Armed only for the single-arena rows pass (a
  // cross-session batch reads per-row session planes the arena shadow does
  // not mirror) and when the deepest row routes the int8 V6 path; rows that
  // route S2 (n_cells <= 1024) keep the F16 S2 kernels, like the plain
  // site. The armed pointers feed the V6 shared-rows groups and the
  // leftover per-row V2 calls below; a rejected draft rewinds q_s via
  // QwenGpuArena::RestoreState's clamp, so rewritten rows re-quantize.
  const std::int8_t* rows_k8 = nullptr;
  const std::int8_t* rows_v8 = nullptr;
  const float* rows_k8s = nullptr;
  const float* rows_v8s = nullptr;
  const std::uint32_t n_cells_last =
      ctx.multi_rows ? 0U
                     : (rows[0].pos + nrows < plane_rows
                            ? rows[0].pos + nrows
                            : plane_rows);
  if (arena.d_inkling_kv8 != nullptr && !ctx.multi_rows && !is_local &&
      Inkling2DattnV2UsesKv8(n_cells_last, head_dim)) {
    const std::uint32_t qs = arena.inkling_kv8_rows[entry.slot];
    const std::uint32_t q_rows = qs < n_cells_last ? qs : n_cells_last;
    const std::size_t slot_scale =
        static_cast<std::size_t>(kv_heads) * max_context;
    std::int8_t* const slot_k8 =
        arena.d_inkling_kv8 +
        static_cast<std::size_t>(ordinal) * slot_plane;
    std::int8_t* const slot_v8 =
        arena.d_inkling_kv8 + geometry.full_plane_elements +
        static_cast<std::size_t>(ordinal) * slot_plane;
    float* const slot_k8s =
        arena.d_inkling_kv8_scales +
        static_cast<std::size_t>(ordinal) * slot_scale;
    float* const slot_v8s =
        arena.d_inkling_kv8_scales +
        static_cast<std::size_t>(geometry.full_slots) * slot_scale +
        static_cast<std::size_t>(ordinal) * slot_scale;
    LaunchInkling2FullKvQuantRows(
        k_base, v_base, slot_k8, slot_v8, slot_k8s, slot_v8s, kv_heads,
        head_dim, plane_rows, q_rows, n_cells_last, stream);
    arena.inkling_kv8_rows[entry.slot] = n_cells_last;
    rows_k8 = slot_k8;
    rows_v8 = slot_v8;
    rows_k8s = slot_k8s;
    rows_v8s = slot_v8s;
  }
  const bool fuse = Inkling2UseAttnFuse();
  const std::uint32_t q_stride =
      Inkling2RowsStride(rows[1].s.q, rows[0].s.q);
  const std::uint32_t scores_row_stride =
      Inkling2RowsStride(rows[1].s.scores, rows[0].s.scores);
  const std::uint32_t attn_stride =
      Inkling2RowsStride(rows[1].s.attn, rows[0].s.attn);
  const std::uint32_t partials_row_stride =
      Inkling2RowsStride(rows[1].s.dattn_partials, rows[0].s.dattn_partials);
  const std::uint32_t gate_stride =
      Inkling2RowsStride(rows[1].s.gate, rows[0].s.gate);
  if (nrows >= 2) {
    // Rows (>1): run the EXACT single-step V2 decode attention once per row,
    // each on its own KV plane at its own position. The batched S2Rows/M1Rows/
    // V6Rows kernels are NOT byte-identical to the single launcher under the
    // served env (DATTN_QKPAR reduces the score dot in a different FP order —
    // proven: the strict rows-vs-single test passes for every bit except 64
    // under the served setup env), so a byte-exact rows pass needs the single kernel.
    // A cross-session batch (ctx.multi_rows) gives each row its own session
    // plane and staged position; the single-arena rows pass shares k_base/
    // v_base and walks positions pos0+r exactly as the removed batched launch
    // did. RelNormKv above already wrote each row's plane with per-row exact
    // math; the row projection and everything downstream stay batched.
    // Visits on the S2 path, and full-context visits on the V6 path, run
    // 2..8 rows per launch on shared K/V tiles (same bits per row) when the
    // rows share one split count; the rest run per row.
    std::uint32_t r_begin = 0;
    if (!ctx.multi_rows && models::inkling2::Inkling2VattnSharedEnabled()) {
      // Widest group tried per form (the launchers accept 2..8; the S2
      // kernels spill scalar registers past 4 rows, the V6 kernels do not
      // spill until 8, so production groups them differently). The one-pass
      // window kernel takes all rows at once.
      const std::uint32_t kS2GroupMax = Inkling2WindowAttentionOn() ? 8U : 4U;
      constexpr std::uint32_t kV6GroupMax = 8U;
      while (r_begin + 2U <= nrows) {
        const std::uint32_t rem = nrows - r_begin;
        const std::size_t rb = r_begin;
        std::uint32_t rc = std::min(rem, kS2GroupMax);
        bool ran = LaunchInkling2DecodeAttentionS2SharedRows(
            rows[0].s.q + rb * q_stride, q_stride, k_base, v_base,
            rows[0].s.table + rb * table_stride, table_stride,
            rows[0].s.scores + rb * scores_row_stride, max_context,
            scores_row_stride, rows[0].s.attn + rb * attn_stride, attn_stride,
            rows[0].s.dattn_partials + rb * partials_row_stride,
            partials_row_stride, heads, kv_heads, head_dim, plane_rows,
            is_local ? window : plane_rows, rows[0].pos + r_begin, extent, rc,
            stream, fuse ? rows[0].s.gate + rb * gate_stride : nullptr,
            gate_stride, arena.d_inkling_s2_done);
        if (!ran && !is_local) {
          rc = std::min(rem, kV6GroupMax);
          ran = LaunchInkling2DecodeAttentionV6SharedRows(
              rows[0].s.q + rb * q_stride, q_stride, k_base, v_base,
              rows[0].s.table + rb * table_stride, table_stride,
              rows[0].s.scores + rb * scores_row_stride, max_context,
              scores_row_stride, rows[0].s.attn + rb * attn_stride,
              attn_stride,
              rows[0].s.dattn_partials + rb * partials_row_stride,
              partials_row_stride, heads, kv_heads, head_dim, plane_rows,
              rows[0].pos + r_begin, extent, rc, stream,
              fuse ? rows[0].s.gate + rb * gate_stride : nullptr,
              gate_stride, rows_k8, rows_v8, rows_k8s, rows_v8s);
        }
        if (!ran) {
          break;
        }
        r_begin += rc;
      }
      static unsigned long long shared_visits = 0;
      if (r_begin != 0 && (shared_visits++ & 0xffffULL) == 0ULL) {
        std::fprintf(stderr,
                     "inkling2: shared-tile verify attention ran (rows=%u, "
                     "visits so far %llu)\n",
                     static_cast<unsigned>(nrows), shared_visits);
      }
    }
    for (std::uint32_t r = r_begin; r < nrows; ++r) {
      const std::size_t rr = r;
      const __half* const k_r = ctx.multi_rows ? host_k[r] : k_base;
      const __half* const v_r = ctx.multi_rows ? host_v[r] : v_base;
      const std::uint32_t pos_r =
          pos_host != nullptr ? pos_host[r] : (rows[0].pos + r);
      const std::uint32_t n_cells_r =
          is_local ? std::min(pos_r + 1U, window)
                   : std::min(pos_r + 1U, plane_rows);
      (void)LaunchInkling2DecodeAttentionV2(
          rows[0].s.q + rr * q_stride, k_r, v_r,
          rows[0].s.table + rr * table_stride,
          rows[0].s.scores + rr * scores_row_stride, max_context,
          rows[0].s.attn + rr * attn_stride,
          rows[0].s.dattn_partials + rr * partials_row_stride, heads,
          kv_heads, head_dim, n_cells_r, plane_rows, is_local ? 1U : 0U, pos_r,
          extent, stream, fuse ? rows[0].s.gate + rr * gate_stride : nullptr,
          nullptr, nullptr, rows_k8, rows_v8, rows_k8s, rows_v8s,
          arena.d_inkling_s2_done);
    }
  } else {
    HIP_CHECK(hipMemsetAsync(g_ink_rows_done, 0,
                             static_cast<std::size_t>(kv_heads) * nrows *
                                 sizeof(std::uint32_t),
                             stream));
    // QFOLD_ATTN S4: the rows attention writes each row's S4 Q8_1 into the
    // per-row fold buffer exactly when the single row folds; F3 reads it via
    // verify_m_q.
    const bool fold_s4 = InkRowsFoldS4For(ctx, nrows);
    if (fold_s4) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_attn, attn);
    }
    Inkling2WindowAttention one;
    one.q = rows[0].s.q;
    one.k = ctx.multi_rows ? host_k[0] : k_base;
    one.v = ctx.multi_rows ? host_v[0] : v_base;
    one.table = rows[0].s.table;
    one.gate = fuse ? rows[0].s.gate : nullptr;
    one.partials = rows[0].s.dattn_partials;
    one.out = rows[0].s.attn;
    one.codes = fold_s4 ? g_ink_rows_q8_attn.qs : nullptr;
    one.deltas = fold_s4 ? g_ink_rows_q8_attn.ds : nullptr;
    one.heads = heads;
    one.kv_heads = kv_heads;
    one.head_dim = head_dim;
    one.plane_rows = plane_rows;
    one.pos0 = pos_host != nullptr ? pos_host[0] : rows[0].pos;
    one.extent = extent;
    one.window = is_local ? window : plane_rows;
    if (nrows != 1 || !LaunchInkling2DecodeAttentionWindow(one, stream)) {
      LaunchInkling2DecodeAttentionV2Rows(
        rows[0].s.q, q_stride, k_base, v_base, rows[0].s.table, table_stride,
        rows[0].s.scores, max_context, scores_row_stride, rows[0].s.attn,
        attn_stride, rows[0].s.dattn_partials, partials_row_stride,
        g_ink_rows_done, heads, kv_heads, head_dim, plane_rows,
        is_local ? 1U : 0U, window, rows[0].pos, extent, nrows, stream,
        fuse ? rows[0].s.gate : nullptr, gate_stride,
        fold_s4 ? g_ink_rows_q8_attn.qs : nullptr,
        fold_s4 ? static_cast<std::uint32_t>(attn) : 0,
        fold_s4 ? g_ink_rows_q8_attn.ds : nullptr,
        fold_s4 ? static_cast<std::uint32_t>(attn / 32) : 0, k_rows_dev,
        v_rows_dev, pos_dev, pos_host);
    }
    // Debug (SUPERROC_INK_QFOLD_CHECK=1): verify the rows S4 bytes against a
    // standalone quant of the same rows.
    if (fold_s4) {
      for (std::uint32_t r = 0; r < nrows; ++r) {
        InkRowsQ8FoldCheck(rows[r].s.attn,
                           g_ink_rows_q8_attn.qs +
                               static_cast<std::size_t>(r) * attn,
                           g_ink_rows_q8_attn.ds +
                               static_cast<std::size_t>(r) * (attn / 32),
                           attn, stream, "s4", static_cast<int>(r));
      }
    }
  }
  (void)swa;
  (void)hidden;
  (void)attn;
}

// Family 8 (bit 128): the G0 loop-slot control (count 3) for all rows. The
// per-row skip loop already ran the same fuse check for its row; when every
// row passes, one ControlFusedRows runs the arithmetic, else the original
// per-row fused/unfused lines run (shapes are row-independent, so in practice
// the rows launch always applies).
static void Inkling2RowsControlG0(QwenGpuArena& arena,
                                  const models::QwenModelWeights& weights,
                                  const models::inkling2::WalkEntry& entry,
                                  Inkling2RowState* rows, std::uint32_t nrows,
                                  const Inkling2StepCtx& ctx) {
  const auto& config = weights.config;
  if (entry.pass < 1) {
    return;
  }
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t hidden_u = static_cast<std::uint32_t>(hidden);
  const std::uint32_t rank =
      static_cast<std::uint32_t>(config.loop_gate_rank);
  hipStream_t stream = arena.stream;
  const bool ctrl_fused = Inkling2CtrlFusedEnabled();
  const bool distinct = rows[0].attn_in[0] != rows[0].attn_in[1] &&
                        rows[0].attn_in[0] != rows[0].attn_in[2] &&
                        rows[0].attn_in[1] != rows[0].attn_in[2];
  bool all_fuse = ctrl_fused && distinct &&
                  Inkling2ControlFusedShapeOk(hidden_u, rank);
  // Without bit 128 this runs the original per-row lines (deferred until
  // after the rows mix when the mix path is on: control reads the mix).
  const bool want_rows = (Inkling2RowsMulti() & 128u) != 0u;
  if (!want_rows) {
    all_fuse = false;
  }
  for (std::uint32_t r = 0; all_fuse && r < nrows; ++r) {
    float* in0 = rows[r].attn_in[0];
    float* in1 = rows[r].attn_in[1];
    float* in2 = rows[r].attn_in[2];
    all_fuse =
        InkPtr16(rows[r].s.gate) && InkPtr16(rows[r].s.ctrl_gate) &&
        InkPtr16(rows[r].s.ctrl_gain) && InkPtr16(rows[r].s.ctrl_forget) &&
        InkPtr16(rows[r].s.msg) && InkPtr16(in0) && InkPtr16(in1) &&
        InkPtr16(in2) && InkCtrlTensorOk(layer.loop_ctrl_down[0]) &&
        InkCtrlTensorOk(layer.loop_ctrl_down[1]) &&
        InkCtrlTensorOk(layer.loop_ctrl_down[2]) &&
        InkCtrlTensorOk(layer.loop_ctrl_gain[0]) &&
        InkCtrlTensorOk(layer.loop_ctrl_gain[1]) &&
        InkCtrlTensorOk(layer.loop_ctrl_gain[2]) &&
        InkCtrlTensorOk(layer.loop_ctrl_forget[0]) &&
        InkCtrlTensorOk(layer.loop_ctrl_forget[1]) &&
        InkCtrlTensorOk(layer.loop_ctrl_forget[2]);
  }
  // Rows the skip loop left empty (skip set + fuse true) still need their
  // fused launches; rows failing fuse got the loop's unfused lines already.
  if (!all_fuse) {
    if (want_rows) {
      Inkling2RowsFallbackOnce(7, "g0control-perrow");
    }
    for (std::uint32_t r = 0; r < nrows; ++r) {
      models::inkling2::Scratch& s = rows[r].s;
      float* inputs[3] = {rows[r].attn_in[0], rows[r].attn_in[1],
                          rows[r].attn_in[2]};
      const bool fuse_row =
          ctrl_fused && inputs[0] != inputs[1] && inputs[0] != inputs[2] &&
          inputs[1] != inputs[2] &&
          Inkling2ControlFusedShapeOk(hidden_u, rank) && InkPtr16(s.gate) &&
          InkPtr16(s.ctrl_gate) && InkPtr16(s.ctrl_gain) &&
          InkPtr16(s.ctrl_forget) && InkPtr16(s.msg) && InkPtr16(inputs[0]) &&
          InkPtr16(inputs[1]) && InkPtr16(inputs[2]) &&
          InkCtrlTensorOk(layer.loop_ctrl_down[0]) &&
          InkCtrlTensorOk(layer.loop_ctrl_down[1]) &&
          InkCtrlTensorOk(layer.loop_ctrl_down[2]) &&
          InkCtrlTensorOk(layer.loop_ctrl_gain[0]) &&
          InkCtrlTensorOk(layer.loop_ctrl_gain[1]) &&
          InkCtrlTensorOk(layer.loop_ctrl_gain[2]) &&
          InkCtrlTensorOk(layer.loop_ctrl_forget[0]) &&
          InkCtrlTensorOk(layer.loop_ctrl_forget[1]) &&
          InkCtrlTensorOk(layer.loop_ctrl_forget[2]);
      if (!fuse_row) {
        continue;  // the skip loop ran this row's unfused lines already.
      }
      const float* down_p[3];
      const float* gain_p[3];
      const float* forget_p[3];
      float* cur_p[3];
      const float* msg_p[3];
      for (std::uint32_t j = 0; j < 3; ++j) {
        down_p[j] = static_cast<const float*>(layer.loop_ctrl_down[j].data);
        gain_p[j] = static_cast<const float*>(layer.loop_ctrl_gain[j].data);
        forget_p[j] =
            static_cast<const float*>(layer.loop_ctrl_forget[j].data);
        cur_p[j] = inputs[j];
        msg_p[j] = s.msg + static_cast<std::size_t>(j) * hidden;
      }
      LaunchInkling2ControlFused(
          down_p, gain_p, forget_p, cur_p, msg_p, 3, s.gate, s.ctrl_gate,
          s.ctrl_gain, s.ctrl_forget, rank, hidden_u, kControlRmsEps, stream);
    }
    return;
  }
  const float* down_p[3];
  const float* gain_p[3];
  const float* forget_p[3];
  for (std::uint32_t j = 0; j < 3; ++j) {
    down_p[j] = static_cast<const float*>(layer.loop_ctrl_down[j].data);
    gain_p[j] = static_cast<const float*>(layer.loop_ctrl_gain[j].data);
    forget_p[j] = static_cast<const float*>(layer.loop_ctrl_forget[j].data);
  }
  float* cur_rows[3] = {rows[0].attn_in[0], rows[0].attn_in[1],
                        rows[0].attn_in[2]};
  const std::uint32_t row_stride =
      Inkling2RowsStride(rows[1].attn_in[0], rows[0].attn_in[0]);
  const std::uint32_t pair_stride =
      Inkling2RowsStride(rows[1].s.gate, rows[0].s.gate);
  const std::uint32_t gate_stride =
      Inkling2RowsStride(rows[1].s.ctrl_gate, rows[0].s.ctrl_gate);
  const std::uint32_t out_stride =
      Inkling2RowsStride(rows[1].s.ctrl_gain, rows[0].s.ctrl_gain);
  if (Inkling2Rows2NoGather()) {
    const float* msg_rows_nc[3] = {rows[0].s.msg, rows[0].s.msg + hidden,
                                   rows[0].s.msg + 2 * hidden};
    const std::uint32_t msg_stride =
        Inkling2RowsStride(rows[1].s.msg, rows[0].s.msg);
    LaunchInkling2ControlFusedRows(
        down_p, gain_p, forget_p, cur_rows, msg_rows_nc, 3, rows[0].s.gate,
        rows[0].s.ctrl_gate, rows[0].s.ctrl_gain, rows[0].s.ctrl_forget, rank,
        hidden_u, kControlRmsEps, nrows, row_stride, pair_stride, gate_stride,
        out_stride, stream, msg_stride);
  } else {
    Inkling2RowsStageEnsure(0, static_cast<std::size_t>(8) * 3 * hidden);
    {
      Inkling2RowPtrs8 src = {};
      for (std::uint32_t r = 0; r < nrows; ++r) {
        src.p[r] = rows[r].s.msg;
      }
      Inkling2LaunchGatherRows(src, g_ink_rows_temp, nrows,
                               static_cast<std::uint32_t>(3 * hidden), stream);
    }
    const float* msg_rows[3] = {g_ink_rows_temp, g_ink_rows_temp + hidden,
                                g_ink_rows_temp + 2 * hidden};
    LaunchInkling2ControlFusedRows(
        down_p, gain_p, forget_p, cur_rows, msg_rows, 3, rows[0].s.gate,
        rows[0].s.ctrl_gate, rows[0].s.ctrl_gain, rows[0].s.ctrl_forget, rank,
        hidden_u, kControlRmsEps, nrows, row_stride, pair_stride, gate_stride,
        out_stride, stream);
  }
}

// Family 8 (bit 128): the G0 attention-input norms for all rows. Only the
// fused branches have R-row forms (the plain LaunchRMSNorm branches stay in
// the per-row skip loop and this function does nothing for them).
static void Inkling2RowsNormsG0(QwenGpuArena& arena,
                                const models::QwenModelWeights& weights,
                                const models::inkling2::WalkEntry& entry,
                                Inkling2RowState* rows, std::uint32_t nrows,
                                const Inkling2StepCtx& ctx) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const bool loop = entry.pass >= 1;
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t hidden_u = static_cast<std::uint32_t>(hidden);
  const float eps = ctx.eps;
  const bool ctrl_fused = Inkling2CtrlFusedEnabled();
  hipStream_t stream = arena.stream;
  // Stride from attn_in itself, not mix_out: when attn_res_query is empty
  // the inputs alias cur (hidden stride), not mix_out slices.
  const std::uint32_t mix_stride =
      Inkling2RowsStride(rows[1].attn_in[0], rows[0].attn_in[0]);
  // The single row skips this whole norm section when the mix already normed
  // (attn_norm_done): replicate that gate or the rows norm would run twice.
  const bool attn_norm_done =
      !layer.attn_res_query.empty() &&
      ((swa && ctrl_fused && !loop) ||
       (!loop && ctx.mixnorm && ctrl_fused));
  if (attn_norm_done) {
    return;
  }
  // Without bit 128 this runs the fused launches the skip loop skipped
  // (deferred until after the rows mix when the mix path is on: norms read
  // the mix). The plain norm lines already ran per row in the skip loop.
  const bool want_rows = (Inkling2RowsMulti() & 128u) != 0u;
  if (!want_rows) {
    const std::size_t rel_n =
        static_cast<std::size_t>(config.relative_dims) * ctx.heads;
    int in0_fp4 = 0;
    if (InkFp4Consumer(layer.attn_q.type, ctx.attn, hidden)) ++in0_fp4;
    if (InkFp4Consumer(layer.attn_rel.type, rel_n, hidden)) ++in0_fp4;
    if (InkFp4Consumer(layer.attn_sink_proj.type, ctx.heads, hidden))
      ++in0_fp4;
    if (InkFp4Consumer(layer.attn_gate.type, ctx.attn, hidden)) ++in0_fp4;
    const bool want0 =
        ctx.qfold && in0_fp4 >= 2 && InkProjOncePart('a');
    for (std::uint32_t r = 0; r < nrows; ++r) {
      float* inputs[3] = {rows[r].attn_in[0], rows[r].attn_in[1],
                          rows[r].attn_in[2]};
      if (swa && !loop) {
        const InkQ8Fold f0 =
            InkQ8FoldOf(want0, SUPERROC_FP4_Q8_SLOT_ATTN_NORM, hidden, stream);
        if (!f0.on) {
          continue;  // the skip loop ran this row's plain norm already.
        }
        LaunchRMSNormQ8(inputs[0],
                        static_cast<const float*>(layer.attn_norm.data),
                        inputs[0], f0.qs, f0.ds, hidden, eps, stream);
        continue;
      }
      if (ctrl_fused) {
        const float* gamma = swa
                                 ? static_cast<const float*>(
                                       layer.attn_norm.data)
                                 : static_cast<const float*>(
                                       layer.attn_q_inp_norm.data);
        const float* gamma1 =
            swa ? gamma
                : static_cast<const float*>(layer.attn_k_inp_norm.data);
        const float* gamma2 =
            swa ? gamma
                : static_cast<const float*>(layer.attn_v_inp_norm.data);
        LaunchInkling2RmsNormRows(inputs[0], gamma, inputs[1], gamma1,
                                  inputs[2], gamma2, 3, hidden_u, eps, stream,
                                  nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr);
      }
      // Plain branches: already ran per row in the skip loop.
    }
    return;
  }
  if (swa && !loop) {
    // The single row picks RMSNormQ8 exactly when the fold maps; recompute
    // the same fold (row-independent) and run the rows kernel in that case.
    int in0_fp4 = 0;
    if (InkFp4Consumer(layer.attn_q.type, ctx.attn, hidden)) ++in0_fp4;
    if (InkFp4Consumer(layer.attn_rel.type,
                       static_cast<std::size_t>(config.relative_dims) *
                           ctx.heads,
                       hidden))
      ++in0_fp4;
    if (InkFp4Consumer(layer.attn_sink_proj.type, ctx.heads, hidden))
      ++in0_fp4;
    if (InkFp4Consumer(layer.attn_gate.type, ctx.attn, hidden)) ++in0_fp4;
    const bool want0 =
        ctx.qfold && in0_fp4 >= 2 && InkProjOncePart('a');
    // QFOLD_USE: the rows norm writes in0's Q8 row into the per-row fold
    // buffer (not the shared slot) exactly when the single row folds.
    const InkRowsFoldF2 fold = InkRowsFoldF2For(weights, entry, ctx, nrows);
    const InkQ8Fold f0 =
        InkQ8FoldOf(want0, SUPERROC_FP4_Q8_SLOT_ATTN_NORM, hidden, stream);
    if (!f0.on && !fold.in0) {
      return;  // the skip loop ran the plain per-row norm already.
    }
    if (fold.in0) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[0], hidden);
      LaunchRMSNormQ8Rows(rows[0].attn_in[0], mix_stride,
                          static_cast<const float*>(layer.attn_norm.data),
                          rows[0].attn_in[0], mix_stride,
                          g_ink_rows_q8_in[0].qs, hidden,
                          g_ink_rows_q8_in[0].ds, hidden / 32, hidden, nrows,
                          eps, stream);
      return;
    }
    float* base = rows[0].attn_in[0];
    Inkling2RowsQ8Ensure(hidden);
    LaunchRMSNormQ8Rows(base, mix_stride,
                        static_cast<const float*>(layer.attn_norm.data), base,
                        mix_stride, g_ink_rows_q8qs, hidden, g_ink_rows_q8ds,
                        hidden / 32, hidden, nrows, eps, stream);
    return;
  }
  if (swa && ctrl_fused) {
    const float* gamma = static_cast<const float*>(layer.attn_norm.data);
    // QFOLD_USE: the rows norms write all three Q8 rows into the per-row
    // fold buffers exactly when the single row folds.
    const InkRowsFoldF2 fold = InkRowsFoldF2For(weights, entry, ctx, nrows);
    if (fold.in0) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[0], hidden);
    }
    if (fold.in1) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[1], hidden);
    }
    if (fold.in2) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[2], hidden);
    }
    LaunchInkling2RmsRows(rows[0].attn_in[0], mix_stride, gamma,
                          rows[0].attn_in[1], mix_stride, gamma,
                          rows[0].attn_in[2], mix_stride, gamma, 3, hidden_u,
                          nrows, eps, stream,
                          fold.in0 ? g_ink_rows_q8_in[0].qs : nullptr,
                          fold.in0 ? hidden : 0,
                          fold.in0 ? g_ink_rows_q8_in[0].ds : nullptr,
                          fold.in0 ? hidden / 32 : 0,
                          fold.in1 ? g_ink_rows_q8_in[1].qs : nullptr,
                          fold.in1 ? hidden : 0,
                          fold.in1 ? g_ink_rows_q8_in[1].ds : nullptr,
                          fold.in1 ? hidden / 32 : 0,
                          fold.in2 ? g_ink_rows_q8_in[2].qs : nullptr,
                          fold.in2 ? hidden : 0,
                          fold.in2 ? g_ink_rows_q8_in[2].ds : nullptr,
                          fold.in2 ? hidden / 32 : 0);
    return;
  }
  if (!swa && ctrl_fused) {
    // QFOLD_USE: as above, one gamma per row.
    const InkRowsFoldF2 fold = InkRowsFoldF2For(weights, entry, ctx, nrows);
    if (fold.in0) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[0], hidden);
    }
    if (fold.in1) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[1], hidden);
    }
    if (fold.in2) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[2], hidden);
    }
    LaunchInkling2RmsRows(
        rows[0].attn_in[0], mix_stride,
        static_cast<const float*>(layer.attn_q_inp_norm.data),
        rows[0].attn_in[1], mix_stride,
        static_cast<const float*>(layer.attn_k_inp_norm.data),
        rows[0].attn_in[2], mix_stride,
        static_cast<const float*>(layer.attn_v_inp_norm.data), 3, hidden_u,
        nrows, eps, stream,
        fold.in0 ? g_ink_rows_q8_in[0].qs : nullptr,
        fold.in0 ? hidden : 0,
        fold.in0 ? g_ink_rows_q8_in[0].ds : nullptr,
        fold.in0 ? hidden / 32 : 0,
        fold.in1 ? g_ink_rows_q8_in[1].qs : nullptr,
        fold.in1 ? hidden : 0,
        fold.in1 ? g_ink_rows_q8_in[1].ds : nullptr,
        fold.in1 ? hidden / 32 : 0,
        fold.in2 ? g_ink_rows_q8_in[2].qs : nullptr,
        fold.in2 ? hidden : 0,
        fold.in2 ? g_ink_rows_q8_in[2].ds : nullptr,
        fold.in2 ? hidden / 32 : 0);
    return;
  }
  // Unfused plain norms: already ran per row in the skip loop.
}

// Family 8 (bit 128): the G4 FFN control (count 1) for all rows.
static void Inkling2RowsControlG4(QwenGpuArena& arena,
                                  const models::QwenModelWeights& weights,
                                  const models::inkling2::WalkEntry& entry,
                                  Inkling2RowState* rows, std::uint32_t nrows,
                                  const Inkling2StepCtx& ctx) {
  const auto& config = weights.config;
  if (entry.pass < 1) {
    return;
  }
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t hidden_u = static_cast<std::uint32_t>(hidden);
  const std::uint32_t rank =
      static_cast<std::uint32_t>(config.loop_gate_rank);
  hipStream_t stream = arena.stream;
  const bool ctrl_fused = Inkling2CtrlFusedEnabled();
  bool all_fuse =
      ctrl_fused && Inkling2ControlFusedShapeOk(hidden_u, rank);
  // Without bit 128 this runs the original per-row lines (deferred until
  // after the rows mix when the mix path is on: control reads the mix).
  const bool want_rows = (Inkling2RowsMulti() & 128u) != 0u;
  if (!want_rows) {
    all_fuse = false;
  }
  for (std::uint32_t r = 0; all_fuse && r < nrows; ++r) {
    models::inkling2::Scratch& s = rows[r].s;
    all_fuse =
        InkPtr16(s.gate) && InkPtr16(s.ctrl_gate) && InkPtr16(s.ctrl_gain) &&
        InkPtr16(s.ctrl_forget) && InkPtr16(s.in0) &&
        InkPtr16(s.msg + 3 * hidden) &&
        InkCtrlTensorOk(layer.loop_ctrl_down[3]) &&
        InkCtrlTensorOk(layer.loop_ctrl_gain[3]) &&
        InkCtrlTensorOk(layer.loop_ctrl_forget[3]);
  }
  // Rows the skip loop left empty (skip set + fuse true) still need their
  // fused launches; rows failing fuse got the loop's unfused lines already.
  if (!all_fuse) {
    if (want_rows) {
      Inkling2RowsFallbackOnce(7, "g4control-perrow");
    }
    for (std::uint32_t r = 0; r < nrows; ++r) {
      models::inkling2::Scratch& s = rows[r].s;
      float* ffn_msg = s.msg + 3 * hidden;
      const bool fuse_row =
          ctrl_fused && Inkling2ControlFusedShapeOk(hidden_u, rank) &&
          InkPtr16(s.gate) && InkPtr16(s.ctrl_gate) && InkPtr16(s.ctrl_gain) &&
          InkPtr16(s.ctrl_forget) && InkPtr16(s.in0) && InkPtr16(ffn_msg) &&
          InkCtrlTensorOk(layer.loop_ctrl_down[3]) &&
          InkCtrlTensorOk(layer.loop_ctrl_gain[3]) &&
          InkCtrlTensorOk(layer.loop_ctrl_forget[3]);
      if (!fuse_row) {
        continue;  // the skip loop ran this row's unfused lines already.
      }
      const float* down_p[1] = {
          static_cast<const float*>(layer.loop_ctrl_down[3].data)};
      const float* gain_p[1] = {
          static_cast<const float*>(layer.loop_ctrl_gain[3].data)};
      const float* forget_p[1] = {
          static_cast<const float*>(layer.loop_ctrl_forget[3].data)};
      float* cur_p[1] = {s.in0};
      const float* msg_p[1] = {ffn_msg};
      LaunchInkling2ControlFused(down_p, gain_p, forget_p, cur_p, msg_p, 1,
                                 s.gate, s.ctrl_gate, s.ctrl_gain,
                                 s.ctrl_forget, rank, hidden_u,
                                 kControlRmsEps, stream);
    }
    return;
  }
  const float* down_p[1] = {
      static_cast<const float*>(layer.loop_ctrl_down[3].data)};
  const float* gain_p[1] = {
      static_cast<const float*>(layer.loop_ctrl_gain[3].data)};
  const float* forget_p[1] = {
      static_cast<const float*>(layer.loop_ctrl_forget[3].data)};
  float* cur_rows[1] = {rows[0].s.in0};
  const std::uint32_t row_stride =
      Inkling2RowsStride(rows[1].s.in0, rows[0].s.in0);
  const std::uint32_t pair_stride =
      Inkling2RowsStride(rows[1].s.gate, rows[0].s.gate);
  const std::uint32_t gate_stride =
      Inkling2RowsStride(rows[1].s.ctrl_gate, rows[0].s.ctrl_gate);
  const std::uint32_t out_stride =
      Inkling2RowsStride(rows[1].s.ctrl_gain, rows[0].s.ctrl_gain);
  if (Inkling2Rows2NoGather()) {
    const float* msg_rows_nc[1] = {rows[0].s.msg + 3 * hidden};
    const std::uint32_t msg_stride =
        Inkling2RowsStride(rows[1].s.msg, rows[0].s.msg);
    LaunchInkling2ControlFusedRows(
        down_p, gain_p, forget_p, cur_rows, msg_rows_nc, 1, rows[0].s.gate,
        rows[0].s.ctrl_gate, rows[0].s.ctrl_gain, rows[0].s.ctrl_forget, rank,
        hidden_u, kControlRmsEps, nrows, row_stride, pair_stride, gate_stride,
        out_stride, stream, msg_stride);
  } else {
    Inkling2RowsStageEnsure(0, static_cast<std::size_t>(8) * hidden);
    {
      Inkling2RowPtrs8 src = {};
      for (std::uint32_t r = 0; r < nrows; ++r) {
        src.p[r] = rows[r].s.msg + 3 * hidden;
      }
      Inkling2LaunchGatherRows(src, g_ink_rows_temp, nrows,
                               static_cast<std::uint32_t>(hidden), stream);
    }
    const float* msg_rows[1] = {g_ink_rows_temp};
    LaunchInkling2ControlFusedRows(
        down_p, gain_p, forget_p, cur_rows, msg_rows, 1, rows[0].s.gate,
        rows[0].s.ctrl_gate, rows[0].s.ctrl_gain, rows[0].s.ctrl_forget, rank,
        hidden_u, kControlRmsEps, nrows, row_stride, pair_stride, gate_stride,
        out_stride, stream);
  }
}

// Family 8 (bit 128): the G4 FFN norm for all rows (Q8-mapped case only; the
// plain branch already ran per row in the skip loop). No Q8 is written: in
// rows mode no consumer reads the shared slot.
static void Inkling2RowsNormG4(QwenGpuArena& arena,
                               const models::QwenModelWeights& weights,
                               const models::inkling2::WalkEntry& entry,
                               Inkling2RowState* rows, std::uint32_t nrows,
                               const Inkling2StepCtx& ctx) {
  const bool ffn_mix_rms =
      Inkling2CtrlFusedEnabled() && entry.pass < 1;
  if (ffn_mix_rms) {
    return;  // the norm is fused in the mix; fam9 handles that launch.
  }
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const float eps = ctx.eps;
  hipStream_t stream = arena.stream;
  // Without bit 128 this runs the Q8 launches the skip loop skipped
  // (deferred until after the rows mix: the norm reads the mix). The plain
  // norm lines already ran per row in the skip loop.
  const bool want_rows = (Inkling2RowsMulti() & 128u) != 0u;
  if (!want_rows) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
      models::inkling2::Scratch& s = rows[r].s;
      if (!rows[r].ffn_q8) {
        continue;  // the skip loop ran this row's plain norm already.
      }
      LaunchRMSNormQ8(s.in0, static_cast<const float*>(layer.ffn_norm.data),
                      s.in0, rows[r].ffn_qs, rows[r].ffn_ds, hidden, eps,
                      stream);
    }
    return;
  }
  // The skip loop mapped the slot per row (row-independent result); only the
  // mapped shape reaches the rows kernel, anything else already ran per row.
  if (!rows[0].ffn_q8) {
    return;
  }
  const std::uint32_t in_stride =
      Inkling2RowsStride(rows[1].s.in0, rows[0].s.in0);
  Inkling2RowsQ8Ensure(hidden);
  LaunchRMSNormQ8Rows(rows[0].s.in0, in_stride,
                      static_cast<const float*>(layer.ffn_norm.data),
                      rows[0].s.in0, in_stride, g_ink_rows_q8qs, hidden,
                      g_ink_rows_q8ds, hidden / 32, hidden, nrows, eps, stream);
}

// Family 8 (bit 128): the G4 MoE router for all rows (fused path only; the
// grouped router has no R-row form and stays per-row).
static void Inkling2RowsRouterG4(QwenGpuArena& arena,
                                 const models::QwenModelWeights& weights,
                                 const models::inkling2::WalkEntry& entry,
                                 Inkling2RowState* rows, std::uint32_t nrows,
                                 const Inkling2StepCtx& ctx) {
  const auto& layer = weights.layers[entry.physical];
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t hidden_u = static_cast<std::uint32_t>(hidden);
  if (!Inkling2RouterFusedEnabled()) {
    return;  // the skip loop ran the grouped router per row already.
  }
  const std::uint32_t n_route =
      static_cast<std::uint32_t>(ctx.n_route);
  hipStream_t stream = arena.stream;
  const float* route_gate =
      static_cast<const float*>(layer.ffn_gate_inp.data);
  const float* route_bias = layer.exp_probs_b.empty()
                                ? nullptr
                                : static_cast<const float*>(
                                      layer.exp_probs_b.data);
  // Without bit 128 this runs the fused launches the skip loop skipped
  // (deferred until after the rows mix: the router reads the norm). The
  // grouped lines already ran per row in the skip loop.
  const bool want_rows = (Inkling2RowsMulti() & 128u) != 0u;
  if (!want_rows) {
    if (!Inkling2RouterFusedEnabled()) {
      return;  // the skip loop ran the grouped router per row already.
    }
    for (std::uint32_t r = 0; r < nrows; ++r) {
      LaunchInkling2MoeRouteFused(
          rows[r].s.in0, route_gate, route_bias, rows[r].s.ids,
          rows[r].s.weights, hidden_u, ctx.n_expert, n_route,
          weights.config.expert_weights_scale, kExpertNormEps, stream);
    }
    return;
  }
  if (!Inkling2RouterFusedEnabled()) {
    return;  // the skip loop ran the grouped router per row already.
  }
  if (n_route == 0 || n_route > 8) {
    Inkling2RowsFallbackOnce(7, "router-perrow");
    for (std::uint32_t r = 0; r < nrows; ++r) {
      LaunchInkling2MoeRouteFused(
          rows[r].s.in0, route_gate, route_bias, rows[r].s.ids,
          rows[r].s.weights, hidden_u, ctx.n_expert, n_route,
          weights.config.expert_weights_scale, kExpertNormEps, stream);
    }
    return;
  }
  Inkling2RowsStageEnsure(hidden, 0);
  Inkling2RowsStageEnsure();
  LaunchInkling2RouterFusedRows(
      rows[0].s.in0, route_gate, route_bias, g_ink_rows_ids,
      g_ink_rows_weights, hidden_u, ctx.n_expert, n_route,
      weights.config.expert_weights_scale, kExpertNormEps, nrows, hidden_u, 8,
      stream);
  {
    Inkling2RowDst8I dst_i = {};
    Inkling2RowDst8 dst_f = {};
    for (std::uint32_t r = 0; r < nrows; ++r) {
      dst_i.p[r] = rows[r].s.ids;
      dst_f.p[r] = rows[r].s.weights;
    }
    Inkling2LaunchScatterRowsI(g_ink_rows_ids, dst_i, nrows, n_route, stream);
    Inkling2LaunchScatterRows(g_ink_rows_weights, dst_f, nrows, n_route,
                              stream);
  }
}

// Family 9 (bit 256): the G0 mixes for all rows — the loop-slot bank mix
// plus the attention-input mix. Branch 3 (SWA without control fusion:
// three 1-column mixes) has no single R-row form and stays in the per-row
// skip loop; every other branch runs here as one rows launch. No Q8 is
// written (unconsumed in rows mode).
static void Inkling2RowsMixG0(QwenGpuArena& arena,
                              const models::QwenModelWeights& weights,
                              const models::inkling2::WalkEntry& entry,
                              Inkling2RowState* rows, std::uint32_t nrows,
                              const Inkling2StepCtx& ctx) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool swa = config.LayerIsInklingSwa(entry.physical);
  const bool loop = entry.pass >= 1;
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t hidden_u = static_cast<std::uint32_t>(hidden);
  const float eps = ctx.eps;
  const bool ctrl_fused = Inkling2CtrlFusedEnabled();
  // mixnorm/ctrl_fused/loop select the same branch the single row takes.
  const bool mixnorm = ctx.mixnorm;
  const bool copyfold = ctx.copyfold;
  hipStream_t stream = arena.stream;
  Inkling2RowsP2cEnsure(stream);
  const bool restart =
      copyfold && loop && entry.ip == config.loop_start;
  if (loop) {
    // The cross-pass bank mix (same inputs the single launch reads).
    static Inkling2MixArgs host_bank_args[8];
    for (std::uint32_t r = 0; r < nrows; ++r) {
      float* bank_ptr = rows[r].s.bank;
      if (copyfold && rows[r].bank_live != nullptr) {
        bank_ptr = rows[r].bank_live;
      }
      host_bank_args[r].state[0] = bank_ptr;
      host_bank_args[r].state[1] = rows[r].s.bank_out;
      host_bank_args[r].count = 2;
    }
    if (Inkling2Rows2NoGather()) {
      // The bank mix arguments ride in the kernel arguments (no upload).
      Inkling2MixArgs8 packed_bank = {};
      for (std::uint32_t r = 0; r < nrows; ++r) {
        packed_bank.a[r] = host_bank_args[r];
      }
      LaunchInkling2DepthMixVerifyRowsBC(
          2, packed_bank,
          static_cast<const float*>(layer.loop_msg_query.data),
          rows[0].s.msg, hidden_u, 4, nrows, kControlRmsEps, stream);
    } else {
      HIP_CHECK(hipMemcpyAsync(g_ink_rows_mixargs, host_bank_args,
                               static_cast<std::size_t>(nrows) *
                                   sizeof(Inkling2MixArgs),
                               hipMemcpyHostToDevice, stream));
      const float* query = Inkling2RowsStageQuery(
          static_cast<const float*>(layer.loop_msg_query.data), 4 * hidden,
          nrows, stream);
      LaunchInkling2DepthMixVerifyRows(2, g_ink_rows_mixargs, query,
                                       rows[0].s.msg, hidden_u, 4, nrows,
                                       kControlRmsEps, stream);
    }
  }
  if (layer.attn_res_query.empty()) {
    return;
  }
  const float* res_query =
      static_cast<const float*>(layer.attn_res_query.data);
  float* currents[8];
  for (std::uint32_t r = 0; r < nrows; ++r) {
    currents[r] = restart ? rows[r].s.prelude : rows[r].s.hidden;
  }
  // With the control rows form the branches below pass their arguments by value;
  // the old path uploads once here.
  if (!Inkling2Rows2NoGather()) {
    Inkling2RowsBuildArgs(rows, nrows, currents, stream);
  }
  const std::uint32_t first_count = Inkling2MixOf(rows[0].blocks, currents[0]).count;
  if (swa && ctrl_fused && !loop) {
    // One column; the single row aliases all three inputs onto the one
    // normed row. ROWS2 bit 4 broadcasts the query (no staging); the output
    // scatter stays a separate launch.
    // One Ensure up front: the query and the output share the temp block
    // (later Ensures could realloc and move the staged query).
    Inkling2RowsStageEnsure(
        0, static_cast<std::size_t>(2) * nrows * hidden);
    const bool no_gather_sc = Inkling2Rows2NoGather();
    const float* query = no_gather_sc
                             ? res_query
                             : Inkling2RowsStageQuery(res_query, hidden, nrows,
                                                      stream);
    float* out_rows = g_ink_rows_temp +
                      static_cast<std::size_t>(nrows) * hidden;
    // QFOLD_USE: the single row's mix writes all three Q8 rows; the rows
    // mix writes the same rows into the per-row fold buffers.
    const InkRowsFoldF2 fold = InkRowsFoldF2For(weights, entry, ctx, nrows);
    if (fold.in0) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[0], hidden);
    }
    if (fold.in1) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[1], hidden);
    }
    if (fold.in2) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[2], hidden);
    }
    if (no_gather_sc) {
      LaunchInkling2DepthMixRmsVerifyRowsBC(
          first_count, Inkling2RowsPackArgs8(rows, nrows, currents), query,
          out_rows, static_cast<const float*>(layer.attn_norm.data), hidden_u,
          nrows, eps, stream, fold.in0 ? g_ink_rows_q8_in[0].qs : nullptr,
          fold.in0 ? g_ink_rows_q8_in[0].ds : nullptr,
          fold.in1 ? g_ink_rows_q8_in[1].qs : nullptr,
          fold.in1 ? g_ink_rows_q8_in[1].ds : nullptr,
          fold.in2 ? g_ink_rows_q8_in[2].qs : nullptr,
          fold.in2 ? g_ink_rows_q8_in[2].ds : nullptr);
    } else {
      LaunchInkling2DepthMixRmsVerifyRows(
          first_count, g_ink_rows_mixargs, query, out_rows,
          static_cast<const float*>(layer.attn_norm.data), hidden_u, nrows,
          eps, stream, fold.in0 ? g_ink_rows_q8_in[0].qs : nullptr,
          fold.in0 ? g_ink_rows_q8_in[0].ds : nullptr,
          fold.in1 ? g_ink_rows_q8_in[1].qs : nullptr,
          fold.in1 ? g_ink_rows_q8_in[1].ds : nullptr,
          fold.in2 ? g_ink_rows_q8_in[2].qs : nullptr,
          fold.in2 ? g_ink_rows_q8_in[2].ds : nullptr);
    }
    {
      Inkling2RowDst8 dst = {};
      for (std::uint32_t r = 0; r < nrows; ++r) {
        dst.p[r] = rows[r].s.mix_out;
      }
      Inkling2LaunchScatterRows(out_rows, dst, nrows, hidden_u, stream);
    }
    return;
  }
  if (swa && ctrl_fused) {
    if (Inkling2Rows2NoGather()) {
      LaunchInkling2DepthMixCopiesVerifyRowsBC(
          first_count, Inkling2RowsPackArgs8(rows, nrows, currents), res_query,
          rows[0].s.mix_out, hidden_u, 3, nrows, eps, stream);
    } else {
      const float* query =
          Inkling2RowsStageQuery(res_query, hidden, nrows, stream);
      LaunchInkling2DepthMixCopiesVerifyRows(first_count, g_ink_rows_mixargs,
                                             query, rows[0].s.mix_out,
                                             hidden_u, 3, nrows, eps, stream);
    }
    return;
  }
  if (swa) {
    return;  // three 1-column mixes already ran per row in the skip loop.
  }
  if (!loop && mixnorm && ctrl_fused) {
    const InkRowsFoldF2 fold = InkRowsFoldF2For(weights, entry, ctx, nrows);
    if (fold.in0) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[0], hidden);
    }
    if (fold.in1) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[1], hidden);
    }
    if (fold.in2) {
      InkRowsQ8BufEnsure(g_ink_rows_q8_in[2], hidden);
    }
    if (Inkling2Rows2NoGather()) {
      LaunchInkling2DepthMixRmsRowsVerifyRowsBC(
          first_count, Inkling2RowsPackArgs8(rows, nrows, currents), res_query,
          rows[0].s.mix_out,
          static_cast<const float*>(layer.attn_q_inp_norm.data),
          static_cast<const float*>(layer.attn_k_inp_norm.data),
          static_cast<const float*>(layer.attn_v_inp_norm.data), 3, hidden_u,
          nrows, eps, stream,
          fold.in0 ? g_ink_rows_q8_in[0].qs : nullptr,
          fold.in0 ? g_ink_rows_q8_in[0].ds : nullptr,
          fold.in1 ? g_ink_rows_q8_in[1].qs : nullptr,
          fold.in1 ? g_ink_rows_q8_in[1].ds : nullptr,
          fold.in2 ? g_ink_rows_q8_in[2].qs : nullptr,
          fold.in2 ? g_ink_rows_q8_in[2].ds : nullptr);
    } else {
      const float* query =
          Inkling2RowsStageQuery(res_query, 3 * hidden, nrows, stream);
      LaunchInkling2DepthMixRmsRowsVerifyRows(
          first_count, g_ink_rows_mixargs, query, rows[0].s.mix_out,
          static_cast<const float*>(layer.attn_q_inp_norm.data),
          static_cast<const float*>(layer.attn_k_inp_norm.data),
          static_cast<const float*>(layer.attn_v_inp_norm.data), 3, hidden_u,
          nrows, eps, stream,
          fold.in0 ? g_ink_rows_q8_in[0].qs : nullptr,
          fold.in0 ? g_ink_rows_q8_in[0].ds : nullptr,
          fold.in1 ? g_ink_rows_q8_in[1].qs : nullptr,
          fold.in1 ? g_ink_rows_q8_in[1].ds : nullptr,
          fold.in2 ? g_ink_rows_q8_in[2].qs : nullptr,
          fold.in2 ? g_ink_rows_q8_in[2].ds : nullptr);
    }
    return;
  }
  if (Inkling2Rows2NoGather()) {
    LaunchInkling2DepthMixVerifyRowsBC(
        first_count, Inkling2RowsPackArgs8(rows, nrows, currents), res_query,
        rows[0].s.mix_out, hidden_u, 3, nrows, eps, stream);
  } else {
    const float* query =
        Inkling2RowsStageQuery(res_query, 3 * hidden, nrows, stream);
    LaunchInkling2DepthMixVerifyRows(first_count, g_ink_rows_mixargs, query,
                                     rows[0].s.mix_out, hidden_u, 3, nrows,
                                     eps, stream);
  }
}

// Family 9 (bit 256): the G4 FFN mix for all rows.
static void Inkling2RowsMixG4(QwenGpuArena& arena,
                              const models::QwenModelWeights& weights,
                              const models::inkling2::WalkEntry& entry,
                              Inkling2RowState* rows, std::uint32_t nrows,
                              const Inkling2StepCtx& ctx) {
  const auto& config = weights.config;
  const auto& layer = weights.layers[entry.physical];
  const bool loop = entry.pass >= 1;
  const std::size_t hidden = ctx.hidden;
  const std::uint32_t hidden_u = static_cast<std::uint32_t>(hidden);
  const float eps = ctx.eps;
  const bool ctrl_fused = Inkling2CtrlFusedEnabled();
  hipStream_t stream = arena.stream;
  Inkling2RowsP2cEnsure(stream);
  float* currents[8];
  for (std::uint32_t r = 0; r < nrows; ++r) {
    currents[r] = rows[r].s.hidden;
  }
  // With the control rows form the branches below pass their arguments by value;
  // the old path uploads once here.
  if (!Inkling2Rows2NoGather()) {
    Inkling2RowsBuildArgs(rows, nrows, currents, stream);
  }
  const std::uint32_t first_count = Inkling2MixOf(rows[0].blocks, currents[0]).count;
  const bool ffn_mix_rms = ctrl_fused && !loop;
  if (Inkling2Rows2NoGather()) {
    const float* query_single =
        static_cast<const float*>(layer.ffn_res_query.data);
    if (ffn_mix_rms) {
      const bool fold_ffn = InkRowsFoldFfnFor(weights, entry, ctx, nrows);
      if (fold_ffn) {
        Inkling2RowsQ8Ensure(hidden);
      }
      LaunchInkling2DepthMixRmsVerifyRowsBC(
          first_count, Inkling2RowsPackArgs8(rows, nrows, currents),
          query_single, rows[0].s.in0,
          static_cast<const float*>(layer.ffn_norm.data), hidden_u, nrows, eps,
          stream, fold_ffn ? g_ink_rows_q8qs : nullptr,
          fold_ffn ? g_ink_rows_q8ds : nullptr);
      return;
    }
    LaunchInkling2DepthMixVerifyRowsBC(
        first_count, Inkling2RowsPackArgs8(rows, nrows, currents), query_single,
        rows[0].s.in0, hidden_u, 1, nrows, eps, stream);
    return;
  }
  const float* query = Inkling2RowsStageQuery(
      static_cast<const float*>(layer.ffn_res_query.data), hidden, nrows,
      stream);
  if (ffn_mix_rms) {
    // FFN fold: the rows mix writes the per-row FFN Q8 exactly when the
    // single row's mix does (no switch in decode; the rows consumer reads it
    // via the batch/union _xq entries).
    const bool fold_ffn = InkRowsFoldFfnFor(weights, entry, ctx, nrows);
    if (fold_ffn) {
      Inkling2RowsQ8Ensure(hidden);
    }
    LaunchInkling2DepthMixRmsVerifyRows(
        first_count, g_ink_rows_mixargs, query, rows[0].s.in0,
        static_cast<const float*>(layer.ffn_norm.data), hidden_u, nrows, eps,
        stream, fold_ffn ? g_ink_rows_q8qs : nullptr,
        fold_ffn ? g_ink_rows_q8ds : nullptr);
    return;
  }
  LaunchInkling2DepthMixVerifyRows(first_count, g_ink_rows_mixargs, query,
                                   rows[0].s.in0, hidden_u, 1, nrows, eps,
                                   stream);
}

// Family 9 (bit 256): the output-head block mix for all rows (the norm after
// it has no R-row form and stays per row).
static void Inkling2RowsMixHead(QwenGpuArena& arena,
                                const models::QwenModelWeights& weights,
                                Inkling2RowState* rows, std::uint32_t nrows) {
  hipStream_t stream = arena.stream;
  Inkling2RowsP2cEnsure(stream);
  float* currents[8];
  for (std::uint32_t r = 0; r < nrows; ++r) {
    currents[r] = rows[r].s.hidden;
  }
  // With the control rows form the branch below passes its arguments by value;
  // the old path uploads once here.
  if (!Inkling2Rows2NoGather()) {
    Inkling2RowsBuildArgs(rows, nrows, currents, stream);
  }
  const std::uint32_t first_count = Inkling2MixOf(rows[0].blocks, currents[0]).count;
  const std::size_t hidden = weights.config.hidden_size;
  const float eps = weights.config.norm_eps_pre;
  if (Inkling2Rows2NoGather()) {
    LaunchInkling2DepthMixVerifyRowsBC(
        first_count, Inkling2RowsPackArgs8(rows, nrows, currents),
        static_cast<const float*>(weights.output_res_query.data),
        rows[0].s.normed, static_cast<std::uint32_t>(hidden), 1, nrows, eps,
        stream);
  } else {
    const float* query = Inkling2RowsStageQuery(
        static_cast<const float*>(weights.output_res_query.data), hidden,
        nrows, stream);
    LaunchInkling2DepthMixVerifyRows(first_count, g_ink_rows_mixargs, query,
                                     rows[0].s.normed,
                                     static_cast<std::uint32_t>(hidden), 1,
                                     nrows, eps, stream);
  }
}

// Decode weight prefetch (SUPERROC_INK_DECODE_PF=1, default off = no extra
// launches, bit-identical behavior). MALL warm-up scheme: a side stream
// reads weight ranges into the last-level cache while the main stream runs,
// so the latency-bound GEMVs that follow find them there. P1 touches this
// visit's attn_output projection and router (ffn_gate_inp) beside the rows
// attention (consumed at the F3 projection and the G4 router right after);
// it is skipped on deep full-context visits, where the KV
// traffic saturates DRAM and evicts the cache (SUPERROC_INK_PF_CELLS,
// default 8192; window visits always prefetch). P2 touches the NEXT visit's
// G0 loop controllers (streams 0..2, down/gain/forget, through the same
// lossy-BF16 shadow resolution the fused launchers use) beside the expert
// GEMMs. SUPERROC_INK_PF_ATTN=0 / SUPERROC_INK_PF_NEXT=0 disable each point
// for A/B attribution. The touch kernel only READS weights, so any output is
// bit-identical to the prefetch-off step.
static bool Inkling2DecodePf() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_DECODE_PF");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

static bool Inkling2PfAttn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_PF_ATTN");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

static bool Inkling2PfNext() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_PF_NEXT");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

static std::uint32_t Inkling2PfCells() {
  static const std::uint32_t cells = [] {
    const char* e = std::getenv("SUPERROC_INK_PF_CELLS");
    if (e == nullptr) {
      return 8192U;
    }
    char* end = nullptr;
    const long v = std::strtol(e, &end, 0);
    if (end == e || v < 0 || v > 1000000000L) {
      return 8192U;
    }
    return static_cast<std::uint32_t>(v);
  }();
  return cells;
}

struct Inkling2PfVec4 {
  std::uint32_t x, y, z, w;
};

struct Inkling2PfRange {
  const void* data;
  std::size_t bytes;
};

struct Inkling2PfList {
  static constexpr std::uint32_t kMax = 16;
  Inkling2PfRange r[kMax];
  std::uint32_t n = 0;
  void Add(const void* data, std::size_t bytes) {
    if (data == nullptr || bytes < 16 || n >= kMax ||
        (reinterpret_cast<std::uintptr_t>(data) & 15U) != 0U) {
      return;
    }
    r[n].data = data;
    r[n].bytes = bytes & ~static_cast<std::size_t>(15U);
    ++n;
  }
};

// Reads every range of the list so a later kernel finds it in the
// last-level cache; the loaded values only feed a store that never happens
// (sink is null).
__global__ void __launch_bounds__(256) Inkling2PfTouchKernel(
    Inkling2PfList l, unsigned* sink) {
  constexpr int U = 4;
  std::uint32_t acc = 0;
  for (std::uint32_t k = 0; k < l.n; ++k) {
    const Inkling2PfVec4* p =
        static_cast<const Inkling2PfVec4*>(l.r[k].data);
    const std::size_t n16 = l.r[k].bytes >> 4;
    std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * 256 * U + threadIdx.x;
    for (; i + 256 * (U - 1) < n16;
         i += static_cast<std::size_t>(gridDim.x) * 256 * U) {
      Inkling2PfVec4 v[U];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        v[u] = p[i + 256 * u];
      }
#pragma unroll
      for (int u = 0; u < U; ++u) {
        acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
      }
    }
    for (; i < n16; i += 256) {
      acc ^= p[i].x;
    }
  }
  if (acc == 0x9e3779b9U && sink != nullptr) {
    *sink = acc;
  }
}

static hipStream_t g_ink_pf_stream = nullptr;
static hipEvent_t g_ink_pf_fork = nullptr;
static hipEvent_t g_ink_pf_join = nullptr;
static bool g_ink_pf_open = false;

static void Inkling2PfFork(hipStream_t main_stream, const Inkling2PfList& l,
                           int point) {
  if (l.n == 0) {
    return;
  }
  if (g_ink_pf_stream == nullptr) {
    HIP_CHECK(hipStreamCreate(&g_ink_pf_stream));
    HIP_CHECK(hipEventCreate(&g_ink_pf_fork));
    HIP_CHECK(hipEventCreate(&g_ink_pf_join));
  }
  HIP_CHECK(hipEventRecord(g_ink_pf_fork, main_stream));
  HIP_CHECK(hipStreamWaitEvent(g_ink_pf_stream, g_ink_pf_fork, 0));
  Inkling2PfTouchKernel<<<8, 256, 0, g_ink_pf_stream>>>(l, nullptr);
  g_ink_pf_open = true;
  static bool said[2] = {false, false};
  if (point >= 0 && point < 2 && !said[point]) {
    said[point] = true;
    std::fprintf(stderr,
                 "inkling2: decode weight prefetch engaged (%s)\n",
                 point == 0 ? "P1 attn_out+router" : "P2 next ctrl");
  }
}

static void Inkling2PfJoin(hipStream_t main_stream) {
  if (!g_ink_pf_open) {
    return;
  }
  HIP_CHECK(hipEventRecord(g_ink_pf_join, g_ink_pf_stream));
  HIP_CHECK(hipStreamWaitEvent(main_stream, g_ink_pf_join, 0));
  g_ink_pf_open = false;
}

// The touch target of a loop-controller tensor: the lossy BF16 shadow the
// fused launchers read when engaged (the same cache entry their lookup
// returns), else the F32 original.
static void Inkling2PfAddCtrl(Inkling2PfList& l,
                              const models::QwenTensorRef& t,
                              hipStream_t stream) {
  if (t.empty() || t.type != core::GgmlType::kF32) {
    return;
  }
  const std::uint16_t* shadow =
      Inkling2Bf16ShadowLossy(t.data, t.num_elements, stream);
  if (shadow != nullptr) {
    l.Add(shadow, t.num_elements * 2);
  } else {
    l.Add(t.data, t.EncodedSizeBytes());
  }
}

/// With `head_rows` the pass leaves the output head to its caller: it gets the
/// head's input rows [rows][hidden], valid until the next pass, and
/// `logits_out` is not written.
static void ExecuteInkling2DecodeRowsImpl(
    QwenGpuArena& arena, const models::QwenModelWeights& weights,
    const tokenization::TokenId* tokens, QwenGpuArena* const* row_arenas,
    const std::uint32_t* row_pos, std::uint32_t rows, std::uint32_t pos0,
    float* logits_out, float* row_conv_out, float* tap_host_out_or_null,
    float* tap_dev_out_or_null = nullptr, const float** head_rows = nullptr) {
  const auto& config = weights.config;
  // Cross-session batch: when row_arenas is set, row r runs against session
  // row_arenas[r]'s own KV / conv state at position row_pos[r] (not pos0 + r).
  const bool multi = row_arenas != nullptr;
  if (!config.inkling2) {
    throw std::runtime_error(
        "inkling2 decode rows called for a non-inkling2 config");
  }
  if (rows == 0 || rows > 8) {
    throw std::runtime_error("inkling2 decode rows needs 1..8 rows");
  }
  if (arena.d_inkling_kv == nullptr || arena.d_inkling_conv == nullptr) {
    throw std::runtime_error("inkling2 requires the loop caches");
  }
  if (logits_out == nullptr && head_rows == nullptr) {
    throw std::runtime_error("inkling2 decode rows needs a logits buffer");
  }
  if (multi) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      if (row_arenas[r] == nullptr || row_arenas[r]->d_inkling_kv == nullptr ||
          row_arenas[r]->d_inkling_conv == nullptr) {
        throw std::runtime_error(
            "inkling2 decode batch session lacks the loop caches");
      }
    }
  }
  auto pos_of = [&](std::uint32_t r) -> std::uint32_t {
    return multi ? row_pos[r] : pos0 + r;
  };
  const std::uint32_t max_context = arena.GetMaxContext();
  if (multi) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      if (row_pos[r] >= max_context) {
        throw std::runtime_error(
            "inkling2 decode batch position exceeds the GPU context length");
      }
    }
  } else if (pos0 + rows > max_context) {
    throw std::runtime_error(
        "inkling2 decode rows exceed the GPU context length");
  }
  // Q4 op-group profile of this rows pass (SUPERROC_INK_PROFILE=<pos>, the
  // same instrument as the single-token step): armed when a row of this
  // pass sits at the requested position. The per-stage brackets inside
  // RunVisit_*/RunSite_* fire through ctx.profile below; the rows-family
  // launches, which have no internal brackets, are bracketed at their
  // call sites in the walk loop.
  const int profile_pos = InkProfilePos();
  bool profile_here = false;
  if (profile_pos >= 0) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      profile_here = profile_here ||
                     pos_of(r) == static_cast<std::uint32_t>(profile_pos);
    }
  }
  InkProfileHold profile_hold(arena.stream, profile_here);
  InkDecodeProfile* profile = profile_hold.get();
  if (profile != nullptr) {
    profile->Begin();
  }
  // The same per-step constants ExecuteInkling2DecodeStep computes. Hooks
  // stay off in this path (dump false, hooks_off true; the profile above is
  // the one exception, it brackets only); taps
  // go to the caller's per-row host regions instead of the device features.
  const std::size_t hidden = config.hidden_size;
  const std::uint32_t heads = config.num_attention_heads;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const std::size_t attn = static_cast<std::size_t>(heads) * head_dim;
  const std::size_t kv = static_cast<std::size_t>(kv_heads) * head_dim;
  const std::uint32_t n_expert = config.expert_count;
  const std::uint32_t n_route = config.expert_used_count;
  const std::uint32_t n_exec = InklingExpertsExecuted(n_route);
  const bool qfold = Inkling2FuseQFold();
  // QFOLD_ATTN stays single-row: this path launches the single-row attention
  // once per row into ONE GENERIC slot, and RunSite_F3 consumes the rows'
  // bytes after the whole loop, so rows 0..R-2 would read the last row's
  // activation. Rows keep the LaunchGEMV quant (F3 falls back when the flag
  // is false).
  constexpr bool qfold_attn = false;
  const bool mixnorm = Inkling2FuseMixNorm();
  const bool copyfold = Inkling2FuseCopyFold();
  const std::size_t expert_ff = config.expert_feed_forward_length;
  const std::uint32_t width = config.conv_width;
  const std::uint32_t extent = config.relative_extent;
  const std::uint32_t window = arena.GetInkling2Window();
  const float eps = config.norm_eps_pre;
  const float inv_static = 1.0F / std::sqrt(static_cast<float>(width) + 1.0F);
  const float inv_dynamic =
      1.0F / std::sqrt(static_cast<float>(2 * width) + 1.0F);
  const auto& geometry = arena.GetInkling2KvGeometry();
  const std::uint32_t local_rows = models::inkling2::KvLocalPlaneRows(window);
  __half* k_full = static_cast<__half*>(
      static_cast<void*>(arena.d_inkling_kv));
  __half* v_full = k_full + geometry.full_plane_elements;
  __half* k_local = v_full + geometry.full_plane_elements;
  __half* v_local = k_local + geometry.local_plane_elements;
  const std::size_t full_slot_plane =
      static_cast<std::size_t>(kv_heads) * max_context * head_dim;
  const std::size_t local_slot_plane =
      static_cast<std::size_t>(kv_heads) * local_rows * head_dim;
  float* conv_state_base = arena.d_inkling_conv;
  const std::size_t conv_slot_floats =
      models::inkling2::ConvStateFloats(config);
  const std::size_t row_conv_stride =
      static_cast<std::size_t>(config.LoopSlotCount()) * conv_slot_floats;
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  float* rows_base = Inkling2RowsScratchBase(config, max_context);
  const std::size_t tap_count = (tap_host_out_or_null != nullptr ||
                                 tap_dev_out_or_null != nullptr)
                                    ? arena.GetTargetLayerCapture().size()
                                    : 0;

  std::vector<Inkling2RowState> row_states(rows);
  InkProfOpen(profile, InkProfGroup::kOther, -1);
  for (std::uint32_t r = 0; r < rows; ++r) {
    row_states[r].s = models::inkling2::ScratchAtRows(config, max_context,
                                                      rows_base, rows, r);
    row_states[r].pos = pos_of(r);
    row_states[r].block_cap = static_cast<std::uint32_t>(
        models::inkling2::Inkling2BlockRows(config));
    // Embedding per row (token tokens[r], position pos_of(r)): the same
    // lookup + token-norm arithmetic as the single-row step.
    LaunchEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                          static_cast<std::uint32_t>(tokens[r]),
                          row_states[r].s.hidden, hidden, arena.stream);
    InkProfKern(profile);
    InkProfOpen(profile, InkProfGroup::kNormsMix, -1);
    LaunchRMSNorm(row_states[r].s.hidden,
                  static_cast<const float*>(weights.token_embd_norm.data),
                  row_states[r].s.hidden, hidden, eps, arena.stream);
    InkProfKern(profile);
    InkProfOpen(profile, InkProfGroup::kOther, -1);
  }
  Inkling2StepCtx ctx;
  ctx.hidden = hidden;
  ctx.heads = heads;
  ctx.kv_heads = kv_heads;
  ctx.head_dim = head_dim;
  ctx.attn = attn;
  ctx.kv = kv;
  ctx.n_expert = n_expert;
  ctx.n_route = n_route;
  ctx.n_exec = n_exec;
  ctx.qfold = qfold;
  ctx.qfold_attn = qfold_attn;
  ctx.pass_rows = rows;
  ctx.mixnorm = mixnorm;
  ctx.copyfold = copyfold;
  ctx.expert_ff = expert_ff;
  ctx.width = width;
  ctx.extent = extent;
  ctx.window = window;
  ctx.max_context = max_context;
  ctx.eps = eps;
  ctx.inv_static = inv_static;
  ctx.inv_dynamic = inv_dynamic;
  ctx.geometry = &geometry;
  ctx.k_full = k_full;
  ctx.v_full = v_full;
  ctx.k_local = k_local;
  ctx.v_local = v_local;
  ctx.full_slot_plane = full_slot_plane;
  ctx.local_slot_plane = local_slot_plane;
  ctx.local_rows = local_rows;
  ctx.conv_state_base = conv_state_base;
  ctx.conv_slot_floats = conv_slot_floats;
  ctx.hooks_off = true;
  ctx.rows_mode = true;
  // Op-group profile spans (no-ops unless armed above); the dump/op-dump/
  // slot-trace hooks stay off via hooks_off.
  ctx.profile = profile;
  if (multi) {
    // Each row's own session plane bases (identical offset layout, distinct
    // arena memory) and its position; the rows kernels read these per row.
    ctx.multi_rows = true;
    for (std::uint32_t r = 0; r < rows; ++r) {
      QwenGpuArena& ra = *row_arenas[r];
      __half* rk = static_cast<__half*>(static_cast<void*>(ra.d_inkling_kv));
      ctx.k_full_row[r] = rk;
      ctx.v_full_row[r] = rk + geometry.full_plane_elements;
      ctx.k_local_row[r] = ctx.v_full_row[r] + geometry.full_plane_elements;
      ctx.v_local_row[r] = ctx.k_local_row[r] + geometry.local_plane_elements;
      ctx.conv_base_row[r] = ra.d_inkling_conv;
      ctx.pos_row[r] = row_pos[r];
    }
    Inkling2RowsSessionEnsure(arena.stream);
    HIP_CHECK(hipMemcpyAsync(
        g_ink_rows_pos, ctx.pos_row,
        static_cast<std::size_t>(rows) * sizeof(std::uint32_t),
        hipMemcpyHostToDevice, arena.stream));
  }
  const models::inkling2::Walk walk =
      models::inkling2::WalkOrder(config);
  // which rows families run this step (each needs >= 2 rows; nrows == 1
  // keeps the singles). bits 0..4  are read inside the F-sites.
  const std::uint32_t rows_mask = Inkling2RowsMulti();
  const bool rows_conv = (rows_mask & 32u) != 0u && rows >= 2;
  const bool fuse_attn = Inkling2UseAttnFuse();
  const bool rows_prologue =
      (rows_mask & 64u) != 0u && rows >= 2 && fuse_attn;
  const bool rows_attn = (rows_mask & 64u) != 0u && rows >= 2 && fuse_attn &&
                         Inkling2UseDattnV2();
  // Wide attention (SUPERROC_INK_ROWS2 bit 2): the G3 rows attention runs
  // through Inkling2RowsAttn's wide branch for 1..5 rows; the per-row loop
  // skips its G3 attention the same way as the family-64 path.
  const bool rows_wide =
      (models::inkling2::Inkling2Rows2Mask() & 2u) != 0u && rows >= 2 &&
      rows <= 5 && fuse_attn && Inkling2UseDattnV2() && !multi;
  const bool rows_mix = (rows_mask & 256u) != 0u && rows >= 2;
  const bool rows_ctrl = (rows_mask & 128u) != 0u && rows >= 2;
  if (multi && rows >= 2 && (!rows_conv || !rows_attn)) {
    throw std::runtime_error(
        "inkling2 batch sessions require the rows conv + fused V2 attention "
        "families (SUPERROC_INK_ROWS_MULTI bits 32 and 64)");
  }
  // step 2: taus are identical for every visit of one step (pos_of(r)), so
  // upload ALL of the step's taus in ONE H2D here instead of one H2D per
  // prologue launch. Mix args / bank args differ per visit (blocks grow), so
  // they stay one H2D per launch (already single, not per row); the done
  // counters stay one memset per attention launch; router ids/weights are
  // device staging handled by the gather/scatter above.
  if (rows_prologue) {
    Inkling2RowsP2cEnsure(arena.stream);
    float taus_all[8];
    for (std::uint32_t r = 0; r < rows; ++r) {
      taus_all[r] = Inkling2Tau(pos_of(r), config.log_scale_alpha,
                                config.log_scale_floor);
    }
    HIP_CHECK(hipMemcpyAsync(g_ink_rows_tau, taus_all,
                             static_cast<std::size_t>(rows) * sizeof(float),
                             hipMemcpyHostToDevice, arena.stream));
  }
  for (std::size_t vi = 0; vi < walk.count; ++vi) {
    const auto& entry = walk.entries[vi];
    // G0's control/norms read the mix, so whenever the mix runs as rows the
    // per-row loop defers them too; the rows (or deferred per-row) calls run
    // below in single-row order.
    const bool rows_g0 = rows_mix || rows_ctrl;
    ctx.rows_skip = (rows_mix ? (kRowsSkipG0BankMix | kRowsSkipG0AttnMix) : 0u) |
                    (rows_g0 ? (kRowsSkipG0Control | kRowsSkipG0Norms) : 0u);
    for (std::uint32_t r = 0; r < rows; ++r) {
      if (tap_host_out_or_null != nullptr && tap_count > 0) {
        ctx.tap_host_row = tap_host_out_or_null +
                           static_cast<std::size_t>(r) * tap_count * hidden;
        ctx.tap_dev_row = nullptr;
      } else if (tap_dev_out_or_null != nullptr && tap_count > 0) {
        ctx.tap_host_row = nullptr;
        ctx.tap_dev_row = tap_dev_out_or_null +
                          static_cast<std::size_t>(r) * tap_count * hidden;
      } else {
        ctx.tap_host_row = nullptr;
        ctx.tap_dev_row = nullptr;
      }
      RunVisit_G0(arena, weights, entry, row_states[r], ctx);
    }
    ctx.rows_skip = 0u;
    if (rows_mix) {
      InkProfOpen(profile, InkProfGroup::kNormsMix,
                  static_cast<int>(entry.slot));
      Inkling2RowsMixG0(arena, weights, entry, row_states.data(), rows, ctx);
    }
    if (rows_g0) {
      InkProfOpen(profile, InkProfGroup::kControl,
                  static_cast<int>(entry.slot));
      Inkling2RowsControlG0(arena, weights, entry, row_states.data(), rows,
                            ctx);
      InkProfOpen(profile, InkProfGroup::kNormsMix,
                  static_cast<int>(entry.slot));
      Inkling2RowsNormsG0(arena, weights, entry, row_states.data(), rows, ctx);
    }
    RunSite_F2(arena, weights, entry, row_states.data(), rows, ctx);
    if (rows_conv) {
      // The row taps already ran in the per-row loop below (non-SWA
      // projections); the rows convolution consumes them here.
      ctx.rows_skip = kRowsSkipG1Conv;
      for (std::uint32_t r = 0; r < rows; ++r) {
        RunVisit_G1(arena, weights, entry, row_states[r], ctx);
      }
      ctx.rows_skip = 0u;
      InkProfOpen(profile, InkProfGroup::kConvs,
                  static_cast<int>(entry.slot));
      Inkling2RowsConvG1(arena, weights, entry, row_states.data(), rows, ctx,
                         row_conv_out == nullptr
                             ? nullptr
                             : (row_conv_out +
                                static_cast<std::size_t>(entry.slot) *
                                    conv_slot_floats));
    } else {
      for (std::uint32_t r = 0; r < rows; ++r) {
        RunVisit_G1(arena, weights, entry, row_states[r], ctx);
        if (row_conv_out != nullptr) {
          // K/V segments only, right after this row's update (interleaved:
          // the G4/G5 loops below update other segments for later rows
          // first, so a deferred copy would leak future rows into rows
          // 0..n-2 snapshots).
          const std::size_t kv_seg_floats =
              2 * kv * (static_cast<std::size_t>(width) - 1);
          InkProfOpen(profile, InkProfGroup::kConvs,
                      static_cast<int>(entry.slot));
          InkProfCopy(profile);
          HIP_CHECK(hipMemcpyAsync(
              row_conv_out + static_cast<std::size_t>(r) * row_conv_stride +
                  static_cast<std::size_t>(entry.slot) * conv_slot_floats,
              conv_state_base +
                  static_cast<std::size_t>(entry.slot) * conv_slot_floats,
              kv_seg_floats * sizeof(float), hipMemcpyDeviceToDevice,
              arena.stream));
        }
      }
    }
    RunSite_F5a(arena, weights, entry, row_states.data(), rows, ctx);
    if (rows_prologue) {
      ctx.rows_skip = kRowsSkipG2Prologue;
      for (std::uint32_t r = 0; r < rows; ++r) {
        RunVisit_G2(arena, weights, entry, row_states[r], ctx);
      }
      ctx.rows_skip = 0u;
      InkProfOpen(profile, InkProfGroup::kProjections,
                  static_cast<int>(entry.slot));
      Inkling2RowsPrologue(arena, weights, entry, row_states.data(), rows,
                           ctx);
    } else {
      for (std::uint32_t r = 0; r < rows; ++r) {
        RunVisit_G2(arena, weights, entry, row_states[r], ctx);
      }
    }
    RunSite_F5b(arena, weights, entry, row_states.data(), rows, ctx);
    if (rows_attn || rows_wide) {
      // The gate GEMVs already ran in the per-row loop (kept unskipped);
      // the rows attention consumes them here.
      ctx.rows_skip = kRowsSkipG3Attn;
      for (std::uint32_t r = 0; r < rows; ++r) {
        RunVisit_G3(arena, weights, entry, row_states[r], ctx);
      }
      ctx.rows_skip = 0u;
      if (Inkling2DecodePf() && Inkling2PfAttn() &&
          (config.LayerIsInklingSwa(entry.physical) ||
           std::min(pos_of(rows - 1U) + 1U, max_context) <
               Inkling2PfCells())) {
        // P1: this visit's attn_output projection and router, read by the
        // latency-bound GEMVs right after the attention.
        const auto& pf_layer = weights.layers[entry.physical];
        Inkling2PfList pf;
        pf.Add(pf_layer.attn_output.data,
               pf_layer.attn_output.EncodedSizeBytes());
        pf.Add(pf_layer.ffn_gate_inp.data,
               pf_layer.ffn_gate_inp.EncodedSizeBytes());
        Inkling2PfFork(arena.stream, pf, 0);
      }
      InkProfOpen(profile, InkProfGroup::kAttention,
                  static_cast<int>(entry.slot));
      Inkling2RowsAttn(arena, weights, entry, row_states.data(), rows, ctx);
    } else {
      for (std::uint32_t r = 0; r < rows; ++r) {
        RunVisit_G3(arena, weights, entry, row_states[r], ctx);
      }
    }
    RunSite_F3(arena, weights, entry, row_states.data(), rows, ctx);
    if (rows_conv) {
      // s.proj already ran in F3; the rows convolution lands before the
      // residual/copy joins the stream in the per-row loop.
      InkProfOpen(profile, InkProfGroup::kConvs,
                  static_cast<int>(entry.slot));
      Inkling2RowsConvG4(arena, weights, entry, row_states.data(), rows, ctx,
                         row_conv_out == nullptr
                             ? nullptr
                             : (row_conv_out +
                                static_cast<std::size_t>(entry.slot) *
                                    conv_slot_floats));
    }
    // Like G0, the G4 control/norm/router read the mix: defer them whenever
    // the mix runs as rows.
    const bool rows_g4 = rows_mix || rows_ctrl;
    ctx.rows_skip = (rows_conv ? kRowsSkipG4Conv : 0u) |
                    (rows_mix ? kRowsSkipG4Mix : 0u) |
                    (rows_g4 ? (kRowsSkipG4Control | kRowsSkipG4Norm |
                                kRowsSkipG4Router)
                             : 0u);
    for (std::uint32_t r = 0; r < rows; ++r) {
      RunVisit_G4(arena, weights, entry, row_states[r], ctx);
      if (!rows_conv && row_conv_out != nullptr) {
        // Attn-out segment only, interleaved right after this row's update
        // (a deferred copy would leak later rows into rows 0..n-2; the rows
        // convolution above wrote the full snapshots when it ran).
        const std::size_t hist = static_cast<std::size_t>(width) - 1;
        const std::size_t ao_off_floats = 2 * kv * hist;
        InkProfOpen(profile, InkProfGroup::kConvs,
                    static_cast<int>(entry.slot));
        InkProfCopy(profile);
        HIP_CHECK(hipMemcpyAsync(
            row_conv_out + static_cast<std::size_t>(r) * row_conv_stride +
                static_cast<std::size_t>(entry.slot) * conv_slot_floats +
                ao_off_floats,
            conv_state_base +
                static_cast<std::size_t>(entry.slot) * conv_slot_floats +
                ao_off_floats,
            hidden * hist * sizeof(float), hipMemcpyDeviceToDevice,
            arena.stream));
      }
    }
    ctx.rows_skip = 0u;
    if (rows_mix) {
      InkProfOpen(profile, InkProfGroup::kNormsMix,
                  static_cast<int>(entry.slot));
      Inkling2RowsMixG4(arena, weights, entry, row_states.data(), rows, ctx);
    }
    if (rows_g4) {
      InkProfOpen(profile, InkProfGroup::kControl,
                  static_cast<int>(entry.slot));
      Inkling2RowsControlG4(arena, weights, entry, row_states.data(), rows,
                            ctx);
      InkProfOpen(profile, InkProfGroup::kNormsMix,
                  static_cast<int>(entry.slot));
      Inkling2RowsNormG4(arena, weights, entry, row_states.data(), rows, ctx);
      InkProfOpen(profile, InkProfGroup::kRouter,
                  static_cast<int>(entry.slot));
      Inkling2RowsRouterG4(arena, weights, entry, row_states.data(), rows,
                           ctx);
    }
    if (Inkling2DecodePf() && Inkling2PfNext() && vi + 1 < walk.count &&
        walk.entries[vi + 1].pass >= 1) {
      // P2: the next visit's G0 loop controllers (streams 0..2), read by
      // the latency-bound control GEMVs while this visit's experts run.
      const auto& pf_layer = weights.layers[walk.entries[vi + 1].physical];
      Inkling2PfList pf;
      for (int c = 0; c < 3; ++c) {
        Inkling2PfAddCtrl(pf, pf_layer.loop_ctrl_down[c], arena.stream);
        Inkling2PfAddCtrl(pf, pf_layer.loop_ctrl_gain[c], arena.stream);
        Inkling2PfAddCtrl(pf, pf_layer.loop_ctrl_forget[c], arena.stream);
      }
      Inkling2PfFork(arena.stream, pf, 1);
    }
    RunSite_F1(arena, weights, entry, row_states.data(), rows, ctx);
    if (rows_conv) {
      // s.ffn_out already ran in F1; the rows convolution lands before the
      // residual joins the stream in the per-row loop, and it writes the
      // full per-row snapshots (no segment copies below).
      InkProfOpen(profile, InkProfGroup::kConvs,
                  static_cast<int>(entry.slot));
      Inkling2RowsConvG5(arena, weights, entry, row_states.data(), rows, ctx,
                         row_conv_out == nullptr
                             ? nullptr
                             : (row_conv_out +
                                static_cast<std::size_t>(entry.slot) *
                                    conv_slot_floats));
      ctx.rows_skip = kRowsSkipG5Conv;
      for (std::uint32_t r = 0; r < rows; ++r) {
        RunVisit_G5(arena, weights, entry, row_states[r], ctx);
      }
      ctx.rows_skip = 0u;
    } else {
      for (std::uint32_t r = 0; r < rows; ++r) {
        RunVisit_G5(arena, weights, entry, row_states[r], ctx);
        if (row_conv_out != nullptr) {
          // FFN-out segment only, interleaved right after this row's update
          // (a deferred copy would leak later rows into rows 0..n-2).
          const std::size_t hist = static_cast<std::size_t>(width) - 1;
          const std::size_t ffn_off_floats = (2 * kv + hidden) * hist;
          InkProfOpen(profile, InkProfGroup::kConvs,
                      static_cast<int>(entry.slot));
          InkProfCopy(profile);
          HIP_CHECK(hipMemcpyAsync(
              row_conv_out + static_cast<std::size_t>(r) * row_conv_stride +
                  static_cast<std::size_t>(entry.slot) * conv_slot_floats +
                  ffn_off_floats,
              conv_state_base +
                  static_cast<std::size_t>(entry.slot) * conv_slot_floats +
                  ffn_off_floats,
              hidden * hist * sizeof(float), hipMemcpyDeviceToDevice,
              arena.stream));
        }
      }
    }
  }
  // The decode prefetch side stream joins the main stream before the head.
  Inkling2PfJoin(arena.stream);
  // QFOLD_ATTN S6: the rows head norm writes each row's S6 Q8_1 into the
  // per-row fold buffer exactly when the single row's head folds; the head
  // GEMV reads it via verify_m_q (FP4 head only).
  const bool fold_s6 = InkRowsFoldS6For(ctx, rows);
  if (fold_s6) {
    InkRowsQ8BufEnsure(g_ink_rows_q8_head, hidden);
  }
  if (rows_mix) {
    ctx.rows_skip = kRowsSkipHeadMix;
    for (std::uint32_t r = 0; r < rows; ++r) {
      RunInkling2HeadProd(arena, weights, row_states[r], ctx);
    }
    ctx.rows_skip = 0u;
    InkProfOpen(profile, InkProfGroup::kNormsMix, -1);
    Inkling2RowsMixHead(arena, weights, row_states.data(), rows);
    for (std::uint32_t r = 0; r < rows; ++r) {
      if (tap_host_out_or_null != nullptr && tap_count > 0) {
        ctx.tap_host_row = tap_host_out_or_null +
                           static_cast<std::size_t>(r) * tap_count * hidden;
        ctx.tap_dev_row = nullptr;
      } else if (tap_dev_out_or_null != nullptr && tap_count > 0) {
        ctx.tap_host_row = nullptr;
        ctx.tap_dev_row = tap_dev_out_or_null +
                          static_cast<std::size_t>(r) * tap_count * hidden;
      } else {
        ctx.tap_host_row = nullptr;
        ctx.tap_dev_row = nullptr;
      }
      Inkling2RowsHeadNormTap(
          arena, weights, row_states[r], ctx,
          fold_s6 ? g_ink_rows_q8_head.qs + static_cast<std::size_t>(r) * hidden
                  : nullptr,
          fold_s6 ? g_ink_rows_q8_head.ds +
                        static_cast<std::size_t>(r) * (hidden / 32)
                  : nullptr);
    }
  } else {
    for (std::uint32_t r = 0; r < rows; ++r) {
      if (tap_host_out_or_null != nullptr && tap_count > 0) {
        ctx.tap_host_row = tap_host_out_or_null +
                           static_cast<std::size_t>(r) * tap_count * hidden;
        ctx.tap_dev_row = nullptr;
      } else if (tap_dev_out_or_null != nullptr && tap_count > 0) {
        ctx.tap_host_row = nullptr;
        ctx.tap_dev_row = tap_dev_out_or_null +
                          static_cast<std::size_t>(r) * tap_count * hidden;
      } else {
        ctx.tap_host_row = nullptr;
        ctx.tap_dev_row = nullptr;
      }
      RunInkling2HeadProd(arena, weights, row_states[r], ctx);
    }
  }
  if (head_rows != nullptr) {
    *head_rows = row_states[0].s.normed;
    ctx.tap_host_row = nullptr;
    ctx.tap_dev_row = nullptr;
    InkProfEnd(profile);
    superroc_fp4_expert_split_flush();
    return;
  }
  // Head GEMV(s) + softcap: one kHead span over the whole dispatch (the
  // per-row head prod above opened its own kHead spans).
  InkProfOpen(profile, InkProfGroup::kHead, -1);
  if ((rows_mask & 8u) != 0u && rows >= 2 &&
      weights.output.type == core::GgmlType::kQ8_0) {
    LaunchBatchedQuantGEMMFp32(weights.output.type, weights.output.data,
                               row_states[0].s.normed, logits_out, rows, vocab,
                               hidden, arena.stream);
    InkProfKern(profile);
  } else if ((rows_mask & 8u) != 0u && rows >= 2 && fold_s6 &&
             IsRocmFp4(weights.output.type) &&
             Inkling2GemmVerifyRowsQ(weights.output.type, weights.output.data,
                                     g_ink_rows_q8_head.qs,
                                     g_ink_rows_q8_head.ds, logits_out, vocab,
                                     hidden, rows, 3, arena.stream)) {
    // Folded FP4 head: one verify_m_q over all rows, no standalone quants.
    InkProfKern(profile);
  } else {
    if ((rows_mask & 8u) != 0u && !fold_s6) {
      Inkling2RowsFallbackOnce(3, "head-single");
    } else if ((rows_mask & 8u) != 0u) {
      Inkling2RowsFallbackOnce(3, "head-single-q");
    }
    for (std::uint32_t r = 0; r < rows; ++r) {
      LaunchGEMV(weights.output.data, weights.output.type,
                 row_states[r].s.normed,
                 logits_out + static_cast<std::size_t>(r) * vocab, vocab,
                 hidden, arena.stream,
                 models::qwen::QwenGemmMode::kHipDecode);
      InkProfKern(profile);
    }
  }
  if ((rows_mask & 1024u) != 0u && rows >= 2) {
    // Family 11 (bit 1024): one softcap over all rows.
    LaunchInkling2SoftcapRows(logits_out, vocab, vocab,
                              config.final_softcap, rows, arena.stream);
    InkProfKern(profile);
  } else {
    for (std::uint32_t r = 0; r < rows; ++r) {
      LaunchInkling2Softcap(logits_out + static_cast<std::size_t>(r) * vocab,
                            vocab, config.final_softcap, arena.stream);
      InkProfKern(profile);
    }
  }
  ctx.tap_host_row = nullptr;
  ctx.tap_dev_row = nullptr;
  InkProfEnd(profile);
  superroc_fp4_expert_split_flush();
}

void ExecuteInkling2DecodeRows(QwenGpuArena& arena,
                               const models::QwenModelWeights& weights,
                               const tokenization::TokenId* tokens,
                               std::uint32_t rows, std::uint32_t pos0,
                               float* logits_out, float* row_conv_out,
                               float* tap_host_out_or_null) {
  ExecuteInkling2DecodeRowsImpl(arena, weights, tokens, nullptr, nullptr, rows,
                                pos0, logits_out, row_conv_out,
                                tap_host_out_or_null);
}

void ExecuteInkling2DecodeRowsMulti(
    QwenGpuArena& coordinator, const models::QwenModelWeights& weights,
    std::span<const Inkling2DecodeRow> sessions, float* logits_staging,
    float* taps, const float** head_rows) {
  const std::uint32_t rows = static_cast<std::uint32_t>(sessions.size());
  if (rows == 0 || rows > 8) {
    throw std::runtime_error("inkling2 decode rows multi needs 1..8 sessions");
  }
  if (logits_staging == nullptr && head_rows == nullptr) {
    throw std::runtime_error(
        "inkling2 decode rows multi needs a logits buffer");
  }
  tokenization::TokenId tokens[8] = {};
  QwenGpuArena* arenas[8] = {};
  std::uint32_t pos[8] = {};
  for (std::uint32_t r = 0; r < rows; ++r) {
    if (sessions[r].arena == nullptr) {
      throw std::runtime_error(
          "inkling2 decode rows multi: null session arena");
    }
    arenas[r] = sessions[r].arena;
    tokens[r] = sessions[r].token;
    pos[r] = sessions[r].pos;
  }
  if (rows == 1 && arenas[0] != &coordinator) {
    // A single row takes the single-session path, which reads the coordinator
    // arena's own state; require the session to be that arena.
    throw std::runtime_error(
        "inkling2 decode rows multi: one-row coordinator mismatch");
  }
  ExecuteInkling2DecodeRowsImpl(coordinator, weights, tokens, arenas, pos, rows,
                                0, logits_staging, nullptr, taps, nullptr,
                                head_rows);
  if (head_rows == nullptr) {
    LandInkling2DecodeRows(coordinator, weights, sessions, logits_staging);
  }
}

void LandInkling2DecodeRows(QwenGpuArena& coordinator,
                            const models::QwenModelWeights& weights,
                            std::span<const Inkling2DecodeRow> sessions,
                            const float* logits_staging) {
  // Land each row's softcapped logits in its own session scratch and argmax
  // there, so a batched step leaves every session exactly as a serial step.
  const std::uint32_t rows = static_cast<std::uint32_t>(sessions.size());
  const auto& config = weights.config;
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  for (std::uint32_t r = 0; r < rows; ++r) {
    models::inkling2::Scratch scratch = sessions[r].arena->GetInkling2Scratch();
    if (scratch.logits == nullptr || scratch.sampled == nullptr) {
      throw std::runtime_error(
          "inkling2 decode rows multi: session scratch is not allocated");
    }
    HIP_CHECK(hipMemcpyAsync(
        scratch.logits,
        logits_staging + static_cast<std::size_t>(r) * vocab,
        static_cast<std::size_t>(vocab) * sizeof(float),
        hipMemcpyDeviceToDevice, coordinator.stream));
    LaunchGPUArgmax(scratch.logits, scratch.sampled, vocab, coordinator.stream);
  }
}

tokenization::TokenId QwenGpuExecutor::ForwardInkling2PromptChunk(    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  CheckReset();
  if (vision_input_.Bytes() != 0) {
    throw std::runtime_error("inkling2 vision is not supported yet (I6)");
  }
  const auto& config = weights_.config;
  if (!config.inkling2) {
    throw std::runtime_error("inkling2 prefill called for a non-inkling2 config");
  }
  if (prompt_tokens.size() + start_pos > arena_.GetMaxContext()) {
    throw std::length_error("prompt exceeds the GPU context length");
  }
  if (Inkling2DumpEnabled()) {
    ResetInkling2Dump(arena_);
  }
  last_hidden_offset_ = 0;
  const float* step_row = inkling_step_row_;
  inkling_step_row_ = nullptr;
  const float* prompt_rows = inkling_prompt_rows_;
  std::vector<std::uint32_t> prompt_positions =
      std::move(inkling_prompt_positions_);
  inkling_prompt_rows_ = nullptr;
  inkling_prompt_positions_.clear();
  if (step_row != nullptr && prompt_rows != nullptr) {
    throw std::runtime_error(
        "inkling2 image step row and prompt rows are both set");
  }
  if (step_row != nullptr && prompt_tokens.size() != 1) {
    throw std::runtime_error(
        "inkling2 image row covers one position; pass one token");
  }
  if (prompt_rows != nullptr) {
    if (prompt_positions.empty()) {
      throw std::runtime_error("inkling2 prompt rows pointer has no positions");
    }
    const std::uint32_t call_end =
        start_pos + static_cast<std::uint32_t>(prompt_tokens.size());
    std::uint32_t previous = 0;
    for (std::size_t i = 0; i < prompt_positions.size(); ++i) {
      const std::uint32_t at = prompt_positions[i];
      if (at < start_pos || at >= call_end) {
        throw std::runtime_error(
            "inkling2 prompt row position is outside this prefill");
      }
      if (i > 0 && at <= previous) {
        throw std::runtime_error(
            "inkling2 prompt row positions are not ascending");
      }
      previous = at;
    }
  }
  // A pass over an image position must carry that image's row: without it
  // the placeholder token would be embedded as text and the request would
  // answer about something else, silently.
  if (const std::string coverage =
          models::inkling2::vision::ImageCoverageError(
              inkling_image_positions_, start_pos, prompt_tokens.size(),
              prompt_positions, step_row != nullptr);
      !coverage.empty()) {
    throw std::runtime_error(coverage);
  }
  // INKLING2 prompt checkpoint: the walk reached the armed position, so the
  // state is exact at prompt_checkpoint_position_. Copy the local-slot rings
  // (K block then V block, one contiguous span) and the per-slot conv state
  // into the checkpoint buffers; full-slot rows are positional and are read
  // live by SavePromptCheckpoint. The step or chunk that ended there also left
  // that row's logits, which the snapshot holds like any other's.
  const std::size_t checkpoint_vocab = config.vocab_size_unpadded != 0
                                           ? config.vocab_size_unpadded
                                           : config.vocab_size;
  std::uint32_t checkpoint_token = 0;
  const auto copy_checkpoint_row = [&] {
    h_prompt_checkpoint_logits_.assign(config.vocab_size,
                                       -std::numeric_limits<float>::infinity());
    HIP_CHECK(hipMemcpyAsync(h_prompt_checkpoint_logits_.data(),
                             arena_.GetInkling2Scratch().logits,
                             checkpoint_vocab * sizeof(float),
                             hipMemcpyDeviceToHost, arena_.stream));
    HIP_CHECK(hipMemcpyAsync(&checkpoint_token,
                             arena_.GetInkling2Scratch().sampled,
                             sizeof(checkpoint_token), hipMemcpyDeviceToHost,
                             arena_.stream));
  };
  // `kept`: the pass went on behind the position. It has written the
  // convolution state and copied the row already.
  const std::uint32_t end_pos =
      start_pos + static_cast<std::uint32_t>(prompt_tokens.size());
  // The rings hold a prompt chunk of rows more than the window. As long as no
  // more tokens than that follow the position, the window before it stays in
  // them, and the save reads it there: a copy of the rings takes 20 ms.
  const auto ring_stays = [&] {
    return end_pos - prompt_checkpoint_position_ <=
           models::inkling2::Inkling2PrefillChunk();
  };
  const auto copy_checkpoint_rings = [&] {
    prompt_checkpoint_inkling_live_ring_ = false;
    const auto& geometry = arena_.GetInkling2KvGeometry();
    if (d_prompt_checkpoint_inkling_ring_ == nullptr ||
        geometry.local_plane_elements == 0) {
      return;
    }
    // F16 ring: skip the two F16 full planes with a byte offset, copy
    // the K block then V block span in halves (conv stays F32 below).
    const auto* ring_base =
        static_cast<const std::uint8_t*>(
            static_cast<const void*>(arena_.d_inkling_kv)) +
        2 * geometry.full_plane_elements * sizeof(std::uint16_t);
    HIP_CHECK(hipMemcpyAsync(
        d_prompt_checkpoint_inkling_ring_.get(), ring_base,
        geometry.local_plane_elements * 2 * sizeof(std::uint16_t),
        hipMemcpyDeviceToDevice, arena_.stream));
  };
  // A further pass behind the position: the rows go before it writes on them.
  if (prompt_checkpoint_position_ != 0 && prompt_checkpoint_inkling_captured_ &&
      prompt_checkpoint_inkling_live_ring_ && !ring_stays()) {
    copy_checkpoint_rings();
  }
  const auto capture_checkpoint = [&](bool kept = false) {
    if (ring_stays()) {
      prompt_checkpoint_inkling_live_ring_ = true;
    } else {
      copy_checkpoint_rings();
    }
    if (!kept && d_prompt_checkpoint_inkling_conv_ != nullptr) {
      HIP_CHECK(hipMemcpyAsync(
          d_prompt_checkpoint_inkling_conv_.get(), arena_.d_inkling_conv,
          static_cast<std::size_t>(config.LoopSlotCount()) *
              models::inkling2::ConvStateFloats(config) * sizeof(float),
          hipMemcpyDeviceToDevice, arena_.stream));
    }
    if (!kept) {
      copy_checkpoint_row();
    }
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
    prompt_checkpoint_frontier_ =
        CheckedSampleToken(checkpoint_token, checkpoint_vocab);
    prompt_checkpoint_inkling_captured_ = true;
  };
  const bool checkpoint_here = prompt_checkpoint_position_ != 0 &&
                               prompt_checkpoint_position_ > start_pos &&
                               prompt_checkpoint_position_ <= end_pos;
  // SUPERROC_INK_PROMPT_PASS=0 keeps the token-by-token prompt. Prompt rows
  // take that same loop when the pass is off or a dump is on; otherwise they
  // ride the batched chunks. A step row still forces one decode step.
  static const bool kPromptPass = [] {
    const char* e = std::getenv("SUPERROC_INK_PROMPT_PASS");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  const bool prompt_rows_set = prompt_rows != nullptr;
  const bool batched = kPromptPass && !Inkling2DumpEnabled() &&
                       (prompt_rows_set || step_row == nullptr);
  // Host tap capture for every row of this chunk, in the generic
  // [tokens][taps * hidden] prompt-hidden layout. ForwardPromptBatch has
  // already cleared h_prompt_hidden_ for this call sequence.
  const std::size_t tap_count =
      capture_prompt_hidden_ ? arena_.GetTargetLayerCapture().size() : 0;
  const std::size_t tap_hidden = config.hidden_size;
  // Leading prompt rows below this position are not consumed (the drafter
  // prime only injects its window tail), so their copies to the host are
  // skipped. The index is absolute, like `start_pos`.
  const std::uint32_t tap_first_row = prompt_hidden_first_row_;
  const std::size_t prompt_capture_offset = h_prompt_hidden_.size();
  if (tap_count > 0) {
    h_prompt_hidden_.resize(prompt_capture_offset +
                            prompt_tokens.size() * tap_count * tap_hidden);
  }
  if (!batched) {
    const std::size_t hidden = config.hidden_size;
    for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
      const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(i);
      const float* row = nullptr;
      if (prompt_rows_set) {
        const auto found = std::lower_bound(prompt_positions.begin(),
                                            prompt_positions.end(), pos);
        if (found != prompt_positions.end() && *found == pos) {
          const std::size_t index =
              static_cast<std::size_t>(found - prompt_positions.begin());
          row = prompt_rows + index * hidden;
        }
      } else if (prompt_tokens.size() == 1) {
        row = step_row;
      }
      const bool ends_here =
          checkpoint_here && pos + 1 == prompt_checkpoint_position_;
      ExecuteInkling2DecodeStep(
          arena_, weights_, prompt_tokens[i], pos,
          ends_here || (compute_logits && i + 1 == prompt_tokens.size()),
          &vision_input_, row);
      if (tap_count > 0 &&
          static_cast<std::uint32_t>(start_pos + i) >= tap_first_row) {
        const auto taps = CopyLastHidden();
        float* destination = h_prompt_hidden_.data() + prompt_capture_offset +
                             i * tap_count * tap_hidden;
        std::copy(taps.begin(), taps.end(), destination);
      }
      if (ends_here) {
        capture_checkpoint();
      }
    }
  } else {
    // Batched prompt pass in chunks of <= one prompt chunk (2048 default,
    // 4096 via SUPERROC_INK_PREFILL_CHUNK; the local rings hold window + that
    // many rows). Each chunk runs the full walk batched over n; only the last
    // row's logits are kept. An armed checkpoint inside a chunk is kept on the
    // way; with SUPERROC_INK_KEEP_ROW=0 the chunk ends there, and what is behind
    // it, often five tokens, costs a pass of its own. Image rows whose
    // absolute positions fall in the chunk are passed as a pointer offset plus
    // chunk-relative slots. Placeholder token ids at those positions are
    // overwritten inside the pass.
    const std::size_t kPromptChunk = models::inkling2::Inkling2PrefillChunk();
    const std::size_t hidden = config.hidden_size;
    static const bool kKeepRow = [] {
      const char* e = std::getenv("SUPERROC_INK_KEEP_ROW");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    std::vector<std::uint32_t> slots;
    for (std::size_t offset = 0; offset < prompt_tokens.size();) {
      const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(offset);
      std::size_t chunk = prompt_tokens.size() - offset;
      if (chunk > kPromptChunk) {
        chunk = kPromptChunk;
      }
      InkPromptKeep keep;
      if (checkpoint_here && pos < prompt_checkpoint_position_ &&
          pos + chunk > prompt_checkpoint_position_) {
        if (kKeepRow && d_prompt_checkpoint_inkling_conv_ != nullptr) {
          keep = {.rows = prompt_checkpoint_position_ - pos,
                  .conv = static_cast<float*>(d_prompt_checkpoint_inkling_conv_.get()),
                  .scored = copy_checkpoint_row};
        } else {
          chunk = prompt_checkpoint_position_ - pos;
        }
      }
      const float* chunk_rows = nullptr;
      const std::uint32_t* chunk_slots = nullptr;
      std::uint32_t n_img = 0;
      if (prompt_rows_set) {
        const auto begin = std::lower_bound(prompt_positions.begin(),
                                            prompt_positions.end(), pos);
        const auto end = std::lower_bound(
            prompt_positions.begin(), prompt_positions.end(),
            pos + static_cast<std::uint32_t>(chunk));
        n_img = static_cast<std::uint32_t>(end - begin);
        if (n_img != 0) {
          const std::size_t row0 =
              static_cast<std::size_t>(begin - prompt_positions.begin());
          slots.resize(n_img);
          for (std::uint32_t i = 0; i < n_img; ++i) {
            slots[i] = prompt_positions[row0 + i] - pos;
          }
          chunk_rows = prompt_rows + row0 * hidden;
          chunk_slots = slots.data();
        }
      }
      float* chunk_taps =
          tap_count > 0
              ? h_prompt_hidden_.data() + prompt_capture_offset +
                    offset * tap_count * tap_hidden
              : nullptr;
      const std::uint32_t chunk_first_row =
          tap_first_row > pos
              ? tap_first_row - pos
              : 0U;
      Inkling2PromptPass(arena_, weights_, prompt_tokens.data() + offset,
                         static_cast<std::uint32_t>(chunk), pos, false, nullptr,
                         chunk_rows, chunk_slots, n_img, nullptr, chunk_taps,
                         chunk_first_row, keep.rows != 0 ? &keep : nullptr);
      offset += chunk;
      if (keep.rows != 0) {
        capture_checkpoint(true);
      } else if (checkpoint_here &&
          start_pos + static_cast<std::uint32_t>(offset) ==
              prompt_checkpoint_position_) {
        capture_checkpoint();
      }
    }
  }
  if (!compute_logits) {
    return 0;
  }
  std::uint32_t next_token_id = 0;
  HIP_CHECK(hipMemcpyAsync(&next_token_id, arena_.GetInkling2Scratch().sampled,
                           sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                           arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return CheckedSampleToken(next_token_id,
                            config.vocab_size_unpadded != 0
                                ? config.vocab_size_unpadded
                                : config.vocab_size);
}

std::vector<float> QwenGpuExecutor::CopyInkling2Dump() const {
  if (!Inkling2DumpEnabled() || arena_.d_inkling_scratch == nullptr) {
    return {};
  }
  const std::size_t count = kInkling2DumpPerSlot * arena_.Config().LoopSlotCount() + 2;
  std::vector<float> sums(count, 0.0F);
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  HIP_CHECK(hipMemcpy(sums.data(), arena_.GetInkling2Scratch().dump,
                      count * sizeof(float), hipMemcpyDeviceToHost));
  return sums;
}

std::vector<float> QwenGpuExecutor::CopyInkling2Logits() const {
  if (arena_.d_inkling_scratch == nullptr) {
    return {};
  }
  const auto& config = weights_.config;
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  std::vector<float> logits(vocab, 0.0F);
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  HIP_CHECK(hipMemcpy(logits.data(), arena_.GetInkling2Scratch().logits,
                      static_cast<std::size_t>(vocab) * sizeof(float),
                      hipMemcpyDeviceToHost));
  return logits;
}

// One Inkling2PromptPass over n <= 2048 tokens with
// want_all_logits, returning every row on the host. The PPL scores
// positions 256..510 of each 512 chunk through this path, the same
// population the decode path scores one token at a time.
std::vector<float> QwenGpuExecutor::ForwardInkling2PromptAllLogits(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos) {
  CheckReset();
  const auto& config = weights_.config;
  if (!config.inkling2) {
    throw std::runtime_error(
        "inkling2 all-logits prompt called for a non-inkling2 config");
  }
  if (prompt_tokens.empty()) {
    return {};
  }
  if (prompt_tokens.size() > models::inkling2::Inkling2PrefillChunk()) {
    throw std::length_error("all-logits prompt exceeds one prompt chunk");
  }
  if (prompt_tokens.size() + start_pos > arena_.GetMaxContext()) {
    throw std::length_error("prompt exceeds the GPU context length");
  }
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  const std::uint32_t n = static_cast<std::uint32_t>(prompt_tokens.size());
  float* d_all = nullptr;
  HIP_CHECK(hipMalloc(&d_all,
                      static_cast<std::size_t>(n) * vocab * sizeof(float)));
  try {
    Inkling2PromptPass(arena_, weights_, prompt_tokens.data(), n, start_pos,
                       true, d_all);
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
    std::vector<float> logits(static_cast<std::size_t>(n) * vocab, 0.0F);
    HIP_CHECK(hipMemcpy(logits.data(), d_all,
                        static_cast<std::size_t>(n) * vocab * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_all));
    return logits;
  } catch (...) {
    HIP_CHECK(hipFree(d_all));
    throw;
  }
}

// Speculative verification rows (n <= 64) through the prompt
// pass. The pass writes every row's logits (unpadded width, the same values
// the decode head argmaxes) into the compact buffer and every row's conv
// history into d_inkling_row_conv_; the rows are then expanded to the padded
// vocab_size stride the verifier indexes, and the predictions are the
// per-row argmaxes with the same lowest-index-wins rule the decode step's
// LaunchGPUArgmax applies. KV needs no rollback: rows land at their final
// positions and later positions overwrite rejected rows before reading them.
// Rows <= 8 verify through the R-row decode step by default
// (SUPERROC_INK_VERIFY_DECODE=0 keeps the prompt pass). Read once.
static bool Inkling2UseDecodeRows() {
  static const bool enabled = [] {
    const char* e = std::getenv("SUPERROC_INK_VERIFY_DECODE");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  return enabled;
}

std::vector<tokenization::TokenId>
QwenGpuExecutor::ForwardInkling2VerificationRows(
    std::span<const tokenization::TokenId> tokens, std::uint32_t start_pos,
    bool capture_logits) {
  CheckReset();
  const auto& config = weights_.config;
  if (!config.inkling2) {
    throw std::runtime_error("inkling2 verify called for a non-inkling2 config");
  }
  const std::size_t rows = tokens.size();
  if (rows == 0) {
    h_verification_hidden_.clear();
    h_verification_logits_.clear();
    last_verification_rows_ = 0;
    inkling_rows_verified_ = false;
    return {};
  }
  if (rows > 64) {
    throw std::length_error("inkling2 verify exceeds 64 rows");
  }
  last_verification_rows_ = rows;
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  verification_kept_.Clear();
  replaying_ssm_state_ = false;
  arena_.DisableSsmReplayCapture();
  EnsureVerificationLogits(rows);
  const std::uint32_t vocab_full =
      static_cast<std::uint32_t>(config.vocab_size);
  const std::uint32_t vocab = config.vocab_size_unpadded != 0
                                  ? config.vocab_size_unpadded
                                  : vocab_full;
  const std::size_t conv_slot_floats =
      models::inkling2::ConvStateFloats(config);
  const std::size_t row_conv_floats =
      static_cast<std::size_t>(config.LoopSlotCount()) * conv_slot_floats;
  // Sized for the rows drafting asks for; a wider pass grows them.
  const std::size_t held_rows =
      std::max<std::size_t>(rows, MaxVerificationRows());
  if (inkling_verify_rows_ < held_rows) {
    inkling_verify_rows_ = 0;
    if (d_inkling_row_conv_ != nullptr) {
      HIP_CHECK(hipFree(d_inkling_row_conv_));
      d_inkling_row_conv_ = nullptr;
    }
    if (d_inkling_verify_logits_ != nullptr) {
      HIP_CHECK(hipFree(d_inkling_verify_logits_));
      d_inkling_verify_logits_ = nullptr;
    }
    HIP_CHECK(hipMalloc(&d_inkling_row_conv_,
                        held_rows * row_conv_floats * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_inkling_verify_logits_,
                        held_rows * static_cast<std::size_t>(vocab_full) *
                            sizeof(float)));
    inkling_verify_rows_ = held_rows;
  }
  const std::uint32_t n = static_cast<std::uint32_t>(rows);
  // The same all-rows tap capture as the prompt chunk, into the
  // verification hidden buffer the speculative verifier reads. Device
  // drafter round (SUPERROC_INK_ROWS2 bit 8): the decode-rows pass writes
  // the taps into a device buffer the drafter inject reads, with no host
  // copy; the host vector stays for today's path and the prompt-pass branch
  // below.
  const std::size_t tap_count =
      capture_prompt_hidden_ ? arena_.GetTargetLayerCapture().size() : 0;
  last_verify_hidden_width_ =
      tap_count > 0 ? tap_count * static_cast<std::size_t>(config.hidden_size)
                    : 0;
  last_verify_hidden_device_ = false;
  float* row_taps = nullptr;
  float* row_dev_taps = nullptr;
  const bool dev_taps =
      (models::inkling2::Inkling2Rows2Mask() & 8u) != 0u && tap_count > 0 &&
      n <= 8 && Inkling2UseDecodeRows();
  if (tap_count > 0 && !dev_taps) {
    h_verification_hidden_.resize(rows * tap_count * config.hidden_size);
    row_taps = h_verification_hidden_.data();
  }
  if (dev_taps) {
    const std::size_t need =
        64 * tap_count * static_cast<std::size_t>(config.hidden_size);
    if (d_inkling_verify_taps_ == nullptr ||
        d_inkling_verify_taps_floats_ < need) {
      d_inkling_verify_taps_floats_ = 0;
      HIP_CHECK(hipFree(std::exchange(d_inkling_verify_taps_, nullptr)));
      HIP_CHECK(hipMalloc(&d_inkling_verify_taps_, need * sizeof(float)));
      d_inkling_verify_taps_floats_ = need;
    }
    row_dev_taps = d_inkling_verify_taps_;
    last_verify_hidden_device_ = true;
    // Today's host readers see an empty vector on this path; the device
    // pointer below is what the verifier hands the drafter.
    h_verification_hidden_.clear();
  }
  if (dev_taps) {
    // A paused or plain round queued tap-buffer reads on the draft stream
    // with no draft call after them, so nothing host-synced that stream.
    // Hold this pass's overwrite behind those reads (stream order only).
    if (!DsparkTapFenceWait(arena_.stream)) {
      throw std::runtime_error("inkling2 verify: tap fence wait failed");
    }
  }
  std::optional<DirectStep> direct_step;
  if (rows <= 16) direct_step.emplace(arena_.stream);
  if (n <= 8 && Inkling2UseDecodeRows()) {
    const bool two_stage = !capture_logits && WantsTwoStageHead();
    const float* head_rows = nullptr;
    ExecuteInkling2DecodeRowsImpl(arena_, weights_, tokens.data(), nullptr,
                                  nullptr, n, start_pos,
                                  d_inkling_verify_logits_,
                                  d_inkling_row_conv_, row_taps, row_dev_taps,
                                  two_stage ? &head_rows : nullptr);
    if (two_stage) {
      std::vector<tokenization::TokenId> predictions(rows);
      const HeadPart part{this, rows};
      if (RunTwoStageHead({&part, 1}, true, head_rows, predictions,
                          arena_.stream)) {
        last_hidden_offset_ = 0;
        inkling_rows_verified_ = true;
        return predictions;
      }
      two_stage_->Whole(head_rows, d_inkling_verify_logits_, arena_.stream, n);
    }
  } else {
    Inkling2PromptPass(arena_, weights_, tokens.data(), n, start_pos,
                       true, d_inkling_verify_logits_,
                       /*image_rows=*/nullptr, /*image_slots=*/nullptr,
                       /*n_img=*/0, d_inkling_row_conv_, row_taps);
  }
  // Expand the compact unpadded rows to the padded stride, then set the
  // tail past the real vocabulary to minus infinity, as the decode path
  // does, so no softmax or sampler gives it mass; the argmax below runs
  // over the real width.
  HIP_CHECK(hipMemsetAsync(d_verification_logits_, 0,
                           rows * static_cast<std::size_t>(vocab_full) *
                               sizeof(float),
                           arena_.stream));
  for (std::size_t r = 0; r < rows; ++r) {
    HIP_CHECK(hipMemcpyAsync(
        d_verification_logits_ + r * vocab_full,
        d_inkling_verify_logits_ + r * vocab,
        static_cast<std::size_t>(vocab) * sizeof(float),
        hipMemcpyDeviceToDevice, arena_.stream));
  }
  FillLogitsTail(d_verification_logits_, rows, vocab, vocab_full,
                 arena_.stream);
  auto scratch = arena_.GetScratchView(rows);
  auto* const d_out_tokens = scratch.decode.prompt_tokens.data();
  LaunchBatchedGPUArgmax(d_inkling_verify_logits_, d_out_tokens, rows, vocab,
                         scratch.ffn.out, arena_.stream);
  direct_step.reset();
  std::vector<tokenization::TokenId> host_predictions(rows, 0);
  HIP_CHECK(hipMemcpyAsync(host_predictions.data(), d_out_tokens,
                           rows * sizeof(tokenization::TokenId),
                           hipMemcpyDeviceToHost, arena_.stream));
  if (capture_logits) {
    h_verification_logits_.resize(rows * vocab_full);
    HIP_CHECK(hipMemcpyAsync(h_verification_logits_.data(),
                             d_verification_logits_,
                             rows * static_cast<std::size_t>(vocab_full) *
                                 sizeof(float),
                             hipMemcpyDeviceToHost, arena_.stream));
  }
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  std::vector<tokenization::TokenId> predictions;
  predictions.reserve(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    predictions.push_back(
        CheckedSampleToken(host_predictions[r], vocab_full));
  }
  last_hidden_offset_ = 0;
  inkling_rows_verified_ = true;
  return predictions;
}

// Per-slot hidden trace of one prompt through the prompt pass
// (last row per slot) or token-by-token decode (final token per slot).
std::vector<float> QwenGpuExecutor::CaptureInkling2SlotTracePrompt(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos) {
  CheckReset();
  const auto& config = weights_.config;
  if (!config.inkling2) {
    throw std::runtime_error(
        "inkling2 slot trace called for a non-inkling2 config");
  }
  if (prompt_tokens.empty()) {
    return {};
  }
  const std::size_t hidden = config.hidden_size;
  const std::size_t slots = config.LoopSlotCount();
  float* d_trace = nullptr;
  HIP_CHECK(hipMalloc(&d_trace, slots * hidden * sizeof(float)));
  SetInkling2SlotTrace(d_trace);
  try {
    (void)ForwardPromptBatch(prompt_tokens, start_pos, false);
  } catch (...) {
    SetInkling2SlotTrace(nullptr);
    HIP_CHECK(hipFree(d_trace));
    throw;
  }
  SetInkling2SlotTrace(nullptr);
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  std::vector<float> trace(slots * hidden, 0.0F);
  HIP_CHECK(hipMemcpy(trace.data(), d_trace, slots * hidden * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(d_trace));
  return trace;
}

std::vector<float> QwenGpuExecutor::CaptureInkling2SlotTraceDecode(
    std::span<const tokenization::TokenId> prompt_tokens) {
  CheckReset();
  const auto& config = weights_.config;
  if (!config.inkling2) {
    throw std::runtime_error(
        "inkling2 slot trace called for a non-inkling2 config");
  }
  if (prompt_tokens.empty()) {
    return {};
  }
  const std::size_t hidden = config.hidden_size;
  const std::size_t slots = config.LoopSlotCount();
  float* d_trace = nullptr;
  HIP_CHECK(hipMalloc(&d_trace, slots * hidden * sizeof(float)));
  SetInkling2SlotTrace(d_trace);
  try {
    for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
      (void)ForwardToken(prompt_tokens[i], static_cast<std::uint32_t>(i),
                         i + 1 == prompt_tokens.size());
    }
  } catch (...) {
    SetInkling2SlotTrace(nullptr);
    HIP_CHECK(hipFree(d_trace));
    throw;
  }
  SetInkling2SlotTrace(nullptr);
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  std::vector<float> trace(slots * hidden, 0.0F);
  HIP_CHECK(hipMemcpy(trace.data(), d_trace, slots * hidden * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(d_trace));
  return trace;
}

namespace {
// Q4 per-op dump: one stage row must hold the widest captured vector.
std::uint32_t Inkling2OpDumpStageDim(const core::ModelConfig& config) {
  std::size_t dim = config.hidden_size;
  dim = std::max(dim, static_cast<std::size_t>(config.num_attention_heads) *
                          config.head_dim);
  dim = std::max(dim, static_cast<std::size_t>(config.num_key_value_heads) *
                          config.head_dim);
  dim = std::max(dim, static_cast<std::size_t>(config.relative_dims) *
                          config.num_attention_heads);
  dim = std::max(dim,
                 static_cast<std::size_t>(config.expert_used_count));
  dim = std::max(dim, (static_cast<std::size_t>(config.relative_extent) + 1) *
                          config.num_attention_heads);
  return static_cast<std::uint32_t>(dim);
}
}  // namespace

// Per-op dump of one walk slot through the prompt pass (last
// row) or token-by-token decode (final token). Returns
// stages*stage_dim host floats; last-write-wins across passes, so the armed
// slot fires once per pass and the final pass wins (slots are distinct, so
// each fires exactly once).
std::vector<float> QwenGpuExecutor::CaptureInkling2OpDumpPrompt(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, std::uint32_t slot,
    std::uint32_t* stage_dim_out) {
  CheckReset();
  const auto& config = weights_.config;
  if (!config.inkling2) {
    throw std::runtime_error(
        "inkling2 op dump called for a non-inkling2 config");
  }
  if (prompt_tokens.empty()) {
    return {};
  }
  if (prompt_tokens.size() > 2048) {
    throw std::length_error("op-dump prompt exceeds one 2048 prompt chunk");
  }
  if (prompt_tokens.size() + start_pos > arena_.GetMaxContext()) {
    throw std::length_error("prompt exceeds the GPU context length");
  }
  const std::uint32_t dim = Inkling2OpDumpStageDim(config);
  if (stage_dim_out != nullptr) {
    *stage_dim_out = dim;
  }
  const std::uint32_t n = static_cast<std::uint32_t>(prompt_tokens.size());
  float* d_dump = nullptr;
  HIP_CHECK(hipMalloc(
      &d_dump, static_cast<std::size_t>(kInkling2OpDumpStages) * dim *
                   sizeof(float)));
  HIP_CHECK(hipMemsetAsync(
      d_dump, 0,
      static_cast<std::size_t>(kInkling2OpDumpStages) * dim * sizeof(float),
      arena_.stream));
  const Inkling2OpDumpSink sink{d_dump, slot, dim, n - 1};
  SetInkling2OpDumpSink(&sink);
  try {
    (void)ForwardPromptBatch(prompt_tokens, start_pos, false);
  } catch (...) {
    SetInkling2OpDumpSink(nullptr);
    HIP_CHECK(hipFree(d_dump));
    throw;
  }
  SetInkling2OpDumpSink(nullptr);
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  std::vector<float> dump(
      static_cast<std::size_t>(kInkling2OpDumpStages) * dim, 0.0F);
  HIP_CHECK(hipMemcpy(dump.data(), d_dump, dump.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(d_dump));
  return dump;
}

std::vector<float> QwenGpuExecutor::CaptureInkling2OpDumpDecode(
    std::span<const tokenization::TokenId> prompt_tokens, std::uint32_t slot,
    std::uint32_t* stage_dim_out) {
  CheckReset();
  const auto& config = weights_.config;
  if (!config.inkling2) {
    throw std::runtime_error(
        "inkling2 op dump called for a non-inkling2 config");
  }
  if (prompt_tokens.empty()) {
    return {};
  }
  const std::uint32_t dim = Inkling2OpDumpStageDim(config);
  if (stage_dim_out != nullptr) {
    *stage_dim_out = dim;
  }
  float* d_dump = nullptr;
  HIP_CHECK(hipMalloc(
      &d_dump, static_cast<std::size_t>(kInkling2OpDumpStages) * dim *
                   sizeof(float)));
  HIP_CHECK(hipMemsetAsync(
      d_dump, 0,
      static_cast<std::size_t>(kInkling2OpDumpStages) * dim * sizeof(float),
      arena_.stream));
  const Inkling2OpDumpSink sink{d_dump, slot, dim, 0};
  SetInkling2OpDumpSink(&sink);
  try {
    for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
      (void)ForwardToken(prompt_tokens[i], static_cast<std::uint32_t>(i),
                         i + 1 == prompt_tokens.size());
    }
  } catch (...) {
    SetInkling2OpDumpSink(nullptr);
    HIP_CHECK(hipFree(d_dump));
    throw;
  }
  SetInkling2OpDumpSink(nullptr);
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  std::vector<float> dump(
      static_cast<std::size_t>(kInkling2OpDumpStages) * dim, 0.0F);
  HIP_CHECK(hipMemcpy(dump.data(), d_dump, dump.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(d_dump));
  return dump;
}

// hipEvent time per op group of one Inkling2PromptPass.
Inkling2PromptProfile QwenGpuExecutor::ProfileInkling2PromptPass(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos) {
  CheckReset();
  const auto& config = weights_.config;
  if (!config.inkling2) {
    throw std::runtime_error(
        "inkling2 profile called for a non-inkling2 config");
  }
  if (prompt_tokens.empty()) {
    throw std::runtime_error("inkling2 profile needs a non-empty prompt");
  }
  if (prompt_tokens.size() > 2048) {
    throw std::length_error("profile prompt exceeds one 2048 prompt chunk");
  }
  if (prompt_tokens.size() + start_pos > arena_.GetMaxContext()) {
    throw std::length_error("prompt exceeds the GPU context length");
  }
  Inkling2PromptProfile out{};
  constexpr int kProfileCapacity = 2048;
  std::vector<hipEvent_t> starts(kProfileCapacity, nullptr);
  std::vector<hipEvent_t> stops(kProfileCapacity, nullptr);
  std::vector<std::uint8_t> groups(kProfileCapacity, 0);
  for (int i = 0; i < kProfileCapacity; ++i) {
    HIP_CHECK(hipEventCreate(&starts[static_cast<std::size_t>(i)]));
    HIP_CHECK(hipEventCreate(&stops[static_cast<std::size_t>(i)]));
  }
  hipEvent_t total_start = nullptr;
  hipEvent_t total_stop = nullptr;
  HIP_CHECK(hipEventCreate(&total_start));
  HIP_CHECK(hipEventCreate(&total_stop));
  const auto destroy = [&] {
    for (int i = 0; i < kProfileCapacity; ++i) {
      (void)hipEventDestroy(starts[static_cast<std::size_t>(i)]);
      (void)hipEventDestroy(stops[static_cast<std::size_t>(i)]);
    }
    (void)hipEventDestroy(total_start);
    (void)hipEventDestroy(total_stop);
  };
  const Inkling2ProfileSink sink{starts.data(), stops.data(), groups.data(),
                                 kProfileCapacity};
  SetInkling2ProfileSink(&sink);
  try {
    HIP_CHECK(hipEventRecord(total_start, arena_.stream));
    Inkling2PromptPass(arena_, weights_, prompt_tokens.data(),
                       static_cast<std::uint32_t>(prompt_tokens.size()),
                       start_pos, false, nullptr);
    HIP_CHECK(hipEventRecord(total_stop, arena_.stream));
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
  } catch (...) {
    SetInkling2ProfileSink(nullptr);
    destroy();
    throw;
  }
  const int spans = Inkling2ProfileSpanCount();
  SetInkling2ProfileSink(nullptr);
  for (int k = 0; k < spans && k < kProfileCapacity; ++k) {
    float ms = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&ms, starts[static_cast<std::size_t>(k)],
                                  stops[static_cast<std::size_t>(k)]));
    const int group = groups[static_cast<std::size_t>(k)];
    if (group >= 0 && group < kInkling2ProfileGroups) {
      out.groups[group] += static_cast<double>(ms);
    }
  }
  float total_ms = 0.0F;
  HIP_CHECK(hipEventElapsedTime(&total_ms, total_start, total_stop));
  out.total_ms = static_cast<double>(total_ms);
  out.spans = spans;
  destroy();
  return out;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
