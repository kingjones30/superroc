#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "qfn_mmq.h"
#include "src/core/hip/direct_program.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip/quiet_wait.hpp"
#include "src/core/hip/snapshot_transfer.hpp"
#include "src/core/hip/split_head_host.hpp"
#include "src/models/qwen38_flash_next/compact_head.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc267.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc55.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc56.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc56_api.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc59_api.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kq_routed.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/lfn_launch.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/pack63.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/q4mix62.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/q4mix62_api.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/route67.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/route_plan.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/xpert_moe.hpp"
#include "src/models/qwen38_flash_next/mtp_defaults.hpp"
#include "src/models/qwen38_flash_next/ssm_fused_route.hpp"
#include "src/models/qwen38_flash_next/ssm_out_route.hpp"
// FLASHNEXT: Ling's activation-quantised ROCmFP4 GEMV for narrow decode
// (types 100/101). The kernels live in superroc_core (lqw cmake); call only.
#include "src/core/rocm_fp4/fp5_dense.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
// FLASHNEXT: S8 -- the grouped FP4 prefill (device expert grouping, W8A8 WMMA
// and float grouped GEMMs, deterministic slot gather). Same call-only rule.
#include "src/core/canonical.hpp"
#include "src/core/env.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemm.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_group.hpp"
#include "src/core/rocm_fp4/superroc_fp4_wmma.hpp"
// The 4-bit prefill route's column plan and GEMM kernels (superroc_core).
#include "src/models/qwen/hip/detail/int4_plan.hpp"
#include "src/models/qwen/hip/ops/prefill_int4.hpp"
#include "src/npu/npu_request.hpp"

namespace superroc::models::qwen38_flash_next::rocm {
namespace {

using core::GgmlType;

// Slots of the recurrent input log kept here; the shared kernels default to
// the wider log, this family keeps 16.
constexpr std::uint32_t kLogSlots = 16;

/// measurements. Process-lifetime: a captured MTP graph bakes the
/// hnorm grouping and the sparse bit. The hnorm default is per profile
/// (mtp_defaults.hpp): per hc stream except the 2048-wide profile, which
/// drafts better with the pooled row; LFN_MTP_HNORM_GROUPED=1 or =0 picks it
/// explicitly. LFN_MTP_DENSE stays off unless set to 1.
bool LfnEnvExact1(const char* name) {
  const char* env = ::superroc::core::GetEnv(name);
  return env != nullptr && env[0] == '1' && env[1] == '\0';
}

/// SUPERROC_FN_PF_TIMES=1: GPU time of one prompt chunk, split by stage.
/// hipEventRecord brackets each stage. The stream is synchronized once,
/// after the chunk, and one line is printed. Unset, no event is created
/// or recorded and nothing is printed.
enum class PfStage : int {
  kAttn = 0,
  kSsm,
  kRouted,
  kShared,
  kHc,
  kHead,
  kCount,
};

bool PfTimesOn() {
  static const bool on = LfnEnvExact1("SUPERROC_FN_PF_TIMES");
  return on;
}

struct PfTimesState {
  static constexpr int kMaxSpans = 768;
  bool armed = false;
  bool ready = false;
  bool failed = false;
  bool wall_begun = false;
  bool wall_ended = false;
  hipStream_t stream = nullptr;
  hipEvent_t ev[kMaxSpans * 2]{};
  hipEvent_t wall[2]{};
  int nspans = 0;
  struct Span {
    int stage = 0;
    int begin = 0;
    int end = 0;
    bool closed = false;
  };
  Span spans[kMaxSpans]{};
};

PfTimesState& PfTimesGet() {
  static thread_local PfTimesState state;
  return state;
}

bool PfTimesEnsure(PfTimesState& state) {
  if (state.ready) {
    return true;
  }
  if (state.failed) {
    return false;
  }
  for (int i = 0; i < PfTimesState::kMaxSpans * 2; ++i) {
    if (hipEventCreate(&state.ev[i]) != hipSuccess) {
      state.failed = true;
      return false;
    }
  }
  if (hipEventCreate(&state.wall[0]) != hipSuccess ||
      hipEventCreate(&state.wall[1]) != hipSuccess) {
    state.failed = true;
    return false;
  }
  state.ready = true;
  return true;
}

bool PfTimesArm(hipStream_t stream) {
  auto& state = PfTimesGet();
  if (stream == nullptr || !PfTimesEnsure(state)) {
    return false;
  }
  state.stream = stream;
  state.nspans = 0;
  state.wall_begun = false;
  state.wall_ended = false;
  state.armed = true;
  return true;
}

void PfTimesDisarm() {
  PfTimesGet().armed = false;
}

/// One stage interval. Stop records the end event. The destructor stops.
class PfSpan {
public:
  PfSpan(PfStage stage, hipStream_t stream) : idx_(-1) {
    auto& state = PfTimesGet();
    if (!state.armed || stream == nullptr ||
        state.nspans >= PfTimesState::kMaxSpans) {
      return;
    }
    idx_ = state.nspans++;
    auto& span = state.spans[idx_];
    span.stage = static_cast<int>(stage);
    span.begin = idx_ * 2;
    span.end = span.begin + 1;
    span.closed = false;
    (void)hipEventRecord(state.ev[span.begin], stream);
  }

  void Stop() {
    if (idx_ < 0) {
      return;
    }
    auto& state = PfTimesGet();
    auto& span = state.spans[idx_];
    idx_ = -1;
    if (span.closed) {
      return;
    }
    span.closed = true;
    (void)hipEventRecord(state.ev[span.end], state.stream);
  }

  ~PfSpan() { Stop(); }

  PfSpan(const PfSpan&) = delete;
  PfSpan& operator=(const PfSpan&) = delete;

private:
  int idx_;
};

void PfTimesWallBegin() {
  auto& state = PfTimesGet();
  if (!state.armed || state.wall_begun) {
    return;
  }
  state.wall_begun = hipEventRecord(state.wall[0], state.stream) == hipSuccess;
}

void PfTimesWallEnd() {
  auto& state = PfTimesGet();
  if (!state.armed || !state.wall_begun || state.wall_ended) {
    return;
  }
  state.wall_ended = hipEventRecord(state.wall[1], state.stream) == hipSuccess;
}

void PfTimesReport(std::uint32_t tokens) {
  auto& state = PfTimesGet();
  if (!state.armed) {
    return;
  }
  state.armed = false;
  if (hipStreamSynchronize(state.stream) != hipSuccess || !state.wall_begun ||
      !state.wall_ended) {
    std::fprintf(stderr, "FN_PF_TIMES tokens=%u event_fail=1\n", tokens);
    std::fflush(stderr);
    return;
  }
  double ms[static_cast<int>(PfStage::kCount)] = {};
  bool ok = true;
  for (int i = 0; i < state.nspans; ++i) {
    const auto& span = state.spans[i];
    if (!span.closed || span.stage < 0 ||
        span.stage >= static_cast<int>(PfStage::kCount)) {
      ok = false;
      continue;
    }
    float v = 0.F;
    if (hipEventElapsedTime(&v, state.ev[span.begin], state.ev[span.end]) !=
        hipSuccess) {
      ok = false;
      continue;
    }
    ms[span.stage] += static_cast<double>(v);
  }
  float wall = 0.F;
  if (hipEventElapsedTime(&wall, state.wall[0], state.wall[1]) != hipSuccess) {
    ok = false;
  }
  if (!ok) {
    std::fprintf(stderr, "FN_PF_TIMES tokens=%u event_fail=1\n", tokens);
    std::fflush(stderr);
    return;
  }
  const double sum = ms[0] + ms[1] + ms[2] + ms[3] + ms[4] + ms[5];
  const auto pct = [&](double part) {
    return sum > 0.0 ? 100.0 * part / sum : 0.0;
  };
  std::fprintf(stderr,
               "FN_PF_TIMES tokens=%u attn_ms=%.3f ssm_ms=%.3f routed_ms=%.3f "
               "shared_ms=%.3f hc_ms=%.3f head_ms=%.3f wall_ms=%.3f "
               "attn_pct=%.1f ssm_pct=%.1f routed_pct=%.1f shared_pct=%.1f "
               "hc_pct=%.1f head_pct=%.1f\n",
               tokens, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5],
               static_cast<double>(wall), pct(ms[0]), pct(ms[1]), pct(ms[2]),
               pct(ms[3]), pct(ms[4]), pct(ms[5]));
  std::fflush(stderr);
}

struct PfTimesPass {
  bool armed = false;
  PfTimesPass(bool enable, hipStream_t stream) {
    if (enable && PfTimesOn()) {
      armed = PfTimesArm(stream);
    }
  }
  void Report(std::uint32_t tokens) {
    if (!armed) {
      return;
    }
    PfTimesReport(tokens);
    armed = false;
  }
  ~PfTimesPass() {
    if (armed) {
      PfTimesDisarm();
    }
  }
};

bool LfnMtpHnormGrouped(std::uint32_t hidden_size) {
  static const bool grouped = [hidden_size] {
    // LFN_MTP_HNORM_GROUPED=1 is one RMS per hyper-connection stream (the
    // fork graph_mtp behavior); =0 is the pooled whole-row norm. Unset picks
    // the profile's default from mtp_defaults.hpp. The per-stream norm was
    // measured on the 2560-wide profile (p4k accepted drafts 9/22 -> 24/39,
    // p1k stays 25/39, p8k stays 31); on the 2048-wide profile the pooled
    // norm gets more second drafts accepted.
    const char* env = std::getenv("LFN_MTP_HNORM_GROUPED");
    const bool default_pick = env == nullptr || env[0] == '\0';
    const bool on = MtpHnormPerStream(env, hidden_size);
    std::fprintf(stderr, "LFN_MTP_HNORM_GROUPED %d (hnorm RMS %s%s)\n",
                 on ? 1 : 0,
                 on ? "per hc stream, groups=hc_count"
                    : "pooled across the HC*H row, groups=1",
                 default_pick ? " (default for this model)" : "");
    return on;
  }();
  return grouped;
}

bool LfnMtpForceDense() {
  static const bool on = [] {
    const bool set = LfnEnvExact1("LFN_MTP_DENSE");
    if (set) {
      std::fprintf(stderr, "LFN_MTP_DENSE 1 (MTP attention stays dense)\n");
    }
    return set;
  }();
  return on;
}

// A drafter pass of at least 128 rows (the catch-up after a prompt) takes the
// prompt-pass projections and mixer; SUPERROC_FN_MTP_WIDE=0 keeps the 8-row
// pieces of the reply steps. Draft K/V then carry prompt-pass rounding; the
// trunk verifies every drafted token.
bool MtpWideCatchUp() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FN_MTP_WIDE");
    return e == nullptr || std::string_view(e) != "0";
  }();
  return on;
}

/// Opt-in decode fusions, each default off. The combine forms the decode
/// MoE epilogue's result instead of reading it back, and split Q/K/V
/// projections prepare attention in one launch: both bit-identical when on.
/// SUPERROC_FN_MIX_FP4Q8 and SUPERROC_FN_GDN_FP4Q8 (default on; =0 turns
/// each off): the mix epilogue (or GDN epilogue) also writes its rows in the
/// FP4 GEMV's Q8_1 form, with the stand-alone quantizer's codes and scales,
/// so the FP4 projections that follow skip their quantization launches.
/// Process-lifetime, like the switches above (captured graphs bake the
/// choice).
bool LfnEnvDefaultOn(const char* name) {
  const char* env = ::superroc::core::GetEnv(name);
  return !(env != nullptr && env[0] == '0' && env[1] == '\0');
}
bool MixFp4Q8() {
  static const bool on = LfnEnvDefaultOn("SUPERROC_FN_MIX_FP4Q8");
  return on;
}
/// SUPERROC_FN_Q8FOLD=1 (exact; off by default): the FP4 shared expert reads
/// x's rows from the mix epilogue instead of quantizing x again, and its
/// SwiGLU writes the Q8_1 rows its down projection reads.
bool Q8Fold() {
  static const bool on = [] {
    const bool v = LfnEnvExact1("SUPERROC_FN_Q8FOLD");
    if (v)
      std::fprintf(stderr, "SUPERROC_FN_Q8FOLD 1\n");
    return v;
  }();
  return on;
}
bool GdnFp4Q8() {
  static const bool on = LfnEnvDefaultOn("SUPERROC_FN_GDN_FP4Q8");
  return on;
}
// SUPERROC_Q4_F16OUT: bit 1 attention output, bit 2 SSM output. Exactly
// "1", "2" or "3"; anything else is off. Read once.
unsigned Q4F16OutMode() {
  static const unsigned mode = [] {
    const char* env = ::superroc::core::GetEnv("SUPERROC_Q4_F16OUT");
    unsigned m = 0;
    if (env != nullptr && env[1] == '\0' &&
        (env[0] == '1' || env[0] == '2' || env[0] == '3'))
      m = static_cast<unsigned>(env[0] - '0');
    std::fprintf(stderr, "SUPERROC_Q4_F16OUT mode=%u\n", m);
    return m;
  }();
  return mode;
}
// SUPERROC_Q4_PAD128: exactly "1" turns on the padded prompt pass; anything
// else is off. Read once (captured graphs bake the choice).
unsigned Q4Pad128Mode() {
  static const unsigned mode = [] {
    const char* env = ::superroc::core::GetEnv("SUPERROC_Q4_PAD128");
    const unsigned m =
        (env != nullptr && env[0] == '1' && env[1] == '\0') ? 1U : 0U;
    std::fprintf(stderr, "SUPERROC_Q4_PAD128 mode=%u\n", m);
    return m;
  }();
  return mode;
}
// The prompt panel size: rows are padded up to the next multiple of 128.
std::uint32_t PadRows(std::uint32_t n) {
  return (n + 127U) & ~127U;
}
// The row count the aligned (128-row) prompt routes use. An already aligned
// pass keeps today's count; an unaligned one keeps it too unless PAD128 is
// on and the padded rows fit in the batch buffers (max_batch rows). Narrow
// passes (below one panel) are never padded: they are decode and verify
// rows, not prompt rows.
std::uint32_t AlignedRows(std::uint32_t n, std::uint32_t max_batch) {
  if (n % 128U == 0U || n < 128U || Q4Pad128Mode() == 0U)
    return n;
  const std::uint32_t padded = PadRows(n);
  return padded <= max_batch ? padded : n;
}
bool F16OutShape(std::uint64_t rows, std::uint64_t cols) {
  return (rows == 2048 && cols == 4096) || (rows == 2560 && cols == 6144);
}
// In-pass SSM output writes F16 rows into gdn_out instead of tiled Q8.
thread_local bool gdn_f16_panel = false;
// Padding of a pitched F16 row (Executor::HalfPitch): one 128-byte line.
constexpr std::uint32_t kHalfRowPad = 64;
// The same for the mixer's F16 norm rows (Executor::NormPitch): two lines.
constexpr std::uint32_t kNormRowPad = 128;
// F16 rows, max_batch x 6144 and the space between rows, allocated once when
// x_half cannot hold them.
__half* F16OutScratch(std::size_t max_batch) {
  static __half* buf = nullptr;
  static std::size_t cap = 0;
  if (buf != nullptr)
    return cap >= max_batch ? buf : nullptr;
  if (hipMalloc(&buf, max_batch * (6144 + kHalfRowPad) * sizeof(__half)) !=
      hipSuccess) {
    buf = nullptr;
    return nullptr;
  }
  cap = max_batch;
  return buf;
}
/// SUPERROC_FN_KQ_EXPERTS (default on; =0 turns it off): wide batches of a
/// stock K-quant file (Q4_K gate/up, Q4_K or Q6_K down) take the F16
/// matrix-core routed route (F16 activations, F32 accumulation) instead of
/// the Q8_1 tile kernels. Not exact against the Q8_1 route; quality gated.
bool KqExperts() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FN_KQ_EXPERTS");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}
/// SUPERROC_FN_KQ_DENSE (default on; =0 turns it off): wide batches of
/// stock Q4_K / Q5_K / Q6_K dense projections take the F16 matrix-core K-quant
/// kernel (F16 activations, F32 accumulation) instead of the Q8_1 tiles.
/// Not exact against the Q8_1 route; quality gated.
bool KqDense() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FN_KQ_DENSE");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}
/// Down experts the routed F16 GEMMs do not decode themselves: the K-quant
/// kernels take them. Which formats those serve is theirs to answer
/// (superroc_kq_routed_supported), not a list kept here.
int RoutedType(const DeviceTensor& t) {
  return static_cast<int>(t.type) | (t.packed16 ? kKqPacked16 : 0);
}

bool UsesRoutedHalf(const DeviceTensor& t) {
  return t.packed16 || t.type == GgmlType::kIQ4_XS;
}

bool RoutedVector(const DeviceTensor& w) {
  return UsesRoutedHalf(w) &&
         qfn_mmq_routed_vec_supported(RoutedType(w), w.cols);
}

bool HasRoutedHalf(const DeviceLayer& l) {
  return UsesRoutedHalf(l.ffn_gate_exps) || UsesRoutedHalf(l.ffn_up_exps) ||
         UsesRoutedHalf(l.ffn_down_exps);
}

bool IsKqDown(GgmlType t) {
  return t != GgmlType::kQ5_1 && t != GgmlType::kQ8_0 &&
         t != GgmlType::kQ4_0_ROCMFP4 && t != GgmlType::kQ4_0_ROCMFP4_FAST &&
         t != GgmlType::kQ5_0_ROCMFP5;
}
/// SUPERROC_FN_Q8_EXPERT_TILES (default on): see Executor::Q8ExpertTiles.
bool Q8ExpertTilesOn() {
  static const bool on = [] {
    const char* v = std::getenv("SUPERROC_FN_Q8_EXPERT_TILES");
    return v == nullptr || v[0] != '0' || v[1] != '\0';
  }();
  return on;
}
/// A stock layer whose gate/up pair runs on the routed F16 GEMMs and whose
/// down experts run on the K-quant kernels.
bool KqDownRoute(const DeviceLayer& l, const Config& c) {
  if (HasRoutedHalf(l)) {
    return KqExperts() && !l.exps_place_high && c.num_experts <= 1024 &&
           RoutedType(l.ffn_gate_exps) == RoutedType(l.ffn_up_exps) &&
           superroc_kq_routed_supported(RoutedType(l.ffn_gate_exps), 128,
                                        c.expert_ff, c.hidden_size) &&
           superroc_kq_routed_supported(RoutedType(l.ffn_down_exps), 128,
                                        c.hidden_size, c.expert_ff);
  }
  return KqExperts() &&
         (l.ffn_gate_exps.type == GgmlType::kQ4_K ||
          l.ffn_gate_exps.type == GgmlType::kQ5_K ||
          (l.ffn_gate_exps.type == GgmlType::kQ8_0 && Q8ExpertTilesOn())) &&
         l.ffn_up_exps.type == l.ffn_gate_exps.type &&
         IsKqDown(l.ffn_down_exps.type) &&
         superroc_kq_routed_supported(RoutedType(l.ffn_down_exps), 64,
                                      c.hidden_size, c.expert_ff) != 0;
}
/// SUPERROC_FN_KQ_DOWN_REG (default on; =0 keeps every K-quant down expert
/// on 128-token tiles): on wide batches an expert of at most 64 rows runs
/// its down projection on the register-weight kernel. The same bits.
bool KqDownReg() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FN_KQ_DOWN_REG");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}
/// SUPERROC_FN_XPERT_FUSE=1: verify batches of 1..3 rows run their FP4
/// routed experts on the two-launch xpert_moe route (gate/up with the Q8_1
/// of its output folded in; down two slots per wave where an expert row is
/// 16 blocks or fewer). Every value equals the grouped FP4 route.
bool RoundOverlap() {
  static const bool on = [] {
    const bool set = LfnEnvExact1("SUPERROC_FN_ROUND_OVERLAP");
    if (set) {
      std::fprintf(stderr,
                   "SUPERROC_FN_ROUND_OVERLAP 1 (verify-row n-gram reads start "
                   "while the chain is drafted)\n");
    }
    return set;
  }();
  return on;
}
bool XpertFuse() {
  static const bool on = [] {
    const bool set = LfnEnvExact1("SUPERROC_FN_XPERT_FUSE");
    if (set) {
      std::fprintf(stderr,
                   "SUPERROC_FN_XPERT_FUSE 1 (small-batch FP4 experts on the "
                   "fused gate/up+quant and paired-slot down kernels)\n");
    }
    return set;
  }();
  return on;
}
/// Rows each wave of the xpert gate/up kernel walks side by side: 1, 2 or 4
/// (default 2, one row group of the default layout). Speed only.
int XpertGuRows() {
  static const int rows = [] {
    const char* v = std::getenv("SUPERROC_FN_XPERT_GU_ROWS");
    if (v != nullptr && (v[0] == '1' || v[0] == '4') && v[1] == '\0')
      return v[0] - '0';
    return 2;
  }();
  return rows;
}
/// The FP4 route takes its read-once grouping from
/// SUPERROC_MOE_ONCE_MIN_ROWS rows (default 4). The xpert route stands in
/// only for the slot walk, so it steps aside when that knob is set.
bool XpertSlotWalkRows(int rows) {
  static const bool knob = std::getenv("SUPERROC_MOE_ONCE_MIN_ROWS") != nullptr;
  return !knob && rows >= 1 && rows < 4;
}
bool FuseMoeCombine() {
  static const bool on = [] {
    const bool set = LfnEnvExact1("SUPERROC_FN_FUSE_MOE_COMBINE");
    if (set) {
      std::fprintf(stderr,
                   "SUPERROC_FN_FUSE_MOE_COMBINE 1 (MoE epilogue folded into "
                   "the following combine)\n");
    }
    return set;
  }();
  return on;
}
/// Decode passes of 1..8 rows on the 2048-wide profile run three pairs of
/// dependent launches as one each: the linear-attention helpers with the state
/// kernel, the mixer's down projection with its activation, and the
/// eight-slot expert epilogue with the combine that follows. Same bytes as the
/// separate launches; SUPERROC_Q4_FUSE_DECODE=0 keeps them separate.
bool FuseDecode() {
  static const bool on = LfnEnvDefaultOn("SUPERROC_Q4_FUSE_DECODE");
  return on;
}
/// SUPERROC_Q4_PACK63: which combines hand the next mixer its packed down.
unsigned PackMode63() {
  static const unsigned mode = [] {
    const char* v = std::getenv("SUPERROC_Q4_PACK63");
    return v && v[0] >= '1' && v[0] <= '3' && !v[1]
               ? static_cast<unsigned>(v[0] - '0')
               : 0U;
  }();
  return mode;
}
/// SUPERROC_FN_HALF_BLOCK (default on): a prompt pass of the 2048-wide
/// profile hands each block's output, and the shared expert's, to the two
/// combines that read them as F16 rows.
bool HalfBlockRows() {
  static const bool on = LfnEnvDefaultOn("SUPERROC_FN_HALF_BLOCK");
  return on;
}
/// The 2048-wide profile's output projections (2048 x 4096, of the linear
/// attention and of the attention) read their input rows as F16 on prompt
/// passes, like the 2560-wide one, instead of requantizing them to 8 bits.
/// SUPERROC_FN_SSM_OUT_HALF=0 keeps the 8-bit rows.
bool SsmOutHalf2048() {
  static const bool on = LfnEnvDefaultOn("SUPERROC_FN_SSM_OUT_HALF");
  return on;
}
/// SUPERROC_FN_PF_SSM_2048=1: on the 2048-wide profile the prompt pass runs
/// the linear-attention qkv|gate projection (8192|4096 rows) and its
/// convolution as one kernel, the route the 2560-wide profile always takes.
/// Same bytes as the separate projections and convolution.
bool PfSsm2048() {
  static const bool on = [] {
    const bool set = LfnEnvExact1("SUPERROC_FN_PF_SSM_2048");
    if (set) {
      std::fprintf(stderr,
                   "SUPERROC_FN_PF_SSM_2048 1 (prompt pass: linear-attention "
                   "projection fused with its convolution)\n");
    }
    return set;
  }();
  return on;
}
/// SUPERROC_FN_PF_QSPLIT_2048=1: on the 2048-wide profile the prompt pass
/// writes the attention query and gate halves from one split projection, as
/// the 2560-wide profile always does. Same bytes as the two-kernel form.
bool PfQSplit2048() {
  static const bool on = [] {
    const bool set = LfnEnvExact1("SUPERROC_FN_PF_QSPLIT_2048");
    if (set) {
      std::fprintf(stderr,
                   "SUPERROC_FN_PF_QSPLIT_2048 1 (prompt pass: attention "
                   "query and gate from one split projection)\n");
    }
    return set;
  }();
  return on;
}
/// SUPERROC_FN_PF_HCMIX_2048 (default on; =0 turns it off): on the 2048-wide
/// profile (mixer rank 256) the prompt pass takes the fused half-precision
/// mixer projections the 2560-wide profile always runs. Not exact against
/// the separate projections; quality gated.
bool PfHcMix2048() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FN_PF_HCMIX_2048");
    // A canonical-cache resume leaves a last pass of 16 to 79 rows, below
    // the 96 rows of the fused mixer, while the cold pass covered the same
    // rows with it: the canonical cache keeps the separate projections.
    return !(e != nullptr && e[0] == '0' && e[1] == '\0') &&
           !::superroc::core::CanonicalCacheOn();
  }();
  return on;
}
/// The wide prompt pass keeps the four-stream residual in BF16 between combines
/// (F32 inside each combine, rounded to nearest even only on store; BF16 keeps
/// the F32 exponent range). Outside the layer loop everything reads F32 rows
/// that hold exactly the BF16 values. Not exact; quality gated.
/// SUPERROC_FN_PF_RES_BF16=0 keeps F32.
bool PfResBf16() {
  // Off with the canonical cache, like the fused mixer route above.
  static const bool on = LfnEnvDefaultOn("SUPERROC_FN_PF_RES_BF16") &&
                         !::superroc::core::CanonicalCacheOn();
  return on;
}
/// The fast BF16 combines skip the F16 norm rows and write one inverse RMS
/// per token and stream; the fused mixer rebuilds those rows. Applies only
/// on that combine path. SUPERROC_FN_PF_INVRMS=0 writes the rows.
bool PfInvRms() {
  static const bool on = LfnEnvDefaultOn("SUPERROC_FN_PF_INVRMS");
  return on;
}
/// The attention-prep fusion answers to either its original name
/// (SUPERROC_FN_PREP_ATTN_SPLIT) or SUPERROC_FN_FUSE_ATTN_PREP; both enable
/// the same bit-identical PrepareAttentionSplit path.
bool PrepAttnSplit() {
  static const bool on = [] {
    const bool named = LfnEnvExact1("SUPERROC_FN_PREP_ATTN_SPLIT");
    const bool alias = LfnEnvExact1("SUPERROC_FN_FUSE_ATTN_PREP");
    const bool set = named || alias;
    if (set) {
      std::fprintf(
          stderr,
          "SUPERROC_FN_FUSE_ATTN_PREP 1 (%s; Q/K/V attention prep in "
          "one launch)\n",
          named ? "SUPERROC_FN_PREP_ATTN_SPLIT" : "SUPERROC_FN_FUSE_ATTN_PREP");
    }
    return set;
  }();
  return on;
}

/// A depth-gated switch: unset (or any other value) = -1, automatic at or
/// above kDepthGateTokens of stored context; "0" = never; "1" = always.
int DepthGateSwitch(const char* name, const char* what) {
  const char* e = std::getenv(name);
  const int mode = e != nullptr && std::strcmp(e, "1") == 0   ? 1
                   : e != nullptr && std::strcmp(e, "0") == 0 ? 0
                                                              : -1;
  if (mode >= 0) {
    std::fprintf(stderr, "%s %d (%s)\n", name, mode, what);
  }
  return mode;
}

/// SUPERROC_FN_DRAFT_COARSE_HEAD=1: a drafter that reads the trunk head ranks
/// its rows by the two-stage head's two-bit copy and rescores the best 64.
/// Unset or 0 keeps the full prefix rows. It needs the two-stage head's copy,
/// and the caller leaves it off when drafts read the sidecar.
bool DraftCoarseHead() {
  static const bool on = LfnEnvExact1("SUPERROC_FN_DRAFT_COARSE_HEAD");
  return on;
}

/// SUPERROC_FN_SELECT_BOUND selects a decode or verify batch (1..4 rows)
/// through the bounded prefilter: int8 block copies bound every score, only
/// the blocks the bounds cannot rule out are rescored exactly, and the marks
/// are the exact selector's, bit for bit.
int SelectBound() {
  static const int mode =
      DepthGateSwitch("SUPERROC_FN_SELECT_BOUND",
                      "decode selection through int8 bounds and an exact "
                      "rescore of the candidates");
  return mode;
}

/// SUPERROC_FN_NARROW_SELECT: how a decode or verify batch behind the token
/// budget selects its blocks. The bits add up; 0 is the older launch list and
/// every value gives the same marks, lists and keys.
///   1  its indexer queries, keys and marks have allocations of their own. In
///      `stage` they share one with the attention's query, key and value rows,
///      and the direct queue orders launches by allocation: every index launch
///      would wait for attention launches whose rows it never reads.
///   2  the launch that marks the selected blocks also writes the lists the
///      attention reads.
///   4  query norm and rotary, key store and block pooling are one launch.
constexpr unsigned kNarrowApart = 1;
constexpr unsigned kNarrowMarkList = 2;
constexpr unsigned kNarrowIndexStep = 4;
unsigned NarrowSelect() {
  static const unsigned bits = [] {
    const char* s = std::getenv("SUPERROC_FN_NARROW_SELECT");
    return s != nullptr && *s >= '0' && *s <= '7' && s[1] == '\0'
               ? static_cast<unsigned>(*s - '0')
               : 7U;
  }();
  return bits;
}

/// SUPERROC_FN_MTP_REUSE_SELECT: a drafter step that continues a chain (one
/// row, after the catch-up or the previous step) reuses the previous
/// drafter row's block selection, plus its newest complete block, instead
/// of scoring every block again. Changes drafts only; replies stay verified.
int MtpReuseSelect() {
  static const int mode =
      DepthGateSwitch("SUPERROC_FN_MTP_REUSE_SELECT",
                      "drafter chain steps reuse the previous drafter "
                      "selection");
  return mode;
}

/// SUPERROC_FN_MTP_TAIL1=1: a short MTP catch-up carries only its final
/// row, so run that one row through the attention output, FFN mix and MoE
/// instead of two (the second row is a discarded padding copy today; see
/// MtpBody). Changes drafts only; replies stay verified.
bool LfnMtpTail1() {
  static const bool on = [] {
    const bool set = LfnEnvExact1("SUPERROC_FN_MTP_TAIL1");
    if (set) {
      std::fprintf(stderr,
                   "SUPERROC_FN_MTP_TAIL1 1 (MTP catch-up tail runs one "
                   "row)\n");
    }
    return set;
  }();
  return on;
}

/// SUPERROC_FN_LAST_ONLY_ROWS: on unless set to 0 (see Executor::Attention).
bool LastOnlyRows() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FN_LAST_ONLY_ROWS");
    const bool off = e != nullptr && std::strcmp(e, "0") == 0;
    if (off) {
      std::fprintf(stderr,
                   "SUPERROC_FN_LAST_ONLY_ROWS 0 (last-only fallback attends "
                   "every row)\n");
    }
    return !off;
  }();
  return on;
}

/// SUPERROC_FN_WMMA_LONG_UNION=1 keeps sparse prefill passes past 262,144
/// tokens on the WMMA tiles (their union list is built in two sweeps of the
/// mask words) instead of the per-row kernel. =2 also runs the long-union
/// tiles below that point (a check: they match the register path bit for
/// bit there). Off by default.
int WmmaLongUnion() {
  static const int mode = [] {
    const char* e = std::getenv("SUPERROC_FN_WMMA_LONG_UNION");
    const int m = e != nullptr && std::strcmp(e, "1") == 0   ? 1
                  : e != nullptr && std::strcmp(e, "2") == 0 ? 2
                                                             : 0;
    if (m != 0) {
      std::fprintf(stderr,
                   "SUPERROC_FN_WMMA_LONG_UNION %d (sparse prefill tiles past "
                   "262,144 tokens%s)\n",
                   m, m == 2 ? "; forced below it too" : "");
    }
    return m;
  }();
  return mode;
}

/// LFN_VERIFY_ATTN_SHARED=1 sends a narrow verify batch (2..8 rows) through
/// the shared-row attention kernel, which reads each K/V tile once for all
/// rows. Off by default: the per-row kernel runs unchanged.
bool LfnVerifyAttnShared() {
  static const bool on = [] {
    const bool set = LfnEnvExact1("LFN_VERIFY_ATTN_SHARED");
    if (set) {
      std::fprintf(stderr,
                   "LFN_VERIFY_ATTN_SHARED 1 (verify attention reads K/V once "
                   "for 2..8 rows)\n");
    }
    return set;
  }();
  return on;
}

void AssignError(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

bool Check(hipError_t err, const char* what, std::string* error_msg) {
  if (err == hipSuccess) {
    return true;
  }
  AssignError(error_msg, std::string(what) + ": " + hipGetErrorString(err));
  return false;
}

// Build two independent branches in the same HIP graph. No execution or host
// wait here. A failed launch still attempts to reconnect the secondary stream
// so EndCapture can discard the incomplete graph on the existing error path.
template<typename Side, typename Main>
bool Fork47(hipStream_t root, hipStream_t side, hipEvent_t ready,
            hipEvent_t done, Side side_work, Main root_work,
            std::string* error_msg) {
  if (!Check(hipEventRecord(ready, root), "PIPE47 fork", error_msg) ||
      !Check(hipStreamWaitEvent(side, ready, 0), "PIPE47 fork wait", error_msg))
    return false;
  const bool ok = side_work() && root_work();
  const bool joined =
      Check(hipEventRecord(done, side), "PIPE47 join", error_msg) &&
      Check(hipStreamWaitEvent(root, done, 0), "PIPE47 join wait", error_msg);
  return ok && joined;
}

/// Allocates `count` elements of T and records the allocation.
template<typename T>
T* Alloc(std::vector<void*>& allocations, std::size_t count,
         std::string* error_msg, std::size_t* allocated_bytes = nullptr) {
  void* p = nullptr;
  const std::size_t bytes = std::max<std::size_t>(1, count) * sizeof(T);
  if (hip::AllocateDevice(&p, bytes) != hipSuccess) {
    AssignError(error_msg,
                "allocation of " + std::to_string(bytes) + " bytes failed");
    allocations.push_back(nullptr);
    return nullptr;
  }
  (void)hipMemset(p, 0, bytes);
  allocations.push_back(p);
  if (allocated_bytes)
    *allocated_bytes += bytes;
  return static_cast<T*>(p);
}

WeightType SmallType(GgmlType type) {
  switch (type) {
    case GgmlType::kBF16:
      return WeightType::kBF16;
    case GgmlType::kF16:
      return WeightType::kF16;
    case GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case GgmlType::kF32:
      return WeightType::kF32;
    // FLASHNEXT: the ROC artifact's ROCmFP4 pair.
    case GgmlType::kQ4_0_ROCMFP4:
      return WeightType::kQ4_0_ROCMFP4;
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      return WeightType::kQ4_0_ROCMFP4_FAST;
    case GgmlType::kQ5_0_ROCMFP5:
      return WeightType::kQ5_0_ROCMFP5;
    default:
      throw std::logic_error("unsupported Flash-Next matrix format");
  }
}

// kVecBatch lives in executor.hpp (the MakePrefillCheckpoint max_tail
// default names it); kPairTailRows is the pair capture's widened tail.

// Whether the serve layer's late prompt checkpoint is on
// (SUPERROC_TAIL_CAPTURE, a token count from 1 to 8192). It is the only user
// of the second checkpoint arena.
bool LateCheckpointEnabled() {
  static const bool enabled = [] {
    const char* text = ::superroc::core::GetEnv("SUPERROC_TAIL_CAPTURE");
    if (text == nullptr || *text == '\0') {
      return false;
    }
    char* end = nullptr;
    const unsigned long long tokens = std::strtoull(text, &end, 10);
    return end != text && *end == '\0' && tokens != 0 && tokens <= 8192;
  }();
  return enabled;
}
// Qwen4 Q4_K_M dense projections: K-quant rows read by the vendored mmvq
// (narrow batches) and mmq (wide) kernels.
bool IsDenseKQuant(GgmlType t) {
  return t == GgmlType::kQ4_K || t == GgmlType::kQ5_K || t == GgmlType::kQ6_K;
}

bool IsFp4(GgmlType t) {
  return t == GgmlType::kQ4_0_ROCMFP4 || t == GgmlType::kQ4_0_ROCMFP4_FAST;
}
// Expert matrices in blocks with one scale for 32 weights: 4 or 5 bits a
// weight, the same tiles and the same routes.
bool IsFastExpert(GgmlType t) {
  return t == GgmlType::kQ4_0_ROCMFP4_FAST || t == GgmlType::kQ5_0_ROCMFP5;
}
bool IsFastExpert(WeightType t) {
  return t == WeightType::kQ4_0_ROCMFP4_FAST || t == WeightType::kQ5_0_ROCMFP5;
}
// Both place tables, high stacks ROCmFP5, low stacks FAST, every routed
// tensor in groups of two rows, and the three high+low expert counts equal.
bool TwoLevels(const DeviceLayer& l) {
  if (l.exps_place_high == nullptr || l.exps_place_low == nullptr) {
    return false;
  }
  const auto high = GgmlType::kQ5_0_ROCMFP5;
  const auto low = GgmlType::kQ4_0_ROCMFP4_FAST;
  if (l.ffn_gate_exps.type != high || l.ffn_up_exps.type != high ||
      l.ffn_down_exps.type != high || l.ffn_gate_low.type != low ||
      l.ffn_up_low.type != low || l.ffn_down_low.type != low) {
    return false;
  }
  if (l.ffn_gate_exps.row_group != 2 || l.ffn_up_exps.row_group != 2 ||
      l.ffn_down_exps.row_group != 2 || l.ffn_gate_low.row_group != 2 ||
      l.ffn_up_low.row_group != 2 || l.ffn_down_low.row_group != 2) {
    return false;
  }
  const std::uint32_t gate = l.ffn_gate_exps.experts + l.ffn_gate_low.experts;
  const std::uint32_t up = l.ffn_up_exps.experts + l.ffn_up_low.experts;
  const std::uint32_t down = l.ffn_down_exps.experts + l.ffn_down_low.experts;
  return gate == up && gate == down && l.ffn_gate_exps.experts > 0 &&
         l.ffn_gate_low.experts > 0;
}
// One gate/up and one down launch across both levels;
// SUPERROC_TWO_LEVEL_FUSED=0 keeps the four launches. Read once: captured
// graphs bake the choice.
int TwoLevelFused() {
  static const int fused = LfnEnvDefaultOn("SUPERROC_TWO_LEVEL_FUSED") ? 1 : 0;
  return fused;
}
bool ExpertsCovered(const DeviceLayer& l, const Config& c) {
  return l.ffn_gate_exps.experts == c.num_experts ||
         (TwoLevels(l) &&
          l.ffn_gate_exps.experts + l.ffn_gate_low.experts == c.num_experts);
}
bool PlaceTablesDisagree(const DeviceLayer& l) {
  return (l.exps_place_high != nullptr || l.exps_place_low != nullptr) &&
         !TwoLevels(l);
}
// Keep prompt arithmetic independent of chunk width. A scoped, per-thread
// policy also lets the output head retain its existing logits-row arithmetic.
// Joined short prompts must not switch to wide HC injection or wide
// mixer projections merely because their combined length crosses 96.
thread_local bool compact_prompt_group = false;
thread_local bool prefill_phase = false;
struct PrefillPhase {
  bool previous;
  explicit PrefillPhase(bool enabled) : previous(prefill_phase) {
    prefill_phase = enabled;
  }
  ~PrefillPhase() { prefill_phase = previous; }
};
// a wide copy verify (a speculative batch wider than kVecBatch, only
// possible when SUPERROC_FN_COPY_VERIFY_ROWS widened max_speculative) may take
// the prefill-style wide expert route too. Unset, max_speculative stays at 8
// and this phase is never entered, so today's 8-row path is untouched.
thread_local bool copy_verify_phase = false;
struct CopyVerifyPhase {
  bool previous;
  explicit CopyVerifyPhase(bool enabled) : previous(copy_verify_phase) {
    copy_verify_phase = enabled;
  }
  ~CopyVerifyPhase() { copy_verify_phase = previous; }
};
bool MatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > kVecBatch;
}
// The fewest rows of a pass that go to the matrix unit. Its tiles hold 16 rows;
// a pass that fills only a part of one still takes a third less time than the
// float kernels (12 rows of Flash-Next: 76 ms against 113).
constexpr std::uint32_t kTileRows = 2;
// Prefill batches from here on take the wide routes: F16 activations, fused
// projections, the block-mixed tile map. Below it a batch has too few rows per
// weight read for them to pay. kWidePrefillRows lives in route_plan.hpp.
bool ExpertMatrixRows(std::uint32_t rows) {
  return prefill_phase || copy_verify_phase || rows > 4 * kVecBatch;
}

/// Whether mmq's Q8_1 rows of width k carry no padding, so a producer's
/// contiguous element order is the layout.
bool UnpaddedQ8(std::uint32_t k) {
  return k % 32 == 0 &&
         qfn_mmq_q8_1_bytes(1, static_cast<int>(k)) == k / 32 * 36;
}

/// Key-tile splits per row of a narrow attention batch (decode at depth).
constexpr std::uint32_t kAttnSplits = 8;
/// Wide dense Q8_0 projections take the F16 WMMA GEMM (F16 activation
/// rows, weights dequantized as they are staged, no per-block scaling) when
/// its 256-row tiles fill the device and the K sweep is short enough that
/// the F16 rows stay cache-resident: measured per shape at 2048 tokens
/// (W8A8 -> F16 ms): 16384x2560 5.7 -> 4.6, 13312x2560 4.3 -> 3.9,
/// 10240x320 1.02 -> 0.79, 2560x2560 0.81 -> 0.74, 2560x640 0.24 -> 0.21;
/// against 2560x6144 1.8 -> 2.1+, 640x2560 0.19 -> 0.23 and 320x10240
/// 0.40 -> 1.3, which keep the int8 route.
constexpr std::uint32_t kDenseF16MinRows = 2048;
constexpr std::uint32_t kDenseF16MaxCols = 2560;

/// Token rows per routed F16 expert GEMM tile: the narrow tile for batches
/// whose buckets pad to one or two 16-row tiles, the wide one when the
/// mean bucket fills most of it (the weight dequantization is per tile).
/// kRoutedTileRowsNarrow and kRoutedTileRowsWide live in route_plan.hpp.

// Keep the mapped gate/up result in expert order until down writes it.
bool CompactMiddle(const Config& c) {
  static const bool enabled = [] {
    const char* e = std::getenv("SUPERROC_Q4_COMPACT_MIDDLE");
    return e && e[0] == '1' && !e[1];
  }();
  return enabled && c.hidden_size == 2048 && c.expert_ff == 512;
}

unsigned Pp98Mode(bool pair) {
  return RoutePlanPp98Mode(pair);
}

// FLASHNEXT: S8 -- superroc_fp4's W8A8 activation tile is 16 tokens x 32
// k-elements (576 bytes: two 16x16 int8 halves + 16 fp32 scales). Must match
// `kActTileBytes` in src/core/rocm_fp4/superroc_fp4_wmma.hip, which is not
// exported.
constexpr std::size_t kFp4ActTileBytes = 576;
/// Tokens per group before the grouping kernel splits it into a sub-group.
/// Keeps the grouped GEMM's grid dense without exploding the tile prefix.
constexpr std::uint32_t kFp4GroupCap = 256;

/// Upper bound on the grouped GEMM's 16-token activation tiles: every group
/// contributes ceil(cnt/16) and the split adds at most one sub-group per
/// expert beyond slots/group_cap.
std::size_t Fp4TileCapacity(std::size_t slots, const Config& c,
                            std::uint32_t group_cap) {
  return slots / 16 + slots / group_cap + c.num_experts + 2;
}

/// Bytes of superroc_fp4 Q8 tile staging for `tiles` token tiles of width `k`.
std::size_t Fp4Q8Bytes(std::size_t tiles, std::size_t k) {
  return std::max<std::size_t>(1, tiles) * std::max<std::size_t>(1, k / 32) *
         kFp4ActTileBytes;
}

std::uint32_t IndexerCapacity(const Config& c, std::uint32_t batch,
                              std::uint32_t context) {
  return static_cast<std::uint32_t>(std::bit_ceil(std::min<std::uint64_t>(
      context, std::uint64_t{c.indexer_top_k} + batch)));
}

void PopulateSnapshotPrefix(std::uint8_t* data, std::uint64_t bytes,
                            std::uint64_t worker_limit = 4) {
  const long page = sysconf(_SC_PAGESIZE);
  if (page <= 0)
    return;
  const auto address = reinterpret_cast<std::uintptr_t>(data);
  const auto skip = (page - address % page) % page;
  if (bytes <= skip)
    return;
  const auto length = (bytes - skip) / page * page;
  if (length == 0)
    return;
  // Populate before huge-page advice to avoid synchronous UMA compaction on
  // first touch. Borrowed checkpoints prepare host pages only when exported.
  const auto workers = std::max<std::uint64_t>(
      1, std::min<std::uint64_t>(worker_limit, length / (32ULL << 20)));
  const auto pages = length / page;
  {
    std::vector<std::jthread> faults;
    for (std::uint64_t worker = 1; worker < workers; ++worker) {
      const auto begin = pages * worker / workers * page;
      const auto end = pages * (worker + 1) / workers * page;
      faults.emplace_back([=] {
        (void)madvise(data + skip + begin, end - begin, MADV_POPULATE_WRITE);
      });
    }
    (void)madvise(data + skip, pages / workers * page, MADV_POPULATE_WRITE);
  }
  (void)madvise(data + skip, length, MADV_HUGEPAGE);
}

}  // namespace

namespace {
constexpr std::uint64_t kSnapshotReuseBytes = 8ULL << 20;
// Device memory kept free beyond the executor's own lazy scratch, for the
// runtime and driver. Snapshot storage never grows into it.
constexpr std::uint64_t kSnapshotDeviceSlackBytes = 512ULL << 20;

/// Snapshot storage would leave too little device memory. Callers keep the
/// checkpoint in its host payload instead; the request continues.
class SnapshotDeviceExhausted : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
}  // namespace
// Legacy hipFree synchronizes unrelated inference streams. Pool allocations
// have stream-ordered release, so evicting a checkpoint cannot stall a peer.
// Every transfer finishes before dropping its last storage reference.
class SnapshotAllocator
    : public std::enable_shared_from_this<SnapshotAllocator> {
public:
  // Every capture freezes the same mutable state size. Keep this many released
  // blocks of it committed for the next captures: ROCm commits pool pages on
  // each allocation (about 25 GB/s here), and an allocation also stalls other
  // HIP calls, so a background refill would land in a peer's decode instead.
  static constexpr std::size_t kSpareBlocks = 2;

  /// `reserve` is the device memory every commit leaves free.
  explicit SnapshotAllocator(std::uint64_t reserve) : reserve_(reserve) {
    hipMemPoolProps properties{};
    properties.allocType = hipMemAllocationTypePinned;
    properties.handleTypes = hipMemHandleTypeNone;
    properties.location.type = hipMemLocationTypeDevice;
    CheckStatus(hipGetDevice(&properties.location.id), "snapshot pool device");
    CheckStatus(hipMemPoolCreate(&pool_, &properties), "snapshot pool");
    const auto created =
        hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
    if (created != hipSuccess) {
      (void)hipMemPoolDestroy(pool_);
      CheckStatus(created, "snapshot allocator stream");
    }
  }
  ~SnapshotAllocator() {
    for (void* spare : spares_)
      (void)hipFree(spare);
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
    for (hipStream_t stream : free_streams_)
      (void)hipStreamDestroy(stream);
    (void)hipMemPoolDestroy(pool_);
  }
  std::shared_ptr<void> Allocate(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    return Own(Commit(bytes), bytes);
  }
  /// Allocates the recurring mutable-state size, from a released block when
  /// one is kept.
  std::shared_ptr<void> AllocateSpare(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    if (spare_bytes_ != bytes) {
      for (void* spare : spares_)
        (void)hipFree(spare);
      spares_.clear();
      spare_bytes_ = bytes;
    }
    if (spares_.empty())
      return Own(Commit(bytes), bytes);
    void* data = spares_.back();
    spares_.pop_back();
    return Own(data, bytes);
  }
  /// Bytes the spare blocks may hold, for scratch accounting.
  [[nodiscard]] static std::uint64_t SpareBytes(std::uint64_t block) {
    return kSpareBlocks * block;
  }
  /// Whether committing `bytes` keeps the reserve free. The snapshot budget
  /// counts host payloads, but on an APU the device limit can be lower than
  /// host RAM. ROCm 7.2's VM pool corrupts its heap when a page commit
  /// fails, so storage is never requested beyond the device headroom.
  [[nodiscard]] bool Fits(std::uint64_t bytes) const {
    std::size_t free = 0;
    std::size_t total = 0;
    if (hipMemGetInfo(&free, &total) != hipSuccess)
      return false;
    return free >= bytes && free - bytes >= reserve_;
  }
  /// A transfer on a stream of its own, reused across transfers: creating a
  /// stream can stall for milliseconds, and a shared stream would make a
  /// capture wait for a peer's bulk materialization.
  [[nodiscard]] std::unique_ptr<superroc::hip::SnapshotTransfer> Transfer() {
    hipStream_t stream = nullptr;
    {
      std::lock_guard lock(streams_mutex_);
      if (!free_streams_.empty()) {
        stream = free_streams_.back();
        free_streams_.pop_back();
      }
    }
    if (stream == nullptr)
      CheckStatus(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
                  "snapshot transfer stream");
    return std::make_unique<superroc::hip::SnapshotTransfer>(
        stream, [owner = shared_from_this()](hipStream_t done) {
          std::lock_guard lock(owner->streams_mutex_);
          owner->free_streams_.push_back(done);
        });
  }

private:
  static void CheckStatus(hipError_t error, const char* operation) {
    if (error != hipSuccess)
      throw std::runtime_error(std::string(operation) + ": " +
                               hipGetErrorString(error));
  }
  void* Commit(std::uint64_t bytes) {
    if (!Fits(bytes))
      throw SnapshotDeviceExhausted("snapshot storage exceeds device headroom");
    void* data = nullptr;
    CheckStatus(hipMallocFromPoolAsync(&data, bytes, pool_, stream_),
                "snapshot allocate");
    const auto ready = hipStreamSynchronize(stream_);
    if (ready != hipSuccess) {
      (void)hipFree(data);
      (void)hipStreamSynchronize(stream_);
      CheckStatus(ready, "snapshot allocation ready");
    }
    return data;
  }
  std::shared_ptr<void> Own(void* data, std::uint64_t bytes) {
    return {data, [owner = shared_from_this(), bytes](void* pointer) {
              owner->Release(pointer, bytes);
            }};
  }
  void Release(void* pointer, std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    if (bytes == spare_bytes_ && spares_.size() < kSpareBlocks) {
      spares_.push_back(pointer);
      return;
    }
    // In ROCm, hipFree recognizes pool allocations and bypasses SyncAllStreams.
    // Unlike hipFreeAsync, it also permits a peer blocking-stream capture.
    (void)hipFree(pointer);
    // Keep physical memory bounded by retained checkpoints and the spares,
    // including when their source session has already been destroyed.
    (void)hipStreamSynchronize(stream_);
  }
  std::uint64_t reserve_;
  std::mutex mutex_;
  std::vector<void*> spares_;
  std::uint64_t spare_bytes_{0};
  hipStream_t stream_{nullptr};
  std::mutex streams_mutex_;
  std::vector<hipStream_t> free_streams_;
  hipMemPool_t pool_{nullptr};
};

std::shared_ptr<SnapshotAllocator> Executor::GetSnapshotAllocator() const {
  std::call_once(snapshot_allocator_once_, [&] {
    // Admission reserved the lazy scratch; snapshots must not consume it.
    snapshot_allocator_ = std::make_shared<SnapshotAllocator>(
        DeferredScratchBytes() + kSnapshotDeviceSlackBytes);
  });
  return snapshot_allocator_;
}

// Provenance describes rows actually copied by a restore, rather than token
// equality: different prefill shapes can produce different KV for the same
// tokens. A branch shares its parent's rows only below its restored frontier.
// These nodes retain metadata alone, never snapshot payloads or device storage.
struct SnapshotLineage {
  using Rows = std::array<std::uint32_t, 4>;
  std::shared_ptr<const SnapshotLineage> parent;
  Rows prefix{};
  std::size_t depth = 0;
  explicit SnapshotLineage(
      std::shared_ptr<const SnapshotLineage> source = nullptr, Rows rows = {})
      : parent(std::move(source)),
        prefix(rows),
        depth(parent ? parent->depth + 1 : 0) {}

  static Rows Common(std::shared_ptr<const SnapshotLineage> left,
                     std::shared_ptr<const SnapshotLineage> right,
                     Rows bounds) {
    const auto ascend = [&](auto& node) {
      for (std::size_t i = 0; i < bounds.size(); ++i)
        bounds[i] = std::min(bounds[i], node->prefix[i]);
      node = node->parent;
    };
    if (!left || !right)
      return {};
    while (left->depth > right->depth)
      ascend(left);
    while (right->depth > left->depth)
      ascend(right);
    while (left != right) {
      if (!left->parent || !right->parent)
        return {};
      ascend(left);
      ascend(right);
    }
    return bounds;
  }
};

struct SnapshotBlock {
  SnapshotBlock(const std::shared_ptr<SnapshotAllocator>& allocator,
                std::uint64_t bytes)
      : storage(allocator->Allocate(bytes)), capacity(bytes) {}
  std::shared_ptr<void> storage;
  std::uint64_t capacity;
  std::atomic<std::uint32_t> chunks{0};
  std::uint64_t used = 0;
};
struct SnapshotChunk {
  std::shared_ptr<SnapshotBlock> block;
  std::uint8_t* device;
  ~SnapshotChunk() { --block->chunks; }
};
struct SnapshotRegistry {
  explicit SnapshotRegistry(std::shared_ptr<SnapshotAllocator> allocator)
      : allocator(std::move(allocator)) {}
  std::shared_ptr<SnapshotAllocator> allocator;
  std::mutex mutex;
  std::vector<std::weak_ptr<SnapshotState>> pending;
  std::vector<std::weak_ptr<SnapshotBlock>> reserve;
  std::exception_ptr failure;
  void Preserve(std::uint32_t position, std::uint32_t mtp_position,
                std::uint32_t blocks, std::uint32_t mtp_blocks);
};

void SnapshotState::Preserve(std::uint32_t position, std::uint32_t mtp_position,
                             std::uint32_t blocks, std::uint32_t mtp_blocks,
                             bool detach) const {
  std::unique_ptr<superroc::hip::SnapshotTransfer> transfer;
  for (auto& region : regions_) {
    auto rows = region.draft ? mtp_position : position;
    if (region.pooled)
      rows = region.draft ? mtp_blocks : blocks;
    const auto keep = std::uint64_t{rows} * region.row_bytes;
    if (keep < region.pending_bytes) {
      if (!transfer)
        transfer = registry_->allocator->Transfer();
      transfer->Copy(region.host + keep,
                     static_cast<const std::uint8_t*>(region.device) + keep,
                     region.pending_bytes - keep);
      region.pending_bytes = keep;
    }
    if (detach)
      region.live_bytes = std::min(region.live_bytes, keep);
  }
}

void SnapshotState::Materialize() const {
  std::lock_guard lock(registry_->mutex);
  if (registry_->failure)
    std::rethrow_exception(registry_->failure);
  MaterializeLocked();
}

void SnapshotState::MaterializeLocked() const {
  const auto transfer = registry_->allocator->Transfer();
  for (const auto& region : regions_) {
    PopulateSnapshotPrefix(region.host, region.bytes);
    for (const auto& saved : region.saved)
      transfer->Enqueue(region.host + saved.offset, saved.chunk->device,
                        saved.bytes);
  }
  transfer->Finish();
  Preserve(0, 0, 0, 0, false);
  if (mutable_storage_) {
    PopulateSnapshotPrefix(payload_ + mutable_offset_, mutable_bytes_);
    transfer->Copy(payload_ + mutable_offset_, mutable_device_, mutable_bytes_);
    mutable_storage_.reset();
  }
  if (extra_storage_) {
    for (const auto& extra : extras_)
      transfer->Enqueue(payload_ + extra.offset, extra.device, extra.bytes);
    transfer->Finish();
    extras_.clear();
    extra_storage_.reset();
  }
  for (auto& region : regions_)
    region.saved.clear();
}

std::uint64_t SnapshotState::DeviceBytes() const {
  std::lock_guard lock(registry_->mutex);
  std::uint64_t bytes = (mutable_storage_ ? mutable_bytes_ : 0) +
                        (extra_storage_ ? extra_bytes_ : 0);
  std::vector<const SnapshotBlock*> blocks;
  for (const auto& region : regions_)
    for (const auto& saved : region.saved) {
      const auto* block = saved.chunk->block.get();
      if (std::find(blocks.begin(), blocks.end(), block) == blocks.end()) {
        blocks.push_back(block);
        bytes += block->capacity;
      }
    }
  return bytes;
}

void SnapshotRegistry::Preserve(std::uint32_t position,
                                std::uint32_t mtp_position,
                                std::uint32_t blocks,
                                std::uint32_t mtp_blocks) {
  struct Group {
    void* device;
    std::uint64_t keep;
    std::uint64_t end;
    std::vector<std::pair<SnapshotState::Region*, std::size_t>> regions;
  };
  std::vector<std::shared_ptr<SnapshotState>> snapshots;
  std::vector<Group> groups;
  std::vector<std::shared_ptr<SnapshotBlock>> available;
  // Only overwritten rows need backing storage. Appending borrows K/V in
  // place and does not allocate another context's worth of device pages.
  for (auto it = reserve.begin(); it != reserve.end();) {
    if (auto block = it->lock()) {
      if (block->chunks == 0)
        block->used = 0;
      if (block->used < block->capacity &&
          block->capacity - block->used <= kSnapshotReuseBytes)
        available.push_back(std::move(block));
      ++it;
    } else {
      it = reserve.erase(it);
    }
  }
  for (auto it = pending.begin(); it != pending.end();) {
    if (auto snapshot = it->lock()) {
      for (auto& region : snapshot->regions_) {
        auto rows = region.draft ? mtp_position : position;
        if (region.pooled)
          rows = region.draft ? mtp_blocks : blocks;
        const auto keep = std::uint64_t{rows} * region.row_bytes;
        if (keep < region.pending_bytes) {
          auto group = std::find_if(
              groups.begin(), groups.end(),
              [&](const auto& entry) { return entry.device == region.device; });
          if (group == groups.end()) {
            groups.push_back({region.device,
                              keep,
                              region.pending_bytes,
                              {{&region, snapshots.size()}}});
          } else {
            group->end = std::max(group->end, region.pending_bytes);
            group->regions.emplace_back(&region, snapshots.size());
          }
        }
      }
      snapshots.push_back(std::move(snapshot));
      ++it;
    } else {
      it = pending.erase(it);
    }
  }
  struct Copy {
    void* device;
    std::uint64_t begin;
    std::uint64_t end;
    std::vector<SnapshotState::Region*> regions;
    std::vector<std::size_t> owners;
  };
  std::vector<Copy> copies;
  for (const auto& group : groups) {
    std::vector<std::uint64_t> ends{group.keep};
    for (const auto& [region, owner] : group.regions) {
      (void)owner;
      ends.push_back(region->pending_bytes);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    for (std::size_t index = 1; index < ends.size(); ++index) {
      Copy copy{group.device, ends[index - 1], ends[index], {}, {}};
      for (const auto& [region, owner] : group.regions)
        if (region->pending_bytes >= copy.end) {
          copy.regions.push_back(region);
          copy.owners.push_back(owner);
        }
      copies.push_back(std::move(copy));
    }
  }
  // Pack rows with the same consumers together across layers. Each consumer
  // set gets one allocation, so protecting a deep prefix avoids dozens of
  // small allocations. A short checkpoint retains only its own rows and at
  // most bounded slack from a reused block belonging to other consumers.
  std::stable_sort(copies.begin(), copies.end(),
                   [](const auto& left, const auto& right) {
                     return left.owners < right.owners;
                   });
  std::uint64_t capacity = 0;
  for (const auto& block : available)
    capacity += block->capacity - block->used;
  // Allocate before enqueuing any copy or changing a checkpoint. Allocation
  // failure then leaves the source and every retained checkpoint intact.
  std::vector<std::uint64_t> commits;
  std::uint64_t needed = 0;
  for (std::size_t first = 0; first < copies.size();) {
    auto last = first;
    std::uint64_t bytes = 0;
    while (last < copies.size() &&
           copies[last].owners == copies[first].owners) {
      bytes += copies[last].end - copies[last].begin;
      ++last;
    }
    const auto reused = std::min(capacity, bytes);
    capacity -= reused;
    bytes -= reused;
    if (bytes != 0) {
      commits.push_back(bytes);
      needed += bytes;
    }
    first = last;
  }
  bool device = needed == 0 || allocator->Fits(needed);
  if (device) {
    try {
      for (const auto bytes : commits) {
        auto block = std::make_shared<SnapshotBlock>(allocator, bytes);
        reserve.push_back(block);
        available.push_back(std::move(block));
      }
    } catch (const SnapshotDeviceExhausted&) {
      device = false;
    }
  }
  if (!device) {
    // No device room for the overwritten rows: move each affected checkpoint
    // into its host payload, which the snapshot budget already charges. This
    // also releases the device copies it held from earlier rewinds.
    std::vector<bool> affected(snapshots.size());
    for (const auto& copy : copies)
      for (const auto owner : copy.owners)
        affected[owner] = true;
    for (std::size_t index = 0; index < snapshots.size(); ++index)
      if (affected[index])
        snapshots[index]->MaterializeLocked();
    copies.clear();
    available.clear();
  }
  std::size_t block_index = 0;
  std::unique_ptr<superroc::hip::SnapshotTransfer> transfer;
  for (auto& copy : copies) {
    for (auto begin = copy.begin; begin < copy.end;) {
      if (block_index < available.size() &&
          available[block_index]->used == available[block_index]->capacity)
        ++block_index;
      if (block_index >= available.size())
        throw std::logic_error(
            "snapshot protection exceeded allocated storage");
      auto& used = available[block_index]->used;
      const auto bytes =
          std::min(available[block_index]->capacity - used, copy.end - begin);
      auto chunk = std::make_shared<SnapshotChunk>();
      chunk->block = available[block_index];
      ++chunk->block->chunks;
      chunk->device =
          static_cast<std::uint8_t*>(chunk->block->storage.get()) + used;
      if (!transfer)
        transfer = allocator->Transfer();
      transfer->Enqueue(chunk->device,
                        static_cast<const std::uint8_t*>(copy.device) + begin,
                        bytes, hipMemcpyDeviceToDevice);
      for (auto* region : copy.regions)
        region->saved.push_back({begin, bytes, chunk});
      used += bytes;
      begin += bytes;
    }
  }
  if (transfer)
    transfer->Finish();
  for (const auto& snapshot : snapshots) {
    for (auto& region : snapshot->regions_) {
      auto rows = region.draft ? mtp_position : position;
      if (region.pooled)
        rows = region.draft ? mtp_blocks : blocks;
      const auto keep = std::uint64_t{rows} * region.row_bytes;
      region.pending_bytes = std::min(region.pending_bytes, keep);
      region.live_bytes = std::min(region.live_bytes, keep);
    }
  }
}

void Session::PreserveSnapshots(std::uint32_t position,
                                std::uint32_t mtp_position) const {
  if (!snapshots_ || (position >= snapshot_position_ &&
                      mtp_position >= snapshot_mtp_position_))
    return;
  std::lock_guard lock(snapshots_->mutex);
  if (snapshots_->failure)
    std::rethrow_exception(snapshots_->failure);
  const auto ratio = owner_->config().compress_ratio;
  snapshots_->Preserve(position, mtp_position,
                       ratio ? std::min(blocks_, position / ratio) : 0,
                       ratio ? std::min(mtp_.blocks, mtp_position / ratio) : 0);
  snapshot_position_ = std::min(snapshot_position_, position);
  snapshot_mtp_position_ = std::min(snapshot_mtp_position_, mtp_position);
}

Session::~Session() {
  try {
    PreserveSnapshots(0, 0);
  } catch (...) {
    // The backing device may be lost. Leave retained checkpoints readable as
    // failures instead of allowing a later reader to touch freed allocations.
    std::lock_guard lock(snapshots_->mutex);
    snapshots_->failure = std::current_exception();
  }
  TrimRollback(0);
  graphs_.clear();
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

void Session::RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                                  hipStream_t stream) {
  layout.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.RestoreLayout(layout, stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt,
    std::shared_ptr<qwen::vision::Encoder> encoder, hipStream_t stream) {
  if (prompt)
    prompt->rope.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.Configure(std::move(prompt), std::move(encoder), stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  cancelled_ = false;
  is_cancelled_ = std::move(check);
  vision_input_.SetCancellationCheck(is_cancelled_);
}

bool Session::CheckCancellation(std::string* error) const {
  try {
    cancelled_ = cancelled_ || (is_cancelled_ && is_cancelled_());
  } catch (...) {
    cancelled_ = true;
  }
  if (cancelled_) {
    AssignError(error, "generation cancelled");
    return false;
  }
  return true;
}

std::size_t Session::AllocatedBytes() const noexcept {
  return allocated_bytes_ + rollback_bytes_ + vision_input_.Bytes();
}

PrefillCheckpoint::~PrefillCheckpoint() {
  if (!state)
    return;
  source->snapshot_position_ =
      std::max(source->snapshot_position_, state->snapshot_position_);
  source->snapshot_mtp_position_ =
      std::max(source->snapshot_mtp_position_, state->snapshot_mtp_position_);
  // The view owns no cache allocations. Its borrowed rows belong to source.
  state->snapshots_.reset();
}

std::unique_ptr<PrefillCheckpoint> Executor::MakePrefillCheckpoint(
    Session& source, std::span<const std::int32_t> tokens, std::uint32_t prefix,
    std::string* error_msg, std::uint32_t max_tail) const {
  if (source.owner_ != this || prefix == 0 || prefix > tokens.size() ||
      tokens.size() - prefix > max_tail ||
      !source.VisionLayout().images.empty()) {
    AssignError(error_msg, "prefill checkpoint must be in the text tail");
    return nullptr;
  }
  // A widened tail marks the pair's earlier P view; it
  // freezes into the second arena so the default-tail S view keeps slot 0.
  return MakeCheckpointView(
      source, tokens, prefix,
      max_tail != kVecBatch ? checkpoint_storage_[1] : checkpoint_storage_[0]);
}

std::unique_ptr<PrefillCheckpoint> Executor::MakeGridCheckpoint(
    Session& source, std::span<const std::int32_t> tokens, std::uint32_t prefix,
    std::uint32_t index, std::string* error_msg) const {
  if (source.owner_ != this || index >= kMaxGridViews || prefix == 0 ||
      prefix >= tokens.size() || prefix % kGridViewRows != 0 ||
      tokens.size() < kMinGridPassRows || !source.mtp_enabled_ ||
      !source.VisionLayout().images.empty()) {
    AssignError(error_msg, "unsupported grid checkpoint row");
    return nullptr;
  }
  return MakeCheckpointView(source, tokens, prefix,
                            checkpoint_storage_[2 + index]);
}

std::unique_ptr<PrefillCheckpoint> Executor::MakeCheckpointView(
    Session& source, std::span<const std::int32_t> tokens, std::uint32_t prefix,
    std::shared_ptr<void>& arena) const {
  const auto& c = config();
  auto checkpoint = std::make_unique<PrefillCheckpoint>();
  checkpoint->source = &source;
  checkpoint->tokens = prefix;
  checkpoint->hidden_rows =
      source.mtp_enabled_ ? std::min(prefix, options_.max_speculative) : 0;
  checkpoint->logits.resize(c.vocab_size);
  checkpoint->state.reset(new Session);
  auto& view = *checkpoint->state;
  view.owner_ = this;
  view.max_context_ = source.max_context_;
  view.index_capacity_ = source.index_capacity_;
  view.position_ = source.position_ + prefix;
  view.mtp_enabled_ = source.mtp_enabled_;
  view.attention_ = source.attention_;
  view.linear_.resize(source.linear_.size());
  view.blocks_ = c.compress_ratio > 0 && view.position_ > c.indexer_top_k
                     ? view.position_ / c.compress_ratio
                     : source.blocks_;
  view.mtp_ = source.mtp_;
  if (source.mtp_enabled_) {
    view.mtp_.position = view.position_ - 1;
    view.mtp_.blocks = view.mtp_.position > c.indexer_top_k
                           ? view.mtp_.position / c.compress_ratio
                           : source.mtp_.blocks;
    if (prefix > 1)
      view.mtp_.residual_valid = false;
  }
  view.ngram_ = source.ngram_;
  std::vector<std::uint32_t> rows(std::size_t{prefix} * c.ple_heads);
  if (c.ple_layer >= 0)
    HashNgramRows(c, view.ngram_, tokens.first(prefix), rows);
  if (!source.snapshots_)
    source.snapshots_ =
        std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
  if (!source.snapshot_lineage_)
    source.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
  view.snapshots_ = source.snapshots_;
  view.snapshot_lineage_ = source.snapshot_lineage_;
  const auto conv = std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const auto recurrent =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  std::size_t floats =
      has_mtp() ? std::size_t{options_.max_speculative} * c.HcDim() : 0;
  for (const auto& linear : source.linear_)
    if (linear.state)
      floats += conv + recurrent;
  if (c.ple_layer >= 0)
    floats += std::size_t{c.PleConvHistory()} * c.HcDim();
  if (!arena) {
    // Forward scratch is shared by the executor. The checkpoint is frozen
    // into private snapshot storage before another session can reuse it.
    arena = source.snapshots_->allocator->Allocate(floats * sizeof(float));
  }
  auto* storage = static_cast<float*>(arena.get());
  for (std::size_t il = 0; il < source.linear_.size(); ++il) {
    if (!source.linear_[il].state)
      continue;
    view.linear_[il].conv_state = storage;
    storage += conv;
    view.linear_[il].state = storage;
    storage += recurrent;
  }
  if (c.ple_layer >= 0) {
    view.ple_history_ = storage;
    storage += std::size_t{c.PleConvHistory()} * c.HcDim();
  }
  if (source.mtp_enabled_)
    view.mtp_.target_hidden = storage;
  return checkpoint;
}

void Session::TrimRollback(std::uint32_t depth) noexcept {
  if (depth >= rollback_depth_)
    return;
  // Keep graphs whose rows still exist. Deeper verifier graphs capture
  // discarded pointers; ordinary decode and MTP graphs do not.
  for (auto it = graphs_.begin(); it != graphs_.end();) {
    if ((it->first & (std::uint64_t{1} << 32)) != 0 &&
        (it->first & (std::uint64_t{1} << 40)) == 0 &&
        (it->first & 0xFFFFU) > depth + 1) {
      it = graphs_.erase(it);
    } else {
      ++it;
    }
  }
  if (depth == 0) {
    // Row 0 holds the second state buffers. Every caller overwrites the live
    // state right after (Reset, RestoreSnapshot) or destroys the session, so
    // each layer only returns to its own allocation, without a copy, and the
    // graphs recorded for either assignment that read row 0 go.
    for (auto it = graphs_.begin(); it != graphs_.end();) {
      if ((it->first & kStateSwappedKey) != 0 ||
          ((it->first & (std::uint64_t{1} << 32)) != 0 &&
           (it->first & (std::uint64_t{1} << 40)) == 0)) {
        it = graphs_.erase(it);
      } else {
        ++it;
      }
    }
    for (auto& layer : linear_) {
      if (state_swapped_)
        std::swap(layer.state, layer.state_next);
      layer.state_next = nullptr;
    }
    state_swapped_ = false;
  }
  for (auto row = depth; row < rollback_depth_; ++row) {
    (void)hipFree(rollback_allocations_[row]);
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_allocations_.resize(depth);
  rollback_depth_ = depth;
  rollback_bytes_ =
      owner_->SessionBytes(core::SessionMode::kAutoregressive, max_context_,
                           depth) -
      owner_->SessionBytes(core::SessionMode::kAutoregressive, max_context_, 0);
  ngram_snapshots_.resize(depth);
}

void Session::Reset(bool reuse_mtp) {
  // Reset leaves append-only rows intact. Preserve them at the first write
  // that would overwrite them, allowing cancellation to resume by rewind.
  // Scratch is overwritten by the next verification. Retaining its stable
  // addresses also retains the graphs; freeing it at every cache reassignment
  // makes later MTP requests allocate and record those shapes again. Its full
  // bound is already included in speculative SessionBytes and AllocatedBytes.
  if (!reuse_mtp || !mtp_enabled_)
    TrimRollback(std::min(rollback_reserved_, rollback_depth_));
  snapshot_lineage_.reset();
  position_ = 0;
  spec_tokens_ = 0;
  behind_.reset();
  ngram_.Reset();
  mtp_.position = 0;
  mtp_.residual_valid = false;
  mtp_.blocks = 0;
  mtp_mask_at_ = kNoMtpMask;
  const Config& c = owner_->config();
  const auto zero = [&](void* pointer, std::size_t bytes) {
    const auto result = hipMemsetAsync(pointer, 0, bytes, owner_->stream());
    // Adapter invalidation may report success only after every zero fill was
    // submitted and completed. Keep legacy cleanup's error policy unchanged.
    if (result != hipSuccess && continuation_hooks_)
      throw std::runtime_error(hipGetErrorString(result));
  };
  for (auto& l : linear_) {
    if (l.state != nullptr) {
      zero(l.conv_state, static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                             c.SsmConvChannels() * sizeof(float));
      zero(l.state, static_cast<std::size_t>(c.ssm_num_v_heads) *
                        c.ssm_head_dim * c.ssm_head_dim * sizeof(float));
    }
  }
  blocks_ = 0;
  if (ple_history_ != nullptr) {
    zero(ple_history_, static_cast<std::size_t>(c.PleConvHistory()) *
                           c.HcDim() * sizeof(float));
  }
}

// The 4-bit prefill route for the dense K=hidden projections, mirroring the
// dense Qwen route in prefill_chunk.cpp: SUPERROC_INT4_WEIGHTS names a route
// weights file made for this model file, SUPERROC_INT4_TENSORS narrows the
// kind list. Everything is built in Create, so the prefill path itself never
// allocates.
struct Executor::Int4State {
  struct Entry {
    std::uint32_t layer = 0;
    std::uint32_t kind = 0;
    const DeviceTensor* w = nullptr;
  };
  struct Matrix {
    std::uint8_t* w = nullptr;
    float* scale = nullptr;
  };
  struct Input {
    std::uint32_t* order = nullptr;
    float* inverse = nullptr;
    float base = 1.F;
    std::size_t k_out = 0;
    superroc::hip::Int4Shifts shifts{};
  };
  float clip_x = 3.F;
  std::size_t fine_columns = 64;
  std::uint32_t layers = 0, cols = 0;
  std::vector<float> sigma;
  std::FILE* weights_file = nullptr;
  std::vector<std::uint64_t> weights_offset;
  std::uint64_t file_bytes = 0;
  std::uint32_t tensors = 0xFFFFFFFFU;  // one bit per FnInt4Tensor
  std::unordered_map<const void*, Entry> registry;
  std::vector<Input> inputs;  // kInt4Sets * layers
  std::unordered_map<const void*, Matrix> matrices;
  std::uint8_t* x4 = nullptr;
  float* xs = nullptr;
  // The packed activations currently in x4/xs; cleared by HcMix whenever
  // the mix buffer is rewritten.
  const float* pack_src = nullptr;
  std::uint32_t pack_rows = 0, pack_layer = 0, pack_set = 0;

  ~Int4State() {
    for (auto& [_, m] : matrices) {
      (void)hipFree(m.w);
      (void)hipFree(m.scale);
    }
    for (auto& in : inputs) {
      (void)hipFree(in.order);
      (void)hipFree(in.inverse);
    }
    (void)hipFree(x4);
    (void)hipFree(xs);
    if (weights_file != nullptr)
      std::fclose(weights_file);
  }

  [[nodiscard]] const Entry* Find(const DeviceTensor& w) const {
    const auto it = registry.find(w.data);
    return it == registry.end() ? nullptr : &it->second;
  }
  [[nodiscard]] const Input& GetInput(const Entry& e) const {
    return inputs[std::size_t{superroc::hip::detail::FnInt4SetOf(e.kind)} *
                      layers +
                  e.layer];
  }
  [[nodiscard]] const Matrix& GetMatrix(const DeviceTensor& w) const {
    return matrices.at(w.data);
  }
  // Stages the packed activations of `x` (already F16 rows in x_half)
  // for this entry's plan, reusing the previous pack of the same rows.
  void Pack(const Entry& e, const float* x, const void* x_half,
            std::uint32_t rows, hipStream_t stream) {
    const std::uint32_t set = superroc::hip::detail::FnInt4SetOf(e.kind);
    if (pack_src == x && pack_rows == rows && pack_layer == e.layer &&
        pack_set == set)
      return;
    const Input& in = GetInput(e);
    superroc::hip::LaunchInt4PackHalf(x_half, x4, xs, in.order, in.inverse,
                                      in.base, rows, cols, in.k_out, clip_x,
                                      stream);
    pack_src = x;
    pack_rows = rows;
    pack_layer = e.layer;
    pack_set = set;
  }
};

Executor::~Executor() {
  // Readers write pinned staging memory; drain them before freeing it,
  // including when a forward failed before reaching PLE.
  if (ple_pending_ || prefetch_.pending || warm_pending_) {
    (void)ngram_->WaitRead();
  }
  (void)hipFree(moe_ones_);  // FLASHNEXT: ones buffer (nullptr-safe)
  LogSplitHead();
  superroc::hip::split_head::Free(&split_);
  (void)hipFree(batch_attention_);
  (void)hipFree(batch_attention_partials_);
  (void)hipFree(batch_attention_lists_);
  (void)hipFree(batch_attention_counts_);
  (void)hipFree(bound_hist_);
  (void)hipFree(bound_tau_);
  (void)hipFree(bound_counts_);
  (void)hipFree(bound_q8_);
  (void)hipFree(bound_qmeta_);
  (void)hipFree(bound_upper_);
  (void)hipFree(bound_list_);
  (void)hipFree(xp_xq_);
  (void)hipFree(xp_xd_);
  (void)hipFree(xp_hq_);
  (void)hipFree(xp_hd_);
  if (xp_rc_host_ != nullptr) {
    (void)hipHostFree(xp_rc_host_);
  }
  (void)hipFree(batch_logits_);
  if (batch_dflash_ != nullptr)
    (void)hipFree(batch_dflash_);
  if (dflash_features_ != nullptr)
    (void)hipFree(dflash_features_);
  (void)hipFree(verification_penalties_);
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
  host_allocations_.Reset();
  if (blas_ != nullptr) {
    (void)hipblasDestroy(blas_);
  }
  if (branch47_ != nullptr)
    (void)hipStreamDestroy(branch47_);
  if (ready47_ != nullptr)
    (void)hipEventDestroy(ready47_);
  if (done47_ != nullptr)
    (void)hipEventDestroy(done47_);
  if (counts_ready_ != nullptr) {
    (void)hipEventDestroy(counts_ready_);
  }
  if (fp4_order_ != nullptr) {
    (void)hipEventDestroy(fp4_order_);
  }
  if (prof_ready_) {
    for (int i = 0; i < kProfLayers; ++i) {
      for (int m = 0; m < kProfMarks; ++m) {
        if (prof_ev_[i][m] != nullptr) {
          (void)hipEventDestroy(prof_ev_[i][m]);
        }
      }
    }
    for (hipEvent_t ev :
         {prof_embed_[0], prof_embed_[1], prof_head_[0], prof_head_[1]}) {
      if (ev != nullptr) {
        (void)hipEventDestroy(ev);
      }
    }
  }
  // Release the lazily attached set before the stream dies.
  if (stream_ != nullptr) {
    (void)superroc_fp4_slot_stream_detach(stream_);
    (void)hipStreamDestroy(stream_);
  }
}

// The prefill-route switch (defined below, beside DenseF16Route).
bool Fp4PrefillF16();
// The fused qkv|gate projection also reads a FAST (17-byte block) qkv tensor.
// LFN_SSM_FUSED_FAST=0 keeps the two separate projections for such files.
static bool SsmFusedFastQkv() {
  static const bool on = [] {
    const char* env = std::getenv("LFN_SSM_FUSED_FAST");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return on;
}

bool Executor::BuildInt4(const DeviceModel& model, std::uint32_t max_batch,
                         hipStream_t stream, std::unique_ptr<Int4State>* out,
                         std::string* error_msg) {
  namespace det = superroc::hip::detail;
  const char* weights = ::superroc::core::GetEnv("SUPERROC_INT4_WEIGHTS");
  if (weights == nullptr || weights[0] == '\0') {
    return true;  // route off
  }
  if (::superroc::core::CanonicalCacheOn()) {
    // The route rounds differently from the default prefill kernels at
    // the same sizes, so a canonical server does not use it.
    std::fprintf(stderr,
                 "SUPERROC_INT4_WEIGHTS is not used with "
                 "SUPERROC_CANONICAL_CACHE=1\n");
    return true;
  }
  auto st = std::make_unique<Int4State>();
  if (const char* list = ::superroc::core::GetEnv("SUPERROC_INT4_TENSORS");
      list != nullptr && list[0] != '\0') {
    const std::string names = std::string(",") + list + ",";
    st->tensors = 0;
    for (std::uint32_t which = 0; which < det::kFnInt4TensorKinds; ++which) {
      if (names.find(std::string(",") + det::FnInt4TensorName(which) + ",") !=
          std::string::npos)
        st->tensors |= 1U << which;
    }
  }
  st->weights_file = std::fopen(weights, "rb");
  det::Int4RouteTables tables;
  const char* wrong = st->weights_file == nullptr
                          ? "SUPERROC_INT4_WEIGHTS cannot be opened"
                          : det::ReadInt4RouteTables(st->weights_file, tables);
  if (wrong == nullptr && tables.head.reserved != 1) {
    wrong = "SUPERROC_INT4_WEIGHTS is not a Flash-Next route weights file";
  }
  if (wrong != nullptr) {
    AssignError(error_msg, wrong);
    return false;
  }
  st->layers = tables.head.layers;
  st->cols = tables.head.columns;
  st->fine_columns = tables.head.fine_columns;
  st->weights_offset = std::move(tables.weights_offset);
  st->sigma = std::move(tables.sigma);
  st->file_bytes = tables.file_bytes;
  if (st->cols != model.config().hidden_size) {
    AssignError(error_msg, "int4 route columns do not match the model");
    return false;
  }
  // Registry: device tensor -> (layer, kind). The stacked SSM input and the
  // unstacked linear-attention projections of a nonempty ssm_in have no
  // route kinds here and stay stock.
  const auto& layers = model.layers();
  for (std::uint32_t il = 0; il < layers.size() && il < st->layers; ++il) {
    const DeviceLayer& l = layers[il];
    const auto reg = [&](const DeviceTensor& w, std::uint32_t kind) {
      if (!w.empty() && w.cols == st->cols && w.rows != 0 &&
          (st->tensors >> kind & 1U) != 0U)
        st->registry[w.data] = Int4State::Entry{il, kind, &w};
    };
    if (l.ssm_in.empty()) {
      reg(l.ssm_qkv, det::kFnInt4SsmQkv);
      reg(l.ssm_gate, det::kFnInt4SsmGate);
    }
    reg(l.attn_qkv, det::kFnInt4AttnQkv);
    reg(l.shexp_gate, det::kFnInt4ShexpGate);
    reg(l.shexp_up, det::kFnInt4ShexpUp);
  }
  // Keep only entries the route file holds.
  for (auto it = st->registry.begin(); it != st->registry.end();) {
    const auto& e = it->second;
    const bool served =
        st->weights_offset[std::size_t{e.layer} * det::kFnInt4TensorKinds +
                           e.kind] != 0;
    if (served) {
      ++it;
    } else {
      it = st->registry.erase(it);
    }
  }
  if (st->registry.empty()) {
    AssignError(error_msg, "int4 route holds no tensor of this model");
    return false;
  }
  // Plans for every set/layer the registry touches.
  st->inputs.resize(std::size_t{det::kInt4Sets} * st->layers);
  std::size_t max_k_out = 0;
  for (const auto& [_, e] : st->registry) {
    const std::uint32_t set = det::FnInt4SetOf(e.kind);
    auto& in = st->inputs[std::size_t{set} * st->layers + e.layer];
    if (in.order != nullptr) {
      continue;
    }
    const det::Int4Plan plan = det::MakeInt4Plan(
        st->sigma.data() + (std::size_t{set} * st->layers + e.layer) * st->cols,
        st->cols, st->fine_columns);
    if (!Check(hipMalloc(&in.order, plan.order.size() * sizeof(float)),
               "int4 plan order", error_msg) ||
        !Check(hipMalloc(&in.inverse, plan.inverse.size() * sizeof(float)),
               "int4 plan inverse", error_msg) ||
        !Check(
            hipMemcpy(in.order, plan.order.data(),
                      plan.order.size() * sizeof(float), hipMemcpyHostToDevice),
            "int4 plan order upload", error_msg) ||
        !Check(hipMemcpy(in.inverse, plan.inverse.data(),
                         plan.inverse.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "int4 plan inverse upload", error_msg)) {
      return false;
    }
    in.base = plan.base;
    in.k_out = plan.k_out;
    in.shifts = plan.shifts;
    max_k_out = std::max(max_k_out, in.k_out);
  }
  // Matrices: read from the route file, one per registry entry. The extent
  // check runs before anything is allocated: a short file or a tensor of
  // another size must not leave a partial entry behind.
  for (const auto& [_, e] : st->registry) {
    const DeviceTensor& w = *e.w;
    const Int4State::Input& in = st->GetInput(e);
    Int4State::Matrix a;
    const std::size_t weight_bytes = std::size_t{w.rows} * (in.k_out / 2);
    const std::size_t scale_bytes = std::size_t{w.rows} * sizeof(float);
    const std::uint64_t offset =
        st->weights_offset[std::size_t{e.layer} * det::kFnInt4TensorKinds +
                           e.kind];
    if (det::Int4TensorExtent(st->weights_offset, st->file_bytes, offset) !=
        weight_bytes + scale_bytes) {
      AssignError(error_msg,
                  "SUPERROC_INT4_WEIGHTS does not fit this model: a tensor "
                  "in the file has another size (the file was made for "
                  "another model file)");
      return false;
    }
    std::vector<std::uint8_t> host(weight_bytes + scale_bytes);
    if (fseeko(st->weights_file, static_cast<off_t>(offset), SEEK_SET) != 0 ||
        std::fread(host.data(), 1, host.size(), st->weights_file) !=
            host.size()) {
      AssignError(error_msg, "SUPERROC_INT4_WEIGHTS is short");
      return false;
    }
    if (!Check(hipMalloc(&a.w, weight_bytes), "int4 weights", error_msg) ||
        !Check(hipMalloc(&a.scale, scale_bytes), "int4 scales", error_msg) ||
        !Check(hipMemcpy(a.w, host.data(), weight_bytes, hipMemcpyHostToDevice),
               "int4 weights upload", error_msg) ||
        !Check(hipMemcpy(a.scale, host.data() + weight_bytes, scale_bytes,
                         hipMemcpyHostToDevice),
               "int4 scales upload", error_msg)) {
      return false;
    }
    st->matrices[w.data] = a;
  }
  if (!Check(hipMalloc(&st->x4, std::size_t{max_batch} * (max_k_out / 2)),
             "int4 activations", error_msg) ||
      !Check(hipMalloc(&st->xs, std::size_t{max_batch} * sizeof(float)),
             "int4 token scales", error_msg) ||
      !Check(hipStreamSynchronize(stream), "int4 route load", error_msg)) {
    return false;
  }
  // One stderr line names the route and the tensors it took.
  bool taken[det::kFnInt4TensorKinds] = {};
  for (const auto& [_, e] : st->registry) {
    taken[e.kind] = true;
  }
  std::string names;
  for (std::uint32_t kind = 0; kind < det::kFnInt4TensorKinds; ++kind) {
    if (taken[kind]) {
      if (!names.empty()) {
        names += ",";
      }
      names += det::FnInt4TensorName(kind);
    }
  }
  std::fprintf(stderr,
               "prefill int4: route %s on, %u layers, %u columns, %zu fine, "
               "tensors %s\n",
               weights, st->layers, st->cols, st->fine_columns, names.c_str());
  *out = std::move(st);
  return true;
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,
                                           NgramTable* ngram, Options options,
                                           std::string* error_msg) {
  std::unique_ptr<Executor> e(new Executor());
  e->model_ = &model;
  e->ngram_ = ngram;
  e->options_ = options;
  e->options_.max_batch = std::max<std::uint32_t>(1, options.max_batch);
  e->options_.max_logit_rows = std::clamp<std::uint32_t>(
      options.max_logit_rows, 1, e->options_.max_batch);
  e->options_.max_speculative = std::clamp<std::uint32_t>(
      options.max_speculative, 1, e->options_.max_logit_rows);
  if (qfn_mmq_init(0) != 0) {
    AssignError(error_msg, "quantized GEMM tier initialization failed");
    return nullptr;
  }
  if (!Check(PrepareW8A8GemmWave64(), "wide Q8 GEMM preparation", error_msg))
    return nullptr;
  // The first greedy verification otherwise resolves the shared argmax
  // module on the decode path. Preparation launches no trial kernels.
  if (e->has_mtp() && !Check(superroc::hip::PrepareBatchedGPUArgmax(),
                             "MTP argmax preparation", error_msg))
    return nullptr;
  if (!Check(hipStreamCreate(&e->stream_), "hipStreamCreate", error_msg)) {
    return nullptr;
  }
  if (const char* v = std::getenv("SUPERROC_FN_PIPE47");
      v && v[0] >= '1' && v[0] <= '3' && !v[1] && e->has_mtp() &&
      e->config().hidden_size == 2560 && e->config().num_experts == 512) {
    e->mode47_ = static_cast<unsigned>(v[0] - '0');
    if (!Check(hipStreamCreateWithFlags(&e->branch47_, hipStreamNonBlocking),
               "PIPE47 branch stream", error_msg) ||
        !Check(hipEventCreateWithFlags(&e->ready47_, hipEventDisableTiming),
               "PIPE47 fork event", error_msg) ||
        !Check(hipEventCreateWithFlags(&e->done47_, hipEventDisableTiming),
               "PIPE47 join event", error_msg))
      return nullptr;
  }
  if (!Check(hipEventCreateWithFlags(&e->counts_ready_, hipEventDisableTiming),
             "expert counts event", error_msg)) {
    return nullptr;
  }
  // FLASHNEXT: the order event is created only when the model has a
  // type-100/101 tensor (below). A stock load does not pay for it.
  if (const char* env = std::getenv("LFN_DECODE_PROFILE");
      env != nullptr && env[0] == '1' && env[1] == '\0') {
    e->decode_prof_ = true;
    e->prof_ready_ = true;
    bool ok = true;
    for (int i = 0; ok && i < kProfLayers; ++i) {
      for (int m = 0; ok && m < kProfMarks; ++m) {
        ok = hipEventCreate(&e->prof_ev_[i][m]) == hipSuccess;
      }
    }
    ok = ok && hipEventCreate(&e->prof_embed_[0]) == hipSuccess &&
         hipEventCreate(&e->prof_embed_[1]) == hipSuccess &&
         hipEventCreate(&e->prof_head_[0]) == hipSuccess &&
         hipEventCreate(&e->prof_head_[1]) == hipSuccess;
    if (!ok) {
      AssignError(error_msg, "decode profile events");
      return nullptr;
    }
    std::fprintf(stderr, "LFN_PROF events ready (eager decode)\n");
  }
  if (hipblasCreate(&e->blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(e->blas_, e->stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "hipblasCreate failed");
    return nullptr;
  }
  const Config& c = model.config();
  const std::size_t T = e->options_.max_batch;
  e->blaslt_ = BlasLt::Create(e->stream_, error_msg);
  if (e->blaslt_ == nullptr) {
    return nullptr;
  }
  if (MatrixRows(T)) {
    // The first indexer heuristic query also loads the library's code object.
    // Do that before readiness instead of leaving a ~100 ms GPU idle gap in
    // the first prefill. Exact geometry still determines every plan; no trial
    // GEMM runs and no model activations or session state are touched.
    for (const auto& layer : model.layers()) {
      for (const auto* tensor : {&layer.indexer_k, &layer.indexer_q}) {
        if (!tensor->empty() &&
            (tensor->type == GgmlType::kBF16 ||
             tensor->type == GgmlType::kF16) &&
            !e->blaslt_->Prepare(
                tensor->type == GgmlType::kBF16 ? HIP_R_16BF : HIP_R_16F,
                tensor->rows, T, tensor->cols, error_msg)) {
          return nullptr;
        }
      }
    }
  }
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_file;
  auto& a = e->allocations_;
  Scratch& s = e->s_;
  auto f32 = [&](std::size_t n) { return Alloc<float>(a, n, error_msg); };
  s.tokens = Alloc<std::int32_t>(a, T, error_msg);
  s.x_half = Alloc<std::uint16_t>(
      a, T * (model.half_buffer_cols() + kHalfRowPad), error_msg);
  s.fp4_x_q = Alloc<std::int8_t>(a, kVecBatch * hidden + 64, error_msg);
  s.fp4_x_d = Alloc<float>(a, kVecBatch * (hidden / 32) + 16, error_msg);
  s.mixed_fp4_q = Alloc<std::int8_t>(a, kVecBatch * hidden + 64, error_msg);
  s.mixed_fp4_d = Alloc<float>(a, kVecBatch * (hidden / 32) + 16, error_msg);
  s.gdn_fp4_q =
      Alloc<std::int8_t>(a, kVecBatch * c.SsmValueDim() + 64, error_msg);
  s.gdn_fp4_d =
      Alloc<float>(a, kVecBatch * (c.SsmValueDim() / 32) + 16, error_msg);
  for (void*& slot : s.x_q8) {
    slot = Alloc<std::uint8_t>(
        a,
        qfn_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                           static_cast<int>(model.max_q8_cols())),
        error_msg);
  }
  const auto q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a, qfn_mmq_q8_1_bytes(static_cast<int>(kVecBatch), static_cast<int>(k)),
        error_msg);
  };
  s.xn_q8_1 = q8_1(hc_dim);
  s.lo_q8_1 = q8_1(c.hc_low_rank);
  if (const char* mode = std::getenv("SUPERROC_FN_FUSE50");
      mode && mode[0] == '1' && !mode[1] && c.hidden_size == 2560 &&
      c.hc_count == 4 && c.hc_low_rank == 320 && c.num_experts == 512) {
    const char* mix = std::getenv("SUPERROC_FN_MIX38");
    if (mix && mix[0] == '2' && !mix[1]) {
      s.hc50 = Alloc<unsigned>(a, 10, error_msg);
      if (!s.hc50 ||
          !Check(hipMemsetAsync(s.hc50, 0, 10 * sizeof(unsigned), e->stream_),
                 "FUSE50 initialize counters", error_msg))
        return nullptr;
    }
  }
  if (FuseDecode() && c.ssm_num_v_heads == 32) {
    s.gdn_arrivals = Alloc<unsigned>(a, 32, error_msg);
    if (!s.gdn_arrivals ||
        !Check(hipMemsetAsync(s.gdn_arrivals, 0, 32 * sizeof(unsigned),
                              e->stream_),
               "initialize linear-attention arrival counters", error_msg))
      return nullptr;
  }
  if (FuseDecode() && c.hidden_size == 2048 && c.hc_count == 4 &&
      c.hc_low_rank == 256) {
    s.down_arrivals = Alloc<unsigned>(a, 8, error_msg);
    if (!s.down_arrivals ||
        !Check(hipMemsetAsync(s.down_arrivals, 0, 8 * sizeof(unsigned),
                              e->stream_),
               "initialize mixer arrival counters", error_msg))
      return nullptr;
  }
  s.mixed_q8_1 = q8_1(hidden);
  s.gdn_q8_1 = q8_1(c.SsmValueDim());
  s.ctx_q8_1 = q8_1(c.AttentionQDim());
  s.x_q8t =
      Alloc<std::uint8_t>(a, Q8TiledBytes(T, model.max_q8_cols()), error_msg);
  s.res = f32(T * hc_dim);
  s.res16 =
      PfResBf16() ? Alloc<std::uint16_t>(a, T * hc_dim, error_msg) : nullptr;
  const bool inv_on = PfInvRms();
  s.inv_rms = (s.res16 != nullptr && inv_on) ? Alloc<float>(a, T * 4, error_msg)
                                             : nullptr;
  s.xn = f32(T * hc_dim);
  s.xn_half = Alloc<__half>(a, T * (hc_dim + kNormRowPad), error_msg);
  s.xn_q8t = Alloc<std::uint8_t>(a, Q8TiledBytes(T, hc_dim), error_msg);
  s.lo = f32(T * c.hc_low_rank);
  s.mixed = f32(T * hidden);
  s.inject = f32(T * c.hc_count * HcInjectParts(hidden));
  s.block_out = f32(T * hidden);
  s.hc_defer_w = f32(T * c.hc_count);
  const std::uint32_t max_blocks =
      (c.context_length + c.compress_ratio - 1) / c.compress_ratio;
  e->mask_words_ = (max_blocks + 31) / 32;
  const std::size_t linear_projection = std::max<std::size_t>(
      c.SsmConvChannels() + c.SsmValueDim(), c.ple_layer >= 0 ? hc_dim : 0);
  const std::size_t linear_floats =
      T * (linear_projection + 2 * c.ssm_num_v_heads + 2 * c.SsmKeyDim() +
           2 * c.SsmValueDim()) +
      (T + c.ssm_conv_kernel) * c.SsmConvChannels();
  const std::size_t attention_floats =
      T * (5 * c.AttentionQDim() + 4 * c.AttentionKvDim() +
           c.indexer_heads * c.indexer_head_dim + c.indexer_head_dim +
           e->mask_words_);
  const std::size_t expert_floats = slots * (2 * c.expert_ff + hidden);
  // Linear/full attention and routed experts run sequentially on stream_.
  // Their intermediates die before the next stage, including batched rows,
  // MTP catch-up and the deferred MoE epilogue consumed by Combine. Keep
  // stable addresses for graph replay without reserving all three stages.
  float* const stage =
      f32(std::max({linear_floats, attention_floats, expert_floats,
                    T * (linear_projection + hc_dim)}));
  if (stage == nullptr) {
    return nullptr;
  }
  // Mixer gates die before attention/experts start. PLE also uses this
  // buffer as its key, so keep it beyond PLE's gated output at stage.
  s.hc_gate = stage + T * linear_projection;
  float* cursor = stage;
  const auto take = [&](std::size_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  // Stacked and separate SSM projections are mutually exclusive. MTP's
  // projected embedding is consumed before attention and reuses this space.
  s.qkvz = take(T * linear_projection);
  s.qkv = s.qkvz;
  s.z = s.qkvz != nullptr ? s.qkvz + T * c.SsmConvChannels() : nullptr;
  s.alpha_beta = take(T * 2 * c.ssm_num_v_heads);
  s.conv_scratch = take((T + c.ssm_conv_kernel) * c.SsmConvChannels());
  s.qn = take(T * c.SsmKeyDim());
  s.kn = take(T * c.SsmKeyDim());
  s.gdn_raw = take(T * c.SsmValueDim());
  s.gdn_out = take(T * c.SsmValueDim());
  cursor = stage;
  s.qg = take(T * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()));
  s.q = take(T * c.AttentionQDim());
  s.attn_gate = take(T * c.AttentionQDim());
  s.k = take(T * c.AttentionKvDim());
  s.v = take(T * c.AttentionKvDim());
  s.iq = take(T * c.indexer_heads * c.indexer_head_dim);
  s.ik = take(T * c.indexer_head_dim);
  s.mask = reinterpret_cast<std::uint32_t*>(take(T * e->mask_words_));
  s.ctx = take(T * c.AttentionQDim());
  if (c.compress_ratio > 0 && (NarrowSelect() & kNarrowApart) != 0) {
    s.narrow_iq =
        f32(std::size_t{kVecBatch} * c.indexer_heads * c.indexer_head_dim);
    s.narrow_ik = f32(std::size_t{kVecBatch} * c.indexer_head_dim);
    s.narrow_mask = Alloc<std::uint32_t>(
        a, std::size_t{kVecBatch} * e->mask_words_, error_msg);
    if (s.narrow_iq == nullptr || s.narrow_ik == nullptr ||
        s.narrow_mask == nullptr) {
      return nullptr;
    }
  }
  // Keep score/selection traffic near the device cache size. Captured
  // verification still needs all its rows at the maximum context.
  const std::size_t score_stride = std::size_t{e->mask_words_} * 32;
  e->select_score_floats_ =
      std::max(kVecBatch * score_stride,
               std::min(std::size_t{5 * 1024 * 1024}, 512 * score_stride));
  s.scores = f32(e->select_score_floats_);
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  s.attn_lists = Alloc<std::uint32_t>(
      a, std::size_t{kVecBatch} * (c.indexer_top_k / c.compress_ratio),
      error_msg);
  s.attn_counts = Alloc<std::uint32_t>(a, kVecBatch, error_msg);
  if (c.ple_layer >= 0) {
    // PLE finishes before this layer's mixer/SSM. Its gate consumes key
    // and query before normalization/convolution reuse those two buffers.
    // The gated input stays separate until PleInject consumes both outputs.
    s.ple_key = s.hc_gate;
    if (const auto& w = model.layers()[c.ple_layer].ple_key;
        w.type == GgmlType::kBF16 && w.cols == 2048 && w.rows == 8192) {
      const std::size_t row = w.cols * sizeof(std::uint16_t);
      const std::size_t pitch = row + kHalfRowPad * sizeof(std::uint16_t);
      s.ple_key_rows = Alloc<std::uint16_t>(a, w.rows * pitch / 2, error_msg);
      if (s.ple_key_rows == nullptr ||
          !Check(hipMemcpy2D(s.ple_key_rows, pitch, w.data, row, row, w.rows,
                             hipMemcpyDeviceToDevice),
                 "padded embedding key weights", error_msg))
        return nullptr;
    }
    s.ple_value = s.block_out;
    s.ple_query = s.xn;
    s.ple_gated = s.qkvz;
    s.ple_norm = s.hc_gate;
    s.ple_conv = s.xn;
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    // The quantizer reads each n-gram row once. On this UMA target it can
    // consume the coherent reader buffer directly, without another device
    // allocation or upload. Its address stays fixed for graph replay; the
    // next-chunk prefetch uses separate storage until this forward finishes.
    void* pinned = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &pinned, T * c.PleEmbeddingDim() * sizeof(float),
                   hipHostMallocMapped | hipHostMallocCoherent),
               "pinned n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_emb_ = static_cast<float*>(pinned);
    if (!Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&s.ple_emb),
                                       pinned, 0),
               "mapped n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_rows_.resize(T * c.ple_heads);
    if (ngram)
      ngram->ReserveGather(T * c.ple_heads);
  }
  s.router = f32(T * (c.num_experts + 1));
  s.ids = Alloc<std::int32_t>(a, slots, error_msg);
  s.expert_counts = Alloc<std::uint32_t>(a, c.num_experts, error_msg);
  {
    const std::size_t compact = RoutedCompactRows(slots, c.num_experts);
    s.routed_bounds = Alloc<std::int32_t>(a, c.num_experts + 1, error_msg);
    s.routed_cursors = Alloc<std::int32_t>(a, c.num_experts, error_msg);
    s.rows_token = Alloc<std::int32_t>(a, compact, error_msg);
    s.rows_slot = Alloc<std::int32_t>(a, compact, error_msg);
    const bool two_level_model = [&] {
      for (const DeviceLayer& layer : model.layers()) {
        if (layer.exps_place_high != nullptr)
          return true;
      }
      return model.has_mtp() && model.mtp().exps_place_high != nullptr;
    }();
    const std::size_t tile_cap = two_level_model
                                     ? TwoLevelRoutePlanCapacity(slots, c)
                                     : RoutePlanCapacity(slots, c);
    e->tiles_cap_ = static_cast<std::uint32_t>(tile_cap);
    s.routed_tiles = Alloc<std::int32_t>(a, tile_cap, error_msg);
  }
  s.weights = f32(slots);
  cursor = stage;
  s.gate_e = take(slots * c.expert_ff);
  s.up_e = take(slots * c.expert_ff);
  s.down_e = take(slots * hidden);
  // FLASHNEXT: scratch (and its order event) only when some tensor is
  // type 100/101. A stock UD-Q4_K_XL load allocates none of it.
  e->fp4_group_cap_ = kFp4GroupCap;
  e->fp4_tiles_cap_ =
      static_cast<std::uint32_t>(Fp4TileCapacity(slots, c, e->fp4_group_cap_));
  {
    std::size_t max_fp4_cols = 0;
    const auto note = [&max_fp4_cols](const DeviceTensor& t) {
      if (t.data != nullptr && (t.type == GgmlType::kQ4_0_ROCMFP4 ||
                                t.type == GgmlType::kQ4_0_ROCMFP4_FAST)) {
        max_fp4_cols = std::max<std::size_t>(max_fp4_cols, t.cols);
      }
    };
    const auto note_layer = [&](const DeviceLayer& l) {
      for (const DeviceTensor* t :
           {&l.ssm_qkv,         &l.ssm_gate,        &l.ssm_out,
            &l.ssm_in,          &l.ssm_alpha_beta,  &l.attn_q,
            &l.attn_k,          &l.attn_v,          &l.attn_out,
            &l.attn_qkv,        &l.indexer_q,       &l.indexer_k,
            &l.ple_key,         &l.ple_value,       &l.ffn_gate_exps,
            &l.ffn_up_exps,     &l.ffn_down_exps,   &l.ffn_gate_low,
            &l.ffn_up_low,      &l.ffn_down_low,    &l.shexp_gate,
            &l.shexp_up,        &l.shexp_down,      &l.hc_attn.down,
            &l.hc_attn.up,      &l.hc_attn.inject,  &l.hc_ffn.down,
            &l.hc_ffn.up,       &l.hc_ffn.inject,   &l.nextn_fc_embedding,
            &l.nextn_fc_hidden, &l.nextn_head.down, &l.nextn_head.up}) {
        note(*t);
      }
    };
    for (const DeviceTensor* t :
         {&model.token_embd(), &model.output(), &model.hc_head().down,
          &model.hc_head().up, &model.mtp_token_embd(), &model.mtp_output()}) {
      note(*t);
    }
    for (const DeviceLayer& l : model.layers()) {
      note_layer(l);
    }
    if (model.has_mtp()) {
      note_layer(model.mtp());
    }
    if (max_fp4_cols == 0) {
      e->fp4_tiles_cap_ = 0;
      std::fprintf(stderr, "LFN_SCRATCH fp4=0\n");
    } else if (!Check(hipEventCreateWithFlags(&e->fp4_order_,
                                              hipEventDisableTiming),
                      "fp4 order event", error_msg)) {
      return nullptr;
    } else {
      std::fprintf(stderr, "LFN_SCRATCH fp4=1 max_cols=%zu tiles=%u\n",
                   max_fp4_cols, e->fp4_tiles_cap_);
      // The routed buffers only ever see the expert GEMMs' two k widths.
      s.fp4_q8_act = Alloc<std::uint8_t>(
          a,
          Fp4Q8Bytes((T + 15) / 16 + 2,
                     std::max<std::size_t>(32, max_fp4_cols)),
          error_msg);
      s.fp4_q8_e = Alloc<std::uint8_t>(
          a, Fp4Q8Bytes(e->fp4_tiles_cap_, c.hidden_size), error_msg);
      s.fp4_q8_h = Alloc<std::uint8_t>(
          a, Fp4Q8Bytes(e->fp4_tiles_cap_, c.expert_ff), error_msg);
      s.fp4_slot_tok = Alloc<std::int32_t>(a, slots, error_msg);
      s.fp4_token_slots = Alloc<std::int32_t>(a, slots, error_msg);
      s.fp4_slot_dest = Alloc<std::int32_t>(a, slots, error_msg);
      s.fp4_slot_w = f32(slots);
      const auto ident_rows =
          CompactMiddle(c) ? RoutedCompactRows(slots, c.num_experts) : slots;
      s.fp4_ident = Alloc<std::int32_t>(a, ident_rows, error_msg);
      s.fp4_grp_e = Alloc<std::int32_t>(
          a, slots / e->fp4_group_cap_ + c.num_experts + 2, error_msg);
      s.fp4_grp_off = Alloc<std::int32_t>(
          a, slots / e->fp4_group_cap_ + c.num_experts + 2, error_msg);
      s.fp4_grp_cnt = Alloc<std::int32_t>(
          a, slots / e->fp4_group_cap_ + c.num_experts + 2, error_msg);
      s.fp4_grp_zp = Alloc<std::int32_t>(
          a, slots / e->fp4_group_cap_ + c.num_experts + 3, error_msg);
      // Identity row map the float grouped GEMM needs (the WMMA one assumes
      // it).
      std::vector<std::int32_t> ident(ident_rows);
      for (std::size_t i = 0; i < ident_rows; ++i) {
        ident[i] = static_cast<std::int32_t>(i);
      }
      if (s.fp4_ident != nullptr &&
          hipMemcpy(s.fp4_ident, ident.data(),
                    ident_rows * sizeof(std::int32_t),
                    hipMemcpyHostToDevice) != hipSuccess) {
        AssignError(error_msg, "fp4 identity row map upload failed");
        return nullptr;
      }
    }
  }
  s.shexp_gate = f32(T * c.shared_expert_ff);
  s.shexp_up = f32(T * c.shared_expert_ff);
  s.shexp_fp4_q =
      Alloc<std::int8_t>(a, kVecBatch * c.shared_expert_ff + 64, error_msg);
  s.shexp_fp4_d =
      Alloc<float>(a, kVecBatch * (c.shared_expert_ff / 32) + 16, error_msg);
  s.shexp_out = f32(T * hidden);
  s.shexp_half = Alloc<__half>(a, T * c.shared_expert_ff, error_msg);
  {
    bool has_iq4xs = false;
    const auto check_pair = [&](const DeviceLayer& l, std::size_t layer) {
      if (RoutedType(l.ffn_gate_exps) != RoutedType(l.ffn_up_exps)) {
        std::fprintf(stderr, "expert pair mismatch layer=%zu gate=%d up=%d\n",
                     layer, RoutedType(l.ffn_gate_exps),
                     RoutedType(l.ffn_up_exps));
      }
      if (!HasRoutedHalf(l))
        return;
      for (const auto* w : {&l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps})
        if (UsesRoutedHalf(*w) && !RoutedVector(*w))
          e->needs_host_step_ = true;
      has_iq4xs |= !KqDownRoute(l, c) || e->needs_host_step_;
    };
    for (std::size_t i = 0; i < model.layers().size(); ++i)
      check_pair(model.layers()[i], i);
    if (model.has_mtp())
      check_pair(model.mtp(), model.layers().size());
    if (has_iq4xs) {
      // Files with more than 8 experts per token need the larger scratch.
      const std::size_t slots_cap =
          T * std::max<std::size_t>(8, c.num_experts_file);
      e->iq4xs_slots_cap_ = static_cast<std::uint32_t>(slots_cap);
      e->iq4xs_ids_host_.assign(slots_cap, 0);
      e->iq4xs_tiles_host_.assign(slots_cap, 0);
      e->iq4xs_bounds_host_.assign(static_cast<std::size_t>(c.num_experts) + 1,
                                   0);
      e->iq4xs_rows_in_host_.assign(slots_cap * 64, -1);
      e->iq4xs_rows_out_host_.assign(slots_cap * 64, -1);
      s.iq4xs_tiles = Alloc<std::int32_t>(a, slots_cap, error_msg);
      s.iq4xs_bounds = Alloc<std::int32_t>(
          a, static_cast<std::size_t>(c.num_experts) + 1, error_msg);
      s.iq4xs_rows_in = Alloc<std::int32_t>(a, slots_cap * 64, error_msg);
      s.iq4xs_rows_out = Alloc<std::int32_t>(a, slots_cap * 64, error_msg);
      const std::size_t x_half_elems = std::max(
          T * hidden, slots_cap * static_cast<std::size_t>(c.expert_ff));
      s.iq4xs_x_half = Alloc<__half>(a, x_half_elems, error_msg);
      s.iq4xs_out_half = Alloc<__half>(a, slots_cap * hidden, error_msg);
    }
  }
  s.logits =
      f32(static_cast<std::size_t>(e->options_.max_logit_rows) * c.vocab_size);
  {
    void* control = nullptr;
    void* tokens = nullptr;
    void* logits = nullptr;
    if (!Check(
            e->host_allocations_.Allocate(&control, sizeof(Session::Control)),
            "pinned control buffer", error_msg) ||
        !Check(e->host_allocations_.Allocate(&tokens, T * sizeof(std::int32_t)),
               "pinned token buffer", error_msg) ||
        !Check(
            e->host_allocations_.Allocate(
                &logits, static_cast<std::size_t>(e->options_.max_logit_rows) *
                             c.vocab_size * sizeof(float)),
            "pinned logits buffer", error_msg)) {
      return nullptr;
    }
    void* counts = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &counts, c.num_experts * sizeof(std::uint32_t)),
               "pinned expert counts", error_msg)) {
      return nullptr;
    }
    e->counts_host_ = static_cast<std::uint32_t*>(counts);
    void* tiles = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &tiles, e->tiles_cap_ * sizeof(std::int32_t)),
               "pinned routed tile map", error_msg)) {
      return nullptr;
    }
    e->tiles_host_ = static_cast<std::int32_t*>(tiles);
    e->counts_level_.assign(c.num_experts, 0);
    e->control_host_ = static_cast<Session::Control*>(control);
    e->tokens_host_ = static_cast<std::int32_t*>(tokens);
    e->logits_host_ = static_cast<float*>(logits);
  }
  // The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
  // down projection) needs the four-stream geometry, 32-wide blocks and a
  // down projection the wide legs can read: Q8_0, or FP4 under the F16
  // prefill route (the down leg is Fp4Int8Gemm on the
  // tiled Q8 norm, the inject leg Fp4DenseF16Gemm on the F16 norm).
  // LFN_FP4_PREFILL=w8a8 restores the narrow route exactly (kill switch).
  e->wide_mixer_ =
      c.hc_count == 4 && c.hidden_size % 32 == 0 && !model.layers().empty() &&
      (model.layers()[0].hc_ffn.down.type == GgmlType::kQ8_0 ||
       ((model.layers()[0].hc_ffn.down.type == GgmlType::kQ4_0_ROCMFP4 ||
         model.layers()[0].hc_ffn.down.type == GgmlType::kQ4_0_ROCMFP4_FAST) &&
        Fp4PrefillF16()));
  e->fp4_hc_down_vec_ =
      c.hc_count == 4 && c.hidden_size == 2560 && c.hc_low_rank == 320 &&
      !model.layers().empty() &&
      model.layers()[0].hc_ffn.down.type == GgmlType::kQ4_0_ROCMFP4_FAST &&
      model.layers()[0].hc_ffn.up.type == GgmlType::kQ8_0;
  if (model.has_mtp()) {
    // The trunk's kept rows are session-owned. Its transient residual and
    // mixer buffers are free while MTP constructs its input. The split
    // projections consume h/embd before the first mixer rewrites xn/mixed.
    s.mtp_h = s.xn;
    s.mtp_embd = s.mixed;
    s.mtp_eproj = s.qkvz;
    s.mtp_res = s.res;
    s.mtp_argmax = Alloc<ArgmaxCandidate>(a, kArgmaxParts, error_msg);
    s.mtp_token = Alloc<std::int32_t>(a, 1, error_msg);
    const auto candidate_ids = std::max<std::size_t>(
        MtpCandidateWorkspaceSize(c.vocab_size),
        e->options_.max_speculative * kArgmaxParts *
            sizeof(PenaltyArgmaxCandidate) / sizeof(std::uint32_t));
    s.mtp_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    s.mtp_scratch_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    // Final selection consumes intermediate IDs before writing its scores.
    // Pack those scores behind the 64 returned IDs for one host transfer.
    s.mtp_scores = reinterpret_cast<float*>(s.mtp_ids + kMtpCandidates);
    if (!Check(e->host_allocations_.Allocate(&e->mtp_token_host_,
                                             sizeof(std::int32_t)),
               "pinned draft token", error_msg) ||
        !Check(e->host_allocations_.Allocate(&e->mtp_candidates_host_,
                                             sizeof(MtpCandidateLogits)),
               "pinned draft candidates", error_msg)) {
      return nullptr;
    }
    std::construct_at(e->mtp_candidates_host_);
    e->mtp_candidates_host_->size =
        std::min<std::size_t>(c.vocab_size, kMtpCandidates);
    // The compact draft head's scratch exists only when its tensors loaded.
    const auto& proj = model.compact_proj();
    const auto& compact = model.compact_head();
    if (!proj.empty() && !compact.empty()) {
      const std::size_t r = proj.rows;
      e->compact_count_ = std::min<std::uint32_t>(CompactHeadK(), compact.rows);
      s.compact_z = Alloc<float>(a, r, error_msg);
      s.compact_zq = Alloc<std::int8_t>(a, r, error_msg);
      s.compact_zd = Alloc<float>(a, r / 32, error_msg);
      s.compact_xq = Alloc<std::int8_t>(a, proj.cols, error_msg);
      s.compact_xd = Alloc<float>(a, proj.cols / 32, error_msg);
      s.compact_scores = Alloc<float>(a, compact.rows, error_msg);
      s.compact_ids = Alloc<std::int32_t>(
          a,
          SUPERROC_FP4_COMPACT_IDS_WORDS(std::size_t{compact.rows},
                                         std::size_t{e->compact_count_}),
          error_msg);
    } else if (c.hidden_size == 2560 && c.num_experts_file == 10 &&
               model.drafts_read_sidecar() &&
               model.draft_head().type == GgmlType::kQ4_0_ROCMFP4_FAST &&
               model.draft_head().row_group == 1) {
      const char* v = ::superroc::core::GetEnv("SUPERROC_FN_DRAFT_RANK");
      if (v && (std::string_view(v) == "256" || std::string_view(v) == "512" ||
                std::string_view(v) == "768")) {
        e->draft_rank_columns_ = static_cast<unsigned>(std::atoi(v));
        constexpr std::size_t rows = kMtpDraftVocab;
        s.compact_xq = Alloc<std::int8_t>(a, 2560, error_msg);
        s.compact_xd = Alloc<float>(a, 80, error_msg);
        s.compact_scores = Alloc<float>(a, rows, error_msg);
        s.compact_ids = Alloc<std::int32_t>(
            a, SUPERROC_FP4_COMPACT_IDS_WORDS(rows, rows), error_msg);
        if (!s.compact_xq || !s.compact_xd || !s.compact_scores ||
            !s.compact_ids)
          return nullptr;
      }
    }
  }
  if (!BuildInt4(model, e->options_.max_batch, e->stream_, &e->int4_,
                 error_msg)) {
    return nullptr;
  }
  // Files whose wide passes read the F16 rows only through kernels that take
  // a row pitch: stock 2048-wide ones, and those with FP4 projections.
  e->pitched_half_ =
      (c.hidden_size == 2048 || c.hidden_size == 2560) &&
      LfnEnvDefaultOn("SUPERROC_FN_HALF_PITCH") &&
      std::all_of(
          model.layers().begin(), model.layers().end(),
          [&](const DeviceLayer& l) {
            const auto type = l.ffn_gate_exps.type;
            const auto packed = [](GgmlType t) {
              return IsFp4(t) || IsFastExpert(t);
            };
            const DeviceTensor& attention = !l.ssm_in.empty()     ? l.ssm_in
                                            : !l.ssm_qkv.empty()  ? l.ssm_qkv
                                            : !l.attn_qkv.empty() ? l.attn_qkv
                                                                  : l.attn_q;
            const bool low_packed =
                l.ffn_gate_low.empty() ||
                (packed(l.ffn_gate_low.type) && packed(l.ffn_up_low.type) &&
                 packed(l.ffn_down_low.type));
            if (packed(type) && packed(l.ffn_up_exps.type) && low_packed)
              return packed(attention.type) ||
                     attention.type == GgmlType::kQ8_0;
            return c.hidden_size == 2048 &&
                   (!l.ssm_in.empty() || !l.attn_qkv.empty()) &&
                   (type == GgmlType::kQ4_K || type == GgmlType::kQ5_K);
          });
  if (!e->PrepareSplitHead(error_msg))
    return nullptr;
  // The small buffers of the routed 4-bit experts for the rows of a check, so
  // that no request has to ask for them. What does not fit is asked for then.
  if (std::ranges::any_of(model.layers(), [](const DeviceLayer& l) {
        return IsFp4(l.ffn_gate_exps.type) ||
               IsFastExpert(l.ffn_gate_exps.type) ||
               IsFp4(l.ffn_gate_low.type) || IsFastExpert(l.ffn_gate_low.type);
      })) {
    const auto routed = static_cast<int>(
        kVecBatch * std::max(c.num_experts_file, c.num_experts_used) *
        c.expert_ff);
    const auto input = static_cast<int>(kVecBatch * c.hidden_size);
    if (superroc_fp4_slot_stream_attach_grow(e->stream_, __func__, 0) < 0 ||
        superroc_fp4_slots_warm_moe(0, routed,
                                    (std::max(routed, input) + 31) / 32 * 32) !=
            SUPERROC_FP4_OK)
      (void)hipGetLastError();  // answered here, not an error of a launch
  }
  // The GPU does this gate in the time the NPU needs, so no user is offered it.
  if (::superroc::npu::UnofferedPathRequested("SUPERROC_FN_NPU_GATE")) {
    std::vector<GateNpu::Source> gates;
    std::uint32_t columns = 0;
    for (const DeviceLayer& l : model.layers()) {
      const bool has = l.linear && l.ssm_in.empty() && !l.ssm_gate.empty() &&
                       l.ssm_gate.cols == c.hidden_size;
      gates.push_back(
          {static_cast<int>(l.ssm_gate.type), has ? l.ssm_gate.data : nullptr});
      if (has)
        columns = static_cast<std::uint32_t>(l.ssm_gate.rows);
    }
    std::string why;
    e->gate_npu_ =
        GateNpu::Create(gates, static_cast<std::uint32_t>(c.hidden_size),
                        columns, e->stream_, &why);
    if (!e->gate_npu_ && why != "off")
      std::fprintf(stderr, "superroc: npu prefill off: %s\n", why.c_str());
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  return e;
}

std::unique_ptr<Session> Executor::CreateSession(core::SessionMode mode,
                                                 std::uint32_t max_context,
                                                 std::string* error_msg) const {
  std::unique_ptr<Session> s(new Session());
  s->owner_ = this;
  s->mtp_enabled_ = mode == core::SessionMode::kSpeculative;
  if (s->mtp_enabled_ && !has_mtp()) {
    AssignError(error_msg, "MTP session requires a loaded predictor");
    return nullptr;
  }
  const Config& c = config();
  if (max_context == 0 || max_context > c.context_length) {
    AssignError(error_msg, "session context exceeds the model context");
    return nullptr;
  }
  s->max_context_ = max_context;
  // Before sparse attention starts, pooling can lag by indexer_top_k
  // rows. Afterwards only an incomplete block precedes the current batch.
  // Completed block keys remain in block_k; their raw rows are dead.
  s->index_capacity_ = IndexerCapacity(c, options_.max_batch, max_context);
  s->linear_.resize(c.num_layers);
  s->attention_.resize(c.num_layers);
  auto& a = s->allocations_;
  const std::size_t kv_row = c.AttentionKvDim();
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  const std::size_t state_elems = static_cast<std::size_t>(c.ssm_num_v_heads) *
                                  c.ssm_head_dim * c.ssm_head_dim;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (c.IsLinearLayer(il)) {
      auto& l = s->linear_[il];
      l.conv_state =
          Alloc<float>(a, conv_elems, error_msg, &s->allocated_bytes_);
      l.state = Alloc<float>(a, state_elems, error_msg, &s->allocated_bytes_);
      if (KeepsRowLog()) {
        l.log_inputs =
            Alloc<float>(a, RowLogFloats(), error_msg, &s->allocated_bytes_);
        if (l.log_inputs != nullptr) {
          l.log_learned =
              l.log_inputs + kLogSlots * std::size_t{c.SsmConvChannels()};
        }
      }
    } else {
      auto& at = s->attention_[il];
      at.k_cache =
          Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                        error_msg, &s->allocated_bytes_);
      at.v_cache =
          Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                        error_msg, &s->allocated_bytes_);
      at.index_k = Alloc<float>(
          a, static_cast<std::size_t>(s->index_capacity_) * c.indexer_head_dim,
          error_msg, &s->allocated_bytes_);
      at.block_k = Alloc<__half>(
          a,
          static_cast<std::size_t>(max_context / c.compress_ratio + 1) *
              c.indexer_head_dim,
          error_msg, &s->allocated_bytes_);
    }
  }
  if (c.ple_layer >= 0) {
    const std::size_t hist =
        static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
    s->ple_history_ = Alloc<float>(a, hist, error_msg, &s->allocated_bytes_);
  }
  s->control_ = Alloc<Session::Control>(a, 1, error_msg, &s->allocated_bytes_);
  if (s->control_ != nullptr) {
    for (auto& l : s->linear_)
      l.place = &s->control_->recurrent;
  }
  if (split_.copy != nullptr) {
    s->split_input_ = Alloc<std::uint8_t>(
        a, qfn_mmq_q8_1_bytes(kVecBatch, static_cast<int>(c.hidden_size)),
        error_msg, &s->allocated_bytes_);
  }
  if (s->mtp_enabled_) {
    s->mtp_.target_hidden = Alloc<float>(
        a, static_cast<std::size_t>(options_.max_speculative) * c.HcDim(),
        error_msg, &s->allocated_bytes_);
    s->mtp_.k_cache =
        Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                      error_msg, &s->allocated_bytes_);
    s->mtp_.v_cache =
        Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                      error_msg, &s->allocated_bytes_);
    s->mtp_.index_k =
        Alloc<float>(a, std::size_t{s->index_capacity_} * c.indexer_head_dim,
                     error_msg, &s->allocated_bytes_);
    s->mtp_.block_k = Alloc<__half>(
        a, std::size_t{max_context / c.compress_ratio + 1} * c.indexer_head_dim,
        error_msg, &s->allocated_bytes_);
    s->mtp_.h = Alloc<float>(a, c.HcDim(), error_msg, &s->allocated_bytes_);
    if (!model_->draft_output().empty()) {
      s->mtp_.draft_rows = Alloc<std::uint8_t>(
          a, std::size_t{kMtpDraftExtraRows} * model_->draft_row_bytes() + 4096,
          error_msg, &s->allocated_bytes_);
      s->mtp_.draft_ids = Alloc<std::int32_t>(a, kMtpDraftExtraRows, error_msg,
                                              &s->allocated_bytes_);
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  // The zero fills above run on the null stream; nothing may read the new
  // buffers until they have landed.
  if (!Check(hipDeviceSynchronize(), "session init", error_msg)) {
    return nullptr;
  }
  // The table starts with the special tokens; every other slot is empty.
  if (s->mtp_.draft_rows != nullptr &&
      (!ClearDraftRows(*s, 0, error_msg) ||
       !AppendDraftRows(*s, 0, model_->draft_specials(), error_msg) ||
       !Check(hipStreamSynchronize(stream_), "draft table init", error_msg))) {
    return nullptr;
  }
  return s;
}

bool Executor::AppendDraftRows(Session& session, std::uint32_t first,
                               std::span<const std::int32_t> ids,
                               std::string* error_msg) const {
  if (ids.empty())
    return true;
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr ||
      first > kMtpDraftExtraRows || ids.size() > kMtpDraftExtraRows - first) {
    AssignError(error_msg, "invalid draft table append");
    return false;
  }
  // Rows come from the head the drafts read (draft_head()).
  const auto& output = model_->draft_head();
  const std::size_t row_bytes = model_->draft_row_bytes();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= output.rows) {
      AssignError(error_msg, "draft table token out of range");
      return false;
    }
    // The ID goes by value, so no host buffer has to outlive the call.
    if (!Check(superroc::hip::DirectMemcpyAsync(
                   session.mtp_.draft_rows + (first + i) * row_bytes,
                   static_cast<const std::uint8_t*>(output.data) +
                       static_cast<std::size_t>(ids[i]) * row_bytes,
                   row_bytes, hipMemcpyDeviceToDevice, stream_),
               "draft table row", error_msg) ||
        !Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + first + i),
                                 ids[i], 1, stream_),
               "draft table id", error_msg))
      return false;
  }
  return true;
}

bool Executor::ClearDraftRows(Session& session, std::uint32_t first,
                              std::string* error_msg) const {
  if (session.owner_ != this || session.mtp_.draft_ids == nullptr ||
      first > kMtpDraftExtraRows) {
    AssignError(error_msg, "invalid draft table clear");
    return false;
  }
  // Stale rows stay; an ID of -1 masks the slot.
  return first == kMtpDraftExtraRows ||
         Check(
             hipMemsetAsync(session.mtp_.draft_ids + first, 0xFF,
                            (kMtpDraftExtraRows - first) * sizeof(std::int32_t),
                            stream_),
             "draft table clear", error_msg);
}

DeviceTensor Executor::DraftTable(const Session& session) const noexcept {
  // The table's rows are copies of draft_head() rows, so its format and row
  // size are that head's.
  DeviceTensor table = model_->draft_head();
  table.data = session.mtp_.draft_rows;
  table.rows = kMtpDraftExtraRows;
  return table;
}

bool Executor::DraftLogits(const Session& session, const float* x,
                           float* logits, std::string* error_msg,
                           std::uint32_t rows64) const {
  auto prefix = model_->draft_output();
  if (rows64)
    prefix.rows = rows64;
  const auto& proj = model_->compact_proj();
  const auto& compact = model_->compact_head();
  const auto& head = model_->output();
  draft_estimate_used_ = false;
  // The compact head ranks the prefix rows; only the best compact_count_
  // are scored exactly, the rest read -infinity (compact_head.hpp).
  const auto table = DraftTable(session);
  constexpr int common = 4096;
  const bool coarse = draft_rank_columns_ && prefix.rows == kMtpDraftVocab &&
                      prefix.cols == 2560 && !rows64;
  if (coarse) {
    // Always compute the common rows and the request extension exactly.
    const auto* tail = static_cast<const std::uint8_t*>(prefix.data) +
                       common * model_->draft_row_bytes();
    const int count = std::min<int>(CompactHeadK(), prefix.rows - common);
    const int type = static_cast<int>(prefix.type);
    if (superroc_fp4_compact_logits(
            type, tail, tail, x, x, 2560, draft_rank_columns_,
            prefix.rows - common, count, s_.compact_xq, s_.compact_xd,
            s_.compact_xq, s_.compact_xd, s_.compact_scores, s_.compact_ids,
            logits + common, stream_) ||
        superroc_fp4_gemv_q8_m(type, prefix.data, s_.compact_xq, s_.compact_xd,
                               logits, 2560, common, 1, stream_) ||
        superroc_fp4_gemv_q8_m(type, table.data, s_.compact_xq, s_.compact_xd,
                               logits + prefix.rows, 2560, table.rows, 1,
                               stream_)) {
      AssignError(error_msg, "coarse draft projection failed");
      return false;
    }
    static const int logged = std::fprintf(
        stderr, "SUPERROC_FN_DRAFT_RANK columns=%u common=%d exact=%d\n",
        draft_rank_columns_, common, count);
    (void)logged;
  } else if (compact_count_ != 0 && compact.rows == prefix.rows &&
             proj.cols == prefix.cols && compact.cols == proj.rows &&
             (prefix.type == GgmlType::kQ4_0_ROCMFP4 ||
              prefix.type == GgmlType::kQ4_0_ROCMFP4_FAST)) {
    static const bool said = [&] {
      std::fprintf(stderr,
                   "SUPERROC_FN_COMPACT_HEAD 1 rows=%u r=%u K=%u "
                   "(the other draft prefix rows read -inf)\n",
                   prefix.rows, compact.cols, compact_count_);
      return true;
    }();
    (void)said;
    if (!Dense(proj, x, s_.compact_z, 1, error_msg))
      return false;
    if (superroc_fp4_compact_logits(
            static_cast<int>(prefix.type), prefix.data, compact.data, x,
            s_.compact_z, static_cast<int>(prefix.cols),
            static_cast<int>(compact.cols), static_cast<int>(prefix.rows),
            static_cast<int>(compact_count_), s_.compact_xq, s_.compact_xd,
            s_.compact_zq, s_.compact_zd, s_.compact_scores, s_.compact_ids,
            logits, stream_) != SUPERROC_FP4_OK) {
      AssignError(error_msg, "compact draft head failed");
      return false;
    }
  } else if (draft_estimate_now_ && prefix.data == head.data &&
             prefix.type == GgmlType::kQ6_K && prefix.cols == head.cols) {
    // The prefix rows are the trunk head's first rows: rank them by their
    // two-bit estimates. The target still verifies every drafted token.
    draft_estimate_used_ = true;
    Q8Input q;
    if (!Quantize(x, 1, prefix.cols, &q, error_msg) || q.data == nullptr ||
        !SplitHeadEstimate(
            split_.copy, q.data, logits, static_cast<int>(prefix.rows),
            static_cast<int>(prefix.cols), split_.scratch, stream_)) {
      AssignError(error_msg, "draft head estimate failed");
      return false;
    }
  } else if (!Dense(prefix, x, logits, 1, error_msg)) {
    return false;
  }
  if (!coarse && !Dense(table, x, logits + prefix.rows, 1, error_msg))
    return false;
  MaskDraftLogits(logits + prefix.rows, session.mtp_.draft_ids,
                  kMtpDraftExtraRows, stream_,
                  static_cast<std::int32_t>(rows64));
  return true;
}

bool Executor::EnsureRollback(Session& session, std::uint32_t depth,
                              std::string* error_msg) const {
  if (depth <= session.rollback_depth_)
    return true;
  if (depth >= options_.max_speculative ||
      depth > std::size(session.ple_snapshots_.rows) ||
      session.spec_tokens_ != 0) {
    AssignError(error_msg, "invalid rollback allocation depth");
    return false;
  }
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t linear =
      c.num_layers - c.num_layers / c.full_attention_interval;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  session.rollback_allocations_.reserve(depth);
  session.ngram_snapshots_.resize(depth);
  const std::size_t full_state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  for (auto row = session.rollback_depth_; row < depth; ++row) {
    const auto state = GdnRollbackRowFloats(row, c.ssm_num_k_heads,
                                            c.ssm_num_v_heads, c.ssm_head_dim);
    // Row 0 also holds each layer's second full state buffer. A session with
    // row logs has nothing to roll back in its linear layers.
    const auto bytes =
        KeepsRowLog()
            ? std::max<std::size_t>(ple, 4) * sizeof(float)
            : (linear * (conv + state + (row == 0 ? full_state : 0)) + ple) *
                  sizeof(float);
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, bytes), "rollback allocation",
               error_msg))
      return false;
    session.rollback_allocations_.push_back(allocation);
    session.rollback_bytes_ += bytes;
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il) || KeepsRowLog())
        continue;
      session.linear_[il].conv_snapshots.rows[row] = next;
      next += conv;
      session.linear_[il].state_snapshots.rows[row] = next;
      next += state;
      if (row == 0) {
        session.linear_[il].state_next = next;
        next += full_state;
      }
    }
    if (ple != 0) {
      session.ple_snapshots_.rows[row] = next;
    }
    session.rollback_depth_ = row + 1;
  }
  return true;
}

void Executor::ReserveRollback(Session& session, std::uint32_t depth) const {
  session.rollback_reserved_ =
      static_cast<std::uint32_t>(RowsWithRollback(session, depth + 1)) - 1;
}

std::size_t Executor::RowsWithRollback(Session& session,
                                       std::size_t rows) const {
  if (rows <= 1 ||
      EnsureRollback(session, static_cast<std::uint32_t>(rows) - 1, nullptr))
    return rows;
  (void)hipGetLastError();  // answered here, not an error of a launch
  return std::min<std::size_t>(rows, session.rollback_depth_ + 1);
}

std::size_t Executor::SessionBytes(
    core::SessionMode mode, std::uint32_t max_context,
    std::uint32_t rollback_depth) const noexcept {
  const auto& c = config();
  const std::size_t attention = c.num_layers / c.full_attention_interval;
  const std::size_t linear = c.num_layers - attention;
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const std::size_t kv =
      2 * std::size_t{max_context} * c.AttentionKvDim() * sizeof(__half);
  const std::size_t index =
      std::size_t{IndexerCapacity(c, options_.max_batch, max_context)} *
          c.indexer_head_dim * sizeof(float) +
      std::size_t{max_context / c.compress_ratio + 1} * c.indexer_head_dim *
          sizeof(__half);
  // The second state buffer plus one compact row per rollback depth.
  const auto rollback_state =
      rollback_depth == 0
          ? 0
          : state + rollback_depth * GdnRollbackRowFloats(1, c.ssm_num_k_heads,
                                                          c.ssm_num_v_heads,
                                                          c.ssm_head_dim);
  std::size_t iq4xs = 0;
  {
    const bool has_iq4xs = HasIq4xsExperts();
    if (has_iq4xs) {
      const std::size_t slots_cap =
          static_cast<std::size_t>(options_.max_batch) * 8;
      const std::size_t map = slots_cap * 64;
      const std::size_t x_half_elems =
          std::max(static_cast<std::size_t>(options_.max_batch) * c.hidden_size,
                   slots_cap * static_cast<std::size_t>(c.expert_ff));
      iq4xs =
          (slots_cap + static_cast<std::size_t>(c.num_experts) + 1 + 2 * map) *
              sizeof(std::int32_t) +
          (x_half_elems + slots_cap * c.hidden_size) * sizeof(__half);
    }
  }
  const auto recurrent =
      KeepsRowLog() ? linear * (conv + state + RowLogFloats()) +
                          std::max<std::size_t>(ple, 4) * rollback_depth + ple
                    : (linear * conv + ple) * (rollback_depth + 1) +
                          linear * (state + rollback_state);
  return recurrent * sizeof(float) + attention * (kv + index) +
         sizeof(Session::Control) +
         (split_.copy != nullptr
              ? qfn_mmq_q8_1_bytes(kVecBatch, static_cast<int>(c.hidden_size))
              : 0) +
         (mode == core::SessionMode::kSpeculative
              ? kv + index +
                    std::size_t{options_.max_speculative + 1} * c.HcDim() *
                        sizeof(float) +
                    (model_->draft_output().empty()
                         ? 0
                         : std::size_t{kMtpDraftExtraRows} *
                                   (model_->draft_row_bytes() +
                                    sizeof(std::int32_t)) +
                               4096)
              : 0) +
         iq4xs;
}

std::size_t Executor::DeferredScratchBytes() const {
  const auto& c = config();
  std::size_t bytes = batch_logits_ == nullptr
                          ? std::size_t{8} *
                                std::min(8U, options_.max_logit_rows) *
                                c.vocab_size * sizeof(float)
                          : 0;
  bytes += BatchAttentionBytes();
  const auto linear = c.num_layers - c.num_layers / c.full_attention_interval;
  const auto conv = std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const auto state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const auto ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const auto mutable_bytes = (linear * (conv + state) + ple) * sizeof(float);
  // Each in-pass checkpoint view freezes into its own lazily allocated
  // arena. The second exists only for the late prompt checkpoint, so it is
  // counted only when that is switched on.
  const auto view_bytes =
      mutable_bytes + (has_mtp() ? std::size_t{options_.max_speculative} *
                                       c.HcDim() * sizeof(float)
                                 : 0);
  if (!checkpoint_storage_[0]) {
    bytes += view_bytes;
  }
  if (!checkpoint_storage_[1] && LateCheckpointEnabled()) {
    bytes += view_bytes;
  }
  if (has_mtp() && CacheInPassGridEnabled(c.hidden_size)) {
    for (std::uint32_t i = 0; i < kMaxGridViews; ++i) {
      if (!checkpoint_storage_[2 + i])
        bytes += view_bytes;
    }
  }
  // Committed spare blocks for captures, whether or not they exist yet.
  return bytes + SnapshotAllocator::SpareBytes(mutable_bytes);
}

/// Column-tile width for the routed expert GEMMs: the tile at or above twice
/// the mean bucket, so most experts fit one tile with little padding.
int RoutedTileCols(std::uint32_t n_tokens, std::uint32_t n_used,
                   std::uint32_t n_experts) {
  const std::uint32_t mean =
      std::max<std::uint32_t>(1, n_tokens * n_used / std::max(n_experts, 1u));
  for (int cols = 16; cols < 80; cols += 16) {
    if (static_cast<std::uint32_t>(cols) >= 2 * mean) {
      return cols;
    }
  }
  return 80;
}

const void* Executor::ReadyQ8(const float* x, std::uint32_t n_tokens,
                              std::uint32_t k) const {
  for (const ReadyRows* r : {&xn_q8_ready_, &mixed_q8_ready_}) {
    if (r->src != nullptr && r->src == x && r->n == n_tokens && r->k == k) {
      return r->data;
    }
  }
  return nullptr;
}

void Executor::DropReadyQ8() const {
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  mixed_fp4_src_ = nullptr;
  mixed_fp4_n_ = 0;
}

bool Executor::ReadyFp4Mixed(const float* x, std::uint32_t n_tokens,
                             std::uint32_t k) const {
  return mixed_fp4_src_ != nullptr && mixed_fp4_src_ == x &&
         mixed_fp4_n_ == n_tokens && k == config().hidden_size;
}

bool Executor::Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                        Q8Input* q, std::string* error_msg) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  if (MatrixRows(n_tokens)) {
    return true;  // the tiled path quantizes per call
  }
  if (const void* ready = ReadyQ8(x, n_tokens, k)) {
    q->data = ready;
    return true;
  }
  // Two slots alternate, so an input stays valid across one other
  // quantization; captured graphs replay the same alternation.
  void* slot = s_.x_q8[q8_slot_];
  q8_slot_ ^= 1u;
  if (qfn_mmq_quantize_q8_1(x, slot, static_cast<int>(n_tokens),
                            static_cast<int>(k), stream_) != 0) {
    AssignError(error_msg, "activation quantization failed");
    return false;
  }
  q->data = slot;
  return true;
}

bool Executor::QuantizeFp4(const float* x, std::uint32_t n_tokens,
                           std::uint32_t k, Q8Input* q,
                           std::string* error_msg) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  q->fp4_q = nullptr;
  q->fp4_d = nullptr;
  // Wide batches and shapes the narrow route declines keep Dense's own paths.
  if (MatrixRows(n_tokens) || n_tokens == 0 || n_tokens > kVecBatch ||
      k % 32 != 0) {
    return true;
  }
  // The mix epilogue already quantized these rows (SUPERROC_FN_MIX_FP4Q8).
  if (MixFp4Q8() && ReadyFp4Mixed(x, n_tokens, k)) {
    q->fp4_q = s_.mixed_fp4_q;
    q->fp4_d = s_.mixed_fp4_d;
    return true;
  }
  if (superroc_fp4_quant_m(x, static_cast<int>(n_tokens), static_cast<int>(k),
                           stream_, &q->fp4_q, &q->fp4_d) != SUPERROC_FP4_OK) {
    AssignError(error_msg, "FP4 activation quantization failed");
    return false;
  }
  return true;
}

bool Executor::Dense(const DeviceTensor& w, const Q8Input& q, float* out,
                     std::string* error_msg) const {
  // An input quantized only for the Q8_0 tier may still have its FP4 form
  // ready from the mix epilogue (SUPERROC_FN_MIX_FP4Q8).
  const std::int8_t* fp4_q = q.fp4_q;
  const float* fp4_d = q.fp4_d;
  if (fp4_q == nullptr && MixFp4Q8() && IsFp4(w.type) &&
      ReadyFp4Mixed(q.x, q.n, q.k)) {
    fp4_q = s_.mixed_fp4_q;
    fp4_d = s_.mixed_fp4_d;
  }
  if (fp4_q != nullptr && IsFp4(w.type)) {
    if (w.cols != q.k) {
      AssignError(error_msg, "FP4 quantized input width mismatch");
      return false;
    }
    if (superroc_fp4_gemv_q8_m(static_cast<int>(w.type), w.data, fp4_q, fp4_d,
                               out, static_cast<int>(w.cols),
                               static_cast<int>(w.rows), static_cast<int>(q.n),
                               stream_) != SUPERROC_FP4_OK) {
      AssignError(error_msg, "FP4 GEMV failed");
      return false;
    }
    return true;
  }
  if (w.type == GgmlType::kQ5_0_ROCMFP5 && fp4_q != nullptr && w.cols == q.k) {
    if (!superroc::core::Fp5DenseRows(
            w.data, fp4_q, fp4_d, out, static_cast<int>(w.cols),
            static_cast<int>(w.rows), static_cast<int>(q.n), stream_)) {
      AssignError(error_msg, "ROCmFP5 GEMV failed");
      return false;
    }
    return true;
  }
  if (IsDenseKQuant(w.type) && w.type != GgmlType::kQ6_K && q.data != nullptr &&
      w.experts == 1 && w.cols == q.k && q.n > 0 && q.n <= kVecBatch &&
      w.cols % 256 == 0) {
    if (qfn_mmq_kquant_dense_vec_preq(static_cast<int>(w.type), w.data, q.data,
                                      out, static_cast<int>(w.rows),
                                      static_cast<int>(q.n),
                                      static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "K-quant GEMV failed");
      return false;
    }
    return true;
  }
  if (w.type == GgmlType::kQ8_0 && q.data != nullptr) {
    if (w.cols != q.k) {
      AssignError(error_msg, "quantized input width mismatch");
      return false;
    }
    if (qfn_mmq_q8_0_dense_vec_preq(
            w.data, nullptr, q.data, out, static_cast<int>(w.rows),
            static_cast<int>(q.n), static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "Q8_0 GEMV failed");
      return false;
    }
    return true;
  }
  return Dense(w, q.x, out, q.n, error_msg);
}

bool Executor::GatedDense(const DeviceTensor& up, const DeviceTensor& gate,
                          const float* x, float* out, std::uint32_t n_tokens,
                          const DeviceTensor* down,
                          std::string* error_msg) const {
  // Decode and verification use the same fused projections and activation.
  // A different SwiGLU rounding can change later activation quantization.
  if (!MatrixRows(n_tokens) && up.type == GgmlType::kQ8_0 &&
      gate.type == GgmlType::kQ8_0 && up.rows == gate.rows &&
      up.cols == gate.cols) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, up.cols, &xq, error_msg)) {
      return false;
    }
    if (qfn_mmq_q8_0_dense_vec_preq(up.data, gate.data, xq.data, out,
                                    static_cast<int>(up.rows),
                                    static_cast<int>(n_tokens),
                                    static_cast<int>(up.cols), stream_) != 0) {
      AssignError(error_msg, "gated Q8_0 GEMV failed");
      return false;
    }
    return true;
  }
  // Qwen4 Q4_K_M's shared expert (Q4_K gate and up): one gated routed-vector
  // launch for the pair and its SwiGLU on a decode batch.
  if (!MatrixRows(n_tokens) && n_tokens != 0 && n_tokens <= kVecBatch &&
      IsDenseKQuant(up.type) && up.type == gate.type && up.rows == gate.rows &&
      up.cols == gate.cols && up.experts == 1 && gate.experts == 1 &&
      up.cols % 256 == 0) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, up.cols, &xq, error_msg) || xq.data == nullptr) {
      AssignError(error_msg, "K-quant activation quantization failed");
      return false;
    }
    if (qfn_mmq_kquant_gated_dense_vec_preq(
            static_cast<int>(up.type), gate.data, up.data, xq.data, out,
            static_cast<int>(up.rows), static_cast<int>(n_tokens),
            static_cast<int>(up.cols), stream_) != 0) {
      AssignError(error_msg, "gated K-quant GEMV failed");
      return false;
    }
    return true;
  }
  // FP4 gate and up read one activation, and the routed experts read it next.
  fp4_x_ready_ = nullptr;
  if (!MatrixRows(n_tokens) && n_tokens != 0 && n_tokens <= kVecBatch &&
      IsFp4(up.type) && IsFp4(gate.type) && up.cols == gate.cols &&
      up.cols % 32 == 0 && up.rows == gate.rows) {
    const int n = static_cast<int>(n_tokens);
    const int k = static_cast<int>(up.cols);
    // SUPERROC_FN_Q8FOLD: the mix epilogue already wrote x's FP4 rows; the
    // routed experts then read the same rows (fp4_x_ready_ stays null).
    const bool mixed =
        Q8Fold() && MixFp4Q8() && ReadyFp4Mixed(x, n_tokens, up.cols);
    const std::int8_t* xq = mixed ? s_.mixed_fp4_q : s_.fp4_x_q;
    const float* xd = mixed ? s_.mixed_fp4_d : s_.fp4_x_d;
    if ((!mixed && superroc_fp4_quant_to(x, n, k, s_.fp4_x_q, s_.fp4_x_d,
                                         stream_) != SUPERROC_FP4_OK) ||
        superroc_fp4_gemv_q8_m(static_cast<int>(gate.type), gate.data, xq, xd,
                               out, k, static_cast<int>(gate.rows), n,
                               stream_) != SUPERROC_FP4_OK ||
        superroc_fp4_gemv_q8_m(static_cast<int>(up.type), up.data, xq, xd,
                               s_.shexp_gate, k, static_cast<int>(up.rows), n,
                               stream_) != SUPERROC_FP4_OK) {
      AssignError(error_msg, "FP4 gated GEMV failed");
      return false;
    }
    fp4_x_ready_ = mixed ? nullptr : x;
    const std::size_t count = static_cast<std::size_t>(n_tokens) * up.rows;
    // SUPERROC_FN_Q8FOLD: the SwiGLU also writes the Q8_1 rows the FP4
    // down projection reads (Moe hands them to Dense).
    if (Q8Fold() && out == s_.shexp_up && down != nullptr &&
        IsFp4(down->type) && down->cols == up.rows && up.rows % 32 == 0 &&
        !FnInt4Applies(*down, n_tokens) &&
        SwigluFp4Q8(out, s_.shexp_gate, count, s_.shexp_fp4_q, s_.shexp_fp4_d,
                    stream_)) {
      shexp_fp4_src_ = out;
      shexp_fp4_n_ = n_tokens;
    } else {
      Swiglu(out, s_.shexp_gate, count, stream_);
    }
    return true;
  }
  // The 4-bit route's pair form, when the down projection that follows
  // reads the F16 SwiGLU rows it leaves (the F16 and FP4 shared-expert
  // down legs both read s_.shexp_half).
  if (down != nullptr && down->cols == up.rows &&
      (DenseF16Route(*down, n_tokens) || Fp4SharedDownF16(*down, n_tokens))) {
    bool handled = false;
    if (!FnInt4Gated(up, gate, x, n_tokens, error_msg, &handled)) {
      return false;
    }
    if (handled) {
      return true;
    }
  }
  // Q8_0 gate and up of a wide batch whose down projection reads F16 rows:
  // one launch forms both projections and SwiGLU, writing the F16 rows the
  // separate projections and SwigluHalf would (same K order and rounding).
  if (down != nullptr && down->cols == up.rows && MatrixRows(n_tokens) &&
      !compact_prompt_group && n_tokens >= 96 &&
      n_tokens <= options_.max_batch && gate.type == GgmlType::kQ8_0 &&
      up.type == GgmlType::kQ8_0 && gate.rows == up.rows &&
      gate.cols == up.cols && gate.experts == 1 && up.experts == 1 &&
      up.rows % 64 == 0 && up.cols % 32 == 0 &&
      !DenseF16Route(gate, n_tokens) && !DenseF16Route(up, n_tokens) &&
      !FnInt4Applies(gate, n_tokens) && !FnInt4Applies(up, n_tokens) &&
      DenseF16Route(*down, n_tokens)) {
    if (!(q8t_src_ == x && q8t_rows_ == n_tokens && q8t_cols_ == up.cols)) {
      QuantizeQ8Tiled(x, s_.x_q8t, n_tokens, up.cols, stream_);
      q8t_src_ = x;
      q8t_rows_ = n_tokens;
      q8t_cols_ = up.cols;
    }
    if (W8A8SwigluHalfGemm(gate.data, up.data, s_.x_q8t, s_.shexp_half,
                           n_tokens, up.rows, up.cols, stream_)) {
      shexp_half_ready_ = true;
      return true;
    }
  }
  // Swiglu is in place over its first operand.
  if (!Dense(gate, x, out, n_tokens, error_msg) ||
      !Dense(up, x, s_.shexp_gate, n_tokens, error_msg)) {
    return false;
  }
  // A wide batch writes the down projection's staged input directly (the
  // F32 rows are read by nothing else): F16 rows for the F16 route, else
  // the tiled Q8 layout; the cache lets Dense skip its activation pass.
  if (down != nullptr && down->cols == up.rows && MatrixRows(n_tokens) &&
      n_tokens <= options_.max_batch) {
    if (DenseF16Route(*down, n_tokens)) {
      // A private F16 buffer: s_.x_half keeps the narrowed token rows the
      // router left there, which the routed experts read next.
      SwigluHalf(out, s_.shexp_gate, s_.shexp_half,
                 static_cast<std::size_t>(n_tokens) * up.rows, stream_);
      shexp_half_ready_ = true;
      return true;
    }
    if (Fp4SharedDownF16(*down, n_tokens)) {
      // The same private buffer for the FP4 F16 kernel.
      const auto count = static_cast<std::size_t>(n_tokens) * up.rows;
      Swiglu(out, s_.shexp_gate, count, stream_);
      NarrowActivations(out, s_.shexp_half, false, count, stream_);
      shexp_half_ready_ = true;
      return true;
    }
    if (down->type == GgmlType::kQ8_0 &&
        SwigluQ8Tiled(out, s_.shexp_gate, s_.x_q8t, n_tokens, up.rows,
                      stream_)) {
      q8t_src_ = out;
      q8t_rows_ = n_tokens;
      q8t_cols_ = up.rows;
      return true;
    }
  }
  Swiglu(out, s_.shexp_gate, static_cast<std::size_t>(n_tokens) * up.rows,
         stream_);
  return true;
}

bool Executor::FnInt4Applies(const DeviceTensor& w,
                             std::uint32_t n_tokens) const {
  if (int4_ == nullptr || !prefill_phase || n_tokens < 512 ||
      n_tokens > options_.max_batch || w.cols != int4_->cols) {
    return false;
  }
  const Int4State::Entry* e = int4_->Find(w);
  // The shared pair runs through FnInt4Gated, never singly.
  return e != nullptr && e->kind != superroc::hip::detail::kFnInt4ShexpGate &&
         e->kind != superroc::hip::detail::kFnInt4ShexpUp;
}

bool Executor::FnInt4Dense(const DeviceTensor& w, const float* x, float* out,
                           std::uint32_t n_tokens,
                           std::string* /*error_msg*/) const {
  const Int4State::Entry& e = *int4_->Find(w);
  const Int4State::Input& in = int4_->GetInput(e);
  const Int4State::Matrix& a = int4_->GetMatrix(w);
  PrepareHalfInput(x, n_tokens, w.cols);
  int4_->Pack(e, x, s_.x_half, n_tokens, stream_);
  superroc::hip::LaunchInt4GemmStore(a.w, int4_->x4, a.scale, int4_->xs,
                                     in.shifts, out, n_tokens, w.rows, in.k_out,
                                     stream_);
  return true;
}

bool Executor::FnInt4Gated(const DeviceTensor& up, const DeviceTensor& gate,
                           const float* x, std::uint32_t n_tokens,
                           std::string* /*error_msg*/, bool* handled) const {
  *handled = false;
  if (int4_ == nullptr || !prefill_phase || n_tokens < 512 ||
      n_tokens > options_.max_batch || gate.cols != int4_->cols ||
      up.cols != gate.cols || up.rows != gate.rows) {
    return true;
  }
  const Int4State::Entry* ge = int4_->Find(gate);
  const Int4State::Entry* ue = int4_->Find(up);
  if (ge == nullptr || ue == nullptr || ge->layer != ue->layer ||
      ge->kind != superroc::hip::detail::kFnInt4ShexpGate ||
      ue->kind != superroc::hip::detail::kFnInt4ShexpUp) {
    return true;
  }
  const Int4State::Input& in = int4_->GetInput(*ge);
  const Int4State::Matrix& g = int4_->GetMatrix(gate);
  const Int4State::Matrix& u = int4_->GetMatrix(up);
  PrepareHalfInput(x, n_tokens, gate.cols);
  int4_->Pack(*ge, x, s_.x_half, n_tokens, stream_);
  superroc::hip::LaunchInt4GemmPair(g.w, u.w, int4_->x4, g.scale, u.scale,
                                    int4_->xs, in.shifts, s_.shexp_half,
                                    n_tokens, gate.rows, in.k_out, stream_);
  shexp_half_ready_ = true;
  *handled = true;
  return true;
}

std::uint32_t Executor::HalfPitch(std::uint32_t rows,
                                  std::uint32_t cols) const {
  return pitched_half_ && cols == config().hidden_size &&
                 rows >= kWidePrefillRows
             ? cols + kHalfRowPad
             : cols;
}

std::uint32_t Executor::NormPitch(std::uint32_t rows) const {
  const Config& c = config();
  return pitched_half_ && c.hidden_size == 2560 && c.hc_count == 4 &&
                 rows >= kWidePrefillRows
             ? c.HcDim() + kNormRowPad
             : c.HcDim();
}

void Executor::PrepareHalfInput(const float* x, std::uint32_t rows,
                                std::uint32_t cols, bool pitched,
                                bool bf16) const {
  if (half_src_ == x && half_rows_ == rows && half_cols_ == cols &&
      half_bf16_ == bf16 && (pitched || half_pitch_ == cols)) {
    return;
  }
  if (x == half_alone_)
    throw std::logic_error("prompt rows exist in half precision only");
  half_pitch_ = pitched ? HalfPitch(rows, cols) : cols;
  if (half_pitch_ == cols)
    NarrowActivations(x, s_.x_half, bf16, static_cast<std::size_t>(rows) * cols,
                      stream_);
  else
    NarrowRows(x, s_.x_half, bf16, rows, cols, half_pitch_, stream_);
  half_src_ = x;
  half_rows_ = rows;
  half_cols_ = cols;
  half_bf16_ = bf16;
}

bool Executor::ExpertsTakePitch(const DeviceLayer& l,
                                std::uint32_t n_tokens) const {
  const Config& c = config();
  if (n_tokens < kWidePrefillRows || c.num_experts > 1024 ||
      RoutedTileRows(static_cast<std::size_t>(n_tokens) * ActiveExperts(), c) !=
          kRoutedTileRowsWide) {
    return false;
  }
  if (IsFp4(l.ffn_gate_exps.type) || IsFastExpert(l.ffn_gate_exps.type) ||
      IsFp4(l.ffn_gate_low.type) || IsFastExpert(l.ffn_gate_low.type))
    return true;
  return !HasRoutedHalf(l) &&
         (l.ffn_gate_exps.type == GgmlType::kQ4_K ||
          l.ffn_gate_exps.type == GgmlType::kQ5_K) &&
         KqDownRoute(l, c) && KqDownReg();
}

bool Executor::DenseF16Route(const DeviceTensor& w,
                             std::uint32_t n_tokens) const {
  return w.type == GgmlType::kQ8_0 && MatrixRows(n_tokens) &&
         w.rows >= kDenseF16MinRows && w.cols <= kDenseF16MaxCols &&
         w.cols <= model_->max_half_cols();
}

/// FP4 dense prefill route. Default (unset/empty/anything but
/// "w8a8"): the F16 WMMA kernel; "w8a8" restores the superroc_fp4 W8A8 route
/// exactly.
bool Fp4PrefillF16() {
  static const bool enabled = [] {
    const char* e = std::getenv("LFN_FP4_PREFILL");
    return e == nullptr || e[0] == 0 || std::strcmp(e, "w8a8") != 0;
  }();
  return enabled;
}

bool Executor::ReadsHalfRows(const DeviceTensor& w,
                             std::uint32_t n_tokens) const {
  if (!MatrixRows(n_tokens) || n_tokens < kTileRows ||
      n_tokens > options_.max_batch || w.cols != config().hidden_size ||
      w.cols > model_->max_half_cols()) {
    return false;
  }
  if (IsFp4(w.type)) {
    return Fp4PrefillF16() && w.cols % 32 == 0;
  }
  return w.type == GgmlType::kF16 || DenseF16Route(w, n_tokens);
}

bool Executor::Fp4MixHalfOnly(const DeviceLayer& l,
                              std::uint32_t n_tokens) const {
  if (l.linear) {
    return l.ssm_in.empty() && IsFp4(l.ssm_qkv.type) &&
           IsFp4(l.ssm_gate.type) && ReadsHalfRows(l.ssm_qkv, n_tokens) &&
           ReadsHalfRows(l.ssm_gate, n_tokens) &&
           ReadsHalfRows(l.ssm_alpha_beta, n_tokens);
  }
  return l.attn_qkv.empty() && IsFp4(l.attn_q.type) &&
         ReadsHalfRows(l.attn_q, n_tokens) &&
         ReadsHalfRows(l.attn_k, n_tokens) &&
         ReadsHalfRows(l.attn_v, n_tokens) &&
         ReadsHalfRows(l.indexer_k, n_tokens) &&
         ReadsHalfRows(l.indexer_q, n_tokens);
}

bool Executor::Fp4SharedDownF16(const DeviceTensor& down,
                                std::uint32_t n_tokens) const {
  return IsFp4(down.type) && Fp4PrefillF16() && MatrixRows(n_tokens) &&
         n_tokens >= kTileRows && n_tokens <= options_.max_batch &&
         down.cols % 32 == 0 && down.cols <= model_->max_half_cols() &&
         down.cols != 320 && !(down.rows == 2560 && down.cols == 6144);
}

bool Executor::Fp4FfnHalfOnly(const DeviceLayer& l,
                              std::uint32_t n_tokens) const {
  return WmmaExperts(l, n_tokens) &&
         (IsFp4(l.ffn_gate_exps.type) || IsFastExpert(l.ffn_gate_exps.type) ||
          IsFp4(l.ffn_gate_low.type) || IsFastExpert(l.ffn_gate_low.type)) &&
         ReadsHalfRows(l.router, n_tokens) &&
         ReadsHalfRows(l.shexp_gate, n_tokens) &&
         ReadsHalfRows(l.shexp_up, n_tokens) &&
         l.shexp_down.cols == l.shexp_up.rows &&
         Fp4SharedDownF16(l.shexp_down, n_tokens);
}

bool Executor::Dense(const DeviceTensor& w, const float* x, float* out,
                     std::uint32_t n_tokens, std::string* error_msg,
                     std::int64_t position) const {
  if (FnInt4Applies(w, n_tokens)) {
    return FnInt4Dense(w, x, out, n_tokens, error_msg);
  }
  if (w.type == GgmlType::kQ8_0) {
    if (!MatrixRows(n_tokens)) {
      Q8Input q;
      return Quantize(x, n_tokens, w.cols, &q, error_msg) &&
             Dense(w, q, out, error_msg);
    }
    // Wide batches: the F16 route for the shapes it wins (F16 rows in
    // s_.x_half, often left there by a producer), else activations
    // quantized per 32-wide block into the tiled layout and the int8 WMMA
    // GEMM. Both staging buffers hold max_batch rows; a wider call (the
    // draft block folds its streams into rows) runs in pieces.
    const bool f16 = DenseF16Route(w, n_tokens);
    const std::uint32_t piece = static_cast<std::uint32_t>(options_.max_batch);
    for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
      const std::uint32_t rows = std::min(piece, n_tokens - r0);
      // The staging buffer may already hold this input (a producer wrote
      // it, or the previous projection read the same rows).
      const float* src = x + static_cast<std::size_t>(r0) * w.cols;
      if (f16) {
        PrepareHalfInput(src, rows, w.cols, w.cols == 2048 || w.cols == 2560);
        if (!DenseF16Gemm(w.data, static_cast<const __half*>(s_.x_half),
                          out + static_cast<std::size_t>(r0) * w.rows, rows,
                          w.rows, w.cols, stream_, half_pitch_)) {
          AssignError(error_msg, "dense F16 GEMM failed");
          return false;
        }
        continue;
      }
      if (!(q8t_src_ == src && q8t_rows_ == rows && q8t_cols_ == w.cols)) {
        QuantizeQ8Tiled(src, s_.x_q8t, rows, w.cols, stream_);
        q8t_src_ = src;
        q8t_rows_ = rows;
        q8t_cols_ = w.cols;
      }
      if (!W8A8Gemm(w.data, s_.x_q8t,
                    out + static_cast<std::size_t>(r0) * w.rows, rows, w.rows,
                    w.cols, stream_)) {
        AssignError(error_msg, "W8A8 GEMM failed");
        return false;
      }
    }
    return true;
  }
  if (w.type == GgmlType::kQ5_0_ROCMFP5) {
    return Fp5Dense(w, x, out, n_tokens, error_msg);
  }
  // Stock K-quant dense projections on wide batches (SUPERROC_FN_KQ_DENSE).
  if (KqDense() &&
      (w.type == GgmlType::kQ4_K || w.type == GgmlType::kQ5_K ||
       w.type == GgmlType::kQ6_K) &&
      w.experts == 1 && MatrixRows(n_tokens) && n_tokens >= kTileRows &&
      n_tokens <= options_.max_batch && w.cols <= model_->max_half_cols() &&
      superroc_kq_routed_supported(static_cast<int>(w.type), 64, w.rows,
                                   w.cols) != 0) {
    static bool said = false;
    if (!said) {
      said = true;
      std::fprintf(stderr,
                   "SUPERROC_FN_KQ_DENSE on (K-quant dense projections on "
                   "the F16 matrix-core route; =0 keeps the Q8_1 tiles; "
                   "first: type %d, %zu x %zu)\n",
                   static_cast<int>(w.type), static_cast<std::size_t>(w.rows),
                   static_cast<std::size_t>(w.cols));
    }
    PrepareHalfInput(x, n_tokens, w.cols);
    if (superroc_kq_dense_f16(static_cast<int>(w.type), w.data,
                              static_cast<const __half*>(s_.x_half), out,
                              n_tokens, w.rows, w.cols, stream_) != 0) {
      AssignError(error_msg, "K-quant F16 dense GEMM failed");
      return false;
    }
    return true;
  }
  // Qwen4 Q4_K_M dense Q4_K/Q5_K projections: the vendored mmvq kernel on
  // narrow batches, mmq tiles on wide ones.
  if ((w.type == GgmlType::kQ4_K || w.type == GgmlType::kQ5_K) &&
      w.experts == 1 && w.cols % 256 == 0) {
    if (n_tokens == 0) {
      return true;
    }
    if (!MatrixRows(n_tokens) && n_tokens <= kVecBatch) {
      Q8Input q;
      if (!Quantize(x, n_tokens, w.cols, &q, error_msg) || q.data == nullptr) {
        AssignError(error_msg, "K-quant activation quantization failed");
        return false;
      }
      if (qfn_mmq_kquant_dense_vec_preq(
              static_cast<int>(w.type), w.data, q.data, out,
              static_cast<int>(w.rows), static_cast<int>(n_tokens),
              static_cast<int>(w.cols), stream_) != 0) {
        AssignError(error_msg, "K-quant GEMV failed");
        return false;
      }
      return true;
    }
    if (qfn_mmq_kquant_dense(static_cast<int>(w.type), w.data, x, out,
                             static_cast<int>(w.rows),
                             static_cast<int>(n_tokens),
                             static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "K-quant GEMM failed");
      return false;
    }
    return true;
  }
  // The ROC artifact's Q6_K output.weight stays quantized on device
  // (see device_model.cpp). Narrow batches run the vendored Q6_K MMVQ GEMV
  // over the same Q8_1 activations as the Q8_0 path. GEMV-only:
  // no engine path issues wider head calls (n_logits <= max_logit_rows),
  // and DenseBatch chunks wider rows into <= 8-row pieces.
  if (w.type == GgmlType::kQ6_K) {
    if (n_tokens == 0) {
      return true;  // A zero-row call is a no-op.
    }
    if (!MatrixRows(n_tokens) && n_tokens <= kVecBatch && w.cols % 256 == 0) {
      Q8Input q;
      if (!Quantize(x, n_tokens, w.cols, &q, error_msg) || q.data == nullptr) {
        AssignError(error_msg, "Q6_K activation quantization failed");
        return false;
      }
      if (qfn_mmq_q6_K_dense_vec_preq(w.data, q.data, out,
                                      static_cast<int>(w.rows),
                                      static_cast<int>(n_tokens),
                                      static_cast<int>(w.cols), stream_) != 0) {
        AssignError(error_msg, "Q6_K GEMV failed");
        return false;
      }
      return true;
    }
    // Qwen4 Q4_K_M dense Q6_K projections on wide batches: mmq tiles. The
    // narrow leg above is the head's (and theirs).
    if (w.experts == 1 && w.cols % 256 == 0) {
      if (qfn_mmq_kquant_dense(static_cast<int>(w.type), w.data, x, out,
                               static_cast<int>(w.rows),
                               static_cast<int>(n_tokens),
                               static_cast<int>(w.cols), stream_) != 0) {
        AssignError(error_msg, "Q6_K GEMM failed");
        return false;
      }
      return true;
    }
    AssignError(error_msg, "Q6_K head needs a narrow (<= 8-row) batch");
    return false;
  }
  // FLASHNEXT: ROCmFP4 weights (types 100/101) from the ROC artifact.
  // Narrow decode runs Ling's activation-quantised GEMV in <=8-token chunks
  // (Q8_1 activations, y token-major -- same layout as `out`); every wide or
  // prefill batch, and anything the GEMV declines, falls back to the float
  // SmallGemm path. Without this leg the wide branch below would hand FP4
  // bytes to blaslt as if they were F16.
  if (w.type == GgmlType::kQ4_0_ROCMFP4 ||
      w.type == GgmlType::kQ4_0_ROCMFP4_FAST) {
    if (fp4_hc_down_vec_ && !MatrixRows(n_tokens) && n_tokens > 0 &&
        w.type == GgmlType::kQ4_0_ROCMFP4_FAST && w.rows == 320 &&
        w.cols == 10240) {
      Q8Input q;
      if (!Quantize(x, n_tokens, w.cols, &q, error_msg) || q.data == nullptr) {
        AssignError(error_msg, "mixer down activation quantization failed");
        return false;
      }
      if (qfn_mmq_fp4_hc_down_vec_preq(
              w.data, q.data, out, static_cast<int>(n_tokens), stream_) != 0) {
        AssignError(error_msg, "FP4 mixer down GEMV failed");
        return false;
      }
      return true;
    }
    if (!MatrixRows(n_tokens) && n_tokens > 0 && w.rows > 0 &&
        w.cols % 32 == 0) {
      bool launched = true;
      for (std::uint32_t t0 = 0; t0 < n_tokens && launched; t0 += kVecBatch) {
        const int m_chunk =
            static_cast<int>(std::min<std::uint32_t>(kVecBatch, n_tokens - t0));
        launched = superroc_fp4_gemv_m(
                       static_cast<int>(w.type), w.data,
                       x + static_cast<std::size_t>(t0) * w.cols,
                       out + static_cast<std::size_t>(t0) * w.rows,
                       static_cast<int>(w.cols), static_cast<int>(w.rows),
                       m_chunk, stream_) == SUPERROC_FP4_OK;
      }
      if (launched) {
        return true;
      }
    }
    // FLASHNEXT: S8 -- wide/prefill batches take the superroc_fp4 W8A8 WMMA
    // route (float tiled GEMM behind LFN_FP4_PREFILL_W8A8=0). It fails loudly;
    // the float SmallGemm leg stays only for shapes the route declines.
    if (MatrixRows(n_tokens) && n_tokens > 0 && w.rows > 0 &&
        w.cols % 32 == 0) {
      // The F16 WMMA kernel by default; LFN_FP4_PREFILL=w8a8 restores
      // the superroc_fp4 W8A8 route exactly.
      if (Fp4PrefillF16()) {
        return Fp4DenseF16Prefill(w, x, out, n_tokens, error_msg);
      }
      return Fp4DensePrefill(w, x, out, n_tokens, error_msg);
    }
    SmallGemm(w.data, SmallType(w.type), x, out, n_tokens, w.rows, w.cols,
              stream_);
    return true;
  }
  if (!MatrixRows(n_tokens)) {
    SmallGemm(w.data, SmallType(w.type), x, out, n_tokens, w.rows, w.cols,
              stream_);
    return true;
  }
  // Wide batches of the unquantized projections (router, alpha/beta,
  // indexer): out[t][m] = sum_k w[m][k] x[t][k].
  const int m = static_cast<int>(w.rows);
  const int k = static_cast<int>(w.cols);
  const int n = static_cast<int>(n_tokens);
  if (w.type == GgmlType::kF32) {
    const float alpha = 1.0F;
    const float beta = 0.0F;
    if (hipblasSgemm(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, m, n, k, &alpha,
                     static_cast<const float*>(w.data), k, x, k, &beta, out,
                     m) != HIPBLAS_STATUS_SUCCESS) {
      AssignError(error_msg, "hipBLAS GEMM failed");
      return false;
    }
    return true;
  }
  const bool bf16 = w.type == GgmlType::kBF16;
  const hipDataType type = bf16 ? HIP_R_16BF : HIP_R_16F;
  PrepareHalfInput(x, n_tokens, w.cols, BlasLt::TakesPitch(type, m, k), bf16);
  return blaslt_->Gemm(w.data, s_.x_half, out, type, m, n, k, error_msg,
                       half_pitch_, position);
}

// FLASHNEXT: S8. The superroc_fp4 grouped/WMMA entry points launch on the NULL
// stream (they take no hipStream_t). This makes the ordering with `stream_`
// explicit -- drain it, run the NULL-stream body, then make it wait on an
// event -- without a device-wide sync. It also keeps these launches outside
// any captured decode graph (which never covers a wide batch).
bool Executor::Fp4NullStream(const std::function<bool()>& body,
                             std::string* error_msg) const {
  if (fp4_order_ == nullptr) {
    AssignError(error_msg, "fp4 order event is not allocated");
    return false;
  }
  if (!Check(hipStreamSynchronize(stream_), "fp4 prefill drain", error_msg)) {
    return false;
  }
  if (!body()) {
    return false;
  }
  return Check(hipEventRecord(fp4_order_, nullptr), "fp4 order record",
               error_msg) &&
         Check(hipStreamWaitEvent(stream_, fp4_order_, 0), "fp4 order wait",
               error_msg);
}

bool Executor::Fp4Ones(std::uint32_t n, std::string* error_msg) const {
  if (n <= moe_ones_cap_) {
    return true;
  }
  if (moe_ones_ != nullptr) {
    (void)hipFree(moe_ones_);
    moe_ones_ = nullptr;
    moe_ones_cap_ = 0;
  }
  if (!Check(hipMalloc(reinterpret_cast<void**>(&moe_ones_),
                       static_cast<std::size_t>(n) * sizeof(float)),
             "fp4 moe ones", error_msg)) {
    return false;
  }
  std::vector<float> ones(n, 1.0F);
  if (!Check(hipMemcpy(moe_ones_, ones.data(),
                       static_cast<std::size_t>(n) * sizeof(float),
                       hipMemcpyHostToDevice),
             "fp4 moe ones upload", error_msg)) {
    return false;
  }
  moe_ones_cap_ = n;
  return true;
}

/// W8A8 int8-WMMA prefill for FP4 weights (Ling's route).
/// LFN_FP4_PREFILL_W8A8=0 keeps the phase-2 float tiled GEMM -- same grouping,
/// same accumulation order at the block level, and the slower correctness
/// reference.
bool Fp4PrefillW8A8() {
  static const bool enabled = [] {
    const char* e = std::getenv("LFN_FP4_PREFILL_W8A8");
    return e == nullptr || e[0] == 0 || e[0] != '0';
  }();
  return enabled;
}

bool Executor::Fp5Dense(const DeviceTensor& w, const float* x, float* out,
                        std::uint32_t n_tokens, std::string* error_msg) const {
  const bool wide = MatrixRows(n_tokens) && w.cols <= model_->max_half_cols();
  const std::uint32_t piece = wide ? options_.max_batch : kVecBatch;
  for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
    const std::uint32_t rows = std::min(piece, n_tokens - r0);
    const float* src = x + static_cast<std::size_t>(r0) * w.cols;
    float* dst = out + static_cast<std::size_t>(r0) * w.rows;
    bool launched = false;
    if (wide) {
      PrepareHalfInput(src, rows, w.cols, true);
      launched = superroc::core::Fp5DenseGemm(
          w.data, static_cast<const __half*>(s_.x_half), dst, nullptr, rows,
          w.rows, w.cols, half_pitch_, 1U, stream_);
    } else {
      const std::int8_t* codes = nullptr;
      const float* scales = nullptr;
      launched = superroc_fp4_quant_m(src, static_cast<int>(rows),
                                      static_cast<int>(w.cols), stream_, &codes,
                                      &scales) == SUPERROC_FP4_OK &&
                 superroc::core::Fp5DenseRows(
                     w.data, codes, scales, dst, static_cast<int>(w.cols),
                     static_cast<int>(w.rows), static_cast<int>(rows), stream_);
    }
    if (!launched) {
      AssignError(error_msg, "ROCmFP5 dense projection failed");
      return false;
    }
  }
  return true;
}

bool Executor::Fp4DensePrefill(const DeviceTensor& w, const float* x,
                               float* out, std::uint32_t n_tokens,
                               std::string* error_msg) const {
  const int qtype = static_cast<int>(w.type);
  const int k = static_cast<int>(w.cols);
  const int n = static_cast<int>(w.rows);
  if (k % 32 != 0) {
    AssignError(error_msg, "fp4 dense prefill: k is not a multiple of 32");
    return false;
  }
  const std::uint32_t piece = options_.max_batch;
  for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
    const std::uint32_t rows = std::min(piece, n_tokens - r0);
    const float* src = x + static_cast<std::size_t>(r0) * w.cols;
    float* dst = out + static_cast<std::size_t>(r0) * w.rows;
    // A single row belongs to the float kernel.
    if (rows < kTileRows) {
      SmallGemm(w.data, SmallType(w.type), src, dst, rows, w.rows, w.cols,
                stream_);
      continue;
    }
    // LFN_FP4_PREFILL_W8A8=0: Ling's float tiled GEMM, the correctness
    // reference. The WMMA dense kernel's row tile is 128; callers that
    // turn the knob off compare argmax against that reference.
    if (!Fp4PrefillW8A8()) {
      const bool ok = Fp4NullStream(
          [&] {
            return superroc_fp4_gemm_fast(qtype, w.data, src, dst, k, n,
                                          static_cast<int>(rows)) ==
                   SUPERROC_FP4_OK;
          },
          error_msg);
      if (!ok) {
        AssignError(error_msg, "fp4 dense float prefill GEMM failed");
        return false;
      }
      continue;
    }
    const int m = static_cast<int>(rows);
    const bool ok = Fp4NullStream(
        [&] {
          return superroc_fp4_wmma_quant(src, nullptr, nullptr, s_.fp4_q8_act,
                                         m, k) == SUPERROC_FP4_OK &&
                 superroc_fp4_wmma_gemm_dense(qtype, w.data, s_.fp4_q8_act, dst,
                                              k, n, m) == SUPERROC_FP4_OK;
        },
        error_msg);
    if (!ok) {
      AssignError(error_msg, "fp4 dense prefill GEMM failed");
      return false;
    }
  }
  return true;
}

/// F16 WMMA prefill for FP4 weights (types 100/101). Per-shape
/// policy, measured at 2048 tokens on one machine (F16 ms vs superroc_fp4 W8A8
/// ms): 10240x2560 3.02 vs 4.89, 12288x2560 3.54
/// vs 5.87, 6144x2560 1.87 vs 3.02, 2560x6144 1.66 vs 3.07, 640x2560 0.26 vs
/// 0.41, 2560x640 0.24 vs 0.34, 2560x2560 0.70 vs 1.23, 512x2560 0.23 vs
/// 0.37, 128x2560 0.08 vs 0.21, 96x2560 0.08 vs 0.21, 48x2560 0.05 vs 0.20.
/// Fallbacks from the F16 kernel: (a) w.cols past max_half_cols (s_.x_half
/// cannot stage the F16 rows: the 320x10240 mixer down, the 4x10240 inject
/// and 2560x6144 ssm_out/attn_output on ROC, where max_half_cols is 2560);
/// (b) the shallow-K 10240x320 mixer up, where the F16 decode stays exposed
/// (0.84 vs 0.77 W8A8; a BK=4 narrow variant might fix it — future work).
/// 2560x6144 takes the int8 kernel on explicitly quantized
/// input (1.9 vs 2.9 at 2048 tokens); hc_down/inject stay on superroc_fp4 here
/// (their quant costs more than the GEMM saves — the wide mixer legs pass
/// staged input and call the int8/F16 kernels directly).
bool Executor::Fp4DenseF16Prefill(const DeviceTensor& w, const float* x,
                                  float* out, std::uint32_t n_tokens,
                                  std::string* error_msg) const {
  const bool fast = w.type == GgmlType::kQ4_0_ROCMFP4_FAST;
  // Shallow-K wide shapes (hc_up/output_hc_up 10240x320): the F16 decode
  // stays exposed (0.84 vs 0.77 W8A8 per-shape), so they keep superroc_fp4.
  if (w.cols > model_->max_half_cols() || (w.cols == 320 && w.rows >= 10240)) {
    // 2560x6144 (ssm_out/attn_output overflow shapes) takes
    // the int8 kernel on explicitly quantized input (bisection (d)
    // verdict: int8 ships, the F16 arm cost +1.2% chunk-2).
    if (fast && w.rows == 2560 && w.cols == 6144 && n_tokens >= kTileRows &&
        n_tokens <= options_.max_batch && w.cols <= model_->max_q8_cols()) {
      if (!(q8t_src_ == x && q8t_rows_ == n_tokens && q8t_cols_ == w.cols)) {
        QuantizeQ8Tiled(x, s_.x_q8t, n_tokens, w.cols, stream_);
        q8t_src_ = x;
        q8t_rows_ = n_tokens;
        q8t_cols_ = w.cols;
      }
      if (Fp4Int8Gemm(w.data, s_.x_q8t, out, n_tokens, w.rows, w.cols, true,
                      stream_)) {
        return true;
      }
    }
    return Fp4DensePrefill(w, x, out, n_tokens, error_msg);
  }
  const std::uint32_t piece = options_.max_batch;
  for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
    const std::uint32_t rows = std::min(piece, n_tokens - r0);
    const float* src = x + static_cast<std::size_t>(r0) * w.cols;
    float* dst = out + static_cast<std::size_t>(r0) * w.rows;
    // A single row belongs to the float kernel (as in Fp4DensePrefill).
    if (rows < kTileRows) {
      SmallGemm(w.data, SmallType(w.type), src, dst, rows, w.rows, w.cols,
                stream_);
      continue;
    }
    // The staging buffer may already hold this input (a producer wrote
    // it, or the previous projection read the same rows).
    PrepareHalfInput(src, rows, w.cols, true);
    if (!Fp4DenseF16Gemm(w.data, static_cast<const __half*>(s_.x_half), dst,
                         rows, w.rows, w.cols, fast, stream_, kTokGroupDefault,
                         half_pitch_)) {
      AssignError(error_msg, "fp4 dense F16 GEMM failed");
      return false;
    }
  }
  return true;
}

bool Executor::Fp4MoePrefill(const DeviceLayer& l, const float* x, float* out,
                             std::uint32_t n_tokens,
                             std::string* error_msg) const {
  const Config& c = config();
  const int qtype = static_cast<int>(l.ffn_gate_exps.type);
  const int used = static_cast<int>(ActiveExperts());
  const int n_expert = static_cast<int>(c.num_experts);
  const int hidden = static_cast<int>(c.hidden_size);
  const int n_ff = static_cast<int>(c.expert_ff);
  const int n = static_cast<int>(n_tokens);
  const int slots = n * used;
  const std::uint32_t cap =
      static_cast<std::uint32_t>(options_.max_batch) * c.num_experts_file;
  if (n <= 0 || used <= 0 || slots > static_cast<int>(cap)) {
    AssignError(error_msg, "fp4 routed experts: batch exceeds the scratch");
    return false;
  }
  if (hidden % 32 != 0 || n_ff % 32 != 0) {
    AssignError(error_msg, "fp4 routed experts: k is not a multiple of 32");
    return false;
  }
  const std::size_t rb_k = superroc_fp4_row_bytes(qtype, hidden);
  const std::size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
  if (rb_k == 0 || rb_ff == 0) {
    AssignError(error_msg, "fp4 routed experts: unsupported weight layout");
    return false;
  }
  const std::size_t stride_k = static_cast<std::size_t>(n_ff) * rb_k;
  const std::size_t stride_ff = static_cast<std::size_t>(hidden) * rb_ff;
  if (!Fp4Ones(n_tokens, error_msg)) {
    return false;
  }
  // Grouping on the device (the same stable counting sort and 16-token tile
  // prefix the grouped GEMMs are built around). ids/weights are the router's
  // own token-major [n_tokens][used] arrays; the router status word is not
  // produced by RouterTopK, so it is passed as null.
  int hdr[SUPERROC_FP4_LS1_HDR_WORDS] = {0, 0, 0, 0};
  const int grp_capacity =
      slots / static_cast<int>(fp4_group_cap_) + n_expert + 2;
  const bool grouped = Fp4NullStream(
      [&] {
        return superroc_fp4_moe_group_batch(
                   s_.ids, s_.weights, nullptr, n, used, used, n_expert,
                   static_cast<int>(fp4_group_cap_), s_.fp4_slot_tok,
                   s_.fp4_slot_w, s_.fp4_token_slots, s_.fp4_grp_e,
                   s_.fp4_grp_off, s_.fp4_grp_cnt, s_.fp4_grp_zp,
                   s_.fp4_slot_dest, grp_capacity, slots,
                   hdr) == SUPERROC_FP4_OK;
      },
      error_msg);
  if (!grouped) {
    AssignError(error_msg, "fp4 expert grouping failed");
    return false;
  }
  if (hdr[SUPERROC_FP4_LS1_HDR_STATUS] != SUPERROC_FP4_OK) {
    AssignError(error_msg, "fp4 expert grouping rejected the routing");
    return false;
  }
  const int n_groups = hdr[SUPERROC_FP4_LS1_HDR_NGROUPS];
  const int max_cnt = hdr[SUPERROC_FP4_LS1_HDR_MAXCNT];
  const int total_tiles = hdr[SUPERROC_FP4_LS1_HDR_TILES];
  if (n_groups <= 0 || total_tiles <= 0 || max_cnt <= 0 ||
      static_cast<std::uint32_t>(total_tiles) > fp4_tiles_cap_) {
    AssignError(error_msg, "fp4 expert grouping exceeded the tile capacity");
    return false;
  }
  const bool w8a8 = Fp4PrefillW8A8();
  // gate / up write each slot's row at its global slot index, SwiGLU is flat
  // over the slot-major rows, and the down projection applies the router
  // weights as its output scale -- so one gather sums each token's slots in
  // slot order and the epilogue only has to add the shared expert.
  const bool proj_ok = Fp4NullStream(
      [&] {
        if (w8a8) {
          return superroc_fp4_wmma_quant(x, s_.fp4_slot_tok, s_.fp4_slot_dest,
                                         s_.fp4_q8_e, slots,
                                         hidden) == SUPERROC_FP4_OK &&
                 superroc_fp4_wmma_gemm_grp(
                     qtype, l.ffn_gate_exps.data, stride_k, s_.fp4_grp_e,
                     s_.fp4_grp_off, s_.fp4_grp_cnt, s_.fp4_grp_zp, n_groups,
                     total_tiles, s_.fp4_q8_e, s_.gate_e, nullptr, hidden,
                     n_ff) == SUPERROC_FP4_OK &&
                 superroc_fp4_wmma_gemm_grp(
                     qtype, l.ffn_up_exps.data, stride_k, s_.fp4_grp_e,
                     s_.fp4_grp_off, s_.fp4_grp_cnt, s_.fp4_grp_zp, n_groups,
                     total_tiles, s_.fp4_q8_e, s_.up_e, nullptr, hidden,
                     n_ff) == SUPERROC_FP4_OK;
        }
        return superroc_fp4_gemm_grp(
                   qtype, l.ffn_gate_exps.data, stride_k, s_.fp4_grp_e,
                   s_.fp4_grp_off, s_.fp4_grp_cnt, n_groups, x, s_.fp4_slot_tok,
                   s_.gate_e, s_.fp4_ident, nullptr, 0, hidden, n_ff, max_cnt,
                   s_.fp4_grp_zp, total_tiles) == SUPERROC_FP4_OK &&
               superroc_fp4_gemm_grp(
                   qtype, l.ffn_up_exps.data, stride_k, s_.fp4_grp_e,
                   s_.fp4_grp_off, s_.fp4_grp_cnt, n_groups, x, s_.fp4_slot_tok,
                   s_.up_e, s_.fp4_ident, nullptr, 0, hidden, n_ff, max_cnt,
                   s_.fp4_grp_zp, total_tiles) == SUPERROC_FP4_OK;
      },
      error_msg);
  if (!proj_ok) {
    AssignError(error_msg, "fp4 routed gate/up GEMM failed");
    return false;
  }
  Swiglu(s_.gate_e, s_.up_e,
         static_cast<std::size_t>(slots) * static_cast<std::size_t>(n_ff),
         stream_);
  const bool down_ok = Fp4NullStream(
      [&] {
        if (w8a8) {
          return superroc_fp4_wmma_quant(s_.gate_e, nullptr, s_.fp4_slot_dest,
                                         s_.fp4_q8_h, slots,
                                         n_ff) == SUPERROC_FP4_OK &&
                 superroc_fp4_wmma_gemm_grp(
                     qtype, l.ffn_down_exps.data, stride_ff, s_.fp4_grp_e,
                     s_.fp4_grp_off, s_.fp4_grp_cnt, s_.fp4_grp_zp, n_groups,
                     total_tiles, s_.fp4_q8_h, s_.down_e, s_.fp4_slot_w, n_ff,
                     hidden) == SUPERROC_FP4_OK &&
                 superroc_fp4_slot_gather_sum(s_.down_e, s_.fp4_token_slots,
                                              out, used, hidden,
                                              n) == SUPERROC_FP4_OK;
        }
        return superroc_fp4_gemm_grp(
                   qtype, l.ffn_down_exps.data, stride_ff, s_.fp4_grp_e,
                   s_.fp4_grp_off, s_.fp4_grp_cnt, n_groups, s_.gate_e,
                   s_.fp4_ident, s_.down_e, s_.fp4_ident, s_.fp4_slot_w, 0,
                   n_ff, hidden, max_cnt, s_.fp4_grp_zp,
                   total_tiles) == SUPERROC_FP4_OK &&
               superroc_fp4_slot_gather_sum(s_.down_e, s_.fp4_token_slots, out,
                                            used, hidden, n) == SUPERROC_FP4_OK;
      },
      error_msg);
  if (!down_ok) {
    AssignError(error_msg, "fp4 routed down GEMM failed");
    return false;
  }
  // The expert sum is already weighted and gathered into `out`; the epilogue
  // adds the gated shared expert with used=1 and unit weights (the same fold
  // the decode path uses).
  MoeEpilogueVec4(out, moe_ones_, s_.shexp_out, s_.router + c.num_experts,
                  c.num_experts + 1, out, n_tokens, 1, c.hidden_size, stream_);
  return true;
}

void Executor::RoutedHints(const DeviceTensor& w,
                           std::uint32_t n_tokens) const {
  // The column grid is bounded by the largest expert bucket and the tile
  // width fitted to the whole distribution (see RouteHints); the fallback
  // bound is the token count with a tile near twice the mean bucket.
  if (routed_max_rows_ > 0) {
    qfn_mmq_set_routed_max_expert_rows(static_cast<int>(routed_max_rows_));
    qfn_mmq_set_routed_tile_cols(routed_tile_cols_);
    return;
  }
  qfn_mmq_set_routed_max_expert_rows(static_cast<int>(n_tokens));
  qfn_mmq_set_routed_tile_cols(
      RoutedTileCols(n_tokens, ActiveExperts(), w.experts));
}

bool Executor::RouteHints(const DeviceLayer& l, std::uint32_t n_tokens,
                          bool fp4_mapped, std::string* error_msg, bool kq_down,
                          std::uint32_t device_tiles) const {
  // Every column tile past an expert's bucket still costs a dispatch and a
  // full shared-memory reservation, so the grid is cut to the real largest
  // bucket. Counts are downloaded before the shared expert; wait only for
  // that download while the shared expert continues on the same stream.
  const Config& c = config();
  routed_max_rows_ = 0;
  routed_n_tiles_ = 0;
  routed_64_tiles_ = 0;
  routed_pair_tiles_ = 0;
  routed_pair_offset_ = 0;
  routed_pair_tail_ = 0;
  down_wide81_ = gate_wide81_ = 0;
  down_small98_ = gate_small98_ = 0;
  routed_kqd_split_ = false;
  route_plan_ = RoutePlan{};
  route_plan_low_ = RoutePlan{};
  route_plan_high_ = RoutePlan{};
  if (!ExpertMatrixRows(n_tokens)) {
    return true;
  }
  if (device_tiles) {
    // RoutedCompact emits one map for both projections on stream_.
    const bool paired = HasRoutedHalf(l);
    // A preceding wide pass may have left a mapped schedule in the executor.
    routed_mixed_ = false;
    routed_tile_rows_ = paired ? 128 : kRoutedTileRowsNarrow;
    routed_n_tiles_ = device_tiles;
    route_plan_.mixed = false;
    route_plan_.tile_rows = routed_tile_rows_;
    route_plan_.n_tiles = device_tiles;
    route_plan_.written = device_tiles;
    route_plan_.down_offset = 0;
    if (paired)
      return true;
    static const bool reported = [] {
      std::fprintf(stderr, "SUPERROC_Q4_SHORT_ROUTE124 device map BN=16\n");
      return true;
    }();
    (void)reported;
    return true;
  }
  // The shared expert runs behind the download, so a wait that ends a few
  // microseconds late leaves no gap on the GPU.
  if (!Check(n_tokens >= kWidePrefillRows
                 ? superroc::hip::QuietWait(counts_ready_)
                 : hipEventSynchronize(counts_ready_),
             "expert counts", error_msg)) {
    return false;
  }
  // The F16 expert GEMM launches one block per (expert, row tile of its
  // 16-padded bucket): the map is built here and uploaded ahead of the
  // launches on the same stream. Tile heights are multiples of 16, so a
  // bucket's tile count follows from its unpadded rows.
  std::uint32_t max_rows = 0;
  for (std::uint32_t e = 0; e < c.num_experts; ++e) {
    max_rows = std::max(max_rows, counts_host_[e]);
  }
  routed_max_rows_ = std::max<std::uint32_t>(1, max_rows);
  static const bool route_trace = std::getenv("LFN_ROUTE_TRACE") != nullptr;
  if (route_trace) {
    std::uint32_t live = 0;
    std::uint32_t le16 = 0;
    std::uint32_t le32 = 0;
    std::uint32_t le64 = 0;
    std::uint32_t le128 = 0;
    std::uint32_t t128 = 0;
    std::uint32_t t64 = 0;
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      const std::uint32_t r = counts_host_[e];
      t128 += (r + 127) / 128;
      t64 += (r + 63) / 64;
      live += r > 0;
      le16 += r > 0 && r <= 16;
      le32 += r > 16 && r <= 32;
      le64 += r > 32 && r <= 64;
      le128 += r > 64 && r <= 128;
    }
    std::fprintf(stderr,
                 "ROUTETRACE n=%u live=%u of %u le16=%u le32=%u le64=%u "
                 "le128=%u above=%u max=%u t128=%u t64=%u\n",
                 n_tokens, live, c.num_experts, le16, le32, le64, le128,
                 live - le16 - le32 - le64 - le128, max_rows, t128, t64);
  }
  const auto apply = [&](const RoutePlan& plan) {
    routed_mixed_ = plan.mixed;
    routed_tile_rows_ = plan.tile_rows;
    routed_n_tiles_ = plan.n_tiles;
    routed_64_tiles_ = plan.tiles_64;
    routed_pair_offset_ = plan.pair_offset;
    routed_pair_tiles_ = plan.pair_tiles;
    routed_pair_blocks_ = plan.pair_blocks;
    routed_pair_tail_ = plan.pair_tail;
    routed_down_blocks_ = plan.down_blocks;
    mapped_pair_rows_ = plan.mapped_pair_rows;
    gate_wide81_ = plan.gate_wide81;
    down_wide81_ = plan.down_wide81;
    gate_small98_ = plan.gate_small98;
    down_small98_ = plan.down_small98;
    routed_kqd_split_ = plan.kqd_split;
    routed_kqd_light_offset_ = plan.kqd_light_offset;
    routed_kqd_light_tiles_ = plan.kqd_light_tiles;
    routed_kqd_heavy_offset_ = plan.kqd_heavy_offset;
    routed_kqd_heavy_tiles_ = plan.kqd_heavy_tiles;
    routed_kqp_wide_offset_ = plan.kqp_wide_offset;
    routed_kqp_wide_tiles_ = plan.kqp_wide_tiles;
    routed_kqp_tail_offset_ = plan.kqp_tail_offset;
    routed_kqp_tail_tiles_ = plan.kqp_tail_tiles;
  };
  std::uint32_t n_tiles = 0;
  if (TwoLevels(l)) {
    const std::uint32_t high = l.ffn_gate_exps.experts;
    if (counts_level_.size() < c.num_experts) {
      AssignError(error_msg, "two-level experts: count scratch is short");
      return false;
    }
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      counts_level_[e] = e < high ? 0U : counts_host_[e];
    }
    if (!BuildRoutePlan(tiles_host_, tiles_cap_, 0, counts_level_.data(), c,
                        n_tokens, ActiveExperts(), fp4_mapped, kq_down,
                        prefill_phase, &route_plan_low_)) {
      AssignError(error_msg, "routed tile map exceeded its capacity");
      return false;
    }
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      counts_level_[e] = e < high ? counts_host_[e] : 0U;
    }
    if (!BuildRoutePlan(tiles_host_, tiles_cap_, route_plan_low_.written,
                        counts_level_.data(), c, n_tokens, ActiveExperts(),
                        fp4_mapped, kq_down, prefill_phase,
                        &route_plan_high_)) {
      AssignError(error_msg, "routed tile map exceeded its capacity");
      return false;
    }
    n_tiles = route_plan_low_.written + route_plan_high_.written;
    apply(route_plan_low_);
    routed_mixed_ = route_plan_low_.mixed || route_plan_high_.mixed;
    routed_pair_tiles_ =
        route_plan_low_.pair_tiles + route_plan_high_.pair_tiles;
    routed_64_tiles_ = route_plan_low_.tiles_64 + route_plan_high_.tiles_64;
  } else if (!BuildRoutePlan(tiles_host_, tiles_cap_, 0, counts_host_, c,
                             n_tokens, ActiveExperts(), fp4_mapped, kq_down,
                             prefill_phase, &route_plan_)) {
    AssignError(error_msg, "routed tile map exceeded its capacity");
    return false;
  } else {
    apply(route_plan_);
    n_tiles = route_plan_.written;
  }
  routed_tile_cols_ = qfn_mmq_routed_tile_cols_for_counts(
      counts_host_, static_cast<int>(c.num_experts));
  return n_tiles == 0 ||
         Check(superroc::hip::DirectMemcpyAsync(s_.routed_tiles, tiles_host_,
                                                n_tiles * sizeof(std::int32_t),
                                                hipMemcpyHostToDevice, stream_),
               "routed tile map upload", error_msg);
}

bool Executor::HasIq4xsExperts() const {
  return iq4xs_slots_cap_ != 0;
}

bool Executor::ExpertsIq4xs(const DeviceTensor& w, const float* x,
                            const std::int32_t* ids, float* out,
                            std::uint32_t n_rows, std::uint32_t n_used,
                            std::uint32_t n_tokens, std::string* error_msg,
                            bool same_rows) const {
  (void)n_tokens;
  if (!UsesRoutedHalf(w)) {
    AssignError(error_msg, "unsupported routed half weights");
    return false;
  }
  if (n_rows == 0) {
    return true;
  }
  const std::uint64_t slots64 = static_cast<std::uint64_t>(n_rows) * n_used;
  if (slots64 == 0 || slots64 > iq4xs_slots_cap_ || iq4xs_slots_cap_ == 0) {
    AssignError(error_msg, "iq4xs expert rows exceed the scratch");
    return false;
  }
  const std::uint32_t slots = static_cast<std::uint32_t>(slots64);
  const std::uint32_t experts = w.experts;
  if (experts == 0 || experts > 512) {
    AssignError(error_msg, "iq4xs expert count is not served");
    return false;
  }
  if (s_.iq4xs_tiles == nullptr || s_.iq4xs_bounds == nullptr ||
      s_.iq4xs_rows_in == nullptr || s_.iq4xs_rows_out == nullptr ||
      s_.iq4xs_x_half == nullptr || s_.iq4xs_out_half == nullptr) {
    AssignError(error_msg, "iq4xs expert scratch is not allocated");
    return false;
  }
  if (iq4xs_ids_host_.size() < slots || iq4xs_tiles_host_.size() < slots ||
      iq4xs_bounds_host_.size() < static_cast<std::size_t>(experts) + 1 ||
      iq4xs_rows_in_host_.size() < static_cast<std::size_t>(slots) * 64 ||
      iq4xs_rows_out_host_.size() < static_cast<std::size_t>(slots) * 64) {
    AssignError(error_msg, "iq4xs host lists are short");
    return false;
  }
  const std::size_t k = static_cast<std::size_t>(w.cols);
  const std::size_t m = static_cast<std::size_t>(w.rows);
  const bool exact = superroc_kq_routed_forms_on() != 0;
  // The projection on the map and the narrowed rows in the scratch.
  const auto project = [&] {
    const int rc =
        exact ? superroc_kq_routed_step_f16(
                    RoutedType(w), w.data, s_.iq4xs_x_half, s_.iq4xs_tiles,
                    iq4xs_map_tiles_, iq4xs_map_max_rows_, s_.iq4xs_bounds,
                    s_.iq4xs_rows_in, s_.iq4xs_rows_out, s_.iq4xs_out_half, m,
                    k, nullptr, stream_)
              : superroc_kq_routed_f16(
                    RoutedType(w), w.data, s_.iq4xs_x_half, s_.iq4xs_tiles,
                    iq4xs_map_tiles_, 64, s_.iq4xs_bounds, s_.iq4xs_rows_in,
                    s_.iq4xs_rows_out, s_.iq4xs_out_half, m, k, stream_);
    if (rc != 0) {
      AssignError(error_msg, "iq4xs routed GEMM failed");
      return false;
    }
    WidenHalfRows(s_.iq4xs_out_half, out, static_cast<std::size_t>(slots) * m,
                  stream_);
    return true;
  };
  if (same_rows && exact) {
    // The other projection of a gate/up pair: the same rows and routing, so
    // the map and the narrowed rows of the first one stand.
    return project();
  }
  if (!Check(hipStreamSynchronize(stream_), "iq4xs drain", error_msg)) {
    return false;
  }
  if (hipMemcpy(iq4xs_ids_host_.data(), ids,
                static_cast<std::size_t>(slots) * sizeof(std::int32_t),
                hipMemcpyDeviceToHost) != hipSuccess) {
    AssignError(error_msg, "iq4xs ids download failed");
    return false;
  }
  constexpr std::uint32_t kTileRows = 64;
  std::vector<std::uint32_t> counts(static_cast<std::size_t>(experts), 0);
  for (std::uint32_t s = 0; s < slots; ++s) {
    const std::int32_t e = iq4xs_ids_host_[s];
    if (e < 0 || static_cast<std::uint32_t>(e) >= experts) {
      AssignError(error_msg, "iq4xs expert id outside the range");
      return false;
    }
    counts[static_cast<std::uint32_t>(e)]++;
  }
  std::vector<std::uint32_t> starts(static_cast<std::size_t>(experts) + 1, 0);
  for (std::uint32_t e = 0; e < experts; ++e) {
    starts[e + 1] = starts[e] + counts[e];
  }
  std::vector<std::uint32_t> flat(slots);
  std::vector<std::uint32_t> cursor(starts.begin(), starts.end() - 1);
  for (std::uint32_t r = 0; r < n_rows; ++r) {
    for (std::uint32_t u = 0; u < n_used; ++u) {
      const std::uint32_t e = static_cast<std::uint32_t>(
          iq4xs_ids_host_[static_cast<std::size_t>(r) * n_used + u]);
      flat[cursor[e]++] = static_cast<std::uint32_t>(r) * n_used + u;
    }
  }
  std::uint32_t n_tiles = 0;
  std::uint32_t max_rows = 0;
  std::size_t at = 0;
  for (std::uint32_t e = 0; e < experts; ++e) {
    iq4xs_bounds_host_[e] = static_cast<std::int32_t>(at);
    max_rows = std::max(max_rows, counts[e]);
    const std::uint32_t tiles_e = (counts[e] + kTileRows - 1) / kTileRows;
    std::uint32_t done = 0;
    for (std::uint32_t j = 0; j < tiles_e; ++j) {
      iq4xs_tiles_host_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
      const std::uint32_t tile_len =
          exact ? std::min(kTileRows, counts[e] - done) : kTileRows;
      for (std::uint32_t r = 0; r < tile_len; ++r) {
        if (done < counts[e]) {
          const std::uint32_t slot = flat[starts[e] + done++];
          iq4xs_rows_in_host_[at] = static_cast<std::int32_t>(slot / n_used);
          iq4xs_rows_out_host_[at] = static_cast<std::int32_t>(slot);
        } else {
          iq4xs_rows_in_host_[at] = -1;
          iq4xs_rows_out_host_[at] = -1;
        }
        ++at;
      }
    }
  }
  iq4xs_bounds_host_[experts] = static_cast<std::int32_t>(at);
  const std::size_t map_len = at;
  if (!Check(superroc::hip::DirectMemcpyAsync(
                 s_.iq4xs_tiles, iq4xs_tiles_host_.data(),
                 static_cast<std::size_t>(n_tiles) * sizeof(std::int32_t),
                 hipMemcpyHostToDevice, stream_),
             "iq4xs tile upload", error_msg) ||
      !Check(superroc::hip::DirectMemcpyAsync(
                 s_.iq4xs_bounds, iq4xs_bounds_host_.data(),
                 (static_cast<std::size_t>(experts) + 1) * sizeof(std::int32_t),
                 hipMemcpyHostToDevice, stream_),
             "iq4xs bound upload", error_msg) ||
      !Check(superroc::hip::DirectMemcpyAsync(s_.iq4xs_rows_in,
                                              iq4xs_rows_in_host_.data(),
                                              map_len * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice, stream_),
             "iq4xs row upload", error_msg) ||
      !Check(superroc::hip::DirectMemcpyAsync(s_.iq4xs_rows_out,
                                              iq4xs_rows_out_host_.data(),
                                              map_len * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice, stream_),
             "iq4xs row upload", error_msg)) {
    return false;
  }
  iq4xs_map_tiles_ = n_tiles;
  iq4xs_map_max_rows_ = max_rows;
  NarrowActivations(x, s_.iq4xs_x_half, false,
                    static_cast<std::size_t>(n_rows) * k, stream_);
  return project();
}

bool Executor::Experts(const DeviceTensor& w, const float* x,
                       const std::int32_t* ids, float* out,
                       std::uint32_t n_rows, std::uint32_t n_used,
                       std::uint32_t n_tokens, std::string* error_msg) const {
  if (UsesRoutedHalf(w) && (ExpertMatrixRows(n_tokens) || !RoutedVector(w))) {
    return ExpertsIq4xs(w, x, ids, out, n_rows, n_used, n_tokens, error_msg);
  }
  const int M = static_cast<int>(w.rows);
  const int K = static_cast<int>(w.cols);
  const int E = static_cast<int>(w.experts);
  const int T = static_cast<int>(n_rows);
  const int U = static_cast<int>(n_used);
  // The vector entries loop over column chunks, so the decode-time down
  // projection (top-k rows, one expert each) stays on them as well.
  // Verification keeps the same quantization and reduction as single-token
  // decoding even when top-k expansion produces more than 32 slot rows.
  const bool tiled =
      (prefill_phase || n_rows > 4 * kVecBatch) && MatrixRows(n_tokens);
  if (tiled && !RoutedVector(w)) {
    RoutedHints(w, n_tokens);
  }
  int rc = -1;
  if (!tiled || RoutedVector(w)) {
    rc = qfn_mmq_moe_vec(RoutedType(w), w.data, x, ids, out, M, K, T, E, U,
                         stream_);
  } else {
    switch (w.type) {
      case GgmlType::kQ4_K:
        rc = qfn_mmq_q4_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ5_K:
        rc = qfn_mmq_q5_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ6_K:  // Qwen4 Q4_K_M down experts
        rc = qfn_mmq_q6_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ5_1:
        rc = qfn_mmq_q5_1_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ8_0:
        rc = qfn_mmq_q8_0_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      default:
        break;
    }
  }
  if (rc != 0) {
    AssignError(error_msg, "expert GEMM failed");
    return false;
  }
  return true;
}

bool Executor::GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                            const float* x, const std::int32_t* ids, float* out,
                            std::uint32_t n_tokens, std::uint32_t n_used,
                            std::string* error_msg) const {
  const bool vector_pair =
      !ExpertMatrixRows(n_tokens) && RoutedVector(a) && RoutedVector(b);
  if (UsesRoutedHalf(a) && UsesRoutedHalf(b) && !vector_pair) {
    if (a.rows != b.rows || a.cols != b.cols || a.experts != b.experts) {
      AssignError(error_msg, "iq4xs gate/up shapes differ");
      return false;
    }
    if (!ExpertsIq4xs(a, x, ids, out, n_tokens, n_used, n_tokens, error_msg) ||
        !ExpertsIq4xs(b, x, ids, s_.up_e, n_tokens, n_used, n_tokens, error_msg,
                      true)) {
      return false;
    }
    Swiglu(out, s_.up_e, static_cast<std::size_t>(n_tokens) * n_used * a.rows,
           stream_);
    return true;
  }
  const bool same_shape = RoutedType(a) == RoutedType(b) && a.rows == b.rows &&
                          a.cols == b.cols && a.experts == b.experts;
  if (same_shape && (vector_pair ||
                     (!MatrixRows(n_tokens) && n_used <= 32 &&
                      (a.type == GgmlType::kQ4_K || a.type == GgmlType::kQ5_K ||
                       a.type == GgmlType::kQ8_0)))) {
    // The shared expert quantized the same rows (or their producer did).
    const void* ready = ReadyQ8(x, n_tokens, a.cols);
    if ((ready != nullptr
             ? qfn_mmq_moe_gated_vec_preq(
                   RoutedType(a), a.data, b.data, ready, ids, out,
                   static_cast<int>(a.rows), static_cast<int>(a.cols),
                   static_cast<int>(n_tokens), static_cast<int>(a.experts),
                   static_cast<int>(n_used), stream_)
             : qfn_mmq_moe_gated_vec(
                   RoutedType(a), a.data, b.data, x, ids, out,
                   static_cast<int>(a.rows), static_cast<int>(a.cols),
                   static_cast<int>(n_tokens), static_cast<int>(a.experts),
                   static_cast<int>(n_used), stream_)) != 0) {
      AssignError(error_msg, "gated expert vector projection failed");
      return false;
    }
    return true;
  }
  if (!ExpertMatrixRows(n_tokens) && same_shape) {
    if (qfn_mmq_moe_vec(RoutedType(a), a.data, x, ids, out,
                        static_cast<int>(a.rows), static_cast<int>(a.cols),
                        static_cast<int>(n_tokens), static_cast<int>(a.experts),
                        static_cast<int>(n_used), stream_, b.data,
                        s_.up_e) != 0) {
      AssignError(error_msg, "expert vector pair GEMM failed");
      return false;
    }
  } else if (same_shape && a.type == GgmlType::kQ4_K) {
    // The wide Q4_K path shares its gather and tiled quantization as well.
    RoutedHints(a, n_tokens);
    if (qfn_mmq_q4_K_moe_pair_unique(
            a.data, b.data, x, ids, out, s_.up_e, static_cast<int>(a.rows),
            static_cast<int>(a.cols), static_cast<int>(n_tokens),
            static_cast<int>(a.experts), static_cast<int>(n_used),
            stream_) != 0) {
      AssignError(error_msg, "expert pair GEMM failed");
      return false;
    }
  } else if (!Experts(a, x, ids, out, n_tokens, n_used, n_tokens, error_msg) ||
             !Experts(b, x, ids, s_.up_e, n_tokens, n_used, n_tokens,
                      error_msg)) {
    return false;
  }
  Swiglu(out, s_.up_e, static_cast<std::size_t>(n_tokens) * n_used * a.rows,
         stream_);
  return true;
}

namespace {

/// A mixer's F32 inject weights, which its combine can apply (see Combine).
const float* InjectWeights(const DeviceMixer& m) {
  return !m.inject.empty() && m.inject.type == GgmlType::kF32 ? m.inject.f32()
                                                              : nullptr;
}

}  // namespace

void* Executor::Res16(const float* res, std::uint32_t n_tokens) const {
  if (!res16_on_ || res < res16_base_ || !MatrixRows(n_tokens)) {
    return nullptr;
  }
  const Config& c = config();
  const auto row = static_cast<std::size_t>(res - res16_base_) / c.HcDim();
  if (row + n_tokens > res16_rows_) {
    return nullptr;
  }
  const std::size_t count = std::size_t{res16_rows_} * c.HcDim();
  if (!res16_live_) {
    NarrowResidual(res16_base_, s_.res16, count, stream_);
    res16_live_ = true;
  }
  return static_cast<std::uint16_t*>(s_.res16) + (row * c.HcDim());
}

float* Executor::InvRmsAt(const float* res) const {
  if (s_.inv_rms == nullptr || res16_base_ == nullptr || res < res16_base_)
    return nullptr;
  const auto row =
      static_cast<std::size_t>(res - res16_base_) / config().HcDim();
  return s_.inv_rms + row * 4;
}

bool Executor::SettleHalfRows(std::uint32_t n_tokens) const {
  const std::size_t count = std::size_t{n_tokens} * config().hidden_size;
  const auto widen = [&](float* rows, bool* half) {
    if (!std::exchange(*half, false))
      return true;
    // The mixed rows are dead between a block and the next mixer.
    WidenHalfRows(reinterpret_cast<const __half*>(rows), s_.mixed, count,
                  stream_);
    return hipMemcpyAsync(rows, s_.mixed, count * sizeof(float),
                          hipMemcpyDeviceToDevice, stream_) == hipSuccess;
  };
  const bool block = widen(s_.block_out, &half_block_);
  return widen(s_.shexp_out, &half_shexp_) && block;
}

void Executor::SettleRes16() const {
  if (!res16_live_) {
    return;
  }
  res16_live_ = false;
  WidenResidual(s_.res16, res16_base_,
                std::size_t{res16_rows_} * config().HcDim(), stream_);
}

void Executor::Combine(float* res, const float* gamma, std::uint32_t n_tokens,
                       const float* inject_w, const DeviceMixer* next63) const {
  const Config& c = config();
  packed63_ = nullptr;
  inject_fused_ = nullptr;
  inv_rms_ready_ = false;
  inv_rms_ptr_ = nullptr;
  inv_rms_res_ = nullptr;
  inv_rms_gamma_ = nullptr;
  inv_rms_block_ = nullptr;
  inv_rms_w_ = nullptr;
  // Wide batches hand the next mixer an F16 norm for its epilogue and the
  // same norm quantized into the tiled Q8 layout for its W8A8 down
  // projection: half the bytes for the combine and the epilogue, and no
  // separate activation pass for the projection.
  xn_half_ = wide_mixer_ && MatrixRows(n_tokens) && gamma != nullptr;
  norm_pitch_ = c.HcDim();
  xn_q8_ready_ = {};  // s_.xn is rewritten (or left stale) below
  // So are the staged copies an earlier projection of s_.xn left.
  if (q8t_src_ == s_.xn)
    q8t_src_ = nullptr;
  if (half_src_ == s_.xn)
    half_src_ = nullptr;
  // The next mixer's inject pass reads only the F16 norm written here. The
  // combine writes those partials in place over the logits it reads: each
  // token's block stays inside its own rows only while this mixer left as
  // many partials per logit as the next one gets (a mixer whose inject is
  // a projection leaves one).
  const float* fused_inject =
      !compact_prompt_group && xn_half_ && n_tokens >= 96 &&
              inject_parts_ == HcInjectPartsVec4(c.hidden_size)
          ? inject_w
          : nullptr;
  // 1 = MoE -> next attention, 2 = both, 3 = attention -> FFN.
  const unsigned pack_mode = PackMode63();
  // A short final panel need not disable PACK63 on all previous panels.
  // Padded rows are private to the independent HC projection. Real sequence
  // lengths, routing, attention, snapshots and recurrent state never change.
  static const bool ragged106 = LfnEnvExact1("SUPERROC_Q4_RAGGED106");
  // PAD128 extends the same treatment to a whole pass: an unaligned prompt
  // whose padded row count fits the batch buffers is packed aligned over the
  // padded rows, so no tail panel remains and the F16 handoff stays usable
  // (the launch still covers every token in one call).
  const auto full106 = AlignedRows(n_tokens, options_.max_batch) & ~127u;
  const auto tail106 = n_tokens > full106 ? n_tokens - full106 : 0U;
  const bool partial106 = ragged106 && tail106 && n_tokens >= 512 &&
                          options_.max_batch >= 128 &&
                          full106 <= options_.max_batch - 128 &&
                          pack_mode == 2 && next63 && next63->down91;
  const auto tail_buffer = [&]() -> void* {
    return static_cast<std::uint8_t*>(s_.xn_q8t) + Q8TiledBytes(full106, 8192);
  };
  const auto clear_panel = [&] {
    if (!tail106)
      return true;
    // The two projection kernels stage a whole final panel. Zero the final
    // scratch panel before its real rows are written on the same stream.
    return hipMemsetAsync(tail_buffer(), 0, Q8TiledBytes(128, 8192), stream_) ==
           hipSuccess;
  };
  const bool pack_ok =
      pack_mode && prefill_phase && next63 && fused_inject &&
      inject_parts_ == 2 && n_tokens >= 128 && (!tail106 || partial106) &&
      n_tokens <= options_.max_batch && c.hidden_size == 2048 &&
      c.hidden_size <= model_->max_half_cols() && c.hc_low_rank == 256 &&
      c.hc_count == 4 && c.num_layers == 40 && c.num_experts == 256 &&
      ActiveExperts() == 8 && PfHcMix2048() &&
      next63->down.type == GgmlType::kQ8_0 && next63->down.rows == 256 &&
      next63->down.cols == 8192 && next63->up.type == GgmlType::kQ8_0 &&
      next63->up.rows == 8192 && next63->up.cols == 256;
  // Whether the next mixer can rebuild the norm rows a combine leaves out:
  // its fused projection is then their only reader.
  const bool rebuild_ok =
      prefill_phase && next63 && fused_inject && c.hc_count == 4 &&
      ((c.hidden_size == 2048 && inject_parts_ == 2 && c.hc_low_rank == 256 &&
        ActiveExperts() == 8 && PfHcMix2048()) ||
       (c.hidden_size == 2560 && inject_parts_ == 3 && c.hc_low_rank == 320)) &&
      s_.xn_q8t != nullptr && next63->up.type == GgmlType::kQ8_0 &&
      next63->up.rows == c.HcDim() && next63->up.cols == c.hc_low_rank;
  // Only the two combines that skip the norm rows read F16 rows.
  if (!rebuild_ok || pack_mode != 0 || InvRmsAt(res) == nullptr)
    (void)SettleHalfRows(n_tokens);
  const auto hand_on = [&](float* inv, const void* rows, bool defers) {
    inv_rms_ready_ = true;
    inv_rms_half_ = defers && half_block_;
    inv_rms_ptr_ = inv;
    inv_rms_res_ = rows;
    inv_rms_gamma_ = gamma;
    inv_rms_block_ = defers ? s_.block_out : nullptr;
    inv_rms_w_ = defers ? s_.hc_defer_w : nullptr;
  };
  const auto publish63 = [&] {
    packed63_ = next63;
    packed_rows63_ = n_tokens;
    inject_fused_ = fused_inject;
  };
  const bool defer = defer_residual_;
  defer_residual_ = false;
  const bool deferred = res_deferred_;
  res_deferred_ = false;
  const bool fuse_moe = moe_fuse_pending_;
  moe_fuse_pending_ = false;
  const bool fuse_moe8 = moe8_fuse_pending_;
  moe8_fuse_pending_ = false;
  if (moe_pending_) {
    // The MoE epilogue was deferred to this combine (see Moe), and with it
    // the previous combine's residual update when that was deferred too.
    moe_pending_ = false;
    const bool striped = moe_striped_;
    moe_striped_ = false;
    const auto* down = reinterpret_cast<const __half*>(s_.down_e);
    // The second half of float scratch is free for a plain F16 fallback.
    auto undo_stripe = [&] {
      auto* plain = reinterpret_cast<__half*>(s_.down_e) +
                    std::size_t{n_tokens} * 8 * 2048;
      UnstripeQ4(down, plain, n_tokens, stream_);
      down = plain;
    };
    const float* fused_w = deferred ? fused_inject : nullptr;
    void* const res16 =
        wide_mixer_ && MatrixRows(n_tokens) ? Res16(res, n_tokens) : nullptr;
    // A missing inject matrix (e.g. final layer) still uses the original
    // fused epilogue. Falling back to a separate sum changes rounding.
    if (pack_ok && pack_mode != 3 && !striped && fused_w && clear_panel()) {
      static const bool log = [] {
        std::fprintf(stderr, "Q4_PACK63 moe down=Q8_0 rows=multiple128\n");
        return true;
      }();
      (void)log;
      // A ragged tail still needs the F16 rows, so the handoff covers a call
      // only when every token is in this launch.
      float* const inv = tail106 == 0 ? InvRmsAt(res) : nullptr;
      const bool handed = pack63::Moe(
          res, down, s_.weights, s_.shexp_out, s_.router + c.num_experts,
          s_.inject, gamma, s_.xn_half, s_.xn_q8t, full106, c.rms_eps, stream_,
          s_.block_out, s_.hc_defer_w, fused_w, s_.inject,
          fused_w == next63->inject.f32() ? next63->inject85 : nullptr, false,
          res16, inv);
      if (tail106) {
        // The final 1..127 rows use the original one-token kernel in Moe.
        // Start on a full Q8 tile so the local row indices stay aligned.
        const std::size_t i = full106;
        pack63::Moe(
            res + i * 8192, down + i * 8 * 2048, s_.weights + i * 8,
            s_.shexp_out + i * 2048, s_.router + 256 + i * 257,
            s_.inject + i * 8, gamma, s_.xn_half + i * 8192, tail_buffer(),
            tail106, c.rms_eps, stream_, s_.block_out + i * 2048,
            s_.hc_defer_w + i * 4, fused_w, s_.inject + i * 8, nullptr, false,
            res16 == nullptr ? nullptr
                             : static_cast<std::uint16_t*>(res16) + i * 8192);
      }
      if (handed) {
        inv_rms_ready_ = true;
        inv_rms_ptr_ = inv;
        inv_rms_res_ = res16;
        inv_rms_gamma_ = gamma;
      }
      publish63();
      return;
    }
    if (half_block_ != half_shexp_)
      (void)SettleHalfRows(n_tokens);
    if (res16 != nullptr && !striped && fused_w != nullptr && rebuild_ok) {
      if (float* const inv = InvRmsAt(res);
          inv != nullptr &&
          HcCombineMoeF16Res(
              res16, down, s_.weights, s_.shexp_out, s_.router + c.num_experts,
              c.num_experts + 1, ActiveExperts(), s_.inject, inject_parts_,
              gamma, s_.xn_half, s_.xn_q8t, n_tokens, c.hidden_size, c.hc_count,
              c.rms_eps, stream_, s_.block_out, s_.hc_defer_w, s_.inject,
              fused_w, inv, half_shexp_)) {
        half_block_ = half_shexp_ = false;
        hand_on(inv, res16, false);
        inject_fused_ = fused_w;
        return;
      }
    }
    (void)SettleHalfRows(n_tokens);
    const bool direct_stripe =
        striped && res16 == nullptr && fused_w != nullptr;
    if (striped && !direct_stripe)
      undo_stripe();
    if (res16 != nullptr
            ? HcCombineMoeF16Res(
                  res16, down, s_.weights, s_.shexp_out,
                  s_.router + c.num_experts, c.num_experts + 1, ActiveExperts(),
                  s_.inject, inject_parts_, gamma, s_.xn_half, s_.xn_q8t,
                  n_tokens, c.hidden_size, c.hc_count, c.rms_eps, stream_,
                  deferred ? s_.block_out : nullptr,
                  deferred ? s_.hc_defer_w : nullptr, s_.inject, fused_w)
            : wide_mixer_ && MatrixRows(n_tokens) &&
                  HcCombineMoeF16(res, down, s_.weights, s_.shexp_out,
                                  s_.router + c.num_experts, c.num_experts + 1,
                                  ActiveExperts(), s_.inject, inject_parts_,
                                  gamma, s_.xn_half, s_.xn_q8t, n_tokens,
                                  c.hidden_size, c.hc_count, c.rms_eps, stream_,
                                  deferred ? s_.block_out : nullptr,
                                  deferred ? s_.hc_defer_w : nullptr, s_.inject,
                                  fused_w, direct_stripe,
                                  NormPitch(n_tokens))) {
      if (res16 == nullptr)
        norm_pitch_ = NormPitch(n_tokens);
      inject_fused_ = fused_w;
      return;
    }
    if (direct_stripe)
      undo_stripe();
    if (deferred) {
      if (res16 != nullptr) {
        HcApplyDeferredRes(res16, s_.block_out, s_.hc_defer_w, n_tokens,
                           c.hidden_size, stream_);
      } else {
        HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens,
                        c.hidden_size, stream_);
      }
    }
    MoeEpilogueVec4F16(down, s_.weights, s_.shexp_out,
                       s_.router + c.num_experts, c.num_experts + 1,
                       s_.block_out, n_tokens, ActiveExperts(), c.hidden_size,
                       stream_);
  }
  // The BF16 residual, when this combine keeps it (wide routes only).
  void* const res16 =
      xn_half_ || (wide_mixer_ && deferred && MatrixRows(n_tokens))
          ? Res16(res, n_tokens)
          : nullptr;
  if (deferred) {
    // Only a fused MoE combine follows a deferring one; settle the update
    // before anything else reads the residual.
    if (res16 != nullptr) {
      HcApplyDeferredRes(res16, s_.block_out, s_.hc_defer_w, n_tokens,
                         c.hidden_size, stream_);
    } else {
      SettleRes16();
      HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                      stream_);
    }
  }
  if (xn_half_) {
    // The FFN combine that follows rereads this block output (42 MB at
    // 4,096 tokens) instead of this combine writing the residual and the
    // next reading it back (168 MB each).
    const bool defer_now = defer && c.hc_count == 4;
    if (pack_ok && pack_mode != 1 && defer_now && clear_panel()) {
      static const bool log = [] {
        std::fprintf(stderr, "Q4_PACK63 vec down=Q8_0 rows=multiple128\n");
        return true;
      }();
      (void)log;
      if (res16 == nullptr)
        SettleRes16();
      float* const inv = tail106 == 0 ? InvRmsAt(res) : nullptr;
      const bool handed = pack63::Vec(
          res, s_.block_out, s_.inject, gamma, s_.xn_half, s_.xn_q8t, full106,
          c.rms_eps, stream_, s_.hc_defer_w, s_.inject, fused_inject,
          fused_inject == next63->inject.f32() ? next63->inject85 : nullptr,
          false, res16, inv);
      if (tail106) {
        const std::size_t i = full106;
        pack63::Vec(res + i * 8192, s_.block_out + i * 2048, s_.inject + i * 8,
                    gamma, s_.xn_half + i * 8192, tail_buffer(), tail106,
                    c.rms_eps, stream_, s_.hc_defer_w + i * 4,
                    s_.inject + i * 8, fused_inject, nullptr, false,
                    res16 == nullptr
                        ? nullptr
                        : static_cast<std::uint16_t*>(res16) + i * 8192);
      }
      res_deferred_ = true;
      if (handed) {
        inv_rms_ready_ = true;
        inv_rms_ptr_ = inv;
        inv_rms_res_ = res16;
        inv_rms_gamma_ = gamma;
        inv_rms_block_ = s_.block_out;
        inv_rms_w_ = s_.hc_defer_w;
      }
      publish63();
      return;
    }
    if (res16 != nullptr && defer_now && rebuild_ok) {
      if (float* const inv = InvRmsAt(res);
          inv != nullptr &&
          HcCombineF16Res(res16, s_.block_out, s_.inject, inject_parts_, gamma,
                          s_.xn_half, s_.xn_q8t, n_tokens, c.hidden_size,
                          c.hc_count, c.rms_eps, stream_, s_.hc_defer_w,
                          s_.inject, fused_inject, inv, half_block_)) {
        hand_on(inv, res16, true);
        res_deferred_ = true;
        inject_fused_ = fused_inject;
        return;
      }
    }
    (void)SettleHalfRows(n_tokens);
    if (res16 != nullptr &&
        HcCombineF16Res(res16, s_.block_out, s_.inject, inject_parts_, gamma,
                        s_.xn_half, s_.xn_q8t, n_tokens, c.hidden_size,
                        c.hc_count, c.rms_eps, stream_,
                        defer_now ? s_.hc_defer_w : nullptr, s_.inject,
                        defer_now ? fused_inject : nullptr)) {
      res_deferred_ = defer_now;
    } else {
      SettleRes16();
      res_deferred_ = HcCombineF16(
          res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn_half,
          s_.xn_q8t, n_tokens, c.hidden_size, c.hc_count, c.rms_eps, stream_,
          defer_now ? s_.hc_defer_w : nullptr, s_.inject,
          defer_now ? fused_inject : nullptr, NormPitch(n_tokens));
      norm_pitch_ = NormPitch(n_tokens);
    }
    if (res_deferred_)
      inject_fused_ = fused_inject;
    return;
  }
  // The routes below read and write the F32 rows.
  (void)SettleHalfRows(n_tokens);
  SettleRes16();
  if (fuse_moe8) {
    if (c.hidden_size == 2048 && c.hc_count == 4 && c.hc_low_rank == 256 &&
        c.num_experts == 256 && c.num_layers == 40 && inject_parts_ == 8 &&
        !MatrixRows(n_tokens) && gamma && q4mix62::Norm(n_tokens) &&
        Q4Norm62Moe8(res, s_.down_e, s_.weights, s_.inject, gamma, s_.xn,
                     s_.xn_q8_1, c.rms_eps, s_.shexp_out,
                     s_.router + c.num_experts, c.num_experts + 1, n_tokens,
                     stream_)) {
      xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
      return;
    }
    HcCombineMoe8Q8_1(res, s_.down_e, s_.weights, s_.shexp_out,
                      s_.router + c.num_experts, c.num_experts + 1, s_.inject,
                      inject_parts_, gamma, s_.xn,
                      gamma != nullptr ? s_.xn_q8_1 : nullptr, n_tokens,
                      c.hidden_size, c.hc_count, c.rms_eps, stream_);
    if (gamma != nullptr) {
      xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    }
    return;
  }
  if (c.hidden_size == 2048 && c.hc_count == 4 && c.hc_low_rank == 256 &&
      c.num_experts == 256 && c.num_layers == 40 && inject_parts_ == 8 &&
      !MatrixRows(n_tokens) && gamma && q4mix62::Norm(n_tokens) &&
      Q4Norm62(res, fuse_moe ? s_.down_e : s_.block_out, s_.inject, gamma,
               s_.xn, s_.xn_q8_1, c.rms_eps, fuse_moe ? s_.shexp_out : nullptr,
               fuse_moe ? s_.router + c.num_experts : nullptr, fuse_moe,
               n_tokens, stream_)) {
    xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  if (fuse_moe) {
    // The decode MoE epilogue left for this combine
    // (SUPERROC_FN_FUSE_MOE_COMBINE): form its result from the routed
    // output and the gated shared expert instead of reading block_out.
    // MoeExperts only defers when this launch covers the geometry.
    HcCombineMoeQ8_1(res, s_.down_e, s_.shexp_out, s_.router + c.num_experts,
                     c.num_experts + 1, s_.inject, inject_parts_, gamma, s_.xn,
                     gamma != nullptr ? s_.xn_q8_1 : nullptr, n_tokens,
                     c.hidden_size, c.hc_count, c.rms_eps, stream_);
    if (gamma != nullptr) {
      xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    }
    return;
  }
  // A decode batch's next mixer quantizes xn for its down projection: the
  // combine writes those rows as well.
  if (!MatrixRows(n_tokens) && UnpaddedQ8(c.HcDim()) &&
      HcCombineQ8_1(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn,
                    s_.xn_q8_1, n_tokens, c.hidden_size, c.hc_count, c.rms_eps,
                    stream_)) {
    xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  HcCombine(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn, n_tokens,
            c.hidden_size, c.hc_count, c.rms_eps, stream_);
}

bool Executor::HcMix(const DeviceMixer& m, const float* res, bool normed,
                     float* mixed, float* inject, std::uint32_t n_tokens,
                     std::string* error_msg, bool half_only, bool no_f32,
                     bool packed_half) const {
  const Config& c = config();
  mixed_q8_ready_ = {};  // `mixed` is rewritten below
  mixed_fp4_src_ = nullptr;
  mixed_fp4_n_ = 0;
  // Without `normed` this mixer's grouped norm of res is computed here (F32);
  // otherwise the previous combine produced it, as F16 plus tiled Q8 on the
  // wide route or as F32 in s_.xn (with its Q8_1 rows on a decode batch).
  // The legs below that write s_.xn also drop the staged copies keyed on
  // it (an earlier projection of s_.xn may have left them).
  const auto xn_rewritten = [&] {
    xn_q8_ready_ = {};
    if (q8t_src_ == s_.xn)
      q8t_src_ = nullptr;
    if (half_src_ == s_.xn)
      half_src_ = nullptr;
  };
  if (!normed) {
    inv_rms_ready_ = false;
    xn_half_ = false;
    xn_q8_ready_ = {};
    xn_rewritten();
    SettleRes16();  // the norm reads the F32 rows
    RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  // A deferring combine left `res` without the block output's update (its
  // norm is staged). A leg below that normalizes `res` again applies that
  // update first, in the expression the next combine would use, to the live
  // residual (the 16-bit copy under SUPERROC_FN_PF_RES_BF16 while it holds
  // the rows), then reads the F32 rows; the next combine then has nothing to
  // apply.
  const auto settle_residual = [&] {
    if (res_deferred_) {
      (void)SettleHalfRows(n_tokens);
      void* const res16 = res16_live_ ? Res16(res, n_tokens) : nullptr;
      if (res16 != nullptr) {
        HcApplyDeferredRes(res16, s_.block_out, s_.hc_defer_w, n_tokens,
                           c.hidden_size, stream_);
      } else {
        SettleRes16();
        HcApplyDeferred(const_cast<float*>(res), s_.block_out, s_.hc_defer_w,
                        n_tokens, c.hidden_size, stream_);
      }
      res_deferred_ = false;
    }
    SettleRes16();  // the norm reads the F32 rows
  };
  const bool extras = n_tokens <= options_.max_batch &&
                      c.hidden_size <= model_->max_half_cols();
  // Both 101 and 131 arrive as FAST with the model's selected codebook.
  // The up-only overlay keeps its original down projection and F32 inject.
  static const bool enable267 = LfnEnvExact1("SUPERROC_FN_HC267");
  const bool narrow267 =
      enable267 && !xn_half_ && n_tokens && n_tokens <= 8 &&
      !MatrixRows(n_tokens) && c.hc_count == 4 &&
      (c.hidden_size == 2048 || c.hidden_size == 2560) &&
      c.hc_low_rank == c.hidden_size / 8 && m.down.cols == c.HcDim() &&
      m.down.rows == c.hc_low_rank && m.up.rows == c.HcDim() &&
      m.up.cols == c.hc_low_rank && !FnInt4Applies(m.down, n_tokens) &&
      !FnInt4Applies(m.up, n_tokens);
  const bool up267 = narrow267 && m.up.type == GgmlType::kQ4_0_ROCMFP4_FAST;
  const bool down267 = narrow267 && !fp4_hc_down_vec_ &&
                       m.down.type == GgmlType::kQ4_0_ROCMFP4_FAST;
  const bool inject267 = down267 && inject && !m.inject.empty() &&
                         m.inject.type == m.down.type && m.inject.rows == 4 &&
                         m.inject.cols == c.HcDim();
  bool defer55 = false;
  bool defer56 = false;
  bool defer62 = false;
  const bool fused_projection =
      !compact_prompt_group && xn_half_ && n_tokens >= 96 && extras &&
      c.hc_count == 4 &&
      ((c.hidden_size == 2560 && c.hc_low_rank == 320) ||
       (PfHcMix2048() && c.hidden_size == 2048 && c.hc_low_rank == 256)) &&
      // The fused down kernels read Q8_0 or FP4 FAST blocks of either
      // mixer shape.
      (m.down.type == GgmlType::kQ8_0 ||
       m.down.type == GgmlType::kQ4_0_ROCMFP4_FAST) &&
      m.up.type == GgmlType::kQ8_0 && m.up.rows == c.HcDim() &&
      m.up.cols == c.hc_low_rank;
  const auto* packed = normed ? packed63_ : nullptr;
  packed63_ = nullptr;
  if (packed && (packed != &m || packed_rows63_ != n_tokens || !normed ||
                 !fused_projection || m.down.type != GgmlType::kQ8_0)) {
    AssignError(error_msg, "unexpected pack63 consumer or row count");
    return false;
  }
  if (fused_projection) {
    // The up projection writes x_half; keep its input in the gate buffer.
    auto* const gate_half = reinterpret_cast<__half*>(s_.hc_gate);
    if (packed) {
      // Gate scratch is allocated for max_batch rows. The up projection
      // consumes only the original n_tokens, leaving the padded rows dead.
      const auto rows106 = (n_tokens + 127u) & ~127u;
      if (rows106 != n_tokens) {
        static const int marker = std::fprintf(
            stderr, "Q4_RAGGED106 live=%u projected=%u\n", n_tokens, rows106);
        (void)marker;
      }
      if (!m.down91 ||
          !Q4Down91(m.down91, s_.xn_q8t, gate_half, rows106, true, stream_))
        pack63::Down(m.down.data, s_.xn_q8t, gate_half, rows106, stream_);
    } else if (!(m.down.type == GgmlType::kQ8_0
                     ? HcDownF16Gemm(m.down.data, s_.xn_q8t, gate_half,
                                     n_tokens, stream_, m.down.rows,
                                     m.down.cols)
                     : Fp4HcDownF16Gemm(m.down.data, s_.xn_q8t, gate_half,
                                        n_tokens, stream_, m.down.rows,
                                        m.down.cols))) {
      AssignError(error_msg, "fused HC down projection failed");
      return false;
    }
  } else if (!xn_half_ && !MatrixRows(n_tokens) && n_tokens != 0 &&
             n_tokens <= kVecBatch && m.down.type == GgmlType::kBF16 &&
             m.up.type == GgmlType::kBF16 && m.down.rows == c.hc_low_rank &&
             m.up.cols == c.hc_low_rank &&
             HcBf16DownGemv(m.down.data, s_.xn, s_.lo, n_tokens, m.down.rows,
                            m.down.cols, stream_)) {
    // Qwen4's BF16 mixers on a decode batch: the four-wave down projection,
    // then the up projection with its SiluScale folded in.
    if (!HcBf16UpSiluGemv(m.up.data, s_.lo,
                          1.0F / static_cast<float>(c.hc_count), s_.hc_gate,
                          n_tokens, m.up.rows, m.up.cols, stream_)) {
      SiluScale(s_.lo, 1.0F / static_cast<float>(c.hc_count),
                static_cast<std::size_t>(n_tokens) * c.hc_low_rank, stream_);
      if (!Dense(m.up, s_.lo, s_.hc_gate, n_tokens, error_msg)) {
        return false;
      }
    }
  } else {
    bool silu50 = false;
    if (xn_half_) {
      // An FP4 down projection reads the tiled Q8 norm
      // through the int8 kernel (no extra passes); anything it declines
      // falls back to a norm plus the generic Dense leg.
      const bool down_fp4 = m.down.type == GgmlType::kQ4_0_ROCMFP4 ||
                            m.down.type == GgmlType::kQ4_0_ROCMFP4_FAST;
      // The wide route is chosen from the first layer's mixer, so another
      // mixer's down projection can be of any type: only Q8_0 reads the
      // staged Q8 norm through W8A8Gemm.
      const bool down_q8 = m.down.type == GgmlType::kQ8_0;
      // The int8 leg reads the combine-staged Q8 norm: attempt it only when
      // the norm is staged (xn_half_); a decline or an unstaged norm
      // (normed=false head/layer-0/tail: the base reads fresh s_.xn there)
      // takes the norm-again + generic Dense leg.
      const bool down_try_int8 = down_fp4 && xn_half_;
      bool down_int8_ok = false;
      if (down_try_int8) {
        down_int8_ok = Fp4Int8Gemm(
            m.down.data, s_.xn_q8t, s_.lo, n_tokens, m.down.rows, m.down.cols,
            m.down.type == GgmlType::kQ4_0_ROCMFP4_FAST, stream_);
      }
      if (!down_int8_ok && !down_q8) {
        // An FP4 type the int8 kernel declines, or a type no wide leg
        // reads: a fresh F32 norm and the generic projection.
        settle_residual();
        xn_rewritten();
        RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                    c.rms_eps, stream_);
        if (!Dense(m.down, s_.xn, s_.lo, n_tokens, error_msg)) {
          return false;
        }
      } else if (down_q8 && !W8A8Gemm(m.down.data, s_.xn_q8t, s_.lo, n_tokens,
                                      m.down.rows, m.down.cols, stream_)) {
        AssignError(error_msg, "W8A8 mixer down projection failed");
        return false;
      }
    } else if (down267) {
      const std::int8_t* q = nullptr;
      const float* d = nullptr;
      if (superroc_fp4_quant_m(s_.xn, n_tokens, c.HcDim(), stream_, &q, &d) !=
              SUPERROC_FP4_OK ||
          !Hc267Down(m.down.data, inject267 ? m.inject.data : nullptr, q, d,
                     s_.lo, inject, n_tokens, c.hidden_size, stream_)) {
        AssignError(error_msg, "FP4 mixer down failed");
        return false;
      }
    } else if (FuseDecode() && s_.down_arrivals && !m.down48 && n_tokens &&
               n_tokens <= 8 && !MatrixRows(n_tokens) &&
               m.down.type == GgmlType::kQ8_0 && m.down.rows == 256 &&
               m.down.cols == 8192 && m.up.type == GgmlType::kQ8_0 &&
               m.up.cols == 256 && m.up.rows == 8192 && c.hidden_size == 2048 &&
               c.hc_count == 4 && c.hc_low_rank == 256 &&
               !FnInt4Applies(m.down, n_tokens) &&
               !FnInt4Applies(m.up, n_tokens)) {
      Q8Input q;
      if (!Quantize(s_.xn, n_tokens, m.down.cols, &q, error_msg))
        return false;
      if (qfn_mmq_fuse_down_preq(m.down.data, q.data, s_.lo, s_.lo_q8_1,
                                 s_.down_arrivals, n_tokens, stream_) != 0) {
        AssignError(error_msg, "fused down projection failed");
        return false;
      }
      silu50 = true;
    } else if (s_.hc50 && !m.down48 && n_tokens && n_tokens <= 8 &&
               !MatrixRows(n_tokens) && m.down.type == GgmlType::kQ8_0 &&
               m.down.rows == 320 && m.down.cols == 10240 &&
               m.up.type == GgmlType::kQ8_0 && m.up.cols == 320 &&
               m.up.rows == 10240 && !FnInt4Applies(m.down, n_tokens) &&
               !FnInt4Applies(m.up, n_tokens)) {
      Q8Input q;
      if (!Quantize(s_.xn, n_tokens, m.down.cols, &q, error_msg))
        return false;
      if (qfn_mmq_hc50_preq(m.down.data, q.data, s_.lo, s_.lo_q8_1, s_.hc50,
                            n_tokens, stream_) != 0) {
        AssignError(error_msg, "FUSE50 down projection failed");
        return false;
      }
      silu50 = true;
    } else if (m.down48 && n_tokens && n_tokens <= 8 && !MatrixRows(n_tokens) &&
               !FnInt4Applies(m.down, n_tokens)) {
      Q8Input q;
      if (!Quantize(s_.xn, n_tokens, m.down.cols, &q, error_msg))
        return false;
      if (qfn_mmq_hc48_preq(m.down48, q.data, s_.lo, 320, n_tokens, 10240,
                            stream_) != 0) {
        AssignError(error_msg, "HC48 down projection failed");
        return false;
      }
    } else if (!Dense(m.down, s_.xn, s_.lo, n_tokens, error_msg)) {
      return false;
    }
    const float scale = 1.0F / static_cast<float>(c.hc_count);
    const std::uint32_t lo_q8_cols = static_cast<std::uint32_t>(
        qfn_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32);
    if (up267) {
      if (!down267)
        SiluScale(s_.lo, scale, n_tokens * c.hc_low_rank, stream_);
      // The gate is consumed directly in the epilogue below.
    } else if (down267) {
      if (!Dense(m.up, s_.lo, s_.hc_gate, n_tokens, error_msg))
        return false;
    } else if (!MatrixRows(n_tokens) && m.up.type == GgmlType::kQ8_0 &&
               m.up.cols == c.hc_low_rank &&
               (silu50 || SiluScaleQ8_1(s_.lo, scale, n_tokens, c.hc_low_rank,
                                        lo_q8_cols, s_.lo_q8_1, stream_))) {
      const Q8Input lo{s_.lo, s_.lo_q8_1, n_tokens, c.hc_low_rank};
      static const bool fuse55 = [] {
        const auto* v = std::getenv("SUPERROC_FN_FUSE55");
        return v && *v == '1' && !v[1];
      }();
      // The following narrow epilogue is the only reader of the gate.
      // The residual injection has a separate, independent F32 dot.
      const bool ready56 = m.up56 && hc56::Use(n_tokens);
      if (m.up62 && q4mix62::Up(n_tokens) && !xn_half_ &&
          c.hidden_size == 2048 && c.hc_count == 4 && c.hc_low_rank == 256 &&
          c.num_experts == 256 && c.num_layers == 40 && m.up.rows == 8192 &&
          m.up.cols == 256 && inject && !m.inject.empty() &&
          m.inject.type == GgmlType::kF32 && m.inject.rows == 4 &&
          m.inject.cols == 8192 && MixFp4Q8() && UnpaddedQ8(c.hidden_size) &&
          !FnInt4Applies(m.up, n_tokens)) {
        defer62 = true;
      } else if ((ready56 || (fuse55 && n_tokens >= 1 && n_tokens <= 3)) &&
                 !m.up48 && !xn_half_ && c.hidden_size == 2560 &&
                 c.hc_count == 4 && c.hc_low_rank == 320 &&
                 c.num_experts == 512 && m.up.rows == 10240 &&
                 m.up.cols == 320 && inject && !m.inject.empty() &&
                 m.inject.type == GgmlType::kF32 && m.inject.rows == 4 &&
                 m.inject.cols == 10240 && MixFp4Q8() &&
                 UnpaddedQ8(c.hidden_size) && !FnInt4Applies(m.up, n_tokens)) {
        defer56 = ready56;
        defer55 = !defer56;
      } else if (m.up48 && n_tokens && n_tokens <= 8 &&
                 !FnInt4Applies(m.up, n_tokens)) {
        if (qfn_mmq_hc48_preq(m.up48, lo.data, s_.hc_gate, 10240, n_tokens, 320,
                              stream_) != 0) {
          AssignError(error_msg, "HC48 up projection failed");
          return false;
        }
      } else if (!Dense(m.up, lo, s_.hc_gate, error_msg)) {
        return false;
      }
    } else {
      SiluScale(s_.lo, scale,
                static_cast<std::size_t>(n_tokens) * c.hc_low_rank, stream_);
      if (!Dense(m.up, s_.lo, s_.hc_gate, n_tokens, error_msg)) {
        return false;
      }
    }
  }
  const bool fused_inject =
      inject != nullptr && !m.inject.empty() && m.inject.type == GgmlType::kF32;
  // The previous combine already wrote these partials from the same norm.
  const bool inject_done = fused_inject && inject == s_.inject &&
                           inject_fused_ != nullptr &&
                           inject_fused_ == m.inject.f32();
  inject_fused_ = nullptr;
  // A separate inject projection can overwrite the cached half input. Keep
  // the full mixed row available for the following projection in that case.
  half_only =
      half_only && (inject == nullptr || m.inject.empty() || fused_inject);
  // The same projection also replaces the staged copies the F16 router and
  // the Q8_0 router or shared expert would read, so they fall back to the
  // F32 rows: write them.
  no_f32 = no_f32 && (inject == nullptr || m.inject.empty() || fused_inject);
  const float* xn = s_.xn;
  const bool vectorized =
      xn_half_ ||
      (MatrixRows(n_tokens) && c.hc_count == 4 && c.hidden_size % 4 == 0);
  // `mixed` is being rewritten: whatever the input caches held of it is
  // stale. The wide F16 route also emits the F16 and tiled Q8 copies the
  // projections that follow read.
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  half_alone_ = nullptr;
  if (int4_ != nullptr) {
    int4_->pack_src = nullptr;
  }
  // On the FP4 artifact no wide-path reader consumes the
  // tiled Q8 copy of `mixed` (the down leg reads the norm's Q8, dense
  // followers read the F16 rows), so skip emitting it.
  const bool want_q8 = extras && m.up.type == GgmlType::kQ8_0;
  if (xn_half_) {
    std::uint32_t half_pitch = c.hidden_size;
    if (fused_projection) {
      if (!packed_half)
        half_pitch = HalfPitch(n_tokens, c.hidden_size);
      if (half_only || no_f32)
        half_alone_ = mixed;
      const bool use_inv = inv_rms_ready_;
      const float* inv_ptr = inv_rms_ptr_;
      const void* inv_res = inv_rms_res_;
      const float* inv_gamma = inv_rms_gamma_;
      const float* inv_block = inv_rms_block_;
      const float* inv_w = inv_rms_w_;
      inv_rms_ready_ = false;
      if (use_inv) {
        // Inject partials were written by the combine, so this projection is
        // the only reader of the norm rows.
        if (!inject_done || inv_ptr == nullptr || inv_res == nullptr ||
            inv_gamma == nullptr ||
            !HcMixF16Gemm(
                m.up.data, reinterpret_cast<const __half*>(s_.hc_gate), nullptr,
                nullptr, half_only || no_f32 ? nullptr : mixed,
                static_cast<__half*>(s_.x_half), half_only ? nullptr : s_.x_q8t,
                inject, n_tokens, c.hidden_size, c.hc_low_rank, stream_,
                kTokGroupDefault, inv_res, inv_ptr, inv_gamma,
                inv_rms_half_ ? nullptr : inv_block, inv_w, half_pitch,
                inv_rms_half_ ? reinterpret_cast<const __half*>(inv_block)
                              : nullptr)) {
          AssignError(error_msg, "fused HC projection failed");
          return false;
        }
      } else if (!HcMixF16Gemm(
                     m.up.data, reinterpret_cast<const __half*>(s_.hc_gate),
                     s_.xn_half,
                     fused_inject && !inject_done ? m.inject.f32() : nullptr,
                     half_only || no_f32 ? nullptr : mixed,
                     static_cast<__half*>(s_.x_half),
                     half_only ? nullptr : s_.x_q8t, inject, n_tokens,
                     c.hidden_size, c.hc_low_rank, stream_, kTokGroupDefault,
                     nullptr, nullptr, nullptr, nullptr, nullptr, half_pitch,
                     nullptr, norm_pitch_)) {
        AssignError(error_msg, "fused HC projection failed");
        return false;
      }
    } else {
      if (inv_rms_ready_) {
        AssignError(error_msg, "inverse RMS rows have no fused mixer");
        return false;
      }
      HcMixEpilogueVec4F16(s_.xn_half, s_.hc_gate,
                           fused_inject ? m.inject.f32() : nullptr, mixed,
                           extras ? static_cast<__half*>(s_.x_half) : nullptr,
                           want_q8 ? s_.x_q8t : nullptr, inject, n_tokens,
                           c.hidden_size, stream_, norm_pitch_);
    }
    if (extras) {
      half_src_ = mixed;
      half_rows_ = n_tokens;
      half_cols_ = c.hidden_size;
      half_pitch_ = half_pitch;
      half_bf16_ = false;
      if (want_q8 && (!half_only || !fused_projection)) {
        q8t_src_ = mixed;
        q8t_rows_ = n_tokens;
        q8t_cols_ = c.hidden_size;
      }
    }
  } else if (vectorized) {
    HcMixEpilogueVec4(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                      mixed, inject, n_tokens, c.hidden_size, c.hc_count,
                      stream_);
  } else {
    // A decode batch's projections of `mixed` share its Q8_1 rows, which
    // the epilogue writes as it stores them.
    const bool q8 = !MatrixRows(n_tokens) && UnpaddedQ8(c.hidden_size);
    // The FP4 projections of `mixed` share its FP4-form rows the same way
    // (SUPERROC_FN_MIX_FP4Q8), instead of quantizing it per projection.
    const bool fp4q = q8 && MixFp4Q8();
    if (up267) {
      const std::int8_t* codes = nullptr;
      const float* scales = nullptr;
      if (superroc_fp4_quant_m(s_.lo, n_tokens, c.hc_low_rank, stream_, &codes,
                               &scales) != SUPERROC_FP4_OK ||
          !Hc267Up(m.up.data, codes, scales, xn,
                   fused_inject ? m.inject.f32() : nullptr, mixed, inject,
                   q8 ? s_.mixed_q8_1 : nullptr,
                   fp4q ? s_.mixed_fp4_q : nullptr,
                   fp4q ? s_.mixed_fp4_d : nullptr, n_tokens, c.hidden_size,
                   stream_)) {
        AssignError(error_msg, "FP4 mixer up failed");
        return false;
      }
    } else if (defer62) {
      if (qfn_q4mix62(m.up62, s_.lo_q8_1, xn, m.inject.f32(), mixed, inject,
                      s_.mixed_q8_1, s_.mixed_fp4_q, s_.mixed_fp4_d, n_tokens,
                      stream_, nullptr) != 0) {
        AssignError(error_msg, "Q4MIX62 up failed");
        return false;
      }
    } else if (defer56) {
      const auto project = hc59::Mode(n_tokens) ? qfn_hc59 : qfn_hc56;
      if (project(m.up56, s_.lo_q8_1, xn, m.inject.f32(), mixed, inject,
                  s_.mixed_q8_1, s_.mixed_fp4_q, s_.mixed_fp4_d, n_tokens,
                  stream_, nullptr) != 0) {
        AssignError(error_msg, "FUSE56 mixer failed");
        return false;
      }
    } else if (defer55) {
      if (qfn_hc55(m.up.data, s_.lo_q8_1, xn, m.inject.f32(), mixed, inject,
                   s_.mixed_q8_1, s_.mixed_fp4_q, s_.mixed_fp4_d, n_tokens,
                   stream_, nullptr) != 0) {
        AssignError(error_msg, "FUSE55 mixer failed");
        return false;
      }
    } else {
      HcMixEpilogue(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                    mixed, inject, n_tokens, c.hidden_size, c.hc_count, stream_,
                    q8 ? s_.mixed_q8_1 : nullptr,
                    fp4q ? s_.mixed_fp4_q : nullptr,
                    fp4q ? s_.mixed_fp4_d : nullptr);
    }
    if (q8) {
      mixed_q8_ready_ = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
    }
    if (fp4q) {
      mixed_fp4_src_ = mixed;
      mixed_fp4_n_ = n_tokens;
    }
  }
  inject_parts_ = fused_inject ? (vectorized ? HcInjectPartsVec4(c.hidden_size)
                                             : HcInjectParts(c.hidden_size))
                               : 1;
  if (inject != nullptr && !m.inject.empty() && !fused_inject && !inject267) {
    // A quantized inject projection (the draft block's) reads an F32 norm;
    // on the wide route the combine only produced F16, so norm again.
    // An FP4 inject reads the F16 norm directly through
    // the F16 kernel (no second norm); anything it declines keeps the old
    // norm-again leg.
    const bool inject_fp4 = m.inject.type == GgmlType::kQ4_0_ROCMFP4 ||
                            m.inject.type == GgmlType::kQ4_0_ROCMFP4_FAST;
    const bool inject_fast =
        xn_half_ && inject_fp4 && n_tokens >= kTileRows &&
        n_tokens <= options_.max_batch &&
        Fp4DenseF16Gemm(m.inject.data, s_.xn_half, inject, n_tokens,
                        m.inject.rows, m.inject.cols,
                        m.inject.type == GgmlType::kQ4_0_ROCMFP4_FAST, stream_,
                        kTokGroupDefault, norm_pitch_);
    if (!inject_fast) {
      if (xn_half_) {
        settle_residual();
        xn_rewritten();
        RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                    c.rms_eps, stream_);
      }
      if (!Dense(m.inject, xn, inject, n_tokens, error_msg)) {
        return false;
      }
    }
  }
  return true;
}

bool Executor::PleFetch(Session& session, std::span<const std::int32_t> tokens,
                        bool speculative, std::string* error_msg) const {
  FinishWarm();
  if (ple_pending_ && !WaitPle(error_msg)) {
    return false;
  }
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if ((prefetch_.pending || prefetch_.ready) && !speculative &&
      session.ngram_ == prefetch_.before) {
    // A cache checkpoint or another step budget can end this chunk before
    // or after the hinted one. Rows are per token, so a common prefix still
    // serves every token both cover.
    const auto shared = static_cast<std::size_t>(
        std::ranges::mismatch(tokens, prefetch_.tokens).in1 - tokens.begin());
    if (shared == tokens.size() || shared == prefetch_.tokens.size()) {
      prefetch_.claimed = shared;
      ple_pending_ = true;
      if (shared == prefetch_.tokens.size()) {
        session.ngram_ = prefetch_.after;
      } else {
        HashNgramRows(
            c, session.ngram_, tokens,
            std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
      }
      if (shared == tokens.size())
        return true;
      // Only one table read runs at a time: finish the prefetch, which had a
      // whole chunk to complete, then read the rows past it.
      FinishPrefetch();
      const auto rest = tokens.subspan(shared);
      const auto rows = rest.size() * c.ple_heads;
      HashNgramRows(c, session.ngram_, rest,
                    std::span<std::uint32_t>(host_rows_.data(), rows));
      const NgramGatherOwner owner{rows, &session.ngram_counters_};
      prefetch_.tail = ngram_->StartRead(
          std::span<const std::uint32_t>(host_rows_.data(), rows),
          std::span<float>(host_emb_ + shared * c.PleEmbeddingDim(),
                           rest.size() * c.PleEmbeddingDim()),
          std::span(&owner, 1));
      if (!prefetch_.tail) {
        prefetch_.claimed = 0;
        prefetch_.ready = false;
        ple_pending_ = false;
        AssignError(error_msg, "n-gram table read could not start");
      }
      return prefetch_.tail;
    }
  }
  FinishPrefetch();
  // Only proper prefixes need snapshots; the full batch keeps its live state.
  if (speculative) {
    for (std::uint32_t i = 0; i < n; ++i) {
      HashNgramRows(c, session.ngram_, tokens.subspan(i, 1),
                    std::span<std::uint32_t>(
                        host_rows_.data() + i * c.ple_heads, c.ple_heads));
      if (i + 1 < n) {
        session.ngram_snapshots_[i] = session.ngram_;
      }
    }
  } else {
    HashNgramRows(c, session.ngram_, tokens,
                  std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
  }
  const NgramGatherOwner owner{n * c.ple_heads, &session.ngram_counters_};
  ple_pending_ = ngram_->StartRead(
      std::span<const std::uint32_t>(host_rows_.data(), n * c.ple_heads),
      std::span<float>(host_emb_,
                       static_cast<std::size_t>(n) * c.PleEmbeddingDim()),
      std::span(&owner, 1));
  if (!ple_pending_) {
    AssignError(error_msg, "n-gram table read could not start");
  }
  return ple_pending_;
}

bool Executor::WaitPle(std::string* error_msg) const {
  bool ok = ple_pending_;
  if (ok && prefetch_.claimed != 0) {
    FinishPrefetch();
    ok = prefetch_.ready;
    if (ok) {
      std::copy_n(prefetch_.rows.data(),
                  prefetch_.claimed * config().PleEmbeddingDim(), host_emb_);
    }
    if (prefetch_.tail)
      ok = ngram_->WaitRead() && ok;
    prefetch_.ready = false;
    prefetch_.claimed = 0;
    prefetch_.tail = false;
  } else if (ok) {
    ok = ngram_->WaitRead();
  }
  ple_pending_ = false;
  if (!ok) {
    AssignError(error_msg, "n-gram table read failed");
  }
  return ok;
}

void Executor::PrefetchPle(const Session& session,
                           std::span<const std::int32_t> next) const {
  FinishWarm();
  const Config& c = config();
  if (ple_pending_ || prefetch_.pending || next.empty() ||
      next.size() > options_.max_batch) {
    return;
  }
  // Hashed from the history after this batch, which PleFetch already
  // advanced; the session keeps it until the next batch claims the rows.
  prefetch_.ready = false;
  prefetch_.before = session.ngram_;
  prefetch_.after = session.ngram_;
  const std::span<std::uint32_t> rows(host_rows_.data(),
                                      next.size() * c.ple_heads);
  HashNgramRows(c, prefetch_.after, next, rows);
  prefetch_.tokens.assign(next.begin(), next.end());
  const std::size_t count = next.size() * c.PleEmbeddingDim();
  if (prefetch_.rows.size() < count) {
    prefetch_.rows.resize(count);
  }
  const NgramGatherOwner owner{rows.size(), &session.ngram_counters_};
  prefetch_.pending =
      ngram_->StartRead(rows, std::span<float>(prefetch_.rows.data(), count),
                        std::span(&owner, 1));
}

void Executor::FinishWarm() const {
  if (warm_pending_) {
    // The rows land in the table's cache; this buffer is never read.
    (void)ngram_->WaitRead();
    warm_pending_ = false;
  }
}

void Executor::WarmVerifyRow(const Session& session,
                             std::span<const std::int32_t> chain) const {
  const Config& c = config();
  if (!RoundOverlap() || c.ple_layer < 0 || ngram_ == nullptr ||
      chain.empty() || ple_pending_ || prefetch_.pending) {
    return;
  }
  FinishWarm();
  // The verify hashes its rows from the session's history, token by token;
  // the chain's last token gets the same rows here.
  NgramHistory history = session.ngram_;
  warm_rows_.resize(chain.size() * c.ple_heads);
  HashNgramRows(c, history, chain, warm_rows_);
  if (warm_emb_.size() < c.PleEmbeddingDim()) {
    warm_emb_.resize(c.PleEmbeddingDim());
  }
  warm_pending_ = ngram_->StartRead(
      std::span<const std::uint32_t>(warm_rows_)
          .subspan((chain.size() - 1) * c.ple_heads, c.ple_heads),
      std::span<float>(warm_emb_.data(), c.PleEmbeddingDim()));
}

void Executor::FinishPrefetch() const {
  if (prefetch_.pending) {
    prefetch_.ready = ngram_->WaitRead();
    prefetch_.pending = false;
  }
}

bool Executor::Ple(const DeviceLayer& l, Session& session, std::uint32_t n,
                   float* res, bool speculative, std::string* error_msg,
                   bool embeddings_ready, PrefillCheckpoint* checkpoint,
                   PrefillCheckpoint* checkpoint2,
                   std::span<PrefillCheckpoint* const> grid) const {
  const Config& c = config();
  if (!embeddings_ready && !WaitPle(error_msg)) {
    return false;
  }
  if (!embeddings_ready && !prefetch_next_.empty()) {
    PrefetchPle(session, prefetch_next_);
    prefetch_next_ = {};
  }
  const std::uint32_t hc_dim = c.HcDim();
  Q8Input emb;
  const auto key = [&] {
    // Wide passes read the key weights off their 4 KiB pitch; same bits.
    if (s_.ple_key_rows == nullptr || n < kWidePrefillRows ||
        n > options_.max_batch || FnInt4Applies(l.ple_key, n))
      return Dense(l.ple_key, emb, s_.ple_key, error_msg);
    PrepareHalfInput(s_.ple_emb, n, l.ple_key.cols, true, true);
    return DenseBf16Gemm(s_.ple_key_rows, s_.x_half, s_.ple_key, n,
                         l.ple_key.rows, l.ple_key.cols, stream_, true,
                         half_pitch_, l.ple_key.cols + kHalfRowPad);
  };
  if (!Quantize(s_.ple_emb, n, c.PleEmbeddingDim(), &emb, error_msg) ||
      !key() || !Dense(l.ple_value, emb, s_.ple_value, error_msg)) {
    return false;
  }
  RmsNormRows(s_.ple_key, l.ple_norm_key.f32(), s_.ple_key, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  RmsNormRows(res, l.ple_norm_query.f32(), s_.ple_query, n, hc_dim, c.hc_count,
              c.rms_eps, stream_);
  PleGate(s_.ple_key, s_.ple_query, s_.ple_value, s_.ple_gated, n,
          c.hidden_size, c.hc_count, stream_);
  RmsNormRows(s_.ple_gated, l.ple_norm_conv.f32(), s_.ple_norm, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  for (const auto* view : grid)
    HistoryPrefix(s_.ple_norm, hc_dim, session.ple_history_,
                  view->state->ple_history_, view->tokens, hc_dim,
                  c.PleConvHistory(), stream_);
  if (checkpoint2)
    HistoryPrefix(s_.ple_norm, hc_dim, session.ple_history_,
                  checkpoint2->state->ple_history_, checkpoint2->tokens, hc_dim,
                  c.PleConvHistory(), stream_);
  if (checkpoint)
    HistoryPrefix(s_.ple_norm, hc_dim, session.ple_history_,
                  checkpoint->state->ple_history_, checkpoint->tokens, hc_dim,
                  c.PleConvHistory(), stream_);
  PleConv(s_.ple_norm, l.ple_conv1d.f32(), session.ple_history_,
          s_.ple_history_scratch, s_.ple_conv,
          speculative ? session.ple_snapshots_ : RollbackRows{}, n, hc_dim,
          c.ple_conv_kernel, c.ple_ngram_size, stream_);
  PleInject(res, s_.ple_gated, s_.ple_conv,
            static_cast<std::size_t>(n) * hc_dim, stream_);
  return true;
}

bool Executor::KeepsRowLog() const noexcept {
  const Config& c = config();
  return c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4 &&
         c.rms_eps == 1e-6F &&
         options_.max_speculative <= superroc::hip::kRecurrentPassRows &&
         superroc::hip::RecurrentRowsEnabled();
}

std::size_t Executor::RowLogFloats() const noexcept {
  const Config& c = config();
  return kLogSlots * std::size_t{c.SsmConvChannels()} +
         superroc::hip::kRecurrentLogRows *
             superroc::hip::RecurrentLogStride(c.ssm_num_k_heads,
                                               c.ssm_num_v_heads);
}

bool Executor::LogsRows(const Session::LinearState& s,
                        std::uint32_t n_tokens) noexcept {
  return s.log_learned != nullptr && !prefill_phase &&
         n_tokens <= superroc::hip::kRecurrentPassRows;
}

bool Executor::BeginRecurrence(Session& session, std::uint32_t n_tokens,
                               superroc::hip::RecurrentPlace* place,
                               std::string* error_msg) const {
  if (!KeepsRowLog())
    return true;
  if (prefill_phase || n_tokens > superroc::hip::kRecurrentPassRows)
    return SettleRecurrence(session, error_msg);
  const std::uint32_t position = session.position_;
  if (!session.behind_)
    session.behind_.emplace(position, position, position);
  auto& at = *session.behind_;
  at.position = position;
  *place = at;
  at.state_at = superroc::hip::RecurrentStateAt(at.state_at, position);
  return true;
}

bool Executor::SettleRecurrence(const Session& session, std::string* error_msg,
                                hipStream_t stream) const {
  if (!KeepsRowLog())
    return true;
  const std::lock_guard lock(settle_mutex_);
  if (!session.behind_)
    return true;
  auto at = *std::exchange(session.behind_, std::nullopt);
  at.position = session.position_;
  if (at.state_at == at.position && at.conv_at == at.position)
    return true;
  const hipStream_t on = stream != nullptr ? stream : stream_;
  if (stream == nullptr && !SettleDirect(error_msg))
    return false;
  const Config& c = config();
  for (const auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    superroc::hip::LaunchRecurrentSettle({.key_heads = c.ssm_num_k_heads,
                                          .heads = c.ssm_num_v_heads,
                                          .qkv_size = c.SsmConvChannels(),
                                          .conv_state = l.conv_state,
                                          .state = l.state,
                                          .log_qkv = l.log_inputs,
                                          .log_learned = l.log_learned,
                                          .conv_by_row = true,
                                          .place = at,
                                          .slots = kLogSlots},
                                         on);
  }
  return Check(
      stream != nullptr ? hipStreamSynchronize(stream) : hipGetLastError(),
      "recurrent state", error_msg);
}

bool Executor::LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                               const float* x, float* out,
                               std::uint32_t n_tokens, bool speculative,
                               std::string* error_msg, bool projections_ready,
                               bool project_output, GdnCheckpoint checkpoint,
                               GdnCheckpoint checkpoint2,
                               std::span<const GdnCheckpoint> grid) const {
  const Config& c = config();
  if (!grid.empty() &&
      (speculative || c.ssm_head_dim != 128 || !MatrixRows(n_tokens))) {
    AssignError(error_msg, "grid checkpoints need a wide prompt pass");
    return false;
  }
  const std::uint32_t channels = c.SsmConvChannels();
  const float* qkv = s_.qkv;
  const float* z = s_.z;
  std::uint32_t qkv_stride = channels;
  std::uint32_t z_stride = c.SsmValueDim();
  bool alpha32_done = false;
  bool convolved = false;
  bool gate_on_npu = false;
  if (!l.ssm_in.empty()) {
    // Wide prefill convolves QKV in the projection's LDS tile. The raw
    // boundary rows remain available for the rolling history update. The
    // epilogue holds only one checkpoint's raw rows,
    // so a dual capture takes the separate projection + conv route.
    if (!projections_ready && !speculative && n_tokens >= kWidePrefillRows &&
        n_tokens <= options_.max_batch && checkpoint2.history == nullptr &&
        DenseF16Route(l.ssm_in, n_tokens)) {
      PrepareHalfInput(x, n_tokens, l.ssm_in.cols, true);
      convolved = DenseF16SsmGemm(
          l.ssm_in.data, static_cast<const __half*>(s_.x_half),
          l.ssm_conv1d.f32(), s.conv_state, s_.qkvz, s_.conv_scratch, n_tokens,
          l.ssm_in.rows, l.ssm_in.cols, channels, c.ssm_conv_kernel, stream_,
          checkpoint.tokens, kTokGroupDefault, half_pitch_);
    }
    if (!projections_ready && !convolved &&
        !Dense(l.ssm_in, x, s_.qkvz, n_tokens, error_msg)) {
      return false;
    }
    qkv = s_.qkvz;
    z = s_.qkvz + channels;
    qkv_stride = z_stride = l.ssm_in.rows;
  } else if (!projections_ready) {
    // The fused qkv|gate projection with the SsmConv epilogue (one
    // activation pass, no SsmConv4Kernel): 10240|6144 rows at hidden 2560,
    // and 8192|4096 rows at hidden 2048 under SUPERROC_FN_PF_SSM_2048.
    // Exact geometry + wide batch only; decode, short batches, speculative
    // re-entry and the kill switch keep the two separate projections. The
    // fused kernel keeps the raw rows each checkpoint's history reads.
    bool ssm_fused = false;
    const bool ssm_geometry = SsmFusedProjectionApplies(
        l.ssm_qkv.type, l.ssm_gate.type, l.ssm_qkv.rows, l.ssm_gate.rows,
        c.hidden_size, model_->max_half_cols(), SsmFusedFastQkv(), PfSsm2048());
    if (!speculative && n_tokens >= kWidePrefillRows &&
        n_tokens <= options_.max_batch && Fp4PrefillF16() &&
        !FnInt4Applies(l.ssm_qkv, n_tokens) &&
        !FnInt4Applies(l.ssm_gate, n_tokens) && ssm_geometry &&
        l.ssm_qkv.cols == c.hidden_size && l.ssm_gate.cols == c.hidden_size) {
      PrepareHalfInput(x, n_tokens, c.hidden_size, true);
      gate_on_npu = gate_npu_ != nullptr &&
                    gate_npu_->Begin(
                        static_cast<std::size_t>(&l - model_->layers().data()),
                        s_.x_half, half_pitch_, n_tokens);
      ssm_fused = Fp4SsmF16Gemm78(
          l.ssm78, l.ssm_qkv.data, l.ssm_gate.data,
          static_cast<const __half*>(s_.x_half), l.ssm_conv1d.f32(),
          s.conv_state, s_.qkvz, s_.conv_scratch, n_tokens,
          l.ssm_qkv.rows + l.ssm_gate.rows, c.hidden_size, channels,
          c.ssm_conv_kernel, stream_,
          l.ssm_qkv.type == GgmlType::kQ4_0_ROCMFP4_FAST,
          l.ssm_gate.type == GgmlType::kQ4_0_ROCMFP4_FAST, checkpoint.tokens,
          checkpoint2.tokens, kTokGroupDefault, half_pitch_, gate_on_npu);
    }
    // For two or three verify rows, the FP4 GEMV reads pairs of weight
    // rows. The concatenation preserves pair boundaries and uses the same
    // per-row reduction. A single row has a separate size-based dispatch.
    if (speculative && n_tokens >= 2 && n_tokens <= 3 &&
        !l.ssm_verify.empty() && !MatrixRows(n_tokens)) {
      Q8Input xq;
      if (!QuantizeFp4(x, n_tokens, c.hidden_size, &xq, error_msg) ||
          !Dense(l.ssm_verify, xq, s_.qkvz, error_msg)) {
        return false;
      }
      qkv = s_.qkvz;
      z = s_.qkvz + channels;
      qkv_stride = z_stride = l.ssm_verify.rows;
      static const bool logged = [] {
        std::fprintf(stderr,
                     "SUPERROC_FN_VERIFY_REUSE 1 (Qwen4 FP4 QKV + gate)\n");
        return true;
      }();
      (void)logged;
    } else if (ssm_fused) {
      convolved = true;
      qkv = s_.qkvz;
      z = s_.qkvz + channels;
      qkv_stride = z_stride = l.ssm_qkv.rows + l.ssm_gate.rows;
    } else {
      Q8Input xq;
      const bool ssm_fp4 = IsFp4(l.ssm_qkv.type) && IsFp4(l.ssm_gate.type);
      if (!(ssm_fp4 ? QuantizeFp4(x, n_tokens, c.hidden_size, &xq, error_msg)
                    : Quantize(x, n_tokens, c.hidden_size, &xq, error_msg))) {
        return false;
      }
      static const bool dense31 = LfnEnvExact1("SUPERROC_FN_DENSE31");
      const auto& ab69 = l.ssm_alpha_beta;
      if (l.dense69 && !MatrixRows(n_tokens) && n_tokens && n_tokens <= 8 &&
          xq.fp4_q && xq.fp4_d && c.hidden_size == 2048 &&
          l.ssm_qkv.row_group == 1 && l.ssm_gate.row_group == 1 &&
          ab69.type == GgmlType::kF16 && ab69.rows == 64 && ab69.cols == 2048 &&
          ab69.experts == 1 && ab69.row_group == 1 && ab69.data &&
          (reinterpret_cast<std::uintptr_t>(ab69.data) |
           reinterpret_cast<std::uintptr_t>(xq.fp4_q) |
           reinterpret_cast<std::uintptr_t>(x)) %
                  16 ==
              0) {
        if (superroc_fp4_q4_dense69(l.dense69, xq.fp4_q, xq.fp4_d, s_.qkv, s_.z,
                                    ab69.data, x, s_.alpha_beta, n_tokens,
                                    stream_) != SUPERROC_FP4_OK) {
          AssignError(error_msg, "Qwen4 DENSE69 input failed");
          return false;
        }
        alpha32_done = true;
        static thread_local unsigned seen69 = 0;
        if (!(seen69 & (1u << n_tokens))) {
          std::fprintf(stderr, "SUPERROC_Q4_DENSE69 input rows=%u\n", n_tokens);
          seen69 |= 1u << n_tokens;
        }
      } else if (dense31 && !MatrixRows(n_tokens) && n_tokens &&
                 n_tokens <= 8 && xq.fp4_q && xq.fp4_d &&
                 c.hidden_size == 2560 && l.ssm_qkv.cols == 2560 &&
                 l.ssm_gate.cols == 2560 && l.ssm_qkv.rows == 10240 &&
                 l.ssm_gate.rows == 6144 && l.ssm_qkv.experts == 1 &&
                 l.ssm_gate.experts == 1 && l.ssm_qkv.row_group == 1 &&
                 l.ssm_gate.row_group == 1 &&
                 l.ssm_qkv.type == GgmlType::kQ4_0_ROCMFP4_FAST &&
                 l.ssm_gate.type == GgmlType::kQ4_0_ROCMFP4_FAST) {
        static const bool alpha32 = LfnEnvExact1("SUPERROC_FN_ALPHA32");
        const auto& ab = l.ssm_alpha_beta;
        alpha32_done = alpha32 && ab.type == GgmlType::kF16 && ab.rows == 96 &&
                       ab.cols == 2560 && ab.experts == 1 &&
                       ab.row_group == 1 && ab.data &&
                       (reinterpret_cast<std::uintptr_t>(ab.data) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                               16 ==
                           0;
        const bool packed47 = alpha32_done && l.dense47 != nullptr;
        const int status =
            packed47 ? superroc_fp4_dense47(l.dense47, xq.fp4_q, xq.fp4_d,
                                            s_.qkv, s_.z, ab.data, x,
                                            s_.alpha_beta, n_tokens, stream_)
            : alpha32_done
                ? superroc_fp4_alpha32(l.ssm_qkv.data, l.ssm_gate.data,
                                       xq.fp4_q, xq.fp4_d, s_.qkv, s_.z,
                                       ab.data, x, s_.alpha_beta, n_tokens,
                                       stream_)
                : superroc_fp4_dense31(l.ssm_qkv.data, l.ssm_gate.data,
                                       xq.fp4_q, xq.fp4_d, s_.qkv, s_.z,
                                       n_tokens, stream_);
        if (status == SUPERROC_FP4_OK && packed47) {
          static const bool marked = [] {
            std::fprintf(
                stderr, "SUPERROC_FN_DENSE47 1 aligned 80-block FAST planes\n");
            return true;
          }();
          (void)marked;
        }
        if (status == SUPERROC_FP4_OK && alpha32_done) {
          static const bool marked = [] {
            std::fprintf(stderr,
                         "SUPERROC_FN_ALPHA32 1 stacked F16 and F32 input\n");
            return true;
          }();
          (void)marked;
        }
        if (status != SUPERROC_FP4_OK) {
          AssignError(error_msg, "Flash Next paired QKV and gate failed");
          return false;
        }
        static const bool logged = [] {
          std::fprintf(stderr, "SUPERROC_FN_DENSE31 1 FAST QKV and gate\n");
          return true;
        }();
        (void)logged;
      } else if (!Dense(l.ssm_qkv, xq, s_.qkv, error_msg) ||
                 !Dense(l.ssm_gate, xq, s_.z, error_msg)) {
        return false;
      }
    }
  }
  // The input projection just queued and this one read the same rows and
  // write their own outputs.
  if (!projections_ready && !alpha32_done && !prefill_phase &&
      !l.ssm_in.empty() && l.ssm_in.type == GgmlType::kQ8_0 &&
      l.ssm_alpha_beta.type == GgmlType::kQ8_0 && !MatrixRows(n_tokens) &&
      ReadyQ8(x, n_tokens, c.hidden_size) != nullptr)
    superroc::hip::DirectOverlap();
  if (!projections_ready && !alpha32_done &&
      !Dense(l.ssm_alpha_beta, x, s_.alpha_beta, n_tokens, error_msg)) {
    return false;
  }
  // Keep the same activation precision across prefill chunk boundaries.
  // The F16 epilogue reuses the F32 output allocation. Switching this
  // projection to Q8 for a short tail changes every subsequent layer.
  // The int8 leg takes the single-scale 4-bit type only; the two-scale
  // type keeps the float output of the state epilogue and the plain
  // projection. LFN_FP4_PREFILL=w8a8 keeps the superroc_fp4 route.
  const bool ssm_out_fp4 = l.ssm_out.type == GgmlType::kQ4_0_ROCMFP4 ||
                           l.ssm_out.type == GgmlType::kQ4_0_ROCMFP4_FAST;
  const bool tiled =
      MatrixRows(n_tokens) &&
      SsmOutTakesTiledQ8(l.ssm_out.type, l.ssm_out.cols, model_->max_q8_cols(),
                         Fp4PrefillF16()) &&
      n_tokens <= options_.max_batch;
  // Bit 2: 2048x4096 FAST reads F16 rows from the epilogue. Packed, no pad.
  // With SUPERROC_Q4_PAD128=1 an unaligned prompt pass takes this route
  // too: ssm_rows is the row count padded up to the next multiple of 128
  // and the padded rows are zeroed before the GEMM (they are never read
  // back). The recurrence itself still runs over the real rows only.
  const std::uint32_t ssm_rows = AlignedRows(n_tokens, options_.max_batch);
  const bool ssm_f16 =
      (Q4F16OutMode() & 2u) != 0 &&
      l.ssm_out.type == GgmlType::kQ4_0_ROCMFP4_FAST &&
      F16OutShape(l.ssm_out.rows, l.ssm_out.cols) && c.ssm_head_dim == 128 &&
      c.SsmValueDim() == l.ssm_out.cols &&
      ((project_output && ssm_rows % 128 == 0) || gdn_f16_panel);
  // A ROCmFP5 output reads the epilogue's half rows on every prompt pass; its
  // kernel takes any shape in whole blocks of 32 columns.
  const bool ssm_fp5 = l.ssm_out.type == GgmlType::kQ5_0_ROCMFP5 &&
                       MatrixRows(n_tokens) && n_tokens <= options_.max_batch;
  // The F16-output arm stays Q8_0-only (FP4 ssm_out takes tiled-int8).
  const bool half_output =
      ssm_f16 || ssm_fp5 ||
      (tiled && l.ssm_out.type == GgmlType::kQ8_0 &&
       ((l.ssm_out.rows == 2560 && l.ssm_out.cols == 6144) ||
        (SsmOutHalf2048() && l.ssm_out.rows == 2048 &&
         l.ssm_out.cols == 4096)));
  auto* out_half =
      half_output ? reinterpret_cast<__half*>(s_.gdn_out) : nullptr;
  // Shift successive rows off the 12 KiB pitch while retaining every half.
  // The existing F32 scratch has room for these slightly padded F16 rows.
  // An FP4 output reads the same rows 64 halves apart; a paired pass keeps
  // them packed, because both prompts write one panel.
  std::uint32_t half_stride = 0;
  if (half_output && n_tokens >= kWidePrefillRows) {
    if (!ssm_f16)
      half_stride = l.ssm_out.cols + 32;
    else if (pitched_half_ && !gdn_f16_panel)
      half_stride = l.ssm_out.cols + kHalfRowPad;
  }
  // A decode batch's output projection reads the epilogue's Q8_1 rows.
  const std::uint32_t value_dim = c.SsmValueDim();
  const bool out_q8_1 = project_output && !tiled && !MatrixRows(n_tokens) &&
                        c.ssm_head_dim == 128 &&
                        l.ssm_out.type == GgmlType::kQ8_0 &&
                        l.ssm_out.cols == value_dim && UnpaddedQ8(value_dim);
  // Likewise in the FP4 GEMV's form for an FP4 ssm_out
  // (SUPERROC_FN_GDN_FP4Q8), instead of quantizing gdn_out again.
  const bool out_fp4 = project_output && !tiled && !MatrixRows(n_tokens) &&
                       c.ssm_head_dim == 128 && ssm_out_fp4 &&
                       l.ssm_out.cols == value_dim && GdnFp4Q8();
  if (LogsRows(s, n_tokens)) {
    const bool launched = superroc::hip::TryLaunchRecurrentRows(
        {.qkv = qkv,
         .alpha = s_.alpha_beta,
         .beta = s_.alpha_beta + c.ssm_num_v_heads,
         .alpha_stride = 2 * std::size_t{c.ssm_num_v_heads},
         .gate = z,
         .out = s_.gdn_out,
         .codes = out_fp4 ? s_.gdn_fp4_q : nullptr,
         .scales = out_fp4 ? s_.gdn_fp4_d : nullptr,
         .blocks = out_q8_1 ? s_.gdn_q8_1 : nullptr,
         .rows = n_tokens,
         .qkv_stride = qkv_stride,
         .gate_stride = z_stride,
         .sigmoid_gate = true,
         .conv = l.ssm_conv1d.f32(),
         .decay = l.ssm_a.f32(),
         .step = l.ssm_dt.f32(),
         .norm = l.ssm_norm.f32(),
         .key_heads = c.ssm_num_k_heads,
         .heads = c.ssm_num_v_heads,
         .qkv_size = channels,
         .conv_state = s.conv_state,
         .state = s.state,
         .log_qkv = s.log_inputs,
         .log_learned = s.log_learned,
         .conv_by_row = true,
         .live = s.place,
         .slots = kLogSlots},
        stream_);
    if (!launched || convolved || tiled || out_half != nullptr) {
      AssignError(error_msg, "the logged recurrence does not cover this batch");
      return false;
    }
  }
  const bool fused_gdn =
      !LogsRows(s, n_tokens) && FuseDecode() && s_.gdn_arrivals != nullptr &&
      n_tokens >= 1 && n_tokens <= 8 && c.ssm_num_k_heads == 16 &&
      c.ssm_num_v_heads == 32 && c.ssm_head_dim == 128 &&
      c.ssm_conv_kernel == 4 && !convolved && !MatrixRows(n_tokens) &&
      checkpoint.state == nullptr && checkpoint.history == nullptr &&
      checkpoint2.state == nullptr && checkpoint2.history == nullptr &&
      grid.empty() && out_half == nullptr && !tiled && !out_fp4;
  if (fused_gdn) {
    const RollbackRows states =
        speculative ? s.state_snapshots : RollbackRows{};
    const RollbackRows convs = speculative ? s.conv_snapshots : RollbackRows{};
    float* const state_out = speculative ? s.state_next : nullptr;
    void* const q8_out = out_q8_1 ? s_.gdn_q8_1 : nullptr;
    // One launch wins at 1..3 rows; from 4 rows its recurrence needs the
    // wider grid of the two-launch form.
    const bool done =
        n_tokens <= 3
            ? GatedDeltaNetFusedDecodeOneLaunch(
                  qkv, qkv_stride, z, z_stride, s_.alpha_beta,
                  l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                  l.ssm_norm.f32(), s.conv_state, s.state, s_.gdn_out, q8_out,
                  states, convs, n_tokens, c.rms_eps, stream_, state_out)
            : GatedDeltaNetFusedDecode(
                  qkv, qkv_stride, z, z_stride, s_.alpha_beta,
                  l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                  l.ssm_norm.f32(), s.conv_state, s_.conv_scratch, s_.qn, s_.kn,
                  s_.gdn_raw, s.state, s_.gdn_out, q8_out, states, convs,
                  n_tokens, c.rms_eps, stream_, s_.gdn_arrivals, state_out);
    if (!done) {
      AssignError(error_msg, "fused linear-attention decode was refused");
      return false;
    }
  } else if (!LogsRows(s, n_tokens)) {
    if (gate_on_npu && !gate_npu_->Finish(s_.qkvz + channels, qkv_stride)) {
      AssignError(error_msg, "the NPU did not compute the gate");
      return false;
    }
    GatedDeltaNet(
        qkv, qkv_stride, z, z_stride, s_.alpha_beta, l.ssm_conv1d.f32(),
        l.ssm_a.f32(), l.ssm_dt.f32(), l.ssm_norm.f32(), s.conv_state,
        s_.conv_scratch, s_.qn, s_.kn, s_.gdn_raw, s.state, s_.gdn_out,
        tiled && !half_output ? s_.x_q8t : nullptr,
        speculative ? s.state_snapshots : RollbackRows{},
        speculative ? s.conv_snapshots : RollbackRows{}, n_tokens,
        c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim, c.ssm_conv_kernel,
        MatrixRows(n_tokens) && !speculative, convolved, c.rms_eps, stream_,
        out_half, checkpoint, half_stride, out_q8_1 ? s_.gdn_q8_1 : nullptr,
        checkpoint2, out_fp4 ? s_.gdn_fp4_q : nullptr,
        out_fp4 ? s_.gdn_fp4_d : nullptr, speculative ? s.state_next : nullptr,
        grid.data(), static_cast<std::uint32_t>(grid.size()));
  }
  if (!project_output) {
    return true;
  }
  if (ssm_f16) {
    // A padded pass reads the zeroed tail rows of the F16 panel; they are
    // never read back by anything but this GEMM.
    const std::size_t row_halves = half_stride != 0 ? half_stride : value_dim;
    if (ssm_rows > n_tokens &&
        !Check(
            hipMemsetAsync(
                out_half + static_cast<std::size_t>(n_tokens) * row_halves, 0,
                static_cast<std::size_t>(ssm_rows - n_tokens) * row_halves *
                    sizeof(__half),
                stream_),
            "pad SSM F16 rows", error_msg)) {
      return false;
    }
    const auto project = [&](bool half) {
      return Fp4DenseRegF16Gemm(l.ssm_out.data, out_half, out, ssm_rows,
                                static_cast<std::uint32_t>(l.ssm_out.rows),
                                static_cast<std::uint32_t>(l.ssm_out.cols),
                                true, stream_, /*plain=*/true, /*order=*/1U,
                                half_stride, half);
    };
    half_block_ = half_rows_ok_ && out == s_.block_out && project(true);
    if (!half_block_ && !project(false)) {
      AssignError(error_msg, "SSM output F16 GEMM failed");
      return false;
    }
    return true;
  }
  if (ssm_fp5) {
    if (!superroc::core::Fp5DenseGemm(l.ssm_out.data, out_half, out, nullptr,
                                      n_tokens, l.ssm_out.rows, l.ssm_out.cols,
                                      half_stride, 1U, stream_)) {
      AssignError(error_msg, "SSM output ROCmFP5 GEMM failed");
      return false;
    }
    return true;
  }
  if (half_output) {
    half_block_ = half_rows_ok_ && out == s_.block_out;
    if (!DenseF16Gemm(l.ssm_out.data, out_half, out, n_tokens, l.ssm_out.rows,
                      l.ssm_out.cols, stream_, half_stride, kTokGroupDefault,
                      half_block_ ? reinterpret_cast<__half*>(out) : nullptr)) {
      AssignError(error_msg, "SSM output F16 GEMM failed");
      return false;
    }
    return true;
  }
  if (tiled) {
    q8t_src_ = nullptr;
    if (ssm_out_fp4) {
      // The int8 kernel on GatedDeltaNet's staged Q8 (no extra passes).
      // SsmOutTakesTiledQ8 admits only what this kernel accepts, and the
      // float rows were not written on this route, so a decline is an error.
      if (l.down91 && prefill_phase &&
          l.ssm_out.cols <= model_->max_q8_cols() &&
          Q4Down91(l.down91, s_.x_q8t, out, n_tokens, false, stream_))
        return true;
      if (l.ssm_out.cols <= model_->max_q8_cols() &&
          Fp4Int8Gemm(l.ssm_out.data, s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                      l.ssm_out.cols,
                      l.ssm_out.type == GgmlType::kQ4_0_ROCMFP4_FAST,
                      stream_)) {
        return true;
      }
      AssignError(error_msg, "SSM output int8 GEMM declined its input");
      return false;
    }
    if (!W8A8Gemm(l.ssm_out.data, s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                  l.ssm_out.cols, stream_)) {
      AssignError(error_msg, "W8A8 GEMM failed");
      return false;
    }
    return true;
  }
  if (out_q8_1) {
    return Dense(l.ssm_out,
                 Q8Input{s_.gdn_out, s_.gdn_q8_1, n_tokens, value_dim}, out,
                 error_msg);
  }
  if (out_fp4) {
    if (l.out69 && value_dim == 4096 && l.ssm_out.row_group == 1 &&
        n_tokens >= 1 && n_tokens <= 8) {
      if (superroc_fp4_q4_out69(l.out69, s_.gdn_fp4_q, s_.gdn_fp4_d, out,
                                n_tokens, stream_) != SUPERROC_FP4_OK) {
        AssignError(error_msg, "Qwen4 DENSE69 output failed");
        return false;
      }
      static thread_local unsigned seen69 = 0;
      if (!(seen69 & (1u << n_tokens))) {
        std::fprintf(stderr, "SUPERROC_Q4_DENSE69 output rows=%u\n", n_tokens);
        seen69 |= 1u << n_tokens;
      }
      return true;
    }
    if (l.ssm48 && n_tokens >= 1 && n_tokens <= 8) {
      if (superroc_fp4_attn48(l.ssm48, s_.gdn_fp4_q, s_.gdn_fp4_d, out,
                              value_dim, l.ssm_out.rows, n_tokens,
                              stream_) != SUPERROC_FP4_OK) {
        AssignError(error_msg, "ATTN48 SSM output failed");
        return false;
      }
      static const bool logged48 = [] {
        std::fprintf(stderr, "SUPERROC_FN_ATTN48 SSM active\n");
        return true;
      }();
      (void)logged48;
      return true;
    }
    return Dense(l.ssm_out,
                 Q8Input{s_.gdn_out, nullptr, n_tokens, value_dim, s_.gdn_fp4_q,
                         s_.gdn_fp4_d},
                 out, error_msg);
  }
  return Dense(l.ssm_out, s_.gdn_out, out, n_tokens, error_msg);
}

bool Executor::Attention(const DeviceLayer& l, Session::AttentionState& s,
                         const float* x, float* out, std::uint32_t n_tokens,
                         const std::uint32_t* pos,
                         const std::uint32_t* first_block,
                         std::uint32_t start_pos, std::uint32_t pool_grid,
                         std::uint32_t max_context, bool sparse,
                         std::string* error_msg, bool last_only,
                         bool projections_ready, bool project_output,
                         std::uint32_t checkpoint_tokens,
                         std::uint32_t checkpoint_tokens2,
                         std::span<const std::uint32_t> grid_tokens) const {
  const Config& c = config();
  // An attention layer's down91 holds its packed output projection
  // (SUPERROC_Q4_ATTN91): prompt passes of whole 128-row panels quantize
  // the context rows to the tiled Q8 layout and take the int8 kernel.
  // With SUPERROC_Q4_PAD128=1 an unaligned prompt pass takes these aligned
  // routes too: out_rows is the row count padded up to the next multiple of
  // 128. The real rows are converted exactly as for an aligned prompt; the
  // padded source rows are zeroed and their results are never read back.
  const std::uint32_t out_rows = AlignedRows(n_tokens, options_.max_batch);
  const auto project_out = [&](float* dst) {
    if ((Q4F16OutMode() & 1u) != 0 && out_rows % 128 == 0 &&
        F16OutShape(l.attn_out.rows, l.attn_out.cols) &&
        l.attn_out.type == GgmlType::kQ4_0_ROCMFP4_FAST) {
      const auto cols = static_cast<std::uint32_t>(l.attn_out.cols);
      const std::uint32_t pitch = pitched_half_ && out_rows >= kWidePrefillRows
                                      ? cols + kHalfRowPad
                                      : cols;
      const std::size_t need = static_cast<std::size_t>(out_rows) * pitch;
      const std::size_t have = static_cast<std::size_t>(options_.max_batch) *
                               (model_->half_buffer_cols() + kHalfRowPad);
      __half* rows = nullptr;
      if (s_.x_half != nullptr && need <= have) {
        rows = static_cast<__half*>(s_.x_half);
        half_src_ = nullptr;
      } else {
        rows = F16OutScratch(options_.max_batch);
      }
      if (rows != nullptr) {
        if (out_rows > n_tokens &&
            !Check(
                hipMemsetAsync(s_.ctx + static_cast<std::size_t>(n_tokens) *
                                            l.attn_out.cols,
                               0,
                               static_cast<std::size_t>(out_rows - n_tokens) *
                                   l.attn_out.cols * sizeof(float),
                               stream_),
                "pad attention source rows", error_msg)) {
          return false;
        }
        if (pitch == cols)
          NarrowActivations(s_.ctx, rows, false, need, stream_);
        else
          NarrowRows(s_.ctx, rows, false, out_rows, cols, pitch, stream_);
        const auto project = [&](bool half) {
          return Fp4DenseRegF16Gemm(l.attn_out.data, rows, dst, out_rows,
                                    static_cast<std::uint32_t>(l.attn_out.rows),
                                    cols, true, stream_, /*plain=*/true,
                                    /*order=*/1U, pitch, half);
        };
        half_block_ = half_rows_ok_ && dst == s_.block_out && project(true);
        if (half_block_ || project(false))
          return true;
      }
    }
    if (SsmOutHalf2048() && prefill_phase && n_tokens >= kWidePrefillRows &&
        n_tokens <= options_.max_batch && l.attn_out.type == GgmlType::kQ8_0 &&
        l.attn_out.rows == 2048 && l.attn_out.cols == 4096) {
      // F16 rows off the 8 KiB pitch, in the projection's rows: the split
      // query, gate, key and value rows replaced those.
      constexpr std::uint32_t kPitch = 4096 + 32;
      static_assert(kPitch * sizeof(__half) <= 9216 * sizeof(float));
      auto* const rows = reinterpret_cast<__half*>(s_.qg);
      NarrowRows(s_.ctx, rows, false, n_tokens, 4096, kPitch, stream_);
      half_block_ = half_rows_ok_ && dst == s_.block_out;
      if (DenseF16Gemm(l.attn_out.data, rows, dst, n_tokens, 2048, 4096,
                       stream_, kPitch, kTokGroupDefault,
                       half_block_ ? reinterpret_cast<__half*>(dst) : nullptr))
        return true;
      half_block_ = false;
    }
    if (l.down91 && prefill_phase && out_rows >= 128 && out_rows % 128 == 0 &&
        l.attn_out.cols <= model_->max_q8_cols()) {
      if (out_rows > n_tokens &&
          !Check(hipMemsetAsync(s_.ctx + static_cast<std::size_t>(n_tokens) *
                                             l.attn_out.cols,
                                0,
                                static_cast<std::size_t>(out_rows - n_tokens) *
                                    l.attn_out.cols * sizeof(float),
                                stream_),
                 "pad attention source rows", error_msg)) {
        return false;
      }
      QuantizeQ8Tiled(s_.ctx, s_.x_q8t, out_rows, l.attn_out.cols, stream_);
      q8t_src_ = nullptr;
      if (Q4Down91(l.down91, s_.x_q8t, dst, out_rows, false, stream_))
        return true;
    }
    return Dense(l.attn_out, s_.ctx, dst, n_tokens, error_msg);
  };
  const std::uint32_t kv_row = c.AttentionKvDim();
  const std::uint32_t index_capacity =
      IndexerCapacity(c, options_.max_batch, max_context);
  bool prepared = false;
  if (!l.attn_qkv.empty()) {
    const bool fused_projection =
        !projections_ready && n_tokens >= kWidePrefillRows &&
        n_tokens <= options_.max_batch && DenseF16Route(l.attn_qkv, n_tokens) &&
        !FnInt4Applies(l.attn_qkv, n_tokens) &&
        ((l.attn_qkv.rows == 13312 && l.attn_qkv.cols == 2560 &&
          c.num_heads == 24) ||
         (l.attn_qkv.rows == 9216 && l.attn_qkv.cols == 2048 &&
          c.num_heads == 16)) &&
        c.num_kv_heads == 2 && c.head_dim == 256 && c.rotary_dim == 64;
    if (fused_projection) {
      PrepareHalfInput(x, n_tokens, l.attn_qkv.cols, true);
      prepared = AttentionF16Gemm(
          l.attn_qkv.data, static_cast<const __half*>(s_.x_half),
          l.attn_q_norm.f32(), l.attn_k_norm.f32(), s_.q, s_.attn_gate,
          s.k_cache, s.v_cache, n_tokens, pos, c.rope_theta, c.rms_eps, stream_,
          s.rope, l.attn_qkv.rows, l.attn_qkv.cols, half_pitch_);
      if (!prepared) {
        AssignError(error_msg, "fused attention projection failed");
        return false;
      }
    } else {
      if (!projections_ready &&
          !Dense(l.attn_qkv, x, s_.qg, n_tokens, error_msg)) {
        return false;
      }
      prepared = PrepareAttention(
          s_.qg, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
          s_.q, s_.attn_gate, s.k_cache, s.v_cache, n_tokens, c.num_heads,
          c.num_kv_heads, c.head_dim, c.rotary_dim, pos, c.rope_theta,
          c.rms_eps, stream_, s.rope, prefill_phase);
      if (!prepared) {
        UnpackQGate(s_.qg, l.attn_qkv.rows, s_.q, s_.attn_gate, s_.k, s_.v,
                    n_tokens, c.num_heads, c.head_dim, kv_row, stream_);
      }
    }
  } else {
    // Q|gate split in the GEMM epilogue (kills
    // UnpackQGateKernel). Exact geometry + wide batch only; short
    // batches, decode and the kill switch keep Dense + Unpack.
    Q8Input xq;
    bool attn_split = false;
    if (!projections_ready && MatrixRows(n_tokens) && n_tokens >= 96 &&
        n_tokens <= options_.max_batch && Fp4PrefillF16() &&
        (l.attn_q.type == GgmlType::kQ4_0_ROCMFP4 ||
         l.attn_q.type == GgmlType::kQ4_0_ROCMFP4_FAST) &&
        c.head_dim == 256 && l.attn_q.rows == 2 * c.AttentionQDim() &&
        l.attn_q.cols == c.hidden_size &&
        c.hidden_size <= model_->max_half_cols() &&
        (c.hidden_size == 2560 || PfQSplit2048())) {
      PrepareHalfInput(x, n_tokens, c.hidden_size, true);
      attn_split = Fp4SplitF16Gemm(
          l.attn_q.data, static_cast<const __half*>(s_.x_half), s_.q,
          s_.attn_gate, n_tokens, l.attn_q.rows, l.attn_q.cols,
          l.attn_q.type == GgmlType::kQ4_0_ROCMFP4_FAST, stream_,
          kTokGroupDefault, half_pitch_);
    }
    const bool attn_fp4 =
        IsFp4(l.attn_q.type) && IsFp4(l.attn_k.type) && IsFp4(l.attn_v.type);
    if (!projections_ready) {
      if (!(attn_fp4 ? QuantizeFp4(x, n_tokens, c.hidden_size, &xq, error_msg)
                     : Quantize(x, n_tokens, c.hidden_size, &xq, error_msg))) {
        return false;
      }
      static const bool enable_kv32 = LfnEnvExact1("SUPERROC_FN_KV32");
      const bool kv32 =
          enable_kv32 && !attn_split && !MatrixRows(n_tokens) &&
          !copy_verify_phase && n_tokens > 0 && n_tokens <= 8 &&
          xq.data != nullptr && c.hidden_size == 2560 && kv_row == 512 &&
          c.num_heads == 24 && c.num_kv_heads == 2 && c.head_dim == 256 &&
          IsFp4(l.attn_q.type) && l.attn_q.rows == 12288 &&
          l.attn_q.cols == 2560 && l.attn_k.type == GgmlType::kQ8_0 &&
          l.attn_v.type == GgmlType::kQ8_0 && l.attn_k.rows == 512 &&
          l.attn_v.rows == 512 && l.attn_k.cols == 2560 &&
          l.attn_v.cols == 2560;
      const auto query = [&] {
        if (l.q48 && !attn_split && !MatrixRows(n_tokens) && n_tokens >= 1 &&
            n_tokens <= 8 && MixFp4Q8() &&
            ReadyFp4Mixed(x, n_tokens, c.hidden_size)) {
          if (superroc_fp4_attn48(l.q48, s_.mixed_fp4_q, s_.mixed_fp4_d, s_.qg,
                                  c.hidden_size, l.attn_q.rows, n_tokens,
                                  stream_) != SUPERROC_FP4_OK) {
            AssignError(error_msg, "ATTN48 Q projection failed");
            return false;
          }
          static const bool logged48 = [] {
            std::fprintf(stderr, "SUPERROC_FN_ATTN48 Q active\n");
            return true;
          }();
          (void)logged48;
          return true;
        }
        return attn_split || Dense(l.attn_q, xq, s_.qg, error_msg);
      };
      const auto kv = [&](hipStream_t stream) {
        const bool packed = l.k48 && l.v48;
        if (packed) {
          static const bool logged48 = [] {
            std::fprintf(stderr, "SUPERROC_FN_ATTN48 KV active\n");
            return true;
          }();
          (void)logged48;
        }
        const int status =
            packed ? qfn_mmq_attn48(l.k48, l.v48, xq.data, s_.k, s_.v, n_tokens,
                                    stream)
                   : qfn_mmq_kv32(l.attn_k.data, l.attn_v.data, xq.data, s_.k,
                                  s_.v, n_tokens, stream);
        if (status != 0) {
          AssignError(error_msg, "Q8 key/value projection failed");
          return false;
        }
        return true;
      };
      // Q reads the existing mixed FP4 activation and K/V read its Q8 copy.
      // Scratch qg, k and v are disjoint. Join before PrepareAttentionSplit.
      if (kv32 && (capture47_ & 2) && MixFp4Q8() &&
          ReadyFp4Mixed(x, n_tokens, c.hidden_size)) {
        if (!Fork47(
                stream_, branch47_, ready47_, done47_,
                [&] { return kv(branch47_); }, query, error_msg))
          return false;
        static const bool logged = [] {
          std::fprintf(stderr, "SUPERROC_FN_PIPE47 KV branch captured\n");
          return true;
        }();
        (void)logged;
      } else if (!query() || (kv32 && !kv(stream_))) {
        return false;
      }
      if (kv32) {
        static const bool logged = [] {
          std::fprintf(stderr, "SUPERROC_FN_KV32 1 (Q8 K/V paired grid)\n");
          return true;
        }();
        (void)logged;
      } else if (!Dense(l.attn_k, xq, s_.k, error_msg) ||
                 !Dense(l.attn_v, xq, s_.v, error_msg)) {
        return false;
      }
    }
    if (attn_split && c.hidden_size == 2048 && c.num_heads == 16 &&
        c.num_kv_heads == 2 && c.head_dim == 256 && c.rotary_dim == 64) {
      static const unsigned mode = []() {
        const char* s = std::getenv("SUPERROC_Q4_PREP92");
        return s && (*s == '1' || *s == '2' || *s == '4') && !s[1]
                   ? unsigned(*s - '0')
                   : 0U;
      }();
      if (mode) {
        prepared =
            Prepare92(s_.k, s_.v, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
                      s_.q, s.k_cache, s.v_cache, n_tokens, pos, c.rope_theta,
                      c.rms_eps, stream_, s.rope, mode);
        if (prepared) {
          static const bool logged = [] {
            std::fprintf(stderr, "Q4_PREP92 group=%u\n", mode);
            return true;
          }();
          (void)logged;
        }
      }
    }
    if (!attn_split && PrepAttnSplit() && !MatrixRows(n_tokens)) {
      // Unpack + Q/K norms + rotary + KV stores in one launch
      // (SUPERROC_FN_PREP_ATTN_SPLIT), with their arithmetic.
      prepared = PrepareAttentionSplit(
          s_.qg, 2 * c.AttentionQDim(), s_.k, s_.v, l.attn_q_norm.f32(),
          l.attn_k_norm.f32(), s_.q, s_.attn_gate, s.k_cache, s.v_cache,
          n_tokens, c.num_heads, c.num_kv_heads, c.head_dim, c.rotary_dim, pos,
          c.rope_theta, c.rms_eps, stream_, s.rope);
    }
    if (!attn_split && !prepared) {
      UnpackQGate(s_.qg, 2 * c.AttentionQDim(), s_.q, s_.attn_gate, nullptr,
                  nullptr, n_tokens, c.num_heads, c.head_dim, 0, stream_);
    }
  }
  if (!prepared) {
    RmsNormRows(s_.q, l.attn_q_norm.f32(), s_.q, n_tokens * c.num_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    RmsNormRows(s_.k, l.attn_k_norm.f32(), s_.k, n_tokens * c.num_kv_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    Rope(s_.q, n_tokens, c.num_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope);
    Rope(s_.k, n_tokens, c.num_kv_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope);
    StoreKv(s_.k, s.k_cache, n_tokens, kv_row, pos, stream_);
    StoreKv(s_.v, s.v_cache, n_tokens, kv_row, pos, stream_);
  }

  const bool index_apart = n_tokens <= kVecBatch && s_.narrow_mask != nullptr;
  float* const index_q = index_apart ? s_.narrow_iq : s_.iq;
  float* const index_rows = index_apart ? s_.narrow_ik : s_.ik;
  std::uint32_t* const index_mask = index_apart ? s_.narrow_mask : s_.mask;
  const bool index_step =
      sparse && s.index_k != nullptr && n_tokens <= kVecBatch &&
      (NarrowSelect() & kNarrowIndexStep) != 0 &&
      IndexStepTakes(n_tokens, c.indexer_heads, c.compress_ratio,
                     c.indexer_head_dim, c.rotary_dim);
  // Raw keys survive only until pooling. The ring holds the initial
  // pre-budget backlog and a batch, independently for trunk and predictor.
  if (s.index_k != nullptr) {
    bool ik_ok;
    if (projections_ready && !prefill_phase) {
      ik_ok = DenseBatch(l.indexer_k, x, index_rows, n_tokens, error_msg);
    } else if (IsFp4(l.indexer_k.type) && MixFp4Q8() &&
               ReadyFp4Mixed(x, n_tokens, c.hidden_size)) {
      // The mix epilogue already quantized x for the FP4 GEMVs.
      const Q8Input iq{
          x, nullptr, n_tokens, c.hidden_size, s_.mixed_fp4_q, s_.mixed_fp4_d};
      ik_ok = Dense(l.indexer_k, iq, index_rows, error_msg);
    } else {
      ik_ok = Dense(l.indexer_k, x, index_rows, n_tokens, error_msg, start_pos);
    }
    if (!ik_ok) {
      return false;
    }
    if (!index_step) {
      StoreRows(index_rows, s.index_k, n_tokens, c.indexer_head_dim, pos,
                index_capacity, stream_);
    }
  }
  const std::uint32_t* mask = nullptr;
  bool lists_ready = false;
  if (sparse) {
    bool iq_ok;
    if (IsFp4(l.indexer_q.type) && MixFp4Q8() &&
        ReadyFp4Mixed(x, n_tokens, c.hidden_size)) {
      const Q8Input iq{
          x, nullptr, n_tokens, c.hidden_size, s_.mixed_fp4_q, s_.mixed_fp4_d};
      iq_ok = Dense(l.indexer_q, iq, index_q, error_msg);
    } else {
      iq_ok = Dense(l.indexer_q, x, index_q, n_tokens, error_msg, start_pos);
    }
    if (!iq_ok) {
      return false;
    }
    if (index_step) {
      if (!IndexStep(index_q, l.indexer_q_norm.f32(), c.indexer_heads,
                     index_rows, s.index_k, l.indexer_k_norm.f32(), s.block_k,
                     first_block, pos, n_tokens, pool_grid, c.compress_ratio,
                     c.indexer_head_dim, c.rotary_dim, c.rope_theta, c.rms_eps,
                     index_capacity, stream_, s.rope)) {
        AssignError(error_msg, "indexer step refused");
        return false;
      }
    } else {
      RmsNormRows(index_q, l.indexer_q_norm.f32(), index_q,
                  n_tokens * c.indexer_heads, c.indexer_head_dim, 1, c.rms_eps,
                  stream_);
      Rope(index_q, n_tokens, c.indexer_heads, c.indexer_head_dim, c.rotary_dim,
           pos, c.rope_theta, stream_, s.rope);
      PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k,
                        first_block, pos, n_tokens, pool_grid, c.compress_ratio,
                        c.indexer_head_dim, c.rotary_dim, c.rope_theta,
                        c.rms_eps, index_capacity, stream_, s.rope);
    }
    if (s.block_k8 != nullptr) {
      ShadowBlocks(s.block_k, s.block_k8, s.block_meta, first_block, pos,
                   n_tokens, c.compress_ratio, pool_grid, 0, 0, stream_);
    }
    // Align score rows to full cache lines. The selector still considers
    // only complete causal blocks, so padding cannot change the ranking.
    // Wide prefill is never captured: compact score rows to the populated
    // context. Graphs retain the maximum stride for replay at later positions.
    const auto score_context =
        n_tokens > kVecBatch ? start_pos + n_tokens : max_context;
    const std::uint32_t blocks =
        (score_context + c.compress_ratio - 1) / c.compress_ratio;
    const std::uint32_t max_blocks = (blocks + 31) / 32 * 32;
    // Query rows are independent; rounding down to a power of two wasted
    // up to half the bounded scratch and doubled launches above 160K.
    const auto select_chunk = static_cast<std::uint32_t>(
        std::min(std::size_t{512}, select_score_floats_ / max_blocks));
    // Catch-up consumes only the final attention tile. Cover its masks even
    // when the dense/sparse boundary shifts the four-query sparse groups.
    const auto first_query = last_only && n_tokens > 16 ? n_tokens - 16 : 0U;
    // A drafter chain step of a session past the depth gate reuses the
    // previous drafter row's selection (UpdateDepthGate, MtpForward).
    const bool reuse = mtp_attention_ && mtp_reuse_now_ && mtp_mask_ != nullptr;
    for (std::uint32_t t0 = reuse ? n_tokens : first_query; t0 < n_tokens;
         t0 += select_chunk) {
      const std::uint32_t n = std::min(select_chunk, n_tokens - t0);
      // Batches wider than kVecBatch are never captured, so the host
      // position bounds the scored range (a replayed graph must cover
      // max_blocks).
      const std::uint32_t live =
          n_tokens > kVecBatch ? (start_pos + t0 + n) / c.compress_ratio : 0;
      // A session past the depth gate (UpdateDepthGate) selects decode and
      // verify rows through the exact bounded prefilter.
      if (s.block_k8 != nullptr && bound_hist_ != nullptr && n <= 4 &&
          n_tokens <= kVecBatch && max_blocks <= mask_words_ * 32 &&
          SelectBlocksBounded(
              index_q + static_cast<std::size_t>(t0) * c.indexer_heads *
                            c.indexer_head_dim,
              s.block_k, s.block_k8, s.block_meta,
              index_mask + static_cast<std::size_t>(t0) * mask_words_,
              bound_q8_, bound_qmeta_, bound_upper_, bound_hist_, bound_tau_,
              bound_counts_, bound_list_, nullptr, n, pos, t0, c.indexer_heads,
              c.indexer_head_dim, c.compress_ratio,
              c.indexer_top_k / c.compress_ratio, mask_words_, max_blocks,
              stream_)) {
        continue;
      }
      // The lists hold one narrow batch; the attention below reads them when
      // it splits its key tiles.
      const bool with_lists = (NarrowSelect() & kNarrowMarkList) != 0 &&
                              n == n_tokens && n_tokens <= kVecBatch &&
                              !MatrixRows(n_tokens) && c.compress_ratio == 4 &&
                              !reuse;
      SelectBlocks(
          index_q + static_cast<std::size_t>(t0) * c.indexer_heads *
                        c.indexer_head_dim,
          s.block_k, index_mask + static_cast<std::size_t>(t0) * mask_words_,
          s_.scores, n, pos, t0, c.indexer_heads, c.indexer_head_dim,
          c.compress_ratio, c.indexer_top_k / c.compress_ratio, mask_words_,
          max_blocks, stream_, live, with_lists ? s_.attn_lists : nullptr,
          with_lists ? s_.attn_counts : nullptr,
          with_lists ? c.indexer_top_k / c.compress_ratio : 0);
      lists_ready = with_lists;
    }
    mask = index_mask;
    if (reuse) {
      MarkNewestBlock(mtp_mask_, pos, n_tokens - 1, c.compress_ratio,
                      c.indexer_top_k / c.compress_ratio, stream_);
      mask = mtp_mask_;
    } else if (mtp_attention_ && mtp_mask_ != nullptr &&
               !Check(superroc::hip::DirectMemcpyAsync(
                          mtp_mask_,
                          index_mask + std::size_t{n_tokens - 1} * mask_words_,
                          std::size_t{mask_words_} * sizeof(std::uint32_t),
                          hipMemcpyDeviceToDevice, stream_),
                      "drafter selection keep", error_msg)) {
      return false;
    }
  }
  // Wide batches run the fused WMMA kernel (never inside a graph: the kv
  // extent is a host value), output gate included, skipping the key tiles
  // no query of a block selected; the per-token kernel covers the rest.
  if (last_only &&
      !Check(hipMemsetAsync(s_.ctx, 0,
                            static_cast<std::size_t>(n_tokens) *
                                c.AttentionQDim() * sizeof(float),
                            stream_),
             "partial attention output initialization", error_msg)) {
    return false;
  }
  // Queries before the token budget always take the dense tiles, also in a
  // batch that crosses it, so each position's key sweep (and its rounding)
  // does not depend on where the prefill chunks fall. The sparse part goes
  // first: it is the launch that can be refused.
  const auto attend = [&](std::uint32_t first, std::uint32_t rows, bool last) {
    const std::uint32_t pos = start_pos + first;
    const std::uint32_t dense_rows = mask != nullptr && pos < c.indexer_top_k
                                         ? std::min(rows, c.indexer_top_k - pos)
                                         : 0;
    const auto at = [&](std::uint32_t row) {
      return std::size_t{first + row} * c.AttentionQDim();
    };
    return (dense_rows == rows ||
            WmmaCausalAttention(
                s_.q + at(dense_rows), s_.attn_gate + at(dense_rows), s.k_cache,
                s.v_cache,
                mask ? mask + std::size_t{first + dense_rows} * mask_words_
                     : nullptr,
                mask_words_, s_.ctx + at(dense_rows), rows - dense_rows,
                pos + dense_rows, c.num_heads, c.num_kv_heads, c.head_dim,
                c.compress_ratio, stream_, last,
                WmmaLongUnion() != 0 && c.compress_ratio != 0
                    ? c.indexer_top_k / c.compress_ratio
                    : 0,
                WmmaLongUnion() == 2,
                c.compress_ratio != 0 ? c.indexer_top_k / c.compress_ratio
                                      : 0)) &&
           (dense_rows == 0 || (last && dense_rows != rows) ||
            WmmaCausalAttention(s_.q + at(0), s_.attn_gate + at(0), s.k_cache,
                                s.v_cache, nullptr, mask_words_, s_.ctx + at(0),
                                dense_rows, pos, c.num_heads, c.num_kv_heads,
                                c.head_dim, c.compress_ratio, stream_, last));
  };
  // The late point P (SUPERROC_TAIL_CAPTURE) does not split the queries: a
  // split there regroups sparse tiles and changes this request's arithmetic.
  // Its checkpoint keeps the K/V rows and states this pass computes, like any
  // earlier pass's cached prefix; only the stable boundary keeps its split.
  // The per-row kernel below has no query grouping, so a checkpoint split
  // only matters where the WMMA tiles serve the heads (Flash-Next's 24).
  if (!grid_tokens.empty() &&
      WmmaCausalAttentionSupports(c.num_heads, c.num_kv_heads, c.head_dim,
                                  c.compress_ratio)) {
    // Grid rows used to end their passes. Group the queries as those passes
    // did, so the reply does not depend on which layout served the prompt.
    std::uint32_t first = 0;
    const auto attend_to = [&](std::uint32_t last) {
      const auto begin = std::exchange(first, last);
      return last <= begin || attend(begin, last - begin, false);
    };
    bool served = true;
    for (const auto row : grid_tokens)
      served = served && attend_to(row);
    if (checkpoint_tokens != 0 && checkpoint_tokens < n_tokens)
      served = served && attend_to(checkpoint_tokens);
    if (served && attend_to(n_tokens)) {
      return !project_output || project_out(out);
    }
    // Refused: as below, the per-row kernel rewrites every row.
  }
  if (checkpoint_tokens != 0 && checkpoint_tokens < n_tokens &&
      WmmaCausalAttentionSupports(c.num_heads, c.num_kv_heads, c.head_dim,
                                  c.compress_ratio)) {
    // Sparse tiles compact the union of their queries' selected keys.
    // Keep the checkpoint's query grouping identical to a pass ending there.
    if (attend(0, checkpoint_tokens, false) &&
        attend(checkpoint_tokens, n_tokens - checkpoint_tokens, false)) {
      return !project_output || project_out(out);
    }
    // Refused (a pass past the tiles' union-mask capacity): the per-row
    // kernel below rewrites every row and has no query grouping to keep.
  }
  if (MatrixRows(n_tokens) && attend(0, n_tokens, last_only)) {
    return !project_output || project_out(out);
  }
  // Narrow batches split each row's key tiles over kAttnSplits blocks so a
  // decode step at depth fills the device.
  const bool split = !MatrixRows(n_tokens);
  // A last-only pass refused by the tiles (past their union capacity) needs
  // only its final tile: the selection above scored just those rows, so the
  // others hold stale masks, and attending them (often every key) cost
  // seconds per layer pass past 262,144 tokens. The output was zeroed above.
  // SUPERROC_FN_LAST_ONLY_ROWS=0 restores the full launch.
  constexpr std::uint32_t kLastOnlyRows = 16;
  // As in `attend`: rows before the token budget keep the dense key sweep.
  const std::uint32_t dense_below = c.compress_ratio > 0 ? c.indexer_top_k : 0;
  if (last_only && !split && n_tokens > kLastOnlyRows && LastOnlyRows()) {
    rocm::Attention(s_.q, s.k_cache, s.v_cache, mask, mask_words_, s_.ctx,
                    nullptr, kAttnSplits, kLastOnlyRows, pos, c.num_heads,
                    c.num_kv_heads, c.head_dim, c.compress_ratio, stream_,
                    nullptr, nullptr, 0, false, n_tokens - kLastOnlyRows,
                    dense_below);
  } else {
    rocm::Attention(
        s_.q, s.k_cache, s.v_cache, mask, mask_words_, s_.ctx,
        split ? s_.attn_partials : nullptr, kAttnSplits, n_tokens, pos,
        c.num_heads, c.num_kv_heads, c.head_dim, c.compress_ratio, stream_,
        split ? s_.attn_lists : nullptr, split ? s_.attn_counts : nullptr,
        c.compress_ratio > 0 ? c.indexer_top_k / c.compress_ratio : 0,
        LfnVerifyAttnShared(), 0, dense_below, lists_ready);
  }
  const std::uint32_t q_dim = c.AttentionQDim();
  const std::size_t ctx_count = static_cast<std::size_t>(n_tokens) * q_dim;
  // A decode batch's output projection reads the gate's Q8_1 rows.
  if (project_output && split && l.attn_out.type == GgmlType::kQ8_0 &&
      l.attn_out.cols == q_dim && UnpaddedQ8(q_dim) &&
      SigmoidMulQ8_1(s_.ctx, s_.attn_gate, ctx_count, s_.ctx_q8_1, stream_)) {
    if (l.out48 && !MatrixRows(n_tokens) && n_tokens >= 1 && n_tokens <= 8) {
      if (qfn_mmq_attn48(l.out48, nullptr, s_.ctx_q8_1, out, nullptr, n_tokens,
                         stream_) != 0) {
        AssignError(error_msg, "ATTN48 attention output failed");
        return false;
      }
      static const bool logged48 = [] {
        std::fprintf(stderr, "SUPERROC_FN_ATTN48 OUT active\n");
        return true;
      }();
      (void)logged48;
      return true;
    }
    return Dense(l.attn_out, Q8Input{s_.ctx, s_.ctx_q8_1, n_tokens, q_dim}, out,
                 error_msg);
  }
  SigmoidMul(s_.ctx, s_.attn_gate, ctx_count, stream_);
  return !project_output || Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg);
}

const void* Executor::Shared20(const DeviceLayer& l, const float* x,
                               std::uint32_t n_tokens, bool last_only) const {
  static const bool on = LfnEnvDefaultOn("SUPERROC_Q4_SHARED20");
  const Config& c = config();
  const auto fits = [](const DeviceTensor& t, std::uint32_t rows,
                       std::uint32_t cols) {
    return t.type == GgmlType::kQ8_0 && t.experts == 1 && t.rows == rows &&
           t.cols == cols;
  };
  if (!on || last_only || MatrixRows(n_tokens) || ExpertMatrixRows(n_tokens) ||
      n_tokens == 0 || n_tokens > kVecBatch || c.hidden_size != 2048 ||
      c.num_experts != 256 || c.num_experts_file > 32 ||
      !fits(l.router, 257, 2048) || !fits(l.shexp_gate, 512, 2048) ||
      !fits(l.shexp_up, 512, 2048) || !fits(l.shexp_down, 2048, 512) ||
      FnInt4Applies(l.router, n_tokens) ||
      FnInt4Applies(l.shexp_down, n_tokens)) {
    return nullptr;
  }
  return ReadyQ8(x, n_tokens, c.hidden_size);
}

bool Executor::Moe(const DeviceLayer& l, const float* x, float* out,
                   std::uint32_t n_tokens, std::string* error_msg,
                   bool last_only, bool shared_prompt) const {
  const Config& c = config();
  const std::uint32_t used = ActiveExperts();
  shexp_fp4_src_ = nullptr;
  if (PlaceTablesDisagree(l)) {
    AssignError(error_msg,
                "two-level experts: place tables need high ROCmFP5 and low "
                "FAST stacks in groups of two");
    return false;
  }
  const bool two_levels = TwoLevels(l);
  // Router logits and the shared-expert gate come out of one GEMM.
  // Only target decode using the mixer's exact prequantized Q8 rows.
  // The draft block's routed tensors have a different storage type.
  static const bool enable_shared31 = LfnEnvExact1("SUPERROC_FN_SHARED31");
  const void* shared31 = nullptr;
  bool shared20 = false;
  // Experts of two widths change nothing here: the router and the shared
  // expert are the file's own, and leave_out below stays false for them.
  static const bool two_shared31 = LfnEnvDefaultOn("SUPERROC_FN_TWO_SHARED31");
  if (enable_shared31 && (!two_levels || two_shared31) && !last_only &&
      !MatrixRows(n_tokens) && !ExpertMatrixRows(n_tokens) && n_tokens >= 1 &&
      n_tokens <= 8 && c.hidden_size == 2560 && c.num_experts == 512 &&
      (used == 6 || used == 7 || used == 8 || used == 10) &&
      (two_levels || l.ffn_gate_exps.type == GgmlType::kQ4_0_ROCMFP4_FAST) &&
      l.router.type == GgmlType::kQ8_0 && l.router.rows == 513 &&
      l.shexp_gate.type == GgmlType::kQ8_0 && l.shexp_gate.rows == 640 &&
      l.shexp_up.type == GgmlType::kQ8_0 && l.shexp_up.rows == 640 &&
      l.router.cols == 2560 && l.shexp_gate.cols == 2560 &&
      l.shexp_up.cols == 2560 && !FnInt4Applies(l.router, n_tokens)) {
    shared31 = ReadyQ8(x, n_tokens, c.hidden_size);
  }
  if (shared31) {
    if (qfn_mmq_router_shared31(l.router.data, l.shexp_up.data,
                                l.shexp_gate.data, shared31, s_.router,
                                s_.shexp_up, n_tokens, stream_) != 0) {
      AssignError(error_msg, "Q8 router and shared expert projection failed");
      return false;
    }
    static const bool logged = [] {
      std::fprintf(stderr,
                   "SUPERROC_FN_SHARED31 1 (Q8 router and shared gate/up)\n");
      return true;
    }();
    (void)logged;
  } else if (const void* ready = Shared20(l, x, n_tokens, last_only)) {
    if (qfn_mmq_router_shared20(
            l.router.data, l.shexp_up.data, l.shexp_gate.data, ready, s_.router,
            s_.shexp_up, static_cast<int>(n_tokens), stream_) != 0) {
      AssignError(error_msg, "joint router and shared expert launch failed");
      return false;
    }
    shared20 = true;
    static const bool logged = [] {
      std::fprintf(stderr, "SUPERROC_Q4_SHARED20 router and shared expert\n");
      return true;
    }();
    (void)logged;
  } else if (!Dense(l.router, x, s_.router, n_tokens, error_msg)) {
    return false;
  }
  // The draft block keeps all of its experts. The grouped reply kernels read
  // nothing for a slot that is left out; a prompt still reads it (its tiles
  // hold most experts anyway: no gain measured) and gives it no weight.
  const float floor = in_draft_head_ ? 0.0F : ExpertFloor();
  const std::uint32_t keep = in_draft_head_ ? 32U : ExpertKeep();
  const float tail = in_draft_head_ ? 0.0F : ExpertTail();
  const bool leave_out = (floor > 0.0F || keep < used || tail > 0.0F) &&
                         !MatrixRows(n_tokens) && !ExpertMatrixRows(n_tokens) &&
                         n_tokens <= kVecBatch &&
                         IsFastExpert(l.ffn_gate_exps.type) &&
                         l.ffn_up_exps.type == l.ffn_gate_exps.type &&
                         l.ffn_down_exps.type == l.ffn_gate_exps.type &&
                         ((c.hidden_size == 2560 && c.expert_ff == 640) ||
                          (c.hidden_size == 2048 && c.expert_ff == 512));
  static const bool pack33 = LfnEnvExact1("SUPERROC_FN_PACK33");
  void* packed33 = nullptr;
  if (pack33 && shared31 && l.shexp_down.type == GgmlType::kQ8_0 &&
      l.shexp_down.rows == 2560 && l.shexp_down.cols == 640 &&
      !FnInt4Applies(l.shexp_down, n_tokens)) {
    packed33 = s_.x_q8[q8_slot_];
    q8_slot_ ^= 1u;
    RouterPack33(s_.router, s_.ids, s_.weights, n_tokens, used,
                 c.num_experts_file, s_.shexp_up, packed33,
                 qfn_mmq_q8_1_bytes(1, 640) / 36 * 32, stream_, floor,
                 leave_out, keep, tail);
    static const bool logged = [] {
      std::fprintf(stderr, "SUPERROC_FN_PACK33 router and shared packing\n");
      return true;
    }();
    (void)logged;
  } else if (shared20) {
    // One launch selects the experts and quantizes the shared expert's rows.
    packed33 = s_.x_q8[q8_slot_];
    q8_slot_ ^= 1u;
    RouterPack20(s_.router, s_.ids, s_.weights, n_tokens, used,
                 c.num_experts_file, s_.shexp_up, packed33,
                 qfn_mmq_q8_1_bytes(1, 512) / 36 * 32, stream_, floor,
                 leave_out, keep, tail);
  } else {
    RouterTopK(s_.router, c.num_experts + 1, s_.ids, s_.weights, n_tokens,
               c.num_experts, used, c.num_experts_file, stream_, floor,
               leave_out, keep, tail);
  }
  if (prof_il_ >= 0) {
    ProfMark(prof_il_, 4);
  }
  std::uint32_t device_tiles = 0;
  if (ExpertMatrixRows(n_tokens)) {
    ExpertCounts(s_.ids, s_.expert_counts, n_tokens, c.num_experts, used,
                 stream_);
    static const bool short_route =
        LfnEnvExact1("SUPERROC_Q4_SHORT_ROUTE124") &&
        !RoutedF16DecodeCommitOn();
    // Combined cold prompts originate from individual BN16 batches. Keep
    // that tile geometry even when the joined batch crosses 64 rows, and
    // let the device construct the map before the three expert projections.
    const bool joint_route =
        !two_levels && shared_prompt && n_tokens < kWidePrefillRows &&
        !RoutedF16DecodeCommitOn() && IsFastExpert(l.ffn_gate_exps.type) &&
        l.ffn_up_exps.type == l.ffn_gate_exps.type &&
        l.ffn_down_exps.type == l.ffn_gate_exps.type;
    if (HasRoutedHalf(l) && WmmaExperts(l, n_tokens)) {
      const auto slots = n_tokens * used;
      device_tiles = std::min(slots, (slots + 127u * c.num_experts) / 128u);
    } else if (!two_levels && (joint_route || (short_route && n_tokens < 64)) &&
               prefill_phase && !in_draft_head_ && !last_only && n_tokens &&
               c.hidden_size == 2048 && c.expert_ff == 512 &&
               c.num_layers == 40 && c.num_experts == 256 && used == 8 &&
               IsFastExpert(l.ffn_gate_exps.type) &&
               l.ffn_gate_exps.row_group == 2 && l.ffn_up_exps.row_group == 2 &&
               l.ffn_down_exps.row_group == 2 && WmmaExperts(l, n_tokens)) {
      // Each live 16-row tile takes at least one assignment. Padding adds
      // at most 15 rows per expert, even if some assignments are missing.
      const std::uint32_t slots = n_tokens * used;
      device_tiles =
          std::min<std::uint32_t>(slots, (slots + 15u * c.num_experts) / 16u);
    } else if (!Check(superroc::hip::DirectMemcpyAsync(
                          counts_host_, s_.expert_counts,
                          c.num_experts * sizeof(std::uint32_t),
                          hipMemcpyDeviceToHost, stream_),
                      "expert counts download", error_msg) ||
               !Check(hipEventRecord(counts_ready_, stream_),
                      "expert counts event", error_msg)) {
      return false;
    }
  }
  // The shared expert (gated by the last router row) does not depend on
  // routing. Queue its GEMMs after the count download, then prepare the
  // routed dispatch on the CPU without waiting for these GEMMs to finish.
  shexp_half_ready_ = false;
  PfSpan shared_span(PfStage::kShared, stream_);
  if (shared20)
    fp4_x_ready_ = nullptr;
  else if (!shared31 && !GatedDense(l.shexp_up, l.shexp_gate, x, s_.shexp_up,
                                    n_tokens, &l.shexp_down, error_msg)) {
    return false;
  }
  if (shexp_half_ready_) {
    shexp_half_ready_ = false;
    // F16 block rows are left only where the experts' epilogue is folded into
    // the combine, which then reads both.
    half_shexp_ = half_block_ && out == s_.block_out &&
                  l.shexp_down.type == GgmlType::kQ8_0;
    const bool down_ok =
        IsFp4(l.shexp_down.type)
            ? Fp4DenseF16Gemm(l.shexp_down.data, s_.shexp_half, s_.shexp_out,
                              n_tokens, l.shexp_down.rows, l.shexp_down.cols,
                              l.shexp_down.type == GgmlType::kQ4_0_ROCMFP4_FAST,
                              stream_)
            : DenseF16Gemm(l.shexp_down.data, s_.shexp_half, s_.shexp_out,
                           n_tokens, l.shexp_down.rows, l.shexp_down.cols,
                           stream_, 0, kTokGroupDefault,
                           half_shexp_ ? reinterpret_cast<__half*>(s_.shexp_out)
                                       : nullptr);
    if (!down_ok) {
      AssignError(error_msg, "shared expert F16 GEMM failed");
      return false;
    }
  } else if (packed33) {
    // PACK33 has finished writing IDs, weights and the shared Q8 activation.
    // The fast FP4 path below reads only its own input, IDs and weights and
    // writes down_e. The shared result has a dedicated allocation. Restrict
    // the fork to the deferred epilogue so Combine is its first reader.
    if (!shared20 && (capture47_ & 1) && prof_il_ < 0 && FuseMoeCombine() &&
        moe_fuse_allowed_ && out == s_.block_out && UnpaddedQ8(c.HcDim()) &&
        l.ffn_up_exps.type == l.ffn_gate_exps.type &&
        l.ffn_down_exps.type == l.ffn_gate_exps.type && ExpertsCovered(l, c) &&
        !two_levels && MixFp4Q8() &&
        ReadyFp4Mixed(x, n_tokens, c.hidden_size)) {
      const auto shared = [&] {
        if (qfn_mmq_q8_0_dense_vec_preq(
                l.shexp_down.data, nullptr, packed33, s_.shexp_out, 2560,
                static_cast<int>(n_tokens), 640, branch47_) != 0) {
          AssignError(error_msg, "PIPE47 shared projection failed");
          return false;
        }
        return true;
      };
      if (!Fork47(
              stream_, branch47_, ready47_, done47_, shared,
              [&] { return MoeExperts(l, x, out, n_tokens, error_msg); },
              error_msg))
        return false;
      if (!moe_fuse_pending_) {
        AssignError(error_msg, "PIPE47 expected deferred combine");
        return false;
      }
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_FN_PIPE47 shared branch captured\n");
        return true;
      }();
      (void)logged;
      return true;
    }
    // Narrow path only. PACK33 has already materialized the shared
    // input. The ordinary expert epilogue remains the first consumer of
    // both independent outputs, and no intervening kernel reuses this slot.
    static const bool moe50 = [] {
      const auto is = [](const char* key, char value) {
        const char* s = std::getenv(key);
        return s && *s == value && !s[1];
      };
      return is("SUPERROC_FN_MOE50", '1') && is("SUPERROC_FN_PACK32", '1') &&
             is("SUPERROC_FN_XPERT_THIN", '1') &&
             is("SUPERROC_FN_ROUTED31", '1') && is("SUPERROC_FN_HALF37", '3') &&
             is("SUPERROC_FN_SLOTS34", '7') &&
             !is("SUPERROC_FN_EXPERT48", '1') &&
             !is("SUPERROC_FN_XPERT_PAIR", '1') &&
             !is("SUPERROC_FN_INT35", '1') && !is("SUPERROC_FN_INT35", '3');
    }();
    if (moe50 && !two_levels && !shared20 && prof_il_ < 0 && n_tokens >= 1 &&
        n_tokens <= 3 && !MatrixRows(n_tokens) && !last_only && XpertFuse() &&
        XpertSlotWalkRows(n_tokens) && XpertGuRows() == 2 &&
        c.hidden_size == 2560 && c.expert_ff == 640 && c.num_experts == 512 &&
        (ActiveExperts() == 6 || ActiveExperts() == 7 || ActiveExperts() == 8 ||
         ActiveExperts() == 10) &&
        !l.gu48 && l.shexp_down.experts == 1 && l.shexp_down.row_group == 1 &&
        l.ffn_gate_exps.type == GgmlType::kQ4_0_ROCMFP4_FAST &&
        l.ffn_up_exps.type == l.ffn_gate_exps.type &&
        l.ffn_down_exps.type == l.ffn_gate_exps.type && ExpertsCovered(l, c) &&
        l.ffn_gate_exps.row_group == 2 && l.ffn_up_exps.row_group == 2 &&
        l.ffn_down_exps.row_group == 2) {
      shared_span.Stop();
      PfSpan routed_span(PfStage::kRouted, stream_);
      return MoeExperts(l, x, out, n_tokens, error_msg, packed33);
    }
    const Q8Input q{s_.shexp_up, packed33, n_tokens, l.shexp_down.cols};
    if (!Dense(l.shexp_down, q, s_.shexp_out, error_msg))
      return false;
  } else if (shexp_fp4_src_ == s_.shexp_up && shexp_fp4_n_ == n_tokens &&
             IsFp4(l.shexp_down.type) && l.shexp_down.cols == l.shexp_up.rows) {
    // SUPERROC_FN_Q8FOLD: the SwiGLU already wrote these rows' Q8_1 form.
    shexp_fp4_src_ = nullptr;
    Q8Input q{s_.shexp_up, nullptr, n_tokens, l.shexp_down.cols};
    q.fp4_q = s_.shexp_fp4_q;
    q.fp4_d = s_.shexp_fp4_d;
    if (!Dense(l.shexp_down, q, s_.shexp_out, error_msg)) {
      return false;
    }
  } else if (!Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens,
                    error_msg)) {
    return false;
  }
  shared_span.Stop();
  if (prof_il_ >= 0) {
    ProfMark(prof_il_, 5);
  }
  if (last_only && l.ffn_gate_exps.type == GgmlType::kQ8_0 &&
      l.ffn_up_exps.type == GgmlType::kQ8_0 &&
      l.ffn_down_exps.type == GgmlType::kQ8_0) {
    // Catch-up retains only the final predictor residual. Keep the router
    // and shared-expert shapes, then run its routed experts with the same
    // tiled quantization and accumulation as the complete prompt batch.
    const auto base = s_;
    UseScratch(RowScratch(base, n_tokens - 1));
    PrefillPhase phase(true);
    try {
      const std::size_t offset =
          static_cast<std::size_t>(n_tokens - 1) * c.hidden_size;
      bool ok = false;
      {
        PfSpan routed_span(PfStage::kRouted, stream_);
        ok = MoeExperts(l, x + offset, out + offset, 1, error_msg);
      }
      UseScratch(base);
      return ok;
    } catch (...) {
      UseScratch(base);
      throw;
    }
  }
  {
    PfSpan routed_span(PfStage::kRouted, stream_);
    return MoeExperts(l, x, out, n_tokens, error_msg, nullptr, device_tiles);
  }
}

// Q8_0 gate and up experts in a prompt pass: rows of one expert share a tile,
// so its weights are read once per 64 rows. The down experts may have any type
// that has a tile kernel. Replies keep the vector kernels.
// SUPERROC_FN_Q8_EXPERT_TILES=0 keeps them for prompts too.
bool Executor::Q8ExpertTiles(const DeviceLayer& l,
                             std::uint32_t n_tokens) const {
  constexpr std::uint32_t kFewestRows = 128;
  const Config& c = config();
  return Q8ExpertTilesOn() && n_tokens >= kFewestRows &&
         ExpertMatrixRows(n_tokens) &&
         l.ffn_gate_exps.type == GgmlType::kQ8_0 &&
         l.ffn_up_exps.type == GgmlType::kQ8_0 &&
         (l.ffn_down_exps.type == GgmlType::kQ8_0 ||
          l.ffn_down_exps.type == GgmlType::kQ5_1 || KqDownRoute(l, c)) &&
         c.hidden_size % 256 == 0 && c.expert_ff % 64 == 0;
}

bool Executor::WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const {
  const Config& c = config();
  // FP4 (100/101) needs no superblock multiple, just k % 64. The test
  // mirrors the MoeExperts fp4_f16 computation (fp4_all plus row gates).
  const bool fp4_f16 = (l.ffn_gate_exps.type == GgmlType::kQ4_0_ROCMFP4 ||
                        IsFastExpert(l.ffn_gate_exps.type)) &&
                       l.ffn_up_exps.type == l.ffn_gate_exps.type &&
                       l.ffn_down_exps.type == l.ffn_gate_exps.type &&
                       ExpertsCovered(l, c) && MatrixRows(n_tokens) &&
                       ExpertMatrixRows(n_tokens) && Fp4PrefillF16();
  const bool kq_down = KqDownRoute(l, c);
  if (HasRoutedHalf(l))
    return ExpertMatrixRows(n_tokens) && kq_down;
  if (Q8ExpertTiles(l, n_tokens)) {
    return true;
  }
  return (ExpertMatrixRows(n_tokens) &&
          (l.ffn_gate_exps.type == GgmlType::kQ4_K ||
           l.ffn_gate_exps.type == GgmlType::kQ5_K) &&
          l.ffn_up_exps.type == l.ffn_gate_exps.type &&
          (l.ffn_down_exps.type == GgmlType::kQ5_1 ||
           l.ffn_down_exps.type == GgmlType::kQ8_0 || kq_down) &&
          c.hidden_size % 256 == 0 && c.expert_ff % 64 == 0) ||
         (fp4_f16 && c.hidden_size % 64 == 0 && c.expert_ff % 64 == 0);
}

bool Executor::XpertBuffers(std::string* error_msg) const {
  if (xp_rc_host_ != nullptr) {
    return true;
  }
  const Config& c = config();
  const std::size_t xn = static_cast<std::size_t>(kVecBatch) * c.hidden_size;
  // The model and its drafter share the buffers and may route different counts.
  const std::size_t hn = static_cast<std::size_t>(kVecBatch) *
                         std::max(c.num_experts_file, c.num_experts_used) *
                         c.expert_ff;
  void* rc = nullptr;
  if (!Check(hipMalloc(reinterpret_cast<void**>(&xp_xq_), xn), "xpert xq",
             error_msg) ||
      !Check(hipMalloc(reinterpret_cast<void**>(&xp_xd_), xn / 32 * 4),
             "xpert xd", error_msg) ||
      !Check(hipMalloc(reinterpret_cast<void**>(&xp_hq_), hn), "xpert hq",
             error_msg) ||
      !Check(hipMalloc(reinterpret_cast<void**>(&xp_hd_), hn / 32 * 4),
             "xpert hd", error_msg) ||

      !Check(hipHostMalloc(&rc, sizeof(int), hipHostMallocCoherent),
             "xpert status", error_msg)) {
    // A failed allocation releases the ones that already succeeded, so the
    // next call starts from empty buffers instead of leaking over them.
    (void)hipFree(xp_xq_);
    xp_xq_ = nullptr;
    (void)hipFree(xp_xd_);
    xp_xd_ = nullptr;
    (void)hipFree(xp_hq_);
    xp_hq_ = nullptr;
    (void)hipFree(xp_hd_);
    xp_hd_ = nullptr;
    if (rc != nullptr) {
      (void)hipHostFree(rc);
    }
    return false;
  }
  *static_cast<volatile int*>(rc) = 0;
  xp_rc_host_ = static_cast<int*>(rc);
  return true;
}

bool Executor::MoeExperts(const DeviceLayer& l, const float* x, float* out,
                          std::uint32_t n_tokens, std::string* error_msg,
                          const void* shared50,
                          std::uint32_t device_tiles) const {
  const Config& c = config();
  const std::uint32_t used = ActiveExperts();
  const std::uint32_t slots = n_tokens * used;
  const bool fp4_routed = (l.ffn_gate_exps.type == GgmlType::kQ4_0_ROCMFP4 ||
                           IsFastExpert(l.ffn_gate_exps.type)) &&
                          l.ffn_up_exps.type == l.ffn_gate_exps.type &&
                          l.ffn_down_exps.type == l.ffn_gate_exps.type;
  // The mixed-tile plan runs on the mapped GEMMs, which exist for the fast FP4
  // type only. The other FP4 type keeps the wide-tile plan.
  const bool fp4_mapped = fp4_routed && IsFastExpert(l.ffn_gate_exps.type);
  const bool kq_down_route = KqDownRoute(l, c);
  if (!RouteHints(l, n_tokens, fp4_mapped, error_msg, kq_down_route,
                  device_tiles)) {
    return false;
  }
  // FLASHNEXT: routed FP4 experts on the superroc_fp4 grouped kernel
  // (decode). One launch per <=8 tokens (kernel limit); narrow batches are <=
  // kVecBatch. limit=0 keeps every routed expert (QFN uses renormalised top-k);
  // the shared expert + sigmoid gate stay in the epilogue. Wide/prefill FP4
  // expert batches fail loudly -- there is no silent fallback for FP4.
  const bool fp4_all = (l.ffn_gate_exps.type == GgmlType::kQ4_0_ROCMFP4 ||
                        IsFastExpert(l.ffn_gate_exps.type)) &&
                       l.ffn_up_exps.type == l.ffn_gate_exps.type &&
                       l.ffn_down_exps.type == l.ffn_gate_exps.type &&
                       ExpertsCovered(l, c);
  // Wide FP4 batches take the stock F16 WMMA expert GEMMs (same tiles,
  // same epilogue); LFN_FP4_PREFILL=w8a8 keeps today's grouped route, and
  // narrow decode batches stay on no matter what.
  const bool fp4_f16 = fp4_all && MatrixRows(n_tokens) &&
                       ExpertMatrixRows(n_tokens) && Fp4PrefillF16();
  if (fp4_all && !fp4_f16) {
    if (TwoLevels(l)) {
      // Placed reply kernels serve the Qwen4 and Flash Next shapes at 1..8
      // rows. A wider batch, or a shape those functions refuse, has no
      // fallback.
      if (MatrixRows(n_tokens) || n_tokens == 0 || n_tokens > kVecBatch) {
        AssignError(error_msg, "two-level experts: this batch is not served");
        return false;
      }
      if (moe_ones_ == nullptr) {
        static constexpr float kOnes[kVecBatch] = {1.0F, 1.0F, 1.0F, 1.0F,
                                                   1.0F, 1.0F, 1.0F, 1.0F};
        if (!Check(
                hipMalloc(reinterpret_cast<void**>(&moe_ones_), sizeof(kOnes)),
                "fp4 moe ones", error_msg) ||
            !Check(hipMemcpy(moe_ones_, kOnes, sizeof(kOnes),
                             hipMemcpyHostToDevice),
                   "fp4 moe ones", error_msg)) {
          return false;
        }
      }
      const int group = static_cast<int>(l.ffn_gate_exps.row_group);
      // Flash Next takes the fused grouped kernels at every row count.
      const bool flash_next =
          c.hidden_size == 2560 && c.expert_ff == 640 && c.num_experts == 512 &&
          group == 2 && (used == 6 || used == 7 || used == 8 || used == 10);
      for (std::uint32_t t0 = 0; t0 < n_tokens; t0 += kVecBatch) {
        const int m_chunk =
            static_cast<int>(std::min<std::uint32_t>(kVecBatch, n_tokens - t0));
        if (decode_prof_ && n_tokens == 1) {
          // Four stages: low gate/up, high gate/up, low down, high down;
          // two when fused.
          prof_fp4_pending_ += TwoLevelFused() ? 2 : 4;
        }
        const bool preq = fp4_x_ready_ == x && n_tokens <= kVecBatch;
        const bool preq_mixed = !preq && t0 == 0 && MixFp4Q8() &&
                                ReadyFp4Mixed(x, n_tokens, c.hidden_size);
        bool launched = false;
        if (m_chunk <= 3 && !flash_next) {
          if (!XpertBuffers(error_msg)) {
            return false;
          }
          const int8_t* xq = preq         ? s_.fp4_x_q
                             : preq_mixed ? s_.mixed_fp4_q
                                          : xp_xq_;
          const float* xd = preq         ? s_.fp4_x_d
                            : preq_mixed ? s_.mixed_fp4_d
                                         : xp_xd_;
          const float* xin = x + static_cast<std::size_t>(t0) * c.hidden_size;
          launched =
              (preq || preq_mixed ||
               superroc_fp4_quant_to(xin, m_chunk,
                                     static_cast<int>(c.hidden_size), xp_xq_,
                                     xp_xd_, stream_) == SUPERROC_FP4_OK) &&
              superroc_xpert_moe_placed(
                  static_cast<int>(l.ffn_gate_low.type), l.ffn_gate_low.data,
                  l.ffn_up_low.data, l.ffn_down_low.data, l.exps_place_low,
                  static_cast<int>(l.ffn_gate_exps.type), l.ffn_gate_exps.data,
                  l.ffn_up_exps.data, l.ffn_down_exps.data, l.exps_place_high,
                  xq, xd, s_.ids + static_cast<std::size_t>(t0) * used,
                  s_.weights + static_cast<std::size_t>(t0) * used, m_chunk,
                  static_cast<int>(used), static_cast<int>(c.num_experts),
                  static_cast<int>(c.hidden_size),
                  static_cast<int>(c.expert_ff), 0.0F,
                  s_.down_e + static_cast<std::size_t>(t0) * c.hidden_size,
                  xp_hq_, xp_hd_, xp_rc_host_, group, TwoLevelFused(),
                  stream_) == 0;
        } else {
          launched =
              superroc_fp4_expert_ffn_placed(
                  static_cast<int>(l.ffn_gate_low.type), l.ffn_gate_low.data,
                  l.ffn_up_low.data, l.ffn_down_low.data, l.exps_place_low,
                  static_cast<int>(l.ffn_gate_exps.type), l.ffn_gate_exps.data,
                  l.ffn_up_exps.data, l.ffn_down_exps.data, l.exps_place_high,
                  x + static_cast<std::size_t>(t0) * c.hidden_size,
                  s_.ids + static_cast<std::size_t>(t0) * used,
                  s_.weights + static_cast<std::size_t>(t0) * used, m_chunk,
                  static_cast<int>(used), static_cast<int>(c.num_experts),
                  static_cast<int>(c.hidden_size),
                  static_cast<int>(c.expert_ff), 0.0F,
                  s_.down_e + static_cast<std::size_t>(t0) * c.hidden_size,
                  preq         ? s_.fp4_x_q
                  : preq_mixed ? s_.mixed_fp4_q
                               : nullptr,
                  preq         ? s_.fp4_x_d
                  : preq_mixed ? s_.mixed_fp4_d
                               : nullptr,
                  group, TwoLevelFused(), stream_) == SUPERROC_FP4_OK;
        }
        if (!launched) {
          AssignError(error_msg, "two-level experts: this batch is not served");
          return false;
        }
      }
      fp4_x_ready_ = nullptr;
      if (FuseMoeCombine() && moe_fuse_allowed_ && out == s_.block_out &&
          !MatrixRows(n_tokens) && UnpaddedQ8(c.HcDim())) {
        moe_fuse_pending_ = true;
        return true;
      }
      (void)SettleHalfRows(n_tokens);
      MoeEpilogue(s_.down_e, moe_ones_, s_.shexp_out, s_.router + c.num_experts,
                  c.num_experts + 1, out, n_tokens, 1, c.hidden_size, stream_);
      return true;
    }
    if (MatrixRows(n_tokens)) {
      if (l.ffn_gate_exps.row_group != 1) {
        AssignError(
            error_msg,
            "row-grouped FP4 experts cannot take the grouped prefill route");
        return false;
      }
      // FLASHNEXT: S8 -- wide batches take the grouped prefill route instead
      // of failing (stopped here).
      return Fp4MoePrefill(l, x, out, n_tokens, error_msg);
    }
    if (n_tokens == 0 || n_tokens > kVecBatch) {
      AssignError(error_msg,
                  "FP4 routed experts support decode batches only (S7)");
      return false;
    }
    if (moe_ones_ == nullptr) {
      static constexpr float kOnes[kVecBatch] = {1.0F, 1.0F, 1.0F, 1.0F,
                                                 1.0F, 1.0F, 1.0F, 1.0F};
      if (!Check(hipMalloc(reinterpret_cast<void**>(&moe_ones_), sizeof(kOnes)),
                 "fp4 moe ones", error_msg) ||
          !Check(
              hipMemcpy(moe_ones_, kOnes, sizeof(kOnes), hipMemcpyHostToDevice),
              "fp4 moe ones", error_msg)) {
        return false;
      }
    }
    bool launched = true;
    for (std::uint32_t t0 = 0; t0 < n_tokens && launched; t0 += kVecBatch) {
      const int m_chunk =
          static_cast<int>(std::min<std::uint32_t>(kVecBatch, n_tokens - t0));
      if (decode_prof_ && n_tokens == 1) {
        // quant + gate/up + quant + down. The kernels live in rocm_fp4,
        // which is not edited here, so they are not in the hipLaunch
        // counter.
        prof_fp4_pending_ += 4;
      }
      // The shared expert's gate and up already quantised this activation.
      const bool preq = fp4_x_ready_ == x && n_tokens <= kVecBatch;
      // Or the mix epilogue did (SUPERROC_FN_MIX_FP4Q8). This branch is
      // a single chunk (n_tokens <= kVecBatch above), so the ready rows
      // line up with the chunk's tokens.
      const bool preq_mixed = !preq && t0 == 0 && MixFp4Q8() &&
                              ReadyFp4Mixed(x, n_tokens, c.hidden_size);
      const int qtype = static_cast<int>(l.ffn_gate_exps.type);
      const int group = static_cast<int>(l.ffn_gate_exps.row_group);
      // The 5-bit blocks have these kernels, and from four rows on the ones
      // that read a routed expert once.
      const bool fp5 =
          l.ffn_gate_exps.type == GgmlType::kQ5_0_ROCMFP5 &&
          (superroc_fp5_once_supported(
               m_chunk, static_cast<int>(used), static_cast<int>(c.num_experts),
               static_cast<int>(c.hidden_size), static_cast<int>(c.expert_ff),
               group) == 0);
      if ((fp5 || (XpertFuse() && XpertSlotWalkRows(m_chunk))) &&
          superroc_xpert_moe_supported(qtype, m_chunk, static_cast<int>(used),
                                       static_cast<int>(c.hidden_size),
                                       static_cast<int>(c.expert_ff),
                                       group) != 0) {
        if (!XpertBuffers(error_msg)) {
          return false;
        }
        const int8_t* xq = preq         ? s_.fp4_x_q
                           : preq_mixed ? s_.mixed_fp4_q
                                        : xp_xq_;
        const float* xd = preq         ? s_.fp4_x_d
                          : preq_mixed ? s_.mixed_fp4_d
                                       : xp_xd_;
        const float* xin = x + static_cast<std::size_t>(t0) * c.hidden_size;
        if (shared50) {
          const int stride = static_cast<int>(qfn_mmq_q8_1_bytes(1, 640) / 36);
          launched = (preq || preq_mixed ||
                      superroc_fp4_quant_to(xin, m_chunk, 2560, xp_xq_, xp_xd_,
                                            stream_) == SUPERROC_FP4_OK) &&
                     superroc_xpert_moe50(
                         l.ffn_gate_exps.data, l.ffn_up_exps.data,
                         l.ffn_down_exps.data, xq, xd, s_.ids, s_.weights,
                         m_chunk, 512, s_.down_e, xp_hq_, xp_hd_, xp_rc_host_,
                         l.shexp_down.data, shared50, stride, s_.shexp_out,
                         static_cast<int>(ActiveExperts()), stream_) == 0;
          continue;
        }
        launched =
            (preq || preq_mixed ||
             superroc_fp4_quant_to(xin, m_chunk,
                                   static_cast<int>(c.hidden_size), xp_xq_,
                                   xp_xd_, stream_) == SUPERROC_FP4_OK) &&
            superroc_xpert_moe_ffn48(
                qtype, l.ffn_gate_exps.data, l.ffn_up_exps.data,
                l.ffn_down_exps.data, xq, xd,
                s_.ids + static_cast<std::size_t>(t0) * used,
                s_.weights + static_cast<std::size_t>(t0) * used, m_chunk,
                static_cast<int>(used), static_cast<int>(c.num_experts),
                static_cast<int>(c.hidden_size), static_cast<int>(c.expert_ff),
                0.0F, s_.down_e + static_cast<std::size_t>(t0) * c.hidden_size,
                xp_hq_, xp_hd_, xp_rc_host_, group, XpertGuRows(), stream_,
                l.gu48) == 0;
        continue;
      }
      launched =
          superroc_fp4_expert_ffn_grouped(
              static_cast<int>(l.ffn_gate_exps.type), l.ffn_gate_exps.data,
              l.ffn_up_exps.data, l.ffn_down_exps.data,
              x + static_cast<std::size_t>(t0) * c.hidden_size,
              s_.ids + static_cast<std::size_t>(t0) * used,
              s_.weights + static_cast<std::size_t>(t0) * used, m_chunk,
              static_cast<int>(used), static_cast<int>(c.num_experts),
              static_cast<int>(c.hidden_size), static_cast<int>(c.expert_ff),
              0.0F, s_.down_e + static_cast<std::size_t>(t0) * c.hidden_size,
              preq         ? s_.fp4_x_q
              : preq_mixed ? s_.mixed_fp4_q
                           : nullptr,
              preq         ? s_.fp4_x_d
              : preq_mixed ? s_.mixed_fp4_d
                           : nullptr,
              static_cast<int>(l.ffn_gate_exps.row_group),
              stream_) == SUPERROC_FP4_OK;
    }
    fp4_x_ready_ = nullptr;
    // The device status word is read once, after the forward's stream sync.
    // superroc_fp4_expert_ffn_m_check is a synchronous D2H plus hipMemset,
    // which invalidates a captured decode graph ("previous error during
    // capture").
    if (!launched) {
      AssignError(error_msg, "FP4 expert FFN failed");
      return false;
    }
    // The combine that follows can form this epilogue's result itself
    // (SUPERROC_FN_FUSE_MOE_COMBINE), over the same scratch rows.
    if (FuseMoeCombine() && moe_fuse_allowed_ && out == s_.block_out &&
        !MatrixRows(n_tokens) && UnpaddedQ8(c.HcDim())) {
      moe_fuse_pending_ = true;
      return true;
    }
    (void)SettleHalfRows(n_tokens);
    MoeEpilogue(s_.down_e, moe_ones_, s_.shexp_out, s_.router + c.num_experts,
                c.num_experts + 1, out, n_tokens, 1, c.hidden_size, stream_);
    return true;
  }
  // Tiled batches take the WMMA route: assignments compacted by expert
  // into 16-row padded buckets, token rows narrowed to F16 once, then the
  // F16 matrix-core GEMM per (expert, row tile).
  const bool wmma_experts = WmmaExperts(l, n_tokens);
  moe_striped_ = false;
  if (wmma_experts) {
    RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds, s_.routed_cursors,
                  s_.rows_token, s_.rows_slot, n_tokens, used, c.num_experts,
                  stream_, device_tiles ? s_.routed_tiles : nullptr,
                  device_tiles, route_plan_.tile_rows);
    // The GEMMs read F16 token rows: the router's F16 GEMM (or the mix)
    // usually left them in s_.x_half already.
    const bool kq_pair = !routed_mixed_ && routed_kqd_split_ &&
                         (l.ffn_gate_exps.type == GgmlType::kQ4_K ||
                          l.ffn_gate_exps.type == GgmlType::kQ5_K);
    // The two-scale FP4 type takes the wide tiles without the mapped plan.
    const bool fp4_pair = fp4_all && !routed_mixed_ && routed_pair_tiles_ != 0;
    // The mapped pairs and the paired tiles take a row pitch.
    PrepareHalfInput(x, n_tokens, c.hidden_size,
                     kq_pair || fp4_pair || routed_mixed_);
    const auto* x_half = static_cast<const __half*>(s_.x_half);
    // Large batches pair the gate/up projections and apply SwiGLU without
    // materializing the gate. Smaller buckets favor separate projections.
    auto* up_half = reinterpret_cast<__half*>(s_.up_e);
    const auto to_gate = [](GgmlType t) {
      if (t == GgmlType::kQ8_0)
        return WeightType::kQ8_0;
      if (t == GgmlType::kQ5_K)
        return WeightType::kQ5_K;
      if (t == GgmlType::kQ4_0_ROCMFP4)
        return WeightType::kQ4_0_ROCMFP4;
      if (t == GgmlType::kQ4_0_ROCMFP4_FAST)
        return WeightType::kQ4_0_ROCMFP4_FAST;
      if (t == GgmlType::kQ5_0_ROCMFP5)
        return WeightType::kQ5_0_ROCMFP5;
      return WeightType::kQ4_K;
    };
    const auto to_down = [](GgmlType t) {
      if (t == GgmlType::kQ8_0)
        return WeightType::kQ8_0;
      if (t == GgmlType::kQ4_0_ROCMFP4)
        return WeightType::kQ4_0_ROCMFP4;
      if (t == GgmlType::kQ4_0_ROCMFP4_FAST)
        return WeightType::kQ4_0_ROCMFP4_FAST;
      if (t == GgmlType::kQ5_0_ROCMFP5)
        return WeightType::kQ5_0_ROCMFP5;
      return WeightType::kQ5_1;
    };
    WeightType gate_type = to_gate(l.ffn_gate_exps.type);
    // s_.up_e has float capacity but stores halves. Include all possible
    // padding in the bound. Padded rows are discarded by the final slot map.
    const bool compact_middle =
        routed_mixed_ && CompactMiddle(c) && IsFastExpert(gate_type) &&
        used == 8 && l.ffn_down_exps.type == l.ffn_gate_exps.type &&
        n_tokens >= 128 && s_.fp4_ident != nullptr &&
        RoutedCompactRows(slots, c.num_experts) <=
            std::size_t{2} * options_.max_batch * c.num_experts_file;
    const auto* middle = compact_middle ? s_.fp4_ident : s_.rows_slot;
    if (compact_middle) {
      static const bool logged = [] {
        std::fprintf(stderr, "Q4_COMPACT_MIDDLE ff=512 slots=8\n");
        return true;
      }();
      (void)logged;
    }
    // Require the unmodified full ROUTE67 schedule. The compressed
    // activation-sharing grid depends on its channel-major run order.
    static const auto selector97 = [](const char* name) {
      const char* route = std::getenv("SUPERROC_Q4_ROUTE67");
      const char* mode = std::getenv(name);
      if (!route || route[0] != '2' || route[1] || !mode || mode[0] < '1' ||
          mode[0] > '4' || mode[1] ||
          !LfnEnvExact1("SUPERROC_FN_PF_DOWN_HALF2") ||
          LfnEnvExact1("SUPERROC_FN_PF_PAIR64") ||
          LfnEnvExact1("SUPERROC_Q4_SPLIT_TAIL") ||
          LfnEnvExact1("SUPERROC_Q4_STRIPE") ||
          LfnEnvExact1("SUPERROC_FN_PF_MAPPED_BK4") ||
          std::getenv("SUPERROC_Q4_DOWN81") ||
          std::getenv("SUPERROC_Q4_GATE81"))
        return 0u;
      return unsigned(mode[0] - '0');
    };
    static const unsigned gate97 = selector97("SUPERROC_Q4_GATE97");
    static const unsigned down97 = selector97("SUPERROC_Q4_DOWN97");
    const bool two_levels = TwoLevels(l);
    const bool ready97 =
        (gate97 || down97) && routed_mixed_ && prefill_phase &&
        n_tokens >= kWidePrefillRows && used == 8 && c.hidden_size == 2048 &&
        c.expert_ff == 512 && c.num_experts == 256 && c.num_layers == 40 &&
        !l.pair74 && !l.down74 && IsFastExpert(l.ffn_gate_exps.type) &&
        l.ffn_up_exps.type == l.ffn_gate_exps.type &&
        l.ffn_down_exps.type == l.ffn_gate_exps.type &&
        l.ffn_gate_exps.row_group == 2 && l.ffn_up_exps.row_group == 2 &&
        l.ffn_down_exps.row_group == 2;
    // One routed stack of a prompt pass: its tile plan and the three
    // weight tensors. A one-level layer has a single level.
    struct Level {
      const RoutePlan* plan;
      const void* gate;
      const void* up;
      const void* down;
      WeightType gate_type;
      WeightType down_type;
      GgmlType down_ggml;
      int down_qtype;
      int row_group;
      int down_row_group;
      int up_row_group;
      const void* pair74;
      const void* down74;
    };
    const auto weight_of = [&](const DeviceTensor& t, bool low_stack) {
      if (!low_stack) {
        return static_cast<const void*>(t.data);
      }
      const std::size_t row_bytes = superroc_fp4_row_bytes(
          static_cast<int>(t.type), static_cast<int>(t.cols));
      const std::size_t stride = static_cast<std::size_t>(t.rows) * row_bytes;
      // The F16 expert kernels address expert e as w + e * (rows * row
      // bytes). Low experts have e >= H, so the pointer is moved back by H
      // experts and nothing below the low stack is read.
      return reinterpret_cast<const void*>(
          reinterpret_cast<std::uintptr_t>(t.data) -
          static_cast<std::uintptr_t>(l.ffn_gate_exps.experts) * stride);
    };
    const auto fill_level =
        [&](Level* level, const RoutePlan& plan, const DeviceTensor& gate,
            const DeviceTensor& up, const DeviceTensor& down, bool low_stack) {
          level->plan = &plan;
          level->gate = weight_of(gate, low_stack);
          level->up = weight_of(up, low_stack);
          level->down = weight_of(down, low_stack);
          level->gate_type = to_gate(gate.type);
          level->down_type = to_down(down.type);
          level->down_ggml = down.type;
          level->down_qtype = RoutedType(down);
          level->row_group = static_cast<int>(gate.row_group);
          level->up_row_group = static_cast<int>(up.row_group);
          level->down_row_group = static_cast<int>(down.row_group);
          level->pair74 = (!two_levels && !low_stack) ? l.pair74 : nullptr;
          level->down74 = (!two_levels && !low_stack) ? l.down74 : nullptr;
        };
    const auto gate_up = [&](const Level& level) {
      const RoutePlan& plan = *level.plan;
      if (plan.written == 0) {
        return true;
      }
      if (HasRoutedHalf(l)) {
        // Both arena spans hold slots * expert_ff floats. Reuse each as
        // halves and overwrite the up projection with the product.
        auto* gate_half = reinterpret_cast<__half*>(s_.gate_e);
        return superroc_kq_routed_pair_f16(
                   RoutedType(l.ffn_gate_exps), level.gate, level.up, x_half,
                   s_.routed_tiles, plan.n_tiles, s_.routed_bounds,
                   s_.rows_token, s_.rows_slot, up_half, c.expert_ff,
                   c.hidden_size, stream_, gate_half, slots) == 0;
      }
      const bool level_ready97 =
          ready97 && !plan.gate_wide81 && !plan.down_wide81;
      const auto mapped_pair = [&](std::uint32_t offset, std::uint32_t count,
                                   std::uint32_t rows) {
        if (count && gate97 && level_ready97 && rows == 128 &&
            plan.gate_small98)
          return Q4PP98(level.gate, level.up, x_half, s_.routed_tiles + offset,
                        count, s_.routed_bounds, s_.rows_token, middle, up_half,
                        stream_, Pp98Mode(true), plan.gate_small98, half_pitch_,
                        level.gate_type);
        if (count && gate97 && level_ready97 && rows == 128)
          return Q4PF97(level.gate, level.up, x_half, s_.routed_tiles + offset,
                        count, s_.routed_bounds, s_.rows_token, middle, up_half,
                        stream_, gate97, half_pitch_, level.gate_type);
        if (count && plan.gate_wide81)
          return Q4Mapped81(
              level.gate, level.up, x_half, s_.routed_tiles + offset, count,
              plan.gate_wide81, s_.routed_bounds, s_.rows_token, middle,
              up_half, stream_, level.row_group, half_pitch_, level.gate_type);
        if (count && rows == 128 && level.pair74 && used == 8 &&
            n_tokens >= 128 && level.row_group == 2)
          return Q4Mapped74(level.pair74, true, x_half,
                            s_.routed_tiles + offset, count, s_.routed_bounds,
                            s_.rows_token, middle, up_half, stream_,
                            half_pitch_);
        return count == 0 ||
               RoutedMappedGatedF16Gemm(
                   level.gate, level.up, level.gate_type, x_half,
                   s_.routed_tiles + offset, count, s_.routed_bounds,
                   s_.rows_token, middle, up_half, c.expert_ff, c.hidden_size,
                   stream_, level.row_group, 0, rows, RoutedF16Epilogue::SwiGLU,
                   0, half_pitch_);
      };
      const auto gated_kq = [&](std::uint32_t offset, std::uint32_t count,
                                int rows) {
        return count == 0 ||
               RoutedGatedF16Gemm(level.gate, level.up, level.gate_type, x_half,
                                  s_.routed_tiles + offset, count,
                                  s_.routed_bounds, s_.rows_token, s_.rows_slot,
                                  up_half, c.expert_ff, c.hidden_size, stream_,
                                  level.row_group, rows, false, 0.0F, 0.0F, 0,
                                  128, half_pitch_);
      };
      const auto separate_q8 = [&](const void* w, std::uint32_t row_group,
                                   const float* gate, float* gate_out,
                                   __half* out) {
        return RoutedF16Gemm(
            w, level.gate_type, x_half, s_.routed_tiles + plan.down_offset,
            plan.tiles_64 != 0 ? plan.tiles_64 : plan.n_tiles,
            plan.tiles_64 != 0 ? 64 : plan.tile_rows, s_.routed_bounds,
            s_.rows_token, s_.rows_slot, gate, gate_out, out, c.expert_ff,
            c.hidden_size, stream_, static_cast<int>(row_group), 128, false,
            plan.tiles_64 == 0 && device_tiles != 0);
      };
      if (level.gate_type == WeightType::kQ8_0) {
        return separate_q8(level.gate,
                           static_cast<std::uint32_t>(level.row_group), nullptr,
                           s_.gate_e, nullptr) &&
               separate_q8(level.up,
                           static_cast<std::uint32_t>(level.up_row_group),
                           s_.gate_e, nullptr, up_half);
      }
      if (plan.mixed) {
        return mapped_pair(plan.pair_offset, plan.pair_blocks,
                           plan.mapped_pair_rows) &&
               mapped_pair(plan.pair_offset + plan.pair_blocks, plan.pair_tail,
                           64);
      }
      if (kq_pair) {
        return gated_kq(plan.kqp_wide_offset, plan.kqp_wide_tiles, 128) &&
               gated_kq(plan.kqp_tail_offset, plan.kqp_tail_tiles, 64);
      }
      if (n_tokens >= kWidePrefillRows && plan.tile_rows == 48) {
        return RoutedGatedF16Gemm(
            level.gate, level.up, level.gate_type, x_half,
            s_.routed_tiles + plan.pair_offset, plan.pair_tiles,
            s_.routed_bounds, s_.rows_token, s_.rows_slot, up_half, c.expert_ff,
            c.hidden_size, stream_, level.row_group, 128, false, 0.0F, 0.0F, 0,
            128, half_pitch_);
      }
      return RoutedF16Gemm(level.gate, level.gate_type, x_half,
                           s_.routed_tiles + plan.down_offset, plan.n_tiles,
                           plan.tile_rows, s_.routed_bounds, s_.rows_token,
                           s_.rows_slot, nullptr, s_.gate_e, nullptr,
                           c.expert_ff, c.hidden_size, stream_, level.row_group,
                           128, false, device_tiles != 0) &&
             RoutedF16Gemm(level.up, level.gate_type, x_half,
                           s_.routed_tiles + plan.down_offset, plan.n_tiles,
                           plan.tile_rows, s_.routed_bounds, s_.rows_token,
                           s_.rows_slot, s_.gate_e, nullptr, up_half,
                           c.expert_ff, c.hidden_size, stream_, level.row_group,
                           128, false, device_tiles != 0);
    };
    const auto down = [&](const Level& level) {
      const RoutePlan& plan = *level.plan;
      if (plan.written == 0) {
        return true;
      }
      const bool level_ready97 =
          ready97 && !plan.gate_wide81 && !plan.down_wide81;
      const bool wide_down = plan.tiles_64 != 0;
      if (HasRoutedHalf(l) || IsKqDown(level.down_ggml)) {
        static bool said = false;
        if (!said) {
          said = true;
          std::fprintf(stderr,
                       "SUPERROC_FN_KQ_EXPERTS on (K-quant routed experts on "
                       "the F16 matrix-core route; =0 keeps the Q8_1 tiles)\n");
        }
        const bool kq_wide = plan.pair_tiles != 0;
        if (kq_wide && plan.kqd_split) {
          static bool said_reg = false;
          if (!said_reg) {
            said_reg = true;
            std::fprintf(
                stderr,
                "SUPERROC_FN_KQ_DOWN_REG on (K-quant down experts of up "
                "to 64 rows on the register-weight kernel; =0 keeps "
                "128-token tiles)\n");
          }
          return superroc_kq_routed_reg_f16(
                     level.down_qtype, level.down, up_half,
                     s_.routed_tiles + plan.kqd_light_offset,
                     plan.kqd_light_tiles, 64U, s_.routed_bounds, s_.rows_slot,
                     s_.rows_slot, reinterpret_cast<__half*>(s_.down_e),
                     c.hidden_size, c.expert_ff, stream_) == 0 &&
                 superroc_kq_routed_f16(
                     level.down_qtype, level.down, up_half,
                     s_.routed_tiles + plan.kqd_heavy_offset,
                     plan.kqd_heavy_tiles, 128U, s_.routed_bounds, s_.rows_slot,
                     s_.rows_slot, reinterpret_cast<__half*>(s_.down_e),
                     c.hidden_size, c.expert_ff, stream_) == 0;
        }
        return superroc_kq_routed_f16(
                   level.down_qtype, level.down, up_half,
                   s_.routed_tiles +
                       (kq_wide ? plan.pair_offset : plan.down_offset),
                   kq_wide     ? plan.pair_tiles
                   : wide_down ? plan.tiles_64
                               : plan.n_tiles,
                   kq_wide     ? 128U
                   : wide_down ? 64U
                               : plan.tile_rows,
                   s_.routed_bounds, s_.rows_slot, s_.rows_slot,
                   reinterpret_cast<__half*>(s_.down_e), c.hidden_size,
                   c.expert_ff, stream_) == 0;
      }
      if (plan.mixed) {
        if (down97 && level_ready97 && !moe_striped_ && plan.down_small98) {
          return Q4PP98(level.down, nullptr, up_half,
                        s_.routed_tiles + plan.down_offset, plan.down_blocks,
                        s_.routed_bounds, middle, s_.rows_slot,
                        reinterpret_cast<__half*>(s_.down_e), stream_,
                        Pp98Mode(false), plan.down_small98, 0, level.down_type);
        }
        if (down97 && level_ready97 && !moe_striped_) {
          return Q4PF97(level.down, nullptr, up_half,
                        s_.routed_tiles + plan.down_offset, plan.down_blocks,
                        s_.routed_bounds, middle, s_.rows_slot,
                        reinterpret_cast<__half*>(s_.down_e), stream_, down97,
                        0, level.down_type);
        }
        if (plan.down_wide81) {
          return Q4Mapped81(
              level.down, nullptr, up_half, s_.routed_tiles + plan.down_offset,
              plan.down_blocks, plan.down_wide81, s_.routed_bounds, middle,
              s_.rows_slot, reinterpret_cast<__half*>(s_.down_e), stream_,
              level.down_row_group, 0, level.down_type);
        }
        if (level.down74 && used == 8 && n_tokens >= 128 && !moe_striped_ &&
            level.down_row_group == 2) {
          return Q4Mapped74(
              level.down74, false, up_half, s_.routed_tiles + plan.down_offset,
              plan.down_blocks, s_.routed_bounds, middle, s_.rows_slot,
              reinterpret_cast<__half*>(s_.down_e), stream_);
        }
        return RoutedMappedF16Gemm(
            level.down, level.down_type, up_half,
            s_.routed_tiles + plan.down_offset, plan.down_blocks,
            s_.routed_bounds, middle, s_.rows_slot,
            reinterpret_cast<__half*>(s_.down_e), c.hidden_size, c.expert_ff,
            stream_, level.row_group, moe_striped_);
      }
      return RoutedF16Gemm(level.down, level.down_type, up_half,
                           s_.routed_tiles + plan.down_offset,
                           wide_down ? plan.tiles_64 : plan.n_tiles,
                           wide_down ? 64 : plan.tile_rows, s_.routed_bounds,
                           s_.rows_slot, s_.rows_slot, nullptr, nullptr,
                           reinterpret_cast<__half*>(s_.down_e), c.hidden_size,
                           c.expert_ff, stream_, level.row_group, 128, false,
                           device_tiles != 0);
    };
    Level low{};
    Level high{};
    Level one{};
    if (two_levels) {
      fill_level(&low, route_plan_low_, l.ffn_gate_low, l.ffn_up_low,
                 l.ffn_down_low, true);
      fill_level(&high, route_plan_high_, l.ffn_gate_exps, l.ffn_up_exps,
                 l.ffn_down_exps, false);
    } else {
      fill_level(&one, route_plan_, l.ffn_gate_exps, l.ffn_up_exps,
                 l.ffn_down_exps, false);
    }
    const bool gated_ok =
        two_levels ? (gate_up(low) && gate_up(high)) : gate_up(one);
    if (!gated_ok) {
      AssignError(error_msg, "routed F16 gate/up GEMM failed");
      return false;
    }
    WeightType down_type = to_down(l.ffn_down_exps.type);
    static const bool stripe = [] {
      const char* v = std::getenv("SUPERROC_Q4_STRIPE");
      return v && v[0] == '1' && !v[1];
    }();
    moe_striped_ = !two_levels && routed_mixed_ && stripe && used == 8 &&
                   n_tokens >= 128 && c.hidden_size == 2048 &&
                   c.expert_ff == 512 && c.hc_count == 4 &&
                   down_type == WeightType::kQ4_0_ROCMFP4_FAST && !res16_on_ &&
                   wide_mixer_ && MatrixRows(n_tokens) && out == s_.block_out;
    const bool down_ok = two_levels ? (down(low) && down(high)) : down(one);
    if (!down_ok) {
      AssignError(error_msg, IsKqDown(l.ffn_down_exps.type)
                                 ? "routed K-quant down GEMM failed"
                                 : "routed F16 down GEMM failed");
      return false;
    }
  } else {
    if (!GatedExperts(l.ffn_gate_exps, l.ffn_up_exps, x, s_.ids, s_.gate_e,
                      n_tokens, used, error_msg)) {
      return false;
    }
    // The down projection sees one (token, slot) row per expert id.
    if (!Experts(l.ffn_down_exps, s_.gate_e, s_.ids, s_.down_e, slots, 1,
                 n_tokens, error_msg)) {
      return false;
    }
  }
  if (wmma_experts) {
    // The combine that follows folds this epilogue into its own pass when
    // it takes the F16 route (Combine); otherwise it runs here.
    moe_pending_ = out == s_.block_out;
    if (!moe_pending_) {
      MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s_.down_e), s_.weights,
                         s_.shexp_out, s_.router + c.num_experts,
                         c.num_experts + 1, out, n_tokens, used, c.hidden_size,
                         stream_);
    }
  } else if (MatrixRows(n_tokens)) {
    MoeEpilogueVec4(s_.down_e, s_.weights, s_.shexp_out,
                    s_.router + c.num_experts, c.num_experts + 1, out, n_tokens,
                    used, c.hidden_size, stream_);
  } else if (FuseDecode() && moe_fuse_allowed_ && out == s_.block_out &&
             used == 8 && !MatrixRows(n_tokens) && UnpaddedQ8(c.HcDim())) {
    moe8_fuse_pending_ = true;
    return true;
  } else {
    MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
                c.num_experts + 1, out, n_tokens, used, c.hidden_size, stream_);
  }
  return true;
}

bool Executor::CopyTrunkHidden(const Session& session, std::span<float> hidden,
                               std::string* error_msg) const {
  if (!session.mtp_enabled_ || session.owner_ != this ||
      session.position_ == 0 || hidden.empty() ||
      hidden.size() % config().HcDim() != 0 ||
      hidden.size() / config().HcDim() >
          std::min(session.position_, options_.max_speculative)) {
    AssignError(error_msg, "invalid trunk hidden diagnostic input");
    return false;
  }
  return Check(superroc::hip::DirectMemcpyAsync(
                   hidden.data(), session.mtp_.target_hidden,
                   hidden.size_bytes(), hipMemcpyDeviceToHost, stream_),
               "trunk hidden download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "trunk hidden", error_msg);
}

bool Executor::MtpHead(const DeviceMixer& head, const float* res, bool token,
                       bool candidates, const Session* draft,
                       std::string* error_msg, bool gate_only,
                       std::uint32_t rows64) const {
  // Every draft read projects through draft_head(): the trunk head or the
  // sidecar's smaller copy. Verify and prefill logits never come through here.
  const DeviceTensor& output = model_->draft_head();
  const std::uint32_t prefix = rows64 ? rows64 : model_->draft_output().rows;
  const std::uint32_t rows =
      draft != nullptr ? prefix + kMtpDraftExtraRows : output.rows;
  if (!HcMix(head, res, false, s_.mixed, nullptr, 1, error_msg) ||
      !(draft != nullptr
            ? DraftLogits(*draft, s_.mixed, s_.logits, error_msg, rows64)
            : Dense(output, s_.mixed, s_.logits, 1, error_msg))) {
    return false;
  }
  const bool rescore = draft != nullptr && draft_estimate_used_;
  const auto count = std::min<std::uint32_t>(
      rows, (!rescore && gate_only) ? kMtpGateCandidates : kMtpCandidates);
  // After an estimated head, the top candidates' head rows are computed
  // exactly and the candidates sorted again; the first is the draft token.
  // The proposal gate and the token then read the exact logits of the rows
  // that compete for them. The gate-sized selection stays when that head is
  // off.
  if (candidates || (token && rescore)) {
    if (gate_only && !rescore) {
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_MTP_SINGLE_GATE10 1 (greedy head)\n");
        return true;
      }();
      (void)logged;
      MtpTopGateCandidates(s_.logits, s_.mtp_ids, s_.mtp_scratch_ids,
                           s_.mtp_scores, rows, stream_);
    } else {
      MtpTopCandidates(s_.logits, s_.mtp_ids, s_.mtp_scratch_ids, s_.mtp_scores,
                       rows, stream_);
    }
  }
  if (rescore) {
    const auto& full = model_->output();
    Q8Input q;
    if (!Quantize(s_.mixed, 1, full.cols, &q, error_msg) || q.data == nullptr ||
        !SplitHeadRescore(full.data, q.data, s_.logits, s_.mtp_ids,
                          s_.mtp_scores, static_cast<int>(count),
                          static_cast<int>(prefix), static_cast<int>(full.cols),
                          s_.mtp_token, split_.list, stream_)) {
      AssignError(error_msg, "draft candidate rescore failed");
      return false;
    }
  }
  if (candidates && draft != nullptr)
    RemapDraftIds(s_.mtp_ids, count, prefix, draft->mtp_.draft_ids, stream_);
  if (token) {
    if (!rescore)
      Argmax(s_.logits, s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
    if (draft != nullptr)
      RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1, prefix,
                    draft->mtp_.draft_ids, stream_);
    if (!Check(superroc::hip::DirectMemcpyAsync(mtp_token_host_, s_.mtp_token,
                                                sizeof(std::int32_t),
                                                hipMemcpyDeviceToHost, stream_),
               "draft token download", error_msg)) {
      return false;
    }
  }
  if (candidates) {
    static_assert(offsetof(MtpCandidateLogits, logits) ==
                  kMtpCandidates * sizeof(std::uint32_t));
    const auto bytes =
        offsetof(MtpCandidateLogits, logits) + count * sizeof(float);
    if (!Check(superroc::hip::DirectMemcpyAsync(mtp_candidates_host_,
                                                s_.mtp_ids, bytes,
                                                hipMemcpyDeviceToHost, stream_),
               "draft candidates download", error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::AllocateSelectBound(Session& session) const {
  const Config& c = config();
  std::string error;
  if (session.shadow_storage_.empty()) {
    const std::size_t blocks = session.max_context_ / c.compress_ratio + 1;
    auto& a = session.allocations_;
    auto& storage = session.shadow_storage_;
    storage.assign(c.num_layers + 1, {nullptr, nullptr});
    const auto make = [&](const __half* block_k, std::size_t slot) {
      if (block_k == nullptr) {
        return true;
      }
      storage[slot] = {
          Alloc<std::int8_t>(a, blocks * 128, &error,
                             &session.allocated_bytes_),
          Alloc<float>(a, blocks * 3, &error, &session.allocated_bytes_)};
      return storage[slot].first != nullptr && storage[slot].second != nullptr;
    };
    bool ok = true;
    for (std::uint32_t il = 0; il < c.num_layers && ok; ++il) {
      ok = make(session.attention_[il].block_k, il);
    }
    if (!ok || !make(session.mtp_.block_k, c.num_layers)) {
      storage.clear();
      return false;
    }
  }
  if (bound_hist_ == nullptr) {
    const std::size_t rows = std::size_t{4} * mask_words_ * 32;
    if (!Check(hipMalloc(&bound_hist_, 4 * 4096 * sizeof(std::uint32_t)),
               "selection bound histogram", &error) ||
        !Check(hipMalloc(&bound_tau_, 4 * sizeof(float)),
               "selection bound thresholds", &error) ||
        !Check(hipMalloc(&bound_counts_, 4 * sizeof(std::uint32_t)),
               "selection bound counts", &error) ||
        !Check(hipMalloc(&bound_q8_, 4 * 128 * sizeof(int)),
               "selection bound query copies", &error) ||
        !Check(hipMalloc(&bound_qmeta_, 4 * 12 * sizeof(float)),
               "selection bound query norms", &error) ||
        !Check(hipMalloc(&bound_upper_, rows * sizeof(__half)),
               "selection bound upper bounds", &error) ||
        !Check(hipMalloc(&bound_list_, rows * sizeof(uint2)),
               "selection bound candidates", &error) ||
        !Check(hipMemset(bound_hist_, 0, 4 * 4096 * sizeof(std::uint32_t)),
               "selection bound histogram", &error) ||
        !Check(hipMemset(bound_counts_, 0, 4 * sizeof(std::uint32_t)),
               "selection bound counts", &error)) {
      (void)hipFree(bound_hist_);
      bound_hist_ = nullptr;
      (void)hipFree(bound_tau_);
      bound_tau_ = nullptr;
      (void)hipFree(bound_counts_);
      bound_counts_ = nullptr;
      (void)hipFree(bound_q8_);
      bound_q8_ = nullptr;
      (void)hipFree(bound_qmeta_);
      bound_qmeta_ = nullptr;
      (void)hipFree(bound_upper_);
      bound_upper_ = nullptr;
      (void)hipFree(bound_list_);
      bound_list_ = nullptr;
      return false;
    }
  }
  // The zero fills run on the null stream; the rebuild must follow them.
  return hipDeviceSynchronize() == hipSuccess;
}

bool Executor::UpdateDepthGate(Session& session, std::string* error_msg) const {
  const Config& c = config();
  bool bound = !bound_unavailable_ && c.indexer_head_dim == 128 &&
               c.compress_ratio > 0 &&
               DepthGateActive(SelectBound(), session.position_);
  const bool was_bound = session.select_bound_;
  const bool was_reuse = session.mtp_reuse_;
  bool reuse = session.mtp_enabled_ && c.compress_ratio > 0 &&
               DepthGateActive(MtpReuseSelect(), session.position_);
  if (reuse != session.mtp_reuse_) {
    if (!SettleDirect(error_msg) ||
        !Check(hipStreamSynchronize(stream_), "depth gate", error_msg)) {
      return false;
    }
    session.graphs_.clear();
    session.warmed_.clear();
    // Each session keeps its own row: a chain step only follows a drafter
    // selection of the same session that wrote it (MtpReuseNow).
    if (reuse && session.mtp_mask_ == nullptr) {
      std::string alloc_error;
      session.mtp_mask_ =
          Alloc<std::uint32_t>(session.allocations_, mask_words_, &alloc_error,
                               &session.allocated_bytes_);
      if (session.mtp_mask_ == nullptr ||
          hipMemset(session.mtp_mask_, 0, std::size_t{mask_words_} * 4) !=
              hipSuccess) {
        reuse = false;
      }
    }
    session.mtp_mask_at_ = Session::kNoMtpMask;
    session.mtp_reuse_ = reuse;
  }
  if (bound != session.select_bound_) {
    // Captured graphs record the selection path: drop them (after any
    // replay in flight) so the next passes run and capture the new one.
    if (!SettleDirect(error_msg) ||
        !Check(hipStreamSynchronize(stream_), "depth gate", error_msg)) {
      return false;
    }
    session.graphs_.clear();
    session.warmed_.clear();
    if (bound && !AllocateSelectBound(session)) {
      // The prefilter is an exact shortcut: without its memory the
      // default selector serves every depth.
      bound_unavailable_ = true;
      bound = false;
      std::fprintf(stderr,
                   "SUPERROC_FN_SELECT_BOUND: buffers unavailable, the "
                   "default selector stays on\n");
    }
    const auto storage = [&](std::size_t slot) {
      return bound ? session.shadow_storage_[slot]
                   : std::pair<std::int8_t*, float*>{nullptr, nullptr};
    };
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      auto& at = session.attention_[il];
      std::tie(at.block_k8, at.block_meta) = storage(il);
    }
    std::tie(session.mtp_.block_k8, session.mtp_.block_meta) =
        storage(c.num_layers);
    session.select_bound_ = bound;
    // The copies are built once from the pooled keys when the path starts.
    session.shadow_stale_ = bound;
  }
  if (session.select_bound_ != was_bound || session.mtp_reuse_ != was_reuse) {
    std::fprintf(stderr,
                 "depth gate at position %u: bounded selection %s, drafter "
                 "selection reuse %s\n",
                 session.position_, session.select_bound_ ? "on" : "off",
                 session.mtp_reuse_ ? "on" : "off");
  }
  if (!session.shadow_stale_) {
    return true;
  }
  session.shadow_stale_ = false;
  if (!session.select_bound_) {
    return true;
  }
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    auto& at = session.attention_[il];
    if (at.block_k8 != nullptr && session.blocks_ != 0) {
      ShadowBlocks(at.block_k, at.block_k8, at.block_meta, nullptr, nullptr, 0,
                   c.compress_ratio, session.blocks_, 0, session.blocks_,
                   stream_);
    }
  }
  if (session.mtp_.block_k8 != nullptr && session.mtp_.blocks != 0) {
    ShadowBlocks(session.mtp_.block_k, session.mtp_.block_k8,
                 session.mtp_.block_meta, nullptr, nullptr, 0, c.compress_ratio,
                 session.mtp_.blocks, 0, session.mtp_.blocks, stream_);
  }
  return true;
}

bool Executor::SettleDirect(std::string* error_msg) const {
  auto* program = std::exchange(direct_running_, nullptr);
  return program == nullptr || program->Wait(error_msg);
}

bool Executor::Run(Session& session, std::uint64_t key, bool graph,
                   const std::function<bool()>& body, std::string* error_msg,
                   bool synchronize) const {
  if (!UpdateDepthGate(session, error_msg)) {
    return false;
  }
  // Private graph timing. Mark the stream outside capture. Never insert
  // a fence between the prefix and suffix. Query both only after the
  // original completion fence. Each worker owns its markers.
  struct Marks {
    hipEvent_t events[4]{};
    bool prefix = false;
    ~Marks() {
      for (auto ev : events)
        if (ev)
          (void)hipEventDestroy(ev);
    }
  };
  static thread_local Marks marks;
  static const bool meter = [] {
    const char* e = std::getenv("SUPERROC_FN_PHASES");
    return e && e[0] == '1' && !e[1];
  }();
  const bool draft26 = (key & (std::uint64_t{1} << 40)) != 0;
  const bool prefix26 = (key & (std::uint64_t{1} << 35)) != 0 && !draft26;
  const bool timing = meter && graph && session.graphs_.contains(key);
  const int offset = prefix26 ? 0 : 2;
  if (meter) {
    ProfEnsureBytes();
    if (prefix26 || draft26)
      marks.prefix = false;
    if (timing) {
      for (auto& ev : marks.events)
        if (!ev && !Check(hipEventCreate(&ev), "phase event", error_msg))
          return false;
      if (!Check(hipEventRecord(marks.events[offset], stream_), "phase start",
                 error_msg))
        return false;
    }
  }
  // A batch shape runs eagerly once before it is captured: the first pass
  // grows the GEMM tier's arena, which capture forbids.
  if (graph && session.warmed_.contains(key)) {
    const RecordedPass* pass = nullptr;
    bool enqueued = false;
    if (const auto it = session.graphs_.find(key);
        it != session.graphs_.end()) {
      pass = &it->second;
    } else {
      if (!SettleDirect(error_msg))
        return false;
      // A warmed target shape may need its first graph or a replacement
      // after rollback storage was released. Queue this pass first, then
      // record identical commands while the GPU executes it. Short prefix
      // and draft graphs keep their existing route. No second pass is launched.
      if (synchronize && (key & (std::uint64_t{1} << 40)) == 0) {
        auto dispatch = std::tie(
            moe_pending_, moe_striped_, defer_residual_, res_deferred_,
            shexp_half_ready_, q8t_src_, q8t_rows_, q8t_cols_, half_src_,
            half_rows_, half_cols_, half_pitch_, half_bf16_, xn_half_,
            inject_parts_, inject_fused_, q8_slot_, xn_q8_ready_,
            mixed_q8_ready_, moe_fuse_pending_, moe8_fuse_pending_,
            mixed_fp4_src_, mixed_fp4_n_, inv_rms_ready_, inv_rms_ptr_,
            inv_rms_res_, inv_rms_gamma_, inv_rms_block_, inv_rms_w_,
            inv_rms_half_, half_block_, half_shexp_);
        const auto before = std::apply(
            [](const auto&... fields) { return std::make_tuple(fields...); },
            dispatch);
        if (!body())
          return false;
        // Producer readiness and alternating scratch addresses must match
        // the executed pass when the graph records its kernel arguments.
        dispatch = before;
        enqueued = true;
      }
      hipGraph_t captured = nullptr;
      // Frozen peer sessions can copy snapshots on independent nonblocking
      // streams while the scheduler records this session's decode graph.
      if (!Check(
              hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal),
              "graph capture", error_msg)) {
        return false;
      }
      // Eager passes, drafts, wide verification and copy routes keep the
      // original order. No auxiliary launch can escape the captured graph.
      capture47_ = (!draft26 && !copy_verify_phase && !prefill_phase &&
                    (key & 0xffffu) >= 1 && (key & 0xffffu) <= 8)
                       ? mode47_
                       : 0;
      const superroc::hip::DirectNotes notes(stream_);
      const bool ok = body();
      capture47_ = 0;
      if (!Check(hipStreamEndCapture(stream_, &captured), "graph capture end",
                 error_msg) ||
          !ok) {
        if (captured != nullptr) {
          (void)hipGraphDestroy(captured);
        }
        return false;
      }
      RecordedPass recorded;
      const bool grouped = superroc::hip::GroupsGraphs();
      if (grouped) {
        std::string why;
        superroc::hip::GraphGroups found;
        const bool done =
            superroc::hip::GroupGraph(captured, notes, stream_, &found, &why);
        if (!done && found.launches != 0) {
          (void)hipGraphDestroy(captured);
          *error_msg = "graph groups: " + why;
          return false;
        }
        if (!done)
          std::fprintf(stderr, "GRAPH_GROUPS key=%llx stays a chain: %s\n",
                       static_cast<unsigned long long>(key), why.c_str());
        else if (core::GetEnv("SUPERROC_DIRECT_QUEUE_TRACE") != nullptr)
          std::fprintf(stderr,
                       "GRAPH_GROUPS key=%llx launches=%zu groups=%zu\n",
                       static_cast<unsigned long long>(key), found.launches,
                       found.groups);
      }
      const bool instantiated = Check(
          hipGraphInstantiate(&recorded.exec, captured, nullptr, nullptr, 0),
          "graph instantiate", error_msg);
      if (instantiated && !grouped &&
          superroc::hip::DirectProgram::Mode() != 0) {
        std::string why;
        recorded.direct =
            superroc::hip::DirectProgram::Build(captured, notes, stream_, &why);
        static const bool trace =
            core::GetEnv("SUPERROC_DIRECT_QUEUE_TRACE") != nullptr;
        if (recorded.direct == nullptr) {
          std::fprintf(stderr, "DIRECT_QUEUE key=%llx stays a graph: %s\n",
                       static_cast<unsigned long long>(key), why.c_str());
        } else if (trace) {
          std::fprintf(stderr,
                       "DIRECT_QUEUE key=%llx launches=%zu groups=%zu\n",
                       static_cast<unsigned long long>(key),
                       recorded.direct->size(), recorded.direct->groups());
        }
      }
      (void)hipGraphDestroy(captured);
      if (!instantiated) {
        return false;
      }
      pass = &session.graphs_.emplace(key, std::move(recorded)).first->second;
    }
    if (!enqueued) {
      if (pass->direct != nullptr && !timing) {
        // The two queues do not order each other: whatever HIP still runs
        // (a rollback, a copy) ends first.
        if (direct_running_ == nullptr &&
            !Check(hipStreamSynchronize(stream_), "direct queue", error_msg))
          return false;
        if (!pass->direct->Launch(error_msg))
          return false;
        direct_running_ = pass->direct.get();
      } else if (!SettleDirect(error_msg) ||
                 !Check(hipGraphLaunch(pass->exec, stream_), "graph launch",
                        error_msg)) {
        return false;
      }
    }
  } else {
    if (!SettleDirect(error_msg) || !body()) {
      return false;
    }
    session.warmed_.insert(key);
  }
  if (timing && !Check(hipEventRecord(marks.events[offset + 1], stream_),
                       "phase end", error_msg))
    return false;
  if (meter && prefix26)
    marks.prefix = timing;
  if (!synchronize)
    return true;
  if (direct_running_ != nullptr) {
    if (!SettleDirect(error_msg))
      return false;
  } else if (!Check(prefill_phase ? superroc::hip::QuietWait(stream_)
                                  : hipStreamSynchronize(stream_),
                    "forward", error_msg)) {
    return false;
  }
  if (meter) {
    const auto elapsed = [&](int a, int b) {
      float ms = 0;
      return hipEventElapsedTime(&ms, marks.events[a], marks.events[b]) ==
                     hipSuccess
                 ? ms
                 : -1.F;
    };
    const bool pre = timing && marks.prefix && !draft26;
    std::fprintf(stderr,
                 "FN_GRAPH kind=%c replay=%d prefix=%.6f gap=%.6f body=%.6f\n",
                 draft26 ? 'D' : 'T', int(timing), pre ? elapsed(0, 1) : 0.F,
                 pre ? elapsed(1, 2) : 0.F, timing ? elapsed(2, 3) : 0.F);
    marks.prefix = false;
  }
  return true;
}

bool Executor::SetDFlashLayers(std::span<const std::uint32_t> layers,
                               std::string* error_msg) const {
  const auto& c = config();
  if (layers.empty() || layers.size() > c.num_layers || c.hc_count != 4 ||
      c.hidden_size == 0 || c.hidden_size % 4 != 0 || options_.max_batch == 0) {
    AssignError(error_msg, "invalid DFlash target capture dimensions");
    return false;
  }
  const char* mode = ::superroc::core::GetEnv("SUPERROC_FN_DFLASH_TAP");
  const std::string_view tap = mode != nullptr ? mode : "";
  const bool mixed = tap == "hc_mixed";
  if (!mixed && !tap.empty() && tap != "stream_mean") {
    AssignError(error_msg,
                "SUPERROC_FN_DFLASH_TAP must be stream_mean or hc_mixed");
    return false;
  }
  const auto taps = static_cast<std::uint32_t>(layers.size());
  std::vector<std::uint32_t> slots(c.num_layers, taps);
  for (std::uint32_t i = 0; i < taps; ++i) {
    const auto layer = layers[i];
    if (layer >= c.num_layers || slots[layer] != taps) {
      AssignError(error_msg, "duplicate or out-of-range DFlash layer");
      return false;
    }
    if (mixed && layer + 1 == c.num_layers) {
      AssignError(error_msg, "last DFlash block has no next attention mixer");
      return false;
    }
    slots[layer] = i;
  }
  if (dflash_features_ != nullptr) {
    if (dflash_taps_ == taps && dflash_slots_ == slots &&
        dflash_mixed_ == mixed)
      return true;
    AssignError(error_msg, "DFlash capture layers already configured");
    return false;
  }
  if (std::numeric_limits<std::size_t>::max() / sizeof(float) /
          options_.max_batch / c.hidden_size <
      taps) {
    AssignError(error_msg, "DFlash target capture size overflow");
    return false;
  }
  const auto bytes =
      std::size_t{options_.max_batch} * c.hidden_size * taps * sizeof(float);
  void* buffer = nullptr;
  if (!Check(hip::AllocateDevice(&buffer, bytes), "DFlash target features",
             error_msg))
    return false;
  dflash_slots_ = std::move(slots);
  dflash_taps_ = taps;
  dflash_features_ = static_cast<float*>(buffer);
  dflash_mixed_ = mixed;
  std::fprintf(stderr,
               "SUPERROC_FN_DFLASH_TAPS mode=%s taps=%u "
               "hidden=%u bytes=%zu\n",
               mixed ? "hc_mixed" : "stream_mean", taps, c.hidden_size, bytes);
  return true;
}

bool Executor::ReadDFlashRows(std::uint32_t rows,
                              std::span<const float>* features,
                              std::string* error_msg) const {
  if (features == nullptr || dflash_features_ == nullptr || rows == 0 ||
      rows > dflash_rows_) {
    AssignError(error_msg, "invalid DFlash target feature read");
    return false;
  }
  const auto count = std::size_t{rows} * dflash_taps_ * config().hidden_size;
  // ForwardBatch drained the capture stream before exposing any chain.
  // Rollback only touches recurrent state and logits, never these taps.
  if (selected_dflash_ != nullptr) {
    *features = std::span<const float>(selected_dflash_, count);
    return true;
  }
  // Finish single-session capture before borrowing the pointer on the
  // draft stream. No GPU -> CPU -> GPU bounce.
  if (!Check(hipStreamSynchronize(stream_), "DFlash target features",
             error_msg))
    return false;
  *features = std::span<const float>(dflash_features_, count);
  return true;
}

bool Executor::CanForwardPromptBatch(std::span<const PromptItem> items) const {
  const auto& c = config();
  const bool tri = items.size() == 3 && LfnEnvExact1("SUPERROC_TRI129");
  if ((items.size() != 2 && !tri) || items.size() > options_.max_logit_rows ||
      dflash_capture_ || !has_mtp() || !c.compress_ratio ||
      c.num_layers != 40 || c.hidden_size != 2048 || c.hc_count != 4 ||
      c.expert_ff != 512 || c.num_experts != 256 || ActiveExperts() != 8)
    return false;
  // Only the verified Q8 router geometry. F16 edge tiles may change
  // reduction order when a session moves to the second position.
  if (RoutedF16DecodeCommitOn() || !Fp4PrefillF16())
    return false;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = model_->layers()[il];
    if (l.router.type != GgmlType::kQ8_0 ||
        l.ffn_gate_exps.type != GgmlType::kQ4_0_ROCMFP4_FAST ||
        l.ffn_gate_exps.experts != c.num_experts ||
        l.ffn_up_exps.type != l.ffn_gate_exps.type ||
        l.ffn_down_exps.type != l.ffn_gate_exps.type ||
        l.ffn_gate_exps.row_group != 2 || l.ffn_up_exps.row_group != 2 ||
        l.ffn_down_exps.row_group != 2)
      return false;
  }
  std::size_t rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& [session, tokens, logits, logits_ready] = items[i];
    if (!session || !logits || session->owner_ != this || session->position_ ||
        session->blocks_ || !session->mtp_enabled_ || session->mtp_.position ||
        session->mtp_.blocks || session->VisionLayout().PrefixLength() ||
        tokens.size() < 32 || tokens.size() > 63 ||
        tokens.size() > session->max_context_ ||
        tokens.size() > c.indexer_top_k)
      return false;
    for (std::size_t j = 0; j < i; ++j)
      if (session == items[j].session || logits == items[j].logits)
        return false;
    for (auto t : tokens)
      if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size)
        return false;
    rows += tokens.size();
  }
  // The mixer changes projection and injection at 96 rows. Keep the
  // short-prompt arithmetic even when both sessions are resident.
  return (tri || rows < 96) && rows < kWidePrefillRows &&
         rows <= options_.max_batch;
}

bool Executor::ForwardPromptBatch(std::span<const PromptItem> items,
                                  std::string* error_msg) const {
  if (!CanForwardPromptBatch(items)) {
    AssignError(error_msg, "unsupported shared prompt batch");
    return false;
  }
  const auto& c = config();
  const Scratch base = s_;
  // Scope the arithmetic override to this host thread's shared pass.
  // Restore even if a hook throws, a client cancels or a launch fails.
  struct CompactGuard {
    bool saved{compact_prompt_group};
    ~CompactGuard() { compact_prompt_group = saved; }
  } compact_guard;
  compact_prompt_group = items.size() == 3;
  // All sliced scratch and pinned buffers belong to this dispatch only.
  // Failed or cancelled sessions are invalidated by the caller.
  struct Guard {
    const Executor* e;
    const Scratch& base;
    bool done{false};
    ~Guard() {
      if (e->ple_pending_)
        (void)e->WaitPle(nullptr);
      if (!done)
        (void)hipStreamSynchronize(e->stream_);
      e->UseScratch(base);
      e->DropReadyQ8();
      e->ngram_owners_.clear();
      e->res_deferred_ = e->defer_residual_ = e->shexp_half_ready_ = false;
      e->res16_live_ = e->res16_on_ = e->moe_striped_ = false;
      e->fp4_x_ready_ = e->inject_fused_ = nullptr;
      e->packed63_ = nullptr;
    }
  } guard{this, base};
  PrefillPhase phase(true);
  selected_logits_ = selected_dflash_ = nullptr;
  batch_rows_ = dflash_rows_ = 0;
  batch_dflash_valid_ = false;
  batch_verify_lengths_.fill(0);
  res16_live_ = res16_on_ = false;
  UseScratch(base);
  DropReadyQ8();
  if (ple_pending_ && !WaitPle(error_msg))
    return false;
  FinishPrefetch();
  prefetch_next_ = {};
  ngram_owners_.clear();
  // ForwardBatch shares this allocation and accepts up to eight slots.
  if (!batch_controls_ &&
      !Check(host_allocations_.Allocate(&batch_controls_,
                                        8 * sizeof(Session::Control)),
             "shared prompt controls", error_msg))
    return false;
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!UpdateDepthGate(session, error_msg))
      return false;
    if (session.continuation_hooks_)
      session.continuation_hooks_->BeforeWrite(
          false, 0, static_cast<std::uint32_t>(item.tokens.size()), 0, 0);
    session.PreserveSnapshots(0, 0);
  }
  std::array<std::uint32_t, 3> offsets{};
  std::uint32_t rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    ++session.mutation_epoch_;
    session.spec_base_ = session.spec_tokens_ = 0;
    offsets[i] = rows;
    batch_controls_[i] = {0, 0, 0, -1, 0};
    std::copy(item.tokens.begin(), item.tokens.end(), tokens_host_ + rows);
    if (c.ple_layer >= 0) {
      const auto count = item.tokens.size() * c.ple_heads;
      ngram_owners_.push_back({count, &session.ngram_counters_});
      HashNgramRows(c, session.ngram_, item.tokens,
                    std::span(host_rows_).subspan(rows * c.ple_heads, count));
    }
    rows += static_cast<std::uint32_t>(item.tokens.size());
  }
  if (c.ple_layer >= 0) {
    if (ngram_)
      FinishWarm();
    if (!ngram_ ||
        !ngram_->StartRead(
            std::span(host_rows_).first(rows * c.ple_heads),
            std::span(host_emb_, std::size_t{rows} * c.PleEmbeddingDim()),
            ngram_owners_)) {
      AssignError(error_msg, "shared prompt n-gram read failed");
      return false;
    }
    ple_pending_ = true;
  }
  for (std::size_t i = 0; i < items.size(); ++i)
    if (!Check(superroc::hip::DirectMemcpyAsync(
                   items[i].session->control_, batch_controls_ + i,
                   sizeof(Session::Control), hipMemcpyHostToDevice, stream_),
               "shared prompt control", error_msg))
      return false;
  if (!Check(superroc::hip::DirectMemcpyAsync(base.tokens, tokens_host_,
                                              rows * sizeof(int32_t),
                                              hipMemcpyHostToDevice, stream_),
             "shared prompt tokens", error_msg))
    return false;
  EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
              base.tokens, base.res, rows, c.hidden_size, c.hc_count, stream_);
  const auto& layers = model_->layers();
  bool normed = false;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = layers[il];
    bool active = false;
    for (const auto& item : items)
      active |= item.session->CheckCancellation(nullptr);
    if (!active)
      return true;
    if (c.IsPleLayer(il)) {
      if (!WaitPle(error_msg))
        return false;
      for (std::size_t i = 0; i < items.size(); ++i) {
        if (items[i].session->Cancelled())
          continue;
        UseScratch(RowScratch(base, offsets[i]));
        const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
        if (!Ple(l, *items[i].session, n, s_.res, false, error_msg, true))
          return false;
      }
      UseScratch(base);
    }
    if (!HcMix(l.hc_attn, base.res, normed, base.mixed, base.inject, rows,
               error_msg))
      return false;
    // Keep the two independent recurrence and attention passes. Only join
    // projections that use the same quantized kernels at both row counts.
    static const bool pair_project = LfnEnvExact1("SUPERROC_PAIR_PROJECT");
    const auto joinable = [&](const DeviceTensor& w) {
      return !w.empty() && !FnInt4Applies(w, rows) &&
             ((IsFp4(w.type) && w.cols <= model_->max_half_cols()) ||
              (w.type == GgmlType::kQ8_0 && !DenseF16Route(w, rows)));
    };
    const bool join_qkv =
        pair_project && !l.linear &&
        (!l.attn_qkv.empty()
             ? joinable(l.attn_qkv)
             : joinable(l.attn_q) && joinable(l.attn_k) && joinable(l.attn_v));
    const bool join_ctx = pair_project && !l.linear && joinable(l.attn_out);
    // The GDN epilogue produces tiled Q8 directly, not float gdn_out.
    // Reserve disjoint 16-row tiles in the now-dead mixer staging area.
    // Q8TiledBytes rounds allocation to 128 rows, so compute the unpadded
    // tile offset from one macro tile. Never pad either recurrent history.
    const auto second_row = (offsets[1] + 15u) & ~15u;
    const auto padded = rows + second_row - offsets[1];
    // The two-slot padded layout has no third interval. For triples
    // retain the private recurrent output projection as well as gates.
    const bool join_gdn =
        items.size() == 2 && pair_project && l.linear &&
        padded <= options_.max_batch && c.SsmValueDim() == 4096 &&
        l.ssm_out.cols == c.SsmValueDim() && l.ssm_out.rows == c.hidden_size &&
        l.ssm_out.type == GgmlType::kQ4_0_ROCMFP4_FAST &&
        SsmOutTakesTiledQ8(l.ssm_out.type, l.ssm_out.cols,
                           model_->max_q8_cols(), Fp4PrefillF16()) &&
        !items[0].session->Cancelled() && !items[1].session->Cancelled();
    // A 65-95 row projection otherwise reads each weight in two 64-row
    // panels. Q4Down91 consumes and writes all 128 rows. Initialize the
    // internal gap and tail before both private GDN epilogues. xn_q8t is
    // sized for T x HcDim, gdn_out for T x SsmValueDim, block_out for T x H.
    static const bool pad_gdn = LfnEnvExact1("SUPERROC_PAIR_PAD");
    static const bool pad_dense = LfnEnvExact1("SUPERROC_PAIR_PAD_DENSE");
    constexpr std::uint32_t panel = 128;
    const bool room = pair_project && rows > 64 && rows < panel &&
                      options_.max_batch >= panel;
    const bool full_gdn = room && pad_gdn && join_gdn && l.down91 &&
                          padded <= panel && c.HcDim() >= c.SsmValueDim() &&
                          c.SsmValueDim() >= c.hidden_size &&
                          l.ssm_alpha_beta.type == GgmlType::kF16;
    if (full_gdn &&
        !Check(hipMemsetAsync(base.xn_q8t, 0,
                              Q8TiledBytes(panel, c.SsmValueDim()), stream_),
               "clear paired GDN panel", error_msg))
      return false;
    // Use the wider token tile on real rows. Its load and store bounds
    // mask the last tile. No additional activation or output rows are needed.
    static const bool wide_ssm = LfnEnvExact1("SUPERROC_PAIR_WIDE");
    const auto project = [&](const DeviceTensor& w, const float* x, float* y,
                             std::uint32_t width) {
      const auto cols = x == base.mixed ? c.hidden_size : c.AttentionQDim();
      const bool fast = w.type == GgmlType::kQ4_0_ROCMFP4_FAST;
      const bool ssm = l.linear && w.type == GgmlType::kQ4_0_ROCMFP4 &&
                       cols == 2048 && (width == 8192 || width == 4096);
      if (!room || !(ssm ? wide_ssm : fast && pad_dense) || w.rows != width ||
          w.cols != cols || cols % 32 || cols > model_->max_half_cols() ||
          !Fp4PrefillF16() || FnInt4Applies(w, rows))
        return Dense(w, x, y, rows, error_msg);
      PrepareHalfInput(x, rows, cols);
      const auto* half = static_cast<const __half*>(base.x_half);
      // The type-100 SSM inputs still use their two-scale unpack. Only
      // the workgroup shape changes. Never fuse across the conv boundary.
      const int tile = ssm ? 0 : width <= 1024 ? 2 : 1;
      if (!Fp4DenseF16GemmTile(tile, w.data, half, y, rows, w.rows, w.cols,
                               fast, stream_)) {
        AssignError(error_msg, "paired FP4 projection failed");
        return false;
      }
      if (ssm) {
        static const int once =
            std::fprintf(stderr, "SUPERROC_PAIR_WIDE type 100 tile 0\n");
        (void)once;
      } else {
        static const int once =
            std::fprintf(stderr, "SUPERROC_PAIR_PAD_DENSE masked tile\n");
        (void)once;
      }
      return true;
    };
    // No padded row ever enters a recurrent, positional or MoE update.
    if (l.linear) {
      if (!l.ssm_in.empty()) {
        if (!project(l.ssm_in, base.mixed, base.qkvz,
                     c.SsmConvChannels() + c.SsmValueDim()))
          return false;
      } else if (!project(l.ssm_qkv, base.mixed, base.qkv,
                          c.SsmConvChannels()) ||
                 !project(l.ssm_gate, base.mixed, base.z, c.SsmValueDim())) {
        return false;
      }
    } else if (join_qkv) {
      if (!l.attn_qkv.empty()) {
        if (!project(l.attn_qkv, base.mixed, base.qg,
                     2 * (c.AttentionQDim() + c.AttentionKvDim())))
          return false;
      } else if (!project(l.attn_q, base.mixed, base.qg,
                          2 * c.AttentionQDim()) ||
                 !project(l.attn_k, base.mixed, base.k, c.AttentionKvDim()) ||
                 !project(l.attn_v, base.mixed, base.v, c.AttentionKvDim())) {
        return false;
      }
    }
    const std::uint32_t gdn_gemm = ((full_gdn ? panel : padded) + 127u) & ~127u;
    __half* f16_panel = nullptr;
    if (join_gdn && (Q4F16OutMode() & 2u) && gdn_gemm <= options_.max_batch &&
        F16OutShape(l.ssm_out.rows, l.ssm_out.cols) && c.ssm_head_dim == 128)
      f16_panel = F16OutScratch(options_.max_batch);
    struct GdnF16Guard {
      explicit GdnF16Guard(bool on) { gdn_f16_panel = on; }
      ~GdnF16Guard() { gdn_f16_panel = false; }
    } gdn_f16_guard(f16_panel != nullptr);
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      auto view = RowScratch(base, offsets[i]);
      if (join_qkv && l.attn_qkv.empty())
        view.qg = base.qg + std::size_t{offsets[i]} * 2 * c.AttentionQDim();
      if (join_gdn)
        view.x_q8t =
            static_cast<std::uint8_t*>(base.xn_q8t) +
            (i ? Q8TiledBytes(128, c.SsmValueDim()) * second_row / 128 : 0);
      if (f16_panel != nullptr)
        view.gdn_out = reinterpret_cast<float*>(
            f16_panel + (i ? std::size_t{second_row} : 0) *
                            static_cast<std::size_t>(l.ssm_out.cols));
      UseScratch(view);
      DropReadyQ8();
      if (session.Cancelled()) {
        const auto width = join_ctx ? c.AttentionQDim() : c.hidden_size;
        if (!Check(
                hipMemsetAsync(join_ctx ? s_.ctx : s_.block_out, 0,
                               std::size_t{n} * width * sizeof(float), stream_),
                "cancelled prompt rows", error_msg))
          return false;
      } else if (l.linear) {
        // F16 recurrent gates must use the original GEMM shape and
        // row origin. Edge-tile reduction changes propagate into the
        // recurrent history even if the QKV and gate vectors match.
        if (!Dense(l.ssm_alpha_beta, s_.mixed, s_.alpha_beta, n, error_msg))
          return false;
        if (!LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out, n,
                             false, error_msg, true, !join_gdn))
          return false;
      } else if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out,
                            n, &session.control_->position,
                            &session.control_->blocks, 0, 0,
                            session.max_context_, false, error_msg, false,
                            join_qkv, !join_ctx)) {
        return false;
      }
    }
    UseScratch(base);
    DropReadyQ8();
    if (join_ctx &&
        !project(l.attn_out, base.ctx, base.block_out, c.hidden_size))
      return false;
    if (join_gdn && f16_panel != nullptr) {
      if (!Fp4DenseRegF16Gemm(l.ssm_out.data, f16_panel, base.gdn_out, gdn_gemm,
                              static_cast<std::uint32_t>(l.ssm_out.rows),
                              static_cast<std::uint32_t>(l.ssm_out.cols), true,
                              stream_)) {
        AssignError(error_msg, "paired SSM output F16 GEMM failed");
        return false;
      }
      for (std::size_t i = 0; i < items.size(); ++i)
        if (!Check(superroc::hip::DirectMemcpyAsync(
                       base.block_out + std::size_t{offsets[i]} * c.hidden_size,
                       base.gdn_out + (i ? second_row : 0) * c.hidden_size,
                       items[i].tokens.size() * c.hidden_size * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_),
                   "compact paired SSM output", error_msg))
          return false;
    } else if (join_gdn) {
      auto* dst = padded == rows ? base.block_out : base.gdn_out;
      const auto dispatch = full_gdn ? panel : padded;
      if (!(l.down91 &&
            Q4Down91(l.down91, base.xn_q8t, dst, dispatch, false, stream_)) &&
          !Fp4Int8Gemm(l.ssm_out.data, base.xn_q8t, dst, padded, l.ssm_out.rows,
                       l.ssm_out.cols, true, stream_)) {
        AssignError(error_msg, "paired SSM output int8 GEMM failed");
        return false;
      }
      if (padded != rows) {
        for (std::size_t i = 0; i < items.size(); ++i) {
          if (!Check(
                  superroc::hip::DirectMemcpyAsync(
                      base.block_out + std::size_t{offsets[i]} * c.hidden_size,
                      dst + (i ? second_row : 0) * c.hidden_size,
                      items[i].tokens.size() * c.hidden_size * sizeof(float),
                      hipMemcpyDeviceToDevice, stream_),
                  "compact paired SSM output", error_msg))
            return false;
        }
      }
    }
    const auto* next = il + 1 < c.num_layers && !c.IsPleLayer(il + 1)
                           ? &layers[il + 1].hc_attn
                           : nullptr;
    defer_residual_ = WmmaExperts(l, rows);
    const bool packed_half = defer_residual_ && !ExpertsTakePitch(l, rows);
    Combine(base.res, l.hc_ffn.norm.f32(), rows, InjectWeights(l.hc_ffn),
            &l.hc_ffn);
    if (!HcMix(l.hc_ffn, base.res, true, base.mixed, base.inject, rows,
               error_msg, Fp4FfnHalfOnly(l, rows), false, packed_half) ||
        !Moe(l, base.mixed, base.block_out, rows, error_msg, false, true))
      return false;
    Combine(base.res, next ? next->norm.f32() : nullptr, rows,
            next ? InjectWeights(*next) : nullptr, next);
    normed = next != nullptr;
  }

  PrefillPhase head(false);
  const std::size_t vocab = c.vocab_size;
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& session = *items[i].session;
    if (!session.CheckCancellation(nullptr))
      continue;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    const auto kept = std::min(n, options_.max_speculative);
    const auto end = std::size_t{offsets[i]} + n;
    if (!Check(
            superroc::hip::DirectMemcpyAsync(
                session.mtp_.target_hidden, base.res + (end - kept) * c.HcDim(),
                std::size_t{kept} * c.HcDim() * sizeof(float),
                hipMemcpyDeviceToDevice, stream_),
            "shared prompt hidden tail", error_msg) ||
        !HcMix(model_->hc_head(), base.res + (end - 1) * c.HcDim(), false,
               base.mixed, nullptr, 1, error_msg) ||
        !Dense(model_->output(), base.mixed, base.logits, 1, error_msg) ||
        !Check(superroc::hip::DirectMemcpyAsync(
                   logits_host_ + i * vocab, base.logits, vocab * sizeof(float),
                   hipMemcpyDeviceToHost, stream_),
               "shared prompt logits", error_msg))
      return false;
  }
  if (!Check(hipStreamSynchronize(stream_), "shared prompt trunk", error_msg))
    return false;
  // The target has finished both prompts. MTP catch-up cannot change
  // these logits. Leave session positions untouched until catch-up.
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (!items[i].logits_ready || !items[i].session->CheckCancellation(nullptr))
      continue;
    std::copy_n(logits_host_ + i * vocab, vocab, items[i].logits);
    items[i].logits_ready();
    static const bool traced = [] {
      std::fprintf(stderr, "SUPERROC_PAIR_PREVIEW target logits ready\n");
      return true;
    }();
    (void)traced;
  }
  // MTP writes at the start of residual scratch. Consume prompts in order:
  // each write ends before the next prompt's hidden source begins.
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& session = *items[i].session;
    if (!session.CheckCancellation(nullptr))
      continue;
    session.position_ = static_cast<std::uint32_t>(items[i].tokens.size());
    std::string err;
    if (!MtpForward(session, items[i].tokens.subspan(1), 0, {.kv_only = true},
                    &err, base.res + std::size_t{offsets[i]} * c.HcDim()) &&
        !session.Cancelled()) {
      AssignError(error_msg, err);
      return false;
    }
  }
  for (std::size_t i = 0; i < items.size(); ++i)
    if (!items[i].logits_ready && items[i].session->CheckCancellation(nullptr))
      std::copy_n(logits_host_ + i * vocab, vocab, items[i].logits);
  guard.done = true;
  std::fprintf(stderr, "FN_SHARED_PROMPT sessions=%zu rows=%u\n", items.size(),
               rows);
  return true;
}

bool Executor::Forward(Session& session, std::span<const std::int32_t> tokens,
                       std::uint32_t n_logits, float* logits, ForwardMode mode,
                       std::string* error_msg, PrefillCheckpoint* checkpoint,
                       PrefillCheckpoint* checkpoint2,
                       std::span<const std::int32_t> next,
                       const std::function<void()>* logits_ready,
                       std::span<PrefillCheckpoint* const> grid) const {
  dflash_rows_ = 0;
  selected_dflash_ = nullptr;
  // Only this call's PLE layer may start the prefetch of `next`.
  struct NextHint {
    std::span<const std::int32_t>& hint;
    ~NextHint() { hint = {}; }
  } next_hint{prefetch_next_};
  if (mode == ForwardMode::kPrefill) {
    prefetch_next_ = next;
  }
  const bool speculative = mode == ForwardMode::kVerify;
  PrefillPhase phase(mode == ForwardMode::kPrefill);
  selected_logits_ = nullptr;
  DropReadyQ8();
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  // a wide copy verify (speculative batch wider than kVecBatch) takes
  // the prefill-style wide expert route. Unset SUPERROC_FN_COPY_VERIFY_ROWS
  // caps max_speculative at 8, so this never fires on today's path.
  const CopyVerifyPhase copy_wide(speculative && n > kVecBatch);
  const bool split_head = std::exchange(split_request_, false);
  if (split_head && (logits != nullptr || n_logits == 0 ||
                     n_logits > kVecBatch || mode == ForwardMode::kPrefill)) {
    AssignError(error_msg, "this pass cannot end in the two-stage head");
    return false;
  }
  const std::array<const PrefillCheckpoint*, 2> views{checkpoint, checkpoint2};
  for (const PrefillCheckpoint* view : views) {
    if (view && (mode != ForwardMode::kPrefill || view->source != &session ||
                 view->tokens > n ||
                 view->state->position_ != session.position_ + view->tokens)) {
      AssignError(error_msg, "prefill checkpoint does not match this pass");
      return false;
    }
  }
  // The second view is the earlier boundary of a dual capture: P must
  // precede the stable boundary S.
  if (checkpoint2 != nullptr &&
      (checkpoint == nullptr || checkpoint2->tokens >= checkpoint->tokens)) {
    AssignError(error_msg, "prefill checkpoint does not match this pass");
    return false;
  }
  // Grid views ascend and precede the pair, as the passes they replace did.
  std::uint32_t grid_row = 0;
  for (const PrefillCheckpoint* view : grid) {
    if (view == nullptr || mode != ForwardMode::kPrefill ||
        view->source != &session || view->tokens <= grid_row ||
        view->tokens >= n || view->tokens % kGridViewRows != 0 ||
        n < kMinGridPassRows || !session.mtp_enabled_ ||
        (checkpoint2 != nullptr && view->tokens >= checkpoint2->tokens) ||
        (checkpoint != nullptr && view->tokens >= checkpoint->tokens) ||
        view->state->position_ != session.position_ + view->tokens) {
      AssignError(error_msg, "grid checkpoint does not match this pass");
      return false;
    }
    grid_row = view->tokens;
  }
  if (n == 0 || n > options_.max_batch ||
      (speculative && n > options_.max_speculative)) {
    AssignError(error_msg, "token batch is empty or exceeds the batch limit");
    return false;
  }
  if (n_logits > n || n_logits > options_.max_logit_rows) {
    AssignError(error_msg, "requested logit rows exceed the batch or limit");
    return false;
  }
  if (grid.size() > kMaxGridViews) {
    AssignError(error_msg, "too many grid checkpoints in one pass");
    return false;
  }
  if (session.owner_ != this || session.position_ + n > session.max_context_) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  for (auto t : tokens) {
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
      AssignError(error_msg, "token out of range");
      return false;
    }
  }
  const std::uint32_t start_pos = session.position_;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (session.mtp_enabled_ && prefill_phase &&
      session.mtp_.position != start_pos) {
    AssignError(error_msg,
                "MTP must consume the preceding frontier before prefill");
    return false;
  }
  if (speculative && !EnsureRollback(session, n - 1, error_msg))
    return false;
  // Failed eager/captured work can still be reading pinned inputs. Drain it
  // before another request reuses those buffers; successful forwards already
  // synchronize below and need no additional wait.
  struct PinnedInputGuard {
    const Executor* executor;
    bool completed{false};
    ~PinnedInputGuard() {
      if (completed)
        return;
      std::string ignored;
      (void)executor->SettleDirect(&ignored);
      (void)hipStreamSynchronize(executor->stream_);
    }
  } pinned_inputs{this};
  // Start the disk rows before protecting checkpoint rows, which can commit
  // device pages: layer 0 alone cannot hide the whole read.
  if (session.continuation_hooks_) {
    const auto end =
        session.position_ + static_cast<std::uint32_t>(tokens.size());
    session.continuation_hooks_->BeforeWrite(
        false, session.position_, end, session.blocks_,
        end > c.indexer_top_k ? end / c.compress_ratio : session.blocks_);
  }
  const auto ngram = session.ngram_;
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr) {
      AssignError(error_msg, "n-gram table is not open");
      return false;
    }
    if (!PleFetch(session, tokens, speculative, error_msg)) {
      return false;
    }
  }
  try {
    session.PreserveSnapshots(session.position_, session.mtp_.position);
  } catch (...) {
    // The forward never ran; leave the n-gram window where it was.
    (void)WaitPle(nullptr);
    session.ngram_ = ngram;
    throw;
  }
  ++session.mutation_epoch_;
  session.spec_base_ = start_pos;
  session.spec_tokens_ = speculative ? n : 0;
  // Everything the launched work reads from the host sits in pinned
  // buffers the graph nodes point at: tokens, the control block (positions
  // the kernels read on the device) and the n-gram rows.
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = start_pos;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = session.mtp_.position;
  control_host_->mtp_blocks = session.mtp_.blocks;
  control_host_->hidden_row = -1;
  if (!BeginRecurrence(session, n, &control_host_->recurrent, error_msg))
    return false;
  // Sparse selection only changes the result once a query can see more
  // than the token budget; every layer of this model shares one ratio.
  const bool sparse = c.compress_ratio > 0 && start_pos + n > c.indexer_top_k;
  const std::uint32_t complete =
      c.compress_ratio > 0 ? (start_pos + n) / c.compress_ratio : 0;
  const std::uint32_t pool_grid =
      sparse && complete > session.blocks_ ? complete - session.blocks_ : 0;
  // Decode-sized batches replay as graphs; a pooling backlog (the first
  // batch past the budget) needs the wider eager grid. IQ4_XS experts read
  // ids on the host, which cannot be captured, so they take the launched
  // route.
  const std::uint32_t graph_pool_grid = n / std::max(c.compress_ratio, 1u) + 1;
  const bool graph =
      !decode_prof_ && !prefill_phase && n <= kVecBatch &&
      pool_grid <= graph_pool_grid &&
      session.position_ >= session.VisionLayout().PrefixLength() &&
      !needs_host_step_;
  const std::uint64_t key = static_cast<std::uint64_t>(n) |
                            (static_cast<std::uint64_t>(n_logits) << 16) |
                            (static_cast<std::uint64_t>(speculative) << 32) |
                            (static_cast<std::uint64_t>(sparse) << 33) |
                            (std::uint64_t{logits != nullptr} << 34) |
                            (std::uint64_t{dflash_capture_} << 36) |
                            (session.state_swapped_ ? kStateSwappedKey : 0) |
                            (std::uint64_t{split_head} << 42);
  // PLE first consumes the disk rows at its injection layer. Queue the
  // preceding layers before waiting, including on captured graph replay.
  // Both pieces use the same stream and arithmetic as the unsplit graph.
  const std::uint32_t first_layer =
      graph && c.ple_layer > 0 ? static_cast<std::uint32_t>(c.ple_layer) : 0;
  const bool prof_token =
      decode_prof_ && n == 1 && !prefill_phase && !speculative;
  std::uint64_t prof_t0 = 0;
  if (prof_token) {
    prof_t0 = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    prof_gap_pending_ =
        prof_prev_end_ns_ == 0 ? 0 : prof_t0 - prof_prev_end_ns_;
    prof_fp4_pending_ = 0;
    LfnLaunchReset();
    LfnLaunchArm(true);
  }
  PfTimesPass pf_times(mode == ForwardMode::kPrefill, stream_);
  if (first_layer > 0) {
    const auto prefix = [&] {
      return ForwardBody(session, n, 0, false, speculative, sparse, start_pos,
                         graph_pool_grid, 0, first_layer, error_msg);
    };
    constexpr std::uint64_t kPrefixKey = std::uint64_t{1} << 35;
    if (!Run(session, key | kPrefixKey, graph, prefix, error_msg, false)) {
      if (prof_token) {
        LfnLaunchArm(false);
      }
      return false;
    }
  }
  const auto body = [&] {
    return ForwardBody(session, n, n_logits, logits != nullptr, speculative,
                       sparse, start_pos, graph ? graph_pool_grid : pool_grid,
                       first_layer, c.num_layers, error_msg, checkpoint,
                       checkpoint2, graph, grid, split_head);
  };
  // The prefix is already queued. Wait once before the suffix so recording
  // its graph can reuse these pinned rows while the eager pass executes.
  if (graph && ple_pending_ && !WaitPle(error_msg)) {
    if (prof_token) {
      LfnLaunchArm(false);
    }
    return false;
  }
  if (!Run(session, key, graph, body, error_msg)) {
    if (prof_token) {
      LfnLaunchArm(false);
    }
    return false;
  }
  if (std::string why; gate_npu_ && !gate_npu_->Settle(n, &why)) {
    AssignError(error_msg, why);
    return false;
  }
  pf_times.Report(n);
  if (prof_token) {
    LfnLaunchArm(false);
    prof_launches_ = LfnLaunchTotal().load(std::memory_order_relaxed);
    prof_fp4_launches_ = prof_fp4_pending_;
    const auto t1 = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    prof_wall_pending_ = t1 - prof_t0;
    prof_prev_end_ns_ = t1;
    ProfAccumulate(start_pos);
  }
  if (split_head) {
    // Set here, not in the pass body: a graph replay skips the body.
    session.split_rows_ = n_logits;
    ++split_stats_.passes;
    split_stats_.rows += n_logits;
    split_stats_.computed +=
        static_cast<std::uint64_t>(split_top_host_->computed);
    split_stats_.open += split_top_host_->open != 0;
  }
  // FLASHNEXT: one status read for every MoE layer in this forward. Run has
  // already synced the stream (eager) or launched and synced the decode graph.
  // Doing it inside MoeExperts captured the memcpy into the graph and the
  // second token failed hipStreamEndCapture.
  if (!prefill_phase && n <= kVecBatch &&
      superroc_fp4_expert_ffn_m_check() != SUPERROC_FP4_OK) {
    AssignError(error_msg, "FP4 expert FFN failed");
    return false;
  }
  // The xpert route's status word lives in mapped host memory: the sync
  // above already made it visible, so reading it costs no transfer.
  if (!prefill_phase && n <= kVecBatch && xp_rc_host_ != nullptr &&
      *static_cast<volatile int*>(xp_rc_host_) != 0) {
    *static_cast<volatile int*>(xp_rc_host_) = 0;
    AssignError(error_msg, "FP4 expert FFN failed");
    return false;
  }
  if (n_logits > 0 && logits != nullptr) {
    std::copy_n(logits_host_, static_cast<std::size_t>(n_logits) * c.vocab_size,
                logits);
  }

  session.position_ += n;
  if (sparse) {
    session.blocks_ = complete;
  }
  // The logits are on the host: nothing below changes them.
  if (logits_ready != nullptr) {
    (*logits_ready)();
  }
  if (session.mtp_enabled_ && prefill_phase && n > 1) {
    // Every successor except the last one is already known. Consume it while
    // the trunk residual is still in shared scratch. MtpBody reads that
    // residual into xn before reusing res for the predictor output.
    PrefillPhase draft_phase(false);
    if (!MtpForward(session, tokens.subspan(1), 0, {.kv_only = true}, error_msg,
                    s_.res))
      return false;
  }
  pinned_inputs.completed = true;
  if (dflash_capture_)
    dflash_rows_ = n;
  return true;
}

bool Executor::ForwardBody(
    Session& session, std::uint32_t n, std::uint32_t n_logits,
    bool download_logits, bool speculative, bool sparse,
    std::uint32_t start_pos, std::uint32_t pool_grid, std::uint32_t first_layer,
    std::uint32_t end_layer, std::string* error_msg,
    PrefillCheckpoint* checkpoint, PrefillCheckpoint* checkpoint2,
    bool embeddings_ready, std::span<PrefillCheckpoint* const> grid,
    bool split_head) const {
  const Config& c = config();
  // Hand-offs between the two combines of a layer. A pass that returned an
  // error between them left them set; every pass starts without them.
  defer_residual_ = false;
  res_deferred_ = false;
  moe_pending_ = false;
  moe_fuse_pending_ = false;
  moe8_fuse_pending_ = false;
  shexp_half_ready_ = false;
  half_block_ = false;
  half_shexp_ = false;
  inject_fused_ = nullptr;
  const bool mark = decode_prof_ && n == 1 && !speculative && !prefill_phase;
  if (first_layer == 0) {
    PfTimesWallBegin();
    if (mark) {
      ProfEmbed(0);
    }
    if (!Check(superroc::hip::DirectMemcpyAsync(session.control_, control_host_,
                                                sizeof(Session::Control),
                                                hipMemcpyHostToDevice, stream_),
               "control upload", error_msg) ||
        !Check(superroc::hip::DirectMemcpyAsync(s_.tokens, tokens_host_,
                                                n * sizeof(std::int32_t),
                                                hipMemcpyHostToDevice, stream_),
               "token upload", error_msg)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                s_.tokens, s_.res, n, c.hidden_size, c.hc_count, stream_);
    session.vision_input_.Inject(s_.res, start_pos, n, c.hidden_size,
                                 c.hc_count, stream_);
    if (mark) {
      ProfEmbed(1);
    }
  }
  const auto& layers = model_->layers();
  // The BF16 residual lives only inside this loop: the F32 rows are
  // current again before anything else reads them (Ple, the head, the
  // checkpoint and draft rows, a later layer range).
  struct Res16Pass {
    const Executor* e;
    ~Res16Pass() {
      e->res16_on_ = false;
      e->res16_live_ = false;
    }
  } res16_pass{this};
  res16_on_ = PfResBf16() && s_.res16 != nullptr && prefill_phase &&
              n >= kWidePrefillRows && n <= options_.max_batch && wide_mixer_ &&
              c.hc_count == 4 &&
              (c.hidden_size == 2048 || c.hidden_size == 2560);
  res16_live_ = false;
  res16_base_ = s_.res;
  res16_rows_ = n;
  if (first_layer == 0)
    inv_rms_ready_ = false;
  bool normed = false;  ///< xn holds the next mixer's grouped norm of res
  for (std::uint32_t il = first_layer; il < end_layer; ++il) {
    if (!session.CheckCancellation(error_msg))
      return false;
    const DeviceLayer& l = layers[il];
    if (mark) {
      prof_il_ = static_cast<int>(il);
      ProfMark(static_cast<int>(il), 0);
    }
    if (c.IsPleLayer(il)) {
      SettleRes16();
      if (!Ple(l, session, n, s_.res, speculative, error_msg, embeddings_ready,
               checkpoint, checkpoint2, grid)) {
        return false;
      }
    }
    // Both stacked SSM projections consume the same F16 input. Avoid writing
    // unused F32/Q8 copies when the wide mixer can supply that input directly.
    const bool half_only = prefill_phase && n >= kWidePrefillRows &&
                           n <= options_.max_batch &&
                           ((l.linear && DenseF16Route(l.ssm_in, n) &&
                             l.ssm_alpha_beta.type == GgmlType::kF16 &&
                             l.ssm_alpha_beta.cols == l.ssm_in.cols) ||
                            Fp4MixHalfOnly(l, n));
    const auto tap =
        dflash_capture_ && il > 0 ? dflash_slots_[il - 1] : dflash_taps_;
    const bool capture_mixed = tap < dflash_taps_ && dflash_mixed_;
    // A fused wide attention mixer can normally omit its F32 output.
    // Require it only when the sidecar reads that exact projection.
    {
      PfSpan hc_span(PfStage::kHc, stream_);
      if (!HcMix(l.hc_attn, s_.res, normed, s_.mixed, s_.inject, n, error_msg,
                 half_only && !capture_mixed)) {
        return false;
      }
    }
    // Bridge layers are completed zero-based blocks. The live residual
    // entering the next block includes any PLE injection. HcMix does not
    // replace it with its attention projection. Keep the input tap order.
    if (tap < dflash_taps_) {
      auto* out = dflash_features_ + std::size_t{tap} * c.hidden_size;
      if (capture_mixed)
        DFlashMixedRows(s_.mixed, out, n, c.hidden_size, dflash_taps_, stream_);
      else
        DFlashStreamMean(s_.res, res16_live_ ? s_.res16 : nullptr, out, n,
                         c.hidden_size, dflash_taps_, stream_);
    }
    if (mark) {
      ProfMark(static_cast<int>(il), 1);
    }
    // The last target layer's query outputs have no later cache consumer.
    // Preserve all K/V/indexer rows and the final query's original tile.
    const bool last_attention = prefill_phase && !session.mtp_enabled_ &&
                                !dflash_capture_ && il + 1 == c.num_layers &&
                                n >= kWidePrefillRows && n_logits == 1 &&
                                checkpoint == nullptr;
    // F16 block rows need both readers to be the combines that take them.
    const bool half_rows =
        HalfBlockRows() && prefill_phase && il + 1 < end_layer &&
        il + 1 < c.num_layers && !c.IsPleLayer(il + 1) &&
        ((c.hidden_size == 2048 && ActiveExperts() == 8 && PfHcMix2048()) ||
         (c.hidden_size == 2560 &&
          (ActiveExperts() == 7 || ActiveExperts() == 8 ||
           ActiveExperts() == 10))) &&
        l.shexp_down.type == GgmlType::kQ8_0 && wide_mixer_ && MatrixRows(n) &&
        n >= kWidePrefillRows && n <= options_.max_batch &&
        s_.inv_rms != nullptr && res16_on_ && PackMode63() == 0 &&
        WmmaExperts(l, n) && l.hc_ffn.up.type == GgmlType::kQ8_0 &&
        layers[il + 1].hc_attn.up.type == GgmlType::kQ8_0;
    if (l.linear) {
      const auto capture =
          checkpoint ? GdnCheckpoint{checkpoint->state->linear_[il].state,
                                     checkpoint->state->linear_[il].conv_state,
                                     checkpoint->tokens}
                     : GdnCheckpoint{};
      const auto capture2 =
          checkpoint2
              ? GdnCheckpoint{checkpoint2->state->linear_[il].state,
                              checkpoint2->state->linear_[il].conv_state,
                              checkpoint2->tokens}
              : GdnCheckpoint{};
      std::array<GdnCheckpoint, kMaxGridViews> grid_states;
      for (std::size_t i = 0; i < grid.size(); ++i)
        grid_states[i] = {grid[i]->state->linear_[il].state,
                          grid[i]->state->linear_[il].conv_state,
                          grid[i]->tokens};
      {
        PfSpan ssm_span(PfStage::kSsm, stream_);
        half_rows_ok_ = half_rows;
        if (!LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out, n,
                             speculative, error_msg, false, true, capture,
                             capture2,
                             std::span<const GdnCheckpoint>(grid_states)
                                 .first(grid.size()))) {
          return false;
        }
      }
    } else {
      std::array<std::uint32_t, kMaxGridViews> grid_tokens{};
      for (std::size_t i = 0; i < grid.size(); ++i)
        grid_tokens[i] = grid[i]->tokens;
      PfSpan attn_span(PfStage::kAttn, stream_);
      half_rows_ok_ = half_rows;
      if (!Attention(
              l, session.attention_[il], s_.mixed, s_.block_out, n,
              &session.control_->position, &session.control_->blocks, start_pos,
              pool_grid, session.max_context_, sparse, error_msg,
              last_attention, false, true, checkpoint ? checkpoint->tokens : 0,
              checkpoint2 ? checkpoint2->tokens : 0,
              std::span<const std::uint32_t>(grid_tokens).first(grid.size()))) {
        return false;
      }
    }
    half_rows_ok_ = false;
    if (mark) {
      ProfMark(static_cast<int>(il), 2);
    }

    const float* next_norm =
        il + 1 < c.num_layers
            ? (c.IsPleLayer(il + 1) ? nullptr
                                    : layers[il + 1].hc_attn.norm.f32())
            : nullptr;
    const float* next_inject =
        next_norm != nullptr ? InjectWeights(layers[il + 1].hc_attn) : nullptr;
    // Cache updates precede the FFN. Without MTP, only requested head rows
    // and the checkpoint frontier consume the final layer's residual.
    // Keep aligned tiles and at least 96 rows to retain the wide arithmetic.
    const auto needed =
        std::max({96U, n_logits, checkpoint ? n - checkpoint->tokens + 1 : 0U,
                  checkpoint2 ? n - checkpoint2->tokens + 1 : 0U});
    const auto skipped = prefill_phase && !session.mtp_enabled_ &&
                                 !dflash_capture_ && il + 1 == c.num_layers &&
                                 n > needed
                             ? (n - needed) / 128 * 128
                             : 0U;
    const auto finish = [&](std::uint32_t rows) {
      defer_residual_ = WmmaExperts(l, rows);
      // The wide FFN reads the mix only through its F16 rows (router, routed
      // experts) and tiled Q8 rows (shared expert). A Q8_0 router reads
      // either of them too: the F16 rows on the F16 route, else the tiled Q8
      // rows the mixer leaves for this same input.
      const bool no_f32 = prefill_phase && defer_residual_ &&
                          rows <= options_.max_batch &&
                          (l.router.type == GgmlType::kF16 ||
                           (l.router.type == GgmlType::kQ8_0 &&
                            !FnInt4Applies(l.router, rows))) &&
                          l.shexp_gate.type == GgmlType::kQ8_0 &&
                          l.shexp_up.type == GgmlType::kQ8_0;
      const bool ffn_half_only = prefill_phase && Fp4FfnHalfOnly(l, rows);
      const bool packed_half = defer_residual_ && !ExpertsTakePitch(l, rows);
      {
        PfSpan hc_span(PfStage::kHc, stream_);
        Combine(s_.res, l.hc_ffn.norm.f32(), rows, InjectWeights(l.hc_ffn),
                &l.hc_ffn);
        if (!HcMix(l.hc_ffn, s_.res, true, s_.mixed, s_.inject, rows, error_msg,
                   ffn_half_only, no_f32, packed_half))
          return false;
      }
      if (mark) {
        ProfMark(static_cast<int>(il), 3);
      }
      if (!Moe(l, s_.mixed, s_.block_out, rows, error_msg))
        return false;
      if (mark) {
        ProfMark(static_cast<int>(il), 6);
      }
      // The combine after the experts folds their epilogue on the wide
      // route. That kernel is counted with the hyper-connections.
      {
        PfSpan hc_span(PfStage::kHc, stream_);
        Combine(s_.res, next_norm, rows, next_inject,
                next_norm && il + 1 < end_layer ? &layers[il + 1].hc_attn
                                                : nullptr);
      }
      if (mark) {
        ProfMark(static_cast<int>(il), 7);
        prof_il_ = -1;
      }
      return true;
    };
    if (skipped != 0) {
      struct RestoreScratch {
        const Executor* executor;
        Scratch scratch;
        ~RestoreScratch() { executor->UseScratch(scratch); }
      } restore{this, s_};
      auto tail = RowScratch(s_, skipped);
      tail.inject =
          s_.inject + std::size_t{skipped} * c.hc_count * inject_parts_;
      UseScratch(tail);
      if (!finish(n - skipped))
        return false;
    } else if (!finish(n)) {
      return false;
    }
    normed = next_norm != nullptr;
  }
  SettleRes16();
  res16_on_ = false;
  if (end_layer < c.num_layers) {
    return true;
  }
  // The final completed block has no subsequent attention mixer.
  if (dflash_capture_ && dflash_slots_.back() < dflash_taps_) {
    const auto slot = dflash_slots_.back();
    DFlashStreamMean(s_.res, nullptr,
                     dflash_features_ + std::size_t{slot} * c.hidden_size, n,
                     c.hidden_size, dflash_taps_, stream_);
  }
  // Dual in-pass capture: kept hidden rows plus the
  // boundary logits row for each view, earliest first.
  std::array<PrefillCheckpoint*, kMaxGridViews + 2> checkpoints{};
  std::ranges::copy(grid, checkpoints.begin());
  checkpoints[grid.size()] = checkpoint2;
  checkpoints[grid.size() + 1] = checkpoint;
  for (PrefillCheckpoint* ckpt : checkpoints) {
    if (ckpt == nullptr) {
      continue;
    }
    if (ckpt->hidden_rows != 0 &&
        !Check(superroc::hip::DirectMemcpyAsync(
                   ckpt->state->mtp_.target_hidden,
                   s_.res + std::size_t{ckpt->tokens - ckpt->hidden_rows} *
                                c.HcDim(),
                   std::size_t{ckpt->hidden_rows} * c.HcDim() * sizeof(float),
                   hipMemcpyDeviceToDevice, stream_),
               "checkpoint hidden rows", error_msg))
      return false;
    PrefillPhase head_phase(false);
    {
      PfSpan head_span(PfStage::kHead, stream_);
      if (!HcMix(model_->hc_head(),
                 s_.res + std::size_t{ckpt->tokens - 1} * c.HcDim(), false,
                 s_.mixed, nullptr, 1, error_msg) ||
          !Dense(model_->output(), s_.mixed, s_.logits, 1, error_msg))
        return false;
    }
    if (!Check(superroc::hip::DirectMemcpyAsync(
                   ckpt->logits.data(), s_.logits,
                   std::size_t{c.vocab_size} * sizeof(float),
                   hipMemcpyDeviceToHost, stream_),
               "checkpoint logits", error_msg))
      return false;
  }
  // Prefill catches up immediately from shared scratch. Only the short tail
  // needed across calls belongs to this session.
  const auto kept = std::min(
      checkpoint && checkpoint->tokens < n ? n - checkpoint->tokens : n,
      options_.max_speculative);
  if (session.mtp_enabled_ &&
      !Check(superroc::hip::DirectMemcpyAsync(
                 session.mtp_.target_hidden,
                 s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                 static_cast<std::size_t>(kept) * c.HcDim() * sizeof(float),
                 hipMemcpyDeviceToDevice, stream_),
             "hidden keep", error_msg)) {
    return false;
  }
  if (n_logits > 0) {
    PrefillPhase head_phase(false);
    // Only the requested tail needs the head's normalization.
    const std::size_t skip = static_cast<std::size_t>(n - n_logits);
    const DeviceMixer& head = model_->hc_head();
    if (mark) {
      ProfHead(0);
    }
    {
      PfSpan head_span(PfStage::kHead, stream_);
      if (!HcMix(head, s_.res + skip * c.HcDim(), false, s_.mixed, nullptr,
                 n_logits, error_msg)) {
        return false;
      }
      // the Q6_K output head is GEMV-only up to kVecBatch rows. A wide copy
      // verify runs the same <= 8-row kernel in chunks (DenseBatch) instead of
      // failing; narrower head calls keep the direct Dense route.
      const auto& out_head = model_->output();
      bool head_ok = false;
      if (split_head) {
        // The input stays with the session: a reader that needs a complete
        // row gets it from the full head (RecomputeSplitHead).
        Q8Input q;
        const auto rows = static_cast<int>(n_logits);
        const auto cols = static_cast<int>(out_head.cols);
        head_ok = Quantize(s_.mixed, n_logits, out_head.cols, &q, error_msg) &&
                  q.data != nullptr &&
                  Check(superroc::hip::DirectMemcpyAsync(
                            session.split_input_, q.data,
                            qfn_mmq_q8_1_bytes(rows, cols),
                            hipMemcpyDeviceToDevice, stream_),
                        "two-stage head input copy", error_msg) &&
                  Check(superroc::hip::DirectMemcpyAsync(
                            split_.slack, split_reach_host_, sizeof(SplitReach),
                            hipMemcpyHostToDevice, stream_),
                        "two-stage head slack upload", error_msg) &&
                  SplitHeadLogits(
                      out_head.data, split_.copy, q.data,
                      static_cast<int>(out_head.rows), rows, cols, split_.slack,
                      split_raise_ ? split_.draw_top : nullptr, split_.scratch,
                      split_.top, stream_, out_head.type == GgmlType::kQ8_0) &&
                  Check(superroc::hip::DirectMemcpyAsync(
                            split_top_host_, split_.top,
                            offsetof(SplitHeadTop, entries) +
                                n_logits * sizeof(split_.top->entries[0]),
                            hipMemcpyDeviceToHost, stream_),
                        "two-stage head result download", error_msg);
      } else {
        head_ok =
            out_head.type == GgmlType::kQ6_K && n_logits > kVecBatch
                ? DenseBatch(out_head, s_.mixed, s_.logits, n_logits, error_msg)
                : Dense(out_head, s_.mixed, s_.logits, n_logits, error_msg);
      }
      if (!head_ok) {
        return false;
      }
    }
    if (mark) {
      ProfHead(1);
    }
    if (download_logits && !Check(superroc::hip::DirectMemcpyAsync(
                                      logits_host_, s_.logits,
                                      static_cast<std::size_t>(n_logits) *
                                          c.vocab_size * sizeof(float),
                                      hipMemcpyDeviceToHost, stream_),
                                  "logits download", error_msg)) {
      return false;
    }
  }
  PfTimesWallEnd();
  return true;
}

bool Executor::Rollback(Session& session, std::uint32_t keep,
                        std::string* error_msg, float* logits,
                        bool defer) const {
  const Config& c = config();
  const std::uint32_t n = session.spec_tokens_;
  if (n == 0 || keep == 0 || keep > n) {
    AssignError(error_msg, "rollback outside the pending speculative batch");
    return false;
  }
  if (session.continuation_hooks_ && keep < n) {
    const auto end = session.spec_base_ + keep;
    session.continuation_hooks_->BeforeWrite(
        false, end, session.position_,
        std::min(session.blocks_, end / c.compress_ratio), session.blocks_);
  }
  session.spec_tokens_ = 0;
  if (keep == n) {
    // The batch wrote its final state to the second buffers.
    bool swapped = false;
    for (auto& l : session.linear_) {
      if (l.state != nullptr && l.state_next != nullptr) {
        std::swap(l.state, l.state_next);
        swapped = true;
      }
    }
    session.state_swapped_ ^= swapped;
  }
  if (logits != nullptr &&
      !Check(superroc::hip::DirectMemcpyAsync(
                 defer ? logits : logits_host_,
                 VerificationLogits() +
                     static_cast<std::size_t>(keep - 1) * c.vocab_size,
                 c.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream_),
             "frontier download", error_msg)) {
    return false;
  }
  if (keep == n && (logits == nullptr || defer)) {
    return true;
  }
  if (keep < n) {
    const std::size_t conv_elems =
        static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
    const std::size_t slot = keep - 1;
    static const bool group_enabled =
        LfnEnvExact1("SUPERROC_FN_ROLLBACK_GROUP");
    const auto restore_group = [&] {
      static const bool replay79 = LfnEnvExact1("SUPERROC_Q4_REPLAY79");
      if (replay79 && keep && n <= 8 && c.ssm_head_dim == 128 &&
          c.ssm_num_v_heads == 32 && c.ssm_num_k_heads == 16 &&
          c.hidden_size == 2048 && conv_elems == 3 * 8192) {
        GdnGroup79 g{};
        for (const auto& l : session.linear_) {
          if (!l.state)
            continue;
          if (g.count == 32)
            return false;
          auto& dest = g.layers[g.count++];
          dest.state = l.state;
          dest.conv = l.conv_state;
          dest.saved_conv = l.conv_snapshots.rows[slot];
          for (unsigned j = 0; j < keep; ++j)
            dest.rows[j] = l.state_snapshots.rows[j];
        }
        if (!Restore79(g, keep, stream_))
          return false;
        static const bool mark = [] {
          std::fprintf(stderr, "Q4_REPLAY79 vector state and conv\n");
          return true;
        }();
        (void)mark;
        return true;
      }
      if (!group_enabled || n > 3 || c.ssm_head_dim != 128)
        return false;
      GdnRestoreGroup group{};
      for (const auto& layer : session.linear_) {
        if (!layer.state)
          continue;
        if (group.count == GdnRestoreGroup::kCapacity)
          return false;
        group.layers[group.count++] = {
            layer.state,
            {layer.state_snapshots.rows[0],
             keep == 2 ? layer.state_snapshots.rows[1] : nullptr},
            layer.conv_state,
            layer.conv_snapshots.rows[slot]};
      }
      return RestoreGdnGrouped(group, keep, c.ssm_num_k_heads,
                               c.ssm_num_v_heads, conv_elems, stream_);
    };
    if (KeepsRowLog()) {
      // The dropped rows are only in the logs, where nobody counts them.
    } else if (restore_group()) {
      // Replaying an already applied update would corrupt the live state.
      if (!Check(hipGetLastError(), "grouped GDN rollback", error_msg))
        return false;
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_FN_ROLLBACK_GROUP 1 (state + conv)\n");
        return true;
      }();
      (void)logged;
    } else {
      for (auto& l : session.linear_) {
        if (l.state == nullptr) {
          continue;
        }
        // `state` still holds the state before the batch.
        RestoreGdnState(l.state, l.state_snapshots, keep, c.ssm_num_k_heads,
                        c.ssm_num_v_heads, stream_);
        if (!Check(hipGetLastError(), "state rollback", error_msg) ||
            !Check(superroc::hip::DirectMemcpyAsync(
                       l.conv_state, l.conv_snapshots.rows[slot],
                       conv_elems * sizeof(float), hipMemcpyDeviceToDevice,
                       stream_),
                   "conv rollback", error_msg)) {
          return false;
        }
      }
    }
    if (session.ple_history_ != nullptr) {
      const std::size_t hist =
          static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
      if (!Check(superroc::hip::DirectMemcpyAsync(
                     session.ple_history_, session.ple_snapshots_.rows[slot],
                     hist * sizeof(float), hipMemcpyDeviceToDevice, stream_),
                 "PLE rollback", error_msg)) {
        return false;
      }
      session.ngram_ = session.ngram_snapshots_[slot];
    }
    session.position_ = session.spec_base_ + keep;
    // Pooled block keys past the kept prefix are stale; they are rebuilt
    // from the raw keys when needed.
    session.blocks_ =
        c.compress_ratio == 0
            ? 0
            : std::min(session.blocks_, session.position_ / c.compress_ratio);
  }
  // The restore and the frontier copy run ahead of the next launch on the
  // same stream.
  if (defer) {
    return true;
  }
  if (!Check(hipStreamSynchronize(stream_), "rollback", error_msg)) {
    return false;
  }
  if (logits != nullptr) {
    std::copy_n(logits_host_, c.vocab_size, logits);
  }
  return true;
}

constexpr std::array<char, 8> kSnapshotMagic{'Q', 'F', 'N', 'S',
                                             'N', 'A', 'P', '5'};

/// Fixed header ahead of the section bytes. It carries every geometry
/// value the section sizes derive from, so a payload of another artifact
/// or executor configuration is rejected before anything is copied.
struct SnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t num_layers;
  std::uint32_t full_attention_interval;
  std::uint32_t conv_elems;
  std::uint32_t state_elems;
  std::uint32_t kv_row;
  std::uint32_t indexer_head_dim;
  std::uint32_t compress_ratio;
  std::uint32_t hc_dim;
  std::uint32_t ple_elems;
  std::uint32_t has_mtp;
  std::uint32_t position;
  std::uint32_t blocks;
  std::uint32_t mtp_position;
  std::uint32_t mtp_blocks;
  std::uint32_t mtp_residual_valid;
  std::uint32_t hidden_rows;
  std::uint32_t image_count;
  std::array<std::int32_t, Config::kMaxPleNgram - 1> ngram_prev;
  std::uint64_t payload_bytes;
};
static_assert(std::is_trivially_copyable_v<SnapshotHeader>);

namespace {

SnapshotHeader MakeSnapshotHeader(const Config& c, bool has_mtp,
                                  const Session& session) {
  SnapshotHeader h{};
  h.magic = kSnapshotMagic;
  h.num_layers = c.num_layers;
  h.full_attention_interval = c.full_attention_interval;
  h.conv_elems = (c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  h.state_elems = c.ssm_num_v_heads * c.ssm_head_dim * c.ssm_head_dim;
  h.kv_row = c.AttentionKvDim();
  h.indexer_head_dim = c.indexer_head_dim;
  h.compress_ratio = c.compress_ratio;
  h.hc_dim = c.HcDim();
  h.ple_elems = c.ple_layer >= 0 ? c.PleConvHistory() * c.HcDim() : 0;
  h.has_mtp = has_mtp ? 1 : 0;
  h.position = session.position();
  h.image_count = std::ranges::count_if(
      session.VisionLayout().images,
      [&](const auto& image) { return image.offset < h.position; });
  return h;
}

/// Whether `h` describes this executor's geometry (positions aside).
bool SameGeometry(const SnapshotHeader& h, const SnapshotHeader& mine) {
  return h.magic == mine.magic && h.num_layers == mine.num_layers &&
         h.full_attention_interval == mine.full_attention_interval &&
         h.conv_elems == mine.conv_elems && h.state_elems == mine.state_elems &&
         h.kv_row == mine.kv_row &&
         h.indexer_head_dim == mine.indexer_head_dim &&
         h.compress_ratio == mine.compress_ratio && h.hc_dim == mine.hc_dim &&
         h.ple_elems == mine.ple_elems && h.has_mtp == mine.has_mtp;
}

}  // namespace

template<typename Visit>
std::uint64_t Executor::WalkSnapshot(const SnapshotHeader& h,
                                     const Session* session, Visit&& visit) {
  std::uint64_t offset = sizeof(SnapshotHeader);
  const auto region = [&](void* device, std::uint64_t bytes, const char* what,
                          std::uint64_t row_bytes = 0, bool draft = false,
                          bool pooled = false) {
    if (bytes != 0 &&
        !visit(device, offset, bytes, what, row_bytes, draft, pooled)) {
      return false;
    }
    offset += bytes;
    return true;
  };
  const auto linear = [&](std::uint32_t il) -> const Session::LinearState* {
    return session != nullptr ? &session->linear_[il] : nullptr;
  };
  const auto attention =
      [&](std::uint32_t il) -> const Session::AttentionState* {
    return session != nullptr ? &session->attention_[il] : nullptr;
  };
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) != 0) {
      const auto* l = linear(il);
      if (!region(l != nullptr ? l->conv_state : nullptr,
                  std::uint64_t{h.conv_elems} * sizeof(float), "conv state") ||
          !region(l != nullptr ? l->state : nullptr,
                  std::uint64_t{h.state_elems} * sizeof(float),
                  "recurrent state")) {
        return 0;
      }
    }
  }
  if (!region(session != nullptr ? session->ple_history_ : nullptr,
              std::uint64_t{h.ple_elems} * sizeof(float), "PLE history")) {
    return 0;
  }
  const std::uint64_t kv_bytes =
      std::uint64_t{h.position} * h.kv_row * sizeof(__half);
  const std::uint64_t index_row_bytes =
      std::uint64_t{h.indexer_head_dim} * sizeof(float);
  const std::uint32_t index_begin = h.blocks * h.compress_ratio;
  const std::uint32_t index_rows = h.position - index_begin;
  const std::uint64_t block_bytes =
      std::uint64_t{h.blocks} * h.indexer_head_dim * sizeof(__half);
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) == 0) {
      const auto* at = attention(il);
      if (!region(at != nullptr ? at->k_cache : nullptr, kv_bytes, "K cache",
                  std::uint64_t{h.kv_row} * sizeof(__half)) ||
          !region(at != nullptr ? at->v_cache : nullptr, kv_bytes, "V cache",
                  std::uint64_t{h.kv_row} * sizeof(__half))) {
        return 0;
      }
      // Serialize only unpooled rows, in chronological order. The physical
      // ring may wrap, and a destination session may have another capacity.
      if (session == nullptr) {
        if (!region(nullptr, index_rows * index_row_bytes, "indexer keys"))
          return 0;
      } else {
        const auto first = index_begin & (session->index_capacity_ - 1);
        const auto tail =
            std::min(index_rows, session->index_capacity_ - first);
        if (!region(at->index_k + std::size_t{first} * h.indexer_head_dim,
                    tail * index_row_bytes, "indexer tail") ||
            !region(at->index_k, (index_rows - tail) * index_row_bytes,
                    "indexer wrap"))
          return 0;
      }
      if (!region(at != nullptr ? at->block_k : nullptr, block_bytes,
                  "pooled block keys",
                  std::uint64_t{h.indexer_head_dim} * sizeof(__half), false,
                  true))
        return 0;
    }
  }
  if (h.has_mtp != 0) {
    const auto* mtp = session != nullptr ? &session->mtp_ : nullptr;
    const std::uint32_t begin = h.mtp_blocks * h.compress_ratio;
    const std::uint32_t rows = h.mtp_position - begin;
    if (session == nullptr) {
      if (!region(nullptr, rows * index_row_bytes, "draft indexer keys"))
        return 0;
    } else {
      const auto first = begin & (session->index_capacity_ - 1);
      const auto tail = std::min(rows, session->index_capacity_ - first);
      if (!region(mtp->index_k + std::size_t{first} * h.indexer_head_dim,
                  tail * index_row_bytes, "draft indexer tail") ||
          !region(mtp->index_k, (rows - tail) * index_row_bytes,
                  "draft indexer wrap"))
        return 0;
    }
    if (!region(
            mtp ? mtp->block_k : nullptr,
            std::uint64_t{h.mtp_blocks} * h.indexer_head_dim * sizeof(__half),
            "draft pooled keys",
            std::uint64_t{h.indexer_head_dim} * sizeof(__half), true, true))
      return 0;
    const std::uint64_t mtp_kv_bytes =
        std::uint64_t{h.mtp_position} * h.kv_row * sizeof(__half);
    if (!region(mtp != nullptr ? mtp->k_cache : nullptr, mtp_kv_bytes,
                "draft K cache", std::uint64_t{h.kv_row} * sizeof(__half),
                true) ||
        !region(mtp != nullptr ? mtp->v_cache : nullptr, mtp_kv_bytes,
                "draft V cache", std::uint64_t{h.kv_row} * sizeof(__half),
                true) ||
        !region(
            mtp != nullptr ? mtp->h : nullptr,
            h.mtp_residual_valid ? std::uint64_t{h.hc_dim} * sizeof(float) : 0,
            "draft residual") ||
        !region(mtp != nullptr ? mtp->target_hidden : nullptr,
                std::uint64_t{h.hidden_rows} * h.hc_dim * sizeof(float),
                "kept trunk rows")) {
      return 0;
    }
  }
  return offset +
         std::uint64_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
}

std::uint64_t Executor::SnapshotBytes(const Session& session,
                                      std::uint32_t hidden_rows) const {
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::SaveSnapshot(const Session& session, std::uint32_t hidden_rows,
                            std::span<std::uint8_t> payload,
                            std::string* error_msg,
                            std::shared_ptr<SnapshotState>* deferred,
                            std::shared_ptr<void> storage) const {
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (session.spec_tokens_ != 0) {
    AssignError(error_msg,
                "snapshot with a pending speculative batch; roll back first");
    return false;
  }
  if (hidden_rows > session.position_ ||
      hidden_rows > options_.max_speculative) {
    AssignError(error_msg, "kept trunk rows exceed the position or batch");
    return false;
  }
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  h.ngram_prev = session.ngram_.prev;
  h.payload_bytes = SnapshotBytes(session, hidden_rows);
  if (payload.size() != h.payload_bytes) {
    AssignError(error_msg, "snapshot buffer size does not match the payload");
    return false;
  }
  std::shared_ptr<SnapshotState> pending;
  const auto transfer = GetSnapshotAllocator()->Transfer();
  if (!SettleRecurrence(session, error_msg, transfer->stream()))
    return false;
  if (deferred) {
    if (!storage) {
      AssignError(error_msg, "borrowed snapshot needs owned payload storage");
      return false;
    }
    if (!session.snapshots_)
      session.snapshots_ =
          std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
    pending = std::make_shared<SnapshotState>();
    pending->registry_ = session.snapshots_;
    if (!session.snapshot_lineage_)
      session.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
    pending->lineage_ = session.snapshot_lineage_;
    pending->storage_ = std::move(storage);
    pending->payload_ = payload.data();
    std::uint64_t mutable_prefix = sizeof(SnapshotHeader);
    (void)WalkSnapshot(h, nullptr,
                       [&](void*, std::uint64_t offset, std::uint64_t bytes,
                           const char*, std::uint64_t row_bytes, bool, bool) {
                         if (row_bytes != 0)
                           return false;
                         mutable_prefix = offset + bytes;
                         return true;
                       });
    std::uint64_t extra_bytes = 0;
    (void)WalkSnapshot(h, nullptr,
                       [&](void*, std::uint64_t offset, std::uint64_t bytes,
                           const char*, std::uint64_t row_bytes, bool, bool) {
                         if (row_bytes == 0 && offset >= mutable_prefix)
                           extra_bytes += bytes;
                         return true;
                       });
    pending->mutable_offset_ = sizeof(SnapshotHeader);
    pending->mutable_bytes_ = mutable_prefix - sizeof(SnapshotHeader);
    try {
      pending->mutable_storage_ =
          session.snapshots_->allocator->AllocateSpare(pending->mutable_bytes_);
      pending->mutable_device_ =
          static_cast<std::uint8_t*>(pending->mutable_storage_.get());
      if (extra_bytes != 0) {
        pending->extra_storage_ =
            session.snapshots_->allocator->Allocate(extra_bytes);
        pending->extra_bytes_ = extra_bytes;
      }
    } catch (const SnapshotDeviceExhausted&) {
      // No device room to freeze this capture: copy it to its host payload.
      pending.reset();
    }
  }
  if (!pending)
    PopulateSnapshotPrefix(payload.data(), payload.size());
  std::memcpy(payload.data(), &h, sizeof(h));
  const auto grid_bytes =
      std::size_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(payload.data() + payload.size() - grid_bytes,
                session.VisionLayout().images.data(), grid_bytes);
  }
  std::uint64_t extra_used = 0;
  const bool saved =
      WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char*, std::uint64_t row_bytes, bool draft, bool pooled) {
            if (!session.CheckCancellation(error_msg))
              return false;
            if (pending && row_bytes != 0) {
              pending->regions_.push_back({device,
                                           payload.data() + offset,
                                           bytes,
                                           bytes,
                                           bytes,
                                           row_bytes,
                                           draft,
                                           pooled,
                                           {}});
            } else {
              auto* destination = payload.data() + offset;
              auto kind = hipMemcpyDeviceToHost;
              if (pending && offset >= pending->mutable_offset_ &&
                  offset + bytes <=
                      pending->mutable_offset_ + pending->mutable_bytes_) {
                destination = pending->mutable_device_ + offset -
                              pending->mutable_offset_;
                kind = hipMemcpyDeviceToDevice;
              } else if (pending && pending->extra_storage_) {
                if (extra_used + bytes > pending->extra_bytes_)
                  throw std::logic_error("snapshot extra regions overflow");
                destination =
                    static_cast<std::uint8_t*>(pending->extra_storage_.get()) +
                    extra_used;
                kind = hipMemcpyDeviceToDevice;
                pending->extras_.push_back({offset, bytes, destination});
                extra_used += bytes;
              }
              if (pending)
                transfer->Enqueue(destination, device, bytes, kind);
              else
                transfer->Copy(destination, device, bytes);
            }
            return true;
          }) != 0;
  transfer->Finish();
  if (saved && pending) {
    std::lock_guard lock(session.snapshots_->mutex);
    std::erase_if(session.snapshots_->pending,
                  [](const auto& entry) { return entry.expired(); });
    session.snapshots_->pending.push_back(pending);
    session.snapshot_position_ =
        std::max(session.snapshot_position_, session.position_);
    session.snapshot_mtp_position_ =
        std::max(session.snapshot_mtp_position_, session.mtp_.position);
    *deferred = std::move(pending);
  }
  return saved;
}

std::uint64_t Executor::PrefillCheckpointBytes(const Session& session,
                                               std::uint32_t position) const {
  const auto& c = config();
  auto h = MakeSnapshotHeader(c, session.mtp_enabled_, session);
  h.position = position;
  h.blocks = c.compress_ratio > 0 && position > c.indexer_top_k
                 ? position / c.compress_ratio
                 : session.blocks_;
  if (session.mtp_enabled_) {
    h.mtp_position = position - 1;
    h.mtp_blocks = h.mtp_position > c.indexer_top_k
                       ? h.mtp_position / c.compress_ratio
                       : session.mtp_.blocks;
    h.hidden_rows =
        std::min(position - session.position_, options_.max_speculative);
  }
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::RestoreSnapshot(Session& session,
                               std::span<const std::uint8_t> payload,
                               SnapshotInfo* info, std::string* error_msg,
                               std::uint32_t next_drafts,
                               const SnapshotState* deferred) const {
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (payload.size() < sizeof(SnapshotHeader)) {
    AssignError(error_msg, "snapshot payload is truncated");
    return false;
  }
  SnapshotHeader h{};
  std::memcpy(&h, payload.data(), sizeof(h));
  // The restore rewrites the pooled keys: their int8 copies follow.
  session.shadow_stale_ = true;
  const SnapshotHeader mine =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  if (!SameGeometry(h, mine)) {
    AssignError(error_msg, "snapshot was taken with another model geometry");
    return false;
  }
  const std::uint32_t max_blocks =
      h.compress_ratio == 0 ? 0 : h.position / h.compress_ratio;
  if (h.image_count > h.position || h.position == 0 ||
      h.position > session.max_context_ || h.blocks > max_blocks ||
      h.mtp_position > h.position ||
      h.mtp_blocks > h.mtp_position / h.compress_ratio ||
      h.mtp_position - h.mtp_blocks * h.compress_ratio >
          session.index_capacity_ ||
      h.hidden_rows > h.position || h.hidden_rows > options_.max_speculative ||
      h.mtp_residual_valid > 1 ||
      (h.mtp_residual_valid != 0 && h.mtp_position == 0) ||
      (h.has_mtp == 0 && (h.mtp_position != 0 || h.hidden_rows != 0 ||
                          h.mtp_residual_valid != 0))) {
    AssignError(error_msg, "snapshot positions do not fit this session");
    return false;
  }
  if (h.position - h.blocks * h.compress_ratio > session.index_capacity_) {
    AssignError(error_msg, "unpooled indexer rows exceed the ring capacity");
    return false;
  }
  if (h.payload_bytes != payload.size() ||
      WalkSnapshot(h, nullptr,
                   [](void*, std::uint64_t, std::uint64_t, const char*,
                      std::uint64_t, bool, bool) { return true; }) !=
          payload.size()) {
    AssignError(error_msg, "snapshot payload size does not match its header");
    return false;
  }
  qwen::vision::RopeLayout layout;
  layout.images.resize(h.image_count);
  const auto grid_bytes =
      layout.images.size() * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(layout.images.data(),
                payload.data() + payload.size() - grid_bytes, grid_bytes);
  }
  try {
    layout.Validate(session.max_context_);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return false;
  }
  if (!layout.images.empty() &&
      layout.Prefix(h.position) != session.VisionLayout().Prefix(h.position)) {
    AssignError(error_msg,
                "image snapshot layout does not match its prompt attachment");
    return false;
  }
  if (layout.images.empty())
    session.ConfigureVision(nullptr, nullptr, stream_);
  // The session's queued work targets buffers the copies overwrite.
  if (!Check(hipStreamSynchronize(stream_), "restore drain", error_msg)) {
    return false;
  }
  const bool borrowed = deferred && deferred->registry_ == session.snapshots_;
  std::unique_lock<std::mutex> snapshot_lock;
  std::unique_lock<std::mutex> source_lock;
  if (session.snapshots_)
    snapshot_lock =
        std::unique_lock(session.snapshots_->mutex, std::defer_lock);
  if (deferred && !borrowed)
    source_lock = std::unique_lock(deferred->registry_->mutex, std::defer_lock);
  if (snapshot_lock.mutex() && source_lock.mutex())
    std::lock(snapshot_lock, source_lock);
  else if (snapshot_lock.mutex())
    snapshot_lock.lock();
  else if (source_lock.mutex())
    source_lock.lock();
  if (session.snapshots_ && session.snapshots_->failure)
    std::rethrow_exception(session.snapshots_->failure);
  if (deferred && deferred->registry_->failure)
    std::rethrow_exception(deferred->registry_->failure);
  // A same-session restore retains the still-live prefix. Only detached rows
  // are uploaded. Save other checkpoints' overwritten suffixes first.
  std::uint32_t trunk_keep = 0;
  std::uint32_t draft_keep = 0;
  std::uint32_t trunk_blocks = 0;
  std::uint32_t draft_blocks = 0;
  if (borrowed) {
    trunk_keep = h.position;
    draft_keep = h.mtp_position;
    trunk_blocks = h.blocks;
    draft_blocks = h.mtp_blocks;
    for (const auto& region : deferred->regions_) {
      const auto rows =
          static_cast<std::uint32_t>(region.live_bytes / region.row_bytes);
      if (region.pooled) {
        if (region.draft)
          draft_blocks = std::min(draft_blocks, rows);
        else
          trunk_blocks = std::min(trunk_blocks, rows);
      } else {
        if (region.draft)
          draft_keep = std::min(draft_keep, rows);
        else
          trunk_keep = std::min(trunk_keep, rows);
      }
    }
  } else if (deferred) {
    const auto common = SnapshotLineage::Common(
        session.snapshot_lineage_, deferred->lineage_,
        {std::min(session.position_, h.position),
         std::min(session.mtp_.position, h.mtp_position),
         std::min(session.blocks_, h.blocks),
         std::min(session.mtp_.blocks, h.mtp_blocks)});
    trunk_keep = common[0];
    draft_keep = common[1];
    trunk_blocks = common[2];
    draft_blocks = common[3];
  }
  trunk_blocks = h.compress_ratio
                     ? std::min(trunk_blocks, trunk_keep / h.compress_ratio)
                     : 0;
  draft_blocks = h.compress_ratio
                     ? std::min(draft_blocks, draft_keep / h.compress_ratio)
                     : 0;
  auto restored_lineage =
      deferred ? std::make_shared<SnapshotLineage>(
                     deferred->lineage_,
                     SnapshotLineage::Rows{h.position, h.mtp_position, h.blocks,
                                           h.mtp_blocks})
               : nullptr;
  if (session.snapshots_) {
    session.snapshots_->Preserve(trunk_keep, draft_keep, trunk_blocks,
                                 draft_blocks);
  }
  // If restoration fails after a partial write, no provenance may survive.
  session.snapshot_lineage_.reset();
  // Every live state region is overwritten below. Retain only scratch that
  // the restored operation can use; this never allocates new rollback rows.
  // Explicit reset and failed restoration still release all scratch but the
  // rows that ReserveRollback took.
  const auto remaining = session.max_context_ - h.position;
  session.TrimRollback(
      std::max(session.rollback_reserved_,
               std::min({next_drafts, options_.max_speculative - 1,
                         remaining ? remaining - 1 : 0})));
  // A borrowed restore may reuse its source slot. Keep recorded graphs, but
  // let unrecorded shapes run eagerly once in the restored request before
  // recording them, just as they would in a fresh execution slot.
  std::erase_if(session.warmed_,
                [&](const auto key) { return !session.graphs_.contains(key); });
  std::unique_ptr<superroc::hip::SnapshotTransfer> fork_transfer;
  const auto upload = [&](void* device, const std::uint8_t* source,
                          std::uint64_t bytes, const char* what,
                          hipMemcpyKind kind = hipMemcpyHostToDevice) {
    if (!session.CheckCancellation(error_msg))
      return false;
    if (deferred) {
      if (!fork_transfer)
        fork_transfer = GetSnapshotAllocator()->Transfer();
      fork_transfer->Enqueue(device, source, bytes, kind);
      return true;
    }
    return Check(hipMemcpy(device, source, bytes, hipMemcpyHostToDevice), what,
                 error_msg);
  };

  if (WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char* what, std::uint64_t row_bytes, bool draft,
              bool pooled) {
            const auto original_offset = offset;
            const auto original_bytes = bytes;
            if (deferred && row_bytes != 0) {
              auto rows = draft ? draft_keep : trunk_keep;
              if (pooled)
                rows = draft ? draft_blocks : trunk_blocks;
              const auto skip =
                  std::min(bytes, std::uint64_t{rows} * row_bytes);
              device = static_cast<std::uint8_t*>(device) + skip;
              offset += skip;
              bytes -= skip;
            }
            if (deferred && !borrowed && row_bytes != 0) {
              // Fork directly from the source's still-live prefix.
              // Its detached tail is already present in the payload.
              // Hold both registries until the copy completes so a
              // reset or destruction cannot invalidate either side.
              for (const auto& region : deferred->regions_) {
                if (region.host != payload.data() + original_offset)
                  continue;
                const auto skip = offset - original_offset;
                const auto copied =
                    region.live_bytes > skip
                        ? std::min(bytes, region.live_bytes - skip)
                        : 0;
                if (copied != 0) {
                  if (!session.CheckCancellation(error_msg))
                    return false;
                  if (!fork_transfer)
                    fork_transfer = GetSnapshotAllocator()->Transfer();
                  fork_transfer->Enqueue(
                      device,
                      static_cast<const std::uint8_t*>(region.device) + skip,
                      copied, hipMemcpyDeviceToDevice);
                }
                device = static_cast<std::uint8_t*>(device) + copied;
                offset += copied;
                bytes -= copied;
                break;
              }
            }
            if (bytes == 0)
              return true;
            if (deferred && row_bytes != 0) {
              for (const auto& region : deferred->regions_) {
                if (region.host != payload.data() + original_offset ||
                    region.saved.empty())
                  continue;
                const auto skip = offset - original_offset;
                for (const auto& saved : region.saved) {
                  const auto begin = std::max(skip, saved.offset);
                  const auto end =
                      std::min(original_bytes, saved.offset + saved.bytes);
                  if (begin < end) {
                    if (!session.CheckCancellation(error_msg))
                      return false;
                    if (!fork_transfer)
                      fork_transfer = GetSnapshotAllocator()->Transfer();
                    fork_transfer->Enqueue(
                        static_cast<std::uint8_t*>(device) + begin - skip,
                        saved.chunk->device + begin - saved.offset, end - begin,
                        hipMemcpyDeviceToDevice);
                  }
                }
                return true;
              }
            }
            const auto* source = payload.data() + offset;
            auto kind = hipMemcpyHostToDevice;
            if (deferred && deferred->mutable_storage_ &&
                offset >= deferred->mutable_offset_ &&
                offset + bytes <=
                    deferred->mutable_offset_ + deferred->mutable_bytes_) {
              source = deferred->mutable_device_ + offset -
                       deferred->mutable_offset_;
              kind = hipMemcpyDeviceToDevice;
            } else if (deferred && deferred->extra_storage_ && row_bytes == 0) {
              // The destination may split a ring region differently from the
              // source, so copy every overlapping frozen piece.
              auto* target = static_cast<std::uint8_t*>(device);
              for (const auto& extra : deferred->extras_) {
                const auto begin = std::max(offset, extra.offset);
                const auto end =
                    std::min(offset + bytes, extra.offset + extra.bytes);
                if (begin < end &&
                    !upload(target + (begin - offset),
                            extra.device + (begin - extra.offset), end - begin,
                            what, hipMemcpyDeviceToDevice))
                  return false;
              }
              return true;
            }
            return upload(device, source, bytes, what, kind);
          }) == 0) {
    if (fork_transfer)
      fork_transfer->Finish();
    if (snapshot_lock.owns_lock())
      snapshot_lock.unlock();
    session.Reset();
    return false;
  }
  if (fork_transfer)
    fork_transfer->Finish();
  session.RestoreVisionLayout(layout, stream_);
  session.position_ = h.position;
  session.behind_.reset();
  session.blocks_ = h.blocks;
  session.mtp_.position = h.mtp_position;
  session.mtp_.blocks = h.mtp_blocks;
  session.mtp_.residual_valid = h.mtp_residual_valid != 0;
  session.mtp_mask_at_ = Session::kNoMtpMask;
  session.snapshot_lineage_ = std::move(restored_lineage);
  if (borrowed)
    for (auto& region : deferred->regions_)
      region.live_bytes = region.bytes;
  session.snapshot_position_ = borrowed ? h.position : trunk_keep;
  session.snapshot_mtp_position_ = borrowed ? h.mtp_position : draft_keep;
  session.spec_base_ = h.position;
  session.spec_tokens_ = 0;
  session.ngram_.prev = h.ngram_prev;
  if (info != nullptr) {
    info->position = h.position;
    info->hidden_rows = h.hidden_rows;
  }
  return true;
}

bool Executor::PrepareSplitHead(std::string* error_msg) {
  // The copy is always derived from the loaded output tensor. Keep the
  // full path unless the device confirms the selected format row for row.
  const DeviceTensor& head = model_->output();
  const bool q8 = head.type == GgmlType::kQ8_0;
  if ((head.type != GgmlType::kQ6_K &&
       !(q8 && LfnEnvDefaultOn("SUPERROC_FN_SPLIT_HEAD_Q8"))) ||
      (head.cols != 2048 && head.cols != 2560) || head.rows == 0 ||
      head.experts > 1 || !LfnEnvDefaultOn("SUPERROC_FN_SPLIT_HEAD"))
    return true;
  const auto start = std::chrono::steady_clock::now();
  const auto rows = static_cast<int>(head.rows);
  const auto cols = static_cast<int>(head.cols);
  const auto megabytes = [](std::size_t bytes) {
    return static_cast<double>(bytes) / 1e6;
  };
  namespace split = superroc::hip::split_head;
  const std::size_t copy = split::CopyBytes(head.rows, cols);
  split_ = split::Allocate(
      head.rows, cols,
      SessionBytes(core::SessionMode::kSpeculative, options_.max_context,
                   options_.max_speculative - 1) +
          DeferredScratchBytes());
  if (split_.copy == nullptr) {
    std::fprintf(stderr,
                 "two-stage output head: off, no room for its %.0f MB copy\n",
                 megabytes(copy));
    return true;
  }
  void* top_host = nullptr;
  void* slack_host = nullptr;
  if (!Check(host_allocations_.Allocate(&top_host, sizeof(SplitHeadTop)),
             "pinned two-stage head result", error_msg) ||
      !Check(host_allocations_.Allocate(&slack_host, sizeof(SplitReach)),
             "pinned two-stage head slack", error_msg) ||
      !SplitHeadBuild(head.data, split_.copy, rows, cols, stream_, q8) ||
      !Check(hipStreamSynchronize(stream_), "two-stage head build",
             error_msg)) {
    return false;
  }
  split_top_host_ = static_cast<SplitHeadTop*>(top_host);
  split_reach_host_ = static_cast<SplitReach*>(slack_host);
  *split_reach_host_ = {};
  split_raise_ = LfnEnvExact1("SUPERROC_FN_SPLIT_HEAD_TOPK");
  // Rows from either head meet in one reply, so they must be the same.
  if (!SplitHeadMatchesFull(head.data, rows, cols, stream_, q8)) {
    split::Free(&split_);
    std::fprintf(stderr,
                 "two-stage output head: off, its rows were not confirmed "
                 "against the full head's\n");
    return true;
  }
  std::fprintf(stderr,
               "two-stage output head: %.0f MB copy + %.0f MB scratch in %.0f "
               "ms\n",
               megabytes(copy),
               megabytes(split::ScratchBytes(head.rows) + sizeof(SplitHeadTop)),
               std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - start)
                   .count());
  return true;
}

bool Executor::RequestSplitHead(const Session& session, float slack,
                                std::size_t top) const noexcept {
  split_request_ = split_.copy != nullptr && session.split_input_ != nullptr;
  if (split_request_)
    *split_reach_host_ = {slack, top <= superroc::hip::split_head::kFloorTop
                                     ? static_cast<std::int32_t>(top)
                                     : 0};
  return split_request_;
}

void Executor::ReadSplitHead(std::uint32_t row,
                             sampling::PartialLogitRow* out) const {
  superroc::hip::split_head::ReadKept(*split_top_host_, static_cast<int>(row),
                                      config().vocab_size, out);
}

void Executor::LogSplitHead() const {
  const auto& s = split_stats_;
  if (s.passes == 0)
    return;
  std::fprintf(stderr,
               "two-stage output head: %llu passes, %llu rows, %.0f vocabulary "
               "rows computed per pass, %llu open passes, %llu undecided rows, "
               "%llu full-head passes\n",
               static_cast<unsigned long long>(s.passes),
               static_cast<unsigned long long>(s.rows),
               static_cast<double>(s.computed) / static_cast<double>(s.passes),
               static_cast<unsigned long long>(s.open),
               static_cast<unsigned long long>(s.undecided),
               static_cast<unsigned long long>(s.complete));
}

bool Executor::RecomputeSplitHead(const Session& session, std::uint32_t row,
                                  float* host, std::string* error_msg) const {
  const auto& head = model_->output();
  if (session.split_input_ == nullptr || row >= session.split_rows_) {
    AssignError(error_msg, "no two-stage head rows to complete");
    return false;
  }
  ++split_stats_.complete;
  // The full head's kernel at the pass's own row count.
  const auto rows = static_cast<int>(head.rows);
  const auto count = static_cast<int>(session.split_rows_);
  const auto cols = static_cast<int>(head.cols);
  const int rc =
      head.type == GgmlType::kQ8_0
          ? qfn_mmq_q8_0_dense_vec_preq(head.data, nullptr,
                                        session.split_input_, s_.logits, rows,
                                        count, cols, stream_)
          : qfn_mmq_q6_K_dense_vec_preq(head.data, session.split_input_,
                                        s_.logits, rows, count, cols, stream_);
  if (rc != 0) {
    AssignError(error_msg, "full head pass failed");
    return false;
  }
  return (host == nullptr ||
          Check(hipMemcpyAsync(host, s_.logits + std::size_t{row} * head.rows,
                               head.rows * sizeof(float), hipMemcpyDeviceToHost,
                               stream_),
                "completed head row download", error_msg)) &&
         Check(hipStreamSynchronize(stream_), "full head pass", error_msg);
}

bool Executor::ReadVerificationRows(std::uint32_t row, std::span<float> logits,
                                    std::string* error_msg) const {
  const auto vocab = config().vocab_size;
  if (row >= options_.max_speculative || logits.empty() ||
      logits.size() % vocab != 0 ||
      logits.size() / vocab > options_.max_speculative - row) {
    AssignError(error_msg, "invalid verification row");
    return false;
  }
  return Check(superroc::hip::DirectMemcpyAsync(
                   logits.data(), VerificationLogits() + row * vocab,
                   logits.size_bytes(), hipMemcpyDeviceToHost, stream_),
               "constrained verification row download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "constrained verification",
               error_msg);
}

bool Executor::GreedyMtpPredictions(std::span<ArgmaxCandidate> predictions,
                                    const sampling::SamplerState& sampler,
                                    std::span<const std::int32_t> drafts,
                                    std::string* error_msg) const {
  const auto rows = predictions.size();
  // a wide copy verify serves up to kMaxCopyVerifyRows rows; the argmax
  // scratch and result buffer (s_.mtp_argmax) hold kArgmaxParts candidates.
  // One more row than drafts: the last row's penalty history holds every
  // draft (the loop below reads drafts[row] only for row + 1 < rows).
  const bool frontier = drafts.size() + 1 == rows;
  if (rows == 0 || rows > options_.max_logit_rows ||
      rows > kMaxCopyVerifyRows || rows > kArgmaxParts ||
      (drafts.size() != rows && !frontier) || s_.mtp_ids == nullptr) {
    AssignError(error_msg, "invalid greedy MTP verification request");
    return false;
  }
  // Proposal selection has finished. Its two ID buffers and argmax scratch
  // can be reused until the next draft head overwrites them.
  const auto vocab = config().vocab_size;
  // SelectBatchLogits only selects within batch_logits_. A normal forward
  // clears the selection. Histories were constructed for this exact chain.
  if (selected_logits_ && batch_verify_host_ &&
      batch_verify_penalized_ == sampler.config().penalties_enabled()) {
    const std::size_t offset = (selected_logits_ - batch_logits_) / vocab;
    if (offset < batch_verify_lengths_.size() &&
        batch_verify_lengths_[offset] == drafts.size() + 1 &&
        offset + rows <= batch_rows_) {
      std::copy_n(batch_verify_host_ + offset, rows, predictions.begin());
      static const bool traced = [] {
        std::fprintf(stderr,
                     "SUPERROC_FN_BATCH_VERIFY shared argmax consumed\n");
        return true;
      }();
      (void)traced;
      return true;
    }
  }
  // Keep the host upload alive until the final stream synchronization. This
  // workspace is shared, never part of a session or its persistent snapshot.
  std::vector<sampling::TokenPenalty> penalties;
  if (sampler.config().penalties_enabled()) {
    // Absolute start of each row's sorted penalty history in `penalties`.
    std::vector<std::uint32_t> row_offsets(rows + 1, 0);
    penalties.reserve(rows * (sampler.penalties().size() + rows));
    // Drafts may violate the target grammar. Only their conditional penalty
    // history is needed here; FinishDecode checks each winner's grammar.
    auto tentative = sampler.WithoutConstraint();
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      row_offsets[row + 1] = static_cast<std::uint32_t>(penalties.size());
      if (row + 1 < rows)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
    }
    if (penalties.size() > verification_penalty_capacity_) {
      const auto capacity =
          std::max(penalties.size(), 2 * verification_penalty_capacity_);
      sampling::TokenPenalty* allocated = nullptr;
      if (!Check(hip::AllocateDevice(&allocated, capacity * sizeof(*allocated)),
                 "verification penalty allocation", error_msg))
        return false;
      (void)hipFree(verification_penalties_);
      verification_penalties_ = allocated;
      verification_penalty_capacity_ = capacity;
    }
    if (!penalties.empty() &&
        !Check(superroc::hip::DirectMemcpyAsync(
                   verification_penalties_, penalties.data(),
                   penalties.size() * sizeof(penalties.front()),
                   hipMemcpyHostToDevice, stream_),
               "verification penalty upload", error_msg))
      return false;
    const auto& config = sampler.config();
    // GreedyPenaltyRows carries offsets[8]: the penalty kernel verifies at
    // most seven rows per launch. A wide copy verify chunks there; each
    // chunk's offsets are rebased onto its slice of the uploaded histories.
    constexpr std::uint32_t kPenaltyChunkRows = 7;
    const auto total = static_cast<std::uint32_t>(rows);
    for (std::uint32_t r0 = 0; r0 < total; r0 += kPenaltyChunkRows) {
      const std::uint32_t count = std::min(kPenaltyChunkRows, total - r0);
      const std::uint32_t base = row_offsets[r0];
      GreedyPenaltyRows chunk{};
      chunk.penalties = penalties.empty() ? verification_penalties_
                                          : verification_penalties_ + base;
      for (std::uint32_t i = 0; i < count; ++i)
        chunk.offsets[i + 1] = row_offsets[r0 + i + 1] - base;
      PenalizedArgmax(
          VerificationLogits() + static_cast<std::size_t>(r0) * vocab, chunk,
          config.repeat_penalty, config.frequency_penalty,
          config.presence_penalty,
          reinterpret_cast<PenaltyArgmaxCandidate*>(s_.mtp_scratch_ids),
          s_.mtp_argmax + r0, count, vocab, stream_);
    }
  } else {
    superroc::hip::LaunchBatchedGPUArgmax(
        VerificationLogits(), s_.mtp_ids, rows, vocab,
        {reinterpret_cast<float*>(s_.mtp_scratch_ids),
         MtpCandidateWorkspaceSize(vocab)},
        stream_);
    GatherArgmaxCandidates(VerificationLogits(), s_.mtp_ids, s_.mtp_argmax,
                           static_cast<std::uint32_t>(rows), vocab, stream_);
  }
  const bool copied =
      Check(superroc::hip::DirectMemcpyAsync(predictions.data(), s_.mtp_argmax,
                                             predictions.size_bytes(),
                                             hipMemcpyDeviceToHost, stream_),
            "greedy MTP predictions download", error_msg);
  // Drain even after a failed download before releasing the upload source.
  const bool completed = Check(hipStreamSynchronize(stream_),
                               "greedy MTP verification", error_msg);
  return copied && completed;
}

std::uint32_t Executor::MtpHnormGroups() const {
  return LfnMtpHnormGrouped(config().hidden_size) ? config().hc_count : 1u;
}

bool Executor::MtpSparse(std::uint32_t end) const {
  return !LfnMtpForceDense() && end > config().indexer_top_k;
}

bool Executor::MtpReuseNow(const Session& session, std::int32_t hidden_row,
                           std::uint32_t n, bool sparse) const {
  return session.mtp_reuse_ && session.mtp_mask_ != nullptr && hidden_row < 0 &&
         n == 1 && sparse && session.mtp_mask_at_ != Session::kNoMtpMask &&
         session.mtp_mask_at_ + 1 == session.mtp_.position;
}

bool Executor::MtpWritesMask(const Session& session, bool sparse,
                             bool cache_only) const {
  return session.mtp_reuse_ && session.mtp_mask_ != nullptr && sparse &&
         !cache_only;
}

bool Executor::MtpForward(Session& session,
                          std::span<const std::int32_t> tokens,
                          std::int32_t hidden_row, MtpOutput output,
                          std::string* error_msg,
                          const float* hidden_source) const {
  DropReadyQ8();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (session.owner_ != this ||
      std::any_of(tokens.begin(), tokens.end(), [&](auto t) {
        return t < 0 || static_cast<std::uint32_t>(t) >= config().vocab_size;
      })) {
    AssignError(error_msg, "invalid MTP session or token");
    return false;
  }
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!session.mtp_enabled_) {
    AssignError(error_msg, "no MTP block loaded");
    return false;
  }

  if (n == 0 || n > options_.max_batch || (hidden_row < 0 && n != 1) ||
      (hidden_row >= 0 &&
       static_cast<std::uint32_t>(hidden_row) + n >
           (hidden_source ? options_.max_batch : options_.max_speculative))) {
    AssignError(error_msg, "MTP batch outside the kept hidden rows");
    return false;
  }
  if (output.trace != nullptr &&
      !output.trace->Valid(config().hidden_size, config().HcDim())) {
    AssignError(error_msg, "invalid MTP trace destinations");
    return false;
  }
  if ((hidden_row < 0 && !session.mtp_.residual_valid) ||
      (output.kv_only &&
       (hidden_row < 0 || output.token != nullptr ||
        output.candidates != nullptr || output.trace != nullptr))) {
    AssignError(error_msg, "MTP residual requires a full known-hidden forward");
    return false;
  }
  const std::uint32_t pos = session.mtp_.position;
  if (pos + n > session.max_context_) {
    AssignError(error_msg, "MTP context is full");
    return false;
  }
  if (session.continuation_hooks_)
    session.continuation_hooks_->BeforeWrite(
        true, pos, pos + n, session.mtp_.blocks,
        pos + n > config().indexer_top_k ? (pos + n) / config().compress_ratio
                                         : session.mtp_.blocks);
  session.PreserveSnapshots(session.position_, session.mtp_.position);
  ++session.mutation_epoch_;
  session.mtp_.residual_valid = false;
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = session.position_;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = pos;
  control_host_->hidden_row = hidden_row;
  control_host_->mtp_blocks = session.mtp_.blocks;
  const auto& c = config();
  // The fork draft attention is always dense. SuperROC goes QSA-sparse once
  // the MTP position passes indexer_top_k. The flag forces the fork's choice.
  const bool sparse = MtpSparse(pos + n);
  const auto complete = (pos + n) / c.compress_ratio;
  const auto pool = sparse ? complete - session.mtp_.blocks : 0;
  const auto graph_pool = n / c.compress_ratio + 1;
  // LFN_MTP_HEAD_DUMP=<file>: append the draft head's input row (F32) and the
  // token it chose, for offline study of the head. Runs without graphs.
  static std::FILE* const head_dump = [] {
    const char* path = std::getenv("LFN_MTP_HEAD_DUMP");
    return path != nullptr && *path != '\0' ? std::fopen(path, "wb") : nullptr;
  }();
  const bool graph =
      head_dump == nullptr && output.trace == nullptr &&
      hidden_source == nullptr && n <= kVecBatch && pool <= graph_pool &&
      pos + 1 >= session.VisionLayout().PrefixLength() && !needs_host_step_;
  // A chain step (one row continuing the previous drafter row) of a session
  // past the depth gate reuses that row's selection, kept per session. Reuse
  // only a row this session's previous drafter pass wrote (the cache-only
  // catch-up and dense passes write none); the choice is in the graph key.
  if (!UpdateDepthGate(session, error_msg)) {
    return false;
  }
  const bool reuse_now = MtpReuseNow(session, hidden_row, n, sparse);
  const bool writes_mask = MtpWritesMask(
      session, sparse, output.kv_only && !model_->mtp().attn_qkv.empty());
  const bool gate_only = output.gate_only && output.token != nullptr &&
                         output.candidates != nullptr && !output.kv_only;
  // Captured graphs bake in the head; key on the one this draft reads.
  const bool subset = UseDraftSubset(session, output.draft_subset) &&
                      (output.token != nullptr || output.candidates != nullptr);
  // Graphs capture projection widths, remapping offsets and the table
  // mask. The existing hidden_row flag distinguishes recursive steps.
  const unsigned mode64 = gate_only && subset ? output.mode64 : 0;
  const auto rows64 = Q4Mtp64Rows(mode64, hidden_row < 0);
  if (mode64 && (!rows64 || model_->draft_output().rows != kMtpDraftVocab)) {
    AssignError(error_msg, "invalid Q4_MTP64 draft layout");
    return false;
  }
  // The draft head's form; captured graphs bake it in, so it is keyed.
  const bool draft_coarse = model_->output().type == GgmlType::kQ6_K &&
                            split_.copy != nullptr && DraftCoarseHead() &&
                            !model_->drafts_read_sidecar();
  draft_estimate_now_ = draft_coarse;
  const std::uint64_t key =
      static_cast<std::uint64_t>(n) |
      (static_cast<std::uint64_t>(mode64) << 50) |
      (static_cast<std::uint64_t>(hidden_row < 0) << 32) |
      (std::uint64_t{1} << 40) |
      (std::uint64_t{output.token != nullptr} << 41) |
      (std::uint64_t{output.candidates != nullptr} << 43) |
      (std::uint64_t{sparse} << 44) | (std::uint64_t{output.kv_only} << 45) |
      (std::uint64_t{subset} << 46) | (std::uint64_t{reuse_now} << 47) |
      (std::uint64_t{gate_only} << 48) | (std::uint64_t{LfnMtpTail1()} << 49) |
      (std::uint64_t{draft_coarse} << 39);
  const auto body = [&] {
    return MtpBody(session, n, pos, output.token != nullptr,
                   output.candidates != nullptr, error_msg,
                   graph ? graph_pool : pool, hidden_source, output.trace,
                   output.kv_only, subset, gate_only, rows64);
  };
  struct ReuseScope {
    const Executor* e;
    ~ReuseScope() { e->mtp_reuse_now_ = false; }
  } reuse_scope{this};
  mtp_reuse_now_ = reuse_now;
  session.mtp_mask_at_ = Session::kNoMtpMask;
  if (!Run(session, key, graph, body, error_msg)) {
    return false;
  }
  if (writes_mask)
    session.mtp_mask_at_ = pos + n - 1;
  if (output.token != nullptr) {
    *output.token = *mtp_token_host_;
  }
  if (head_dump != nullptr && output.token != nullptr) {
    std::vector<float> row(c.hidden_size);
    if (!Check(hipMemcpy(row.data(), s_.mixed, row.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "draft head dump", error_msg)) {
      return false;
    }
    std::fwrite(row.data(), sizeof(float), row.size(), head_dump);
    std::fwrite(mtp_token_host_, sizeof(std::int32_t), 1, head_dump);
    std::fflush(head_dump);
  }
  if (output.candidates != nullptr) {
    if (gate_only) {
      // The DMA uses the normal 64-ID stride. Drop stale workspace IDs and
      // scores before the next call switches between captured graphs.
      auto& out = *output.candidates;
      out = {};
      out.size =
          std::min<std::size_t>(mtp_candidates_host_->size, kMtpGateCandidates);
      std::copy_n(mtp_candidates_host_->ids.begin(), out.size, out.ids.begin());
      std::copy_n(mtp_candidates_host_->logits.begin(), out.size,
                  out.logits.begin());
    } else {
      *output.candidates = *mtp_candidates_host_;
    }
  }
  session.mtp_.position = pos + n;
  session.mtp_.residual_valid = !output.kv_only;
  if (sparse)
    session.mtp_.blocks = complete;
  return true;
}

bool Executor::MtpBody(Session& session, std::uint32_t n, std::uint32_t pos,
                       bool token, bool candidates, std::string* error_msg,
                       std::uint32_t pool_grid, const float* hidden_source,
                       MtpTrace* trace, bool kv_only, bool draft_subset,
                       bool gate_only, std::uint32_t rows64) const {
  const Config& c = config();
  const DeviceLayer& l = model_->mtp();
  const std::uint32_t hc_dim = c.HcDim();
  const std::size_t final_row = static_cast<std::size_t>(n - 1) * hc_dim;
  const auto copy_trace = [&](const float* source,
                              std::span<float> destination) {
    return destination.empty() ||
           Check(superroc::hip::DirectMemcpyAsync(
                     destination.data(), source, destination.size_bytes(),
                     hipMemcpyDeviceToHost, stream_),
                 "MTP trace download", error_msg);
  };
  if (!Check(superroc::hip::DirectMemcpyAsync(session.control_, control_host_,
                                              sizeof(Session::Control),
                                              hipMemcpyHostToDevice, stream_),
             "control upload", error_msg) ||
      !Check(superroc::hip::DirectMemcpyAsync(s_.tokens, tokens_host_,
                                              n * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice, stream_),
             "token upload", error_msg)) {
    return false;
  }
  EmbedTokens(model_->mtp_token_embd().empty() ? model_->token_embd().data
                                               : model_->mtp_token_embd().data,
              SmallType(model_->mtp_token_embd().empty()
                            ? model_->token_embd().type
                            : model_->mtp_token_embd().type),
              s_.tokens, s_.mtp_embd, n, c.hidden_size, 1, stream_);
  // MTP embeds shifted token IDs. Visual information arrives in the trunk
  // hidden stream; image embeddings belong only to the target input.
  RmsNormRows(s_.mtp_embd, l.nextn_enorm.f32(), s_.mtp_embd, n, c.hidden_size,
              1, c.rms_eps, stream_);
  // The hidden input: kept trunk rows from `hidden_row`, or the block's
  // own carried residual.
  const float* hidden = s_.mtp_h;
  if (hidden_source && control_host_->hidden_row >= 0) {
    // Eager catch-up can normalize the trunk rows directly. Graphs use the
    // device-selected source below because their hidden-row index can change
    // on replay. Neither path modifies the trunk residual.
    hidden = hidden_source +
             static_cast<std::size_t>(control_host_->hidden_row) * hc_dim;
  } else {
    MtpHidden(hidden_source ? hidden_source : session.mtp_.target_hidden,
              session.mtp_.h, &session.control_->hidden_row, s_.mtp_h, n,
              hc_dim, stream_);
  }
  // Fork graph_mtp RMS-normalizes each hc stream, then multiplies by the
  // full hnorm vector. groups=hc_count does both, the same call the HC
  // mixers use. LFN_MTP_HNORM_GROUPED=1 selects it; =0 is the pooled
  // whole-row norm; unset takes the profile's default (mtp_defaults.hpp).
  const std::uint32_t hnorm_groups = MtpHnormGroups();
  RmsNormRows(hidden, l.nextn_hnorm.f32(), s_.mtp_h, n, hc_dim, hnorm_groups,
              c.rms_eps, stream_);
  if (trace && !copy_trace(s_.mtp_h + final_row, trace->normalized_hidden))
    return false;
  const bool wide = MtpWideCatchUp() && n >= 128;
  // Wide pieces of at most 4096 rows keep every scratch inside its prompt-pass
  // size.
  const auto project = [&](const DeviceTensor& w, const float* x, float* y,
                           std::uint32_t rows) {
    if (!wide)
      return DenseBatch(w, x, y, rows, error_msg);
    for (std::uint32_t r = 0; r < rows; r += 4096) {
      const std::uint32_t m = std::min<std::uint32_t>(4096, rows - r);
      if (!Dense(w, x + static_cast<std::size_t>(r) * w.cols,
                 y + static_cast<std::size_t>(r) * w.rows, m, error_msg))
        return false;
    }
    return true;
  };
  // These projections determine persistent draft KV. Use the same row-wise
  // activation quantization and reduction for prompt chunks and decode;
  // changing between F16 GEMM and Q8 GEMV changes sampled replay after reuse.
  if (!project(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, n) ||
      !project(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res, n * c.hc_count)) {
    return false;
  }
  MtpAddEmbedding(s_.mtp_eproj, s_.mtp_res, n, c.hidden_size, c.hc_count,
                  stream_);
  if (trace && !copy_trace(s_.mtp_res + final_row, trace->fused))
    return false;
  Session::AttentionState attn;
  attn.rope = session.vision_input_.rope();
  attn.k_cache = session.mtp_.k_cache;
  attn.v_cache = session.mtp_.v_cache;
  attn.index_k = session.mtp_.index_k;
  attn.block_k = session.mtp_.block_k;
  attn.block_k8 = session.mtp_.block_k8;
  attn.block_meta = session.mtp_.block_meta;
  // The draft block's attention runs at its own position.
  // Catch-up exports KV for every row but only carries its final residual.
  // Preserve that row's original query tile; earlier attention results
  // never contribute to the carried state.
  const bool last_only =
      !token && !candidates && n > 32 && control_host_->hidden_row >= 0;
  // Keep the final 128-column tile (and its predecessor for short tails).
  // At least 96 rows retain the wide mixer/projection arithmetic. Attention
  // still writes every KV/indexer row before the scratch view is narrowed.
  // Short catch-up also carries only its final row. Keep two rows so the
  // router and projections retain their multi-row arithmetic; the single
  // row route has a different floating-point reduction.
  // SUPERROC_FN_MTP_TAIL1 keeps only that final row: the padding row's
  // mix is overwritten below and its MoE result is discarded. Drafts may
  // differ in the last bits; the trunk verifies every token either way.
  const auto tail_rows_kept = LfnMtpTail1() ? 1U : 2U;
  const auto skipped =
      control_host_->hidden_row >= 0 && n > tail_rows_kept && n <= kVecBatch
          ? n - tail_rows_kept
          : (last_only && n >= 224 ? (n - 96) / 128 * 128 : 0U);
  const bool cache_only = kv_only && !l.attn_qkv.empty();
  if (!(wide ? HcMix(l.hc_attn, s_.mtp_res, false, s_.mixed,
                     cache_only ? nullptr : s_.inject, n, error_msg)
             : HcMixBatch(l.hc_attn, s_.mtp_res, false, s_.mixed,
                          cache_only ? nullptr : s_.inject, n, error_msg))) {
    return false;
  }
  if (cache_only) {
    // Known trunk rows replace the predictor residual on the next forward.
    // Only K/V and pooled indexer keys survive this catch-up. Slice the
    // packed Q/gate/K/V weight without copying or changing its arithmetic.
    auto kv = l.attn_qkv;
    const TensorRef layout{.type = kv.type, .cols = kv.cols};
    kv.data = static_cast<std::uint8_t*>(kv.data) +
              std::size_t{2} * c.AttentionQDim() * layout.RowBytes();
    kv.rows = 2 * c.AttentionKvDim();
    if (!project(kv, s_.mixed, s_.qg, n) ||
        !PrepareAttention(s_.qg, kv.rows, nullptr, l.attn_k_norm.f32(), nullptr,
                          nullptr, attn.k_cache, attn.v_cache, n, 0,
                          c.num_kv_heads, c.head_dim, c.rotary_dim,
                          &session.control_->mtp_position, c.rope_theta,
                          c.rms_eps, stream_, attn.rope)) {
      AssignError(error_msg, "MTP cache projection failed");
      return false;
    }
    const auto capacity =
        IndexerCapacity(c, options_.max_batch, session.max_context_);
    if (!project(l.indexer_k, s_.mixed, s_.ik, n))
      return false;
    StoreRows(s_.ik, attn.index_k, n, c.indexer_head_dim,
              &session.control_->mtp_position, capacity, stream_);
    // Pool only when MtpForward advances the pooled block count: a forced
    // dense drafter never reads the pooled keys and keeps its count.
    if (MtpSparse(pos + n)) {
      PoolIndexerBlocks(attn.index_k, l.indexer_k_norm.f32(), attn.block_k,
                        &session.control_->mtp_blocks,
                        &session.control_->mtp_position, n, pool_grid,
                        c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
                        c.rope_theta, c.rms_eps, capacity, stream_, attn.rope);
      if (attn.block_k8 != nullptr) {
        ShadowBlocks(attn.block_k, attn.block_k8, attn.block_meta,
                     &session.control_->mtp_blocks,
                     &session.control_->mtp_position, n, c.compress_ratio,
                     pool_grid, 0, 0, stream_);
      }
    }
    return true;
  }
  if (!l.attn_qkv.empty()) {
    if (!project(l.attn_qkv, s_.mixed, s_.qg, n))
      return false;
  } else if (!project(l.attn_q, s_.mixed, s_.qg, n) ||
             !project(l.attn_k, s_.mixed, s_.k, n) ||
             !project(l.attn_v, s_.mixed, s_.v, n)) {
    return false;
  }
  struct MtpAttentionScope {
    const Executor* e;
    ~MtpAttentionScope() {
      e->mtp_attention_ = false;
      e->mtp_mask_ = nullptr;
    }
  } mtp_scope{this};
  mtp_attention_ = session.mtp_reuse_;
  mtp_mask_ = session.mtp_mask_;
  if (!Attention(l, attn, s_.mixed, s_.block_out, n,
                 &session.control_->mtp_position, &session.control_->mtp_blocks,
                 pos, pool_grid, session.max_context_, MtpSparse(pos + n),
                 error_msg, last_only, true, skipped == 0)) {
    return false;
  }
  struct RestoreScratch {
    const Executor* executor;
    Scratch scratch;
    bool changed;
    ~RestoreScratch() {
      if (changed)
        executor->UseScratch(scratch);
    }
  } restore{this, s_, skipped != 0};
  const auto tail_rows = n - skipped;
  const auto tail_last = static_cast<std::size_t>(tail_rows - 1) * hc_dim;
  if (skipped != 0) {
    auto tail = RowScratch(s_, skipped);
    // Keep the producer's inject stride: it may use vectorized partials or
    // a single quantized projection rather than RowScratch's scalar layout.
    tail.inject = s_.inject + static_cast<std::size_t>(skipped) * c.hc_count *
                                  inject_parts_;
    UseScratch(tail);
    if (!Dense(l.attn_out, s_.ctx, s_.block_out, tail_rows, error_msg))
      return false;
  }
  Combine(s_.mtp_res, l.hc_ffn.norm.f32(), tail_rows);
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->attention))
    return false;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!HcMix(l.hc_ffn, s_.mtp_res, true, s_.mixed, s_.inject, tail_rows,
             error_msg) ||
      (trace && !copy_trace(s_.mixed + static_cast<std::size_t>(tail_rows - 1) *
                                           c.hidden_size,
                            trace->ffn_input))) {
    return false;
  }
  if (skipped != 0 && tail_rows == 2 &&
      !Check(
          superroc::hip::DirectMemcpyAsync(s_.mixed, s_.mixed + c.hidden_size,
                                           c.hidden_size * sizeof(float),
                                           hipMemcpyDeviceToDevice, stream_),
          "MTP tail padding", error_msg)) {
    return false;
  }
  if (skipped != 0 && tail_rows == 2) {
    // Row 0 of mixed just changed; its epilogue-written FP4 rows no
    // longer quantize it, so the MoE below requantizes as stock does.
    mixed_fp4_src_ = nullptr;
    mixed_fp4_n_ = 0;
  }
  // The discarded padding row shares the final row's routed experts, so
  // preserving multi-row arithmetic does not reread another expert set.
  struct DraftHeadScope {
    const Executor* e;
    ~DraftHeadScope() { e->in_draft_head_ = false; }
  } draft_head{this};
  in_draft_head_ = true;
  if (!Moe(l, s_.mixed, s_.block_out, tail_rows, error_msg, last_only)) {
    return false;
  }
  in_draft_head_ = false;
  Combine(s_.mtp_res, nullptr, tail_rows);
  if (trace &&
      !copy_trace(s_.block_out +
                      static_cast<std::size_t>(tail_rows - 1) * c.hidden_size,
                  trace->ffn_output))
    return false;
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->hidden))
    return false;
  if (trace && !trace->head.empty()) {
    if (!HcMix(l.nextn_head, s_.mtp_res + tail_last, false, s_.mixed, nullptr,
               1, error_msg) ||
        !copy_trace(s_.mixed, trace->head))
      return false;
  }
  const float* last = s_.mtp_res + tail_last;
  if (!Check(superroc::hip::DirectMemcpyAsync(session.mtp_.h, last,
                                              hc_dim * sizeof(float),
                                              hipMemcpyDeviceToDevice, stream_),
             "MTP hidden carry", error_msg)) {
    return false;
  }
  return (!token && !candidates) ||
         MtpHead(l.nextn_head, last, token, candidates,
                 draft_subset ? &session : nullptr, error_msg, gate_only,
                 rows64);
}

namespace {

using core::GgmlType;

std::size_t DevBytes(const DeviceTensor& t) {
  if (t.data == nullptr || t.cols == 0) {
    return 0;
  }
  std::size_t row = 0;
  switch (t.type) {
    case GgmlType::kF32:
      row = static_cast<std::size_t>(t.cols) * 4;
      break;
    case GgmlType::kF16:
    case GgmlType::kBF16:
      row = static_cast<std::size_t>(t.cols) * 2;
      break;
    case GgmlType::kQ8_0:
      row = static_cast<std::size_t>(t.cols / 32) * 34;
      break;
    case GgmlType::kQ5_1:
      row = static_cast<std::size_t>(t.cols / 32) * 24;
      break;
    case GgmlType::kIQ4_NL:
      row = static_cast<std::size_t>(t.cols / 32) * 18;
      break;
    case GgmlType::kQ4_K:
      row = static_cast<std::size_t>(t.cols / 256) * 144;
      break;
    case GgmlType::kQ5_K:
      row = static_cast<std::size_t>(t.cols / 256) * 176;
      break;
    case GgmlType::kQ6_K:
      row = static_cast<std::size_t>(t.cols / 256) * 210;
      break;
    case GgmlType::kQ4_0_ROCMFP4:
      row = static_cast<std::size_t>(t.cols / 32) * 18;
      break;
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      row = static_cast<std::size_t>(t.cols / 32) * 17;
      break;
    case GgmlType::kQ5_0_ROCMFP5:
      row = static_cast<std::size_t>(t.cols / 32) * 21;
      break;
    default:
      return 0;
  }
  const std::uint32_t experts = std::max<std::uint32_t>(1, t.experts);
  return row * static_cast<std::size_t>(t.rows) * experts;
}

bool EvMs(hipEvent_t a, hipEvent_t b, double* ms) {
  float v = 0.0F;
  if (a == nullptr || b == nullptr ||
      hipEventElapsedTime(&v, a, b) != hipSuccess || v < 0.0F || v > 1.0e6F) {
    return false;
  }
  *ms = static_cast<double>(v);
  return true;
}

}  // namespace

void Executor::ProfMark(int layer, int mark) const {
  if (!prof_ready_ || layer < 0 || layer >= kProfLayers || mark < 0 ||
      mark >= kProfMarks) {
    return;
  }
  (void)hipEventRecord(prof_ev_[layer][mark], stream_);
}

void Executor::ProfEmbed(int which) const {
  if (!prof_ready_ || which < 0 || which > 1) {
    return;
  }
  (void)hipEventRecord(prof_embed_[which], stream_);
}

void Executor::ProfHead(int which) const {
  if (!prof_ready_ || which < 0 || which > 1) {
    return;
  }
  (void)hipEventRecord(prof_head_[which], stream_);
}

void Executor::ProfEnsureBytes() const {
  if (prof_bytes_ready_) {
    return;
  }
  const Config& c = config();
  const std::uint32_t used = std::max<std::uint32_t>(1, c.num_experts_used);
  double lin = 0, attn = 0, route = 0, exp = 0, shared = 0, mix = 0;
  std::uint32_t n_full = 0, n_lin = 0;
  for (const DeviceLayer& l : model_->layers()) {
    mix += static_cast<double>(
        DevBytes(l.hc_attn.down) + DevBytes(l.hc_attn.up) +
        DevBytes(l.hc_attn.norm) + DevBytes(l.hc_attn.inject) +
        DevBytes(l.hc_ffn.down) + DevBytes(l.hc_ffn.up) +
        DevBytes(l.hc_ffn.norm) + DevBytes(l.hc_ffn.inject));
    route += static_cast<double>(DevBytes(l.router));
    shared += static_cast<double>(
        DevBytes(l.shexp_gate) + DevBytes(l.shexp_up) + DevBytes(l.shexp_down));
    const auto one = [](const DeviceTensor& t) {
      const std::uint32_t e = std::max<std::uint32_t>(1, t.experts);
      return static_cast<double>(DevBytes(t)) / static_cast<double>(e);
    };
    exp += (one(l.ffn_gate_exps) + one(l.ffn_up_exps) + one(l.ffn_down_exps) +
            one(l.ffn_gate_low) + one(l.ffn_up_low) + one(l.ffn_down_low)) *
           static_cast<double>(used);
    if (l.linear) {
      ++n_lin;
      lin += static_cast<double>(
          DevBytes(l.ssm_in) + DevBytes(l.ssm_qkv) + DevBytes(l.ssm_gate) +
          DevBytes(l.ssm_alpha_beta) + DevBytes(l.ssm_out) +
          DevBytes(l.ssm_conv1d) + DevBytes(l.ssm_a) + DevBytes(l.ssm_dt) +
          DevBytes(l.ssm_norm));
    } else {
      ++n_full;
      attn += static_cast<double>(DevBytes(l.attn_qkv) + DevBytes(l.attn_q) +
                                  DevBytes(l.attn_k) + DevBytes(l.attn_v) +
                                  DevBytes(l.attn_out) + DevBytes(l.indexer_q) +
                                  DevBytes(l.indexer_k));
    }
  }
  const double state = static_cast<double>(c.ssm_num_v_heads) * c.ssm_head_dim *
                       c.ssm_head_dim * sizeof(float) * 2.0;
  const double conv = static_cast<double>(c.ssm_conv_kernel - 1) *
                      c.SsmConvChannels() * sizeof(float) * 2.0;
  prof_b_lin_ = lin;
  prof_b_gdn_ = (state + conv) * static_cast<double>(n_lin);
  prof_b_attn_ = attn;
  prof_kv_per_pos_ =
      static_cast<double>(n_full) * c.AttentionKvDim() * sizeof(__half) * 2.0;
  prof_b_route_ = route;
  prof_b_exp_ = exp;
  prof_b_shared_ = shared;
  prof_b_mix_ = mix;
  prof_b_head_ = static_cast<double>(
      DevBytes(model_->hc_head().down) + DevBytes(model_->hc_head().up) +
      DevBytes(model_->hc_head().norm) + DevBytes(model_->output()));
  // Draft rows of a sidecar head are read per draft step, not in the trunk
  // pass, so they are reported apart from head_mib.
  prof_b_draft_head_ = static_cast<double>(DevBytes(model_->mtp_output()));
  const std::size_t emb = DevBytes(model_->token_embd());
  prof_b_embed_ = model_->token_embd().rows == 0
                      ? 0
                      : static_cast<double>(emb) /
                            static_cast<double>(model_->token_embd().rows);
  prof_bytes_ready_ = true;
  std::fprintf(
      stderr,
      "LFN_PROF_BYTES lin_w_mib=%.2f gdn_mib=%.2f attn_w_mib=%.2f "
      "kv_kib_per_pos=%.2f route_mib=%.2f exp_mib=%.2f shared_mib=%.2f "
      "mix_mib=%.2f head_mib=%.2f embed_kib=%.2f layers=%u full=%u "
      "linear=%u used=%u draft_head_mib=%.2f\n",
      prof_b_lin_ / (1024.0 * 1024.0), prof_b_gdn_ / (1024.0 * 1024.0),
      prof_b_attn_ / (1024.0 * 1024.0), prof_kv_per_pos_ / 1024.0,
      prof_b_route_ / (1024.0 * 1024.0), prof_b_exp_ / (1024.0 * 1024.0),
      prof_b_shared_ / (1024.0 * 1024.0), prof_b_mix_ / (1024.0 * 1024.0),
      prof_b_head_ / (1024.0 * 1024.0), prof_b_embed_ / 1024.0, c.num_layers,
      n_full, n_lin, used, prof_b_draft_head_ / (1024.0 * 1024.0));
  std::fflush(stderr);
}

void Executor::ProfAccumulate(std::uint32_t pos) const {
  if (!prof_ready_) {
    return;
  }
  if (prof_seen_ < 2) {
    ++prof_seen_;
    return;
  }
  const Config& c = config();
  double lin = 0, attn = 0, route = 0, exp = 0, shared = 0, mix = 0;
  bool ok = true;
  const std::uint32_t nlayers = std::min<std::uint32_t>(
      c.num_layers, static_cast<std::uint32_t>(kProfLayers));
  for (std::uint32_t il = 0; il < nlayers; ++il) {
    double a[7];
    for (int m = 0; m < 7; ++m) {
      if (!EvMs(prof_ev_[il][m], prof_ev_[il][m + 1], &a[m])) {
        ok = false;
        a[m] = 0;
      }
    }
    mix += a[0] + a[2] + a[6];
    if (c.IsLinearLayer(il)) {
      lin += a[1];
    } else {
      attn += a[1];
    }
    route += a[3];
    shared += a[4];
    exp += a[5];
  }
  double embed = 0, head = 0;
  if (!EvMs(prof_embed_[0], prof_embed_[1], &embed)) {
    ok = false;
  }
  if (!EvMs(prof_head_[0], prof_head_[1], &head)) {
    ok = false;
  }
  if (!ok) {
    std::fprintf(stderr, "LFN_PROF_EVENT_FAIL pos=%u\n", pos);
    std::fflush(stderr);
    return;
  }
  ProfEnsureBytes();
  ++prof_n_;
  prof_lin_ += lin;
  prof_attn_ += attn;
  prof_route_ += route;
  prof_exp_ += exp;
  prof_shared_ += shared;
  prof_mix_ += mix;
  prof_head_ms_ += head;
  prof_embed_ms_ += embed;
  const double wall1 = static_cast<double>(prof_wall_pending_) / 1.0e6;
  const double gap1 = static_cast<double>(prof_gap_pending_) / 1.0e6;
  prof_wall_ += wall1;
  prof_gap_ += gap1;
  prof_pos_sum_ += pos;
  const double stages1 = lin + attn + route + exp + shared + mix + head + embed;
  std::fprintf(stderr,
               "LFN_PROF1 pos=%u wall_ms=%.3f gap_ms=%.3f host_inside_ms=%.3f "
               "lin_ms=%.3f attn_ms=%.3f route_ms=%.3f exp_ms=%.3f "
               "shared_ms=%.3f mix_ms=%.3f head_ms=%.3f embed_ms=%.3f "
               "launches=%d fp4_launches=%d\n",
               pos, wall1, gap1, wall1 - stages1, lin, attn, route, exp, shared,
               mix, head, embed, prof_launches_, prof_fp4_launches_);
  std::fflush(stderr);
  if (prof_n_ != 1 && prof_n_ % 8 != 0) {
    return;
  }
  const double n = static_cast<double>(prof_n_);
  const double p = static_cast<double>(prof_pos_sum_) / n;
  const double lin_b = prof_b_lin_ + prof_b_gdn_;
  const double attn_b = prof_b_attn_ + prof_kv_per_pos_ * p;
  auto gbps = [](double bytes, double ms_sum, double count) {
    const double ms = ms_sum / count;
    return ms > 0.0 ? bytes / (ms * 1.0e6) : 0.0;
  };
  const double wall = prof_wall_ / n;
  const double stages =
      (prof_lin_ + prof_attn_ + prof_route_ + prof_exp_ + prof_shared_ +
       prof_mix_ + prof_head_ms_ + prof_embed_ms_) /
      n;
  std::fprintf(
      stderr,
      "LFN_PROF n=%d pos=%.0f wall_ms=%.3f gap_ms=%.3f host_inside_ms=%.3f "
      "lin_ms=%.3f attn_ms=%.3f route_ms=%.3f exp_ms=%.3f shared_ms=%.3f "
      "mix_ms=%.3f head_ms=%.3f embed_ms=%.3f launches=%d fp4_launches=%d "
      "lin_GBs=%.1f attn_GBs=%.1f route_GBs=%.1f exp_GBs=%.1f "
      "shared_GBs=%.1f mix_GBs=%.1f head_GBs=%.1f tok_s=%.2f\n",
      prof_n_, p, wall, prof_gap_ / n, wall - stages, prof_lin_ / n,
      prof_attn_ / n, prof_route_ / n, prof_exp_ / n, prof_shared_ / n,
      prof_mix_ / n, prof_head_ms_ / n, prof_embed_ms_ / n, prof_launches_,
      prof_fp4_launches_, gbps(lin_b, prof_lin_, n),
      gbps(attn_b, prof_attn_, n), gbps(prof_b_route_, prof_route_, n),
      gbps(prof_b_exp_, prof_exp_, n), gbps(prof_b_shared_, prof_shared_, n),
      gbps(prof_b_mix_, prof_mix_, n), gbps(prof_b_head_, prof_head_ms_, n),
      wall > 0.0 ? 1000.0 / wall : 0.0);
  std::fflush(stderr);
}

}  // namespace superroc::models::qwen38_flash_next::rocm
