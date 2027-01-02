#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/hip/direct_step.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/models/flint/hip/flint_attention.hpp"  // Flint
#include "src/models/flint/hip/flint_decode.hpp"     // Flint rows pass
#include "src/models/flint/hip/flint_fp5.hpp"        // Flint ROCmFP5
#include "src/models/glimmer/hip/glimmer_decode.hpp"  // LFM2 (fp32 KV + attention)
#include "src/models/inkling2/hip/inkling2_decode.hpp"
#include "src/models/lfm2/hip/lfm2_attention.hpp"
#include "src/models/lfm2/hip/lfm2_kernels.hpp"
#include "src/models/llama/hip/llama_rope.hpp"
#include "src/models/qwen/hip/dense_fp5.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/decode_step.hpp"
#include "src/models/qwen/hip/detail/kv_q8_store.hpp"
#include "src/models/qwen/hip/detail/recurrent_log.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/kernels/q4_0_gemv.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/hip/ops/next_rows.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/models/qwen/moe/qwen_moe_ffn.hpp"    // KAT-MTP:
#include "src/models/qwen/moe/qwen_moe_route.hpp"  // KAT-MTP:
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

namespace superroc::hip {
namespace {

constexpr std::size_t kMaxDecodeBatch = 8;
static_assert(kQwenMaxDraftTokens + 1 == kMaxDecodeBatch,
              "a verification item is the anchor token plus the drafts");
// Rows one sequence may verify in a call: up to 47 copied tokens.
constexpr std::size_t kMaxVerifyTokens = 48;
static_assert(kMaxVerifyTokens == kQwenDenseVerifyRows,
              "one sequence verifies a dense check in one pass");
static_assert(kMaxVerifyTokens > kQwenVerifyRows,
              "a dense check is longer than a mixture check");

// GPU spans inside one verification forward.
struct VerifyProf {
  bool on{false};
  hipEvent_t a{};
  hipEvent_t b{};
  double proj_ms{0};
  double attn_ms{0};
  double ssm_ms{0};
  double ffn_ms{0};
  double head_ms{0};
  double sample_ms{0};
  std::size_t proj_b{0};
  std::size_t attn_b{0};
  std::size_t ssm_b{0};
  std::size_t ffn_b{0};
  std::size_t head_b{0};

  void Begin(hipStream_t stream) const {
    if (on) {
      (void)hipEventRecord(a, stream);
    }
  }

  void End(hipStream_t stream, double& slot) const {
    if (!on) {
      return;
    }
    (void)hipEventRecord(b, stream);
    (void)hipEventSynchronize(b);
    float ms = 0.0F;
    (void)hipEventElapsedTime(&ms, a, b);
    slot += static_cast<double>(ms);
  }
};

[[nodiscard]] constexpr bool SupportsExactSharedProjection(
    core::GgmlType type) noexcept {
  // These formats preserve scalar FP32 arithmetic while sharing weight loads.
  return type == core::GgmlType::kQ8_0 || type == core::GgmlType::kQ8_K ||
         detail::IsNativeWmmaQuant(type);
}

[[nodiscard]] std::size_t VerifyWeightBytes(core::GgmlType type,
                                            std::size_t elements) noexcept {
  if (elements == 0) {
    return 0;
  }
  switch (type) {
    case core::GgmlType::kF32:
      return elements * sizeof(float);
    case core::GgmlType::kBF16:
    case core::GgmlType::kF16:
      return elements * sizeof(std::uint16_t);
    case core::GgmlType::kQ4_0:
    case core::GgmlType::kQ4_0_ROCMFP4:
      return (elements / 32) * 18;
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
      return (elements / 32) * 17;
    case core::GgmlType::kQ5_0_ROCMFP5:
      return (elements / 32) * 21;
    case core::GgmlType::kQ8_0:
      return (elements / 32) * 34;
    default:
      return 0;
  }
}

// Rows of a check that read an FP4 weight together. More than eight come from
// several requests (or a long copied draft); reading the weights once for all
// of them is most of what such a pass saves. SUPERROC_VERIFY_WAVE_ROWS=8, 16 or
// 24 reads them once for every that many rows. Read once per process.
[[nodiscard]] std::size_t VerifyWaveRows() noexcept {
  static const std::size_t rows = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_VERIFY_WAVE_ROWS");
    const std::string_view value = e == nullptr ? "" : e;
    return value == "8"    ? std::size_t{8}
           : value == "16" ? std::size_t{16}
           : value == "24" ? std::size_t{24}
                           : std::size_t{32};
  }();
  return rows;
}

// Rows whose routed experts share one launch. Several requests checked together
// bring more than 8 rows; reading each distinct expert once for all of them
// is most of what a batch saves. SUPERROC_MOE_VERIFY_ROWS=8 keeps wider rounds
// on the launch that reads every row's experts for that row alone. Read once.
[[nodiscard]] std::size_t VerifyExpertRows() noexcept {
  static const std::size_t rows = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_MOE_VERIFY_ROWS");
    return e != nullptr && e[0] == '8' && e[1] == '\0' ? std::size_t{8}
                                                       : std::size_t{32};
  }();
  return rows;
}

[[nodiscard]] std::size_t VerifyTrafficBytes(
    const models::QwenTensorRef& tensor, std::size_t batch) noexcept {
  const std::size_t once = VerifyWeightBytes(tensor.type, tensor.num_elements);
  if (once == 0 || batch == 0) {
    return once;
  }
  if (IsDenseFp5(tensor.type)) {
    return once * ((batch + kDenseFp5Piece - 1) / kDenseFp5Piece);
  }
  if (SupportsExactSharedProjection(tensor.type) ||
      tensor.type == core::GgmlType::kBF16) {
    return once;
  }
  // The small-m FP4 path reads each weight tile once.
  if (IsRocmFp4(tensor.type) && batch >= 2 && batch <= VerifyWaveRows()) {
    return once;
  }
  return once * batch;
}

// Shared-vs-per-row switch for the integer path of more than eight rows. Read
// per call (only a pass of more than eight rows reaches it): the test toggles
// it mid-process to compare both forms bit for bit. One stderr line per
// process the first time it is seen on (the read stays per call; only the
// announcement is once).
[[nodiscard]] bool VerifyNoChunk() {
  const char* env = ::superroc::core::GetEnv("SUPERROC_VERIFY_NO_CHUNK");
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

// Whether one launch reads an FP4 weight for all `rows` rows of a pass.
[[nodiscard]] bool ReadsOnceForAllRows(std::size_t rows) {
  return rows >= 2 && rows <= VerifyWaveRows() &&
         (rows <= 8 || !VerifyNoChunk());
}

// Batch > VerifyWaveRows() as <= VerifyWaveRows()-row verify_m calls
// (bit-identical to the one-row arithmetic), with a single tail row via the
// per-row integer GEMV (likewise identical). False when any chunk refuses;
// the caller then runs the same fallback as for any refused integer launch.
bool TryLaunchChunkedVerifyM(core::GgmlType type, const void* weights,
                             const float* input, float* output,
                             std::size_t batch_size, std::size_t output_size,
                             std::size_t input_size, hipStream_t stream) {
  std::size_t row = 0;
  while (row < batch_size) {
    const std::size_t left = batch_size - row;
    if (left < 2) {
      return TryLaunchRocmFp4Gemv(type, weights, input + row * input_size,
                                  output + row * output_size, output_size,
                                  input_size, stream);
    }
    const auto m =
        static_cast<int>(std::min<std::size_t>(VerifyWaveRows(), left));
    if (superroc_fp4_gemv_verify_m(
            RocmFp4Qtype(type), weights, input + row * input_size,
            output + row * output_size, static_cast<int>(input_size),
            static_cast<int>(output_size), m, stream) != SUPERROC_FP4_OK) {
      return false;
    }
    row += static_cast<std::size_t>(m);
  }
  return true;
}

struct VerifyGroupMember {
  const models::QwenTensorRef* weight;
  float* output;
  std::size_t output_size;
};

// A check of more than kQwenVerifyRows rows multiplies as a prompt pass does,
// in half precision: one read of the weights serves 64 rows. `half_rows` is
// room for the converted input, null where every row keeps the arithmetic of a
// single step, as the vocabulary head does.
[[nodiscard]] bool HalfProducts(std::size_t batch_size,
                                const void* half_rows) noexcept {
  return half_rows != nullptr && batch_size > kQwenVerifyRows &&
         batch_size <= kQwenDenseVerifyRows;
}
bool TryLaunchHalfProducts(std::initializer_list<VerifyGroupMember> members,
                           const float* input, std::size_t batch_size,
                           std::size_t input_size, void* half_rows,
                           hipStream_t stream) {
  if (!HalfProducts(batch_size, half_rows) ||
      !std::ranges::all_of(members, [](const auto& member) {
        return HalfVerifyTypeSupported(member.weight->type);
      }))
    return false;
  LaunchFloatToFp16(input, half_rows, batch_size * input_size, stream);
  for (const auto& member : members) {
    LaunchBatchedQuantGEMMFp16(member.weight->type, member.weight->data,
                               half_rows, member.output, batch_size,
                               member.output_size, input_size, stream);
  }
  return true;
}

// The integer attempt for one FP4 tensor. Precondition:
// IsRocmFp4(weight.type) && RocmFp4ShapeOk(output_size, input_size). True
// when the integer launches were accepted; false on any refusal, in which
// case the caller runs the path decode would use. Never throws: under
// sq10-3 a refused scratch set is a normal event that means "fall back".
bool TryLaunchVerifyInteger(const models::QwenTensorRef& weight,
                            const float* input, float* output,
                            std::size_t batch_size, std::size_t output_size,
                            std::size_t input_size, hipStream_t stream,
                            void* half_rows = nullptr) {
  if (TryLaunchHalfProducts({{&weight, output, output_size}}, input, batch_size,
                            input_size, half_rows, stream))
    return true;
  // Intercept m = 2..VerifyWaveRows() first, including the LM head (n > 8192
  // takes the 2048-wide grid stride).
  if (ReadsOnceForAllRows(batch_size)) {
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
                   "VERIFY_M_FALLBACK rc=%d n=%zu k=%zu warm=%zu batch=%zu\n",
                   rc, output_size, input_size, RocmFp4WarmedK(), batch_size);
    }
  } else if (batch_size > VerifyWaveRows() && !VerifyNoChunk()) {
    if (TryLaunchChunkedVerifyM(weight.type, weight.data, input, output,
                                batch_size, output_size, input_size, stream)) {
      return true;
    }
    static int nwarn_chunk = 0;
    if (nwarn_chunk++ < 6) {
      std::fprintf(stderr,
                   "VERIFY_M_CHUNK_FALLBACK n=%zu k=%zu warm=%zu batch=%zu\n",
                   output_size, input_size, RocmFp4WarmedK(), batch_size);
    }
  }
  // Width 1, NO_CHUNK, or verify_m refused: the per-row integer GEMV,
  // exactly what decode's LaunchGEMV runs for this tensor.
  for (std::size_t row = 0; row < batch_size; ++row) {
    if (!TryLaunchRocmFp4Gemv(
            weight.type, weight.data, input + (row * input_size),
            output + (row * output_size), output_size, input_size, stream)) {
      return false;
    }
  }
  return true;
}

// Super Roc QVO: the members of a verify projection
// group read one input, but each superroc_fp4_gemv_verify_m call quantised it
// again (SSM group 4x, QKV 3x, dense FFN gate/up 2x per layer). The first
// member quantises; the rest reuse that Q8 copy (_xq), which is bit-identical.
// On any refusal the members rerun through TryLaunchVerifyInteger exactly as
// before (same short-circuit), so the outputs can only be today's.
// SUPERROC_VERIFY_Q8_REUSE=0 turns the reuse off for A/B runs.
bool VerifyQ8ReuseOn() {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_VERIFY_Q8_REUSE");
    return !(e != nullptr && e[0] == '0');
  }();
  return on;
}

// `coded`: the Q8 rows of `input` are already there, see MapRocmFp4Rows.
bool TryLaunchVerifyIntegerGroup(
    std::initializer_list<VerifyGroupMember> members, const float* input,
    std::size_t batch_size, std::size_t input_size, hipStream_t stream,
    bool coded = false, void* half_rows = nullptr) {
  if (TryLaunchHalfProducts(members, input, batch_size, input_size, half_rows,
                            stream))
    return true;
  if (VerifyQ8ReuseOn() && ReadsOnceForAllRows(batch_size)) {
    bool first = !coded;
    bool ok = true;
    for (const auto& member : members) {
      const auto launch =
          first ? superroc_fp4_gemv_verify_m : superroc_fp4_gemv_verify_m_xq;
      ok = launch(RocmFp4Qtype(member.weight->type), member.weight->data, input,
                  member.output, static_cast<int>(input_size),
                  static_cast<int>(member.output_size),
                  static_cast<int>(batch_size), stream) == SUPERROC_FP4_OK;
      first = false;
      if (!ok)
        break;
    }
    if (ok)
      return true;
  }
  for (const auto& member : members) {
    if (!TryLaunchVerifyInteger(*member.weight, input, member.output,
                                batch_size, member.output_size, input_size,
                                stream, half_rows)) {
      return false;
    }
  }
  return true;
}

// One member of a layer with a ROCmFP5 matrix: the 141 tensor takes the
// separate helper launch, a Q8_0 tensor one batched launch that reads it
// once for every check row, every other tensor the launches decode runs for
// one row (per-row LaunchGEMV), so every check row has decode's bits. No
// half, integer-group or shared-read path is taken here: those do not serve
// 141, and mixing them in for the other members would diverge from decode's
// per-row calls for the same layer.
void LaunchDenseFp5Member(const models::QwenTensorRef& weight,
                          const float* input, float* output,
                          std::size_t batch_size, std::size_t output_size,
                          std::size_t input_size, hipStream_t stream,
                          const char* role) {
  if (IsDenseFp5(weight.type)) {
    DenseFp5Rows(weight.data, input, output, batch_size, output_size,
                 input_size, stream, role);
    return;
  }
  if (weight.type == core::GgmlType::kQ8_0) {
    LaunchBatchedQuantGEMMFp32(weight.type, weight.data, input, output,
                               batch_size, output_size, input_size, stream);
    return;
  }
  for (std::size_t row = 0; row < batch_size; ++row) {
    LaunchGEMV(weight.data, weight.type, input + (row * input_size),
               output + (row * output_size), output_size, input_size, stream);
  }
}

void LaunchVerifyProjection(const models::QwenTensorRef& weight,
                            const float* input, float* output,
                            std::size_t batch_size, std::size_t output_size,
                            std::size_t input_size, hipStream_t stream,
                            bool integer_path, bool coded = false,
                            void* half_rows = nullptr) {
  // A ROCmFP5 tensor takes the separate helper launch; a layer with one
  // never reaches the joint launches below (the group wrappers route every
  // member of such a layer through LaunchDenseFp5Member instead).
  if (IsDenseFp5(weight.type)) {
    DenseFp5Rows(weight.data, input, output, batch_size, output_size,
                 input_size, stream, "verify projection");
    return;
  }
  // sq16: decode's fused kernels (LaunchFusedSSMInputProjections,
  // LaunchFusedQKVProjections) take the integer Q8 path only when EVERY
  // tensor in the fused group is FP4; otherwise every tensor in the group
  // takes the fp32 dot. A per-tensor choice cannot match both, so the
  // caller passes integer_path: true when decode would run this tensor
  // through the integer GEMV (all-FP4 fused groups and every per-tensor
  // LaunchGEMV), false when decode runs the fused fp32 dot. Anything else
  // changes accepted drafts' logits and flips greedy output (v1-LEAN
  // DIFF@218, layer-0 qkv 3e-2 on ~21).
  // A launch failure is retried on the path decode would use,
  // never thrown: under sq10-3 a refused scratch set is normal and means
  // "fall back". Fused-group members do not come here with integer_path
  // true; the group wrappers below keep the group atomic instead.
  if (IsRocmFp4(weight.type)) {
    if (integer_path && RocmFp4ShapeOk(output_size, input_size)) {
      if (coded &&
          superroc_fp4_gemv_verify_m_xq(
              RocmFp4Qtype(weight.type), weight.data, input, output,
              static_cast<int>(input_size), static_cast<int>(output_size),
              static_cast<int>(batch_size), stream) == SUPERROC_FP4_OK) {
        return;
      }
      if (TryLaunchVerifyInteger(weight, input, output, batch_size, output_size,
                                 input_size, stream, half_rows)) {
        return;
      }
      // Runtime refusal: decode's own per-tensor call, per row. It declines
      // the intercept on the same refusal and serves its fallback, so this
      // is bit-identical by construction to decode under the same refusal.
      for (std::size_t row = 0; row < batch_size; ++row) {
        LaunchGEMV(weight.data, weight.type, input + (row * input_size),
                   output + (row * output_size), output_size, input_size,
                   stream);
      }
      return;
    }
    if (integer_path) {
      // Static shape fallback (!ShapeOk): decode's LaunchGEMV declines the
      // intercept on the same condition and serves the same fallback.
      for (std::size_t row = 0; row < batch_size; ++row) {
        LaunchGEMV(weight.data, weight.type, input + (row * input_size),
                   output + (row * output_size), output_size, input_size,
                   stream);
      }
      return;
    }
    // Mixed fused group: decode runs the fp32 dot. Types 100/101 are
    // IsNativeWmmaQuant, so the branch below is the FP32 K-quant GEMM, which
    // preserves the fused dot's arithmetic.
  }

  if (SupportsExactSharedProjection(weight.type)) {
    if (TryLaunchHalfProducts({{&weight, output, output_size}}, input,
                              batch_size, input_size, half_rows, stream))
      return;
    LaunchBatchedQuantGEMMFp32(weight.type, weight.data, input, output,
                               batch_size, output_size, input_size, stream);
    return;
  }
  if (weight.type == core::GgmlType::kBF16) {
    LaunchExactBf16GEMMFp32SmallBatch(weight.data, input, output, batch_size,
                                      output_size, input_size, stream);
    return;
  }

  for (std::size_t row = 0; row < batch_size; ++row) {
    LaunchGEMV(weight.data, weight.type, input + (row * input_size),
               output + (row * output_size), output_size, input_size, stream);
  }
}

// Flint: LaunchVerifyProjection of an attention matrix; ROCmFP5 takes its own
// launch.
void LaunchFlintAttnProjection(const models::QwenTensorRef& weight,
                               const float* input, float* output,
                               std::size_t batch_size, std::size_t output_size,
                               std::size_t input_size, hipStream_t stream,
                               bool integer_path, const char* role) {
  if (IsFlintFp5(weight.type)) {
    FlintFp5Rows(weight.data, input, output, batch_size, output_size,
                 input_size, stream, role);
    return;
  }
  LaunchVerifyProjection(weight, input, output, batch_size, output_size,
                         input_size, stream, integer_path);
}

// `coded`: the Q8 rows of the normed input are already there. With
// `down_coded` the activation may write the Q8 rows its down projection reads,
// and says so there.
void LaunchFfnActivation(const models::QwenLayerWeights& layer,
                         const QwenGpuScratchView& scratch,
                         std::size_t batch_size, std::size_t intermediate_size,
                         std::size_t hidden_size, hipStream_t stream,
                         bool coded = false, bool* down_coded = nullptr,
                         void* half_rows = nullptr) {
  const auto& gate = layer.ffn_gate;
  const auto& up = layer.ffn_up;
  if (IsDenseFp5(gate.type) || IsDenseFp5(up.type) ||
      IsDenseFp5(layer.ffn_down.type)) {
    // Decode runs such a layer one projection at a time. Gate and up share
    // one input coding when both are ROCmFP5. The down leg runs after this,
    // through the ROCmFP5 branch of LaunchVerifyProjection.
    if (IsDenseFp5(gate.type) && IsDenseFp5(up.type)) {
      DenseFp5Pair(gate.data, scratch.ffn.gate.data(), "ffn_gate", up.data,
                   scratch.ffn.up.data(), "ffn_up",
                   scratch.decode.normed.data(), batch_size, intermediate_size,
                   hidden_size, stream);
    } else {
      LaunchDenseFp5Member(gate, scratch.decode.normed.data(),
                           scratch.ffn.gate.data(), batch_size,
                           intermediate_size, hidden_size, stream, "ffn_gate");
      LaunchDenseFp5Member(up, scratch.decode.normed.data(),
                           scratch.ffn.up.data(), batch_size, intermediate_size,
                           hidden_size, stream, "ffn_up");
    }
    LaunchBatchedSwiGLUActivation(scratch.ffn.gate.data(),
                                  scratch.ffn.up.data(),
                                  scratch.ffn.activation.data(), nullptr,
                                  batch_size * intermediate_size, stream);
    return;
  }
  // Decode runs gate/up through the fused SwiGLU GEMV,
  // which takes the integer path only when both are FP4 with an acceptable
  // shape and ready scratch (swiglu.hip). Mirror it atomically: both
  // integer, or decode's literal fused call per row (which declines exactly
  // as decode would). A partial integer pair would diverge from decode's
  // all-fp32 fused dot.
  if (IsRocmFp4(gate.type) && IsRocmFp4(up.type)) {
    if (RocmFp4ShapeOk(intermediate_size, hidden_size) &&
        RocmFp4SwigluScratchReady(intermediate_size, stream) &&
        TryLaunchVerifyIntegerGroup(
            {{&gate, scratch.ffn.gate.data(), intermediate_size},
             {&up, scratch.ffn.up.data(), intermediate_size}},
            scratch.decode.normed.data(), batch_size, hidden_size, stream,
            coded, half_rows)) {
      if (down_coded != nullptr) {
        const auto rows = MapRocmFp4Rows(scratch.ffn.activation.data(),
                                         intermediate_size, batch_size, stream);
        if (rows.codes != nullptr) {
          LaunchSwiGLUWithCodes(scratch.ffn.gate.data(), scratch.ffn.up.data(),
                                scratch.ffn.activation.data(), rows.codes,
                                rows.scales, batch_size * intermediate_size,
                                stream);
          *down_coded = true;
          return;
        }
      }
      LaunchBatchedSwiGLUActivation(scratch.ffn.gate.data(),
                                    scratch.ffn.up.data(),
                                    scratch.ffn.activation.data(), nullptr,
                                    batch_size * intermediate_size, stream);
      return;
    }
    for (std::size_t row = 0; row < batch_size; ++row) {
      LaunchFusedSwiGLUGEMV(
          gate.data, gate.type, up.data, up.type,
          scratch.decode.normed.data() + row * hidden_size,
          scratch.ffn.activation.data() + row * intermediate_size,
          intermediate_size, hidden_size, stream);
    }
    return;
  }
  const bool packed_format = gate.type == core::GgmlType::kQ4_K ||
                             gate.type == core::GgmlType::kQ5_K ||
                             gate.type == core::GgmlType::kQ6_K ||
                             gate.type == core::GgmlType::kIQ4_XS ||
                             gate.type == core::GgmlType::kQ8_0;
  if (batch_size >= 2 && !HalfProducts(batch_size, half_rows) &&
      intermediate_size == 17408 && hidden_size == 5120 && packed_format &&
      gate.type == up.type &&
      gate.num_elements == intermediate_size * hidden_size &&
      up.num_elements == gate.num_elements) {
    const std::size_t matrix_bytes = gate.EncodedSizeBytes();
    const std::size_t packed_elements = 2 * batch_size * intermediate_size;
    if (gate.available_bytes >= 2 * matrix_bytes &&
        static_cast<const std::byte*>(gate.data) + matrix_bytes == up.data) {
      if (TryLaunchPackedQuantSwiGLUFp32(
              gate.type, gate.data, scratch.decode.normed.data(),
              scratch.ffn.activation.data(), batch_size, intermediate_size,
              hidden_size, stream))
        return;
      if (scratch.decode.weight_bf16.size_bytes() >=
          packed_elements * sizeof(float)) {
        // Adjacent GGUF tensors form one matrix with twice as many output rows.
        // Exact projections do not need dequantization scratch; reuse it until
        // SwiGLU has consumed the packed gate/up rows on this stream.
        auto* const packed =
            reinterpret_cast<float*>(scratch.decode.weight_bf16.data());
        LaunchVerifyProjection(gate, scratch.decode.normed.data(), packed,
                               batch_size, 2 * intermediate_size, hidden_size,
                               stream, true, false, half_rows);
        LaunchPackedSwiGLUActivation(packed, scratch.ffn.activation.data(),
                                     batch_size, intermediate_size, stream);
        return;
      }
    }
  }
  // Both-FP4 returned above, so at most one member is FP4 here; decode's
  // fused kernel serves fp32 unless both are FP4, so no member may take
  // integer (for non-FP4 the flag is a no-op, as before).
  LaunchVerifyProjection(gate, scratch.decode.normed.data(),
                         scratch.ffn.gate.data(), batch_size, intermediate_size,
                         hidden_size, stream, false, false, half_rows);
  LaunchVerifyProjection(up, scratch.decode.normed.data(),
                         scratch.ffn.up.data(), batch_size, intermediate_size,
                         hidden_size, stream, false, false, half_rows);
  LaunchBatchedSwiGLUActivation(scratch.ffn.gate.data(), scratch.ffn.up.data(),
                                scratch.ffn.activation.data(), nullptr,
                                batch_size * intermediate_size, stream);
}

// KAT-MTP: verification FFN. A qwen35moe layer keeps its dense ffn_gate/up/down
// projections empty and routes through the experts instead, so the dense SwiGLU
// above would read an empty weight and fault the GPU. This runs EXACTLY the
// decode_step.cpp per-token MoE math once per verification row (QVB batches
// the route, the shared-expert gate and the combine across rows without
// changing a bit), so row 0's logits are bit-identical to what a plain
// single-row Step would produce -- anything else flips greedy output on a
// near-tie. `normed` is the post-ffn-norm
// hidden, `out` the FFN result.
void LaunchVerifyFfn(const models::QwenLayerWeights& layer,
                     const core::ModelConfig& config, const float* normed,
                     float* out, float* moe_logits, int* moe_ids,
                     float* moe_weights, float* moe_sig, int* moe_zero_ids,
                     float* moe_y, float* moe_shexp_y, std::size_t batch_size,
                     std::size_t hidden_size, hipStream_t stream,
                     float* moe_gate_e = nullptr, float* moe_slot_y = nullptr,
                     float* moe_shexp_h = nullptr,
                     superroc_fp4_moe_round* round = nullptr) {
  const int moe_expert = static_cast<int>(config.expert_count);
  const int moe_used = static_cast<int>(config.expert_used_count);
  const int moe_ff = static_cast<int>(config.expert_feed_forward_length);
  const int moe_ffs =
      static_cast<int>(config.expert_shared_feed_forward_length);
  const int moe_hidden = static_cast<int>(hidden_size);
  const int gate_type = static_cast<int>(layer.ffn_gate_exps.type);
  const int shexp_type = static_cast<int>(layer.ffn_gate_shexp.type);
  // The route and the shared-expert gate for up to 4 rows per launch
  // pair (the router read once per chunk), the experts per row as before,
  // one combine for all rows. Every row's outputs are bit-identical to the
  // former per-row sequence, so row 0 still matches a plain Step.
  for (std::size_t r0 = 0; r0 < batch_size; r0 += 4) {
    const int rows =
        static_cast<int>(std::min<std::size_t>(4, batch_size - r0));
    if (LaunchQwenMoeRouteRows(
            normed + r0 * hidden_size,
            static_cast<const float*>(layer.ffn_gate_inp.data), moe_hidden,
            moe_expert, rows, moe_used,
            moe_logits + r0 * static_cast<std::size_t>(moe_expert),
            moe_ids + r0 * static_cast<std::size_t>(moe_used),
            moe_weights + r0 * static_cast<std::size_t>(moe_used),
            static_cast<const float*>(layer.ffn_gate_inp_shexp.data),
            moe_sig + r0, stream,
            static_cast<int>(config.ExpertsInFile())) != 0) {
      throw std::runtime_error("qwen35moe verify route launch failed");
    }
  }
  if (layer.moe_kquant) {
    // K-quant verify path. Gated in <=8-row chunks (the entry
    // point's row limit), down in one call, shexp per row via dense Q8_0
    // GEMV, weighted combine in LaunchQwenMoeCombineSlots.
    if (moe_gate_e == nullptr || moe_slot_y == nullptr ||
        moe_shexp_h == nullptr) {
      throw std::runtime_error("qwen35moe verify K-quant scratch missing");
    }
    if (batch_size > 512) {
      throw std::runtime_error("qwen35moe verify batch exceeds K-quant R");
    }
    const int b = static_cast<int>(batch_size);
    for (std::size_t r0 = 0; r0 < batch_size; r0 += 8) {
      const int r = static_cast<int>(std::min<std::size_t>(8, batch_size - r0));
      if (qfn_mmq_moe_gated_vec(
              gate_type, layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
              normed + r0 * hidden_size,
              moe_ids + r0 * static_cast<std::size_t>(moe_used),
              moe_gate_e + r0 * static_cast<std::size_t>(moe_used) * moe_ff,
              moe_ff, moe_hidden, r, moe_expert, moe_used, stream) != 0) {
        throw std::runtime_error("qwen35moe verify experts failed");
      }
    }
    if (qfn_mmq_moe_vec(static_cast<int>(layer.ffn_down_exps.type),
                        layer.ffn_down_exps.data, moe_gate_e, moe_ids,
                        moe_slot_y, moe_hidden, moe_ff, b * moe_used,
                        moe_expert, 1, stream) != 0) {
      throw std::runtime_error("qwen35moe verify experts failed");
    }
    for (std::size_t row = 0; row < batch_size; ++row) {
      LaunchFusedSwiGLUGEMV(
          layer.ffn_gate_shexp.data, layer.ffn_gate_shexp.type,
          layer.ffn_up_shexp.data, layer.ffn_up_shexp.type,
          normed + row * hidden_size,
          moe_shexp_h + row * static_cast<std::size_t>(moe_ffs),
          static_cast<std::size_t>(moe_ffs),
          static_cast<std::size_t>(moe_hidden), stream);
      LaunchGEMV(layer.ffn_down_shexp.data, layer.ffn_down_shexp.type,
                 moe_shexp_h + row * static_cast<std::size_t>(moe_ffs),
                 moe_shexp_y + row * hidden_size,
                 static_cast<std::size_t>(moe_hidden),
                 static_cast<std::size_t>(moe_ffs), stream);
    }
    if (LaunchQwenMoeCombineSlots(moe_slot_y, moe_weights, moe_shexp_y, moe_sig,
                                  moe_used, moe_hidden, b, out, stream) != 0) {
      throw std::runtime_error("qwen35moe verify combine failed");
    }
    return;
  }
  // Routed and shared experts in one launch per stage, each weight row read
  // once; writes `out` directly, the combine included. Bit-identical to the
  // paths below.
  static const bool all_on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_MOE_VERIFY_ALL");
    return e == nullptr || e[0] != '0';
  }();
  if (all_on && batch_size >= 2 && batch_size <= VerifyExpertRows() &&
      gate_type == shexp_type &&
      superroc_fp4_expert_ffn_dev_batch_all(
          gate_type, layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
          layer.ffn_down_exps.data, layer.ffn_gate_shexp.data,
          layer.ffn_up_shexp.data, layer.ffn_down_shexp.data, normed, moe_ids,
          moe_weights, moe_sig, static_cast<int>(batch_size), moe_used,
          moe_expert, moe_hidden, moe_ff, moe_ffs, 0.0F, out, stream,
          round) == SUPERROC_FP4_OK) {
    return;
  }
  // moebatch: every row of this layer in one launch per stage. Bit-identical to
  // the loop below, which stays as the fallback (a refused batch has queued
  // nothing that is read).
  static const bool batch_on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_MOE_VERIFY_BATCH");
    return e == nullptr || e[0] != '0';
  }();
  bool experts_done = false;
  if (batch_on && batch_size > 1) {
    experts_done =
        superroc_fp4_expert_ffn_dev_batch(
            gate_type, layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
            layer.ffn_down_exps.data, normed, moe_ids, moe_weights,
            static_cast<int>(batch_size), moe_used, moe_expert, moe_hidden,
            moe_ff, 0.0F, moe_y, stream, 1) == SUPERROC_FP4_OK &&
        superroc_fp4_expert_ffn_dev_batch(
            shexp_type, layer.ffn_gate_shexp.data, layer.ffn_up_shexp.data,
            layer.ffn_down_shexp.data, normed, moe_zero_ids, moe_sig,
            static_cast<int>(batch_size), 1, 1, moe_hidden, moe_ffs, 0.0F,
            moe_shexp_y, stream, 0) == SUPERROC_FP4_OK;
  }
  for (std::size_t row = 0; !experts_done && row < batch_size; ++row) {
    const float* const x = normed + row * hidden_size;
    int* const ids = moe_ids + row * static_cast<std::size_t>(moe_used);
    float* const wts = moe_weights + row * static_cast<std::size_t>(moe_used);
    float* const sig = moe_sig + row;
    int* const zero = moe_zero_ids + row;
    float* const y = moe_y + row * hidden_size;
    float* const sy = moe_shexp_y + row * hidden_size;
    if (superroc_fp4_expert_ffn_dev(
            gate_type, layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
            layer.ffn_down_exps.data, x, ids, wts, moe_used, moe_expert,
            moe_hidden, moe_ff, 0.0F, y, stream) != SUPERROC_FP4_OK) {
      throw std::runtime_error("qwen35moe verify experts failed");
    }
    // Reuses the routed call's Q8 copy of this row's x (same stream).
    if (superroc_fp4_expert_ffn_dev_xq(
            shexp_type, layer.ffn_gate_shexp.data, layer.ffn_up_shexp.data,
            layer.ffn_down_shexp.data, x, zero, sig, 1, 1, moe_hidden, moe_ffs,
            0.0F, sy, stream) != SUPERROC_FP4_OK) {
      throw std::runtime_error("qwen35moe verify shared expert failed");
    }
  }
  if (LaunchQwenMoeCombine(moe_y, moe_shexp_y, moe_hidden,
                           static_cast<int>(batch_size), out, stream) != 0) {
    throw std::runtime_error("qwen35moe verify combine failed");
  }
}

// Weight bytes one expert stage reads for `ids` (batch * used routed ids):
// superroc_fp4_expert_ffn_dev_batch_all reads a routed expert once for every
// four slots that name it and the shared expert once per four rows of its gate
// and up, once for its down. For the stage profile, which drains the stream.
[[nodiscard]] std::size_t VerifyExpertBytes(
    const models::QwenLayerWeights& layer, const core::ModelConfig& config,
    const int* ids, std::size_t batch, hipStream_t stream) {
  const std::size_t experts = config.expert_count;
  std::vector<int> host(batch * config.expert_used_count);
  HIP_CHECK(hipMemcpyAsync(host.data(), ids, host.size() * sizeof(int),
                           hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  std::vector<std::size_t> uses(experts, 0);
  for (const int id : host) {
    if (id >= 0 && static_cast<std::size_t>(id) < experts) {
      ++uses[static_cast<std::size_t>(id)];
    }
  }
  std::size_t reads = 0;
  for (const std::size_t count : uses) {
    reads += (count + 3) / 4;
  }
  const auto bytes = [](const models::QwenTensorRef& tensor) {
    return VerifyWeightBytes(tensor.type, tensor.num_elements);
  };
  const std::size_t routed =
      (bytes(layer.ffn_gate_exps) + bytes(layer.ffn_up_exps) +
       bytes(layer.ffn_down_exps)) /
      std::max<std::size_t>(experts, 1);
  return reads * routed +
         ((batch + 3) / 4) *
             (bytes(layer.ffn_gate_shexp) + bytes(layer.ffn_up_shexp)) +
         bytes(layer.ffn_down_shexp);
}

struct SsmControls {
  const float* alpha;
  const float* beta;
  std::size_t row_stride;
};

SsmControls LaunchSsmControls(const models::QwenLayerWeights& layer,
                              const QwenGpuScratchView& scratch,
                              std::size_t batch_size,
                              std::size_t time_step_rank,
                              std::size_t hidden_size, hipStream_t stream,
                              bool integer_path, void* half_rows = nullptr) {
  const auto& alpha = layer.ssm_alpha;
  const auto& beta = layer.ssm_beta;
  if (time_step_rank == 48 && hidden_size == 5120 &&
      alpha.type == core::GgmlType::kQ8_0 && beta.type == alpha.type &&
      alpha.num_elements == time_step_rank * hidden_size &&
      beta.num_elements == alpha.num_elements) {
    const std::size_t matrix_bytes = alpha.EncodedSizeBytes();
    const std::size_t row_stride = 2 * time_step_rank;
    if (alpha.available_bytes >= 2 * matrix_bytes &&
        static_cast<const std::byte*>(alpha.data) + matrix_bytes == beta.data &&
        scratch.decode.weight_bf16.size_bytes() >=
            batch_size * row_stride * sizeof(float)) {
      // Adjacent control matrices share one launch. Recurrence already accepts
      // a row stride, so it can consume the interleaved output directly.
      auto* const packed =
          reinterpret_cast<float*>(scratch.decode.weight_bf16.data());
      LaunchVerifyProjection(alpha, scratch.decode.normed.data(), packed,
                             batch_size, row_stride, hidden_size, stream,
                             integer_path, false, half_rows);
      return {packed, packed + time_step_rank, row_stride};
    }
  }
  if (alpha.type == core::GgmlType::kF32 && beta.type == alpha.type) {
    LaunchSsmControlRows(alpha.data, alpha.type, beta.data, beta.type,
                         scratch.decode.normed.data(), scratch.ssm.alpha.data(),
                         scratch.ssm.beta.data(), batch_size, hidden_size,
                         time_step_rank, stream);
    return {scratch.ssm.alpha.data(), scratch.ssm.beta.data(), time_step_rank};
  }
  LaunchVerifyProjection(alpha, scratch.decode.normed.data(),
                         scratch.ssm.alpha.data(), batch_size, time_step_rank,
                         hidden_size, stream, integer_path, false, half_rows);
  LaunchVerifyProjection(beta, scratch.decode.normed.data(),
                         scratch.ssm.beta.data(), batch_size, time_step_rank,
                         hidden_size, stream, integer_path, false, half_rows);
  return {scratch.ssm.alpha.data(), scratch.ssm.beta.data(), time_step_rank};
}

// sq16: decode's integer-path conditions, mirrored from
// LaunchFusedSSMInputProjections / LaunchFusedQKVProjections (the type and
// shape checks; slot-launch success is decode's own run-time decision).
[[nodiscard]] bool DecodeSsmIntegerPath(const models::QwenLayerWeights& layer,
                                        std::size_t ssm_qkv_size,
                                        std::size_t ssm_inner_size,
                                        std::size_t time_step_rank,
                                        std::size_t hidden_size) {
  return IsRocmFp4(layer.attn_qkv.type) && IsRocmFp4(layer.attn_gate.type) &&
         IsRocmFp4(layer.ssm_alpha.type) && IsRocmFp4(layer.ssm_beta.type) &&
         RocmFp4ShapeOk(ssm_qkv_size, hidden_size) &&
         RocmFp4ShapeOk(ssm_inner_size, hidden_size) &&
         RocmFp4ShapeOk(time_step_rank, hidden_size);
}

[[nodiscard]] bool DecodeQkvIntegerPath(const models::QwenLayerWeights& layer,
                                        std::size_t q_projection_size,
                                        std::size_t kv_size,
                                        std::size_t hidden_size) {
  return IsRocmFp4(layer.attn_q.type) && IsRocmFp4(layer.attn_k.type) &&
         IsRocmFp4(layer.attn_v.type) &&
         RocmFp4ShapeOk(q_projection_size, hidden_size) &&
         RocmFp4ShapeOk(kv_size, hidden_size);
}

// Decode's per-tensor integer condition (LaunchGEMV in
// gemv.hip, reached via QuantGemm for attn_output and directly for ssm_out,
// ffn_down and the head): FP4 with an acceptable shape. The launch itself
// may still refuse; LaunchVerifyProjection retries that on decode's path.
[[nodiscard]] bool DecodeSingleIntegerPath(const models::QwenTensorRef& weight,
                                           std::size_t n, std::size_t k) {
  return IsRocmFp4(weight.type) && RocmFp4ShapeOk(n, k);
}

// Group-atomic integer attempt for a decode-fused QKV group: every member
// integer, or decode's literal fused call per row (which falls back exactly
// as decode would). A partial integer group would diverge from decode's
// all-fp32 fused dot, so the members never fall back one by one.
void LaunchVerifyQkvGroup(const models::QwenLayerWeights& layer,
                          const float* input, float* q_out, float* k_out,
                          float* v_out, std::size_t batch_size,
                          std::size_t q_projection_size, std::size_t kv_size,
                          std::size_t hidden_size, hipStream_t stream,
                          bool integer_path, bool coded = false,
                          void* half_rows = nullptr) {
  if (IsDenseFp5(layer.attn_q.type) || IsDenseFp5(layer.attn_k.type) ||
      IsDenseFp5(layer.attn_v.type)) {
    // Decode runs such a layer one projection at a time. The 141 members
    // share one input coding; any other member takes the same launch decode
    // runs for one row.
    const bool q5 = IsDenseFp5(layer.attn_q.type);
    const bool k5 = IsDenseFp5(layer.attn_k.type);
    const bool v5 = IsDenseFp5(layer.attn_v.type);
    if (q5 && k5 && v5) {
      DenseFp5Group({{layer.attn_q.data, q_out, q_projection_size, "attn_q"},
                     {layer.attn_k.data, k_out, kv_size, "attn_k"},
                     {layer.attn_v.data, v_out, kv_size, "attn_v"}},
                    input, batch_size, hidden_size, stream);
      return;
    }
    if (q5 && k5) {
      DenseFp5Group({{layer.attn_q.data, q_out, q_projection_size, "attn_q"},
                     {layer.attn_k.data, k_out, kv_size, "attn_k"}},
                    input, batch_size, hidden_size, stream);
    } else if (q5 && v5) {
      DenseFp5Group({{layer.attn_q.data, q_out, q_projection_size, "attn_q"},
                     {layer.attn_v.data, v_out, kv_size, "attn_v"}},
                    input, batch_size, hidden_size, stream);
    } else if (k5 && v5) {
      DenseFp5Group({{layer.attn_k.data, k_out, kv_size, "attn_k"},
                     {layer.attn_v.data, v_out, kv_size, "attn_v"}},
                    input, batch_size, hidden_size, stream);
    }
    // A 141 member the group above already ran is skipped; any other member
    // takes the same launch decode runs for one row.
    if (!(q5 && (k5 || v5))) {
      LaunchDenseFp5Member(layer.attn_q, input, q_out, batch_size,
                           q_projection_size, hidden_size, stream, "attn_q");
    }
    if (!(k5 && (q5 || v5))) {
      LaunchDenseFp5Member(layer.attn_k, input, k_out, batch_size, kv_size,
                           hidden_size, stream, "attn_k");
    }
    if (!(v5 && (q5 || k5))) {
      LaunchDenseFp5Member(layer.attn_v, input, v_out, batch_size, kv_size,
                           hidden_size, stream, "attn_v");
    }
    return;
  }
  if (integer_path &&
      TryLaunchVerifyIntegerGroup({{&layer.attn_q, q_out, q_projection_size},
                                   {&layer.attn_k, k_out, kv_size},
                                   {&layer.attn_v, v_out, kv_size}},
                                  input, batch_size, hidden_size, stream, coded,
                                  half_rows)) {
    return;
  }
  if (!integer_path) {
    LaunchVerifyProjection(layer.attn_q, input, q_out, batch_size,
                           q_projection_size, hidden_size, stream, false, false,
                           half_rows);
    LaunchVerifyProjection(layer.attn_k, input, k_out, batch_size, kv_size,
                           hidden_size, stream, false, false, half_rows);
    LaunchVerifyProjection(layer.attn_v, input, v_out, batch_size, kv_size,
                           hidden_size, stream, false, false, half_rows);
    return;
  }
  for (std::size_t row = 0; row < batch_size; ++row) {
    LaunchFusedQKVProjections(
        layer.attn_q.data, layer.attn_q.type, layer.attn_k.data,
        layer.attn_k.type, layer.attn_v.data, layer.attn_v.type,
        input + row * hidden_size, q_out + row * q_projection_size,
        k_out + row * kv_size, v_out + row * kv_size, q_projection_size,
        kv_size, hidden_size, stream);
  }
}

// Same atomicity for a decode-fused SSM group. The packed control layout
// needs Q8_0 alpha/beta, which contradicts an all-FP4 integer group, so it
// only exists on the shared (!integer_path) side, inside LaunchSsmControls.
SsmControls LaunchVerifySsmGroup(
    const models::QwenLayerWeights& layer, const QwenGpuScratchView& scratch,
    std::size_t batch_size, std::size_t ssm_qkv_size,
    std::size_t ssm_inner_size, std::size_t time_step_rank,
    std::size_t hidden_size, hipStream_t stream, bool integer_path,
    bool coded = false, void* half_rows = nullptr) {
  const float* input = scratch.decode.normed.data();
  if (IsDenseFp5(layer.attn_qkv.type) || IsDenseFp5(layer.attn_gate.type)) {
    // Decode runs such a layer one projection at a time; the controls keep
    // the no-integer path below. Both 141 share one input coding.
    if (IsDenseFp5(layer.attn_qkv.type) && IsDenseFp5(layer.attn_gate.type)) {
      DenseFp5Group({{layer.attn_qkv.data, scratch.ssm.qkv.data(), ssm_qkv_size,
                      "attn_qkv"},
                     {layer.attn_gate.data, scratch.ssm.gate.data(),
                      ssm_inner_size, "attn_gate"}},
                    input, batch_size, hidden_size, stream);
    } else {
      LaunchDenseFp5Member(layer.attn_qkv, input, scratch.ssm.qkv.data(),
                           batch_size, ssm_qkv_size, hidden_size, stream,
                           "attn_qkv");
      LaunchDenseFp5Member(layer.attn_gate, input, scratch.ssm.gate.data(),
                           batch_size, ssm_inner_size, hidden_size, stream,
                           "attn_gate");
    }
    return LaunchSsmControls(layer, scratch, batch_size, time_step_rank,
                             hidden_size, stream, false, half_rows);
  }
  if (integer_path &&
      TryLaunchVerifyIntegerGroup(
          {{&layer.attn_qkv, scratch.ssm.qkv.data(), ssm_qkv_size},
           {&layer.attn_gate, scratch.ssm.gate.data(), ssm_inner_size},
           {&layer.ssm_alpha, scratch.ssm.alpha.data(), time_step_rank},
           {&layer.ssm_beta, scratch.ssm.beta.data(), time_step_rank}},
          input, batch_size, hidden_size, stream, coded, half_rows)) {
    return {scratch.ssm.alpha.data(), scratch.ssm.beta.data(), time_step_rank};
  }
  if (!integer_path) {
    LaunchVerifyProjection(layer.attn_qkv, input, scratch.ssm.qkv.data(),
                           batch_size, ssm_qkv_size, hidden_size, stream, false,
                           false, half_rows);
    LaunchVerifyProjection(layer.attn_gate, input, scratch.ssm.gate.data(),
                           batch_size, ssm_inner_size, hidden_size, stream,
                           false, false, half_rows);
    return LaunchSsmControls(layer, scratch, batch_size, time_step_rank,
                             hidden_size, stream, false, half_rows);
  }
  for (std::size_t row = 0; row < batch_size; ++row) {
    LaunchFusedSSMInputProjections(
        layer.attn_qkv.data, layer.attn_qkv.type, layer.attn_gate.data,
        layer.attn_gate.type, layer.ssm_alpha.data, layer.ssm_alpha.type,
        layer.ssm_beta.data, layer.ssm_beta.type, input + row * hidden_size,
        scratch.ssm.qkv.data() + row * ssm_qkv_size,
        scratch.ssm.gate.data() + row * ssm_inner_size,
        scratch.ssm.alpha.data() + row * time_step_rank,
        scratch.ssm.beta.data() + row * time_step_rank, hidden_size,
        ssm_qkv_size, ssm_inner_size, time_step_rank, stream);
  }
  return {scratch.ssm.alpha.data(), scratch.ssm.beta.data(), time_step_rank};
}

}  // namespace

void LaunchSharedRowsGEMV(const void* A, core::GgmlType a_type, const float* x,
                          float* y, std::size_t rows, std::size_t M,
                          std::size_t K, hipStream_t stream) {
  if (a_type == core::GgmlType::kQ4_0 &&
      TryLaunchQ4_0RowsGemv(A, x, y, rows, M, K, stream)) {
    return;
  }
  models::QwenTensorRef weight;
  weight.data = A;
  weight.type = a_type;
  weight.num_elements = M * K;
  LaunchVerifyProjection(weight, x, y, rows, M, K, stream, true);
}

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardTokenBatch(
    std::span<const QwenGpuBatchItem> items) {
  for (const auto& item : items)
    if (item.executor)
      item.executor->CheckReset();
  if (items.size() < 2 || items.size() > kMaxDecodeBatch) {
    throw std::invalid_argument(
        "Qwen GPU decode batch requires two to eight sessions");
  }

  QwenGpuExecutor* coordinator = items.front().executor;
  if (coordinator == nullptr) {
    throw std::invalid_argument(
        "Qwen GPU decode batch contains a null session");
  }
  const auto& batch_config = coordinator->weights_.config;
  if (!batch_config.HasBatchedDecodePath() && !batch_config.attention_only) {
    // The kernels below would read state these models do not have: a page
    // fault, which resets the GPU under every other program.
    throw std::invalid_argument(
        "this model has no batched step of the Qwen kind");
  }
  if (coordinator->weights_.config.attention_only) {
    // One token per session through the cross-session verification rows
    // pass, then leave every session exactly as a serial decode step
    // would: its logits in its decode scratch and its argmax in
    // sampled_token (the rows pass already left each session's hidden
    // row and verification logits in place).
    std::array<tokenization::TokenId, kMaxDecodeBatch> tokens{};
    std::array<QwenGpuVerificationItem, kMaxDecodeBatch> verify_items{};
    for (std::size_t index = 0; index < items.size(); ++index) {
      tokens[index] = items[index].token_id;
      verify_items[index] = {
          items[index].executor,
          std::span<const tokenization::TokenId>(&tokens[index], 1),
          items[index].position, false};
    }
    auto predictions = ForwardGlimmerVerificationBatch(
        std::span(verify_items).first(items.size()));
    if (predictions.size() != items.size()) {
      throw std::runtime_error(
          "glimmer decode batch returned an invalid frontier count");
    }
    const std::size_t vocab_size = coordinator->weights_.config.vocab_size;
    auto& arena = coordinator->arena_;
    const auto staging = arena.GetScratchView(items.size());
    for (std::size_t index = 0; index < items.size(); ++index) {
      if (predictions[index].size() != 1) {
        throw std::runtime_error(
            "glimmer decode batch returned an invalid frontier count");
      }
      auto row_scratch = items[index].executor->arena_.GetScratchView();
      HIP_CHECK(hipMemcpyAsync(row_scratch.decode.logits.data(),
                               items[index].executor->d_verification_logits_,
                               vocab_size * sizeof(float),
                               hipMemcpyDeviceToDevice, arena.stream));
      HIP_CHECK(hipMemcpyAsync(row_scratch.decode.sampled_token.data(),
                               staging.decode.prompt_tokens.data() + index,
                               sizeof(std::uint32_t), hipMemcpyDeviceToDevice,
                               arena.stream));
    }
    HIP_CHECK(hipStreamSynchronize(arena.stream));
    std::vector<tokenization::TokenId> frontiers;
    frontiers.reserve(items.size());
    for (const auto& item_predictions : predictions) {
      frontiers.push_back(item_predictions.front());
    }
    return frontiers;
  }
  const auto* shared_model = coordinator->model_.get();
  const std::uint64_t shared_policy = coordinator->policy_.Fingerprint();
  for (std::size_t index = 0; index < items.size(); ++index) {
    QwenGpuExecutor* executor = items[index].executor;
    if (executor == nullptr || executor->model_.get() != shared_model ||
        executor->policy_.Fingerprint() != shared_policy) {
      throw std::invalid_argument(
          "Qwen GPU decode batch sessions are not execution-compatible");
    }
    if (items[index].position >= executor->arena_.GetMaxContext()) {
      throw std::length_error(
          "token position exceeds a batched Qwen session context");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (items[previous].executor == executor) {
        throw std::invalid_argument(
            "Qwen GPU decode batch contains a duplicate session");
      }
    }
  }
  if (items.size() > coordinator->arena_.GetMaxBatch()) {
    throw std::length_error(
        "Qwen GPU decode width exceeds the coordinator arena capacity");
  }
  // multi-session batch decode (W3 per-row writes + split-K
  // readers) has no int8 arms yet, so an int8 coordinator refuses the batch
  // (the "one session" gate of the SUPERROC_KV8 selection). Single-session
  // decode stays on the decode_step path.
  ThrowIfKv8PathUnsupported(coordinator->policy_.kv_cache_storage,
                            "multi-session batch decode (W3/split-K)");

  bool capture_replay = false;
  for (const auto& item : items) {
    auto& executor = *item.executor;
    if (executor.replaying_ssm_state_) {
      executor.replaying_ssm_state_ = false;
      executor.arena_.DisableSsmReplayCapture();
    }
    // Replay and capture-flag updates may still be queued on a session's
    // stream. The coordinator takes ownership only after they finish.
    if (&executor != coordinator) {
      HIP_CHECK(hipStreamSynchronize(executor.arena_.stream));
    }
    capture_replay |= executor.arena_.IsSsmReplayCaptureActive();
    executor.arena_.MarkSsmReplayPosition(item.position);
    executor.last_hidden_offset_ = 0;
    // A step is not a prompt pass: a row of the one before is gone.
    executor.prompt_pass_rows_ = 0;
    executor.prompt_pass_first_ = 0;
  }

  const std::size_t batch_size = items.size();
  const auto& weights = coordinator->weights_;
  const auto& config = weights.config;
  auto& arena = coordinator->arena_;
  const auto scratch = arena.GetScratchView(batch_size);
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t intermediate_size = config.intermediate_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;

  std::array<std::uint32_t, kMaxDecodeBatch> host_tokens{};
  std::array<std::uint32_t, kMaxDecodeBatch> host_positions{};
  std::array<SsmSequenceState, kMaxDecodeBatch> ssm_sequences{};
  std::array<RecurrentLogPass, kMaxDecodeBatch> log_passes{};
  bool logged = true;
  for (const auto& item : items)
    logged &= item.executor->LogsRecurrence(1, arena.stream);
  for (std::size_t row = 0; row < batch_size; ++row) {
    host_tokens[row] = items[row].token_id;
    host_positions[row] = items[row].position;
    auto& state_arena = items[row].executor->arena_;
    if (logged) {
      log_passes[row] = state_arena.BeginRecurrentLogPass(items[row].position,
                                                          1, arena.stream);
      continue;
    }
    auto replay = state_arena.GetSsmReplayCapture();
    replay.position = scratch.decode.prompt_tokens.data() + row;
    state_arena.SettleRecurrentState(arena.stream);
    ssm_sequences[row] = {state_arena.BeginRecurrentWrite(), replay,
                          static_cast<std::uint32_t>(row), 1};
  }
  HIP_CHECK(hipMemcpyAsync(
      scratch.decode.prompt_tokens.data(), host_tokens.data(),
      batch_size * sizeof(std::uint32_t), hipMemcpyHostToDevice, arena.stream));
  LaunchBatchedEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                               scratch.decode.prompt_tokens.data(),
                               scratch.decode.hidden.data(), batch_size,
                               hidden_size, arena.stream);
  for (std::size_t row = 0; row < items.size(); ++row) {
    items[row].executor->vision_input_.Inject(
        scratch.decode.hidden.data() + row * hidden_size, items[row].position,
        1, hidden_size, 1, arena.stream);
  }
  if (capture_replay) {
    // Embedding has consumed the token IDs. Reuse the buffer for the actual
    // per-session positions until every recurrent layer has captured its row.
    HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                             host_positions.data(),
                             batch_size * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, arena.stream));
  }

  EmitDecodeRouteTelemetry(weights, coordinator->policy_);
  for (std::uint32_t layer_index = 0; layer_index < config.num_layers;
       ++layer_index) {
    const auto& layer = weights.layers[layer_index];
    LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                         static_cast<const float*>(layer.attn_norm.data),
                         scratch.decode.normed.data(), nullptr, batch_size,
                         hidden_size, 1e-6F, arena.stream);

    if (layer.is_full_attention) {
      const bool qkv_integer =
          DecodeQkvIntegerPath(layer, q_projection_size, kv_size, hidden_size);
      LaunchVerifyQkvGroup(
          layer, scratch.decode.normed.data(), scratch.ssm.qkv.data(),
          scratch.attention.k.data(), scratch.attention.v.data(), batch_size,
          q_projection_size, kv_size, hidden_size, arena.stream, qkv_integer);
      LaunchBatchedUnpackQG(scratch.ssm.qkv.data(), scratch.attention.q.data(),
                            scratch.ssm.gate.data(), batch_size,
                            config.num_attention_heads, config.head_dim,
                            arena.stream);

      if (!layer.attn_q_norm.empty()) {
        LaunchBatchedPerHeadRMSNorm(
            scratch.attention.q.data(),
            static_cast<const float*>(layer.attn_q_norm.data),
            scratch.attention.q.data(), batch_size, config.num_attention_heads,
            config.head_dim, 1e-6F, arena.stream);
      }
      if (!layer.attn_k_norm.empty()) {
        LaunchBatchedPerHeadRMSNorm(
            scratch.attention.k.data(),
            static_cast<const float*>(layer.attn_k_norm.data),
            scratch.attention.k.data(), batch_size, config.num_key_value_heads,
            config.head_dim, 1e-6F, arena.stream);
      }

      const std::uint32_t attention_layer =
          layer_index / config.full_attention_interval;
      // covered by the ForwardTokenBatch int8 refusal above;
      // defense in depth for the W3 per-row write path.
      ThrowIfKv8PathUnsupported(coordinator->policy_.kv_cache_storage,
                                "multi-session per-row write (W3)");
      for (std::size_t row = 0; row < batch_size; ++row) {
        auto& state_arena = items[row].executor->arena_;
        const std::size_t total_k = state_arena.GetAttentionKvPlaneElements();
        float* query = scratch.attention.q.data() + (row * attention_size);
        float* key = scratch.attention.k.data() + (row * kv_size);
        float* value = scratch.attention.v.data() + (row * kv_size);
        float* gate = scratch.ssm.gate.data() + (row * attention_size);
        float* context = scratch.ssm.out.data() + (row * attention_size);
        const std::uint32_t position = items[row].position;

        LaunchRoPE(query, key, config.num_attention_heads,
                   config.num_key_value_heads, config.head_dim,
                   config.rotary_dim, position, config.rope_theta, arena.stream,
                   items[row].executor->vision_input_.rope());
        const bool use_split_k = detail::IsSplitKDecodeAttentionSupported(
            static_cast<std::size_t>(position) + 1, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim);
        LaunchAttention(
            query, key, value, gate, state_arena.d_kv_cache,
            OffsetIfPresent(state_arena.d_kv_cache, total_k),
            state_arena.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                total_k),
            context, attention_layer, position, state_arena.GetMaxContext(),
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, arena.stream,
            use_split_k ? arena.d_split_k_attention : nullptr);
      }
      LaunchVerifyProjection(
          layer.attn_output, scratch.ssm.out.data(),
          scratch.attention.output.data(), batch_size, hidden_size,
          attention_size, arena.stream,
          DecodeSingleIntegerPath(layer.attn_output, hidden_size,
                                  attention_size));
    } else {
      const bool ssm_integer = DecodeSsmIntegerPath(
          layer, ssm_qkv_size, ssm_inner_size, time_step_rank, hidden_size);
      const auto controls = LaunchVerifySsmGroup(
          layer, scratch, batch_size, ssm_qkv_size, ssm_inner_size,
          time_step_rank, hidden_size, arena.stream, ssm_integer);

      for (std::size_t row = 0; logged && row < batch_size; ++row) {
        detail::LaunchLoggedRecurrence(
            items[row].executor->arena_, log_passes[row], config, layer,
            layer_index,
            {.qkv = scratch.ssm.qkv.data() + row * ssm_qkv_size,
             .alpha = controls.alpha + row * controls.row_stride,
             .beta = controls.beta + row * controls.row_stride,
             .gate = scratch.ssm.gate.data() + row * ssm_inner_size,
             .out = scratch.ssm.out.data() + row * ssm_inner_size,
             .rows = 1},
            arena.stream);
      }
      if (!logged) {
        LaunchSSMConvRecurrenceBatch(
            scratch.ssm.qkv.data(),
            static_cast<const float*>(layer.ssm_conv1d.data),
            scratch.ssm.conv_out.data(), controls.alpha, controls.beta,
            static_cast<const float*>(layer.ssm_a.data),
            static_cast<const float*>(layer.ssm_dt.data),
            static_cast<const float*>(layer.ssm_norm.data),
            scratch.ssm.gate.data(), scratch.ssm.out.data(),
            std::span(ssm_sequences).first(batch_size),
            config.SsmLayerIndex(layer_index), ssm_qkv_size,
            config.ssm_group_count, config.ssm_time_step_rank,
            config.ssm_state_size, config.SsmValueSize(), controls.row_stride,
            ssm_inner_size, arena.stream, arena.GetRecurrentStateStorage());
      }

      LaunchVerifyProjection(
          layer.ssm_out, scratch.ssm.out.data(),
          scratch.attention.output.data(), batch_size, hidden_size,
          ssm_inner_size, arena.stream,
          DecodeSingleIntegerPath(layer.ssm_out, hidden_size, ssm_inner_size));
    }

    LaunchBatchedResidualAdd(
        scratch.decode.hidden.data(), scratch.attention.output.data(),
        scratch.decode.hidden.data(), batch_size, hidden_size, arena.stream);
    LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                         static_cast<const float*>(layer.ffn_norm.data),
                         scratch.decode.normed.data(), nullptr, batch_size,
                         hidden_size, 1e-6F, arena.stream);

    if (layer.is_moe) {
      LaunchVerifyFfn(layer, config, scratch.decode.normed.data(),
                      scratch.ffn.out.data(), arena.d_moe_logits,
                      arena.d_moe_ids, arena.d_moe_weights, arena.d_moe_sig,
                      arena.d_moe_zero_ids, arena.d_moe_y, arena.d_moe_shexp_y,
                      batch_size, hidden_size, arena.stream, arena.d_moe_gate_e,
                      arena.d_moe_slot_y, arena.d_moe_shexp_h);
    } else {
      LaunchFfnActivation(layer, scratch, batch_size, intermediate_size,
                          hidden_size, arena.stream);
      LaunchVerifyProjection(
          layer.ffn_down, scratch.ffn.activation.data(), scratch.ffn.out.data(),
          batch_size, hidden_size, intermediate_size, arena.stream,
          DecodeSingleIntegerPath(layer.ffn_down, hidden_size,
                                  intermediate_size));
    }
    LaunchBatchedResidualAdd(
        scratch.decode.hidden.data(), scratch.ffn.out.data(),
        scratch.decode.hidden.data(), batch_size, hidden_size, arena.stream);

    for (std::size_t row = 0; row < batch_size; ++row) {
      auto& state_arena = items[row].executor->arena_;
      if (const auto tap = state_arena.GetTargetLayerCaptureIndex(layer_index);
          tap.has_value()) {
        HIP_CHECK(hipMemcpyAsync(
            state_arena.d_target_layer_features + (*tap * hidden_size),
            scratch.decode.hidden.data() + (row * hidden_size),
            hidden_size * sizeof(float), hipMemcpyDeviceToDevice,
            arena.stream));
      }
    }
  }

  // Name the coordinator stream's set, so concurrent sessions check
  // theirs. A refusal fails the step loudly (unreachable in serve).
  if (config.is_moe) {
    const int slot_set = superroc_fp4_slot_stream_attach_at(
        arena.stream, __func__, static_cast<long>(hidden_size));
    if (slot_set < 0) {
      throw std::runtime_error("qwen35moe verify slot set refused");
    }
    // Stream-ordered check (the bare read proved stale on the
    // box: STALE_STATUS missed 1/200).
    if (superroc_fp4_moe_dev_check_set_on_stream(slot_set, arena.stream) !=
        SUPERROC_FP4_OK) {
      throw std::runtime_error("qwen35moe verify expert device status");
    }
  }

  LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                       static_cast<const float*>(weights.output_norm.data),
                       scratch.decode.normed.data(), nullptr, batch_size,
                       hidden_size, 1e-6F, arena.stream);
  std::array<HeadPart, kMaxDecodeBatch> parts{};
  for (std::size_t row = 0; row < batch_size; ++row) {
    auto& executor = *items[row].executor;
    parts[row] = {&executor, 1};
    executor.last_kept_.Clear();
    if (row != 0) {
      HIP_CHECK(hipMemcpyAsync(
          executor.arena_.d_hidden,
          scratch.decode.hidden.data() + (row * hidden_size),
          hidden_size * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
    }
  }
  std::vector<tokenization::TokenId> frontiers(batch_size);
  if (RunTwoStageHead(std::span(parts).first(batch_size), false,
                      scratch.decode.normed.data(), frontiers, arena.stream))
    return frontiers;
  coordinator->EnsureVerificationLogits(batch_size);
  LaunchVerifyProjection(
      weights.output, scratch.decode.normed.data(),
      coordinator->d_verification_logits_, batch_size, vocab_size, hidden_size,
      arena.stream,
      DecodeSingleIntegerPath(weights.output, vocab_size, hidden_size));
  LaunchBatchedGPUArgmax(coordinator->d_verification_logits_,
                         scratch.decode.prompt_tokens.data(), batch_size,
                         vocab_size, scratch.ffn.out, arena.stream);

  std::array<std::uint32_t, kMaxDecodeBatch> host_frontiers{};
  HIP_CHECK(hipMemcpyAsync(
      host_frontiers.data(), scratch.decode.prompt_tokens.data(),
      batch_size * sizeof(std::uint32_t), hipMemcpyDeviceToHost, arena.stream));
  for (std::size_t row = 0; row < batch_size; ++row) {
    auto& state_arena = items[row].executor->arena_;
    HIP_CHECK(hipMemcpyAsync(
        state_arena.d_logits,
        coordinator->d_verification_logits_ + (row * vocab_size),
        vocab_size * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
  }
  HIP_CHECK(hipStreamSynchronize(arena.stream));

  for (std::size_t row = 0; row < batch_size; ++row)
    (void)CheckedSampleToken(host_frontiers[row], vocab_size);
  return {host_frontiers.begin(),
          host_frontiers.begin() + static_cast<std::ptrdiff_t>(batch_size)};
}

std::vector<tokenization::TokenId>
QwenGpuExecutor::ForwardInkling2DecodeRowsBatch(
    std::span<const QwenGpuBatchItem> items) {
  for (const auto& item : items)
    if (item.executor)
      item.executor->CheckReset();
  if (items.size() < 2 || items.size() > 8) {
    throw std::invalid_argument(
        "Inkling2 GPU decode batch requires two to eight sessions");
  }
  QwenGpuExecutor* coordinator = items.front().executor;
  if (coordinator == nullptr) {
    throw std::invalid_argument(
        "Inkling2 GPU decode batch contains a null session");
  }
  const auto* shared_model = coordinator->model_.get();
  const std::uint64_t shared_policy = coordinator->policy_.Fingerprint();
  for (std::size_t index = 0; index < items.size(); ++index) {
    QwenGpuExecutor* executor = items[index].executor;
    if (executor == nullptr || executor->model_.get() != shared_model ||
        executor->policy_.Fingerprint() != shared_policy) {
      throw std::invalid_argument(
          "Inkling2 GPU decode batch sessions are not execution-compatible");
    }
    if (items[index].position >= executor->arena_.GetMaxContext()) {
      throw std::length_error(
          "token position exceeds a batched Inkling2 session context");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (items[previous].executor == executor) {
        throw std::invalid_argument(
            "Inkling2 GPU decode batch contains a duplicate session");
      }
    }
    // The coordinator takes ownership of every session's KV / conv state, so
    // each non-coordinator stream must be idle first.
    if (executor != coordinator) {
      HIP_CHECK(hipStreamSynchronize(executor->arena_.stream));
    }
  }

  const std::size_t batch_size = items.size();
  const auto& weights = coordinator->weights_;
  const auto& config = weights.config;
  auto& arena = coordinator->arena_;
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  // Staging holds batch * vocab unpadded logits; a batched Inkling2 step never
  // reuses d_verification_logits_ elsewhere.
  coordinator->EnsureVerificationLogits(batch_size);
  float* staging = coordinator->d_verification_logits_;

  std::array<Inkling2DecodeRow, 8> rows{};
  std::array<HeadPart, 8> parts{};
  bool two_stage = true;
  const float* head_rows = nullptr;
  for (std::size_t row = 0; row < batch_size; ++row) {
    auto& executor = *items[row].executor;
    executor.last_kept_.Clear();
    parts[row] = {&executor, 1};
    two_stage = two_stage && executor.WantsTwoStageHead();
    rows[row].arena = &items[row].executor->arena_;
    rows[row].token = items[row].token_id;
    rows[row].pos = items[row].position;
  }
  // One tap row per session. Do not share the coordinator's draft history.
  const auto layers = arena.GetTargetLayerCapture();
  const auto width = layers.size() * config.hidden_size;
  std::vector<float> taps(batch_size * width);
  for (const auto& item : items) {
    if (!std::ranges::equal(layers,
                            item.executor->arena_.GetTargetLayerCapture()))
      throw std::logic_error("Inkling capture layouts differ");
  }
  ExecuteInkling2DecodeRowsMulti(
      arena, weights,
      std::span<const Inkling2DecodeRow>(rows.data(), batch_size), staging,
      width ? taps.data() : nullptr, two_stage ? &head_rows : nullptr);
  std::vector<tokenization::TokenId> decided(batch_size);
  if (two_stage && !RunTwoStageHead(std::span(parts).first(batch_size), false,
                                    head_rows, decided, arena.stream)) {
    two_stage = false;
    coordinator->two_stage_->Whole(head_rows, staging, arena.stream,
                                   batch_size);
    LandInkling2DecodeRows(
        arena, weights,
        std::span<const Inkling2DecodeRow>(rows.data(), batch_size), staging);
  }
  HIP_CHECK(hipStreamSynchronize(arena.stream));
  if (width) {
    for (std::size_t i = 0; i < batch_size; ++i) {
      auto& session = *items[i].executor;
      session.h_verification_hidden_.assign(taps.begin() + i * width,
                                            taps.begin() + (i + 1) * width);
      session.last_verify_hidden_device_ = false;
      session.last_verify_hidden_width_ = width;
    }
  }

  if (two_stage)
    return decided;
  std::vector<tokenization::TokenId> frontiers;
  frontiers.reserve(batch_size);
  for (std::size_t row = 0; row < batch_size; ++row) {
    models::inkling2::Scratch scratch =
        items[row].executor->arena_.GetInkling2Scratch();
    if (scratch.sampled == nullptr) {
      throw std::runtime_error(
          "Inkling2 GPU decode batch session scratch is not allocated");
    }
    std::uint32_t sampled = 0;
    HIP_CHECK(hipMemcpy(&sampled, scratch.sampled, sizeof(std::uint32_t),
                        hipMemcpyDeviceToHost));
    frontiers.push_back(CheckedSampleToken(sampled, vocab));
  }
  return frontiers;
}

std::vector<tokenization::TokenId>
QwenGpuExecutor::ForwardDecodeEquivalentVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_logits) {
  if (candidate_tokens.empty()) {
    h_verification_hidden_.clear();
    h_verification_logits_.clear();
    last_verification_rows_ = 0;
    verification_kept_.Clear();
    return {};
  }
  const QwenGpuVerificationItem item{this, candidate_tokens, start_pos,
                                     capture_logits};
  auto predictions = ForwardVerificationBatch(std::span(&item, 1));
  return std::move(predictions.front());
}

std::vector<std::vector<tokenization::TokenId>>
QwenGpuExecutor::ForwardVerificationBatch(
    std::span<const QwenGpuVerificationItem> items) {
  for (const auto& item : items)
    if (item.executor)
      item.executor->CheckReset();
  if (items.empty() || items.size() > kMaxDecodeBatch ||
      items.front().executor == nullptr) {
    throw std::invalid_argument(
        "Qwen verification requires one to eight sessions");
  }
  auto& coordinator = *items.front().executor;
  auto& arena_ = coordinator.arena_;
  const auto& weights_ = coordinator.weights_;
  const auto& config = weights_.config;
  if (config.attention_only) {
    return ForwardGlimmerVerificationBatch(items);
  }
  const bool capture_prompt_hidden_ = coordinator.capture_prompt_hidden_;
  const auto policy = coordinator.policy_.Fingerprint();
  constexpr std::size_t kMaxRows = kMaxDecodeBatch * kMaxVerifyTokens;
  std::array<std::size_t, kMaxDecodeBatch> offsets{};
  std::size_t batch_size = 0;
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    const auto* executor = item.executor;
    if (executor == nullptr || executor->model_ != coordinator.model_ ||
        executor->policy_.Fingerprint() != policy ||
        executor->capture_prompt_hidden_ != capture_prompt_hidden_ ||
        !std::ranges::equal(executor->arena_.GetTargetLayerCapture(),
                            arena_.GetTargetLayerCapture()) ||
        item.tokens.empty() || item.tokens.size() > kMaxVerifyTokens) {
      throw std::invalid_argument(
          "Qwen verification has incompatible sessions or token counts");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (items[previous].executor == executor)
        throw std::invalid_argument("Qwen verification repeats a session");
    }
    if (item.position > executor->arena_.GetMaxContext() ||
        item.tokens.size() > executor->arena_.GetMaxContext() - item.position) {
      throw std::length_error("Qwen verification exceeds a session context");
    }
    offsets[index] = batch_size;
    batch_size += item.tokens.size();
  }
  if (batch_size > arena_.GetMaxBatch()) {
    throw std::length_error(
        "Qwen verification exceeds coordinator scratch capacity");
  }
  std::optional<DirectStep> direct_step;
  if (batch_size <= 16)
    direct_step.emplace(arena_.stream);
  for (const auto& item : items) {
    auto& executor = *item.executor;
    if (&executor != &coordinator)
      HIP_CHECK(hipStreamSynchronize(executor.arena_.stream));
    executor.replaying_ssm_state_ = false;
    executor.last_verification_rows_ = item.tokens.size();
    executor.verification_kept_.Clear();
    executor.h_verification_hidden_.clear();
    executor.h_verification_logits_.clear();
  }
  const auto scratch = arena_.GetScratchView(batch_size);
  // Several sequences together keep the arithmetic each has alone.
  void* half_rows = items.size() == 1 && !scratch.decode.verify_half.empty()
                        ? scratch.decode.verify_half.data()
                        : nullptr;
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t intermediate_size = config.intermediate_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;
  const std::size_t captured_layer_count =
      arena_.GetTargetLayerCapture().size();
  const std::size_t feature_width = captured_layer_count * hidden_size;
  const std::size_t feature_elements =
      capture_prompt_hidden_ ? batch_size * feature_width : 0;
  const std::size_t feature_rows =
      feature_elements / vocab_size + (feature_elements % vocab_size != 0);
  // The last FFN releases this scratch before the vocabulary projection.
  // Reuse it for the combined rows; each session retains only its own logits.
  const auto full_gate = arena_.GetScratchView(arena_.GetMaxBatch()).ffn.gate;
  const bool reuse_gate =
      items.size() > 1 && full_gate.size() >= batch_size * vocab_size;
  coordinator.EnsureVerificationLogits(std::max(
      reuse_gate ? items.front().tokens.size() : batch_size, feature_rows));
  auto* const feature_buffer = coordinator.d_verification_logits_;
  auto* const logits_buffer =
      reuse_gate ? full_gate.data() : coordinator.d_verification_logits_;
  for (const auto& item : items) {
    if (item.executor != &coordinator)
      item.executor->EnsureVerificationLogits(item.tokens.size());
    if (capture_prompt_hidden_)
      item.executor->h_verification_hidden_.resize(
          item.tokens.size() * (feature_width ? feature_width : hidden_size));
  }
  std::array<std::uint32_t, kMaxRows> host_tokens{};
  std::array<std::uint32_t, kMaxRows> host_positions{};
  std::array<SsmSequenceState, kMaxDecodeBatch> ssm_sequences{};
  std::array<RecurrentLogPass, kMaxDecodeBatch> log_passes{};
  bool logged = true;
  for (const auto& item : items) {
    logged &= item.executor->LogsRecurrence(
        static_cast<std::uint32_t>(item.tokens.size()), arena_.stream);
  }
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& state_arena = item.executor->arena_;
    if (logged) {
      log_passes[index] = state_arena.BeginRecurrentLogPass(
          item.position, static_cast<std::uint32_t>(item.tokens.size()),
          arena_.stream);
    } else {
      auto replay = state_arena.GetSsmReplayCapture();
      replay.position = scratch.decode.prompt_tokens.data() + offsets[index];
      state_arena.SettleRecurrentState(arena_.stream);
      ssm_sequences[index] = {state_arena.BeginRecurrentWrite(), replay,
                              static_cast<std::uint32_t>(offsets[index]),
                              static_cast<std::uint32_t>(item.tokens.size())};
    }
    for (std::size_t row = 0; row < item.tokens.size(); ++row) {
      const auto position = item.position + static_cast<std::uint32_t>(row);
      host_tokens[offsets[index] + row] = item.tokens[row];
      host_positions[offsets[index] + row] = position;
      item.executor->arena_.MarkSsmReplayPosition(position);
    }
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_tokens.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));
  LaunchBatchedEmbeddingLookup(
      weights_.token_embd.data, weights_.token_embd.type,
      scratch.decode.prompt_tokens.data(), scratch.decode.hidden.data(),
      batch_size, hidden_size, arena_.stream);
  arena_.SnapVerifyStage("emb", detail::kVerifyDebugNoLayer,
                         scratch.decode.hidden.data(),
                         scratch.decode.hidden.size() / batch_size, batch_size);
  for (std::size_t index = 0; index < items.size(); ++index) {
    items[index].executor->vision_input_.Inject(
        scratch.decode.hidden.data() + offsets[index] * hidden_size,
        items[index].position, items[index].tokens.size(), hidden_size, 1,
        arena_.stream);
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_positions.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));
  EmitDecodeRouteTelemetry(weights_, coordinator.policy_);
  static hipEvent_t prof_a = nullptr;
  static hipEvent_t prof_b = nullptr;
  static const bool prof_on = [] {
    const char* env = ::superroc::core::GetEnv("SUPERROC_MTP_PROFILE");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
  }();
  if (prof_on && prof_a == nullptr) {
    (void)hipEventCreate(&prof_a);
    (void)hipEventCreate(&prof_b);
  }
  VerifyProf prof;
  prof.on = prof_on;
  prof.a = prof_a;
  prof.b = prof_b;
  // hidden += y and the normed rows the next group of matrices reads, as one
  // launch where the width has a kernel. `integer`: that group reads the Q8
  // copy of the rows, which the launch then writes as well. `experts` holds the
  // parts of a mixture layer when their sum is still to be done.
  const bool next_rows =
      HasNextRows(batch_size, hidden_size) && !detail::VerifyDebugEnabled();
  const auto end_part = [&](const float* y,
                            const superroc_fp4_moe_round* experts,
                            const models::QwenTensorRef& norm, bool integer) {
    NextRows next;
    next.hidden = scratch.decode.hidden.data();
    next.total = scratch.decode.hidden.data();
    next.weight = static_cast<const float*>(norm.data);
    next.normed = scratch.decode.normed.data();
    next.rows = batch_size;
    next.dim = hidden_size;
    if (experts != nullptr && experts->parts != nullptr) {
      next.parts = experts->parts;
      next.weights = arena_.d_moe_weights;
      next.shared = arena_.d_moe_sig;
      next.used = static_cast<int>(config.expert_used_count);
    } else {
      next.y = y;
    }
    RocmFp4Rows rows;
    if (integer) {
      rows =
          MapRocmFp4Rows(next.normed, hidden_size, batch_size, arena_.stream);
      next.codes = rows.codes;
      next.scales = rows.scales;
    }
    LaunchNextRows(next, arena_.stream);
    return rows;
  };
  const auto mixer_integer = [&](const models::QwenLayerWeights& layer) {
    return layer.is_full_attention
               ? DecodeQkvIntegerPath(layer, q_projection_size, kv_size,
                                      hidden_size)
               : DecodeSsmIntegerPath(layer, ssm_qkv_size, ssm_inner_size,
                                      time_step_rank, hidden_size);
  };
  // What the end of the last part left for the next one.
  RocmFp4Rows coded;
  for (std::uint32_t layer_index = 0; layer_index < config.num_layers;
       ++layer_index) {
    const auto& layer = weights_.layers[layer_index];
    const auto route_plan =
        ResolveQwenLayerRoute(coordinator.policy_, QwenExecutionMode::kDecode,
                              layer.is_full_attention);

    if (!next_rows || layer_index == 0) {
      LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                           static_cast<const float*>(layer.attn_norm.data),
                           scratch.decode.normed.data(), nullptr, batch_size,
                           hidden_size, 1e-6F, arena_.stream);
    }
    arena_.SnapVerifyStage(
        "attn_norm", layer_index, scratch.decode.normed.data(),
        scratch.decode.normed.size() / batch_size, batch_size);

    if (layer.is_full_attention) {
      prof.Begin(arena_.stream);
      const bool qkv_integer =
          DecodeQkvIntegerPath(layer, q_projection_size, kv_size, hidden_size);
      LaunchVerifyQkvGroup(
          layer, scratch.decode.normed.data(), scratch.ssm.qkv.data(),
          scratch.attention.k.data(), scratch.attention.v.data(), batch_size,
          q_projection_size, kv_size, hidden_size, arena_.stream, qkv_integer,
          coded.codes != nullptr, half_rows);
      LaunchBatchedUnpackQG(scratch.ssm.qkv.data(), scratch.attention.q.data(),
                            scratch.ssm.gate.data(), batch_size,
                            config.num_attention_heads, config.head_dim,
                            arena_.stream);
      arena_.SnapVerifyStage("q", layer_index, scratch.attention.q.data(),
                             scratch.attention.q.size() / batch_size,
                             batch_size);
      arena_.SnapVerifyStage("k", layer_index, scratch.attention.k.data(),
                             scratch.attention.k.size() / batch_size,
                             batch_size);
      arena_.SnapVerifyStage("v", layer_index, scratch.attention.v.data(),
                             scratch.attention.v.size() / batch_size,
                             batch_size);
      arena_.SnapVerifyStage("gate", layer_index, scratch.ssm.gate.data(),
                             scratch.ssm.gate.size() / batch_size, batch_size);
      prof.End(arena_.stream, prof.proj_ms);
      prof.proj_b += VerifyTrafficBytes(layer.attn_q, batch_size) +
                     VerifyTrafficBytes(layer.attn_k, batch_size) +
                     VerifyTrafficBytes(layer.attn_v, batch_size);

      prof.Begin(arena_.stream);
      const std::uint32_t attention_layer =
          layer_index / config.full_attention_interval;
      const bool fused_qknorm_rope_kv =
          route_plan.fuse_qk_norm_rope_kv &&
          detail::IsFusedQkNormSupported(config.head_dim);
      if (!fused_qknorm_rope_kv) {
        if (!layer.attn_q_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              scratch.attention.q.data(),
              static_cast<const float*>(layer.attn_q_norm.data),
              scratch.attention.q.data(), batch_size,
              config.num_attention_heads, config.head_dim, 1e-6F,
              arena_.stream);
        }
        if (!layer.attn_k_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              scratch.attention.k.data(),
              static_cast<const float*>(layer.attn_k_norm.data),
              scratch.attention.k.data(), batch_size,
              config.num_key_value_heads, config.head_dim, 1e-6F,
              arena_.stream);
        }
      }

      if (!fused_qknorm_rope_kv) {
        arena_.SnapVerifyStage("qkn_q", layer_index, scratch.attention.q.data(),
                               scratch.attention.q.size() / batch_size,
                               batch_size);
        arena_.SnapVerifyStage("qkn_k", layer_index, scratch.attention.k.data(),
                               scratch.attention.k.size() / batch_size,
                               batch_size);
      }
      for (std::size_t index = 0; index < items.size(); ++index) {
        const auto& item = items[index];
        auto& state_arena = item.executor->arena_;
        const std::size_t offset = offsets[index];
        const std::size_t sequence_size = item.tokens.size();
        const std::uint32_t start_pos = item.position;
        const std::size_t total_k = state_arena.GetAttentionKvPlaneElements();
        if (fused_qknorm_rope_kv) {
          // Under kInt8 the fused writer (W1) also stores the int8 planes and
          // the fp16 block scales into each session's arena (the int8 planes
          // are null unless kInt8 is on; the kernel stores Q8_0 blocks when
          // they are given, f16 otherwise).
          LaunchBatchedFusedQKNormRoPEKvWrite(
              (scratch.attention.q.data() + offset * attention_size),
              (scratch.attention.k.data() + offset * kv_size),
              (scratch.attention.v.data() + offset * kv_size),
              static_cast<const float*>(layer.attn_q_norm.data),
              static_cast<const float*>(layer.attn_k_norm.data),
              (scratch.attention.q.data() + offset * attention_size),
              (scratch.attention.k.data() + offset * kv_size),
              state_arena.d_kv_cache,
              OffsetIfPresent(state_arena.d_kv_cache, total_k),
              state_arena.d_attention_kv_f16,
              OffsetIfPresent(
                  static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                  total_k),
              attention_layer, start_pos, sequence_size,
              state_arena.GetMaxContext(), config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, config.rotary_dim,
              config.rope_theta, 1e-6F, arena_.stream,
              item.executor->vision_input_.rope(),
              state_arena.d_attention_kv_i8,
              OffsetIfPresent(
                  static_cast<std::int8_t*>(state_arena.d_attention_kv_i8),
                  total_k),
              state_arena.d_attention_kv_scale,
              OffsetIfPresent(
                  static_cast<std::uint16_t*>(state_arena.d_attention_kv_scale),
                  total_k / kQwenQ8BlockSize));
          // Exact verification projections do not use weight dequantization
          // scratch. Reuse it for independent split-K rows without allocating
          // another buffer or changing the scalar decode workspace. The int8
          // planes are null unless kInt8 is on; the launcher dequantizes from
          // them on load.
          auto attention_scratch = scratch.attention.split_k;
          if (scratch.decode.weight_bf16.size_bytes() >=
              sequence_size * attention_scratch.size_bytes()) {
            attention_scratch = {
                reinterpret_cast<float*>(scratch.decode.weight_bf16.data()),
                sequence_size * attention_scratch.size()};
          }
          LaunchCausalDecodeAttention(
              (scratch.attention.q.data() + offset * attention_size),
              (scratch.ssm.gate.data() + offset * attention_size),
              state_arena.d_kv_cache,
              OffsetIfPresent(state_arena.d_kv_cache, total_k),
              state_arena.d_attention_kv_f16,
              OffsetIfPresent(
                  static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                  total_k),
              (scratch.ssm.out.data() + offset * attention_size),
              attention_layer, start_pos, sequence_size,
              state_arena.GetMaxContext(), config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, arena_.stream,
              attention_scratch, state_arena.d_attention_kv_i8,
              OffsetIfPresent(
                  static_cast<std::int8_t*>(state_arena.d_attention_kv_i8),
                  total_k),
              state_arena.d_attention_kv_scale,
              OffsetIfPresent(
                  static_cast<std::uint16_t*>(state_arena.d_attention_kv_scale),
                  total_k / kQwenQ8BlockSize));
        } else {
          for (std::size_t row = 0; row < sequence_size; ++row) {
            float* const query =
                (scratch.attention.q.data() + offset * attention_size) +
                (row * attention_size);
            float* const key = (scratch.attention.k.data() + offset * kv_size) +
                               (row * kv_size);
            const std::uint32_t position = host_positions[offset + row];
            LaunchRoPE(query, key, config.num_attention_heads,
                       config.num_key_value_heads, config.head_dim,
                       config.rotary_dim, position, config.rope_theta,
                       arena_.stream, item.executor->vision_input_.rope());
            LaunchAttention(
                query, key,
                (scratch.attention.v.data() + offset * kv_size) + row * kv_size,
                (scratch.ssm.gate.data() + offset * attention_size) +
                    row * attention_size,
                state_arena.d_kv_cache,
                OffsetIfPresent(state_arena.d_kv_cache, total_k),
                state_arena.d_attention_kv_f16,
                OffsetIfPresent(
                    static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                    total_k),
                (scratch.ssm.out.data() + offset * attention_size) +
                    row * attention_size,
                attention_layer, position, state_arena.GetMaxContext(),
                config.num_attention_heads, config.num_key_value_heads,
                config.head_dim, arena_.stream, state_arena.d_split_k_attention,
                false, state_arena.d_attention_kv_i8,
                OffsetIfPresent(
                    static_cast<std::int8_t*>(state_arena.d_attention_kv_i8),
                    total_k),
                state_arena.d_attention_kv_scale,
                OffsetIfPresent(static_cast<std::uint16_t*>(
                                    state_arena.d_attention_kv_scale),
                                total_k / kQwenQ8BlockSize));
          }
        }
      }
      if (!fused_qknorm_rope_kv) {
        arena_.SnapVerifyStage(
            "rope_q", layer_index, scratch.attention.q.data(),
            scratch.attention.q.size() / batch_size, batch_size);
        arena_.SnapVerifyStage(
            "rope_k", layer_index, scratch.attention.k.data(),
            scratch.attention.k.size() / batch_size, batch_size);
      } else {
        arena_.SnapVerifyStage(
            "qkrope_q", layer_index, scratch.attention.q.data(),
            scratch.attention.q.size() / batch_size, batch_size);
        arena_.SnapVerifyStage(
            "qkrope_k", layer_index, scratch.attention.k.data(),
            scratch.attention.k.size() / batch_size, batch_size);
      }
      arena_.SnapVerifyStage("attn_out", layer_index, scratch.ssm.out.data(),
                             scratch.ssm.out.size() / batch_size, batch_size);
      prof.End(arena_.stream, prof.attn_ms);
      if (prof.on) {
        for (std::size_t index = 0; index < items.size(); ++index) {
          const std::size_t seq = items[index].tokens.size();
          const std::size_t pos = items[index].position;
          prof.attn_b +=
              seq * 2 * kv_size * (pos + seq) * sizeof(std::uint16_t);
        }
      }
      prof.Begin(arena_.stream);
      LaunchVerifyProjection(
          layer.attn_output, scratch.ssm.out.data(),
          scratch.attention.output.data(), batch_size, hidden_size,
          attention_size, arena_.stream,
          DecodeSingleIntegerPath(layer.attn_output, hidden_size,
                                  attention_size),
          false, half_rows);
      arena_.SnapVerifyStage(
          "mix_proj", layer_index, scratch.attention.output.data(),
          scratch.attention.output.size() / batch_size, batch_size);
      prof.End(arena_.stream, prof.proj_ms);
      prof.proj_b += VerifyTrafficBytes(layer.attn_output, batch_size);
    } else {
      prof.Begin(arena_.stream);
      const bool ssm_integer = DecodeSsmIntegerPath(
          layer, ssm_qkv_size, ssm_inner_size, time_step_rank, hidden_size);
      const auto controls = LaunchVerifySsmGroup(
          layer, scratch, batch_size, ssm_qkv_size, ssm_inner_size,
          time_step_rank, hidden_size, arena_.stream, ssm_integer,
          coded.codes != nullptr, half_rows);
      arena_.SnapVerifyStage("qkv", layer_index, scratch.ssm.qkv.data(),
                             scratch.ssm.qkv.size() / batch_size, batch_size);
      arena_.SnapVerifyStage("gate", layer_index, scratch.ssm.gate.data(),
                             scratch.ssm.gate.size() / batch_size, batch_size);
      if (controls.row_stride == time_step_rank) {
        arena_.SnapVerifyStage("alpha", layer_index, controls.alpha,
                               time_step_rank, batch_size);
        arena_.SnapVerifyStage("beta", layer_index, controls.beta,
                               time_step_rank, batch_size);
      } else {
        arena_.SnapVerifyStage("alpha_pack", layer_index, controls.alpha,
                               controls.row_stride, batch_size);
      }
      prof.End(arena_.stream, prof.proj_ms);
      prof.proj_b += VerifyTrafficBytes(layer.attn_qkv, batch_size) +
                     VerifyTrafficBytes(layer.attn_gate, batch_size);
      prof.Begin(arena_.stream);
      const bool out_integer =
          DecodeSingleIntegerPath(layer.ssm_out, hidden_size, ssm_inner_size);
      RocmFp4Rows out_coded;
      if (logged && out_integer) {
        out_coded = MapRocmFp4Rows(scratch.ssm.out.data(), ssm_inner_size,
                                   batch_size, arena_.stream);
      }
      for (std::size_t index = 0; logged && index < items.size(); ++index) {
        const std::size_t row = offsets[index];
        const std::size_t at = row * ssm_inner_size;
        const bool coded = out_coded.codes != nullptr;
        detail::LaunchLoggedRecurrence(
            items[index].executor->arena_, log_passes[index], config, layer,
            layer_index,
            {.qkv = scratch.ssm.qkv.data() + row * ssm_qkv_size,
             .alpha = controls.alpha + row * controls.row_stride,
             .beta = controls.beta + row * controls.row_stride,
             .alpha_stride = controls.row_stride,
             .gate = scratch.ssm.gate.data() + at,
             .out = scratch.ssm.out.data() + at,
             .codes = coded ? out_coded.codes + at : nullptr,
             .scales = coded ? out_coded.scales + at / 32 : nullptr,
             .rows = static_cast<std::uint32_t>(items[index].tokens.size())},
            arena_.stream);
      }
      if (!logged) {
        LaunchSSMConvRecurrenceBatch(
            scratch.ssm.qkv.data(),
            static_cast<const float*>(layer.ssm_conv1d.data),
            scratch.ssm.conv_out.data(), controls.alpha, controls.beta,
            static_cast<const float*>(layer.ssm_a.data),
            static_cast<const float*>(layer.ssm_dt.data),
            static_cast<const float*>(layer.ssm_norm.data),
            scratch.ssm.gate.data(), scratch.ssm.out.data(),
            std::span(ssm_sequences).first(items.size()),
            config.SsmLayerIndex(layer_index), ssm_qkv_size,
            config.ssm_group_count, config.ssm_time_step_rank,
            config.ssm_state_size, config.SsmValueSize(), controls.row_stride,
            ssm_inner_size, arena_.stream, arena_.GetRecurrentStateStorage());
      }
      arena_.SnapVerifyStage(
          "conv_out", layer_index, scratch.ssm.conv_out.data(),
          scratch.ssm.conv_out.size() / batch_size, batch_size);
      arena_.SnapVerifyStage("ssm_out", layer_index, scratch.ssm.out.data(),
                             scratch.ssm.out.size() / batch_size, batch_size);
      prof.End(arena_.stream, prof.ssm_ms);
      prof.ssm_b += VerifyWeightBytes(
          core::GgmlType::kF32,
          config.ssm_state_size * ssm_inner_size * batch_size);
      prof.Begin(arena_.stream);
      LaunchVerifyProjection(layer.ssm_out, scratch.ssm.out.data(),
                             scratch.attention.output.data(), batch_size,
                             hidden_size, ssm_inner_size, arena_.stream,
                             out_integer, out_coded.codes != nullptr,
                             half_rows);
      arena_.SnapVerifyStage(
          "mix_proj", layer_index, scratch.attention.output.data(),
          scratch.attention.output.size() / batch_size, batch_size);
      prof.End(arena_.stream, prof.proj_ms);
      prof.proj_b += VerifyTrafficBytes(layer.ssm_out, batch_size);
    }

    prof.Begin(arena_.stream);
    if (next_rows) {
      const bool integer =
          layer.is_moe
              ? !layer.moe_kquant && IsRocmFp4(layer.ffn_gate_exps.type)
              : IsRocmFp4(layer.ffn_gate.type) &&
                    IsRocmFp4(layer.ffn_up.type) &&
                    RocmFp4ShapeOk(intermediate_size, hidden_size);
      coded = end_part(scratch.attention.output.data(), nullptr, layer.ffn_norm,
                       integer);
    } else {
      LaunchBatchedResidualAdd(
          scratch.decode.hidden.data(), scratch.attention.output.data(),
          scratch.decode.hidden.data(), batch_size, hidden_size, arena_.stream);
      LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                           static_cast<const float*>(layer.ffn_norm.data),
                           scratch.decode.normed.data(), nullptr, batch_size,
                           hidden_size, 1e-6F, arena_.stream);
    }
    arena_.SnapVerifyStage(
        "ffn_norm", layer_index, scratch.decode.normed.data(),
        scratch.decode.normed.size() / batch_size, batch_size);

    superroc_fp4_moe_round experts;
    if (layer.is_moe) {
      experts.xq = coded.codes;
      experts.xd = coded.scales;
      experts.keep_parts =
          next_rows &&
          HasNextExperts(hidden_size,
                         static_cast<int>(config.expert_used_count));
      LaunchVerifyFfn(layer, config, scratch.decode.normed.data(),
                      scratch.ffn.out.data(), arena_.d_moe_logits,
                      arena_.d_moe_ids, arena_.d_moe_weights, arena_.d_moe_sig,
                      arena_.d_moe_zero_ids, arena_.d_moe_y,
                      arena_.d_moe_shexp_y, batch_size, hidden_size,
                      arena_.stream, arena_.d_moe_gate_e, arena_.d_moe_slot_y,
                      arena_.d_moe_shexp_h, &experts);
    } else {
      bool down_coded = false;
      LaunchFfnActivation(
          layer, scratch, batch_size, intermediate_size, hidden_size,
          arena_.stream, coded.codes != nullptr,
          next_rows && IsRocmFp4(layer.ffn_down.type) ? &down_coded : nullptr,
          half_rows);
      LaunchVerifyProjection(
          layer.ffn_down, scratch.ffn.activation.data(), scratch.ffn.out.data(),
          batch_size, hidden_size, intermediate_size, arena_.stream,
          DecodeSingleIntegerPath(layer.ffn_down, hidden_size,
                                  intermediate_size),
          down_coded, half_rows);
      arena_.SnapVerifyStage(
          "ffn_act", layer_index, scratch.ffn.activation.data(),
          scratch.ffn.activation.size() / batch_size, batch_size);
    }
    arena_.SnapVerifyStage("ffn_out", layer_index, scratch.ffn.out.data(),
                           scratch.ffn.out.size() / batch_size, batch_size);
    if (next_rows) {
      const bool last = layer_index + 1 == config.num_layers;
      coded =
          end_part(scratch.ffn.out.data(), &experts,
                   last ? weights_.output_norm
                        : weights_.layers[layer_index + 1].attn_norm,
                   !last && mixer_integer(weights_.layers[layer_index + 1]));
    } else {
      LaunchBatchedResidualAdd(
          scratch.decode.hidden.data(), scratch.ffn.out.data(),
          scratch.decode.hidden.data(), batch_size, hidden_size, arena_.stream);
    }
    arena_.SnapVerifyStage("hidden", layer_index, scratch.decode.hidden.data(),
                           scratch.decode.hidden.size() / batch_size,
                           batch_size);
    prof.End(arena_.stream, prof.ffn_ms);
    if (prof.on && layer.is_moe) {
      prof.ffn_b += VerifyExpertBytes(layer, config, arena_.d_moe_ids,
                                      batch_size, arena_.stream);
    } else {
      prof.ffn_b += VerifyTrafficBytes(layer.ffn_gate, batch_size) +
                    VerifyTrafficBytes(layer.ffn_up, batch_size) +
                    VerifyTrafficBytes(layer.ffn_down, batch_size);
    }
    if (capture_prompt_hidden_) {
      if (const auto tap = arena_.GetTargetLayerCaptureIndex(layer_index);
          tap.has_value()) {
        float* const destination = feature_buffer + (*tap * hidden_size);
        HIP_CHECK(hipMemcpy2DAsync(destination, feature_width * sizeof(float),
                                   scratch.decode.hidden.data(),
                                   hidden_size * sizeof(float),
                                   hidden_size * sizeof(float), batch_size,
                                   hipMemcpyDeviceToDevice, arena_.stream));
      }
    }
  }

  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& executor = *item.executor;
    const std::size_t offset = offsets[index];
    if (capture_prompt_hidden_ && captured_layer_count > 0) {
      HIP_CHECK(
          hipMemcpyAsync(executor.h_verification_hidden_.data(),
                         feature_buffer + offset * feature_width,
                         item.tokens.size() * feature_width * sizeof(float),
                         hipMemcpyDeviceToHost, arena_.stream));
      HIP_CHECK(hipMemcpyAsync(
          executor.arena_.d_target_layer_features,
          feature_buffer + (offset + item.tokens.size() - 1) * feature_width,
          feature_width * sizeof(float), hipMemcpyDeviceToDevice,
          arena_.stream));
    } else if (capture_prompt_hidden_) {
      HIP_CHECK(
          hipMemcpyAsync(executor.h_verification_hidden_.data(),
                         scratch.decode.hidden.data() + offset * hidden_size,
                         item.tokens.size() * hidden_size * sizeof(float),
                         hipMemcpyDeviceToHost, arena_.stream));
    }
    if (&executor == &coordinator) {
      executor.last_hidden_offset_ = (item.tokens.size() - 1) * hidden_size;
    } else {
      HIP_CHECK(hipMemcpyAsync(
          executor.arena_.d_hidden,
          scratch.decode.hidden.data() +
              (offset + item.tokens.size() - 1) * hidden_size,
          hidden_size * sizeof(float), hipMemcpyDeviceToDevice, arena_.stream));
      executor.last_hidden_offset_ = 0;
    }
  }
  // Name the coordinator stream's set, so concurrent sessions check
  // theirs. A refusal fails the step loudly (unreachable in serve).
  if (config.is_moe) {
    const int slot_set = superroc_fp4_slot_stream_attach_at(
        arena_.stream, __func__, static_cast<long>(hidden_size));
    if (slot_set < 0) {
      throw std::runtime_error("qwen35moe verify slot set refused");
    }
    // Stream-ordered check (the bare read proved stale on the
    // box: STALE_STATUS missed 1/200).
    if (superroc_fp4_moe_dev_check_set_on_stream(slot_set, arena_.stream) !=
        SUPERROC_FP4_OK) {
      throw std::runtime_error("qwen35moe verify expert device status");
    }
  }
  prof.Begin(arena_.stream);
  if (!next_rows) {
    LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                         static_cast<const float*>(weights_.output_norm.data),
                         scratch.decode.normed.data(), nullptr, batch_size,
                         hidden_size, 1e-6F, arena_.stream);
  }
  arena_.SnapVerifyStage("final_norm", detail::kVerifyDebugNoLayer,
                         scratch.decode.normed.data(),
                         scratch.decode.normed.size() / batch_size, batch_size);
  const auto split_predictions =
      [&](std::span<const tokenization::TokenId> tokens) {
        std::vector<std::vector<tokenization::TokenId>> predictions;
        predictions.reserve(items.size());
        for (std::size_t index = 0; index < items.size(); ++index) {
          const auto part =
              tokens.subspan(offsets[index], items[index].tokens.size());
          predictions.emplace_back(part.begin(), part.end());
        }
        return predictions;
      };
  std::array<tokenization::TokenId, kMaxRows> host_predictions{};
  const auto predicted = std::span(host_predictions).first(batch_size);
  if (std::ranges::none_of(items, &QwenGpuVerificationItem::capture_logits)) {
    std::array<HeadPart, kMaxDecodeBatch> parts{};
    for (std::size_t index = 0; index < items.size(); ++index)
      parts[index] = {items[index].executor, items[index].tokens.size()};
    if (RunTwoStageHead(std::span(parts).first(items.size()), true,
                        scratch.decode.normed.data(), predicted, arena_.stream,
                        half_rows != nullptr
                            ? std::size_t{kQwenDenseVerifyRows}
                            : detail::QwenTwoStageHead::kMaxRows))
      return split_predictions(predicted);
  }
  LaunchVerifyProjection(
      weights_.output, scratch.decode.normed.data(), logits_buffer, batch_size,
      vocab_size, hidden_size, arena_.stream,
      DecodeSingleIntegerPath(weights_.output, vocab_size, hidden_size));
  arena_.SnapVerifyStage("logits", detail::kVerifyDebugNoLayer, logits_buffer,
                         vocab_size, batch_size);
  prof.End(arena_.stream, prof.head_ms);
  prof.head_b += VerifyTrafficBytes(weights_.output, batch_size);
  prof.Begin(arena_.stream);
  auto* const d_out_tokens = scratch.decode.prompt_tokens.data();
  LaunchBatchedGPUArgmax(logits_buffer, d_out_tokens, batch_size, vocab_size,
                         scratch.ffn.out, arena_.stream);
  HIP_CHECK(hipMemcpyAsync(host_predictions.data(), d_out_tokens,
                           batch_size * sizeof(tokenization::TokenId),
                           hipMemcpyDeviceToHost, arena_.stream));
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& executor = *item.executor;
    const std::size_t count = item.tokens.size() * vocab_size;
    const auto* logits = logits_buffer + offsets[index] * vocab_size;
    if (logits != executor.d_verification_logits_) {
      HIP_CHECK(hipMemcpyAsync(executor.d_verification_logits_, logits,
                               count * sizeof(float), hipMemcpyDeviceToDevice,
                               arena_.stream));
    }
    if (item.capture_logits) {
      executor.h_verification_logits_.resize(count);
      HIP_CHECK(hipMemcpyAsync(executor.h_verification_logits_.data(), logits,
                               count * sizeof(float), hipMemcpyDeviceToHost,
                               arena_.stream));
    }
  }
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  prof.End(arena_.stream, prof.sample_ms);
  if (prof.on) {
    const auto gbps = [](std::size_t bytes, double ms) {
      return ms > 0.0 ? static_cast<double>(bytes) / (ms * 1.0e6) : 0.0;
    };
    std::fprintf(stderr,
                 "VERIFY_PROF pos=%u batch=%zu proj_ms=%.3f attn_ms=%.3f "
                 "ssm_ms=%.3f ffn_ms=%.3f head_ms=%.3f sample_ms=%.3f "
                 "proj_B=%zu attn_B=%zu ssm_B=%zu ffn_B=%zu head_B=%zu "
                 "proj_GBps=%.1f attn_GBps=%.1f ssm_GBps=%.1f ffn_GBps=%.1f "
                 "head_GBps=%.1f\n",
                 items.front().position, batch_size, prof.proj_ms, prof.attn_ms,
                 prof.ssm_ms, prof.ffn_ms, prof.head_ms, prof.sample_ms,
                 prof.proj_b, prof.attn_b, prof.ssm_b, prof.ffn_b, prof.head_b,
                 gbps(prof.proj_b, prof.proj_ms),
                 gbps(prof.attn_b, prof.attn_ms), gbps(prof.ssm_b, prof.ssm_ms),
                 gbps(prof.ffn_b, prof.ffn_ms),
                 gbps(prof.head_b, prof.head_ms));
  }
  for (std::size_t row = 0; row < batch_size; ++row)
    (void)CheckedSampleToken(host_predictions[row], vocab_size);
  return split_predictions(predicted);
}

namespace {

// LFM2: lfm2_decode.hip's Require pattern, for both launcher status types.
void Require(const Lfm2LaunchStatus& status) {
  if (!status.ok) {
    throw std::runtime_error(status.error != nullptr ? status.error
                                                     : "lfm2moe launch failed");
  }
}

void Require(const GlimmerLaunchStatus& status) {
  if (!status.ok) {
    throw std::runtime_error(status.error != nullptr ? status.error
                                                     : "glimmer launch failed");
  }
}

void Require(const FlintLaunchStatus& status) {
  if (!status.ok) {
    throw std::runtime_error(status.error != nullptr ? status.error
                                                     : "flint launch failed");
  }
}

// SUPERROC_FLINT_VROWS_SHEXP=0 keeps the Flint verify rows' shared expert one
// row at a time (the one-token step's own launches). Unset or any other value
// runs it once for all rows through the exact shared projections the dense
// FFN rows already use.
// SUPERROC_FLINT_VROWS_ROUTER=0 keeps the verify rows' fused F16 router one
// launch per row; unset or any other value routes all rows in one launch
// (each row bit-identical to its own launch).
bool FlintVerifyRowsRouterOn() {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_FLINT_VROWS_ROUTER");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

// SUPERROC_FLINT_VROWS_ATTN=0 keeps the verify rows' attention one launch
// per row; unset or any other value runs consecutive rows with the same
// split count in one launch (each row bit-identical to its own launch).
bool FlintVerifyRowsAttentionOn() {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_FLINT_VROWS_ATTN");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

bool FlintVerifyRowsSharedExpertOn() {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_FLINT_VROWS_SHEXP");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

// SUPERROC_FLINT_VROWS_GROUP (default off): one launch for the Q8_0 q/k/v
// group and one for the shared gate/up pair in the rows pass. Read once.
bool FlintVrowsGroupEnabled() {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_FLINT_VROWS_GROUP");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

}  // namespace

// LFM2: speculative verification for lfm2moe, rows 2..8. The projections run
// once for all rows through the verify_m intercepts (shared weight reads);
// the short-conv decode, the KV write and the attention stay per row and in
// row order, because each row reads the conv columns and the K/V entries the
// row before it wrote. Every kernel and its arguments are the row's exact
// decode launches (ExecuteLfm2DecodeStep), so logits and states are
// bit-identical to walking the chunk token by token.
std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardLfm2VerificationRows(
    std::span<const tokenization::TokenId> tokens, std::uint32_t start_pos,
    bool capture_logits) {
  CheckReset();
  if (vision_input_.Bytes() != 0) {
    throw std::runtime_error("lfm2moe vision is not supported");
  }
  const auto& config = weights_.config;
  if (!config.lfm2) {
    throw std::runtime_error("lfm2moe verify called for a non-lfm2 config");
  }
  if (arena_.d_kv_cache == nullptr && arena_.d_attention_kv_f16 == nullptr) {
    throw std::runtime_error("lfm2moe requires a KV cache");  // LFM2
  }
  if (arena_.d_ssm_conv_state == nullptr) {
    throw std::runtime_error("lfm2moe requires ssm conv state");
  }
  const std::size_t rows = tokens.size();
  if (start_pos > arena_.GetMaxContext() ||
      rows > arena_.GetMaxContext() - start_pos) {
    throw std::length_error("lfm2moe verify exceeds the GPU context length");
  }
  last_verification_rows_ = rows;
  verification_kept_.Clear();
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  replaying_ssm_state_ = false;
  arena_.DisableSsmReplayCapture();
  (void)arena_.BeginRecurrentWrite();
  EnsureVerificationLogits(rows);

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
      scratch.ssm.out.size() < rows * std::max(H, attn) ||
      scratch.attention.output.size() < rows * H ||
      scratch.ffn.activation.size() < rows * std::max(I, 3 * H) ||
      scratch.ffn.out.size() < rows * H ||
      scratch.decode.prompt_tokens.size() < rows) {
    throw std::runtime_error("lfm2 verify scratch is short");
  }

  const std::size_t vocab_size = config.vocab_size;
  const std::size_t captured_layer_count =
      arena_.GetTargetLayerCapture().size();
  const std::size_t feature_width = captured_layer_count * H;
  const std::size_t feature_elements =
      capture_prompt_hidden_ ? rows * feature_width : 0;
  const std::size_t feature_rows =
      feature_elements / vocab_size + (feature_elements % vocab_size != 0);
  // The head writes the rows' logits into the same buffer that held the
  // drafter features, exactly as the single-session ForwardVerificationBatch
  // does: the features leave for the host and the tap plane before it runs.
  if (capture_prompt_hidden_) {
    EnsureVerificationLogits(std::max(rows, feature_rows));
    h_verification_hidden_.resize(rows * (feature_width ? feature_width : H));
  }
  auto* const feature_buffer = d_verification_logits_;
  auto* const logits_buffer = d_verification_logits_;

  // LFM2: one saved conv state per row (the size QwenGpuArena::SaveState
  // copies), so CommitVerificationChunk can accept any prefix of the rows.
  const std::size_t conv_floats = config.Lfm2ConvStateFloats();
  const std::size_t total_conv =
      static_cast<std::size_t>(config.SsmLayerCount()) * config.SsmQkvSize() *
      config.ssm_conv_kernel;
  if (d_lfm2_row_conv_ == nullptr) {
    HIP_CHECK(hipMalloc(&d_lfm2_row_conv_, 8 * total_conv * sizeof(float)));
  }

  std::vector<std::uint32_t> host_rows(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    host_rows[r] = static_cast<std::uint32_t>(tokens[r]);
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_rows.data(), rows * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));
  LaunchBatchedEmbeddingLookup(
      weights_.token_embd.data, weights_.token_embd.type,
      scratch.decode.prompt_tokens.data(), scratch.decode.hidden.data(), rows,
      H, arena_.stream);
  // LFM2: NO norm after the embedding. The positions replace the token ids
  // so every row carries its own d_pos word, as the decode step's pair does.
  for (std::size_t r = 0; r < rows; ++r) {
    host_rows[r] = start_pos + static_cast<std::uint32_t>(r);
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_rows.data(), rows * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));
  const std::uint32_t* d_pos = scratch.decode.prompt_tokens.data();

  const std::uint32_t max_ctx = arena_.GetMaxContext();
  const std::uint32_t heads = config.num_attention_heads;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const std::uint32_t rotary_dim = config.rotary_dim;
  const float rope_theta = config.rope_theta;
  const std::uint32_t n_expert = config.expert_count;
  const std::uint32_t n_used = config.expert_used_count;
  const std::uint32_t expert_ff = config.expert_feed_forward_length;
  const std::uint32_t l_cache = config.shortconv_l_cache;
  const std::size_t plane = arena_.GetAttentionKvPlaneElements();
  // LFM2: fp16 token-major plane when the arena has one, else fp32.
  const bool kv_f16 = arena_.d_attention_kv_f16 != nullptr;
  float* v_cache = kv_f16 ? nullptr : arena_.d_kv_cache + plane;
  auto* k_f16 = static_cast<std::uint16_t*>(arena_.d_attention_kv_f16);
  std::uint16_t* v_f16 = kv_f16 ? k_f16 + plane : nullptr;
  // LFM2: normed holds attn_norm(hidden) at the top of every layer.
  // Layer 0 norms here; every residual add below is fused with the RMSNorm
  // that follows it (ffn_norm, the next layer's attn_norm, output_norm).
  for (std::size_t r = 0; r < rows; ++r) {
    LaunchRMSNorm(scratch.decode.hidden.data() + r * H,
                  static_cast<const float*>(weights_.layers[0].attn_norm.data),
                  scratch.decode.normed.data() + r * H,
                  static_cast<std::uint32_t>(H), eps, arena_.stream);
  }
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const auto& layer = weights_.layers[l];
    if (layer.is_shortconv) {
      // Rows B | C | X of the in-projection land in ffn.activation [3H].
      LaunchVerifyProjection(
          layer.shortconv_in_proj, scratch.decode.normed.data(),
          scratch.ffn.activation.data(), rows, 3 * H, H, arena_.stream,
          DecodeSingleIntegerPath(layer.shortconv_in_proj, 3 * H, H));
      const std::size_t kind = config.Lfm2KindIndex(l);
      for (std::size_t r = 0; r < rows; ++r) {
        Require(LaunchLfm2ShortConvDecode(
            scratch.ffn.activation.data() + r * 3 * H,
            static_cast<const float*>(layer.shortconv_conv.data),
            arena_.d_ssm_conv_state + kind * conv_floats,
            scratch.ssm.out.data() + r * H, static_cast<std::uint32_t>(H),
            l_cache, arena_.stream));
        HIP_CHECK(hipMemcpyAsync(
            d_lfm2_row_conv_ + r * total_conv + kind * conv_floats,
            arena_.d_ssm_conv_state + kind * conv_floats,
            conv_floats * sizeof(float), hipMemcpyDeviceToDevice,
            arena_.stream));
      }
      LaunchVerifyProjection(
          layer.shortconv_out_proj, scratch.ssm.out.data(),
          scratch.attention.output.data(), rows, H, H, arena_.stream,
          DecodeSingleIntegerPath(layer.shortconv_out_proj, H, H));
    } else {  // LFM2 attention layer
      // LFM2: with ROCmFP4 q/k/v the group quantises normed once and
      // shares that Q8 copy, the same quant and matvec kernels the decode
      // step's slot path runs; any refusal falls back per tensor to the
      // launches LaunchGEMV serves decode.
      const bool shared_qkv = IsRocmFp4(layer.attn_q.type) &&
                              IsRocmFp4(layer.attn_k.type) &&
                              IsRocmFp4(layer.attn_v.type) &&
                              RocmFp4ShapeOk(attn, H) && RocmFp4ShapeOk(kv, H);
      if (!shared_qkv ||
          !TryLaunchVerifyIntegerGroup(
              {{&layer.attn_q, scratch.attention.q.data(), attn},
               {&layer.attn_k, scratch.attention.k.data(), kv},
               {&layer.attn_v, scratch.attention.v.data(), kv}},
              scratch.decode.normed.data(), rows, H, arena_.stream)) {
        LaunchVerifyProjection(layer.attn_q, scratch.decode.normed.data(),
                               scratch.attention.q.data(), rows, attn, H,
                               arena_.stream,
                               DecodeSingleIntegerPath(layer.attn_q, attn, H));
        LaunchVerifyProjection(layer.attn_k, scratch.decode.normed.data(),
                               scratch.attention.k.data(), rows, kv, H,
                               arena_.stream,
                               DecodeSingleIntegerPath(layer.attn_k, kv, H));
        LaunchVerifyProjection(layer.attn_v, scratch.decode.normed.data(),
                               scratch.attention.v.data(), rows, kv, H,
                               arena_.stream,
                               DecodeSingleIntegerPath(layer.attn_v, kv, H));
      }
      // Row order matters: row r reads the K/V rows the rows before it wrote.
      for (std::size_t r = 0; r < rows; ++r) {
        float* q = scratch.attention.q.data() + r * attn;
        float* k = scratch.attention.k.data() + r * kv;
        float* v = scratch.attention.v.data() + r * kv;
        const std::uint32_t* row_pos = d_pos + r;
        LaunchPerHeadRMSNorm(q,
                             static_cast<const float*>(layer.attn_q_norm.data),
                             q, heads, head_dim, eps, arena_.stream);
        LaunchPerHeadRMSNorm(k,
                             static_cast<const float*>(layer.attn_k_norm.data),
                             k, kv_heads, head_dim, eps, arena_.stream);
        LaunchRoPE(q, k, heads, kv_heads, head_dim, rotary_dim, row_pos,
                   rope_theta, arena_.stream, nullptr);  // LFM2 (NEOX)
        if (kv_f16) {                                    // LFM2
          Require(LaunchLfm2WriteKvDevF16(
              k, v, k_f16, v_f16, config.Lfm2KindIndex(l), row_pos, max_ctx,
              kv_heads, head_dim, arena_.stream));
          Require(LaunchLfm2DecodeAttentionF16(
              q, k_f16, v_f16, scratch.ssm.out.data() + r * attn,
              config.Lfm2KindIndex(l), row_pos, max_ctx, heads, kv_heads,
              head_dim, 32, arena_.d_lfm2_attn_partial, arena_.stream));
        } else {
          Require(LaunchLfm2WriteKvDev(
              k, v, arena_.d_kv_cache, v_cache, config.Lfm2KindIndex(l),
              row_pos, max_ctx, kv_heads, head_dim, arena_.stream));
          Require(LaunchLfm2DecodeAttention(
              q, arena_.d_kv_cache, v_cache, scratch.ssm.out.data() + r * attn,
              config.Lfm2KindIndex(l), row_pos, max_ctx, heads, kv_heads,
              head_dim, 32, arena_.d_lfm2_attn_partial, arena_.stream));
        }
      }
      LaunchVerifyProjection(
          layer.attn_output, scratch.ssm.out.data(),
          scratch.attention.output.data(), rows, H, attn, arena_.stream,
          DecodeSingleIntegerPath(layer.attn_output, H, attn));
    }
    for (std::size_t r = 0; r < rows; ++r) {
      Require(LaunchLfm2AddRMSNorm(  // LFM2
          scratch.decode.hidden.data() + r * H,
          scratch.attention.output.data() + r * H,
          static_cast<const float*>(layer.ffn_norm.data),
          scratch.decode.normed.data() + r * H, static_cast<std::uint32_t>(H),
          eps, arena_.stream));
    }
    if (!layer.is_moe) {  // LFM2 dense lead layer
      LaunchFfnActivation(layer, scratch, rows, I, H, arena_.stream);
      LaunchVerifyProjection(layer.ffn_down, scratch.ffn.activation.data(),
                             scratch.ffn.out.data(), rows, H, I, arena_.stream,
                             DecodeSingleIntegerPath(layer.ffn_down, H, I));
    } else {  // LFM2 MoE layer
      for (std::size_t r = 0; r < rows; ++r) {
        Require(LaunchLfm2MoeRoute(
            scratch.decode.normed.data() + r * H,
            static_cast<const float*>(layer.ffn_gate_inp.data),
            static_cast<const float*>(layer.exp_probs_b.data),
            static_cast<std::uint32_t>(H), n_expert, n_used,
            arena_.d_moe_logits + r * n_expert, arena_.d_moe_ids + r * n_used,
            arena_.d_moe_weights + r * n_used, arena_.stream));
      }
      const bool verify_stock = !IsRocmFp4(layer.ffn_gate_exps.type) ||
                                !IsRocmFp4(layer.ffn_up_exps.type) ||
                                !IsRocmFp4(layer.ffn_down_exps.type);
      if (verify_stock) {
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
          if (!quant::StockExpertsEnsure(&arena_.stock_experts,
                                         arena_.GetMaxBatch(), n_used, n_expert,
                                         static_cast<std::uint32_t>(H),
                                         static_cast<std::uint32_t>(expert_ff),
                                         static_cast<std::uint32_t>(H),
                                         static_cast<std::uint32_t>(expert_ff),
                                         quant::StockActivation::kSwiGlu,
                                         arena_.stream, &stock_error)) {
            throw std::runtime_error("lfm2moe stock experts failed: " +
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
          stock_args.rows_device = scratch.decode.normed.data();
          stock_args.rows = static_cast<std::uint32_t>(rows);
          stock_args.slots = n_used;
          stock_args.n_experts = n_expert;
          stock_args.out_device = scratch.ffn.out.data();
          stock_args.activation = quant::StockActivation::kSwiGlu;
          stock_args.stream = arena_.stream;
          if (!quant::StockExpertsRun(&arena_.stock_experts, stock_args,
                                      &stock_error)) {
            throw std::runtime_error("lfm2moe stock experts failed: " +
                                     stock_error);
          }
        } else {
          if (arena_.d_moe_gate_e == nullptr ||
              arena_.d_moe_slot_y == nullptr ||
              arena_.d_moe_shexp_y == nullptr || arena_.d_moe_sig == nullptr) {
            throw std::runtime_error("lfm2moe verify K-quant scratch missing");
          }
          if (rows > 512) {
            throw std::runtime_error("lfm2moe verify batch exceeds K-quant R");
          }
          if (hipMemsetAsync(arena_.d_moe_shexp_y, 0, rows * H * sizeof(float),
                             arena_.stream) != hipSuccess ||
              hipMemsetAsync(arena_.d_moe_sig, 0, rows * sizeof(float),
                             arena_.stream) != hipSuccess) {
            throw std::runtime_error("lfm2moe verify experts failed");
          }
          for (std::size_t r = 0; r < rows; ++r) {
            if (qfn_mmq_moe_gated_vec(
                    static_cast<int>(layer.ffn_gate_exps.type),
                    layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                    scratch.decode.normed.data() + r * H,
                    arena_.d_moe_ids + r * n_used, arena_.d_moe_gate_e,
                    static_cast<int>(expert_ff), static_cast<int>(H), 1,
                    static_cast<int>(n_expert), static_cast<int>(n_used),
                    arena_.stream) != 0) {
              throw std::runtime_error("lfm2moe verify experts failed");
            }
            if (qfn_mmq_moe_vec(
                    static_cast<int>(layer.ffn_down_exps.type),
                    layer.ffn_down_exps.data, arena_.d_moe_gate_e,
                    arena_.d_moe_ids + r * n_used, arena_.d_moe_slot_y,
                    static_cast<int>(H), static_cast<int>(expert_ff), n_used,
                    static_cast<int>(n_expert), 1, arena_.stream) != 0) {
              throw std::runtime_error("lfm2moe verify experts failed");
            }
            if (LaunchQwenMoeCombineSlots(
                    arena_.d_moe_slot_y, arena_.d_moe_weights + r * n_used,
                    arena_.d_moe_shexp_y + r * H, arena_.d_moe_sig + r,
                    static_cast<int>(n_used), static_cast<int>(H), 1,
                    scratch.ffn.out.data() + r * H, arena_.stream) != 0) {
              throw std::runtime_error("lfm2moe verify combine failed");
            }
          }
        }
      } else if (superroc_fp4_expert_ffn_dev_batch(
                     static_cast<int>(layer.ffn_gate_exps.type),
                     layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                     layer.ffn_down_exps.data, scratch.decode.normed.data(),
                     arena_.d_moe_ids, arena_.d_moe_weights,
                     static_cast<int>(rows), static_cast<int>(n_used),
                     static_cast<int>(n_expert), static_cast<int>(H),
                     static_cast<int>(expert_ff), 0.0F, scratch.ffn.out.data(),
                     arena_.stream) != SUPERROC_FP4_OK) {
        for (std::size_t r = 0; r < rows; ++r) {
          if (superroc_fp4_expert_ffn_dev(
                  static_cast<int>(layer.ffn_gate_exps.type),
                  layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                  layer.ffn_down_exps.data,
                  scratch.decode.normed.data() + r * H,
                  arena_.d_moe_ids + r * n_used,
                  arena_.d_moe_weights + r * n_used, static_cast<int>(n_used),
                  static_cast<int>(n_expert), static_cast<int>(H),
                  static_cast<int>(expert_ff), 0.0F,
                  scratch.ffn.out.data() + r * H,
                  arena_.stream) != SUPERROC_FP4_OK) {
            throw std::runtime_error("lfm2moe decode experts failed");
          }
        }
      }
    }
    // LFM2: residual + the next RMSNorm (next layer's attn_norm, or
    // output_norm after the last layer).
    const float* next_norm =
        l + 1U < config.num_layers
            ? static_cast<const float*>(weights_.layers[l + 1U].attn_norm.data)
            : static_cast<const float*>(weights_.output_norm.data);
    for (std::size_t r = 0; r < rows; ++r) {
      Require(LaunchLfm2AddRMSNorm(
          scratch.decode.hidden.data() + r * H, scratch.ffn.out.data() + r * H,
          next_norm, scratch.decode.normed.data() + r * H,
          static_cast<std::uint32_t>(H), eps, arena_.stream));
    }
    // DSpark tap: the layer output is the hidden state the drafter's
    // feature-fusion encoder consumes (same point as the Qwen paths).
    if (capture_prompt_hidden_) {
      if (const auto tap = arena_.GetTargetLayerCaptureIndex(l);
          tap.has_value()) {
        float* const destination = feature_buffer + (*tap * H);
        HIP_CHECK(hipMemcpy2DAsync(destination, feature_width * sizeof(float),
                                   scratch.decode.hidden.data(),
                                   H * sizeof(float), H * sizeof(float), rows,
                                   hipMemcpyDeviceToDevice, arena_.stream));
      }
    }
  }

  if (capture_prompt_hidden_) {  // LFM2 (feature rows leave before the head)
    if (captured_layer_count > 0) {
      HIP_CHECK(hipMemcpyAsync(h_verification_hidden_.data(), feature_buffer,
                               rows * feature_width * sizeof(float),
                               hipMemcpyDeviceToHost, arena_.stream));
      HIP_CHECK(hipMemcpyAsync(arena_.d_target_layer_features,
                               feature_buffer + (rows - 1) * feature_width,
                               feature_width * sizeof(float),
                               hipMemcpyDeviceToDevice, arena_.stream));
    } else {
      HIP_CHECK(hipMemcpyAsync(
          h_verification_hidden_.data(), scratch.decode.hidden.data(),
          rows * H * sizeof(float), hipMemcpyDeviceToHost, arena_.stream));
    }
  }
  // LFM2: normed already holds output_norm(hidden) of every row.
  if (std::vector<tokenization::TokenId> tokens(rows); !capture_logits) {
    const HeadPart part{this, rows};
    if (RunTwoStageHead({&part, 1}, true, scratch.decode.normed.data(), tokens,
                        arena_.stream)) {
      last_hidden_offset_ = (rows - 1) * H;
      lfm2_rows_verified_ = true;
      return tokens;
    }
  }
  LaunchVerifyProjection(
      weights_.output, scratch.decode.normed.data(), logits_buffer, rows,
      vocab_size, H, arena_.stream,
      DecodeSingleIntegerPath(weights_.output, vocab_size, H));
  auto* const d_out_tokens = scratch.decode.prompt_tokens.data();
  LaunchBatchedGPUArgmax(logits_buffer, d_out_tokens, rows, vocab_size,
                         scratch.ffn.out, arena_.stream);
  std::vector<tokenization::TokenId> host_predictions(rows, 0);
  HIP_CHECK(hipMemcpyAsync(host_predictions.data(), d_out_tokens,
                           rows * sizeof(tokenization::TokenId),
                           hipMemcpyDeviceToHost, arena_.stream));
  if (capture_logits) {
    h_verification_logits_.resize(rows * vocab_size);
    HIP_CHECK(hipMemcpyAsync(h_verification_logits_.data(), logits_buffer,
                             rows * vocab_size * sizeof(float),
                             hipMemcpyDeviceToHost, arena_.stream));
  }
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  std::vector<tokenization::TokenId> predictions;
  predictions.reserve(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    predictions.push_back(
        CheckedSampleToken(host_predictions[r], config.vocab_size));
  }
  last_hidden_offset_ = (rows - 1) * H;
  lfm2_rows_verified_ = true;
  return predictions;
}

// Flint: speculative verification for flint, rows 2..8. The projections run
// once for all rows through the verify_m intercepts (shared weight reads);
// the KV write and the attention stay per row and in row order, because each
// row reads the K/V entries the row before it wrote. Every kernel and its
// arguments are the row's exact decode launches (ExecuteFlintDecodeStep), so
// logits are bit-identical to walking the chunk token by token.
std::vector<tokenization::TokenId>
QwenGpuExecutor::ForwardFlintVerificationRows(
    std::span<const tokenization::TokenId> tokens, std::uint32_t start_pos,
    bool capture_logits) {
  CheckReset();
  if (vision_input_.Bytes() != 0) {
    throw std::runtime_error("flint vision is not supported");
  }
  const auto& config = weights_.config;
  if (!config.flint) {
    throw std::runtime_error("flint verify called for a non-flint config");
  }
  if (config.minicpm5) {
    // The rows pass has no attention gate and applies q/k norms and sinks.
    throw std::runtime_error("flint verify does not serve minicpm5_moe");
  }
  if (arena_.d_kv_cache == nullptr) {
    throw std::runtime_error("flint verify requires the fp32 KV cache");
  }
  const std::size_t rows = tokens.size();
  if (start_pos > arena_.GetMaxContext() ||
      rows > arena_.GetMaxContext() - start_pos) {
    throw std::length_error("flint verify exceeds the GPU context length");
  }
  last_verification_rows_ = rows;
  verification_kept_.Clear();
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  replaying_ssm_state_ = false;
  arena_.DisableSsmReplayCapture();
  EnsureVerificationLogits(rows);
  std::optional<DirectStep> direct_step;
  if (rows <= 16)
    direct_step.emplace(arena_.stream);

  const std::size_t H = config.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t I = config.intermediate_size;
  const std::size_t S = config.expert_shared_feed_forward_length;
  const float eps = config.norm_eps_pre;
  const auto scratch = arena_.GetScratchView(rows);
  if (scratch.decode.hidden.size() < rows * H ||
      scratch.decode.normed.size() < rows * H ||
      scratch.attention.q.size() < rows * attn ||
      scratch.attention.k.size() < rows * kv ||
      scratch.attention.v.size() < rows * kv ||
      scratch.ssm.out.size() < rows * std::max(H, attn) ||
      scratch.attention.output.size() < rows * H ||
      scratch.ffn.activation.size() < rows * std::max(I, S) ||
      scratch.ffn.gate.size() < rows * S || scratch.ffn.up.size() < rows * S ||
      scratch.ffn.out.size() < rows * H ||
      scratch.decode.prompt_tokens.size() < rows) {
    throw std::runtime_error("flint verify scratch is short");
  }

  const std::size_t vocab_size = config.vocab_size;
  const std::size_t captured_layer_count =
      arena_.GetTargetLayerCapture().size();
  const std::size_t feature_width = captured_layer_count * H;
  const std::size_t feature_elements =
      capture_prompt_hidden_ ? rows * feature_width : 0;
  const std::size_t feature_rows =
      feature_elements / vocab_size + (feature_elements % vocab_size != 0);
  // The head writes the rows' logits into the same buffer that held the
  // drafter features, exactly as the single-session ForwardVerificationBatch
  // does: the features leave for the host and the tap plane before it runs.
  if (capture_prompt_hidden_) {
    EnsureVerificationLogits(std::max(rows, feature_rows));
    h_verification_hidden_.resize(rows * (feature_width ? feature_width : H));
  }
  auto* const feature_buffer = d_verification_logits_;

  std::vector<std::uint32_t> host_rows(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    host_rows[r] = static_cast<std::uint32_t>(tokens[r]);
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_rows.data(), rows * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));
  LaunchBatchedEmbeddingLookup(
      weights_.token_embd.data, weights_.token_embd.type,
      scratch.decode.prompt_tokens.data(), scratch.decode.hidden.data(), rows,
      H, arena_.stream);
  // Flint: the decode step norms the embedded rows before layer 0, unlike
  // LFM2. The positions below replace the token ids so every row carries its
  // own d_pos word, as the decode step's pair does.
  if (config.num_layers != 0) {
    for (std::size_t r = 0; r < rows; ++r) {
      LaunchRMSNorm(
          scratch.decode.hidden.data() + r * H,
          static_cast<const float*>(weights_.layers[0].attn_norm.data),
          scratch.decode.normed.data() + r * H, static_cast<std::uint32_t>(H),
          eps, arena_.stream);
    }
  }
  for (std::size_t r = 0; r < rows; ++r) {
    host_rows[r] = start_pos + static_cast<std::uint32_t>(r);
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_rows.data(), rows * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));
  const std::uint32_t* d_pos = scratch.decode.prompt_tokens.data();
  // Flint mirrored ring: one slot word per row beside the positions; row r
  // of a ringed window layer stores at base + r.
  const std::uint32_t* d_slot = nullptr;
  if (arena_.FlintRingHalf() != 0U) {
    if (arena_.d_flint_ring_slot == nullptr) {
      throw std::runtime_error("flint verify has no ring slot buffer");
    }
    const std::uint32_t base = arena_.FlintRingSlot(start_pos);
    for (std::size_t r = 0; r < rows; ++r) {
      host_rows[r] = base + static_cast<std::uint32_t>(r);
    }
    HIP_CHECK(hipMemcpyAsync(arena_.d_flint_ring_slot, host_rows.data(),
                             rows * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, arena_.stream));
    d_slot = arena_.d_flint_ring_slot;
  }

  const std::uint32_t heads = config.num_attention_heads;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const std::uint32_t rotary_dim = config.rotary_dim;
  const float rope_theta = config.rope_theta;
  const std::uint32_t n_expert = config.expert_count;
  const std::uint32_t n_used = config.expert_used_count;
  const std::uint32_t expert_ff = config.expert_feed_forward_length;
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    // Flint mirrored ring: a ringed window layer stores at its slot words
    // with its own base pointers.
    const auto cache = arena_.FlintRingCache(l, d_pos, d_slot);
    const auto& layer = weights_.layers[l];
    const float* next_norm =
        l + 1U < config.num_layers
            ? static_cast<const float*>(weights_.layers[l + 1U].attn_norm.data)
            : static_cast<const float*>(weights_.output_norm.data);
    // SUPERROC_FLINT_ROWS_FUSED: the launches of the one-token step for two to
    // four rows of a mixture layer. A refused launch queues nothing and the
    // separate launches below run in its place.
    const void* const router_f16 =
        arena_.d_flint_router_f16 != nullptr
            ? static_cast<const char*>(arena_.d_flint_router_f16) +
                  static_cast<std::size_t>(l) * n_expert * H * 2U
            : nullptr;
    // A ROCmFP5 attn_output takes its own launch for two to eight rows; above
    // four the experts behind it run their separate launches.
    const bool oproj_fp5 = IsFlintFp5(layer.attn_output.type);
    const bool fused_rows =
        FlintRowsFusedEnabled() && !config.cohere2moe && layer.is_moe &&
        rows >= 2 && rows <= (oproj_fp5 ? kFlintFp5Rows : 4) &&
        router_f16 != nullptr && FlintFuseRouterEnabled() &&
        FlintVerifyRowsRouterOn() && FlintVerifyRowsSharedExpertOn() &&
        (layer.attn_output.type == core::GgmlType::kQ8_0 || oproj_fp5) &&
        layer.ffn_gate_shexp.type == core::GgmlType::kQ8_0 &&
        layer.ffn_up_shexp.type == core::GgmlType::kQ8_0 &&
        layer.ffn_down_shexp.type == core::GgmlType::kQ8_0 &&
        IsRocmFp4(layer.ffn_gate_exps.type) &&
        layer.ffn_up_exps.type == layer.ffn_gate_exps.type &&
        layer.ffn_down_exps.type == layer.ffn_gate_exps.type;
    bool expert_x_ready = false;  // the experts' Q8_1 input rows are written
    bool ffn_head_done = false;   // router, shared gate and up
    bool layer_ended = false;     // hidden and the next norm are written
    // Flint: with ROCmFP4 q/k/v the group quantises normed once and shares
    // that Q8 copy, the same quant and matvec kernels the decode step's slot
    // path runs; any refusal falls back per tensor to the launches LaunchGEMV
    // serves decode.
    const bool shared_qkv = IsRocmFp4(layer.attn_q.type) &&
                            IsRocmFp4(layer.attn_k.type) &&
                            IsRocmFp4(layer.attn_v.type) &&
                            RocmFp4ShapeOk(attn, H) && RocmFp4ShapeOk(kv, H);
    // SUPERROC_FLINT_QKV_HEADS: q/k/v, the q/k norm, the rope and the cache
    // writes of all rows in one launch.
    const void* const qkv_w[3] = {layer.attn_q.data, layer.attn_k.data,
                                  layer.attn_v.data};
    const std::uint32_t* d_slot_rows = cache.ring_rows != 0U ? d_slot : nullptr;
    void* kv_f16_rows =
        ((FlintKv16DecodeEnabled() && arena_.d_glimmer_kv_f16 != nullptr) ||
         (FlintKv8DecodeEnabled() && arena_.d_flint_kv8_values != nullptr &&
          arena_.d_flint_kv8_scales != nullptr))
            ? cache.f16
            : nullptr;
    const bool qkv_heads =
        FlintQkvHeadsEnabled() && FlintVrowsGroupEnabled() &&
            FlintFuseQkRopeEnabled() && !config.cohere2moe && rows >= 2 &&
            rows <= 4 && layer.attn_q.type == core::GgmlType::kQ8_0 &&
            layer.attn_k.type == core::GgmlType::kQ8_0 &&
            layer.attn_v.type == core::GgmlType::kQ8_0 &&
            LaunchFlintQkvHeads(
                qkv_w, scratch.decode.normed.data(), H,
                scratch.attention.q.data(), scratch.attention.k.data(),
                scratch.attention.v.data(),
                static_cast<const float*>(layer.attn_q_norm.data),
                static_cast<const float*>(layer.attn_k_norm.data), cache.k,
                cache.v, kv_f16_rows, cache.layer, d_pos,
                static_cast<std::uint32_t>(rows), config.LayerUsesRope(l),
                cache.max_context, heads, kv_heads, head_dim, rotary_dim,
                rope_theta, eps, cache.plane, arena_.stream, d_slot_rows,
                cache.ring_rows)
                .ok ||
        // The same launch with q, k and v in ROCmFP5 blocks, two to eight
        // rows.
        (IsFlintFp5(layer.attn_q.type) && IsFlintFp5(layer.attn_k.type) &&
         IsFlintFp5(layer.attn_v.type) && FlintQkvHeadsEnabled() &&
         FlintVrowsGroupEnabled() && FlintFuseQkRopeEnabled() &&
         !config.cohere2moe && rows >= 2 && rows <= kFlintFp5Rows &&
         LaunchFlintQkvHeadsFp5(
             qkv_w, scratch.decode.normed.data(), H, scratch.attention.q.data(),
             scratch.attention.k.data(), scratch.attention.v.data(),
             static_cast<const float*>(layer.attn_q_norm.data),
             static_cast<const float*>(layer.attn_k_norm.data), cache.k,
             cache.v, kv_f16_rows, cache.layer, d_pos,
             static_cast<std::uint32_t>(rows), config.LayerUsesRope(l),
             cache.max_context, heads, kv_heads, head_dim, rotary_dim,
             rope_theta, eps, cache.plane, arena_.stream, d_slot_rows,
             cache.ring_rows)
             .ok);
    if (qkv_heads) {
      // Ran in the launch above.
    } else if (config.cohere2moe) {
      for (std::size_t r = 0; r < rows; ++r) {
        LaunchGEMV(layer.attn_q.data, layer.attn_q.type,
                   scratch.decode.normed.data() + r * H,
                   scratch.attention.q.data() + r * attn, attn, H,
                   arena_.stream);
        LaunchGEMV(layer.attn_k.data, layer.attn_k.type,
                   scratch.decode.normed.data() + r * H,
                   scratch.attention.k.data() + r * kv, kv, H, arena_.stream);
        LaunchGEMV(layer.attn_v.data, layer.attn_v.type,
                   scratch.decode.normed.data() + r * H,
                   scratch.attention.v.data() + r * kv, kv, H, arena_.stream);
      }
    } else if (!shared_qkv ||
               !TryLaunchVerifyIntegerGroup(
                   {{&layer.attn_q, scratch.attention.q.data(), attn},
                    {&layer.attn_k, scratch.attention.k.data(), kv},
                    {&layer.attn_v, scratch.attention.v.data(), kv}},
                   scratch.decode.normed.data(), rows, H, arena_.stream)) {
      // SUPERROC_FLINT_VROWS_GROUP: the Q8_0 q/k/v projections share one
      // normed activation and the small-batch Q8_0 route the three calls
      // below take; the grouped form writes the same rows in one launch.
      if (FlintVrowsGroupEnabled() &&
          layer.attn_q.type == core::GgmlType::kQ8_0 &&
          layer.attn_k.type == core::GgmlType::kQ8_0 &&
          layer.attn_v.type == core::GgmlType::kQ8_0 &&
          SupportsExactSharedProjection(layer.attn_q.type) &&
          SupportsExactSharedProjection(layer.attn_k.type) &&
          SupportsExactSharedProjection(layer.attn_v.type) &&
          TryLaunchFlintVerifyQ8Group(
              layer.attn_q.data, scratch.attention.q.data(), attn,
              layer.attn_k.data, scratch.attention.k.data(), kv,
              layer.attn_v.data, scratch.attention.v.data(), kv,
              scratch.decode.normed.data(), rows, H, arena_.stream)) {
        // Grouped: q, k and v written by the one launch above.
      } else {
        LaunchFlintAttnProjection(
            layer.attn_q, scratch.decode.normed.data(),
            scratch.attention.q.data(), rows, attn, H, arena_.stream,
            DecodeSingleIntegerPath(layer.attn_q, attn, H), "attn_q");
        LaunchFlintAttnProjection(
            layer.attn_k, scratch.decode.normed.data(),
            scratch.attention.k.data(), rows, kv, H, arena_.stream,
            DecodeSingleIntegerPath(layer.attn_k, kv, H), "attn_k");
        LaunchFlintAttnProjection(
            layer.attn_v, scratch.decode.normed.data(),
            scratch.attention.v.data(), rows, kv, H, arena_.stream,
            DecodeSingleIntegerPath(layer.attn_v, kv, H), "attn_v");
      }
    }
    // Row order matters: row r reads the K/V rows the rows before it wrote.
    // With the rows attention every row's K/V is written first; row r still
    // reads only positions up to its own, so it sees the same entries.
    const float* sinks = config.cohere2moe
                             ? nullptr
                             : static_cast<const float*>(layer.attn_sinks.data);
    const bool rows_attn =
        FlintVerifyRowsAttentionOn() && FlintSplitKEnabled() &&
        FlintKv16DecodeEnabled() && arena_.d_glimmer_kv_f16 != nullptr &&
        !(FlintKv8DecodeEnabled() && arena_.d_flint_kv8_values != nullptr &&
          arena_.d_flint_kv8_scales != nullptr);
    // With the one-token step's fused q/k norm + rope + KV write switched on,
    // all rows take that same kernel body in one launch.
    const bool rows_prep =
        qkv_heads ||
        (!config.cohere2moe && FlintFuseQkRopeEnabled() &&
         LaunchFlintFusedQkRopeRows(
             scratch.attention.q.data(), scratch.attention.k.data(),
             scratch.attention.v.data(),
             static_cast<const float*>(layer.attn_q_norm.data),
             static_cast<const float*>(layer.attn_k_norm.data), cache.k,
             cache.v, kv_f16_rows, cache.layer, d_pos,
             static_cast<std::uint32_t>(rows),
             config.LayerUsesRope(l) ? 1U : 0U, cache.max_context, heads,
             kv_heads, head_dim, rotary_dim, rope_theta, eps, cache.plane,
             arena_.stream, d_slot_rows, cache.ring_rows)
             .ok);
    for (std::size_t r = 0; r < rows; ++r) {
      float* q = scratch.attention.q.data() + r * attn;
      float* k = scratch.attention.k.data() + r * kv;
      float* v = scratch.attention.v.data() + r * kv;
      const std::uint32_t* row_pos = cache.pos + r;
      const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(r);
      // Flint mirrored ring: host-side writers take the slot.
      const std::uint32_t slot = arena_.FlintRingHostPos(l, pos);
      const bool kv16 = (FlintKv16DecodeEnabled() ||
                         (config.cohere2moe && Cohere2MoeKvF16Enabled())) &&
                        arena_.d_glimmer_kv_f16 != nullptr;
      // K2 int8 takes precedence over KV16 for the reader; writes keep the
      // F16 plane fresh too so prefill WMMA (which reads it) stays valid.
      const bool kv8 = FlintKv8DecodeEnabled() &&
                       arena_.d_flint_kv8_values != nullptr &&
                       arena_.d_flint_kv8_scales != nullptr;
      if (!rows_prep) {
        if (!config.cohere2moe) {
          LaunchPerHeadRMSNorm(
              q, static_cast<const float*>(layer.attn_q_norm.data), q, heads,
              head_dim, eps, arena_.stream);
          LaunchPerHeadRMSNorm(
              k, static_cast<const float*>(layer.attn_k_norm.data), k, kv_heads,
              head_dim, eps, arena_.stream);
        }
        if (config.LayerUsesRope(l)) {
          // Flint mirrored ring: rope turns the true position (d_pos), the
          // slot in row_pos is only the store/read index.
          const std::uint32_t* rope_pos = d_pos + r;
          if (config.cohere2moe) {
            LaunchRoPENorm(q, k, heads, kv_heads, head_dim, rotary_dim,
                           rope_pos, rope_theta, arena_.stream);
          } else {
            LaunchRoPE(q, k, heads, kv_heads, head_dim, rotary_dim, rope_pos,
                       rope_theta, arena_.stream, nullptr);
          }
        }
        if (config.cohere2moe) {
          Require(LaunchFlintWriteKvDevPos(
              k, v, cache.k, cache.v, cache.layer, row_pos, cache.max_context,
              kv_heads, head_dim, arena_.stream, cache.ring_rows));
          if (kv16 || kv8) {
            Require(LaunchFlintWriteKvF16DevPos(
                k, v, cache.f16, cache.layer, row_pos, cache.max_context,
                kv_heads, head_dim, cache.plane, arena_.stream,
                cache.ring_rows));
          }
        } else {
          Require(LaunchGlimmerWriteKv(k, v, cache.k, cache.v, cache.layer,
                                       slot, cache.max_context, kv_heads,
                                       head_dim, kv, cache.plane, arena_.stream,
                                       0, cache.ring_rows));
          if (kv16 || kv8) {
            Require(LaunchFlintWriteKvF16(
                k, v, cache.f16, cache.layer, slot, cache.max_context, kv_heads,
                head_dim, cache.plane, arena_.stream, cache.ring_rows));
          }
        }
      }
      if (kv8) {
        if (config.cohere2moe) {
          Require(LaunchFlintWriteKvI8DevPos(
              k, v, cache.i8, cache.scales, cache.layer, row_pos,
              cache.max_context, kv_heads, head_dim, cache.plane,
              cache.scale_plane, arena_.stream, cache.ring_rows));
        } else {
          Require(LaunchFlintWriteKvI8(
              k, v, cache.i8, cache.scales, cache.layer, slot,
              cache.max_context, kv_heads, head_dim, cache.plane,
              cache.scale_plane, arena_.stream, cache.ring_rows));
        }
      }
      if (rows_attn) {
        continue;  // attention below, all rows in shared launches
      }
      if (FlintSplitKEnabled()) {
        // Split counts settable (unset = 32 / 16). AUTO picks the
        // full-layer count from the host row pos (window keeps 16).
        const std::uint32_t n_splits = config.LayerSwaWindow(l) == 0U
                                           ? FlintSplitsFullForPos(pos)
                                           : FlintSplitsSwaForPos(pos);
        if (kv8) {
          const void* k_i8 = cache.i8;
          const void* v_i8 =
              static_cast<const std::int8_t*>(k_i8) + cache.plane;
          const float* k_sc = cache.scales;
          const float* v_sc = k_sc + cache.scale_plane;
          Require(LaunchFlintDecodeAttentionI8(
              q, k_i8, k_sc, v_i8, v_sc, scratch.ssm.out.data() + r * attn,
              cache.layer, row_pos, config.LayerSwaWindow(l), cache.max_context,
              heads, kv_heads, head_dim, n_splits, arena_.d_lfm2_attn_partial,
              sinks, arena_.stream));
        } else if (kv16) {
          const void* k_f16 = cache.f16;
          const void* v_f16 =
              static_cast<const std::uint16_t*>(k_f16) + cache.plane;
          Require(LaunchFlintDecodeAttentionF16(
              q, k_f16, v_f16, scratch.ssm.out.data() + r * attn, cache.layer,
              row_pos, config.LayerSwaWindow(l), cache.max_context, heads,
              kv_heads, head_dim, n_splits, arena_.d_lfm2_attn_partial, sinks,
              arena_.stream));
        } else {
          Require(LaunchFlintDecodeAttention(
              q, cache.k, cache.v, scratch.ssm.out.data() + r * attn,
              cache.layer, row_pos, config.LayerSwaWindow(l), cache.max_context,
              heads, kv_heads, head_dim, n_splits, arena_.d_lfm2_attn_partial,
              sinks, arena_.stream));
        }
      } else {
        Require(LaunchGlimmerWindowAttention(
            q, nullptr, cache.k, cache.v, scratch.ssm.out.data() + r * attn,
            cache.layer, slot, config.LayerSwaWindow(l), cache.max_context,
            heads, kv_heads, head_dim, attn, 0, cache.plane,
            scratch.ssm.out.size() - r * attn, arena_.stream, sinks));
      }
    }
    if (rows_attn) {
      // Consecutive rows with the same split count share one launch (as
      // many as the partial buffer holds); a refused form, or a
      // different count, falls back to the one-token launch for that row.
      const void* k_f16 = cache.f16;
      const void* v_f16 =
          static_cast<const std::uint16_t*>(k_f16) + cache.plane;
      const std::uint32_t window = config.LayerSwaWindow(l);
      const auto splits_at = [&](std::size_t r) {
        const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(r);
        return window == 0U ? FlintSplitsFullForPos(pos)
                            : FlintSplitsSwaForPos(pos);
      };
      std::size_t r0 = 0;
      while (r0 < rows) {
        const std::uint32_t n_splits = splits_at(r0);
        std::size_t r1 = r0 + 1;
        while (r1 < rows && splits_at(r1) == n_splits &&
               (r1 - r0 + 1) * n_splits <= kFlintAttnPartialSplits) {
          ++r1;
        }
        const bool shared =
            r1 - r0 >= 2 &&
            LaunchFlintDecodeAttentionF16Rows(
                scratch.attention.q.data() + r0 * attn, k_f16, v_f16,
                scratch.ssm.out.data() + r0 * attn, cache.layer, cache.pos + r0,
                static_cast<std::uint32_t>(r1 - r0), window, cache.max_context,
                heads, kv_heads, head_dim, n_splits, arena_.d_lfm2_attn_partial,
                sinks, arena_.stream)
                .ok;
        if (!shared) {
          for (std::size_t r = r0; r < r1; ++r) {
            Require(LaunchFlintDecodeAttentionF16(
                scratch.attention.q.data() + r * attn, k_f16, v_f16,
                scratch.ssm.out.data() + r * attn, cache.layer, cache.pos + r,
                window, cache.max_context, heads, kv_heads, head_dim,
                splits_at(r), arena_.d_lfm2_attn_partial, sinks,
                arena_.stream));
          }
        }
        r0 = r1;
      }
    }
    if (config.cohere2moe) {
      for (std::size_t r = 0; r < rows; ++r) {
        LaunchGEMV(layer.attn_output.data, layer.attn_output.type,
                   scratch.ssm.out.data() + r * attn,
                   scratch.attention.output.data() + r * H, H, attn,
                   arena_.stream);
      }
    } else {
      std::int8_t* expert_qs = nullptr;
      float* expert_ds = nullptr;
      expert_x_ready =
          fused_rows &&
          superroc_fp4_rows_x_map(static_cast<int>(rows), static_cast<int>(H),
                                  &expert_qs, &expert_ds,
                                  arena_.stream) == SUPERROC_FP4_OK &&
          (oproj_fp5 ? TryLaunchFlintFp5RowsAddNormQ8
                     : TryLaunchQ8RowsAddNormQ8)(
              layer.attn_output.data, scratch.ssm.out.data(),
              scratch.attention.output.data(), rows, H, attn,
              scratch.decode.hidden.data(),
              static_cast<const float*>(layer.ffn_norm.data),
              scratch.decode.normed.data(), eps, expert_qs, expert_ds,
              arena_.stream);
      if (!expert_x_ready) {
        LaunchFlintAttnProjection(
            layer.attn_output, scratch.ssm.out.data(),
            scratch.attention.output.data(), rows, H, attn, arena_.stream,
            DecodeSingleIntegerPath(layer.attn_output, H, attn), "attn_output");
      }
    }
    // Flint: residual + ffn_norm, all rows in one launch of the same body.
    // North Mini Code: the parallel block has no second norm; the FFN
    // below reads the attention norm output directly.
    if (!config.cohere2moe && !expert_x_ready) {
      Require(LaunchLfm2AddRMSNormRows(
          scratch.decode.hidden.data(), scratch.attention.output.data(),
          static_cast<const float*>(layer.ffn_norm.data),
          scratch.decode.normed.data(), static_cast<std::uint32_t>(rows),
          static_cast<std::uint32_t>(H), eps, arena_.stream));
    }
    if (!layer.is_moe) {  // Flint dense layer
      if (config.cohere2moe) {
        for (std::size_t r = 0; r < rows; ++r) {
          LaunchFusedSwiGLUGEMV(
              layer.ffn_gate.data, layer.ffn_gate.type, layer.ffn_up.data,
              layer.ffn_up.type, scratch.decode.normed.data() + r * H,
              scratch.ffn.activation.data() + r * I, I, H, arena_.stream);
          LaunchGEMV(layer.ffn_down.data, layer.ffn_down.type,
                     scratch.ffn.activation.data() + r * I,
                     scratch.ffn.out.data() + r * H, H, I, arena_.stream);
        }
      } else {
        LaunchFfnActivation(layer, scratch, rows, I, H, arena_.stream);
        LaunchVerifyProjection(layer.ffn_down, scratch.ffn.activation.data(),
                               scratch.ffn.out.data(), rows, H, I,
                               arena_.stream,
                               DecodeSingleIntegerPath(layer.ffn_down, H, I));
      }
    } else if (config.cohere2moe) {  // North Mini Code MoE layer (no shared)
      const void* gate_f16_n =
          arena_.d_flint_router_f16 != nullptr
              ? static_cast<const char*>(arena_.d_flint_router_f16) +
                    static_cast<std::size_t>(l) * n_expert * H * 2U
              : nullptr;
      if (gate_f16_n == nullptr) {
        throw std::runtime_error("cohere2moe rows require the F16 router copy");
      }
      for (std::size_t r = 0; r < rows; ++r) {
        Require(LaunchCohere2MoeRouterF16(
            scratch.decode.normed.data() + r * H, gate_f16_n,
            static_cast<std::uint32_t>(H), n_expert, n_used,
            arena_.d_moe_logits + r * n_expert, arena_.d_moe_ids + r * n_used,
            arena_.d_moe_weights + r * n_used, arena_.stream));
      }
      const bool fp4_separate_n =
          !layer.ffn_gate_exps.empty() && IsRocmFp4(layer.ffn_gate_exps.type) &&
          IsRocmFp4(layer.ffn_up_exps.type) &&
          IsRocmFp4(layer.ffn_down_exps.type) &&
          layer.ffn_gate_exps.type == layer.ffn_up_exps.type &&
          layer.ffn_gate_exps.type == layer.ffn_down_exps.type;
      bool experts_done_n = false;
      if (fp4_separate_n) {
        experts_done_n = true;
        for (std::size_t r = 0; r < rows; ++r) {
          if (superroc_fp4_expert_ffn_dev(
                  static_cast<int>(layer.ffn_gate_exps.type),
                  layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                  layer.ffn_down_exps.data,
                  scratch.decode.normed.data() + r * H,
                  arena_.d_moe_ids + r * n_used,
                  arena_.d_moe_weights + r * n_used, static_cast<int>(n_used),
                  static_cast<int>(n_expert), static_cast<int>(H),
                  static_cast<int>(expert_ff), 0.0F,
                  scratch.ffn.out.data() + r * H,
                  arena_.stream) != SUPERROC_FP4_OK) {
            experts_done_n = false;
            break;
          }
        }
      }
      if (!experts_done_n) {
        std::vector<std::int32_t> h_ids(rows * n_used);
        std::vector<float> h_weights(rows * n_used);
        HIP_CHECK(hipMemcpyAsync(h_ids.data(), arena_.d_moe_ids,
                                 rows * n_used * sizeof(std::int32_t),
                                 hipMemcpyDeviceToHost, arena_.stream));
        HIP_CHECK(hipMemcpyAsync(h_weights.data(), arena_.d_moe_weights,
                                 rows * n_used * sizeof(float),
                                 hipMemcpyDeviceToHost, arena_.stream));
        HIP_CHECK(hipStreamSynchronize(arena_.stream));
        HIP_CHECK(hipMemsetAsync(scratch.ffn.out.data(), 0,
                                 rows * H * sizeof(float), arena_.stream));
        for (std::size_t r = 0; r < rows; ++r) {
          for (std::uint32_t j = 0; j < n_used; ++j) {
            const std::int32_t expert = h_ids[r * n_used + j];
            if (expert < 0 || static_cast<std::uint32_t>(expert) >= n_expert) {
              throw std::runtime_error("cohere2moe router id out of range");
            }
            const std::size_t e = static_cast<std::size_t>(expert);
            const void* gate_ptr = nullptr;
            const void* up_ptr = nullptr;
            core::GgmlType gate_type = layer.ffn_gate_exps.type;
            core::GgmlType up_type = layer.ffn_up_exps.type;
            if (!layer.ffn_gate_exps.empty()) {
              const std::size_t expert_bytes =
                  superroc::quant::EncodedSizeBytes(
                      layer.ffn_gate_exps.type,
                      static_cast<std::size_t>(H) * expert_ff);
              gate_ptr =
                  static_cast<const std::uint8_t*>(layer.ffn_gate_exps.data) +
                  e * expert_bytes;
              up_ptr =
                  static_cast<const std::uint8_t*>(layer.ffn_up_exps.data) +
                  e * expert_bytes;
            } else {
              const std::size_t half_bytes = superroc::quant::EncodedSizeBytes(
                  layer.ffn_gate_up_exps.type,
                  static_cast<std::size_t>(H) * expert_ff);
              const std::size_t expert_bytes = half_bytes * 2U;
              const auto* base =
                  static_cast<const std::uint8_t*>(layer.ffn_gate_up_exps.data);
              gate_ptr = base + e * expert_bytes;
              up_ptr = base + e * expert_bytes + half_bytes;
              gate_type = layer.ffn_gate_up_exps.type;
              up_type = layer.ffn_gate_up_exps.type;
            }
            const std::size_t down_bytes = superroc::quant::EncodedSizeBytes(
                layer.ffn_down_exps.type,
                static_cast<std::size_t>(expert_ff) * H);
            const void* down_ptr =
                static_cast<const std::uint8_t*>(layer.ffn_down_exps.data) +
                e * down_bytes;
            LaunchFusedSwiGLUGEMV(gate_ptr, gate_type, up_ptr, up_type,
                                  scratch.decode.normed.data() + r * H,
                                  scratch.ffn.activation.data() + r * expert_ff,
                                  expert_ff, H, arena_.stream);
            LaunchGEMV(down_ptr, layer.ffn_down_exps.type,
                       scratch.ffn.activation.data() + r * expert_ff,
                       scratch.ssm.out.data() + r * attn, H, expert_ff,
                       arena_.stream);
            Require(LaunchScaleInPlace(scratch.ssm.out.data() + r * attn,
                                       h_weights[r * n_used + j], H,
                                       arena_.stream));
            LaunchResidualAdd(scratch.ffn.out.data() + r * H,
                              scratch.ssm.out.data() + r * attn,
                              scratch.ffn.out.data() + r * H, H, arena_.stream);
          }
        }
      }
      // attention.output holds the attention branch; the shared combine
      // below adds it to the routed output, as the decode step does.
    } else {  // Flint MoE layer
      if (expert_x_ready) {
        ffn_head_done =
            LaunchFlintFfnHeadRows(
                scratch.decode.normed.data(), router_f16,
                static_cast<const float*>(layer.exp_probs_b.data),
                static_cast<std::uint32_t>(H), n_expert, n_used,
                static_cast<std::uint32_t>(rows), arena_.d_moe_logits,
                arena_.d_moe_ids, arena_.d_moe_weights,
                layer.ffn_gate_shexp.data, layer.ffn_up_shexp.data,
                scratch.ffn.activation.data(), S, arena_.stream)
                .ok;
      }
      if (ffn_head_done) {
        const superroc_fp4_layer_end end{
            layer.ffn_down_shexp.data,       scratch.ffn.activation.data(),
            scratch.attention.output.data(), static_cast<int>(S),
            scratch.decode.hidden.data(),    next_norm,
            scratch.decode.normed.data(),    eps};
        const int rc = superroc_fp4_expert_ffn_rows_end(
            static_cast<int>(layer.ffn_gate_exps.type),
            layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
            layer.ffn_down_exps.data, arena_.d_moe_ids, arena_.d_moe_weights,
            static_cast<int>(rows), static_cast<int>(n_used),
            static_cast<int>(n_expert), static_cast<int>(H),
            static_cast<int>(expert_ff), 0.0F, scratch.ffn.out.data(), &end,
            arena_.stream);
        if (rc != SUPERROC_FP4_OK && rc != SUPERROC_FP4_ERR_ARG) {
          throw std::runtime_error("flint expert rows failed");
        }
        layer_ended = rc == SUPERROC_FP4_OK;
      }
      // The ungated shared expert. Q8_0 gate/up/down: one read of each
      // matrix for all rows through the shared projections (the dense FFN
      // rows' form, bitwise each row's fused SwiGLU GEMV and GEMV). Other
      // types, or the switch off: the one-token step's launches per row.
      const bool shexp_rows =
          FlintVerifyRowsSharedExpertOn() &&
          layer.ffn_gate_shexp.type == core::GgmlType::kQ8_0 &&
          layer.ffn_up_shexp.type == core::GgmlType::kQ8_0 &&
          layer.ffn_down_shexp.type == core::GgmlType::kQ8_0;
      if (layer_ended) {
        // Ran in the fused launches above.
      } else if (shexp_rows) {
        // SUPERROC_FLINT_VROWS_GROUP: the shared gate/up Q8_0 projections
        // share one normed activation and the small-batch Q8_0 route the two
        // calls below take; the grouped form writes the same rows in one
        // launch (m2 = 0: two matrices).
        if (FlintVrowsGroupEnabled() &&
            layer.ffn_gate_shexp.type == core::GgmlType::kQ8_0 &&
            layer.ffn_up_shexp.type == core::GgmlType::kQ8_0 &&
            SupportsExactSharedProjection(layer.ffn_gate_shexp.type) &&
            SupportsExactSharedProjection(layer.ffn_up_shexp.type) &&
            TryLaunchFlintVerifyQ8Group(
                layer.ffn_gate_shexp.data, scratch.ffn.gate.data(), S,
                layer.ffn_up_shexp.data, scratch.ffn.up.data(), S, nullptr,
                nullptr, 0, scratch.decode.normed.data(), rows, H,
                arena_.stream)) {
          // Grouped: gate and up written by the one launch above.
        } else {
          LaunchVerifyProjection(
              layer.ffn_gate_shexp, scratch.decode.normed.data(),
              scratch.ffn.gate.data(), rows, S, H, arena_.stream, false);
          LaunchVerifyProjection(
              layer.ffn_up_shexp, scratch.decode.normed.data(),
              scratch.ffn.up.data(), rows, S, H, arena_.stream, false);
        }
        LaunchBatchedSwiGLUActivation(
            scratch.ffn.gate.data(), scratch.ffn.up.data(),
            scratch.ffn.activation.data(), nullptr, rows * S, arena_.stream);
        LaunchVerifyProjection(
            layer.ffn_down_shexp, scratch.ffn.activation.data(),
            scratch.attention.output.data(), rows, H, S, arena_.stream,
            DecodeSingleIntegerPath(layer.ffn_down_shexp, H, S));
      } else {
        for (std::size_t r = 0; r < rows; ++r) {
          LaunchFusedSwiGLUGEMV(
              layer.ffn_gate_shexp.data, layer.ffn_gate_shexp.type,
              layer.ffn_up_shexp.data, layer.ffn_up_shexp.type,
              scratch.decode.normed.data() + r * H,
              scratch.ffn.activation.data() + r * S, S, H, arena_.stream);
          LaunchGEMV(layer.ffn_down_shexp.data, layer.ffn_down_shexp.type,
                     scratch.ffn.activation.data() + r * S,
                     scratch.attention.output.data() + r * H, H, S,
                     arena_.stream);
        }
      }
      // Each row routes with the one-token step's router: the F16 copy
      // (fused or two-kernel) when the step has it, else the F32 router.
      // A different router changes the expert pick in rare near ties and
      // the expert weights in the last bits, so a drafted reply would not
      // be the plain reply.
      const void* const gate_f16 = router_f16;
      const bool router_rows =
          ffn_head_done ||
          (gate_f16 != nullptr && FlintFuseRouterEnabled() &&
           FlintVerifyRowsRouterOn() &&
           LaunchFlintFusedRouterF16Rows(
               scratch.decode.normed.data(), gate_f16,
               static_cast<const float*>(layer.exp_probs_b.data),
               static_cast<std::uint32_t>(H), n_expert, n_used,
               static_cast<std::uint32_t>(rows), arena_.d_moe_logits,
               arena_.d_moe_ids, arena_.d_moe_weights, arena_.stream)
               .ok);
      for (std::size_t r = 0; r < rows && !router_rows; ++r) {
        const float* x = scratch.decode.normed.data() + r * H;
        const float* bias = static_cast<const float*>(layer.exp_probs_b.data);
        float* logits = arena_.d_moe_logits + r * n_expert;
        int* ids = arena_.d_moe_ids + r * n_used;
        float* weights = arena_.d_moe_weights + r * n_used;
        const auto h32 = static_cast<std::uint32_t>(H);
        if (gate_f16 != nullptr && FlintFuseRouterEnabled()) {
          Require(LaunchFlintFusedRouterF16(x, gate_f16, bias, h32, n_expert,
                                            n_used, logits, ids, weights,
                                            arena_.stream));
        } else if (gate_f16 != nullptr) {
          Require(LaunchLfm2MoeRouteF16(x, gate_f16, bias, h32, n_expert,
                                        n_used, logits, ids, weights,
                                        arena_.stream));
        } else {
          Require(LaunchLfm2MoeRoute(
              x, static_cast<const float*>(layer.ffn_gate_inp.data), bias, h32,
              n_expert, n_used, logits, ids, weights, arena_.stream));
        }
      }
      const bool flint_verify_stock = !IsRocmFp4(layer.ffn_gate_exps.type) ||
                                      !IsRocmFp4(layer.ffn_up_exps.type) ||
                                      !IsRocmFp4(layer.ffn_down_exps.type);
      if (layer_ended) {
        // Ran in the fused launches above.
      } else if (flint_verify_stock) {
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
          if (!quant::StockExpertsEnsure(&arena_.stock_experts,
                                         arena_.GetMaxBatch(), n_used, n_expert,
                                         static_cast<std::uint32_t>(H),
                                         static_cast<std::uint32_t>(expert_ff),
                                         static_cast<std::uint32_t>(H),
                                         static_cast<std::uint32_t>(expert_ff),
                                         quant::StockActivation::kSwiGlu,
                                         arena_.stream, &stock_error)) {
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
          stock_args.rows_device = scratch.decode.normed.data();
          stock_args.rows = static_cast<std::uint32_t>(rows);
          stock_args.slots = n_used;
          stock_args.n_experts = n_expert;
          stock_args.out_device = scratch.ffn.out.data();
          stock_args.activation = quant::StockActivation::kSwiGlu;
          stock_args.stream = arena_.stream;
          if (!quant::StockExpertsRun(&arena_.stock_experts, stock_args,
                                      &stock_error)) {
            throw std::runtime_error("flint stock experts failed: " +
                                     stock_error);
          }
        } else {
          std::vector<std::int32_t> v_ids(rows * n_used);
          std::vector<float> v_wts(rows * n_used);
          HIP_CHECK(hipMemcpyAsync(v_ids.data(), arena_.d_moe_ids,
                                   v_ids.size() * sizeof(std::int32_t),
                                   hipMemcpyDeviceToHost, arena_.stream));
          HIP_CHECK(hipMemcpyAsync(v_wts.data(), arena_.d_moe_weights,
                                   v_wts.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, arena_.stream));
          HIP_CHECK(hipStreamSynchronize(arena_.stream));
          HIP_CHECK(hipMemsetAsync(scratch.ffn.out.data(), 0,
                                   rows * H * sizeof(float), arena_.stream));
          for (std::size_t r = 0; r < rows; ++r) {
            for (std::uint32_t j = 0; j < n_used; ++j) {
              const std::int32_t expert = v_ids[r * n_used + j];
              if (expert < 0 ||
                  static_cast<std::uint32_t>(expert) >= n_expert) {
                throw std::runtime_error("flint router id out of range");
              }
              const std::size_t e = static_cast<std::size_t>(expert);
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
              LaunchFusedSwiGLUGEMV(
                  gate_ptr, layer.ffn_gate_exps.type, up_ptr,
                  layer.ffn_up_exps.type, scratch.decode.normed.data() + r * H,
                  scratch.ffn.activation.data() + r * expert_ff, expert_ff, H,
                  arena_.stream);
              LaunchGEMV(down_ptr, layer.ffn_down_exps.type,
                         scratch.ffn.activation.data() + r * expert_ff,
                         scratch.ssm.out.data() + r * attn, H, expert_ff,
                         arena_.stream);
              Require(LaunchScaleInPlace(scratch.ssm.out.data() + r * attn,
                                         v_wts[r * n_used + j], H,
                                         arena_.stream));
              LaunchResidualAdd(scratch.ffn.out.data() + r * H,
                                scratch.ssm.out.data() + r * attn,
                                scratch.ffn.out.data() + r * H, H,
                                arena_.stream);
            }
          }
        }
      } else if (superroc_fp4_expert_ffn_dev_batch(
                     static_cast<int>(layer.ffn_gate_exps.type),
                     layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                     layer.ffn_down_exps.data, scratch.decode.normed.data(),
                     arena_.d_moe_ids, arena_.d_moe_weights,
                     static_cast<int>(rows), static_cast<int>(n_used),
                     static_cast<int>(n_expert), static_cast<int>(H),
                     static_cast<int>(expert_ff), 0.0F, scratch.ffn.out.data(),
                     arena_.stream) != SUPERROC_FP4_OK) {
        for (std::size_t r = 0; r < rows; ++r) {
          if (superroc_fp4_expert_ffn_dev(
                  static_cast<int>(layer.ffn_gate_exps.type),
                  layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                  layer.ffn_down_exps.data,
                  scratch.decode.normed.data() + r * H,
                  arena_.d_moe_ids + r * n_used,
                  arena_.d_moe_weights + r * n_used, static_cast<int>(n_used),
                  static_cast<int>(n_expert), static_cast<int>(H),
                  static_cast<int>(expert_ff), 0.0F,
                  scratch.ffn.out.data() + r * H,
                  arena_.stream) != SUPERROC_FP4_OK) {
            throw std::runtime_error("flint decode experts failed");
          }
        }
      }
      // Elementwise: one launch over all rows adds the same pairs.
      if (!layer_ended) {
        LaunchResidualAdd(scratch.ffn.out.data(),
                          scratch.attention.output.data(),
                          scratch.ffn.out.data(), rows * H, arena_.stream);
      }
    }
    // Flint: residual + the next RMSNorm (next layer's attn_norm, or
    // output_norm after the last layer).
    if (layer_ended) {
      // Ran in the fused launches above.
    } else if (config.cohere2moe) {
      for (std::size_t r = 0; r < rows; ++r) {
        Require(LaunchLfm2Add2RMSNorm(
            scratch.decode.hidden.data() + r * H,
            scratch.ffn.out.data() + r * H,
            scratch.attention.output.data() + r * H, next_norm,
            scratch.decode.normed.data() + r * H, static_cast<std::uint32_t>(H),
            eps, arena_.stream));
      }
    } else {
      Require(LaunchLfm2AddRMSNormRows(
          scratch.decode.hidden.data(), scratch.ffn.out.data(), next_norm,
          scratch.decode.normed.data(), static_cast<std::uint32_t>(rows),
          static_cast<std::uint32_t>(H), eps, arena_.stream));
    }
    // DSpark tap: the layer output is the hidden state the drafter's
    // feature-fusion encoder consumes (same point as the Qwen paths).
    if (capture_prompt_hidden_) {
      if (const auto tap = arena_.GetTargetLayerCaptureIndex(l);
          tap.has_value()) {
        float* const destination = feature_buffer + (*tap * H);
        HIP_CHECK(hipMemcpy2DAsync(destination, feature_width * sizeof(float),
                                   scratch.decode.hidden.data(),
                                   H * sizeof(float), H * sizeof(float), rows,
                                   hipMemcpyDeviceToDevice, arena_.stream));
      }
    }
  }

  if (capture_prompt_hidden_) {  // Flint (feature rows leave before the head)
    if (captured_layer_count > 0) {
      HIP_CHECK(hipMemcpyAsync(h_verification_hidden_.data(), feature_buffer,
                               rows * feature_width * sizeof(float),
                               hipMemcpyDeviceToHost, arena_.stream));
      HIP_CHECK(hipMemcpyAsync(arena_.d_target_layer_features,
                               feature_buffer + (rows - 1) * feature_width,
                               feature_width * sizeof(float),
                               hipMemcpyDeviceToDevice, arena_.stream));
    } else {
      HIP_CHECK(hipMemcpyAsync(
          h_verification_hidden_.data(), scratch.decode.hidden.data(),
          rows * H * sizeof(float), hipMemcpyDeviceToHost, arena_.stream));
    }
  }
  return FinishFlintRows(rows, capture_logits);
}

std::vector<tokenization::TokenId> QwenGpuExecutor::FinishFlintRows(
    std::size_t rows, bool capture_logits) {
  // Flint: normed already holds output_norm(hidden) of every row.
  const auto& config = weights_.config;
  const std::size_t H = config.hidden_size;
  const std::size_t vocab_size = config.vocab_size;
  const auto scratch = arena_.GetScratchView(rows);
  auto* const logits_buffer = d_verification_logits_;
  if (std::vector<tokenization::TokenId> tokens(rows); !capture_logits) {
    const HeadPart part{this, rows};
    if (RunTwoStageHead({&part, 1}, true, scratch.decode.normed.data(), tokens,
                        arena_.stream)) {
      last_hidden_offset_ = (rows - 1) * H;
      return tokens;
    }
  }
  if (config.cohere2moe) {
    for (std::size_t r = 0; r < rows; ++r) {
      LaunchGEMV(weights_.output.data, weights_.output.type,
                 scratch.decode.normed.data() + r * H,
                 logits_buffer + r * vocab_size, vocab_size, H, arena_.stream);
    }
  } else {
    for (std::size_t first = 0; first < rows; first += VerifyWaveRows()) {
      LaunchVerifyProjection(
          weights_.output, scratch.decode.normed.data() + first * H,
          logits_buffer + first * vocab_size,
          std::min(VerifyWaveRows(), rows - first), vocab_size, H,
          arena_.stream,
          DecodeSingleIntegerPath(weights_.output, vocab_size, H));
    }
  }
  auto* const d_out_tokens = scratch.decode.prompt_tokens.data();
  LaunchBatchedGPUArgmax(logits_buffer, d_out_tokens, rows, vocab_size,
                         scratch.ffn.out, arena_.stream);
  std::vector<tokenization::TokenId> host_predictions(rows, 0);
  HIP_CHECK(hipMemcpyAsync(host_predictions.data(), d_out_tokens,
                           rows * sizeof(tokenization::TokenId),
                           hipMemcpyDeviceToHost, arena_.stream));
  if (capture_logits) {
    h_verification_logits_.resize(rows * vocab_size);
    HIP_CHECK(hipMemcpyAsync(h_verification_logits_.data(), logits_buffer,
                             rows * vocab_size * sizeof(float),
                             hipMemcpyDeviceToHost, arena_.stream));
  }
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  std::vector<tokenization::TokenId> predictions;
  predictions.reserve(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    predictions.push_back(
        CheckedSampleToken(host_predictions[r], config.vocab_size));
  }
  last_hidden_offset_ = (rows - 1) * H;
  return predictions;
}

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardFlintCopiedRows(
    std::span<const tokenization::TokenId> tokens, std::uint32_t start_pos,
    bool capture_logits) {
  const auto& config = weights_.config;
  const std::size_t rows = tokens.size();
  const std::size_t H = config.hidden_size;
  last_verification_rows_ = rows;
  verification_kept_.Clear();
  h_verification_logits_.clear();
  h_verification_hidden_.clear();
  replaying_ssm_state_ = false;
  arena_.DisableSsmReplayCapture();
  EnsureVerificationLogits(rows);
  const std::size_t width = arena_.GetTargetLayerCapture().size() * H;
  {
    // The prompt pass adds the taps of its rows behind those of the prompt,
    // from the first one on that the drafter reads. These belong to the check,
    // all of them.
    struct PromptTaps {
      PinnedHostBuffer& hidden;
      std::uint32_t& first_row;
      const std::size_t size{hidden.size()};
      const std::uint32_t first{std::exchange(first_row, 0U)};
      ~PromptTaps() {
        hidden.resize(size);
        first_row = first;
      }
    } const prompt{h_prompt_hidden_, prompt_hidden_first_row_};
    (void)ForwardFlintPromptBatch(tokens, start_pos, false);
    if (capture_prompt_hidden_ && width != 0) {
      h_verification_hidden_.assign(h_prompt_hidden_.begin() + prompt.size,
                                    h_prompt_hidden_.end());
    }
  }
  if (capture_prompt_hidden_ && width != 0) {
    HIP_CHECK(hipMemcpyAsync(arena_.d_target_layer_features,
                             h_verification_hidden_.data() + (rows - 1) * width,
                             width * sizeof(float), hipMemcpyHostToDevice,
                             arena_.stream));
  } else if (capture_prompt_hidden_) {
    h_verification_hidden_.resize(rows * H);
    HIP_CHECK(hipMemcpyAsync(h_verification_hidden_.data(), arena_.d_hidden,
                             rows * H * sizeof(float), hipMemcpyDeviceToHost,
                             arena_.stream));
  }
  LaunchBatchedRMSNorm(arena_.d_hidden,
                       static_cast<const float*>(weights_.output_norm.data),
                       arena_.GetScratchView(rows).decode.normed.data(),
                       nullptr, rows, H, config.norm_eps_pre, arena_.stream);
  return FinishFlintRows(rows, capture_logits);
}

// Flint (SUPERROC_FLINT_BATCH_SESSIONS=1): K independent sessions' next tokens
// as one cross-session rows pass. Every launch below is a row's exact decode
// launch (ExecuteFlintDecodeStep), with the stateless projections hoisted to
// the row-batched forms ForwardFlintVerificationRows already proves
// bit-identical per row (verify_m / exact GEMM over the rows' contiguous
// activations). Rows never depend on each other: each reads only its own KV
// plane at its own position.
std::vector<tokenization::TokenId> ExecuteFlintDecodeRowsMulti(
    QwenGpuArena& arena, const models::QwenModelWeights& weights,
    std::span<const FlintDecodeRow> rows_in, float* logits_staging) {
  const auto& config = weights.config;
  if (!config.flint) {
    throw std::runtime_error("flint rows called for a non-flint config");
  }
  const std::size_t n = rows_in.size();
  if (n < 2 || n > kMaxDecodeBatch) {
    throw std::invalid_argument(
        "flint rows pass requires two to eight sessions");
  }
  if (logits_staging == nullptr) {
    throw std::invalid_argument("flint rows pass has no logits staging");
  }
  for (const auto& row : rows_in) {
    if (row.arena == nullptr) {
      throw std::invalid_argument("flint rows pass contains a null session");
    }
    if (row.arena->d_kv_cache == nullptr) {
      throw std::runtime_error("flint rows pass requires the fp32 KV cache");
    }
    if (row.pos >= row.arena->GetMaxContext()) {
      throw std::length_error(
          "flint token position exceeds a batched session context");
    }
    if (row.arena->GetMaxContext() != arena.GetMaxContext()) {
      throw std::invalid_argument(
          "flint rows sessions have different context lengths");
    }
  }

  const std::size_t H = config.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t I = config.intermediate_size;
  const std::size_t S = config.expert_shared_feed_forward_length;
  const float eps = config.norm_eps_pre;
  auto scratch = arena.GetScratchView(n);
  if (scratch.decode.hidden.size() < n * H ||
      scratch.decode.normed.size() < n * H ||
      scratch.attention.q.size() < n * attn ||
      scratch.attention.k.size() < n * kv ||
      scratch.attention.v.size() < n * kv ||
      scratch.ssm.out.size() < n * std::max(H, attn) ||
      scratch.attention.output.size() < n * H ||
      scratch.ffn.activation.size() < n * std::max(I, S) ||
      scratch.ffn.out.size() < n * H ||
      scratch.decode.prompt_tokens.size() < n) {
    throw std::runtime_error("flint rows scratch is short");
  }
  hipStream_t stream = arena.stream;
  const std::uint32_t heads = config.num_attention_heads;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const std::uint32_t rotary_dim = config.rotary_dim;
  const float rope_theta = config.rope_theta;
  const std::uint32_t n_expert = config.expert_count;
  const std::uint32_t n_used = config.expert_used_count;
  const std::uint32_t expert_ff = config.expert_feed_forward_length;

  // Stage the tokens for the shared embedding, then the positions.
  std::vector<std::uint32_t> host_values(n);
  for (std::size_t r = 0; r < n; ++r) {
    host_values[r] = static_cast<std::uint32_t>(rows_in[r].token);
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_values.data(), n * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, stream));
  LaunchBatchedEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                               scratch.decode.prompt_tokens.data(),
                               scratch.decode.hidden.data(), n, H, stream);
  for (std::size_t r = 0; r < n; ++r) {
    host_values[r] = rows_in[r].pos;
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_values.data(), n * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, stream));
  const std::uint32_t* d_pos = scratch.decode.prompt_tokens.data();
  // Flint mirrored ring: one slot word per row in the coordinator's slot
  // buffer, each from its own row arena's geometry.
  const std::uint32_t* d_slot_multi = nullptr;
  if (arena.d_flint_ring_slot != nullptr) {
    bool any_ring = false;
    for (std::size_t r = 0; r < n; ++r) {
      QwenGpuArena& row_arena = *rows_in[r].arena;
      any_ring = any_ring || row_arena.FlintRingHalf() != 0U;
      host_values[r] = row_arena.FlintRingSlot(rows_in[r].pos);
    }
    if (any_ring) {
      HIP_CHECK(hipMemcpyAsync(arena.d_flint_ring_slot, host_values.data(),
                               n * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                               stream));
      d_slot_multi = arena.d_flint_ring_slot;
    }
  }

  if (config.num_layers != 0) {
    for (std::size_t r = 0; r < n; ++r) {
      LaunchRMSNorm(scratch.decode.hidden.data() + r * H,
                    static_cast<const float*>(weights.layers[0].attn_norm.data),
                    scratch.decode.normed.data() + r * H, H, eps, stream);
    }
  }

  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const auto& layer = weights.layers[l];
    // Hoisted q/k/v projections: one rows launch per tensor group, the exact
    // verify_m / exact-GEMM forms (bit-identical per row to LaunchGEMV).
    const bool shared_qkv = IsRocmFp4(layer.attn_q.type) &&
                            IsRocmFp4(layer.attn_k.type) &&
                            IsRocmFp4(layer.attn_v.type) &&
                            RocmFp4ShapeOk(attn, H) && RocmFp4ShapeOk(kv, H);
    if (!shared_qkv || !TryLaunchVerifyIntegerGroup(
                           {{&layer.attn_q, scratch.attention.q.data(), attn},
                            {&layer.attn_k, scratch.attention.k.data(), kv},
                            {&layer.attn_v, scratch.attention.v.data(), kv}},
                           scratch.decode.normed.data(), n, H, stream)) {
      LaunchFlintAttnProjection(layer.attn_q, scratch.decode.normed.data(),
                                scratch.attention.q.data(), n, attn, H, stream,
                                DecodeSingleIntegerPath(layer.attn_q, attn, H),
                                "attn_q");
      LaunchFlintAttnProjection(layer.attn_k, scratch.decode.normed.data(),
                                scratch.attention.k.data(), n, kv, H, stream,
                                DecodeSingleIntegerPath(layer.attn_k, kv, H),
                                "attn_k");
      LaunchFlintAttnProjection(layer.attn_v, scratch.decode.normed.data(),
                                scratch.attention.v.data(), n, kv, H, stream,
                                DecodeSingleIntegerPath(layer.attn_v, kv, H),
                                "attn_v");
    }
    const bool use_rope = config.LayerUsesRope(l);
    const std::uint32_t window = config.LayerSwaWindow(l);
    const bool fuse_qkrope = FlintFuseQkRopeEnabled();
    for (std::size_t r = 0; r < n; ++r) {
      QwenGpuArena& row_arena = *rows_in[r].arena;
      float* q = scratch.attention.q.data() + r * attn;
      float* k = scratch.attention.k.data() + r * kv;
      float* v = scratch.attention.v.data() + r * kv;
      // Flint mirrored ring: this row's arena picks the slot words.
      const auto cache = row_arena.FlintRingCache(
          l, d_pos + r, d_slot_multi != nullptr ? d_slot_multi + r : nullptr);
      const std::uint32_t* row_pos = cache.pos;
      const std::uint32_t* row_slot =
          cache.ring_rows != 0U && d_slot_multi != nullptr ? d_slot_multi + r
                                                           : nullptr;
      const std::uint32_t pos = rows_in[r].pos;
      const bool kv16 =
          FlintKv16DecodeEnabled() && row_arena.d_glimmer_kv_f16 != nullptr;
      const bool kv8 = FlintKv8DecodeEnabled() &&
                       row_arena.d_flint_kv8_values != nullptr &&
                       row_arena.d_flint_kv8_scales != nullptr;
      // Flint mirrored ring: rope turns the true position (d_pos + r), the
      // slot in row_pos is only the store/read index.
      const std::uint32_t* rope_pos = d_pos + r;
      if (fuse_qkrope) {
        void* kv_f16 = (kv16 || kv8) ? cache.f16 : nullptr;
        Require(LaunchFlintFusedQkRope(
            q, k, v, static_cast<const float*>(layer.attn_q_norm.data),
            static_cast<const float*>(layer.attn_k_norm.data), cache.k, cache.v,
            kv_f16, cache.layer, rope_pos, use_rope ? 1U : 0U,
            cache.max_context, heads, kv_heads, head_dim, rotary_dim,
            rope_theta, eps, cache.plane, stream, row_slot, cache.ring_rows));
      } else {
        LaunchPerHeadRMSNorm(q,
                             static_cast<const float*>(layer.attn_q_norm.data),
                             q, heads, head_dim, eps, stream);
        LaunchPerHeadRMSNorm(k,
                             static_cast<const float*>(layer.attn_k_norm.data),
                             k, kv_heads, head_dim, eps, stream);
        if (use_rope) {
          LaunchRoPE(q, k, heads, kv_heads, head_dim, rotary_dim, rope_pos,
                     rope_theta, stream, nullptr);
        }
        Require(LaunchFlintWriteKvDevPos(k, v, cache.k, cache.v, cache.layer,
                                         row_pos, cache.max_context, kv_heads,
                                         head_dim, stream, cache.ring_rows));
        if (kv16 || kv8) {
          Require(LaunchFlintWriteKvF16DevPos(
              k, v, cache.f16, cache.layer, row_pos, cache.max_context,
              kv_heads, head_dim, cache.plane, stream, cache.ring_rows));
        }
      }
      if (kv8) {
        Require(LaunchFlintWriteKvI8DevPos(
            k, v, cache.i8, cache.scales, cache.layer, row_pos,
            cache.max_context, kv_heads, head_dim, cache.plane,
            cache.scale_plane, stream, cache.ring_rows));
      }
      const float* sinks = static_cast<const float*>(layer.attn_sinks.data);
      if (FlintSplitKEnabled()) {
        const std::uint32_t n_splits = window == 0U ? FlintSplitsFullForPos(pos)
                                                    : FlintSplitsSwaForPos(pos);
        float* partial = row_arena.d_lfm2_attn_partial;
        if (kv8) {
          const void* k_i8 = cache.i8;
          const void* v_i8 =
              static_cast<const std::int8_t*>(k_i8) + cache.plane;
          const float* k_sc = cache.scales;
          const float* v_sc = k_sc + cache.scale_plane;
          Require(LaunchFlintDecodeAttentionI8(
              q, k_i8, k_sc, v_i8, v_sc, scratch.ssm.out.data() + r * attn,
              cache.layer, row_pos, window, cache.max_context, heads, kv_heads,
              head_dim, n_splits, partial, sinks, stream));
        } else if (kv16) {
          const void* k_f16 = cache.f16;
          const void* v_f16 =
              static_cast<const std::uint16_t*>(k_f16) + cache.plane;
          Require(LaunchFlintDecodeAttentionF16(
              q, k_f16, v_f16, scratch.ssm.out.data() + r * attn, cache.layer,
              row_pos, window, cache.max_context, heads, kv_heads, head_dim,
              n_splits, partial, sinks, stream));
        } else {
          Require(LaunchFlintDecodeAttention(
              q, cache.k, cache.v, scratch.ssm.out.data() + r * attn,
              cache.layer, row_pos, window, cache.max_context, heads, kv_heads,
              head_dim, n_splits, partial, sinks, stream));
        }
      } else {
        Require(LaunchGlimmerWindowAttention(
            q, nullptr, cache.k, cache.v, scratch.ssm.out.data() + r * attn,
            cache.layer, row_arena.FlintRingHostPos(l, pos), window,
            cache.max_context, heads, kv_heads, head_dim, attn, 0, cache.plane,
            scratch.ssm.out.size() - r * attn, stream, sinks));
      }
    }
    // Hoisted o projection.
    LaunchFlintAttnProjection(
        layer.attn_output, scratch.ssm.out.data(),
        scratch.attention.output.data(), n, H, attn, stream,
        DecodeSingleIntegerPath(layer.attn_output, H, attn), "attn_output");
    // Per row: residual add + ffn RMSNorm (decode's exact unfused pair; the
    // Q8 side copy of FUSE_QUANT is the same norm plus the expert batch's own
    // per-32-block quant, so the bytes it feeds are identical).
    for (std::size_t r = 0; r < n; ++r) {
      Require(
          LaunchLfm2AddRMSNorm(scratch.decode.hidden.data() + r * H,
                               scratch.attention.output.data() + r * H,
                               static_cast<const float*>(layer.ffn_norm.data),
                               scratch.decode.normed.data() + r * H,
                               static_cast<std::uint32_t>(H), eps, stream));
    }
    const float* next_norm =
        l + 1U < config.num_layers
            ? static_cast<const float*>(weights.layers[l + 1U].attn_norm.data)
            : static_cast<const float*>(weights.output_norm.data);
    const bool fused_resadd = layer.is_moe && FlintFuseResAddEnabled();
    if (!layer.is_moe) {
      // Hoisted dense gate/up + SwiGLU and down.
      LaunchFfnActivation(layer, scratch, n, I, H, stream);
      LaunchVerifyProjection(layer.ffn_down, scratch.ffn.activation.data(),
                             scratch.ffn.out.data(), n, H, I, stream,
                             DecodeSingleIntegerPath(layer.ffn_down, H, I));
      // The o-projection was already added to hidden by the add+norm above;
      // the dense FFN output is the only residual left (decode step's dense
      // path adds exactly one more term).
    } else {
      // Shared expert stays per row (the decode step's exact launches).
      for (std::size_t r = 0; r < n; ++r) {
        LaunchFusedSwiGLUGEMV(
            layer.ffn_gate_shexp.data, layer.ffn_gate_shexp.type,
            layer.ffn_up_shexp.data, layer.ffn_up_shexp.type,
            scratch.decode.normed.data() + r * H,
            scratch.ffn.activation.data() + r * S, S, H, stream);
        LaunchGEMV(layer.ffn_down_shexp.data, layer.ffn_down_shexp.type,
                   scratch.ffn.activation.data() + r * S,
                   scratch.attention.output.data() + r * H, H, S, stream);
      }
      // Router stays per row, with the decode step's exact branch (F16 side
      // copy / fused top-k when armed).
      for (std::size_t r = 0; r < n; ++r) {
        QwenGpuArena& row_arena = *rows_in[r].arena;
        if (row_arena.d_flint_router_f16 != nullptr) {
          const void* gate_f16 =
              static_cast<const char*>(row_arena.d_flint_router_f16) +
              static_cast<std::size_t>(l) * n_expert * H * 2U;
          if (FlintFuseRouterEnabled()) {
            Require(LaunchFlintFusedRouterF16(
                scratch.decode.normed.data() + r * H, gate_f16,
                static_cast<const float*>(layer.exp_probs_b.data),
                static_cast<std::uint32_t>(H), n_expert, n_used,
                arena.d_moe_logits + r * n_expert, arena.d_moe_ids + r * n_used,
                arena.d_moe_weights + r * n_used, stream));
          } else {
            Require(LaunchLfm2MoeRouteF16(
                scratch.decode.normed.data() + r * H, gate_f16,
                static_cast<const float*>(layer.exp_probs_b.data),
                static_cast<std::uint32_t>(H), n_expert, n_used,
                arena.d_moe_logits + r * n_expert, arena.d_moe_ids + r * n_used,
                arena.d_moe_weights + r * n_used, stream));
          }
        } else {
          Require(LaunchLfm2MoeRoute(
              scratch.decode.normed.data() + r * H,
              static_cast<const float*>(layer.ffn_gate_inp.data),
              static_cast<const float*>(layer.exp_probs_b.data),
              static_cast<std::uint32_t>(H), n_expert, n_used,
              arena.d_moe_logits + r * n_expert, arena.d_moe_ids + r * n_used,
              arena.d_moe_weights + r * n_used, stream));
        }
      }
      const bool rows_stock = !IsRocmFp4(layer.ffn_gate_exps.type) ||
                              !IsRocmFp4(layer.ffn_up_exps.type) ||
                              !IsRocmFp4(layer.ffn_down_exps.type);
      if (rows_stock) {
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
                  &arena.stock_experts, arena.GetMaxBatch(), n_used, n_expert,
                  static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(expert_ff),
                  static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(expert_ff),
                  quant::StockActivation::kSwiGlu, stream, &stock_error)) {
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
          stock_args.ids_device = arena.d_moe_ids;
          stock_args.weights_device = arena.d_moe_weights;
          stock_args.rows_device = scratch.decode.normed.data();
          stock_args.rows = static_cast<std::uint32_t>(n);
          stock_args.slots = n_used;
          stock_args.n_experts = n_expert;
          stock_args.out_device = scratch.ffn.out.data();
          stock_args.activation = quant::StockActivation::kSwiGlu;
          stock_args.stream = stream;
          if (!quant::StockExpertsRun(&arena.stock_experts, stock_args,
                                      &stock_error)) {
            throw std::runtime_error("flint stock experts failed: " +
                                     stock_error);
          }
        } else {
          std::vector<std::int32_t> m_ids(n * n_used);
          std::vector<float> m_wts(n * n_used);
          HIP_CHECK(hipMemcpyAsync(m_ids.data(), arena.d_moe_ids,
                                   m_ids.size() * sizeof(std::int32_t),
                                   hipMemcpyDeviceToHost, stream));
          HIP_CHECK(hipMemcpyAsync(m_wts.data(), arena.d_moe_weights,
                                   m_wts.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream));
          HIP_CHECK(hipStreamSynchronize(stream));
          HIP_CHECK(hipMemsetAsync(scratch.ffn.out.data(), 0,
                                   n * H * sizeof(float), stream));
          for (std::size_t r = 0; r < n; ++r) {
            for (std::uint32_t j = 0; j < n_used; ++j) {
              const std::int32_t expert = m_ids[r * n_used + j];
              if (expert < 0 ||
                  static_cast<std::uint32_t>(expert) >= n_expert) {
                throw std::runtime_error("flint router id out of range");
              }
              const std::size_t e = static_cast<std::size_t>(expert);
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
              LaunchFusedSwiGLUGEMV(
                  gate_ptr, layer.ffn_gate_exps.type, up_ptr,
                  layer.ffn_up_exps.type, scratch.decode.normed.data() + r * H,
                  scratch.ffn.activation.data() + r * expert_ff, expert_ff, H,
                  stream);
              LaunchGEMV(down_ptr, layer.ffn_down_exps.type,
                         scratch.ffn.activation.data() + r * expert_ff,
                         scratch.ssm.out.data() + r * attn, H, expert_ff,
                         stream);
              Require(LaunchScaleInPlace(scratch.ssm.out.data() + r * attn,
                                         m_wts[r * n_used + j], H, stream));
              LaunchResidualAdd(scratch.ffn.out.data() + r * H,
                                scratch.ssm.out.data() + r * attn,
                                scratch.ffn.out.data() + r * H, H, stream);
            }
          }
        }
      } else if (superroc_fp4_expert_ffn_dev_batch(
                     static_cast<int>(layer.ffn_gate_exps.type),
                     layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                     layer.ffn_down_exps.data, scratch.decode.normed.data(),
                     arena.d_moe_ids, arena.d_moe_weights, static_cast<int>(n),
                     static_cast<int>(n_used), static_cast<int>(n_expert),
                     static_cast<int>(H), static_cast<int>(expert_ff), 0.0F,
                     scratch.ffn.out.data(), stream) != SUPERROC_FP4_OK) {
        for (std::size_t r = 0; r < n; ++r) {
          if (superroc_fp4_expert_ffn_dev(
                  static_cast<int>(layer.ffn_gate_exps.type),
                  layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                  layer.ffn_down_exps.data,
                  scratch.decode.normed.data() + r * H,
                  arena.d_moe_ids + r * n_used,
                  arena.d_moe_weights + r * n_used, static_cast<int>(n_used),
                  static_cast<int>(n_expert), static_cast<int>(H),
                  static_cast<int>(expert_ff), 0.0F,
                  scratch.ffn.out.data() + r * H, stream) != SUPERROC_FP4_OK) {
            throw std::runtime_error("flint decode experts failed");
          }
        }
      }
      if (!fused_resadd) {
        for (std::size_t r = 0; r < n; ++r) {
          LaunchResidualAdd(scratch.ffn.out.data() + r * H,
                            scratch.attention.output.data() + r * H,
                            scratch.ffn.out.data() + r * H, H, stream);
        }
      }
    }
    // Per row: residual add (+ routed/shared) + the next RMSNorm.
    for (std::size_t r = 0; r < n; ++r) {
      if (fused_resadd) {
        Require(LaunchLfm2Add2RMSNorm(
            scratch.decode.hidden.data() + r * H,
            scratch.ffn.out.data() + r * H,
            scratch.attention.output.data() + r * H, next_norm,
            scratch.decode.normed.data() + r * H, static_cast<std::uint32_t>(H),
            eps, stream));
      } else {
        Require(LaunchLfm2AddRMSNorm(scratch.decode.hidden.data() + r * H,
                                     scratch.ffn.out.data() + r * H, next_norm,
                                     scratch.decode.normed.data() + r * H,
                                     static_cast<std::uint32_t>(H), eps,
                                     stream));
      }
    }
    // DSpark tap (never armed for a batched session: the serve guard refuses
    // speculation), kept so the pass mirrors the step exactly.
    for (std::size_t r = 0; r < n; ++r) {
      QwenGpuArena& row_arena = *rows_in[r].arena;
      if (const auto tap = row_arena.GetTargetLayerCaptureIndex(l);
          tap.has_value()) {
        HIP_CHECK(hipMemcpyAsync(row_arena.d_target_layer_features + (*tap * H),
                                 scratch.decode.hidden.data() + r * H,
                                 H * sizeof(float), hipMemcpyDeviceToDevice,
                                 stream));
      }
    }
  }

  if (arena.defer_output_head)
    return {};
  return FinishFlintDecodeRows(arena, weights, rows_in, logits_staging);
}

std::vector<tokenization::TokenId> FinishFlintDecodeRows(
    QwenGpuArena& arena, const models::QwenModelWeights& weights,
    std::span<const FlintDecodeRow> rows_in, float* logits_staging) {
  const auto& config = weights.config;
  const std::size_t n = rows_in.size();
  const std::size_t H = config.hidden_size;
  const auto scratch = arena.GetScratchView(n);
  const auto stream = arena.stream;
  // Hoisted LM head, then one argmax per row.
  const std::size_t vocab_size = config.vocab_size;
  LaunchVerifyProjection(
      weights.output, scratch.decode.normed.data(), logits_staging, n,
      vocab_size, H, stream,
      DecodeSingleIntegerPath(weights.output, vocab_size, H));
  auto* const d_out_tokens = scratch.decode.prompt_tokens.data();
  LaunchBatchedGPUArgmax(logits_staging, d_out_tokens, n, vocab_size,
                         scratch.ffn.out, stream);
  std::vector<std::uint32_t> host_tokens(n, 0);
  HIP_CHECK(hipMemcpyAsync(host_tokens.data(), d_out_tokens,
                           n * sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                           stream));
  // Leave every session exactly as a serial decode step would: its own logits
  // row in its decode scratch and its argmax in .sampled_token.
  for (std::size_t r = 0; r < n; ++r) {
    auto row_scratch = rows_in[r].arena->GetScratchView();
    HIP_CHECK(hipMemcpyAsync(
        row_scratch.decode.logits.data(), logits_staging + r * vocab_size,
        vocab_size * sizeof(float), hipMemcpyDeviceToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(row_scratch.decode.sampled_token.data(),
                             d_out_tokens + r, sizeof(std::uint32_t),
                             hipMemcpyDeviceToDevice, stream));
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  std::vector<tokenization::TokenId> tokens;
  tokens.reserve(n);
  for (std::size_t r = 0; r < n; ++r) {
    tokens.push_back(CheckedSampleToken(host_tokens[r], config.vocab_size));
  }
  return tokens;
}

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardFlintDecodeRowsBatch(
    std::span<const QwenGpuBatchItem> items) {
  for (const auto& item : items)
    if (item.executor)
      item.executor->CheckReset();
  if (items.size() < 2 || items.size() > kMaxDecodeBatch) {
    throw std::invalid_argument(
        "flint GPU decode batch requires two to eight sessions");
  }
  QwenGpuExecutor* coordinator = items.front().executor;
  if (coordinator == nullptr) {
    throw std::invalid_argument(
        "flint GPU decode batch contains a null session");
  }
  const auto* shared_model = coordinator->model_.get();
  const std::uint64_t shared_policy = coordinator->policy_.Fingerprint();
  for (std::size_t index = 0; index < items.size(); ++index) {
    QwenGpuExecutor* executor = items[index].executor;
    if (executor == nullptr || executor->model_.get() != shared_model ||
        executor->policy_.Fingerprint() != shared_policy) {
      throw std::invalid_argument(
          "flint GPU decode batch sessions are not execution-compatible");
    }
    if (items[index].position >= executor->arena_.GetMaxContext()) {
      throw std::length_error(
          "token position exceeds a batched flint session context");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (items[previous].executor == executor) {
        throw std::invalid_argument(
            "flint GPU decode batch contains a duplicate session");
      }
    }
    // The coordinator takes ownership of every session's KV planes, so each
    // non-coordinator stream must be idle first.
    if (executor != coordinator) {
      HIP_CHECK(hipStreamSynchronize(executor->arena_.stream));
    }
    executor->last_hidden_offset_ = 0;
  }

  auto& arena = coordinator->arena_;
  coordinator->EnsureVerificationLogits(items.size());
  std::array<FlintDecodeRow, kMaxDecodeBatch> rows{};
  std::array<HeadPart, kMaxDecodeBatch> parts{};
  bool two_stage = true;
  for (std::size_t row = 0; row < items.size(); ++row) {
    auto& executor = *items[row].executor;
    executor.last_kept_.Clear();
    parts[row] = {&executor, 1};
    two_stage = two_stage && executor.WantsTwoStageHead();
    rows[row].arena = &items[row].executor->arena_;
    rows[row].token = items[row].token_id;
    rows[row].pos = items[row].position;
  }
  const auto row_span =
      std::span<const FlintDecodeRow>(rows.data(), items.size());
  std::vector<tokenization::TokenId> tokens;
  {
    const detail::DeferOutputHead defer(arena, two_stage);
    tokens = ExecuteFlintDecodeRowsMulti(arena, coordinator->weights_, row_span,
                                         coordinator->d_verification_logits_);
  }
  if (!two_stage)
    return tokens;
  tokens.resize(items.size());
  if (RunTwoStageHead(std::span(parts).first(items.size()), false,
                      arena.GetScratchView(items.size()).decode.normed.data(),
                      tokens, arena.stream))
    return tokens;
  return FinishFlintDecodeRows(arena, coordinator->weights_, row_span,
                               coordinator->d_verification_logits_);
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
