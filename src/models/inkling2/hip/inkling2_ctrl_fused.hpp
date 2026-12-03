// Drop-in launchers. Default on. SUPERROC_INK_CTRL_FUSED=0 selects the
// old control and norm kernels.
// Control: the two RMS norms, the down GEMV, and the gain/forget combine,
// for up to four independent controls in three kernel launches.
// Norms: one depth-mix written to several copies, depth-mix then gamma RMS,
// and up to three gamma RMS rows in one launch.
// Rank above 128, or a hidden size that is not a multiple of 4, is rejected
// before launch: the small-dot path keeps one float4 per lane so it cannot
// index past a 32-lane warp.
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_CTRL_FUSED_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_CTRL_FUSED_HPP_

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "src/models/inkling2/hip/inkling2_kernels.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip {

/// Default on. SUPERROC_INK_CTRL_FUSED=0 selects the old kernels. Read on
/// each call so a test can turn it off before the first decode. Unset is on
/// because the fused chains match the old kernels (greedy ids and PPL).
inline bool Inkling2CtrlFusedEnabled() {
  const char* env = std::getenv("SUPERROC_INK_CTRL_FUSED");
  if (env == nullptr || env[0] == '\0') {
    return true;
  }
  return std::strcmp(env, "0") != 0;
}

/// Unset is on. =0 is today's separate prepare / mix / norm / copy.
inline bool InkEnvOn(const char* name) {
  const char* env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') {
    return true;
  }
  return std::strcmp(env, "0") != 0;
}

inline bool Inkling2FuseQFold() {
  return InkEnvOn("SUPERROC_INK_FUSE_QFOLD");
}

inline bool Inkling2FuseMixNorm() {
  return InkEnvOn("SUPERROC_INK_FUSE_MIXNORM");
}

inline bool Inkling2FuseCopyFold() {
  return InkEnvOn("SUPERROC_INK_FUSE_COPYFOLD");
}

/// Opt-in, exactly "1": the fused attention prepares consume
/// the Q8_1 rows the norm kernels already wrote instead of quantising the
/// same floats a second time. Unset keeps today's path.
inline bool Inkling2QfoldUse() {
  const char* env = std::getenv("SUPERROC_INK_QFOLD_USE");
  return env != nullptr && env[0] == '1' && env[1] == '\0';
}

/// Debug check. Opt-in, exactly "1": at the point each folded Q8_1 slot is
/// compared (memcmp) with a standalone quant of the same floats.
inline bool Inkling2QfoldCheck() {
  const char* env = std::getenv("SUPERROC_INK_QFOLD_CHECK");
  return env != nullptr && env[0] == '1' && env[1] == '\0';
}

/// Hidden in 4..8192 and a multiple of 4; rank in 4..128 and a multiple of 4.
inline bool Inkling2ControlFusedShapeOk(std::uint32_t hidden,
                                        std::uint32_t rank) {
  return hidden >= 4 && hidden <= 8192 && (hidden % 4u) == 0 && rank >= 4 &&
         rank <= 128 && (rank % 4u) == 0;
}

/// `count` controls (1..4). Each `down` is F32 [rank, 2 * hidden] with the
/// K dimension contiguous, each gain and forget is F32 [hidden, rank].
/// `cur` is updated in place. The scratch pointers receive the last control's
/// RMS pair, down projection, gain and forget, matching one sequential call.
/// Throws when the shape is outside Inkling2ControlFusedShapeOk, count is
/// outside 1..4, or a pointer is not 16-byte aligned.
void LaunchInkling2ControlFused(const float* const* down,
                                const float* const* gain_w,
                                const float* const* forget_w, float* const* cur,
                                const float* const* message,
                                std::uint32_t count, float* gate_pair,
                                float* gate, float* gain, float* forget,
                                std::uint32_t rank, std::uint32_t hidden,
                                float eps, hipStream_t stream);

/// R-row (1..8) drop-in for LaunchInkling2ControlFused: the pair, down and
/// epilogue kernels with grid y = row over the same shared per-control
/// weights. Control c's row r lives at cur_rows[c] + r * row_stride
/// (message likewise); the last control's user outputs land at row r of the
/// row-block bases with pair_stride (2 * hidden wide), gate_stride (rank)
/// and out_stride (hidden, gain and forget) floats between rows. Each row's
/// outputs are bit-identical to one LaunchInkling2ControlFused call on row
/// r. Throws the same shape errors, plus when rows is outside 1..8.
void LaunchInkling2ControlFusedRows(
    const float* const* down, const float* const* gain_w,
    const float* const* forget_w, float* const* cur_rows,
    const float* const* message_rows, std::uint32_t count,
    float* gate_pair_rows, float* gate_rows, float* gain_rows,
    float* forget_rows, std::uint32_t rank, std::uint32_t hidden, float eps,
    std::uint32_t rows, std::uint32_t row_stride, std::uint32_t pair_stride,
    std::uint32_t gate_stride, std::uint32_t out_stride, hipStream_t stream,
    std::uint32_t msg_stride = 0);

/// One depth-mix of `query` against `args`, written to `copies` adjacent
/// [dim] buffers starting at `out`. `copies` is 1..4. Same sums as
/// LaunchInkling2DepthMix of one column, repeated.
void LaunchInkling2DepthMixCopies(const Inkling2MixArgs& args,
                                  const float* query, float* out,
                                  std::uint32_t dim, std::uint32_t copies,
                                  float eps, hipStream_t stream);

/// Depth-mix of one column into `out`, then the gamma RMS in place.
/// Both stages use `eps`.
/// When qs and ds are non-null, the kernel also writes Q8_1 of `out` (one
/// int8 and one scale per 32 values) after the gamma RMS. Null leaves the
/// float kernel unchanged. dim % 32 == 0 when the pointers are set.
/// qs1/ds1 and qs2/ds2 quantize the same row into two more slots (the aliased
/// k/v prepares). Null pairs are skipped.
void LaunchInkling2DepthMixRms(const Inkling2MixArgs& args, const float* query,
                               float* out, const float* gamma,
                               std::uint32_t dim, float eps, hipStream_t stream,
                               std::int8_t* qs = nullptr, float* ds = nullptr,
                               std::int8_t* qs1 = nullptr, float* ds1 = nullptr,
                               std::int8_t* qs2 = nullptr,
                               float* ds2 = nullptr);

/// `n_rows` in-place gamma RMS norms (1..3) in one launch. Unused rows may
/// be null. Same sum tree as LaunchRMSNorm on a row that is not 5120 wide.
/// A non-null qs/ds pair writes Q8_1 of that row after the gamma RMS.
void LaunchInkling2RmsNormRows(float* x0, const float* w0, float* x1,
                               const float* w1, float* x2, const float* w2,
                               std::uint32_t n_rows, std::uint32_t n, float eps,
                               hipStream_t stream, std::int8_t* qs0 = nullptr,
                               float* ds0 = nullptr, std::int8_t* qs1 = nullptr,
                               float* ds1 = nullptr, std::int8_t* qs2 = nullptr,
                               float* ds2 = nullptr);

/// R-row (1..8) drop-in for LaunchInkling2RmsNormRows. Grid
/// (n_rows, rows); block (sel, r) is the single-row InkRmsRowsKernel body on
/// row r of input sel with the shared gamma, then that row's optional Q8_1.
/// Every per-token pointer (x0/x1/x2, the Q8 code rows, the Q8 scale rows)
/// carries its own row stride. Throws when rows is outside 1..8.
void LaunchInkling2RmsRows(float* x0, std::uint32_t x0_stride, const float* w0,
                           float* x1, std::uint32_t x1_stride, const float* w1,
                           float* x2, std::uint32_t x2_stride, const float* w2,
                           std::uint32_t n_rows, std::uint32_t n,
                           std::uint32_t rows, float eps, hipStream_t stream,
                           std::int8_t* qs0, std::uint32_t qs0_stride,
                           float* ds0, std::uint32_t ds0_stride,
                           std::int8_t* qs1, std::uint32_t qs1_stride,
                           float* ds1, std::uint32_t ds1_stride,
                           std::int8_t* qs2, std::uint32_t qs2_stride,
                           float* ds2, std::uint32_t ds2_stride);

/// One block per query column: that column's depth mix, then its gamma RMS,
/// then an optional Q8_1 of the row. Same operations as LaunchInkling2DepthMix
/// of `n_cols` followed by LaunchInkling2RmsNormRows. n_cols is 1..3.
/// Used where no other launch writes the mix rows before the norm.
void LaunchInkling2DepthMixRmsRows(
    const Inkling2MixArgs& args, const float* query, float* out,
    const float* w0, const float* w1, const float* w2, std::uint32_t n_cols,
    std::uint32_t dim, float eps, hipStream_t stream,
    std::int8_t* qs0 = nullptr, float* ds0 = nullptr,
    std::int8_t* qs1 = nullptr, float* ds1 = nullptr,
    std::int8_t* qs2 = nullptr, float* ds2 = nullptr);

/// R-row (1..8) drop-ins over R rows of one sequence. `args_rows` is a
/// device array of `rows` Inkling2MixArgs (same count in every row); row
/// blocks are contiguous ([dim] / [n_cols * dim] / [copies * dim] floats;
/// Q8 rows hold dim int8 codes + dim / 32 float scales). Gammas are shared
/// across rows. Each
/// row's outputs (F32 and, when the Q8 pairs are set, Q8) are bit-identical
/// to one single-row call on row r. Throws when rows is outside 1..8 (plus
/// each launcher's own range checks).
void LaunchInkling2DepthMixCopiesVerifyRows(
    std::uint32_t count, const Inkling2MixArgs* args_rows,
    const float* query_rows, float* out_rows, std::uint32_t dim,
    std::uint32_t copies, std::uint32_t rows, float eps, hipStream_t stream);

void LaunchInkling2DepthMixRmsVerifyRows(
    std::uint32_t count, const Inkling2MixArgs* args_rows,
    const float* query_rows, float* out_rows, const float* gamma,
    std::uint32_t dim, std::uint32_t rows, float eps, hipStream_t stream,
    std::int8_t* qs_rows = nullptr, float* ds_rows = nullptr,
    std::int8_t* qs1_rows = nullptr, float* ds1_rows = nullptr,
    std::int8_t* qs2_rows = nullptr, float* ds2_rows = nullptr);

void LaunchInkling2DepthMixRmsRowsVerifyRows(
    std::uint32_t count, const Inkling2MixArgs* args_rows,
    const float* query_rows, float* out_rows, const float* w0, const float* w1,
    const float* w2, std::uint32_t n_cols, std::uint32_t dim,
    std::uint32_t rows, float eps, hipStream_t stream,
    std::int8_t* qs0_rows = nullptr, float* ds0_rows = nullptr,
    std::int8_t* qs1_rows = nullptr, float* ds1_rows = nullptr,
    std::int8_t* qs2_rows = nullptr, float* ds2_rows = nullptr);

// Broadcast-query rows depth mixes: query_single is one block shared by all
// rows and the rows' mix arguments travel by value in the kernel arguments
// (448 bytes), so there is no staging launch and no upload. Same arithmetic as
// the query_rows variants.
void LaunchInkling2DepthMixCopiesVerifyRowsBC(
    std::uint32_t count, Inkling2MixArgs8 args, const float* query_single,
    float* out_rows, std::uint32_t dim, std::uint32_t copies,
    std::uint32_t rows, float eps, hipStream_t stream);
void LaunchInkling2DepthMixRmsVerifyRowsBC(
    std::uint32_t count, Inkling2MixArgs8 args, const float* query_single,
    float* out_rows, const float* gamma, std::uint32_t dim, std::uint32_t rows,
    float eps, hipStream_t stream, std::int8_t* qs_rows = nullptr,
    float* ds_rows = nullptr, std::int8_t* qs1_rows = nullptr,
    float* ds1_rows = nullptr, std::int8_t* qs2_rows = nullptr,
    float* ds2_rows = nullptr);
void LaunchInkling2DepthMixRmsRowsVerifyRowsBC(
    std::uint32_t count, Inkling2MixArgs8 args, const float* query_single,
    float* out_rows, const float* w0, const float* w1, const float* w2,
    std::uint32_t n_cols, std::uint32_t dim, std::uint32_t rows, float eps,
    hipStream_t stream, std::int8_t* qs0_rows = nullptr,
    float* ds0_rows = nullptr, std::int8_t* qs1_rows = nullptr,
    float* ds1_rows = nullptr, std::int8_t* qs2_rows = nullptr,
    float* ds2_rows = nullptr);

void LaunchInkling2RmsNormRowsVerifyRows(
    float* x0_rows, const float* w0, float* x1_rows, const float* w1,
    float* x2_rows, const float* w2, std::uint32_t n_rows, std::uint32_t n,
    std::uint32_t rows, float eps, hipStream_t stream,
    std::int8_t* qs0_rows = nullptr, float* ds0_rows = nullptr,
    std::int8_t* qs1_rows = nullptr, float* ds1_rows = nullptr,
    std::int8_t* qs2_rows = nullptr, float* ds2_rows = nullptr);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_CTRL_FUSED_HPP_
