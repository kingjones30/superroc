#pragma once

// Single-token projection GEMVs for the NemoChonk decoder: a Q8_0 kernel, a
// ROCmFP4 FAST (type 101) kernel and a ROCmFP5 (type 141) kernel specialized
// for the model's projection shapes, plus a fused launcher that runs several
// independent projections of one weight format in one launch.
//
// Every output row is computed by one wave: the lanes stride the 32-element
// weight blocks along K, each block is accumulated in f32 in the reference
// dequantize-and-dot order, and the lanes reduce with the same xor-shuffle
// tree as the shared block GEMV. Q8_0 rows therefore match the shared block
// GEMV bit for bit, and a fused launch matches the separate launches.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

// Opaque declaration of the shared weight-format enum (definition in
// src/core/gguf_reader.hpp, which needs C++20 library types the device
// translation unit is not compiled with). The two formats the kernels read
// are named by their GGUF numeric ids below.
namespace superroc::core {
enum class GgmlType : std::uint16_t;
}  // namespace superroc::core

namespace superroc::hip::split_head {
class Rows;
}  // namespace superroc::hip::split_head

namespace superroc::models::nemochonk::rocm {

inline constexpr core::GgmlType kNcGgmlQ8_0 = static_cast<core::GgmlType>(8);
inline constexpr core::GgmlType kNcGgmlRocmFp4Fast =
    static_cast<core::GgmlType>(101);
inline constexpr core::GgmlType kNcGgmlRocmFp5 =
    static_cast<core::GgmlType>(141);

/// One projection y = A x in GGUF orientation: `weights` holds `rows` rows of
/// `cols` contiguous elements in `type`, `x` is `cols` floats and `y` is
/// `rows` floats.
struct NcGemvMatrix {
  const void* weights;
  const float* x;
  float* y;
  std::uint64_t rows;
  std::uint64_t cols;
  core::GgmlType type;
};

/// Two to four activation rows per matrix. Returns false before launching
/// for unsupported shapes. Check launch errors separately.
bool GdpVerifyGroup(const NcGemvMatrix (&m)[6], unsigned tokens,
                    hipStream_t stream);

/// Two to four activation rows per matrix, grouping n=4 DSA or n=2 shared
/// projections. Returns false before launch on unsupported shapes.
bool VerifyInputGroup(const NcGemvMatrix* m, unsigned n, unsigned tokens,
                      hipStream_t stream);

/// Largest number of matrices one fused launch accepts.
inline constexpr std::uint32_t kNcGemvMaxMatrices = 8;

/// True when the kernels handle this weight format and shape: kQ8_0 (34-byte
/// blocks), kQ4_0_ROCMFP4_FAST (17-byte blocks) or kQ5_0_ROCMFP5 (21-byte
/// blocks), with rows and cols in 1..UINT32_MAX and cols a multiple of 32.
/// The launcher returns false, launching nothing, for anything else.
bool NcGemvSupported(core::GgmlType type, std::uint64_t rows,
                     std::uint64_t cols);

/// True when `count` matrices can run in one fused launch: 1 <= count <=
/// kNcGemvMaxMatrices, every pointer is non-null, every shape is supported,
/// and all matrices share one weight format. Their inputs, outputs, row
/// counts and input widths may differ.
bool NcGemvCanFuse(const NcGemvMatrix* matrices, std::uint32_t count);

/// Runs `count` projections in one launch (a single matrix is the count == 1
/// case). Returns false, launching nothing, when !NcGemvCanFuse; returns
/// false after a launch error.
bool NcGemvLaunch(const NcGemvMatrix* matrices, std::uint32_t count,
                  hipStream_t stream);

/// Multi-row verify variant of the single-token GEMV for one matrix: forwards
/// `tokens` activation rows (2..8) of `cols` floats, laid out row-major, in one
/// launch against the same weights, writing `tokens` output rows of `rows`
/// floats, also row-major. Every output row is computed by the same subwarp of
/// lanes striding the same blocks in the same order as NcGemvLaunch's
/// single-token kernel for this shape, with the same per-block dot, the same
/// accumulation (compensated for Q8_0) and the same xor-shuffle reduction, so
/// each row is bit-identical to the single-token launch over the same
/// activation row, while each weight row is read once for all rows. Returns
/// false, launching nothing, for an unsupported shape or a `tokens` outside
/// 2..8; returns false after a launch error.
// Three-row screen, before masking and Q8 rescoring. Fixed width 3072.
bool NcScreen267(const void* fp4, const float* x, float* y, unsigned rows,
                 bool alternate);
// Approximate FP4 shortlist with Q8 refinement. Opt-in online decoding only.
bool NcShortHead(const void* q8, const void* fp4, const float* x, float* y,
                 unsigned rows, unsigned cols, unsigned tokens, float* peak,
                 float margin);
bool NcGemvVerifyM(const void* weights, core::GgmlType type, const float* x,
                   float* y, std::uint64_t rows, std::uint64_t cols,
                   std::uint32_t tokens, hipStream_t stream = nullptr);

/// The output head's rows for the two-stage head (split_head.hpp); null for a
/// head that is not Q8_0 in rows of 32 lanes. Its full head is NcGemvLaunch
/// for one input row and NcGemvVerifyM for more.
std::unique_ptr<superroc::hip::split_head::Rows> NcSplitHeadRows(
    const void* weights, core::GgmlType type, std::uint32_t rows,
    std::uint32_t cols);

/// Screened output head work buffers, owned by the caller (one set per
/// session). `screen` holds one float per output row, `survivors` holds up
/// to 4096 row ids, `meta_i[0]` is the survivor count written by the
/// compaction stage (values above 4096 mean the survivor set overflowed)
/// and `meta_i[1..16]` the top-screen row ids, `meta_d[0]` is the upward
/// rounded head-input norm and `meta_d[1]` the exact maximum M of the
/// top-screen rows.
struct NcHeadScreenWork {
  float* screen;
  std::int32_t* survivors;
  std::int32_t* meta_i;
  double* meta_d;
  float* top_vals;
  std::int32_t* top_ids;
};

/// Rounding allowance factor for the screened head. With u = 2^-24 and an
/// effective accumulation length of 8192 (3072 products, the per-block
/// scale multiplies and the shuffle reduction), the standard dot-product
/// bound gamma_n = n*u/(1-n*u) is below 4.9e-4. The allowance for row i is
/// a_i = kNcHeadScreenGamma * (||w_i||_2 + ||q_i||_2) * ||h||_2, which
/// covers the f32 rounding of both the exact Q8 dot and the 4-bit screen
/// dot: each dot differs from its real value by at most gamma times the
/// sum of |weight * h| terms, and that sum is at most the product of the
/// two vector norms. The survivor upper bound is then formed in f64 as
/// screen_i + E_i * ||h|| + a_i with an upward rounded norm, so no f32
/// rounding in the bound itself can lower it.
inline constexpr double kNcHeadScreenGamma = 0.0005;

/// Largest survivor set the screened head evaluates exactly; a larger set
/// falls back to the full head for that token.
inline constexpr std::uint32_t kNcHeadScreenMaxSurvivors = 4096;
/// Number of top screen rows evaluated exactly to form M.
inline constexpr std::uint32_t kNcHeadScreenTopK = 16;

/// Runs the screened head for one head-input row `x` (`cols` floats):
/// a 4-bit screen GEMV over all `rows`, the top-16 selection with the
/// fused input norm, exact Q8 scores of those rows, survivor compaction
/// by the f64 upper bound against M - `margin`, and exact Q8 scores of
/// the survivors written into `logits` (every other logit -inf). When
/// the survivor count exceeds kNcHeadScreenMaxSurvivors the last stage
/// evaluates the full Q8 head instead. Each stage is one launch on
/// `stream` and no stage reads a value back to the host. `q8_weights`
/// and `fp4_weights` are the Q8_0 head and its 4-bit copy (rows x cols),
/// `err_norm` is E_i per row and `norm_sum` is ||w_i|| + ||q_i|| per row,
/// both f32 rounded up. Returns false, launching the later stages only
/// when the earlier ones launched, after a launch error.
bool NcHeadScreenLaunch(const void* q8_weights, const void* fp4_weights,
                        const float* err_norm, const float* norm_sum,
                        const float* x, float* logits,
                        const NcHeadScreenWork& work, std::uint64_t rows,
                        std::uint64_t cols, float margin, hipStream_t stream);

// Proposal scores followed by one original vocabulary ID per tail band.
// Requires a full vocabulary buffer. Never use these scores for acceptance.
inline constexpr std::uint32_t kNcDraftPrefix = 16384;
struct DraftPick {
  unsigned id, sibling;
  float gap;
  unsigned ids[16];
  float scores[16];
};

bool NcDraftPick(const float* scores, unsigned rows, bool band,
                 DraftPick* output, hipStream_t stream, bool shortlist = false);

bool NcDraftBandLaunch(const void* q8, const void* q4, const float* x,
                       const float* prior, float* scores, std::uint32_t rows,
                       std::uint32_t cols, hipStream_t stream);

}  // namespace superroc::models::nemochonk::rocm
