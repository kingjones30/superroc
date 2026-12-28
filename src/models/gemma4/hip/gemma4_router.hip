// gemma4_router.hip — implementation of gemma4_router.hpp.
//
// The launch is the shared F32 router GEMM of src/core/rocm_fp4: one CTA owns
// a 64-expert by 64-token register tile, K is stepped by 32 in float4, fp32
// accumulation, one writer per output element. The prompt pass issued one
// F32 GEMV launch per row before this.

#include "src/core/rocm_fp4/superroc_fp4_moe_group.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/gemma4/hip/gemma4_router.hpp"

namespace superroc::models::gemma4::gpu {
namespace {

// The shared kernel takes int extents; every value this launcher accepts
// converts to int without narrowing.
constexpr std::uint32_t kMaxExtent = 65536;

}  // namespace

Gemma4Status Gemma4RouterLogitsRows(const float* x, const float* gate,
                                    std::uint32_t k, std::uint32_t n_expert,
                                    std::uint32_t n_rows, float* logits,
                                    hipStream_t stream,
                                    std::int64_t position) {
  if (x == nullptr || gate == nullptr || logits == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (k == 0 || n_expert == 0 || n_rows == 0) {
    return Gemma4Status::kBadArgument;
  }
  // The kernel steps K by 32 values, so a row that is not a multiple of 32
  // would read past its end.
  if ((k % 32) != 0) {
    return Gemma4Status::kBadArgument;
  }
  if (k > kMaxExtent || n_expert > kMaxExtent || n_rows > kMaxExtent) {
    return Gemma4Status::kBadArgument;
  }
  const int rc = superroc_fp4_route_logits_gemm_launch(
      x, gate, static_cast<int>(k), static_cast<int>(n_expert),
      static_cast<int>(n_rows), logits, stream, position);
  if (rc == SUPERROC_FP4_OK) {
    return Gemma4Status::kOk;
  }
  return rc == SUPERROC_FP4_ERR_ARG ? Gemma4Status::kBadArgument
                                    : Gemma4Status::kLaunchFailed;
}

}  // namespace superroc::models::gemma4::gpu
