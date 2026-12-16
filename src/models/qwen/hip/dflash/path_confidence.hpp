#pragma once
#include <cmath>
#include <cstdint>

namespace superroc::hip::kernels {

// The selector already computed this vector including its predecessor
// transition. Estimate the chosen path's share inside that shortlist.
// Never edit the scores, their order, or the already-selected token.
// Invalid inputs signal the host to verify the original, untrimmed chain.
#if defined(__HIPCC__)
__host__ __device__
#endif
    inline float DFlashPathShare(const float* scores, std::uint32_t n,
                                 std::uint32_t best) noexcept {
  if (!scores || !n || best >= n)
    return -1.F;
  const float peak = scores[best];
  float total = 0.F;
  for (std::uint32_t i = 0; i < n; ++i) {
    const float delta = scores[i] - peak;
    if (!(delta <= 0.F))
      return -1.F;
    total += expf(delta);
  }
  return total >= 1.F ? 1.F / total : -1.F;
}

}  // namespace superroc::hip::kernels
