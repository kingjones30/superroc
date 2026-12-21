#pragma once
// Keep this pure so a host test can exhaustively check the lane permutation
// even without a gfx12 device. The GPU supplies the cross-lane exchange.
namespace superroc::amd::wmma {
#if defined(__HIPCC__)
#define SR_LAYOUT_FN __host__ __device__ __forceinline__
#else
#define SR_LAYOUT_FN inline
#endif
template <int Wave, bool ToNative, class Vec, class Exchange>
SR_LAYOUT_FN Vec reorder(Vec x, unsigned lane, Exchange exchange) {
  static_assert(Wave == 32 || Wave == 64);
  constexpr unsigned groups = Wave / 16;
  constexpr unsigned slots = 16 / groups;
  constexpr unsigned step = slots / groups;
  static_assert(sizeof(Vec) == slots * 4);
  const unsigned group = lane / 16;
  Vec y{};
  // Transpose a groups x groups array of blocks. XOR pairs exchange
  // complementary off-diagonal blocks, keeping the diagonal in registers.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
  for (unsigned delta = 0; delta < groups; ++delta) {
    const auto peer = group ^ delta;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (unsigned j = 0; j < step; ++j) {
      const auto src = ToNative ? peer * step + j : j * groups + peer;
      const auto dst = ToNative ? j * groups + peer : peer * step + j;
      const auto value = x[src];
      y[dst] = delta == 0 ? value : exchange(value, delta * 16, src);
    }
  }
  return y;
}
#undef SR_LAYOUT_FN
}  // namespace superroc::amd::wmma
