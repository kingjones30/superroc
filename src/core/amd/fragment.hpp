#pragma once
// Only the 16x16x16 half -> float fragment subset used by DeepSeek.
// Some rocWMMA versions reject 1103/1152 at preprocessing. On gfx12 the
// attention rescale also needs the interleaved layout exposed by gfx11.
#if defined(__gfx1103__) || defined(__gfx1152__) || defined(__gfx1200__) || \
    defined(__gfx1201__)
#include <type_traits>

#include "src/core/amd/wmma.hpp"
namespace sr_matrix {
struct row_major {};
struct col_major {};
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
enum Order { mem_row_major, mem_col_major };
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

template <class Role, int M, int N, int K, class T, class Layout = void>
struct fragment {
  static_assert(M == 16 && N == 16 && K == 16);
  static constexpr bool result = std::is_same_v<Role, accumulator>;
  static_assert(result ? std::is_same_v<T, float> : std::is_same_v<T, __half>);
  using role = Role;
  using layout = Layout;
  static constexpr unsigned num_elements = result ? 8 : 16;
  std::conditional_t<result, Float8, Half16> x;
};
__device__ __forceinline__ unsigned lane32() {
  return __builtin_amdgcn_mbcnt_lo(~0u, 0);
}
template <class F>
__device__ __forceinline__ void fill_fragment(F& a, float v) {
#pragma unroll
  for (int i = 0; i < F::num_elements; ++i) a.x[i] = v;
}
template <class F>
__device__ __forceinline__ void load_matrix_sync(F& a, const __half* p,
                                                 unsigned ld) {
  static_assert(!F::result);
  constexpr bool first = std::is_same_v<typename F::role, matrix_a>;
  constexpr bool row = std::is_same_v<typename F::layout, row_major>;
  const unsigned index = lane32() % 16;
#pragma unroll
  for (unsigned k = 0; k < 16; k++) {
    const auto value = p[first == row ? index * ld + k : k * ld + index];
    a.x[k] = __builtin_bit_cast(_Float16, value);
  }
}
template <class C, class A, class B>
__device__ __forceinline__ void mma_sync(C& d, const A& a, const B& b,
                                         const C& c) {
  d.x = SR_WMMA_F16(a.x, b.x, c.x);
}
template <class F>
__device__ __forceinline__ void store_matrix_sync(float* p, const F& a,
                                                  unsigned ld, Order order) {
  const auto l = lane32(), col = l % 16;
#pragma unroll
  for (unsigned k = 0; k < 8; k++) {
    const auto row = 2 * k + l / 16;
    p[order == mem_row_major ? row * ld + col : col * ld + row] = a.x[k];
  }
}
}  // namespace sr_matrix
#else
#include <rocwmma/rocwmma.hpp>
namespace sr_matrix = rocwmma;
#endif
