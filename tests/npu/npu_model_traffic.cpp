// The memory traffic of NPU runs, made by CPU threads.
#include "tests/npu/npu_model_traffic.hpp"

#include <immintrin.h>

namespace superroc::npu::test {

__attribute__((target("avx512f"))) void ReadLines(const void* data,
                                                  std::size_t bytes) {
  const char* p = static_cast<const char*>(data);
  __m512i sum = _mm512_setzero_si512();
  for (std::size_t i = 0; i + 64 <= bytes; i += 64)
    sum = _mm512_xor_si512(sum, _mm512_load_si512(p + i));
  volatile int keep = _mm512_reduce_add_epi32(sum);
  (void)keep;
}

__attribute__((target("avx512f"))) void WriteLines(void* data,
                                                   std::size_t bytes) {
  char* p = static_cast<char*>(data);
  const __m512i zero = _mm512_setzero_si512();
  for (std::size_t i = 0; i + 64 <= bytes; i += 64)
    _mm512_stream_si512(reinterpret_cast<__m512i*>(p + i), zero);
  _mm_sfence();
}

}  // namespace superroc::npu::test
