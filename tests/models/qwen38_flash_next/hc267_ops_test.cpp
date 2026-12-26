// SPDX-License-Identifier: MIT
// Stage and output parity against the actual unfused narrow path.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc267.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "tests/testing/step_set.hpp"

namespace {
namespace q = superroc::models::qwen38_flash_next::rocm;

void Check(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}

void Require(bool ok) {
  if (!ok)
    throw std::runtime_error("HC267 operation failed");
}

template<class T>
struct Buffer {
  T* p{};
  std::size_t n;
  explicit Buffer(std::size_t count) : n(count) {
    Check(hipMalloc(&p, (n + 16) * sizeof(T)));
    Check(hipMemset(p, 0xa5, (n + 16) * sizeof(T)));
  }
  ~Buffer() { (void)hipFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Upload(const std::vector<T>& v) {
    Require(v.size() == n);
    Check(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
  }
  void Equal(const Buffer& ref, const char* stage, unsigned m) const {
    const std::size_t bytes = n * sizeof(T);
    std::vector<unsigned char> a(bytes + 16), b(bytes + 16);
    Check(hipMemcpy(a.data(), p, a.size(), hipMemcpyDeviceToHost));
    Check(hipMemcpy(b.data(), ref.p, b.size(), hipMemcpyDeviceToHost));
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (a[i] != b[i] || (i >= bytes && a[i] != 0xa5)) {
        std::fprintf(stderr, "%s row=%zu byte=%zu expected=%02x got=%02x\n",
                     stage, i / (bytes / m), i, b[i], a[i]);
        throw std::runtime_error("HC267 byte mismatch");
      }
    }
  }
};

std::uint32_t state = 0xf721b9u;
unsigned Rand() {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

void Fill(Buffer<std::uint8_t>& w) {
  std::vector<std::uint8_t> data(w.n);
  for (unsigned i = 0; i < data.size(); ++i) {
    data[i] = Rand() & 255;
    if (i % 17 == 16)
      data[i] %= 41;
  }
  w.Upload(data);
}

void Floats(Buffer<float>& x) {
  std::vector<float> v(x.n);
  for (auto& a : v)
    a = (int(Rand() & 65535) - 32768) / 32768.f;
  std::fill_n(v.begin(), 32, 0.f);
  v[32] = -1.f;
  v[33] = 1.f;
  x.Upload(v);
}

void Shape(unsigned h, unsigned m, bool packed,
           const superroc::core::GgufTensorInfo* overlay = nullptr) {
  const unsigned k = 4 * h, r = h / 8;
  const unsigned extra = packed ? 4 : 0;
  constexpr int fast = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  Buffer<std::uint8_t> down((r + extra) * r * 17), up(k * (r / 32) * 17);
  Buffer<float> x(m * k), iw(4 * k), a(m * r), b(m * r), gate(m * k);
  Buffer<float> y(m * h), ref(m * h);
  Buffer<float> inj(m * 4 * (packed ? 1 : q::HcInjectParts(h))), inj_ref(inj.n);
  Buffer<std::uint8_t> cache(m * h / 32 * 36), cache_ref(cache.n);
  Buffer<std::int8_t> codes(m * h), codes_ref(codes.n);
  Buffer<float> scales(m * h / 32), scales_ref(scales.n);
  Fill(down);
  if (overlay) {
    Require(overlay->size_bytes == up.n);
    Check(hipMemcpy(up.p, overlay->data, up.n, hipMemcpyHostToDevice));
  } else {
    Fill(up);
  }
  Floats(x);
  Floats(iw);
  const auto* dw = down.p;
  const auto* uw = up.p;
  auto tail = [&] { return packed ? dw + r * r * 17 : nullptr; };
  auto* partial = packed ? nullptr : iw.p;
  const std::int8_t* qs = nullptr;
  const float* ds = nullptr;
  auto reference = [&] {
    Require(!superroc_fp4_gemv_m(fast, dw, x.p, a.p, k, r, m, nullptr));
    q::SiluScale(a.p, 0.25f, m * r, nullptr);
    Require(!superroc_fp4_gemv_m(fast, uw, a.p, gate.p, r, k, m, nullptr));
    q::HcMixEpilogue(x.p, gate.p, partial, ref.p, inj_ref.p, m, h, 4, nullptr,
                     cache_ref.p, codes_ref.p, scales_ref.p);
    if (packed)
      Require(
          !superroc_fp4_gemv_m(fast, tail(), x.p, inj_ref.p, k, 4, m, nullptr));
  };
  auto fused = [&] {
    Require(!superroc_fp4_quant_m(x.p, m, k, nullptr, &qs, &ds));
    Require(q::Hc267Down(dw, tail(), qs, ds, b.p, inj.p, m, h, nullptr));
    Require(!superroc_fp4_quant_m(b.p, m, r, nullptr, &qs, &ds));
    Require(q::Hc267Up(uw, qs, ds, x.p, partial, y.p, inj.p, cache.p, codes.p,
                       scales.p, m, h, nullptr));
  };
  std::printf("h=%u rows=%u packed=%d\n", h, m, int(packed));
  reference();
  fused();
  Check(hipDeviceSynchronize());
  b.Equal(a, "down+silu", m);
  inj.Equal(inj_ref, "inject", m);
  y.Equal(ref, "mixed", m);
  cache.Equal(cache_ref, "Q8_1", m);
  codes.Equal(codes_ref, "codes", m);
  scales.Equal(scales_ref, "scales", m);
  if (std::getenv("SUPERROC_TEST_HC267_TIME")) {
    // Rotate across 16 disjoint address pairs. Repeating the same
    // matrices can make the entire test fit in L2.
    constexpr int copies = 16;
    Buffer<std::uint8_t> wd(copies * down.n), wu(copies * up.n);
    for (int i = 0; i < copies; ++i) {
      Check(hipMemcpy(wd.p + i * down.n, down.p, down.n,
                      hipMemcpyDeviceToDevice));
      Check(hipMemcpy(wu.p + i * up.n, up.p, up.n, hipMemcpyDeviceToDevice));
    }
    auto time = [&](auto& call) {
      hipEvent_t start{}, end{};
      Check(hipEventCreate(&start));
      Check(hipEventCreate(&end));
      Check(hipEventRecord(start, nullptr));
      for (int n = 0; n < 128; ++n) {
        dw = wd.p + (n % copies) * down.n;
        uw = wu.p + (n % copies) * up.n;
        call();
      }
      Check(hipEventRecord(end, nullptr));
      Check(hipEventSynchronize(end));
      float ms = 0;
      Check(hipEventElapsedTime(&ms, start, end));
      Check(hipEventDestroy(start));
      Check(hipEventDestroy(end));
      return ms * 1000 / 128;
    };
    const float a0 = time(reference);
    const float b0 = time(fused);
    const float b1 = time(fused);
    const float a1 = time(reference);
    std::printf("us %u %u %d %.3f %.3f\n", h, m, int(packed), (a0 + a1) / 2,
                (b0 + b1) / 2);
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    // Optional local overlay fixtures exercise all eighty Qwen4 up
    // matrices without loading a model or serving a request.
    if (argc == 3 && std::strcmp(argv[1], "--overlay") == 0) {
      using Reader = superroc::core::GgufReader;
      std::string error;
      auto file = Reader::OpenFile(argv[2], &error, Reader::FileRole::kSidecar);
      if (!file)
        throw std::runtime_error(error);
      unsigned seen = 0;
      for (const auto& w : file->GetTensors()) {
        if (!w.name.ends_with("hc_attn_up.weight") &&
            !w.name.ends_with("hc_ffn_up.weight"))
          continue;
        Require(w.type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST);
        Require(w.dimensions == std::vector<std::uint64_t>{256, 8192});
        std::cout << w.name << '\n';
        for (unsigned m = 1; m <= 8; ++m)
          Shape(2048, m, false, &w);
        ++seen;
      }
      Require(seen == 80);
      std::printf("PASS HC267 overlay matrices=%u steps=%d\n", seen,
                  superroc::core::CurrentFp4Steps());
      return 0;
    }
    Require(argc == 1);
    Require(superroc::test::StepSetFromEnvironment());
    for (unsigned m = 1; m <= 8; ++m) {
      Shape(2560, m, false);
      Shape(2048, m, false);
      Shape(2048, m, true);
    }
    std::puts("PASS HC267 all 24 shapes");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
