// Inkling 2: verify_mt achieved bandwidth by row count M on the real
// dense shapes of the A4H8X file (attn_q / attn_gate / attn_k / attn_rel /
// attn_output of every physical layer). For each shape and M = 1..8 this
// times superroc_fp4_gemv_verify_m_q (the fold entry: kernel only) and
// superroc_fp4_gemv_verify_m (kernel + input quantisation) in two modes:
// hot (the same layer's weights every rep) and stream (cycling through
// all 24 layers' copies, as a decode pass does). M = 1 uses
// superroc_fp4_gemv_fp4. Prints one VM line per cell with the median
// microseconds per call, GB/s over the weight bytes read once, and
// Gdot/s. Not a test: no pass / fail, no CTest entry.
//   inkling2_verify_m_bench <gguf> [reps=240] [batches=7]
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "inkling2_verify_m_bench built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

void Hip(hipError_t error, const char* what) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "VM_FAIL %s: %s\n", what, hipGetErrorString(error));
    std::exit(1);
  }
}

void Rc(int rc, const char* what) {
  if (rc != SUPERROC_FP4_OK) {
    std::fprintf(stderr, "VM_FAIL %s rc=%d\n", what, rc);
    std::exit(1);
  }
}

constexpr int kLayers = 24;
constexpr int kMaxM = 8;

struct Shape {
  const char* suffix;
  int k = 0;
  int n = 0;
  int qtype = 0;
  std::size_t bytes = 0;
  std::uint8_t* weights = nullptr;  // kLayers copies back to back
};

}  // namespace

int main(int argc, const char* const* argv) {
  if (argc < 2) {
    std::cerr << "usage: inkling2_verify_m_bench <gguf> [reps] [batches]\n";
    return 64;
  }
  const int reps = argc > 2 ? std::atoi(argv[2]) : 240;
  const int batches = argc > 3 ? std::atoi(argv[3]) : 7;
  if (reps < kLayers || batches < 1) {
    std::cerr << "reps must be >= 24 and batches >= 1\n";
    return 64;
  }
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(argv[1], &error);
  if (reader == nullptr) {
    std::fprintf(stderr, "VM_FAIL open: %s\n", error.c_str());
    return 1;
  }
  std::vector<Shape> shapes = {{"attn_q.weight"},
                               {"attn_gate.weight"},
                               {"attn_k.weight"},
                               {"attn_rel.weight"},
                               {"attn_output.weight"}};
  int max_k = 0;
  int max_n = 0;
  for (Shape& s : shapes) {
    for (int layer = 0; layer < kLayers; ++layer) {
      const std::string name = "blk." + std::to_string(layer) + "." + s.suffix;
      const auto* info = reader->FindTensor(name);
      if (info == nullptr || info->data == nullptr ||
          info->dimensions.size() < 2) {
        std::fprintf(stderr, "VM_FAIL missing %s\n", name.c_str());
        return 1;
      }
      const int k = static_cast<int>(info->dimensions[0]);
      const int n = static_cast<int>(info->dimensions[1]);
      const int qtype = static_cast<int>(info->type);
      const std::size_t row = superroc_fp4_row_bytes(qtype, k);
      const std::size_t bytes = row * static_cast<std::size_t>(n);
      if (row == 0 || (k % 32) != 0 || info->size_bytes < bytes) {
        std::fprintf(stderr, "VM_FAIL %s type=%d k=%d n=%d\n", name.c_str(),
                     qtype, k, n);
        return 1;
      }
      if (layer == 0) {
        s.k = k;
        s.n = n;
        s.qtype = qtype;
        s.bytes = bytes;
        Hip(hipMalloc(&s.weights, bytes * kLayers), "malloc weights");
        max_k = std::max(max_k, k);
        max_n = std::max(max_n, n);
      } else if (k != s.k || n != s.n || qtype != s.qtype || bytes != s.bytes) {
        std::fprintf(stderr, "VM_FAIL %s differs from blk.0\n", name.c_str());
        return 1;
      }
      Hip(hipMemcpy(s.weights + bytes * layer, info->data, bytes,
                    hipMemcpyHostToDevice),
          "copy weights");
    }
  }
  Rc(superroc_fp4_verify_m_reserve(kMaxM * max_k), "reserve");
  float* x = nullptr;
  float* y = nullptr;
  std::int8_t* xq = nullptr;
  float* xd = nullptr;
  Hip(hipMalloc(&x, static_cast<std::size_t>(kMaxM) * max_k * sizeof(float)),
      "malloc x");
  Hip(hipMalloc(&y, static_cast<std::size_t>(kMaxM) * max_n * sizeof(float)),
      "malloc y");
  Hip(hipMalloc(&xq, static_cast<std::size_t>(kMaxM) * max_k), "malloc xq");
  Hip(hipMalloc(&xd,
                static_cast<std::size_t>(kMaxM) * (max_k / 32) * sizeof(float)),
      "malloc xd");
  {
    std::vector<float> hx(static_cast<std::size_t>(kMaxM) * max_k);
    std::vector<std::int8_t> hq(hx.size());
    std::vector<float> hd(static_cast<std::size_t>(kMaxM) * (max_k / 32),
                          0.01F);
    for (int t = 0; t < kMaxM; ++t) {
      for (int i = 0; i < max_k; ++i) {
        const std::size_t at =
            static_cast<std::size_t>(t) * max_k + static_cast<std::size_t>(i);
        hx[at] = std::sin(0.017F * static_cast<float>(i + 1) +
                          static_cast<float>(t)) *
                 (0.5F + 0.1F * static_cast<float>(t));
        hq[at] = static_cast<std::int8_t>(((i * 37 + t * 11) % 201) - 100);
      }
    }
    Hip(hipMemcpy(x, hx.data(), hx.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "copy x");
    Hip(hipMemcpy(xq, hq.data(), hq.size(), hipMemcpyHostToDevice), "copy xq");
    Hip(hipMemcpy(xd, hd.data(), hd.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "copy xd");
  }
  hipEvent_t ev0{};
  hipEvent_t ev1{};
  Hip(hipEventCreate(&ev0), "event");
  Hip(hipEventCreate(&ev1), "event");
  std::printf("VM reps=%d batches=%d layers=%d\n", reps, batches, kLayers);
  for (const Shape& s : shapes) {
    for (int mode = 0; mode < 2; ++mode) {
      const char* mode_name = mode == 0 ? "hot" : "stream";
      for (int variant = 0; variant < 2; ++variant) {
        const char* variant_name = variant == 0 ? "mq" : "mf";
        for (int m = 1; m <= kMaxM; ++m) {
          if (m == 1 && variant == 0) {
            continue;  // verify_m_q needs m >= 2; mf covers m == 1
          }
          const auto call = [&](int layer) {
            const std::uint8_t* w = s.weights + s.bytes * layer;
            if (m == 1) {
              return superroc_fp4_gemv_fp4(s.qtype, w, x, y, s.k, s.n, nullptr);
            }
            if (variant == 0) {
              return superroc_fp4_gemv_verify_m_q(s.qtype, w, xq, xd, y, s.k,
                                                  s.n, m, nullptr);
            }
            return superroc_fp4_gemv_verify_m(s.qtype, w, x, y, s.k, s.n, m,
                                              nullptr);
          };
          for (int i = 0; i < 10; ++i) {
            Rc(call(0), "warm");
          }
          Hip(hipDeviceSynchronize(), "warm sync");
          std::vector<double> per_call_us;
          for (int b = 0; b < batches; ++b) {
            Hip(hipEventRecord(ev0, nullptr), "record");
            for (int i = 0; i < reps; ++i) {
              const int layer = mode == 0 ? 0 : (i % kLayers);
              const int rc = call(layer);
              if (rc != SUPERROC_FP4_OK) {
                std::fprintf(stderr, "VM_FAIL %s %s m=%d rc=%d\n", s.suffix,
                             variant_name, m, rc);
                return 1;
              }
            }
            Hip(hipEventRecord(ev1, nullptr), "record");
            Hip(hipEventSynchronize(ev1), "sync");
            float ms = 0.0F;
            Hip(hipEventElapsedTime(&ms, ev0, ev1), "elapsed");
            per_call_us.push_back(static_cast<double>(ms) * 1000.0 / reps);
          }
          std::sort(per_call_us.begin(), per_call_us.end());
          const double us = per_call_us[per_call_us.size() / 2];
          const double seconds = us / 1.0e6;
          const double gbps = static_cast<double>(s.bytes) / 1.0e9 / seconds;
          const double gdots =
              static_cast<double>(m) * s.n * s.k / 1.0e9 / seconds;
          std::printf(
              "VM shape=%s k=%d n=%d qtype=%d bytes=%zu variant=%s mode=%s "
              "m=%d us=%.3f GBps=%.1f Gdotps=%.1f\n",
              s.suffix, s.k, s.n, s.qtype, s.bytes, variant_name, mode_name, m,
              us, gbps, gdots);
          std::fflush(stdout);
        }
      }
    }
  }
  std::printf("VM_DONE\n");
  return 0;
}
#endif  // defined(ENGINE_ENABLE_HIP)
