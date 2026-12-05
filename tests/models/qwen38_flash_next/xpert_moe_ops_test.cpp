// The small-batch routed-expert FFN (xpert_moe) against the FP4 grouped
// expert FFN it replaces: same quantised input, same ids and weights, the
// output rows must be equal byte for byte. Real shapes: Qwen4 (hidden 2048,
// 256 experts, top-8, expert width 512) and Flash-Next (2560, 512, top-10,
// 640), both FP4 types, row groups 1, 2 (the seat default) and 4, 1..3 verify
// rows, every gate/up wave shape. Rows share experts the way verify rows do.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/xpert_moe.hpp"

namespace {

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

float UnitRandom(std::uint32_t* state) noexcept {
  return static_cast<float>(NextRandom(state) >> 8) * (1.0f / 16777216.0f);
}

/// Random FP4 blocks; scale bytes in a range real files use.
std::vector<std::uint8_t> MakeWeights(int qtype, std::size_t rows, int cols,
                                      std::uint32_t seed) {
  const int tsz = superroc_fp4_type_size(qtype);
  const std::size_t blocks = rows * static_cast<std::size_t>(cols / 32);
  std::vector<std::uint8_t> w(blocks * tsz + SUPERROC_FP4_TAIL_PAD);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* p = w.data() + b * tsz;
    for (int i = 0; i < 16; i += 4) {
      const std::uint32_t r = NextRandom(&seed);
      std::memcpy(p + i, &r, 4);
    }
    p[16] = static_cast<std::uint8_t>(0x28 + NextRandom(&seed) % 0x20);
    if (tsz == 18) {
      p[17] = static_cast<std::uint8_t>(0x28 + NextRandom(&seed) % 0x20);
    }
  }
  return w;
}

// Rows each gate/up wave walks side by side.
constexpr int kVariants[] = {1, 2, 4};

struct Shape {
  const char* name;
  int k;
  int n_ff;
  int experts;
  int used;
};

template<typename T>
T* Upload(const std::vector<T>& v) {
  T* d = nullptr;
  CheckHip(hipMalloc(reinterpret_cast<void**>(&d), v.size() * sizeof(T)),
           "hipMalloc");
  CheckHip(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
           "upload");
  return d;
}

int RunShape(const Shape& sh, int qtype, int group, hipStream_t stream) {
  std::uint32_t seed =
      0x9e3779b9u ^ static_cast<std::uint32_t>(sh.k * 131 + qtype * 7 + group);
  const std::size_t gu_rows = static_cast<std::size_t>(sh.experts) * sh.n_ff;
  const std::size_t d_rows = static_cast<std::size_t>(sh.experts) * sh.k;
  uint8_t* gate = Upload(MakeWeights(qtype, gu_rows, sh.k, seed + 1));
  uint8_t* up = Upload(MakeWeights(qtype, gu_rows, sh.k, seed + 2));
  uint8_t* down = Upload(MakeWeights(qtype, d_rows, sh.n_ff, seed + 3));

  const int max_m = 3;
  std::vector<float> x(static_cast<std::size_t>(max_m) * sh.k);
  for (auto& v : x) {
    v = (UnitRandom(&seed) - 0.5f) * 4.0f;
  }
  // Verify rows share most experts: each row keeps a few of the previous
  // row's ids, and every row's ids are distinct.
  std::vector<int> ids(static_cast<std::size_t>(max_m) * sh.used);
  std::vector<float> weights(ids.size());
  for (int t = 0; t < max_m; ++t) {
    std::vector<int> chosen;
    if (t > 0) {
      for (int i = 0; i < sh.used / 2; ++i) {
        chosen.push_back(ids[static_cast<std::size_t>(t - 1) * sh.used + i]);
      }
    }
    while (static_cast<int>(chosen.size()) < sh.used) {
      const int e = static_cast<int>(NextRandom(&seed) % sh.experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    for (int i = 0; i < sh.used; ++i) {
      ids[static_cast<std::size_t>(t) * sh.used + i] = chosen[i];
      weights[static_cast<std::size_t>(t) * sh.used + i] =
          0.02f + UnitRandom(&seed) * 0.3f;
    }
  }
  float* x_d = Upload(x);
  int* ids_d = Upload(ids);
  float* w_d = Upload(weights);
  int8_t* xq = nullptr;
  float* xd = nullptr;
  int8_t* hq = nullptr;
  float* hd = nullptr;
  float* y_ref = nullptr;
  float* y_new = nullptr;
  int* rc = nullptr;
  const std::size_t hn = static_cast<std::size_t>(8) * sh.used * sh.n_ff;
  CheckHip(hipMalloc(reinterpret_cast<void**>(&xq), x.size()), "xq");
  CheckHip(hipMalloc(reinterpret_cast<void**>(&xd), x.size() / 32 * 4), "xd");
  CheckHip(hipMalloc(reinterpret_cast<void**>(&hq), hn), "hq");
  CheckHip(hipMalloc(reinterpret_cast<void**>(&hd), hn / 32 * 4), "hd");
  CheckHip(hipMalloc(reinterpret_cast<void**>(&y_ref), x.size() * 4), "yref");
  CheckHip(hipMalloc(reinterpret_cast<void**>(&y_new), x.size() * 4), "ynew");
  CheckHip(hipHostMalloc(reinterpret_cast<void**>(&rc), sizeof(int)), "rc");
  *rc = 0;

  int failures = 0;
  std::vector<float> a(x.size());
  std::vector<float> b(x.size());
  for (int m = 1; m <= max_m; ++m) {
    if (superroc_fp4_quant_to(x_d, m, sh.k, xq, xd, stream) != 0) {
      throw std::runtime_error("quant_to");
    }
    CheckHip(hipMemsetAsync(y_ref, 0xff, x.size() * 4, stream), "memset");
    if (superroc_fp4_expert_ffn_grouped(
            qtype, gate, up, down, x_d, ids_d, w_d, m, sh.used, sh.experts,
            sh.k, sh.n_ff, 0.0f, y_ref, xq, xd, group, stream) != 0) {
      throw std::runtime_error("reference launch");
    }
    CheckHip(hipStreamSynchronize(stream), "reference sync");
    if (superroc_fp4_expert_ffn_m_check() != 0) {
      throw std::runtime_error("reference status");
    }
    CheckHip(hipMemcpy(a.data(), y_ref, static_cast<std::size_t>(m) * sh.k * 4,
                       hipMemcpyDeviceToHost),
             "download ref");
    for (const int gu : kVariants) {
      CheckHip(hipMemsetAsync(y_new, 0xff, x.size() * 4, stream), "memset");
      if (superroc_xpert_moe_ffn(qtype, gate, up, down, xq, xd, ids_d, w_d, m,
                                 sh.used, sh.experts, sh.k, sh.n_ff, 0.0f,
                                 y_new, hq, hd, rc, group, gu, stream) != 0) {
        throw std::runtime_error("xpert launch");
      }
      CheckHip(hipStreamSynchronize(stream), "xpert sync");
      CheckHip(
          hipMemcpy(b.data(), y_new, static_cast<std::size_t>(m) * sh.k * 4,
                    hipMemcpyDeviceToHost),
          "download new");
      std::size_t diff = 0;
      std::size_t first = 0;
      for (std::size_t i = 0; i < static_cast<std::size_t>(m) * sh.k; ++i) {
        if (std::memcmp(&a[i], &b[i], 4) != 0) {
          if (diff == 0)
            first = i;
          ++diff;
        }
      }
      const bool ok = diff == 0 && *rc == 0;
      std::printf("%s %-10s qtype=%d group=%d m=%d gu_rows=%d: %s",
                  ok ? "PASS" : "FAIL", sh.name, qtype, group, m, gu,
                  ok ? "bytes equal" : "");
      if (!ok) {
        std::printf("%zu of %d differ, first %zu ref %.9g new %.9g rc %d", diff,
                    m * sh.k, first, a[first], b[first], *rc);
        ++failures;
      }
      std::printf("\n");
    }
  }
  // XPERT_BENCH=1: time the routes at m = 3 over 8 weight copies taken in
  // turn (a forward reads each layer's experts from memory, not from cache).
  // Not a check; a guide.
  if (const char* bench = std::getenv("XPERT_BENCH");
      bench != nullptr && bench[0] == '1' && group == 2 && sh.n_ff <= 512) {
    constexpr int kCopies = 8;
    std::vector<uint8_t*> gs{gate}, us{up}, ds{down};
    for (int c = 1; c < kCopies; ++c) {
      gs.push_back(
          Upload(MakeWeights(qtype, gu_rows, sh.k, seed + 10 * c + 1)));
      us.push_back(
          Upload(MakeWeights(qtype, gu_rows, sh.k, seed + 10 * c + 2)));
      ds.push_back(
          Upload(MakeWeights(qtype, d_rows, sh.n_ff, seed + 10 * c + 3)));
    }
    hipEvent_t e0 = nullptr;
    hipEvent_t e1 = nullptr;
    CheckHip(hipEventCreate(&e0), "event");
    CheckHip(hipEventCreate(&e1), "event");
    const int iters = 240;
    const int routes[] = {-1, 1, 2, 4};
    for (int route : routes) {
      for (int pass = 0; pass < 2; ++pass) {
        CheckHip(hipEventRecord(e0, stream), "record");
        for (int i = 0; i < iters; ++i) {
          const int c = i % kCopies;
          if (route < 0) {
            (void)superroc_fp4_expert_ffn_grouped(
                qtype, gs[c], us[c], ds[c], x_d, ids_d, w_d, 3, sh.used,
                sh.experts, sh.k, sh.n_ff, 0.0f, y_ref, xq, xd, group, stream);
          } else {
            (void)superroc_xpert_moe_ffn(qtype, gs[c], us[c], ds[c], xq, xd,
                                         ids_d, w_d, 3, sh.used, sh.experts,
                                         sh.k, sh.n_ff, 0.0f, y_new, hq, hd, rc,
                                         group, route, stream);
          }
        }
        CheckHip(hipEventRecord(e1, stream), "record");
        CheckHip(hipEventSynchronize(e1), "sync");
        float ms = 0.f;
        CheckHip(hipEventElapsedTime(&ms, e0, e1), "elapsed");
        if (pass == 1) {
          if (route < 0) {
            std::printf(
                "BENCH %-10s qtype=%d m=3 separate kernels: %.1f us per call\n",
                sh.name, qtype, ms * 1000.f / iters);
          } else {
            std::printf(
                "BENCH %-10s qtype=%d m=3 xpert gu_rows=%d: %.1f us per call\n",
                sh.name, qtype, route, ms * 1000.f / iters);
          }
        }
      }
    }
    (void)superroc_fp4_expert_ffn_m_check();
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    for (int c = 1; c < kCopies; ++c) {
      (void)hipFree(gs[c]);
      (void)hipFree(us[c]);
      (void)hipFree(ds[c]);
    }
  }
  // A bad expert id is reported, not read.
  {
    std::vector<int> bad(ids);
    bad[1] = sh.experts + 5;
    CheckHip(
        hipMemcpy(ids_d, bad.data(), bad.size() * 4, hipMemcpyHostToDevice),
        "bad ids");
    *rc = 0;
    if (superroc_xpert_moe_ffn(qtype, gate, up, down, xq, xd, ids_d, w_d, 1,
                               sh.used, sh.experts, sh.k, sh.n_ff, 0.0f, y_new,
                               hq, hd, rc, group, 4, stream) != 0) {
      throw std::runtime_error("xpert launch");
    }
    CheckHip(hipStreamSynchronize(stream), "bad id sync");
    const bool ok = *rc == SUPERROC_FP4_ERR_ARG;
    std::printf("%s %-10s qtype=%d group=%d bad id reported\n",
                ok ? "PASS" : "FAIL", sh.name, qtype, group);
    failures += ok ? 0 : 1;
  }
  for (void* p : {static_cast<void*>(gate), static_cast<void*>(up),
                  static_cast<void*>(down), static_cast<void*>(x_d),
                  static_cast<void*>(ids_d), static_cast<void*>(w_d),
                  static_cast<void*>(xq), static_cast<void*>(xd),
                  static_cast<void*>(hq), static_cast<void*>(hd),
                  static_cast<void*>(y_ref), static_cast<void*>(y_new)}) {
    (void)hipFree(p);
  }
  (void)hipHostFree(rc);
  return failures;
}

}  // namespace

int main() {
  try {
    hipStream_t stream = nullptr;
    CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    const Shape shapes[] = {{"qwen4", 2048, 512, 256, 8},
                            {"flashnext", 2560, 640, 512, 10},
                            {"qwen4-7", 2048, 512, 256, 7},
                            {"flashnext-9", 2560, 640, 512, 9}};
    int failures = 0;
    for (const Shape& sh : shapes) {
      for (int qtype :
           {SUPERROC_FP4_Q4_0_ROCMFP4_FAST, SUPERROC_FP4_Q4_0_ROCMFP4}) {
        for (int group : {1, 2, 4}) {
          failures += RunShape(sh, qtype, group, stream);
        }
      }
    }
    (void)hipStreamDestroy(stream);
    std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED",
                failures);
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
