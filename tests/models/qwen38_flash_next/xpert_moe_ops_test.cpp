// The small-batch routed-expert FFN (xpert_moe) against the FP4 grouped
// expert FFN it replaces: same quantised input, same ids and weights, the
// output rows must be equal byte for byte. Real shapes: Qwen4 (hidden 2048,
// 256 experts, top-8, expert width 512) and Flash-Next (2560, 512, top-10,
// 640), both FP4 types, row groups 1, 2 (the seat default) and 4, 1..3 verify
// rows, every gate/up wave shape. Rows share experts the way verify rows do.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen38_flash_next/kernels/rocm/xpert_moe.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

extern "C" int superroc_fp4_plan33_compare(const int*, int, int,
                                           unsigned long long*,
                                           unsigned long long*, int*,
                                           hipStream_t);

extern "C" int superroc_fp4_plan65_compare(const int*, int, int, int,
                                           unsigned long long*,
                                           unsigned long long*, int*,
                                           hipStream_t);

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

/// Random FP4 blocks; scale bytes in a range real files use. FP5 uses
/// random low nibbles, random fifth bits and scale bytes 60 to 90.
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
    if (qtype == SUPERROC_FP4_Q5_0_ROCMFP5) {
      const std::uint32_t r = NextRandom(&seed);
      std::memcpy(p + 16, &r, 4);
      p[20] = static_cast<std::uint8_t>(60 + NextRandom(&seed) % 31);
    } else {
      p[16] = static_cast<std::uint8_t>(0x28 + NextRandom(&seed) % 0x20);
      if (tsz == 18) {
        p[17] = static_cast<std::uint8_t>(0x28 + NextRandom(&seed) % 0x20);
      }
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

  const char* opt50 = std::getenv("SUPERROC_FN_MOE50");
  const bool fusion =
      opt50 && std::strcmp(opt50, "1") == 0 && group == 2 &&
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST && sh.k == 2560 &&
      (sh.used == 6 || sh.used == 7 || sh.used == 8 || sh.used == 10) &&
      sh.n_ff == 640 && sh.experts == 32;
  std::uint8_t* w50 = nullptr;
  float *in50 = nullptr, *ref50 = nullptr, *out50 = nullptr;
  void* q50 = nullptr;
  const int stride50 = static_cast<int>(qfn_mmq_q8_1_bytes(1, 640) / 36);
  constexpr int size50 = 3 * 2560 + 8;
  if (fusion) {
    std::uint32_t seed50 = 0x50fc430bu;
    std::vector<std::uint8_t> raw(2560 * 20 * 34);
    for (int i = 0; i < 2560 * 20; ++i) {
      const std::uint16_t scale = 0x1800 + NextRandom(&seed50) % 0x1000;
      std::memcpy(raw.data() + 34 * i, &scale, 2);
      for (int j = 2; j < 34; ++j)
        raw[34 * i + j] = static_cast<std::uint8_t>(NextRandom(&seed50));
    }
    std::vector<float> input(3 * 640);
    for (auto& v : input)
      v = (UnitRandom(&seed50) - 0.5f) * 5.f;
    w50 = Upload(raw);
    in50 = Upload(input);
    CheckHip(hipMalloc(&q50, qfn_mmq_q8_1_bytes(3, 640)), "MOE50 Q8 input");
    CheckHip(hipMalloc(&ref50, 4 * size50), "MOE50 reference");
    CheckHip(hipMalloc(&out50, 4 * size50), "MOE50 output");
    if (qfn_mmq_quantize_q8_1(in50, q50, 3, 640, stream))
      throw std::runtime_error("MOE50 quantize");
  }
  void* gu48 = nullptr;
  const char* mode = std::getenv("SUPERROC_FN_EXPERT48");
  if (mode && std::strcmp(mode, "1") == 0 && group == 2 &&
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST && sh.k == 2560 && sh.used == 7 &&
      sh.n_ff == 640 && sh.experts == 32) {
    CheckHip(hipMalloc(&gu48, gu_rows * 80 * 34), "EXPERT48 weights");
    if (superroc_xpert_pack48(gate, up, gu48, sh.experts, stream))
      throw std::runtime_error("EXPERT48 pack");
  }

  // SUPERROC_TEST_WIDE27=1: rows 1-8 through the grouped route, rows 4-8
  // written to wide27.bin (7 slots), wide27-10.bin (10), wide27-8.bin (8) or
  // wide27-6.bin (6) for a byte comparison across switch sets
  // (wide_routes_check.sh).
  const bool wide =
      std::getenv("SUPERROC_TEST_WIDE27") && group == 2 &&
      (sh.used == 6 || sh.used == 7 || sh.used == 8 || sh.used == 10) &&
      sh.experts == 32 && sh.k == 2560;
  const int max_m = wide ? 8 : 3;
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
  const char* pair = std::getenv("SUPERROC_FN_XPERT_PAIR");
  const char* permuted = std::getenv("SUPERROC_TEST_RANK31");
  const bool pair_fixture = ((pair && std::strcmp(pair, "1") == 0) ||
                             (permuted && std::strcmp(permuted, "1") == 0)) &&
                            group == 2 && sh.k == 2560 && sh.n_ff == 640 &&
                            sh.used == 7 && sh.experts == 32;
  if (pair_fixture && !wide) {
    // ID 0 appears in every token, 1 and 2 skip the middle token,
    // 3 and 4 match only in the first pair, 7 and 8 only in the second.
    // Exercise permuted slots, singleton owners and slot 20 as a partner.
    ids = {0, 1, 2, 3, 4, 5, 6, 7, 4, 8, 0, 9, 10, 3, 8, 11, 7, 2, 12, 0, 1};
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
    if (wide) {
      if (m >= 4) {
        auto* f = std::fopen(sh.used == 10  ? "wide27-10.bin"
                             : sh.used == 8 ? "wide27-8.bin"
                             : sh.used == 6 ? "wide27-6.bin"
                                            : "wide27.bin",
                             m == 4 ? "wx" : "ab");
        const auto count = static_cast<std::size_t>(m) * sh.k;
        if (!f || std::fwrite(a.data(), sizeof(float), count, f) != count ||
            std::fclose(f))
          throw std::runtime_error("wide output");
      }
      continue;
    }
    for (const int gu : kVariants) {
      CheckHip(hipMemsetAsync(y_new, 0xff, x.size() * 4, stream), "memset");
      if (fusion && gu == 2) {
        CheckHip(hipMemsetAsync(ref50, 0xa5, 4 * size50, stream),
                 "MOE50 ref guards");
        CheckHip(hipMemsetAsync(out50, 0xa5, 4 * size50, stream),
                 "MOE50 output guards");
        if (qfn_mmq_q8_0_dense_vec_preq(w50, nullptr, q50, ref50 + 4, 2560, m,
                                        640, stream) ||
            superroc_xpert_moe50(gate, up, down, xq, xd, ids_d, w_d, m,
                                 sh.experts, y_new, hq, hd, rc, w50, q50,
                                 stride50, out50 + 4, sh.used, stream))
          throw std::runtime_error("MOE50 launch");
        CheckHip(hipStreamSynchronize(stream), "MOE50 sync");
        std::vector<std::uint32_t> before(size50), after(size50);
        CheckHip(
            hipMemcpy(before.data(), ref50, 4 * size50, hipMemcpyDeviceToHost),
            "MOE50 oracle");
        CheckHip(
            hipMemcpy(after.data(), out50, 4 * size50, hipMemcpyDeviceToHost),
            "MOE50 candidate");
        for (int i = 0; i < size50; ++i) {
          if (before[i] != after[i] ||
              ((i < 4 || i >= 4 + m * 2560) && after[i] != 0xa5a5a5a5u)) {
            std::fprintf(stderr, "MOE50 mismatch m=%d i=%d ref=%08x new=%08x\n",
                         m, i, unsigned(before[i]), unsigned(after[i]));
            throw std::runtime_error("MOE50 shared mismatch");
          }
        }
        std::printf("MOE50 shared exact m=%d floats=%d guards=ok\n", m,
                    m * 2560);
      } else if (superroc_xpert_moe_ffn48(qtype, gate, up, down, xq, xd, ids_d,
                                          w_d, m, sh.used, sh.experts, sh.k,
                                          sh.n_ff, 0.0f, y_new, hq, hd, rc,
                                          group, gu, stream, gu48) != 0) {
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
      if (std::getenv("SUPERROC_TEST_NARROW34") && group == 2 && gu == 2 &&
          sh.k == 2560 && sh.experts == 32 && sh.used == 7 && m >= 2) {
        auto* file = std::fopen("narrow34.bin", m == 2 ? "wx" : "ab");
        const auto count = static_cast<std::size_t>(m) * sh.k;
        if (!file ||
            std::fwrite(b.data(), sizeof(float), count, file) != count ||
            std::fclose(file))
          throw std::runtime_error("narrow34 output");
      }
      if (std::getenv("SUPERROC_TEST_SLOTS34") && group == 2 && gu == 2 &&
          sh.k == 2560 && sh.experts == 32 && sh.used == 7 && m <= 3) {
        auto* file = std::fopen("slots34.bin", m == 1 ? "wx" : "ab");
        const auto count = static_cast<std::size_t>(m) * sh.k;
        if (!file ||
            std::fwrite(b.data(), sizeof(float), count, file) != count ||
            std::fclose(file))
          throw std::runtime_error("slots34 output");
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
  // XPERT_BENCH1=1: one decode row through the grouped route (two rows per
  // gate/up wave) over 8 weight copies taken in turn, so the weights come
  // from memory. Prints the time per call and the weight bytes read per
  // second. Not a check; a guide.
  if (const char* bench1 = std::getenv("XPERT_BENCH1");
      bench1 != nullptr && bench1[0] == '1' && group == 2 && sh.n_ff == 640 &&
      sh.experts == 32) {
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
    const int iters = 400;
    const double bytes = static_cast<double>(sh.used) *
                         (2.0 * sh.n_ff * (sh.k / 32) +
                          static_cast<double>(sh.k) * (sh.n_ff / 32)) *
                         superroc_fp4_type_size(qtype);
    for (int pass = 0; pass < 3; ++pass) {
      CheckHip(hipEventRecord(e0, stream), "record");
      for (int i = 0; i < iters; ++i) {
        const int c = i % kCopies;
        (void)superroc_xpert_moe_ffn(qtype, gs[c], us[c], ds[c], xq, xd, ids_d,
                                     w_d, 1, sh.used, sh.experts, sh.k, sh.n_ff,
                                     0.0f, y_new, hq, hd, rc, group, 2, stream);
      }
      CheckHip(hipEventRecord(e1, stream), "record");
      CheckHip(hipEventSynchronize(e1), "sync");
      float ms = 0.f;
      CheckHip(hipEventElapsedTime(&ms, e0, e1), "elapsed");
      if (pass > 0) {
        const double us_call = ms * 1000.0 / iters;
        std::printf(
            "BENCH1 %-13s qtype=%d used=%d m=1 pass=%d: %.2f us per call, %.1f "
            "GB/s\n",
            sh.name, qtype, sh.used, pass, us_call, bytes / (us_call * 1e3));
      }
    }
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
    if (pair_fixture)
      bad[20] = bad[1];
    CheckHip(
        hipMemcpy(ids_d, bad.data(), bad.size() * 4, hipMemcpyHostToDevice),
        "bad ids");
    *rc = 0;
    if (fusion) {
      if (superroc_xpert_moe50(gate, up, down, xq, xd, ids_d, w_d,
                               pair_fixture ? 3 : 1, sh.experts, y_new, hq, hd,
                               rc, w50, q50, stride50, out50 + 4, sh.used,
                               stream))
        throw std::runtime_error("MOE50 invalid id launch");
    } else if (superroc_xpert_moe_ffn48(
                   qtype, gate, up, down, xq, xd, ids_d, w_d,
                   pair_fixture ? 3 : 1, sh.used, sh.experts, sh.k, sh.n_ff,
                   0.0f, y_new, hq, hd, rc, group,
                   (pair_fixture || gu48) ? 2 : 4, stream, gu48) != 0) {
      throw std::runtime_error("xpert launch");
    }
    CheckHip(hipStreamSynchronize(stream), "bad id sync");
    const bool ok = *rc == SUPERROC_FP4_ERR_ARG;
    std::printf("%s %-10s qtype=%d group=%d bad id reported\n",
                ok ? "PASS" : "FAIL", sh.name, qtype, group);
    failures += ok ? 0 : 1;
  }
  if (fusion) {
    CheckHip(hipFree(w50), "MOE50 weights");
    CheckHip(hipFree(in50), "MOE50 input");
    CheckHip(hipFree(q50), "MOE50 Q8 input");
    CheckHip(hipFree(out50), "MOE50 output");
    CheckHip(hipFree(ref50), "MOE50 reference");
  }
  if (gu48)
    CheckHip(hipFree(gu48), "free EXPERT48 weights");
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

void CheckPlan33(hipStream_t stream) {
  using Word = unsigned long long;
  constexpr int cap = 121;
  int* ids = nullptr;
  int* errors = nullptr;
  Word* rec = nullptr;
  CheckHip(hipMalloc(&ids, 56 * sizeof(int)), "plan IDs");
  CheckHip(hipMalloc(&errors, 2 * sizeof(int)), "plan errors");
  CheckHip(hipMalloc(&rec, 2 * cap * sizeof(Word)), "plan records");
  std::uint32_t seed = 0x33A11CEu;
  for (int m = 4; m <= 8; ++m) {
    const int slots = 7 * m;
    for (int j = 0; j < 64; ++j) {
      const int experts = j % 3 == 0 ? 1024 : j % 3 == 1 ? 512 : 32;
      int host[56] = {};
      for (int s = 0; s < slots; ++s) {
        const unsigned r = NextRandom(&seed);
        switch (j % 8) {
          case 0:
            host[s] = experts - 1;
            break;
          case 1:
            host[s] = s % experts;
            break;
          case 2:
            host[s] = (s + s / 7) % 7;
            break;
          case 3:
            host[s] = r % 9;
            break;
          case 4:
            host[s] = (s == slots - 1) ? -1 : int(r % experts);
            break;
          case 5:
            host[s] = (s & 1) ? experts : 0;
            break;
          case 6:
            host[s] = (s == 31 || s == 32) ? 0 : 1 + int(r % (experts - 1));
            break;
          default:
            host[s] = r % experts;
            break;
        }
      }
      CheckHip(hipMemcpyAsync(ids, host, slots * sizeof(int),
                              hipMemcpyHostToDevice, stream),
               "plan input");
      CheckHip(hipMemsetAsync(errors, 0, 2 * sizeof(int), stream),
               "plan reset");
      CheckHip(hipMemsetAsync(rec, 0xA5, 2 * cap * sizeof(Word), stream),
               "plan guard");
      if (superroc_fp4_plan33_compare(ids, slots, experts, rec, rec + cap,
                                      errors, stream))
        throw std::runtime_error("planner launch");
      CheckHip(hipStreamSynchronize(stream), "plan sync");
      Word got[2 * cap];
      int status[2];
      CheckHip(hipMemcpy(got, rec, sizeof(got), hipMemcpyDeviceToHost),
               "plan output");
      CheckHip(hipMemcpy(status, errors, sizeof(status), hipMemcpyDeviceToHost),
               "plan status");
      const int expected = j % 8 == 4 || j % 8 == 5 ? SUPERROC_FP4_ERR_ARG : 0;
      if (status[0] != expected || status[1] != expected || !got[0] ||
          got[0] > static_cast<Word>(slots) ||
          std::memcmp(got, got + cap, (1 + got[0]) * sizeof(Word)) ||
          got[cap + 1 + got[0]] != 0xA5A5A5A5A5A5A5A5ull)
        throw std::runtime_error("planner mismatch m=" + std::to_string(m) +
                                 " case=" + std::to_string(j));
    }
    std::printf("PLAN33 rows=%d records and status exact 64/64\n", m);
  }
  CheckHip(hipFree(ids), "plan IDs free");
  CheckHip(hipFree(errors), "plan errors free");
  CheckHip(hipFree(rec), "plan records free");
}

// The two plans of a check pass, written out plainly on the processor. A slot
// with an expert number outside the pool counts as expert 0.
struct HostPlan {
  // One entry per record: expert | slots << 16 | first slot << 24 | ...; a
  // record takes four slots, the fifth of an expert opens another one. The
  // first word is the number of records.
  std::vector<unsigned long long> records{0};
  // Number of experts, then their numbers from 1, their slot counts from 65
  // and their slots from 129, 64 places each. What is not used keeps `fill`.
  std::vector<int> experts;
};

HostPlan PlanOnHost(const int* ids, int slots, int pool, int fill,
                    size_t union_words) {
  HostPlan plan;
  plan.experts.assign(union_words, fill);
  std::vector<int> order;               // experts, first seen first
  std::vector<std::vector<int>> taken;  // the slots of each
  std::vector<std::pair<int, std::vector<int>>> groups;  // expert, 1-4 slots
  for (int s = 0; s < slots; ++s) {
    const int id = ids[s] < 0 || ids[s] >= pool ? 0 : ids[s];
    auto seen = std::find(order.begin(), order.end(), id);
    if (seen == order.end()) {
      order.push_back(id);
      taken.emplace_back();
      seen = order.end() - 1;
    }
    taken[seen - order.begin()].push_back(s);
    auto open = std::find_if(groups.begin(), groups.end(), [id](const auto& g) {
      return g.first == id && g.second.size() < 4;
    });
    if (open == groups.end()) {
      groups.push_back({id, {}});
      open = groups.end() - 1;
    }
    open->second.push_back(s);
  }
  plan.records[0] = groups.size();
  for (const auto& [id, places] : groups) {
    unsigned long long word = id | (unsigned long long)places.size() << 16;
    for (size_t i = 0; i < places.size(); ++i) {
      word |= (unsigned long long)places[i] << (24 + 8 * i);
    }
    plan.records.push_back(word);
  }
  plan.experts[0] = static_cast<int>(order.size());
  for (size_t d = 0; d < order.size(); ++d) {
    plan.experts[1 + d] = order[d];
    plan.experts[65 + d] = static_cast<int>(taken[d].size());
    std::copy(taken[d].begin(), taken[d].end(),
              plan.experts.begin() + 129 + 64 * d);
  }
  return plan;
}

void CheckPlan65(hipStream_t stream) {
  using Word = unsigned long long;
  constexpr int cap = 121;
  int* ids = nullptr;
  int* errors = nullptr;
  Word* rec = nullptr;
  int* unions = nullptr;
  constexpr int kUnion = 129 + 64 * 64;  // one union plan
  constexpr int kUnionRoom = kUnion + 63;
  std::vector<int> plans(2 * kUnionRoom);
  CheckHip(hipMalloc(&unions, plans.size() * sizeof(int)), "union plans");
  CheckHip(hipMalloc(&ids, 64 * sizeof(int)), "plan IDs");
  CheckHip(hipMalloc(&errors, 2 * sizeof(int)), "plan errors");
  CheckHip(hipMalloc(&rec, 2 * cap * sizeof(Word)), "plan records");
  std::uint32_t seed = 0x33A11CEu;
  // Experts a row takes, 3 to 8, so that the slots are not always whole bytes
  // of the mask; and a pool that does not fill the eight bit planes.
  constexpr int kBad[] = {-1, INT_MIN, -256, -65536};
  constexpr int kLarge[] = {0, 1, 65536, INT_MAX};
  for (int m = 1; m <= 8; ++m) {
    int most = 0;  // records of one plan
    for (int j = 0; j < 256; ++j) {
      constexpr int kUsed[] = {8, 7, 5, 3};
      const int used = kUsed[j / 8 % 4];
      const int slots = used * m;
      const int experts = j / 32 % 2 ? 60 : 256;
      const int small = j / 64 % 2;
      const int bad = (j / 32 + j / 128) % 4;
      int host[64] = {};
      for (int s = 0; s < slots; ++s) {
        const unsigned r = NextRandom(&seed);
        switch (j % 8) {
          case 0:
            host[s] = experts - 1;
            break;
          case 1:
            host[s] = s % experts;
            break;
          case 2:
            host[s] = (s + s / 8) % 8;
            break;
          case 3:
            host[s] = r % 9;
            break;
          case 4:
            host[s] =
                (s == (bad & 1 ? 0 : slots - 1)) ? kBad[bad] : int(r % experts);
            break;
          case 5:
            host[s] = !(s & 1) ? 0 : bad == 3 ? INT_MAX : experts + kLarge[bad];
            break;
          case 6:
            host[s] = (s == 31 || s == 32) ? 0 : 1 + int(r % (experts - 1));
            break;
          default:
            host[s] = r % experts;
            break;
        }
      }
      CheckHip(hipMemcpyAsync(ids, host, slots * sizeof(int),
                              hipMemcpyHostToDevice, stream),
               "plan input");
      CheckHip(hipMemsetAsync(errors, 0, 2 * sizeof(int), stream),
               "plan reset");
      CheckHip(hipMemsetAsync(rec, 0xA5, 2 * cap * sizeof(Word), stream),
               "plan guard");
      if (superroc_fp4_plan65_compare(ids, slots, experts, small, rec,
                                      rec + cap, errors, stream))
        throw std::runtime_error("planner launch");
      CheckHip(hipStreamSynchronize(stream), "plan sync");
      Word got[2 * cap];
      int status[2];
      CheckHip(hipMemcpy(got, rec, sizeof(got), hipMemcpyDeviceToHost),
               "plan output");
      CheckHip(hipMemcpy(status, errors, sizeof(status), hipMemcpyDeviceToHost),
               "plan status");
      const int expected = j % 8 == 4 || j % 8 == 5 ? SUPERROC_FP4_ERR_ARG : 0;
      if (status[0] != expected || status[1] != expected || !got[0] ||
          got[0] > static_cast<Word>(slots) ||
          std::memcmp(got, got + cap, (1 + got[0]) * sizeof(Word)) ||
          std::any_of(got + cap + 1 + got[0], got + 2 * cap,
                      [](Word w) { return w != 0xA5A5A5A5A5A5A5A5ull; }))
        throw std::runtime_error("planner mismatch m=" + std::to_string(m) +
                                 " case=" + std::to_string(j));
      const HostPlan host_plan =
          PlanOnHost(host, slots, experts, int(0xA5A5A5A5u), kUnionRoom);
      if (!std::equal(host_plan.records.begin(), host_plan.records.end(),
                      got + cap))
        throw std::runtime_error(
            "planner against the processor, m=" + std::to_string(m) +
            " case=" + std::to_string(j));
      most = std::max(most, int(got[cap]));
      // The union layout: both planners into buffers filled alike, compared
      // whole, so an entry too many is seen as well as a wrong one.
      CheckHip(hipMemsetAsync(errors, 0, 2 * sizeof(int), stream),
               "union reset");
      CheckHip(hipMemsetAsync(unions, 0xA5, plans.size() * sizeof(int), stream),
               "union guard");
      if (superroc_fp4_moe_union_plan_only(ids, m, used, experts, unions,
                                           errors, stream) ||
          superroc_fp4_moe_union_plan_planes(
              ids, m, used, experts, unions + kUnionRoom, errors + 1, stream))
        throw std::runtime_error("union planner launch");
      CheckHip(hipStreamSynchronize(stream), "union sync");
      CheckHip(hipMemcpy(plans.data(), unions, plans.size() * sizeof(int),
                         hipMemcpyDeviceToHost),
               "union output");
      CheckHip(hipMemcpy(status, errors, sizeof(status), hipMemcpyDeviceToHost),
               "union status");
      if (status[0] != expected || status[1] != expected || plans[0] < 1 ||
          plans[0] > slots ||
          !std::equal(plans.begin(), plans.begin() + kUnionRoom,
                      plans.begin() + kUnionRoom))
        throw std::runtime_error(
            "union planner mismatch m=" + std::to_string(m) +
            " case=" + std::to_string(j));
      if (!std::equal(host_plan.experts.begin(), host_plan.experts.end(),
                      plans.begin() + kUnionRoom))
        throw std::runtime_error(
            "union planner against the processor, m=" + std::to_string(m) +
            " case=" + std::to_string(j));
    }
    std::printf(
        "PLAN65 rows=%d, %d to %d slots: records, unions and status exact "
        "256/256, also against the processor; up to %d records\n",
        m, 3 * m, 8 * m, most);
  }
  CheckHip(hipFree(ids), "plan IDs free");
  CheckHip(hipFree(errors), "plan errors free");
  CheckHip(hipFree(rec), "plan records free");
  CheckHip(hipFree(unions), "union plans free");
}

void CheckQ4Wide65(hipStream_t stream) {
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  constexpr int k = 2048, ff = 512, experts = 256, banks = 8;
  std::uint32_t seed = 0x6500ab1u;
  auto* gate = Upload(MakeWeights(type, experts * ff, k, seed + 1));
  auto* up = Upload(MakeWeights(type, experts * ff, k, seed + 2));
  auto* down = Upload(MakeWeights(type, experts * k, ff, seed + 3));
  std::vector<float> x(8 * k);
  for (auto& v : x)
    v = 5.f * (UnitRandom(&seed) - 0.5f);
  auto* in = Upload(x);
  auto* q = Upload(std::vector<std::int8_t>(x.size()));
  auto* d = Upload(std::vector<float>(x.size() / 32));
  std::vector<int> ids(banks * 64);
  std::vector<float> weights(banks * 64);
  for (int bank = 0; bank < banks; ++bank) {
    for (int i = 0; i < 64; ++i) {
      const int t = i / 8, s = i % 8, idx = 64 * bank + i;
      // Cyclic routes, 64 singletons, crossing waves, then changing overlap.
      if (bank == 0)
        ids[idx] = (s + t) % 8;
      else if (bank == 1)
        ids[idx] = 255 - i;
      else if (bank == 2)
        ids[idx] = (i == 31 || i == 32) ? 255 : i + 80;
      else
        ids[idx] = (37 * bank + (i + 5 * t) % (11 * bank - 13)) % experts;
      weights[idx] = 0.002f + 0.26f * UnitRandom(&seed);
    }
  }
  auto* routes = Upload(ids);
  auto* w = Upload(weights);
  auto* y = Upload(std::vector<float>(banks * (8 * k + 8)));
  if (superroc_fp4_quant_to(in, 8, k, q, d, stream))
    throw std::runtime_error("wide65 quant");
  hipEvent_t start, end;
  CheckHip(hipEventCreate(&start), "start event");
  CheckHip(hipEventCreate(&end), "end event");
  auto* file = std::fopen("wide65.bin", "wb");
  if (!file)
    throw std::runtime_error("wide65 file");
  for (int m = 8; m >= 4; --m) {
    const int stride = m * k + 8;
    const int bytes = banks * stride * int(sizeof(float));
    auto run = [&]() {
      for (int b = 0; b < banks; ++b) {
        if (superroc_fp4_expert_ffn_grouped(type, gate, up, down, in,
                                            routes + 64 * b, w + 64 * b, m, 8,
                                            experts, k, ff, (b & 1) ? 0.f : 7.f,
                                            y + b * stride, q, d, 2, stream))
          throw std::runtime_error("wide65 grouped");
      }
    };
    auto read = [&]() {
      CheckHip(hipStreamSynchronize(stream), "wide65 sync");
      if (superroc_fp4_expert_ffn_m_check())
        throw std::runtime_error("wide65 status");
      std::vector<float> got(banks * stride);
      CheckHip(hipMemcpy(got.data(), y, bytes, hipMemcpyDeviceToHost),
               "wide65 read");
      for (int i = 0; i < banks * stride; ++i) {
        if (i % stride < m * k) {
          if (!std::isfinite(got[i]))
            throw std::runtime_error("wide65 missing or nonfinite output");
        } else {
          std::uint32_t bits;
          std::memcpy(&bits, &got[i], 4);
          if (bits != 0xffffffffu)
            throw std::runtime_error("wide65 guard");
        }
      }
      return got;
    };
    CheckHip(hipMemsetAsync(y, 0xff, bytes, stream), "wide65 sentinel");
    run();
    const auto ref = read();
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
             "wide65 capture");
    run();
    CheckHip(hipStreamEndCapture(stream, &graph), "wide65 end capture");
    CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
             "wide65 graph instantiate");
    CheckHip(hipMemsetAsync(y, 0xff, bytes, stream), "wide65 graph sentinel");
    CheckHip(hipGraphLaunch(exec, stream), "wide65 graph launch");
    if (std::memcmp(ref.data(), read().data(), bytes))
      throw std::runtime_error("wide65 graph drift");
    float times[7];
    for (auto& ms : times) {
      CheckHip(hipEventRecord(start, stream), "wide65 start");
      for (int rep = 0; rep < 3; ++rep)
        CheckHip(hipGraphLaunch(exec, stream), "wide65 replay");
      CheckHip(hipEventRecord(end, stream), "wide65 stop");
      CheckHip(hipEventSynchronize(end), "wide65 elapsed");
      CheckHip(hipEventElapsedTime(&ms, start, end), "wide65 time");
    }
    if (std::memcmp(ref.data(), read().data(), bytes))
      throw std::runtime_error("wide65 replay drift");
    std::sort(times, times + 7);
    std::printf("Q4WIDE65 rows=%d graph exact median_us_per_layer=%.4f\n", m,
                times[3] * 1000.f / (3 * banks));
    if (std::fwrite(ref.data(), sizeof(float), ref.size(), file) != ref.size())
      throw std::runtime_error("write wide65");
    CheckHip(hipGraphExecDestroy(exec), "wide65 free graph exec");
    CheckHip(hipGraphDestroy(graph), "wide65 free graph");
  }
  if (std::fclose(file))
    throw std::runtime_error("close wide65");
  CheckHip(hipEventDestroy(start), "wide65 destroy start");
  CheckHip(hipEventDestroy(end), "wide65 destroy end");
  for (void* p : std::vector<void*>{gate, up, down, in, q, d, routes, w, y})
    CheckHip(hipFree(p), "wide65 free");
}

extern "C" int superroc_xpert_control93(const uint8_t*, const uint8_t*,
                                        const uint8_t*, const int8_t*,
                                        const float*, const int*, const float*,
                                        int, float, float*, int8_t*, float*,
                                        int*, hipStream_t);

extern "C" unsigned superroc_xpert_narrow93_rows(void);

// The narrow expert kernels against the grouped ones. Needs a mode in
// SUPERROC_Q4_NARROW93 and SUPERROC_FN_PACK32=1: without them the engine takes
// other kernels, and the comparison would say nothing about these.
void CheckNarrow93(hipStream_t stream) {
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  constexpr int k = 2048, ff = 512, experts = 256, layers = 40;
  const char* flag = std::getenv("SUPERROC_Q4_NARROW93");
  const int mode = flag ? std::atoi(flag) : 0;
  if (mode < 1 || mode > 8)
    throw std::runtime_error("SUPERROC_Q4_NARROW93 needs a mode from 1 to 8");
  std::uint32_t seed = 0x93a35c7u;
  auto* gate = Upload(MakeWeights(type, experts * ff, k, seed + 1));
  auto* up = Upload(MakeWeights(type, experts * ff, k, seed + 2));
  auto* down = Upload(MakeWeights(type, experts * k, ff, seed + 3));
  std::vector<float> x(3 * k);
  for (auto& v : x)
    v = 5.f * (UnitRandom(&seed) - 0.5f);
  auto* in = Upload(x);
  auto* q = Upload(std::vector<int8_t>(x.size()));
  auto* d = Upload(std::vector<float>(x.size() / 32));
  auto* hq = Upload(std::vector<int8_t>(24 * ff));
  auto* hd = Upload(std::vector<float>(24 * ff / 32));
  int* rc = nullptr;
  CheckHip(hipHostMalloc(reinterpret_cast<void**>(&rc), sizeof(int)),
           "narrow status");
  *rc = 0;
  std::vector<int> ids(layers * 24);
  std::vector<float> weights(layers * 24);
  for (int b = 0; b < layers; ++b) {
    for (int i = 0; i < 24; ++i) {
      const int t = i / 8, slot = i % 8;
      const int shared = 2 * (b % 5);
      const int index = slot < shared ? (slot + t) % shared : i;
      ids[24 * b + i] = (67 * b + 31 * index + 255) % experts;
      weights[24 * b + i] = 0.002f + 0.26f * UnitRandom(&seed);
    }
  }
  auto* routes = Upload(ids);
  auto* w = Upload(weights);
  auto* y = Upload(std::vector<float>(layers * (3 * k + 8)));
  if (superroc_fp4_quant_to(in, 3, k, q, d, stream))
    throw std::runtime_error("narrow quant");
  hipEvent_t start, end;
  CheckHip(hipEventCreate(&start), "start");
  CheckHip(hipEventCreate(&end), "end");
  for (int m : {3, 2, 1}) {
    const int stride = m * k + 8, bytes = layers * stride * int(sizeof(float));
    auto run = [&](int arm) {
      for (int b = 0; b < layers; ++b) {
        auto* r = routes + 24 * b;
        auto* a = w + 24 * b;
        auto* out = y + stride * b;
        const float limit = (b % 7 == 0) ? 7.f : 0.f;
        int code = 0;
        if (arm == 0)
          code = superroc_fp4_expert_ffn_grouped(type, gate, up, down, in, r, a,
                                                 m, 8, experts, k, ff, limit,
                                                 out, q, d, 2, stream);
        else if (arm == 1)
          code = superroc_xpert_control93(gate, up, down, q, d, r, a, m, limit,
                                          out, hq, hd, rc, stream);
        else
          code = superroc_xpert_moe_ffn48(type, gate, up, down, q, d, r, a, m,
                                          8, experts, k, ff, limit, out, hq, hd,
                                          rc, 2, 4, stream, nullptr);
        if (code)
          throw std::runtime_error("narrow launch");
      }
    };
    auto read = [&]() {
      CheckHip(hipStreamSynchronize(stream), "narrow sync");
      if (*rc || superroc_fp4_expert_ffn_m_check())
        throw std::runtime_error("narrow status");
      std::vector<float> got(layers * stride);
      CheckHip(hipMemcpy(got.data(), y, bytes, hipMemcpyDeviceToHost),
               "narrow read");
      for (int i = 0; i < layers * stride; ++i) {
        if (i % stride < m * k) {
          if (!std::isfinite(got[i]))
            throw std::runtime_error("missing narrow output");
        } else {
          std::uint32_t bits;
          std::memcpy(&bits, &got[i], 4);
          if (bits != 0xffffffffu)
            throw std::runtime_error("narrow guard");
        }
      }
      return got;
    };
    auto clear = [&]() {
      CheckHip(hipMemsetAsync(y, 0xff, bytes, stream), "narrow sentinel");
    };
    clear();
    run(0);
    const auto ref = read();
    auto compare = [&]() {
      auto got = read();
      if (std::memcmp(ref.data(), got.data(), bytes)) {
        int i = 0;
        while (i < bytes / 4 && !std::memcmp(&ref[i], &got[i], 4))
          ++i;
        throw std::runtime_error("narrow mismatch m=" + std::to_string(m) +
                                 " i=" + std::to_string(i));
      }
    };
    hipGraph_t graph[2]{};
    hipGraphExec_t exec[2]{};
    for (int a = 0; a < 2; ++a) {
      clear();
      run(a + 1);
      compare();
      if (a == 1 && !(superroc_xpert_narrow93_rows() & (1u << m)))
        throw std::runtime_error("the narrow kernels did not run, rows=" +
                                 std::to_string(m));
      CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
               "narrow capture");
      run(a + 1);
      CheckHip(hipStreamEndCapture(stream, &graph[a]), "narrow capture end");
      CheckHip(hipGraphInstantiate(&exec[a], graph[a], nullptr, nullptr, 0),
               "narrow graph");
      clear();
      CheckHip(hipGraphLaunch(exec[a], stream), "narrow graph launch");
      compare();
    }
    float times[2][9]{};
    for (int j = 0; j < 9; ++j) {
      for (int order = 0; order < 2; ++order) {
        const int a = order ^ (j & 1);
        clear();
        CheckHip(hipEventRecord(start, stream), "narrow start");
        CheckHip(hipGraphLaunch(exec[a], stream), "narrow replay");
        CheckHip(hipEventRecord(end, stream), "narrow stop");
        CheckHip(hipEventSynchronize(end), "narrow elapsed");
        CheckHip(hipEventElapsedTime(&times[a][j], start, end), "narrow time");
        compare();
      }
      std::printf(
          "NARROW93 mode=%d rows=%d trial=%d base_ms=%.6f new_ms=%.6f\n", mode,
          m, j, times[0][j], times[1][j]);
    }
    for (int a = 0; a < 2; ++a) {
      std::sort(times[a], times[a] + 9);
      CheckHip(hipGraphExecDestroy(exec[a]), "narrow exec free");
      CheckHip(hipGraphDestroy(graph[a]), "narrow graph free");
    }
    std::printf(
        "NARROW93 mode=%d rows=%d exact layers=40 base_ms=%.6f new_ms=%.6f\n",
        mode, m, times[0][4], times[1][4]);
  }
  CheckHip(hipEventDestroy(start), "free start");
  CheckHip(hipEventDestroy(end), "free end");
  CheckHip(hipHostFree(rc), "free narrow status");
  for (void* p :
       std::vector<void*>{gate, up, down, in, q, d, hq, hd, routes, w, y})
    CheckHip(hipFree(p), "free narrow");
}

// SUPERROC_TEST_LEFT_OUT=1: a slot without an expert (weight zero, id
// SUPERROC_FP4_NO_EXPERT) must give the bytes of the same slot with its expert
// and weight zero, for one to eight rows, and read nothing of the scratch it
// left unwritten: that is filled with not-a-numbers here.
int CheckLeftOut(hipStream_t stream) {
  const Shape shapes[] = {{"flashnext", 2560, 640, 32, 10},
                          {"flashnext", 2560, 640, 32, 8},
                          {"flashnext", 2560, 640, 32, 7},
                          {"flashnext", 2560, 640, 32, 6},
                          {"qwen4", 2048, 512, 32, 8}};
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  constexpr int group = 2;
  constexpr int rows = 8;
  const char* walk = std::getenv("SUPERROC_FN_XPERT_GU_ROWS");
  const int gu = walk != nullptr ? std::atoi(walk) : 2;
  int failures = 0;
  std::uint32_t seed = 0x1ef70a7u;
  for (const Shape& sh : shapes) {
    const std::size_t up_rows = static_cast<std::size_t>(sh.experts) * sh.n_ff;
    const std::size_t down_rows = static_cast<std::size_t>(sh.experts) * sh.k;
    std::uint8_t* gate = Upload(MakeWeights(type, up_rows, sh.k, seed + 1));
    std::uint8_t* up = Upload(MakeWeights(type, up_rows, sh.k, seed + 2));
    std::uint8_t* down =
        Upload(MakeWeights(type, down_rows, sh.n_ff, seed + 3));
    std::vector<float> x(static_cast<std::size_t>(rows) * sh.k);
    for (float& v : x)
      v = (UnitRandom(&seed) - 0.5F) * 4.0F;
    float* x_d = Upload(x);
    const std::size_t hidden =
        static_cast<std::size_t>(rows) * sh.used * sh.n_ff;
    std::int8_t *xq = nullptr, *hq = nullptr;
    float *xd = nullptr, *hd = nullptr, *y = nullptr;
    int* rc = nullptr;
    CheckHip(hipMalloc(reinterpret_cast<void**>(&xq), x.size()), "xq");
    CheckHip(hipMalloc(reinterpret_cast<void**>(&xd), x.size() / 32 * 4), "xd");
    CheckHip(hipMalloc(reinterpret_cast<void**>(&hq), hidden), "hq");
    CheckHip(hipMalloc(reinterpret_cast<void**>(&hd), hidden / 32 * 4), "hd");
    CheckHip(hipMalloc(reinterpret_cast<void**>(&y), x.size() * 4), "y");
    CheckHip(hipHostMalloc(reinterpret_cast<void**>(&rc), sizeof(int)), "rc");
    for (int m = 1; m <= rows; ++m) {
      // Share of the slots without an expert: some, most, all but the first.
      for (const float share : {0.0F, 0.3F, 0.7F, 1.0F}) {
        const int slots = m * sh.used;
        std::vector<int> all(slots), some(slots);
        std::vector<float> weights(slots);
        for (int t = 0; t < m; ++t) {
          std::vector<int> row;
          while (static_cast<int>(row.size()) < sh.used) {
            // Few experts, so that rows share them.
            const int e = static_cast<int>(NextRandom(&seed) % 16U);
            if (std::find(row.begin(), row.end(), e) == row.end())
              row.push_back(e);
          }
          for (int i = 0; i < sh.used; ++i) {
            const int f = t * sh.used + i;
            const bool out = i != 0 && UnitRandom(&seed) < share;
            all[f] = row[i];
            some[f] = out ? static_cast<int>(SUPERROC_FP4_NO_EXPERT) : row[i];
            weights[f] = out ? 0.0F : 0.02F + UnitRandom(&seed) * 0.3F;
          }
        }
        float* w_d = Upload(weights);
        if (superroc_fp4_quant_to(x_d, m, sh.k, xq, xd, stream) != 0)
          throw std::runtime_error("left out: quantize");
        std::vector<std::vector<float>> got;
        for (const std::vector<int>* ids : {&all, &some}) {
          int* ids_d = Upload(*ids);
          for (const bool narrow : {false, true}) {
            if (narrow && m > 3)
              continue;
            CheckHip(hipMemsetAsync(y, 0xff, x.size() * 4, stream), "y");
            CheckHip(hipMemsetAsync(hd, 0xff, hidden / 32 * 4, stream), "hd");
            *rc = 0;
            const int code =
                narrow ? superroc_xpert_moe_ffn48(
                             type, gate, up, down, xq, xd, ids_d, w_d, m,
                             sh.used, sh.experts, sh.k, sh.n_ff, 0.0F, y, hq,
                             hd, rc, group, gu, stream, nullptr)
                       : superroc_fp4_expert_ffn_grouped(
                             type, gate, up, down, x_d, ids_d, w_d, m, sh.used,
                             sh.experts, sh.k, sh.n_ff, 0.0F, y, xq, xd, group,
                             stream);
            if (code != 0)
              throw std::runtime_error("left out: launch");
            CheckHip(hipStreamSynchronize(stream), "left out: sync");
            if (*rc != 0 || (!narrow && superroc_fp4_expert_ffn_m_check() != 0))
              throw std::runtime_error("left out: an expert was refused");
            std::vector<float> v(static_cast<std::size_t>(m) * sh.k);
            CheckHip(
                hipMemcpy(v.data(), y, v.size() * 4, hipMemcpyDeviceToHost),
                "left out: download");
            got.push_back(std::move(v));
          }
          CheckHip(hipFree(ids_d), "left out: ids");
        }
        CheckHip(hipFree(w_d), "left out: weights");
        for (std::size_t r = 1; r < got.size(); ++r) {
          if (std::memcmp(got[0].data(), got[r].data(), got[0].size() * 4) !=
              0) {
            std::printf("LEFT OUT %s-%d rows=%d share=%.1f route %zu differs\n",
                        sh.name, sh.used, m, static_cast<double>(share), r);
            ++failures;
          }
        }
        for (const float v : got[0]) {
          if (!std::isfinite(v))
            throw std::runtime_error("left out: not finite");
        }
      }
    }
    for (void* p : {static_cast<void*>(gate), static_cast<void*>(up),
                    static_cast<void*>(down), static_cast<void*>(x_d),
                    static_cast<void*>(xq), static_cast<void*>(xd),
                    static_cast<void*>(hq), static_cast<void*>(hd),
                    static_cast<void*>(y)})
      CheckHip(hipFree(p), "left out: free");
    CheckHip(hipHostFree(rc), "left out: free");
  }
  std::printf("Left out: %d failure(s)\n", failures);
  return failures;
}

static size_t Fp5RowOff(int id, int n_rows, int j, size_t rb, int tsz,
                        int group) {
  return ((size_t)id * (size_t)n_rows + (size_t)(j & -group)) * rb +
         (size_t)(j & (group - 1)) * (size_t)tsz;
}

static float Fp5DotRow(const uint8_t* w, int id, int row, int n_rows, size_t rb,
                       int tsz, int group, const int8_t* xq, const float* xd,
                       int nblk) {
  constexpr int type = SUPERROC_FP4_Q5_0_ROCMFP5;
  float acc = 0.f;
  const size_t base = Fp5RowOff(id, n_rows, row, rb, tsz, group);
  const int stride = tsz * group;
  for (int qb = 0; qb < nblk; ++qb) {
    const uint8_t* blk = w + base + (size_t)qb * (size_t)stride;
    const float scale = ::superroc::core::Fp5ScaleOf(blk[20]);
    int s0 = 0, s1 = 0;
    for (int i = 0; i < 32; ++i) {
      const int code = superroc_fp4_term_block(type, blk, i).c0;
      const int qv = (int)xq[qb * 32 + i];
      if (i < 16)
        s0 += code * qv;
      else
        s1 += code * qv;
    }
    const float s = scale * (float)s0 + scale * (float)s1;
    acc += xd[qb] * s;
  }
  return acc;
}

// FP5 Qwen4: 2048 -> 512 -> 2048, 256 experts, top-8, groups 1/2/4,
// rows 1/2/3 (all groups) and 8 (group 2). Host loop over term_block
// is the reference; GPU generic (gu 2) and narrow (gu 4, group 2,
// rows 1..3 with SUPERROC_Q4_NARROW93 and PACK32) must match it and
// each other byte for byte.
int CheckFp5Q5(hipStream_t stream) {
  constexpr int type = SUPERROC_FP4_Q5_0_ROCMFP5;
  constexpr int k = 2048, ff = 512, experts = 256, used = 8;
  constexpr int tsz = 21;
  const size_t rb_k = superroc_fp4_row_bytes(type, k);
  const size_t rb_ff = superroc_fp4_row_bytes(type, ff);
  if (rb_k != 1344 || rb_ff != 336) {
    std::printf("FAIL fp5 row bytes %zu %zu\n", rb_k, rb_ff);
    return 1;
  }
  if (!superroc_xpert_moe_supported(type, 1, used, k, ff, 2)) {
    std::printf("FAIL fp5 not supported\n");
    return 1;
  }
  const char* flag = std::getenv("SUPERROC_Q4_NARROW93");
  const int req =
      flag && flag[0] >= '1' && flag[0] <= '8' && !flag[1] ? flag[0] - '0' : 0;
  const char* pe = std::getenv("SUPERROC_FN_PACK32");
  const bool pack = pe && pe[0] == '1' && !pe[1];
  int failures = 0;
  const int groups[] = {1, 2, 4};
  const int ms[] = {1, 2, 3, 4, 6, 8};
  for (int group : groups) {
    for (int m : ms) {
      if (m > 3 && group != 2)
        continue;
      std::uint32_t seed = 0x5f3759dfu ^ (uint32_t)(group * 131 + m * 17);
      const size_t gu_rows = (size_t)experts * (size_t)ff;
      const size_t d_rows = (size_t)experts * (size_t)k;
      std::vector<uint8_t> gate_h = MakeWeights(type, gu_rows, k, seed + 1);
      std::vector<uint8_t> up_h = MakeWeights(type, gu_rows, k, seed + 2);
      std::vector<uint8_t> down_h = MakeWeights(type, d_rows, ff, seed + 3);
      std::vector<float> x_h((size_t)m * (size_t)k);
      for (float& v : x_h)
        v = (UnitRandom(&seed) - 0.5f) * 4.f;
      std::vector<int> ids((size_t)m * (size_t)used);
      std::vector<float> wts(ids.size());
      for (int t = 0; t < m; ++t) {
        std::vector<int> chosen;
        if (t > 0) {
          for (int i = 0; i < used / 2; ++i)
            chosen.push_back(ids[(size_t)(t - 1) * used + i]);
        }
        while ((int)chosen.size() < used) {
          int e = (int)(NextRandom(&seed) % (uint32_t)experts);
          if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
            chosen.push_back(e);
        }
        for (int i = 0; i < used; ++i) {
          ids[(size_t)t * used + i] = chosen[i];
          wts[(size_t)t * used + i] = 0.02f + UnitRandom(&seed) * 0.3f;
        }
      }
      uint8_t* gate = Upload(gate_h);
      uint8_t* up = Upload(up_h);
      uint8_t* down = Upload(down_h);
      float* x_d = Upload(x_h);
      int* ids_d = Upload(ids);
      float* w_d = Upload(wts);
      int8_t* xq = nullptr;
      float* xd = nullptr;
      int8_t* hq = nullptr;
      float* hd = nullptr;
      float* y_d = nullptr;
      int* rc = nullptr;
      CheckHip(hipMalloc((void**)&xq, x_h.size()), "fp5 xq");
      CheckHip(hipMalloc((void**)&xd, x_h.size() / 32 * 4), "fp5 xd");
      const size_t hn = (size_t)m * (size_t)used * (size_t)ff;
      CheckHip(hipMalloc((void**)&hq, hn), "fp5 hq");
      CheckHip(hipMalloc((void**)&hd, hn / 32 * 4), "fp5 hd");
      CheckHip(hipMalloc((void**)&y_d, x_h.size() * 4), "fp5 y");
      CheckHip(hipHostMalloc((void**)&rc, sizeof(int)), "fp5 rc");
      *rc = 0;
      if (superroc_fp4_quant_to(x_d, m, k, xq, xd, stream) != 0)
        throw std::runtime_error("fp5 quant");
      std::vector<int8_t> xq_h(x_h.size());
      std::vector<float> xd_h(x_h.size() / 32);
      CheckHip(hipMemcpy(xq_h.data(), xq, xq_h.size(), hipMemcpyDeviceToHost),
               "fp5 xq down");
      CheckHip(
          hipMemcpy(xd_h.data(), xd, xd_h.size() * 4, hipMemcpyDeviceToHost),
          "fp5 xd down");
      CheckHip(hipStreamSynchronize(stream), "fp5 quant sync");
      std::vector<float> ref((size_t)m * (size_t)k, 0.f);
      for (int t = 0; t < m; ++t) {
        const int8_t* xq_t = xq_h.data() + (size_t)t * (size_t)k;
        const float* xd_t = xd_h.data() + (size_t)t * (size_t)(k / 32);
        for (int s = 0; s < used; ++s) {
          const int id = ids[(size_t)t * used + s];
          const float w = wts[(size_t)t * used + s];
          std::vector<float> h(ff);
          for (int j = 0; j < ff; ++j) {
            const float g = Fp5DotRow(gate_h.data(), id, j, ff, rb_k, tsz,
                                      group, xq_t, xd_t, k / 32);
            const float u = Fp5DotRow(up_h.data(), id, j, ff, rb_k, tsz, group,
                                      xq_t, xd_t, k / 32);
            h[j] = superroc_fp4_swiglu_elem(g, u, 0.f);
            if (!std::isfinite(h[j]))
              throw std::runtime_error("fp5 host nonfinite");
          }
          std::vector<int8_t> hq_s(ff);
          std::vector<float> hd_s(ff / 32);
          for (int jb = 0; jb < ff; jb += 32) {
            float amax = 0.f, peak = 0.f;
            for (int j = 0; j < 32; ++j) {
              const float v = h[jb + j], a = fabsf(v);
              if (a > amax) {
                amax = a;
                peak = v;
              }
            }
            const float d = peak / 127.f;
            const float inv = d != 0.f ? 1.f / d : 0.f;
            hd_s[jb / 32] = d;
            for (int j = 0; j < 32; ++j)
              hq_s[jb + j] = (int8_t)roundf(h[jb + j] * inv);
          }
          for (int j = 0; j < k; ++j) {
            const float p = Fp5DotRow(down_h.data(), id, j, k, rb_ff, tsz,
                                      group, hq_s.data(), hd_s.data(), ff / 32);
            ref[(size_t)t * k + j] += w * p;
          }
        }
      }
      for (float v : ref) {
        if (!std::isfinite(v))
          throw std::runtime_error("fp5 host ref nonfinite");
      }
      std::vector<float> got2((size_t)m * (size_t)k);
      std::vector<float> got4((size_t)m * (size_t)k);
      // The error against the host. It adds the blocks in another order. A
      // middle value next to a rounding edge may then take the neighbouring
      // whole number, which moves an expert's whole output by up to 1/127 of
      // its peak: the error is held against the size of the row.
      const auto check = [&](const std::vector<float>& got, const char* what) {
        double sum = 0.0;
        double miss = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
          const double d = (double)got[i] - (double)ref[i];
          sum += (double)ref[i] * (double)ref[i];
          miss += d * d;
        }
        const double rms = std::sqrt(sum / (double)got.size());
        size_t bad = 0;
        for (size_t i = 0; i < got.size(); ++i) {
          bad += !std::isfinite(got[i]) ||
                 std::fabs((double)got[i] - (double)ref[i]) > 0.03 * rms;
        }
        const bool ok = bad == 0 && miss <= 2.5e-5 * sum;
        std::printf("%s fp5 qwen4 group=%d m=%d %s: error %.2e, %zu far\n",
                    ok ? "PASS" : "FAIL", group, m, what, std::sqrt(miss / sum),
                    bad);
        failures += !ok;
      };
      // From four rows on: every routed expert read once (needs
      // SUPERROC_Q4_WIDE65).
      if (superroc_fp5_once_supported(m, used, experts, k, ff, group) != 0) {
        CheckHip(hipMemsetAsync(y_d, 0xff, x_h.size() * 4, stream),
                 "fp5 once memset");
        if (superroc_fp4_expert_ffn_grouped(
                type, gate, up, down, x_d, ids_d, w_d, m, used, experts, k, ff,
                0.f, y_d, xq, xd, group, stream) != SUPERROC_FP4_OK)
          throw std::runtime_error("fp5 once launch");
        CheckHip(hipStreamSynchronize(stream), "fp5 once sync");
        CheckHip(
            hipMemcpy(got2.data(), y_d, got2.size() * 4, hipMemcpyDeviceToHost),
            "fp5 once download");
        check(got2, "once");
      }
      for (int gu : {2, 4}) {
        CheckHip(hipMemsetAsync(y_d, 0xff, x_h.size() * 4, stream),
                 "fp5 memset");
        *rc = 0;
        if (superroc_xpert_moe_ffn48(type, gate, up, down, xq, xd, ids_d, w_d,
                                     m, used, experts, k, ff, 0.f, y_d, hq, hd,
                                     rc, group, gu, stream, nullptr) != 0)
          throw std::runtime_error("fp5 launch");
        CheckHip(hipStreamSynchronize(stream), "fp5 sync");
        if (*rc != 0)
          throw std::runtime_error("fp5 status");
        std::vector<float>& got = gu == 2 ? got2 : got4;
        CheckHip(
            hipMemcpy(got.data(), y_d, got.size() * 4, hipMemcpyDeviceToHost),
            "fp5 download");
        check(got, gu == 2 ? "gu=2" : "gu=4");
        if (gu == 4 && group == 2 && m <= 3 && req && pack) {
          if (!(superroc_xpert_narrow93_rows() & (1u << m))) {
            std::printf("FAIL fp5 narrow93 did not run m=%d\n", m);
            ++failures;
          } else {
            std::printf("PASS fp5 narrow93 ran m=%d\n", m);
          }
        }
      }
      if (std::memcmp(got2.data(), got4.data(), got2.size() * 4) != 0) {
        size_t i = 0;
        while (i < got2.size() && !std::memcmp(&got2[i], &got4[i], 4))
          ++i;
        std::printf(
            "FAIL fp5 gu2 vs gu4 group=%d m=%d first %zu "
            "%.9g vs %.9g\n",
            group, m, i, got2[i], got4[i]);
        ++failures;
      } else {
        std::printf("PASS fp5 gu2 vs gu4 group=%d m=%d bytes equal\n", group,
                    m);
      }
      for (void* p : {static_cast<void*>(gate), static_cast<void*>(up),
                      static_cast<void*>(down), static_cast<void*>(x_d),
                      static_cast<void*>(ids_d), static_cast<void*>(w_d),
                      static_cast<void*>(xq), static_cast<void*>(xd),
                      static_cast<void*>(hq), static_cast<void*>(hd),
                      static_cast<void*>(y_d)}) {
        (void)hipFree(p);
      }
      (void)hipHostFree(rc);
    }
  }
  std::printf("FP5 Qwen4: %d failure(s)\n", failures);
  return failures;
}

int FloatSteps(float a, float b) {
  if (std::memcmp(&a, &b, 4) == 0)
    return 0;
  if (!std::isfinite(a) || !std::isfinite(b))
    return 1000;
  float x = a;
  for (int n = 1; n <= 2; ++n) {
    x = std::nextafterf(x, b);
    if (std::memcmp(&x, &b, 4) == 0)
      return n;
  }
  return 3;
}

std::vector<std::uint8_t> SliceExpertBytes(const std::vector<std::uint8_t>& w,
                                           const std::vector<int>& keep,
                                           std::size_t rows_per,
                                           std::size_t row_bytes) {
  const std::size_t one = rows_per * row_bytes;
  std::vector<std::uint8_t> out(keep.size() * one + SUPERROC_FP4_TAIL_PAD);
  for (std::size_t i = 0; i < keep.size(); ++i) {
    std::memcpy(out.data() + i * one,
                w.data() + static_cast<std::size_t>(keep[i]) * one, one);
  }
  return out;
}

int CheckPlacedFfn(hipStream_t stream) {
  constexpr int k = 2048, ff = 512, experts = 256, used = 8, group = 2;
  constexpr int low = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  constexpr int high = SUPERROC_FP4_Q5_0_ROCMFP5;
  std::uint32_t seed = 0x71ACEF11U;
  const size_t rb_k_lo = superroc_fp4_row_bytes(low, k);
  const size_t rb_ff_lo = superroc_fp4_row_bytes(low, ff);
  const size_t rb_k_hi = superroc_fp4_row_bytes(high, k);
  const size_t rb_ff_hi = superroc_fp4_row_bytes(high, ff);
  auto gate_lo_h = MakeWeights(low, (size_t)experts * ff, k, seed + 1);
  auto up_lo_h = MakeWeights(low, (size_t)experts * ff, k, seed + 2);
  auto down_lo_h = MakeWeights(low, (size_t)experts * k, ff, seed + 3);
  auto gate_hi_h = MakeWeights(high, (size_t)experts * ff, k, seed + 4);
  auto up_hi_h = MakeWeights(high, (size_t)experts * ff, k, seed + 5);
  auto down_hi_h = MakeWeights(high, (size_t)experts * k, ff, seed + 6);

  std::vector<int> low_of(experts, 0), keep_lo, keep_hi;
  std::vector<int> place_low(experts, SUPERROC_FP4_NO_EXPERT);
  std::vector<int> place_high(experts, SUPERROC_FP4_NO_EXPERT);
  int n_low = 0, n_high = 0;
  for (int e = 0; e < experts; ++e) {
    if (NextRandom(&seed) & 1u) {
      low_of[e] = 1;
      place_low[e] = n_low++;
      keep_lo.push_back(e);
    }
  }
  if (n_low == 0 || n_low == experts) {
    low_of.assign(experts, 0);
    keep_lo.clear();
    keep_hi.clear();
    n_low = n_high = 0;
    place_low.assign(experts, SUPERROC_FP4_NO_EXPERT);
    place_high.assign(experts, SUPERROC_FP4_NO_EXPERT);
    for (int e = 0; e < experts; ++e) {
      if (e < experts / 2) {
        low_of[e] = 1;
        place_low[e] = n_low++;
        keep_lo.push_back(e);
      }
    }
  }
  for (int e = 0; e < experts; ++e) {
    if (!low_of[e]) {
      place_high[e] = n_high++;
      keep_hi.push_back(e);
    }
  }

  auto gate_lo_c = SliceExpertBytes(gate_lo_h, keep_lo, ff, rb_k_lo);
  auto up_lo_c = SliceExpertBytes(up_lo_h, keep_lo, ff, rb_k_lo);
  auto down_lo_c = SliceExpertBytes(down_lo_h, keep_lo, k, rb_ff_lo);
  auto gate_hi_c = SliceExpertBytes(gate_hi_h, keep_hi, ff, rb_k_hi);
  auto up_hi_c = SliceExpertBytes(up_hi_h, keep_hi, ff, rb_k_hi);
  auto down_hi_c = SliceExpertBytes(down_hi_h, keep_hi, k, rb_ff_hi);

  uint8_t* gate_lo_f = Upload(gate_lo_h);
  uint8_t* up_lo_f = Upload(up_lo_h);
  uint8_t* down_lo_f = Upload(down_lo_h);
  uint8_t* gate_hi_f = Upload(gate_hi_h);
  uint8_t* up_hi_f = Upload(up_hi_h);
  uint8_t* down_hi_f = Upload(down_hi_h);
  uint8_t* gate_lo = Upload(gate_lo_c);
  uint8_t* up_lo = Upload(up_lo_c);
  uint8_t* down_lo = Upload(down_lo_c);
  uint8_t* gate_hi = Upload(gate_hi_c);
  uint8_t* up_hi = Upload(up_hi_c);
  uint8_t* down_hi = Upload(down_hi_c);
  auto group_w = [&](uint8_t* w, int type, size_t rows, int cols) {
    if (superroc_fp4_group_rows(w, type, rows, cols, group, stream) != 0)
      throw std::runtime_error("group rows");
  };
  group_w(gate_lo_f, low, (size_t)experts * ff, k);
  group_w(up_lo_f, low, (size_t)experts * ff, k);
  group_w(down_lo_f, low, (size_t)experts * k, ff);
  group_w(gate_hi_f, high, (size_t)experts * ff, k);
  group_w(up_hi_f, high, (size_t)experts * ff, k);
  group_w(down_hi_f, high, (size_t)experts * k, ff);
  group_w(gate_lo, low, keep_lo.size() * ff, k);
  group_w(up_lo, low, keep_lo.size() * ff, k);
  group_w(down_lo, low, keep_lo.size() * k, ff);
  group_w(gate_hi, high, keep_hi.size() * ff, k);
  group_w(up_hi, high, keep_hi.size() * ff, k);
  group_w(down_hi, high, keep_hi.size() * k, ff);
  CheckHip(hipStreamSynchronize(stream), "group sync");

  int* d_place_low = Upload(place_low);
  int* d_place_high = Upload(place_high);
  std::vector<int> none_low(experts, SUPERROC_FP4_NO_EXPERT);
  std::vector<int> none_high(experts, SUPERROC_FP4_NO_EXPERT);
  int* d_none_low = Upload(none_low);
  int* d_none_high = Upload(none_high);

  int failures = 0;
  const int ms[] = {1, 2, 3, 4, 5, 6, 7, 8, 33};
  for (int m : ms) {
    std::vector<float> x((size_t)m * k);
    for (float& v : x)
      v = (UnitRandom(&seed) - 0.5f) * 4.f;
    std::vector<int> ids((size_t)m * used);
    std::vector<float> wts(ids.size());
    for (int t = 0; t < m; ++t) {
      std::vector<int> chosen;
      chosen.push_back(SUPERROC_FP4_NO_EXPERT);
      while ((int)chosen.size() < used) {
        int e = (int)(NextRandom(&seed) % (uint32_t)experts);
        if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
          chosen.push_back(e);
      }
      for (int i = 0; i < used; ++i) {
        ids[(size_t)t * used + i] = chosen[i];
        wts[(size_t)t * used + i] = chosen[i] == SUPERROC_FP4_NO_EXPERT
                                        ? 0.f
                                        : 0.02f + UnitRandom(&seed) * 0.3f;
      }
    }
    // A slot without an expert has the weight 0: the down kernels of the
    // read-once route look at the weight, not at the id.
    std::vector<float> wts_lo = wts, wts_hi = wts;
    for (size_t i = 0; i < ids.size(); ++i) {
      const bool any = ids[i] != SUPERROC_FP4_NO_EXPERT;
      wts_lo[i] = any && low_of[ids[i]] ? wts[i] : 0.f;
      wts_hi[i] = any && !low_of[ids[i]] ? wts[i] : 0.f;
    }
    std::vector<int> ids_lo = ids, ids_hi = ids;
    for (int& e : ids_lo) {
      if (e != SUPERROC_FP4_NO_EXPERT && !low_of[e])
        e = SUPERROC_FP4_NO_EXPERT;
    }
    for (int& e : ids_hi) {
      if (e != SUPERROC_FP4_NO_EXPERT && low_of[e])
        e = SUPERROC_FP4_NO_EXPERT;
    }

    float* x_d = Upload(x);
    int* ids_d = Upload(ids);
    int* ids_lo_d = Upload(ids_lo);
    int* ids_hi_d = Upload(ids_hi);
    float* w_d = Upload(wts);
    float* w_lo_d = Upload(wts_lo);
    float* w_hi_d = Upload(wts_hi);
    int8_t* xq = nullptr;
    float* xd = nullptr;
    int8_t* hq = nullptr;
    float* hd = nullptr;
    float* y = nullptr;
    int* rc = nullptr;
    const size_t hn = (size_t)m * used * ff;
    CheckHip(hipMalloc((void**)&xq, x.size()), "placed xq");
    CheckHip(hipMalloc((void**)&xd, x.size() / 32 * 4), "placed xd");
    CheckHip(hipMalloc((void**)&hq, hn), "placed hq");
    CheckHip(hipMalloc((void**)&hd, hn / 32 * 4), "placed hd");
    CheckHip(hipMalloc((void**)&y, x.size() * 4), "placed y");
    CheckHip(hipHostMalloc((void**)&rc, sizeof(int)), "placed rc");
    *rc = 0;
    if (m <= 8) {
      if (superroc_fp4_quant_to(x_d, m, k, xq, xd, stream) != 0)
        throw std::runtime_error("placed quant");
    } else {
      const int nb = m * k / 32;
      // 33 rows sit past quant_to; the placed FFN quantises x itself.
      (void)nb;
    }

    std::vector<int8_t> hq_ref_lo(hn), hq_ref_hi(hn), hq_got(hn);
    std::vector<float> hd_ref_lo(hn / 32), hd_ref_hi(hn / 32), hd_got(hn / 32);
    std::vector<float> y_lo(x.size()), y_hi(x.size()), y_got(x.size());

    auto download_hq = [&](std::vector<int8_t>& q, std::vector<float>& d) {
      CheckHip(hipMemcpy(q.data(), hq, hn, hipMemcpyDeviceToHost), "hq down");
      CheckHip(hipMemcpy(d.data(), hd, hn / 32 * 4, hipMemcpyDeviceToHost),
               "hd down");
    };

    if (m <= 3) {
      CheckHip(hipMemsetAsync(hq, 0, hn, stream), "hq zero lo");
      CheckHip(hipMemsetAsync(hd, 0, hn / 32 * 4, stream), "hd zero lo");
      if (superroc_xpert_moe_ffn48(low, gate_lo_f, up_lo_f, down_lo_f, xq, xd,
                                   ids_lo_d, w_d, m, used, experts, k, ff, 0.f,
                                   y, hq, hd, rc, group, 4, stream,
                                   nullptr) != 0)
        throw std::runtime_error("placed xpert low ref");
      CheckHip(hipStreamSynchronize(stream), "xpert low sync");
      download_hq(hq_ref_lo, hd_ref_lo);
      CheckHip(
          hipMemcpy(y_lo.data(), y, y_lo.size() * 4, hipMemcpyDeviceToHost),
          "y low");
      CheckHip(hipMemsetAsync(hq, 0, hn, stream), "hq zero hi");
      CheckHip(hipMemsetAsync(hd, 0, hn / 32 * 4, stream), "hd zero hi");
      if (superroc_xpert_moe_ffn48(high, gate_hi_f, up_hi_f, down_hi_f, xq, xd,
                                   ids_hi_d, w_d, m, used, experts, k, ff, 0.f,
                                   y, hq, hd, rc, group, 4, stream,
                                   nullptr) != 0)
        throw std::runtime_error("placed xpert high ref");
      CheckHip(hipStreamSynchronize(stream), "xpert high sync");
      download_hq(hq_ref_hi, hd_ref_hi);
      CheckHip(
          hipMemcpy(y_hi.data(), y, y_hi.size() * 4, hipMemcpyDeviceToHost),
          "y high");
      CheckHip(hipMemsetAsync(hq, 0, hn, stream), "hq zero placed");
      CheckHip(hipMemsetAsync(hd, 0, hn / 32 * 4, stream), "hd zero placed");
      if (superroc_xpert_moe_placed(low, gate_lo, up_lo, down_lo, d_place_low,
                                    high, gate_hi, up_hi, down_hi, d_place_high,
                                    xq, xd, ids_d, w_d, m, used, experts, k, ff,
                                    0.f, y, hq, hd, rc, group, 0, stream) != 0)
        throw std::runtime_error("placed xpert launch");
      CheckHip(hipStreamSynchronize(stream), "placed xpert sync");
      download_hq(hq_got, hd_got);
      CheckHip(
          hipMemcpy(y_got.data(), y, y_got.size() * 4, hipMemcpyDeviceToHost),
          "y placed");
    } else {
      auto run_grouped = [&](int type, uint8_t* g, uint8_t* u, uint8_t* d,
                             int* idp, const float* wdp,
                             std::vector<float>& yout,
                             std::vector<int8_t>& qout,
                             std::vector<float>& dout) {
        CheckHip(hipMemsetAsync(y, 0, x.size() * 4, stream), "y zero");
        const int8_t* qin = m <= 8 ? xq : nullptr;
        const float* din = m <= 8 ? xd : nullptr;
        if (superroc_fp4_expert_ffn_grouped(type, g, u, d, x_d, idp, wdp, m,
                                            used, experts, k, ff, 0.f, y, qin,
                                            din, group, stream) != 0)
          throw std::runtime_error("placed grouped ref");
        CheckHip(hipStreamSynchronize(stream), "grouped ref sync");
        CheckHip(
            hipMemcpy(yout.data(), y, yout.size() * 4, hipMemcpyDeviceToHost),
            "y grouped");
        if (superroc_fp4_q8m_peek(qout.data(), dout.data(), (int)hn) != 0)
          throw std::runtime_error("q8m peek");
      };
      if (m <= 8) {
        run_grouped(low, gate_lo_f, up_lo_f, down_lo_f, ids_lo_d, w_lo_d, y_lo,
                    hq_ref_lo, hd_ref_lo);
        if (superroc_fp5_once_supported(m, used, experts, k, ff, group) != 0) {
          run_grouped(high, gate_hi_f, up_hi_f, down_hi_f, ids_hi_d, w_hi_d,
                      y_hi, hq_ref_hi, hd_ref_hi);
        } else {
          if (superroc_fp4_expert_ffn_placed(
                  low, gate_lo, up_lo, down_lo, d_none_low, high, gate_hi,
                  up_hi, down_hi, d_place_high, x_d, ids_d, w_d, m, used,
                  experts, k, ff, 0.f, y, xq, xd, group, 0,
                  stream) != SUPERROC_FP4_OK)
            throw std::runtime_error("placed high-only");
          CheckHip(hipStreamSynchronize(stream), "high-only sync");
          CheckHip(
              hipMemcpy(y_hi.data(), y, y_hi.size() * 4, hipMemcpyDeviceToHost),
              "y high-only");
          if (superroc_fp4_q8m_peek(hq_ref_hi.data(), hd_ref_hi.data(),
                                    (int)hn) != 0)
            throw std::runtime_error("q8m peek high");
        }
      } else {
        auto run_one = [&](const int* plow, const int* phigh,
                           std::vector<float>& yout, std::vector<int8_t>& qout,
                           std::vector<float>& dout) {
          if (superroc_fp4_expert_ffn_placed(
                  low, gate_lo, up_lo, down_lo, plow, high, gate_hi, up_hi,
                  down_hi, phigh, x_d, ids_d, w_d, m, used, experts, k, ff, 0.f,
                  y, nullptr, nullptr, group, 0, stream) != SUPERROC_FP4_OK)
            throw std::runtime_error("placed 33 one level");
          CheckHip(hipStreamSynchronize(stream), "placed 33 sync");
          CheckHip(
              hipMemcpy(yout.data(), y, yout.size() * 4, hipMemcpyDeviceToHost),
              "y 33");
          if (superroc_fp4_q8m_peek(qout.data(), dout.data(), (int)hn) != 0)
            throw std::runtime_error("q8m peek 33");
        };
        run_one(d_place_low, d_none_high, y_lo, hq_ref_lo, hd_ref_lo);
        run_one(d_none_low, d_place_high, y_hi, hq_ref_hi, hd_ref_hi);
      }
      const int8_t* qin = m <= 8 ? xq : nullptr;
      const float* din = m <= 8 ? xd : nullptr;
      if (superroc_fp4_expert_ffn_placed(
              low, gate_lo, up_lo, down_lo, d_place_low, high, gate_hi, up_hi,
              down_hi, d_place_high, x_d, ids_d, w_d, m, used, experts, k, ff,
              0.f, y, qin, din, group, 0, stream) != SUPERROC_FP4_OK)
        throw std::runtime_error("placed grouped launch");
      CheckHip(hipStreamSynchronize(stream), "placed grouped sync");
      CheckHip(
          hipMemcpy(y_got.data(), y, y_got.size() * 4, hipMemcpyDeviceToHost),
          "y placed grouped");
      if (superroc_fp4_q8m_peek(hq_got.data(), hd_got.data(), (int)hn) != 0)
        throw std::runtime_error("q8m peek placed");
    }

    std::vector<int8_t> hq_f1(hn);
    std::vector<float> hd_f1(hn / 32), y_f1(x.size());
    *rc = 0;
    if (m <= 3) {
      CheckHip(hipMemsetAsync(hq, 0, hn, stream), "hq zero fused");
      CheckHip(hipMemsetAsync(hd, 0, hn / 32 * 4, stream), "hd zero fused");
      if (superroc_xpert_moe_placed(low, gate_lo, up_lo, down_lo, d_place_low,
                                    high, gate_hi, up_hi, down_hi, d_place_high,
                                    xq, xd, ids_d, w_d, m, used, experts, k, ff,
                                    0.f, y, hq, hd, rc, group, 1, stream) != 0)
        throw std::runtime_error("placed xpert fused launch");
      CheckHip(hipStreamSynchronize(stream), "placed xpert fused sync");
      download_hq(hq_f1, hd_f1);
      CheckHip(
          hipMemcpy(y_f1.data(), y, y_f1.size() * 4, hipMemcpyDeviceToHost),
          "y placed fused");
    } else {
      const int8_t* qin1 = m <= 8 ? xq : nullptr;
      const float* din1 = m <= 8 ? xd : nullptr;
      if (superroc_fp4_expert_ffn_placed(
              low, gate_lo, up_lo, down_lo, d_place_low, high, gate_hi, up_hi,
              down_hi, d_place_high, x_d, ids_d, w_d, m, used, experts, k, ff,
              0.f, y, qin1, din1, group, 1, stream) != SUPERROC_FP4_OK)
        throw std::runtime_error("placed grouped fused launch");
      CheckHip(hipStreamSynchronize(stream), "placed grouped fused sync");
      CheckHip(
          hipMemcpy(y_f1.data(), y, y_f1.size() * 4, hipMemcpyDeviceToHost),
          "y placed grouped fused");
      if (superroc_fp4_q8m_peek(hq_f1.data(), hd_f1.data(), (int)hn) != 0)
        throw std::runtime_error("q8m peek placed fused");
    }

    size_t bad_hq = 0, bad_hd = 0, bad_y = 0;
    for (int t = 0; t < m; ++t) {
      for (int s = 0; s < used; ++s) {
        const int e = ids[(size_t)t * used + s];
        if (e == SUPERROC_FP4_NO_EXPERT)
          continue;
        const size_t off = ((size_t)t * used + s) * ff;
        const auto& qref = low_of[e] ? hq_ref_lo : hq_ref_hi;
        const auto& dref = low_of[e] ? hd_ref_lo : hd_ref_hi;
        bad_hq += std::memcmp(hq_got.data() + off, qref.data() + off, ff) != 0;
        bad_hd += std::memcmp(hd_got.data() + off / 32, dref.data() + off / 32,
                              (ff / 32) * 4) != 0;
      }
    }
    // A row's experts are added in the order of the launch's plan, which is not
    // the order of a launch that holds one level only: the sums may differ by
    // rounding, measured against the size of the row's values.
    double worst = 0.0;
    for (int t = 0; t < m; ++t) {
      double scale = 0.0;
      for (int c = 0; c < k; ++c) {
        const size_t i = (size_t)t * k + c;
        scale = std::max(
            {scale, std::fabs((double)y_lo[i]), std::fabs((double)y_hi[i])});
      }
      for (int c = 0; c < k; ++c) {
        const size_t i = (size_t)t * k + c;
        const double off =
            std::fabs((double)y_got[i] - ((double)y_lo[i] + (double)y_hi[i]));
        worst = std::max(worst, superroc::test::OrInf(off / scale));
        bad_y += !(off <= 1e-6 * scale);
      }
    }
    // Fused (one launch per stage) against unfused (two): hq/hd identical,
    // y within rounding of the row's largest value.
    for (int t = 0; t < m; ++t) {
      for (int s = 0; s < used; ++s) {
        const size_t off = ((size_t)t * used + s) * ff;
        bad_hq += std::memcmp(hq_f1.data() + off, hq_got.data() + off, ff) != 0;
        bad_hd += std::memcmp(hd_f1.data() + off / 32, hd_got.data() + off / 32,
                              (ff / 32) * 4) != 0;
      }
    }
    for (int t = 0; t < m; ++t) {
      double scale = 0.0;
      for (int c = 0; c < k; ++c) {
        const size_t i = (size_t)t * k + c;
        scale = std::max(scale, std::fabs((double)y_got[i]));
      }
      for (int c = 0; c < k; ++c) {
        const size_t i = (size_t)t * k + c;
        const double off = std::fabs((double)y_f1[i] - (double)y_got[i]);
        const double rel = scale > 0.0 ? off / scale : off;
        worst = std::max(worst, superroc::test::OrInf(rel));
        bad_y += !(off <= 1e-6 * scale);
      }
    }
    const bool ok = bad_hq == 0 && bad_hd == 0 && bad_y == 0;
    std::printf("%s placed FFN m=%d hq %zu hd %zu y %zu worst %.2e\n",
                ok ? "PASS" : "FAIL", m, bad_hq, bad_hd, bad_y, worst);
    failures += !ok;

    for (void* p : {static_cast<void*>(x_d), static_cast<void*>(ids_d),
                    static_cast<void*>(ids_lo_d), static_cast<void*>(ids_hi_d),
                    static_cast<void*>(w_d), static_cast<void*>(w_lo_d),
                    static_cast<void*>(w_hi_d), static_cast<void*>(xq),
                    static_cast<void*>(xd), static_cast<void*>(hq),
                    static_cast<void*>(hd), static_cast<void*>(y)})
      (void)hipFree(p);
    (void)hipHostFree(rc);
  }

  // Edge cases: every expert low (high place table empty), every expert
  // high (low table empty), and ids holding NO_EXPERT. Fused must match
  // unfused in each, on both the 1..3-row and the 4..8-row routes.
  for (int m : {2, 4}) {
    for (int edge = 0; edge < 3; ++edge) {
      std::vector<float> xe((size_t)m * k);
      for (float& v : xe)
        v = (UnitRandom(&seed) - 0.5f) * 4.f;
      std::vector<int> ide((size_t)m * used);
      std::vector<float> wte(ide.size());
      const int* plow = d_place_low;
      const int* phigh = d_place_high;
      const char* ename = nullptr;
      if (edge == 0) {
        ename = "all-low";
        for (size_t i = 0; i < ide.size(); ++i) {
          ide[i] = keep_lo[NextRandom(&seed) % keep_lo.size()];
          wte[i] = 0.02f + UnitRandom(&seed) * 0.3f;
        }
        phigh = d_none_high;
      } else if (edge == 1) {
        ename = "all-high";
        for (size_t i = 0; i < ide.size(); ++i) {
          ide[i] = keep_hi[NextRandom(&seed) % keep_hi.size()];
          wte[i] = 0.02f + UnitRandom(&seed) * 0.3f;
        }
        plow = d_none_low;
      } else {
        ename = "no-expert";
        for (size_t i = 0; i < ide.size(); ++i) {
          ide[i] = SUPERROC_FP4_NO_EXPERT;
          wte[i] = 0.f;
        }
      }
      float* xe_d = Upload(xe);
      int* ide_d = Upload(ide);
      float* wte_d = Upload(wte);
      int8_t* xqe = nullptr;
      float* xde = nullptr;
      int8_t* hqe = nullptr;
      float* hde = nullptr;
      float* ye = nullptr;
      int* rce = nullptr;
      const size_t hne = (size_t)m * used * ff;
      CheckHip(hipMalloc((void**)&xqe, xe.size()), "edge xq");
      CheckHip(hipMalloc((void**)&xde, xe.size() / 32 * 4), "edge xd");
      CheckHip(hipMalloc((void**)&hqe, hne), "edge hq");
      CheckHip(hipMalloc((void**)&hde, hne / 32 * 4), "edge hd");
      CheckHip(hipMalloc((void**)&ye, xe.size() * 4), "edge y");
      CheckHip(hipHostMalloc((void**)&rce, sizeof(int)), "edge rc");
      *rce = 0;
      if (superroc_fp4_quant_to(xe_d, m, k, xqe, xde, stream) != 0)
        throw std::runtime_error("edge quant");
      std::vector<int8_t> ehq0(hne), ehq1(hne);
      std::vector<float> ehd0(hne / 32), ehd1(hne / 32);
      std::vector<float> ey0(xe.size()), ey1(xe.size());
      for (int fused = 0; fused <= 1; ++fused) {
        *rce = 0;
        if (m <= 3) {
          CheckHip(hipMemsetAsync(hqe, 0, hne, stream), "edge hq zero");
          CheckHip(hipMemsetAsync(hde, 0, hne / 32 * 4, stream),
                   "edge hd zero");
          if (superroc_xpert_moe_placed(
                  low, gate_lo, up_lo, down_lo, plow, high, gate_hi, up_hi,
                  down_hi, phigh, xqe, xde, ide_d, wte_d, m, used, experts, k,
                  ff, 0.f, ye, hqe, hde, rce, group, fused, stream) != 0)
            throw std::runtime_error("edge xpert placed");
          CheckHip(hipStreamSynchronize(stream), "edge xpert sync");
          auto& eq = fused == 0 ? ehq0 : ehq1;
          auto& ed = fused == 0 ? ehd0 : ehd1;
          CheckHip(hipMemcpy(eq.data(), hqe, hne, hipMemcpyDeviceToHost),
                   "edge hq down");
          CheckHip(
              hipMemcpy(ed.data(), hde, hne / 32 * 4, hipMemcpyDeviceToHost),
              "edge hd down");
          auto& ey = fused == 0 ? ey0 : ey1;
          CheckHip(
              hipMemcpy(ey.data(), ye, ey.size() * 4, hipMemcpyDeviceToHost),
              "edge y down");
        } else {
          if (superroc_fp4_expert_ffn_placed(
                  low, gate_lo, up_lo, down_lo, plow, high, gate_hi, up_hi,
                  down_hi, phigh, xe_d, ide_d, wte_d, m, used, experts, k, ff,
                  0.f, ye, xqe, xde, group, fused, stream) != SUPERROC_FP4_OK)
            throw std::runtime_error("edge grouped placed");
          CheckHip(hipStreamSynchronize(stream), "edge grouped sync");
          auto& ey = fused == 0 ? ey0 : ey1;
          CheckHip(
              hipMemcpy(ey.data(), ye, ey.size() * 4, hipMemcpyDeviceToHost),
              "edge y down");
          auto& eq = fused == 0 ? ehq0 : ehq1;
          auto& ed = fused == 0 ? ehd0 : ehd1;
          if (superroc_fp4_q8m_peek(eq.data(), ed.data(), (int)hne) != 0)
            throw std::runtime_error("edge q8m peek");
        }
      }
      size_t ehq = 0, ehd = 0, ey_bad = 0;
      for (size_t i = 0; i < hne; i += ff) {
        ehq += std::memcmp(ehq1.data() + i, ehq0.data() + i, ff) != 0;
        ehd += std::memcmp(ehd1.data() + i / 32, ehd0.data() + i / 32,
                           (ff / 32) * 4) != 0;
      }
      double eworst = 0.0;
      for (int t = 0; t < m; ++t) {
        double scale = 0.0;
        for (int c = 0; c < k; ++c) {
          const size_t i = (size_t)t * k + c;
          scale = std::max(scale, std::fabs((double)ey0[i]));
        }
        for (int c = 0; c < k; ++c) {
          const size_t i = (size_t)t * k + c;
          const double off = std::fabs((double)ey1[i] - (double)ey0[i]);
          const double rel = scale > 0.0 ? off / scale : off;
          eworst = std::max(eworst, superroc::test::OrInf(rel));
          ey_bad += !(off <= 1e-6 * scale);
        }
      }
      const bool eok = ehq == 0 && ehd == 0 && ey_bad == 0;
      std::printf(
          "%s placed FFN fused-edge m=%d %s hq %zu hd %zu y %zu worst %.2e\n",
          eok ? "PASS" : "FAIL", m, ename, ehq, ehd, ey_bad, eworst);
      failures += !eok;
      for (void* p : {static_cast<void*>(xe_d), static_cast<void*>(ide_d),
                      static_cast<void*>(wte_d), static_cast<void*>(xqe),
                      static_cast<void*>(xde), static_cast<void*>(hqe),
                      static_cast<void*>(hde), static_cast<void*>(ye)})
        (void)hipFree(p);
      (void)hipHostFree(rce);
    }
  }

  for (void* p :
       {static_cast<void*>(gate_lo_f), static_cast<void*>(up_lo_f),
        static_cast<void*>(down_lo_f), static_cast<void*>(gate_hi_f),
        static_cast<void*>(up_hi_f), static_cast<void*>(down_hi_f),
        static_cast<void*>(gate_lo), static_cast<void*>(up_lo),
        static_cast<void*>(down_lo), static_cast<void*>(gate_hi),
        static_cast<void*>(up_hi), static_cast<void*>(down_hi),
        static_cast<void*>(d_place_low), static_cast<void*>(d_place_high),
        static_cast<void*>(d_none_low), static_cast<void*>(d_none_high)})
    (void)hipFree(p);
  std::printf("Placed FFN: %d failure(s)\n", failures);
  return failures;
}

// The scale byte of `type` that names exactly `want`.
uint8_t ScaleByteOf(int type, float want) {
  for (int e = 1; e <= 126; ++e) {
    const float s = type == SUPERROC_FP4_Q5_0_ROCMFP5
                        ? ::superroc::core::Fp5ScaleOf(e)
                        : superroc_fp4_ue4m3_half((uint8_t)e);
    if (s == want)
      return (uint8_t)e;
  }
  throw std::runtime_error("no scale byte");
}

// Writes 32 whole-number weights and a scale byte into one block.
void EncodeBlock(int type, const int* code, uint8_t scale, uint8_t* blk) {
  std::memset(blk, 0, superroc_fp4_type_size(type));
  for (int i = 0; i < 32; ++i) {
    int level = 0;
    if (type == SUPERROC_FP4_Q5_0_ROCMFP5) {
      level = (code[i] + 31) / 2;
      blk[16 + i / 8] |= (uint8_t)((level >> 4) << (i % 8));
    } else {
      while (level < 16 && superroc_fp4_rocmfp4_code(level) != code[i])
        ++level;
      if (level == 16)
        throw std::runtime_error("no nibble");
    }
    blk[i % 16] |= (uint8_t)((level & 15) << (i < 16 ? 0 : 4));
  }
  blk[type == SUPERROC_FP4_Q5_0_ROCMFP5 ? 20 : 16] = scale;
}

// One expert's matrix decoded on the host: whole-number weights and a scale
// for each block of 32.
struct HostMatrix {
  std::vector<int8_t> code;
  std::vector<float> scale;
  int cols = 0;
};

HostMatrix DecodeExpert(int type, const uint8_t* w, int rows, int cols) {
  HostMatrix m;
  m.cols = cols;
  const int tsz = superroc_fp4_type_size(type);
  const size_t blocks = (size_t)rows * (cols / 32);
  m.code.resize(blocks * 32);
  m.scale.resize(blocks);
  for (size_t b = 0; b < blocks; ++b) {
    const uint8_t* blk = w + b * tsz;
    if (type == SUPERROC_FP4_Q5_0_ROCMFP5) {
      m.scale[b] = ::superroc::core::Fp5ScaleOf(blk[20]);
      for (int i = 0; i < 32; ++i)
        m.code[b * 32 + i] = (int8_t)::superroc::core::Fp5CodeAt(blk, i);
    } else {
      m.scale[b] = superroc_fp4_ue4m3_half(blk[16]);
      for (int i = 0; i < 16; ++i) {
        m.code[b * 32 + i] = (int8_t)superroc_fp4_rocmfp4_code(blk[i] & 15);
        m.code[b * 32 + i + 16] =
            (int8_t)superroc_fp4_rocmfp4_code(blk[i] >> 4);
      }
    }
  }
  return m;
}

double HostDot(const HostMatrix& m, int row, const int8_t* xq,
               const float* xd) {
  const int nb = m.cols / 32;
  double acc = 0.0;
  for (int b = 0; b < nb; ++b) {
    const size_t at = (size_t)row * nb + b;
    const int8_t* c = m.code.data() + at * 32;
    int sum = 0;
    for (int i = 0; i < 32; ++i)
      sum += (int)c[i] * (int)xq[b * 32 + i];
    acc += (double)m.scale[at] * (double)xd[b] * (double)sum;
  }
  return acc;
}

// Two stacks of the 2560 -> 640 -> 2560 shape with 512 experts.
//
// The inputs and the gate/up weights are laid out so that every gate and up
// sum is exact in binary32 and every gate is large enough for SwiGLU to be
// gate times up. The Q8_1 of the hidden values then has no rounding edge,
// and a host reference in double can be held to the rounding of the down
// sum alone. Each pair of neighbouring inputs holds one value; a pair of
// opposite weights cancels it.
int CheckPlacedFlashNext(hipStream_t stream) {
  constexpr int k = 2560, ff = 640, experts = 512, group = 2, rows = 8;
  constexpr int low = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  constexpr int high = SUPERROC_FP4_Q5_0_ROCMFP5;
  constexpr int none = SUPERROC_FP4_NO_EXPERT;
  std::uint32_t seed = 0x2F1A5E77U;

  // MIXED: half of the experts high, in an order of a fixed seed.
  std::vector<int> order(experts);
  for (int e = 0; e < experts; ++e)
    order[e] = e;
  for (int e = experts - 1; e > 0; --e)
    std::swap(order[e], order[NextRandom(&seed) % (uint32_t)(e + 1)]);
  std::vector<int> high_of(experts, 0);
  for (int i = 0; i < experts / 2; ++i)
    high_of[order[i]] = 1;
  std::vector<int> mix_low(experts, none), mix_high(experts, none);
  std::vector<int> keep_lo, keep_hi;
  for (int e = 0; e < experts; ++e) {
    auto& keep = high_of[e] ? keep_hi : keep_lo;
    (high_of[e] ? mix_high : mix_low)[e] = (int)keep.size();
    keep.push_back(e);
  }
  std::vector<int> same(experts), empty(experts, none);
  for (int e = 0; e < experts; ++e)
    same[e] = e;

  // The called experts: twelve of each level.
  std::vector<int> pool;
  for (int i = 0; i < 12; ++i) {
    pool.push_back(keep_hi[NextRandom(&seed) % keep_hi.size()]);
    pool.push_back(keep_lo[NextRandom(&seed) % keep_lo.size()]);
  }
  std::sort(pool.begin(), pool.end());
  pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
  for (int e = 0; pool.size() < 24; ++e) {
    if (std::find(pool.begin(), pool.end(), e) == pool.end())
      pool.push_back(e);
  }
  int shared_hi = -1, shared_lo = -1;
  for (int e : pool) {
    if (high_of[e] && shared_hi < 0)
      shared_hi = e;
    if (!high_of[e] && shared_lo < 0)
      shared_lo = e;
  }

  // Inputs: pairs of equal values, the first two pairs the same everywhere.
  constexpr float xstep = 1.0f / 64.0f;
  std::vector<float> x((size_t)rows * k);
  for (int t = 0; t < rows; ++t) {
    for (int b = 0; b < k / 32; ++b) {
      for (int p = 0; p < 16; ++p) {
        const int v = p == 0   ? 127
                      : p == 1 ? 64
                               : 4 * ((int)(NextRandom(&seed) % 9) - 4);
        float* at = x.data() + (size_t)t * k + b * 32 + 2 * p;
        at[0] = at[1] = (float)v * xstep;
      }
    }
  }

  // Routing with ten slots; eight slots take the first eight of each row.
  // Every row calls one high and one low expert, and others repeat.
  std::vector<int> ids10((size_t)rows * 10);
  std::vector<float> wts10(ids10.size());
  for (int t = 0; t < rows; ++t) {
    std::vector<int> chosen = {shared_hi, shared_lo};
    if (t > 0) {
      for (int i = 2; i < 5; ++i) {
        const int e = ids10[(size_t)(t - 1) * 10 + i];
        if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
          chosen.push_back(e);
      }
    }
    while (chosen.size() < 10) {
      const int e = pool[NextRandom(&seed) % pool.size()];
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
        chosen.push_back(e);
    }
    for (int i = 0; i < 10; ++i) {
      ids10[(size_t)t * 10 + i] = chosen[(i + t) % 10];
      wts10[(size_t)t * 10 + i] = 0.02f + UnitRandom(&seed) * 0.3f;
    }
  }
  // Keep both shared experts inside the first eight slots of every row.
  for (int t = 0; t < rows; ++t) {
    int* r = ids10.data() + (size_t)t * 10;
    for (int i = 8; i < 10; ++i) {
      if (r[i] == shared_hi || r[i] == shared_lo)
        std::swap(r[i], r[i - 8]);
    }
  }

  struct Stack {
    int type;
    std::vector<uint8_t> gate, up, down;
    uint8_t *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr;
  };
  Stack stacks[2];
  stacks[0].type = low;
  stacks[1].type = high;

  for (Stack& st : stacks) {
    const int type = st.type;
    const int tsz = superroc_fp4_type_size(type);
    const size_t one = (size_t)ff * (k / 32) * tsz;
    // Positive steps this type has, with their negatives.
    std::vector<int> steps;
    for (int c = 1; c <= 31; ++c) {
      bool has = type == high ? (c & 1) != 0 : false;
      if (type == low) {
        for (int n = 1; n < 8; ++n)
          has = has || superroc_fp4_rocmfp4_code(n) == c;
      }
      if (has)
        steps.push_back(c);
    }
    const uint8_t gate_scale[2] = {ScaleByteOf(type, 0.5f),
                                   ScaleByteOf(type, 1.0f)};
    const uint8_t up_scale = ScaleByteOf(type, 0.125f);
    const int sidx = type == high ? 20 : 16;
    // Cancelled blocks, and the same blocks with one pair set to +-1.
    constexpr int kKinds = 8;
    std::vector<uint8_t> cancel((size_t)kKinds * tsz);
    std::vector<uint8_t> push((size_t)kKinds * 16 * 2 * tsz);
    for (int c = 0; c < kKinds; ++c) {
      int code[32];
      for (int p = 0; p < 16; ++p) {
        const int s = steps[NextRandom(&seed) % steps.size()];
        const int sign = (NextRandom(&seed) & 1u) ? 1 : -1;
        code[2 * p] = sign * s;
        code[2 * p + 1] = -sign * s;
      }
      EncodeBlock(type, code, up_scale, cancel.data() + (size_t)c * tsz);
      for (int p = 0; p < 16; ++p) {
        for (int sg = 0; sg < 2; ++sg) {
          int pushed[32];
          std::memcpy(pushed, code, sizeof(code));
          pushed[2 * p] = pushed[2 * p + 1] = sg ? -1 : 1;
          EncodeBlock(type, pushed, up_scale,
                      push.data() + ((size_t)(c * 16 + p) * 2 + sg) * tsz);
        }
      }
    }
    const auto put = [&](uint8_t* blk, int c, int p, int sg, uint8_t sc) {
      const uint8_t* from =
          p < 0 ? cancel.data() + (size_t)c * tsz
                : push.data() + ((size_t)(c * 16 + p) * 2 + sg) * tsz;
      std::memcpy(blk, from, tsz);
      blk[sidx] = sc;
    };
    const auto make = [&](uint8_t* g, uint8_t* u, std::uint32_t s) {
      for (int hb = 0; hb < ff / 32; ++hb) {
        const uint8_t gs = gate_scale[NextRandom(&s) & 1u];
        const int skip = (int)(NextRandom(&s) % 80);
        const int peak = (int)(NextRandom(&s) % 32);
        const int first = (int)(NextRandom(&s) % 80);
        for (int r = 0; r < 32; ++r) {
          uint8_t* gr = g + (size_t)(hb * 32 + r) * 80 * tsz;
          uint8_t* ur = u + (size_t)(hb * 32 + r) * 80 * tsz;
          for (int b = 0; b < 80; ++b) {
            // 64 blocks of 2 * 64: the gate is 8192 steps of its scale.
            const bool on = (b + 80 - skip) % 80 >= 16;
            put(gr + b * tsz, (int)(NextRandom(&s) % kKinds), on ? 1 : -1, 0,
                gs);
            const int c = (int)(NextRandom(&s) % kKinds);
            if (r == peak) {
              // Four blocks of 2 * 127: 127 units of eight steps.
              const bool top = (b + 80 - first) % 80 % 20 == 0;
              put(ur + b * tsz, c, top ? 0 : -1, 0, up_scale);
            } else if ((b + r) % 5 == 0) {
              // Sixteen pairs of at most 32 steps each.
              const int p = 2 + (int)(NextRandom(&s) % 14);
              put(ur + b * tsz, c, p, (int)(NextRandom(&s) & 1u), up_scale);
            } else {
              put(ur + b * tsz, c, -1, 0, up_scale);
            }
          }
        }
      }
    };
    st.gate.assign(one * experts + SUPERROC_FP4_TAIL_PAD, 0);
    st.up.assign(one * experts + SUPERROC_FP4_TAIL_PAD, 0);
    st.down.assign(one * experts + SUPERROC_FP4_TAIL_PAD, 0);
    for (int e = 0; e < 4; ++e) {
      make(st.gate.data() + e * one, st.up.data() + e * one, seed + 100 + e);
      const auto d = MakeWeights(type, k, ff, seed + 200 + e + type);
      std::memcpy(st.down.data() + e * one, d.data(), one);
    }
    for (int e = 4; e < experts; ++e) {
      for (auto* w : {&st.gate, &st.up, &st.down})
        std::memcpy(w->data() + e * one, w->data() + (e % 4) * one, one);
    }
    for (int e : pool) {
      make(st.gate.data() + e * one, st.up.data() + e * one,
           0x51ED270BU + (uint32_t)(e * 977 + type));
      const auto d = MakeWeights(type, k, ff, 0x7A3C19E5U + e * 131 + type);
      std::memcpy(st.down.data() + e * one, d.data(), one);
    }
    st.d_gate = Upload(st.gate);
    st.d_up = Upload(st.up);
    st.d_down = Upload(st.down);
    if (superroc_fp4_group_rows(st.d_gate, type, (size_t)experts * ff, k, group,
                                stream) != 0 ||
        superroc_fp4_group_rows(st.d_up, type, (size_t)experts * ff, k, group,
                                stream) != 0 ||
        superroc_fp4_group_rows(st.d_down, type, (size_t)experts * k, ff, group,
                                stream) != 0)
      throw std::runtime_error("group rows");
    CheckHip(hipStreamSynchronize(stream), "group sync");
  }

  // MIXED reads compact stacks, so its places differ from the expert ids.
  uint8_t* compact[2][3];
  for (int l = 0; l < 2; ++l) {
    const Stack& st = stacks[l];
    const auto& keep = l ? keep_hi : keep_lo;
    const size_t one = (size_t)ff * (k / 32) * superroc_fp4_type_size(st.type);
    uint8_t* full[3] = {st.d_gate, st.d_up, st.d_down};
    for (int w = 0; w < 3; ++w) {
      CheckHip(hipMalloc((void**)&compact[l][w],
                         keep.size() * one + SUPERROC_FP4_TAIL_PAD),
               "compact stack");
      for (size_t i = 0; i < keep.size(); ++i) {
        CheckHip(hipMemcpyAsync(compact[l][w] + i * one,
                                full[w] + (size_t)keep[i] * one, one,
                                hipMemcpyDeviceToDevice, stream),
                 "compact copy");
      }
    }
  }

  // Host copies of the called experts only.
  struct HostExpert {
    HostMatrix gate, up, down;
  };
  std::vector<HostExpert> host[2];
  std::vector<int> slot_of(experts, -1);
  for (size_t i = 0; i < pool.size(); ++i)
    slot_of[pool[i]] = (int)i;
  for (int l = 0; l < 2; ++l) {
    Stack& st = stacks[l];
    const size_t one = (size_t)ff * (k / 32) * superroc_fp4_type_size(st.type);
    for (int e : pool) {
      host[l].push_back(
          {DecodeExpert(st.type, st.gate.data() + e * one, ff, k),
           DecodeExpert(st.type, st.up.data() + e * one, ff, k),
           DecodeExpert(st.type, st.down.data() + e * one, k, ff)});
    }
    std::vector<uint8_t>().swap(st.gate);
    std::vector<uint8_t>().swap(st.up);
    std::vector<uint8_t>().swap(st.down);
  }

  float* x_d = Upload(x);
  int8_t* xq = nullptr;
  float* xd = nullptr;
  float* y = nullptr;
  CheckHip(hipMalloc((void**)&xq, x.size()), "fn placed xq");
  CheckHip(hipMalloc((void**)&xd, x.size() / 32 * 4), "fn placed xd");
  CheckHip(hipMalloc((void**)&y, x.size() * 4), "fn placed y");
  if (superroc_fp4_quant_to(x_d, rows, k, xq, xd, stream) != 0)
    throw std::runtime_error("fn placed quant");
  CheckHip(hipStreamSynchronize(stream), "fn placed quant sync");
  std::vector<int8_t> xq_h(x.size());
  std::vector<float> xd_h(x.size() / 32);
  CheckHip(hipMemcpy(xq_h.data(), xq, xq_h.size(), hipMemcpyDeviceToHost),
           "fn placed xq down");
  CheckHip(hipMemcpy(xd_h.data(), xd, xd_h.size() * 4, hipMemcpyDeviceToHost),
           "fn placed xd down");

  // The down output of one expert for one row, before its weight.
  std::vector<std::vector<double>> slot_out[2];
  for (auto& v : slot_out)
    v.resize(pool.size() * rows);
  const auto host_slot = [&](int l, int e,
                             int t) -> const std::vector<double>& {
    auto& out = slot_out[l][(size_t)slot_of[e] * rows + t];
    if (!out.empty())
      return out;
    const HostExpert& hx = host[l][slot_of[e]];
    const int8_t* q = xq_h.data() + (size_t)t * k;
    const float* d = xd_h.data() + (size_t)t * (k / 32);
    std::vector<double> h(ff);
    for (int j = 0; j < ff; ++j) {
      const double g = HostDot(hx.gate, j, q, d);
      const double u = HostDot(hx.up, j, q, d);
      h[j] = g / (1.0 + std::exp(-g)) * u;
    }
    std::vector<int8_t> hq(ff);
    std::vector<double> hd(ff / 32);
    for (int b = 0; b < ff / 32; ++b) {
      double amax = 0.0, peak = 0.0;
      for (int j = 0; j < 32; ++j) {
        const double v = h[b * 32 + j];
        if (std::fabs(v) > amax) {
          amax = std::fabs(v);
          peak = v;
        }
      }
      const double sc = peak / 127.0;
      hd[b] = sc;
      for (int j = 0; j < 32; ++j)
        hq[b * 32 + j] =
            sc != 0.0 ? (int8_t)std::round(h[b * 32 + j] / sc) : (int8_t)0;
    }
    out.assign(k, 0.0);
    for (int j = 0; j < k; ++j) {
      double acc = 0.0;
      for (int b = 0; b < ff / 32; ++b) {
        const size_t at = (size_t)j * (ff / 32) + b;
        const int8_t* c = hx.down.code.data() + at * 32;
        int sum = 0;
        for (int i = 0; i < 32; ++i)
          sum += (int)c[i] * (int)hq[b * 32 + i];
        acc += (double)hx.down.scale[at] * hd[b] * (double)sum;
      }
      out[j] = acc;
    }
    return out;
  };

  int* d_same = Upload(same);
  int* d_empty = Upload(empty);
  int* d_mix_low = Upload(mix_low);
  int* d_mix_high = Upload(mix_high);

  struct Table {
    const char* name;
    uint8_t* lo[3];
    uint8_t* hi[3];
    const int* place_low;
    const int* place_high;
  };
  const Stack& L = stacks[0];
  const Stack& H = stacks[1];
  const Table tables[3] = {
      {"all-low",
       {L.d_gate, L.d_up, L.d_down},
       {H.d_gate, H.d_up, H.d_down},
       d_same,
       d_empty},
      {"mixed",
       {compact[0][0], compact[0][1], compact[0][2]},
       {compact[1][0], compact[1][1], compact[1][2]},
       d_mix_low,
       d_mix_high},
      {"all-high",
       {L.d_gate, L.d_up, L.d_down},
       {H.d_gate, H.d_up, H.d_down},
       d_empty,
       d_same},
  };

  struct Result {
    std::vector<float> y;
    std::vector<int8_t> hq;
    std::vector<float> hd;
  };

  hipEvent_t start = nullptr, stop = nullptr;
  CheckHip(hipEventCreate(&start), "fn placed start");
  CheckHip(hipEventCreate(&stop), "fn placed stop");

  int failures = 0;
  for (int used : {8, 10}) {
    std::vector<int> ids((size_t)rows * used);
    std::vector<float> wts(ids.size());
    for (int t = 0; t < rows; ++t) {
      for (int s = 0; s < used; ++s) {
        ids[(size_t)t * used + s] = ids10[(size_t)t * 10 + s];
        wts[(size_t)t * used + s] = wts10[(size_t)t * 10 + s];
      }
    }
    int* ids_d = Upload(ids);
    float* w_d = Upload(wts);

    const auto launch = [&](int which, int m, const int* plow = nullptr,
                            const int* phigh = nullptr) {
      int rc = 0;
      if (which < 0) {
        rc = superroc_fp4_expert_ffn_grouped(
            low, L.d_gate, L.d_up, L.d_down, x_d, ids_d, w_d, m, used, experts,
            k, ff, 0.f, y, xq, xd, group, stream);
      } else {
        const Table& tb = tables[which];
        rc = superroc_fp4_expert_ffn_placed(
            low, tb.lo[0], tb.lo[1], tb.lo[2], plow ? plow : tb.place_low, high,
            tb.hi[0], tb.hi[1], tb.hi[2], phigh ? phigh : tb.place_high, x_d,
            ids_d, w_d, m, used, experts, k, ff, 0.f, y, xq, xd, group, 1,
            stream);
      }
      if (rc != SUPERROC_FP4_OK)
        throw std::runtime_error("fn placed launch");
    };
    const auto run = [&](int which, int m, const int* plow = nullptr,
                         const int* phigh = nullptr) {
      const size_t hn = (size_t)m * used * ff;
      Result r{std::vector<float>((size_t)m * k), std::vector<int8_t>(hn),
               std::vector<float>(hn / 32)};
      CheckHip(hipMemsetAsync(y, 0xff, r.y.size() * 4, stream),
               "fn placed memset");
      launch(which, m, plow, phigh);
      CheckHip(hipStreamSynchronize(stream), "fn placed sync");
      if (superroc_fp4_expert_ffn_m_check() != 0)
        throw std::runtime_error("fn placed status");
      CheckHip(hipMemcpy(r.y.data(), y, r.y.size() * 4, hipMemcpyDeviceToHost),
               "fn placed y down");
      if (superroc_fp4_q8m_peek(r.hq.data(), r.hd.data(), (int)hn) != 0)
        throw std::runtime_error("fn placed q8m peek");
      return r;
    };
    // Slots whose gate/up result differs from the run of their own level.
    const auto bad_slots = [&](const Result& got, const Result& lo,
                               const Result& hi, int m) {
      size_t bad = 0;
      for (int s = 0; s < m * used; ++s) {
        const Result& ref = high_of[ids[s]] ? hi : lo;
        const size_t off = (size_t)s * ff;
        bad += std::memcmp(got.hq.data() + off, ref.hq.data() + off, ff) != 0 ||
               std::memcmp(got.hd.data() + off / 32, ref.hd.data() + off / 32,
                           (ff / 32) * 4) != 0;
      }
      return bad;
    };
    // Largest difference from the host reference over the row's RMS.
    const auto host_error = [&](const Result& got, int m, bool mixed) {
      double worst = 0.0;
      std::vector<double> ref(k);
      for (int t = 0; t < m; ++t) {
        std::fill(ref.begin(), ref.end(), 0.0);
        for (int s = 0; s < used; ++s) {
          const int e = ids[(size_t)t * used + s];
          const double w = wts[(size_t)t * used + s];
          const auto& part = host_slot(mixed ? high_of[e] : 1, e, t);
          for (int j = 0; j < k; ++j)
            ref[j] += w * part[j];
        }
        double sum = 0.0, diff = 0.0;
        for (int j = 0; j < k; ++j) {
          sum += ref[j] * ref[j];
          diff = std::max(
              diff, superroc::test::OrInf(
                        std::fabs((double)got.y[(size_t)t * k + j] - ref[j])));
        }
        const double rms = std::sqrt(sum / k);
        worst = std::max(worst, superroc::test::OrInf(diff / rms));
      }
      return worst;
    };

    for (int m : {1, 2, 3, 4, 5, 8}) {
      const Result single = run(-1, m);
      const Result lo = run(0, m);
      const Result mix = run(1, m);
      const Result hi = run(2, m);
      const bool same_low =
          std::memcmp(lo.y.data(), single.y.data(), lo.y.size() * 4) == 0;
      const size_t bad = bad_slots(mix, lo, hi, m);
      const double err_high = host_error(hi, m, false);
      const double err_mix = host_error(mix, m, true);
      const bool ok = same_low && bad == 0 && err_high < 2e-5 && err_mix < 2e-5;
      std::printf(
          "%s fn placed FFN used=%d m=%d all-low %s mixed slots %zu "
          "all-high %.2e mixed %.2e\n",
          ok ? "PASS" : "FAIL", used, m, same_low ? "equal" : "differs", bad,
          err_high, err_mix);
      failures += !ok;

      // One called expert takes the places of an expert of the other level.
      std::vector<int> swap_low = mix_low, swap_high = mix_high;
      std::swap(swap_low[shared_hi], swap_low[shared_lo]);
      std::swap(swap_high[shared_hi], swap_high[shared_lo]);
      int* sl = Upload(swap_low);
      int* sh = Upload(swap_high);
      const Result wrong = run(1, m, sl, sh);
      const size_t wrong_bad = bad_slots(wrong, lo, hi, m);
      const double wrong_err = host_error(wrong, m, true);
      const bool caught = wrong_bad != 0 || !(wrong_err < 2e-5);
      std::printf(
          "%s fn placed FFN used=%d m=%d swapped places: slots %zu error "
          "%.2e\n",
          caught ? "PASS" : "FAIL", used, m, wrong_bad, wrong_err);
      failures += !caught;
      (void)hipFree(sl);
      (void)hipFree(sh);
    }

    for (int m = 1; m <= 4; ++m) {
      float med[4];
      for (int which = -1; which < 3; ++which) {
        for (int i = 0; i < 3; ++i)
          launch(which, m);
        CheckHip(hipStreamSynchronize(stream), "fn placed warm-up");
        float ms[21];
        for (int i = 0; i < 21; ++i) {
          CheckHip(hipEventRecord(start, stream), "fn placed record");
          launch(which, m);
          CheckHip(hipEventRecord(stop, stream), "fn placed record");
          CheckHip(hipEventSynchronize(stop), "fn placed event");
          CheckHip(hipEventElapsedTime(&ms[i], start, stop),
                   "fn placed elapsed");
        }
        std::sort(ms, ms + 21);
        med[which + 1] = ms[10] * 1000.f;
      }
      std::printf(
          "TIME fn placed FFN used=%d m=%d single %.1f us %s %.1f us %s %.1f "
          "us %s %.1f us\n",
          used, m, med[0], tables[0].name, med[1], tables[1].name, med[2],
          tables[2].name, med[3]);
    }
    (void)superroc_fp4_expert_ffn_m_check();
    (void)hipFree(ids_d);
    (void)hipFree(w_d);
  }

  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  for (Stack& st : stacks) {
    (void)hipFree(st.d_gate);
    (void)hipFree(st.d_up);
    (void)hipFree(st.d_down);
  }
  for (auto& c : compact)
    for (uint8_t* p : c)
      (void)hipFree(p);
  for (void* p :
       {static_cast<void*>(x_d), static_cast<void*>(xq), static_cast<void*>(xd),
        static_cast<void*>(y), static_cast<void*>(d_same),
        static_cast<void*>(d_empty), static_cast<void*>(d_mix_low),
        static_cast<void*>(d_mix_high)})
    (void)hipFree(p);
  std::printf("Flash Next placed FFN: %d failure(s)\n", failures);
  return failures;
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  try {
    hipStream_t stream = nullptr;
    CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    if (std::getenv("SUPERROC_TEST_LEFT_OUT") != nullptr) {
      const int errors = CheckLeftOut(stream);
      CheckHip(hipStreamDestroy(stream), "destroy left-out stream");
      return errors == 0 ? 0 : 1;
    }
    if (std::getenv("SUPERROC_TEST_NARROW93")) {
      CheckNarrow93(stream);
      const int fp5fail = CheckFp5Q5(stream);
      CheckHip(hipStreamDestroy(stream), "destroy narrow93 stream");
      return fp5fail == 0 ? 0 : 1;
    }
    if (const char* v = std::getenv("SUPERROC_TEST_Q4WIDE65");
        v && std::strcmp(v, "1") == 0) {
      CheckPlan65(stream);
      CheckQ4Wide65(stream);
      CheckHip(hipStreamDestroy(stream), "destroy Qwen4 test stream");
      return 0;
    }
    if (const char* v = std::getenv("SUPERROC_TEST_PLAN33");
        v && std::strcmp(v, "1") == 0) {
      CheckPlan33(stream);
      CheckHip(hipStreamDestroy(stream), "destroy planner stream");
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_THIN_ONLY") != nullptr) {
      const Shape thin{"flashnext-7", 2560, 640, 32, 7};
      const Shape thin10{"flashnext-10t", 2560, 640, 32, 10};
      const Shape thin8{"flashnext-8t", 2560, 640, 32, 8};
      const Shape thin6{"flashnext-6t", 2560, 640, 32, 6};
      int errors = 0;
      for (int group : {1, 2, 4}) {
        errors += RunShape(thin, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, group, stream);
        errors +=
            RunShape(thin10, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, group, stream);
        errors +=
            RunShape(thin8, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, group, stream);
        errors +=
            RunShape(thin6, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, group, stream);
      }
      CheckHip(hipStreamDestroy(stream), "destroy stream");
      std::printf("Thin FFN failures=%d\n", errors);
      return errors == 0 ? 0 : 1;
    }
    const Shape shapes[] = {{"qwen4", 2048, 512, 256, 8},
                            {"flashnext", 2560, 640, 512, 10},
                            {"qwen4-7", 2048, 512, 256, 7},
                            {"flashnext-9", 2560, 640, 512, 9}};
    CheckPlan65(stream);  // The check planner of every mixture of up to 256.
    int failures = 0;
    for (const Shape& sh : shapes) {
      for (int qtype :
           {SUPERROC_FP4_Q4_0_ROCMFP4_FAST, SUPERROC_FP4_Q4_0_ROCMFP4}) {
        for (int group : {1, 2, 4}) {
          failures += RunShape(sh, qtype, group, stream);
        }
      }
    }
    failures += CheckFp5Q5(stream);
    failures += CheckPlacedFfn(stream);
    failures += CheckPlacedFlashNext(stream);
    (void)hipStreamDestroy(stream);
    std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED",
                failures);
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
