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
    (void)hipStreamDestroy(stream);
    std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED",
                failures);
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
