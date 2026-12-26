// SUPERROC_FLINT_ROWS_FUSED: the check pass of two to four rows takes the
// launches of the one-token step. For every row, bit for bit:
// - TryLaunchQ8RowsAddNormQ8 = LaunchGEMV + LaunchLfm2AddRMSNormQ8;
// - LaunchFlintFfnHeadRows = LaunchFlintFfnHead;
// - superroc_fp4_expert_ffn_rows_end = superroc_fp4_expert_ffn_dev_xq_side +
//   LaunchLfm2Add2RMSNorm, and the same end for the step's own row.
// SUPERROC_FLINT_QKV_HEADS: LaunchFlintQkvHeads = LaunchGEMV of q, k and v +
// LaunchFlintFusedQkRope for one to four rows, the cache writes included.
// The full layers' attention of two to four rows in one launch =
// LaunchFlintDecodeAttentionF16 of every row.
// Each launch runs twice (its counter must reset), the area behind every
// output stays untouched, and the results are finite and not zero.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/flint/hip/flint_matrix_attention.hpp"
#include "src/models/lfm2/hip/lfm2_kernels.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/testing/step_set.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  std::cerr << "FAIL flint_rows_fused_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr std::size_t kQ8Bytes = 34;  // fp16 scale + 32 int8

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  return false;
}

std::mt19937& Rng() {
  static std::mt19937 rng(20261224);
  return rng;
}

std::vector<float> Normal(std::size_t n, float scale) {
  std::normal_distribution<float> dist(0.0F, scale);
  std::vector<float> v(n);
  for (float& f : v) {
    f = dist(Rng());
  }
  return v;
}

std::vector<unsigned char> Q8Matrix(std::size_t rows, std::size_t k) {
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::uniform_int_distribution<int> qdist(-127, 127);
  std::vector<unsigned char> h(rows * (k / 32) * kQ8Bytes);
  for (std::size_t b = 0; b < rows * (k / 32); ++b) {
    unsigned char* blk = h.data() + b * kQ8Bytes;
    const __half d = __float2half(0.002F + 0.004F * std::fabs(dist(Rng())));
    std::memcpy(blk, &d, 2);
    for (int j = 0; j < 32; ++j) {
      blk[2 + j] =
          static_cast<unsigned char>(static_cast<std::int8_t>(qdist(Rng())));
    }
  }
  return h;
}

// ROCmFP4 rows: random code nibbles, scale bytes in a finite range.
std::vector<unsigned char> Fp4Matrix(int qtype, std::size_t rows, int k) {
  const int tsz = superroc_fp4_type_size(qtype);
  const std::size_t nb = static_cast<std::size_t>(k) / 32U;
  std::uniform_int_distribution<int> bdist(0, 255);
  std::uniform_int_distribution<int> sdist(0x30, 0x40);
  std::vector<unsigned char> h(rows * nb * static_cast<std::size_t>(tsz));
  for (std::size_t b = 0; b < rows * nb; ++b) {
    unsigned char* blk = h.data() + b * static_cast<std::size_t>(tsz);
    for (int j = 0; j < 16; ++j) {
      blk[j] = static_cast<unsigned char>(bdist(Rng()));
    }
    for (int j = 16; j < tsz; ++j) {
      blk[j] = static_cast<unsigned char>(sdist(Rng()));
    }
  }
  return h;
}

template<typename T>
T* Upload(const std::vector<T>& h) {
  T* d = nullptr;
  if (!HipOk(hipMalloc(&d, h.size() * sizeof(T) + 16), "malloc") ||
      !HipOk(
          hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
          "upload")) {
    return nullptr;
  }
  return d;
}

// Values behind every output that no launch may touch.
constexpr std::size_t kGuard = 4096;

template<typename T>
T* Filled(std::size_t n) {
  T* d = nullptr;
  if (!HipOk(hipMalloc(&d, (n + kGuard) * sizeof(T)), "malloc") ||
      !HipOk(hipMemset(d, 0xFF, (n + kGuard) * sizeof(T)), "fill")) {
    return nullptr;
  }
  return d;
}

template<typename T>
std::size_t Differ(const T* a, const T* b, std::size_t n) {
  std::vector<T> ha(n);
  std::vector<T> hb(n);
  if (!HipOk(hipMemcpy(ha.data(), a, n * sizeof(T), hipMemcpyDeviceToHost),
             "read a") ||
      !HipOk(hipMemcpy(hb.data(), b, n * sizeof(T), hipMemcpyDeviceToHost),
             "read b")) {
    return n + 1;
  }
  std::size_t diff = 0;
  for (std::size_t i = 0; i < n; ++i) {
    diff += std::memcmp(&ha[i], &hb[i], sizeof(T)) != 0 ? 1U : 0U;
  }
  return diff;
}

// Differing values of [0, n), plus touched guard values of `b`.
template<typename T>
std::size_t DifferGuarded(const T* a, const T* b, std::size_t n) {
  return Differ(a, b, n + kGuard);
}

/// True when the first n values are finite and most of them are not zero.
bool Sane(const float* d, std::size_t n) {
  std::vector<float> h(n);
  if (!HipOk(hipMemcpy(h.data(), d, n * sizeof(float), hipMemcpyDeviceToHost),
             "read")) {
    return false;
  }
  std::size_t used = 0;
  for (const float v : h) {
    if (!std::isfinite(v)) {
      return false;
    }
    used += v != 0.0F ? 1U : 0U;
  }
  return used * 10U >= n * 9U;
}

int Report(bool pass, const char* what, std::size_t rows, std::size_t m,
           std::size_t k, const std::vector<std::size_t>& diffs) {
  std::cout << (pass ? "PASS " : "FAIL ") << what << " rows=" << rows
            << " m=" << m << " k=" << k << " diffs=";
  for (const std::size_t d : diffs) {
    std::cout << d << ",";
  }
  std::cout << "\n";
  return pass ? 0 : 1;
}

bool AllZero(const std::vector<std::size_t>& v) {
  for (const std::size_t d : v) {
    if (d != 0) {
      return false;
    }
  }
  return true;
}

int CheckProjection(std::size_t rows, std::size_t m, std::size_t k) {
  using superroc::core::GgmlType;
  constexpr float kEps = 1e-5F;
  const std::vector<float> h_hidden = Normal(rows * m, 1.0F);
  const auto* w = Upload(Q8Matrix(m, k));
  const auto* x = Upload(Normal(rows * k, 0.5F));
  const auto* norm_w = Upload(Normal(m, 1.0F));
  float* y[2];
  float* hidden[2];
  float* normed[2];
  std::int8_t* qs[2];
  float* ds[2];
  for (int i = 0; i < 2; ++i) {
    y[i] = Filled<float>(rows * m);
    hidden[i] = Filled<float>(rows * m);
    normed[i] = Filled<float>(rows * m);
    qs[i] = Filled<std::int8_t>(rows * m);
    ds[i] = Filled<float>(rows * m / 32U);
    if (!HipOk(
            hipMemcpy(hidden[i], h_hidden.data(),
                      h_hidden.size() * sizeof(float), hipMemcpyHostToDevice),
            "hidden")) {
      return 1;
    }
  }
  const auto weight_bytes = static_cast<const void*>(w);
  for (int rep = 0; rep < 2; ++rep) {
    for (std::size_t r = 0; r < rows; ++r) {
      superroc::hip::LaunchGEMV(weight_bytes, GgmlType::kQ8_0, x + r * k,
                                y[0] + r * m, m, k, nullptr);
      if (!superroc::hip::LaunchLfm2AddRMSNormQ8(
               hidden[0] + r * m, y[0] + r * m, norm_w, normed[0] + r * m,
               qs[0] + r * m, ds[0] + r * m / 32U,
               static_cast<std::uint32_t>(m), kEps, nullptr)
               .ok) {
        return 1;
      }
    }
    if (!superroc::hip::TryLaunchQ8RowsAddNormQ8(
            weight_bytes, x, y[1], rows, m, k, hidden[1], norm_w, normed[1],
            kEps, qs[1], ds[1], nullptr)) {
      std::cout << "FAIL projection refused\n";
      return 1;
    }
  }
  const std::vector<std::size_t> diffs = {
      DifferGuarded(y[0], y[1], rows * m),
      DifferGuarded(hidden[0], hidden[1], rows * m),
      DifferGuarded(normed[0], normed[1], rows * m),
      DifferGuarded(qs[0], qs[1], rows * m),
      DifferGuarded(ds[0], ds[1], rows * m / 32U)};
  const bool sane = Sane(normed[0], rows * m) && Sane(y[0], rows * m);
  const auto refused = [&](std::size_t r, std::size_t mm, std::size_t kk) {
    return !superroc::hip::TryLaunchQ8RowsAddNormQ8(
        weight_bytes, x, y[1], r, mm, kk, hidden[1], norm_w, normed[1], kEps,
        qs[1], ds[1], nullptr);
  };
  const bool refusals =
      refused(1, m, k) && refused(5, m, k) && refused(rows, m - 1U, k);
  return Report(AllZero(diffs) && sane && refusals, "projection", rows, m, k,
                diffs);
}

int CheckHead(std::size_t rows, std::uint32_t k, std::uint32_t n_expert,
              std::uint32_t n_used, std::size_t ff) {
  const auto* x = Upload(Normal(rows * k, 1.0F));
  std::vector<__half> h_gate(static_cast<std::size_t>(n_expert) * k);
  for (__half& g : h_gate) {
    g = __float2half(0.05F * Normal(1, 1.0F)[0]);
  }
  const auto* gate = Upload(h_gate);
  const auto* bias = Upload(Normal(n_expert, 0.01F));
  const auto* wg = Upload(Q8Matrix(ff, k));
  const auto* wu = Upload(Q8Matrix(ff, k));
  float* logits[2];
  int* ids[2];
  float* weights[2];
  float* act[2];
  for (int i = 0; i < 2; ++i) {
    logits[i] = Filled<float>(rows * n_expert);
    ids[i] = Filled<int>(rows * n_used);
    weights[i] = Filled<float>(rows * n_used);
    act[i] = Filled<float>(rows * ff);
  }
  for (int rep = 0; rep < 2; ++rep) {
    for (std::size_t r = 0; r < rows; ++r) {
      if (!superroc::hip::LaunchFlintFfnHead(
               x + r * k, gate, bias, k, n_expert, n_used,
               logits[0] + r * n_expert, ids[0] + r * n_used,
               weights[0] + r * n_used, wg, wu, act[0] + r * ff, ff, nullptr)
               .ok) {
        return 1;
      }
      // The one-row launches share a counter: each must end first.
      if (!HipOk(hipDeviceSynchronize(), "sync")) {
        return 1;
      }
    }
    if (!superroc::hip::LaunchFlintFfnHeadRows(
             x, gate, bias, k, n_expert, n_used,
             static_cast<std::uint32_t>(rows), logits[1], ids[1], weights[1],
             wg, wu, act[1], ff, nullptr)
             .ok) {
      std::cout << "FAIL head refused\n";
      return 1;
    }
  }
  const std::vector<std::size_t> diffs = {
      DifferGuarded(logits[0], logits[1], rows * n_expert),
      DifferGuarded(ids[0], ids[1], rows * n_used),
      DifferGuarded(weights[0], weights[1], rows * n_used),
      DifferGuarded(act[0], act[1], rows * ff)};
  const auto refused = [&](std::uint32_t r, std::size_t f) {
    return !superroc::hip::LaunchFlintFfnHeadRows(
                x, gate, bias, k, n_expert, n_used, r, logits[1], ids[1],
                weights[1], wg, wu, act[1], f, nullptr)
                .ok;
  };
  const bool ok = AllZero(diffs) && Sane(act[0], rows * ff) && refused(1, ff) &&
                  refused(5, ff) &&
                  refused(static_cast<std::uint32_t>(rows), ff + 1U);
  return Report(ok, "head", rows, n_expert, k, diffs);
}

int CheckEnd(int qtype, int rows, int k, int n_expert, int n_used, int ff_s) {
  constexpr int kFf = 512;
  constexpr float kEps = 1e-5F;
  const auto n = [](int a, int b) {
    return static_cast<std::size_t>(a) * static_cast<std::size_t>(b);
  };
  const auto* gate = Upload(Fp4Matrix(qtype, n(n_expert, kFf), k));
  const auto* up = Upload(Fp4Matrix(qtype, n(n_expert, kFf), k));
  const auto* down = Upload(Fp4Matrix(qtype, n(n_expert, k), kFf));
  const auto* side_w = Upload(
      Q8Matrix(static_cast<std::size_t>(k), static_cast<std::size_t>(ff_s)));
  const auto* side_x = Upload(Normal(n(rows, ff_s), 1.0F));
  const auto* x = Upload(Normal(n(rows, k), 1.0F));
  const auto* norm_w = Upload(Normal(static_cast<std::size_t>(k), 1.0F));
  std::vector<int> h_ids(n(rows, n_used));
  std::vector<float> h_wt(h_ids.size());
  for (std::size_t s = 0; s < h_ids.size(); ++s) {
    h_ids[s] =
        static_cast<int>((s * 5U + 3U) % static_cast<std::size_t>(n_expert));
    h_wt[s] = 0.05F + 0.03F * static_cast<float>(s % 7U);
  }
  const auto* ids = Upload(h_ids);
  const auto* wt = Upload(h_wt);
  const std::vector<float> h_hidden = Normal(n(rows, k), 1.0F);
  float* y[2];
  float* side_y[2];
  float* hidden[2];
  float* normed[2];
  for (int i = 0; i < 2; ++i) {
    y[i] = Filled<float>(n(rows, k));
    side_y[i] = Filled<float>(n(rows, k));
    hidden[i] = Filled<float>(n(rows, k));
    normed[i] = Filled<float>(n(rows, k));
    if (!HipOk(
            hipMemcpy(hidden[i], h_hidden.data(),
                      h_hidden.size() * sizeof(float), hipMemcpyHostToDevice),
            "hidden")) {
      return 1;
    }
  }
  bool ran = true;
  // One row through the entry of the one-token step; with_end: into arm 1.
  const auto one_row = [&](int r, bool with_end) {
    const std::size_t at = n(r, k);
    const int arm = with_end ? 1 : 0;
    superroc_fp4_q8_0_side side{side_w, side_x + n(r, ff_s), side_y[arm] + at,
                                k, ff_s};
    if (with_end) {
      side.hidden = hidden[1] + at;
      side.norm_weight = norm_w;
      side.normed = normed[1] + at;
      side.eps = kEps;
    }
    int done = -1;
    ran = ran &&
          superroc_fp4_quant_q8(x + at, k, SUPERROC_FP4_Q8_SLOT_FFN_X,
                                nullptr) == SUPERROC_FP4_OK &&
          superroc_fp4_expert_ffn_dev_xq_side(
              qtype, gate, up, down, x + at, ids + n(r, n_used),
              wt + n(r, n_used), n_used, n_expert, k, kFf, 0.0F, y[arm] + at,
              &side, &done, 1, nullptr) == SUPERROC_FP4_OK &&
          done == (with_end ? 2 : 1);
    if (!with_end) {
      ran = ran &&
            superroc::hip::LaunchLfm2Add2RMSNorm(
                hidden[0] + at, y[0] + at, side_y[0] + at, norm_w,
                normed[0] + at, static_cast<std::uint32_t>(k), kEps, nullptr)
                .ok;
    }
    ran = ran && HipOk(hipDeviceSynchronize(), "sync");
  };
  for (int rep = 0; rep < 2; ++rep) {
    for (int r = 0; r < rows; ++r) {
      one_row(r, false);
    }
    if (rows == 1) {
      one_row(0, true);
      continue;
    }
    std::int8_t* xq = nullptr;
    float* xd = nullptr;
    ran = ran && superroc_fp4_rows_x_map(rows, k, &xq, &xd, nullptr) ==
                     SUPERROC_FP4_OK;
    for (int r = 0; r < rows && ran; ++r) {
      ran = superroc_fp4_quant_q8(x + n(r, k), k, SUPERROC_FP4_Q8_SLOT_FFN_X,
                                  nullptr) == SUPERROC_FP4_OK;
      std::int8_t* slot_q = nullptr;
      float* slot_d = nullptr;
      ran = ran &&
            superroc_fp4_ffn_x_map(k, nullptr, &slot_q, &slot_d) ==
                SUPERROC_FP4_OK &&
            HipOk(hipDeviceSynchronize(), "sync") &&
            HipOk(hipMemcpy(xq + n(r, k), slot_q, static_cast<std::size_t>(k),
                            hipMemcpyDeviceToDevice),
                  "codes") &&
            HipOk(hipMemcpy(xd + n(r, k / 32), slot_d,
                            static_cast<std::size_t>(k / 32) * sizeof(float),
                            hipMemcpyDeviceToDevice),
                  "scales");
    }
    const superroc_fp4_layer_end end{side_w,    side_x, side_y[1], ff_s,
                                     hidden[1], norm_w, normed[1], kEps};
    ran = ran && superroc_fp4_expert_ffn_rows_end(
                     qtype, gate, up, down, ids, wt, rows, n_used, n_expert, k,
                     kFf, 0.0F, y[1], &end, nullptr) == SUPERROC_FP4_OK;
    // An expert width without the paired down kernel is refused.
    ran = ran && superroc_fp4_expert_ffn_rows_end(
                     qtype, gate, up, down, ids, wt, rows, n_used, n_expert, k,
                     256, 0.0F, y[1], &end, nullptr) == SUPERROC_FP4_ERR_ARG;
  }
  if (!ran || !HipOk(hipDeviceSynchronize(), "sync")) {
    std::cout << "FAIL end rows=" << rows << " an entry refused\n";
    return 1;
  }
  const std::vector<std::size_t> diffs = {
      DifferGuarded(y[0], y[1], n(rows, k)),
      DifferGuarded(side_y[0], side_y[1], n(rows, k)),
      DifferGuarded(hidden[0], hidden[1], n(rows, k)),
      DifferGuarded(normed[0], normed[1], n(rows, k))};
  const bool sane = Sane(y[0], n(rows, k)) && Sane(normed[0], n(rows, k));
  return Report(AllZero(diffs) && sane, "end", static_cast<std::size_t>(rows),
                static_cast<std::size_t>(n_expert), static_cast<std::size_t>(k),
                diffs);
}

int CheckHeads(std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_heads,
               std::size_t hidden, std::uint32_t rotary, bool use_rope,
               bool half_cache, std::uint32_t first_pos) {
  using superroc::core::GgmlType;
  constexpr std::uint32_t kDim = 128;
  constexpr std::uint32_t kContext = 40;
  constexpr std::uint32_t kLayers = 3;
  constexpr float kEps = 1e-5F;
  constexpr float kTheta = 500000.0F;
  const std::size_t n_q = static_cast<std::size_t>(heads) * kDim;
  const std::size_t n_kv = static_cast<std::size_t>(kv_heads) * kDim;
  const std::size_t plane = kLayers * kContext * n_kv;
  const void* const w[3] = {Upload(Q8Matrix(n_q, hidden)),
                            Upload(Q8Matrix(n_kv, hidden)),
                            Upload(Q8Matrix(n_kv, hidden))};
  const auto* x = Upload(Normal(rows * hidden, 1.0F));
  const auto* q_norm = Upload(Normal(kDim, 1.0F));
  const auto* k_norm = Upload(Normal(kDim, 1.0F));
  std::vector<std::uint32_t> h_pos(rows);
  for (std::uint32_t r = 0; r < rows; ++r) {
    h_pos[r] = first_pos + r;
  }
  const auto* pos = Upload(h_pos);
  float* q[2];
  float* k[2];
  float* v[2];
  float* cache[2];
  __half* half[2];
  for (int i = 0; i < 2; ++i) {
    q[i] = Filled<float>(rows * n_q);
    k[i] = Filled<float>(rows * n_kv);
    v[i] = Filled<float>(rows * n_kv);
    cache[i] = Filled<float>(2 * plane);
    half[i] = Filled<__half>(2 * plane);
  }
  for (int rep = 0; rep < 2; ++rep) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      superroc::hip::LaunchGEMV(w[0], GgmlType::kQ8_0, x + r * hidden,
                                q[0] + r * n_q, n_q, hidden, nullptr);
      superroc::hip::LaunchGEMV(w[1], GgmlType::kQ8_0, x + r * hidden,
                                k[0] + r * n_kv, n_kv, hidden, nullptr);
      superroc::hip::LaunchGEMV(w[2], GgmlType::kQ8_0, x + r * hidden,
                                v[0] + r * n_kv, n_kv, hidden, nullptr);
      if (!superroc::hip::LaunchFlintFusedQkRope(
               q[0] + r * n_q, k[0] + r * n_kv, v[0] + r * n_kv, q_norm, k_norm,
               cache[0], cache[0] + plane, half_cache ? half[0] : nullptr, 1,
               pos + r, use_rope ? 1U : 0U, kContext, heads, kv_heads, kDim,
               rotary, kTheta, kEps, plane, nullptr)
               .ok) {
        return 1;
      }
    }
    if (!superroc::hip::LaunchFlintQkvHeads(
             w, x, hidden, q[1], k[1], v[1], q_norm, k_norm, cache[1],
             cache[1] + plane, half_cache ? half[1] : nullptr, 1, pos, rows,
             use_rope, kContext, heads, kv_heads, kDim, rotary, kTheta, kEps,
             plane, nullptr)
             .ok) {
      std::cout << "FAIL heads refused\n";
      return 1;
    }
  }
  const std::vector<std::size_t> diffs = {
      DifferGuarded(q[0], q[1], rows * n_q),
      DifferGuarded(k[0], k[1], rows * n_kv),
      DifferGuarded(v[0], v[1], rows * n_kv),
      DifferGuarded(cache[0], cache[1], 2 * plane),
      DifferGuarded(half[0], half[1], 2 * plane)};
  const auto refused = [&](std::uint32_t r, std::size_t in, std::uint32_t dim) {
    return !superroc::hip::LaunchFlintQkvHeads(
                w, x, in, q[1], k[1], v[1], q_norm, k_norm, cache[1],
                cache[1] + plane, nullptr, 1, pos, r, use_rope, kContext, heads,
                kv_heads, dim, rotary, kTheta, kEps, plane, nullptr)
                .ok;
  };
  const bool ok = AllZero(diffs) && Sane(q[0], rows * n_q) &&
                  Sane(k[0], rows * n_kv) && refused(5, hidden, kDim) &&
                  refused(rows, hidden + 8U, kDim) && refused(rows, hidden, 64);
  return Report(ok, "heads", rows, n_q, hidden, diffs);
}

int CheckTiles(std::uint32_t rows, std::uint32_t first_pos,
               std::uint32_t n_splits) {
  constexpr std::uint32_t kDim = 128;
  constexpr std::uint32_t kHeads = 32;
  constexpr std::uint32_t kKvHeads = 4;
  constexpr std::size_t kQ = static_cast<std::size_t>(kHeads) * kDim;
  const std::uint32_t context = first_pos + rows + 3U;
  const std::size_t plane =
      2U * static_cast<std::size_t>(context) * kKvHeads * kDim;
  const std::vector<float> kv = Normal(2U * plane, 1.0F);
  std::vector<__half> h_kv(kv.size());
  for (std::size_t i = 0; i < kv.size(); ++i) {
    h_kv[i] = __float2half(kv[i]);
  }
  // Entries behind the last row were never written: they must not be used.
  const std::size_t used =
      (static_cast<std::size_t>(first_pos) + rows) * kKvHeads * kDim;
  for (const std::size_t half : {plane / 2U, plane + plane / 2U}) {
    for (std::size_t i = half + used; i < half + plane / 2U; ++i) {
      h_kv[i] = __float2half(NAN);
    }
  }
  const auto* cache = Upload(h_kv);
  const auto* q = Upload(Normal(rows * kQ, 1.0F));
  const auto* sinks = Upload(Normal(kHeads, 1.0F));
  std::vector<std::uint32_t> h_pos(rows);
  for (std::uint32_t r = 0; r < rows; ++r) {
    h_pos[r] = first_pos + r;
  }
  const auto* pos = Upload(h_pos);
  const std::size_t part = static_cast<std::size_t>(kHeads) * n_splits * 130U;
  float* partial[2] = {Filled<float>(rows * part), Filled<float>(rows * part)};
  float* out[2] = {Filled<float>(rows * kQ), Filled<float>(rows * kQ)};
  for (int rep = 0; rep < 2; ++rep) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      if (!superroc::hip::LaunchFlintDecodeAttentionF16(
               q + r * kQ, cache, cache + plane, out[0] + r * kQ, 1, pos + r, 0,
               context, kHeads, kKvHeads, kDim, n_splits, partial[0] + r * part,
               sinks, nullptr)
               .ok) {
        return 1;
      }
    }
    if (!superroc::hip::LaunchFlintDecodeAttentionF16Rows(
             q, cache, cache + plane, out[1], 1, pos, rows, 0, context, kHeads,
             kKvHeads, kDim, n_splits, partial[1], sinks, nullptr)
             .ok) {
      std::cout << "FAIL attention rows refused\n";
      return 1;
    }
  }
  // The matrix unit's kernel packs its partial results tighter than the
  // caller's n_splits, so of those only the end of the scratch is compared.
  const std::size_t from =
      superroc::hip::FlintMatrixRowsSplits(kKvHeads, n_splits) < n_splits
          ? rows * part
          : 0;
  const std::vector<std::size_t> diffs = {
      DifferGuarded(partial[0] + from, partial[1] + from, rows * part - from),
      DifferGuarded(out[0], out[1], rows * kQ)};
  return Report(AllZero(diffs) && Sane(out[0], rows * kQ), "attention rows",
                rows, first_pos, n_splits, diffs);
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  for (const char* name :
       {"SUPERROC_FLINT_ATTN_WIDE", "SUPERROC_FLINT_COMBINE_PF"}) {
    (void)setenv(name, "1", 1);
  }
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional, "flint_rows_fused_test");
  if (gate != 0) {
    return gate;
  }
  int fail = 0;
  for (const std::size_t rows : {2, 3, 4}) {
    fail |= CheckProjection(rows, 2048, 4096);
    fail |= CheckProjection(rows, 96, 64);
    fail |= CheckProjection(rows, 4096, 2048);
    fail |= CheckHead(rows, 2048, 256, 6, 1024);
    fail |= CheckHead(rows, 2048, 256, 8, 512);
    fail |= CheckHead(rows, 96, 37, 3, 10);
  }
  for (const int rows : {1, 2, 3, 4}) {
    fail |= CheckEnd(SUPERROC_FP4_Q4_0_ROCMFP4, rows, 2048, 16, 6, 1024);
    fail |= CheckEnd(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, rows, 2048, 16, 8, 512);
    fail |= CheckEnd(SUPERROC_FP4_Q4_0_ROCMFP4, rows, 96, 5, 3, 64);
  }
  for (const std::uint32_t rows : {1, 2, 3, 4}) {
    fail |= CheckHeads(rows, 32, 4, 2048, 128, true, true, 7);
    fail |= CheckHeads(rows, 32, 4, 2048, 128, false, false, 0);
    fail |= CheckHeads(rows, 6, 2, 96, 64, true, true, 11);
    // The last row lies past the context: its cache entry is not written.
    fail |= CheckHeads(rows, 8, 8, 64, 128, true, true, 41U - rows);
  }
  for (const std::uint32_t rows : {2, 3, 4}) {
    for (const std::uint32_t first : {0U, 30U, 500U, 1023U, 4137U}) {
      fail |= CheckTiles(rows, first, 32);
    }
    fail |= CheckTiles(rows, 9001, 64);
    fail |= CheckTiles(rows, 17, 1);
  }
  std::cout << (fail == 0 ? "ALL FLINT_ROWS_FUSED OK"
                          : "FLINT_ROWS_FUSED FAILED")
            << "\n";
  return fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
