// Mixture kernels against the contract formulas with double accumulators.
#include "src/models/hy4_flash/kernels/rocm/moe.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "tests/testing/or_inf.hpp"
#include "tools/superroc-quant/rocmfp4_encode.hpp"

using superroc::test::OrInf;
namespace hf = superroc::models::hy4_flash::rocm;
// Defined in moe.hip: the score path the router took before the tile kernel,
// so the test can hold the two against each other.
namespace superroc::models::hy4_flash::rocm {
bool MoeRouterLegacy(const float* a, const float* gate_inp, const float* bias,
                     std::int32_t* ids, float* weights, std::uint32_t tokens,
                     hipStream_t stream);
}
namespace qt = superroc::quant_tool;
namespace qq = superroc::quant;

namespace {

unsigned ThreadCount() {
  const unsigned n = std::thread::hardware_concurrency();
  return n == 0 ? 1U : n;
}

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

// A device buffer with 4 KiB of 0xA5 behind it: a launch that writes past its
// last element shows up here instead of in the next buffer's data.
template<typename T>
class HipBuffer {
public:
  static constexpr std::size_t kGuardBytes = 4096;

  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes() + kGuardBytes), "hipMalloc");
    data_ = static_cast<T*>(allocation);
    CheckHip(hipMemset(guard(), 0xA5, kGuardBytes), "guard fill");
  }
  ~HipBuffer() {
    if (data_ != nullptr)
      (void)hipFree(data_);
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }
  [[nodiscard]] unsigned char* guard() noexcept {
    return reinterpret_cast<unsigned char*>(data_) + bytes();
  }
  [[nodiscard]] const unsigned char* guard() const noexcept {
    return reinterpret_cast<const unsigned char*>(data_) + bytes();
  }

  [[nodiscard]] bool CheckGuard(const char* name) const noexcept {
    std::vector<unsigned char> host(kGuardBytes);
    const hipError_t copy =
        hipMemcpy(host.data(), guard(), kGuardBytes, hipMemcpyDeviceToHost);
    if (copy != hipSuccess) {
      std::fprintf(stderr, "%s guard read: %s\n", name,
                   hipGetErrorString(copy));
      return false;
    }
    for (std::size_t i = 0; i < kGuardBytes; ++i) {
      if (host[i] != 0xA5) {
        std::fprintf(stderr, "%s guard byte %zu is 0x%02x\n", name, i,
                     static_cast<unsigned>(host[i]));
        return false;
      }
    }
    return true;
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value =
        scale * (static_cast<float>(
                     static_cast<int>(NextRandom(&seed) & 0xFFFFU) - 32768) /
                 32768.0F);
  }
  return values;
}

double MaxRelativeErrorSampled(const std::vector<float>& got,
                               const std::vector<float>& ref,
                               const std::vector<std::uint32_t>& which,
                               std::size_t stride) {
  double scale = 0.0;
  for (const float v : ref)
    scale = std::max(scale, std::fabs((double)v));
  if (scale == 0.0)
    scale = 1.0;
  double worst = 0.0;
  for (std::size_t i = 0; i < which.size(); ++i) {
    const float* g = got.data() + (std::size_t)which[i] * stride;
    const float* r = ref.data() + i * stride;
    for (std::size_t j = 0; j < stride; ++j) {
      worst = std::max(worst,
                       OrInf(std::fabs((double)g[j] - (double)r[j]) / scale));
    }
  }
  return worst;
}

// Indices compared with the slow reference. Every row up to 64; above that the
// first 8, 8 in the middle and the last 8, so a 2,048-row prompt pass stays
// inside the test's time budget while the device still runs every row.
std::vector<std::uint32_t> SampleTokens(std::uint32_t tokens) {
  std::vector<std::uint32_t> which;
  if (tokens <= 64) {
    for (std::uint32_t t = 0; t < tokens; ++t)
      which.push_back(t);
    return which;
  }
  for (std::uint32_t t = 0; t < 8; ++t)
    which.push_back(t);
  const std::uint32_t mid = tokens / 2 - 4;
  for (std::uint32_t t = mid; t < mid + 8; ++t)
    which.push_back(t);
  for (std::uint32_t t = tokens - 8; t < tokens; ++t)
    which.push_back(t);
  return which;
}

bool FiniteNonZero(const std::vector<float>& v) {
  bool any = false;
  for (float x : v) {
    if (!std::isfinite(x))
      return false;
    if (x != 0.0F)
      any = true;
  }
  return any;
}

struct RouterRef {
  std::vector<std::int32_t> ids;
  std::vector<float> weights;
};

RouterRef CpuRouter(const std::vector<float>& a, const std::vector<float>& gate,
                    const std::vector<float>& bias, std::uint32_t tokens) {
  RouterRef out;
  out.ids.assign((std::size_t)tokens * 16, 0);
  out.weights.assign((std::size_t)tokens * 16, 0.0F);
  const unsigned threads = ThreadCount();
  const auto job = [&](unsigned w) {
    std::vector<double> prob(512), score(512);
    std::vector<std::uint32_t> order(512);
    for (std::uint32_t t = w; t < tokens; t += threads) {
      const float* row = a.data() + (std::size_t)t * 3072;
      for (std::uint32_t e = 0; e < 512; ++e) {
        const float* g = gate.data() + (std::size_t)e * 3072;
        double s = 0.0;
        for (std::uint32_t d = 0; d < 3072; ++d) {
          s += (double)row[d] * (double)g[d];
        }
        prob[e] = 1.0 / (1.0 + std::exp(-s));
        score[e] = prob[e] + bias[e];
      }
      for (std::uint32_t e = 0; e < 512; ++e)
        order[e] = e;
      std::sort(order.begin(), order.end(),
                [&](std::uint32_t x, std::uint32_t y) {
                  if (score[x] != score[y])
                    return score[x] > score[y];
                  return x < y;
                });
      double sum = 0.0;
      for (std::uint32_t k = 0; k < 16; ++k)
        sum += prob[order[k]];
      const double norm = sum > 0.0 ? 3.998 / sum : 0.0;
      for (std::uint32_t k = 0; k < 16; ++k) {
        out.ids[(std::size_t)t * 16 + k] = (std::int32_t)order[k];
        out.weights[(std::size_t)t * 16 + k] = (float)(prob[order[k]] * norm);
      }
    }
  };
  if (threads == 1) {
    job(0);
  } else {
    std::vector<std::thread> workers;
    for (unsigned w = 0; w < threads; ++w)
      workers.emplace_back(job, w);
    for (auto& th : workers)
      th.join();
  }
  return out;
}

// The 512 biased scores of one token, in double, for the tie allowance below.
std::vector<double> HostScores(const std::vector<float>& a,
                               const std::vector<float>& gate,
                               const std::vector<float>& bias,
                               std::uint32_t t) {
  std::vector<double> score(512);
  const float* row = a.data() + (std::size_t)t * 3072;
  for (std::uint32_t e = 0; e < 512; ++e) {
    const float* g = gate.data() + (std::size_t)e * 3072;
    double s = 0.0;
    for (std::uint32_t d = 0; d < 3072; ++d)
      s += (double)row[d] * (double)g[d];
    score[e] = 1.0 / (1.0 + std::exp(-s)) + bias[e];
  }
  return score;
}

struct SetDiff {
  std::size_t picks_differ = 0;
  double worst_score = 0.0;   // relative distance of the closest tied swap
  double worst_weight = 0.0;  // relative distance on the shared picks
  bool score_ok = true;
  bool weight_ok = true;
};

// Picks compared as sets a token. A pick may differ only when the two host
// scores (in double) of the swap lie within score_tol of the larger one; the
// weights of the picks both have must agree within weight_tol relative.
SetDiff ComparePickSets(const std::vector<std::int32_t>& got_ids,
                        const std::vector<float>& got_w,
                        const std::vector<std::int32_t>& ref_ids,
                        const std::vector<float>& ref_w, std::uint32_t tokens,
                        const std::vector<float>& a,
                        const std::vector<float>& gate,
                        const std::vector<float>& bias, double score_tol,
                        double weight_tol) {
  SetDiff out;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::int32_t* g = got_ids.data() + (std::size_t)t * 16;
    const std::int32_t* r = ref_ids.data() + (std::size_t)t * 16;
    bool got_in_ref[16] = {};
    bool ref_in_got[16] = {};
    for (int i = 0; i < 16; ++i) {
      for (int j = 0; j < 16; ++j) {
        if (g[i] == r[j]) {
          got_in_ref[i] = true;
          ref_in_got[j] = true;
          break;
        }
      }
    }
    std::size_t ndiff = 0;
    for (int i = 0; i < 16; ++i)
      ndiff += got_in_ref[i] ? 0U : 1U;
    // Weights of the picks both have. A tie swap replaces one of the 16 in the
    // contract's denominator, so the shared weights all scale by one factor;
    // that factor is taken out on a swap token, and the comparison is direct on
    // a token whose picks match.
    int ci[16] = {};
    int cj[16] = {};
    int ncommon = 0;
    double sum_got = 0.0;
    double sum_ref = 0.0;
    for (int i = 0; i < 16; ++i) {
      if (!got_in_ref[i])
        continue;
      for (int j = 0; j < 16; ++j) {
        if (g[i] != r[j])
          continue;
        ci[ncommon] = i;
        cj[ncommon] = j;
        ++ncommon;
        sum_got += (double)got_w[(std::size_t)t * 16 + i];
        sum_ref += (double)ref_w[(std::size_t)t * 16 + j];
        break;
      }
    }
    const double rho = (ndiff != 0 && sum_ref != 0.0) ? sum_got / sum_ref : 1.0;
    for (int k = 0; k < ncommon; ++k) {
      const double gw = (double)got_w[(std::size_t)t * 16 + ci[k]] / rho;
      const double rw = (double)ref_w[(std::size_t)t * 16 + cj[k]];
      const double size = std::max(std::fabs(gw), std::fabs(rw));
      if (size != 0.0) {
        const double rel = OrInf(std::fabs(gw - rw) / size);
        out.worst_weight = std::max(out.worst_weight, OrInf(rel));
        if (rel > weight_tol)
          out.weight_ok = false;
      }
    }
    if (ndiff == 0)
      continue;
    out.picks_differ += ndiff;
    const std::vector<double> host = HostScores(a, gate, bias, t);
    std::vector<std::uint32_t> ref_only;
    for (int j = 0; j < 16; ++j)
      if (!ref_in_got[j])
        ref_only.push_back((std::uint32_t)r[j]);
    for (int i = 0; i < 16; ++i) {
      if (got_in_ref[i])
        continue;
      const std::uint32_t gid = (std::uint32_t)g[i];
      double best = INFINITY;
      for (const std::uint32_t rid : ref_only) {
        const double sg = host[gid];
        const double sr = host[rid];
        const double size = std::max(std::fabs(sg), std::fabs(sr));
        const double d = size != 0.0 ? OrInf(std::fabs(sg - sr) / size) : 0.0;
        best = std::min(best, d);
      }
      out.worst_score = std::max(out.worst_score, OrInf(best));
      if (best > score_tol)
        out.score_ok = false;
    }
  }
  if (out.worst_weight > weight_tol)
    out.weight_ok = false;
  return out;
}

bool RunRouter(std::uint32_t tokens, std::uint32_t seed) {
  std::printf("moe router tokens=%u\n", tokens);
  std::fflush(stdout);
  const std::vector<float> a =
      MakeValues((std::size_t)tokens * 3072, seed, 0.5F);
  const std::vector<float> gate = MakeValues(512 * 3072, seed + 1, 0.05F);
  const std::vector<float> bias = MakeValues(512, seed + 2, 0.2F);
  const RouterRef ref = CpuRouter(a, gate, bias, tokens);
  if (!FiniteNonZero(ref.weights))
    return false;
  HipBuffer<float> da((std::size_t)tokens * 3072);
  HipBuffer<float> dgate(512 * 3072);
  HipBuffer<float> dbias(512);
  HipBuffer<std::int32_t> dids((std::size_t)tokens * 16);
  HipBuffer<float> dweights((std::size_t)tokens * 16);
  CheckHip(hipMemcpy(da.get(), a.data(), da.bytes(), hipMemcpyHostToDevice),
           "a");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "g");
  CheckHip(
      hipMemcpy(dbias.get(), bias.data(), dbias.bytes(), hipMemcpyHostToDevice),
      "b");
  if (!hf::MoeRouter(da.get(), dgate.get(), dbias.get(), dids.get(),
                     dweights.get(), tokens, nullptr)) {
    std::printf("moe router tokens=%u: refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync");
  bool ok = true;
  ok = da.CheckGuard("router a") && ok;
  ok = dgate.CheckGuard("router gate") && ok;
  ok = dbias.CheckGuard("router bias") && ok;
  ok = dids.CheckGuard("router ids") && ok;
  ok = dweights.CheckGuard("router weights") && ok;
  std::vector<std::int32_t> ids((std::size_t)tokens * 16);
  std::vector<float> weights((std::size_t)tokens * 16);
  CheckHip(
      hipMemcpy(ids.data(), dids.get(), dids.bytes(), hipMemcpyDeviceToHost),
      "ids");
  CheckHip(hipMemcpy(weights.data(), dweights.get(), dweights.bytes(),
                     hipMemcpyDeviceToHost),
           "w");
  if (tokens <= 128) {
    // Up to 128 tokens the float score kernel runs; its picks must match.
    if (ids != ref.ids) {
      std::printf("moe router tokens=%u: ids differ\n", tokens);
      return false;
    }
    std::vector<std::uint32_t> which((std::size_t)tokens);
    for (std::uint32_t t = 0; t < tokens; ++t)
      which[t] = t;
    const double err = MaxRelativeErrorSampled(weights, ref.weights, which, 16);
    ok = err <= 2e-5 && ok;
    std::printf("moe router tokens=%u: weights rel %.3e\n", tokens, err);
    return ok;
  }
  // Above 128 the token rows round to halves; only near-ties may flip, and the
  // two host scores of such a swap lie within 1e-3 of the larger one.
  const SetDiff d = ComparePickSets(ids, weights, ref.ids, ref.weights, tokens,
                                    a, gate, bias, 1e-3, 2e-3);
  ok = d.score_ok && d.weight_ok && ok;
  std::printf(
      "moe router tokens=%u: picks differ %zu worst score rel %.3e weights "
      "rel %.3e\n",
      tokens, d.picks_differ, d.worst_score, d.worst_weight);
  return ok;
}

// The half-WMMA kernel against the pre-tile score kernel on the same batch. The
// inputs round to halves, so the weights agree to 2e-3 of their size, and the
// picks agree except where the two host scores of a differing slot are within
// 1e-3 of their size (a tie either order may settle differently).
bool RunRouterCompare(std::uint32_t tokens, std::uint32_t seed) {
  std::printf("moe router new-vs-old tokens=%u\n", tokens);
  std::fflush(stdout);
  const std::vector<float> a =
      MakeValues((std::size_t)tokens * 3072, seed, 0.5F);
  const std::vector<float> gate = MakeValues(512 * 3072, seed + 1, 0.05F);
  const std::vector<float> bias = MakeValues(512, seed + 2, 0.2F);
  HipBuffer<float> da((std::size_t)tokens * 3072);
  HipBuffer<float> dgate(512 * 3072);
  HipBuffer<float> dbias(512);
  HipBuffer<std::int32_t> old_ids((std::size_t)tokens * 16);
  HipBuffer<std::int32_t> new_ids((std::size_t)tokens * 16);
  HipBuffer<float> old_w((std::size_t)tokens * 16);
  HipBuffer<float> new_w((std::size_t)tokens * 16);
  CheckHip(hipMemcpy(da.get(), a.data(), da.bytes(), hipMemcpyHostToDevice),
           "a");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "g");
  CheckHip(
      hipMemcpy(dbias.get(), bias.data(), dbias.bytes(), hipMemcpyHostToDevice),
      "b");
  bool ok = hf::MoeRouterLegacy(da.get(), dgate.get(), dbias.get(),
                                old_ids.get(), old_w.get(), tokens, nullptr);
  ok = hf::MoeRouter(da.get(), dgate.get(), dbias.get(), new_ids.get(),
                     new_w.get(), tokens, nullptr) &&
       ok;
  CheckHip(hipDeviceSynchronize(), "sync");
  ok = da.CheckGuard("cmp a") && ok;
  ok = dgate.CheckGuard("cmp gate") && ok;
  ok = dbias.CheckGuard("cmp bias") && ok;
  ok = old_ids.CheckGuard("cmp old ids") && ok;
  ok = new_ids.CheckGuard("cmp new ids") && ok;
  ok = old_w.CheckGuard("cmp old w") && ok;
  ok = new_w.CheckGuard("cmp new w") && ok;
  std::vector<std::int32_t> ids_old((std::size_t)tokens * 16);
  std::vector<std::int32_t> ids_new((std::size_t)tokens * 16);
  std::vector<float> w_old((std::size_t)tokens * 16);
  std::vector<float> w_new((std::size_t)tokens * 16);
  CheckHip(hipMemcpy(ids_old.data(), old_ids.get(), old_ids.bytes(),
                     hipMemcpyDeviceToHost),
           "oi");
  CheckHip(hipMemcpy(ids_new.data(), new_ids.get(), new_ids.bytes(),
                     hipMemcpyDeviceToHost),
           "ni");
  CheckHip(hipMemcpy(w_old.data(), old_w.get(), old_w.bytes(),
                     hipMemcpyDeviceToHost),
           "ow");
  CheckHip(hipMemcpy(w_new.data(), new_w.get(), new_w.bytes(),
                     hipMemcpyDeviceToHost),
           "nw");
  const SetDiff d = ComparePickSets(ids_new, w_new, ids_old, w_old, tokens, a,
                                    gate, bias, 1e-3, 2e-3);
  ok = d.score_ok && d.weight_ok && ok;
  std::printf(
      "moe router new-vs-old tokens=%u: picks differ %zu worst score rel "
      "%.3e weights rel %.3e\n",
      tokens, d.picks_differ, d.worst_score, d.worst_weight);
  return ok;
}

// Median of 20 launches after 3 warm ones, the old way and the new way. The
// tile kernel's reason to exist: 2,048 tokens once went to the score kernel at
// 5.2 ms a block.
bool RunRouterTime(std::uint32_t tokens) {
  const std::vector<float> a =
      MakeValues((std::size_t)tokens * 3072, 0x4242u, 0.5F);
  const std::vector<float> gate = MakeValues(512 * 3072, 0x4243u, 0.05F);
  const std::vector<float> bias = MakeValues(512, 0x4244u, 0.2F);
  HipBuffer<float> da((std::size_t)tokens * 3072);
  HipBuffer<float> dgate(512 * 3072);
  HipBuffer<float> dbias(512);
  HipBuffer<std::int32_t> dids((std::size_t)tokens * 16);
  HipBuffer<float> dweights((std::size_t)tokens * 16);
  CheckHip(hipMemcpy(da.get(), a.data(), da.bytes(), hipMemcpyHostToDevice),
           "a");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "g");
  CheckHip(
      hipMemcpy(dbias.get(), bias.data(), dbias.bytes(), hipMemcpyHostToDevice),
      "b");
  const auto measure = [&](bool legacy) {
    const auto launch = [&] {
      return legacy
                 ? hf::MoeRouterLegacy(da.get(), dgate.get(), dbias.get(),
                                       dids.get(), dweights.get(), tokens,
                                       nullptr)
                 : hf::MoeRouter(da.get(), dgate.get(), dbias.get(), dids.get(),
                                 dweights.get(), tokens, nullptr);
    };
    for (int i = 0; i < 3; ++i) {
      if (!launch())
        return -1.0;
    }
    CheckHip(hipDeviceSynchronize(), "warm sync");
    std::vector<double> ms(20);
    for (double& v : ms) {
      hipEvent_t begin = nullptr;
      hipEvent_t end = nullptr;
      CheckHip(hipEventCreate(&begin), "event");
      CheckHip(hipEventCreate(&end), "event");
      CheckHip(hipEventRecord(begin, nullptr), "record");
      if (!launch())
        return -1.0;
      CheckHip(hipEventRecord(end, nullptr), "record");
      CheckHip(hipEventSynchronize(end), "sync");
      float elapsed = 0.0F;
      CheckHip(hipEventElapsedTime(&elapsed, begin, end), "elapsed");
      v = (double)elapsed;
      CheckHip(hipEventDestroy(begin), "event free");
      CheckHip(hipEventDestroy(end), "event free");
    }
    std::sort(ms.begin(), ms.end());
    return (ms[ms.size() / 2 - 1] + ms[ms.size() / 2]) / 2.0;
  };
  const double old_ms = measure(true);
  const double new_ms = measure(false);
  if (old_ms < 0.0 || new_ms < 0.0) {
    std::printf("moe router time tokens=%u: refused\n", tokens);
    return false;
  }
  std::printf("moe router time tokens=%u: old %.3f ms new %.3f ms\n", tokens,
              old_ms, new_ms);
  return true;
}

// One expert row of decoded floats for the reference.
void DecodeRow(const void* src, superroc::core::GgmlType type, float* dst,
               std::size_t k) {
  if (type == superroc::core::GgmlType::kQ4_0_ROCMFP4) {
    qq::DequantizeROCMFP4_Dual(src, dst, k);
  } else {
    qq::DequantizeROCMFP4_Fast(src, dst, k);
  }
}

std::size_t RowBytes(superroc::core::GgmlType type, std::size_t k) {
  if (type == superroc::core::GgmlType::kQ4_0_ROCMFP4) {
    return (k / 32) * 18;
  }
  return (k / 32) * 17;
}

struct ExpertSet {
  superroc::core::GgmlType type;
  std::vector<std::uint8_t> gate, up, down;
};

void EncodeExpertRow(const float* row, superroc::core::GgmlType type,
                     std::uint8_t* out) {
  if (type == superroc::core::GgmlType::kQ4_0_ROCMFP4) {
    qt::QuantizeRowRocmFp4(row, reinterpret_cast<qt::block_rocmfp4*>(out),
                           1536);
  } else {
    qt::QuantizeRowRocmFp4Fast(
        row, reinterpret_cast<qt::block_rocmfp4_fast*>(out), 1536);
  }
}

ExpertSet MakeExperts(superroc::core::GgmlType type, std::uint32_t seed) {
  ExpertSet set;
  set.type = type;
  const std::size_t rb = RowBytes(type, 1536);
  const std::size_t per_expert = 1536 * rb;
  set.gate.assign(512 * per_expert, 0);
  set.up.assign(512 * per_expert, 0);
  set.down.assign(512 * per_expert, 0);
  const unsigned threads = ThreadCount();
  std::vector<std::thread> workers;
  for (unsigned w = 0; w < threads; ++w) {
    workers.emplace_back([&, w] {
      std::uint32_t st = seed + w * 0x9e3779b9u;
      std::vector<float> row(1536);
      for (std::uint32_t e = w; e < 512; e += threads) {
        for (int m = 0; m < 3; ++m) {
          std::uint8_t* base =
              (m == 0 ? set.gate.data()
                      : (m == 1 ? set.up.data() : set.down.data())) +
              (std::size_t)e * per_expert;
          for (std::uint32_t r = 0; r < 1536; ++r) {
            for (std::uint32_t i = 0; i < 1536; ++i) {
              const float u =
                  (float)(NextRandom(&st) & 0xFFFFU) / 65535.0F - 0.5F;
              row[i] = u * 0.0692F;
            }
            EncodeExpertRow(row.data(), type, base + (std::size_t)r * rb);
          }
        }
      }
    });
  }
  for (auto& th : workers)
    th.join();
  return set;
}

// Reference with decoded weights and the contract activation, for the tokens
// listed in `which` only; out row i is token which[i].
std::vector<float> CpuExperts(const ExpertSet& set, const std::vector<float>& z,
                              const std::vector<std::int32_t>& ids,
                              const std::vector<float>& weights,
                              const std::vector<std::uint32_t>& which,
                              double* max_diff) {
  const std::size_t rb = RowBytes(set.type, 1536);
  const std::size_t per_expert = 1536 * rb;
  std::vector<float> out(which.size() * 1536, 0.0F);
  std::vector<double> diffs(which.size(), 0.0);
  const unsigned threads = ThreadCount();
  const auto job = [&](unsigned w) {
    std::vector<double> acc(1536);
    std::vector<float> grow(1536), urow(1536), hrow(1536), drow(1536);
    for (std::size_t i = w; i < which.size(); i += threads) {
      const std::uint32_t t = which[i];
      const float* zt = z.data() + (std::size_t)t * 1536;
      std::fill(acc.begin(), acc.end(), 0.0);
      double worst_diff = 0.0;
      for (std::uint32_t s = 0; s < 16; ++s) {
        const std::uint32_t e = (std::uint32_t)ids[(std::size_t)t * 16 + s];
        const double wsl = weights[(std::size_t)t * 16 + s];
        const std::uint8_t* gbase =
            set.gate.data() + (std::size_t)e * per_expert;
        const std::uint8_t* ubase = set.up.data() + (std::size_t)e * per_expert;
        const std::uint8_t* dbase =
            set.down.data() + (std::size_t)e * per_expert;
        for (std::uint32_t r = 0; r < 1536; ++r) {
          DecodeRow(gbase + (std::size_t)r * rb, set.type, grow.data(), 1536);
          double g = 0.0;
          for (std::uint32_t i2 = 0; i2 < 1536; ++i2)
            g += (double)grow[i2] * zt[i2];
          DecodeRow(ubase + (std::size_t)r * rb, set.type, urow.data(), 1536);
          double u = 0.0;
          for (std::uint32_t i2 = 0; i2 < 1536; ++i2)
            u += (double)urow[i2] * zt[i2];
          const double gc = g > 10.0 ? 10.0 : g;
          const double silu = gc / (1.0 + std::exp(-gc));
          double uu = u > 10.0 ? 10.0 : (u < -10.0 ? -10.0 : u);
          // Device bounds silu(g) instead: track the gap for the report.
          const double s_raw = g / (1.0 + std::exp(-g));
          const double s_dev = s_raw > 10.0 ? 10.0 : s_raw;
          worst_diff = std::max(worst_diff,
                                OrInf(std::fabs(silu - s_dev) * std::fabs(uu)));
          hrow[r] = (float)(silu * uu);
        }
        for (std::uint32_t j = 0; j < 1536; ++j) {
          DecodeRow(dbase + (std::size_t)j * rb, set.type, drow.data(), 1536);
          double part = 0.0;
          for (std::uint32_t i2 = 0; i2 < 1536; ++i2)
            part += (double)drow[i2] * hrow[i2];
          acc[j] += wsl * part;
        }
      }
      for (std::uint32_t j = 0; j < 1536; ++j)
        out[i * 1536 + j] = (float)acc[j];
      diffs[i] = worst_diff;
    }
  };
  if (threads == 1) {
    job(0);
  } else {
    std::vector<std::thread> workers;
    for (unsigned w = 0; w < threads; ++w)
      workers.emplace_back(job, w);
    for (auto& th : workers)
      th.join();
  }
  if (max_diff != nullptr) {
    double worst = 0.0;
    for (double d : diffs)
      worst = std::max(worst, OrInf(d));
    *max_diff = worst;
  }
  return out;
}

std::vector<std::int32_t> MakeIds(std::uint32_t tokens, std::uint32_t seed) {
  // Many slots share expert 0, several experts stay empty.
  std::vector<std::int32_t> ids((std::size_t)tokens * 16);
  std::uint32_t st = seed;
  const std::int32_t pool[8] = {0, 0, 0, 1, 2, 3, 5, 8};
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t s = 0; s < 16; ++s) {
      if ((NextRandom(&st) & 7U) == 0) {
        ids[(std::size_t)t * 16 + s] =
            (std::int32_t)(NextRandom(&st) % 40 + 10);
      } else {
        ids[(std::size_t)t * 16 + s] = pool[NextRandom(&st) & 7U];
      }
    }
  }
  return ids;
}

bool RunRows(const ExpertSet& set, std::uint32_t tokens) {
  std::printf("moe rows tokens=%u\n", tokens);
  std::fflush(stdout);
  const std::vector<float> z =
      MakeValues((std::size_t)tokens * 1536, 0xabcdu + tokens, 0.5F);
  const std::vector<std::int32_t> ids = MakeIds(tokens, 0x1234u + tokens);
  std::vector<float> weights((std::size_t)tokens * 16);
  {
    std::uint32_t st = 0x5678u + tokens;
    for (float& w : weights)
      w = (float)(NextRandom(&st) & 0xFFFFU) / 65535.0F;
  }
  std::vector<std::uint32_t> which(tokens);
  for (std::uint32_t t = 0; t < tokens; ++t)
    which[t] = t;
  double gap = 0.0;
  const std::vector<float> ref = CpuExperts(set, z, ids, weights, which, &gap);
  if (!FiniteNonZero(ref))
    return false;
  HipBuffer<float> dz((std::size_t)tokens * 1536);
  HipBuffer<std::int32_t> dids((std::size_t)tokens * 16);
  HipBuffer<float> dw((std::size_t)tokens * 16);
  HipBuffer<float> dout((std::size_t)tokens * 1536);
  CheckHip(hipMemcpy(dz.get(), z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "z");
  CheckHip(
      hipMemcpy(dids.get(), ids.data(), dids.bytes(), hipMemcpyHostToDevice),
      "ids");
  CheckHip(
      hipMemcpy(dw.get(), weights.data(), dw.bytes(), hipMemcpyHostToDevice),
      "w");
  HipBuffer<std::uint8_t> dgate(set.gate.size());
  HipBuffer<std::uint8_t> dup(set.up.size());
  HipBuffer<std::uint8_t> ddown(set.down.size());
  CheckHip(hipMemcpy(dgate.get(), set.gate.data(), dgate.bytes(),
                     hipMemcpyHostToDevice),
           "g");
  CheckHip(
      hipMemcpy(dup.get(), set.up.data(), dup.bytes(), hipMemcpyHostToDevice),
      "u");
  CheckHip(hipMemcpy(ddown.get(), set.down.data(), ddown.bytes(),
                     hipMemcpyHostToDevice),
           "d");
  hf::MoeStacks stacks{set.type, dgate.get(), dup.get(), ddown.get()};
  if (!hf::MoeExpertsRows(stacks, dz.get(), dids.get(), dw.get(), dout.get(),
                          tokens, nullptr)) {
    std::printf("moe rows tokens=%u: refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync");
  bool ok = true;
  ok = dz.CheckGuard("rows z") && ok;
  ok = dids.CheckGuard("rows ids") && ok;
  ok = dw.CheckGuard("rows weights") && ok;
  ok = dout.CheckGuard("rows out") && ok;
  ok = dgate.CheckGuard("rows gate") && ok;
  ok = dup.CheckGuard("rows up") && ok;
  ok = ddown.CheckGuard("rows down") && ok;
  std::vector<float> got((std::size_t)tokens * 1536);
  CheckHip(
      hipMemcpy(got.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "o");
  const double err = MaxRelativeErrorSampled(got, ref, which, 1536);
  ok = err <= 1.5e-2 && ok;
  std::printf("moe rows tokens=%u: rel %.3e\n", tokens, err);
  return ok;
}

bool RunRowsBitExact(const ExpertSet& set, std::uint32_t tokens) {
  const std::vector<float> z =
      MakeValues((std::size_t)tokens * 1536, 0xdef0u + tokens, 0.5F);
  const std::vector<std::int32_t> ids = MakeIds(tokens, 0x4321u + tokens);
  std::vector<float> weights((std::size_t)tokens * 16, 0.1F);
  HipBuffer<float> dz((std::size_t)tokens * 1536);
  HipBuffer<std::int32_t> dids((std::size_t)tokens * 16);
  HipBuffer<float> dw((std::size_t)tokens * 16);
  HipBuffer<float> dout((std::size_t)tokens * 1536);
  CheckHip(hipMemcpy(dz.get(), z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "z");
  CheckHip(
      hipMemcpy(dids.get(), ids.data(), dids.bytes(), hipMemcpyHostToDevice),
      "ids");
  CheckHip(
      hipMemcpy(dw.get(), weights.data(), dw.bytes(), hipMemcpyHostToDevice),
      "w");
  HipBuffer<std::uint8_t> dgate(set.gate.size());
  HipBuffer<std::uint8_t> dup(set.up.size());
  HipBuffer<std::uint8_t> ddown(set.down.size());
  CheckHip(hipMemcpy(dgate.get(), set.gate.data(), dgate.bytes(),
                     hipMemcpyHostToDevice),
           "g");
  CheckHip(
      hipMemcpy(dup.get(), set.up.data(), dup.bytes(), hipMemcpyHostToDevice),
      "u");
  CheckHip(hipMemcpy(ddown.get(), set.down.data(), ddown.bytes(),
                     hipMemcpyHostToDevice),
           "d");
  hf::MoeStacks stacks{set.type, dgate.get(), dup.get(), ddown.get()};
  std::printf("moe rows bitexact tokens=%u\n", tokens);
  std::fflush(stdout);
  if (!hf::MoeExpertsRows(stacks, dz.get(), dids.get(), dw.get(), dout.get(),
                          tokens, nullptr))
    return false;
  CheckHip(hipDeviceSynchronize(), "sync");
  bool ok = true;
  ok = dz.CheckGuard("bitexact z") && ok;
  ok = dids.CheckGuard("bitexact ids") && ok;
  ok = dw.CheckGuard("bitexact weights") && ok;
  ok = dout.CheckGuard("bitexact out") && ok;
  ok = dgate.CheckGuard("bitexact gate") && ok;
  ok = dup.CheckGuard("bitexact up") && ok;
  ok = ddown.CheckGuard("bitexact down") && ok;
  std::vector<float> batch((std::size_t)tokens * 1536);
  CheckHip(
      hipMemcpy(batch.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "b");
  for (std::uint32_t t = 0; t < tokens; ++t) {
    HipBuffer<float> sz(1536);
    HipBuffer<std::int32_t> si(16);
    HipBuffer<float> sw(16);
    HipBuffer<float> so(1536);
    CheckHip(hipMemcpy(sz.get(), z.data() + (std::size_t)t * 1536, 1536 * 4,
                       hipMemcpyHostToDevice),
             "sz");
    CheckHip(hipMemcpy(si.get(), ids.data() + (std::size_t)t * 16, 16 * 4,
                       hipMemcpyHostToDevice),
             "si");
    CheckHip(hipMemcpy(sw.get(), weights.data() + (std::size_t)t * 16, 16 * 4,
                       hipMemcpyHostToDevice),
             "sw");
    std::printf("moe rows bitexact tokens=%u row %u\n", tokens, t);
    std::fflush(stdout);
    if (!hf::MoeExpertsRows(stacks, sz.get(), si.get(), sw.get(), so.get(), 1,
                            nullptr))
      return false;
    CheckHip(hipDeviceSynchronize(), "sync one");
    ok = sz.CheckGuard("bitexact row z") && ok;
    ok = si.CheckGuard("bitexact row ids") && ok;
    ok = sw.CheckGuard("bitexact row weights") && ok;
    ok = so.CheckGuard("bitexact row out") && ok;
    ok = dout.CheckGuard("bitexact batch out") && ok;
    std::vector<float> one(1536);
    CheckHip(hipMemcpy(one.data(), so.get(), so.bytes(), hipMemcpyDeviceToHost),
             "so");
    for (std::uint32_t i = 0; i < 1536; ++i) {
      if (std::memcmp(&one[i], &batch[(std::size_t)t * 1536 + i], 4) != 0) {
        std::printf("moe rows bitexact tokens=%u row %u differs\n", tokens, t);
        return false;
      }
    }
  }
  std::printf("moe rows bitexact tokens=%u: ok\n", tokens);
  return ok;
}

bool RunPrompt(const ExpertSet& set, std::uint32_t tokens, double* gap_out) {
  std::printf("moe prompt tokens=%u\n", tokens);
  std::fflush(stdout);
  const std::vector<float> z =
      MakeValues((std::size_t)tokens * 1536, 0xbeefu + tokens, 0.5F);
  const std::vector<std::int32_t> ids = MakeIds(tokens, 0x7777u + tokens);
  std::vector<float> weights((std::size_t)tokens * 16);
  {
    std::uint32_t st = 0x9999u + tokens;
    for (float& w : weights)
      w = (float)(NextRandom(&st) & 0xFFFFU) / 65535.0F;
  }
  const std::vector<std::uint32_t> which = SampleTokens(tokens);
  double gap = 0.0;
  const std::vector<float> ref = CpuExperts(set, z, ids, weights, which, &gap);
  if (!FiniteNonZero(ref))
    return false;
  if (gap_out != nullptr)
    *gap_out = gap;
  HipBuffer<float> dz((std::size_t)tokens * 1536);
  HipBuffer<std::int32_t> dids((std::size_t)tokens * 16);
  HipBuffer<float> dw((std::size_t)tokens * 16);
  HipBuffer<float> dout((std::size_t)tokens * 1536);
  CheckHip(hipMemcpy(dz.get(), z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "z");
  CheckHip(
      hipMemcpy(dids.get(), ids.data(), dids.bytes(), hipMemcpyHostToDevice),
      "ids");
  CheckHip(
      hipMemcpy(dw.get(), weights.data(), dw.bytes(), hipMemcpyHostToDevice),
      "w");
  HipBuffer<std::uint8_t> dgate(set.gate.size());
  HipBuffer<std::uint8_t> dup(set.up.size());
  HipBuffer<std::uint8_t> ddown(set.down.size());
  CheckHip(hipMemcpy(dgate.get(), set.gate.data(), dgate.bytes(),
                     hipMemcpyHostToDevice),
           "g");
  CheckHip(
      hipMemcpy(dup.get(), set.up.data(), dup.bytes(), hipMemcpyHostToDevice),
      "u");
  CheckHip(hipMemcpy(ddown.get(), set.down.data(), ddown.bytes(),
                     hipMemcpyHostToDevice),
           "d");
  const std::size_t work_bytes = hf::MoePromptWorkBytes(tokens);
  HipBuffer<std::uint8_t> dwork(work_bytes == 0 ? 1 : work_bytes);
  hf::MoeStacks stacks{set.type, dgate.get(), dup.get(), ddown.get()};
  if (!hf::MoeExpertsPrompt(stacks, dz.get(), dids.get(), dw.get(), dout.get(),
                            tokens, dwork.get(), nullptr)) {
    std::printf("moe prompt tokens=%u: refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync");
  bool ok = true;
  ok = dz.CheckGuard("prompt z") && ok;
  ok = dids.CheckGuard("prompt ids") && ok;
  ok = dw.CheckGuard("prompt weights") && ok;
  ok = dout.CheckGuard("prompt out") && ok;
  ok = dgate.CheckGuard("prompt gate") && ok;
  ok = dup.CheckGuard("prompt up") && ok;
  ok = ddown.CheckGuard("prompt down") && ok;
  ok = dwork.CheckGuard("prompt work") && ok;
  std::vector<float> got((std::size_t)tokens * 1536);
  CheckHip(
      hipMemcpy(got.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "o");
  const double err = MaxRelativeErrorSampled(got, ref, which, 1536);
  ok = err <= 5e-3 && ok;
  std::printf("moe prompt tokens=%u: rel %.3e gap %.3e\n", tokens, err, gap);
  return ok;
}

// The wide tiles against the 64-row ones: the same gathered rows in the same
// order, so every byte of the output matches. `fault` perturbs the wide
// path's input, so the comparison must fail.
bool RunPromptWide(const ExpertSet& set, std::uint32_t tokens, bool fault) {
  std::printf("moe prompt wide-vs-old tokens=%u%s\n", tokens,
              fault ? " fault" : "");
  std::fflush(stdout);
  const std::vector<float> z =
      MakeValues((std::size_t)tokens * 1536, 0xbeefu + tokens, 0.5F);
  const std::vector<std::int32_t> ids = MakeIds(tokens, 0x7777u + tokens);
  std::vector<float> weights((std::size_t)tokens * 16);
  {
    std::uint32_t st = 0x9999u + tokens;
    for (float& w : weights)
      w = (float)(NextRandom(&st) & 0xFFFFU) / 65535.0F;
  }
  std::vector<float> z_new = z;
  if (fault) {
    // Only the wide path sees the perturbed input: the two outputs must
    // differ, or the comparison is blind.
    z_new[0] += 1.0F;
  }
  if (!FiniteNonZero(z) || !FiniteNonZero(z_new)) {
    return false;
  }
  HipBuffer<float> dz((std::size_t)tokens * 1536);
  HipBuffer<float> dz_new((std::size_t)tokens * 1536);
  HipBuffer<std::int32_t> dids((std::size_t)tokens * 16);
  HipBuffer<float> dw((std::size_t)tokens * 16);
  HipBuffer<float> dout_old((std::size_t)tokens * 1536);
  HipBuffer<float> dout_new((std::size_t)tokens * 1536);
  CheckHip(hipMemcpy(dz.get(), z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "z");
  CheckHip(hipMemcpy(dz_new.get(), z_new.data(), dz_new.bytes(),
                     hipMemcpyHostToDevice),
           "zn");
  CheckHip(
      hipMemcpy(dids.get(), ids.data(), dids.bytes(), hipMemcpyHostToDevice),
      "ids");
  CheckHip(
      hipMemcpy(dw.get(), weights.data(), dw.bytes(), hipMemcpyHostToDevice),
      "w");
  HipBuffer<std::uint8_t> dgate(set.gate.size());
  HipBuffer<std::uint8_t> dup(set.up.size());
  HipBuffer<std::uint8_t> ddown(set.down.size());
  CheckHip(hipMemcpy(dgate.get(), set.gate.data(), dgate.bytes(),
                     hipMemcpyHostToDevice),
           "g");
  CheckHip(
      hipMemcpy(dup.get(), set.up.data(), dup.bytes(), hipMemcpyHostToDevice),
      "u");
  CheckHip(hipMemcpy(ddown.get(), set.down.data(), ddown.bytes(),
                     hipMemcpyHostToDevice),
           "d");
  const std::size_t work_bytes = hf::MoePromptWorkBytes(tokens);
  HipBuffer<std::uint8_t> dwork(work_bytes == 0 ? 1 : work_bytes);
  hf::MoeStacks stacks{set.type, dgate.get(), dup.get(), ddown.get()};
  if (!hf::MoeExpertsPrompt(stacks, dz.get(), dids.get(), dw.get(),
                            dout_old.get(), tokens, dwork.get(), nullptr)) {
    std::printf("moe prompt wide-vs-old tokens=%u: old refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync old");
  if (!hf::MoeExpertsPromptWide(stacks, dz_new.get(), dids.get(), dw.get(),
                                dout_new.get(), tokens, dwork.get(), nullptr)) {
    std::printf("moe prompt wide-vs-old tokens=%u: wide refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync new");
  bool ok = true;
  ok = dz.CheckGuard("wide z") && ok;
  ok = dz_new.CheckGuard("wide znew") && ok;
  ok = dids.CheckGuard("wide ids") && ok;
  ok = dw.CheckGuard("wide weights") && ok;
  ok = dout_old.CheckGuard("wide old out") && ok;
  ok = dout_new.CheckGuard("wide new out") && ok;
  ok = dwork.CheckGuard("wide work") && ok;
  std::vector<float> got_old((std::size_t)tokens * 1536);
  std::vector<float> got_new((std::size_t)tokens * 1536);
  CheckHip(hipMemcpy(got_old.data(), dout_old.get(), dout_old.bytes(),
                     hipMemcpyDeviceToHost),
           "o");
  CheckHip(hipMemcpy(got_new.data(), dout_new.get(), dout_new.bytes(),
                     hipMemcpyDeviceToHost),
           "n");
  if (!FiniteNonZero(got_old)) {
    std::printf("moe prompt wide-vs-old tokens=%u: old is not finite\n",
                tokens);
    return false;
  }
  if (std::memcmp(got_old.data(), got_new.data(), got_old.size() * 4) != 0) {
    std::size_t first = 0;
    while (first < got_old.size() &&
           std::memcmp(&got_old[first], &got_new[first], 4) == 0) {
      ++first;
    }
    std::printf("moe prompt wide-vs-old tokens=%u: differs at word %zu\n",
                tokens, first);
    return false;
  }
  std::printf("moe prompt wide-vs-old tokens=%u: identical\n", tokens);
  return ok;
}

void Usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: %s [router|rows|prompt|tiles|faulttiles|none]  (none or "
               "no argument runs all)\n",
               argv0);
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const char* part = argc > 1 ? argv[1] : "none";
  if (std::strcmp(part, "faulttiles") == 0) {
    const ExpertSet set =
        MakeExperts(superroc::core::GgmlType::kQ4_0_ROCMFP4, 0x2000u);
    const bool pass = RunPromptWide(set, 300, true);
    std::printf("moe test fault tiles: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
  }
  bool do_router = false;
  bool do_rows = false;
  bool do_prompt = false;
  bool do_tiles = false;
  if (std::strcmp(part, "router") == 0) {
    do_router = true;
  } else if (std::strcmp(part, "rows") == 0) {
    do_rows = true;
  } else if (std::strcmp(part, "prompt") == 0) {
    do_prompt = true;
  } else if (std::strcmp(part, "tiles") == 0) {
    do_tiles = true;
  } else if (std::strcmp(part, "none") == 0 || std::strcmp(part, "all") == 0) {
    do_router = do_rows = do_prompt = true;
  } else {
    Usage(argv[0]);
    return 2;
  }
  bool ok = true;
  if (do_router) {
    // Up to 128 tokens the strict float score kernel runs.
    for (std::uint32_t t : {1u, 2u, 8u, 16u, 31u, 32u, 33u, 64u})
      ok = RunRouter(t, 0x1000u + t) && ok;
    // Above 128 the half-WMMA kernel runs; picks compare as sets.
    for (std::uint32_t t : {129u, 160u, 255u, 256u, 257u, 300u, 2047u, 2048u})
      ok = RunRouter(t, 0x1000u + t) && ok;
    ok = !hf::MoeRouter(nullptr, nullptr, nullptr, nullptr, nullptr, 1,
                        nullptr) &&
         ok;
    ok = RunRouterCompare(300, 0x5a5au) && ok;
    ok = RunRouterTime(2048) && ok;
  }
  if (do_rows || do_prompt) {
    for (int pass = 0; pass < 2; ++pass) {
      const auto type = pass == 0
                            ? superroc::core::GgmlType::kQ4_0_ROCMFP4
                            : superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
      std::printf("  stage: experts type %d\n", pass == 0 ? 100 : 101);
      std::fflush(stdout);
      ExpertSet set = MakeExperts(type, 0x2000u + (std::uint32_t)pass);
      if (do_rows) {
        for (std::uint32_t t : {1u, 2u, 5u, 8u})
          ok = RunRows(set, t) && ok;
        for (std::uint32_t t = 2; t <= 8; ++t)
          ok = RunRowsBitExact(set, t) && ok;
      }
      if (do_prompt) {
        double worst_gap = 0.0;
        for (std::uint32_t t : {9u, 64u, 300u, 2048u}) {
          double gap = 0.0;
          ok = RunPrompt(set, t, &gap) && ok;
          worst_gap = std::max(worst_gap, OrInf(gap));
        }
        std::printf("moe type %d: worst limit gap %.3e\n",
                    pass == 0 ? 100 : 101, worst_gap);
      }
      if (do_tiles) {
        for (std::uint32_t t : {64u, 2048u}) {
          ok = RunPromptWide(set, t, false) && ok;
        }
      }
    }
  }
  std::printf("moe_test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
