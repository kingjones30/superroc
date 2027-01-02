// Latent-attention kernels against float64 host formulas. Cache rows are
// halves (2e-3); float32 rows use 2e-5. Query and value halves put the lat rows
// at 2e-4, checked with 2e-3. Decode rows of 2 to 8 tokens must match one-token
// calls bit for bit.

#include "src/models/hy4_flash/kernels/rocm/mla.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "rocmfp4_encode.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "tests/testing/or_inf.hpp"
#include "vendored_quantize.hpp"

using superroc::test::OrInf;

namespace hy = superroc::models::hy4_flash::rocm;
namespace core = superroc::core;

namespace {

constexpr double kF32Tol = 2e-5;
constexpr double kHalfTol = 2e-3;
constexpr double kPromptTol = 2e-3;
constexpr float kTheta = 10000.0f;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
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
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

double MaxRelativeError(const std::vector<float>& got,
                        const std::vector<float>& ref) {
  double scale = 0.0;
  for (const float v : ref) {
    scale = std::max(scale, std::fabs(static_cast<double>(v)));
  }
  if (scale == 0.0) {
    scale = 1.0;
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double error =
        std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    worst = std::max(worst, OrInf(error / scale));
  }
  return worst;
}

double RopePos(const std::int32_t* pos, int pair) {
  if (pair >= 1 && pair <= 28 && (pair % 3) == 1) {
    return static_cast<double>(pos[1]);
  }
  if (pair >= 2 && pair <= 29 && (pair % 3) == 2) {
    return static_cast<double>(pos[2]);
  }
  return static_cast<double>(pos[0]);
}

void Rotate64(const float* x, const std::int32_t* pos, double theta,
              double* y) {
  for (int pair = 0; pair < 32; ++pair) {
    const double freq =
        std::pow(theta, -2.0 * static_cast<double>(pair) / 64.0);
    const double angle = RopePos(pos, pair) * freq;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    y[2 * pair] = static_cast<double>(x[2 * pair]) * c -
                  static_cast<double>(x[2 * pair + 1]) * s;
    y[2 * pair + 1] = static_cast<double>(x[2 * pair + 1]) * c +
                      static_cast<double>(x[2 * pair]) * s;
  }
}

std::size_t TypeBytes(core::GgmlType type, int cols) {
  return superroc_fp4_row_bytes(static_cast<int>(type), cols);
}

void EncodeMatrix(core::GgmlType type, const std::vector<float>& dense,
                  int rows, int cols, std::vector<std::uint8_t>* packed) {
  const std::size_t rb = TypeBytes(type, cols);
  packed->assign(static_cast<std::size_t>(rows) * rb, 0);
  for (int r = 0; r < rows; ++r) {
    const float* src = dense.data() + static_cast<std::size_t>(r) * cols;
    std::uint8_t* dst = packed->data() + static_cast<std::size_t>(r) * rb;
    if (type == core::GgmlType::kQ8_0) {
      quantize_row_q8_0_ref(src, reinterpret_cast<block_q8_0*>(dst), cols);
    } else if (type == core::GgmlType::kQ4_0_ROCMFP4) {
      superroc::quant_tool::QuantizeRowRocmFp4(
          src, reinterpret_cast<superroc::quant_tool::block_rocmfp4*>(dst),
          cols);
    } else {
      superroc::quant_tool::QuantizeRowRocmFp4Fast(
          src, reinterpret_cast<superroc::quant_tool::block_rocmfp4_fast*>(dst),
          cols);
    }
  }
}

double DecodeElem(core::GgmlType type, const std::uint8_t* row, int i) {
  return static_cast<double>(superroc_fp4_elem(static_cast<int>(type), row, i));
}

bool FiniteNonZero(const std::vector<float>& v) {
  bool any = false;
  for (float x : v) {
    if (!std::isfinite(x)) {
      return false;
    }
    if (x != 0.0f) {
      any = true;
    }
  }
  return any;
}

bool TestCache(std::uint32_t tokens, bool mixed_pos, std::uint32_t seed) {
  const std::vector<float> kv =
      MakeValues(static_cast<std::size_t>(tokens) * hy::kMlaRow, seed, 1.0f);
  const std::vector<float> norm = MakeValues(hy::kMlaLatent, seed + 1, 1.0f);
  std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens) * 3);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    pos[t * 3 + 0] = static_cast<std::int32_t>(t + 3);
    pos[t * 3 + 1] = mixed_pos ? static_cast<std::int32_t>(t + 7)
                               : static_cast<std::int32_t>(t + 3);
    pos[t * 3 + 2] = mixed_pos ? static_cast<std::int32_t>(t + 11)
                               : static_cast<std::int32_t>(t + 3);
  }
  std::vector<double> ref(static_cast<std::size_t>(tokens) * hy::kMlaRow);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const float* src = kv.data() + static_cast<std::size_t>(t) * hy::kMlaRow;
    double ss = 0.0;
    for (std::uint32_t i = 0; i < hy::kMlaLatent; ++i) {
      ss += static_cast<double>(src[i]) * src[i];
    }
    const double inv = 1.0 / std::sqrt(ss / hy::kMlaLatent + 1e-5);
    for (std::uint32_t i = 0; i < hy::kMlaLatent; ++i) {
      ref[t * hy::kMlaRow + i] = src[i] * inv * norm[i];
    }
    double rope[64];
    Rotate64(src + hy::kMlaLatent, pos.data() + t * 3, kTheta, rope);
    for (int i = 0; i < 64; ++i) {
      ref[t * hy::kMlaRow + hy::kMlaLatent + i] = rope[i];
    }
  }
  HipBuffer<float> dkv(kv.size());
  HipBuffer<float> dnorm(norm.size());
  HipBuffer<std::int32_t> dpos(pos.size());
  HipBuffer<__half> drows(static_cast<std::size_t>(tokens) * hy::kMlaRow);
  CheckHip(hipMemcpy(dkv.get(), kv.data(), dkv.bytes(), hipMemcpyHostToDevice),
           "kv");
  CheckHip(
      hipMemcpy(dnorm.get(), norm.data(), dnorm.bytes(), hipMemcpyHostToDevice),
      "norm");
  CheckHip(
      hipMemcpy(dpos.get(), pos.data(), dpos.bytes(), hipMemcpyHostToDevice),
      "pos");
  if (!hy::MlaCacheRows(dkv.get(), dnorm.get(), dpos.get(), kTheta, drows.get(),
                        tokens, nullptr)) {
    std::printf("cache tokens=%u launch failed\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync cache");
  std::vector<__half> halfs(static_cast<std::size_t>(tokens) * hy::kMlaRow);
  CheckHip(hipMemcpy(halfs.data(), drows.get(), drows.bytes(),
                     hipMemcpyDeviceToHost),
           "read cache");
  std::vector<float> got(halfs.size());
  std::vector<float> reff(halfs.size());
  for (std::size_t i = 0; i < halfs.size(); ++i) {
    got[i] = __half2float(halfs[i]);
    reff[i] = static_cast<float>(ref[i]);
  }
  const double err = MaxRelativeError(got, reff);
  std::printf("cache tokens=%u mixed=%d rel %.3e\n", tokens, mixed_pos ? 1 : 0,
              err);
  return FiniteNonZero(reff) && err <= kHalfTol;
}

bool TestQueryValue(core::GgmlType type, std::uint32_t heads,
                    std::uint32_t tokens, bool mixed_pos, std::uint32_t seed) {
  const int kb_rows = static_cast<int>(heads * hy::kMlaLatent);
  const std::vector<float> kb_f =
      MakeValues(static_cast<std::size_t>(kb_rows) * hy::kMlaNope, seed, 0.4f);
  const std::vector<float> vb_f = MakeValues(
      static_cast<std::size_t>(heads * hy::kMlaHeadDim) * hy::kMlaLatent,
      seed + 1, 0.4f);
  std::vector<std::uint8_t> kb;
  std::vector<std::uint8_t> vb;
  EncodeMatrix(type, kb_f, kb_rows, static_cast<int>(hy::kMlaNope), &kb);
  EncodeMatrix(type, vb_f, static_cast<int>(heads * hy::kMlaHeadDim),
               static_cast<int>(hy::kMlaLatent), &vb);
  const std::vector<float> q =
      MakeValues(static_cast<std::size_t>(tokens) * heads * hy::kMlaHeadDim,
                 seed + 2, 1.0f);
  const std::vector<float> lat =
      MakeValues(static_cast<std::size_t>(tokens) * heads * hy::kMlaLatent,
                 seed + 3, 1.0f);
  const std::vector<float> gate =
      MakeValues(static_cast<std::size_t>(tokens) * heads * hy::kMlaHeadDim,
                 seed + 4, 1.0f);
  std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens) * 3);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    pos[t * 3] = static_cast<std::int32_t>(t);
    pos[t * 3 + 1] = mixed_pos ? static_cast<std::int32_t>(t + 2) : pos[t * 3];
    pos[t * 3 + 2] = mixed_pos ? static_cast<std::int32_t>(t + 5) : pos[t * 3];
  }
  const std::size_t kb_rb = TypeBytes(type, static_cast<int>(hy::kMlaNope));
  const std::size_t vb_rb = TypeBytes(type, static_cast<int>(hy::kMlaLatent));
  std::vector<float> qref(static_cast<std::size_t>(tokens) * heads *
                          hy::kMlaRow);
  std::vector<float> vref(static_cast<std::size_t>(tokens) * heads *
                          hy::kMlaHeadDim);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t h = 0; h < heads; ++h) {
      const float* qt = q.data() + (static_cast<std::size_t>(t) * heads + h) *
                                       hy::kMlaHeadDim;
      float* ot =
          qref.data() + (static_cast<std::size_t>(t) * heads + h) * hy::kMlaRow;
      for (std::uint32_t l = 0; l < hy::kMlaLatent; ++l) {
        const std::uint8_t* row =
            kb.data() +
            (static_cast<std::size_t>(h) * hy::kMlaLatent + l) * kb_rb;
        double sum = 0.0;
        for (std::uint32_t d = 0; d < hy::kMlaNope; ++d) {
          sum += DecodeElem(type, row, static_cast<int>(d)) * qt[d];
        }
        ot[l] = static_cast<float>(sum);
      }
      double rope[64];
      float qrot[64];
      for (int i = 0; i < 64; ++i) {
        qrot[i] = qt[hy::kMlaNope + i];
      }
      Rotate64(qrot, pos.data() + t * 3, kTheta, rope);
      for (int i = 0; i < 64; ++i) {
        ot[hy::kMlaLatent + i] = static_cast<float>(rope[i]);
      }
      const float* lt = lat.data() + (static_cast<std::size_t>(t) * heads + h) *
                                         hy::kMlaLatent;
      const float* gt =
          gate.data() +
          (static_cast<std::size_t>(t) * heads + h) * hy::kMlaHeadDim;
      float* vt = vref.data() +
                  (static_cast<std::size_t>(t) * heads + h) * hy::kMlaHeadDim;
      for (std::uint32_t v = 0; v < hy::kMlaHeadDim; ++v) {
        const std::uint8_t* row =
            vb.data() +
            (static_cast<std::size_t>(h) * hy::kMlaHeadDim + v) * vb_rb;
        double sum = 0.0;
        for (std::uint32_t l = 0; l < hy::kMlaLatent; ++l) {
          sum += DecodeElem(type, row, static_cast<int>(l)) * lt[l];
        }
        const double g = gt[v];
        vt[v] = static_cast<float>((1.0 / (1.0 + std::exp(-g))) * sum);
      }
    }
  }
  HipBuffer<std::uint8_t> dkb(kb.size());
  HipBuffer<std::uint8_t> dvb(vb.size());
  HipBuffer<float> dq(q.size());
  HipBuffer<float> dlat(lat.size());
  HipBuffer<float> dgate(gate.size());
  HipBuffer<std::int32_t> dpos(pos.size());
  HipBuffer<float> dqo(qref.size());
  HipBuffer<float> dvo(vref.size());
  CheckHip(hipMemcpy(dkb.get(), kb.data(), dkb.bytes(), hipMemcpyHostToDevice),
           "kb");
  CheckHip(hipMemcpy(dvb.get(), vb.data(), dvb.bytes(), hipMemcpyHostToDevice),
           "vb");
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(
      hipMemcpy(dlat.get(), lat.data(), dlat.bytes(), hipMemcpyHostToDevice),
      "lat");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "gate");
  CheckHip(
      hipMemcpy(dpos.get(), pos.data(), dpos.bytes(), hipMemcpyHostToDevice),
      "pos");
  if (!hy::MlaQueryRows(type, dkb.get(), dq.get(), dpos.get(), kTheta, heads,
                        dqo.get(), tokens, nullptr) ||
      !hy::MlaValueRows(type, dvb.get(), dlat.get(), dgate.get(), heads,
                        dvo.get(), tokens, nullptr)) {
    std::printf("query/value launch failed\n");
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync qv");
  std::vector<float> qgot(qref.size());
  std::vector<float> vgot(vref.size());
  CheckHip(
      hipMemcpy(qgot.data(), dqo.get(), dqo.bytes(), hipMemcpyDeviceToHost),
      "read q");
  CheckHip(
      hipMemcpy(vgot.data(), dvo.get(), dvo.bytes(), hipMemcpyDeviceToHost),
      "read v");
  const double qe = MaxRelativeError(qgot, qref);
  const double ve = MaxRelativeError(vgot, vref);
  std::printf("query/value type=%u heads=%u tokens=%u q %.3e v %.3e\n",
              static_cast<unsigned>(type), heads, tokens, qe, ve);
  // Q8_0 matrices are multiplied as halves.
  const double limit = type == core::GgmlType::kQ8_0 ? kHalfTol : kF32Tol;
  return FiniteNonZero(qref) && FiniteNonZero(vref) && qe <= limit &&
         ve <= limit;
}

void HostAttend(const std::vector<float>& query,
                const std::vector<__half>& cache,
                const std::vector<float>& sinks, std::uint32_t heads,
                std::uint32_t start, std::uint32_t tokens, bool window,
                const std::vector<std::int32_t>* index,
                const std::vector<std::int32_t>* counts,
                std::vector<float>* lat) {
  lat->assign(static_cast<std::size_t>(tokens) * heads * hy::kMlaLatent, 0.0f);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t h = 0; h < heads; ++h) {
      const float* qrow =
          query.data() +
          (static_cast<std::size_t>(t) * heads + h) * hy::kMlaRow;
      std::vector<std::int32_t> rows;
      if (window) {
        const std::int32_t last = static_cast<std::int32_t>(start + t);
        const std::int32_t first = last >= 511 ? last - 511 : 0;
        for (std::int32_t r = first; r <= last; ++r) {
          rows.push_back(r);
        }
      } else if (index != nullptr) {
        const std::int32_t n = (*counts)[t];
        for (std::int32_t i = 0; i < n; ++i) {
          rows.push_back(
              (*index)[static_cast<std::size_t>(t) * hy::kMlaListWidth + i]);
        }
      } else {
        for (std::uint32_t r = 0; r <= start + t; ++r) {
          rows.push_back(static_cast<std::int32_t>(r));
        }
      }
      std::vector<double> scores;
      std::vector<std::int32_t> live_rows;
      scores.reserve(rows.size());
      live_rows.reserve(rows.size());
      double mx = sinks[h];
      for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] < 0) {
          continue;
        }
        double dot = 0.0;
        const __half* crow =
            cache.data() + static_cast<std::size_t>(rows[i]) * hy::kMlaRow;
        for (std::uint32_t d = 0; d < hy::kMlaRow; ++d) {
          dot += static_cast<double>(qrow[d]) * __half2float(crow[d]);
        }
        const double score = dot / 16.0;
        scores.push_back(score);
        live_rows.push_back(rows[i]);
        mx = std::max(mx, score);
      }
      double den = std::exp(static_cast<double>(sinks[h]) - mx);
      for (double s : scores) {
        den += std::exp(s - mx);
      }
      float* out = lat->data() +
                   (static_cast<std::size_t>(t) * heads + h) * hy::kMlaLatent;
      for (std::uint32_t l = 0; l < hy::kMlaLatent; ++l) {
        double acc = 0.0;
        for (std::size_t i = 0; i < live_rows.size(); ++i) {
          const double p = std::exp(scores[i] - mx) / den;
          acc +=
              p *
              __half2float(
                  cache[static_cast<std::size_t>(live_rows[i]) * hy::kMlaRow +
                        l]);
        }
        out[l] = static_cast<float>(acc);
      }
    }
  }
}

bool RunAttend(bool window, std::uint32_t heads, std::uint32_t start,
               std::uint32_t tokens, bool lists, std::uint32_t seed,
               double tol) {
  if (!window && !lists && start + tokens > 2048) {
    return true;
  }
  const std::uint32_t cache_rows =
      window ? start + tokens : (lists ? start + tokens : start + tokens);
  std::vector<float> cache_f = MakeValues(
      static_cast<std::size_t>(cache_rows) * hy::kMlaRow, seed, 0.5f);
  std::vector<__half> cache(cache_f.size());
  for (std::size_t i = 0; i < cache_f.size(); ++i) {
    cache[i] = __float2half_rn(cache_f[i]);
  }
  const std::vector<float> query = MakeValues(
      static_cast<std::size_t>(tokens) * heads * hy::kMlaRow, seed + 1, 0.5f);
  const std::vector<float> sinks = MakeValues(heads, seed + 2, 0.5f);
  std::vector<std::int32_t> index;
  std::vector<std::int32_t> counts;
  if (lists) {
    index.assign(static_cast<std::size_t>(tokens) * hy::kMlaListWidth, -1);
    counts.resize(tokens);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      const std::uint32_t n = std::min(32u, start + t + 1);
      counts[t] = static_cast<std::int32_t>(n);
      for (std::uint32_t i = 0; i < n; ++i) {
        index[t * hy::kMlaListWidth + i] = static_cast<std::int32_t>(i);
      }
    }
  }
  std::vector<float> ref;
  HostAttend(query, cache, sinks, heads, start, tokens, window,
             lists ? &index : nullptr, lists ? &counts : nullptr, &ref);
  HipBuffer<float> dq(query.size());
  HipBuffer<__half> dc(cache.size());
  HipBuffer<float> ds(sinks.size());
  HipBuffer<float> dl(ref.size());
  HipBuffer<std::int32_t> di(lists ? index.size() : 1);
  HipBuffer<std::int32_t> dn(lists ? counts.size() : 1);
  CheckHip(hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
           "c");
  CheckHip(hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
           "s");
  if (lists) {
    CheckHip(
        hipMemcpy(di.get(), index.data(), di.bytes(), hipMemcpyHostToDevice),
        "i");
    CheckHip(
        hipMemcpy(dn.get(), counts.data(), dn.bytes(), hipMemcpyHostToDevice),
        "n");
  }
  const bool ok = window
                      ? hy::MlaAttendWindow(dq.get(), dc.get(), ds.get(), heads,
                                            start, tokens, dl.get(), nullptr)
                      : hy::MlaAttendRows(dq.get(), dc.get(), ds.get(), heads,
                                          lists ? di.get() : nullptr,
                                          lists ? dn.get() : nullptr, start,
                                          tokens, dl.get(), nullptr);
  if (!ok) {
    std::printf("attend launch failed window=%d tokens=%u start=%u\n",
                window ? 1 : 0, tokens, start);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync attend");
  std::vector<float> got(ref.size());
  CheckHip(hipMemcpy(got.data(), dl.get(), dl.bytes(), hipMemcpyDeviceToHost),
           "read lat");
  const double err = MaxRelativeError(got, ref);
  std::printf(
      "attend window=%d lists=%d heads=%u start=%u tokens=%u rel %.3e\n",
      window ? 1 : 0, lists ? 1 : 0, heads, start, tokens, err);
  return FiniteNonZero(ref) && err <= tol;
}

bool FiniteOnly(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) {
      return false;
    }
  }
  return true;
}

bool RunAttendCustom(bool window, std::uint32_t heads, std::uint32_t start,
                     std::uint32_t tokens, bool lists, std::uint32_t seed,
                     double tol, float qscale, float cscale, float sink_value,
                     bool force_sink, std::uint32_t list_count, bool holes,
                     bool check_ref) {
  if (!window && !lists && start + tokens > 2048) {
    return true;
  }
  const std::uint32_t cache_rows =
      lists ? std::max(start + tokens, list_count == 0 ? 1u : list_count)
            : start + tokens;
  std::vector<float> cache_f = MakeValues(
      static_cast<std::size_t>(cache_rows) * hy::kMlaRow, seed, cscale);
  std::vector<__half> cache(cache_f.size());
  for (std::size_t i = 0; i < cache_f.size(); ++i) {
    cache[i] = __float2half_rn(cache_f[i]);
  }
  const std::vector<float> query = MakeValues(
      static_cast<std::size_t>(tokens) * heads * hy::kMlaRow, seed + 1, qscale);
  std::vector<float> sinks = MakeValues(heads, seed + 2, 0.5f);
  if (force_sink) {
    for (float& s : sinks) {
      s = sink_value;
    }
  }
  std::vector<std::int32_t> index;
  std::vector<std::int32_t> counts;
  if (lists) {
    index.assign(static_cast<std::size_t>(tokens) * hy::kMlaListWidth, -1);
    counts.resize(tokens);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      const std::uint32_t n =
          list_count == 0 ? std::min(32u, start + t + 1) : list_count;
      counts[t] = static_cast<std::int32_t>(n);
      for (std::uint32_t i = 0; i < n; ++i) {
        if (holes && (i % 5u) == 2u) {
          index[t * hy::kMlaListWidth + i] = -1;
        } else {
          index[t * hy::kMlaListWidth + i] =
              static_cast<std::int32_t>(i % cache_rows);
        }
      }
    }
  }
  std::vector<float> ref;
  HostAttend(query, cache, sinks, heads, start, tokens, window,
             lists ? &index : nullptr, lists ? &counts : nullptr, &ref);
  HipBuffer<float> dq(query.size());
  HipBuffer<__half> dc(cache.size());
  HipBuffer<float> ds(sinks.size());
  HipBuffer<float> dl(ref.size());
  HipBuffer<std::int32_t> di(lists ? index.size() : 1);
  HipBuffer<std::int32_t> dn(lists ? counts.size() : 1);
  CheckHip(hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
           "c");
  CheckHip(hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
           "s");
  if (lists) {
    CheckHip(
        hipMemcpy(di.get(), index.data(), di.bytes(), hipMemcpyHostToDevice),
        "i");
    CheckHip(
        hipMemcpy(dn.get(), counts.data(), dn.bytes(), hipMemcpyHostToDevice),
        "n");
  }
  const bool ok = window
                      ? hy::MlaAttendWindow(dq.get(), dc.get(), ds.get(), heads,
                                            start, tokens, dl.get(), nullptr)
                      : hy::MlaAttendRows(dq.get(), dc.get(), ds.get(), heads,
                                          lists ? di.get() : nullptr,
                                          lists ? dn.get() : nullptr, start,
                                          tokens, dl.get(), nullptr);
  if (!ok) {
    std::printf("attend launch failed window=%d tokens=%u start=%u\n",
                window ? 1 : 0, tokens, start);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync attend");
  std::vector<float> got(ref.size());
  CheckHip(hipMemcpy(got.data(), dl.get(), dl.bytes(), hipMemcpyDeviceToHost),
           "read lat");
  if (!FiniteOnly(got)) {
    std::printf("attend window=%d lists=%d start=%u tokens=%u nonfinite\n",
                window ? 1 : 0, lists ? 1 : 0, start, tokens);
    return false;
  }
  if (!check_ref) {
    std::printf(
        "attend window=%d lists=%d heads=%u start=%u tokens=%u finite\n",
        window ? 1 : 0, lists ? 1 : 0, heads, start, tokens);
    return true;
  }
  const double err = MaxRelativeError(got, ref);
  std::printf(
      "attend window=%d lists=%d heads=%u start=%u tokens=%u rel %.3e\n",
      window ? 1 : 0, lists ? 1 : 0, heads, start, tokens, err);
  if (force_sink) {
    double peak = 0.0;
    for (float v : got) {
      peak = std::max(peak, std::fabs(static_cast<double>(v)));
    }
    std::printf("sink peak %.3e\n", peak);
    return FiniteOnly(ref) && peak <= 1e-3;
  }
  return FiniteNonZero(ref) && err <= tol;
}

bool BitExact(bool window, std::uint32_t heads, std::uint32_t start,
              std::uint32_t tokens, std::uint32_t seed) {
  const std::uint32_t cache_rows = start + tokens;
  std::vector<float> cache_f = MakeValues(
      static_cast<std::size_t>(cache_rows) * hy::kMlaRow, seed, 0.5f);
  std::vector<__half> cache(cache_f.size());
  for (std::size_t i = 0; i < cache_f.size(); ++i) {
    cache[i] = __float2half_rn(cache_f[i]);
  }
  const std::vector<float> query = MakeValues(
      static_cast<std::size_t>(tokens) * heads * hy::kMlaRow, seed + 1, 0.5f);
  const std::vector<float> sinks = MakeValues(heads, seed + 2, 0.5f);
  HipBuffer<float> dq(query.size());
  HipBuffer<__half> dc(cache.size());
  HipBuffer<float> ds(sinks.size());
  HipBuffer<float> dbatch(static_cast<std::size_t>(tokens) * heads *
                          hy::kMlaLatent);
  HipBuffer<float> done(static_cast<std::size_t>(heads) * hy::kMlaLatent);
  CheckHip(hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
           "c");
  CheckHip(hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
           "s");
  const bool batch_ok =
      window ? hy::MlaAttendWindow(dq.get(), dc.get(), ds.get(), heads, start,
                                   tokens, dbatch.get(), nullptr)
             : hy::MlaAttendRows(dq.get(), dc.get(), ds.get(), heads, nullptr,
                                 nullptr, start, tokens, dbatch.get(), nullptr);
  if (!batch_ok) {
    return false;
  }
  std::vector<float> batch(static_cast<std::size_t>(tokens) * heads *
                           hy::kMlaLatent);
  CheckHip(hipDeviceSynchronize(), "sync batch");
  CheckHip(hipMemcpy(batch.data(), dbatch.get(), dbatch.bytes(),
                     hipMemcpyDeviceToHost),
           "read batch");
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const float* q1 =
        dq.get() + static_cast<std::size_t>(t) * heads * hy::kMlaRow;
    const bool one_ok =
        window ? hy::MlaAttendWindow(q1, dc.get(), ds.get(), heads, start + t,
                                     1, done.get(), nullptr)
               : hy::MlaAttendRows(q1, dc.get(), ds.get(), heads, nullptr,
                                   nullptr, start + t, 1, done.get(), nullptr);
    if (!one_ok) {
      return false;
    }
    CheckHip(hipDeviceSynchronize(), "sync one");
    std::vector<float> one(static_cast<std::size_t>(heads) * hy::kMlaLatent);
    CheckHip(
        hipMemcpy(one.data(), done.get(), done.bytes(), hipMemcpyDeviceToHost),
        "read one");
    if (std::memcmp(
            one.data(),
            batch.data() + static_cast<std::size_t>(t) * heads * hy::kMlaLatent,
            one.size() * sizeof(float)) != 0) {
      std::printf("bitexact window=%d tokens=%u t=%u mismatch\n",
                  window ? 1 : 0, tokens, t);
      return false;
    }
  }
  std::printf("bitexact window=%d heads=%u start=%u tokens=%u ok\n",
              window ? 1 : 0, heads, start, tokens);
  return true;
}

}  // namespace

int main() {
  bool ok = true;
  const std::uint32_t tokens_list[] = {1, 3, 8, 16, 17, 100};
  const std::uint32_t starts[] = {0, 5, 511, 512, 700, 2040};
  ok = TestCache(3, false, 11) && ok;
  ok = TestCache(4, true, 12) && ok;
  ok = TestQueryValue(core::GgmlType::kQ8_0, 32, 3, true, 21) && ok;
  // One token, a full tile of sixteen, one more, and past a tile of 128.
  ok = TestQueryValue(core::GgmlType::kQ8_0, 64, 1, true, 24) && ok;
  ok = TestQueryValue(core::GgmlType::kQ8_0, 32, 16, true, 25) && ok;
  ok = TestQueryValue(core::GgmlType::kQ8_0, 64, 17, true, 26) && ok;
  ok = TestQueryValue(core::GgmlType::kQ8_0, 32, 130, true, 27) && ok;
  ok = TestQueryValue(core::GgmlType::kQ4_0_ROCMFP4, 64, 3, false, 22) && ok;
  ok =
      TestQueryValue(core::GgmlType::kQ4_0_ROCMFP4_FAST, 32, 1, true, 23) && ok;
  if (hy::MlaQueryRows(core::GgmlType::kF32, nullptr, nullptr, nullptr, 1.0f,
                       32, nullptr, 1, nullptr)) {
    std::printf("other type was accepted\n");
    ok = false;
  }
  for (std::uint32_t tokens : tokens_list) {
    const std::uint32_t start = starts[tokens % 6];
    const double wtol = tokens >= 9 ? kPromptTol : kHalfTol;
    ok =
        RunAttend(true, 64, start, tokens, false, 100 + tokens + start, wtol) &&
        ok;
    if (start + tokens <= 2048) {
      ok = RunAttend(false, 32, start, tokens, false, 200 + tokens + start,
                     wtol) &&
           ok;
    }
    ok =
        RunAttend(false, 32, start, tokens, true, 300 + tokens + start, wtol) &&
        ok;
  }
  for (std::uint32_t start : starts) {
    const std::uint32_t tokens = (start == 2040) ? 8u : 3u;
    ok = RunAttend(true, 64, start, tokens, false, 400 + start, kHalfTol) && ok;
    if (start + tokens <= 2048) {
      ok = RunAttend(false, 32, start, tokens, false, 500 + start, kHalfTol) &&
           ok;
    }
    ok = RunAttend(false, 32, start, tokens, true, 600 + start, kHalfTol) && ok;
  }
  for (std::uint32_t n = 2; n <= 8; ++n) {
    ok = BitExact(true, 64, 20, n, 40 + n) && ok;
    ok = BitExact(false, 32, 20, n, 50 + n) && ok;
  }
  const std::uint32_t win_starts[] = {0, 1, 500, 511, 512, 5000};
  const std::uint32_t win_tokens[] = {1, 8, 9, 17, 300};
  for (std::uint32_t start : win_starts) {
    for (std::uint32_t tokens : win_tokens) {
      ok = RunAttend(true, 64, start, tokens, false, 700 + start + tokens,
                     kPromptTol) &&
           ok;
    }
  }
  const std::uint32_t list_counts[] = {1, 4, 511, 512, 513, 2047, 2048};
  for (std::uint32_t n : list_counts) {
    ok = RunAttendCustom(false, 32, 0, 1, true, 800 + n, kPromptTol, 0.5f, 0.5f,
                         0.0f, false, n, false, true) &&
         ok;
    ok = RunAttendCustom(false, 32, 0, 9, true, 900 + n, kPromptTol, 0.5f, 0.5f,
                         0.0f, false, n, false, true) &&
         ok;
  }
  ok = RunAttendCustom(false, 32, 0, 4, true, 1001, kPromptTol, 0.5f, 0.5f,
                       0.0f, false, 16, true, true) &&
       ok;
  ok = RunAttendCustom(true, 64, 20, 3, false, 1002, kPromptTol, 0.5f, 0.5f,
                       80.0f, true, 0, false, true) &&
       ok;
  ok = RunAttendCustom(false, 32, 10, 3, true, 1003, kPromptTol, 0.5f, 0.5f,
                       80.0f, true, 32, false, true) &&
       ok;
  ok = RunAttendCustom(true, 64, 20, 3, false, 1004, kPromptTol, 3.0f, 3.0f,
                       0.0f, false, 0, false, false) &&
       ok;
  ok = RunAttendCustom(false, 32, 0, 3, true, 1005, kPromptTol, 3.0f, 3.0f,
                       0.0f, false, 64, false, false) &&
       ok;
  std::printf("mla test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
