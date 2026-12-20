// DSA kernels against host formulas with double accumulators: the KV append,
// causal multi-query attention over an f16 cache (decode and a small prefill
// batch), the indexer key LayerNorm, and the indexer top-k at a 3,000-token
// context with the attention run over that list.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/dsa.hpp"

namespace nc = superroc::models::nemochonk::rocm;
namespace {

constexpr float kAttnTolerance = 2e-2f;  // f16 cache path (CONTRACT §8)
constexpr float kKeyTolerance = 2e-2f;   // f16 key cache
constexpr double kLnEps = 1e-6;          // CONTRACT §1 layer_norm_epsilon

/// Progress to stderr, which is unbuffered: a launch that never returns is
/// then visible even when stdout is a pipe.
void Stage(const char* what) { std::fprintf(stderr, "  stage: %s\n", what); }

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

template <typename T>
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
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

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

/// A representable f16 in [-1, 1): exponent field 12..15.
std::uint16_t RandomHalf(std::uint32_t* state) {
  const std::uint32_t r = NextRandom(state);
  const std::uint32_t sign = (r & 1U) << 15;
  const std::uint32_t exponent = 12U + ((r >> 1) & 3U);
  const std::uint32_t mantissa = (r >> 8) & 0x3FFU;
  return static_cast<std::uint16_t>(sign | (exponent << 10) | mantissa);
}

double HalfToDouble(std::uint16_t h) {
  const int sign = (h >> 15) & 1;
  const int exponent = (h >> 10) & 0x1F;
  const int mantissa = h & 0x3FF;
  double value = 0.0;
  if (exponent == 0) {
    value = std::ldexp(static_cast<double>(mantissa), -24);
  } else if (exponent == 31) {
    value = mantissa == 0 ? std::numeric_limits<double>::infinity()
                          : std::numeric_limits<double>::quiet_NaN();
  } else {
    value = std::ldexp(static_cast<double>(1024 + mantissa), exponent - 25);
  }
  return sign != 0 ? -value : value;
}

std::vector<double> Decode(const std::vector<std::uint16_t>& bits) {
  std::vector<double> values(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) {
    values[i] = HalfToDouble(bits[i]);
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
    worst = std::max(worst, error / scale);
  }
  return worst;
}

std::vector<float> CpuAttention(const std::vector<float>& q,
                                const std::vector<double>& k_cache,
                                const std::vector<double>& v_cache,
                                std::uint32_t tokens,
                                std::uint32_t start_pos,
                                const std::vector<std::int32_t>* list,
                                std::uint32_t stride) {
  constexpr std::uint32_t kDim = nc::kDsaHeadDim;
  std::vector<float> out(static_cast<std::size_t>(tokens) * nc::kDsaHeads *
                         kDim);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::uint32_t pos = start_pos + t;
    std::uint32_t n = pos + 1;
    const std::int32_t* row = nullptr;
    if (list != nullptr) {
      row = list->data() + static_cast<std::size_t>(t) * stride;
      n = stride;
    }
    for (std::uint32_t h = 0; h < nc::kDsaHeads; ++h) {
      const float* qrow =
          q.data() + (static_cast<std::size_t>(t) * nc::kDsaHeads + h) * kDim;
      double best = -std::numeric_limits<double>::infinity();
      std::vector<double> scores(n, -std::numeric_limits<double>::infinity());
      for (std::uint32_t c = 0; c < n; ++c) {
        const std::int32_t j = row != nullptr ? row[c] : static_cast<std::int32_t>(c);
        if (j < 0 || static_cast<std::uint32_t>(j) > pos) {
          continue;
        }
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          dot += static_cast<double>(qrow[d]) *
                 k_cache[static_cast<std::size_t>(j) * kDim + d];
        }
        scores[c] = dot / 16.0;
        best = std::max(best, scores[c]);
      }
      std::vector<double> weights(n, 0.0);
      double sum = 0.0;
      for (std::uint32_t c = 0; c < n; ++c) {
        if (scores[c] == -std::numeric_limits<double>::infinity()) {
          continue;
        }
        weights[c] = std::exp(scores[c] - best);
        sum += weights[c];
      }
      std::vector<double> acc(kDim, 0.0);
      if (sum > 0.0) {
        for (std::uint32_t c = 0; c < n; ++c) {
          if (weights[c] == 0.0) {
            continue;
          }
          const std::int32_t j = row != nullptr ? row[c] : static_cast<std::int32_t>(c);
          const std::size_t base = static_cast<std::size_t>(j) * kDim;
          for (std::uint32_t d = 0; d < kDim; ++d) {
            acc[d] += weights[c] * v_cache[base + d];
          }
        }
      }
      float* out_row =
          out.data() + (static_cast<std::size_t>(t) * nc::kDsaHeads + h) * kDim;
      for (std::uint32_t d = 0; d < kDim; ++d) {
        out_row[d] = sum > 0.0 ? static_cast<float>(acc[d] / sum) : 0.0f;
      }
    }
  }
  return out;
}

/// One block of the whole pipeline: random f16 cache rows for the positions
/// before the batch, the kernel's append for the batch, then attention.
bool RunAttentionCase(std::uint32_t context, std::uint32_t tokens,
                      std::uint32_t start_pos, std::uint32_t seed) {
  constexpr std::uint32_t kDim = nc::kDsaHeadDim;
  std::uint32_t state = seed;
  std::vector<std::uint16_t> k_host(static_cast<std::size_t>(context) * kDim);
  std::vector<std::uint16_t> v_host(static_cast<std::size_t>(context) * kDim);
  for (std::uint32_t j = 0; j < start_pos; ++j) {
    for (std::uint32_t d = 0; d < kDim; ++d) {
      k_host[static_cast<std::size_t>(j) * kDim + d] = RandomHalf(&state);
      v_host[static_cast<std::size_t>(j) * kDim + d] = RandomHalf(&state);
    }
  }
  const std::vector<float> k_new =
      MakeValues(static_cast<std::size_t>(tokens) * kDim, seed + 1, 1.0f);
  const std::vector<float> v_new =
      MakeValues(static_cast<std::size_t>(tokens) * kDim, seed + 2, 1.0f);
  const std::vector<float> q = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kDsaHeads * kDim, seed + 3, 1.0f);

  HipBuffer<std::uint16_t> dk(k_host.size());
  HipBuffer<std::uint16_t> dv(v_host.size());
  HipBuffer<float> dk_new(k_new.size());
  HipBuffer<float> dv_new(v_new.size());
  HipBuffer<float> dq(q.size());
  HipBuffer<float> dout(q.size());
  CheckHip(hipMemcpy(dk.get(), k_host.data(), dk.bytes(),
                     hipMemcpyHostToDevice),
           "copy k cache");
  CheckHip(hipMemcpy(dv.get(), v_host.data(), dv.bytes(),
                     hipMemcpyHostToDevice),
           "copy v cache");
  CheckHip(hipMemcpy(dk_new.get(), k_new.data(), dk_new.bytes(),
                     hipMemcpyHostToDevice),
           "copy k new");
  CheckHip(hipMemcpy(dv_new.get(), v_new.data(), dv_new.bytes(),
                     hipMemcpyHostToDevice),
           "copy v new");
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "copy q");

  Stage("attention: kv append");
  const bool appended = nc::DsaKvAppend(
      dk_new.get(), dv_new.get(), reinterpret_cast<__half*>(dk.get()),
      reinterpret_cast<__half*>(dv.get()), tokens, start_pos, nullptr);
  Stage("attention: attention launch");
  const bool attended = nc::DsaAttention(
      dq.get(), reinterpret_cast<const __half*>(dk.get()),
      reinterpret_cast<const __half*>(dv.get()), dout.get(), tokens, start_pos,
      context, nullptr, nullptr, 0, nullptr);
  Stage("attention: sync");
  CheckHip(hipDeviceSynchronize(), "sync");
  Stage("attention: host compare");
  CheckHip(hipMemcpy(k_host.data(), dk.get(), dk.bytes(),
                     hipMemcpyDeviceToHost),
           "read k cache");
  CheckHip(hipMemcpy(v_host.data(), dv.get(), dv.bytes(),
                     hipMemcpyDeviceToHost),
           "read v cache");
  std::vector<float> gpu(q.size());
  CheckHip(hipMemcpy(gpu.data(), dout.get(), dout.bytes(),
                     hipMemcpyDeviceToHost),
           "read out");

  const std::vector<float> cpu =
      CpuAttention(q, Decode(k_host), Decode(v_host), tokens, start_pos,
                   nullptr, 0);
  const double error = MaxRelativeError(gpu, cpu);
  if (error > kAttnTolerance && tokens == 1) {
    for (std::uint32_t h = 0; h < nc::kDsaHeads; ++h) {
      std::printf("  head %u: gpu %.6e cpu %.6e out %.6e\n", h, gpu[h * kDim],
                  cpu[h * kDim], gpu[0] * 0.0f);
    }
  }
  std::printf("dsa attention context=%u tokens=%u start=%u rel %.3e\n", context,
              tokens, start_pos, error);
  if (tokens > 1 && tokens <= 8) {
    const auto stride = nc::kDsaHeads * kDim;
    for (unsigned t = 0; t < tokens; ++t) {
      if (!nc::DsaAttention(dq.get() + stride * t,
              reinterpret_cast<const __half*>(dk.get()),
              reinterpret_cast<const __half*>(dv.get()), dout.get() + stride * t,
              1, start_pos + t, context, nullptr, nullptr, 0, nullptr)) return false;
    }
    std::vector<float> serial(q.size());
    CheckHip(hipMemcpy(serial.data(), dout.get(), dout.bytes(),
                      hipMemcpyDeviceToHost), "serial attention");
    if (gpu != serial) return false;
  }
  return appended && attended && error <= kAttnTolerance;
}

/// Indexer at a 3,000-token context: the key cache, the top-k list and the
/// attention over that list.
bool RunIndexerCase(std::uint32_t context, std::uint32_t tokens,
                    std::uint32_t start_pos, std::uint32_t seed) {
  constexpr std::uint32_t kIdim = nc::kDsaIndexerDim;
  std::uint32_t state = seed;
  const std::vector<float> k_proj =
      MakeValues(static_cast<std::size_t>(context) * kIdim, seed + 1, 1.0f);
  const std::vector<float> norm_w = MakeValues(kIdim, seed + 2, 1.0f);
  const std::vector<float> norm_b = MakeValues(kIdim, seed + 3, 1.0f);
  const std::vector<float> q_index = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kDsaIndexerHeads * kIdim,
      seed + 4, 1.0f);
  const std::vector<float> q_weights =
      MakeValues(static_cast<std::size_t>(tokens) * nc::kDsaIndexerHeads,
                 seed + 5, 1.0f);

  HipBuffer<float> dproj(k_proj.size());
  HipBuffer<float> dnw(norm_w.size());
  HipBuffer<float> dnb(norm_b.size());
  HipBuffer<std::uint16_t> dkey(static_cast<std::size_t>(context) * kIdim);
  HipBuffer<float> dq(q_index.size());
  HipBuffer<float> dw(q_weights.size());
  HipBuffer<std::int32_t> dids(
      static_cast<std::size_t>(tokens) * nc::kDsaTopK);
  HipBuffer<std::int32_t> dcount(tokens);
  CheckHip(hipMemcpy(dproj.get(), k_proj.data(), dproj.bytes(),
                     hipMemcpyHostToDevice),
           "copy k_proj");
  CheckHip(hipMemcpy(dnw.get(), norm_w.data(), dnw.bytes(),
                     hipMemcpyHostToDevice),
           "copy norm w");
  CheckHip(hipMemcpy(dnb.get(), norm_b.data(), dnb.bytes(),
                     hipMemcpyHostToDevice),
           "copy norm b");
  CheckHip(hipMemcpy(dq.get(), q_index.data(), dq.bytes(),
                     hipMemcpyHostToDevice),
           "copy q index");
  CheckHip(hipMemcpy(dw.get(), q_weights.data(), dw.bytes(),
                     hipMemcpyHostToDevice),
           "copy q weights");

  Stage("indexer: key layer norm");
  const bool keyed = nc::DsaIndexerKey(
      dproj.get(), dnw.get(), dnb.get(),
      reinterpret_cast<__half*>(dkey.get()), context, 0,
      static_cast<float>(kLnEps), nullptr);
  Stage("indexer: top-k launch");
  const bool topk = nc::DsaIndexerTopK(
      dq.get(), dw.get(), reinterpret_cast<const __half*>(dkey.get()), tokens,
      start_pos, context, dids.get(), dcount.get(), nullptr);
  Stage("indexer: sync");
  CheckHip(hipDeviceSynchronize(), "sync");
  Stage("indexer: host compare");

  std::vector<std::uint16_t> key_host(static_cast<std::size_t>(context) * kIdim);
  CheckHip(hipMemcpy(key_host.data(), dkey.get(), dkey.bytes(),
                     hipMemcpyDeviceToHost),
           "read key cache");
  std::vector<std::int32_t> ids(
      static_cast<std::size_t>(tokens) * nc::kDsaTopK);
  std::vector<std::int32_t> counts(tokens);
  CheckHip(hipMemcpy(ids.data(), dids.get(), dids.bytes(),
                     hipMemcpyDeviceToHost),
           "read ids");
  CheckHip(hipMemcpy(counts.data(), dcount.get(), dcount.bytes(),
                     hipMemcpyDeviceToHost),
           "read counts");

  // Key cache against the LayerNorm formula.
  std::vector<float> key_got(key_host.size());
  std::vector<float> key_ref(key_host.size());
  for (std::uint32_t t = 0; t < context; ++t) {
    const float* row = k_proj.data() + static_cast<std::size_t>(t) * kIdim;
    double mean = 0.0;
    for (std::uint32_t d = 0; d < kIdim; ++d) {
      mean += row[d];
    }
    mean /= kIdim;
    double var = 0.0;
    for (std::uint32_t d = 0; d < kIdim; ++d) {
      const double dev = row[d] - mean;
      var += dev * dev;
    }
    var /= kIdim;
    const double inv = 1.0 / std::sqrt(var + kLnEps);
    for (std::uint32_t d = 0; d < kIdim; ++d) {
      const std::size_t at = static_cast<std::size_t>(t) * kIdim + d;
      key_got[at] = static_cast<float>(HalfToDouble(key_host[at]));
      key_ref[at] = static_cast<float>((row[d] - mean) * inv * norm_w[d] +
                                       norm_b[d]);
    }
  }
  const double key_error = MaxRelativeError(key_got, key_ref);

  // CPU scores from the same f16 keys.
  std::vector<double> key_values(key_host.size());
  for (std::size_t i = 0; i < key_host.size(); ++i) {
    key_values[i] = HalfToDouble(key_host[i]);
  }
  bool selection_ok = true;
  std::vector<std::int32_t> list;  // the GPU list of the last token
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::uint32_t pos = start_pos + t;
    std::vector<double> scores(pos + 1, 0.0);
    for (std::uint32_t j = 0; j <= pos; ++j) {
      double score = 0.0;
      for (std::uint32_t h = 0; h < nc::kDsaIndexerHeads; ++h) {
        const float* qh = q_index.data() +
                          (static_cast<std::size_t>(t) * nc::kDsaIndexerHeads +
                           h) *
                              kIdim;
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kIdim; ++d) {
          dot += static_cast<double>(qh[d]) *
                 key_values[static_cast<std::size_t>(j) * kIdim + d];
        }
        score += q_weights[static_cast<std::size_t>(t) *
                               nc::kDsaIndexerHeads +
                           h] *
                 std::max(0.0, dot);
      }
      scores[j] = score;
    }
    const std::uint32_t keep = std::min<std::uint32_t>(nc::kDsaTopK, pos + 1);
    std::vector<double> sorted = scores;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    const double threshold = sorted[keep - 1];
    const double spread = sorted.front() - sorted.back();
    const double tolerance = 1e-4 * spread + 1e-9;
    std::vector<std::int32_t> row_ids(
        ids.begin() + static_cast<std::size_t>(t) * nc::kDsaTopK,
        ids.begin() + static_cast<std::size_t>(t + 1) * nc::kDsaTopK);
    std::vector<std::uint8_t> kept(pos + 1, 0);
    for (std::uint32_t c = 0; c < keep; ++c) {
      const std::int32_t j = row_ids[c];
      if (j < 0 || static_cast<std::uint32_t>(j) > pos || kept[j] != 0) {
        selection_ok = false;
        continue;
      }
      kept[j] = 1;
      if (scores[j] < threshold - tolerance) {
        selection_ok = false;
      }
    }
    for (std::uint32_t j = 0; j <= pos; ++j) {
      if (scores[j] > threshold + tolerance && kept[j] == 0) {
        selection_ok = false;
      }
    }
    if (static_cast<std::uint32_t>(counts[t]) != keep) {
      selection_ok = false;
    }
    if (t + 1 == tokens) {
      list.assign(row_ids.begin(), row_ids.begin() + static_cast<std::int32_t>(keep));
    }
  }

  // Attention over the GPU's top-k list against the CPU over the same list.
  const std::vector<float> q_att = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kDsaHeads * nc::kDsaHeadDim,
      seed + 6, 1.0f);
  std::vector<std::uint16_t> k_host(static_cast<std::size_t>(context) *
                                    nc::kDsaHeadDim);
  std::vector<std::uint16_t> v_host(k_host.size());
  for (std::size_t i = 0; i < k_host.size(); ++i) {
    k_host[i] = RandomHalf(&state);
    v_host[i] = RandomHalf(&state);
  }
  HipBuffer<std::uint16_t> dk(k_host.size());
  HipBuffer<std::uint16_t> dv(v_host.size());
  HipBuffer<float> dq_att(q_att.size());
  HipBuffer<float> dout(q_att.size());
  HipBuffer<std::int32_t> dlist(list.size());
  std::vector<std::int32_t> full_ids(
      ids.begin() + static_cast<std::size_t>(tokens - 1) * nc::kDsaTopK,
      ids.end());
  CheckHip(hipMemcpy(dk.get(), k_host.data(), dk.bytes(),
                     hipMemcpyHostToDevice),
           "copy k cache");
  CheckHip(hipMemcpy(dv.get(), v_host.data(), dv.bytes(),
                     hipMemcpyHostToDevice),
           "copy v cache");
  CheckHip(hipMemcpy(dq_att.get(), q_att.data(), dq_att.bytes(),
                     hipMemcpyHostToDevice),
           "copy q");
  CheckHip(hipMemcpy(dlist.get(), full_ids.data(), dlist.bytes(),
                     hipMemcpyHostToDevice),
           "copy list");
  Stage("indexer: attention over the top-k list");
  const bool attended = nc::DsaAttention(
      dq_att.get(), reinterpret_cast<const __half*>(dk.get()),
      reinterpret_cast<const __half*>(dv.get()), dout.get(), 1, start_pos,
      context, dlist.get(), nullptr, nc::kDsaTopK, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync list attention");
  std::vector<float> gpu(q_att.size());
  CheckHip(hipMemcpy(gpu.data(), dout.get(), dout.bytes(),
                     hipMemcpyDeviceToHost),
           "read out");
  const std::vector<float> cpu =
      CpuAttention(q_att, Decode(k_host), Decode(v_host), 1, start_pos,
                   &full_ids, nc::kDsaTopK);
  const double attn_error = MaxRelativeError(gpu, cpu);

  std::printf(
      "dsa indexer context=%u tokens=%u: key rel %.3e selection %s "
      "attention rel %.3e\n",
      context, tokens, key_error, selection_ok ? "ok" : "BAD", attn_error);
  return keyed && topk && attended && key_error <= kKeyTolerance &&
         selection_ok && attn_error <= kAttnTolerance;
}

/// N1 (review A-1): the indexer packs info, counters and the 8-bit refinement
/// bins into one persistent buffer. A call with fewer tokens than the previous
/// one must not add its bins onto the previous call's info/counters: run 16
/// tokens, then 1 token at a longer position on the same 4096 context, and
/// check the second selection against the CPU top-2048.
bool RunShrinkTopKCase() {
  constexpr std::uint32_t kIdim = nc::kDsaIndexerDim;
  constexpr std::uint32_t kContext = 4096;
  constexpr std::uint32_t kFirstStart = 2048;
  constexpr std::uint32_t kFirstTokens = 16;
  constexpr std::uint32_t kSecondStart = kFirstStart + kFirstTokens;
  std::uint32_t state = 0x51ed2710u;
  const std::vector<float> k_proj =
      MakeValues(static_cast<std::size_t>(kContext) * kIdim, state + 1, 1.0f);
  const std::vector<float> norm_w = MakeValues(kIdim, state + 2, 1.0f);
  const std::vector<float> norm_b = MakeValues(kIdim, state + 3, 1.0f);
  const std::vector<float> q_first = MakeValues(
      static_cast<std::size_t>(kFirstTokens) * nc::kDsaIndexerHeads * kIdim,
      state + 4, 1.0f);
  const std::vector<float> w_first = MakeValues(
      static_cast<std::size_t>(kFirstTokens) * nc::kDsaIndexerHeads,
      state + 5, 1.0f);
  const std::vector<float> q_second = MakeValues(
      static_cast<std::size_t>(nc::kDsaIndexerHeads) * kIdim, state + 6, 1.0f);
  const std::vector<float> w_second =
      MakeValues(nc::kDsaIndexerHeads, state + 7, 1.0f);

  HipBuffer<float> dproj(k_proj.size());
  HipBuffer<float> dnw(norm_w.size());
  HipBuffer<float> dnb(norm_b.size());
  HipBuffer<std::uint16_t> dkey(
      static_cast<std::size_t>(kContext) * kIdim);
  HipBuffer<float> dq_first(q_first.size());
  HipBuffer<float> dw_first(w_first.size());
  HipBuffer<float> dq_second(q_second.size());
  HipBuffer<float> dw_second(w_second.size());
  HipBuffer<std::int32_t> dids_first(
      static_cast<std::size_t>(kFirstTokens) * nc::kDsaTopK);
  HipBuffer<std::int32_t> dcount_first(kFirstTokens);
  HipBuffer<std::int32_t> dids_second(nc::kDsaTopK);
  HipBuffer<std::int32_t> dcount_second(1);
  CheckHip(hipMemcpy(dproj.get(), k_proj.data(), dproj.bytes(),
                     hipMemcpyHostToDevice),
           "copy k_proj");
  CheckHip(hipMemcpy(dnw.get(), norm_w.data(), dnw.bytes(),
                     hipMemcpyHostToDevice),
           "copy norm w");
  CheckHip(hipMemcpy(dnb.get(), norm_b.data(), dnb.bytes(),
                     hipMemcpyHostToDevice),
           "copy norm b");
  CheckHip(hipMemcpy(dq_first.get(), q_first.data(), dq_first.bytes(),
                     hipMemcpyHostToDevice),
           "copy q first");
  CheckHip(hipMemcpy(dw_first.get(), w_first.data(), dw_first.bytes(),
                     hipMemcpyHostToDevice),
           "copy w first");
  CheckHip(hipMemcpy(dq_second.get(), q_second.data(), dq_second.bytes(),
                     hipMemcpyHostToDevice),
           "copy q second");
  CheckHip(hipMemcpy(dw_second.get(), w_second.data(), dw_second.bytes(),
                     hipMemcpyHostToDevice),
           "copy w second");

  Stage("shrink: key layer norm");
  const bool keyed = nc::DsaIndexerKey(
      dproj.get(), dnw.get(), dnb.get(),
      reinterpret_cast<__half*>(dkey.get()), kContext, 0,
      static_cast<float>(kLnEps), nullptr);
  Stage("shrink: 16-token top-k");
  const bool first = nc::DsaIndexerTopK(
      dq_first.get(), dw_first.get(),
      reinterpret_cast<const __half*>(dkey.get()), kFirstTokens, kFirstStart,
      kContext, dids_first.get(), dcount_first.get(), nullptr);
  Stage("shrink: 1-token top-k");
  const bool second = nc::DsaIndexerTopK(
      dq_second.get(), dw_second.get(),
      reinterpret_cast<const __half*>(dkey.get()), 1, kSecondStart, kContext,
      dids_second.get(), dcount_second.get(), nullptr);
  Stage("shrink: sync");
  CheckHip(hipDeviceSynchronize(), "sync shrink");

  std::vector<std::uint16_t> key_host(
      static_cast<std::size_t>(kContext) * kIdim);
  CheckHip(hipMemcpy(key_host.data(), dkey.get(), dkey.bytes(),
                     hipMemcpyDeviceToHost),
           "read key cache");
  std::vector<std::int32_t> ids(nc::kDsaTopK);
  std::int32_t count = 0;
  CheckHip(hipMemcpy(ids.data(), dids_second.get(), dids_second.bytes(),
                     hipMemcpyDeviceToHost),
           "read ids");
  CheckHip(hipMemcpy(&count, dcount_second.get(), dcount_second.bytes(),
                     hipMemcpyDeviceToHost),
           "read count");

  std::vector<double> key_values(key_host.size());
  for (std::size_t i = 0; i < key_host.size(); ++i) {
    key_values[i] = HalfToDouble(key_host[i]);
  }
  const std::uint32_t pos = kSecondStart;
  std::vector<double> scores(pos + 1, 0.0);
  for (std::uint32_t j = 0; j <= pos; ++j) {
    double score = 0.0;
    for (std::uint32_t h = 0; h < nc::kDsaIndexerHeads; ++h) {
      const float* qh =
          q_second.data() + static_cast<std::size_t>(h) * kIdim;
      double dot = 0.0;
      for (std::uint32_t d = 0; d < kIdim; ++d) {
        dot += static_cast<double>(qh[d]) *
               key_values[static_cast<std::size_t>(j) * kIdim + d];
      }
      score += static_cast<double>(w_second[h]) * std::max(0.0, dot);
    }
    scores[j] = score;
  }
  const std::uint32_t keep = std::min<std::uint32_t>(nc::kDsaTopK, pos + 1);
  std::vector<double> sorted = scores;
  std::sort(sorted.begin(), sorted.end(), std::greater<double>());
  const double threshold = sorted[keep - 1];
  const double spread = sorted.front() - sorted.back();
  const double tolerance = 1e-4 * spread + 1e-9;
  bool selection_ok = static_cast<std::uint32_t>(count) == keep;
  std::vector<std::uint8_t> kept(pos + 1, 0);
  for (std::uint32_t c = 0; c < keep; ++c) {
    const std::int32_t j = ids[c];
    if (j < 0 || static_cast<std::uint32_t>(j) > pos || kept[j] != 0) {
      selection_ok = false;
      continue;
    }
    kept[j] = 1;
    if (scores[j] < threshold - tolerance) {
      selection_ok = false;
    }
  }
  for (std::uint32_t j = 0; j <= pos; ++j) {
    if (scores[j] > threshold + tolerance && kept[j] == 0) {
      selection_ok = false;
    }
  }
  std::printf(
      "dsa indexer shrink context=%u tokens=%u+%u: count %d selection %s\n",
      kContext, kFirstTokens, 1, count, selection_ok ? "ok" : "BAD");
  return keyed && first && second && selection_ok;
}

/// N3 (review A-7): an all-invalid four-key batch while the running max is
/// -inf must not poison the split softmax with exp(-inf - -inf). One token at
/// position 10 over a key list whose first four entries are -1: the output
/// must be finite and equal the CPU attention over keys 0..3.
bool RunInvalidListAttentionCase() {
  constexpr std::uint32_t kDim = nc::kDsaHeadDim;
  constexpr std::uint32_t kContext = 11;
  constexpr std::uint32_t kStart = 10;
  constexpr std::uint32_t kStride = 8;
  std::uint32_t state = 0x51ed2711u;
  std::vector<std::uint16_t> k_host(
      static_cast<std::size_t>(kContext) * kDim);
  std::vector<std::uint16_t> v_host(k_host.size());
  for (std::size_t i = 0; i < k_host.size(); ++i) {
    k_host[i] = RandomHalf(&state);
    v_host[i] = RandomHalf(&state);
  }
  const std::vector<float> q = MakeValues(
      static_cast<std::size_t>(nc::kDsaHeads) * kDim, state + 1, 1.0f);
  const std::vector<std::int32_t> list = {-1, -1, -1, -1, 0, 1, 2, 3};
  HipBuffer<std::uint16_t> dk(k_host.size());
  HipBuffer<std::uint16_t> dv(v_host.size());
  HipBuffer<float> dq(q.size());
  HipBuffer<float> dout(q.size());
  HipBuffer<std::int32_t> dlist(list.size());
  CheckHip(hipMemcpy(dk.get(), k_host.data(), dk.bytes(),
                     hipMemcpyHostToDevice),
           "copy k cache");
  CheckHip(hipMemcpy(dv.get(), v_host.data(), dv.bytes(),
                     hipMemcpyHostToDevice),
           "copy v cache");
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "copy q");
  CheckHip(hipMemcpy(dlist.get(), list.data(), dlist.bytes(),
                     hipMemcpyHostToDevice),
           "copy list");
  Stage("invalid list: attention launch");
  const bool attended = nc::DsaAttention(
      dq.get(), reinterpret_cast<const __half*>(dk.get()),
      reinterpret_cast<const __half*>(dv.get()), dout.get(), 1, kStart,
      kContext, dlist.get(), nullptr, kStride, nullptr);
  Stage("invalid list: sync");
  CheckHip(hipDeviceSynchronize(), "sync invalid list");
  std::vector<float> gpu(q.size());
  CheckHip(hipMemcpy(gpu.data(), dout.get(), dout.bytes(),
                     hipMemcpyDeviceToHost),
           "read out");
  bool finite = true;
  for (const float value : gpu) {
    if (!std::isfinite(value)) {
      finite = false;
    }
  }
  const std::vector<float> cpu =
      CpuAttention(q, Decode(k_host), Decode(v_host), 1, kStart, &list,
                   kStride);
  const double error = finite ? MaxRelativeError(gpu, cpu) : 0.0;
  std::printf(
      "dsa attention invalid-list context=%u keys {0..3}: finite %s rel %.3e\n",
      kContext, finite ? "yes" : "NO", error);
  return attended && finite && error <= kAttnTolerance;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const char* only = argc > 1 ? argv[1] : nullptr;
  const bool all = only == nullptr;
  bool ok = true;
  if (all || std::strcmp(only, "attention") == 0) {
    ok = RunAttentionCase(100, 1, 99, 0x51ed270bu) && ok;   // decode
    ok = RunAttentionCase(1000, 1, 999, 0x51ed270eu) && ok;  // split decode
    ok = RunAttentionCase(65, 2, 63, 0x091be78a) && ok;
    ok = RunAttentionCase(132, 8, 124, 0x581b12ff) && ok;
    ok = RunAttentionCase(100, 10, 90, 0x51ed270cu) && ok;  // prefill batch
    // N3: an all-invalid four-key batch must not poison the softmax.
    ok = RunInvalidListAttentionCase() && ok;
  }
  if (all || std::strcmp(only, "indexer") == 0) {
    ok = RunIndexerCase(3000, 1, 2999, 0x51ed270du) && ok;  // top-k path
    ok = RunIndexerCase(8192, 1, 8191, 0x51ed270fu) && ok;  // long score row
    // N1: a 1-token call after a 16-token call must not read stale counters.
    ok = RunShrinkTopKCase() && ok;
    // The indexer refuses a context at or below the top-k width.
    ok = !nc::DsaIndexerTopK(nullptr, nullptr, nullptr, 1, 0, 16, nullptr,
                            nullptr, nullptr) &&
         ok;
  }
  std::printf("dsa kernels: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
