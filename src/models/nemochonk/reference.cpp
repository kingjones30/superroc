#include "src/models/nemochonk/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"

namespace superroc::models::nemochonk {
namespace {

using core::GgmlType;

/// The artifact's clamped squared ReLU limit: the conversion recipe fixes it,
/// no GGUF key carries it (CONTRACT section 5 gives the unclamped form).
constexpr float kReluClamp = 16.0F;

/// The delta rule's L2 norm epsilon (the graph passes 1e-6 to it).
constexpr float kL2Eps = 1e-6F;

/// The smallest normal half; the routing weights' sum is clamped below at it
/// before the division, as the reference engine does.
constexpr float kMinNormalHalf = 6.103515625e-5F;

const float* VectorData(const VectorRef& v) {
  return static_cast<const float*>(v.tensor.data);
}

float Silu(float x) {
  return x / (1.0F + std::exp(-x));
}

float Sigmoid(float x) {
  return 1.0F / (1.0F + std::exp(-x));
}

float Softplus(float x) {
  return x > 20.0F ? x : std::log1p(std::exp(x));
}

/// relu(limit * tanh(x / limit))^2, the graph's clamped squared ReLU.
float ClampedSquaredRelu(float x) {
  const float clamped = std::max(0.0F, kReluClamp * std::tanh(x / kReluClamp));
  return clamped * clamped;
}

/// y = x * rsqrt(mean(x^2) + eps) * w (w may be null). The square sum is
/// taken in double, the mean rounded to f32, then the two f32 multiplies.
void RmsNorm(const float* x, const float* w, std::size_t n, float eps,
             float* y) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum += static_cast<double>(x[i]) * x[i];
  }
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  const float scale = 1.0F / std::sqrt(mean + eps);
  for (std::size_t i = 0; i < n; ++i) {
    y[i] = x[i] * scale;
  }
  if (w != nullptr) {
    for (std::size_t i = 0; i < n; ++i) {
      y[i] = y[i] * w[i];
    }
  }
}

/// y = ((x - mean) * rsqrt(var + eps)) * w + b, the indexer's LayerNorm.
void LayerNorm(const float* x, const float* w, const float* b, std::size_t n,
               float eps, float* y) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum += static_cast<double>(x[i]);
  }
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  double var = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(x[i]) - static_cast<double>(mean);
    var += d * d;
  }
  const float inv =
      1.0F / std::sqrt(static_cast<float>(var / static_cast<double>(n)) + eps);
  for (std::size_t i = 0; i < n; ++i) {
    y[i] = (x[i] - mean) * inv * w[i] + b[i];
  }
}

/// x / sqrt(sum(x^2) + eps) per head, as the graph's two-step L2 norm.
void L2Normalize(float* x, std::size_t n) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum += static_cast<double>(x[i]) * x[i];
  }
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  const float inner = 1.0F / std::sqrt(mean + kL2Eps / static_cast<float>(n));
  const float outer = 1.0F / std::sqrt(static_cast<float>(n));
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = x[i] * inner * outer;
  }
}

/// Softmax of one row in place: the max subtracted, the sum in double, the
/// reciprocal rounded to f32 and multiplied in.
void Softmax(std::vector<float>& x) {
  float mx = -INFINITY;
  for (float v : x) {
    mx = std::max(mx, v);
  }
  double sum = 0.0;
  for (float& v : x) {
    v = std::exp(v - mx);
    sum += static_cast<double>(v);
  }
  const float inv = static_cast<float>(1.0 / sum);
  for (float& v : x) {
    v *= inv;
  }
}

/// One MXFP4 row times a float vector, fused so the codebook value is never
/// materialized: each block contributes scale * sum(code * x).
float DotMxfp4(const void* src, const float* x, std::size_t k) {
  const auto* blocks = static_cast<const quant::block_mxfp4*>(src);
  const std::size_t nb = k / 32;
  double acc = 0.0;
  for (std::size_t b = 0; b < nb; ++b) {
    const float scale = quant::Mxfp4ScaleToFloat(blocks[b].e);
    const float* xb = x + b * 32;
    double sum = 0.0;
    for (std::size_t j = 0; j < 16; ++j) {
      const std::uint8_t packed = blocks[b].qs[j];
      sum +=
          static_cast<double>(
              static_cast<float>(quant::kValuesMxfp4[packed & 0x0FU]) * xb[j]) +
          static_cast<double>(
              static_cast<float>(quant::kValuesMxfp4[packed >> 4U]) *
              xb[j + 16]);
    }
    acc += static_cast<double>(scale) * sum;
  }
  return static_cast<float>(acc);
}

/// One ROCmFP5 row times a float vector, in double: each block contributes
/// scale * sum(code * x), with the code the packed block holds.
float DotFp5(const void* src, const float* x, std::size_t k) {
  const auto* blocks = static_cast<const std::uint8_t*>(src);
  const std::size_t nb = k / 32;
  double acc = 0.0;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::uint8_t* blk = blocks + b * core::kFp5BlockBytes;
    const float scale = core::Fp5ScaleOf(blk[20]);
    const float* xb = x + b * 32;
    double sum = 0.0;
    for (std::size_t j = 0; j < 32; ++j) {
      sum += static_cast<double>(
          static_cast<float>(core::Fp5CodeAt(blk, static_cast<int>(j))) *
          xb[j]);
    }
    acc += static_cast<double>(scale) * sum;
  }
  return static_cast<float>(acc);
}

/// Decodes one row (`cols` floats) of `t` (expert `e`) into `out`.
void DequantizeRow(const TensorRef& t, std::uint64_t e, std::uint64_t row,
                   float* out) {
  const std::size_t k = static_cast<std::size_t>(t.cols);
  const std::uint8_t* src = t.Expert(e) + row * t.RowBytes();
  switch (t.type) {
    case GgmlType::kF32:
      std::memcpy(out, src, k * sizeof(float));
      break;
    case GgmlType::kQ8_0:
      quant::DequantizeQ8_0(src, out, k);
      break;
    case GgmlType::kMXFP4:
      quant::DequantizeMXFP4(src, out, k);
      break;
    // The 4-bit artifact's projections; the same packed-block decoders the
    // engine's kernels mirror.
    case GgmlType::kQ4_0_ROCMFP4:
      quant::DequantizeROCMFP4_Dual(src, out, k);
      break;
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      quant::DequantizeROCMFP4_Fast(src, out, k);
      break;
    // The 5.25-bit dense matrices.
    case GgmlType::kQ5_0_ROCMFP5:
      quant::DequantizeROCMFP5(src, out, k);
      break;
    default:
      std::fill_n(out, k, 0.0F);
      break;
  }
}

/// One weight row (expert `e`, output row `row`) times `x`. Types are the
/// ones Weights::Bind admits.
float DotRow(const TensorRef& t, std::uint64_t e, std::uint64_t row,
             const float* x) {
  const std::size_t k = static_cast<std::size_t>(t.cols);
  const std::uint8_t* src = t.Expert(e) + row * t.RowBytes();
  switch (t.type) {
    case GgmlType::kF32: {
      const float* w = reinterpret_cast<const float*>(src);
      double sum = 0.0;
      for (std::size_t i = 0; i < k; ++i) {
        sum += static_cast<double>(w[i]) * x[i];
      }
      return static_cast<float>(sum);
    }
    case GgmlType::kQ8_0:
      return quant::DotProductQ8_0(src, std::span<const float>(x, k), k);
    case GgmlType::kMXFP4:
      return DotMxfp4(src, x, k);
    case GgmlType::kQ4_0_ROCMFP4:
      return quant::DotProductROCMFP4_Dual(src, std::span<const float>(x, k),
                                           k);
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      return quant::DotProductROCMFP4_Fast(src, std::span<const float>(x, k),
                                           k);
    case GgmlType::kQ5_0_ROCMFP5:
      return DotFp5(src, x, k);
    default:
      return 0.0F;
  }
}

}  // namespace

NemoChonkReference::NemoChonkReference(Weights weights)
    : w_(std::move(weights)),
      c_(w_.config),
      gdp_(c_.block_count),
      dsa_(c_.block_count),
      hfin_(c_.hidden_size, 0.0F) {
  const std::size_t heads = c_.ssm_group_count;
  const std::size_t values = heads == 0 ? 0 : c_.ssm_inner_size / heads;
  for (std::uint32_t b = 0; b < c_.block_count; ++b) {
    const LayerWeights& l = w_.layers[b];
    if (l.mixer != NemoChonkMixerKind::kGdp) {
      continue;
    }
    GdpState& st = gdp_[b];
    st.channels = static_cast<std::uint32_t>(
        l.gdp.attn_q.rows + l.gdp.attn_k.rows + l.gdp.attn_v.rows);
    st.kernel = static_cast<std::uint32_t>(l.gdp.ssm_conv1d.cols);
    const std::size_t history =
        st.kernel > 0 ? static_cast<std::size_t>(st.kernel - 1) : 0;
    st.conv.assign(history * st.channels, 0.0F);
    st.delta.assign(heads * values * c_.ssm_state_size, 0.0F);
  }
}

std::unique_ptr<NemoChonkReference> NemoChonkReference::Create(
    const core::GgufReader& reader, std::string* error_msg) {
  auto config = ParseNemoChonkConfig(reader, error_msg);
  if (!config) {
    return nullptr;
  }
  auto weights = Weights::Bind(reader, *config, error_msg);
  if (!weights) {
    return nullptr;
  }

  const NemoChonkConfig& c = *config;
  std::string problem;
  if (c.hidden_size == 0 || c.vocab_size == 0 ||
      c.hyper_connection_count == 0 || c.trunk_block_count == 0) {
    problem = "the config has no hidden width, vocabulary, streams or trunk";
  } else if (c.ssm_group_count == 0 || c.ssm_conv_kernel < 2 ||
             c.ssm_inner_size % c.ssm_group_count != 0) {
    problem = "the config has no usable delta-product geometry";
  } else if (weights->token_embd.cols != c.hidden_size ||
             weights->output.cols != c.hidden_size ||
             weights->token_embd.rows != c.vocab_size ||
             weights->output.rows != c.vocab_size) {
    problem = "the embedding or the output head does not match the config";
  }
  for (std::uint32_t b = 0; b < c.block_count && problem.empty(); ++b) {
    const LayerWeights& l = weights->layers[b];
    if (l.mixer == NemoChonkMixerKind::kGdp) {
      if (l.gdp.ssm_conv1d.cols != c.ssm_conv_kernel ||
          l.gdp.ssm_conv1d.rows !=
              l.gdp.attn_q.rows + l.gdp.attn_k.rows + l.gdp.attn_v.rows) {
        problem = "block " + std::to_string(b) +
                  " has a convolution that does not cover its projections";
      }
    } else if (l.dsa.attn_q.rows !=
                   static_cast<std::uint64_t>(c.num_heads) * c.key_length ||
               l.dsa.attn_k.rows != c.key_length ||
               l.dsa.attn_v.rows != c.value_length ||
               l.dsa.attn_output.cols != l.dsa.attn_q.rows) {
      problem =
          "block " + std::to_string(b) + " has no usable attention geometry";
    }
    if (problem.empty() && l.ffn == NemoChonkFfnKind::kMoe) {
      if (l.mlp.ffn_up_exps.experts != c.expert_count ||
          l.mlp.ffn_up_exps.cols != c.moe_latent_size ||
          l.mlp.ffn_down_exps.rows != c.moe_latent_size ||
          l.mlp.ffn_up_exps.rows != l.mlp.ffn_down_exps.cols) {
        problem =
            "block " + std::to_string(b) + " has no usable expert geometry";
      }
    }
  }
  if (!problem.empty()) {
    if (error_msg != nullptr) {
      *error_msg = std::move(problem);
    }
    return nullptr;
  }
  return std::unique_ptr<NemoChonkReference>(
      new NemoChonkReference(std::move(*weights)));
}

void NemoChonkReference::ResetState() {
  position_ = 0;
  mtp_rows_ = 0;
  std::fill(hfin_.begin(), hfin_.end(), 0.0F);
  for (GdpState& st : gdp_) {
    std::fill(st.conv.begin(), st.conv.end(), 0.0F);
    std::fill(st.delta.begin(), st.delta.end(), 0.0F);
  }
  for (DsaState& st : dsa_) {
    st.k.clear();
    st.v.clear();
    st.indexer.clear();
    st.count = 0;
  }
  mtp_dsa_.k.clear();
  mtp_dsa_.v.clear();
  mtp_dsa_.indexer.clear();
  mtp_dsa_.count = 0;
  dump_ = Dump{};
}

void NemoChonkReference::Embed(std::uint32_t token, float* out) const {
  const std::size_t hidden = c_.hidden_size;
  if (token >= c_.vocab_size) {
    std::fill_n(out, hidden, 0.0F);
    return;
  }
  DequantizeRow(w_.token_embd, 0, token, out);
}

void NemoChonkReference::ReadStream(const VectorRef& read,
                                    const VectorRef& gain, const float* streams,
                                    float* out) const {
  const std::size_t hidden = c_.hidden_size;
  const std::size_t count = static_cast<std::size_t>(read.tensor.cols);
  const float* w = VectorData(read);
  std::vector<float> sum(hidden, 0.0F);
  for (std::size_t s = 0; s < count; ++s) {
    const float ws = w[s];
    const float* xs = streams + s * hidden;
    for (std::size_t e = 0; e < hidden; ++e) {
      sum[e] += ws * xs[e];
    }
  }
  RmsNorm(sum.data(), VectorData(gain), hidden, c_.rms_eps, out);
}

void NemoChonkReference::WriteStreams(const StreamWeights& hc, float* streams,
                                      const float* u) const {
  const std::size_t hidden = c_.hidden_size;
  const std::size_t count = c_.hyper_connection_count;
  const std::vector<float> old(streams, streams + count * hidden);
  const float* mix = static_cast<const float*>(hc.mix.data);
  const float* w = VectorData(hc.write);
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t e = 0; e < hidden; ++e) {
      double sum = 0.0;
      for (std::size_t k = 0; k < count; ++k) {
        sum += static_cast<double>(mix[i * count + k]) * old[k * hidden + e];
      }
      streams[i * hidden + e] = static_cast<float>(sum) + w[i] * u[e];
    }
  }
}

void NemoChonkReference::MatVec(const TensorRef& t, std::uint64_t expert,
                                const float* x, float* y) const {
  const std::int64_t rows = static_cast<std::int64_t>(t.rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::int64_t r = 0; r < rows; ++r) {
    y[r] = DotRow(t, expert, static_cast<std::uint64_t>(r), x);
  }
}

void NemoChonkReference::RunGdp(const LayerWeights& l, GdpState& st,
                                const float* x, float* y) {
  const std::size_t heads = c_.ssm_group_count;
  const std::size_t key = c_.ssm_state_size;
  const std::size_t value = c_.ssm_inner_size / heads;
  const std::size_t steps =
      static_cast<std::size_t>(l.gdp.attn_k.rows) / (heads * key);
  const std::size_t kernel = st.kernel;
  const std::size_t q_cols = heads * key;
  const std::size_t k_cols = steps * heads * key;
  const std::size_t v_cols = steps * heads * value;
  const std::size_t channels = q_cols + k_cols + v_cols;

  std::vector<float> qkv(channels);
  MatVec(l.gdp.attn_q, 0, x, qkv.data());
  MatVec(l.gdp.attn_k, 0, x, qkv.data() + q_cols);
  MatVec(l.gdp.attn_v, 0, x, qkv.data() + q_cols + k_cols);

  // Causal depthwise convolution over the token history (oldest tap first),
  // then the SiLU gate.
  const float* convw = static_cast<const float*>(l.gdp.ssm_conv1d.data);
  std::vector<float> mixed(channels);
  for (std::size_t c = 0; c < channels; ++c) {
    float acc = 0.0F;
    for (std::size_t tap = 0; tap + 1 < kernel; ++tap) {
      acc += convw[c * kernel + tap] * st.conv[tap * channels + c];
    }
    acc += convw[c * kernel + kernel - 1] * qkv[c];
    mixed[c] = Silu(acc);
  }
  for (std::size_t tap = 0; tap + 2 < kernel; ++tap) {
    std::copy_n(st.conv.data() + (tap + 1) * channels, channels,
                st.conv.data() + tap * channels);
  }
  std::copy_n(qkv.data(), channels, st.conv.data() + (kernel - 2) * channels);

  std::vector<float> q(q_cols), k(k_cols), v(v_cols);
  std::copy_n(mixed.data(), q_cols, q.data());
  std::copy_n(mixed.data() + q_cols, k_cols, k.data());
  std::copy_n(mixed.data() + q_cols + k_cols, v_cols, v.data());
  for (std::size_t h = 0; h < heads; ++h) {
    L2Normalize(q.data() + h * key, key);
    for (std::size_t step = 0; step < steps; ++step) {
      L2Normalize(k.data() + (step * heads + h) * key, key);
    }
  }

  std::vector<float> alpha(heads), beta(steps * heads), gate(heads * value);
  MatVec(l.gdp.ssm_alpha, 0, x, alpha.data());
  MatVec(l.gdp.ssm_beta, 0, x, beta.data());
  MatVec(l.gdp.attn_gate, 0, x, gate.data());
  const float* dt = VectorData(l.gdp.ssm_dt);
  const float* decay_a = VectorData(l.gdp.ssm_a);
  std::vector<float> decay(heads);
  for (std::size_t h = 0; h < heads; ++h) {
    decay[h] = Softplus(alpha[h] + dt[h]) * decay_a[h];
  }

  // The gated delta rule: per head a value-by-key state, decayed once per
  // token, updated by the three sub-steps, read once at the end.
  std::vector<float> delta(value);
  for (std::size_t h = 0; h < heads; ++h) {
    float* state = st.delta.data() + h * value * key;
    for (std::size_t step = 0; step < steps; ++step) {
      if (step == 0) {
        const float factor = std::exp(decay[h]);
        for (std::size_t i = 0; i < value * key; ++i) {
          state[i] *= factor;
        }
      }
      const float* kh = k.data() + (step * heads + h) * key;
      const float* vh = v.data() + (step * heads + h) * value;
      const float b = Sigmoid(beta[step * heads + h]);
      for (std::size_t j = 0; j < value; ++j) {
        float* row = state + j * key;
        float sum = 0.0F;
        for (std::size_t i = 0; i < key; ++i) {
          sum += row[i] * kh[i];
        }
        delta[j] = (vh[j] - sum) * b;
      }
      for (std::size_t j = 0; j < value; ++j) {
        float* row = state + j * key;
        for (std::size_t i = 0; i < key; ++i) {
          row[i] += kh[i] * delta[j];
        }
      }
    }
  }

  std::vector<float> o(heads * value);
  const float scale = 1.0F / std::sqrt(static_cast<float>(key));
  for (std::size_t h = 0; h < heads; ++h) {
    const float* qh = q.data() + h * key;
    const float* state = st.delta.data() + h * value * key;
    for (std::size_t j = 0; j < value; ++j) {
      const float* row = state + j * key;
      float sum = 0.0F;
      for (std::size_t i = 0; i < key; ++i) {
        sum += row[i] * qh[i];
      }
      o[h * value + j] = sum * scale;
    }
  }
  for (std::size_t i = 0; i < heads * value; ++i) {
    o[i] *= Silu(gate[i]);
  }
  const float* norm = VectorData(l.gdp.ssm_norm);
  for (std::size_t h = 0; h < heads; ++h) {
    float* oh = o.data() + h * value;
    RmsNorm(oh, nullptr, value, c_.rms_eps, oh);
  }
  for (std::size_t i = 0; i < heads * value; ++i) {
    o[i] *= norm[i];
  }
  MatVec(l.gdp.attn_output, 0, o.data(), y);
}

void NemoChonkReference::RunDsa(const LayerWeights& l, DsaState& st,
                                const float* x, float* y) {
  const std::size_t hidden = c_.hidden_size;
  const std::size_t heads = c_.num_heads;
  const std::size_t key = c_.key_length;
  const std::size_t value = c_.value_length;
  const std::size_t ikey = c_.indexer_key_length;
  const std::size_t iheads = c_.indexer_heads;

  std::vector<float> q(heads * key), k(key), v(value);
  MatVec(l.dsa.attn_q, 0, x, q.data());
  MatVec(l.dsa.attn_k, 0, x, k.data());
  MatVec(l.dsa.attn_v, 0, x, v.data());

  std::vector<float> kraw(ikey), indexer(ikey);
  MatVec(l.dsa.indexer_attn_k, 0, x, kraw.data());
  LayerNorm(kraw.data(), VectorData(l.dsa.indexer_k_norm),
            VectorData(l.dsa.indexer_k_norm_bias), ikey, c_.layer_norm_eps,
            indexer.data());
  st.k.insert(st.k.end(), k.begin(), k.end());
  st.v.insert(st.v.end(), v.begin(), v.end());
  st.indexer.insert(st.indexer.end(), indexer.begin(), indexer.end());
  ++st.count;

  // Every cached row up to and including this position; past the indexer
  // threshold each query keeps only the highest-scoring rows.
  const std::size_t n = st.count;
  std::vector<std::uint32_t> candidates(n);
  std::iota(candidates.begin(), candidates.end(), 0U);
  if (n > c_.indexer_top_k) {
    std::vector<float> normed(hidden), q_indexer(iheads * ikey),
        weights(iheads);
    LayerNorm(x, VectorData(l.dsa.indexer_q_norm),
              VectorData(l.dsa.indexer_q_norm_bias), hidden, c_.layer_norm_eps,
              normed.data());
    MatVec(l.dsa.indexer_attn_q_b, 0, normed.data(), q_indexer.data());
    MatVec(l.dsa.indexer_proj, 0, x, weights.data());
    const float wscale = 1.0F / std::sqrt(static_cast<float>(ikey * iheads));
    for (std::size_t h = 0; h < iheads; ++h) {
      weights[h] *= wscale;
    }
    std::vector<float> score(n, 0.0F);
    for (std::size_t h = 0; h < iheads; ++h) {
      const float* qh = q_indexer.data() + h * ikey;
      for (std::size_t t = 0; t < n; ++t) {
        const float* kt = st.indexer.data() + t * ikey;
        double dot = 0.0;
        for (std::size_t i = 0; i < ikey; ++i) {
          dot += static_cast<double>(qh[i]) * kt[i];
        }
        score[t] += std::max(0.0F, static_cast<float>(dot)) * weights[h];
      }
    }
    const std::size_t topk = c_.indexer_top_k;
    std::nth_element(candidates.begin(), candidates.begin() + topk,
                     candidates.end(),
                     [&score](std::uint32_t a, std::uint32_t b) {
                       return score[a] > score[b];
                     });
    candidates.resize(topk);
  }

  const float scale = 1.0F / std::sqrt(static_cast<float>(key));
  std::vector<float> out(heads * value);
  std::vector<float> p(candidates.size());
  for (std::size_t h = 0; h < heads; ++h) {
    const float* qh = q.data() + h * key;
    for (std::size_t j = 0; j < candidates.size(); ++j) {
      const float* kt = st.k.data() + candidates[j] * key;
      double dot = 0.0;
      for (std::size_t i = 0; i < key; ++i) {
        dot += static_cast<double>(qh[i]) * kt[i];
      }
      p[j] = static_cast<float>(dot) * scale;
    }
    Softmax(p);
    float* oh = out.data() + h * value;
    for (std::size_t i = 0; i < value; ++i) {
      double sum = 0.0;
      for (std::size_t j = 0; j < candidates.size(); ++j) {
        sum += static_cast<double>(p[j]) *
               st.v[static_cast<std::size_t>(candidates[j]) * value + i];
      }
      oh[i] = static_cast<float>(sum);
    }
  }
  MatVec(l.dsa.attn_output, 0, out.data(), y);
}

void NemoChonkReference::RunMoe(const LayerWeights& l, const float* x,
                                const float* routed, float* y) const {
  const std::size_t hidden = c_.hidden_size;
  const std::size_t experts = static_cast<std::size_t>(l.mlp.ffn_gate_inp.rows);
  const std::size_t latent = static_cast<std::size_t>(l.mlp.ffn_up_exps.cols);
  const std::size_t width = static_cast<std::size_t>(l.mlp.ffn_up_exps.rows);
  const std::size_t used = std::min<std::size_t>(c_.expert_used_count, experts);

  std::vector<float> logits(experts), z(latent);
  MatVec(l.mlp.ffn_gate_inp, 0, routed, logits.data());
  MatVec(l.mlp.ffn_latent_down, 0, routed, z.data());

  const float* bias = VectorData(l.mlp.exp_probs_b);
  std::vector<float> probs(experts);
  for (std::size_t e = 0; e < experts; ++e) {
    probs[e] = Sigmoid(logits[e]);
  }
  std::vector<std::uint32_t> picked(experts);
  std::iota(picked.begin(), picked.end(), 0U);
  std::partial_sort(picked.begin(), picked.begin() + used, picked.end(),
                    [&probs, bias](std::uint32_t a, std::uint32_t b) {
                      return probs[a] + bias[a] > probs[b] + bias[b];
                    });

  float total = 0.0F;
  if (c_.expert_weights_norm) {
    for (std::size_t k = 0; k < used; ++k) {
      total += probs[picked[k]];
    }
    total = std::max(total, kMinNormalHalf);
  }
  const float factor = c_.expert_weights_scale;

  std::vector<float> acc(latent, 0.0F), up(width), act(width), down(latent);
  for (std::size_t k = 0; k < used; ++k) {
    const std::uint64_t e = picked[k];
    MatVec(l.mlp.ffn_up_exps, e, z.data(), up.data());
    for (std::size_t i = 0; i < width; ++i) {
      act[i] = ClampedSquaredRelu(up[i]);
    }
    MatVec(l.mlp.ffn_down_exps, e, act.data(), down.data());
    const float weight =
        c_.expert_weights_norm ? probs[e] / total * factor : probs[e] * factor;
    for (std::size_t i = 0; i < latent; ++i) {
      acc[i] += weight * down[i];
    }
  }
  std::vector<float> r(latent);
  RmsNorm(acc.data(), VectorData(l.mlp.ffn_routed_norm), latent, c_.rms_eps,
          r.data());

  const std::size_t shared_width =
      static_cast<std::size_t>(l.mlp.ffn_up_shexp.rows);
  std::vector<float> shared_up(shared_width), shared_act(shared_width),
      shared(hidden);
  MatVec(l.mlp.ffn_up_shexp, 0, x, shared_up.data());
  for (std::size_t i = 0; i < shared_width; ++i) {
    shared_act[i] = ClampedSquaredRelu(shared_up[i]);
  }
  MatVec(l.mlp.ffn_down_shexp, 0, shared_act.data(), shared.data());

  MatVec(l.mlp.ffn_latent_up, 0, r.data(), y);
  for (std::size_t i = 0; i < hidden; ++i) {
    y[i] += shared[i];
  }
}

void NemoChonkReference::RunDense(const LayerWeights& l, const float* x,
                                  float* y) const {
  const std::size_t width = static_cast<std::size_t>(l.mlp.ffn_up.rows);
  std::vector<float> up(width);
  MatVec(l.mlp.ffn_up, 0, x, up.data());
  for (std::size_t i = 0; i < width; ++i) {
    up[i] = ClampedSquaredRelu(up[i]);
  }
  MatVec(l.mlp.ffn_down, 0, up.data(), y);
}

std::vector<float> NemoChonkReference::ForwardToken(std::uint32_t token) {
  const std::size_t hidden = c_.hidden_size;
  const std::size_t streams_count = c_.hyper_connection_count;

  std::vector<float> streams(streams_count * hidden);
  Embed(token, streams.data());
  for (std::size_t s = 1; s < streams_count; ++s) {
    std::copy_n(streams.data(), hidden, streams.data() + s * hidden);
  }

  std::vector<float> a(hidden), sc(hidden, 0.0F), y(hidden), f(hidden),
      u(hidden);
  for (std::uint32_t il = 0; il < c_.trunk_block_count; ++il) {
    const LayerWeights& l = w_.layers[il];
    const bool capture = dump_layer_.has_value() && *dump_layer_ == il;

    ReadStream(l.attn_hc.read, l.attn_norm, streams.data(), a.data());
    if (l.ffn == NemoChonkFfnKind::kMoe) {
      ReadStream(l.hc_moe_read, l.mlp.ffn_pre_exp_norm, streams.data(),
                 sc.data());
    } else {
      std::fill(sc.begin(), sc.end(), 0.0F);
    }

    if (l.mixer == NemoChonkMixerKind::kGdp) {
      RunGdp(l, gdp_[il], a.data(), y.data());
    } else {
      RunDsa(l, dsa_[il], a.data(), y.data());
    }
    WriteStreams(l.attn_hc, streams.data(), y.data());

    if (l.ffn != NemoChonkFfnKind::kNone) {
      ReadStream(l.ffn_hc.read, l.mlp.ffn_norm, streams.data(), f.data());
      if (l.ffn == NemoChonkFfnKind::kMoe) {
        RunMoe(l, f.data(), sc.data(), u.data());
      } else {
        RunDense(l, f.data(), u.data());
      }
      WriteStreams(l.ffn_hc, streams.data(), u.data());
    }

    if (capture) {
      dump_.a = a;
      dump_.sc = sc;
      dump_.y = y;
      dump_.streams = streams;
      dump_.layer = il;
      dump_.valid = true;
    }
  }

  ReadStream(w_.hc_head_read, w_.output_norm, streams.data(), hfin_.data());
  return LogitsOf(hfin_);
}

std::vector<float> NemoChonkReference::LogitsOf(
    std::span<const float> h) const {
  std::vector<float> logits(c_.vocab_size);
  MatVec(w_.output, 0, h.data(), logits.data());
  return logits;
}

std::vector<float> NemoChonkReference::Prefill(
    std::span<const std::uint32_t> tokens) {
  ResetState();
  std::vector<float> logits;
  if (tokens.empty()) {
    return logits;
  }
  const bool has_mtp = c_.trunk_block_count < c_.block_count &&
                       c_.trunk_block_count < w_.layers.size();
  std::vector<float> previous(c_.hidden_size, 0.0F);
  bool primed = false;

  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i] >= c_.vocab_size) {
      ResetState();
      return {};
    }
    logits = ForwardToken(tokens[i]);
    ++position_;
    if (has_mtp && primed) {
      MtpFeed(previous, tokens[i]);
    }
    previous = hfin_;
    primed = true;
  }
  return logits;
}

std::vector<float> NemoChonkReference::Step(std::uint32_t token) {
  if (token >= c_.vocab_size) {
    return {};
  }
  std::vector<float> logits = ForwardToken(token);
  ++position_;
  return logits;
}

void NemoChonkReference::MtpFeed(std::span<const float> h,
                                 std::uint32_t next_token) {
  RunMtp(next_token, h, nullptr);
}

NemoChonkReference::Draft NemoChonkReference::MtpDraft(
    std::span<const float> h, std::uint32_t next_token) {
  Draft draft;
  if (next_token >= c_.vocab_size || h.size() != c_.hidden_size ||
      c_.trunk_block_count >= c_.block_count ||
      c_.trunk_block_count >= w_.layers.size()) {
    return draft;
  }
  RunMtp(next_token, h, &draft.hm);
  draft.logits = LogitsOf(draft.hm);
  return draft;
}

void NemoChonkReference::RunMtp(std::uint32_t next_token,
                                std::span<const float> h,
                                std::vector<float>* hm) {
  const std::uint32_t block = c_.trunk_block_count;
  const LayerWeights& l = w_.layers[block];
  const std::size_t hidden = c_.hidden_size;

  std::vector<float> e(hidden), hh(hidden), concat(2 * hidden), x(hidden),
      cur(hidden), y(hidden), res(hidden), f(hidden), routed(hidden),
      moe(hidden), out(hidden), normed(hidden);
  Embed(next_token, e.data());
  RmsNorm(e.data(), VectorData(l.nextn_enorm), hidden, c_.rms_eps, e.data());
  RmsNorm(h.data(), VectorData(l.nextn_hnorm), hidden, c_.rms_eps, hh.data());
  std::copy_n(e.data(), hidden, concat.data());
  std::copy_n(hh.data(), hidden, concat.data() + hidden);
  MatVec(l.nextn_eh_proj, 0, concat.data(), x.data());

  RmsNorm(x.data(), VectorData(l.attn_norm), hidden, c_.rms_eps, cur.data());
  RunDsa(l, mtp_dsa_, cur.data(), y.data());
  for (std::size_t i = 0; i < hidden; ++i) {
    res[i] = x[i] + y[i];
  }

  RmsNorm(res.data(), VectorData(l.mlp.ffn_norm), hidden, c_.rms_eps, f.data());
  RmsNorm(x.data(), VectorData(l.mlp.ffn_pre_exp_norm), hidden, c_.rms_eps,
          routed.data());
  RunMoe(l, f.data(), routed.data(), moe.data());
  for (std::size_t i = 0; i < hidden; ++i) {
    out[i] = res[i] + moe[i];
  }
  RmsNorm(out.data(), VectorData(l.nextn_shared_head_norm), hidden, c_.rms_eps,
          normed.data());

  if (dump_layer_.has_value() && *dump_layer_ == block) {
    dump_.a = cur;
    dump_.sc = routed;
    dump_.y = y;
    dump_.streams = normed;
    dump_.layer = block;
    dump_.valid = true;
  }
  if (hm != nullptr) {
    *hm = normed;
  }
  ++mtp_rows_;
}

bool NemoChonkReference::DumpLayer(std::uint32_t il, const std::string& dir,
                                   std::string* error_msg) const {
  if (!dump_.valid || dump_.layer != il) {
    if (error_msg != nullptr) {
      *error_msg = "block " + std::to_string(il) + " has no recorded forward";
    }
    return false;
  }
  std::string prefix = dir;
  if (!prefix.empty() && prefix.back() != '/') {
    prefix += '/';
  }
  prefix += "layer_" + std::to_string(il) + "_";

  struct Output {
    const char* suffix;
    const std::vector<float>* data;
  };
  const Output outputs[] = {{"a.bin", &dump_.a},
                            {"sc.bin", &dump_.sc},
                            {"y.bin", &dump_.y},
                            {"streams.bin", &dump_.streams}};
  for (const Output& output : outputs) {
    const std::string path = prefix + output.suffix;
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
      if (error_msg != nullptr) {
        *error_msg = "cannot open " + path;
      }
      return false;
    }
    const auto bytes =
        static_cast<std::streamsize>(output.data->size() * sizeof(float));
    file.write(reinterpret_cast<const char*>(output.data->data()), bytes);
    if (!file) {
      if (error_msg != nullptr) {
        *error_msg = "cannot write " + path;
      }
      return false;
    }
  }
  return true;
}

}  // namespace superroc::models::nemochonk
