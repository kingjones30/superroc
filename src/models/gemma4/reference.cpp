#include "src/models/gemma4/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <utility>

#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::models::gemma4 {
namespace {

using core::GgmlType;

/// Decodes one row of `t` (expert `e`) into `out` (t.cols floats). The types
/// are the ones Weights::Bind accepts.
void DequantizeRow(const TensorRef& t, std::uint64_t e, std::uint64_t row,
                   float* out) {
  const std::size_t k = static_cast<std::size_t>(t.cols);
  const std::uint8_t* src = t.Expert(e) + row * t.RowBytes();
  switch (t.type) {
    case GgmlType::kF32:
      std::memcpy(out, src, k * sizeof(float));
      break;
    case GgmlType::kF16:
      for (std::size_t i = 0; i < k; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, src + 2 * i, 2);
        out[i] = quant::Fp16ToFloat(h);
      }
      break;
    case GgmlType::kQ8_0:
      quant::DequantizeQ8_0(src, out, k);
      break;
    case GgmlType::kQ8_0_ROCMFPX:
      quant::DequantizeQ8_0_ROCMFPX(src, out, k);
      break;
    case GgmlType::kQ6_K:
      quant::DequantizeQ6_K(src, out, k);
      break;
    case GgmlType::kQ4_0_ROCMFP4:
      quant::DequantizeROCMFP4_Dual(src, out, k);
      break;
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      quant::DequantizeROCMFP4_Fast(src, out, k);
      break;
    case GgmlType::kQ5_0_ROCMFP5:
      quant::DequantizeROCMFP5(src, out, k);
      break;
    default:
      std::fill_n(out, k, 0.0F);
      break;
  }
}

/// The reference engine's 8-bit activation block for Q8_0-type dot products:
/// per 32 values `d = amax / 127`, `q = nearbyint(x * 127 / amax)`, and the
/// product sees `half(d) * q`.
void QuantizeToQ8_0(const float* x, float* out, std::size_t n) {
  const std::size_t nb = n / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* blk = x + b * 32;
    float amax = 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      amax = std::max(amax, std::abs(blk[j]));
    }
    if (amax == 0.0F) {
      std::fill_n(out + b * 32, 32, 0.0F);
      continue;
    }
    const float d = amax / 127.0F;
    const float id = 127.0F / amax;
    const float dh = quant::Fp16ToFloat(quant::FloatToFp16(d));
    for (std::size_t j = 0; j < 32; ++j) {
      out[b * 32 + j] = dh * std::nearbyint(blk[j] * id);
    }
  }
  for (std::size_t i = nb * 32; i < n; ++i) {
    out[i] = x[i];
  }
}

/// The GPU integer paths' activation block (ggml quantize_row_q8_1 as the
/// engine's kernels run it): signed max, d = max / 127 in f32, q =
/// roundf(x * (1 / d)), value d * q.
void QuantizeToQ8_1(const float* x, float* out, std::size_t n) {
  const std::size_t nb = n / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* blk = x + b * 32;
    float amax = 0.0F;
    float max = 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      const float a = std::abs(blk[j]);
      if (a > amax) {
        amax = a;
        max = blk[j];
      }
    }
    const float d = max / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      out[b * 32 + j] = d * std::round(blk[j] * id);
    }
  }
  for (std::size_t i = nb * 32; i < n; ++i) {
    out[i] = x[i];
  }
}

/// The reference engine's 256-wide activation block for K-quant dot
/// products: the signed value of largest magnitude sets `iscale = -127/max`,
/// `q = min(127, nearbyint(x * iscale))`, value `q / iscale` in f32.
void QuantizeToQ8K(const float* x, float* out, std::size_t n) {
  const std::size_t nb = n / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* blk = x + b * 256;
    float amax = 0.0F;
    float max = 0.0F;
    for (std::size_t j = 0; j < 256; ++j) {
      const float ax = std::abs(blk[j]);
      if (ax > amax) {
        amax = ax;
        max = blk[j];
      }
    }
    if (amax == 0.0F) {
      std::fill_n(out + b * 256, 256, 0.0F);
      continue;
    }
    const float iscale = -127.0F / max;
    const float d = 1.0F / iscale;
    for (std::size_t j = 0; j < 256; ++j) {
      const float q = std::min(127.0F, std::nearbyint(iscale * blk[j]));
      out[b * 256 + j] = d * q;
    }
  }
  for (std::size_t i = nb * 256; i < n; ++i) {
    out[i] = x[i];
  }
}

/// Converts `n` activation rows of `cols` floats to the precision the
/// weight type multiplies them in (engine-match mode): 8-bit blocks for the
/// block formats, half for F16 weights, unchanged for F32.
void ConvertActivations(GgmlType type, ActivationRounding rounding,
                        const float* x, std::size_t n, std::size_t cols,
                        std::vector<float>& out) {
  out.resize(n * cols);
  if (rounding == ActivationRounding::kNone) {
    std::copy_n(x, n * cols, out.data());
    return;
  }
  if (rounding == ActivationRounding::kQ8_1) {
    for (std::size_t j = 0; j < n; ++j) {
      QuantizeToQ8_1(x + j * cols, out.data() + j * cols, cols);
    }
    return;
  }
  if (rounding == ActivationRounding::kHalf) {
    for (std::size_t i = 0; i < n * cols; ++i) {
      out[i] = quant::Fp16ToFloat(quant::FloatToFp16(x[i]));
    }
    return;
  }
  for (std::size_t j = 0; j < n; ++j) {
    const float* row = x + j * cols;
    float* dst = out.data() + j * cols;
    switch (type) {
      case GgmlType::kQ8_0:
      case GgmlType::kQ8_0_ROCMFPX:
      case GgmlType::kQ4_0_ROCMFP4:
      case GgmlType::kQ4_0_ROCMFP4_FAST:
      case GgmlType::kQ5_0_ROCMFP5:
        QuantizeToQ8_0(row, dst, cols);
        break;
      case GgmlType::kQ6_K:
        QuantizeToQ8K(row, dst, cols);
        break;
      case GgmlType::kF16:
        // Half weights multiply half activations.
        for (std::size_t i = 0; i < cols; ++i) {
          dst[i] = quant::Fp16ToFloat(quant::FloatToFp16(row[i]));
        }
        break;
      default:
        std::copy_n(row, cols, dst);
        break;
    }
  }
}

/// y = x * rsqrt(mean(x^2) + eps) [* w]: the square sum in double, the mean
/// rounded to f32, then the two f32 multiplies in the reference engine's
/// order (scale, then weight).
void RmsNorm(const float* x, const float* w, std::size_t n, float eps,
             float* y) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum += static_cast<double>(x[i] * x[i]);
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

const float* VectorData(const VectorRef& v) {
  return static_cast<const float*>(v.tensor.data);
}

/// Softmax of one row in place: max subtracted, the sum in double, the
/// reciprocal rounded to f32 and multiplied in.
void Softmax(float* x, std::size_t n) {
  float mx = -INFINITY;
  for (std::size_t i = 0; i < n; ++i) {
    mx = std::max(mx, x[i]);
  }
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - mx);
    sum += static_cast<double>(x[i]);
  }
  const float inv = static_cast<float>(1.0 / sum);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] *= inv;
  }
}

/// NEOX RoPE of one head of width `dim`, in place. The angle of pair i is
/// computed as the reference engine does: it starts at the position and is
/// multiplied by base^(-2/dim) once per pair in f32, and divided by the
/// pair's frequency factor when there is one.
void Rope(float* x, std::uint32_t dim, std::uint32_t pos, float base,
          const float* factors) {
  const float theta_scale = std::pow(base, -2.0F / static_cast<float>(dim));
  const std::uint32_t half = dim / 2;
  float theta = static_cast<float>(pos);
  for (std::uint32_t i = 0; i < half; ++i) {
    const float ff = factors != nullptr ? factors[i] : 1.0F;
    const float angle = theta / ff;
    const float cs = std::cos(angle);
    const float sn = std::sin(angle);
    const float x0 = x[i];
    const float x1 = x[i + half];
    x[i] = x0 * cs - x1 * sn;
    x[i + half] = x0 * sn + x1 * cs;
    theta *= theta_scale;
  }
}

[[nodiscard]] float GeluTanh(float x) noexcept {
  constexpr float kCoefA = 0.044715F;
  constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876F;
  return 0.5F * x *
         (1.0F + std::tanh(kSqrt2OverPi * x * (1.0F + kCoefA * x * x)));
}

}  // namespace

ReferenceModel::ReferenceModel(const Weights& weights, ReferenceOptions options)
    : w_(weights), c_(weights.config), opt_(options) {
  cache_.resize(c_.block_count);
  for (std::uint32_t i = 0; i < c_.block_count; ++i) {
    const std::size_t row =
        static_cast<std::size_t>(c_.HeadCountKv(i)) * c_.HeadDim(i);
    cache_[i].k.assign(static_cast<std::size_t>(opt_.max_context) * row, 0.0F);
    cache_[i].v.assign(static_cast<std::size_t>(opt_.max_context) * row, 0.0F);
  }
  gelu_table_.resize(65536);
  for (std::uint32_t i = 0; i < 65536; ++i) {
    const float f = quant::Fp16ToFloat(static_cast<std::uint16_t>(i));
    gelu_table_[i] = quant::FloatToFp16(GeluTanh(f));
  }
  rope_factors_.resize(w_.rope_freqs.tensor.cols);
  std::copy_n(VectorData(w_.rope_freqs), rope_factors_.size(),
              rope_factors_.data());
}

bool ReferenceModel::SeedHistory(std::uint32_t block, std::uint32_t start,
                                 const float* k, const float* v,
                                 std::uint32_t rows) {
  if (block >= cache_.size() || k == nullptr || v == nullptr) {
    return false;
  }
  const std::size_t row =
      static_cast<std::size_t>(c_.HeadCountKv(block)) * c_.HeadDim(block);
  LayerCache& lc = cache_[block];
  if ((static_cast<std::uint64_t>(start) + rows) * row > lc.k.size()) {
    return false;
  }
  std::copy_n(k, static_cast<std::size_t>(rows) * row,
              lc.k.data() + static_cast<std::size_t>(start) * row);
  std::copy_n(v, static_cast<std::size_t>(rows) * row,
              lc.v.data() + static_cast<std::size_t>(start) * row);
  return true;
}

std::uint64_t ReferenceModel::StateBytes() const noexcept {
  std::uint64_t per_position = 0;
  for (std::uint32_t i = 0; i < c_.block_count; ++i) {
    per_position += 2ULL * c_.HeadCountKv(i) * c_.HeadDim(i) * sizeof(float);
  }
  return per_position * position_;
}

void ReferenceModel::Emit(std::int32_t block, const char* name,
                          const float* data, std::size_t width,
                          std::size_t rows) const {
  if (trace_) {
    trace_(block, name, data, width, rows);
  }
}

/// y[j][r] = sum_c W[expert][r][c] * x[j][c] for the n activation rows.
/// Each weight row is decoded once and applied to every activation row;
/// every (j, r) dot keeps one sequential double accumulation, so the result
/// does not depend on n. Parallel over weight rows only.
void ReferenceModel::MatMul(const TensorRef& t, WeightClass cls,
                            std::uint64_t expert, const float* x, std::size_t n,
                            float* y) const {
  const std::size_t cols = static_cast<std::size_t>(t.cols);
  const std::int64_t rows = static_cast<std::int64_t>(t.rows);
  static thread_local std::vector<float> xq;
  ConvertActivations(t.type, opt_.activation[static_cast<std::size_t>(cls)], x,
                     n, cols, xq);
  const float* a = xq.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::int64_t r = 0; r < rows; ++r) {
    static thread_local std::vector<float> w;
    w.resize(cols);
    DequantizeRow(t, expert, static_cast<std::uint64_t>(r), w.data());
    const float* wr = w.data();
    if (opt_.float_accumulation) {
      for (std::size_t j = 0; j < n; ++j) {
        const float* aj = a + j * cols;
        float s = 0.0F;
        for (std::size_t i = 0; i < cols; ++i) {
          s += wr[i] * aj[i];
        }
        y[j * rows + r] = s;
      }
      continue;
    }
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
      const float* a0 = a + (j + 0) * cols;
      const float* a1 = a + (j + 1) * cols;
      const float* a2 = a + (j + 2) * cols;
      const float* a3 = a + (j + 3) * cols;
      double s0 = 0.0;
      double s1 = 0.0;
      double s2 = 0.0;
      double s3 = 0.0;
      for (std::size_t i = 0; i < cols; ++i) {
        s0 += static_cast<double>(wr[i] * a0[i]);
        s1 += static_cast<double>(wr[i] * a1[i]);
        s2 += static_cast<double>(wr[i] * a2[i]);
        s3 += static_cast<double>(wr[i] * a3[i]);
      }
      y[(j + 0) * rows + r] = static_cast<float>(s0);
      y[(j + 1) * rows + r] = static_cast<float>(s1);
      y[(j + 2) * rows + r] = static_cast<float>(s2);
      y[(j + 3) * rows + r] = static_cast<float>(s3);
    }
    for (; j < n; ++j) {
      const float* aj = a + j * cols;
      double s = 0.0;
      for (std::size_t i = 0; i < cols; ++i) {
        s += static_cast<double>(wr[i] * aj[i]);
      }
      y[j * rows + r] = static_cast<float>(s);
    }
  }
}

/// out = gelu(gate) * up. Engine-match mode reads the half-precision table
/// inside (-10, 10): half(x) in, half out; outside it the GELU is 0 or x.
void ReferenceModel::Gelu(const float* gate, const float* up, float* out,
                          std::size_t n) const {
  for (std::size_t i = 0; i < n; ++i) {
    const float x = gate[i];
    float g = 0.0F;
    if (!opt_.gelu_half_table) {
      g = GeluTanh(x);
    } else if (x <= -10.0F) {
      g = 0.0F;
    } else if (x >= 10.0F) {
      g = x;
    } else {
      g = quant::Fp16ToFloat(gelu_table_[quant::FloatToFp16(x)]);
    }
    if (opt_.gelu_half_table && x <= -10.0F) {
      out[i] = 0.0F;  // the table path writes 0, not 0 * up
    } else {
      out[i] = g * up[i];
    }
  }
}

/// Causal attention of the n new positions over the stored history, scale
/// 1.0. Sliding layers see the last `sliding_window` positions (the query's
/// own included). Query head h reads KV head h / (heads / kv heads).
void ReferenceModel::Attention(std::uint32_t layer, std::size_t n,
                               std::uint32_t pos0) {
  const bool full = c_.IsFull(layer);
  const std::size_t d = c_.HeadDim(layer);
  const std::size_t nq = c_.num_heads;
  const std::size_t nkv = c_.HeadCountKv(layer);
  const std::size_t group = nq / nkv;
  const std::size_t kv_row = nkv * d;
  const LayerCache& lc = cache_[layer];
  const std::int64_t tasks = static_cast<std::int64_t>(n * nq);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (std::int64_t task = 0; task < tasks; ++task) {
    const std::size_t j = static_cast<std::size_t>(task) / nq;
    const std::size_t h = static_cast<std::size_t>(task) % nq;
    const std::uint32_t p = pos0 + static_cast<std::uint32_t>(j);
    const std::uint32_t lo =
        (!full && p + 1 > c_.sliding_window) ? p + 1 - c_.sliding_window : 0;
    const std::size_t kvh = h / group;
    const float* q = q_.data() + (j * nq + h) * d;
    static thread_local std::vector<float> scores;
    scores.resize(p + 1 - lo);
    for (std::uint32_t t = lo; t <= p; ++t) {
      const float* kr = lc.k.data() + t * kv_row + kvh * d;
      double s = 0.0;
      for (std::size_t i = 0; i < d; ++i) {
        s += static_cast<double>(q[i] * kr[i]);
      }
      scores[t - lo] = static_cast<float>(s);
    }
    Softmax(scores.data(), scores.size());
    float* out = attn_.data() + (j * nq + h) * d;
    for (std::size_t i = 0; i < d; ++i) {
      double s = 0.0;
      for (std::uint32_t t = lo; t <= p; ++t) {
        s += static_cast<double>(scores[t - lo] *
                                 lc.v[t * kv_row + kvh * d + i]);
      }
      out[i] = static_cast<float>(s);
    }
  }
}

/// The routed branch for n positions. The router reads the weightless norm
/// of attn_out scaled by 1/sqrt(hidden) and gate_inp.scale; softmax over all
/// experts, the top k by probability, weights renormalised to sum 1 (the
/// sum clamped below at the smallest normal half). Each selected expert runs
/// gelu(gate) * up on the pre_ffw_norm_2 input, its down product, the
/// per-expert scale and the routing weight; the k outputs are summed in
/// top-k order.
void ReferenceModel::Moe(const LayerWeights& l, std::uint32_t layer,
                         std::size_t n) {
  const std::size_t H = c_.hidden_size;
  const std::size_t E = c_.expert_count;
  const std::size_t K = c_.expert_used_count;
  const std::size_t EF = c_.expert_feed_forward_length;
  const float eps = c_.rms_eps;
  const auto il = static_cast<std::int32_t>(layer);

  router_.resize(n * H);
  const float inv_root = 1.0F / std::sqrt(static_cast<float>(H));
  const float* gis = VectorData(l.ffn_gate_inp_scale);
  for (std::size_t j = 0; j < n; ++j) {
    float* r = router_.data() + j * H;
    RmsNorm(attn_out_.data() + j * H, nullptr, H, eps, r);
    for (std::size_t i = 0; i < H; ++i) {
      r[i] = r[i] * inv_root;
    }
    for (std::size_t i = 0; i < H; ++i) {
      r[i] = r[i] * gis[i];
    }
  }
  probs_.resize(n * E);
  MatMul(l.ffn_gate_inp, WeightClass::kRouter, 0, router_.data(), n,
         probs_.data());
  Emit(il, "ffn_moe_logits", probs_.data(), E, n);

  sel_.resize(n * K);
  sel_w_.resize(n * K);
  std::vector<std::uint32_t> order(E);
  for (std::size_t j = 0; j < n; ++j) {
    float* p = probs_.data() + j * E;
    Softmax(p, E);
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(
        order.begin(), order.end(),
        [p](std::uint32_t a, std::uint32_t b) { return p[a] > p[b]; });
    double sum = 0.0;
    for (std::size_t s = 0; s < K; ++s) {
      sel_[j * K + s] = order[s];
      sel_w_[j * K + s] = p[order[s]];
      sum += static_cast<double>(p[order[s]]);
    }
    const float total = std::max(static_cast<float>(sum), 6.103515625e-5F);
    for (std::size_t s = 0; s < K; ++s) {
      sel_w_[j * K + s] = sel_w_[j * K + s] / total;
    }
  }
  // The model applies the per-expert scale once, to the routing weight
  // (weight * scale[e], then the expert output times that weight). The
  // reference engine's revision instead multiplies the expert output by the
  // scale twice; expert_scale_applications 2 reproduces that order below.
  const float* dscale_w = VectorData(l.ffn_down_exps_scale);
  if (opt_.expert_scale_applications == 1) {
    for (std::size_t j = 0; j < n * K; ++j) {
      sel_w_[j] = sel_w_[j] * dscale_w[sel_[j]];
    }
  }
  Emit(il, "ffn_moe_weights_norm", sel_w_.data(), K, n);
  if (trace_) {
    std::vector<float> ids(sel_.begin(), sel_.end());
    Emit(il, "ffn_moe_ids", ids.data(), K, n);
  }

  moe_in_.resize(n * H);
  const float* pre2 = VectorData(l.pre_ffw_norm_2);
  for (std::size_t j = 0; j < n; ++j) {
    RmsNorm(attn_out_.data() + j * H, pre2, H, eps, moe_in_.data() + j * H);
  }
  Emit(il, "ffn_norm_2", moe_in_.data(), H, n);

  // Group the (position, slot) pairs by expert so each expert's rows are
  // decoded once for all positions that chose it.
  std::vector<std::vector<std::size_t>> users(E);
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t s = 0; s < K; ++s) {
      users[sel_[j * K + s]].push_back(j * K + s);
    }
  }
  ex_out_.resize(n * K * H);
  const float* dscale = VectorData(l.ffn_down_exps_scale);
  std::vector<float> in, gu, act, out;
  for (std::size_t e = 0; e < E; ++e) {
    const auto& u = users[e];
    if (u.empty()) {
      continue;
    }
    const std::size_t m = u.size();
    in.resize(m * H);
    for (std::size_t i = 0; i < m; ++i) {
      std::copy_n(moe_in_.data() + (u[i] / K) * H, H, in.data() + i * H);
    }
    gu.resize(m * 2 * EF);
    MatMul(l.ffn_gate_up_exps, WeightClass::kExperts, e, in.data(), m,
           gu.data());
    act.resize(m * EF);
    for (std::size_t i = 0; i < m; ++i) {
      const float* row = gu.data() + i * 2 * EF;
      Gelu(row, row + EF, act.data() + i * EF, EF);
    }
    out.resize(m * H);
    MatMul(l.ffn_down_exps, WeightClass::kExperts, e, act.data(), m,
           out.data());
    for (std::size_t i = 0; i < m; ++i) {
      float* dst = ex_out_.data() + u[i] * H;
      const float* src = out.data() + i * H;
      const float wgt = sel_w_[u[i]];
      for (std::size_t c = 0; c < H; ++c) {
        float v = src[c];
        if (opt_.expert_scale_applications != 1) {
          for (std::uint32_t a = 0; a < opt_.expert_scale_applications; ++a) {
            v = v * dscale[e];
          }
        }
        dst[c] = v * wgt;
      }
    }
  }
  moe_sum_.resize(n * H);
  for (std::size_t j = 0; j < n; ++j) {
    float* dst = moe_sum_.data() + j * H;
    std::copy_n(ex_out_.data() + (j * K) * H, H, dst);
    for (std::size_t s = 1; s < K; ++s) {
      const float* src = ex_out_.data() + (j * K + s) * H;
      for (std::size_t c = 0; c < H; ++c) {
        dst[c] = dst[c] + src[c];
      }
    }
  }
  Emit(il, "ffn_moe_out", moe_sum_.data(), H, n);
}

bool ReferenceModel::Forward(std::span<const std::int32_t> tokens,
                             std::size_t first_logit_row,
                             std::vector<float>& logits,
                             std::string* error_msg) {
  const std::size_t n = tokens.size();
  const std::uint32_t pos0 = position_;
  if (n == 0 || pos0 + n > opt_.max_context || first_logit_row >= n) {
    if (error_msg != nullptr) {
      *error_msg = "the batch does not fit the KV history";
    }
    return false;
  }
  const std::size_t H = c_.hidden_size;
  const std::size_t V = c_.vocab_size;
  const std::size_t F = c_.feed_forward_length;
  const std::size_t nq = c_.num_heads;
  const float eps = c_.rms_eps;

  // Embedding, scaled by sqrt(hidden).
  x_.resize(n * H);
  const float embed_scale = EmbeddingScale(static_cast<std::uint32_t>(H));
  for (std::size_t j = 0; j < n; ++j) {
    if (tokens[j] < 0 || static_cast<std::size_t>(tokens[j]) >= V) {
      if (error_msg != nullptr) {
        *error_msg = "token id outside the vocabulary";
      }
      return false;
    }
    float* row = x_.data() + j * H;
    DequantizeRow(w_.token_embd, 0, static_cast<std::uint64_t>(tokens[j]), row);
    for (std::size_t i = 0; i < H; ++i) {
      row[i] = row[i] * embed_scale;
    }
  }
  Emit(-1, "inp_scaled", x_.data(), H, n);

  h_.resize(n * H);
  attn_out_.resize(n * H);
  o_.resize(n * H);
  m_.resize(n * H);
  up_.resize(n * F);
  gate_.resize(n * F);
  act_.resize(n * F);
  dense_.resize(n * H);
  f_.resize(n * H);

  for (std::uint32_t il = 0; il < c_.block_count; ++il) {
    const LayerWeights& l = w_.layers[il];
    const auto b = static_cast<std::int32_t>(il);
    const bool full = c_.IsFull(il);
    const std::size_t d = c_.HeadDim(il);
    const std::size_t nkv = c_.HeadCountKv(il);
    const float base = full ? c_.rope_freq_base : c_.rope_freq_base_swa;
    const float* factors = full ? rope_factors_.data() : nullptr;
    if (replay_inputs_ != nullptr && il < replay_inputs_->size() &&
        (*replay_inputs_)[il].size() == n * H) {
      std::copy_n((*replay_inputs_)[il].data(), n * H, x_.data());
    }
    if (capture_inputs_) {
      block_inputs_.resize(c_.block_count);
      const std::size_t lo = capture_count_ > 0 ? capture_from_ : 0;
      const std::size_t hi =
          capture_count_ > 0 ? capture_from_ + capture_count_ : n;
      if (hi > n || lo > hi) {
        if (error_msg != nullptr) {
          *error_msg = "the capture window is outside the batch";
        }
        return false;
      }
      block_inputs_[il].assign(x_.begin() + lo * H, x_.begin() + hi * H);
    }

    for (std::size_t j = 0; j < n; ++j) {
      RmsNorm(x_.data() + j * H, VectorData(l.attn_norm), H, eps,
              h_.data() + j * H);
    }
    Emit(b, "attn_norm", h_.data(), H, n);

    // Q: projection, per-head norm with q_norm, RoPE.
    q_.resize(n * nq * d);
    MatMul(l.attn_q, WeightClass::kAttention, 0, h_.data(), n, q_.data());
    Emit(b, "Qcur", q_.data(), nq * d, n);
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t hh = 0; hh < nq; ++hh) {
        float* head = q_.data() + (j * nq + hh) * d;
        RmsNorm(head, VectorData(l.attn_q_norm), d, eps, head);
        Rope(head, static_cast<std::uint32_t>(d),
             pos0 + static_cast<std::uint32_t>(j), base, factors);
      }
    }
    Emit(b, "Qcur_pos", q_.data(), nq * d, n);

    // K and V. A full layer has no V projection: its V is the K projection
    // before the K norm and RoPE.
    k_.resize(n * nkv * d);
    v_.resize(n * nkv * d);
    MatMul(l.attn_k, WeightClass::kAttention, 0, h_.data(), n, k_.data());
    Emit(b, "Kcur", k_.data(), nkv * d, n);
    if (full) {
      v_ = k_;
    } else {
      MatMul(l.attn_v, WeightClass::kAttention, 0, h_.data(), n, v_.data());
    }
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t hh = 0; hh < nkv; ++hh) {
        float* kh = k_.data() + (j * nkv + hh) * d;
        float* vh = v_.data() + (j * nkv + hh) * d;
        RmsNorm(kh, VectorData(l.attn_k_norm), d, eps, kh);
        RmsNorm(vh, nullptr, d, eps, vh);
        Rope(kh, static_cast<std::uint32_t>(d),
             pos0 + static_cast<std::uint32_t>(j), base, factors);
      }
    }
    Emit(b, "Kcur_pos", k_.data(), nkv * d, n);
    Emit(b, "Vcur_normed", v_.data(), nkv * d, n);
    if (opt_.kv_half) {
      for (auto& x : v_) {
        x = quant::Fp16ToFloat(quant::FloatToFp16(x));
      }
      if (full) {
        for (std::size_t j = 0; j < n; ++j) {
          for (std::size_t hh = 0; hh < nkv; ++hh) {
            const float* vh = v_.data() + (j * nkv + hh) * d;
            float* kh = k_.data() + (j * nkv + hh) * d;
            const float* kw = VectorData(l.attn_k_norm);
            for (std::size_t i = 0; i < d; ++i) {
              kh[i] = vh[i] * kw[i];
            }
            Rope(kh, static_cast<std::uint32_t>(d),
                 pos0 + static_cast<std::uint32_t>(j), base, factors);
          }
        }
      } else {
        for (auto& x : k_) {
          x = quant::Fp16ToFloat(quant::FloatToFp16(x));
        }
      }
    }
    LayerCache& lc = cache_[il];
    std::copy_n(k_.data(), n * nkv * d, lc.k.data() + pos0 * nkv * d);
    std::copy_n(v_.data(), n * nkv * d, lc.v.data() + pos0 * nkv * d);

    attn_.resize(n * nq * d);
    Attention(il, n, pos0);
    Emit(b, "kqv_out", attn_.data(), nq * d, n);

    MatMul(l.attn_output, WeightClass::kAttention, 0, attn_.data(), n,
           o_.data());
    for (std::size_t j = 0; j < n; ++j) {
      float* row = o_.data() + j * H;
      RmsNorm(row, VectorData(l.post_attention_norm), H, eps, row);
    }
    Emit(b, "attn_post_norm", o_.data(), H, n);
    for (std::size_t i = 0; i < n * H; ++i) {
      attn_out_[i] = o_[i] + x_[i];
    }
    Emit(b, "attn_out", attn_out_.data(), H, n);

    // Dense GELU branch (the layer's shared expert).
    for (std::size_t j = 0; j < n; ++j) {
      RmsNorm(attn_out_.data() + j * H, VectorData(l.ffn_norm), H, eps,
              m_.data() + j * H);
    }
    Emit(b, "ffn_norm_1", m_.data(), H, n);
    MatMul(l.ffn_up, WeightClass::kDense, 0, m_.data(), n, up_.data());
    MatMul(l.ffn_gate, WeightClass::kDense, 0, m_.data(), n, gate_.data());
    Gelu(gate_.data(), up_.data(), act_.data(), n * F);
    MatMul(l.ffn_down, WeightClass::kDense, 0, act_.data(), n, dense_.data());
    for (std::size_t j = 0; j < n; ++j) {
      float* row = dense_.data() + j * H;
      RmsNorm(row, VectorData(l.post_ffw_norm_1), H, eps, row);
    }
    Emit(b, "ffn_mlp", dense_.data(), H, n);

    // Routed branch.
    Moe(l, il, n);
    for (std::size_t j = 0; j < n; ++j) {
      float* row = moe_sum_.data() + j * H;
      RmsNorm(row, VectorData(l.post_ffw_norm_2), H, eps, row);
    }
    Emit(b, "ffn_moe", moe_sum_.data(), H, n);

    for (std::size_t i = 0; i < n * H; ++i) {
      f_[i] = dense_[i] + moe_sum_[i];
    }
    Emit(b, "ffn_moe_combined", f_.data(), H, n);
    for (std::size_t j = 0; j < n; ++j) {
      float* row = f_.data() + j * H;
      RmsNorm(row, VectorData(l.post_ffw_norm), H, eps, row);
    }
    Emit(b, "ffn_post_norm", f_.data(), H, n);
    const float out_scale = VectorData(l.layer_output_scale)[0];
    for (std::size_t i = 0; i < n * H; ++i) {
      x_[i] = (f_[i] + attn_out_[i]) * out_scale;
    }
    Emit(b, "l_out", x_.data(), H, n);
  }

  // Output norm, tied head, soft cap.
  const std::size_t first = first_logit_row;
  const std::size_t rows = n - first;
  for (std::size_t j = 0; j < rows; ++j) {
    RmsNorm(x_.data() + (first + j) * H, VectorData(w_.output_norm), H, eps,
            h_.data() + j * H);
  }
  Emit(-1, "result_norm", h_.data(), H, rows);
  logits.resize(rows * V);
  MatMul(w_.token_embd, WeightClass::kHead, 0, h_.data(), rows, logits.data());
  const float cap = c_.final_logit_softcapping;
  const float inv_cap = 1.0F / cap;
  for (float& v : logits) {
    v = std::tanh(v * inv_cap) * cap;
  }
  Emit(-1, "result_output", logits.data(), V, rows);

  position_ = pos0 + static_cast<std::uint32_t>(n);
  return true;
}

}  // namespace superroc::models::gemma4
