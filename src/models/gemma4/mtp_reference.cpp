// mtp_reference.cpp — MtpReference (mtp.hpp): the CPU reference of one
// draft step. Built with the CPU reference library (OpenMP over output rows).

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/gemma4/mtp.hpp"

namespace superroc::models::gemma4 {

std::uint32_t DrafterSlidingLo(std::uint32_t pos, std::uint32_t window) {
  return pos + 1 > window ? pos + 1 - window : 0;
}

namespace {

using core::GgmlType;

/// Decodes row `row` of `t` (one matrix) into `out` (t.cols floats).
bool DecodeRow(const TensorRef& t, std::uint64_t row, float* out) {
  const std::size_t k = static_cast<std::size_t>(t.cols);
  const std::uint8_t* src =
      static_cast<const std::uint8_t*>(t.data) + row * t.RowBytes();
  switch (t.type) {
    case GgmlType::kF32:
      std::memcpy(out, src, k * sizeof(float));
      return true;
    case GgmlType::kQ8_0:
      quant::DequantizeQ8_0(src, out, k);
      return true;
    case GgmlType::kQ8_0_ROCMFPX:
      quant::DequantizeQ8_0_ROCMFPX(src, out, k);
      return true;
    case GgmlType::kQ6_K:
      quant::DequantizeQ6_K(src, out, k);
      return true;
    case GgmlType::kQ4_0_ROCMFP4:
      quant::DequantizeROCMFP4_Dual(src, out, k);
      return true;
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      quant::DequantizeROCMFP4_Fast(src, out, k);
      return true;
    default:
      return false;
  }
}

/// Q8_1 blocks of 32 (the GPU's integer paths): the signed value of largest
/// magnitude sets d = max / 127, q = round(x / d), value d * q.
void RoundQ8_1(const float* x, float* out, std::size_t n) {
  for (std::size_t b = 0; b < n / 32; ++b) {
    const float* blk = x + b * 32;
    float amax = 0.0F;
    float mx = 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      const float a = std::abs(blk[j]);
      if (a > amax) {
        amax = a;
        mx = blk[j];
      }
    }
    const float d = mx / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      out[b * 32 + j] = d * std::round(blk[j] * id);
    }
  }
  for (std::size_t i = (n / 32) * 32; i < n; ++i) {
    out[i] = x[i];
  }
}

/// y = x * rsqrt(mean(x^2) + eps) [* w], the square sum in double.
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
    if (w != nullptr) {
      y[i] = y[i] * w[i];
    }
  }
}

/// NEOX RoPE of one head: the angle starts at the position and is
/// multiplied by base^(-2/dim) once per pair in f32, divided by the pair's
/// factor when there is one.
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

float GeluTanh(float x) {
  constexpr float kCoefA = 0.044715F;
  constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876F;
  return 0.5F * x *
         (1.0F + std::tanh(kSqrt2OverPi * x * (1.0F + kCoefA * x * x)));
}

std::vector<float> VectorOf(const VectorRef& v) {
  const auto* p = static_cast<const float*>(v.tensor.data);
  return {p, p + v.tensor.cols};
}

}  // namespace

MtpReference::MtpReference(const MtpWeights& weights,
                           const TensorRef& target_embd, MtpOptions options)
    : w_(weights), target_embd_(target_embd), opt_(options) {
  auto load = [](const TensorRef& t, Mat& m) {
    m.rows = static_cast<std::size_t>(t.rows);
    m.cols = static_cast<std::size_t>(t.cols);
    m.w.resize(m.rows * m.cols);
    const auto rows = static_cast<std::int64_t>(m.rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t r = 0; r < rows; ++r) {
      (void)DecodeRow(t, static_cast<std::uint64_t>(r),
                      m.w.data() + static_cast<std::size_t>(r) * m.cols);
    }
  };
  load(w_.token_embd, head_);
  load(w_.pre_projection, pre_);
  load(w_.post_projection, post_);
  output_norm_ = VectorOf(w_.output_norm);
  rope_freqs_ = VectorOf(w_.rope_freqs);
  for (std::uint32_t i = 0; i < w_.config.block_count; ++i) {
    const MtpLayerWeights& s = w_.layers[i];
    Layer l;
    l.sliding = s.sliding;
    l.head_dim = w_.config.HeadDim(i);
    l.attn_norm = VectorOf(s.attn_norm);
    l.q_norm = VectorOf(s.attn_q_norm);
    l.post_attn_norm = VectorOf(s.post_attention_norm);
    l.ffn_norm = VectorOf(s.ffn_norm);
    l.post_ffw_norm = VectorOf(s.post_ffw_norm);
    l.out_scale =
        static_cast<const float*>(s.layer_output_scale.tensor.data)[0];
    load(s.attn_q, l.q);
    load(s.attn_output, l.o);
    load(s.ffn_gate, l.gate);
    load(s.ffn_up, l.up);
    load(s.ffn_down, l.down);
    layers_.push_back(std::move(l));
  }
}

void MtpReference::Apply(const Mat& m, const float* x, float* y) const {
  static thread_local std::vector<float> xr;
  const float* a = x;
  if (opt_.q8_1_activations) {
    xr.resize(m.cols);
    RoundQ8_1(x, xr.data(), m.cols);
    a = xr.data();
  }
  const auto rows = static_cast<std::int64_t>(m.rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::int64_t r = 0; r < rows; ++r) {
    const float* wr = m.w.data() + static_cast<std::size_t>(r) * m.cols;
    double s = 0.0;
    for (std::size_t i = 0; i < m.cols; ++i) {
      s += static_cast<double>(wr[i] * a[i]);
    }
    y[r] = static_cast<float>(s);
  }
}

bool MtpReference::Step(std::int32_t token, const float* h_in,
                        std::uint32_t pos, const MtpTargetKv& swa,
                        const MtpTargetKv& full, std::vector<float>& logits,
                        std::vector<float>& h_out, std::string* error_msg) {
  const MtpConfig& c = w_.config;
  const std::size_t H = c.hidden_size;
  const std::size_t TH = c.target_hidden_size;
  const float eps = c.rms_eps;
  if (token < 0 || static_cast<std::uint64_t>(token) >= target_embd_.rows ||
      pos == 0 || h_in == nullptr || swa.k == nullptr || full.k == nullptr ||
      target_embd_.cols != TH) {
    if (error_msg != nullptr) {
      *error_msg = "draft step: bad token, position, input or target state";
    }
    return false;
  }
  // Input: the scaled target embedding of the token, then h_in.
  std::vector<float> xh(2 * TH);
  if (!DecodeRow(target_embd_, static_cast<std::uint64_t>(token), xh.data())) {
    if (error_msg != nullptr) {
      *error_msg = "target embedding type";
    }
    return false;
  }
  const float embed_scale = EmbeddingScale(static_cast<std::uint32_t>(TH));
  for (std::size_t i = 0; i < TH; ++i) {
    xh[i] = xh[i] * embed_scale;
  }
  std::copy_n(h_in, TH, xh.data() + TH);
  std::vector<float> x(H);
  Apply(pre_, xh.data(), x.data());

  std::vector<float> n(H), q, att, o(H), attn_out(H), g(c.feed_forward_length),
      u(c.feed_forward_length), f(H);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    const Layer& l = layers_[b];
    const MtpTargetKv& kv = l.sliding ? swa : full;
    const std::size_t d = l.head_dim;
    const std::size_t nq = c.num_heads;
    if (kv.head_dim != d || kv.kv_heads == 0 || nq % kv.kv_heads != 0) {
      if (error_msg != nullptr) {
        *error_msg = "target K/V geometry does not match drafter block " +
                     std::to_string(b);
      }
      return false;
    }
    RmsNorm(x.data(), l.attn_norm.data(), H, eps, n.data());
    q.assign(nq * d, 0.0F);
    Apply(l.q, n.data(), q.data());
    for (std::size_t h = 0; h < nq; ++h) {
      float* qh = q.data() + h * d;
      RmsNorm(qh, l.q_norm.data(), d, eps, qh);
      Rope(qh, static_cast<std::uint32_t>(d), pos,
           l.sliding ? c.rope_freq_base_swa : c.rope_freq_base,
           l.sliding ? nullptr : rope_freqs_.data());
    }
    // Attention over the target keys of positions lo .. pos - 1, scale 1.
    const std::uint32_t lo =
        l.sliding ? DrafterSlidingLo(pos, c.sliding_window) : 0;
    const std::size_t group = nq / kv.kv_heads;
    const std::size_t kv_row = static_cast<std::size_t>(kv.kv_heads) * d;
    att.assign(nq * d, 0.0F);
    const auto tasks = static_cast<std::int64_t>(nq);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t task = 0; task < tasks; ++task) {
      const auto h = static_cast<std::size_t>(task);
      const std::size_t kvh = h / group;
      const float* qh = q.data() + h * d;
      std::vector<float> sc(pos - lo);
      float mx = -INFINITY;
      for (std::uint32_t t = lo; t < pos; ++t) {
        const float* kr = kv.k + t * kv_row + kvh * d;
        double s = 0.0;
        for (std::size_t i = 0; i < d; ++i) {
          s += static_cast<double>(qh[i] * kr[i]);
        }
        sc[t - lo] = static_cast<float>(s);
        mx = std::max(mx, sc[t - lo]);
      }
      double sum = 0.0;
      for (float& s : sc) {
        s = std::exp(s - mx);
        sum += static_cast<double>(s);
      }
      const float inv = static_cast<float>(1.0 / sum);
      for (float& s : sc) {
        s *= inv;
      }
      float* out = att.data() + h * d;
      for (std::size_t i = 0; i < d; ++i) {
        double s = 0.0;
        for (std::uint32_t t = lo; t < pos; ++t) {
          s += static_cast<double>(sc[t - lo] * kv.v[t * kv_row + kvh * d + i]);
        }
        out[i] = static_cast<float>(s);
      }
    }
    Apply(l.o, att.data(), o.data());
    RmsNorm(o.data(), l.post_attn_norm.data(), H, eps, o.data());
    for (std::size_t i = 0; i < H; ++i) {
      attn_out[i] = o[i] + x[i];
    }
    RmsNorm(attn_out.data(), l.ffn_norm.data(), H, eps, n.data());
    Apply(l.gate, n.data(), g.data());
    Apply(l.up, n.data(), u.data());
    for (std::size_t i = 0; i < g.size(); ++i) {
      g[i] = GeluTanh(g[i]) * u[i];
    }
    Apply(l.down, g.data(), f.data());
    RmsNorm(f.data(), l.post_ffw_norm.data(), H, eps, f.data());
    for (std::size_t i = 0; i < H; ++i) {
      x[i] = (f[i] + attn_out[i]) * l.out_scale;
    }
  }
  RmsNorm(x.data(), output_norm_.data(), H, eps, n.data());
  logits.resize(head_.rows);
  Apply(head_, n.data(), logits.data());
  h_out.resize(TH);
  Apply(post_, n.data(), h_out.data());
  return true;
}

}  // namespace superroc::models::gemma4
