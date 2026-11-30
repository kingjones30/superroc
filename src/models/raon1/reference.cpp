#include "src/models/raon1/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::models::raon1 {
namespace {

using core::GgmlType;

// ---------------------------------------------------------------------------
// Scalar operators. Transcendentals are the reference engine's formulas.
// ---------------------------------------------------------------------------

[[nodiscard]] float Sigmoid(float x) noexcept {
  return 1.0F / (1.0F + std::exp(-x));
}

/// Exact silu, x / (1 + exp(-x)); not the tanh approximation.
[[nodiscard]] float Silu(float x) noexcept {
  return x / (1.0F + std::exp(-x));
}

/// log1p(exp(x)) with the overflow guard of the reference engine.
[[nodiscard]] float Softplus(float x) noexcept {
  return (x > 20.0F) ? x : std::log1pf(std::exp(x));
}

/// ggml's block_q5_0: a half scale, 4 bytes (32 bits) of high bits, 16 bytes
/// of low nibbles. The core carries the type and its block size but no
/// decoder, so the 22-byte layout is decoded here. Element i takes bit i of
/// the little-endian 32-bit high field, and the 5-bit code is signed
/// (code - 16), as in ggml's dequantize_row_q5_0.
void DequantizeQ5_0(const void* src, float* dst, std::size_t k) {
  const auto* bytes = static_cast<const std::uint8_t*>(src);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::uint8_t* blk = bytes + b * 22;
    std::uint16_t h = 0;
    std::memcpy(&h, blk, 2);
    const float d = quant::Fp16ToFloat(h);
    std::uint32_t qh = 0;
    std::memcpy(&qh, blk + 2, 4);
    const std::uint8_t* qs = blk + 6;
    float* y = dst + b * 32;
    for (std::size_t i = 0; i < 16; ++i) {
      const int hi0 = static_cast<int>((qh >> i) & 1U) << 4;
      const int hi1 = static_cast<int>((qh >> (i + 16)) & 1U) << 4;
      const int lo0 = static_cast<int>(qs[i] & 0x0FU);
      const int lo1 = static_cast<int>(qs[i] >> 4);
      y[i] = d * static_cast<float>((lo0 | hi0) - 16);
      y[i + 16] = d * static_cast<float>((lo1 | hi1) - 16);
    }
  }
}

/// Decodes one row of `t` (expert `e`) into `out` (t.cols floats).
void DequantizeRow(const TensorRef& t, std::uint64_t e, std::uint64_t row,
                   float* out) {
  const std::size_t k = static_cast<std::size_t>(t.cols);
  const std::uint8_t* src = t.Expert(e) + row * t.RowBytes();
  switch (t.type) {
    case GgmlType::kF32:
      std::memcpy(out, src, k * sizeof(float));
      break;
    case GgmlType::kBF16:
      for (std::size_t i = 0; i < k; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, src + 2 * i, 2);
        const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
        std::memcpy(out + i, &bits, 4);
      }
      break;
    case GgmlType::kQ8_0:
      quant::DequantizeQ8_0(src, out, k);
      break;
    case GgmlType::kQ4_K:
      quant::DequantizeQ4_K(src, out, k);
      break;
    case GgmlType::kQ5_0:
      DequantizeQ5_0(src, out, k);
      break;
    case GgmlType::kQ6_K:
      quant::DequantizeQ6_K(src, out, k);
      break;
    default:
      std::fill_n(out, k, 0.0F);
      break;
  }
}

/// Rounds to bf16, nearest even: ggml_compute_fp32_to_bf16 (ggml-impl.h) and
/// the CUDA bf16 conversions both round this way.
[[nodiscard]] float RoundToBf16(float f) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000U) != 0x7F800000U) {  // not inf/nan
    u += 0x7FFFU + ((u >> 16) & 1U);
  }
  u &= 0xFFFF0000U;
  float out = 0.0F;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

/// ggml's q8 activation quantizer on one row, per 32 values: `d = amax/127`,
/// `q = round(x * 127/amax)`, and the value the dot product sees is `d * q`.
/// The scale is stored as a half in `block_q8_0` (ggml-common.h:252-256,
/// `ggml_half d; int8_t qs[QK8_0];`), which is what ggml-cpu pairs with every
/// Q8_0/Q5_0/Q4_0 weight (ggml-cpu.c:233-246, 275-278 `vec_dot_type =
/// GGML_TYPE_Q8_0`), and the round is x86's `_MM_ROUND_NEAREST`
/// (ggml-cpu/arch/x86/quants.c:330-344, ties to even; the scalar reference
/// `quantize_row_q8_0_ref` at ggml-quants.c:273-295 uses roundf). A few weight
/// layouts (Q8_1: `ds` as a half2) keep the half scale too; only the K-quants
/// take the 256-wide Q8_K block instead (see QuantizeToQ8K).
void QuantizeToQ8_0(std::span<const float> x, float* out, bool f16_scale) {
  const std::size_t n = x.size();
  const std::size_t nb = n / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* blk = x.data() + b * 32;
    float amax = 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      amax = std::max(amax, std::abs(blk[j]));
    }
    if (amax == 0.0F) {
      for (std::size_t j = 0; j < 32; ++j) {
        out[b * 32 + j] = 0.0F;
      }
      continue;
    }
    const float d = amax / 127.0F;
    const float id = 127.0F / amax;
    const float ds = f16_scale ? quant::Fp16ToFloat(quant::FloatToFp16(d)) : d;
    for (std::size_t j = 0; j < 32; ++j) {
      out[b * 32 + j] = ds * std::nearbyint(blk[j] * id);
    }
  }
  for (std::size_t i = nb * 32; i < n; ++i) {
    out[i] = x[i];
  }
}

/// ggml-cpu's Q8_K activation block (ggml-common.h:370-375, `float d; int8_t
/// qs[QK_K]; int16_t bsumms[QK_K/16]`) as quantize_row_q8_K_ref computes it
/// (ggml-quants.c:2784-2821): one signed max over 256 values, `iscale =
/// -127/max` (negative, because the K-quant dot products carry their own sign
/// convention), `q = nearest_int(x*iscale)` clipped to 127, `d = 1/iscale` as
/// an f32. Q4_K/Q5_K/Q6_K weights take this activation type on CPU
/// (ggml-cpu.c:311-355); no tensor of raon-1-mini uses those types.
void QuantizeToQ8K(std::span<const float> x, float* out) {
  const std::size_t n = x.size();
  const std::size_t nb = n / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* blk = x.data() + b * 256;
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
      for (std::size_t j = 0; j < 256; ++j) {
        out[b * 256 + j] = 0.0F;
      }
      continue;
    }
    const float iscale = -127.0F / max;
    const float d = 1.0F / iscale;
    for (std::size_t j = 0; j < 256; ++j) {
      float q = std::nearbyint(iscale * blk[j]);
      q = std::min(127.0F, q);
      out[b * 256 + j] = d * q;
    }
  }
  for (std::size_t i = nb * 256; i < n; ++i) {
    out[i] = x[i];
  }
}

/// Converts f32 activations to the vector type ggml-cpu's matmul multiplies
/// them in, which is what the reference pack this CPU reference is checked
/// against ran (ggml-cpu.c:1214 `vec_dot_type = type_traits_cpu[type]
/// .vec_dot_type`): bf16 weights take bf16 activations (ggml-cpu.c:404-409),
/// Q8_0/Q5_0/Q4_0 weights take `block_q8_0` with its half scale
/// (ggml-cpu.c:233-246, 275-278), K-quant weights take `block_q8_K`
/// (ggml-cpu.c:311-355), and F32 weights take f32. raon-1-mini contains only
/// Q8_0, BF16 and F32 tensors.
void QuantizeActivation(const TensorRef& t, std::span<const float> x,
                        std::vector<float>& out) {
  out.assign(x.begin(), x.end());
  switch (t.type) {
    case GgmlType::kBF16:
      for (float& v : out) {
        v = RoundToBf16(v);
      }
      break;
    case GgmlType::kQ8_0:
    case GgmlType::kQ5_0:
    case GgmlType::kQ4_0:
      // vec_dot_type Q8_0: 32-wide block_q8_0, scale stored as a half.
      QuantizeToQ8_0(x, out.data(), true);
      break;
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
      // vec_dot_type Q8_K: 256-wide block with an f32 scale.
      QuantizeToQ8K(x, out.data());
      break;
    case GgmlType::kQ4_1:
    case GgmlType::kQ5_1:
      // vec_dot_type Q8_1, also a half scale; the `s` half of the block is a
      // separate bias term that no raon-1-mini tensor uses.
      QuantizeToQ8_0(x, out.data(), true);
      break;
    default:
      break;
  }
}

/// Dot product of one decoded weight row with activations already converted
/// by QuantizeActivation, accumulated in double with every product rounded to
/// float first. The destination stays f32 for every weight type: the reference
/// pack this CPU reference is checked against runs ggml-cpu's bf16 matvec into
/// an f32 destination (ggml-cpu.c:404-409, vec_dot_type BF16, dst f32). A bf16
/// cublas GEMM does store its result as bf16 on RDNA3 (ggml-cuda.cu:2020-2026,
/// `cu_data_type` = compute_type, widened at :2120-2126), but that is a GPU
/// output-buffer effect, not the operator's arithmetic, and rounding here would
/// put 2e-3 into every bf16 matvec that the reference pack does not have.
float DotRowQuantized(const TensorRef& t, std::uint64_t e, std::uint64_t row,
                      std::span<const float> xq) {
  const std::size_t k = static_cast<std::size_t>(t.cols);
  static thread_local std::vector<float> w;
  w.resize(k);
  DequantizeRow(t, e, row, w.data());
  double sum = 0.0;
  for (std::size_t i = 0; i < k; ++i) {
    sum += static_cast<double>(w[i] * xq[i]);
  }
  return static_cast<float>(sum);
}

/// Dot product of one decoded weight row with f32 activations, converted to
/// the weight's matmul precision first.
float DotRow(const TensorRef& t, std::uint64_t e, std::uint64_t row,
             std::span<const float> x) {
  static thread_local std::vector<float> xq;
  QuantizeActivation(t, x, xq);
  return DotRowQuantized(t, e, row, xq);
}

/// y[r] = sum_c W[e][r][c] * x[c] for every row of the matrix. Parallelism
/// is over output rows only, so each row keeps its sequential accumulation.
void MatVec(const TensorRef& t, std::uint64_t e, std::span<const float> x,
            std::span<float> y) {
  static thread_local std::vector<float> xq;
  QuantizeActivation(t, x, xq);
  const std::span<const float> q(xq.data(), xq.size());
  const std::int64_t rows = static_cast<std::int64_t>(t.rows);
  float* out = y.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::int64_t r = 0; r < rows; ++r) {
    out[r] = DotRowQuantized(t, e, static_cast<std::uint64_t>(r), q);
  }
}

void ReadVector(const VectorRef& v, float* out) {
  DequantizeRow(v.tensor, 0, 0, out);
}

/// RMSNorm in place: x * rsqrt(mean(x^2) + eps) * w, matching ggml_rms_norm
/// followed by the weight multiply.
void RmsNorm(float* x, const float* w, std::size_t n, float eps) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum += static_cast<double>(x[i] * x[i]);
  }
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  const float scale = 1.0F / std::sqrt(mean + eps);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = x[i] * scale * w[i];
  }
}

/// x / max(||x||_2, eps): the RDA query/key normalization. The clamp sits
/// outside the square root, as in ggml_l2_norm.
void L2Norm(float* x, std::size_t n, float eps) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum += static_cast<double>(x[i] * x[i]);
  }
  const float norm = std::sqrt(static_cast<float>(sum));
  const float scale = 1.0F / std::fmax(norm, eps);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] *= scale;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Construction and state.
// ---------------------------------------------------------------------------
ReferenceModel::ReferenceModel(const ModelWeights& weights,
                               std::uint32_t max_context)
    : w_(weights), c_(weights.config), max_context_(max_context) {
  const std::size_t H = c_.hidden_size;
  const std::size_t hc = c_.hc_count;
  const std::size_t inner = c_.KdaInnerSize();
  const std::size_t hd = c_.kda_head_dim;
  const std::size_t heads = c_.num_heads;
  const std::size_t kc = c_.ssm_conv_kernel;
  const std::size_t kvl = c_.kv_lora_rank;
  const std::size_t rot = c_.rotary_dim;
  const std::size_t dv = c_.value_length_mla;
  const std::size_t mix = c_.HcMixDim();

  rda_.resize(c_.block_count);
  mla_.resize(c_.block_count);
  for (std::uint32_t i = 0; i < c_.block_count; ++i) {
    if (c_.IsMla(i)) {
      continue;
    }
    rda_[i].conv.assign(3 * (kc - 1) * inner, 0.0F);
    rda_[i].state.assign(heads * hd * hd, 0.0F);
  }

  // Helmert matrix: H[i][j] = (i <= j ? 1 : i == j+1 ? -(j+1) : 0) /
  // sqrt((j+1)(j+2)); its columns are orthogonal to the ones vector.
  const std::size_t nm = hc - 1;
  helmert_.assign(hc * nm, 0.0F);
  for (std::size_t i = 0; i < hc; ++i) {
    for (std::size_t j = 0; j < nm; ++j) {
      const float v =
          (i <= j ? 1.0F : (i == j + 1 ? -static_cast<float>(j + 1) : 0.0F)) /
          std::sqrt(static_cast<float>((j + 1) * (j + 2)));
      helmert_[i * nm + j] = v;
    }
  }

  emb_.resize(H);
  streams_.resize(hc * H);
  streams_out_.resize(hc * H);
  branch_.resize(H);
  cur_.resize(H);
  tail_.resize(H);

  flat_.resize(hc * H);
  mixes_.resize(mix);
  base_.resize(mix);
  scale_.resize(4);
  pre_.resize(hc);
  post_.resize(hc);
  comb_.resize(hc * hc);
  z_.resize(nm * nm);
  e1_.resize(hc * nm);
  e_.resize(hc * hc);

  q_.resize(inner);
  k_.resize(inner);
  v_.resize(inner);
  proj_.resize(inner);
  taps_.resize(kc);
  f_a_.resize(c_.ssm_time_step_rank);
  gate_.resize(inner);
  beta_.resize(heads);
  delta_.resize(heads);
  vfac_.resize(heads);
  a_.resize(heads);
  dt_bias_.resize(inner);
  g2_.resize(inner);
  o_.resize(inner);
  o_norm_.resize(hd);
  decay_.resize(hd);
  delta_v_.resize(hd);

  q_a_.resize(c_.q_lora_rank);
  q_a_norm_.resize(c_.q_lora_rank);
  q_all_.resize(c_.MlaQOutDim());
  kv_.resize(c_.MlaKvAOutDim());
  kv_a_norm_.resize(kvl);
  latent_.resize(kvl);
  extra_.resize(rot);
  q_abs_.resize(heads * kvl);
  q_cat_.resize(kvl + rot);
  out_latent_.resize(kvl);
  head_out_.resize(heads * dv);
  ml_gate_.resize(heads * dv);
  cache_f32_.reserve(4096 * (kvl + rot));

  const std::size_t ff =
      std::max({static_cast<std::size_t>(c_.feed_forward_length),
                static_cast<std::size_t>(c_.expert_ffn_length),
                static_cast<std::size_t>(c_.SharedFfnLength())});
  ff_gate_.resize(ff);
  ff_up_.resize(ff);
  ff_h_.resize(ff);
  ff_down_.resize(H);
  probs_.resize(c_.expert_count);
  probs_bias_.resize(c_.expert_count);
  sel_.resize(c_.expert_count);
  expert_w_.resize(c_.expert_used_count);
  expert_order_.resize(c_.expert_count);
}

void ReferenceModel::Reset() {
  for (auto& s : rda_) {
    std::fill(s.conv.begin(), s.conv.end(), 0.0F);
    std::fill(s.state.begin(), s.state.end(), 0.0F);
  }
  for (auto& m : mla_) {
    m.cache.clear();
  }
  cache_f32_.clear();
  position_ = 0;
}

std::uint64_t ReferenceModel::StateBytes() const noexcept {
  std::uint64_t bytes = 0;
  for (const auto& s : rda_) {
    bytes += static_cast<std::uint64_t>(s.conv.size() + s.state.size()) * 4U;
  }
  for (const auto& m : mla_) {
    bytes += static_cast<std::uint64_t>(m.cache.size()) * 2U;
  }
  return bytes;
}

void ReferenceModel::Emit(std::uint32_t block, const char* name,
                          const float* data, std::size_t n) const {
  if (trace_) {
    trace_(block, name, data, n);
  }
}

// ---------------------------------------------------------------------------
// Hyper-connections.
// ---------------------------------------------------------------------------
void ReferenceModel::HcPre(const HcWeights& h, const float* x,
                           std::uint32_t block, const char* site) {
  const std::size_t hc = c_.hc_count;
  const std::size_t nm = hc - 1;
  const std::size_t mix = c_.HcMixDim();
  const float f_hc = static_cast<float>(hc);

  // flat = reshape(x, [hc * H]): stream major.
  std::copy_n(x, flat_.size(), flat_.begin());
  double sum = 0.0;
  for (const float v : flat_) {
    sum += static_cast<double>(v * v);
  }
  const float mean =
      static_cast<float>(sum / static_cast<double>(flat_.size()));
  const float rms = std::sqrt(mean + c_.hc_eps);

  // mixes = (fn . flat) / rms
  MatVec(h.fn, 0, std::span<const float>(flat_.data(), flat_.size()),
         std::span<float>(mixes_.data(), mix));
  for (std::size_t r = 0; r < mix; ++r) {
    mixes_[r] /= rms;
  }
  Emit(block, "hc_mixes", mixes_.data(), mix);

  ReadVector(h.base, base_.data());
  ReadVector(h.scale, scale_.data());
  // affine(off, w, si)[j] = mixes[off + j] * scale[si] + base[off + j]
  auto affine = [&](std::size_t j, std::size_t off, std::size_t si) {
    return mixes_[off + j] * scale_[si] + base_[off + j];
  };
  for (std::size_t i = 0; i < hc; ++i) {
    pre_[i] = Sigmoid(affine(i, 0, 0));
    post_[i] = c_.hc_magnitude * Sigmoid(affine(i, hc, 1));
  }
  for (std::size_t j = 0; j < nm; ++j) {
    for (std::size_t k = 0; k < nm; ++k) {
      z_[j * nm + k] = affine(j * nm + k, 2 * hc, 2);
    }
  }

  // e = H z H^T, the reference engine's two matrix products in order.
  for (std::size_t a = 0; a < hc; ++a) {
    for (std::size_t k = 0; k < nm; ++k) {
      double s = 0.0;
      for (std::size_t j = 0; j < nm; ++j) {
        s += static_cast<double>(helmert_[a * nm + j] * z_[j * nm + k]);
      }
      e1_[a * nm + k] = static_cast<float>(s);
    }
  }
  for (std::size_t a = 0; a < hc; ++a) {
    for (std::size_t b = 0; b < hc; ++b) {
      double s = 0.0;
      for (std::size_t k = 0; k < nm; ++k) {
        s += static_cast<double>(e1_[a * nm + k] * helmert_[b * nm + k]);
      }
      e_[a * hc + b] = static_cast<float>(s);
    }
  }

  // chart_base = 0.5 I + 0.5/hc; rho = 1 + max(0, max(-e / chart_base));
  // phi = chart_base + e / rho; comb = I + sigmoid(eta) (phi - I).
  auto chart_base = [&](std::size_t a, std::size_t b) {
    return (a == b ? 0.5F : 0.0F) + 0.5F / f_hc;
  };
  float ratio_max = -std::numeric_limits<float>::infinity();
  for (std::size_t a = 0; a < hc; ++a) {
    for (std::size_t b = 0; b < hc; ++b) {
      ratio_max = std::max(ratio_max, -(e_[a * hc + b] / chart_base(a, b)));
    }
  }
  const float rho = std::fmax(ratio_max, 0.0F) + 1.0F;
  const float gamma = Sigmoid(scale_[3]);
  for (std::size_t a = 0; a < hc; ++a) {
    for (std::size_t b = 0; b < hc; ++b) {
      const float identity = (a == b) ? 1.0F : 0.0F;
      const float phi = e_[a * hc + b] / rho + chart_base(a, b);
      comb_[a * hc + b] = (phi - identity) * gamma + identity;
    }
  }
  Emit(block, "hc_comb", comb_.data(), hc * hc);
  Emit(block, "hc_pre", pre_.data(), hc);
  Emit(block, "hc_post", post_.data(), hc);
  (void)site;
}

void ReferenceModel::HcPost(const float* x, const float* branch,
                            float* out) const {
  const std::size_t H = c_.hidden_size;
  const std::size_t hc = c_.hc_count;
  // x'_dst = sum_src comb[dst][src] * x_src + post[dst] * branch, the terms
  // added in source order.
  for (std::size_t dst = 0; dst < hc; ++dst) {
    const float* comb_row = comb_.data() + dst * hc;
    float* o = out + dst * H;
    for (std::size_t d = 0; d < H; ++d) {
      float sum = x[d] * comb_row[0];
      for (std::size_t src = 1; src < hc; ++src) {
        sum = sum + x[src * H + d] * comb_row[src];
      }
      o[d] = sum + branch[d] * post_[dst];
    }
  }
}

// ---------------------------------------------------------------------------
// RDA block.
// ---------------------------------------------------------------------------
void ReferenceModel::RdaLayer(const RdaWeights& k, RdaState& s,
                              std::uint32_t block, std::span<const float> x,
                              std::span<float> out) {
  const std::size_t inner = c_.KdaInnerSize();
  const std::size_t hd = c_.kda_head_dim;
  const std::size_t heads = c_.num_heads;
  const std::size_t kc = c_.ssm_conv_kernel;
  const std::size_t taps = kc - 1;

  // Projection, then the causal depthwise conv over the tap history, then
  // silu. Each projection advances its own history: [old 2nd, old 3rd, this].
  auto project = [&](const TensorRef& w, const TensorRef& convw,
                     std::vector<float>& dst, std::size_t qkv,
                     const char* trace) {
    float* hist_base = s.conv.data() + qkv * taps * inner;
    MatVec(w, 0, x, std::span<float>(proj_.data(), inner));
    for (std::size_t c = 0; c < inner; ++c) {
      float* hist = hist_base + c * taps;
      DequantizeRow(convw, 0, c, taps_.data());
      // ggml_ssm_conv accumulates the kc-wide window in float, oldest tap
      // first.
      float acc = 0.0F;
      for (std::size_t t = 0; t < taps; ++t) {
        acc += hist[t] * taps_[t];
      }
      acc += proj_[c] * taps_[taps];
      dst[c] = Silu(acc);
      for (std::size_t t = 0; t + 1 < taps; ++t) {
        hist[t] = hist[t + 1];
      }
      hist[taps - 1] = proj_[c];
    }
    Emit(block, trace, dst.data(), inner);
  };
  project(k.wq, k.conv_q, q_, 0, "rda_q_conv");
  project(k.wk, k.conv_k, k_, 1, "rda_k_conv");
  project(k.wv, k.conv_v, v_, 2, "rda_v_conv");

  // Decay gate: x = f_b(f_a(cur)) + dt_bias; g = lower_bound * sigmoid(-x * a),
  // with a broadcast over the head's channels.
  MatVec(k.w_f_a, 0, x, std::span<float>(f_a_.data(), f_a_.size()));
  MatVec(k.w_f_b, 0, std::span<const float>(f_a_.data(), f_a_.size()),
         std::span<float>(gate_.data(), inner));
  ReadVector(k.dt_bias, dt_bias_.data());
  ReadVector(k.a, a_.data());
  for (std::size_t h = 0; h < heads; ++h) {
    for (std::size_t i = 0; i < hd; ++i) {
      const std::size_t idx = h * hd + i;
      gate_[idx] = c_.kda_gate_lower_bound *
                   Sigmoid(-((gate_[idx] + dt_bias_[idx]) * a_[h]));
    }
  }
  Emit(block, "rda_g1", gate_.data(), inner);

  // Erase gate softplus(-beta), write gate softplus(-(beta + delta)): the
  // write/erase ratio is folded into V. beta itself is sigmoid(beta).
  MatVec(k.w_beta, 0, x, std::span<float>(beta_.data(), heads));
  MatVec(k.w_rda, 0, x, std::span<float>(delta_.data(), heads));
  for (std::size_t h = 0; h < heads; ++h) {
    const float erase = Softplus(-beta_[h]);
    const float write = Softplus(-(beta_[h] + delta_[h]));
    vfac_[h] = std::exp(erase - write);
  }
  for (std::size_t c = 0; c < inner; ++c) {
    v_[c] *= vfac_[c / hd];
  }
  Emit(block, "rda_v_scaled", v_.data(), inner);
  for (std::size_t h = 0; h < heads; ++h) {
    beta_[h] = Sigmoid(beta_[h]);
  }
  Emit(block, "rda_beta", beta_.data(), heads);

  // q and k are L2-normalized per head before the scan; v is not.
  for (std::size_t h = 0; h < heads; ++h) {
    L2Norm(q_.data() + h * hd, hd, 1e-6F);
    L2Norm(k_.data() + h * hd, hd, 1e-6F);
  }
  MatVec(k.w_g, 0, x, std::span<float>(g2_.data(), inner));

  // Delta-rule scan in the reference engine's four-phase order. State is
  // S[i][j] (i key, j value) stored as s[h][j][i].
  const float scan_scale = 1.0F / std::sqrt(static_cast<float>(hd));
  for (std::size_t h = 0; h < heads; ++h) {
    float* S = s.state.data() + h * hd * hd;
    const float* qh = q_.data() + h * hd;
    const float* kh = k_.data() + h * hd;
    const float* vh = v_.data() + h * hd;
    const float* gh = gate_.data() + h * hd;
    const float beta = beta_[h];
    // Phase 1: decay, per key channel.
    for (std::size_t i = 0; i < hd; ++i) {
      decay_[i] = std::exp(gh[i]);
    }
    for (std::size_t j = 0; j < hd; ++j) {
      float* row = S + j * hd;
      for (std::size_t i = 0; i < hd; ++i) {
        row[i] *= decay_[i];
      }
    }
    // Phase 2: read the decayed state.
    for (std::size_t j = 0; j < hd; ++j) {
      const float* row = S + j * hd;
      double sum = 0.0;
      for (std::size_t i = 0; i < hd; ++i) {
        sum += static_cast<double>(row[i] * kh[i]);
      }
      delta_v_[j] = (vh[j] - static_cast<float>(sum)) * beta;
    }
    // Phase 3: accumulate the outer product.
    for (std::size_t j = 0; j < hd; ++j) {
      float* row = S + j * hd;
      const float d = delta_v_[j];
      for (std::size_t i = 0; i < hd; ++i) {
        row[i] += kh[i] * d;
      }
    }
    // Phase 4: read the post-update state.
    for (std::size_t j = 0; j < hd; ++j) {
      const float* row = S + j * hd;
      double sum = 0.0;
      for (std::size_t i = 0; i < hd; ++i) {
        sum += static_cast<double>(row[i] * qh[i]);
      }
      o_[h * hd + j] = static_cast<float>(sum) * scan_scale;
    }
  }
  Emit(block, "rda_scan_out", o_.data(), inner);

  // Output gate: RMSNorm(o) * sigmoid(g2), then the output projection.
  ReadVector(k.o_norm, o_norm_.data());
  for (std::size_t h = 0; h < heads; ++h) {
    RmsNorm(o_.data() + h * hd, o_norm_.data(), hd, c_.rms_eps);
  }
  Emit(block, "rda_g2", g2_.data(), inner);
  Emit(block, "rda_normed", o_.data(), inner);
  for (std::size_t c = 0; c < inner; ++c) {
    o_[c] *= Sigmoid(g2_[c]);
  }
  MatVec(k.wo, 0, std::span<const float>(o_.data(), inner), out);
  Emit(block, "rda_out", out.data(), c_.hidden_size);
}

// ---------------------------------------------------------------------------
// Absorbed MLA, NoPE, over an F16 latent cache.
// ---------------------------------------------------------------------------
void ReferenceModel::MlaLayer(const MlaWeights& m, MlaState& s,
                              std::uint32_t block, std::span<const float> x,
                              std::span<float> out) {
  const std::size_t heads = c_.num_heads;
  const std::size_t dk = c_.key_length_mla;
  const std::size_t dv = c_.value_length_mla;
  const std::size_t rot = c_.rotary_dim;
  const std::size_t nope = c_.MlaQkNopeDim();
  const std::size_t kvl = c_.kv_lora_rank;
  const std::size_t kva = c_.MlaKvAOutDim();
  const float scale = 1.0F / std::sqrt(static_cast<float>(dk));

  // q = Wq_a cur; RMSNorm with the latent epsilon; Wq_b gives [heads][dk].
  MatVec(m.wq_a, 0, x, std::span<float>(q_a_.data(), q_a_.size()));
  ReadVector(m.q_a_norm, q_a_norm_.data());
  RmsNorm(q_a_.data(), q_a_norm_.data(), q_a_.size(), c_.latent_norm_eps);
  Emit(block, "mla_q_norm", q_a_.data(), q_a_.size());
  MatVec(m.wq_b, 0, std::span<const float>(q_a_.data(), q_a_.size()),
         std::span<float>(q_all_.data(), q_all_.size()));

  // kv = Wkv_a_mqa cur: the latent is normalized, the extra dims stay raw
  // (NoPE: never rotated).
  MatVec(m.wkv_a_mqa, 0, x, std::span<float>(kv_.data(), kv_.size()));
  std::copy_n(kv_.data(), kvl, latent_.data());
  std::copy_n(kv_.data() + kvl, rot, extra_.data());
  ReadVector(m.kv_a_norm, kv_a_norm_.data());
  RmsNorm(latent_.data(), kv_a_norm_.data(), kvl, c_.latent_norm_eps);
  Emit(block, "mla_kv_norm", latent_.data(), kvl);

  // Cache append: k = [latent | extra] rounded to F16, then read back.
  s.cache.resize((static_cast<std::size_t>(position_) + 1) * kva);
  std::uint16_t* row =
      s.cache.data() + static_cast<std::size_t>(position_) * kva;
  for (std::size_t i = 0; i < kvl; ++i) {
    row[i] = quant::FloatToFp16(latent_[i]);
  }
  for (std::size_t i = 0; i < rot; ++i) {
    row[kvl + i] = quant::FloatToFp16(extra_[i]);
  }
  // cache_f32_ is scratch shared by every MLA layer, while s.cache is the
  // layer's own F16 cache, so the whole f32 view must be rebuilt from this
  // layer's rows: refreshing only the new row would leave the previously
  // visited MLA layer's rows (a different projection of the same text) in
  // front of the attention.
  const std::size_t n_pos = static_cast<std::size_t>(position_) + 1;
  cache_f32_.resize(n_pos * kva);
  for (std::size_t p = 0; p < n_pos; ++p) {
    for (std::size_t i = 0; i < kva; ++i) {
      cache_f32_[p * kva + i] = quant::Fp16ToFloat(s.cache[p * kva + i]);
    }
  }

  // Absorb the non-rotated query part: q_abs[h] = wk_b[h]^T q_nope[h].
  for (std::size_t h = 0; h < heads; ++h) {
    const std::span<const float> q_nope(q_all_.data() + h * dk, nope);
    for (std::size_t r = 0; r < kvl; ++r) {
      q_abs_[h * kvl + r] = DotRow(m.wk_b, h, r, q_nope);
    }
  }

  // One softmax over positions per head; the value at every position is the
  // 512-wide latent of the cache, shared across heads.
  scores_.resize(n_pos);
  for (std::size_t h = 0; h < heads; ++h) {
    std::copy_n(q_abs_.data() + h * kvl, kvl, q_cat_.data());
    std::copy_n(q_all_.data() + h * dk + nope, rot, q_cat_.data() + kvl);
    float mx = -std::numeric_limits<float>::infinity();
    for (std::size_t p = 0; p < n_pos; ++p) {
      const float* kf = cache_f32_.data() + p * kva;
      double sum = 0.0;
      for (std::size_t i = 0; i < kva; ++i) {
        sum += static_cast<double>(q_cat_[i] * kf[i]);
      }
      scores_[p] = static_cast<float>(sum) * scale;
      mx = std::max(mx, scores_[p]);
    }
    double denom = 0.0;
    for (std::size_t p = 0; p < n_pos; ++p) {
      scores_[p] = std::exp(scores_[p] - mx);
      denom += static_cast<double>(scores_[p]);
    }
    const float inv = static_cast<float>(1.0 / denom);
    for (std::size_t p = 0; p < n_pos; ++p) {
      scores_[p] *= inv;
    }
    for (std::size_t i = 0; i < kvl; ++i) {
      double sum = 0.0;
      for (std::size_t p = 0; p < n_pos; ++p) {
        sum += static_cast<double>(scores_[p] * cache_f32_[p * kva + i]);
      }
      out_latent_[i] = static_cast<float>(sum);
    }
    // Attention output in the latent basis, before wv_b (llama's FLASH_ATTN_EXT
    // result, an unnamed {512, 40, 37} node between the cache and attn_v_b).
    Emit(block, "mla_v", out_latent_.data(), kvl);
    // De-absorb the value side: head_out[h] = wv_b[h]^T out_latent.
    for (std::size_t r = 0; r < dv; ++r) {
      head_out_[h * dv + r] =
          DotRow(m.wv_b, h, r, std::span<const float>(out_latent_.data(), kvl));
    }
  }
  Emit(block, "mla_attn_out", head_out_.data(), head_out_.size());

  // Per-channel output gate, then the output projection.
  MatVec(m.wqkv_gate, 0, x, std::span<float>(ml_gate_.data(), ml_gate_.size()));
  for (std::size_t c = 0; c < head_out_.size(); ++c) {
    head_out_[c] *= Sigmoid(ml_gate_[c]);
  }
  Emit(block, "mla_gated", head_out_.data(), head_out_.size());
  MatVec(m.wo, 0, std::span<const float>(head_out_.data(), head_out_.size()),
         out);
}

// ---------------------------------------------------------------------------
// Feed forward.
// ---------------------------------------------------------------------------
void ReferenceModel::SituFfn(const FfnWeights& f, std::span<const float> x,
                             std::span<float> out, std::uint32_t block) {
  const std::size_t ff = static_cast<std::size_t>(f.gate.rows);
  const float inv_beta = 1.0F / c_.situ_beta;
  const float inv_lb = 1.0F / c_.situ_linear_beta;

  MatVec(f.up, 0, x, std::span<float>(ff_up_.data(), ff));
  MatVec(f.gate, 0, x, std::span<float>(ff_gate_.data(), ff));
  Emit(block, "ffn_up", ff_up_.data(), ff);
  Emit(block, "ffn_gate", ff_gate_.data(), ff);
  // act = beta * tanh(g / beta) * sigmoid(g); u = lb * tanh(up / lb).
  for (std::size_t i = 0; i < ff; ++i) {
    const float g = ff_gate_[i];
    float act = std::tanh(g * inv_beta) * c_.situ_beta;
    act *= Sigmoid(g);
    const float u = std::tanh(ff_up_[i] * inv_lb) * c_.situ_linear_beta;
    ff_h_[i] = act * u;
  }
  Emit(block, "ffn_situ", ff_h_.data(), ff);
  MatVec(f.down, 0, std::span<const float>(ff_h_.data(), ff), out);
  Emit(block, "ffn_out", out.data(), out.size());
}

void ReferenceModel::MoeFfn(const MoeWeights& m, std::span<const float> x,
                            std::span<float> out, std::uint32_t block) {
  const std::size_t E = c_.expert_count;
  const std::size_t K = c_.expert_used_count;
  const std::size_t ff = c_.expert_ffn_length;
  const float inv_beta = 1.0F / c_.situ_beta;
  const float inv_lb = 1.0F / c_.situ_linear_beta;

  // Router: sigmoid of the raw logit; the bias steers selection only.
  MatVec(m.gate_inp, 0, x, std::span<float>(sel_.data(), E));
  Emit(block, "ffn_moe_logits", sel_.data(), E);
  for (std::size_t e = 0; e < E; ++e) {
    probs_[e] = Sigmoid(sel_[e]);
  }
  Emit(block, "ffn_moe_probs", probs_.data(), E);
  ReadVector(m.probs_bias, probs_bias_.data());
  for (std::size_t e = 0; e < E; ++e) {
    sel_[e] = probs_[e] + probs_bias_[e];
  }
  Emit(block, "ffn_moe_probs_biased", sel_.data(), E);

  // Descending selection score; equal scores keep the lower id.
  for (std::size_t e = 0; e < E; ++e) {
    expert_order_[e] = static_cast<std::uint32_t>(e);
  }
  std::stable_sort(
      expert_order_.begin(), expert_order_.end(),
      [&](std::uint32_t a, std::uint32_t b) { return sel_[a] > sel_[b]; });
  if (trace_) {
    std::vector<float> ids(K);
    for (std::size_t j = 0; j < K; ++j) {
      ids[j] = static_cast<float>(expert_order_[j]);
    }
    Emit(block, "ffn_moe_topk", ids.data(), K);
  }

  // Weights: the unbiased scores of the selected experts, normalized by
  // their sum plus the router epsilon. The scale of 1 is a no-op.
  double wsum = 0.0;
  for (std::size_t j = 0; j < K; ++j) {
    wsum += static_cast<double>(probs_[expert_order_[j]]);
  }
  const float denom =
      static_cast<float>(wsum) * 1.0F + Config::kExpertWeightsNormEps;
  for (std::size_t j = 0; j < K; ++j) {
    expert_w_[j] = probs_[expert_order_[j]] / denom;
  }

  // The experts in selection order; the router weight multiplies after the
  // down projection and the outputs are added in that order.
  std::fill(out.begin(), out.end(), 0.0F);
  for (std::size_t j = 0; j < K; ++j) {
    const std::uint64_t e = expert_order_[j];
    MatVec(m.gate_exps, e, x, std::span<float>(ff_gate_.data(), ff));
    MatVec(m.up_exps, e, x, std::span<float>(ff_up_.data(), ff));
    if (trace_) {
      // llama.cpp's callback emits every selected expert's gate/up/down
      // as an expert-slot tensor ({n_ff, 6, T}); name the per-expert traces
      // with the expert id so a dump can pair them after sorting by id.
      char ename[32];
      std::snprintf(ename, sizeof(ename), "ffn_moe_gate_e%llu",
                    static_cast<unsigned long long>(e));
      Emit(block, ename, ff_gate_.data(), ff);
      std::snprintf(ename, sizeof(ename), "ffn_moe_up_e%llu",
                    static_cast<unsigned long long>(e));
      Emit(block, ename, ff_up_.data(), ff);
    }
    if (trace_ && j + 1 == K) {
      Emit(block, "ffn_moe_gate", ff_gate_.data(), ff);
      Emit(block, "ffn_moe_up", ff_up_.data(), ff);
    }
    for (std::size_t i = 0; i < ff; ++i) {
      const float g = ff_gate_[i];
      float act = std::tanh(g * inv_beta) * c_.situ_beta;
      act *= Sigmoid(g);
      const float u = std::tanh(ff_up_[i] * inv_lb) * c_.situ_linear_beta;
      ff_h_[i] = act * u;
    }
    if (trace_) {
      char ename[32];
      std::snprintf(ename, sizeof(ename), "ffn_moe_situ_e%llu",
                    static_cast<unsigned long long>(e));
      Emit(block, ename, ff_h_.data(), ff);
    }
    MatVec(m.down_exps, e, std::span<const float>(ff_h_.data(), ff),
           std::span<float>(ff_down_.data(), out.size()));
    if (trace_) {
      // The down output before the router weight (llama.cpp's ffn_moe_down,
      // llama-graph.cpp:2708, precedes ggml_mul with the router weights).
      char ename[32];
      std::snprintf(ename, sizeof(ename), "ffn_moe_down_e%llu",
                    static_cast<unsigned long long>(e));
      Emit(block, ename, ff_down_.data(), out.size());
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
      ff_down_[i] *= expert_w_[j];
    }
    if (trace_ && j + 1 == K) {
      Emit(block, "ffn_moe_down", ff_down_.data(), out.size());
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
      if (j == 0) {
        out[i] = ff_down_[i];
      } else {
        out[i] = out[i] + ff_down_[i];
      }
    }
  }
  Emit(block, "ffn_moe_out", out.data(), out.size());

  // Shared expert: a dense SiTU FFN, never routed, added unweighted. Its
  // SituFfn traces ffn_up / ffn_gate / ffn_situ / ffn_out like the reference
  // engine does for the shared path.
  SituFfn(m.shared, x, std::span<float>(ff_down_.data(), out.size()), block);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = out[i] + ff_down_[i];
  }
}

// ---------------------------------------------------------------------------
// One token through the whole trunk.
// ---------------------------------------------------------------------------
bool ReferenceModel::Step(std::int32_t token, std::vector<float>& logits,
                          std::string* error_msg) {
  const std::size_t H = c_.hidden_size;
  const std::size_t hc = c_.hc_count;
  if (position_ >= max_context_) {
    if (error_msg != nullptr) {
      *error_msg = "context length exceeded";
    }
    return false;
  }
  if (token < 0 || static_cast<std::uint32_t>(token) >= c_.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg = "token id out of vocabulary";
    }
    return false;
  }

  DequantizeRow(w_.token_embd, 0, static_cast<std::uint64_t>(token),
                emb_.data());
  Emit(static_cast<std::uint32_t>(-1), "inp_embd", emb_.data(), H);
  // Every stream starts as the embedding.
  for (std::size_t s = 0; s < hc; ++s) {
    std::copy_n(emb_.data(), H, streams_.data() + s * H);
  }

  // cur = sum_s x_s * pre_s, the terms added in stream order.
  auto mix_streams = [&] {
    for (std::size_t d = 0; d < H; ++d) {
      float sum = streams_[d] * pre_[0];
      for (std::size_t s = 1; s < hc; ++s) {
        sum = sum + streams_[s * H + d] * pre_[s];
      }
      cur_[d] = sum;
    }
  };

  for (std::uint32_t il = 0; il < c_.block_count; ++il) {
    const LayerWeights& l = w_.layers[il];

    HcPre(l.hc_attn, streams_.data(), il, "attn");
    mix_streams();
    ReadVector(l.attn_norm, tail_.data());
    RmsNorm(cur_.data(), tail_.data(), H, c_.rms_eps);
    Emit(il, "attn_norm", cur_.data(), H);

    if (l.mla) {
      MlaLayer(l.mla_w, mla_[il], il, std::span<const float>(cur_.data(), H),
               std::span<float>(branch_.data(), H));
    } else {
      RdaLayer(l.rda, rda_[il], il, std::span<const float>(cur_.data(), H),
               std::span<float>(branch_.data(), H));
    }
    HcPost(streams_.data(), branch_.data(), streams_out_.data());
    std::swap(streams_, streams_out_);
    Emit(il, "hc_attn_out", streams_.data(), hc * H);

    HcPre(l.hc_ffn, streams_.data(), il, "ffn");
    mix_streams();
    ReadVector(l.ffn_norm, tail_.data());
    RmsNorm(cur_.data(), tail_.data(), H, c_.rms_eps);
    Emit(il, "ffn_norm", cur_.data(), H);

    if (il < c_.leading_dense_block_count) {
      SituFfn(l.dense, std::span<const float>(cur_.data(), H),
              std::span<float>(branch_.data(), H), il);
    } else {
      MoeFfn(l.moe, std::span<const float>(cur_.data(), H),
             std::span<float>(branch_.data(), H), il);
    }
    HcPost(streams_.data(), branch_.data(), streams_out_.data());
    std::swap(streams_, streams_out_);
    Emit(il, "l_out", streams_.data(), hc * H);
  }

  // The head reads the mean of the streams: the sum in stream order, then
  // the 1/hc scale.
  for (std::size_t d = 0; d < H; ++d) {
    float sum = streams_[d];
    for (std::size_t s = 1; s < hc; ++s) {
      sum = sum + streams_[s * H + d];
    }
    tail_[d] = sum * (1.0F / static_cast<float>(hc));
  }
  Emit(static_cast<std::uint32_t>(-1), "result_norm_input", tail_.data(), H);
  ReadVector(w_.output_norm, cur_.data());
  RmsNorm(tail_.data(), cur_.data(), H, c_.rms_eps);
  Emit(static_cast<std::uint32_t>(-1), "result_norm", tail_.data(), H);

  logits.resize(c_.vocab_size);
  {
    const std::int64_t vocab = static_cast<std::int64_t>(c_.vocab_size);
    float* out = logits.data();
    const float* x = tail_.data();
    static thread_local std::vector<float> xq;
    QuantizeActivation(w_.output, std::span<const float>(x, H), xq);
    const std::span<const float> q(xq.data(), xq.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t t = 0; t < vocab; ++t) {
      out[t] = DotRowQuantized(w_.output, 0, static_cast<std::uint64_t>(t), q);
    }
  }
  Emit(static_cast<std::uint32_t>(-1), "result_output", logits.data(),
       logits.size());

  ++position_;
  return true;
}

}  // namespace superroc::models::raon1
