#include "src/models/raon1/weights.hpp"

#include <string>
#include <unordered_set>
#include <utility>

#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::models::raon1 {
namespace {

using core::GgmlType;

/// Storage types the two Raon artifacts use: the Q4_K_M file mixes BF16,
/// F32, Q4_K, Q5_0, Q6_K and Q8_0; the Q8_0 file only Q8_0, F32 and BF16.
bool IsSupportedType(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
    case GgmlType::kBF16:
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_0:
    case GgmlType::kQ6_K:
    case GgmlType::kQ8_0:
      return true;
    default:
      return false;
  }
}

struct Binder {
  const core::GgufReader& gguf;
  std::string* error;
  bool ok{true};
  std::unordered_set<std::string_view> bound;

  void Fail(std::string message) {
    if (ok && error != nullptr) {
      *error = std::move(message);
    }
    ok = false;
  }

  /// Binds `name` and requires it to have exactly the given dimensions, with
  /// the innermost dimension first (GGUF ne order).
  TensorRef Get(std::string_view name,
                std::initializer_list<std::uint64_t> ne) {
    const auto* info = gguf.FindTensor(name);
    if (info == nullptr) {
      Fail("missing tensor " + std::string(name));
      return {};
    }
    bound.insert(info->name);
    if (!IsSupportedType(info->type)) {
      Fail(std::string(name) + " has unsupported type " +
           std::string(core::ToString(info->type)));
      return {};
    }
    // GGUF keeps trailing unit dimensions on tensors the converter wrote in
    // 3-D or 4-D (e.g. the RDA conv weight is [kernel, 1, inner, 1]); they do
    // not move a single element, so ignore them when counting dimensions.
    std::size_t file_dims = info->dimensions.size();
    while (file_dims > 1 && info->dimensions[file_dims - 1] == 1) {
      --file_dims;
    }
    if (file_dims != ne.size()) {
      Fail(std::string(name) + " has " +
           std::to_string(info->dimensions.size()) + " dimensions, expected " +
           std::to_string(ne.size()));
      return {};
    }
    std::uint64_t i = 0;
    for (const auto want : ne) {
      if (info->dimensions[i] != want) {
        Fail(std::string(name) + " dimension " + std::to_string(i) + " is " +
             std::to_string(info->dimensions[i]) + ", expected " +
             std::to_string(want));
        return {};
      }
      ++i;
    }
    TensorRef ref;
    ref.data = info->data;
    ref.type = info->type;
    ref.cols = info->dimensions[0];
    ref.rows = ne.size() > 1 ? info->dimensions[1] : 1;
    ref.experts = ne.size() > 2 ? info->dimensions[2] : 1;
    ref.name = info->name;
    return ref;
  }

  /// Binds a 1-D parameter.
  VectorRef Vec(std::string_view name, std::uint64_t n) {
    VectorRef v;
    v.tensor = Get(name, {n});
    return v;
  }

  /// Re-views a validated [kernel, 1, inner] conv weight as the 2-D
  /// [kernel, inner] matrix it already is, so row d of it yields the kernel
  /// taps for channel d (GGUF ne order puts ne[0] fastest: element (c, 0, d)
  /// of [kc, 1, inner] sits at flat index c + kc*d, which is row d of a
  /// [kc, inner] matrix).
  static TensorRef AsConvTaps(TensorRef t, std::uint64_t kc) {
    const std::uint64_t inner = t.ElementCount() / kc;
    t.cols = kc;
    t.rows = inner;
    t.experts = 1;
    return t;
  }

  /// Re-views a multi-dimensional tensor as a flat 1-D vector of `n`
  /// elements. Used for ssm_a, which may be stored as [1, n_head].
  static TensorRef AsFlatVector(TensorRef t, std::uint64_t n) {
    t.cols = n;
    t.rows = 1;
    t.experts = 1;
    return t;
  }
};

}  // namespace

std::size_t TensorRef::RowBytes() const noexcept {
  // EncodedSizeBytes covers the dense types (F32/BF16) directly and falls
  // through to QuantizedRowBytes for the block formats, returning 0 when the
  // element count is not block aligned.
  return quant::EncodedSizeBytes(type, static_cast<std::size_t>(cols));
}

std::optional<ModelWeights> ModelWeights::Bind(const core::GgufReader& gguf,
                                               std::string* error_msg) {
  auto config = Config::FromGguf(gguf, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }
  const Config& c = *config;
  Binder b{gguf, error_msg, true, {}};

  const std::uint64_t H = c.hidden_size;
  const std::uint64_t V = c.vocab_size;
  const std::uint64_t heads = c.num_heads;
  const std::uint64_t inner = c.KdaInnerSize();
  const std::uint64_t hd = c.kda_head_dim;
  const std::uint64_t kc = c.ssm_conv_kernel;
  const std::uint64_t rank = c.ssm_time_step_rank;
  const std::uint64_t ql = c.q_lora_rank;
  const std::uint64_t kvl = c.kv_lora_rank;
  const std::uint64_t dk = c.key_length_mla;
  const std::uint64_t dv = c.value_length_mla;
  const std::uint64_t nope = c.MlaQkNopeDim();
  const std::uint64_t mix = c.HcMixDim();
  const std::uint64_t E = c.expert_count;
  const std::uint64_t ff = c.expert_ffn_length;
  const std::uint64_t sff = c.SharedFfnLength();

  ModelWeights w;
  w.config = c;
  w.token_embd = b.Get("token_embd.weight", {H, V});
  w.output_norm = b.Vec("output_norm.weight", H);
  w.output = b.Get("output.weight", {H, V});

  auto bind_hc = [&](const std::string& p, const char* site, HcWeights* out) {
    const std::string prefix = p + "hc_" + site + "_";
    out->fn = b.Get(prefix + "fn.weight", {H * c.hc_count, mix});
    out->base = b.Vec(prefix + "base.weight", mix);
    out->scale = b.Vec(prefix + "scale.weight", 4);
  };

  w.layers.resize(c.block_count);
  for (std::uint32_t i = 0; i < c.block_count; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    LayerWeights* out = &w.layers[i];
    out->mla = c.IsMla(i);
    out->attn_norm = b.Vec(p + "attn_norm.weight", H);
    out->ffn_norm = b.Vec(p + "ffn_norm.weight", H);
    bind_hc(p, "attn", &out->hc_attn);
    bind_hc(p, "ffn", &out->hc_ffn);

    if (out->mla) {
      MlaWeights& m = out->mla_w;
      m.wq_a = b.Get(p + "attn_q_a.weight", {H, ql});
      m.q_a_norm = b.Vec(p + "attn_q_a_norm.weight", ql);
      m.wq_b = b.Get(p + "attn_q_b.weight", {ql, heads * dk});
      m.wkv_a_mqa = b.Get(p + "attn_kv_a_mqa.weight", {H, c.MlaKvAOutDim()});
      m.kv_a_norm = b.Vec(p + "attn_kv_a_norm.weight", kvl);
      m.wk_b = b.Get(p + "attn_k_b.weight", {nope, kvl, heads});
      m.wv_b = b.Get(p + "attn_v_b.weight", {kvl, dv, heads});
      m.wqkv_gate = b.Get(p + "attn_gate.weight", {H, heads * dv});
      m.wo = b.Get(p + "attn_output.weight", {heads * dv, H});
    } else {
      RdaWeights& k = out->rda;
      k.wq = b.Get(p + "attn_q.weight", {H, inner});
      k.wk = b.Get(p + "attn_k.weight", {H, inner});
      k.wv = b.Get(p + "attn_v.weight", {H, inner});
      // The converter writes the conv weight as [kernel, 1, inner]; anything
      // else is rejected rather than guessed.
      auto conv = [&](std::string_view name) {
        TensorRef t = b.Get(p + std::string(name), {kc, 1, inner});
        if (t.empty()) {
          b.Fail(std::string(name) + " must have shape [" + std::to_string(kc) +
                 ", 1, " + std::to_string(inner) + "]");
          return TensorRef{};
        }
        return Binder::AsConvTaps(t, kc);
      };
      k.conv_q = conv("ssm_conv1d_q.weight");
      k.conv_k = conv("ssm_conv1d_k.weight");
      k.conv_v = conv("ssm_conv1d_v.weight");
      k.w_f_a = b.Get(p + "ssm_f_a.weight", {H, rank});
      k.w_f_b = b.Get(p + "ssm_f_b.weight", {rank, inner});
      k.w_beta = b.Get(p + "ssm_beta.weight", {H, heads});
      k.w_rda = b.Get(p + "ssm_rda.weight", {H, heads});
      // ssm_a is [n_head] in the released files; [1, n_head] is flattened.
      {
        const std::string name = p + "ssm_a";
        const auto* info = gguf.FindTensor(name);
        const bool flat = info != nullptr && info->dimensions.size() == 1 &&
                          info->dimensions[0] == heads;
        TensorRef a =
            b.Get(name, flat ? std::initializer_list<std::uint64_t>{heads}
                             : std::initializer_list<std::uint64_t>{1, heads});
        if (!a.empty() && a.rows != 1) {
          a = Binder::AsFlatVector(a, heads);
        }
        k.a.tensor = a;
      }
      k.dt_bias = b.Vec(p + "ssm_dt.bias", inner);
      k.w_g = b.Get(p + "ssm_g.weight", {H, inner});
      k.o_norm = b.Vec(p + "ssm_norm.weight", hd);
      k.wo = b.Get(p + "attn_output.weight", {inner, H});
    }

    if (i < c.leading_dense_block_count) {
      const std::uint64_t dff = c.feed_forward_length;
      out->dense.gate = b.Get(p + "ffn_gate.weight", {H, dff});
      out->dense.up = b.Get(p + "ffn_up.weight", {H, dff});
      out->dense.down = b.Get(p + "ffn_down.weight", {dff, H});
    } else {
      MoeWeights& m = out->moe;
      m.gate_inp = b.Get(p + "ffn_gate_inp.weight", {H, E});
      m.probs_bias = b.Vec(p + "exp_probs_b.bias", E);
      m.gate_exps = b.Get(p + "ffn_gate_exps.weight", {H, ff, E});
      m.up_exps = b.Get(p + "ffn_up_exps.weight", {H, ff, E});
      m.down_exps = b.Get(p + "ffn_down_exps.weight", {ff, H, E});
      m.shared.gate = b.Get(p + "ffn_gate_shexp.weight", {H, sff});
      m.shared.up = b.Get(p + "ffn_up_shexp.weight", {H, sff});
      m.shared.down = b.Get(p + "ffn_down_shexp.weight", {sff, H});
    }

    // The steering vector of the KRAFTON fork; bound, never read.
    if (gguf.HasTensor(p + "ffn_effort_steer.weight")) {
      out->effort_steer = b.Vec(p + "ffn_effort_steer.weight", H);
    }
  }

  // Every tensor of the file must be bound: an unknown tensor means the
  // graph and the artifact disagree.
  if (b.ok) {
    for (const auto& info : gguf.GetTensors()) {
      if (b.bound.find(info.name) == b.bound.end()) {
        b.Fail("tensor " + std::string(info.name) +
               " is in the file but not bound by the raon1 graph");
        break;
      }
    }
  }

  if (!b.ok) {
    return std::nullopt;
  }
  w.bound_tensors = b.bound.size();
  return w;
}

}  // namespace superroc::models::raon1
