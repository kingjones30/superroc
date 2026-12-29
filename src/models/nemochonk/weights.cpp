#include "src/models/nemochonk/weights.hpp"

#include <string>
#include <unordered_set>
#include <utility>

#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::models::nemochonk {
namespace {

using core::GgmlType;

/// The GDP mixer's three Householder sub-steps per token (CONTRACT section
/// 3); no metadata key carries it.
constexpr std::uint64_t kGdpSubSteps = 3;

/// Storage types the engine reads: F32 for the norms and the routers, Q8_0 for
/// the dense matrices of the Q8_0 artifact, MXFP4 for the routed experts, the
/// two ROCmFP4 chassis types the 4-bit artifact stores its projections in and
/// ROCmFP5 for the 5.25-bit dense matrices (the device kernels decode every
/// one of them from the packed blocks).
bool IsSupportedType(GgmlType type) {
  return type == GgmlType::kF32 || type == GgmlType::kQ8_0 ||
         type == GgmlType::kMXFP4 || type == GgmlType::kQ4_0_ROCMFP4 ||
         type == GgmlType::kQ4_0_ROCMFP4_FAST ||
         type == GgmlType::kQ5_0_ROCMFP5;
}

/// Storage types the routed experts run as: MXFP4 pairs on this family's own
/// kernels, every other type here on the shared expert path. Neither reads
/// ROCmFP4 experts.
bool IsExpertType(GgmlType type) {
  switch (type) {
    case GgmlType::kQ4_0:
    case GgmlType::kQ4_1:
    case GgmlType::kQ5_0:
    case GgmlType::kQ5_1:
    case GgmlType::kQ8_0:
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kIQ4_NL:
    case GgmlType::kIQ4_XS:
    case GgmlType::kMXFP4:
    case GgmlType::kNVFP4:
      return true;
    default:
      return false;
  }
}

/// The failure message for a quantized row whose width is not block
/// aligned, or empty when the geometry binds. F32 rows are never block
/// structured.
std::string RowAlignmentError(GgmlType type, std::uint64_t cols,
                              std::string_view name) {
  if (type != GgmlType::kF32 &&
      quant::EncodedSizeBytes(type, static_cast<std::size_t>(cols)) == 0) {
    return std::string(name) + " has a row width that is not block aligned";
  }
  return {};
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
  /// the innermost dimension first (GGUF ne order). Every tensor is bound
  /// once: a second binding of the same name fails. The routed experts take
  /// the wider expert type set; everything else takes the dense set.
  TensorRef Get(std::string_view name, std::initializer_list<std::uint64_t> ne,
                bool expert = false) {
    const auto* info = gguf.FindTensor(name);
    if (info == nullptr) {
      Fail("missing tensor " + std::string(name));
      return {};
    }
    if (!bound.insert(info->name).second) {
      Fail(std::string(name) + " is bound twice");
      return {};
    }
    if (expert ? !IsExpertType(info->type) : !IsSupportedType(info->type)) {
      Fail(std::string(name) + " has unsupported type " +
           std::string(core::ToString(info->type)) +
           (expert ? std::string("; ") + kExpertTypesText : ""));
      return {};
    }
    // GGUF keeps trailing unit dimensions on tensors the converter wrote in
    // 3-D or 4-D; they do not move a single element, so ignore them when
    // counting dimensions.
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
    // A quantized row whose width is not block aligned would bind with a
    // zero RowBytes: fail closed here with the tensor's name.
    if (const std::string misaligned =
            RowAlignmentError(info->type, info->dimensions[0], name);
        !misaligned.empty()) {
      Fail(misaligned);
      return {};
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

  /// Binds a 1-D F32 parameter.
  VectorRef Vec(std::string_view name, std::uint64_t n) {
    VectorRef v;
    v.tensor = Get(name, {n});
    if (v.empty()) {
      return {};
    }
    if (v.tensor.type != GgmlType::kF32) {
      Fail(std::string(name) + " has type " +
           std::string(core::ToString(v.tensor.type)) + ", expected F32");
      return {};
    }
    return v;
  }

  /// Binds an F32 matrix (the stream mixer, the convolution taps).
  TensorRef MatrixF32(std::string_view name,
                      std::initializer_list<std::uint64_t> ne) {
    TensorRef t = Get(name, ne);
    if (t.empty()) {
      return {};
    }
    if (t.type != GgmlType::kF32) {
      Fail(std::string(name) + " has type " +
           std::string(core::ToString(t.type)) + ", expected F32");
      return {};
    }
    return t;
  }
};

}  // namespace

ExpertPath ExpertPathFor(GgmlType up, GgmlType down) noexcept {
  if (!IsExpertType(up) || !IsExpertType(down)) {
    return ExpertPath::kRefused;
  }
  return up == GgmlType::kMXFP4 && down == GgmlType::kMXFP4
             ? ExpertPath::kOwnKernels
             : ExpertPath::kShared;
}

std::size_t TensorRef::RowBytes() const noexcept {
  // EncodedSizeBytes covers F32 directly and falls through to QuantizedRowBytes
  // for the block formats (Q8_0, MXFP4), returning 0 when the count is not
  // block aligned.
  return quant::EncodedSizeBytes(type, static_cast<std::size_t>(cols));
}

std::string RowAlignmentErrorOf(const TensorRef& ref) {
  return RowAlignmentError(ref.type, ref.cols, ref.name);
}

std::optional<Weights> Weights::Bind(const core::GgufReader& gguf,
                                     const NemoChonkConfig& c,
                                     std::string* error_msg) {
  if (c.layers.size() != c.block_count ||
      c.feed_forward_lengths.size() != c.block_count ||
      c.expert_feed_forward_lengths.size() != c.block_count) {
    if (error_msg != nullptr) {
      *error_msg = "config is not a parsed nemochonk config";
    }
    return std::nullopt;
  }

  Binder b{gguf, error_msg, true, {}};

  const std::uint64_t H = c.hidden_size;
  const std::uint64_t V = c.vocab_size;
  const std::uint64_t S = c.hyper_connection_count;
  const std::uint64_t G = c.ssm_group_count;
  const std::uint64_t DK = c.ssm_state_size;
  const std::uint64_t DV = G == 0 ? 0 : c.ssm_inner_size / G;
  const std::uint64_t NH = c.num_heads;
  const std::uint64_t KD = c.key_length;
  const std::uint64_t VD = c.value_length;
  const std::uint64_t IH = c.indexer_heads;
  const std::uint64_t IK = c.indexer_key_length;
  const std::uint64_t E = c.expert_count;
  const std::uint64_t L = c.moe_latent_size;

  Weights w;
  w.config = c;
  w.token_embd = b.Get("token_embd.weight", {H, V});
  w.output = b.Get("output.weight", {H, V});
  // The output head reads Q8_0 rows; it has no 5.25-bit kernel.
  if (w.output.type == GgmlType::kQ5_0_ROCMFP5) {
    b.Fail(
        "the output matrix stores ROCmFP5 weights, which the output head "
        "does not read");
  }
  w.output_norm = b.Vec("output_norm.weight", H);
  w.hc_head_read = b.Vec("hc_head_read.weight", S);

  w.layers.resize(c.block_count);
  for (std::uint32_t i = 0; i < c.block_count; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    LayerWeights* out = &w.layers[i];
    out->mtp = c.IsMtp(i);
    out->mixer =
        c.IsGdp(i) ? NemoChonkMixerKind::kGdp : NemoChonkMixerKind::kDsa;
    out->ffn = out->mtp ? NemoChonkFfnKind::kMoe : NemoChonkFfnKind::kNone;
    if (!out->mtp) {
      const NemoChonkLayer* layer = c.Layer(i);
      if (layer != nullptr) {
        out->ffn = layer->ffn;
      }
    }

    out->attn_norm = b.Vec(p + "attn_norm.weight", H);

    if (out->mixer == NemoChonkMixerKind::kGdp) {
      out->gdp.attn_q = b.Get(p + "attn_q.weight", {H, G * DK});
      out->gdp.attn_k = b.Get(p + "attn_k.weight", {H, kGdpSubSteps * G * DK});
      out->gdp.attn_v = b.Get(p + "attn_v.weight", {H, kGdpSubSteps * G * DV});
      out->gdp.ssm_conv1d =
          b.MatrixF32(p + "ssm_conv1d.weight",
                      {c.ssm_conv_kernel, (G * DK) + (kGdpSubSteps * G * DK) +
                                              (kGdpSubSteps * G * DV)});
      out->gdp.ssm_a = b.Vec(p + "ssm_a.weight", G);
      out->gdp.ssm_dt = b.Vec(p + "ssm_dt.bias", G);
      out->gdp.ssm_alpha = b.Get(p + "ssm_alpha.weight", {H, G});
      out->gdp.ssm_beta = b.Get(p + "ssm_beta.weight", {H, kGdpSubSteps * G});
      out->gdp.attn_gate = b.Get(p + "attn_gate.weight", {H, G * DV});
      out->gdp.attn_output = b.Get(p + "attn_output.weight", {G * DV, H});
      out->gdp.ssm_norm = b.Vec(p + "ssm_norm.weight", G * DV);
    } else {
      out->dsa.attn_q = b.Get(p + "attn_q.weight", {H, NH * KD});
      out->dsa.attn_k = b.Get(p + "attn_k.weight", {H, KD});
      out->dsa.attn_v = b.Get(p + "attn_v.weight", {H, VD});
      out->dsa.attn_output = b.Get(p + "attn_output.weight", {NH * VD, H});
      out->dsa.indexer_attn_k = b.Get(p + "indexer.attn_k.weight", {H, IK});
      out->dsa.indexer_attn_q_b =
          b.Get(p + "indexer.attn_q_b.weight", {H, IH * IK});
      out->dsa.indexer_proj = b.MatrixF32(p + "indexer.proj.weight", {H, IH});
      out->dsa.indexer_q_norm = b.Vec(p + "indexer.q_norm.weight", H);
      out->dsa.indexer_q_norm_bias = b.Vec(p + "indexer.q_norm.bias", H);
      out->dsa.indexer_k_norm = b.Vec(p + "indexer.k_norm.weight", IK);
      out->dsa.indexer_k_norm_bias = b.Vec(p + "indexer.k_norm.bias", IK);
    }

    // The MTP block has no residual streams and no per-site selectors.
    if (out->mtp) {
      out->mlp.ffn_norm = b.Vec(p + "ffn_norm.weight", H);
    } else {
      out->attn_hc.read = b.Vec(p + "hc_attn_read.weight", S);
      out->attn_hc.write = b.Vec(p + "hc_attn_write.weight", S);
      out->attn_hc.mix = b.MatrixF32(p + "hc_attn_mix.weight", {S, S});
      if (out->ffn != NemoChonkFfnKind::kNone) {
        out->ffn_hc.read = b.Vec(p + "hc_ffn_read.weight", S);
        out->ffn_hc.write = b.Vec(p + "hc_ffn_write.weight", S);
        out->ffn_hc.mix = b.MatrixF32(p + "hc_ffn_mix.weight", {S, S});
        out->mlp.ffn_norm = b.Vec(p + "ffn_norm.weight", H);
      }
    }

    if (out->ffn == NemoChonkFfnKind::kDense) {
      const std::uint64_t ff = c.feed_forward_lengths[i];
      out->mlp.ffn_up = b.Get(p + "ffn_up.weight", {H, ff});
      out->mlp.ffn_down = b.Get(p + "ffn_down.weight", {ff, H});
    } else if (out->ffn == NemoChonkFfnKind::kMoe) {
      const std::uint64_t ef = c.expert_feed_forward_lengths[i];
      const std::uint64_t shexp = ef * c.expert_shared_count;
      if (!out->mtp) {
        out->hc_moe_read = b.Vec(p + "hc_moe_read.weight", S);
      }
      out->mlp.ffn_pre_exp_norm = b.Vec(p + "ffn_pre_exp_norm.weight", H);
      out->mlp.ffn_up_exps = b.Get(p + "ffn_up_exps.weight", {L, ef, E}, true);
      out->mlp.ffn_down_exps =
          b.Get(p + "ffn_down_exps.weight", {ef, L, E}, true);
      out->mlp.ffn_up_shexp = b.Get(p + "ffn_up_shexp.weight", {H, shexp});
      out->mlp.ffn_down_shexp = b.Get(p + "ffn_down_shexp.weight", {shexp, H});
      out->mlp.ffn_gate_inp = b.MatrixF32(p + "ffn_gate_inp.weight", {H, E});
      out->mlp.exp_probs_b = b.Vec(p + "exp_probs_b.bias", E);
      out->mlp.ffn_latent_down = b.Get(p + "ffn_latent_down.weight", {H, L});
      out->mlp.ffn_latent_up = b.Get(p + "ffn_latent_up.weight", {L, H});
      out->mlp.ffn_routed_norm = b.Vec(p + "ffn_routed_norm.weight", L);
    }

    if (out->mtp) {
      out->nextn_enorm = b.Vec(p + "nextn.enorm.weight", H);
      out->nextn_hnorm = b.Vec(p + "nextn.hnorm.weight", H);
      out->nextn_shared_head_norm =
          b.Vec(p + "nextn.shared_head_norm.weight", H);
      out->nextn_eh_proj = b.Get(p + "nextn.eh_proj.weight", {2 * H, H});
    }
  }

  // Every tensor of the file must be bound: an unknown tensor means the
  // graph and the artifact disagree.
  if (b.ok) {
    for (const auto& info : gguf.GetTensors()) {
      if (b.bound.find(info.name) == b.bound.end()) {
        b.Fail("tensor " + std::string(info.name) +
               " is in the file but not bound by the nemochonk graph");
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

}  // namespace superroc::models::nemochonk
