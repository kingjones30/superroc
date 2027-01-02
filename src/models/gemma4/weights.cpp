#include "src/models/gemma4/weights.hpp"

#include <span>
#include <string>
#include <unordered_set>
#include <utility>

#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::models::gemma4 {
namespace {

using core::GgmlType;

/// Storage types the three 26B-A4B artifacts use: the Q8 file is
/// Q8_0_ROCMFPX with a Q8_0 embedding, the two Q4 files Q4_0_ROCMFP4 and
/// Q4_0_ROCMFP4_FAST with a Q6_K embedding; norms, the router and the scales
/// are F32. F16 covers an exact half-precision re-encoding of those weights,
/// used by the CPU reference check.
constexpr GgmlType kAcceptedTypes[] = {
    GgmlType::kF32,
    GgmlType::kF16,
    GgmlType::kQ8_0,
    GgmlType::kQ8_0_ROCMFPX,
    GgmlType::kQ6_K,
    GgmlType::kQ5_K,
    GgmlType::kQ4_K,
    GgmlType::kIQ4_NL,
    GgmlType::kIQ4_XS,
    GgmlType::kQ4_0_ROCMFP4,
    GgmlType::kQ4_0_ROCMFP4_FAST,
    GgmlType::kQ5_0_ROCMFP5,
};

/// One list for the gate and the conversion plan: IsSupportedType consults
/// the same accepted set the plan converts into.
bool IsSupportedType(GgmlType type) {
  for (const auto accepted : kAcceptedTypes) {
    if (accepted == type) {
      return true;
    }
  }
  return false;
}

/// The failure message for a quantized row whose width is not block
/// aligned, or empty when the geometry binds. F32/F16 rows are never block
/// structured.
std::string RowAlignmentError(GgmlType type, std::uint64_t cols,
                              std::string_view name) {
  if (type != GgmlType::kF32 && type != GgmlType::kF16 &&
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
  /// Plan mode: when set, Get notes an unaccepted-but-readable tensor with
  /// its ConversionTarget and counts it as fine instead of failing. Null in
  /// a real bind: nothing is planned and every refusal fails as before.
  std::vector<core::GgufReader::TensorConversion>* plan{nullptr};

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
      bool planned = false;
      if (plan != nullptr) {
        const std::span<const GgmlType> accepted(
            kAcceptedTypes, sizeof(kAcceptedTypes) / sizeof(kAcceptedTypes[0]));
        if (auto target =
                core::GgufReader::ConversionTarget(info->type, accepted);
            target.has_value() &&
            quant::EncodedSizeBytes(
                *target, static_cast<std::size_t>(info->dimensions[0])) != 0) {
          // The bind after the conversion re-checks the geometry; the plan
          // only needs the target to be expressible in whole rows.
          plan->push_back({std::string(name), *target});
          planned = true;
        }
      }
      if (!planned) {
        Fail(std::string(name) + " has unsupported type " +
             std::string(core::ToString(info->type)));
        return {};
      }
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
    // zero RowBytes: the upload then hands out a 1-byte device buffer for a
    // full-size tensor. Fail closed here with the tensor's name.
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

  /// Requires that `name` is not in the file.
  void Absent(std::string_view name, std::string_view why) {
    if (gguf.HasTensor(name)) {
      Fail(std::string(name) + " is in the file but " + std::string(why));
    }
  }
};

}  // namespace

std::size_t TensorRef::RowBytes() const noexcept {
  // EncodedSizeBytes covers F32 directly and falls through to
  // QuantizedRowBytes for the block formats, returning 0 when the element
  // count is not block aligned.
  return quant::EncodedSizeBytes(type, static_cast<std::size_t>(cols));
}

std::string RowAlignmentErrorOf(const TensorRef& ref) {
  return RowAlignmentError(ref.type, ref.cols, ref.name);
}

std::optional<Weights> Weights::Bind(const core::GgufReader& gguf,
                                     const Config& c, std::string* error_msg) {
  Binder b{gguf, error_msg, true, {}};

  const std::uint64_t H = c.hidden_size;
  const std::uint64_t V = c.vocab_size;
  const std::uint64_t F = c.feed_forward_length;
  const std::uint64_t E = c.expert_count;
  const std::uint64_t EF = c.expert_feed_forward_length;
  const std::uint64_t NQ = c.num_heads;

  Weights w;
  w.config = c;
  w.token_embd = b.Get("token_embd.weight", {H, V});
  w.output_norm = b.Vec("output_norm.weight", H);
  w.rope_freqs = b.Vec("rope_freqs.weight", c.rope_dimension_count / 2);

  w.layers.resize(c.block_count);
  for (std::uint32_t i = 0; i < c.block_count; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    LayerWeights* out = &w.layers[i];
    const bool full = c.IsFull(i);
    const std::uint64_t d = c.HeadDim(i);
    const std::uint64_t nkv = c.HeadCountKv(i);
    out->full = full;
    out->head_dim = static_cast<std::uint32_t>(d);
    out->head_count_kv = static_cast<std::uint32_t>(nkv);

    // Attention. A full-attention layer uses its keys as values and carries
    // no attn_v; one in the file means graph and artifact disagree.
    out->attn_norm = b.Vec(p + "attn_norm.weight", H);
    out->attn_q = b.Get(p + "attn_q.weight", {H, NQ * d});
    out->attn_k = b.Get(p + "attn_k.weight", {H, nkv * d});
    if (full) {
      b.Absent(p + "attn_v.weight",
               "a full-attention layer uses its keys as values");
    } else {
      out->attn_v = b.Get(p + "attn_v.weight", {H, nkv * d});
    }
    out->attn_q_norm = b.Vec(p + "attn_q_norm.weight", d);
    out->attn_k_norm = b.Vec(p + "attn_k_norm.weight", d);
    out->attn_output = b.Get(p + "attn_output.weight", {NQ * d, H});
    out->post_attention_norm = b.Vec(p + "post_attention_norm.weight", H);

    // The dense FFN.
    out->ffn_norm = b.Vec(p + "ffn_norm.weight", H);
    out->ffn_gate = b.Get(p + "ffn_gate.weight", {H, F});
    out->ffn_up = b.Get(p + "ffn_up.weight", {H, F});
    out->ffn_down = b.Get(p + "ffn_down.weight", {F, H});
    out->post_ffw_norm = b.Vec(p + "post_ffw_norm.weight", H);

    // The routed branch: gate | up fused per expert. A dense model carries
    // none of these tensors; Bind's every-tensor-bound loop keeps an
    // unknown file tensor a failure either way.
    if (c.expert_count != 0) {
      out->pre_ffw_norm_2 = b.Vec(p + "pre_ffw_norm_2.weight", H);
      out->post_ffw_norm_1 = b.Vec(p + "post_ffw_norm_1.weight", H);
      out->post_ffw_norm_2 = b.Vec(p + "post_ffw_norm_2.weight", H);
      out->ffn_gate_inp = b.Get(p + "ffn_gate_inp.weight", {H, E});
      out->ffn_gate_inp_scale = b.Vec(p + "ffn_gate_inp.scale", H);
      out->ffn_gate_up_exps =
          b.Get(p + "ffn_gate_up_exps.weight", {H, 2 * EF, E});
      out->ffn_down_exps = b.Get(p + "ffn_down_exps.weight", {EF, H, E});
      out->ffn_down_exps_scale = b.Vec(p + "ffn_down_exps.scale", E);
    }

    out->layer_output_scale = b.Vec(p + "layer_output_scale.weight", 1);
  }

  // Every tensor of the file must be bound: an unknown tensor means the
  // graph and the artifact disagree.
  if (b.ok) {
    for (const auto& info : gguf.GetTensors()) {
      if (b.bound.find(info.name) == b.bound.end()) {
        b.Fail("tensor " + std::string(info.name) +
               " is in the file but not bound by the gemma4 graph");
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

// Keep in step with Weights::Bind above: the same binder calls run in plan
// mode, so the plan names exactly the tensors a real bind would refuse for
// their type and nothing else. Bound refs are discarded; only the plan and
// the bind status matter. A failed plan binds empty: the real bind reports
// the error. No load-path hook yet: the engine still binds directly.
std::vector<core::GgufReader::TensorConversion> PlanConversions(
    const core::GgufReader& gguf, const Config& c) {
  std::vector<core::GgufReader::TensorConversion> plan;
  std::string local;
  Binder b{gguf, &local, true, {}};
  b.plan = &plan;

  const std::uint64_t H = c.hidden_size;
  const std::uint64_t V = c.vocab_size;
  const std::uint64_t F = c.feed_forward_length;
  const std::uint64_t E = c.expert_count;
  const std::uint64_t EF = c.expert_feed_forward_length;
  const std::uint64_t NQ = c.num_heads;

  (void)b.Get("token_embd.weight", {H, V});
  (void)b.Vec("output_norm.weight", H);
  (void)b.Vec("rope_freqs.weight", c.rope_dimension_count / 2);

  for (std::uint32_t i = 0; i < c.block_count; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    const bool full = c.IsFull(i);
    const std::uint64_t d = c.HeadDim(i);
    const std::uint64_t nkv = c.HeadCountKv(i);

    (void)b.Vec(p + "attn_norm.weight", H);
    (void)b.Get(p + "attn_q.weight", {H, NQ * d});
    (void)b.Get(p + "attn_k.weight", {H, nkv * d});
    if (full) {
      b.Absent(p + "attn_v.weight",
               "a full-attention layer uses its keys as values");
    } else {
      (void)b.Get(p + "attn_v.weight", {H, nkv * d});
    }
    (void)b.Vec(p + "attn_q_norm.weight", d);
    (void)b.Vec(p + "attn_k_norm.weight", d);
    (void)b.Get(p + "attn_output.weight", {NQ * d, H});
    (void)b.Vec(p + "post_attention_norm.weight", H);

    (void)b.Vec(p + "ffn_norm.weight", H);
    (void)b.Get(p + "ffn_gate.weight", {H, F});
    (void)b.Get(p + "ffn_up.weight", {H, F});
    (void)b.Get(p + "ffn_down.weight", {F, H});
    (void)b.Vec(p + "post_ffw_norm.weight", H);

    if (c.expert_count != 0) {
      (void)b.Vec(p + "pre_ffw_norm_2.weight", H);
      (void)b.Vec(p + "post_ffw_norm_1.weight", H);
      (void)b.Vec(p + "post_ffw_norm_2.weight", H);
      (void)b.Get(p + "ffn_gate_inp.weight", {H, E});
      (void)b.Vec(p + "ffn_gate_inp.scale", H);
      (void)b.Get(p + "ffn_gate_up_exps.weight", {H, 2 * EF, E});
      (void)b.Get(p + "ffn_down_exps.weight", {EF, H, E});
      (void)b.Vec(p + "ffn_down_exps.scale", E);
    }

    (void)b.Vec(p + "layer_output_scale.weight", 1);
  }

  if (b.ok) {
    for (const auto& info : gguf.GetTensors()) {
      if (b.bound.find(info.name) == b.bound.end()) {
        b.Fail("tensor " + std::string(info.name) +
               " is in the file but not bound by the gemma4 graph");
        break;
      }
    }
  }

  if (!b.ok) {
    plan.clear();
  }
  return plan;
}

}  // namespace superroc::models::gemma4
