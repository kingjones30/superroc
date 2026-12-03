#include "src/models/inkling2/dspark/dspark_weights.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace superroc::models {
namespace {

QwenTensorRef ExtractTensorRef(const core::GgufReader& reader,
                               std::string_view name) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr || tensor->data == nullptr) {
    return {};
  }
  const auto tensor_address = reinterpret_cast<std::uintptr_t>(tensor->data);
  std::size_t available_bytes = 0;
  for (const auto& region : reader.GetMappedRegions()) {
    const auto region_address = reinterpret_cast<std::uintptr_t>(region.data);
    if (tensor_address >= region_address) {
      const auto offset = tensor_address - region_address;
      if (offset < region.size) {
        available_bytes = region.size - offset;
        break;
      }
    }
  }
  return {.data = tensor->data,
          .type = tensor->type,
          .num_elements = tensor->ElementCount(),
          .available_bytes = available_bytes};
}

class Binder {
public:
  Binder(const core::GgufReader& reader, std::unordered_set<std::string>* bound,
         std::string* error_msg)
      : reader_(reader), bound_(bound), error_msg_(error_msg) {}

  bool Take(QwenTensorRef* dst, core::GgmlType type,
            std::initializer_list<std::uint64_t> dims, std::string_view name) {
    *dst = ExtractTensorRef(reader_, name);
    const auto* info = reader_.FindTensor(name);
    if (info == nullptr || dst->data == nullptr) {
      return Fail("missing tensor " + std::string(name));
    }
    if (info->dimensions.size() != dims.size()) {
      return Fail("tensor rank mismatch for " + std::string(name));
    }
    std::size_t axis = 0;
    for (const std::uint64_t expected : dims) {
      if (info->dimensions[axis] != expected) {
        return Fail("tensor dimension mismatch for " + std::string(name) +
                    " axis " + std::to_string(axis) + " expected " +
                    std::to_string(expected) + " found " +
                    std::to_string(info->dimensions[axis]));
      }
      ++axis;
    }
    if (dst->type != type) {
      return Fail("tensor type mismatch for " + std::string(name) + ": is " +
                  std::string(core::ToString(dst->type)) + " expected " +
                  std::string(core::ToString(type)));
    }
    if (!dst->FitsAvailableStorage()) {
      return Fail("tensor storage too small for " + std::string(name));
    }
    bound_->insert(std::string(info->name));
    return true;
  }

  [[nodiscard]] bool ok() const noexcept { return ok_; }

private:
  bool Fail(const std::string& message) {
    if (error_msg_ != nullptr && error_msg_->empty()) {
      *error_msg_ = message;
    }
    ok_ = false;
    return false;
  }

  const core::GgufReader& reader_;
  std::unordered_set<std::string>* bound_;
  std::string* error_msg_;
  bool ok_ = true;
};

template<typename T>
bool Need(std::optional<T> value, std::string_view key, T* dst,
          std::string* error_msg) {
  if (!value.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = "missing metadata " + std::string(key);
    }
    return false;
  }
  *dst = *value;
  return true;
}

bool NeedEq(std::uint32_t found, std::uint32_t expect, std::string_view key,
            std::string* error_msg) {
  if (found == expect) {
    return true;
  }
  if (error_msg != nullptr) {
    *error_msg = std::string(key) + " is " + std::to_string(found) +
                 " expected " + std::to_string(expect);
  }
  return false;
}

constexpr std::uint32_t kInklingVocabPadded = 201024;
constexpr std::uint32_t kInklingVocab = 200058;

// The markov-context layout (dflash.has_markov_context): the trunk and the
// Markov cell are the classic sidecar's; the four tap mixes arrive as one
// F32 [4] per block plus one for the Markov context, already softmaxed, the
// context norms are ctx_norm / markov_ctx_norm, and the head is a
// full-vocabulary markov_w2 (+ bias) instead of dspark_hidden_out. The file
// stores no vocabulary sizes: markov_w1 / markov_w2 carry one row per real
// token (200058), and the padded count is the target's (201024).
std::optional<InkDsparkWeights> LoadMarkovContext(
    const core::GgufReader& reader, std::string* error_msg) {
  if (reader.HasTensor("dspark_hidden_out.weight") ||
      reader.HasTensor("dspark_fuse.weight") ||
      reader.HasTensor("dspark_norm.weight") || reader.HasTensor("fc.weight") ||
      reader.HasTensor("token_embd.weight") ||
      reader.HasTensor("output.weight")) {
    if (error_msg != nullptr) {
      *error_msg =
          "markov-context dspark sidecar carries a classic head tensor "
          "(dspark_hidden_out, dspark_fuse, dspark_norm, fc, token_embd, or "
          "output)";
    }
    return std::nullopt;
  }

  InkDsparkWeights weights;
  InkDsparkConfig& cfg = weights.config;
  cfg.has_markov_context = true;
  cfg.vocab_padded = kInklingVocabPadded;
  cfg.vocab_unpadded = kInklingVocab;
  cfg.markov_rank = 256;
  cfg.markov_rows = kInklingVocab;
  std::uint32_t sliding = 0;
  std::uint32_t value_length = 0;
  bool sample_anchor = true;
  bool confidence = true;
  bool context = false;
  if (!Need(reader.GetMetadataUint32("dflash.block_count"),
            "dflash.block_count", &cfg.n_layer, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.embedding_length"),
            "dflash.embedding_length", &cfg.hidden, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.feed_forward_length"),
            "dflash.feed_forward_length", &cfg.n_ff, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.attention.head_count"),
            "dflash.attention.head_count", &cfg.n_head, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.attention.head_count_kv"),
            "dflash.attention.head_count_kv", &cfg.n_kv, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.attention.key_length"),
            "dflash.attention.key_length", &cfg.head_dim, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.attention.value_length"),
            "dflash.attention.value_length", &value_length, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.rope.dimension_count"),
            "dflash.rope.dimension_count", &cfg.rotary_dim, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.block_size"), "dflash.block_size",
            &cfg.block_size, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.attention.sliding_window"),
            "dflash.attention.sliding_window", &sliding, error_msg) ||
      !Need(reader.GetMetadataUint32("tokenizer.ggml.mask_token_id"),
            "tokenizer.ggml.mask_token_id", &cfg.mask_token_id, error_msg) ||
      !Need(reader.GetMetadataBool("dflash.has_markov_context"),
            "dflash.has_markov_context", &context, error_msg) ||
      !Need(reader.GetMetadataBool("dflash.sample_from_anchor"),
            "dflash.sample_from_anchor", &sample_anchor, error_msg) ||
      !Need(reader.GetMetadataBool("dflash.has_confidence_head"),
            "dflash.has_confidence_head", &confidence, error_msg)) {
    return std::nullopt;
  }
  const auto rope = reader.GetMetadataFloat32("dflash.rope.freq_base");
  const auto eps =
      reader.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon");
  const auto softcap =
      reader.GetMetadataFloat32("dflash.final_logit_softcapping");
  if (!rope.has_value() || !eps.has_value() || !softcap.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = "missing rope, rms epsilon, or softcap metadata";
    }
    return std::nullopt;
  }
  cfg.rope_theta = *rope;
  cfg.rms_eps = *eps;
  cfg.softcap = *softcap;

  // The stored window is the runtime count (1025 = the 1024 previous
  // positions plus the anchor), where the classic file stores 1024.
  if (!context || !NeedEq(cfg.n_layer, 3, "dflash.block_count", error_msg) ||
      !NeedEq(cfg.hidden, 2304, "dflash.embedding_length", error_msg) ||
      !NeedEq(cfg.n_ff, 9216, "dflash.feed_forward_length", error_msg) ||
      !NeedEq(cfg.n_head, 24, "dflash.attention.head_count", error_msg) ||
      !NeedEq(cfg.n_kv, 8, "dflash.attention.head_count_kv", error_msg) ||
      !NeedEq(cfg.head_dim, 128, "dflash.attention.key_length", error_msg) ||
      !NeedEq(value_length, 128, "dflash.attention.value_length", error_msg) ||
      !NeedEq(cfg.rotary_dim, 128, "dflash.rope.dimension_count", error_msg) ||
      !NeedEq(cfg.block_size, 8, "dflash.block_size", error_msg) ||
      !NeedEq(sliding, 1025, "dflash.attention.sliding_window", error_msg) ||
      !NeedEq(cfg.mask_token_id, 0, "tokenizer.ggml.mask_token_id",
              error_msg)) {
    if (error_msg != nullptr && error_msg->empty()) {
      *error_msg = "dflash.has_markov_context is not true";
    }
    return std::nullopt;
  }
  if (sample_anchor || confidence) {
    if (error_msg != nullptr) {
      *error_msg =
          "dspark sidecar flags: sample_from_anchor and confidence must be "
          "false";
    }
    return std::nullopt;
  }
  if (!(cfg.rope_theta == 1000000.0F) || !(cfg.softcap == 30.0F) ||
      !(cfg.rms_eps > 0.0F)) {
    if (error_msg != nullptr) {
      *error_msg =
          "dspark rope theta, softcap, or rms epsilon is not the "
          "Inkling sidecar value";
    }
    return std::nullopt;
  }
  cfg.runtime_window = sliding;

  const auto taps = reader.GetMetadataUintArray("dflash.target_layers");
  const auto pattern =
      reader.GetMetadataUintArray("dflash.attention.sliding_window_pattern");
  if (taps.size() != 4 || taps[0] != 5 || taps[1] != 23 || taps[2] != 41 ||
      taps[3] != 48) {
    if (error_msg != nullptr) {
      *error_msg = "dflash.target_layers is not [5, 23, 41, 48]";
    }
    return std::nullopt;
  }
  if (pattern.size() != 3 || pattern[0] > 1 || pattern[1] > 1 ||
      pattern[2] > 1) {
    if (error_msg != nullptr) {
      *error_msg = "dflash.attention.sliding_window_pattern is not 3 flags";
    }
    return std::nullopt;
  }
  for (std::size_t i = 0; i < 4; ++i) {
    cfg.taps[i] = static_cast<std::uint32_t>(taps[i]);
  }
  for (std::size_t i = 0; i < 3; ++i) {
    cfg.local_layer[i] = static_cast<std::uint8_t>(pattern[i]);
  }
  if (cfg.local_layer[0] != 1 || cfg.local_layer[1] != 0 ||
      cfg.local_layer[2] != 1) {
    if (error_msg != nullptr) {
      *error_msg = "sliding_window_pattern is not [true, false, true]";
    }
    return std::nullopt;
  }

  std::unordered_set<std::string> bound;
  Binder binder(reader, &bound, error_msg);
  const std::uint64_t h = cfg.hidden;
  const std::uint64_t q = static_cast<std::uint64_t>(cfg.n_head) * cfg.head_dim;
  const std::uint64_t kv = static_cast<std::uint64_t>(cfg.n_kv) * cfg.head_dim;
  const std::uint64_t ff = cfg.n_ff;
  const std::uint64_t rank = cfg.markov_rank;
  const std::uint64_t v = cfg.vocab_unpadded;
  if (!binder.Take(&weights.joint_proj, core::GgmlType::kBF16,
                   {2 * h + 2 * rank, 3 * rank}, "joint_proj.weight") ||
      !binder.Take(&weights.joint_proj_bias, core::GgmlType::kF32, {3 * rank},
                   "joint_proj.bias") ||
      !binder.Take(&weights.markov_w1, core::GgmlType::kBF16, {rank, v},
                   "markov_w1.weight") ||
      !binder.Take(&weights.markov_w2, core::GgmlType::kBF16, {rank, v},
                   "markov_w2.weight") ||
      !binder.Take(&weights.markov_w2_bias, core::GgmlType::kF32, {v},
                   "markov_w2.bias") ||
      !binder.Take(&weights.mix_row[3], core::GgmlType::kF32, {4},
                   "markov_ctx_mix.weight") ||
      !binder.Take(&weights.dspark_norm, core::GgmlType::kF32, {h},
                   "markov_ctx_norm.weight") ||
      !binder.Take(&weights.mask_embd, core::GgmlType::kF32, {h, 7},
                   "mask_embd.weight") ||
      !binder.Take(&weights.output_norm, core::GgmlType::kF32, {h},
                   "output_norm.weight") ||
      !binder.Take(&weights.token_embd_norm, core::GgmlType::kF32, {h},
                   "token_embd_norm.weight")) {
    return std::nullopt;
  }
  // One mask row per draft slot; the file's rows must be copies of one row.
  {
    const std::uint8_t* mask =
        static_cast<const std::uint8_t*>(weights.mask_embd.data);
    const std::size_t row_bytes = static_cast<std::size_t>(h) * sizeof(float);
    for (std::uint64_t slot = 1; slot < 7; ++slot) {
      if (std::memcmp(mask, mask + slot * row_bytes, row_bytes) != 0) {
        if (error_msg != nullptr) {
          *error_msg = "mask_embd slot rows differ";
        }
        return std::nullopt;
      }
    }
    // Every consumer reads one row of `hidden` floats.
    weights.mask_embd.num_elements = h;
  }

  for (std::uint32_t i = 0; i < cfg.n_layer; ++i) {
    InkDsparkLayer& layer = weights.layers[i];
    const std::string p = "blk." + std::to_string(i) + ".";
    if (!binder.Take(&layer.attn_norm, core::GgmlType::kF32, {h},
                     p + "attn_norm.weight") ||
        !binder.Take(&layer.attn_q, core::GgmlType::kQ8_0, {h, q},
                     p + "attn_q.weight") ||
        !binder.Take(&layer.attn_k, core::GgmlType::kQ8_0, {h, kv},
                     p + "attn_k.weight") ||
        !binder.Take(&layer.attn_v, core::GgmlType::kQ8_0, {h, kv},
                     p + "attn_v.weight") ||
        !binder.Take(&layer.attn_output, core::GgmlType::kQ8_0, {q, h},
                     p + "attn_output.weight") ||
        !binder.Take(&layer.attn_q_norm, core::GgmlType::kF32, {cfg.head_dim},
                     p + "attn_q_norm.weight") ||
        !binder.Take(&layer.attn_k_norm, core::GgmlType::kF32, {cfg.head_dim},
                     p + "attn_k_norm.weight") ||
        !binder.Take(&layer.ffn_norm, core::GgmlType::kF32, {h},
                     p + "ffn_norm.weight") ||
        !binder.Take(&layer.ffn_gate, core::GgmlType::kQ8_0, {h, ff},
                     p + "ffn_gate.weight") ||
        !binder.Take(&layer.ffn_up, core::GgmlType::kQ8_0, {h, ff},
                     p + "ffn_up.weight") ||
        !binder.Take(&layer.ffn_down, core::GgmlType::kQ8_0, {ff, h},
                     p + "ffn_down.weight") ||
        !binder.Take(&layer.attn_k_ctx, core::GgmlType::kQ8_0, {h, kv},
                     p + "attn_k_ctx.weight") ||
        !binder.Take(&layer.attn_v_ctx, core::GgmlType::kQ8_0, {h, kv},
                     p + "attn_v_ctx.weight") ||
        !binder.Take(&layer.attn_k_ctx_norm, core::GgmlType::kF32,
                     {cfg.head_dim}, p + "attn_k_ctx_norm.weight") ||
        !binder.Take(&layer.dflare_norm, core::GgmlType::kF32, {h},
                     p + "ctx_norm.weight") ||
        !binder.Take(&layer.ctx_mix, core::GgmlType::kF32, {4},
                     p + "ctx_mix.weight")) {
      return std::nullopt;
    }
    weights.mix_row[i] = layer.ctx_mix;
  }
  if (!binder.ok()) {
    return std::nullopt;
  }
  if (bound.size() != reader.GetTensorCount()) {
    for (const auto& tensor : reader.GetTensors()) {
      if (!bound.contains(std::string(tensor.name))) {
        if (error_msg != nullptr) {
          *error_msg = "unexpected tensor " + std::string(tensor.name);
        }
        return std::nullopt;
      }
    }
    if (error_msg != nullptr) {
      *error_msg = "dspark tensor count " +
                   std::to_string(reader.GetTensorCount()) + " bound " +
                   std::to_string(bound.size());
    }
    return std::nullopt;
  }
  return weights;
}

}  // namespace

std::optional<InkDsparkWeights> InkDsparkWeights::LoadFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch.has_value() || *arch != "dflash") {
    if (error_msg != nullptr) {
      *error_msg = "dspark sidecar architecture is not dflash";
    }
    return std::nullopt;
  }
  if (reader.GetMetadataBool("dflash.has_markov_context").value_or(false)) {
    return LoadMarkovContext(reader, error_msg);
  }
  if (reader.HasTensor("markov_w2.weight") || reader.HasTensor("fc.weight") ||
      reader.HasTensor("token_embd.weight") ||
      reader.HasTensor("output.weight")) {
    if (error_msg != nullptr) {
      *error_msg =
          "dspark sidecar is not the Inkling head (unexpected fc, markov_w2, "
          "token_embd, or output)";
    }
    return std::nullopt;
  }
  if (!reader.HasTensor("dspark_hidden_out.weight") ||
      !reader.HasTensor("dspark_fuse.weight")) {
    if (error_msg != nullptr) {
      *error_msg = "dspark sidecar is missing dspark_hidden_out or dspark_fuse";
    }
    return std::nullopt;
  }

  InkDsparkWeights weights;
  InkDsparkConfig& cfg = weights.config;
  std::uint32_t sliding = 0;
  std::uint32_t value_length = 0;
  bool sample_anchor = true;
  bool confidence = true;
  bool causal = true;
  if (!Need(reader.GetMetadataUint32("dflash.block_count"),
            "dflash.block_count", &cfg.n_layer, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.embedding_length"),
            "dflash.embedding_length", &cfg.hidden, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.feed_forward_length"),
            "dflash.feed_forward_length", &cfg.n_ff, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.attention.head_count"),
            "dflash.attention.head_count", &cfg.n_head, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.attention.head_count_kv"),
            "dflash.attention.head_count_kv", &cfg.n_kv, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.attention.key_length"),
            "dflash.attention.key_length", &cfg.head_dim, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.attention.value_length"),
            "dflash.attention.value_length", &value_length, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.rope.dimension_count"),
            "dflash.rope.dimension_count", &cfg.rotary_dim, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.vocab_size"), "dflash.vocab_size",
            &cfg.vocab_padded, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.vocab_size_unpadded"),
            "dflash.vocab_size_unpadded", &cfg.vocab_unpadded, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.block_size"), "dflash.block_size",
            &cfg.block_size, error_msg) ||
      !Need(reader.GetMetadataUint32("dflash.attention.sliding_window"),
            "dflash.attention.sliding_window", &sliding, error_msg) ||
      !Need(reader.GetMetadataUint32("tokenizer.ggml.mask_token_id"),
            "tokenizer.ggml.mask_token_id", &cfg.mask_token_id, error_msg) ||
      !Need(reader.GetMetadataBool("dflash.sample_from_anchor"),
            "dflash.sample_from_anchor", &sample_anchor, error_msg) ||
      !Need(reader.GetMetadataBool("dflash.has_confidence_head"),
            "dflash.has_confidence_head", &confidence, error_msg) ||
      !Need(reader.GetMetadataBool("dflash.attention.causal"),
            "dflash.attention.causal", &causal, error_msg)) {
    return std::nullopt;
  }
  const auto rope = reader.GetMetadataFloat32("dflash.rope.freq_base");
  const auto eps =
      reader.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon");
  const auto softcap =
      reader.GetMetadataFloat32("dflash.final_logit_softcapping");
  if (!rope.has_value() || !eps.has_value() || !softcap.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = "missing rope, rms epsilon, or softcap metadata";
    }
    return std::nullopt;
  }
  cfg.rope_theta = *rope;
  cfg.rms_eps = *eps;
  cfg.softcap = *softcap;

  if (!NeedEq(cfg.n_layer, 3, "dflash.block_count", error_msg) ||
      !NeedEq(cfg.hidden, 2304, "dflash.embedding_length", error_msg) ||
      !NeedEq(cfg.n_ff, 9216, "dflash.feed_forward_length", error_msg) ||
      !NeedEq(cfg.n_head, 24, "dflash.attention.head_count", error_msg) ||
      !NeedEq(cfg.n_kv, 8, "dflash.attention.head_count_kv", error_msg) ||
      !NeedEq(cfg.head_dim, 128, "dflash.attention.key_length", error_msg) ||
      !NeedEq(value_length, 128, "dflash.attention.value_length", error_msg) ||
      !NeedEq(cfg.rotary_dim, 128, "dflash.rope.dimension_count", error_msg) ||
      !NeedEq(cfg.vocab_padded, 201024, "dflash.vocab_size", error_msg) ||
      !NeedEq(cfg.vocab_unpadded, 200058, "dflash.vocab_size_unpadded",
              error_msg) ||
      !NeedEq(cfg.block_size, 8, "dflash.block_size", error_msg) ||
      !NeedEq(sliding, 1024, "dflash.attention.sliding_window", error_msg) ||
      !NeedEq(cfg.mask_token_id, 0, "tokenizer.ggml.mask_token_id",
              error_msg)) {
    return std::nullopt;
  }
  if (sample_anchor || confidence || causal) {
    if (error_msg != nullptr) {
      *error_msg =
          "dspark sidecar flags: sample_from_anchor, confidence, and causal "
          "must be false";
    }
    return std::nullopt;
  }
  if (!(cfg.rope_theta == 1000000.0F) || !(cfg.softcap == 30.0F) ||
      !(cfg.rms_eps > 0.0F)) {
    if (error_msg != nullptr) {
      *error_msg =
          "dspark rope theta, softcap, or rms epsilon is not the "
          "Inkling sidecar value";
    }
    return std::nullopt;
  }
  cfg.runtime_window = sliding + 1U;

  const auto taps = reader.GetMetadataUintArray("dflash.target_layers");
  const auto pattern =
      reader.GetMetadataUintArray("dflash.attention.sliding_window_pattern");
  if (taps.size() != 4 || taps[0] != 5 || taps[1] != 23 || taps[2] != 41 ||
      taps[3] != 48) {
    if (error_msg != nullptr) {
      *error_msg = "dflash.target_layers is not [5, 23, 41, 48]";
    }
    return std::nullopt;
  }
  if (pattern.size() != 3 || pattern[0] > 1 || pattern[1] > 1 ||
      pattern[2] > 1) {
    if (error_msg != nullptr) {
      *error_msg = "dflash.attention.sliding_window_pattern is not 3 flags";
    }
    return std::nullopt;
  }
  for (std::size_t i = 0; i < 4; ++i) {
    cfg.taps[i] = static_cast<std::uint32_t>(taps[i]);
  }
  for (std::size_t i = 0; i < 3; ++i) {
    cfg.local_layer[i] = static_cast<std::uint8_t>(pattern[i]);
  }
  if (cfg.local_layer[0] != 1 || cfg.local_layer[1] != 0 ||
      cfg.local_layer[2] != 1) {
    if (error_msg != nullptr) {
      *error_msg = "sliding_window_pattern is not [true, false, true]";
    }
    return std::nullopt;
  }

  std::unordered_set<std::string> bound;
  Binder binder(reader, &bound, error_msg);
  const std::uint64_t h = cfg.hidden;
  const std::uint64_t q = static_cast<std::uint64_t>(cfg.n_head) * cfg.head_dim;
  const std::uint64_t kv = static_cast<std::uint64_t>(cfg.n_kv) * cfg.head_dim;
  const std::uint64_t ff = cfg.n_ff;
  const std::uint64_t rank_expect = 256;
  if (!binder.Take(&weights.fuse, core::GgmlType::kF32, {4, 4},
                   "dspark_fuse.weight") ||
      !binder.Take(&weights.dspark_norm, core::GgmlType::kF32, {h},
                   "dspark_norm.weight") ||
      !binder.Take(&weights.hidden_out, core::GgmlType::kBF16, {rank_expect, h},
                   "dspark_hidden_out.weight") ||
      !binder.Take(&weights.hidden_out_bias, core::GgmlType::kF32, {h},
                   "dspark_hidden_out.bias") ||
      !binder.Take(&weights.joint_proj, core::GgmlType::kBF16,
                   {2 * h + 2 * rank_expect, 3 * rank_expect},
                   "joint_proj.weight") ||
      !binder.Take(&weights.joint_proj_bias, core::GgmlType::kF32,
                   {3 * rank_expect}, "joint_proj.bias") ||
      !binder.Take(&weights.markov_w1, core::GgmlType::kBF16,
                   {rank_expect, cfg.vocab_padded}, "markov_w1.weight") ||
      !binder.Take(&weights.mask_embd, core::GgmlType::kF32, {h},
                   "mask_embd.weight") ||
      !binder.Take(&weights.output_norm, core::GgmlType::kF32, {h},
                   "output_norm.weight")) {
    return std::nullopt;
  }
  cfg.markov_rank = static_cast<std::uint32_t>(rank_expect);
  cfg.markov_rows = cfg.vocab_padded;
  // The four mix rows are the rows of the fuse tensor (logits); the
  // consumers softmax them.
  for (std::uint32_t row = 0; row < 4; ++row) {
    QwenTensorRef& ref = weights.mix_row[row];
    ref = weights.fuse;
    ref.data = static_cast<const float*>(weights.fuse.data) + row * 4U;
    ref.num_elements = 4;
    ref.available_bytes =
        weights.fuse.available_bytes - row * 4U * sizeof(float);
  }

  for (std::uint32_t i = 0; i < cfg.n_layer; ++i) {
    InkDsparkLayer& layer = weights.layers[i];
    const std::string p = "blk." + std::to_string(i) + ".";
    if (!binder.Take(&layer.attn_norm, core::GgmlType::kF32, {h},
                     p + "attn_norm.weight") ||
        !binder.Take(&layer.attn_q, core::GgmlType::kQ8_0, {h, q},
                     p + "attn_q.weight") ||
        !binder.Take(&layer.attn_k, core::GgmlType::kQ8_0, {h, kv},
                     p + "attn_k.weight") ||
        !binder.Take(&layer.attn_v, core::GgmlType::kQ8_0, {h, kv},
                     p + "attn_v.weight") ||
        !binder.Take(&layer.attn_output, core::GgmlType::kQ8_0, {q, h},
                     p + "attn_output.weight") ||
        !binder.Take(&layer.attn_q_norm, core::GgmlType::kF32, {cfg.head_dim},
                     p + "attn_q_norm.weight") ||
        !binder.Take(&layer.attn_k_norm, core::GgmlType::kF32, {cfg.head_dim},
                     p + "attn_k_norm.weight") ||
        !binder.Take(&layer.ffn_norm, core::GgmlType::kF32, {h},
                     p + "ffn_norm.weight") ||
        !binder.Take(&layer.ffn_gate, core::GgmlType::kQ8_0, {h, ff},
                     p + "ffn_gate.weight") ||
        !binder.Take(&layer.ffn_up, core::GgmlType::kQ8_0, {h, ff},
                     p + "ffn_up.weight") ||
        !binder.Take(&layer.ffn_down, core::GgmlType::kQ8_0, {ff, h},
                     p + "ffn_down.weight") ||
        !binder.Take(&layer.attn_k_ctx, core::GgmlType::kQ8_0, {h, kv},
                     p + "attn_k_ctx.weight") ||
        !binder.Take(&layer.attn_v_ctx, core::GgmlType::kQ8_0, {h, kv},
                     p + "attn_v_ctx.weight") ||
        !binder.Take(&layer.attn_k_ctx_norm, core::GgmlType::kF32,
                     {cfg.head_dim}, p + "attn_k_ctx_norm.weight") ||
        !binder.Take(&layer.dflare_norm, core::GgmlType::kF32, {h},
                     p + "dflare_norm.weight")) {
      return std::nullopt;
    }
  }
  if (!binder.ok()) {
    return std::nullopt;
  }
  if (bound.size() != reader.GetTensorCount()) {
    for (const auto& tensor : reader.GetTensors()) {
      if (!bound.contains(std::string(tensor.name))) {
        if (error_msg != nullptr) {
          *error_msg = "unexpected tensor " + std::string(tensor.name);
        }
        return std::nullopt;
      }
    }
    if (error_msg != nullptr) {
      *error_msg = "dspark tensor count " +
                   std::to_string(reader.GetTensorCount()) + " bound " +
                   std::to_string(bound.size());
    }
    return std::nullopt;
  }
  return weights;
}

std::optional<InkDsparkTargetHead> InkDsparkTargetHead::Bind(
    const core::GgufReader& reader, const InkDsparkConfig& draft,
    std::string* error_msg, const InkDsparkWeights* sidecar) {
  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch.has_value() || *arch != "inkling2_loop") {
    if (error_msg != nullptr) {
      *error_msg = "target architecture is not inkling2_loop";
    }
    return std::nullopt;
  }
  const auto hidden =
      reader.GetMetadataUint32("inkling2_loop.embedding_length");
  const auto vocab = reader.GetMetadataUint32("inkling2_loop.vocab_size");
  const auto unpadded =
      reader.GetMetadataUint32("inkling2_loop.vocab_size_unpadded");
  const auto eps = reader.GetMetadataFloat32(
      "inkling2_loop.attention.layer_norm_rms_epsilon");
  if (!hidden.has_value() || !vocab.has_value() || !unpadded.has_value() ||
      !eps.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = "target is missing hidden, vocab, or rms epsilon";
    }
    return std::nullopt;
  }
  if (*hidden != draft.hidden || *vocab != draft.vocab_padded ||
      *unpadded != draft.vocab_unpadded || *eps != draft.rms_eps) {
    if (error_msg != nullptr) {
      *error_msg =
          "target hidden, vocab, or rms epsilon does not match the "
          "drafter";
    }
    return std::nullopt;
  }

  std::unordered_set<std::string> bound;
  Binder binder(reader, &bound, error_msg);
  InkDsparkTargetHead head;
  head.rms_eps = *eps;
  if (!binder.Take(&head.token_embd, core::GgmlType::kQ8_0,
                   {draft.hidden, draft.vocab_padded}, "token_embd.weight") ||
      !binder.Take(&head.token_embd_norm, core::GgmlType::kF32, {draft.hidden},
                   "token_embd_norm.weight") ||
      !binder.Take(&head.output, core::GgmlType::kQ8_0,
                   {draft.hidden, draft.vocab_padded}, "output.weight")) {
    return std::nullopt;
  }
  // The markov-context sidecar carries its own token_embd_norm: the anchor
  // row is normed with the sidecar's, as the file defines it.
  if (sidecar != nullptr && draft.has_markov_context) {
    head.token_embd_norm = sidecar->token_embd_norm;
  }
  return head;
}

std::optional<InkDsparkTargetHead> InkDsparkTargetHead::Bind(
    const core::GgufReader& reader, const InkDsparkWeights& sidecar,
    std::string* error_msg) {
  return Bind(reader, sidecar.config, error_msg, &sidecar);
}

}  // namespace superroc::models
