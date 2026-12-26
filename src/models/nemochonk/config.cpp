#include "src/models/nemochonk/config.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "src/core/model_family.hpp"

namespace superroc::models::nemochonk {
namespace {

constexpr std::string_view kArchitecture =
    superroc::core::ModelFamilyArch(superroc::core::ModelFamilyId::kNemoChonk);

/// The GGUF reader does not prepend the architecture prefix, so every
/// nemochonk.* key is spelled out here once.
constexpr std::string_view kPrefix = "nemochonk.";
constexpr std::string_view kTokenizerPrefix = "tokenizer.ggml.";

/// GGUF expert_gating_func value for sigmoid gating.
constexpr std::uint32_t kGatingSigmoid = 2;

/// A block count above this is not a model the graph was written for.
constexpr std::uint32_t kMaxBlockCount = 1024;

/// `router_bias_space` of a file whose selection bias adds to the sigmoid
/// scores.
constexpr std::string_view kRouterBiasSpaceScore = "score";

struct Reader {
  const core::GgufReader& gguf;
  std::string* error;
  bool ok{true};
  std::uint32_t keys{0};

  [[nodiscard]] static std::string Key(std::string_view key) {
    return std::string(kPrefix) + std::string(key);
  }

  [[nodiscard]] static std::string TokenizerKey(std::string_view key) {
    return std::string(kTokenizerPrefix) + std::string(key);
  }

  void Fail(std::string message) {
    if (ok && error != nullptr) {
      *error = std::move(message);
    }
    ok = false;
  }

  std::uint32_t U32(std::string_view key) {
    ++keys;
    const auto value = gguf.GetMetadataUint32(Key(key));
    if (!value.has_value()) {
      Fail("missing or invalid GGUF integer " + Key(key));
      return 0;
    }
    return *value;
  }

  float F32(std::string_view key) {
    ++keys;
    const auto value = gguf.GetMetadataFloat32(Key(key));
    if (!value.has_value() || !std::isfinite(*value)) {
      Fail("missing or invalid GGUF float " + Key(key));
      return 0.0F;
    }
    return *value;
  }

  bool Bool(std::string_view key) {
    ++keys;
    const auto value = gguf.GetMetadataBool(Key(key));
    if (!value.has_value()) {
      Fail("missing or invalid GGUF bool " + Key(key));
      return false;
    }
    return *value;
  }

  std::string String(std::string_view key) {
    ++keys;
    const auto value = gguf.GetMetadataString(Key(key));
    if (!value.has_value()) {
      Fail("missing or invalid GGUF string " + Key(key));
      return {};
    }
    return std::string(*value);
  }

  std::uint32_t TokenizerU32(std::string_view key) {
    ++keys;
    const auto value = gguf.GetMetadataUint32(TokenizerKey(key));
    if (!value.has_value()) {
      Fail("missing or invalid GGUF integer " + TokenizerKey(key));
      return 0;
    }
    return *value;
  }

  bool TokenizerBool(std::string_view key) {
    ++keys;
    const auto value = gguf.GetMetadataBool(TokenizerKey(key));
    if (!value.has_value()) {
      Fail("missing or invalid GGUF bool " + TokenizerKey(key));
      return false;
    }
    return *value;
  }

  /// Integer arrays of any width; GGUF writers pick the narrowest type.
  std::vector<std::uint32_t> U32Array(std::string_view key) {
    ++keys;
    const std::string name = Key(key);
    const auto* meta = gguf.FindMetadata(name);
    std::vector<std::uint32_t> out;
    if (meta == nullptr) {
      Fail("missing GGUF array " + name);
      return out;
    }
    const auto push = [&](std::uint64_t value) {
      if (value > std::numeric_limits<std::uint32_t>::max()) {
        Fail("GGUF array value out of range in " + name);
        return false;
      }
      out.push_back(static_cast<std::uint32_t>(value));
      return true;
    };
    if (const auto* values =
            std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      out.reserve(values->size());
      for (const std::uint64_t value : *values) {
        if (!push(value)) {
          return {};
        }
      }
    } else if (const auto* values =
                   std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      out.reserve(values->size());
      for (const std::int64_t value : *values) {
        if (value < 0) {
          Fail("negative GGUF array value in " + name);
          return {};
        }
        if (!push(static_cast<std::uint64_t>(value))) {
          return {};
        }
      }
    } else {
      Fail("GGUF array must contain integers: " + name);
    }
    return out;
  }
};

/// The tensor names that tell a block's two kinds apart.
[[nodiscard]] std::string TensorName(std::uint32_t block,
                                     std::string_view suffix) {
  return "blk." + std::to_string(block) + "." + std::string(suffix);
}

/// A positive, finite epsilon.
[[nodiscard]] bool ValidEps(float value) noexcept {
  return value > 0.0F && value < 1.0F && std::isfinite(value);
}

}  // namespace

std::optional<NemoChonkConfig> ParseNemoChonkConfig(
    const core::GgufReader& gguf, std::string* error_msg) {
  const auto architecture = gguf.GetMetadataString("general.architecture");
  if (!architecture.has_value() || *architecture != kArchitecture) {
    if (error_msg != nullptr) {
      *error_msg = "general.architecture is not nemochonk";
    }
    return std::nullopt;
  }

  Reader r{gguf, error_msg, true, 0};
  NemoChonkConfig c;
  c.block_count = r.U32("block_count");
  // A file without an MTP block carries no nextn key at all; a missing key
  // means zero prediction blocks, so the whole file is trunk.
  if (gguf.FindMetadata(Reader::Key("nextn_predict_layers")) == nullptr) {
    c.nextn_predict_layers = 0;
  } else {
    c.nextn_predict_layers = r.U32("nextn_predict_layers");
  }
  c.context_length = r.U32("context_length");
  c.hidden_size = r.U32("embedding_length");
  c.vocab_size = r.U32("vocab_size");
  c.num_heads = r.U32("attention.head_count");
  c.key_length = r.U32("attention.key_length");
  c.value_length = r.U32("attention.value_length");
  c.rope_freq_base = r.F32("rope.freq_base");
  c.rms_eps = r.F32("attention.layer_norm_rms_epsilon");
  c.layer_norm_eps = r.F32("attention.layer_norm_epsilon");
  c.expert_count = r.U32("expert_count");
  c.expert_used_count = r.U32("expert_used_count");
  c.expert_shared_count = r.U32("expert_shared_count");
  c.expert_gating_func = r.U32("expert_gating_func");
  c.expert_weights_norm = r.Bool("expert_weights_norm");
  c.expert_weights_scale = r.F32("expert_weights_scale");
  c.moe_latent_size = r.U32("moe_latent_size");
  c.router_bias_space = r.String("router_bias_space");
  c.indexer_heads = r.U32("attention.indexer.head_count");
  c.indexer_key_length = r.U32("attention.indexer.key_length");
  c.indexer_top_k = r.U32("attention.indexer.top_k");
  c.ssm_conv_kernel = r.U32("ssm.conv_kernel");
  c.ssm_group_count = r.U32("ssm.group_count");
  c.ssm_state_size = r.U32("ssm.state_size");
  c.ssm_time_step_rank = r.U32("ssm.time_step_rank");
  c.ssm_inner_size = r.U32("ssm.inner_size");
  c.hyper_connection_count = r.U32("hyper_connection.count");
  c.bos_token_id = r.TokenizerU32("bos_token_id");
  c.eos_token_id = r.TokenizerU32("eos_token_id");
  c.unk_token_id = r.TokenizerU32("unknown_token_id");
  c.pad_token_id = r.TokenizerU32("padding_token_id");
  c.add_bos_token = r.TokenizerBool("add_bos_token");
  c.add_eos_token = r.TokenizerBool("add_eos_token");
  c.feed_forward_lengths = r.U32Array("feed_forward_length");
  c.head_count_kv = r.U32Array("attention.head_count_kv");
  c.expert_feed_forward_lengths = r.U32Array("expert_feed_forward_length");
  c.key_count = r.keys;
  if (!r.ok) {
    return std::nullopt;
  }

  const auto fail = [&](std::string message) {
    if (error_msg != nullptr) {
      *error_msg = std::move(message);
    }
    return std::optional<NemoChonkConfig>{};
  };

  if (c.block_count == 0 || c.block_count > kMaxBlockCount) {
    return fail("nemochonk.block_count outside the supported range");
  }
  if (c.nextn_predict_layers >= c.block_count) {
    return fail("nemochonk.nextn_predict_layers leaves no trunk block");
  }
  c.trunk_block_count = c.block_count - c.nextn_predict_layers;
  if (c.hidden_size == 0) {
    return fail("nemochonk.embedding_length is zero");
  }
  if (c.vocab_size == 0) {
    return fail("nemochonk.vocab_size is zero");
  }
  if (c.context_length == 0) {
    return fail("nemochonk.context_length is zero");
  }
  if (c.num_heads == 0 || c.key_length == 0 || c.value_length == 0) {
    return fail("nemochonk.attention head width is zero");
  }
  if (!ValidEps(c.rms_eps)) {
    return fail(
        "nemochonk.attention.layer_norm_rms_epsilon is not a small "
        "positive epsilon");
  }
  if (!ValidEps(c.layer_norm_eps)) {
    return fail(
        "nemochonk.attention.layer_norm_epsilon is not a small "
        "positive epsilon");
  }
  if (c.rope_freq_base <= 0.0F || !std::isfinite(c.rope_freq_base)) {
    return fail("nemochonk.rope.freq_base is not positive");
  }
  if (c.expert_count == 0) {
    return fail("nemochonk.expert_count is zero");
  }
  if (c.expert_used_count == 0 || c.expert_used_count > c.expert_count) {
    return fail("nemochonk.expert_used_count outside 1..expert_count");
  }
  if (c.expert_gating_func != kGatingSigmoid) {
    return fail("nemochonk.expert_gating_func is not sigmoid (2)");
  }
  if (!c.expert_weights_norm) {
    return fail("nemochonk.expert_weights_norm is false");
  }
  if (c.expert_weights_scale <= 0.0F ||
      !std::isfinite(c.expert_weights_scale)) {
    return fail("nemochonk.expert_weights_scale is not positive");
  }
  if (c.moe_latent_size == 0) {
    return fail("nemochonk.moe_latent_size is zero");
  }
  if (std::string_view(c.router_bias_space) != kRouterBiasSpaceScore) {
    return fail("nemochonk.router_bias_space is not \"score\"");
  }
  if (c.indexer_heads == 0 || c.indexer_key_length == 0 ||
      c.indexer_top_k == 0) {
    return fail("nemochonk.attention.indexer.* is zero");
  }
  if (c.ssm_conv_kernel == 0 || c.ssm_group_count == 0 ||
      c.ssm_state_size == 0 || c.ssm_time_step_rank == 0 ||
      c.ssm_inner_size == 0) {
    return fail("nemochonk.ssm.* is zero");
  }
  if (c.ssm_inner_size % c.ssm_group_count != 0) {
    return fail(
        "nemochonk.ssm.inner_size is not a multiple of "
        "nemochonk.ssm.group_count");
  }
  if (c.hyper_connection_count == 0) {
    return fail("nemochonk.hyper_connection.count is zero");
  }
  if (c.feed_forward_lengths.size() != c.block_count) {
    return fail("nemochonk.feed_forward_length length is not block_count");
  }
  if (c.head_count_kv.size() != c.block_count) {
    return fail("nemochonk.attention.head_count_kv length is not block_count");
  }
  if (c.expert_feed_forward_lengths.size() != c.block_count) {
    return fail(
        "nemochonk.expert_feed_forward_length length is not block_count");
  }

  c.layers.assign(c.block_count, NemoChonkLayer{});
  for (std::uint32_t block = 0; block < c.block_count; ++block) {
    const bool gdp = gguf.HasTensor(TensorName(block, "ssm_conv1d.weight"));
    const bool dsa = gguf.HasTensor(TensorName(block, "indexer.attn_k.weight"));
    if (gdp == dsa) {
      return fail("block " + std::to_string(block) +
                  " must carry exactly one "
                  "of " +
                  TensorName(block, "ssm_conv1d.weight") + " and " +
                  TensorName(block, "indexer.attn_k.weight"));
    }
    const bool dense = gguf.HasTensor(TensorName(block, "ffn_up.weight"));
    const bool moe = gguf.HasTensor(TensorName(block, "ffn_up_exps.weight"));
    if (dense && moe) {
      return fail("block " + std::to_string(block) + " carries both " +
                  TensorName(block, "ffn_up.weight") + " and " +
                  TensorName(block, "ffn_up_exps.weight"));
    }
    NemoChonkLayer& layer = c.layers[block];
    layer.mixer = gdp ? NemoChonkMixerKind::kGdp : NemoChonkMixerKind::kDsa;
    layer.ffn = dense
                    ? NemoChonkFfnKind::kDense
                    : (moe ? NemoChonkFfnKind::kMoe : NemoChonkFfnKind::kNone);

    // The per-block metadata must agree with the tensors the block carries.
    if (c.head_count_kv[block] > 1) {
      return fail("nemochonk.attention.head_count_kv is not 0 or 1 on block " +
                  std::to_string(block));
    }
    const bool mixer_kv = c.head_count_kv[block] != 0;
    if (mixer_kv != dsa) {
      return fail(
          "nemochonk.attention.head_count_kv disagrees with the block "
          "tensors on block " +
          std::to_string(block));
    }
    if ((c.feed_forward_lengths[block] != 0) != dense) {
      return fail(
          "nemochonk.feed_forward_length disagrees with the block "
          "tensors on block " +
          std::to_string(block));
    }
    if ((c.expert_feed_forward_lengths[block] != 0) != moe) {
      return fail(
          "nemochonk.expert_feed_forward_length disagrees with the "
          "block tensors on block " +
          std::to_string(block));
    }
  }

  // A trailing MTP block is sparse attention over the latent expert branch.
  for (std::uint32_t block = c.trunk_block_count; block < c.block_count;
       ++block) {
    const NemoChonkLayer& layer = c.layers[block];
    if (layer.mixer != NemoChonkMixerKind::kDsa) {
      return fail("MTP block " + std::to_string(block) +
                  " is not sparse attention");
    }
    if (layer.ffn != NemoChonkFfnKind::kMoe) {
      return fail("MTP block " + std::to_string(block) +
                  " has no latent expert branch");
    }
  }

  return c;
}

}  // namespace superroc::models::nemochonk
