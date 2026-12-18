#include "src/models/gemma4/config.hpp"

#include <cmath>
#include <limits>
#include <string_view>
#include <utility>
#include <variant>

#include "src/core/model_family.hpp"

namespace superroc::models::gemma4 {
namespace {

constexpr std::string_view kArchitecture =
    superroc::core::ModelFamilyArch(superroc::core::ModelFamilyId::kGemma4);

/// superroc's GgufReader does not prepend the architecture prefix, so every
/// gemma4.* key is spelled out here once.
constexpr std::string_view kPrefix = "gemma4.";

struct Reader {
  const core::GgufReader& gguf;
  std::string* error;
  bool ok{true};
  std::uint32_t keys{0};

  [[nodiscard]] static std::string Key(std::string_view key) {
    return std::string(kPrefix) + std::string(key);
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

  /// An integer key that may be absent: 0 when the file does not carry it
  /// (the routed-expert keys of a dense model), the value when it does. The
  /// key only counts as read when it is present.
  std::uint32_t U32Opt(std::string_view key) {
    const auto value = gguf.GetMetadataUint32(Key(key));
    if (!value.has_value()) {
      return 0;
    }
    ++keys;
    return *value;
  }

  float F32(std::string_view key) {
    ++keys;
    const auto value = gguf.GetMetadataFloat32(Key(key));
    if (!value || !std::isfinite(*value)) {
      Fail("missing or invalid GGUF float " + Key(key));
      return 0.0F;
    }
    return *value;
  }

  std::uint32_t U32At(std::string_view full_key) {
    ++keys;
    const auto value = gguf.GetMetadataUint32(full_key);
    if (!value.has_value()) {
      Fail("missing or invalid GGUF integer " + std::string(full_key));
      return 0;
    }
    return *value;
  }

  bool BoolAt(std::string_view full_key) {
    ++keys;
    const auto value = gguf.GetMetadataBool(full_key);
    if (!value.has_value()) {
      Fail("missing or invalid GGUF bool " + std::string(full_key));
      return false;
    }
    return *value;
  }

  /// Integer arrays of any width; GGUF writers pick the narrowest type.
  std::vector<std::uint32_t> U32Array(std::string_view key) {
    ++keys;
    const auto* meta = gguf.FindMetadata(Key(key));
    std::vector<std::uint32_t> out;
    if (meta == nullptr) {
      Fail("missing GGUF array " + Key(key));
      return out;
    }
    const auto push = [&](std::uint64_t v) {
      out.push_back(static_cast<std::uint32_t>(
          v > std::numeric_limits<std::uint32_t>::max()
              ? std::numeric_limits<std::uint32_t>::max()
              : v));
    };
    if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      out.reserve(u->size());
      for (auto v : *u) {
        push(v);
      }
    } else if (const auto* s =
                   std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      out.reserve(s->size());
      for (auto v : *s) {
        if (v < 0) {
          Fail("negative GGUF array value in " + Key(key));
          return {};
        }
        push(static_cast<std::uint64_t>(v));
      }
    } else {
      Fail("GGUF array must contain integers: " + Key(key));
    }
    return out;
  }

  /// The per-layer bool array (1 = sliding window). Bool and integer arrays
  /// are both accepted; every entry must be 0 or 1.
  std::vector<std::uint8_t> BoolArray(std::string_view key) {
    ++keys;
    const auto* meta = gguf.FindMetadata(Key(key));
    std::vector<std::uint8_t> out;
    if (meta == nullptr) {
      Fail("missing GGUF array " + Key(key));
      return out;
    }
    const auto push = [&](std::uint64_t v) {
      if (v > 1) {
        Fail("GGUF array " + Key(key) + " has an entry that is not a bool");
        return;
      }
      out.push_back(static_cast<std::uint8_t>(v));
    };
    if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      out.reserve(u->size());
      for (auto v : *u) {
        push(v);
      }
    } else if (const auto* s =
                   std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      out.reserve(s->size());
      for (auto v : *s) {
        if (v < 0) {
          Fail("negative GGUF array value in " + Key(key));
          return {};
        }
        push(static_cast<std::uint64_t>(v));
      }
    } else {
      Fail("GGUF array must contain bools or integers: " + Key(key));
    }
    return out;
  }

  /// Number of entries of the tokenizer's token list: the file states its
  /// vocabulary size nowhere else.
  std::uint32_t TokenCount() {
    ++keys;
    const auto* meta = gguf.FindMetadata("tokenizer.ggml.tokens");
    if (meta == nullptr) {
      Fail("missing GGUF array tokenizer.ggml.tokens");
      return 0;
    }
    const auto* tokens =
        std::get_if<std::vector<std::string_view>>(&meta->value);
    if (tokens == nullptr || tokens->empty() ||
        tokens->size() > std::numeric_limits<std::uint32_t>::max()) {
      Fail("tokenizer.ggml.tokens is not a non-empty string array");
      return 0;
    }
    return static_cast<std::uint32_t>(tokens->size());
  }
};

}  // namespace

std::optional<Config> Config::FromGguf(const core::GgufReader& gguf,
                                       std::string* error_msg) {
  if (gguf.GetMetadataString("general.architecture") != kArchitecture) {
    if (error_msg != nullptr) {
      *error_msg = "general.architecture is not gemma4";
    }
    return std::nullopt;
  }

  Reader r{gguf, error_msg, true, 0};
  Config c;
  c.block_count = r.U32("block_count");
  c.context_length = r.U32("context_length");
  c.embedding_length_per_layer_input =
      r.U32("embedding_length_per_layer_input");
  c.hidden_size = r.U32("embedding_length");
  c.feed_forward_length = r.U32("feed_forward_length");
  c.num_heads = r.U32("attention.head_count");
  c.shared_kv_layers = r.U32("attention.shared_kv_layers");
  c.sliding_window = r.U32("attention.sliding_window");
  c.rms_eps = r.F32("attention.layer_norm_rms_epsilon");
  c.key_length = r.U32("attention.key_length");
  c.value_length = r.U32("attention.value_length");
  c.key_length_swa = r.U32("attention.key_length_swa");
  c.value_length_swa = r.U32("attention.value_length_swa");
  c.rope_dimension_count = r.U32("rope.dimension_count");
  c.rope_dimension_count_swa = r.U32("rope.dimension_count_swa");
  c.rope_freq_base = r.F32("rope.freq_base");
  c.rope_freq_base_swa = r.F32("rope.freq_base_swa");
  c.final_logit_softcapping = r.F32("final_logit_softcapping");
  c.expert_count = r.U32Opt("expert_count");
  c.expert_used_count = r.U32Opt("expert_used_count");
  c.expert_feed_forward_length = r.U32Opt("expert_feed_forward_length");
  c.vocab_size = r.TokenCount();
  c.bos_token_id = r.U32At("tokenizer.ggml.bos_token_id");
  c.eos_token_id = r.U32At("tokenizer.ggml.eos_token_id");
  c.unk_token_id = r.U32At("tokenizer.ggml.unknown_token_id");
  c.pad_token_id = r.U32At("tokenizer.ggml.padding_token_id");
  c.mask_token_id = r.U32At("tokenizer.ggml.mask_token_id");
  c.add_bos_token = r.BoolAt("tokenizer.ggml.add_bos_token");

  {
    auto kv = r.U32Array("attention.head_count_kv");
    if (r.ok) {
      c.head_count_kv = std::move(kv);
    }
  }
  {
    auto pattern = r.BoolArray("attention.sliding_window_pattern");
    if (r.ok) {
      c.sliding_window_pattern = std::move(pattern);
    }
  }

  if (!r.ok) {
    return std::nullopt;
  }
  c.key_count = r.keys;

  auto fail = [&](std::string message) {
    if (error_msg != nullptr) {
      *error_msg = std::move(message);
    }
    return std::nullopt;
  };

  // The checks of the reference engine's loader, then the ones the graph
  // binding needs.
  if (c.block_count != 30 && c.block_count != 60) {
    return fail("gemma4.block_count " + std::to_string(c.block_count) +
                " is not 30 or 60");
  }
  if (c.head_count_kv.size() != c.block_count) {
    return fail("gemma4.attention.head_count_kv length " +
                std::to_string(c.head_count_kv.size()) +
                " disagrees with block_count " + std::to_string(c.block_count));
  }
  if (c.sliding_window_pattern.size() != c.block_count) {
    return fail("gemma4.attention.sliding_window_pattern length " +
                std::to_string(c.sliding_window_pattern.size()) +
                " disagrees with block_count " + std::to_string(c.block_count));
  }
  for (std::uint32_t i = 0; i < c.block_count; ++i) {
    if (c.head_count_kv[i] == 0) {
      return fail("gemma4.attention.head_count_kv entry " + std::to_string(i) +
                  " is 0");
    }
  }
  if (c.sliding_window == 0) {
    return fail("gemma4.attention.sliding_window is 0");
  }
  if (c.key_length_swa != c.value_length_swa ||
      c.key_length_swa != c.rope_dimension_count_swa) {
    return fail("the sliding head width disagrees: key_length_swa " +
                std::to_string(c.key_length_swa) + ", value_length_swa " +
                std::to_string(c.value_length_swa) +
                ", rope.dimension_count_swa " +
                std::to_string(c.rope_dimension_count_swa));
  }
  if (c.key_length != c.value_length ||
      c.key_length != c.rope_dimension_count) {
    return fail("the full head width disagrees: key_length " +
                std::to_string(c.key_length) + ", value_length " +
                std::to_string(c.value_length) + ", rope.dimension_count " +
                std::to_string(c.rope_dimension_count));
  }
  if ((c.key_length_swa != 256 && c.key_length_swa != 512) ||
      (c.key_length != 256 && c.key_length != 512)) {
    return fail("head dims " + std::to_string(c.key_length_swa) +
                " (sliding) and " + std::to_string(c.key_length) +
                " (full) are not 256 or 512");
  }
  if (c.expert_used_count > c.expert_count) {
    return fail(
        "gemma4.expert_used_count " + std::to_string(c.expert_used_count) +
        " is larger than expert_count " + std::to_string(c.expert_count));
  }
  if (c.expert_count == 0) {
    // Dense: the file carries no expert keys. A routed count without the
    // expert count has no meaning.
    if (c.expert_used_count != 0) {
      return fail("gemma4.expert_used_count " +
                  std::to_string(c.expert_used_count) +
                  " without gemma4.expert_count");
    }
  } else if (c.expert_used_count == 0) {
    return fail("gemma4.expert_count without gemma4.expert_used_count");
  }
  if (c.num_heads == 0 || c.hidden_size == 0 || c.context_length == 0 ||
      c.vocab_size == 0) {
    return fail(
        "attention.head_count, embedding_length, context_length and the "
        "token list must all be positive");
  }
  if (c.feed_forward_length == 0 ||
      (c.expert_count != 0 && c.expert_feed_forward_length == 0)) {
    return fail(
        "feed_forward_length and expert_feed_forward_length must be "
        "positive");
  }
  if (c.rms_eps <= 0.0F) {
    return fail("attention.layer_norm_rms_epsilon is not positive");
  }
  if (c.rope_freq_base <= 0.0F || c.rope_freq_base_swa <= 0.0F) {
    return fail("rope.freq_base and rope.freq_base_swa must be positive");
  }
  if (c.final_logit_softcapping <= 0.0F) {
    return fail("final_logit_softcapping is not positive");
  }
  if (c.shared_kv_layers != 0) {
    return fail("only shared_kv_layers 0 is implemented, file asks for " +
                std::to_string(c.shared_kv_layers));
  }
  if (c.embedding_length_per_layer_input != 0) {
    return fail(
        "only embedding_length_per_layer_input 0 is implemented, file asks "
        "for " +
        std::to_string(c.embedding_length_per_layer_input));
  }
  for (const auto [name, id] : {std::pair{"bos_token_id", c.bos_token_id},
                                {"eos_token_id", c.eos_token_id},
                                {"unknown_token_id", c.unk_token_id},
                                {"padding_token_id", c.pad_token_id},
                                {"mask_token_id", c.mask_token_id}}) {
    if (id >= c.vocab_size) {
      return fail(std::string("tokenizer.ggml.") + name + " " +
                  std::to_string(id) + " is not a token (the list has " +
                  std::to_string(c.vocab_size) + ")");
    }
  }

  return c;
}

float EmbeddingScale(std::uint32_t hidden) noexcept {
  return std::sqrt(static_cast<float>(hidden));
}

}  // namespace superroc::models::gemma4
