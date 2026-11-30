#include "src/models/raon1/config.hpp"

#include <cmath>
#include <limits>
#include <string_view>
#include <utility>
#include <variant>

#include "src/core/model_family.hpp"

namespace superroc::models::raon1 {
namespace {

constexpr std::string_view kArchitecture =
    superroc::core::ModelFamilyArch(superroc::core::ModelFamilyId::kRaon1);

/// LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID.
constexpr std::uint32_t kGatingSigmoid = 2;

/// superroc's GgufReader does not prepend the architecture prefix, so every
/// raon1.* key is spelled out here once.
constexpr std::string_view kPrefix = "raon1.";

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

  float F32(std::string_view key) {
    ++keys;
    const auto value = gguf.GetMetadataFloat32(Key(key));
    if (!value || !std::isfinite(*value)) {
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
    if (!value.has_value() || value->empty()) {
      Fail("missing or invalid GGUF string " + Key(key));
      return {};
    }
    return std::string(*value);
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

  /// Float arrays of any width.
  std::vector<float> F32Array(std::string_view key) {
    ++keys;
    const auto* meta = gguf.FindMetadata(Key(key));
    std::vector<float> out;
    if (meta == nullptr) {
      Fail("missing GGUF array " + Key(key));
      return out;
    }
    if (const auto* f = std::get_if<std::vector<double>>(&meta->value)) {
      out.reserve(f->size());
      for (auto v : *f) {
        out.push_back(static_cast<float>(v));
      }
    } else if (const auto* u =
                   std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      out.reserve(u->size());
      for (auto v : *u) {
        out.push_back(static_cast<float>(v));
      }
    } else if (const auto* s =
                   std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      out.reserve(s->size());
      for (auto v : *s) {
        out.push_back(static_cast<float>(v));
      }
    } else {
      Fail("GGUF array must contain numbers: " + Key(key));
    }
    return out;
  }

  std::vector<std::string> StringArray(std::string_view key) {
    ++keys;
    const auto* meta = gguf.FindMetadata(Key(key));
    std::vector<std::string> out;
    if (meta == nullptr) {
      Fail("missing GGUF array " + Key(key));
      return out;
    }
    if (const auto* v =
            std::get_if<std::vector<std::string_view>>(&meta->value)) {
      out.reserve(v->size());
      for (auto s : *v) {
        out.emplace_back(s);
      }
    } else {
      Fail("GGUF array must contain strings: " + Key(key));
    }
    return out;
  }
};

}  // namespace

std::optional<Config> Config::FromGguf(const core::GgufReader& gguf,
                                       std::string* error_msg) {
  if (gguf.GetMetadataString("general.architecture") != kArchitecture) {
    if (error_msg != nullptr) {
      *error_msg = "general.architecture is not raon1";
    }
    return std::nullopt;
  }

  Reader r{gguf, error_msg, true, 0};
  Config c;
  c.block_count = r.U32("block_count");
  c.hidden_size = r.U32("embedding_length");
  c.vocab_size = r.U32("vocab_size");
  c.context_length = r.U32("context_length");
  c.feed_forward_length = r.U32("feed_forward_length");
  c.num_heads = r.U32("attention.head_count");
  c.rms_eps = r.F32("attention.layer_norm_rms_epsilon");
  c.latent_norm_eps = r.F32("attention.latent_norm_rms_epsilon");

  c.ssm_conv_kernel = r.U32("ssm.conv_kernel");
  c.ssm_time_step_rank = r.U32("ssm.time_step_rank");
  c.kda_head_dim = r.U32("kda.head_dim");
  c.kda_gate_lower_bound = r.F32("kda.gate_lower_bound");

  c.q_lora_rank = r.U32("attention.q_lora_rank");
  c.kv_lora_rank = r.U32("attention.kv_lora_rank");
  c.key_length_mla = r.U32("attention.key_length_mla");
  c.value_length_mla = r.U32("attention.value_length_mla");
  c.rotary_dim = r.U32("rope.dimension_count");

  c.hc_count = r.U32("hyper_connection.count");
  c.hc_eps = r.F32("hyper_connection.epsilon");
  c.hc_magnitude = r.F32("hyper_connection.magnitude");

  c.situ_beta = r.F32("activation.situ_beta");
  c.situ_linear_beta = r.F32("activation.situ_linear_beta");

  c.expert_count = r.U32("expert_count");
  c.expert_used_count = r.U32("expert_used_count");
  c.expert_gating_func = r.U32("expert_gating_func");
  c.expert_weights_norm = r.Bool("expert_weights_norm");
  c.expert_weights_scale = r.F32("expert_weights_scale");
  c.expert_ffn_length = r.U32("expert_feed_forward_length");
  c.expert_shared_count = r.U32("expert_shared_count");
  c.leading_dense_block_count = r.U32("leading_dense_block_count");

  {
    auto kv = r.U32Array("attention.head_count_kv");
    if (r.ok) {
      c.head_count_kv = std::move(kv);
    }
  }

  // Reasoning-effort metadata: validated, never applied.
  {
    auto layers = r.U32Array("reasoning_effort.layers");
    auto names = r.StringArray("reasoning_effort.names");
    auto alpha = r.F32Array("reasoning_effort.alpha");
    std::string def = r.String("reasoning_effort.default");
    if (r.ok) {
      if (layers.empty() || layers.size() != names.size() ||
          names.size() != alpha.size()) {
        r.Fail(
            "raon1.reasoning_effort.layers/names/alpha must have the same "
            "non-zero length");
      } else {
        bool found = false;
        for (std::size_t i = 0; i < names.size(); ++i) {
          if (names[i].empty()) {
            r.Fail("raon1.reasoning_effort.names has an empty entry");
            break;
          }
          if (!std::isfinite(alpha[i]) || alpha[i] < 0.0F) {
            r.Fail(
                "raon1.reasoning_effort.alpha entries must be finite and "
                "non-negative");
            break;
          }
          if (layers[i] >= c.block_count) {
            r.Fail("raon1.reasoning_effort.layers entry " +
                   std::to_string(layers[i]) + " is not a block (block_count " +
                   std::to_string(c.block_count) + ")");
            break;
          }
          found = found || names[i] == def;
        }
        if (r.ok && !found) {
          r.Fail("raon1.reasoning_effort.default '" + def +
                 "' is not one of raon1.reasoning_effort.names");
        }
      }
      if (r.ok) {
        c.reasoning_effort_layers = std::move(layers);
        c.reasoning_effort_names = std::move(names);
        c.reasoning_effort_alpha = std::move(alpha);
        c.reasoning_effort_default = std::move(def);
      }
    }
  }

  if (!r.ok) {
    return std::nullopt;
  }
  c.key_count = r.keys;

  // The checks of the reference engine's loader, then the ones the graph
  // binding needs.
  auto fail = [&](std::string message) {
    if (error_msg != nullptr) {
      *error_msg = std::move(message);
    }
    return std::nullopt;
  };

  if (c.head_count_kv.size() != c.block_count) {
    return fail("attention.head_count_kv length " +
                std::to_string(c.head_count_kv.size()) +
                " disagrees with block_count " + std::to_string(c.block_count));
  }
  std::uint32_t n_rda = 0;
  for (std::uint32_t i = 0; i < c.block_count; ++i) {
    const std::uint32_t kv = c.head_count_kv[i];
    if (kv == 0) {
      ++n_rda;
    } else if (kv != 1) {
      return fail("Raon-1 mini MLA layers must have one KV head, layer " +
                  std::to_string(i) + " has " + std::to_string(kv));
    }
  }
  if (n_rda == 0 || n_rda == c.block_count) {
    return fail("Raon-1 mini needs both RDA and MLA layers, got " +
                std::to_string(n_rda) + " RDA of " +
                std::to_string(c.block_count) + " layers");
  }
  if (c.hc_count < 2 || c.hc_count > 8) {
    return fail("hyper_connection.count " + std::to_string(c.hc_count) +
                " is not in [2, 8]");
  }
  if (c.ssm_conv_kernel != 4) {
    return fail("ssm.conv_kernel " + std::to_string(c.ssm_conv_kernel) +
                " is not 4");
  }
  if (c.ssm_time_step_rank == 0) {
    return fail("ssm.time_step_rank is 0");
  }
  if (c.q_lora_rank == 0 || c.kv_lora_rank == 0) {
    return fail("q_lora_rank or kv_lora_rank is 0");
  }
  if (c.value_length_mla == 0) {
    return fail("attention.value_length_mla is 0");
  }
  if (c.key_length_mla <= c.rotary_dim) {
    return fail("the MLA key length " + std::to_string(c.key_length_mla) +
                " is not larger than the RoPE dimension " +
                std::to_string(c.rotary_dim));
  }
  if (c.latent_norm_eps <= 0.0F || c.hc_eps <= 0.0F || c.rms_eps <= 0.0F) {
    return fail("a normalization epsilon is not positive");
  }
  if (c.hc_magnitude <= 0.0F) {
    return fail("hyper_connection.magnitude is not positive");
  }
  if (c.situ_beta <= 0.0F || c.situ_linear_beta <= 0.0F) {
    return fail("a SiTU beta is not positive");
  }
  if (c.leading_dense_block_count > c.block_count) {
    return fail("leading_dense_block_count " +
                std::to_string(c.leading_dense_block_count) +
                " is larger than block_count " + std::to_string(c.block_count));
  }
  if (c.kda_head_dim != 16 && c.kda_head_dim != 32 && c.kda_head_dim != 64 &&
      c.kda_head_dim != 128) {
    return fail("RDA head dimension " + std::to_string(c.kda_head_dim) +
                " is not 16, 32, 64 or 128");
  }
  if (c.kda_gate_lower_bound >= 0.0F) {
    return fail(
        "kda.gate_lower_bound must be negative (the bounded decay gate)");
  }
  if (c.num_heads == 0 || c.hidden_size == 0 || c.vocab_size == 0 ||
      c.context_length == 0) {
    return fail(
        "attention.head_count, embedding_length, vocab_size and "
        "context_length must all be positive");
  }
  if (c.expert_gating_func != kGatingSigmoid) {
    return fail(
        "only the sigmoid expert gating function is implemented, file "
        "asks for " +
        std::to_string(c.expert_gating_func));
  }
  if (!c.expert_weights_norm) {
    return fail(
        "only the normalized sigmoid router is implemented "
        "(expert_weights_norm must be true)");
  }
  if (c.expert_weights_scale != 1.0F) {
    return fail("only expert_weights_scale 1.0 is implemented, file asks for " +
                std::to_string(c.expert_weights_scale));
  }
  if (c.expert_count == 0 || c.expert_used_count == 0 ||
      c.expert_used_count > c.expert_count) {
    return fail(
        "expert_count must be positive and expert_used_count in "
        "(0, expert_count]");
  }
  if (c.expert_ffn_length == 0 || c.expert_shared_count == 0) {
    return fail(
        "expert_feed_forward_length and expert_shared_count must be "
        "positive (the shared expert is bound)");
  }
  if (c.leading_dense_block_count > 0 && c.feed_forward_length == 0) {
    return fail(
        "feed_forward_length must be positive when there is a dense "
        "lead block");
  }

  return c;
}

}  // namespace superroc::models::raon1
