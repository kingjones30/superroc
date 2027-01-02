#include "src/models/hy4_flash/config.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "src/core/model_family.hpp"

namespace superroc::models::hy4_flash {
namespace {

constexpr std::string_view kArchitecture =
    superroc::core::ModelFamilyArch(superroc::core::ModelFamilyId::kHy4Flash);

// The GGUF reader does not prepend the architecture prefix, so every
// hy_v4_flash.* key is spelled out here once.
constexpr std::string_view kPrefix = "hy_v4_flash.";
constexpr std::string_view kTokenizerPrefix = "tokenizer.ggml.";

// The contract's numbers: every kernel of the engine is built for these.
constexpr std::uint32_t kBlockCount = 43;
constexpr std::uint32_t kNextnLayers = 1;
constexpr std::uint32_t kHidden = 3072;
constexpr std::uint32_t kVocab = 120832;
constexpr std::uint32_t kContext = 1048576;
constexpr std::uint32_t kFeedForward = 13824;
constexpr std::uint32_t kQLora = 1024;
constexpr std::uint32_t kKvLora = 512;
constexpr std::uint32_t kKeyLength = 576;
constexpr std::uint32_t kValueKept = 512;
constexpr std::uint32_t kMlaHead = 256;
constexpr std::uint32_t kRopeDims = 64;
constexpr std::uint32_t kExperts = 512;
constexpr std::uint32_t kExpertsUsed = 16;
constexpr std::uint32_t kExpertLatent = 1536;
constexpr std::uint32_t kExpertFf = 1536;
constexpr std::uint32_t kSharedExperts = 1;
constexpr std::uint32_t kGatingSigmoid = 2;
constexpr std::uint32_t kWindow = 512;
constexpr std::uint32_t kIndexerHeads = 16;
constexpr std::uint32_t kIndexerKeys = 128;
constexpr std::uint32_t kIndexerTopK = 2048;
constexpr std::uint32_t kKpool = 4;
constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kSparseHeads = 32;
constexpr std::uint32_t kWindowHeads = 64;
constexpr std::uint32_t kSparseBlocks = 12;
constexpr std::uint32_t kEngramRowDim = 96;
constexpr std::uint32_t kEngramNgram = 3;
constexpr std::uint32_t kEngramHeadsPerNgram = 8;
constexpr std::uint32_t kLeadingDense = 1;
constexpr std::uint32_t kBos = 120000;
constexpr std::uint32_t kEos = 120025;
constexpr std::uint32_t kPad = 120002;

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

  // Integer arrays of any width; GGUF writers pick the narrowest type.
  // Bool arrays decode to 0/1 the same way.
  std::vector<std::uint64_t> U64Array(std::string_view key) {
    ++keys;
    const std::string name = Key(key);
    const auto* meta = gguf.FindMetadata(name);
    std::vector<std::uint64_t> out;
    if (meta == nullptr) {
      Fail("missing GGUF array " + name);
      return out;
    }
    if (const auto* values =
            std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      out = *values;
    } else if (const auto* values =
                   std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      out.reserve(values->size());
      for (const std::int64_t value : *values) {
        if (value < 0) {
          Fail("negative GGUF array value in " + name);
          return {};
        }
        out.push_back(static_cast<std::uint64_t>(value));
      }
    } else {
      Fail("GGUF array must contain integers: " + name);
    }
    return out;
  }
};

// "key is got, expected want": every geometry refusal names both numbers.
[[nodiscard]] std::string Mismatch(std::string_view key, std::uint64_t got,
                                   std::uint64_t want) {
  return std::string(kPrefix) + std::string(key) + " is " +
         std::to_string(got) + ", expected " + std::to_string(want);
}

[[nodiscard]] std::string FloatMismatch(std::string_view key, float got,
                                        float want) {
  return std::string(kPrefix) + std::string(key) + " is " +
         std::to_string(got) + ", expected " + std::to_string(want);
}

}  // namespace

std::optional<Hy4FlashConfig> ParseHy4FlashConfig(const core::GgufReader& gguf,
                                                  std::string* error_msg) {
  const auto architecture = gguf.GetMetadataString("general.architecture");
  if (!architecture.has_value() || *architecture != kArchitecture) {
    if (error_msg != nullptr) {
      *error_msg = "general.architecture is not hy_v4_flash";
    }
    return std::nullopt;
  }

  Reader r{gguf, error_msg, true, 0};
  Hy4FlashConfig c;
  c.block_count = r.U32("block_count");
  const std::uint32_t nextn = r.U32("nextn_predict_layers");
  c.context_length = r.U32("context_length");
  c.hidden_size = r.U32("embedding_length");
  c.vocab_size = r.U32("vocab_size");
  c.feed_forward_length = r.U32("feed_forward_length");
  const std::uint32_t head_count_kv = r.U32("attention.head_count_kv");
  c.q_lora_rank = r.U32("attention.q_lora_rank");
  c.kv_lora_rank = r.U32("attention.kv_lora_rank");
  c.key_length = r.U32("attention.key_length");
  c.value_length = r.U32("attention.value_length");
  c.key_length_mla = r.U32("attention.key_length_mla");
  c.value_length_mla = r.U32("attention.value_length_mla");
  c.head_dim_rope = r.U32("rope.dimension_count");
  c.rope_freq_base = r.F32("rope.freq_base");
  c.rope_freq_base_swa = r.F32("rope.freq_base_swa");
  c.rms_eps = r.F32("attention.layer_norm_rms_epsilon");
  c.sliding_window = r.U32("attention.sliding_window");
  c.expert_count = r.U32("expert_count");
  c.expert_used_count = r.U32("expert_used_count");
  c.expert_latent_length = r.U32("expert_latent_length");
  c.expert_feed_forward_length = r.U32("expert_feed_forward_length");
  c.expert_shared_count = r.U32("expert_shared_count");
  c.expert_gating_func = r.U32("expert_gating_func");
  c.expert_weights_norm = r.Bool("expert_weights_norm");
  c.expert_weights_scale = r.F32("expert_weights_scale");
  c.leading_dense_blocks = r.U32("leading_dense_block_count");
  c.indexer_heads = r.U32("attention.indexer.head_count");
  c.indexer_key_length = r.U32("attention.indexer.key_length");
  c.indexer_top_k = r.U32("attention.indexer.top_k");
  c.indexer_kpool = r.U32("attention.indexer.kpool");
  c.stream_count = r.U32("hyper_connection.count");
  c.engram_row_dim = r.U32("embedding_length_per_layer_input");
  c.engram_ngram = r.U32("ple.ngram_size");
  c.engram_heads_per_ngram = r.U32("ple.heads_per_ngram");
  const std::vector<std::uint64_t> head_count =
      r.U64Array("attention.head_count");
  const std::vector<std::uint64_t> pattern =
      r.U64Array("attention.sliding_window_pattern");
  const std::vector<std::uint64_t> indexer_types =
      r.U64Array("attention.indexer.types");
  const std::vector<std::uint64_t> ple_layers = r.U64Array("ple.layers");
  c.engram_multipliers = r.U64Array("ple.layer_multipliers");
  c.engram_head_offsets = r.U64Array("ple.head_offsets");
  c.engram_head_sizes = r.U64Array("ple.head_vocab_sizes");
  const std::vector<std::uint64_t> token_map = r.U64Array("engram.token_map");
  c.engram_pad_id = r.U32("engram.pad_token_id");
  c.bos_token_id = r.TokenizerU32("bos_token_id");
  c.eos_token_id = r.TokenizerU32("eos_token_id");
  c.pad_token_id = r.TokenizerU32("padding_token_id");
  c.add_bos_token = r.TokenizerBool("add_bos_token");
  c.add_eos_token = r.TokenizerBool("add_eos_token");
  c.key_count = r.keys;
  if (!r.ok) {
    return std::nullopt;
  }

  const auto fail = [&](std::string message) {
    if (error_msg != nullptr) {
      *error_msg = std::move(message);
    }
    return std::optional<Hy4FlashConfig>{};
  };
  const auto expect = [&](std::string_view key, std::uint64_t got,
                          std::uint64_t want) -> bool {
    if (got != want) {
      fail(Mismatch(key, got, want));
      return false;
    }
    return true;
  };

  if (!expect("block_count", c.block_count, kBlockCount)) {
    return std::nullopt;
  }
  if (!expect("nextn_predict_layers", nextn, kNextnLayers)) {
    return std::nullopt;
  }
  c.trunk_block_count = c.block_count - nextn;
  if (!expect("context_length", c.context_length, kContext)) {
    return std::nullopt;
  }
  if (!expect("embedding_length", c.hidden_size, kHidden)) {
    return std::nullopt;
  }
  if (!expect("vocab_size", c.vocab_size, kVocab)) {
    return std::nullopt;
  }
  if (!expect("feed_forward_length", c.feed_forward_length, kFeedForward)) {
    return std::nullopt;
  }
  if (!expect("attention.head_count_kv", head_count_kv, 1)) {
    return std::nullopt;
  }
  if (!expect("attention.q_lora_rank", c.q_lora_rank, kQLora)) {
    return std::nullopt;
  }
  if (!expect("attention.kv_lora_rank", c.kv_lora_rank, kKvLora)) {
    return std::nullopt;
  }
  if (!expect("attention.key_length", c.key_length, kKeyLength)) {
    return std::nullopt;
  }
  if (!expect("attention.value_length", c.value_length, kValueKept)) {
    return std::nullopt;
  }
  if (!expect("attention.key_length_mla", c.key_length_mla, kMlaHead)) {
    return std::nullopt;
  }
  if (!expect("attention.value_length_mla", c.value_length_mla, kMlaHead)) {
    return std::nullopt;
  }
  if (!expect("rope.dimension_count", c.head_dim_rope, kRopeDims)) {
    return std::nullopt;
  }
  if (c.rope_freq_base != 1e7F) {
    return fail(FloatMismatch("rope.freq_base", c.rope_freq_base, 1e7F));
  }
  if (c.rope_freq_base_swa != 1e4F) {
    return fail(
        FloatMismatch("rope.freq_base_swa", c.rope_freq_base_swa, 1e4F));
  }
  if (c.rms_eps != 1e-5F) {
    return fail(
        FloatMismatch("attention.layer_norm_rms_epsilon", c.rms_eps, 1e-5F));
  }
  if (!expect("attention.sliding_window", c.sliding_window, kWindow)) {
    return std::nullopt;
  }
  if (!expect("expert_count", c.expert_count, kExperts)) {
    return std::nullopt;
  }
  if (!expect("expert_used_count", c.expert_used_count, kExpertsUsed)) {
    return std::nullopt;
  }
  if (!expect("expert_latent_length", c.expert_latent_length, kExpertLatent)) {
    return std::nullopt;
  }
  if (!expect("expert_feed_forward_length", c.expert_feed_forward_length,
              kExpertFf)) {
    return std::nullopt;
  }
  if (!expect("expert_shared_count", c.expert_shared_count, kSharedExperts)) {
    return std::nullopt;
  }
  if (!expect("expert_gating_func", c.expert_gating_func, kGatingSigmoid)) {
    return std::nullopt;
  }
  if (!c.expert_weights_norm) {
    return fail(std::string(kPrefix) +
                "expert_weights_norm is false, expected true");
  }
  if (c.expert_weights_scale != 3.998F) {
    return fail(
        FloatMismatch("expert_weights_scale", c.expert_weights_scale, 3.998F));
  }
  if (!expect("leading_dense_block_count", c.leading_dense_blocks,
              kLeadingDense)) {
    return std::nullopt;
  }
  if (!expect("attention.indexer.head_count", c.indexer_heads, kIndexerHeads)) {
    return std::nullopt;
  }
  if (!expect("attention.indexer.key_length", c.indexer_key_length,
              kIndexerKeys)) {
    return std::nullopt;
  }
  if (!expect("attention.indexer.top_k", c.indexer_top_k, kIndexerTopK)) {
    return std::nullopt;
  }
  if (!expect("attention.indexer.kpool", c.indexer_kpool, kKpool)) {
    return std::nullopt;
  }
  if (!expect("hyper_connection.count", c.stream_count, kStreams)) {
    return std::nullopt;
  }
  if (!expect("embedding_length_per_layer_input", c.engram_row_dim,
              kEngramRowDim)) {
    return std::nullopt;
  }
  if (!expect("ple.ngram_size", c.engram_ngram, kEngramNgram)) {
    return std::nullopt;
  }
  if (!expect("ple.heads_per_ngram", c.engram_heads_per_ngram,
              kEngramHeadsPerNgram)) {
    return std::nullopt;
  }

  // The block kinds come from the sliding-window pattern: false is a sparse
  // block, true a window block. The head counts and the indexer flags must
  // say the same, and twelve blocks are sparse.
  if (pattern.size() != c.block_count) {
    return fail(Mismatch("attention.sliding_window_pattern.length",
                         pattern.size(), c.block_count));
  }
  if (head_count.size() != c.block_count) {
    return fail(Mismatch("attention.head_count.length", head_count.size(),
                         c.block_count));
  }
  if (indexer_types.size() != c.trunk_block_count) {
    return fail(Mismatch("attention.indexer.types.length", indexer_types.size(),
                         c.trunk_block_count));
  }
  c.layers.assign(c.trunk_block_count, Hy4FlashLayer{});
  std::uint32_t sparse = 0;
  for (std::uint32_t block = 0; block < c.trunk_block_count; ++block) {
    if (pattern[block] != 0 && pattern[block] != 1) {
      return fail(
          Mismatch("attention.sliding_window_pattern", pattern[block], 1));
    }
    const bool is_sparse = pattern[block] == 0;
    const std::uint64_t heads = head_count[block];
    if (is_sparse != (indexer_types[block] != 0)) {
      return fail(std::string(kPrefix) +
                  "attention.indexer.types disagrees with "
                  "attention.sliding_window_pattern on block " +
                  std::to_string(block));
    }
    if (is_sparse != (heads == kSparseHeads) ||
        (!is_sparse && heads != kWindowHeads)) {
      return fail(Mismatch("attention.head_count", heads,
                           is_sparse ? kSparseHeads : kWindowHeads));
    }
    Hy4FlashLayer& layer = c.layers[block];
    layer.sparse = is_sparse;
    layer.heads = static_cast<std::uint32_t>(heads);
    layer.dense_ffn = block < c.leading_dense_blocks;
    layer.moe = !layer.dense_ffn;
    sparse += is_sparse ? 1 : 0;
  }
  if (sparse != kSparseBlocks) {
    return fail(Mismatch("sparse blocks", sparse, kSparseBlocks));
  }

  // Engram sits before the attention of blocks 1, 11, 21 and 31.
  static constexpr std::uint32_t kEngramBlocks[4] = {1, 11, 21, 31};
  if (ple_layers.size() != 4) {
    return fail(Mismatch("ple.layers.length", ple_layers.size(), 4));
  }
  for (std::size_t i = 0; i < 4; ++i) {
    if (ple_layers[i] != kEngramBlocks[i]) {
      return fail(Mismatch("ple.layers", ple_layers[i], kEngramBlocks[i]));
    }
    c.layers[kEngramBlocks[i]].engram = true;
    c.engram_blocks.push_back(kEngramBlocks[i]);
  }
  if (c.engram_multipliers.size() != 12) {
    return fail(Mismatch("ple.layer_multipliers.length",
                         c.engram_multipliers.size(), 12));
  }
  if (c.engram_head_offsets.size() != 64) {
    return fail(
        Mismatch("ple.head_offsets.length", c.engram_head_offsets.size(), 64));
  }
  if (c.engram_head_sizes.size() != 64) {
    return fail(Mismatch("ple.head_vocab_sizes.length",
                         c.engram_head_sizes.size(), 64));
  }
  if (token_map.size() != c.vocab_size) {
    return fail(
        Mismatch("engram.token_map.length", token_map.size(), c.vocab_size));
  }
  c.token_map.assign(token_map.begin(), token_map.end());
  if (!expect("engram.pad_token_id", c.engram_pad_id, kPad)) {
    return std::nullopt;
  }

  if (c.bos_token_id != kBos) {
    return fail("tokenizer.ggml.bos_token_id is " +
                std::to_string(c.bos_token_id) + ", expected " +
                std::to_string(kBos));
  }
  if (c.eos_token_id != kEos) {
    return fail("tokenizer.ggml.eos_token_id is " +
                std::to_string(c.eos_token_id) + ", expected " +
                std::to_string(kEos));
  }
  if (c.pad_token_id != kPad) {
    return fail("tokenizer.ggml.padding_token_id is " +
                std::to_string(c.pad_token_id) + ", expected " +
                std::to_string(kPad));
  }
  if (c.add_bos_token) {
    return fail(
        "tokenizer.ggml.add_bos_token is true, expected false (no bos is "
        "added to a prompt)");
  }
  if (c.add_eos_token) {
    return fail("tokenizer.ggml.add_eos_token is true, expected false");
  }
  return c;
}

}  // namespace superroc::models::hy4_flash
