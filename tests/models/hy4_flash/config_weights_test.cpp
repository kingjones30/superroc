// Hy4 Flash config and weight binding: a tiny synthetic file with the real
// metadata numbers binds the small global tensors and stops at the first
// huge one; wrong shapes, types and numbers fail naming the key or tensor.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/hy4_flash/config.hpp"
#include "src/models/hy4_flash/weights.hpp"

namespace {

using Metadata =
    std::map<std::string,
             std::variant<std::uint32_t, float, std::string, bool,
                          std::vector<std::uint64_t>, std::vector<std::int64_t>,
                          std::vector<std::uint8_t>>>;

struct TensorSpec {
  std::string name;
  superroc::core::GgmlType type;
  std::vector<std::uint64_t> dims;
};

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
  }
}

// GGUF v3 image with `fields` as metadata and one tensor-info entry per
// spec. Payload bytes are zero; nothing here dequantises them.
// vector<uint8_t> writes a bool array (GGUF array of bool).
std::vector<std::uint8_t> BuildGguf(const Metadata& fields,
                                    const std::vector<TensorSpec>& tensors) {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto begin = bytes.size();
    bytes.resize(begin + sizeof(value));
    std::memcpy(bytes.data() + begin, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(static_cast<std::uint64_t>(value.size()));
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(static_cast<std::uint64_t>(tensors.size()));
  pod(static_cast<std::uint64_t>(fields.size()));
  for (const auto& [key, value] : fields) {
    text(key);
    std::visit(
        [&](const auto& item) {
          using T = std::decay_t<decltype(item)>;
          if constexpr (std::is_same_v<T, std::uint32_t>) {
            pod(std::uint32_t{4});
            pod(item);
          } else if constexpr (std::is_same_v<T, float>) {
            pod(std::uint32_t{6});
            pod(item);
          } else if constexpr (std::is_same_v<T, std::string>) {
            pod(std::uint32_t{8});
            text(item);
          } else if constexpr (std::is_same_v<T, bool>) {
            pod(std::uint32_t{7});
            pod(static_cast<std::uint8_t>(item ? 1 : 0));
          } else if constexpr (std::is_same_v<T, std::vector<std::uint8_t>>) {
            pod(std::uint32_t{9});
            pod(std::uint32_t{7});
            pod(static_cast<std::uint64_t>(item.size()));
            for (const auto entry : item) {
              pod(entry);
            }
          } else {
            pod(std::uint32_t{9});
            using E = typename T::value_type;
            pod(std::uint32_t{std::is_same_v<E, std::uint64_t> ? 10U : 11U});
            pod(static_cast<std::uint64_t>(item.size()));
            for (const auto entry : item) {
              pod(entry);
            }
          }
        },
        value);
  }
  std::uint64_t offset = 0;
  for (const auto& spec : tensors) {
    text(spec.name);
    pod(static_cast<std::uint32_t>(spec.dims.size()));
    for (const auto d : spec.dims) {
      pod(d);
    }
    pod(static_cast<std::uint32_t>(spec.type));
    pod(offset);
    std::size_t elements = 1;
    for (const auto d : spec.dims) {
      elements *= static_cast<std::size_t>(d);
    }
    const std::size_t size =
        superroc::quant::EncodedSizeBytes(spec.type, elements);
    offset = (offset + size + 31) / 32 * 32;
  }
  bytes.resize((bytes.size() + 31) / 32 * 32);
  bytes.resize(bytes.size() + offset);
  return bytes;
}

// Blocks with sparse attention in the contract: 0, 1 then every fourth.
bool IsSparseBlock(std::uint32_t block) {
  return block == 0 || block == 1 || (block >= 5 && (block - 1) % 4 == 0);
}

// The file's real PLE multipliers, offsets and head sizes (headers.txt).
std::vector<std::uint64_t> RealMultipliers() {
  return {81853575799317ULL, 39690085502883ULL, 24229915018165ULL,
          19457948045719ULL, 44729556510419ULL, 84779352922315ULL,
          72974230057307ULL, 21530602121221ULL, 55998057243097ULL,
          29128509562787ULL, 16745155128523ULL, 22474588302733ULL};
}

void RealOffsetsAndSizes(std::vector<std::uint64_t>* offsets,
                         std::vector<std::uint64_t>* sizes) {
  *offsets = {
      0ULL,         10312007ULL,  20624028ULL,  30936067ULL,  41248136ULL,
      51560227ULL,  61872348ULL,  72184471ULL,  82496618ULL,  92808795ULL,
      103120982ULL, 113433189ULL, 123745402ULL, 134057631ULL, 144369872ULL,
      154682121ULL, 164994380ULL, 175306657ULL, 185618940ULL, 195931241ULL,
      206243584ULL, 216555957ULL, 226868354ULL, 237180763ULL, 247493216ULL,
      257805673ULL, 268118156ULL, 278430663ULL, 288743176ULL, 299055707ULL,
      309368250ULL, 319680817ULL, 329993388ULL, 340306001ULL, 350618620ULL,
      360931253ULL, 371243910ULL, 381556591ULL, 391869290ULL, 402182013ULL,
      412494760ULL, 422807519ULL, 433120308ULL, 443433119ULL, 453745942ULL,
      464058809ULL, 474371682ULL, 484684571ULL, 494997474ULL, 505310383ULL,
      515623302ULL, 525936229ULL, 536249186ULL, 546562165ULL, 556875176ULL,
      567188197ULL, 577501254ULL, 587814317ULL, 598127434ULL, 608440557ULL,
      618753686ULL, 629066847ULL, 639380026ULL, 649693215ULL};
  *sizes = {10312007ULL, 10312021ULL, 10312039ULL, 10312069ULL, 10312091ULL,
            10312121ULL, 10312123ULL, 10312147ULL, 10312177ULL, 10312187ULL,
            10312207ULL, 10312213ULL, 10312229ULL, 10312241ULL, 10312249ULL,
            10312259ULL, 10312277ULL, 10312283ULL, 10312301ULL, 10312343ULL,
            10312373ULL, 10312397ULL, 10312409ULL, 10312453ULL, 10312457ULL,
            10312483ULL, 10312507ULL, 10312513ULL, 10312531ULL, 10312543ULL,
            10312567ULL, 10312571ULL, 10312613ULL, 10312619ULL, 10312633ULL,
            10312657ULL, 10312681ULL, 10312699ULL, 10312723ULL, 10312747ULL,
            10312759ULL, 10312789ULL, 10312811ULL, 10312823ULL, 10312867ULL,
            10312873ULL, 10312889ULL, 10312903ULL, 10312909ULL, 10312919ULL,
            10312927ULL, 10312957ULL, 10312979ULL, 10313011ULL, 10313021ULL,
            10313057ULL, 10313063ULL, 10313117ULL, 10313123ULL, 10313129ULL,
            10313161ULL, 10313179ULL, 10313189ULL, 10313201ULL};
}

Metadata RealFields() {
  Metadata fields;
  fields["general.architecture"] = std::string("hy_v4_flash");
  fields["hy_v4_flash.block_count"] = std::uint32_t{43};
  fields["hy_v4_flash.nextn_predict_layers"] = std::uint32_t{1};
  fields["hy_v4_flash.context_length"] = std::uint32_t{1048576};
  fields["hy_v4_flash.embedding_length"] = std::uint32_t{3072};
  fields["hy_v4_flash.vocab_size"] = std::uint32_t{120832};
  fields["hy_v4_flash.feed_forward_length"] = std::uint32_t{13824};
  fields["hy_v4_flash.attention.head_count_kv"] = std::uint32_t{1};
  fields["hy_v4_flash.attention.q_lora_rank"] = std::uint32_t{1024};
  fields["hy_v4_flash.attention.kv_lora_rank"] = std::uint32_t{512};
  fields["hy_v4_flash.attention.key_length"] = std::uint32_t{576};
  fields["hy_v4_flash.attention.value_length"] = std::uint32_t{512};
  fields["hy_v4_flash.attention.key_length_mla"] = std::uint32_t{256};
  fields["hy_v4_flash.attention.value_length_mla"] = std::uint32_t{256};
  fields["hy_v4_flash.rope.dimension_count"] = std::uint32_t{64};
  fields["hy_v4_flash.rope.freq_base"] = 10000000.0F;
  fields["hy_v4_flash.rope.freq_base_swa"] = 10000.0F;
  fields["hy_v4_flash.attention.layer_norm_rms_epsilon"] = 0.00001F;
  fields["hy_v4_flash.attention.sliding_window"] = std::uint32_t{512};
  fields["hy_v4_flash.expert_count"] = std::uint32_t{512};
  fields["hy_v4_flash.expert_used_count"] = std::uint32_t{16};
  fields["hy_v4_flash.expert_latent_length"] = std::uint32_t{1536};
  fields["hy_v4_flash.expert_feed_forward_length"] = std::uint32_t{1536};
  fields["hy_v4_flash.expert_shared_count"] = std::uint32_t{1};
  fields["hy_v4_flash.expert_gating_func"] = std::uint32_t{2};
  fields["hy_v4_flash.expert_weights_norm"] = true;
  fields["hy_v4_flash.expert_weights_scale"] = 3.998F;
  fields["hy_v4_flash.leading_dense_block_count"] = std::uint32_t{1};
  fields["hy_v4_flash.attention.indexer.head_count"] = std::uint32_t{16};
  fields["hy_v4_flash.attention.indexer.key_length"] = std::uint32_t{128};
  fields["hy_v4_flash.attention.indexer.top_k"] = std::uint32_t{2048};
  fields["hy_v4_flash.attention.indexer.kpool"] = std::uint32_t{4};
  fields["hy_v4_flash.hyper_connection.count"] = std::uint32_t{4};
  fields["hy_v4_flash.embedding_length_per_layer_input"] = std::uint32_t{96};
  fields["hy_v4_flash.ple.ngram_size"] = std::uint32_t{3};
  fields["hy_v4_flash.ple.heads_per_ngram"] = std::uint32_t{8};
  std::vector<std::uint64_t> heads;
  std::vector<std::uint8_t> pattern;
  std::vector<std::uint8_t> types;
  for (std::uint32_t b = 0; b < 43; ++b) {
    const bool sparse = b < 42 && IsSparseBlock(b);
    heads.push_back(b < 42 ? (sparse ? 32 : 64) : 64);
    pattern.push_back(b < 42 ? (sparse ? 0 : 1) : 1);
    if (b < 42) {
      types.push_back(sparse ? 1 : 0);
    }
  }
  fields["hy_v4_flash.attention.head_count"] = heads;
  fields["hy_v4_flash.attention.sliding_window_pattern"] = pattern;
  fields["hy_v4_flash.attention.indexer.types"] = types;
  fields["hy_v4_flash.ple.layers"] = std::vector<std::uint64_t>{1, 11, 21, 31};
  std::vector<std::int64_t> mults_signed;
  for (const auto m : RealMultipliers()) {
    mults_signed.push_back(static_cast<std::int64_t>(m));
  }
  fields["hy_v4_flash.ple.layer_multipliers"] = mults_signed;
  std::vector<std::uint64_t> offsets;
  std::vector<std::uint64_t> sizes;
  RealOffsetsAndSizes(&offsets, &sizes);
  fields["hy_v4_flash.ple.head_offsets"] = offsets;
  fields["hy_v4_flash.ple.head_vocab_sizes"] = sizes;
  std::vector<std::uint64_t> token_map(120832);
  for (std::uint64_t i = 0; i < token_map.size(); ++i) {
    token_map[i] = i;
  }
  fields["hy_v4_flash.engram.token_map"] = token_map;
  fields["hy_v4_flash.engram.pad_token_id"] = std::uint32_t{120002};
  fields["tokenizer.ggml.bos_token_id"] = std::uint32_t{120000};
  fields["tokenizer.ggml.eos_token_id"] = std::uint32_t{120025};
  fields["tokenizer.ggml.padding_token_id"] = std::uint32_t{120002};
  fields["tokenizer.ggml.add_bos_token"] = false;
  fields["tokenizer.ggml.add_eos_token"] = false;
  return fields;
}

void Vec(std::vector<TensorSpec>* out, const std::string& name, std::uint64_t n,
         superroc::core::GgmlType type) {
  out->push_back({name, type, {n}});
}

void Mat(std::vector<TensorSpec>* out, const std::string& name,
         std::uint64_t cols, std::uint64_t rows,
         superroc::core::GgmlType type) {
  out->push_back({name, type, {cols, rows}});
}

void SmallGlobals(std::vector<TensorSpec>* tensors) {
  using superroc::core::GgmlType;
  Vec(tensors, "output_norm.weight", 3072, GgmlType::kF32);
  Vec(tensors, "output_hc_base.weight", 4, GgmlType::kF32);
  Mat(tensors, "output_hc_fn.weight", 12288, 4, GgmlType::kF32);
  Vec(tensors, "output_hc_scale.weight", 1, GgmlType::kF32);
}

int SyntheticBindProgress() {
  using superroc::core::GgmlType;
  using superroc::models::hy4_flash::ParseHy4FlashConfig;
  using superroc::models::hy4_flash::Weights;

  const Metadata fields = RealFields();
  // The small globals bind; the first huge tensor stops the bind.
  std::vector<TensorSpec> tensors;
  SmallGlobals(&tensors);
  std::string error;
  const auto bytes = BuildGguf(fields, tensors);
  const auto reader = superroc::core::GgufReader::OpenMemory(
      bytes.data(), bytes.size(), &error);
  Check(reader != nullptr, "open synthetic file: " + error);
  if (reader == nullptr) {
    return 1;
  }
  const auto config = ParseHy4FlashConfig(*reader, &error);
  Check(config.has_value(), "parse real-numbers config: " + error);
  if (!config.has_value()) {
    return 1;
  }
  Check(config->block_count == 43, "block_count 43");
  Check(config->trunk_block_count == 42, "trunk 42 blocks");
  Check(config->layers.size() == 42, "42 layer kinds");
  std::uint32_t sparse = 0;
  for (const auto& layer : config->layers) {
    sparse += layer.sparse ? 1 : 0;
  }
  Check(sparse == 12, "12 sparse blocks");
  Check(config->layers[0].sparse && config->layers[0].dense_ffn,
        "block 0 is sparse attention with a dense FFN");
  Check(!config->layers[2].sparse && config->layers[2].moe,
        "block 2 is a window MoE block");
  Check(config->layers[1].engram && config->layers[11].engram &&
            config->layers[21].engram && config->layers[31].engram,
        "engram on blocks 1, 11, 21, 31");
  Check(!config->layers[5].engram, "no engram on block 5");

  error.clear();
  const bool bound = Weights::Bind(*reader, *config, &error).has_value();
  Check(!bound && error == "missing tensor token_embd.weight",
        "bind stops at token_embd.weight, not: " + error);

  // A wrong shape is refused with the tensor's name. If the binder ever
  // accepted it, the error would name the next missing tensor instead.
  std::vector<TensorSpec> short_tensors;
  SmallGlobals(&short_tensors);
  short_tensors[0].dims = {3071};
  const auto short_bytes = BuildGguf(fields, short_tensors);
  const auto short_reader = superroc::core::GgufReader::OpenMemory(
      short_bytes.data(), short_bytes.size(), &error);
  Check(short_reader != nullptr, "open short-norm file: " + error);
  if (short_reader != nullptr) {
    error.clear();
    const auto short_config = ParseHy4FlashConfig(*short_reader, &error);
    Check(short_config.has_value(), "parse still holds: " + error);
    if (short_config.has_value()) {
      error.clear();
      Check(!Weights::Bind(*short_reader, *short_config, &error).has_value() &&
                error.find("output_norm.weight") != std::string::npos,
            "short output_norm refused by name, not: " + error);
    }
  }

  // A wrong type is refused with the tensor's name (a wide tensor: a 4
  // wide Q8_0 row is not valid GGUF at all).
  std::vector<TensorSpec> typed_tensors;
  SmallGlobals(&typed_tensors);
  typed_tensors[2].type = GgmlType::kQ4_0;
  const auto typed_bytes = BuildGguf(fields, typed_tensors);
  const auto typed_reader = superroc::core::GgufReader::OpenMemory(
      typed_bytes.data(), typed_bytes.size(), &error);
  Check(typed_reader != nullptr, "open typed file: " + error);
  if (typed_reader != nullptr) {
    error.clear();
    const auto typed_config = ParseHy4FlashConfig(*typed_reader, &error);
    if (typed_config.has_value()) {
      error.clear();
      Check(!Weights::Bind(*typed_reader, *typed_config, &error).has_value() &&
                error.find("output_hc_fn.weight") != std::string::npos,
            "Q4_0 fn refused by name, not: " + error);
    }
  }

  // A nextn tensor is left out, counted, never rejected.
  std::vector<TensorSpec> nextn_tensors;
  SmallGlobals(&nextn_tensors);
  nextn_tensors.push_back(
      {"blk.42.attn_gate.weight", GgmlType::kQ8_0, {3072, 8192}});
  const auto nextn_bytes = BuildGguf(fields, nextn_tensors);
  const auto nextn_reader = superroc::core::GgufReader::OpenMemory(
      nextn_bytes.data(), nextn_bytes.size(), &error);
  Check(nextn_reader != nullptr, "open nextn file: " + error);
  if (nextn_reader != nullptr) {
    error.clear();
    const auto nextn_config = ParseHy4FlashConfig(*nextn_reader, &error);
    if (nextn_config.has_value()) {
      error.clear();
      Check(!Weights::Bind(*nextn_reader, *nextn_config, &error).has_value() &&
                error == "missing tensor token_embd.weight",
            "blk.42 tensor left out, not: " + error);
    }
  }
  return 0;
}

void ConfigNegatives() {
  using superroc::models::hy4_flash::ParseHy4FlashConfig;
  const auto refuse = [&](const std::string& what, Metadata fields,
                          const std::string& key) {
    std::string error;
    const auto bytes = BuildGguf(fields, {});
    const auto reader = superroc::core::GgufReader::OpenMemory(
        bytes.data(), bytes.size(), &error);
    Check(reader != nullptr, "open " + what + " file: " + error);
    if (reader == nullptr) {
      return;
    }
    error.clear();
    Check(!ParseHy4FlashConfig(*reader, &error).has_value() &&
              error.find(key) != std::string::npos,
          what + " refused naming " + key + ", not: " + error);
  };
  {
    Metadata fields = RealFields();
    fields["hy_v4_flash.embedding_length"] = std::uint32_t{2048};
    refuse("short hidden", fields, "hy_v4_flash.embedding_length");
  }
  {
    Metadata fields = RealFields();
    fields["hy_v4_flash.expert_count"] = std::uint32_t{256};
    refuse("256 experts", fields, "hy_v4_flash.expert_count");
  }
  {
    Metadata fields = RealFields();
    fields["hy_v4_flash.attention.sliding_window"] = std::uint32_t{511};
    refuse("511 window", fields, "hy_v4_flash.attention.sliding_window");
  }
  {
    Metadata fields = RealFields();
    auto pattern = std::get<std::vector<std::uint8_t>>(
        fields["hy_v4_flash.attention.sliding_window_pattern"]);
    pattern[5] = 1;
    fields["hy_v4_flash.attention.sliding_window_pattern"] = pattern;
    refuse("windowed block 5", fields, "hy_v4_flash.attention.indexer.types");
  }
  {
    Metadata fields = RealFields();
    fields["hy_v4_flash.ple.layers"] =
        std::vector<std::uint64_t>{1, 11, 21, 30};
    refuse("ple.layers off by one", fields, "hy_v4_flash.ple.layers");
  }
  {
    Metadata fields = RealFields();
    fields["tokenizer.ggml.add_bos_token"] = true;
    refuse("added bos", fields, "tokenizer.ggml.add_bos_token");
  }
}

void RealFile(const char* path) {
  using superroc::models::hy4_flash::ParseHy4FlashConfig;
  using superroc::models::hy4_flash::Weights;
  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  Check(reader != nullptr, "open model file: " + error);
  if (reader == nullptr) {
    return;
  }
  const auto config = ParseHy4FlashConfig(*reader, &error);
  Check(config.has_value(), "parse model config: " + error);
  if (!config.has_value()) {
    return;
  }
  const auto weights = Weights::Bind(*reader, *config, &error);
  Check(weights.has_value(), "bind model file: " + error);
  if (!weights.has_value()) {
    return;
  }
  Check(weights->bound_tensors + weights->skipped_tensors ==
            reader->GetTensorCount(),
        "every tensor bound or left out");
  Check(weights->skipped_tensors > 0, "block 42 left on disk");
  Check(weights->layers.size() == 42, "42 layer weight sets");
  Check(!weights->token_embd.empty() && !weights->output.empty(),
        "embeddings bound");
  Check(!weights->layers[0].ffn_gate.empty() &&
            weights->layers[0].ffn_gate_exps.empty(),
        "block 0 is dense");
  Check(!weights->layers[1].ffn_gate_exps.empty() &&
            !weights->layers[1].engram_kv.empty(),
        "block 1 is MoE with engram");
  Check(weights->layers[2].engram_kv.empty(), "no engram on block 2");
  Check(!weights->layers[11].engram_kv.empty(), "engram on block 11");
}

}  // namespace

int main(int argc, char** argv) {
  if (SyntheticBindProgress() != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  ConfigNegatives();
  if (argc > 1) {
    RealFile(argv[1]);
  } else {
    std::cout << "no model file: full bind untested here\n";
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "config_weights_test: ALL OK\n";
  return EXIT_SUCCESS;
}
