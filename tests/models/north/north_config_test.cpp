// North Mini Code (cohere2moe) config parse refusals on synthetic GGUFs.
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace {

int g_failures = 0;

void Expect(bool ok, const std::string& msg) {
  if (!ok) {
    std::cerr << "FAIL north_config_test: " << msg << "\n";
    ++g_failures;
  }
}

void AppendBytes(std::vector<std::uint8_t>& buf, const void* data,
                 std::size_t size) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  buf.insert(buf.end(), bytes, bytes + size);
}

template<typename T>
void AppendPod(std::vector<std::uint8_t>& buf, T value) {
  AppendBytes(buf, &value, sizeof(value));
}

void AppendString(std::vector<std::uint8_t>& buf, std::string_view text) {
  AppendPod(buf, static_cast<std::uint64_t>(text.size()));
  AppendBytes(buf, text.data(), text.size());
}

struct Meta {
  std::vector<std::uint8_t> bytes;
  std::uint64_t count = 0;
  void Str(std::string_view k, std::string_view v) {
    AppendString(bytes, k);
    AppendPod(bytes, static_cast<std::uint32_t>(8));
    AppendString(bytes, v);
    ++count;
  }
  void U32(std::string_view k, std::uint32_t v) {
    AppendString(bytes, k);
    AppendPod(bytes, static_cast<std::uint32_t>(4));
    AppendPod(bytes, v);
    ++count;
  }
  void F32(std::string_view k, float v) {
    AppendString(bytes, k);
    AppendPod(bytes, static_cast<std::uint32_t>(6));
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    AppendPod(bytes, bits);
    ++count;
  }
  void Bool(std::string_view k, bool v) {
    AppendString(bytes, k);
    AppendPod(bytes, static_cast<std::uint32_t>(7));
    AppendPod(bytes, static_cast<std::uint8_t>(v ? 1 : 0));
    ++count;
  }
  void U32Array(std::string_view k, const std::vector<std::uint32_t>& vs) {
    AppendString(bytes, k);
    AppendPod(bytes, static_cast<std::uint32_t>(9));
    AppendPod(bytes, static_cast<std::uint32_t>(4));
    AppendPod(bytes, static_cast<std::uint64_t>(vs.size()));
    for (const std::uint32_t v : vs) {
      AppendPod(bytes, v);
    }
    ++count;
  }
};

struct Knobs {
  float freq_base = 50000.0F;
  bool write_freq = true;
  std::uint32_t eos = 255001;
  bool write_eos = true;
  bool write_shared = false;
  std::uint32_t shared = 0;
  bool write_scaling = false;
  std::string scaling = "none";
  bool write_wscale = false;
  float wscale = 1.0F;
  bool write_fai = false;
  std::uint32_t fai = 1;
};

std::vector<std::uint8_t> BuildNorth(const Knobs& kn) {
  Meta m;
  m.Str("general.architecture", "cohere2moe");
  m.U32("cohere2moe.block_count", 49);
  m.U32("cohere2moe.embedding_length", 2048);
  m.U32("cohere2moe.feed_forward_length", 3072);
  m.U32("cohere2moe.attention.head_count", 32);
  m.U32("cohere2moe.attention.head_count_kv", 4);
  m.U32("cohere2moe.attention.key_length", 128);
  m.U32("cohere2moe.attention.value_length", 128);
  m.U32("cohere2moe.context_length", 500000);
  m.U32("cohere2moe.vocab_size", 262144);
  m.F32("cohere2moe.attention.layer_norm_rms_epsilon", 1.0e-6F);
  if (kn.write_freq) {
    m.F32("cohere2moe.rope.freq_base", kn.freq_base);
  }
  m.U32("cohere2moe.rope.dimension_count", 128);
  if (kn.write_scaling) {
    m.Str("cohere2moe.rope.scaling.type", kn.scaling);
  }
  m.U32("cohere2moe.attention.sliding_window", 4096);
  std::vector<std::uint32_t> pattern(49);
  for (std::uint32_t i = 0; i < 49; ++i) {
    pattern[i] = (i % 4U) != 0U ? 1U : 0U;
  }
  m.U32Array("cohere2moe.attention.sliding_window_pattern", pattern);
  m.U32("cohere2moe.leading_dense_block_count", 1);
  m.U32("cohere2moe.expert_count", 128);
  m.U32("cohere2moe.expert_used_count", 8);
  m.U32("cohere2moe.expert_feed_forward_length", 768);
  m.U32("cohere2moe.expert_gating_func", 2);
  m.Bool("cohere2moe.expert_weights_norm", false);
  if (kn.write_wscale) {
    m.F32("cohere2moe.expert_weights_scale", kn.wscale);
  }
  if (kn.write_shared) {
    m.U32("cohere2moe.expert_shared_count", kn.shared);
  }
  if (kn.write_fai) {
    m.U32("cohere2moe.full_attention_interval", kn.fai);
  }
  m.F32("cohere2moe.logit_scale", 1.0F);
  if (kn.write_eos) {
    m.U32("tokenizer.ggml.eos_token_id", kn.eos);
  }
  std::vector<std::uint8_t> head;
  AppendBytes(head, "GGUF", 4);
  AppendPod(head, static_cast<std::uint32_t>(3));
  AppendPod(head, static_cast<std::uint64_t>(1));
  AppendPod(head, m.count);
  AppendBytes(head, m.bytes.data(), m.bytes.size());
  AppendString(head, "token_embd.weight");
  AppendPod(head, static_cast<std::uint32_t>(2));
  AppendPod(head, static_cast<std::uint64_t>(2048));
  AppendPod(head, static_cast<std::uint64_t>(262144));
  AppendPod(head, static_cast<std::uint32_t>(18));  // kIQ3_XXS
  AppendPod(head, static_cast<std::uint64_t>(0));
  while (head.size() % 32 != 0) {
    head.push_back(0);
  }
  // IQ3_XXS: 98 bytes per 256 elements; 2048*262144 elements.
  constexpr std::size_t kTensorBytes = 205520896ULL;
  std::vector<std::uint8_t> buf(head.size() + kTensorBytes, 0);
  std::memcpy(buf.data(), head.data(), head.size());
  return buf;
}

std::optional<superroc::core::ModelConfig> Parse(
    const std::vector<std::uint8_t>& file, std::string& error) {
  const auto reader =
      superroc::core::GgufReader::OpenMemory(file.data(), file.size(), &error);
  Expect(reader != nullptr, "open synthetic north GGUF: " + error);
  if (reader == nullptr) {
    return std::nullopt;
  }
  return reader->ExtractModelConfig(&error);
}

}  // namespace

int main() {
  std::string error;
  {
    const auto cfg = Parse(BuildNorth(Knobs{}), error);
    Expect(cfg.has_value(), "valid north config must load: " + error);
    if (cfg.has_value()) {
      Expect(cfg->cohere2moe && cfg->flint, "north flags");
      Expect(cfg->num_layers == 49U, "49 layers");
      Expect(cfg->vocab_size == 262144U, "vocab");
    }
  }
  {
    Knobs kn;
    kn.write_shared = true;
    kn.shared = 1;
    Expect(!Parse(BuildNorth(kn), error).has_value(),
           "expert_shared_count 1 must refuse: " + error);
  }
  {
    Knobs kn;
    kn.write_shared = true;
    kn.shared = 0;
    Expect(Parse(BuildNorth(kn), error).has_value(),
           "expert_shared_count 0 must load: " + error);
  }
  {
    Knobs kn;
    kn.write_scaling = true;
    kn.scaling = "yarn";
    Expect(!Parse(BuildNorth(kn), error).has_value(),
           "rope scaling yarn must refuse: " + error);
  }
  {
    Knobs kn;
    kn.write_scaling = true;
    kn.scaling = "none";
    Expect(Parse(BuildNorth(kn), error).has_value(),
           "rope scaling none must load: " + error);
  }
  {
    Knobs kn;
    kn.write_wscale = true;
    kn.wscale = 2.0F;
    Expect(!Parse(BuildNorth(kn), error).has_value(),
           "expert_weights_scale 2 must refuse: " + error);
  }
  {
    Knobs kn;
    kn.freq_base = 49999.0F;
    Expect(!Parse(BuildNorth(kn), error).has_value(),
           "rope freq 49999 must refuse: " + error);
  }
  {
    Knobs kn;
    kn.write_fai = true;
    kn.fai = 4;
    Expect(!Parse(BuildNorth(kn), error).has_value(),
           "full_attention_interval 4 must refuse: " + error);
  }
  {
    Knobs kn;
    kn.write_fai = true;
    kn.fai = 1;
    Expect(Parse(BuildNorth(kn), error).has_value(),
           "full_attention_interval 1 must load: " + error);
  }
  {
    Knobs kn;
    kn.eos = 123;
    Expect(!Parse(BuildNorth(kn), error).has_value(),
           "eos 123 must refuse: " + error);
  }
  {
    Knobs kn;
    kn.write_eos = false;
    Expect(!Parse(BuildNorth(kn), error).has_value(),
           "missing eos must refuse: " + error);
  }
  if (g_failures != 0) {
    std::cerr << "north_config_test: " << g_failures << " failures\n";
    return 1;
  }
  std::cout << "north_config_test: PASS\n";
  return 0;
}
