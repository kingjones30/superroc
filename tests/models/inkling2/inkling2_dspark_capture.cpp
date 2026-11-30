// Target decode of the three greedy prompts, 128 new tokens each,
// with SUPERROC_INK_TAP_DUMP writing the visit taps. Exit 77 if a path is
// missing. This tree's decode has one expert path (LaunchInkling2ExpertQ8);
// the run leaves that default in place.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dspark_capture built without HIP\n";
  return 1;
}
#else

namespace fs = std::filesystem;
namespace json = superroc::json;

using superroc::tokenization::TokenId;

namespace {

constexpr std::uint32_t kGoldMagic = 0x444C4F47U;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_dspark_capture: " << msg << "\n";
  std::exit(1);
}

std::string EnvOr(const char* key, const char* fallback) {
  if (const char* env = std::getenv(key); env != nullptr && env[0] != '\0') {
    return env;
  }
  return fallback == nullptr ? std::string() : std::string(fallback);
}

std::uint32_t EnvU32(const char* key, std::uint32_t fallback) {
  const char* env = std::getenv(key);
  if (env == nullptr || env[0] == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const unsigned long value = std::strtoul(env, &end, 10);
  if (end == env || *end != '\0' || value == 0 || value > 4096UL) {
    Fail(std::string(key) + " is not a token count");
  }
  return static_cast<std::uint32_t>(value);
}

struct Prompt {
  std::string id;
  std::string text;
};

std::vector<Prompt> ReadPrompts(const fs::path& path) {
  std::ifstream input(path);
  if (!input) {
    Fail("cannot open prompts " + path.string());
  }
  std::vector<Prompt> prompts;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    json::Value row = json::parse(line);
    prompts.push_back(Prompt{row.member_str("id"), row.member_str("prompt")});
  }
  return prompts;
}

std::vector<TokenId> Tokenize(
    const superroc::tokenization::QwenTokenizer& tokenizer,
    const std::string& prompt) {
  superroc::tokenization::TokenizerOptions options;
  options.add_bos = false;
  options.add_eos = false;
  options.parse_special_tokens = true;
  return tokenizer.Encode(prompt, options);
}

struct TapHeader {
  std::uint32_t magic = 0;
  std::uint32_t version = 0;
  std::uint32_t n_pos = 0;
  std::uint32_t hidden = 0;
  std::uint32_t n_taps = 0;
};

TapHeader ReadHeader(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  TapHeader header;
  if (!in) {
    Fail("cannot open tap file " + path.string());
  }
  in.read(reinterpret_cast<char*>(&header.magic), sizeof(header.magic));
  in.read(reinterpret_cast<char*>(&header.version), sizeof(header.version));
  in.read(reinterpret_cast<char*>(&header.n_pos), sizeof(header.n_pos));
  in.read(reinterpret_cast<char*>(&header.hidden), sizeof(header.hidden));
  in.read(reinterpret_cast<char*>(&header.n_taps), sizeof(header.n_taps));
  if (!in) {
    Fail("tap header short " + path.string());
  }
  return header;
}

void WriteGold(const fs::path& path, const std::string& id,
               std::uint32_t prompt_len, const std::vector<TokenId>& ids) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    Fail("cannot write " + path.string());
  }
  const std::uint32_t magic = kGoldMagic;
  const std::uint32_t gen_len =
      static_cast<std::uint32_t>(ids.size()) - prompt_len;
  const std::uint32_t id_len = static_cast<std::uint32_t>(id.size());
  out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
  out.write(reinterpret_cast<const char*>(&prompt_len), sizeof(prompt_len));
  out.write(reinterpret_cast<const char*>(&gen_len), sizeof(gen_len));
  out.write(reinterpret_cast<const char*>(&id_len), sizeof(id_len));
  out.write(id.data(), static_cast<std::streamsize>(id.size()));
  out.write(reinterpret_cast<const char*>(ids.data()),
            static_cast<std::streamsize>(ids.size() * sizeof(TokenId)));
  if (!out) {
    Fail("gold write failed " + path.string());
  }
}

}  // namespace

int main() {
  const std::string model = EnvOr("SUPERROC_INK_GGUF", nullptr);
  const std::string prompts_path =
      EnvOr("SUPERROC_INK_GREEDY_PROMPTS", nullptr);
  const std::string dump = EnvOr("SUPERROC_INK_TAP_DUMP", nullptr);
  const std::uint32_t n_new = EnvU32("SUPERROC_INK_N", 128);
  if (model.empty() || prompts_path.empty() || dump.empty()) {
    std::cerr
        << "SKIP inkling2_dspark_capture: need model, prompts, dump dir\n";
    return 77;
  }
  if (!fs::is_regular_file(model) || !fs::is_regular_file(prompts_path)) {
    std::cerr << "SKIP inkling2_dspark_capture: a path is not a file\n";
    return 77;
  }

  const auto prompts = ReadPrompts(prompts_path);
  if (prompts.size() != 3) {
    Fail("prompt file has " + std::to_string(prompts.size()) +
         " records, want 3");
  }

  std::string error;
  auto owner = superroc::core::GgufReader::OpenFile(model, &error);
  if (owner == nullptr) {
    Fail(error);
  }
  auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
      std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
      &error);
  if (shared == nullptr) {
    Fail(error);
  }
  const auto policy = superroc::hip::QwenExecutionPolicy::Production();
  constexpr std::uint32_t kContext = 1024;
  auto executor =
      superroc::hip::QwenGpuExecutor::Create(shared, &error, kContext, policy);
  if (executor == nullptr) {
    Fail(error);
  }
  const auto& config = executor->GetConfig();
  if (!config.inkling2) {
    Fail("model is not inkling2");
  }
  std::cout << "INKDSP capture context=" << kContext << " n=" << n_new
            << " policy_fp16_kv=" << (policy.UsesFp16AttentionKv() ? 1 : 0)
            << " hidden=" << config.hidden_size
            << " slots=" << config.LoopSlotCount()
            << " experts=LaunchInkling2ExpertQ8"
            << " expert_env=absent\n";
  std::cout.flush();

  const auto& tokenizer = executor->GetTokenizer();
  const auto t0 = std::chrono::steady_clock::now();
  for (std::size_t s = 0; s < prompts.size(); ++s) {
    const auto prompt_ids = Tokenize(tokenizer, prompts[s].text);
    if (prompt_ids.size() + n_new > kContext) {
      Fail("prompt plus generation exceeds context " +
           std::to_string(prompt_ids.size()));
    }
    executor->Reset();
    TokenId next = executor->ForwardPromptBatch(prompt_ids, 0, true);
    std::vector<TokenId> gold = prompt_ids;
    gold.push_back(next);
    for (std::uint32_t step = 1; step < n_new; ++step) {
      const std::uint32_t pos =
          static_cast<std::uint32_t>(prompt_ids.size() + step - 1);
      next = executor->ForwardToken(gold.back(), pos, true);
      gold.push_back(next);
    }
    char name[32];
    std::snprintf(name, sizeof(name), "seq%03zu.inkt", s);
    const TapHeader header = ReadHeader(fs::path(dump) / name);
    const std::uint32_t want_pos = static_cast<std::uint32_t>(gold.size()) - 1U;
    if (header.magic != 0x544B4E49U || header.version != 1 ||
        header.n_taps != 4 || header.hidden != config.hidden_size ||
        header.n_pos != want_pos) {
      Fail("tap header mismatch magic=" + std::to_string(header.magic) +
           " version=" + std::to_string(header.version) + " n_pos=" +
           std::to_string(header.n_pos) + " want=" + std::to_string(want_pos) +
           " hidden=" + std::to_string(header.hidden) +
           " taps=" + std::to_string(header.n_taps));
    }
    std::snprintf(name, sizeof(name), "seq%03zu.gold", s);
    WriteGold(fs::path(dump) / name, prompts[s].id,
              static_cast<std::uint32_t>(prompt_ids.size()), gold);
    std::cout << "INKDSP seq=" << s << " id=" << prompts[s].id
              << " prompt=" << prompt_ids.size() << " gen=" << n_new
              << " fed=" << want_pos << " first=";
    for (std::uint32_t i = 0; i < 8 && i < n_new; ++i) {
      if (i != 0) {
        std::cout << ",";
      }
      std::cout << gold[prompt_ids.size() + i];
    }
    std::cout << " last=" << gold.back() << "\n";
    std::cout.flush();
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  std::cout << "INKDSP-CAPTURE-OK seconds=" << seconds << "\n";
  return 0;
}

#endif
