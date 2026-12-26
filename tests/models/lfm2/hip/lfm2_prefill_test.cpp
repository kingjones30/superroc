// Prompt passes of an LFM2 or LFM2.5 file against the same text read one token
// at a time: the predictions at the end of the prompt and behind each of the
// next tokens of the text, for prompts of 2 to 6000 tokens (the longest takes
// two passes).
// usage: lfm2_prefill_test [gguf]  (or LFM2_A_GGUF), LFM2_TEXT_FILE = any text
// Exit 0 pass, 1 fail, 77 skipped (no file named).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "tests/models/lfm2/hip/lfm2_logits.hpp"

namespace {

std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error(std::string("cannot open ") + path);
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

int main(int argc, char** argv) {
  const char* configured = argc >= 2 ? argv[1] : std::getenv("LFM2_A_GGUF");
  if (configured == nullptr) {
    std::cerr << "SKIP lfm2_prefill_test: LFM2_A_GGUF is not set\n";
    return 77;
  }
  const std::string path = configured;
  try {
    std::string err;
    auto opened = superroc::core::GgufReader::OpenFile(path, &err);
    if (opened == nullptr) {
      std::cerr << "SKIP lfm2_prefill_test: " << path << " unreadable: " << err
                << '\n';
      return 77;
    }
    std::shared_ptr<const superroc::core::GgufReader> reader(std::move(opened));
    superroc::hip::QwenExecutionPolicy policy;  // LFM2 (lfm2_ppl policy)
    // The cache a server uses. lfm2_decode_test also reads short prompts over
    // the full-precision one.
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp16;
    policy.fuse_qk_norm_rope_kv = false;
    constexpr std::uint32_t kContext = 8192;
    auto executor = superroc::hip::QwenGpuExecutor::CreateFromGguf(
        reader, &err, kContext, policy);
    if (executor == nullptr) {
      std::cerr << "FAIL load " << err << '\n';
      return 1;
    }
    const auto& config = executor->GetConfig();
    if (!config.lfm2) {
      std::cerr << "FAIL not an lfm2 config\n";
      return 1;
    }
    const char* configured_text = std::getenv("LFM2_TEXT_FILE");
    if (configured_text == nullptr) {
      std::cerr << "SKIP lfm2_prefill_test: LFM2_TEXT_FILE is not set\n";
      return 77;
    }
    std::string text;
    try {
      text = ReadFile(configured_text);
    } catch (const std::exception&) {
      std::cerr << "SKIP lfm2_prefill_test: LFM2_TEXT_FILE is not set\n";
      return 77;
    }
    // Repeat the text until it is long enough for every length below.
    std::string big;
    for (int r = 0; r < 8; ++r)
      big += text;
    const auto& tokenizer = executor->GetTokenizer();
    superroc::tokenization::TokenizerOptions options;
    options.add_bos = tokenizer.AddBosToken();
    auto all = tokenizer.Encode(big, options);
    std::cout << "readme_bytes=" << text.size() << " tokens=" << all.size()
              << " add_bos=" << (options.add_bos ? 1 : 0) << '\n';
    if (all.size() < 6100) {
      std::cerr << "FAIL only " << all.size() << " tokens, want >= 6100\n";
      return 1;
    }

    // The predictions at the end of the prompt and behind each of the next
    // tokens of the text. Those need the attention rows and the
    // short-convolution state that the prompt left behind, and both paths read
    // the same tokens.
    constexpr std::size_t kNextTokens = 16;
    const auto along = [&](std::size_t length, bool batch) {
      const std::span<const superroc::tokenization::TokenId> prompt(all.data(),
                                                                    length);
      std::vector<std::vector<float>> logits;
      const auto keep = [&] {
        const auto last = executor->CopyLastLogits();
        logits.emplace_back(last.begin(), last.end());
      };
      executor->Reset();
      if (batch) {
        (void)executor->ForwardPromptBatch(prompt, 0, true);
      } else {
        for (std::size_t i = 0; i < length; ++i)
          (void)executor->ForwardToken(prompt[i], static_cast<std::uint32_t>(i),
                                       i + 1 == length);
      }
      keep();
      for (std::size_t i = length; i < length + kNextTokens; ++i) {
        (void)executor->ForwardToken(all[i], static_cast<std::uint32_t>(i),
                                     true);
        keep();
      }
      return logits;
    };

    // Two exact paths can part at one position (see lfm2_decode_test), so the
    // median over the positions has the strict limit and a single one a loose
    // limit: at most 0.06 was measured without experts and 0.19 with them. Each
    // length stands for itself: passes of more than 512 rows, and a prompt of
    // two passes (6000 = 4096 + 1904), must not hide behind the short ones.
    const double limit =
        superroc::test::MaxPathDivergence(config.expert_count > 0);
    constexpr double kSinglePosition = 3;
    bool ok = true;
    for (const std::size_t length : {2, 17, 512, 3000, 6000}) {
      const auto pass = along(length, true);
      const auto reference = along(length, false);
      std::vector<double> apart;
      for (std::size_t i = 0; i < pass.size(); ++i)
        apart.push_back(superroc::test::LogitDivergence(reference[i], pass[i]));
      const double median = superroc::test::Median(apart);
      const double worst = *std::ranges::max_element(apart);
      const bool good = median <= limit && worst <= kSinglePosition * limit;
      ok = ok && good;
      std::cout << (good ? "ok   " : "FAIL ") << length
                << " prompt tokens: divergence " << apart.front()
                << " at their end, median " << median << ", at most " << worst
                << " over the next " << kNextTokens << " tokens (limits "
                << limit << ", " << kSinglePosition * limit << ")\n";
    }
    if (!ok) {
      std::cerr << "FAIL lfm2_prefill_test\n";
      return 1;
    }
    std::cout << "lfm2_prefill_test ALL PASS\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL " << ex.what() << '\n';
    return 1;
  }
}
