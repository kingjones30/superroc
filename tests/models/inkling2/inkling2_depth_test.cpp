// Inkling 2: end-to-end gate for V5 at depth.
// The unit/short-context gates never route V5 (n <= 8192), so this binary
// exercises n > 8192 end to end on the A4H8X file:
//   PPL at depth: one 20480-token chunk of wiki.test.raw, PPL scored
//     the forward test's way (logits at position i score token i+1) over
//     positions 10240..20478 (10239 tokens). Gate: |PPL5/PPL4 - 1| <= 0.002.
//   Long greedy: prompt = first 18000 corpus tokens + the summarize
//     suffix, greedy 64 tokens, V4 vs V5 (report-only).
//   Speed at depth: decode tok/s after a 16384- and a 32768-token
//     prompt (batched prompt pass, then timed decodes), V4 vs V5, A-B-A-B.
// Env: SUPERROC_INK_GGUF (required, also argv[1]),
//   SUPERROC_INK_PPL_TEXT (text file, default ppl.txt),
//   SUPERROC_INK_CTX (default 33280),
//   SUPERROC_INK_DEPTH_MODE (comma list among ppl,greedy,speed; default all).
// V4 vs V5 via SUPERROC_INK_DATTN_V5 (=0 forces V4).
// Exit 0 on success (report-only; the gates are offline diffs), 1 fail,
// 77 skipped.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_depth_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace fs = std::filesystem;

using superroc::tokenization::TokenId;

namespace {

constexpr int kSkipped = 77;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string ReadFile(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  Expect(!input.fail(), "cannot open " + path.string());
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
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

/// llama-cli prints no control token, so the text report skips them.
std::string DecodeForCli(const superroc::tokenization::QwenTokenizer& tokenizer,
                         const std::vector<TokenId>& tokens) {
  std::string text;
  for (const TokenId id : tokens) {
    const std::string piece(tokenizer.DecodeToken(id));
    if (piece.size() > 2 && piece.front() == '<' && piece[1] == '|' &&
        piece[piece.size() - 2] == '|' && piece.back() == '>') {
      continue;
    }
    text += piece;
  }
  return text;
}

bool ModeHas(const std::string& modes, const std::string& want) {
  return modes.empty() || modes.find(want) != std::string::npos;
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* model_env = argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF");
  if (model_env == nullptr || model_env[0] == '\0' || !fs::exists(model_env)) {
    std::cout << "SKIP inkling2_depth_test: SUPERROC_INK_GGUF is unset\n";
    return kSkipped;
  }
  const fs::path text_path =
      std::getenv("SUPERROC_INK_PPL_TEXT") != nullptr
          ? fs::path(std::getenv("SUPERROC_INK_PPL_TEXT"))
          : fs::path("ppl.txt");
  Expect(fs::exists(text_path), "missing text " + text_path.string());
  std::uint32_t max_ctx = 33280;
  if (std::getenv("SUPERROC_INK_CTX") != nullptr) {
    max_ctx =
        static_cast<std::uint32_t>(std::stoul(std::getenv("SUPERROC_INK_CTX")));
  }
  const std::string modes = std::getenv("SUPERROC_INK_DEPTH_MODE") != nullptr
                                ? std::getenv("SUPERROC_INK_DEPTH_MODE")
                                : std::string();
  const char* v5_env = std::getenv("SUPERROC_INK_DATTN_V5");
  try {
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(model_env, &error);
    Expect(owner != nullptr, error);
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    Expect(shared != nullptr, error);
    auto policy = superroc::hip::QwenExecutionPolicy::Production();
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    auto executor =
        superroc::hip::QwenGpuExecutor::Create(shared, &error, max_ctx, policy);
    Expect(executor != nullptr, error);
    Expect(executor->GetConfig().inkling2, "model is not inkling2_loop");
    const auto& tokenizer = executor->GetTokenizer();
    const auto corpus = Tokenize(tokenizer, ReadFile(text_path));
    std::cout << "depth model=" << model_env << " ctx=" << max_ctx
              << " corpus_tokens=" << corpus.size()
              << " dattn_v5=" << (v5_env == nullptr ? "unset" : v5_env) << "\n";
    Expect(corpus.size() >= 20480, "corpus thin for the 20480-token chunk");

    // --- Part 1: PPL at depth. One 20480-token chunk; the first half runs
    // for context only (batched prompt pass, V5-neutral: identical in both
    // runs), positions 10240..20478 score token i+1 through the decode
    // path (n = 10241..20479, so V5 vs V4 where routed).
    if (ModeHas(modes, "ppl")) {
      constexpr std::size_t kChunk = 20480;
      constexpr std::size_t kFirst = 10240;
      constexpr std::size_t kScored = kChunk - 1 - kFirst;  // 10239
      executor->Reset();
      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<TokenId> prefix(corpus.begin(),
                                        corpus.begin() + kFirst);
      (void)executor->ForwardPromptBatch(prefix, 0, false);
      const auto t1 = std::chrono::steady_clock::now();
      double nll = 0.0;
      std::size_t done = 0;
      for (std::size_t i = kFirst; i + 1 < kChunk; ++i) {
        (void)executor->ForwardToken(corpus[i], static_cast<std::uint32_t>(i),
                                     true);
        const auto logits = executor->CopyInkling2Logits();
        Expect(!logits.empty(), "no logits at position " + std::to_string(i));
        const double best = *std::max_element(logits.begin(), logits.end());
        double sum_exp = 0.0;
        for (const float value : logits) {
          sum_exp += std::exp(static_cast<double>(value) - best);
        }
        nll += best - static_cast<double>(logits[corpus[i + 1]]) +
               std::log(sum_exp);
        if (++done % 2048 == 0) {
          std::cout << "depth_ppl running=" << std::exp(nll / done) << " ("
                    << done << "/" << kScored << ")\n"
                    << std::flush;
        }
      }
      const auto t2 = std::chrono::steady_clock::now();
      const double ppl = std::exp(nll / static_cast<double>(kScored));
      std::cout << "depth_ppl " << ppl << " (tokens " << kScored
                << " scored 10240..20478, prefix_s="
                << std::chrono::duration<double>(t1 - t0).count()
                << " score_s=" << std::chrono::duration<double>(t2 - t1).count()
                << ")\n";
    }

    // --- Part 2: long greedy. Prompt = first 18000 corpus tokens + the
    // summarize suffix, greedy 64 tokens (report-only).
    if (ModeHas(modes, "greedy")) {
      constexpr std::size_t kPrompt = 18000;
      constexpr std::size_t kGen = 64;
      const std::string suffix =
          "\n\nQuestion: summarize the text above in one sentence.\nAnswer:";
      std::vector<TokenId> prompt(corpus.begin(), corpus.begin() + kPrompt);
      const auto tail = Tokenize(tokenizer, suffix);
      prompt.insert(prompt.end(), tail.begin(), tail.end());
      Expect(prompt.size() + kGen < max_ctx, "prompt overflows ctx");
      executor->Reset();
      TokenId next = executor->ForwardPromptBatch(prompt, 0, true);
      std::vector<TokenId> produced;
      produced.push_back(next);
      for (std::size_t step = 1; step < kGen; ++step) {
        produced.push_back(executor->ForwardToken(
            produced.back(),
            static_cast<std::uint32_t>(prompt.size() + step - 1), true));
      }
      std::cout << "depth_greedy_ids";
      for (const TokenId id : produced) {
        std::cout << " " << id;
      }
      std::cout << "\ndepth_greedy_text " << DecodeForCli(tokenizer, produced)
                << "\n";
    }

    // --- Part 3: speed at depth. Batched prompt pass (the served path),
    // then 64 timed decode tokens.
    if (ModeHas(modes, "speed")) {
      Expect(corpus.size() >= 32768, "corpus thin for the 32768 prompt");
      constexpr std::size_t kGen = 64;
      for (const std::size_t depth : {16384U, 32768U}) {
        Expect(depth + kGen < max_ctx, "depth overflows ctx");
        const std::vector<TokenId> prompt(corpus.begin(),
                                          corpus.begin() + depth);
        executor->Reset();
        const auto t0 = std::chrono::steady_clock::now();
        TokenId next = executor->ForwardPromptBatch(prompt, 0, true);
        const auto t1 = std::chrono::steady_clock::now();
        for (std::size_t step = 0; step < kGen; ++step) {
          next = executor->ForwardToken(
              next, static_cast<std::uint32_t>(prompt.size() + step), true);
        }
        const auto t2 = std::chrono::steady_clock::now();
        (void)next;
        const double prompt_s = std::chrono::duration<double>(t1 - t0).count();
        const double gen_s = std::chrono::duration<double>(t2 - t1).count();
        std::cout << "depth_speed prompt_tokens=" << prompt.size()
                  << " prompt_s=" << prompt_s << " decode_ms_per_tok="
                  << gen_s * 1000.0 / static_cast<double>(kGen)
                  << " decode_tok_per_s=" << static_cast<double>(kGen) / gen_s
                  << "\n";
      }
    }
    std::cout << "INKLING2_DEPTH PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_depth_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
