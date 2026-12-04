// Flint: teacher-forced agreement with a reference continuation.
// Feeds prompt + reference tokens and counts the positions where the engine's
// argmax equals the reference's next token (the protocol of the Flint card:
// x/48 Python continuation, x/160 chat answer with reasoning).
// Usage:
//   flint_agree <model.gguf> <ids.txt> [prefill]
// ids.txt: line 1 the prompt ids, line 2 the reference ids (comma or space
// separated); anything after line 2 is the prompt text, which is encoded with
// this engine's tokenizer (special tokens parsed, no BOS) and compared with
// line 1. Without "prefill" the Flint single-token loop is used (the decode
// path); with it, one prompt pass over all tokens.
#include <cstdint>
#include <cstdio>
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
#include "src/models/qwen/tokenizer.hpp"

namespace {

using superroc::tokenization::TokenId;

std::vector<TokenId> ParseIds(const std::string& line) {
  std::vector<TokenId> out;
  std::string cur;
  for (const char c : line + ",") {
    if (c >= '0' && c <= '9') {
      cur.push_back(c);
    } else if (!cur.empty()) {
      out.push_back(static_cast<TokenId>(std::stoul(cur)));
      cur.clear();
    }
  }
  return out;
}

std::uint32_t Argmax(std::span<const float> logits) {
  std::uint32_t best = 0;
  for (std::uint32_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > logits[best]) {
      best = i;
    }
  }
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3) {
      std::cerr << "usage: flint_agree <model.gguf> <ids.txt> [prefill]\n";
      return 2;
    }
    const bool use_prefill = argc > 3 && std::string(argv[3]) == "prefill";
    std::ifstream in(argv[2]);
    if (!in) {
      throw std::runtime_error(std::string("cannot open ") + argv[2]);
    }
    std::string l1;
    std::string l2;
    std::getline(in, l1);
    std::getline(in, l2);
    std::ostringstream rest;
    rest << in.rdbuf();
    const std::vector<TokenId> prompt = ParseIds(l1);
    const std::vector<TokenId> ref = ParseIds(l2);
    if (prompt.empty() || ref.empty()) {
      throw std::runtime_error("ids.txt needs prompt ids and reference ids");
    }

    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(argv[1], &error);
    if (owner == nullptr) {
      throw std::runtime_error(error);
    }
    // Same execution policy as flint_ppl.
    superroc::hip::QwenExecutionPolicy policy;
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    policy.fuse_qk_norm_rope_kv = false;
    policy.glimmer_fp16_kv = true;
    const std::uint32_t n_ctx = 4096;
    auto executor = superroc::hip::QwenGpuExecutor::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error, n_ctx, policy);
    if (executor == nullptr) {
      throw std::runtime_error(error);
    }
    const std::string text = rest.str();
    if (!text.empty()) {
      superroc::tokenization::TokenizerOptions options;
      options.add_bos = false;
      options.parse_special_tokens = true;
      const auto ours = executor->GetTokenizer().Encode(text, options);
      std::cout << "prompt_ids_match=" << (ours == prompt ? 1 : 0)
                << " ours=" << ours.size() << " ref=" << prompt.size() << "\n";
    }

    std::vector<TokenId> ids = prompt;
    ids.insert(ids.end(), ref.begin(), ref.end());
    if (ids.size() > n_ctx) {
      throw std::runtime_error("prompt + reference is longer than n_ctx");
    }
    const std::size_t first = prompt.size() - 1;  // predicts ref[0]
    const std::size_t last = ids.size() - 2;      // predicts ref.back()
    std::size_t matched = 0;
    long first_miss = -1;
    std::string ours_line;
    executor->Reset();
    if (use_prefill) {
      (void)executor->ForwardPromptBatch(ids, 0, false);
    }
    for (std::size_t pos = 0; pos <= last; ++pos) {
      if (use_prefill) {
        if (pos < first) {
          continue;
        }
        executor->MaterializeFlintRowLogits(pos);
      } else {
        (void)executor->ForwardToken(ids[pos], static_cast<std::uint32_t>(pos),
                                     pos >= first);
        if (pos < first) {
          continue;
        }
      }
      const auto logits = executor->CopyLastLogits();
      const std::uint32_t top = Argmax(logits);
      const bool hit = top == ids[pos + 1];
      matched += hit ? 1 : 0;
      if (!hit && first_miss < 0) {
        first_miss = static_cast<long>(pos - first);
      }
      ours_line += (ours_line.empty() ? "" : ",") + std::to_string(top);
    }
    std::cout << "argmax " << ours_line << "\n";
    std::cout << "AGREE mode=" << (use_prefill ? "prefill" : "decode")
              << " matched=" << matched << "/" << ref.size()
              << " first_miss=" << first_miss << " prompt_tokens="
              << prompt.size() << " model=" << argv[1] << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "flint_agree: " << ex.what() << "\n";
    return 1;
  }
}
