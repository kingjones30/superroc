// Inkling 2: perplexity in the llama-perplexity protocol (ppl_stride == 0).
// Chunks of n_ctx, non-overlapping. When add_bos is set, position 0 of each
// chunk is the BOS token. Logit positions first..n_ctx-2 score the next
// token, first = n_ctx/2. Every chunk starts from a reset session. The
// running perplexity is printed after each chunk.
// Default leg: the single-token decode loop (ForwardToken), the path
// generation takes. With "prompt": one batched prompt pass per chunk, the
// path a prompt takes (n_ctx at most 2048, one prompt chunk). With "rowsN"
// (N = 2..8): after the first token, the chunk is walked N tokens at a time
// through the verification rows pass (every row committed), the path a
// drafted reply takes.
// Usage:
//   inkling2_ppl <model.gguf> <corpus.txt> [n_ctx=512] [n_chunks=8]
//                [prompt | rowsN]
#include <algorithm>
#include <cmath>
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

double TokenNll(std::span<const float> logits, std::uint32_t target) {
  if (target >= logits.size()) {
    throw std::runtime_error("perplexity target is outside the vocabulary");
  }
  double max_logit = -1.0e300;
  for (const float value : logits) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("non-finite logit");
    }
    max_logit = std::max(max_logit, static_cast<double>(value));
  }
  double sum_exp = 0.0;
  for (const float value : logits) {
    sum_exp += std::exp(static_cast<double>(value) - max_logit);
  }
  return (max_logit + std::log(sum_exp)) - static_cast<double>(logits[target]);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3) {
      std::cerr << "usage: inkling2_ppl <model.gguf> <corpus.txt> "
                   "[n_ctx=512] [n_chunks=8] [prompt]\n";
      return 2;
    }
    const int n_ctx = argc > 3 ? std::stoi(argv[3]) : 512;
    const int n_chunks_req = argc > 4 ? std::stoi(argv[4]) : 8;
    const bool use_prompt = argc > 5 && std::string(argv[5]) == "prompt";
    const int rows_n = (argc > 5 && std::string(argv[5]).rfind("rows", 0) == 0)
                           ? std::stoi(std::string(argv[5]).substr(4))
                           : 0;
    if (rows_n != 0 && (rows_n < 2 || rows_n > 8)) {
      throw std::runtime_error("rowsN takes N in 2..8");
    }
    if (n_ctx < 4 || n_chunks_req < 1) {
      throw std::runtime_error("n_ctx must be at least 4 and n_chunks 1");
    }
    if (use_prompt && n_ctx > 2048) {
      throw std::runtime_error(
          "the prompt leg scores one prompt chunk: n_ctx is at most 2048");
    }
    std::ifstream in(argv[2]);
    if (!in) {
      throw std::runtime_error(std::string("cannot open ") + argv[2]);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(argv[1], &error);
    if (owner == nullptr) {
      throw std::runtime_error(error);
    }
    const std::string arch(
        owner->GetMetadataString("general.architecture").value_or(""));
    if (arch != "inkling2_loop") {
      throw std::runtime_error("general.architecture is '" + arch +
                               "', this tool scores inkling2_loop files");
    }
    auto executor = superroc::hip::QwenGpuExecutor::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error, static_cast<std::uint32_t>(n_ctx),
        superroc::hip::QwenExecutionPolicy::Production());
    if (executor == nullptr) {
      throw std::runtime_error(error);
    }
    const auto& tokenizer = executor->GetTokenizer();
    const bool add_bos = tokenizer.AddBosToken();
    superroc::tokenization::TokenizerOptions options;
    options.add_bos = add_bos;
    const auto tokens = tokenizer.Encode(text, options);
    const int n_chunk_max = static_cast<int>(tokens.size()) / n_ctx;
    const int n_chunk = std::min(n_chunks_req, n_chunk_max);
    const int first = n_ctx / 2;
    std::cerr << "tokens=" << tokens.size() << " add_bos=" << (add_bos ? 1 : 0)
              << " n_ctx=" << n_ctx << " first=" << first
              << " n_chunk=" << n_chunk
              << " leg=" << (use_prompt ? "prompt" : "decode")
              << " rows=" << rows_n << " model=" << argv[1] << "\n";
    if (n_chunk < 1) {
      throw std::runtime_error("corpus is shorter than one n_ctx chunk");
    }

    double sum_nll = 0.0;
    double sum_nll2 = 0.0;
    std::size_t count = 0;
    for (int chunk = 0; chunk < n_chunk; ++chunk) {
      const std::size_t start = static_cast<std::size_t>(chunk) * n_ctx;
      std::vector<superroc::tokenization::TokenId> ids(
          tokens.begin() + static_cast<std::ptrdiff_t>(start),
          tokens.begin() + static_cast<std::ptrdiff_t>(start + n_ctx));
      if (add_bos) {
        ids[0] = tokenizer.GetBosTokenId();
      }
      executor->Reset();
      if (use_prompt) {
        const std::vector<float> all =
            executor->ForwardInkling2PromptAllLogits(ids, 0);
        const std::size_t vocab = all.size() / ids.size();
        if (vocab == 0 || vocab * ids.size() != all.size()) {
          throw std::runtime_error("the prompt pass returned no logit rows");
        }
        for (int pos = first; pos <= n_ctx - 2; ++pos) {
          const double nll =
              TokenNll(std::span<const float>(all).subspan(
                           static_cast<std::size_t>(pos) * vocab, vocab),
                       ids[static_cast<std::size_t>(pos + 1)]);
          sum_nll += nll;
          sum_nll2 += nll * nll;
          ++count;
        }
      } else if (rows_n != 0) {
        (void)executor->ForwardToken(ids[0], 0, false);
        for (int pos = 1; pos <= n_ctx - 2; pos += rows_n) {
          const int n = std::min(rows_n, n_ctx - 1 - pos);
          const std::vector<superroc::tokenization::TokenId> cands(
              ids.begin() + pos, ids.begin() + pos + n);
          (void)executor->ForwardVerificationChunk(
              cands, static_cast<std::uint32_t>(pos), true);
          const std::span<const float> rows_logits =
              executor->GetVerificationLogits();
          const std::size_t vocab =
              rows_logits.size() / static_cast<std::size_t>(n);
          for (int i = 0; i < n; ++i) {
            const int p = pos + i;
            if (p >= first) {
              const double nll = TokenNll(
                  rows_logits.subspan(static_cast<std::size_t>(i) * vocab,
                                      vocab),
                  ids[static_cast<std::size_t>(p + 1)]);
              sum_nll += nll;
              sum_nll2 += nll * nll;
              ++count;
            }
          }
          executor->CommitVerificationChunk(cands,
                                            static_cast<std::uint32_t>(pos));
        }
      } else {
        for (int pos = 0; pos <= n_ctx - 2; ++pos) {
          const bool score = pos >= first - 1;
          (void)executor->ForwardToken(ids[static_cast<std::size_t>(pos)],
                                       static_cast<std::uint32_t>(pos), score);
          if (score && pos >= first) {
            const std::vector<float> logits = executor->CopyInkling2Logits();
            const double nll =
                TokenNll(logits, ids[static_cast<std::size_t>(pos + 1)]);
            sum_nll += nll;
            sum_nll2 += nll * nll;
            ++count;
          }
        }
      }
      const double mean = sum_nll / static_cast<double>(count);
      std::printf("[%d]%.4f,", chunk + 1, std::exp(mean));
      std::fflush(stdout);
    }
    std::printf("\n");
    const double mean = sum_nll / static_cast<double>(count);
    double second = sum_nll2 / static_cast<double>(count) - mean * mean;
    const double ppl = std::exp(mean);
    double band = 0.0;
    if (second > 0.0 && count > 1) {
      second = std::sqrt(second / static_cast<double>(count - 1));
      band = second * ppl;
    }
    std::printf("Final estimate: PPL = %.4f +/- %.5f\n", ppl, band);
    std::cout << "PPL " << ppl << " scored_tokens=" << count
              << " n_chunk=" << n_chunk << " n_ctx=" << n_ctx
              << " leg=" << (use_prompt ? "prompt" : "decode")
              << " rows=" << rows_n << " corpus=" << argv[2] << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "inkling2_ppl: " << ex.what() << "\n";
    return 1;
  }
}
