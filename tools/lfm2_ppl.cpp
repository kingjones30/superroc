// LFM2: perplexity in the fork llama-perplexity protocol (ppl_stride == 0).
// Chunks of n_ctx, non-overlapping. When add_bos is set, position 0 of each
// chunk is the BOS token. Score logit positions first..n_ctx-2 with
// first = n_ctx/2. Print the running perplexity after each chunk.
// The decode path is the LFM2 single-token loop (ForwardToken), so every
// chunk is Reset and every position is scored teacher-forced.
// With chunk=N, the prefill path feeds tokens [0, first) in one
// ForwardPromptBatch, then the rest in passes of N rows (start positions
// continue), and scores every row of each short pass through
// MaterializeLfm2RowLogits(row inside the pass). Without it the prefill
// path runs each window in a single pass. The tool prints how many passes
// took the short-split attention form (the executor's own counter).
// With a chunk size and two more arguments it scores only every N-th position
// and writes the logits of those to a file (raw fp32, one vocabulary per
// position), so two builds or settings can be compared position by position.
// Usage:
//   lfm2_ppl <model.gguf> <corpus.txt> [n_ctx] [n_chunks] [prefill] [chunk]
//            [logits.bin N [head]]
// With `head` the first half is read in passes of that many rows, too.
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
      std::cerr << "usage: lfm2_ppl <model.gguf> <corpus.txt> "
                   "[n_ctx] [n_chunks] [prefill] [chunk] "
                   "[logits.bin N [head]]\n";
      return 2;
    }
    const int n_ctx = argc > 3 ? std::stoi(argv[3]) : 4096;
    const int n_chunks_req = argc > 4 ? std::stoi(argv[4]) : 2;
    const bool use_prefill = argc > 5 && std::string(argv[5]) == "prefill";
    const int chunk = argc > 6 ? std::stoi(argv[6]) : 0;
    std::ofstream logits_file;
    const int logits_every = argc > 8 ? std::stoi(argv[8]) : 0;
    if (argc > 7) {
      if (logits_every < 1 || chunk < 2) {
        throw std::runtime_error("the logits file needs a chunk size and N");
      }
      logits_file.open(argv[7], std::ios::binary);
      if (!logits_file) {
        throw std::runtime_error(std::string("cannot write ") + argv[7]);
      }
    }
    if (n_ctx < 2 || n_chunks_req < 1) {
      throw std::runtime_error("n_ctx and n_chunks must be positive");
    }
    if (chunk < 0 || chunk == 1) {
      throw std::runtime_error("chunk must be 0 (one pass) or at least 2");
    }
    if (chunk >= 2 && !use_prefill) {
      throw std::runtime_error("chunk needs the prefill path");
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
    superroc::hip::QwenExecutionPolicy policy;
    policy.kv_cache_storage = superroc::hip::Lfm2KvCacheStorage();  // LFM2
    policy.fuse_qk_norm_rope_kv = false;
    auto executor = superroc::hip::QwenGpuExecutor::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error, static_cast<std::uint32_t>(n_ctx), policy);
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
    std::cerr << "head";
    for (int i = 0; i < 8 && i < static_cast<int>(tokens.size()); ++i) {
      std::cerr << " " << tokens[static_cast<std::size_t>(i)];
    }
    std::cerr << "\ntokens=" << tokens.size()
              << " add_bos=" << (add_bos ? 1 : 0)
              << " bos=" << tokenizer.GetBosTokenId() << " n_ctx=" << n_ctx
              << " first=" << first << " n_chunk_max=" << n_chunk_max
              << " n_chunk=" << n_chunk << " model=" << argv[1] << "\n";
    if (n_chunk < 1) {
      throw std::runtime_error("corpus is shorter than one n_ctx chunk");
    }

    // Rows per pass of the first half; all of it in one pass without this.
    const std::size_t head_rows =
        argc > 9 ? std::max<std::size_t>(2, std::stoul(argv[9]))
                 : static_cast<std::size_t>(first);
    double sum_nll = 0.0;
    double sum_nll2 = 0.0;
    std::size_t count = 0;
    for (int w = 0; w < n_chunk; ++w) {
      const std::size_t start = static_cast<std::size_t>(w) * n_ctx;
      std::vector<superroc::tokenization::TokenId> ids(
          tokens.begin() + static_cast<std::ptrdiff_t>(start),
          tokens.begin() + static_cast<std::ptrdiff_t>(start + n_ctx));
      if (add_bos) {
        ids[0] = tokenizer.GetBosTokenId();
      }
      if (use_prefill) {
        executor->Reset();
        if (chunk >= 2) {
          if (first < 2) {
            throw std::runtime_error("chunked prefill needs first >= 2");
          }
          const std::span<const superroc::tokenization::TokenId> head(
              ids.data(), static_cast<std::size_t>(first));
          for (std::size_t at = 0; at < head.size();) {
            const std::size_t rows = std::min(head_rows, head.size() - at);
            (void)executor->ForwardPromptBatch(
                head.subspan(at, rows), static_cast<std::uint32_t>(at), false);
            at += rows;
          }
          std::size_t start = static_cast<std::size_t>(first);
          const std::size_t end = static_cast<std::size_t>(n_ctx);
          const std::size_t step = static_cast<std::size_t>(chunk);
          while (start < end) {
            std::size_t len = std::min(step, end - start);
            if (end - start - len == 1) {
              ++len;  // the batched prefill path needs at least 2 rows
            }
            const std::span<const superroc::tokenization::TokenId> pass(
                ids.data() + start, len);
            (void)executor->ForwardPromptBatch(
                pass, static_cast<std::uint32_t>(start), false);
            for (std::size_t r = 0; r < len; ++r) {
              const std::size_t pos = start + r;
              if (pos < static_cast<std::size_t>(first) ||
                  pos > static_cast<std::size_t>(n_ctx - 2) ||
                  (logits_every > 0 &&
                   (pos - static_cast<std::size_t>(first)) %
                           static_cast<std::size_t>(logits_every) !=
                       0)) {
                continue;
              }
              executor->MaterializeLfm2RowLogits(r);
              const auto logits = executor->CopyLastLogits();
              const double nll = TokenNll(logits, ids[pos + 1]);
              if (logits_every > 0) {
                logits_file.write(reinterpret_cast<const char*>(logits.data()),
                                  static_cast<std::streamsize>(logits.size() *
                                                               sizeof(float)));
              }
              sum_nll += nll;
              sum_nll2 += nll * nll;
              ++count;
            }
            start += len;
          }
        } else {
          (void)executor->ForwardPromptBatch(ids, 0, false);
          for (int pos = first; pos <= n_ctx - 2; ++pos) {
            executor->MaterializeLfm2RowLogits(static_cast<std::size_t>(pos));
            const double nll = TokenNll(executor->CopyLastLogits(),
                                        ids[static_cast<std::size_t>(pos + 1)]);
            sum_nll += nll;
            sum_nll2 += nll * nll;
            ++count;
          }
        }
      } else {
        // LFM2: token-loop scoring. CopyLastLogits copies decode.logits, the
        // buffer ExecuteLfm2DecodeStep writes (executor.cpp), so no
        // MaterializeGlimmerRowLogits step is needed.
        executor->Reset();
        for (int pos = 0; pos <= n_ctx - 2; ++pos) {
          const bool score = pos >= first - 1;
          (void)executor->ForwardToken(ids[static_cast<std::size_t>(pos)],
                                       static_cast<std::uint32_t>(pos), score);
          if (score && pos >= first) {
            const double nll = TokenNll(executor->CopyLastLogits(),
                                        ids[static_cast<std::size_t>(pos + 1)]);
            sum_nll += nll;
            sum_nll2 += nll * nll;
            ++count;
          }
        }
      }
      const double mean = sum_nll / static_cast<double>(count);
      std::printf("[%d]%.4f,", w + 1, std::exp(mean));
      std::fflush(stdout);
    }
    std::printf("\n");
    double mean = sum_nll / static_cast<double>(count);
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
              << " chunk=" << (chunk >= 2 ? chunk : 0)
              << " split_passes=" << executor->Lfm2ShortSplitPasses()
              << " corpus=" << argv[2] << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "lfm2_ppl: " << ex.what() << "\n";
    return 1;
  }
}
