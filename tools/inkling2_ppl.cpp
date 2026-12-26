// Inkling 2: perplexity in the llama-perplexity protocol (ppl_stride == 0).
// Chunks of n_ctx, non-overlapping. When add_bos is set, position 0 of each
// chunk is the BOS token. Logit positions first..n_ctx-2 score the next
// token, first = n_ctx/2. Every chunk starts from a reset session. The
// running perplexity is printed after each chunk.
// Default leg: the single-token decode loop (ForwardToken), the path
// generation takes. With "prompt": batched prompt passes, the path a prompt
// takes; an n_ctx above one prompt chunk is fed as consecutive passes of one
// chunk each (the served pass width). With "rowsN"
// (N = 2..64): after the first token, the chunk is walked N tokens at a time
// through the verification rows pass (every row committed), the path a
// drafted reply takes.
// Usage:
//   inkling2_ppl <model.gguf> <corpus.txt> [n_ctx=512] [n_chunks=8]
//                [prompt | rowsN]
// INKLING2_PPL_NLL=FILE writes one line per scored token (chunk, position,
// token, nll) for token-level comparisons between arms.
// INKLING2_PPL_PROMPT=P (rows leg) reads the first P tokens of a chunk with the
// prompt pass, as a served request does, and starts the check passes there.
// INKLING2_PPL_FIRST=P scores positions P..n_ctx-2 of each chunk instead of
// n_ctx/2.. (prompt leg; a long window scored on its tail only).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "tools/ppl_ref.hpp"
#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"
#include "src/models/inkling2/inkling2_state.hpp"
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
    if (rows_n != 0 && (rows_n < 2 || rows_n > 64)) {
      throw std::runtime_error("rowsN takes N in 2..64");
    }
    if (n_ctx < 4 || n_chunks_req < 1) {
      throw std::runtime_error("n_ctx must be at least 4 and n_chunks 1");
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
    int first = n_ctx / 2;
    if (const char* f = std::getenv("INKLING2_PPL_FIRST")) {
      first = std::max(1, std::min(n_ctx - 2, std::atoi(f)));
    }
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
    std::FILE* nll_out = nullptr;
    if (const char* path = std::getenv("INKLING2_PPL_NLL")) {
      nll_out = std::fopen(path, "w");
      if (nll_out == nullptr) {
        throw std::runtime_error(std::string("cannot write ") + path);
      }
    }
    // SUPERROC_PPL_REF pairs two files on the same scored positions (KL,
    // top-1 agreement, paired NLL). Prompt and decode legs feed it in
    // position order; the rows leg does not.
    superroc::tools::PplRef ppl_ref;
    ppl_ref.Open();
    const std::size_t pass_rows =
        superroc::models::inkling2::Inkling2PrefillChunk();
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
        for (std::size_t at = 0; at < ids.size(); at += pass_rows) {
          const std::size_t rows = std::min(pass_rows, ids.size() - at);
          const std::vector<float> all =
              executor->ForwardInkling2PromptAllLogits(
                  std::span<const superroc::tokenization::TokenId>(ids).subspan(
                      at, rows),
                  static_cast<std::uint32_t>(at));
          const std::size_t vocab = all.size() / rows;
          if (vocab == 0 || vocab * rows != all.size()) {
            throw std::runtime_error("the prompt pass returned no logit rows");
          }
          // Score this pass's rows on several host threads, then add them
          // up in position order (the sum does not depend on the threads).
          std::vector<double> row_nll(rows, 0.0);
          std::mutex err_mu;
          std::string err;
          const unsigned n_threads = 16;
          std::vector<std::thread> pool;
          for (unsigned w = 0; w < n_threads; ++w) {
            pool.emplace_back([&, w]() {
              for (std::size_t i = w; i < rows; i += n_threads) {
                const int pos = static_cast<int>(at + i);
                if (pos < first || pos > n_ctx - 2) {
                  continue;
                }
                try {
                  row_nll[i] = TokenNll(
                      std::span<const float>(all).subspan(i * vocab, vocab),
                      ids[static_cast<std::size_t>(pos + 1)]);
                } catch (const std::exception& ex) {
                  const std::lock_guard<std::mutex> lock(err_mu);
                  if (err.empty()) {
                    err = ex.what();
                  }
                }
              }
            });
          }
          for (auto& th : pool) {
            th.join();
          }
          if (!err.empty()) {
            throw std::runtime_error(err);
          }
          for (std::size_t i = 0; i < rows; ++i) {
            const int pos = static_cast<int>(at + i);
            if (pos < first || pos > n_ctx - 2) {
              continue;
            }
            const double nll = row_nll[i];
            ppl_ref.Add(std::span<const float>(all).subspan(i * vocab, vocab),
                        nll);
            sum_nll += nll;
            sum_nll2 += nll * nll;
            ++count;
            if (nll_out != nullptr) {
              std::fprintf(nll_out, "%d %d %u %.6f\n", chunk, pos,
                           static_cast<unsigned>(ids[pos + 1]), nll);
            }
          }
        }
      } else if (rows_n != 0) {
        int from = 1;
        if (const char* p = std::getenv("INKLING2_PPL_PROMPT")) {
          from = std::max(1, std::min(n_ctx - 2, std::atoi(p)));
        }
        if (from == 1) {
          (void)executor->ForwardToken(ids[0], 0, false);
        } else {
          (void)executor->ForwardPromptBatch(
              std::span<const superroc::tokenization::TokenId>(ids).first(
                  static_cast<std::size_t>(from)),
              0, false);
        }
        for (int pos = from; pos <= n_ctx - 2; pos += rows_n) {
          const int n = std::min(rows_n, n_ctx - 1 - pos);
          const std::vector<superroc::tokenization::TokenId> cands(
              ids.begin() + pos, ids.begin() + pos + n);
          (void)executor->ForwardVerificationChunk(
              cands, static_cast<std::uint32_t>(pos), true);
          const std::span<const float> rows_logits =
              executor->GetVerificationLogits();
          // The rows are padded; the padding past the vocabulary is minus
          // infinity by design, so only the real width is scored.
          const std::size_t stride =
              rows_logits.size() / static_cast<std::size_t>(n);
          const std::size_t unpadded =
              executor->GetConfig().vocab_size_unpadded;
          const std::size_t vocab =
              unpadded != 0 ? std::min(unpadded, stride) : stride;
          for (int i = 0; i < n; ++i) {
            const int p = pos + i;
            if (p >= first) {
              const double nll =
                  TokenNll(rows_logits.subspan(
                               static_cast<std::size_t>(i) * stride, vocab),
                           ids[static_cast<std::size_t>(p + 1)]);
              if (nll_out != nullptr) {
                std::fprintf(nll_out, "%d %d %u %.6f\n", chunk, p,
                             static_cast<unsigned>(
                                 ids[static_cast<std::size_t>(p + 1)]),
                             nll);
              }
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
            ppl_ref.Add(logits, nll);
            if (nll_out != nullptr) {
              std::fprintf(nll_out, "%d %d %u %.6f\n", chunk, pos,
                           static_cast<unsigned>(
                               ids[static_cast<std::size_t>(pos + 1)]),
                           nll);
            }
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
    ppl_ref.Report();
    if (nll_out != nullptr) {
      std::fclose(nll_out);
    }
    std::cerr << "[ink] transposed attention launches "
              << superroc::hip::Inkling2AttnTLaunches() << "\n";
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
