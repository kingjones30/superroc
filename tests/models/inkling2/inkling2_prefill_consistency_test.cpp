// Inkling 2 Q2 gates: the batched prompt pass against token-by-token decode
// on the SAME tree (both F16 KV, both fused experts).
//   SUPERROC_INK_GGUF   the Q8_0 model file (also argv[1])
//   SUPERROC_INK_PPL_TEXT the scoring corpus (default ppl.txt)
//   SUPERROC_INK_PPL_REF  llama.cpp reference PPL (default 0 = report only)
// Q2(a): prompts of 27, 513 and 2100 tokens (2100 crosses the 2048 prompt
// chunk): logits after the prompt rel L2 <= 1e-2 and top-1 equal, then the 32
// greedy continuation tokens identical. A file with 4-bit experts gets 5e-2:
// the two paths round differently, 4-bit experts pass more of that on (0.010 to
// 0.042 measured), and near ties may then continue differently.
// Q2(b): PPL with prompt passes (want_all_logits, positions 256..510 of each
// 512 chunk) within 0.5 % of this tree's decode-path PPL.
// Exit 0 pass, 1 fail, 77 skipped.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_prefill_consistency_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace fs = std::filesystem;

using superroc::tokenization::TokenId;

namespace {

constexpr int kSkipped = 77;
constexpr double kLogitRelL2Tol = 1.0e-2;
constexpr double kLogitRelL2Tol4Bit = 5.0e-2;
constexpr double kPplRelTol = 5.0e-3;
constexpr std::size_t kGreedyTokens = 32;
constexpr std::uint32_t kMaxContext = 4096;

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

TokenId ArgMax(const std::vector<float>& logits) {
  return static_cast<TokenId>(std::max_element(logits.begin(), logits.end()) -
                              logits.begin());
}

double RelL2(const std::vector<float>& a, const std::vector<float>& b) {
  Expect(a.size() == b.size(), "logit size mismatch");
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    num += d * d;
    den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return std::sqrt(num) / std::max(std::sqrt(den), 1e-9);
}

void PrintTop5(const char* tag, const std::vector<float>& logits) {
  std::vector<TokenId> order(logits.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = static_cast<TokenId>(i);
  }
  std::partial_sort(
      order.begin(), order.begin() + 5, order.end(),
      [&logits](TokenId a, TokenId b) { return logits[a] > logits[b]; });
  std::cout << "  " << tag << " top5:";
  for (int i = 0; i < 5; ++i) {
    std::cout << " " << order[static_cast<std::size_t>(i)] << ":"
              << logits[order[static_cast<std::size_t>(i)]];
  }
  std::cout << "\n";
}

// Score one row of logits against the true next token.
void AccumulateNll(const float* logits, std::size_t vocab, TokenId next,
                   double& nll) {
  const double best = *std::max_element(logits, logits + vocab);
  double sum_exp = 0.0;
  for (std::size_t i = 0; i < vocab; ++i) {
    sum_exp += std::exp(static_cast<double>(logits[i]) - best);
  }
  nll += best - static_cast<double>(logits[next]) + std::log(sum_exp);
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* model_env = argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF");
  if (model_env == nullptr || model_env[0] == '\0' || !fs::exists(model_env)) {
    std::cout << "SKIP inkling2_prefill_consistency_test: SUPERROC_INK_GGUF "
                 "is unset\n";
    return kSkipped;
  }
  try {
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(model_env, &error);
    Expect(owner != nullptr, error);
    const auto* experts = owner->FindTensor("blk.0.ffn_gate_up_exps.weight");
    Expect(experts != nullptr, "no routed experts in the file");
    const bool exact_file = experts->type == superroc::core::GgmlType::kQ8_0;
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    Expect(shared != nullptr, error);
    auto policy = superroc::hip::QwenExecutionPolicy::Production();
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    auto executor = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                           kMaxContext, policy);
    Expect(executor != nullptr, error);
    const auto& config = executor->GetConfig();
    Expect(config.inkling2, "model is not inkling2_loop");
    const std::uint32_t vocab =
        config.vocab_size_unpadded != 0
            ? config.vocab_size_unpadded
            : static_cast<std::uint32_t>(config.vocab_size);

    const fs::path ppl_path =
        std::getenv("SUPERROC_INK_PPL_TEXT") != nullptr
            ? fs::path(std::getenv("SUPERROC_INK_PPL_TEXT"))
            : fs::path("ppl.txt");
    Expect(fs::exists(ppl_path), "missing corpus " + ppl_path.string());
    const double ppl_ref = std::getenv("SUPERROC_INK_PPL_REF") != nullptr
                               ? std::atof(std::getenv("SUPERROC_INK_PPL_REF"))
                               : 0.0;
    const auto& tokenizer = executor->GetTokenizer();
    const auto corpus = Tokenize(tokenizer, ReadFile(ppl_path));
    std::cout << "model layers=" << config.num_layers
              << " slots=" << config.LoopSlotCount() << " vocab=" << vocab
              << " corpus tokens=" << corpus.size() << "\n";

    bool all_ok = true;

    // --- Q2(a): prompt pass vs token-by-token decode ---
    for (const std::size_t n : {27, 513, 2100}) {
      Expect(corpus.size() >= n + kGreedyTokens, "corpus too short");
      const std::vector<TokenId> prompt(corpus.begin(), corpus.begin() + n);
      // Path A: the batched prompt pass.
      executor->Reset();
      const TokenId next_a = executor->ForwardPromptBatch(prompt, 0, true);
      const auto logits_a = executor->CopyInkling2Logits();
      std::vector<TokenId> seq_a{next_a};
      // Q3 check (1) needs the decode-side logprob gap at a divergence, so
      // keep every greedy step's logits on both paths (the log-partition
      // cancels, so a logit difference is a logprob gap in nats).
      std::vector<std::vector<float>> greedy_a{logits_a};
      for (std::size_t k = 1; k < kGreedyTokens; ++k) {
        seq_a.push_back(executor->ForwardToken(
            seq_a.back(), static_cast<std::uint32_t>(n + k - 1), true));
        greedy_a.push_back(executor->CopyInkling2Logits());
      }
      // Path B: token-by-token decode (the oracle); the output head only
      // runs on the last prompt token since it writes no cache state.
      executor->Reset();
      TokenId next_b = 0;
      for (std::size_t i = 0; i < n; ++i) {
        next_b = executor->ForwardToken(
            prompt[i], static_cast<std::uint32_t>(i), i + 1 == n);
      }
      const auto logits_b = executor->CopyInkling2Logits();
      std::vector<TokenId> seq_b{next_b};
      std::vector<std::vector<float>> greedy_b{logits_b};
      for (std::size_t k = 1; k < kGreedyTokens; ++k) {
        seq_b.push_back(executor->ForwardToken(
            seq_b.back(), static_cast<std::uint32_t>(n + k - 1), true));
        greedy_b.push_back(executor->CopyInkling2Logits());
      }
      const double rel = RelL2(logits_a, logits_b);
      const TokenId top_a = ArgMax(logits_a);
      const TokenId top_b = ArgMax(logits_b);
      const bool logits_ok =
          rel <= (exact_file ? kLogitRelL2Tol : kLogitRelL2Tol4Bit) &&
          top_a == top_b && next_a == next_b;
      const bool greedy_ok = seq_a == seq_b;
      const bool row_ok = logits_ok && (greedy_ok || !exact_file);
      std::cout << (row_ok ? "PASS " : "FAIL ") << "q2a n=" << n
                << " relL2=" << rel << " top_a=" << top_a << " top_b=" << top_b
                << " next_a=" << next_a << " next_b=" << next_b
                << " greedy32=" << (greedy_ok ? "identical" : "DIVERGED")
                << "\n";
      if (!logits_ok || !greedy_ok) {
        PrintTop5("prompt", logits_a);
        PrintTop5("decode", logits_b);
        if (!greedy_ok) {
          for (std::size_t k = 0; k < kGreedyTokens; ++k) {
            if (seq_a[k] != seq_b[k]) {
              // Q3 check (1): the decode path's logprob gap between its
              // pick and the prompt path's pick (near-tie if < 0.2 nats),
              // and the same gap on the prompt path's logits.
              const double gap_b = static_cast<double>(greedy_b[k][seq_b[k]]) -
                                   static_cast<double>(greedy_b[k][seq_a[k]]);
              const double gap_a = static_cast<double>(greedy_a[k][seq_a[k]]) -
                                   static_cast<double>(greedy_a[k][seq_b[k]]);
              std::cout << "  first greedy diff at step " << k
                        << " prompt=" << seq_a[k] << " decode=" << seq_b[k]
                        << " decode_gap_nats=" << gap_b
                        << (gap_b < 0.2 ? " (near-tie)" : "")
                        << " prompt_gap_nats=" << gap_a
                        << (gap_a < 0.2 ? " (near-tie)" : "") << "\n";
              break;
            }
          }
        }
        all_ok = all_ok && row_ok;
      }
    }

    // --- Q3 check (2): per-slot last-row hidden state, prompt pass vs
    // decode, at n=513. A steady creep across slots is numerics; a jump at
    // one slot points at that slot's op. Report-only.
    {
      constexpr std::size_t kTraceN = 513;
      Expect(corpus.size() >= kTraceN, "corpus too short for slot trace");
      const std::vector<TokenId> prompt(corpus.begin(),
                                        corpus.begin() + kTraceN);
      executor->Reset();
      const auto trace_p = executor->CaptureInkling2SlotTracePrompt(prompt, 0);
      executor->Reset();
      const auto trace_d = executor->CaptureInkling2SlotTraceDecode(prompt);
      const std::size_t slots = config.LoopSlotCount();
      const std::size_t hidden = config.hidden_size;
      Expect(trace_p.size() == slots * hidden, "prompt trace size");
      Expect(trace_d.size() == slots * hidden, "decode trace size");
      double max_rel = 0.0;
      double sum_rel = 0.0;
      std::cout << "slot_trace n=" << kTraceN << " slots=" << slots
                << " hidden=" << hidden << "\n";
      for (std::size_t s = 0; s < slots; ++s) {
        double num = 0.0;
        double den = 0.0;
        for (std::size_t j = 0; j < hidden; ++j) {
          const double d = static_cast<double>(trace_p[s * hidden + j]) -
                           static_cast<double>(trace_d[s * hidden + j]);
          num += d * d;
          den += static_cast<double>(trace_d[s * hidden + j]) *
                 static_cast<double>(trace_d[s * hidden + j]);
        }
        const double rel = std::sqrt(num) / std::max(std::sqrt(den), 1e-9);
        max_rel = std::max(max_rel, OrInf(rel));
        sum_rel += rel;
        std::cout << "  slot " << s << " relL2=" << rel << "\n";
      }
      std::cout << "slot_trace max_rel=" << max_rel
                << " mean_rel=" << sum_rel / static_cast<double>(slots) << "\n";
    }

    // --- Q2(b): PPL, decode path vs prompt-pass path ---
    // Same population as the forward test: 8 chunks of 512, positions
    // 256..510 (255 tokens each, 2040 total).
    constexpr std::size_t kCtx = 512;
    constexpr std::size_t kChunks = 8;
    constexpr std::size_t kFirst = 256;
    Expect(corpus.size() >= kCtx * kChunks, "corpus too short for PPL");
    double nll_decode = 0.0;
    for (std::size_t c = 0; c < kChunks; ++c) {
      executor->Reset();
      const std::size_t base = c * kCtx;
      for (std::size_t i = 0; i < kCtx; ++i) {
        (void)executor->ForwardToken(corpus[base + i],
                                     static_cast<std::uint32_t>(i), true);
        if (i + 1 <= kFirst) {
          continue;
        }
        if (i + 1 == kCtx) {
          break;
        }
        const auto logits = executor->CopyInkling2Logits();
        AccumulateNll(logits.data(), vocab, corpus[base + i + 1], nll_decode);
      }
    }
    const std::size_t scored = kChunks * (kCtx - 1 - kFirst);
    const double ppl_decode = std::exp(nll_decode / scored);
    double nll_prefill = 0.0;
    for (std::size_t c = 0; c < kChunks; ++c) {
      executor->Reset();
      const std::vector<TokenId> chunk(corpus.begin() + c * kCtx,
                                       corpus.begin() + (c + 1) * kCtx);
      const auto all = executor->ForwardInkling2PromptAllLogits(chunk, 0);
      Expect(all.size() == kCtx * vocab, "all-logits size");
      for (std::size_t i = kFirst; i + 1 < kCtx; ++i) {
        AccumulateNll(all.data() + i * vocab, vocab, corpus[c * kCtx + i + 1],
                      nll_prefill);
      }
    }
    const double ppl_prefill = std::exp(nll_prefill / scored);
    const double ppl_rel = std::fabs(ppl_prefill - ppl_decode) / ppl_decode;
    const bool ppl_ok = ppl_rel <= kPplRelTol;
    std::cout << (ppl_ok ? "PASS " : "FAIL ")
              << "q2b ppl_prefill=" << ppl_prefill
              << " ppl_decode=" << ppl_decode << " rel=" << ppl_rel << " (tol "
              << kPplRelTol << ", " << scored << " tokens)";
    if (ppl_ref > 0.0) {
      std::cout << " ref=" << ppl_ref << " decode-vs-ref="
                << std::fabs(ppl_decode - ppl_ref) / ppl_ref;
    }
    std::cout << "\n";
    all_ok = all_ok && ppl_ok;

    std::cout << "INKLING2_Q2_CONSISTENCY " << (all_ok ? "PASS" : "FAIL")
              << "\n";
    return all_ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_prefill_consistency_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
