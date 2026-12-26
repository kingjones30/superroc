// Inkling 2 Q5(1) gates: the fp16 projection path (SUPERROC_INK_PF_PROJ=fp16)
// against today's exact-FP32 path in the SAME tree.
//   SUPERROC_INK_GGUF   the Q8_0 model file (also argv[1])
//   SUPERROC_INK_PPL_TEXT the scoring corpus (default ppl.txt)
// Gates: last-row logits rel L2 <= 1e-3, 3e-2 for 4-bit experts (env off vs on,
// setenv between two passes in this process) and top-1 equal at n = 27, 513,
// 2100, for both the last-logit path (ForwardPromptBatch) and the want_all path
// (ForwardInkling2PromptAllLogits last row); prompt-pass PPL (want_all,
// 8 x 512 chunks, positions 256..510) within 0.2 % of the env-off PPL.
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

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_proj_fp16_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace fs = std::filesystem;

using superroc::tokenization::TokenId;

namespace {

constexpr int kSkipped = 77;
/// For the Q8_0 file, which this gate was written for.
constexpr double kLogitRelL2Tol = 1.0e-3;
/// With 4-bit experts the last digits of the projections choose other experts
/// here and there: 1.3e-2 measured on the published file. Such a file is
/// judged by the top token and by the perplexity gate.
constexpr double kLogitRelL2Tol4Bit = 3.0e-2;
constexpr double kPplRelTol = 2.0e-3;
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

void AccumulateNll(const float* logits, std::size_t vocab, TokenId next,
                   double& nll) {
  const double best = *std::max_element(logits, logits + vocab);
  double sum_exp = 0.0;
  for (std::size_t i = 0; i < vocab; ++i) {
    sum_exp += std::exp(static_cast<double>(logits[i]) - best);
  }
  nll += best - static_cast<double>(logits[next]) + std::log(sum_exp);
}

void SetFp16(bool on) {
  // fp16 is the default, so the off leg must explicitly select f32.
  Expect(::setenv("SUPERROC_INK_PF_PROJ", on ? "fp16" : "f32", 1) == 0,
         "setenv failed");
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* model_env = argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF");
  if (model_env == nullptr || model_env[0] == '\0' || !fs::exists(model_env)) {
    std::cout << "SKIP inkling2_proj_fp16_test: SUPERROC_INK_GGUF "
                 "is unset\n";
    return kSkipped;
  }
  try {
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(model_env, &error);
    Expect(owner != nullptr, error);
    const auto* experts = owner->FindTensor("blk.0.ffn_gate_up_exps.weight");
    Expect(experts != nullptr, "no routed experts in the file");
    const double logit_tol = experts->type == superroc::core::GgmlType::kQ8_0
                                 ? kLogitRelL2Tol
                                 : kLogitRelL2Tol4Bit;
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
    const auto& tokenizer = executor->GetTokenizer();
    const auto corpus = Tokenize(tokenizer, ReadFile(ppl_path));
    std::cout << "model layers=" << config.num_layers
              << " slots=" << config.LoopSlotCount() << " vocab=" << vocab
              << " corpus tokens=" << corpus.size() << "\n";

    bool all_ok = true;

    // --- Q5(1) logits gate: env-off pass vs env-on pass, same tree ---
    for (const std::size_t n : {27, 513, 2100}) {
      Expect(corpus.size() >= n, "corpus too short");
      const std::vector<TokenId> prompt(corpus.begin(), corpus.begin() + n);
      // Last-logit path.
      SetFp16(false);
      executor->Reset();
      (void)executor->ForwardPromptBatch(prompt, 0, true);
      const auto logits_off = executor->CopyInkling2Logits();
      SetFp16(true);
      executor->Reset();
      (void)executor->ForwardPromptBatch(prompt, 0, true);
      const auto logits_on = executor->CopyInkling2Logits();
      const double rel_last = RelL2(logits_on, logits_off);
      const TokenId top_off = ArgMax(logits_off);
      const TokenId top_on = ArgMax(logits_on);
      // want_all path (last row). Chunked like ForwardPromptBatch: the
      // cache carries over, the last chunk's rows are compared.
      auto want_all_last = [&](bool fp16) {
        SetFp16(fp16);
        executor->Reset();
        std::vector<float> last(vocab, 0.0F);
        for (std::size_t off = 0; off < n;) {
          const std::size_t len = std::min<std::size_t>(2048, n - off);
          const std::vector<TokenId> piece(corpus.begin() + off,
                                           corpus.begin() + off + len);
          auto all = executor->ForwardInkling2PromptAllLogits(
              piece, static_cast<std::uint32_t>(off));
          Expect(all.size() == len * vocab, "all-logits piece size");
          if (off + len == n) {
            std::copy(all.end() - vocab, all.end(), last.begin());
          }
          off += len;
        }
        return last;
      };
      const auto want_off = want_all_last(false);
      const auto want_on = want_all_last(true);
      const double rel_all = RelL2(want_on, want_off);
      const bool ok = rel_last <= logit_tol && rel_all <= logit_tol &&
                      top_on == top_off && ArgMax(want_on) == ArgMax(want_off);
      std::cout << (ok ? "PASS " : "FAIL ") << "q5logits n=" << n
                << " rel_last=" << rel_last << " rel_all=" << rel_all
                << " top_off=" << top_off << " top_on=" << top_on << "\n";
      if (!ok) {
        all_ok = false;
      }
    }

    // --- Q5(1) PPL gate: prompt-pass PPL env-on within 0.2 % of env-off ---
    constexpr std::size_t kCtx = 512;
    constexpr std::size_t kChunks = 8;
    constexpr std::size_t kFirst = 256;
    Expect(corpus.size() >= kCtx * kChunks, "corpus too short for PPL");
    const std::size_t scored = kChunks * (kCtx - 1 - kFirst);
    double nll[2] = {0.0, 0.0};
    for (int mode = 0; mode < 2; ++mode) {
      SetFp16(mode == 1);
      for (std::size_t c = 0; c < kChunks; ++c) {
        executor->Reset();
        const std::vector<TokenId> chunk(corpus.begin() + c * kCtx,
                                         corpus.begin() + (c + 1) * kCtx);
        const auto all = executor->ForwardInkling2PromptAllLogits(chunk, 0);
        Expect(all.size() == kCtx * vocab, "all-logits size");
        for (std::size_t i = kFirst; i + 1 < kCtx; ++i) {
          AccumulateNll(all.data() + i * vocab, vocab, corpus[c * kCtx + i + 1],
                        nll[mode]);
        }
      }
    }
    SetFp16(false);
    const double ppl_off = std::exp(nll[0] / scored);
    const double ppl_on = std::exp(nll[1] / scored);
    const double ppl_rel = std::fabs(ppl_on - ppl_off) / ppl_off;
    const bool ppl_ok = ppl_rel <= kPplRelTol;
    std::cout << (ppl_ok ? "PASS " : "FAIL ") << "q5ppl ppl_off=" << ppl_off
              << " ppl_on=" << ppl_on << " rel=" << ppl_rel << " (tol "
              << kPplRelTol << ", " << scored << " tokens)\n";
    all_ok = all_ok && ppl_ok;

    std::cout << "INKLING2_Q5_FP16 " << (all_ok ? "PASS" : "FAIL") << "\n";
    return all_ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_proj_fp16_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
