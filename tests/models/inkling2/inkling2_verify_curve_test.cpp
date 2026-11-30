// Inkling 2: verify-cost curve.
// After a 512-token prefix, time one Inkling2PromptPass
// of n = 1..8 rows (hipEvent, median of 5, last-row logits only) and the
// token-by-token decode of 1 token at the same position.
// Table: n, ms, ms per row (plus ms / decode-token ms).
// The decode step needs Q8_0 experts (noted in the error text), so the
// n-curve runs per available file while the decode baseline runs on Q8_0;
// FAST ratios are labeled vs the Q8_0 decode step.
//   argv[1] / SUPERROC_INK_GGUF_FP4   the FP4-FAST model file (optional)
//   argv[2] / SUPERROC_INK_GGUF        the Q8_0 model file (optional;
//                                     at least one file is required)
//   SUPERROC_INK_PPL_TEXT  the scoring corpus (>= 520 tokens)
// Exit 0 with the table; 77 SKIP when both files or the corpus is absent.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_verify_curve_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace fs = std::filesystem;

using superroc::tokenization::TokenId;

namespace {

constexpr std::uint32_t kMaxContext = 4096;
constexpr std::size_t kPrefixN = 512;
constexpr int kReps = 5;
constexpr int kNs[] = {1, 2, 3, 4, 5, 6, 8};

// measurement hooks (env-gated, defaults preserve the gate curve):
//   SUPERROC_INK_CURVE_ONLY_N=<n>  run the sweep for a single n only
//   SUPERROC_INK_CURVE_REPS=<r>    repetitions per n (default kReps)
int CurveOnlyN() {
  const char* e = std::getenv("SUPERROC_INK_CURVE_ONLY_N");
  if (e == nullptr || e[0] == '\0')
    return -1;
  return std::atoi(e);
}

int CurveReps() {
  const char* e = std::getenv("SUPERROC_INK_CURVE_REPS");
  if (e == nullptr || e[0] == '\0')
    return kReps;
  const int r = std::atoi(e);
  return r > 0 ? r : kReps;
}

// calibration hook: skip only the timed verify pass (keep Reset,
// untimed prefill, events, sync) so (full - noverify) isolates verify(1).
bool CurveNoVerify() {
  const char* e = std::getenv("SUPERROC_INK_CURVE_NOVERIFY");
  return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

// SUPERROC_INK_CURVE_PATH=verify times the real serve verify path
// (ForwardVerificationChunk) instead of the prompt pass. Default unchanged.
bool CurveVerifyPath() {
  const char* e = std::getenv("SUPERROC_INK_CURVE_PATH");
  return e != nullptr && std::strcmp(e, "verify") == 0;
}

int g_fail = 0;

std::string ReadFile(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (input.fail()) {
    throw std::runtime_error("cannot open " + path.string());
  }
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

std::unique_ptr<superroc::hip::QwenGpuExecutor> LoadExecutor(
    const std::string& model_path) {
  std::string error;
  auto owner = superroc::core::GgufReader::OpenFile(model_path.c_str(), &error);
  if (owner == nullptr) {
    throw std::runtime_error(error);
  }
  auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
      std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
      &error);
  if (shared == nullptr) {
    throw std::runtime_error(error);
  }
  auto policy = superroc::hip::QwenExecutionPolicy::Production();
  policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
  auto executor = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                         kMaxContext, policy);
  if (executor == nullptr) {
    throw std::runtime_error(error);
  }
  if (!executor->GetConfig().inkling2) {
    throw std::runtime_error("model is not inkling2_loop");
  }
  return executor;
}

float TimedPass(superroc::hip::QwenGpuExecutor* executor, hipStream_t stream,
                const std::vector<TokenId>& prefix,
                const std::vector<TokenId>& suffix, bool decode_one) {
  // Fresh prefix (untimed), then one timed pass at position 512.
  executor->Reset();
  (void)executor->ForwardPromptBatch(prefix, 0, false);
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  if (hipEventCreate(&start) != hipSuccess ||
      hipEventCreate(&stop) != hipSuccess) {
    throw std::runtime_error("hipEventCreate failed");
  }
  float ms = 0.0F;
  try {
    (void)hipEventRecord(start, stream);
    if (CurveNoVerify()) {
      // Calibration: no timed work between the events.
    } else if (decode_one) {
      (void)executor->ForwardToken(
          suffix[0], static_cast<std::uint32_t>(prefix.size()), true);
    } else if (CurveVerifyPath()) {
      (void)executor->ForwardVerificationChunk(
          suffix, static_cast<std::uint32_t>(prefix.size()), true);
    } else {
      (void)executor->ForwardPromptBatch(
          suffix, static_cast<std::uint32_t>(prefix.size()), true);
    }
    (void)hipEventRecord(stop, stream);
    (void)hipEventSynchronize(stop);
  } catch (...) {
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(stop);
    throw;
  }
  (void)hipEventElapsedTime(&ms, start, stop);
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  return ms;
}

float Median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// One n = 1..8 curve on an already-loaded executor. Returns false on error.
bool Curve(const std::string& tag, superroc::hip::QwenGpuExecutor* executor,
           const std::vector<TokenId>& prefix,
           const std::vector<TokenId>& corpus, float decode_ms) {
  const hipStream_t stream = executor->ArenaStream();
  std::cout << "verify_table[" << tag
            << "] n,ms,ms_per_row,ratio_vs_q8decode\n";
  bool ok = true;
  const int only_n = CurveOnlyN();
  const int reps = CurveReps();
  for (const int n : kNs) {
    if (only_n >= 0 && n != only_n)
      continue;
    const std::vector<TokenId> suffix(corpus.begin() + kPrefixN,
                                      corpus.begin() + kPrefixN + n);
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
      try {
        ms.push_back(TimedPass(executor, stream, prefix, suffix, false));
      } catch (const std::exception& e) {
        std::cout << "FAIL verify[" << tag << "] n=" << n << " rep=" << r
                  << ": " << e.what() << "\n";
        ok = false;
      }
    }
    if (ms.size() != static_cast<std::size_t>(reps)) {
      continue;
    }
    const float med = Median(ms);
    const double per_row = static_cast<double>(med) / n;
    const double ratio =
        decode_ms > 0.0F ? static_cast<double>(med) / decode_ms : -1.0;
    std::cout << "verify[" << tag << "] n=" << n << " ms=" << med
              << " ms_per_row=" << per_row << " ratio_vs_q8decode=" << ratio
              << "\n";
  }
  return ok;
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* fast_env =
      argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF_FP4");
  const char* q8_env = argc > 2 ? argv[2] : std::getenv("SUPERROC_INK_GGUF");
  try {
    const fs::path ppl_path =
        std::getenv("SUPERROC_INK_PPL_TEXT") != nullptr
            ? fs::path(std::getenv("SUPERROC_INK_PPL_TEXT"))
            : fs::path("ppl.txt");
    if (!fs::exists(ppl_path)) {
      std::cout << "SKIP inkling2_verify_curve_test: missing corpus "
                << ppl_path.string() << "\n";
      return 77;
    }
    const bool have_fast =
        fast_env != nullptr && fast_env[0] != '\0' && fs::exists(fast_env);
    const bool have_q8 =
        q8_env != nullptr && q8_env[0] != '\0' && fs::exists(q8_env);
    if (!have_fast && !have_q8) {
      std::cout << "SKIP inkling2_verify_curve_test: no model file\n";
      return 77;
    }
    const char* proj_env = std::getenv("SUPERROC_INK_PF_PROJ");
    std::cout << "verify proj_path="
              << (proj_env != nullptr ? proj_env : "(unset=default fp16)")
              << "\n";
    const char* path_env = std::getenv("SUPERROC_INK_CURVE_PATH");
    std::cout << "verify curve_path="
              << (path_env != nullptr && path_env[0] != '\0'
                      ? path_env
                      : "(default=prompt)")
              << "\n";

    // Tokenize once from whichever executor loads first.
    std::unique_ptr<superroc::hip::QwenGpuExecutor> first;
    if (have_fast) {
      first = LoadExecutor(fast_env);
    } else {
      first = LoadExecutor(q8_env);
    }
    const auto corpus = Tokenize(first->GetTokenizer(), ReadFile(ppl_path));
    if (corpus.size() < kPrefixN + 8) {
      throw std::runtime_error("corpus too short for the verify curve");
    }
    const std::vector<TokenId> prefix(corpus.begin(),
                                      corpus.begin() + kPrefixN);
    first.reset();

    // Decode baseline on Q8_0 only (FAST decode throws: routed experts
    // must be Q8_0).
    float decode_ms = 0.0F;
    if (have_q8) {
      auto executor = LoadExecutor(q8_env);
      std::cout << "verify[q8_0] max_batch=" << executor->GetMaxPromptBatch()
                << "\n";
      const std::vector<TokenId> one_tok(1, corpus[kPrefixN]);
      std::vector<float> samples;
      for (int r = 0; r < kReps; ++r) {
        try {
          samples.push_back(TimedPass(executor.get(), executor->ArenaStream(),
                                      prefix, one_tok, true));
        } catch (const std::exception& e) {
          std::cout << "FAIL verify[q8_0] decode rep=" << r << ": " << e.what()
                    << "\n";
          g_fail = 1;
        }
      }
      if (!samples.empty()) {
        decode_ms = Median(samples);
      }
      std::cout << "verify[q8_0] decode pos=512 ms=" << decode_ms << "\n";
      if (!Curve("q8_0", executor.get(), prefix, corpus, decode_ms)) {
        g_fail = 1;
      }
    } else {
      std::cout << "SKIP verify decode baseline: Q8_0 file absent\n";
    }

    if (have_fast) {
      auto executor = LoadExecutor(fast_env);
      std::cout << "verify[fp4_fast] max_batch="
                << executor->GetMaxPromptBatch() << "\n";
      if (!Curve("fp4_fast", executor.get(), prefix, corpus, decode_ms)) {
        g_fail = 1;
      }
    }

    std::cout << "INKLING2_Q6_VERIFY " << (g_fail == 0 ? "DONE" : "FAIL")
              << "\n";
    return g_fail == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_verify_curve_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
