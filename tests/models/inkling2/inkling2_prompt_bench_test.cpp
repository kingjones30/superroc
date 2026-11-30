// Inkling 2: prompt throughput of the batched prompt pass (2048-token
// Inkling2PromptPass chunks under ForwardPromptBatch) at 512, 4096 and 32768
// tokens, on the Q8_0 file and the FP4-FAST file. hipEvent is recorded on the
// arena stream around the passes; tok/s = n / device seconds.
//   argv[1] / SUPERROC_INK_GGUF      the Q8_0 model file (required)
//   argv[2] / SUPERROC_INK_GGUF_FP4   the FP4-FAST model file (optional;
//                                     SKIP line when absent)
//   SUPERROC_INK_PPL_TEXT  the scoring corpus (tiled to fill 32768 tokens)
// Exit 0 when every attempted size prints a bench line; 1 on any failure.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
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
  std::cerr << "FAIL inkling2_prompt_bench_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace fs = std::filesystem;

using superroc::tokenization::TokenId;

namespace {

int g_fail = 0;

constexpr std::uint32_t kMaxContext = 32768;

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

// Tile the corpus up to n tokens (repetition is fine for throughput).
std::vector<TokenId> TiledPrompt(const std::vector<TokenId>& corpus,
                                 std::size_t n) {
  if (corpus.empty()) {
    throw std::runtime_error("empty corpus");
  }
  std::vector<TokenId> prompt;
  prompt.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    prompt.push_back(corpus[i % corpus.size()]);
  }
  return prompt;
}

void BenchFile(const std::string& tag, const std::string& model_path,
               const std::vector<TokenId>& corpus) {
  std::string error;
  auto owner = superroc::core::GgufReader::OpenFile(model_path.c_str(), &error);
  if (owner == nullptr) {
    std::cout << "FAIL bench " << tag << ": " << error << "\n";
    g_fail = 1;
    return;
  }
  auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
      std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
      &error);
  if (shared == nullptr) {
    std::cout << "FAIL bench " << tag << ": " << error << "\n";
    g_fail = 1;
    return;
  }
  auto policy = superroc::hip::QwenExecutionPolicy::Production();
  policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
  auto executor = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                         kMaxContext, policy);
  if (executor == nullptr) {
    std::cout << "FAIL bench " << tag << ": " << error << "\n";
    g_fail = 1;
    return;
  }
  const auto& config = executor->GetConfig();
  if (!config.inkling2) {
    std::cout << "FAIL bench " << tag << ": model is not inkling2_loop\n";
    g_fail = 1;
    return;
  }
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  (void)hipMemGetInfo(&free_bytes, &total_bytes);
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  std::cout << "model " << tag << " layers=" << config.num_layers
            << " slots=" << config.LoopSlotCount()
            << " hidden=" << config.hidden_size << " vocab=" << vocab
            << " max_batch=" << executor->GetMaxPromptBatch()
            << " free_mb=" << free_bytes / 1048576 << "\n";

  const hipStream_t stream = executor->ArenaStream();
  // Untimed warmup (clocks, FP4 tables) at 512 tokens.
  try {
    executor->Reset();
    (void)executor->ForwardPromptBatch(TiledPrompt(corpus, 512), 0, true);
  } catch (const std::exception& e) {
    std::cout << "FAIL bench " << tag << " warmup: " << e.what() << "\n";
    g_fail = 1;
    return;
  }
  const std::size_t reps[3] = {3, 2, 1};
  const std::size_t sizes[3] = {512, 4096, 32768};
  for (int s = 0; s < 3; ++s) {
    const std::size_t n = sizes[s];
    const auto prompt = TiledPrompt(corpus, n);
    for (std::size_t r = 0; r < reps[s]; ++r) {
      try {
        executor->Reset();
        hipEvent_t start = nullptr;
        hipEvent_t stop = nullptr;
        if (hipEventCreate(&start) != hipSuccess ||
            hipEventCreate(&stop) != hipSuccess) {
          throw std::runtime_error("hipEventCreate failed");
        }
        TokenId next = 0;
        try {
          (void)hipEventRecord(start, stream);
          next = executor->ForwardPromptBatch(prompt, 0, true);
          (void)hipEventRecord(stop, stream);
          (void)hipEventSynchronize(stop);
        } catch (...) {
          (void)hipEventDestroy(start);
          (void)hipEventDestroy(stop);
          throw;
        }
        float ms = 0.0F;
        (void)hipEventElapsedTime(&ms, start, stop);
        (void)hipEventDestroy(start);
        (void)hipEventDestroy(stop);
        const double toks_per_s =
            static_cast<double>(n) / std::max<double>(ms / 1000.0, 1e-9);
        std::cout << "bench " << tag << " n=" << n << " rep=" << r
                  << " ms=" << ms << " toks_per_s=" << toks_per_s
                  << " next=" << next << "\n";
      } catch (const std::exception& e) {
        std::cout << "FAIL bench " << tag << " n=" << n << ": " << e.what()
                  << "\n";
        g_fail = 1;
      }
    }
  }
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* q8_env = argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF");
  const char* fp4_env =
      argc > 2 ? argv[2] : std::getenv("SUPERROC_INK_GGUF_FP4");
  try {
    const fs::path ppl_path =
        std::getenv("SUPERROC_INK_PPL_TEXT") != nullptr
            ? fs::path(std::getenv("SUPERROC_INK_PPL_TEXT"))
            : fs::path("ppl.txt");
    if (!fs::exists(ppl_path)) {
      std::cout << "SKIP inkling2_prompt_bench_test: missing corpus "
                << ppl_path.string() << "\n";
      return 77;
    }
    // Tokenizer comes from the model; load the Q8_0 reader once for it. The
    // FP4 file shares the tokenizer, so one tokenization serves both files.
    if (q8_env == nullptr || q8_env[0] == '\0' || !fs::exists(q8_env)) {
      std::cout << "SKIP inkling2_prompt_bench_test: SUPERROC_INK_GGUF "
                   "is unset\n";
      return 77;
    }
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(q8_env, &error);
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
    auto probing =
        superroc::hip::QwenGpuExecutor::Create(shared, &error, 4096, policy);
    if (probing == nullptr) {
      throw std::runtime_error(error);
    }
    const auto corpus = Tokenize(probing->GetTokenizer(), ReadFile(ppl_path));
    std::cout << "corpus tokens=" << corpus.size() << "\n";
    probing.reset();
    shared.reset();

    std::cout << "bench start " << std::time(nullptr) << "\n";
    BenchFile("q8_0", q8_env, corpus);
    if (fp4_env != nullptr && fp4_env[0] != '\0' && fs::exists(fp4_env)) {
      BenchFile("fp4_fast", fp4_env, corpus);
    } else {
      std::cout << "SKIP bench fp4_fast: SUPERROC_INK_GGUF_FP4 is unset\n";
    }
    std::cout << "INKLING2_Q3_BENCH " << (g_fail == 0 ? "PASS" : "FAIL")
              << "\n";
    return g_fail == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_prompt_bench_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
