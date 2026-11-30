// Dumps the unpadded last-row logits of one Inkling 2 prompt pass to a binary
// file so prompt-pass output can be compared byte for byte across engine
// variants.
//   SUPERROC_INK_GGUF  the model file (also argv[1])
//   PROBE_OUT          output path (uint32 vocab, then vocab float32)
//   PROBE_N            prompt length (default 2048)
// The prompt is deterministic ids (i % 1000) + 100; no tokenizer needed.
// Exit 0 pass, 1 fail, 77 skipped.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL moe_prefill_logits_probe built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace fs = std::filesystem;

namespace {

constexpr int kSkipped = 77;
constexpr std::uint32_t kMaxContext = 8192;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* model_env = argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF");
  const char* out_env = std::getenv("PROBE_OUT");
  if (model_env == nullptr || model_env[0] == '\0' || !fs::exists(model_env)) {
    std::cout << "SKIP moe_prefill_logits_probe: SUPERROC_INK_GGUF is unset\n";
    return kSkipped;
  }
  if (out_env == nullptr || out_env[0] == '\0') {
    std::cerr << "FAIL moe_prefill_logits_probe: PROBE_OUT is unset\n";
    return 1;
  }
  std::size_t n = 2048;
  if (const char* n_env = std::getenv("PROBE_N");
      n_env != nullptr && n_env[0] != '\0') {
    n = static_cast<std::size_t>(std::stoull(n_env));
  }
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
    auto executor = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                           kMaxContext, policy);
    Expect(executor != nullptr, error);
    const auto& config = executor->GetConfig();
    Expect(config.inkling2, "model is not inkling2_loop");
    const std::uint32_t vocab =
        config.vocab_size_unpadded != 0
            ? config.vocab_size_unpadded
            : static_cast<std::uint32_t>(config.vocab_size);

    std::vector<superroc::tokenization::TokenId> prompt;
    prompt.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      prompt.push_back(
          static_cast<superroc::tokenization::TokenId>((i % 1000) + 100));
    }
    executor->Reset();
    const superroc::tokenization::TokenId next =
        executor->ForwardPromptBatch(prompt, 0, true);
    const std::vector<float> logits = executor->CopyInkling2Logits();
    Expect(logits.size() == vocab, "logit count " +
                                       std::to_string(logits.size()) +
                                       " != vocab " + std::to_string(vocab));

    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
      std::cout << "PROP sharedMemPerBlock=" << prop.sharedMemPerBlock
                << " sharedMemPerMultiprocessor="
                << prop.sharedMemPerMultiprocessor
                << " regsPerBlock=" << prop.regsPerBlock
                << " regsPerMultiprocessor=" << prop.regsPerMultiprocessor
                << " maxThreadsPerMultiProcessor="
                << prop.maxThreadsPerMultiProcessor << "\n";
    }

    std::ofstream out(out_env, std::ios::binary | std::ios::trunc);
    Expect(!out.fail(), std::string("cannot open ") + out_env);
    out.write(reinterpret_cast<const char*>(&vocab), sizeof(vocab));
    out.write(reinterpret_cast<const char*>(logits.data()),
              static_cast<std::streamsize>(logits.size() * sizeof(float)));
    Expect(!out.fail(), std::string("short write to ") + out_env);
    out.close();
    std::cout << "PROBE-OK n=" << n << " vocab=" << vocab << " next=" << next
              << " out=" << out_env << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL moe_prefill_logits_probe: " << e.what() << "\n";
    return 1;
  }
}

#endif
