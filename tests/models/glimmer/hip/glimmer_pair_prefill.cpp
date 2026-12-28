// GLIMMER pair prefill. One GGUF, read in place. Context 4096.
// A 4,096-token prompt run as a pair on the NPU (stand-in library) must
// give the bytes of two passes in a row over its halves: hidden rows,
// key/value rows, ring and last logits. Exit 0 pass, 1 fail, 2 usage,
// 77 skipped (no file, no NPU programs, or a smaller prompt batch).

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace {

using Token = superroc::tokenization::TokenId;
constexpr std::uint32_t kRows = 4096;
constexpr std::uint32_t kContext = 4096;

struct Outcome {
  Token token = 0;
  std::vector<float> hidden;
  std::vector<std::uint8_t> snapshot;
  std::vector<float> logits;
};

bool SameBytes(const void* a, const void* b, std::size_t bytes,
               const char* what) {
  if (std::memcmp(a, b, bytes) == 0) {
    return true;
  }
  const auto* x = static_cast<const std::uint8_t*>(a);
  const auto* y = static_cast<const std::uint8_t*>(b);
  std::size_t at = 0;
  while (at < bytes && x[at] == y[at]) {
    ++at;
  }
  std::cerr << "FAIL " << what << " differ at byte " << at << " of " << bytes
            << '\n';
  return false;
}

std::vector<std::uint8_t> SnapshotBytes(
    superroc::hip::QwenGpuExecutor& executor) {
  auto snapshot = executor.SaveSnapshot(kRows);
  std::vector<std::uint8_t> bytes(snapshot->CompactPayloadBytes());
  if (snapshot->SerializeCompact(bytes) != bytes.size()) {
    throw std::runtime_error("snapshot did not serialize in full");
  }
  return bytes;
}

void Capture(superroc::hip::QwenGpuExecutor& executor) {
  const std::uint32_t last = executor.GetConfig().num_layers - 1;
  executor.SetPromptHiddenCapture(true, std::span(&last, 1));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2) {
    std::cerr << "usage: glimmer_pair_prefill <gguf>\n";
    return 2;
  }
  const char* configured = argc == 2 ? argv[1] : std::getenv("GLIMMER_S2_GGUF");
  if (configured == nullptr) {
    std::cerr << "SKIP glimmer_pair_prefill: GLIMMER_S2_GGUF is not set\n";
    return 77;
  }
  if (std::getenv("SUPERROC_NPU_DIR") == nullptr) {
    std::cerr << "SKIP glimmer_pair_prefill: SUPERROC_NPU_DIR is not set\n";
    return 77;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cerr << "SKIP glimmer_pair_prefill: no HIP device\n";
    return 77;
  }
  // The stand-in computes the NPU's products on the GPU; the split of the
  // block between the units stays fixed, so the two runs are comparable.
  (void)setenv("SUPERROC_NPU_MODEL_COMPUTE", "1", 0);
  (void)setenv("SUPERROC_NPU_FFN_SLICES", "1", 0);
  const std::string path = configured;
  try {
    std::string err;
    auto opened = superroc::core::GgufReader::OpenFile(path, &err);
    if (opened == nullptr) {
      std::cerr << "SKIP glimmer_pair_prefill: " << path
                << " unreadable: " << err << '\n';
      return 77;
    }
    std::shared_ptr<const superroc::core::GgufReader> reader(std::move(opened));
    superroc::hip::QwenExecutionPolicy policy;
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    policy.fuse_qk_norm_rope_kv = false;
    auto executor = superroc::hip::QwenGpuExecutor::CreateFromGguf(
        reader, &err, kContext, policy);
    if (executor == nullptr) {
      std::cerr << "FAIL load " << err << '\n';
      return 1;
    }
    const auto& config = executor->GetConfig();
    if (!config.attention_only) {
      std::cerr << "FAIL not a Muse Glimmer file\n";
      return 1;
    }
    if (executor->GetMaxPromptBatch() < kRows) {
      std::cerr << "SKIP glimmer_pair_prefill: prompt batch is "
                << executor->GetMaxPromptBatch() << ", need " << kRows << '\n';
      return 77;
    }
    const auto bos = executor->GetTokenizer().GetBosTokenId();
    std::vector<Token> tokens(kRows);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      tokens[i] =
          static_cast<Token>((bos + static_cast<Token>(i)) % config.vocab_size);
    }
    const auto all = std::span<const Token>(tokens);
    const std::size_t half_rows = kRows / 2;

    // The pair: one call over the whole prompt.
    (void)setenv("SUPERROC_PROMPT_PAIR", "1", 1);
    executor->Reset();
    Capture(*executor);
    Outcome paired;
    paired.token = executor->ForwardPromptBatch(all, 0, true);
    const auto paired_hidden = executor->GetPromptHiddenStates();
    paired.hidden.assign(paired_hidden.begin(), paired_hidden.end());
    paired.snapshot = SnapshotBytes(*executor);
    const auto paired_logits = executor->CopyLastLogits();
    paired.logits.assign(paired_logits.begin(), paired_logits.end());

    // Two passes in a row over the halves, the pair off.
    (void)setenv("SUPERROC_PROMPT_PAIR", "0", 1);
    executor->Reset();
    Capture(*executor);
    Outcome halves;
    (void)executor->ForwardPromptBatch(all.first(half_rows), 0, false);
    const auto first_hidden = executor->GetPromptHiddenStates();
    halves.hidden.assign(first_hidden.begin(), first_hidden.end());
    halves.token =
        executor->ForwardPromptBatch(all.subspan(half_rows), half_rows, true);
    const auto second_hidden = executor->GetPromptHiddenStates();
    halves.hidden.insert(halves.hidden.end(), second_hidden.begin(),
                         second_hidden.end());
    halves.snapshot = SnapshotBytes(*executor);
    const auto halves_logits = executor->CopyLastLogits();
    halves.logits.assign(halves_logits.begin(), halves_logits.end());

    bool ok = paired.token == halves.token;
    if (!ok) {
      std::cerr << "FAIL token pair=" << paired.token
                << " halves=" << halves.token << '\n';
    }
    const auto same = [&ok](const auto& a, const auto& b, const char* what) {
      if (a.size() != b.size()) {
        std::cerr << "FAIL " << what << " sizes " << a.size() << " vs "
                  << b.size() << '\n';
        ok = false;
        return;
      }
      ok = SameBytes(a.data(), b.data(), a.size() * sizeof(a[0]), what) && ok;
    };
    same(paired.hidden, halves.hidden, "hidden rows");
    same(paired.snapshot, halves.snapshot, "key/value rows and ring");
    same(paired.logits, halves.logits, "last logits");
    std::cout << path << " pair rows=" << kRows
              << " hidden=" << paired.hidden.size()
              << " snapshot=" << paired.snapshot.size()
              << " logits=" << paired.logits.size() << " token=" << paired.token
              << '\n';
    std::cout << (ok ? "PASS" : "FAIL") << '\n';
    return ok ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL " << ex.what() << '\n';
    return 1;
  }
}
