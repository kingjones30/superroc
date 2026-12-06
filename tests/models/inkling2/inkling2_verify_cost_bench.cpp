// Inkling 2: wall-clock cost of one verification pass by row count.
// Prefill P corpus tokens, save the state, then for every n in the list run
// `reps` verification passes of the next n corpus tokens at position P
// (restoring the saved state after each) and print the median wall time of
// ForwardVerificationChunk (host call to host return, as the speculative
// loop sees it). The drafter taps (slots 5, 23, 41, 48) are captured as the
// server does when SUPERROC_INK_BENCH_TAPS is unset or "1".
// Not a test: no pass / fail, no CTest entry. Run it with the serve recipe's
// environment exported.
//   inkling2_verify_cost_bench <gguf> <text> [prefix=2048] [rows=1,..,8]
//                              [reps=20] [warm=3]
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
  std::cerr << "inkling2_verify_cost_bench built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

using superroc::tokenization::TokenId;

namespace {

std::vector<int> ParseList(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      out.push_back(std::atoi(item.c_str()));
    }
  }
  return out;
}

}  // namespace

int main(int argc, const char* const* argv) {
  if (argc < 3) {
    std::cerr << "usage: inkling2_verify_cost_bench <gguf> <text> [prefix] "
                 "[rows] [reps] [warm]\n";
    return 64;
  }
  const std::size_t prefix =
      argc > 3 ? static_cast<std::size_t>(std::atol(argv[3])) : 2048;
  const std::vector<int> ns = ParseList(argc > 4 ? argv[4] : "1,2,3,4,5,6,7,8");
  const int reps = argc > 5 ? std::atoi(argv[5]) : 20;
  const int warm = argc > 6 ? std::atoi(argv[6]) : 3;
  for (const int n : ns) {
    if (n < 1 || n > 8) {
      std::cerr << "rows must be 1..8\n";
      return 64;
    }
  }
  if (reps < 1 || warm < 0) {
    std::cerr << "reps must be >= 1 and warm >= 0\n";
    return 64;
  }
  const char* taps_env = std::getenv("SUPERROC_INK_BENCH_TAPS");
  const bool taps = taps_env == nullptr || taps_env[0] != '0';
  try {
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(argv[1], &error);
    if (owner == nullptr) {
      throw std::runtime_error(error);
    }
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    if (shared == nullptr) {
      throw std::runtime_error(error);
    }
    const auto policy = superroc::hip::QwenExecutionPolicy::Production();
    const auto ctx = static_cast<std::uint32_t>(prefix + 64);
    auto exec =
        superroc::hip::QwenGpuExecutor::Create(shared, &error, ctx, policy);
    if (exec == nullptr) {
      throw std::runtime_error(error);
    }
    std::ifstream in(argv[2], std::ios::binary);
    std::ostringstream buf;
    buf << in.rdbuf();
    superroc::tokenization::TokenizerOptions options;
    options.add_bos = false;
    options.add_eos = false;
    options.parse_special_tokens = true;
    const auto all = exec->GetTokenizer().Encode(buf.str(), options);
    if (all.size() < prefix + 9) {
      throw std::runtime_error("corpus too short");
    }
    if (taps) {
      const std::uint32_t ids[] = {5, 23, 41, 48};
      exec->SetPromptHiddenCapture(true, ids,
                                   static_cast<std::uint32_t>(prefix));
    }
    const std::size_t batch = exec->GetMaxPromptBatch();
    for (std::size_t at = 0; at < prefix; at += batch) {
      const std::size_t n = std::min(batch, prefix - at);
      const std::vector<TokenId> chunk(all.begin() + at, all.begin() + at + n);
      (void)exec->ForwardPromptBatch(chunk, static_cast<std::uint32_t>(at),
                                     at + n == prefix);
    }
    const auto pos = static_cast<std::uint32_t>(prefix);
    exec->SaveState(pos);
    std::printf("prefix=%zu taps=%d reps=%d\n", prefix, taps ? 1 : 0, reps);
    for (const int n : ns) {
      const std::vector<TokenId> cands(all.begin() + prefix,
                                       all.begin() + prefix + n);
      std::vector<double> ms;
      for (int i = 0; i < warm + reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        (void)exec->ForwardVerificationChunk(cands, pos, false);
        const auto t1 = std::chrono::steady_clock::now();
        exec->RestoreState();
        if (i >= warm) {
          ms.push_back(
              std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
      }
      std::sort(ms.begin(), ms.end());
      const double med = ms.empty() ? 0.0 : ms[ms.size() / 2];
      std::printf("VCOST n=%d median_ms=%.3f min_ms=%.3f max_ms=%.3f\n", n, med,
                  ms.empty() ? 0.0 : ms.front(), ms.empty() ? 0.0 : ms.back());
      std::fflush(stdout);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_verify_cost_bench: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
