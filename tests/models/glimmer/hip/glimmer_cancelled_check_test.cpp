// A cancelled Muse Glimmer request gives up its last check pass. The pass wrote
// its rows into the sliding-window rings over rows that are still inside the
// window of the position it goes back to, so those must come back: whatever the
// next request writes there, every logit has to be the one of a session that
// never ran the pass, bit for bit.
//
// usage: glimmer_cancelled_check_test TARGET.gguf
// Exit 0 pass, 1 fail, 77 skipped (no file, no device).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

using superroc::hip::QwenGpuExecutor;
using superroc::hip::QwenGpuModel;
using Token = superroc::tokenization::TokenId;

constexpr std::uint32_t kPass = 8;
constexpr std::uint32_t kAfter = 16;

void Expect(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

std::vector<float> Logits(QwenGpuExecutor& exec, std::span<const Token> tokens,
                          std::uint32_t position) {
  std::vector<float> out;
  for (std::uint32_t row = 0; row < tokens.size(); row += kPass) {
    (void)exec.ForwardVerificationChunk(tokens.subspan(row, kPass),
                                        position + row, true);
    const auto logits = exec.GetVerificationLogits();
    out.insert(out.end(), logits.begin(), logits.end());
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  const char* path =
      argc > 1 ? argv[1] : std::getenv("SUPERROC_GLIMMER_TARGET");
  if (path == nullptr || path[0] == '\0') {
    std::puts("SKIP no model file named");
    return 77;
  }
  try {
    std::string error;
    std::shared_ptr<const superroc::core::GgufReader> reader(
        superroc::core::GgufReader::OpenFile(path, &error));
    if (reader == nullptr) {
      std::printf("SKIP %s: %s\n", path, error.c_str());
      return 77;
    }
    const auto model = QwenGpuModel::CreateFromGguf(reader, &error);
    Expect(model != nullptr, error);
    Expect(model->GetConfig().attention_only, "not a Muse Glimmer file");
    auto policy = superroc::hip::QwenExecutionPolicy::Production();
    superroc::hip::ApplyFamilyExecutionPolicy(model->GetConfig(), policy);
    // Longer than the window of 2,048 rows, or nothing would be overwritten.
    constexpr std::uint32_t kPrompt = 2100;
    auto exec = QwenGpuExecutor::Create(model, &error, kPrompt + 256, policy);
    Expect(exec != nullptr, error);
    const auto text = exec->GetTokenizer().Encode(
        "The tide table lists four times a day. A row holds the hour, the "
        "height in centimetres and the name of the harbour, and a dash where "
        "nobody was there to read the gauge. Row 17 reads 05:42, 311, east.\n");
    std::vector<Token> prompt, other;
    while (prompt.size() < kPrompt + kPass)
      prompt.insert(prompt.end(), text.begin(), text.end());
    const std::vector<Token> given_up(prompt.begin() + kPrompt,
                                      prompt.begin() + kPrompt + kPass);
    prompt.resize(kPrompt);
    while (other.size() < kAfter)
      other.insert(other.end(), text.rbegin(), text.rend());
    other.resize(kAfter);

    (void)exec->ForwardPromptBatch(prompt, 0, false);
    const auto start = exec->SaveSnapshot(kPrompt);
    Expect(start != nullptr, "no snapshot");
    const auto expected = Logits(*exec, other, kPrompt);
    bool passed = true;
    for (const std::size_t kept : {std::size_t{kPass}, std::size_t{5}}) {
      for (const bool give_up : {false, true}) {
        exec->RestoreSnapshot(*start);
        exec->SaveState(kPrompt);
        (void)exec->ForwardVerificationChunk(given_up, kPrompt, true);
        if (kept < kPass) {  // as the verifier does after a rejected draft
          exec->RestoreState();
          exec->CommitVerificationChunk(std::span(given_up).first(kept),
                                        kPrompt);
        }
        exec->RestoreState();
        if (give_up)
          exec->AbandonVerification(kPrompt);
        const auto after = Logits(*exec, other, kPrompt);
        Expect(after.size() == expected.size(), "a row is missing");
        std::size_t differing = 0;
        float largest = 0.0F;
        for (std::size_t i = 0; i < after.size(); ++i) {
          differing += after[i] != expected[i];
          largest = std::max(
              largest, superroc::test::OrInf(std::abs(after[i] - expected[i])));
        }
        std::printf(
            "pass of %u rows, %zu kept, state restored, rows %s: %zu of %zu "
            "logits differ, largest %.4f\n",
            kPass, kept, give_up ? "given up" : "left there", differing,
            after.size(), largest);
        // The rows left there must show, or this test sees nothing.
        passed = passed && (differing == 0) == give_up;
      }
    }
    Expect(passed, "a cancelled pass must leave no row behind in the window");
    std::puts("PASS");
    return 0;
  } catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
  }
}
