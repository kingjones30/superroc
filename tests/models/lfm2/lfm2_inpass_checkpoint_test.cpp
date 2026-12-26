// lfm2inpass: the LFM2 in-pass prompt checkpoint is exact. A real 3,000-token
// prompt is cut at 2,997 two ways from the same cold state: (a) one pass over
// [0, 2997) plus SaveSnapshot(2997); (b) one pass over [0, 3000) with the
// checkpoint armed at 2997 plus SavePromptCheckpoint. The compact snapshots
// (KV prefix + short-conv state) must be byte-equal, the checkpoint row's
// logits must be byte-equal, and continuing each snapshot with the last 3
// tokens must give byte-equal logits (and the same greedy tokens).
// The same behind a first step of 512 tokens that kept nothing, the way a
// prompt is read beside other requests: [512, 2997) plus SaveSnapshot against
// [512, 3000) with the checkpoint armed at 2997.
// usage: lfm2_inpass_checkpoint_test [gguf]  (or LFM2_INPASS_GGUF under ctest)
// Exit 0 pass, 1 fail, 77 skipped (no file named).
//
// The prompt text below is fixed so the token ids are deterministic for a
// given file; it is repeated to exactly kPromptSize tokens.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace {

using Token = superroc::tokenization::TokenId;
using Executor = superroc::hip::QwenGpuExecutor;

constexpr int kSkipped = 77;
constexpr std::uint32_t kPromptSize = 3000;
constexpr std::uint32_t kCut = 2997;
constexpr std::uint32_t kStep = 512;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

bool ByteEqual(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

bool ByteEqualBytes(std::span<const std::uint8_t> a,
                    std::span<const std::uint8_t> b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0;
}

std::size_t Argmax(std::span<const float> values) {
  return static_cast<std::size_t>(
      std::max_element(values.begin(), values.end()) - values.begin());
}

std::size_t FirstDiff(std::span<const float> a, std::span<const float> b) {
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
      return i;
    }
  }
  return n;
}

std::size_t FirstDiffBytes(std::span<const std::uint8_t> a,
                           std::span<const std::uint8_t> b) {
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) {
      return i;
    }
  }
  return n;
}

// Fixed passage; repeated to fill the prompt so the ids are deterministic.
const char* kPassage =
    "The river town kept its ledgers in the ferry house, where the evening "
    "boat logged every crossing, every crate of late apples, every passenger "
    "who paid in coin or in stories. The clerks wrote in a careful hand, "
    "and the ink held through damp winters. When the bridge went up, the "
    "ferry house became a library of crossings, and the town read its own "
    "history in the margins of manifests. Children traced the routes with "
    "their fingers and learned the names of landings they would never see, "
    "while the old ferrymen argued about currents, tariffs, and the winter "
    "the ice took the north pier. The ledgers grew heavy on their shelves, "
    "and each year the town added another volume, bound in river-blue cloth, "
    "stamped with the year in brass. Scholars came from the capital to copy "
    "the manifests, and the town, proud and a little bewildered, built them "
    "a reading room with tall windows facing the water. ";

std::vector<Token> BuildPrompt(const superroc::tokenization::QwenTokenizer& tok,
                               std::size_t vocab) {
  std::vector<Token> ids;
  std::string text;
  for (int repeat = 0; repeat < 40; ++repeat) {
    text += kPassage;
  }
  ids = tok.Encode(text);
  if (ids.size() < kPromptSize) {
    // Deterministic fallback: the math under test does not depend on the
    // ids being linguistic, only on their being valid and fixed.
    ids.clear();
    for (std::uint32_t i = 0; i < kPromptSize; ++i) {
      ids.push_back(static_cast<Token>(
          (static_cast<std::size_t>(i) * 7919 + 13) % vocab));
    }
    return ids;
  }
  ids.resize(kPromptSize);
  return ids;
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* model = argc > 1 ? argv[1] : std::getenv("LFM2_INPASS_GGUF");
  if (model == nullptr) {
    std::cout
        << "SKIP lfm2_inpass_checkpoint_test: LFM2_INPASS_GGUF is unset\n";
    return kSkipped;
  }
  try {
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(model, &error);
    Expect(owner != nullptr, error);
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    Expect(shared != nullptr, error);
    auto exec_a = Executor::Create(shared, &error, 4096);
    Expect(exec_a != nullptr, error);
    auto exec_b = Executor::Create(shared, &error, 4096);
    Expect(exec_b != nullptr, error);
    const auto& config = exec_a->GetConfig();
    Expect(config.lfm2, "model is not lfm2");
    Expect(exec_a->CanCheckpointPromptInPass(),
           "in-pass checkpoint refused for lfm2");
    const std::size_t vocab = config.vocab_size;
    std::cout << "model layers=" << config.num_layers
              << " hidden=" << config.hidden_size << " vocab=" << vocab
              << " conv_layers=" << config.SsmLayerCount()
              << " conv_floats_per_layer=" << config.Lfm2ConvStateFloats()
              << "\n";

    const std::vector<Token> prompt =
        BuildPrompt(exec_a->GetTokenizer(), vocab);
    Expect(prompt.size() == kPromptSize, "prompt is not 3000 tokens");
    const std::span<const Token> head(prompt.data(), kCut);
    const std::span<const Token> tail(prompt.data() + kCut, kPromptSize - kCut);

    // (a) pass over [0, 2997), snapshot at its end.
    exec_a->Reset();
    const Token ret_a = exec_a->ForwardPromptBatch(head, 0, true);
    auto snap_a = exec_a->SaveSnapshot(kCut);
    Expect(snap_a != nullptr, "snapshot (a) is null");
    const std::vector<float> logits_a(exec_a->CopyLastLogits().begin(),
                                      exec_a->CopyLastLogits().end());
    Expect(logits_a.size() == vocab, "logits (a) size");
    std::vector<std::uint8_t> ser_a(snap_a->CompactPayloadBytes());
    Expect(snap_a->SerializeCompact(ser_a) == ser_a.size(),
           "serialize (a) size");

    // (b) one pass over [0, 3000) with the checkpoint armed at 2997.
    exec_b->Reset();
    exec_b->ArmPromptCheckpoint(kCut);
    const Token ret_b = exec_b->ForwardPromptBatch(prompt, 0, true);
    const std::vector<float> last_b(exec_b->CopyLastLogits().begin(),
                                    exec_b->CopyLastLogits().end());
    Expect(last_b.size() == vocab, "logits (b last) size");
    Expect(ret_b == static_cast<Token>(Argmax(last_b)),
           "last-row argmax (b) mismatch");
    auto snap_b = exec_b->SavePromptCheckpoint();
    Expect(snap_b != nullptr, "snapshot (b) is null");
    Expect(snap_b->ValidContext() == kCut, "snapshot (b) valid context");
    const std::vector<float> logits_b = exec_b->TakePromptCheckpointLogits();
    Expect(logits_b.size() == vocab, "logits (b) size");
    const Token frontier_b = exec_b->PromptCheckpointFrontier();
    std::vector<std::uint8_t> ser_b(snap_b->CompactPayloadBytes());
    Expect(snap_b->SerializeCompact(ser_b) == ser_b.size(),
           "serialize (b) size");
    exec_b->DisarmPromptCheckpoint();

    const bool conv_equal = ByteEqualBytes(ser_a, ser_b);
    std::cout << "snapshot bytes=" << ser_a.size() << "/" << ser_b.size()
              << " equal=" << (conv_equal ? "y" : "n");
    if (!conv_equal) {
      std::cout << " first_diff=" << FirstDiffBytes(ser_a, ser_b);
    }
    std::cout << "\n";
    const bool logits_equal = ByteEqual(logits_a, logits_b);
    std::cout << "checkpoint logits equal=" << (logits_equal ? "y" : "n");
    if (!logits_equal) {
      std::cout << " first_diff=" << FirstDiff(logits_a, logits_b);
    }
    std::cout << " frontier_a=" << ret_a << " frontier_b=" << frontier_b
              << " argmax_b=" << Argmax(logits_b) << "\n";
    const bool frontier_equal =
        ret_a == frontier_b && frontier_b == Argmax(logits_b);

    // Continue each snapshot with the last 3 tokens.
    std::vector<float> cont_a;
    std::vector<Token> toks_a;
    exec_a->RestoreSnapshot(*snap_a);
    for (std::size_t i = 0; i < tail.size(); ++i) {
      toks_a.push_back(exec_a->ForwardToken(
          tail[i], kCut + static_cast<std::uint32_t>(i), true));
    }
    cont_a.assign(exec_a->CopyLastLogits().begin(),
                  exec_a->CopyLastLogits().end());
    std::vector<float> cont_b;
    std::vector<Token> toks_b;
    exec_b->RestoreSnapshot(*snap_b);
    for (std::size_t i = 0; i < tail.size(); ++i) {
      toks_b.push_back(exec_b->ForwardToken(
          tail[i], kCut + static_cast<std::uint32_t>(i), true));
    }
    cont_b.assign(exec_b->CopyLastLogits().begin(),
                  exec_b->CopyLastLogits().end());
    const bool cont_equal = ByteEqual(cont_a, cont_b);
    std::cout << "continued logits equal=" << (cont_equal ? "y" : "n");
    if (!cont_equal) {
      std::cout << " first_diff=" << FirstDiff(cont_a, cont_b);
    }
    std::cout << " tokens_a=" << toks_a[0] << "," << toks_a[1] << ","
              << toks_a[2] << " tokens_b=" << toks_b[0] << "," << toks_b[1]
              << "," << toks_b[2] << "\n";
    const bool toks_equal = toks_a == toks_b;

    // Behind a step of 512 tokens that ended without a snapshot or a token.
    const std::span<const Token> first(prompt.data(), kStep);
    exec_a->Reset();
    (void)exec_a->ForwardPromptBatch(first, 0, false);
    (void)exec_a->ForwardPromptBatch(head.subspan(kStep), kStep, true);
    const auto step_a = exec_a->SaveSnapshot(kCut);
    exec_b->Reset();
    (void)exec_b->ForwardPromptBatch(first, 0, false);
    exec_b->ArmPromptCheckpoint(kCut);
    (void)exec_b->ForwardPromptBatch(
        std::span<const Token>(prompt).subspan(kStep), kStep, true);
    const auto step_b = exec_b->SavePromptCheckpoint();
    const std::vector<float> step_logits = exec_b->TakePromptCheckpointLogits();
    exec_b->DisarmPromptCheckpoint();
    Expect(step_a != nullptr && step_b != nullptr, "snapshot behind a step");
    std::vector<std::uint8_t> bytes_a(step_a->CompactPayloadBytes());
    std::vector<std::uint8_t> bytes_b(step_b->CompactPayloadBytes());
    Expect(step_a->SerializeCompact(bytes_a) == bytes_a.size() &&
               step_b->SerializeCompact(bytes_b) == bytes_b.size(),
           "serialize behind a step");
    const bool step_equal = ByteEqualBytes(bytes_a, bytes_b) &&
                            ByteEqual(exec_a->CopyLastLogits(), step_logits);
    std::cout << "behind a step of " << kStep
              << " tokens: snapshot and logits equal="
              << (step_equal ? "y" : "n") << "\n";

    const bool ok = conv_equal && logits_equal && frontier_equal &&
                    cont_equal && toks_equal && step_equal;
    std::cout << (ok ? "LFM2_INPASS_CHECKPOINT PASS\n"
                     : "LFM2_INPASS_CHECKPOINT FAIL\n");
    if (!ok) {
      throw std::runtime_error("lfm2 in-pass checkpoint differs");
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "lfm2_inpass_checkpoint_test: " << e.what() << '\n';
    return 1;
  }
}
