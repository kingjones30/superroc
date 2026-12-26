// Several sessions drafting together propose what each proposes alone:
// QwenMtpGpuDraftBackend::ProposeBatch against Propose / ProposeSampled on
// twin sessions with the same prompt, over four rounds with accepted, partly
// accepted and gated drafts. Also that a step without logits leaves the KV row
// of a full step, and that a refused draft's row is kept.
//
// MTP_BATCH_GGUF names a model file with its own MTP block (default: the coder
// file kat_moe_ffn_test reads); MTP_BATCH_SIDECAR names a separate MTP file for
// it. Exit 77 = file not there.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen/hip/mtp/detail/batch_scratch.hpp"

namespace {

using superroc::hip::QwenGpuModel;
using superroc::hip::QwenMtpGpuDraftBackend;
using superroc::hip::QwenMtpGpuModel;
using superroc::speculative::DraftProposal;
using superroc::speculative::DraftProposalRequest;
using superroc::tokenization::TokenId;

constexpr int kSkipped = 77;
constexpr std::uint32_t kDepth = 4;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

/// One session's prompt, settings and committed state.
struct Case {
  std::vector<TokenId> sequence;
  std::vector<float> prompt_hidden;
  std::uint32_t max_tokens{0};
  float temperature{0.0F};
  std::uint64_t alone_rng{0};
  std::uint64_t together_rng{0};
  std::unique_ptr<QwenMtpGpuDraftBackend> alone;
  std::unique_ptr<QwenMtpGpuDraftBackend> together;
};

/// Repeatable feature rows with the spread of real ones; no two rows alike.
std::vector<float> FeatureRows(std::size_t rows, std::size_t hidden,
                               std::uint32_t seed) {
  std::vector<float> values(rows * hidden);
  std::uint32_t state = seed * 2654435761U + 1U;
  for (auto& value : values) {
    state = state * 1664525U + 1013904223U;
    value = (static_cast<float>(state >> 8U) / 8388608.0F - 1.0F) * 2.0F;
  }
  return values;
}

void ExpectSame(const DraftProposal& alone, const DraftProposal& together,
                const std::string& where) {
  Expect(alone.start_pos == together.start_pos, where + ": start");
  Expect(alone.tokens == together.tokens, where + ": tokens");
  Expect(alone.candidates_per_token == together.candidates_per_token,
         where + ": row width");
  Expect(alone.candidate_ids == together.candidate_ids, where + ": row ids");
  Expect(alone.candidate_probabilities == together.candidate_probabilities,
         where + ": row probabilities");
}

/// A step that only fills the draft KV leaves the row a full step leaves.
void TestKvOnlyStep(const std::shared_ptr<const QwenMtpGpuModel>& model) {
  std::string error;
  const std::size_t hidden = model->GetConfig().hidden_size;
  const auto features = FeatureRows(3, hidden, 77);
  const auto row = [&](std::size_t index) {
    return std::span<const float>(features).subspan(index * hidden, hidden);
  };
  std::vector<std::vector<float>> last_hidden;
  std::vector<float> probabilities;
  std::vector<TokenId> tokens;
  for (const bool full : {true, false}) {
    auto executor =
        superroc::hip::QwenMtpGpuExecutor::Create(model, 16, &error);
    Expect(executor != nullptr, error);
    executor->SetDraftProbability(true);
    (void)executor->ForwardTargetHidden(501, row(0), 0, full);
    (void)executor->ForwardTargetHidden(9001, row(1), 1, full);
    tokens.push_back(executor->ForwardTargetHidden(77, row(2), 2, true));
    probabilities.push_back(executor->LastTop1Probability());
    const auto last = executor->CopyLastHidden();
    last_hidden.emplace_back(last.begin(), last.end());
  }
  Expect(tokens[0] == tokens[1], "kv-only step: token");
  Expect(probabilities[0] == probabilities[1] && probabilities[0] > 0.0F,
         "kv-only step: probability");
  Expect(last_hidden[0] == last_hidden[1], "kv-only step: hidden row");
}

/// A session whose draft was refused at its first token keeps that step's KV
/// row: after the target's plain step it drafts as one that never tried.
void TestRefusedDraftKeepsRow(
    const std::shared_ptr<const QwenMtpGpuModel>& model) {
  std::string error;
  const std::size_t hidden = model->GetConfig().hidden_size;
  const auto prompt_hidden = FeatureRows(3, hidden, 5);
  const auto step_hidden = FeatureRows(1, hidden, 6);
  const std::vector<TokenId> prompt{11, 222, 3333};
  std::vector<std::vector<TokenId>> drafts;
  for (const bool tried : {true, false}) {
    auto backend = QwenMtpGpuDraftBackend::Create(
        model, {.max_context = 64, .max_draft_tokens = kDepth}, &error);
    Expect(backend != nullptr, error);
    Expect(backend->PrimeTargetContext({.prompt_tokens = prompt,
                                        .prompt_hidden_states = prompt_hidden,
                                        .hidden_size = hidden,
                                        .first_token = 44}),
           backend->GetLastError());
    std::vector<TokenId> sequence(prompt);
    sequence.push_back(44);
    if (tried) {
      Expect(setenv("SUPERROC_MTP_PMIN", "1", 1) == 0, "gate setting");
      Expect(backend->Propose(sequence, 3, kDepth).tokens.empty(),
             "a gate of one refuses the draft");
      Expect(backend->DraftPosition() == 3, "a refused draft is rewound");
    }
    Expect(setenv("SUPERROC_MTP_PMIN", "0", 1) == 0, "gate setting");
    const std::vector<TokenId> committed{44};
    Expect(backend->AppendTargetContext({.prompt_tokens = committed,
                                         .prompt_hidden_states = step_hidden,
                                         .hidden_size = hidden,
                                         .first_token = 55},
                                        3),
           "append after a plain step");
    Expect(backend->DraftPosition() == 4, "the plain step is in the draft");
    sequence.push_back(55);
    drafts.push_back(backend->Propose(sequence, 4, kDepth).tokens);
    Expect(drafts.back().size() == kDepth, "full draft without a gate");
  }
  Expect(drafts[0] == drafts[1], "a refused draft changed the next one");
}

int Run() {
  const char* path_env = std::getenv("MTP_BATCH_GGUF");
  const char* home = std::getenv("HOME");
  const std::string path =
      path_env != nullptr
          ? path_env
          : std::string(home != nullptr ? home : ".") +
                "/models/swap/kat-coder/"
                "KAT-Coder-V2.5-Dev-Q4_0_ROCMFP4_STRIX-MTP.gguf";
  if (!std::ifstream(path, std::ios::binary).good()) {
    std::cout << "SKIP no model file at " << path << "\n";
    return kSkipped;
  }
  // Twelve sessions, a scratch set each, as a server sizes them at load.
  // Warm, as a server is: an output head in a 4-bit layout takes the kernel
  // that reads it once for several rows only then.
  (void)superroc_fp4_slot_sets_configure(16);
  std::string error;
  std::shared_ptr<const superroc::core::GgufReader> reader(
      superroc::core::GgufReader::OpenFile(path, &error));
  Expect(reader != nullptr, error);
  const auto target = QwenGpuModel::CreateFromGguf(reader, &error);
  Expect(target != nullptr, error);
  std::shared_ptr<const QwenMtpGpuModel> model;
  if (const char* sidecar = std::getenv("MTP_BATCH_SIDECAR")) {
    std::shared_ptr<const superroc::core::GgufReader> mtp_reader(
        superroc::core::GgufReader::OpenFile(sidecar, &error));
    Expect(mtp_reader != nullptr, error);
    model = QwenMtpGpuModel::Create(mtp_reader, target, &error);
  } else {
    model = QwenMtpGpuModel::CreateFromEmbedded(target, &error);
  }
  Expect(model != nullptr, error);
  const std::size_t hidden = model->GetConfig().hidden_size;
  (void)superroc::hip::WarmupRocmFp4Slots((hidden + 31) / 32 * 32, nullptr);
  TestKvOnlyStep(model);
  TestRefusedDraftKeepsRow(model);

  std::vector<Case> cases(6);
  for (std::size_t c = 0; c < cases.size(); ++c) {
    auto& item = cases[c];
    const std::size_t length = 2 + 3 * c;
    for (std::size_t i = 0; i < length; ++i) {
      item.sequence.push_back(static_cast<TokenId>(100 + 977 * c + 31 * i));
    }
    item.prompt_hidden =
        FeatureRows(length, hidden, static_cast<std::uint32_t>(c + 1));
    // One session wants no draft and one a single token.
    item.max_tokens = c == 1 ? 1 : c == 4 ? 0 : kDepth;
    item.temperature = c == 3 ? 0.8F : 0.0F;
    item.alone_rng = item.together_rng = 0x1234567890ULL + c;
    for (auto* backend : {&item.alone, &item.together}) {
      *backend = QwenMtpGpuDraftBackend::Create(
          model, {.max_context = 128, .max_draft_tokens = kDepth}, &error);
      Expect(*backend != nullptr, error);
      Expect((*backend)->PrimeTargetContext({
                 .prompt_tokens = item.sequence,
                 .prompt_hidden_states = item.prompt_hidden,
                 .hidden_size = hidden,
                 .first_token = 42,
             }),
             (*backend)->GetLastError());
    }
    item.sequence.push_back(static_cast<TokenId>(42 + c));
  }

  std::size_t drafted = 0;
  std::size_t gated = 0;
  for (const char* p_min : {"0", "0.02", "0.2", "0"}) {
    Expect(setenv("SUPERROC_MTP_PMIN", p_min, 1) == 0, "gate setting");
    const std::string round = std::string("gate ") + p_min;
    std::vector<DraftProposal> alone;
    std::vector<DraftProposalRequest> requests;
    for (auto& item : cases) {
      const auto position =
          static_cast<std::uint32_t>(item.sequence.size() - 1);
      alone.push_back(
          item.temperature > 0.0F
              ? item.alone->ProposeSampled(item.sequence, position,
                                           item.max_tokens, item.temperature,
                                           &item.alone_rng)
              : item.alone->Propose(item.sequence, position, item.max_tokens));
      requests.push_back(
          {item.together.get(), item.sequence, position, item.max_tokens,
           item.temperature,
           item.temperature > 0.0F ? &item.together_rng : nullptr});
    }
    const auto together = cases.front().together->ProposeBatch(requests);
    Expect(together.size() == cases.size(), round + ": proposal count");
    for (std::size_t c = 0; c < cases.size(); ++c) {
      auto& item = cases[c];
      const std::string where = round + " session " + std::to_string(c);
      ExpectSame(alone[c], together[c], where);
      Expect(item.alone_rng == item.together_rng, where + ": random draws");
      Expect(item.alone->DraftPosition() == item.together->DraftPosition(),
             where + ": draft position");
      const auto& tokens = alone[c].tokens;
      drafted += tokens.size();
      gated += item.temperature == 0.0F && tokens.size() < item.max_tokens;
      // The target keeps none, some or all of the draft.
      const std::size_t kept = tokens.size() * (c % 3) / 2;
      const auto features = FeatureRows(
          kept + 1, hidden, static_cast<std::uint32_t>(97 * c + drafted));
      const auto next = static_cast<TokenId>(7 + 13 * c + drafted);
      if (tokens.empty()) {
        const std::vector<TokenId> committed{item.sequence.back()};
        const auto position =
            static_cast<std::uint32_t>(item.sequence.size() - 1);
        for (auto* backend : {item.alone.get(), item.together.get()}) {
          Expect(backend->AppendTargetContext({.prompt_tokens = committed,
                                               .prompt_hidden_states = features,
                                               .hidden_size = hidden,
                                               .first_token = next},
                                              position),
                 where + ": append");
        }
      } else {
        for (auto* backend : {item.alone.get(), item.together.get()}) {
          for (std::size_t row = 0; row <= kept; ++row) {
            backend->UpdateTargetHidden(
                std::span<const float>(features).subspan(row * hidden, hidden));
          }
          backend->AcceptFeedback(std::span<const TokenId>(tokens).first(kept),
                                  next);
        }
      }
      item.sequence.insert(item.sequence.end(), tokens.begin(),
                           tokens.begin() + static_cast<std::ptrdiff_t>(kept));
      item.sequence.push_back(next);
    }
    std::cout << round << ": " << cases.size() << " sessions agree\n";
  }
  Expect(drafted > 20, "the rounds drafted too little to compare");
  Expect(gated > 0, "no draft met the gate");
  // Drafting one session after the other gives the same tokens, so the tokens
  // alone would not show that the shared steps stopped happening.
  const auto shared = model->BatchScratch()->shared_steps;
  const char* off = std::getenv("SUPERROC_MTP_BATCH_DRAFT");
  Expect(off != nullptr && off[0] == '0' ? shared == 0 : shared >= 4,
         "the sessions did not take their draft steps together");

  // A repeated session is refused, not drafted twice.
  const DraftProposalRequest twice{
      cases[0].together.get(), cases[0].sequence, 0, 1, 0.0F, nullptr};
  const std::vector<DraftProposalRequest> repeated{twice, twice};
  bool refused = false;
  try {
    (void)cases[0].together->ProposeBatch(repeated);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Expect(refused, "a repeated session must be refused");
  std::cout << "MTP_BATCH PASS drafted=" << drafted << " gated=" << gated
            << "\n";
  return 0;
}

}  // namespace

int main() {
  try {
    return Run();
  } catch (const std::exception& exception) {
    std::cerr << "FAIL " << exception.what() << "\n";
    return 1;
  }
}
