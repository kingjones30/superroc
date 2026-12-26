#include "src/models/qwen/hip/mtp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/mtp_reference.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

constexpr int kSkipped = 77;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

/// Agreement of the GPU draft pass with the CPU reference.
struct Bounds {
  double rmse;
  double cosine;
  float max_abs;
  float logit;
};
/// The draft reads the block at the file's precision.
constexpr Bounds kFilePrecision{0.15, 0.999, 1.0F, 2.0F};
/// The draft reads a Q4_0 re-encoding of the block. Measured on the Q6_K
/// block of Qwen3.8-27B-UD-Q4_K_XL: RMSE 0.42, cosine 0.982, max abs 2.1,
/// logit 0.64.
constexpr Bounds kReencoded{0.85, 0.96, 4.5F, 2.0F};

std::vector<float> MakeTargetHidden(std::size_t size) {
  std::vector<float> hidden(size);
  for (std::size_t index = 0; index < hidden.size(); ++index) {
    const auto centered = static_cast<int>(index % 257U) - 128;
    hidden[index] = static_cast<float>(centered) / 256.0F;
  }
  return hidden;
}

struct Comparison {
  double rmse{0.0};
  double cosine{0.0};
  float max_abs{0.0F};
};

Comparison Compare(std::span<const float> actual,
                   std::span<const float> expected) {
  Expect(actual.size() == expected.size(), "comparison size mismatch");
  double squared_error = 0.0;
  double actual_squared = 0.0;
  double expected_squared = 0.0;
  double dot = 0.0;
  float max_abs = 0.0F;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    const double lhs = actual[index];
    const double rhs = expected[index];
    const double difference = lhs - rhs;
    squared_error += difference * difference;
    actual_squared += lhs * lhs;
    expected_squared += rhs * rhs;
    dot += lhs * rhs;
    max_abs = std::max(max_abs, static_cast<float>(std::abs(difference)));
  }
  const double count = static_cast<double>(actual.size());
  return {
      .rmse = std::sqrt(squared_error / count),
      .cosine = dot / std::sqrt(actual_squared * expected_squared),
      .max_abs = max_abs,
  };
}

}  // namespace

int main(int argc, const char* const* argv) {
  try {
    const char* base_path =
        argc > 1 ? argv[1] : ::superroc::core::GetEnv("SUPERROC_QWEN27B_MODEL");
    const char* draft_path =
        argc > 2 ? argv[2]
                 : ::superroc::core::GetEnv("SUPERROC_QWEN27B_MTP_MODEL");
    if (base_path == nullptr || draft_path == nullptr) {
      std::cout << "qwen_mtp_gpu_test: skipped "
                   "(pass base and MTP GGUF paths)\n";
      return kSkipped;
    }

    std::string error;
    auto base_owner = superroc::core::GgufReader::OpenFile(base_path, &error);
    Expect(base_owner != nullptr, error);
    auto mtp_owner = superroc::core::GgufReader::OpenFile(draft_path, &error);
    Expect(mtp_owner != nullptr, error);
    std::shared_ptr<const superroc::core::GgufReader> base_reader(
        std::move(base_owner));
    std::shared_ptr<const superroc::core::GgufReader> mtp_reader(
        std::move(mtp_owner));

    auto reference =
        superroc::speculative::QwenMtpReference::CreateWithTiedWeights(
            mtp_reader, base_reader, 8, &error);
    Expect(reference != nullptr, error);
    for (const superroc::core::GgufTensorInfo& tensor :
         mtp_reader->GetTensors()) {
      const auto type = tensor.type;
      if (type != superroc::core::GgmlType::kF32 &&
          !superroc::quant::IsSupported(type)) {
        std::cout << "qwen_mtp_gpu_test: skipped, the CPU reference cannot "
                     "read "
                  << superroc::core::ToString(type) << " (" << tensor.name
                  << ")\n";
        return kSkipped;
      }
    }
    auto target_model =
        superroc::hip::QwenGpuModel::CreateFromGguf(base_reader, &error);
    Expect(target_model != nullptr, error);

    const auto pack_start = std::chrono::steady_clock::now();
    auto mtp_model = superroc::hip::QwenMtpGpuModel::Create(
        mtp_reader, target_model, &error);
    Expect(mtp_model != nullptr, error);
    auto executor =
        superroc::hip::QwenMtpGpuExecutor::Create(mtp_model, 8, &error);
    Expect(executor != nullptr, error);
    const double setup_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      pack_start)
            .count();

    const auto target_hidden =
        MakeTargetHidden(reference->GetWeights().config.hidden_size);
    const auto reference_hidden =
        reference->ForwardHidden(17, target_hidden, 0);
    Expect(!reference_hidden.empty(), "reference position zero");
    const std::vector<float> reference_copy(reference_hidden.begin(),
                                            reference_hidden.end());

    const auto token =
        executor->ForwardTargetHidden(17, target_hidden, 0, true);
    const auto gpu_hidden = executor->CopyLastHidden();
    const auto hidden_comparison = Compare(gpu_hidden, reference_copy);
    // The reference reads the MTP block at the file's own precision. So does
    // the draft when SUPERROC_MTP_DRAFT_Q4=0; by default a block that is not
    // already in a packed 4/8-bit type is re-encoded to Q4_0 for the draft,
    // and the pass is then compared within the error of that encoding.
    const char* const draft_q4 =
        ::superroc::core::GetEnv("SUPERROC_MTP_DRAFT_Q4");
    const bool file_precision = draft_q4 != nullptr && draft_q4[0] == '0';
    const Bounds bounds = file_precision ? kFilePrecision : kReencoded;
    const auto measured = [&] {
      return " (rmse " + std::to_string(hidden_comparison.rmse) + ", cosine " +
             std::to_string(hidden_comparison.cosine) + ", max abs " +
             std::to_string(hidden_comparison.max_abs) + ", " +
             (file_precision ? "file precision" : "default draft encoding") +
             ")";
    };
    Expect(std::isfinite(hidden_comparison.rmse), "hidden RMSE is finite");
    Expect(hidden_comparison.rmse < bounds.rmse, "hidden RMSE" + measured());
    Expect(hidden_comparison.cosine > bounds.cosine,
           "hidden cosine" + measured());
    Expect(hidden_comparison.max_abs < bounds.max_abs,
           "hidden max absolute error" + measured());

    const auto logits = executor->CopyLastLogits();
    constexpr std::array<std::uint32_t, 6> kSelectedTokens{0,  1,   17,
                                                           42, 198, 248319};
    float max_logit_error = 0.0F;
    for (const auto selected : kSelectedTokens) {
      const float expected = reference->ComputeLogit(selected);
      max_logit_error = std::max(max_logit_error,
                                 OrInf(std::abs(logits[selected] - expected)));
    }
    Expect(max_logit_error < bounds.logit,
           "selected logit error " + std::to_string(max_logit_error));

    const std::vector<float> first_gpu_hidden(gpu_hidden.begin(),
                                              gpu_hidden.end());
    executor->Reset();
    const auto repeated_token =
        executor->ForwardTargetHidden(17, target_hidden, 0, true);
    const auto repeated_hidden = executor->CopyLastHidden();
    const auto repeat_comparison = Compare(repeated_hidden, first_gpu_hidden);
    Expect(repeated_token == token, "reset token determinism");
    Expect(repeat_comparison.rmse == 0.0, "reset hidden determinism");

    superroc::hip::QwenMtpGpuDraftConfig draft_config{
        .max_context = 8,
        .max_draft_tokens = 2,
    };
    auto draft_backend = superroc::hip::QwenMtpGpuDraftBackend::Create(
        mtp_model, draft_config, &error);
    Expect(draft_backend != nullptr, error);
    const std::array<superroc::tokenization::TokenId, 2> prompt_tokens{5, 17};
    std::vector<float> prompt_hidden(target_hidden.size() * 2);
    std::ranges::copy(target_hidden, prompt_hidden.begin());
    for (std::size_t index = 0; index < target_hidden.size(); ++index) {
      prompt_hidden[target_hidden.size() + index] =
          target_hidden[index] * 0.75F;
    }
    const superroc::speculative::DraftTargetContext draft_context{
        .prompt_tokens = prompt_tokens,
        .prompt_hidden_states = prompt_hidden,
        .hidden_size = target_hidden.size(),
        .first_token = token,
    };
    Expect(draft_backend->PrimeTargetContext(draft_context),
           draft_backend->GetLastError());

    std::vector<superroc::tokenization::TokenId> sequence{
        prompt_tokens[0], prompt_tokens[1], token};
    const auto first_proposal = draft_backend->Propose(sequence, 2, 2);
    Expect(first_proposal.tokens.size() == 2, "first GPU MTP proposal size");
    // Verification publishes committed target rows before feedback. Rebuilding
    // from a fresh teacher-forced prefix must produce the same next proposal.
    std::vector<float> committed_hidden(target_hidden);
    std::vector<float> anchor_hidden(target_hidden);
    for (auto& value : anchor_hidden)
      value *= -2.0F;
    for (auto& value : committed_hidden)
      value *= 0.5F;
    draft_backend->UpdateTargetHidden(anchor_hidden);
    draft_backend->UpdateTargetHidden(committed_hidden);
    draft_backend->AcceptFeedback(
        std::span<const superroc::tokenization::TokenId>(
            first_proposal.tokens.data(), 1),
        42);
    sequence.push_back(first_proposal.tokens.front());
    const auto committed_sequence = sequence;
    sequence.push_back(42);
    const auto second_proposal = draft_backend->Propose(sequence, 4, 2);
    auto teacher_forced = superroc::hip::QwenMtpGpuDraftBackend::Create(
        mtp_model, draft_config, &error);
    Expect(teacher_forced != nullptr, error);
    std::vector<float> committed_features(prompt_hidden);
    committed_features.insert(committed_features.end(), anchor_hidden.begin(),
                              anchor_hidden.end());
    committed_features.insert(committed_features.end(),
                              committed_hidden.begin(), committed_hidden.end());
    Expect(teacher_forced->PrimeTargetContext({
               .prompt_tokens = committed_sequence,
               .prompt_hidden_states = committed_features,
               .hidden_size = target_hidden.size(),
               .first_token = 42,
           }),
           "teacher-forced MTP replay");
    const auto expected_proposal = teacher_forced->Propose(sequence, 4, 2);
    Expect(
        second_proposal.tokens == expected_proposal.tokens,
        "feedback replay must match teacher-forced committed target features");
    draft_backend->Reset();

    std::cout << "qwen_mtp_gpu_test: token=" << token
              << " packed_bytes=" << mtp_model->GetPackedWeightBytes()
              << " pack_seconds=" << mtp_model->GetPackTimeSeconds()
              << " setup_seconds=" << setup_seconds
              << " hidden_rmse=" << hidden_comparison.rmse
              << " hidden_cosine=" << hidden_comparison.cosine
              << " hidden_max_abs=" << hidden_comparison.max_abs
              << " selected_logit_max_abs=" << max_logit_error
              << " draft_block="
              << (file_precision ? "file-precision" : "default") << '\n';
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "qwen_mtp_gpu_test failed: " << exception.what() << '\n';
    return 1;
  }
}
