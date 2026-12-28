#include "src/cli/logits/executor_rows.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/cli/logits/pass.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"

namespace superroc::cli::logits {
namespace {

using hip::QwenGpuExecutor;
using tokenization::TokenId;

std::vector<TokenId> ToTokens(std::span<const std::int32_t> ids) {
  std::vector<TokenId> out(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    out[i] = static_cast<TokenId>(ids[i]);
  }
  return out;
}

std::size_t UnpaddedVocab(const QwenGpuExecutor& executor) {
  const auto& config = executor.GetConfig();
  if (config.vocab_size_unpadded != 0) {
    return config.vocab_size_unpadded;
  }
  return config.vocab_size;
}

hip::QwenExecutionPolicy PolicyFor(FamilyRows family) {
  auto policy = hip::QwenExecutionPolicy::Production();
  if (family == FamilyRows::kGlimmer || family == FamilyRows::kFlint) {
    policy.kv_cache_storage = hip::QwenKvCacheStorage::kFp32;
    policy.fuse_qk_norm_rope_kv = false;
    policy.glimmer_fp16_kv = true;
  } else if (family == FamilyRows::kLfm2) {
    policy.kv_cache_storage = hip::Lfm2KvCacheStorage();
    policy.fuse_qk_norm_rope_kv = false;
  }
  return policy;
}

class ExecutorRows final : public RowSource {
public:
  ExecutorRows(std::unique_ptr<QwenGpuExecutor> executor, FamilyRows family)
      : executor_(std::move(executor)), family_(family) {}

  std::size_t vocab() const override { return UnpaddedVocab(*executor_); }

  bool Run(std::span<const std::int32_t> ids, bool reply_path,
           const RowSink& sink, std::string* error) override {
    executor_->Reset();
    if (ids.empty()) {
      return true;
    }
    const auto tokens = ToTokens(ids);
    if (reply_path) {
      return Reply(tokens, sink, error);
    }
    return Prompt(tokens, sink, error);
  }

private:
  bool EmitLast(const RowSink& sink, std::string* error) {
    std::vector<float> owned;
    std::span<const float> logits;
    if (family_ == FamilyRows::kInkling2) {
      owned = executor_->CopyInkling2Logits();
      logits = owned;
    } else {
      logits = executor_->CopyLastLogits();
    }
    if (logits.size() < vocab()) {
      *error = "short logit row";
      return false;
    }
    return sink(logits.first(vocab()));
  }

  bool Materialize(std::size_t row, const RowSink& sink, std::string* error) {
    if (family_ == FamilyRows::kGlimmer) {
      executor_->MaterializeGlimmerRowLogits(row);
    } else if (family_ == FamilyRows::kFlint) {
      executor_->MaterializeFlintRowLogits(row);
    } else if (family_ == FamilyRows::kLfm2) {
      executor_->MaterializeLfm2RowLogits(row);
    } else {
      *error = "this family has no prompt row materialize";
      return false;
    }
    return EmitLast(sink, error);
  }

  bool Prompt(std::span<const TokenId> ids, const RowSink& sink,
              std::string* error) {
    if (family_ == FamilyRows::kInkling2) {
      return InklingPrompt(ids, sink, error);
    }
    const std::size_t widest = executor_->GetPromptPassRows();
    const std::size_t longest = executor_->GetMaxPromptBatch();
    const std::size_t min_rows =
        family_ == FamilyRows::kLfm2
            ? hip::Lfm2PromptMinRows(executor_->GetModel().GetWeights())
            : hip::MoeF16PromptMinRows(executor_->GetModel().GetWeights());
    for (std::size_t at = 0; at < ids.size();) {
      const std::size_t n =
          PassRows(ids.size() - at, widest, min_rows, longest);
      (void)executor_->ForwardPromptBatch(
          ids.subspan(at, n), static_cast<std::uint32_t>(at), false);
      for (std::size_t r = 0; r < n; ++r) {
        if (!Materialize(r, sink, error)) {
          return false;
        }
      }
      at += n;
    }
    return true;
  }

  bool InklingPrompt(std::span<const TokenId> ids, const RowSink& sink,
                     std::string* error) {
    const std::size_t widest = executor_->GetPromptPassRows();
    const std::size_t vocab = this->vocab();
    for (std::size_t at = 0; at < ids.size();) {
      const std::size_t n = std::min(widest, ids.size() - at);
      const std::vector<float> all = executor_->ForwardInkling2PromptAllLogits(
          ids.subspan(at, n), static_cast<std::uint32_t>(at));
      if (n == 0 || all.size() < n * vocab || all.size() % n != 0) {
        *error = "the prompt pass returned no logit rows";
        return false;
      }
      const std::size_t stride = all.size() / n;
      for (std::size_t r = 0; r < n; ++r) {
        if (!sink(std::span<const float>(all).subspan(r * stride, vocab))) {
          return false;
        }
      }
      at += n;
    }
    return true;
  }

  bool Reply(std::span<const TokenId> ids, const RowSink& sink,
             std::string* error) {
    (void)executor_->ForwardPromptBatch(ids.first(1), 0, true);
    if (!EmitLast(sink, error)) {
      return false;
    }
    for (std::size_t i = 1; i < ids.size(); ++i) {
      (void)executor_->ForwardToken(ids[i], static_cast<std::uint32_t>(i),
                                    true);
      if (!EmitLast(sink, error)) {
        return false;
      }
    }
    return true;
  }

  std::unique_ptr<QwenGpuExecutor> executor_;
  FamilyRows family_;
};

}  // namespace

std::unique_ptr<RowSource> OpenExecutorRows(const std::string& model,
                                            std::uint32_t context,
                                            FamilyRows family,
                                            std::string* error) {
  auto owner = core::GgufReader::OpenFile(model, error);
  if (owner == nullptr) {
    return nullptr;
  }
  auto executor = QwenGpuExecutor::CreateFromGguf(
      std::shared_ptr<const core::GgufReader>(std::move(owner)), error, context,
      PolicyFor(family));
  if (executor == nullptr) {
    return nullptr;
  }
  return std::make_unique<ExecutorRows>(std::move(executor), family);
}

}  // namespace superroc::cli::logits
