#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/cli/logits/pass.hpp"
#include "src/cli/logits/rows.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"

namespace superroc::cli {
namespace {

void Hip(hipError_t rc, const char* what, std::string* error) {
  if (rc != hipSuccess) {
    *error = std::string(what) + ": " + hipGetErrorString(rc);
  }
}

// Same head as the prompt tool: output norm, then the output matrix.
class PromptHead {
public:
  static constexpr std::size_t kRows = 64;

  PromptHead(hip::QwenGpuExecutor& executor, std::size_t window,
             std::string* error)
      : executor_(executor),
        hidden_(executor.GetModel().GetWeights().config.hidden_size),
        vocab_(executor.GetModel().GetWeights().config.vocab_size) {
    Hip(hipMalloc(&d_hidden_, window * hidden_ * sizeof(float)), "hidden rows",
        error);
    Hip(hipMalloc(&d_normed_, kRows * hidden_ * sizeof(float)), "normed rows",
        error);
    Hip(hipMalloc(&d_logits_, kRows * vocab_ * sizeof(float)), "logit rows",
        error);
    host_.resize(kRows * vocab_);
  }
  PromptHead(const PromptHead&) = delete;
  PromptHead& operator=(const PromptHead&) = delete;
  ~PromptHead() {
    (void)hipFree(d_hidden_);
    (void)hipFree(d_normed_);
    (void)hipFree(d_logits_);
  }

  bool Load(std::span<const float> rows, std::string* error) {
    Hip(hipMemcpy(d_hidden_, rows.data(), rows.size_bytes(),
                  hipMemcpyHostToDevice),
        "copy hidden rows", error);
    return error->empty();
  }

  std::span<const float> Logits(std::size_t first, std::size_t count,
                                std::string* error) {
    const auto& weights = executor_.GetModel().GetWeights();
    hipStream_t stream = executor_.ArenaStream();
    for (std::size_t r = 0; r < count; ++r) {
      hip::LaunchRMSNorm(d_hidden_ + ((first + r) * hidden_),
                         static_cast<const float*>(weights.output_norm.data),
                         d_normed_ + (r * hidden_), hidden_, 1e-6F, stream);
    }
    if (count == 1) {
      hip::LaunchGEMV(weights.output.data, weights.output.type, d_normed_,
                      d_logits_, vocab_, hidden_, stream);
    } else {
      for (std::size_t r = 0; r < count; r += 8) {
        hip::LaunchSharedRowsGEMV(
            weights.output.data, weights.output.type, d_normed_ + (r * hidden_),
            d_logits_ + (r * vocab_), std::min<std::size_t>(8, count - r),
            vocab_, hidden_, stream);
      }
    }
    Hip(hipMemcpyAsync(host_.data(), d_logits_, count * vocab_ * sizeof(float),
                       hipMemcpyDeviceToHost, stream),
        "copy logits", error);
    Hip(hipStreamSynchronize(stream), "logits", error);
    return {host_.data(), count * vocab_};
  }

  std::size_t vocab() const { return vocab_; }

private:
  hip::QwenGpuExecutor& executor_;
  std::size_t hidden_;
  std::size_t vocab_;
  float* d_hidden_ = nullptr;
  float* d_normed_ = nullptr;
  float* d_logits_ = nullptr;
  std::vector<float> host_;
};

class Qwen35Rows final : public RowSource {
public:
  Qwen35Rows(std::unique_ptr<hip::QwenGpuExecutor> executor,
             std::unique_ptr<PromptHead> head)
      : executor_(std::move(executor)), head_(std::move(head)) {}

  std::size_t vocab() const override { return head_->vocab(); }

  bool Run(std::span<const std::int32_t> ids, bool reply_path,
           const RowSink& sink, std::string* error) override {
    executor_->Reset();
    if (ids.empty()) {
      return true;
    }
    std::vector<tokenization::TokenId> tokens(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
      tokens[i] = static_cast<tokenization::TokenId>(ids[i]);
    }
    if (reply_path) {
      return Reply(tokens, sink, error);
    }
    return Prompt(tokens, sink, error);
  }

private:
  bool EmitLast(const RowSink& sink, std::string* error) {
    const auto logits = executor_->CopyLastLogits();
    if (logits.size() < vocab()) {
      *error = "short logit row";
      return false;
    }
    return sink(logits.first(vocab()));
  }

  bool Prompt(std::span<const tokenization::TokenId> ids, const RowSink& sink,
              std::string* error) {
    executor_->SetPromptHiddenCapture(true);
    const std::size_t widest = executor_->GetPromptPassRows();
    const std::size_t longest = executor_->GetMaxPromptBatch();
    const std::size_t min_rows =
        hip::MoeF16PromptMinRows(executor_->GetModel().GetWeights());
    const std::size_t hidden =
        executor_->GetModel().GetWeights().config.hidden_size;
    for (std::size_t at = 0; at < ids.size();) {
      const std::size_t n =
          logits::PassRows(ids.size() - at, widest, min_rows, longest);
      (void)executor_->ForwardPromptBatch(ids.subspan(at, n),
                                          static_cast<std::uint32_t>(at), true);
      const auto rows = executor_->GetPromptHiddenStates();
      if (rows.size() != n * hidden) {
        *error = "the prompt pass did not return every row";
        return false;
      }
      if (!head_->Load(rows, error)) {
        return false;
      }
      for (std::size_t done = 0; done < n;) {
        const std::size_t count = std::min(PromptHead::kRows, n - done);
        error->clear();
        const auto logits = head_->Logits(done, count, error);
        if (!error->empty()) {
          return false;
        }
        for (std::size_t r = 0; r < count; ++r) {
          if (!sink(logits.subspan(r * vocab(), vocab()))) {
            return false;
          }
        }
        done += count;
      }
      at += n;
    }
    return true;
  }

  bool Reply(std::span<const tokenization::TokenId> ids, const RowSink& sink,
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

  std::unique_ptr<hip::QwenGpuExecutor> executor_;
  std::unique_ptr<PromptHead> head_;
};

}  // namespace

std::unique_ptr<RowSource> OpenQwen35(const std::string& model,
                                      std::uint32_t context,
                                      std::string* error) {
  auto owner = core::GgufReader::OpenFile(model, error);
  if (owner == nullptr) {
    return nullptr;
  }
  auto executor = hip::QwenGpuExecutor::CreateFromGguf(
      std::shared_ptr<const core::GgufReader>(std::move(owner)), error,
      context);
  if (executor == nullptr) {
    return nullptr;
  }
  // A loaded model may leave a notice here, such as an unknown chat template.
  error->clear();
  const std::size_t window = executor->GetMaxPromptBatch();
  auto head = std::make_unique<PromptHead>(*executor, window, error);
  if (!error->empty()) {
    return nullptr;
  }
  return std::make_unique<Qwen35Rows>(std::move(executor), std::move(head));
}

}  // namespace superroc::cli
