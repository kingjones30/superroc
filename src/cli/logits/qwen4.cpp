#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/cli/logits/rows.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"

namespace superroc::cli {
namespace {

namespace qfn = models::qwen38_flash_next;

class Qwen4Rows final : public RowSource {
public:
  Qwen4Rows(std::shared_ptr<qfn::Model> model,
            std::unique_ptr<qfn::Session> session)
      : model_(std::move(model)), session_(std::move(session)) {}

  std::size_t vocab() const override { return model_->VocabSize(); }

  bool Run(std::span<const std::int32_t> ids, bool reply_path,
           const RowSink& sink, std::string* error) override {
    session_->Reset();
    if (ids.empty()) {
      return true;
    }
    if (reply_path) {
      return Reply(ids, sink, error);
    }
    return Prompt(ids, sink, error);
  }

private:
  bool Prompt(std::span<const std::int32_t> ids, const RowSink& sink,
              std::string* error) {
    const std::size_t vocab = model_->VocabSize();
    std::vector<float> rows;
    for (std::size_t at = 0; at < ids.size();) {
      const std::size_t remaining = ids.size() - at;
      const std::uint32_t through = model_->PrefillThroughCapacity();
      const std::uint32_t capacity =
          remaining <= through ? through : model_->PrefillCapacity();
      const std::size_t n = std::min<std::size_t>(capacity, remaining);
      rows.resize(n * vocab);
      if (!session_->PrefillLogits(
              ids.subspan(at, n), static_cast<std::uint32_t>(n), rows, error)) {
        return false;
      }
      for (std::size_t r = 0; r < n; ++r) {
        if (!sink(std::span<const float>(rows).subspan(r * vocab, vocab))) {
          return false;
        }
      }
      at += n;
    }
    return true;
  }

  bool Reply(std::span<const std::int32_t> ids, const RowSink& sink,
             std::string* error) {
    const std::size_t vocab = model_->VocabSize();
    std::vector<float> first(vocab);
    if (!session_->PrefillLogits(ids.first(1), 1, first, error)) {
      return false;
    }
    if (!sink(first)) {
      return false;
    }
    for (std::size_t i = 1; i < ids.size(); ++i) {
      if (!session_->Evaluate(ids[i], error)) {
        return false;
      }
      if (!sink(session_->Logits())) {
        return false;
      }
    }
    return true;
  }

  std::shared_ptr<qfn::Model> model_;
  std::unique_ptr<qfn::Session> session_;
};

}  // namespace

std::unique_ptr<RowSource> OpenQwen4(const std::string& model,
                                     std::uint32_t context,
                                     std::string* error) {
  qfn::ModelOptions options;
  options.max_context = context;
  options.max_logit_rows = context;
  auto loaded = qfn::Model::Load(model, options, error);
  if (!loaded) {
    return nullptr;
  }
  auto session =
      loaded->CreateSession(core::SessionMode::kAutoregressive, context, error);
  if (!session) {
    return nullptr;
  }
  return std::make_unique<Qwen4Rows>(std::move(loaded), std::move(session));
}

}  // namespace superroc::cli
