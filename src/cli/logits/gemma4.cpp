#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/cli/logits/rows.hpp"
#include "src/models/gemma4/hip/gemma4_engine.hpp"

namespace superroc::cli {
namespace {

namespace g4 = models::gemma4::gpu;

class Gemma4Rows final : public RowSource {
public:
  explicit Gemma4Rows(std::unique_ptr<g4::Engine> engine)
      : engine_(std::move(engine)), logits_(engine_->config().vocab_size) {}

  std::size_t vocab() const override { return logits_.size(); }

  bool Run(std::span<const std::int32_t> ids, bool reply_path,
           const RowSink& sink, std::string* error) override {
    engine_->Reset();
    // One prompt pass keeps the rows of its last 2,048 tokens or more.
    const std::size_t widest = reply_path ? 1 : 2048;
    for (std::size_t at = 0; at < ids.size();) {
      const std::size_t n = std::min(widest, ids.size() - at);
      if (reply_path && at > 0) {
        if (!engine_->DecodeStep(ids[at], logits_.data(), error) ||
            !sink(logits_)) {
          return false;
        }
      } else {
        if (!engine_->Prefill(ids.data() + at, n, nullptr, error)) {
          return false;
        }
        for (std::size_t r = 0; r < n; ++r) {
          if (!engine_->PromptRowLogits(static_cast<std::uint32_t>(r), logits_,
                                        error) ||
              !sink(logits_)) {
            return false;
          }
        }
      }
      at += n;
    }
    return true;
  }

private:
  std::unique_ptr<g4::Engine> engine_;
  std::vector<float> logits_;
};

}  // namespace

std::unique_ptr<RowSource> OpenGemma4(const std::string& model,
                                      std::uint32_t context,
                                      std::string* error) {
  g4::EngineOptions options;
  options.max_context = std::max<std::uint32_t>(context, 1024);
  auto engine = g4::Engine::Load(model, options, error);
  if (!engine) {
    return nullptr;
  }
  return std::make_unique<Gemma4Rows>(std::move(engine));
}

}  // namespace superroc::cli
