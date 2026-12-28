#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/cli/logits/rows.hpp"
#include "src/models/nemochonk/engine.hpp"

namespace superroc::cli {
namespace {

class NemoChonkRows final : public RowSource {
public:
  NemoChonkRows(std::shared_ptr<models::nemochonk::Model> model,
                std::shared_ptr<models::nemochonk::Session> session)
      : model_(std::move(model)), session_(std::move(session)) {}

  std::size_t vocab() const override { return model_->config().vocab_size; }

  bool Run(std::span<const std::int32_t> ids, bool reply_path,
           const RowSink& sink, std::string* error) override {
    session_->Reset();
    const std::vector<std::uint32_t> tokens(ids.begin(), ids.end());
    // The server's prompt pass.
    const std::size_t widest = reply_path ? 1 : 16384;
    models::nemochonk::ForwardOutput out;
    std::vector<float> logits;
    for (std::size_t at = 0; at < tokens.size();) {
      const std::size_t n = std::min(widest, tokens.size() - at);
      if (!session_->Forward(std::span(tokens).subspan(at, n), &out,
                             !reply_path, error)) {
        return false;
      }
      if (reply_path) {
        if (!Emit(out.logits, sink, error)) {
          return false;
        }
      } else {
        const std::size_t hidden = out.rows.size() / n;
        constexpr std::size_t kRows =
            models::nemochonk::Session::kSmallVerifyRows;
        for (std::size_t r = 0; r < n; r += kRows) {
          const std::size_t rows = std::min(kRows, n - r);
          if (!session_->HeadRows(std::span<const float>(out.rows).subspan(
                                      r * hidden, rows * hidden),
                                  &logits, error)) {
            return false;
          }
          const std::size_t width = logits.size() / rows;
          for (std::size_t i = 0; i < rows; ++i) {
            if (!Emit(std::span<const float>(logits).subspan(i * width, width),
                      sink, error)) {
              return false;
            }
          }
        }
      }
      at += n;
    }
    return true;
  }

private:
  bool Emit(std::span<const float> logits, const RowSink& sink,
            std::string* error) const {
    if (logits.size() < vocab()) {
      *error = "short logit row";
      return false;
    }
    return sink(logits.first(vocab()));
  }

  std::shared_ptr<models::nemochonk::Model> model_;
  std::shared_ptr<models::nemochonk::Session> session_;
};

}  // namespace

std::unique_ptr<RowSource> OpenNemoChonk(const std::string& model,
                                         std::uint32_t context,
                                         std::string* error) {
  models::nemochonk::ModelOptions options;
  options.max_context = context;
  auto loaded = models::nemochonk::Model::Load(model, options, error);
  if (!loaded) {
    return nullptr;
  }
  auto session = loaded->CreateSession(context, error);
  if (!session) {
    return nullptr;
  }
  return std::make_unique<NemoChonkRows>(std::move(loaded), std::move(session));
}

}  // namespace superroc::cli
