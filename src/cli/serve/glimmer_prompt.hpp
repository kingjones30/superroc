#ifndef SUPERROC_CLI_SERVE_GLIMMER_PROMPT_HPP_
#define SUPERROC_CLI_SERVE_GLIMMER_PROMPT_HPP_

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "src/cli/serve/text_model_runner.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"

namespace superroc::server {

/// The tokens of a Glimmer chat with the place of the snapshot that the next
/// turn starts from. `closed`: the prompt closes the thought.
[[nodiscard]] inline TextPreparedPrompt GlimmerPreparedPrompt(
    const tokenization::QwenTokenizer& tokenizer, const ChatRequest& request,
    bool closed, std::vector<TextRunnerToken> tokens,
    std::shared_ptr<const TextPromptContext> context = {}) {
  const bool has_images = std::ranges::any_of(
      request.messages,
      [](const auto& message) { return !message.images.empty(); });
  const auto passing = tokenization::GlimmerPassingTokens(
      tokenizer, !closed,
      !request.tools.empty() &&
          request.tool_choice != ChatRequest::ToolChoice::kNone,
      has_images);
  const std::size_t kept = passing == 0 ? 0 : tokens.size() - passing;
  return {std::move(tokens), std::move(context), kept};
}

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_GLIMMER_PROMPT_HPP_
