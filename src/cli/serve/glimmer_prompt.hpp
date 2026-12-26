#ifndef SUPERROC_CLI_SERVE_GLIMMER_PROMPT_HPP_
#define SUPERROC_CLI_SERVE_GLIMMER_PROMPT_HPP_

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "src/cli/serve/text_model_runner.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"

namespace superroc::server {

/// The tokens of a Glimmer chat with the place of the snapshot that the next
/// turn starts from.
[[nodiscard]] inline TextPreparedPrompt GlimmerPreparedPrompt(
    const tokenization::QwenTokenizer& tokenizer, const ChatRequest& request,
    std::vector<TextRunnerToken> tokens,
    std::shared_ptr<const TextPromptContext> context = {}) {
  const auto passing = tokenization::GlimmerPassingTokens(
      tokenizer,
      tokenization::ResolveQwenChatOptions(request.reasoning,
                                           request.add_vision_id)
          .enable_thinking,
      !request.tools.empty() &&
          request.tool_choice != ChatRequest::ToolChoice::kNone);
  const std::size_t kept = passing == 0 ? 0 : tokens.size() - passing;
  return {std::move(tokens), std::move(context), kept};
}

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_GLIMMER_PROMPT_HPP_
