#ifndef SUPERROC_CLI_SERVE_SHARED_PREFIX_HPP_
#define SUPERROC_CLI_SERVE_SHARED_PREFIX_HPP_

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>

#include "src/cli/serve/text_model_runner.hpp"

namespace superroc::server {

/// A text prompt with its stable boundary where the next turn leaves it: at the
/// first token that a render with one more message writes otherwise. The
/// message is one of the system, which every template writes where it stands. A
/// user's would begin a new question, and the templates that drop the thoughts
/// of earlier questions would drop those of the tool calls so far: the boundary
/// fell back in front of the first call, and each step read all of them again.
template<typename Render>
[[nodiscard]] std::optional<TextPreparedPrompt> PrepareToSharedPrefix(
    const ChatRequest& request, const Render& render) {
  auto tokens = render(request);
  if (!tokens)
    return std::nullopt;
  TextPreparedPrompt prepared{std::move(*tokens), {}, 0};
  auto continuation = request;
  continuation.messages.emplace_back(tokenization::ChatRole::kSystem, "");
  if (const auto continued = render(continuation))
    prepared.cache_prefix_tokens = static_cast<std::size_t>(
        std::ranges::mismatch(prepared.tokens, *continued).in1 -
        prepared.tokens.begin());
  return prepared;
}

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_SHARED_PREFIX_HPP_
