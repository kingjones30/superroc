#ifndef SUPERROC_CORE_PROMPT_LIMIT_HPP_
#define SUPERROC_CORE_PROMPT_LIMIT_HPP_

#include <cstddef>
#include <string>

namespace superroc {

/// What a client hears when its prompt is longer than the context. Coding
/// programs look for these words, and some read the two numbers, to shorten
/// the conversation by themselves and go on; with words of our own they give
/// up. `least`: the count stopped at the limit, the prompt is longer still.
[[nodiscard]] inline std::string PromptTooLong(std::size_t tokens,
                                               std::size_t maximum,
                                               bool least = false) {
  return "prompt is too long: " + std::string(least ? "at least " : "") +
         std::to_string(tokens) + " tokens > " + std::to_string(maximum) +
         " maximum; increase --context or shorten the conversation";
}

}  // namespace superroc

#endif  // SUPERROC_CORE_PROMPT_LIMIT_HPP_
