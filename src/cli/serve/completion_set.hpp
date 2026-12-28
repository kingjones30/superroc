#ifndef SUPERROC_CLI_SERVE_COMPLETION_SET_HPP_
#define SUPERROC_CLI_SERVE_COMPLETION_SET_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "src/cli/serve/text_generation_backend.hpp"
#include "src/core/json.hpp"

namespace superroc::server {

/// One prompt of /v1/completions: a text, or token ids that are used as they
/// are.
struct RawPrompt {
  std::string text;
  std::vector<std::uint32_t> tokens;
  bool ids{false};
};

/// Prompts one request may hold.
inline constexpr std::size_t kMaxRawPrompts = 256;

/// Reads `prompt`: a string, a list of token ids, or a list of either.
/// Returns what is wrong with it, or null.
[[nodiscard]] std::optional<std::string> ReadRawPrompts(
    const json::Value* input, std::vector<RawPrompt>* prompts);

/// A Completions request that asks for more than one reply to one prompt:
/// several prompts, several replies (`n`), or the prompt itself (`echo`), with
/// `logprobs` as the model scores it. This is what evaluation tools send.
struct CompletionSet {
  std::vector<RawPrompt> prompts;
  /// Replies to each prompt. A seed goes up by one from reply to reply.
  std::size_t copies{1};
  bool echo{false};
  /// False for `max_tokens: 0`: only the prompt comes back.
  bool generate{true};
  std::size_t max_tokens{0};
  sampling::SamplingConfig sampling;
  bool ignore_eos{false};
  bool cache_prompt{true};
  std::string client_id;
  std::vector<std::string> stop_sequences;
  TextGenerationBackend::CancellationCheck is_cancelled;
};

struct CompletionSetReply {
  /// `choices` of the response, in the order of the prompts.
  json::Value choices;
  /// Sums over the set: each prompt counts once, a text that was only read has
  /// no completion tokens.
  TextGenerationBackend::Result total;
};

/// Runs the set and waits for all of it. `finished` sees the result of every
/// run. Throws `std::length_error` for a prompt beyond the context.
[[nodiscard]] CompletionSetReply RunCompletionSet(
    TextGenerationBackend& backend, const CompletionSet& set,
    const std::function<void(const TextGenerationBackend::Result&)>& finished =
        {});

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_COMPLETION_SET_HPP_
