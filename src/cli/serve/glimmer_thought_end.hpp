#ifndef SUPERROC_SERVER_GLIMMER_THOUGHT_END_HPP_
#define SUPERROC_SERVER_GLIMMER_THOUGHT_END_HPP_

#include <cctype>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

#include "src/cli/serve/text_model_runner.hpp"

namespace superroc::server {

/// The four control tokens of a Muse Glimmer reply: the start of a message,
/// the mark behind its header, the end of a message and the end of a turn.
struct GlimmerThoughtEnd {
  TextRunnerToken start{0};
  TextRunnerToken message{0};
  TextRunnerToken eom{0};
  TextRunnerToken eot{0};
};

/// The header of a thought, without white space: the model writes it to
/// itself.
inline constexpr std::string_view kGlimmerThoughtHeader = "assistantto=self";

/// A header longer than this many tokens is no header.
inline constexpr std::size_t kGlimmerHeaderTokens = 16;

/// A turn that ends right behind its first thought goes on: the end of a turn
/// becomes the end of a message, and the model writes on to its answer or its
/// call. Every other end of a turn stays.
template<typename Decode>
TextRunnerToken GoOnAfterThought(const GlimmerThoughtEnd& marks,
                                 TextRunnerToken token,
                                 std::span<const TextRunnerToken> sequence,
                                 const Decode& decode) {
  if (token != marks.eot)
    return token;
  // The last <|message|> with no mark behind it: the message the model
  // writes now.
  std::size_t message = sequence.size();
  for (std::size_t index = sequence.size(); index-- > 0;) {
    if (sequence[index] == marks.message) {
      message = index;
      break;
    }
    if (sequence[index] == marks.start || sequence[index] == marks.eom ||
        sequence[index] == marks.eot)
      break;
  }
  if (message == sequence.size())
    return token;
  // The header in front of it: the tokens between the nearest <|start|> and
  // the <|message|>.
  std::size_t header = message;
  std::size_t length = 0;
  bool found = false;
  while (header > 0) {
    --header;
    if (sequence[header] == marks.start) {
      found = true;
      break;
    }
    if (++length > kGlimmerHeaderTokens)
      return token;
  }
  if (!found)
    return token;
  // The header names the model itself: the message is a thought.
  std::string text;
  for (std::size_t index = header + 1; index < message; ++index)
    text.append(decode(sequence[index]));
  std::string compact;
  compact.reserve(text.size());
  for (const char character : text) {
    if (!std::isspace(static_cast<unsigned char>(character)))
      compact.push_back(character);
  }
  if (compact != kGlimmerThoughtHeader)
    return token;
  // A message behind an <|eom|> is not the first of the reply: the reply
  // already went on after a message of its own.
  if (header > 0 && sequence[header - 1] == marks.eom)
    return token;
  return marks.eom;
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_GLIMMER_THOUGHT_END_HPP_
