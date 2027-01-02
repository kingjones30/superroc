#ifndef SUPERROC_SERVER_HY4_WORDS_HPP_
#define SUPERROC_SERVER_HY4_WORDS_HPP_

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

#include "src/models/hy4_flash/chat.hpp"

/// The control words of Hy4 Flash as the server's readers of thoughts and tool
/// calls know them. Apart from the runner so that a test needs no device.
namespace superroc::server {

struct Hy4Word {
  std::uint32_t id{0};
  /// Empty for a word that only frames: the list around the calls.
  std::string_view plain;
};

[[nodiscard]] constexpr std::array<Hy4Word, 14> Hy4Words(
    const tokenization::Hy4ControlWords& words = {}) {
  return {{{words.think_open, "<think>"},
           {words.think_close, "</think>"},
           {words.tool_call_open, "<tool_call>"},
           {words.tool_call_close, "</tool_call>"},
           {words.arg_key_open, "<arg_key>"},
           {words.arg_key_close, "</arg_key>"},
           {words.arg_value_open, "<arg_value>"},
           {words.arg_value_close, "</arg_value>"},
           {words.tool_calls_open, ""},
           {words.tool_calls_close, ""},
           {words.hy_start, ""},
           {words.hy_middle, ""},
           {words.hy_end, ""},
           {words.reasoning_mode, ""}}};
}

/// The plain spelling of a control word; nothing for any other token.
[[nodiscard]] constexpr std::optional<std::string_view> Hy4PlainWord(
    std::uint32_t id) {
  for (const Hy4Word& word : Hy4Words()) {
    if (word.id == id)
      return word.plain;
  }
  return std::nullopt;
}

/// The next control word that `text` spells plainly: where it starts and which
/// it is. `text.size()` and no word when there is none.
[[nodiscard]] constexpr std::pair<std::size_t, Hy4Word> NextHy4Word(
    std::string_view text) {
  std::pair<std::size_t, Hy4Word> next{text.size(), {}};
  for (const Hy4Word& word : Hy4Words()) {
    if (word.plain.empty())
      continue;
    const std::size_t at = text.find(word.plain);
    if (at != std::string_view::npos && at < next.first)
      next = {at, word};
  }
  return next;
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_HY4_WORDS_HPP_
