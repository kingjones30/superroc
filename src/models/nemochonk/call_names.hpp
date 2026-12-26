#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/models/qwen/tokenizer.hpp"

namespace superroc::models::nemochonk {

/// The text of every token, and which tokens have a given text.
using TokensByText =
    std::unordered_multimap<std::string, tokenization::TokenId>;

/// Holds a reply to the names of the offered tools where it writes one: between
/// [TOOL_CALLS] and [ARGS]. Left alone the model now and then puts another
/// word there, and the call is lost. Everything else of the reply is free, so
/// a long argument is drafted like any other text.
class CallNames {
public:
  CallNames() = default;
  CallNames(std::vector<std::string> names, tokenization::TokenId call_open,
            tokenization::TokenId args_open)
      : names_(std::move(names)),
        call_open_(call_open),
        args_open_(args_open) {}

  /// The next token of the reply.
  void Accept(tokenization::TokenId token, std::string_view text) {
    if (names_.empty())
      return;
    if (token == call_open_) {
      open_ = true;
      written_.clear();
    } else if (token == args_open_) {
      open_ = false;
    } else if (open_) {
      written_ += text;
    }
  }

  /// Whether a name follows this token.
  [[nodiscard]] bool Opens(tokenization::TokenId token) const noexcept {
    return !names_.empty() && token == call_open_;
  }

  /// Whether the next token belongs to a name.
  [[nodiscard]] bool Open() const noexcept { return open_; }

  /// The tokens that go on with one of the names, or end it. Empty when what is
  /// written is the beginning of none.
  [[nodiscard]] std::vector<tokenization::TokenId> Allowed(
      const TokensByText& tokens) const {
    std::vector<tokenization::TokenId> allowed;
    for (const std::string& name : names_) {
      if (!name.starts_with(written_))
        continue;
      const std::string rest = name.substr(written_.size());
      if (rest.empty())
        allowed.push_back(args_open_);
      for (std::size_t length = 1; length <= rest.size(); ++length) {
        const auto [from, to] = tokens.equal_range(rest.substr(0, length));
        for (auto it = from; it != to; ++it)
          allowed.push_back(it->second);
      }
    }
    return allowed;
  }

private:
  std::vector<std::string> names_;
  tokenization::TokenId call_open_{};
  tokenization::TokenId args_open_{};
  std::string written_;
  bool open_{false};
};

}  // namespace superroc::models::nemochonk
