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
/// a long argument is drafted like any other text. Where the request requires a
/// call, the reply is a thought, or none, and then a call: no other token
/// follows the end of the thought.
class CallNames {
public:
  CallNames() = default;
  CallNames(std::vector<std::string> names, tokenization::TokenId call_open,
            tokenization::TokenId args_open)
      : names_(std::move(names)),
        call_open_(call_open),
        args_open_(args_open) {}

  /// The next reply has to make a call.
  void Require(tokenization::TokenId think_open,
               tokenization::TokenId think_close) {
    required_ = !names_.empty();
    think_open_ = think_open;
    think_close_ = think_close;
  }

  /// The next token of the reply.
  void Accept(tokenization::TokenId token, std::string_view text) {
    if (names_.empty())
      return;
    if (token == call_open_) {
      open_ = true;
      required_ = false;
      written_.clear();
    } else if (token == args_open_) {
      open_ = false;
    } else if (open_) {
      written_ += text;
    } else if (required_ && token == think_open_) {
      thinking_ = thought_ = true;
    } else if (required_ && token == think_close_) {
      thinking_ = false;
    }
  }

  /// Whether a name, or a required call, follows this token.
  [[nodiscard]] bool Opens(tokenization::TokenId token) const noexcept {
    return !names_.empty() &&
           (token == call_open_ || (required_ && token == think_close_));
  }

  /// Whether the next token belongs to a name or begins a required call.
  [[nodiscard]] bool Open() const noexcept {
    return open_ || (required_ && !thinking_);
  }

  /// The tokens that go on with one of the names, or end it. Empty when what is
  /// written is the beginning of none. In front of a required call: its opener,
  /// or that of the thought before it.
  [[nodiscard]] std::vector<tokenization::TokenId> Allowed(
      const TokensByText& tokens) const {
    std::vector<tokenization::TokenId> allowed;
    if (!open_ && required_) {
      allowed.push_back(call_open_);
      if (!thought_)
        allowed.push_back(think_open_);
      return allowed;
    }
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
  tokenization::TokenId think_open_{};
  tokenization::TokenId think_close_{};
  std::string written_;
  bool open_{false};
  bool required_{false};
  bool thinking_{false};
  bool thought_{false};
};

}  // namespace superroc::models::nemochonk
