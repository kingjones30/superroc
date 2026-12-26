#ifndef SUPERROC_SERVER_GENERATED_HISTORY_HPP_
#define SUPERROC_SERVER_GENERATED_HISTORY_HPP_

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen/chat_template.hpp"

namespace superroc::server {

/// Process-wide memory of this server's own assistant replies.
///
/// Muse Glimmer's 1.5 official template re-renders a replayed assistant turn
/// differently when the client drops reasoning_content: the to=self reasoning
/// channel disappears and only the to=user body is emitted, so the next
/// request's prompt never extends the generated frontier and the serving
/// cache breaks at the first assistant-turn token. The replies this server
/// gave are remembered here so the render path can restore the dropped
/// reasoning: the re-rendered history then reproduces the generated prefix
/// and the live frontier stays reusable.
///
/// An entry is keyed by the exact conversation that produced the reply plus
/// the client id, and is returned only when the echoed content matches. An
/// echo that differs in any byte restores nothing and renders as arrived.
class GeneratedHistory {
public:
  static GeneratedHistory& Instance() {
    static GeneratedHistory history;
    return history;
  }

  /// Remembers one finished plain assistant reply (no tool calls):
  /// `conversation` is the request's messages as the client sent them,
  /// `content` and `thought` the parsed reply as returned to the client.
  void Remember(std::span<const tokenization::ChatMessage> conversation,
                std::string_view client_id, std::string_view content,
                std::string_view thought) {
    if (thought.empty())
      return;
    const auto key = Fingerprint(conversation, client_id);
    const std::lock_guard<std::mutex> lock(mutex_);
    for (auto& entry : entries_) {
      if (entry.key == key) {
        entry.content.assign(content);
        entry.thought.assign(thought);
        return;
      }
    }
    if (entries_.size() >= kMaxEntries)
      entries_.erase(entries_.begin());
    entries_.push_back({key, std::string(content), std::string(thought)});
  }

  [[nodiscard]] std::optional<std::vector<tokenization::ChatMessage>> Restore(
      std::span<const tokenization::ChatMessage> messages,
      std::string_view client_id) const {
    for (const auto& message : messages) {
      if (!message.images.empty())
        return std::nullopt;
    }
    std::optional<std::vector<tokenization::ChatMessage>> patched;
    // Remember keys the original client echo. Extend that prefix once, never
    // feeding restored thoughts into the key for the following assistant.
    auto key = HashBytes(kOffset, client_id);
    std::size_t consumed = 0;
    for (std::size_t i = 0; i < messages.size(); ++i) {
      const auto& turn = messages[i];
      if (turn.role != tokenization::ChatRole::kAssistant ||
          !turn.thought.empty() || !turn.tool_calls.empty())
        continue;
      key = Extend(key, messages.subspan(consumed, i - consumed));
      consumed = i;
      auto thought = Lookup(key, turn.content);
      if (!thought)
        break;  // Do not restore beyond the first unverified echo.
      if (!patched)
        patched.emplace(messages.begin(), messages.end());
      (*patched)[i].thought = std::move(*thought);
    }
    return patched;
  }

private:
  [[nodiscard]] std::optional<std::string> Lookup(
      std::uint64_t key, std::string_view content) const {
    const std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : entries_) {
      if (entry.key == key && entry.content == content) {
        return entry.thought;
      }
    }
    return std::nullopt;
  }

  struct Entry {
    std::uint64_t key{0};
    std::string content;
    std::string thought;
  };

  // FNV-1a 64 over the conversation's identity fields and the client id.
  // framing_suffix and image bytes are framing the client does not echo and
  // are deliberately left out.
  static constexpr std::uint64_t kOffset = 0xcbf29ce484222325ULL;
  static std::uint64_t Fingerprint(
      std::span<const tokenization::ChatMessage> conversation,
      std::string_view client_id) {
    return Extend(HashBytes(kOffset, client_id), conversation);
  }

  static std::uint64_t Extend(
      std::uint64_t hash,
      std::span<const tokenization::ChatMessage> conversation) {
    for (const auto& message : conversation) {
      hash = HashWord(hash, static_cast<std::uint64_t>(message.role));
      hash = HashBytes(hash, message.content);
      hash = HashBytes(hash, message.thought);
      hash = HashBytes(hash, message.name);
      hash = HashBytes(hash, message.tool_call_id);
      hash = HashWord(hash, message.tool_calls.size());
      for (const auto& call : message.tool_calls) {
        hash = HashBytes(hash, call.id);
        hash = HashBytes(hash, call.name);
        hash = HashWord(hash, call.arguments.size());
        for (const auto& argument : call.arguments) {
          hash = HashBytes(hash, argument.name);
          hash = HashBytes(hash, argument.value);
          hash = HashWord(hash, argument.is_string ? 1 : 0);
        }
      }
      hash = HashWord(hash, 0x9E3779B97F4A7C15ULL);  // message boundary
    }
    return hash;
  }

  static std::uint64_t HashBytes(std::uint64_t hash, std::string_view bytes) {
    for (const char byte : bytes) {
      hash ^= static_cast<std::uint8_t>(byte);
      hash *= 0x100000001b3ULL;
    }
    return hash;
  }

  static std::uint64_t HashWord(std::uint64_t hash, std::uint64_t value) {
    for (std::size_t i = 0; i < 8; ++i) {
      hash ^= static_cast<std::uint8_t>(value >> (i * 8));
      hash *= 0x100000001b3ULL;
    }
    return hash;
  }

  // The last few plain replies. One conversation per client is the serving
  // pattern; a few entries ride out interleaved clients and tool loops.
  static constexpr std::size_t kMaxEntries = 32;

  mutable std::mutex mutex_;
  std::vector<Entry> entries_;
};

/// Messages with this server's generated reasoning restored into every
/// replayed assistant turn the client sent without reasoning_content (and
/// that this server's memory can vouch for). nullopt = render the request
/// messages as they arrived. The renderer is untouched: the goldens pin it
/// to the official template, which itself renders the history differently.
[[nodiscard]] inline std::optional<std::vector<tokenization::ChatMessage>>
RestoreGeneratedReasoning(std::span<const tokenization::ChatMessage> messages,
                          std::string_view client_id) {
  return GeneratedHistory::Instance().Restore(messages, client_id);
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_GENERATED_HISTORY_HPP_
