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
    entries_.push_back(
        {key, std::string(content), std::string(thought)});
  }

  /// The remembered reasoning for the assistant turn at `assistant_index`
  /// when the conversation before it matches the conversation that produced
  /// the reply and the echoed content matches. nullopt = restore nothing.
  [[nodiscard]] std::optional<std::string> Find(
      std::span<const tokenization::ChatMessage> conversation,
      std::size_t assistant_index, std::string_view client_id) const {
    if (assistant_index >= conversation.size())
      return std::nullopt;
    for (const auto& message : conversation) {
      if (!message.images.empty())
        return std::nullopt;  // vision prompts restore nothing
    }
    const auto key =
        Fingerprint(conversation.first(assistant_index), client_id);
    const std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : entries_) {
      if (entry.key == key &&
          entry.content == conversation[assistant_index].content) {
        return entry.thought;
      }
    }
    return std::nullopt;
  }

 private:
  struct Entry {
    std::uint64_t key{0};
    std::string content;
    std::string thought;
  };

  // FNV-1a 64 over the conversation's identity fields and the client id.
  // framing_suffix and image bytes are framing the client does not echo and
  // are deliberately left out.
  static std::uint64_t Fingerprint(
      std::span<const tokenization::ChatMessage> conversation,
      std::string_view client_id) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    hash = HashBytes(hash, client_id);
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
  if (messages.empty())
    return std::nullopt;
  std::vector<tokenization::ChatMessage> patched;
  bool restored = false;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    if (messages[i].role != tokenization::ChatRole::kAssistant) {
      if (restored)
        patched.push_back(messages[i]);
      continue;
    }
    const auto& turn = messages[i];
    // A client that echoes the reasoning itself already renders the
    // generated prefix; tool-call turns render as to=<tool> segments the
    // memory never saw. Neither needs the restore, and the chain continues
    // behind them.
    if (!turn.thought.empty() || !turn.tool_calls.empty())
      continue;
    auto thought =
        GeneratedHistory::Instance().Find(messages, i, client_id);
    // The first replayed turn the memory cannot vouch for diverges from the
    // generated prefix; restoring behind it would build a prompt no client
    // could have produced, so the chain stops here.
    if (!thought.has_value())
      break;
    if (!restored) {
      patched.assign(messages.begin(), messages.end());
      restored = true;
    }
    patched[i].thought = std::move(*thought);
  }
  if (!restored)
    return std::nullopt;
  return patched;
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_GENERATED_HISTORY_HPP_
