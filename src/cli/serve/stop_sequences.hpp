#ifndef SUPERROC_SERVER_STOP_SEQUENCES_HPP_
#define SUPERROC_SERVER_STOP_SEQUENCES_HPP_

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/reply_spans.hpp"
#include "src/core/json.hpp"

namespace superroc::server {

inline constexpr std::size_t kMaxStopSequences = 64;
/// OpenAI documents up to 4 `stop` strings; up to 16 are accepted so harness
/// requests meant for native-window servers also run (lemonade/lm-eval GSM8K).
inline constexpr std::size_t kMaxOpenAiStopSequences = 16;
inline constexpr std::size_t kMaxStopSequenceBytes = 4096;
inline constexpr std::size_t kMaxStopTotalBytes = 16384;

inline void ValidateStopSequences(const std::vector<std::string>& sequences,
                                  std::size_t max_count = kMaxStopSequences) {
  if (sequences.size() > max_count)
    throw std::invalid_argument("too many stop sequences (maximum " +
                                std::to_string(max_count) + ")");
  std::size_t bytes = 0;
  for (const auto& sequence : sequences) {
    if (sequence.empty() || sequence.size() > kMaxStopSequenceBytes)
      throw std::invalid_argument("stop sequences must contain 1 to " +
                                  std::to_string(kMaxStopSequenceBytes) +
                                  " UTF-8 bytes");
    bytes += sequence.size();
    if (bytes > kMaxStopTotalBytes)
      throw std::invalid_argument("stop sequences exceed the total byte limit");
  }
}

enum class StopSequenceFormat { kOpenAi, kAnthropic };

inline std::optional<std::string> ParseStopSequences(
    const json::Value* value, StopSequenceFormat format,
    std::vector<std::string>* output) {
  output->clear();
  if (value == nullptr || value->is_null())
    return std::nullopt;
  if (format == StopSequenceFormat::kOpenAi && value->is_string()) {
    output->push_back(value->str());
  } else if (value->is_array()) {
    for (const auto& item : value->items()) {
      if (!item.is_string())
        return "stop sequences must be strings";
      output->push_back(item.str());
    }
  } else {
    return format == StopSequenceFormat::kOpenAi
               ? "'stop' must be null, a string, or an array of strings"
               : "'stop_sequences' must be an array of strings";
  }
  try {
    ValidateStopSequences(*output, format == StopSequenceFormat::kOpenAi
                                       ? kMaxOpenAiStopSequences
                                       : kMaxStopSequences);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return std::nullopt;
}

/// Matches raw accepted output, retaining only a possible stop prefix.
/// The first completed match wins; ties at the same end prefer the longer
/// sequence. This is independent of how token pieces are split into chunks.
///
/// With `spans`, the reply can hold a thought or message framing. A stop
/// sequence is then matched in the answer only: the client wrote it for the
/// text it reads, and a match inside a thought would end the reply before any
/// answer exists. A sequence that contains one of the tags names the boundary
/// itself and is matched everywhere.
class StopSequenceFilter {
public:
  explicit StopSequenceFilter(std::vector<std::string> sequences = {},
                              ReplySpans spans = {})
      : sequences_(std::move(sequences)), reader_(std::move(spans)) {
    ValidateStopSequences(sequences_);
    everywhere_.reserve(sequences_.size());
    for (const auto& sequence : sequences_)
      everywhere_.push_back(reader_.spans().HasTag(sequence));
  }

  [[nodiscard]] bool enabled() const noexcept { return !sequences_.empty(); }
  [[nodiscard]] bool stopped() const noexcept { return match_.has_value(); }
  [[nodiscard]] const std::string& matched_sequence() const {
    return sequences_.at(match_.value());
  }

  std::string Push(std::string_view piece) {
    if (stopped())
      return {};
    pending_.append(piece);
    if (!enabled())
      return std::exchange(pending_, {});
    Read();
    std::size_t end = std::string::npos;
    std::size_t start = std::string::npos;
    const auto match = [&](std::size_t sequence, std::size_t from,
                           std::size_t to) {
      const auto position = std::string_view(pending_).substr(0, to).find(
          sequences_[sequence], from);
      if (position == std::string_view::npos)
        return;
      const auto candidate_end = position + sequences_[sequence].size();
      if (candidate_end < end || (candidate_end == end && position < start)) {
        end = candidate_end;
        start = position;
        match_ = sequence;
      }
    };
    for (std::size_t i = 0; i < sequences_.size(); ++i) {
      if (everywhere_[i]) {
        match(i, 0, read_);
      } else {
        for (const auto& [from, to] : answers_)
          match(i, from, to);
      }
    }
    if (stopped()) {
      auto safe = pending_.substr(0, start);
      pending_.clear();
      return safe;
    }
    // Hold back the longest tail that may still grow into a match: a prefix of
    // a sequence within the text it is matched in, or of a tag.
    // The unread tag prefix may turn out to be ordinary text. A stop can
    // end inside it, so search back from the last classified byte.
    const auto classified = std::string_view(pending_).substr(0, read_);
    const auto undecided = std::string_view(pending_).substr(read_);
    std::size_t keep = 0;
    const auto hold = [&](std::string_view pattern, std::size_t reach) {
      for (auto length = std::min(reach, pattern.size() - 1); length > keep;
           --length) {
        const auto overlap =
            std::min(undecided.size(), pattern.size() - length);
        if (classified.ends_with(pattern.substr(0, length)) &&
            undecided.starts_with(pattern.substr(length, overlap))) {
          keep = length;
          break;
        }
      }
    };
    const bool in_answer = !answers_.empty() && answers_.back().second == read_;
    for (std::size_t i = 0; i < sequences_.size(); ++i) {
      if (everywhere_[i])
        hold(sequences_[i], read_);
      else if (in_answer)
        hold(sequences_[i], read_ - answers_.back().first);
    }
    auto safe = pending_.substr(0, read_ - keep);
    Drop(safe.size());
    return safe;
  }

  std::string Finish() { return std::exchange(pending_, {}); }

private:
  // Reads the new text and notes where the answer is.
  void Read() {
    while (true) {
      const auto step =
          reader_.Next(std::string_view(pending_).substr(read_), false);
      if (step.size > 0 && step.part == ReplySpanReader::Part::kAnswer) {
        if (!answers_.empty() && answers_.back().second == read_)
          answers_.back().second += step.size;
        else
          answers_.emplace_back(read_, read_ + step.size);
      }
      read_ += step.size;
      if (step.done)
        return;
    }
  }

  void Drop(std::size_t size) {
    pending_.erase(0, size);
    read_ -= size;
    std::erase_if(answers_, [&](const auto& answer) {
      return answer.second <= size && answer.second != read_ + size;
    });
    for (auto& [from, to] : answers_) {
      from -= std::min(from, size);
      to -= size;
    }
  }

  std::vector<std::string> sequences_;
  ReplySpanReader reader_;
  // Per sequence: matched outside the answer as well.
  std::vector<bool> everywhere_;
  std::string pending_;
  // How much of pending_ the reader has read; the rest may be part of a tag.
  std::size_t read_{0};
  // The parts of pending_ that are answer, as [from, to).
  std::vector<std::pair<std::size_t, std::size_t>> answers_;
  std::optional<std::size_t> match_;
};

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_STOP_SEQUENCES_HPP_
