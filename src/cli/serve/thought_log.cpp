#include "src/cli/serve/thought_log.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <ctime>
#include <exception>
#include <mutex>
#include <utility>

#include "src/cli/serve/logging.hpp"
#include "src/core/reasoning_fields.hpp"
#include "src/core/utf8.hpp"

namespace superroc::server {
namespace {

constexpr std::size_t kAfterCharacters = 2000;

std::mutex& LogMutex() {
  static std::mutex mutex;
  return mutex;
}

std::atomic<int>& LogFd() {
  static std::atomic<int> fd{-1};
  return fd;
}

void ReportWriteFailure(const char* reason) noexcept {
  static std::atomic<bool> reported{false};
  if (reported.exchange(true, std::memory_order_relaxed))
    return;
  try {
    Logger::Warn("think_log",
                 "event=think_log_write_failed reason=" + std::string(reason));
  } catch (...) {
  }
}

std::string UtcNow() {
  const std::time_t now = std::time(nullptr);
  std::tm calendar{};
  ::gmtime_r(&now, &calendar);
  std::array<char, 32> buffer{};
  return {buffer.data(), std::strftime(buffer.data(), buffer.size(),
                                       "%Y-%m-%dT%H:%M:%SZ", &calendar)};
}

std::string Valid(std::string_view bytes) {
  return core::Utf8Decoder{}.Push(bytes, true);
}

std::string_view FirstCharacters(std::string_view text, std::size_t count) {
  for (std::size_t i = 0; i < text.size(); ++i)
    if ((static_cast<unsigned char>(text[i]) & 0xC0U) != 0x80U && count-- == 0)
      return text.substr(0, i);
  return text;
}

}  // namespace

std::optional<std::string> ThoughtLog::Open(const std::string& path) {
  if (!path.starts_with('/'))
    return "SUPERROC_THINK_LOG has to be an absolute path";
  const int fd = ::open(path.c_str(),
                        O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW,
                        S_IRUSR | S_IWUSR);
  if (fd < 0)
    return std::string(std::strerror(errno));
  struct stat status{};
  if (::fstat(fd, &status) == 0 && S_ISREG(status.st_mode) &&
      (status.st_mode & (S_IRWXG | S_IRWXO)) != 0) {
    ::close(fd);
    return "SUPERROC_THINK_LOG names a file that others may use; make it "
           "private (chmod 600) or name a new one";
  }
  const std::lock_guard lock(LogMutex());
  if (const int old = LogFd().exchange(fd); old >= 0)
    ::close(old);
  return std::nullopt;
}

void ThoughtLog::Close() {
  const std::lock_guard lock(LogMutex());
  if (const int old = LogFd().exchange(-1); old >= 0)
    ::close(old);
}

bool ThoughtLog::Enabled() noexcept {
  return LogFd().load(std::memory_order_acquire) >= 0;
}

void ThoughtLog::Write(const ThoughtRecord& record) noexcept {
  try {
    json::Value line = json::Value::object();
    line["time"] = UtcNow();
    line["model"] = Valid(record.model);
    line["controls"] = record.controls;
    line["prompt_tokens"] = record.prompt_tokens;
    line["thought_tokens"] = record.thought_tokens;
    line["reply_tokens"] = record.reply_tokens;
    line["finish"] = std::string(record.finish);
    line["ended_by"] = std::string(record.ended_by);
    if (record.thought_seconds)
      line["thought_seconds"] =
          std::round(*record.thought_seconds * 1000.0) / 1000.0;
    line["thought"] = Valid(record.thought);
    line["after"] = Valid(FirstCharacters(record.after, kAfterCharacters));
    auto text = line.dump();
    text += '\n';
    const std::lock_guard lock(LogMutex());
    const int fd = LogFd().load(std::memory_order_relaxed);
    if (fd < 0)
      return;
    // A line that a full disk cut short stays a line of its own.
    static bool torn = false;
    if (torn)
      text.insert(text.begin(), '\n');
    ssize_t written = 0;
    do {
      written = ::write(fd, text.data(), text.size());
    } while (written < 0 && errno == EINTR);
    if (written == static_cast<ssize_t>(text.size())) {
      torn = false;
      return;
    }
    torn = torn || written > 0;
    ReportWriteFailure(written < 0 ? std::strerror(errno) : "short write");
  } catch (const std::exception& error) {
    ReportWriteFailure(error.what());
  } catch (...) {
    ReportWriteFailure("unknown");
  }
}

json::Value ThoughtControls(const ReasoningOptions& reasoning,
                            const sampling::SamplingConfig& sampling,
                            std::string_view opened) {
  json::Value controls = json::Value::object();
  if (reasoning.enabled)
    controls["thinking"] = *reasoning.enabled;
  if (reasoning.effort)
    controls["effort"] = std::string(ReasoningEffortName(*reasoning.effort));
  if (reasoning.reasoning_strength)
    controls["strength"] = Valid(*reasoning.reasoning_strength);
  // What the sampler does counts, not what was asked for.
  if (sampling.reasoning_budget && reasoning.budget_tokens)
    controls["budget"] = *reasoning.budget_tokens;
  if (const auto* guard = sampling.reasoning_loop_guard.get()) {
    if (guard->repeats != 0)
      controls["loop_guard"] = std::to_string(guard->min_period) + ":" +
                               std::to_string(guard->max_period) + ":" +
                               std::to_string(guard->repeats);
    if (guard->answer.decider != ReasoningDecider::kOff)
      controls["decider"] =
          std::string(ReasoningDeciderName(guard->answer.decider));
    else if (guard->answer.times != 0)
      controls["answer_watch"] = std::to_string(guard->answer.times) + ":" +
                                 std::to_string(guard->answer.gap);
  }
  if (sampling.reasoning_word_ban)
    controls["word_ban"] = true;
  if (reasoning.close_message)
    controls["close_message"] = Valid(*reasoning.close_message);
  if (!opened.empty())
    controls["open_message"] = Valid(opened);
  return controls;
}

SplitReply SplitThoughts(ReplySpans spans, std::string_view text) {
  using Part = ReplySpanReader::Part;
  const auto own_ends = spans.thought_ends;
  const auto read = [&](const ReplySpans& tags, bool* open) {
    ReplySpanReader reader(tags);
    SplitReply split;
    bool ended = false;
    std::size_t at = 0;
    while (true) {
      const auto step = reader.Next(text.substr(at), true);
      const auto piece = text.substr(at, step.size);
      at += step.size;
      if (step.part == Part::kThought && !piece.empty()) {
        // A further thought: what stood between the two is behind neither.
        if (ended && !split.thought.empty()) {
          split.thought += '\n';
          split.after.clear();
        }
        split.thought += piece;
        ended = false;
      } else if (step.part != Part::kThought && !split.thought.empty()) {
        // The tag that ends a thought is no part of what follows; the one that
        // opens a call is.
        if (ended || std::ranges::find(own_ends, piece) == own_ends.end())
          split.after += piece;
        ended = true;
      }
      if (step.done)
        break;
    }
    *open = reader.in_thought();
    return split;
  };
  // As CountThinkingTokens: a thought that mentions a call and goes on ends at
  // its own end tag; one that never closed ended with the call.
  const auto calls = std::exchange(spans.call_starts, {});
  bool open = false;
  auto split = read(spans, &open);
  if (open && !calls.empty()) {
    spans.thought_ends.insert(spans.thought_ends.end(), calls.begin(),
                              calls.end());
    split = read(spans, &open);
  }
  return split;
}

}  // namespace superroc::server
