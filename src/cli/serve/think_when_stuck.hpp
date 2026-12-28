#ifndef SUPERROC_CLI_SERVE_THINK_WHEN_STUCK_HPP_
#define SUPERROC_CLI_SERVE_THINK_WHEN_STUCK_HPP_

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "src/cli/arg_parser.hpp"
#include "src/core/maker_profile.hpp"
#include "src/core/reasoning_fields.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::server::stuck {

// The harness expands +--think-when-stuck:high into two arguments.
// Leave explicit levels to ArgParser and never rewrite another flag's value.
inline void NormalizeArgs(const cli::ArgParser& parser,
                          std::span<const char*> args) {
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--think-when-stuck" &&
        (i + 1 == args.size() ||
         std::string_view(args[i + 1]).starts_with('-'))) {
      args[i] = "--think-when-stuck=low";
    } else if (const auto* opt = parser.FindOption(arg); opt && !opt->is_flag) {
      ++i;
    }
  }
}

inline bool Command(std::string_view name) {
  constexpr std::string_view commands[] = {"shell",
                                           "bash",
                                           "Bash",
                                           "exec_command",
                                           "run_command",
                                           "execute_command",
                                           "run_terminal_cmd",
                                           "run_in_terminal"};
  return std::ranges::find(commands, name) != std::end(commands);
}

inline bool Space(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

// The status belongs at an edge. Never search inside a program's output.
inline std::optional<int> Status(std::string_view result) {
  constexpr std::string_view forms[] = {"[exit ",
                                        "exit code ",
                                        "exit code: ",
                                        "exited with code ",
                                        "returncode ",
                                        "process exited with code ",
                                        "command exited with code ",
                                        "process finished with exit code "};
  while (!result.empty() && Space(result.front()))
    result.remove_prefix(1);
  while (!result.empty() && Space(result.back()))
    result.remove_suffix(1);
  const auto read = [&](std::size_t at) -> std::optional<int> {
    for (auto form : forms) {
      if (result.size() - at <= form.size())
        continue;
      const auto prefix = result.substr(at, form.size());
      if (!std::ranges::equal(prefix, form, [](char a, char b) {
            return (a >= 'A' && a <= 'Z' ? a + ('a' - 'A') : a) == b;
          }))
        continue;
      auto tail = result.substr(at + form.size());
      int code = 0;
      const auto* begin = tail.data();
      const auto [end, ec] = std::from_chars(begin, begin + tail.size(), code);
      if (ec != std::errc{})
        continue;
      tail.remove_prefix(end - begin);
      if (form.front() == '[') {
        if (!tail.starts_with(']'))
          continue;
        tail.remove_prefix(1);
        if (at == 0 && !tail.empty() && Space(tail.front()))
          return code;
      }
      while (tail.starts_with(' ') || tail.starts_with('\t'))
        tail.remove_prefix(1);
      if (tail.empty() ||
          (at == 0 && (tail.front() == '\n' || tail.front() == '\r')))
        return code;
    }
    return {};
  };
  // A leading status is supplied by the harness before stdout and stderr.
  if (auto code = read(0))
    return code;
  // A footer must have its own line. "expected exit code 1" is often
  // printed by a passing test. Bound the scan even on long tool results.
  const auto line = result.substr(result.size() > 64 ? result.size() - 64 : 0);
  const auto pos = line.find_last_of("\r\n");
  if (pos == std::string_view::npos)
    return {};
  auto start = result.size() - line.size() + pos + 1;
  while (start < result.size() && Space(result[start]))
    ++start;
  return read(start);
}

// The text after the last folder separator.
inline std::string_view LastComponent(std::string_view word) {
  const auto slash = word.find_last_of('/');
  return slash == std::string_view::npos ? word : word.substr(slash + 1);
}

// A leading word of the shape NAME where NAME names an environment variable.
inline bool IsAssignmentName(std::string_view name) {
  if (name.empty())
    return false;
  const auto letter = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
  };
  if (!letter(name.front()))
    return false;
  for (const char c : name)
    if (!letter(c) && !(c >= '0' && c <= '9'))
      return false;
  return true;
}

inline bool IsInterpreter(std::string_view name) {
  constexpr std::string_view names[] = {"python", "python3", "node", "bash",
                                        "sh",     "deno",    "bun",  "ruby",
                                        "perl",   "php"};
  return std::ranges::find(names, name) != std::end(names);
}

inline bool IsBuilder(std::string_view name) {
  constexpr std::string_view names[] = {"pytest", "cargo", "go",
                                        "npm",    "make",  "ctest"};
  return std::ranges::find(names, name) != std::end(names);
}

inline bool IsScriptFile(std::string_view word) {
  constexpr std::string_view suffixes[] = {".py", ".js", ".mjs", ".ts",
                                           ".sh", ".rb", ".pl",  ".php"};
  for (const auto suffix : suffixes)
    if (word.ends_with(suffix))
      return true;
  return false;
}

// One pair of surrounding quotes removed from a word, when it has them.
inline std::string_view Unquote(std::string_view word) {
  if (word.size() >= 2 && (word.front() == '"' || word.front() == '\'') &&
      word.back() == word.front())
    return word.substr(1, word.size() - 2);
  return word;
}

// The shell text of a tool call: the value of the first string argument named
// command, cmd or script. An empty view when there is none.
inline std::string_view CommandText(
    const tokenization::ChatMessage::ToolCall& call) {
  for (const auto& argument : call.arguments)
    if (argument.is_string &&
        (argument.name == "command" || argument.name == "cmd" ||
         argument.name == "script"))
      return argument.value;
  return {};
}

// Views refer to the matched call, which lives for the entire history walk.
struct Target {
  std::string_view dir;
  std::string_view name;
  bool ambiguous{false};

  bool Matches(const Target& other) const {
    return name == other.name &&
           (dir.empty() || other.dir.empty() || dir == other.dir);
  }
};

// Keep a single identifiable script or build invocation. A compound exit
// status cannot tell us which of two scripts actually failed.
inline Target CommandTarget(std::string_view command) {
  Target target;
  const auto record = [&](std::string_view path) {
    if (!target.name.empty())
      target.ambiguous = true;
    if (path.starts_with("./"))
      path.remove_prefix(2);
    if (path.starts_with('/')) {
      const auto last = path.find_last_of('/');
      target.dir = path.substr(0, last == 0 ? 1 : last);
      path.remove_prefix(last + 1);
    }
    target.name = path;
  };

  // Read a word from `s` at `at`, ending at the first space outside a quote. A
  // backslash outside single quotes hides the character after it.
  const auto word_at = [](std::string_view s, std::size_t at,
                          std::size_t* next) -> std::string_view {
    bool single = false;
    bool dbl = false;
    std::size_t i = at;
    while (i < s.size()) {
      const char c = s[i];
      if (c == '\\' && !single && i + 1 < s.size()) {
        i += 2;
        continue;
      }
      if (single) {
        if (c == '\'')
          single = false;
        ++i;
        continue;
      }
      if (dbl) {
        if (c == '"')
          dbl = false;
        ++i;
        continue;
      }
      if (c == '\'') {
        single = true;
        ++i;
        continue;
      }
      if (c == '"') {
        dbl = true;
        ++i;
        continue;
      }
      if (Space(c))
        break;
      ++i;
    }
    *next = i;
    return s.substr(at, i - at);
  };

  // One piece of the command, with its leading assignments stripped.
  const auto take = [&](std::string_view piece) {
    while (!piece.empty() && Space(piece.back()))
      piece.remove_suffix(1);
    for (;;) {
      while (!piece.empty() && Space(piece.front()))
        piece.remove_prefix(1);
      if (piece.empty())
        return;
      std::size_t end = 0;
      const std::string_view word = word_at(piece, 0, &end);
      const auto equals = word.find('=');
      if (equals == std::string_view::npos || equals == 0 ||
          !IsAssignmentName(word.substr(0, equals)))
        break;
      piece.remove_prefix(end);
    }
    if (piece.empty())
      return;
    std::size_t end = 0;
    const std::string_view first = word_at(piece, 0, &end);
    // A word inside quotes is not a program.
    if (first.empty() || first.front() == '"' || first.front() == '\'')
      return;
    if (first == "cd") {
      auto dir = piece.substr(end);
      while (!dir.empty() && Space(dir.front()))
        dir.remove_prefix(1);
      if (dir.empty() || !target.dir.empty() || !target.name.empty())
        target.ambiguous = true;
      target.dir = Unquote(dir);
      return;
    }
    const std::string_view base = LastComponent(first);
    if (IsInterpreter(base)) {
      std::string_view rest = piece.substr(end);
      while (!rest.empty()) {
        while (!rest.empty() && Space(rest.front()))
          rest.remove_prefix(1);
        if (rest.empty())
          return;
        std::size_t size = 0;
        const std::string_view option = word_at(rest, 0, &size);
        rest.remove_prefix(size);
        if (option == "-c" || option == "-e" || option == "-m") {
          // An inline check may already have verified the repair.
          if (option == "-m" ||
              (target.name.empty() &&
               rest.find("assert ") != std::string_view::npos))
            target.ambiguous = true;
          return;
        }
        const std::string_view path = Unquote(option);
        if (!path.starts_with('-') && IsScriptFile(path)) {
          record(path);
          return;
        }
      }
      return;
    }
    if (IsBuilder(base)) {
      record(piece);
      return;
    }
    if (first.starts_with("./"))
      record(first);
  };

  // Split at &&, ||, ;, | and a real newline, but never inside single or double
  // quotes. A quote that never closes leaves the rest as one piece.
  std::size_t start = 0;
  bool single = false;
  bool dbl = false;
  for (std::size_t i = 0; i < command.size();) {
    const char c = command[i];
    if (c == '\\' && !single && i + 1 < command.size()) {
      i += 2;  // A backslash outside single quotes hides the next character.
      continue;
    }
    if (single) {
      if (c == '\'')
        single = false;
      ++i;
      continue;
    }
    if (dbl) {
      if (c == '"')
        dbl = false;
      ++i;
      continue;
    }
    if (c == '\'') {
      single = true;
      ++i;
      continue;
    }
    if (c == '"') {
      dbl = true;
      ++i;
      continue;
    }
    if (c == '&' && i + 1 < command.size() && command[i + 1] == '&') {
      take(command.substr(start, i - start));
      i += 2;
      start = i;
      continue;
    }
    if (c == '|' && i + 1 < command.size() && command[i + 1] == '|') {
      take(command.substr(start, i - start));
      i += 2;
      start = i;
      continue;
    }
    if (c == '|' || c == ';' || c == '\n') {
      take(command.substr(start, i - start));
      ++i;
      start = i;
      continue;
    }
    ++i;
  }
  take(command.substr(start));
  if (single || dbl)
    target.ambiguous = true;
  return target;
}

enum class Walk { kContinue, kStopTrue, kStopFalse };

// Walk the group of tool results newest to oldest, matching each result to its
// own assistant and checking every pairing before it is reported. Report each
// matched call and result to `visit`, which may stop the walk. An unpaired
// history or a user turn answers false.
template<typename Visit>
inline bool WalkCommandResults(
    std::span<const tokenization::ChatMessage> messages, Visit&& visit) {
  using Role = tokenization::ChatRole;
  for (auto end = messages.size(); end > 0;) {
    auto begin = end;
    while (begin && messages[begin - 1].role == Role::kTool)
      --begin;
    if (!begin || begin == end || messages[begin - 1].role != Role::kAssistant)
      return false;
    const auto& calls = messages[begin - 1].tool_calls;
    if (calls.size() != end - begin)
      return false;
    if (calls.size() > 1) {
      std::unordered_set<std::string_view> ids;
      for (const auto& call : calls)
        if (call.id.empty() || !ids.insert(call.id).second)
          return false;
    }
    // Normalization has already placed results in call order. Check the whole
    // group first so a mismatch answers false even after a stop earlier.
    for (auto i = end; i > begin; --i) {
      const auto& output = messages[i - 1];
      const auto& call = calls[i - begin - 1];
      if (call.id.empty() || call.id != output.tool_call_id ||
          (!output.name.empty() && output.name != call.name))
        return false;
    }
    for (auto i = end; i > begin; --i) {
      const auto action = visit(calls[i - begin - 1], messages[i - 1]);
      if (action == Walk::kStopTrue)
        return true;
      if (action == Walk::kStopFalse)
        return false;
    }
    end = begin - 1;
  }
  return true;
}

// Two failures in a row. Ignore unrelated file tools. Stop at a user turn,
// unpaired history or an unknown command result.
inline bool TwoFailures(std::span<const tokenization::ChatMessage> messages) {
  int failures = 0;
  WalkCommandResults(
      messages, [&](const tokenization::ChatMessage::ToolCall& call,
                    const tokenization::ChatMessage& output) {
        if (!Command(call.name))
          return Walk::kContinue;
        if (!output.tool_error && Status(output.content).value_or(0) == 0)
          return Walk::kStopFalse;
        ++failures;
        return failures >= 2 ? Walk::kStopTrue : Walk::kContinue;
      });
  return failures >= 2;
}

// Only revisit a failure when the same target remains unverified.
inline bool SameProgramFailedTwice(
    std::span<const tokenization::ChatMessage> messages) {
  std::optional<Target> newest;
  int seen = 0;
  bool repeated = false;
  WalkCommandResults(
      messages, [&](const tokenization::ChatMessage::ToolCall& call,
                    const tokenization::ChatMessage& output) {
        if (!Command(call.name))
          return Walk::kContinue;
        if (++seen > 12)
          return Walk::kStopFalse;
        const auto status = Status(output.content);
        if (!output.tool_error && !status)
          return Walk::kStopFalse;
        const bool failed = output.tool_error || status.value_or(0) != 0;
        const auto command = CommandText(call);
        if (command.empty())
          return Walk::kStopFalse;
        const auto target = CommandTarget(command);
        if (target.ambiguous)
          return Walk::kStopFalse;
        if (!newest) {
          if (!failed || target.name.empty())
            return Walk::kStopFalse;
          newest = target;
          return Walk::kContinue;
        }
        if (target.name.empty() && !failed)
          return Walk::kContinue;
        repeated = failed && target.Matches(*newest);
        return repeated ? Walk::kStopTrue : Walk::kStopFalse;
      });
  return repeated;
}

inline bool Supported(const MakerProfile* maker) {
  return maker && maker->can_turn_off &&
         maker->model != MakerModel::kNeverThinks &&
         maker->model != MakerModel::kUnspecified;
}

inline bool Configure(std::string_view level, ReasoningOptions* defaults,
                      std::string* error) {
  if (level == "off" || level == "0") {
    defaults->think_when_stuck.reset();
    return true;
  }
  const auto effort = ReasoningEffortFromName(level == "1" ? "high" : level);
  if (!effort) {
    *error =
        "--think-when-stuck expects off, minimal, low, medium, high, "
        "xhigh or max";
    return false;
  }
  defaults->think_when_stuck = effort;
  return true;
}

inline bool Validate(const ReasoningOptions& defaults, std::string* error) {
  if (!defaults.think_when_stuck || Supported(defaults.maker))
    return true;
  *error =
      "--think-when-stuck requires a model that supports both thinking "
      "and switching thinking off";
  return false;
}

// The same-program rule is off unless the operator turns it on.
inline bool SameProgram() {
  const char* v = std::getenv("SUPERROC_THINK_WHEN_STUCK_SAME");
  return v && std::string_view(v) == "1";
}

// A caller can only narrow the operator's policy for its own request.
enum class RecoveryLimit { kDefault, kConsecutive, kOff };

// Settle the operator's fixed level with the normal budget and model mapping.
// Keep the original request for the response header. No state survives the
// turn.
inline void Resolve(const ReasoningOptions& defaults,
                    std::span<const tokenization::ChatMessage> messages,
                    ReasoningOptions* wish,
                    RecoveryLimit limit = RecoveryLimit::kDefault) {
  const bool off = wish->enabled == false || wish->budget_tokens == 0;
  const bool silent =
      !wish->enabled && !wish->effort && !wish->reasoning_strength;
  if (limit == RecoveryLimit::kOff || !defaults.think_when_stuck ||
      !Supported(defaults.maker) || !(off || silent) ||
      wish->budget_tokens.value_or(0) ||
      !(TwoFailures(messages) ||
        (limit == RecoveryLimit::kDefault && SameProgram() &&
         SameProgramFailedTwice(messages)))) {
    ApplyReasoningDefaults(defaults, wish);
    return;
  }
  wish->enabled = true;
  wish->effort = defaults.think_when_stuck;
  wish->budget_tokens.reset();
  wish->reasoning_strength.reset();
  ApplyReasoningDefaults(defaults, wish);
  wish->asked = off ? "off" : "";
  wish->source = ReasoningSource::kStuck;
}

}  // namespace superroc::server::stuck
#endif
