#include "src/core/speculative/numbered_source.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>

#include "src/core/env.hpp"

namespace superroc::speculative {
namespace {

constexpr std::size_t kMinLines = 3;

struct NumberedLine {
  std::uint64_t number{0};
  char separator{0};      ///< '\t', '>' for an arrow, ':' or '|'
  std::string_view rest;  ///< what follows the separator
};

bool Take(std::string_view* text, std::string_view prefix) {
  if (!text->starts_with(prefix))
    return false;
  text->remove_prefix(prefix.size());
  return true;
}

void SkipSpaces(std::string_view* text) {
  text->remove_prefix(std::min(text->find_first_not_of(' '), text->size()));
}

std::optional<NumberedLine> ParseLine(std::string_view line) {
  SkipSpaces(&line);
  NumberedLine out;
  std::size_t digits = 0;
  while (digits < line.size() && line[digits] >= '0' && line[digits] <= '9')
    out.number =
        out.number * 10 + static_cast<std::uint64_t>(line[digits++] - '0');
  if (digits == 0 || digits > 7)
    return std::nullopt;
  line.remove_prefix(digits);
  if (Take(&line, "\t")) {
    out.separator = '\t';
  } else if (Take(&line, "\xE2\x86\x92")) {  // a right arrow
    out.separator = '>';
  } else if (Take(&line, ":")) {
    out.separator = ':';
  } else {
    SkipSpaces(&line);
    if (!Take(&line, "|") && !Take(&line, "\xE2\x94\x82"))  // or a box bar
      return std::nullopt;
    out.separator = '|';
  }
  out.rest = line;
  return out;
}

/// Appends the lines without their numbers. After a colon or a bar, one space
/// belongs to the separator when every line that is not empty has it.
void AppendFile(std::span<const NumberedLine> lines, bool ends_with_newline,
                std::vector<std::string>* out) {
  if (lines.size() < kMinLines)
    return;
  const auto empty = [](std::string_view s) { return s.empty() || s == "\r"; };
  const bool padded =
      (lines[0].separator == ':' || lines[0].separator == '|') &&
      std::ranges::all_of(lines, [&](const NumberedLine& line) {
        return empty(line.rest) || line.rest.front() == ' ';
      });
  std::string file;
  for (const auto& line : lines) {
    auto rest = line.rest;
    if (padded && !empty(rest))
      rest.remove_prefix(1);
    file.append(rest);
    file.push_back('\n');
  }
  if (!ends_with_newline)
    file.pop_back();
  out->push_back(std::move(file));
}

}  // namespace

bool CopiesNumberedFiles() {
  const char* value = core::GetEnv("SUPERROC_LOOKUP_NUMBERED");
  return value == nullptr || std::string_view(value) != "0";
}

bool CopiesEscapedText() {
  const char* value = core::GetEnv("SUPERROC_LOOKUP_ESCAPED");
  return value == nullptr || std::string_view(value) != "0";
}

std::string JsonEscaped(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (const char c : text) {
    const auto u = static_cast<unsigned char>(c);
    switch (c) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (u < 0x20) {
          constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(u >> 4) & 0xF]);
          out.push_back(kHex[u & 0xF]);
        } else {
          out.push_back(c);
        }
        break;
    }
  }
  return out;
}

std::vector<std::string> NumberedFiles(std::string_view text, bool* open) {
  std::vector<std::string> out;
  std::vector<NumberedLine> run;
  bool newline = true;
  while (!text.empty()) {
    const auto end = text.find('\n');
    const auto raw = text.substr(0, end);
    const auto line = ParseLine(raw);
    if (!run.empty() && (!line || line->number != run.back().number + 1 ||
                         line->separator != run.back().separator)) {
      AppendFile(run, /*ends_with_newline=*/true, &out);
      run.clear();
    }
    if (line)
      run.push_back(*line);
    newline = end != std::string_view::npos;
    text.remove_prefix(newline ? end + 1 : text.size());
    if (open != nullptr && text.empty()) {
      const auto first = raw.find_first_not_of(' ');
      *open = !run.empty() ||
              (!newline && (first == std::string_view::npos ||
                            (raw[first] >= '0' && raw[first] <= '9')));
    }
  }
  AppendFile(run, newline, &out);
  return out;
}

void NumberedSource::AddEscaped() {
  if (escaped_)
    return;
  escaped_ = true;
  const std::size_t start =
      history_.size() > kEscapedTokens ? history_.size() - kEscapedTokens : 0;
  const std::string text =
      decode_(std::span<const std::int32_t>(history_).subspan(start));
  for (const auto& file : NumberedFiles(text)) {
    const auto tokens = encode_(JsonEscaped(file));
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    tokens_.push_back(kEnd);
  }
  const auto tokens = encode_(JsonEscaped(text));
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  tokens_.push_back(kEnd);
}

bool NumberedSource::Update(std::span<const std::int32_t> history) {
  // A file cut at the end of the last history is read whole again.
  bool extends =
      history.size() == history_.size()
          ? std::equal(history_.begin(), history_.end(), history.begin())
          : !open_ && history.size() > history_.size() &&
                std::equal(history_.begin(), history_.end(), history.begin());
  if (escaped_) {
    extends = false;
    escaped_ = false;
  }
  std::unordered_map<std::string, std::vector<std::int32_t>> known;
  if (!extends) {
    known.swap(files_);
    history_.clear();
    tokens_.clear();
    open_ = false;
  }
  const auto added = history.subspan(history_.size());
  if (!added.empty()) {
    for (auto& file : NumberedFiles(decode_(added), &open_)) {
      auto entry = files_.find(file);
      if (entry == files_.end()) {
        const auto old = known.find(file);
        auto tokens =
            old == known.end() ? encode_(file) : std::move(old->second);
        entry = files_.emplace(std::move(file), std::move(tokens)).first;
      }
      tokens_.insert(tokens_.end(), entry->second.begin(), entry->second.end());
      tokens_.push_back(kEnd);
    }
    history_.insert(history_.end(), added.begin(), added.end());
  }
  return extends;
}

}  // namespace superroc::speculative
