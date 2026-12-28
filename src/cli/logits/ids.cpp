#include "src/cli/logits/ids.hpp"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>

#include "src/core/json.hpp"

namespace superroc::cli::logits {
namespace {

std::string LineError(std::size_t line, std::string_view why) {
  return "line " + std::to_string(line) + ": " + std::string(why);
}

bool FirstNonSpace(std::string_view text, char* out) {
  for (unsigned char c : text) {
    if (!std::isspace(c)) {
      *out = static_cast<char>(c);
      return true;
    }
  }
  return false;
}

bool JsonId(const json::Value& v, std::size_t vocab, std::int32_t* id) {
  if (!v.is_number()) {
    return false;
  }
  const double x = v.as_double(-1);
  if (!(x >= 0 && x < static_cast<double>(vocab) && x == std::floor(x))) {
    return false;
  }
  *id = static_cast<std::int32_t>(x);
  return true;
}

bool ParseJsonLine(std::string_view line, std::size_t line_no,
                   std::size_t index, std::size_t vocab, Text* text,
                   std::string* error) {
  json::Value doc;
  try {
    doc = json::parse(line);
  } catch (const std::exception&) {
    *error = LineError(line_no, "not a JSON object");
    return false;
  }
  if (!doc.is_object()) {
    *error = LineError(line_no, "not a JSON object");
    return false;
  }
  const json::Value* ids = doc.find("ids");
  if (ids == nullptr || !ids->is_array()) {
    *error = LineError(line_no, "missing ids");
    return false;
  }
  text->w = static_cast<std::int64_t>(index);
  if (const json::Value* w = doc.find("w")) {
    if (!w->is_number()) {
      *error = LineError(line_no, "w is not an integer");
      return false;
    }
    const double x = w->as_double(0);
    if (x != std::floor(x) || x < 0 ||
        x > static_cast<double>(std::numeric_limits<std::int64_t>::max())) {
      *error = LineError(line_no, "w is not an integer");
      return false;
    }
    text->w = static_cast<std::int64_t>(x);
  }
  text->ids.clear();
  text->ids.reserve(ids->size());
  for (const json::Value& item : ids->items()) {
    std::int32_t id = 0;
    if (!JsonId(item, vocab, &id)) {
      *error = LineError(line_no, "id is outside the vocabulary");
      return false;
    }
    text->ids.push_back(id);
  }
  if (text->ids.empty()) {
    *error = LineError(line_no, "ids is empty");
    return false;
  }
  return true;
}

bool ParsePlainLine(std::string_view line, std::size_t line_no,
                    std::size_t index, std::size_t vocab, Text* text,
                    std::string* error) {
  std::istringstream in{std::string(line)};
  std::int64_t count = 0;
  if (!(in >> count) || count < 1) {
    *error = LineError(line_no, "count is missing or not positive");
    return false;
  }
  text->w = static_cast<std::int64_t>(index);
  text->ids.clear();
  text->ids.reserve(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) {
    std::int64_t id = 0;
    if (!(in >> id)) {
      *error = LineError(line_no, "count does not match the ids");
      return false;
    }
    if (id < 0 || static_cast<std::uint64_t>(id) >= vocab) {
      *error = LineError(line_no, "id is outside the vocabulary");
      return false;
    }
    text->ids.push_back(static_cast<std::int32_t>(id));
  }
  std::string extra;
  if (in >> extra) {
    *error = LineError(line_no, "count does not match the ids");
    return false;
  }
  return true;
}

}  // namespace

bool ParseIds(std::istream& in, std::size_t vocab, std::vector<Text>* texts,
              std::string* error) {
  texts->clear();
  std::string data((std::istreambuf_iterator<char>(in)),
                   std::istreambuf_iterator<char>());
  char first = 0;
  if (!FirstNonSpace(data, &first)) {
    *error = "line 1: input is empty";
    return false;
  }
  const bool json_form = first == '{';
  std::unordered_set<std::int64_t> names;
  std::istringstream lines(data);
  std::size_t line_no = 0;
  std::size_t index = 0;
  for (std::string line; std::getline(lines, line);) {
    ++line_no;
    char mark = 0;
    if (!FirstNonSpace(line, &mark)) {
      continue;
    }
    Text text;
    const bool ok =
        json_form ? ParseJsonLine(line, line_no, index, vocab, &text, error)
                  : ParsePlainLine(line, line_no, index, vocab, &text, error);
    if (!ok) {
      return false;
    }
    if (!names.insert(text.w).second) {
      *error = LineError(line_no, "name is not unique");
      return false;
    }
    texts->push_back(std::move(text));
    ++index;
  }
  if (texts->empty()) {
    *error = "line 1: input is empty";
    return false;
  }
  return true;
}

}  // namespace superroc::cli::logits
