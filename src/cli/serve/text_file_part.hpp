#ifndef SUPERROC_CLI_SERVE_TEXT_FILE_PART_HPP_
#define SUPERROC_CLI_SERVE_TEXT_FILE_PART_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "src/core/json.hpp"
#include "src/core/utf8.hpp"

namespace superroc::server {

/// Decodes base64 with its padding; line breaks are skipped. Null when the
/// text is anything else.
[[nodiscard]] inline std::optional<std::string> DecodeBase64Text(
    std::string_view input) {
  constexpr std::string_view kDigits =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(input.size() / 4 * 3);
  std::uint32_t bits = 0;
  std::size_t digits = 0;
  std::size_t padding = 0;
  for (const char c : input) {
    if (c == '\n' || c == '\r')
      continue;
    if (c == '=') {
      ++padding;
      continue;
    }
    const auto digit = kDigits.find(c);
    if (digit == std::string_view::npos || padding != 0)
      return std::nullopt;
    bits = bits << 6U | static_cast<std::uint32_t>(digit);
    if (++digits % 4 == 0) {
      for (const unsigned shift : {16U, 8U, 0U})
        out += static_cast<char>(bits >> shift & 0xFFU);
      bits = 0;
    }
  }
  const std::size_t rest = digits % 4;
  if (rest == 1 || padding != (4 - rest) % 4)
    return std::nullopt;
  if (rest >= 2)
    out += static_cast<char>(bits >> (rest == 2 ? 4U : 10U) & 0xFFU);
  if (rest == 3)
    out += static_cast<char>(bits >> 2U & 0xFFU);
  return out;
}

/// Puts a text file that came inside a request into the prompt, with its name,
/// in the form a Messages document has. `file` holds `file_data` (base64, plain
/// or as a data URL) and usually `filename`. What the file is follows from its
/// bytes: many clients send source code as `application/octet-stream`. Returns
/// what is wrong with it, or null.
[[nodiscard]] inline std::optional<std::string> AppendTextFile(
    const json::Value& file, std::string* out) {
  const auto given = [&](const char* key) {
    const auto* value = file.is_object() ? file.find(key) : nullptr;
    return value != nullptr && !value->is_null() ? value : nullptr;
  };
  for (const char* stored : {"file_id", "file_url"})
    if (given(stored) != nullptr)
      return "'" + std::string(stored) +
             "' is not supported: this server stores and fetches no files. "
             "Send the text of the file in 'file_data'";
  const auto* data = given("file_data");
  if (data == nullptr || !data->is_string() || data->str().empty())
    return "a file needs its bytes as base64 in 'file_data'";
  const auto* name = given("filename");
  if (name != nullptr && !name->is_string())
    return "'filename' must be a string";
  std::string title = name != nullptr ? name->str() : std::string();
  std::ranges::replace_if(
      title, [](unsigned char c) { return c < 0x20 || c == 0x7F; }, ' ');
  const std::string label = title.empty() ? "the file" : "'" + title + "'";

  std::string_view encoded = data->str();
  if (encoded.starts_with("data:")) {
    const auto comma = encoded.find(',');
    std::string header(encoded.substr(0, std::min(comma, encoded.size())));
    std::ranges::transform(header, header.begin(), [](unsigned char c) {
      return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32)
                                  : static_cast<char>(c);
    });
    if (comma == std::string_view::npos || !header.ends_with(";base64"))
      return "the data URL of " + label + " must be base64-encoded";
    encoded.remove_prefix(comma + 1);
  }
  auto text = DecodeBase64Text(encoded);
  if (!text)
    return "'file_data' of " + label + " is not valid base64";
  if (text->starts_with("%PDF-"))
    return label + " is a PDF, which this server does not read: send its text";
  if (text->starts_with("\xEF\xBB\xBF"))
    text->erase(0, 3);
  if (text->find('\0') != std::string::npos ||
      core::Utf8Decoder{}.Push(*text, true) != *text)
    return label +
           " is not a text file in UTF-8. Text, Markdown, CSV, JSON "
           "and source code can be read";

  // The file stands on lines of its own, so that its text does not run into
  // what the user wrote around it.
  const auto new_line = [&] {
    if (!out->empty() && out->back() != '\n')
      *out += '\n';
  };
  new_line();
  *out += "<document>\n";
  if (!title.empty())
    *out += "<title>" + title + "</title>\n";
  *out += *text;
  new_line();
  *out += "</document>\n";
  return std::nullopt;
}

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_TEXT_FILE_PART_HPP_
