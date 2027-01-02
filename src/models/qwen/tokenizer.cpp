#include "src/models/qwen/tokenizer.hpp"

#include <unicode/bytestream.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/control_tokens.hpp"

namespace superroc::tokenization {

namespace {

std::string FormatHexByteToken(std::uint8_t byte_val) {
  char buf[8];
  static_cast<void>(std::snprintf(buf, sizeof(buf), "<0x%02X>", byte_val));
  return {buf};
}

constexpr int HexCharToInt(char c) noexcept {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  return -1;
}

std::string ByteToGpt2Utf8(std::uint8_t b) {
  static const auto b2u_map = []() {
    std::array<std::string, 256> table;
    for (int i = '!'; i <= '~'; ++i) {
      table[i] = std::string(1, static_cast<char>(i));
    }
    for (int i = 161; i <= 172; ++i) {
      char buf[3] = {static_cast<char>(0xC0 | (i >> 6)),
                     static_cast<char>(0x80 | (i & 0x3F)), 0};
      table[i] = buf;
    }
    for (int i = 174; i <= 255; ++i) {
      char buf[3] = {static_cast<char>(0xC0 | (i >> 6)),
                     static_cast<char>(0x80 | (i & 0x3F)), 0};
      table[i] = buf;
    }
    int n = 0;
    for (int i = 0; i < 256; ++i) {
      if ((i < '!' || i > '~') && (i < 161 || i > 172) &&
          (i < 174 || i > 255)) {
        const int cp = 256 + n;
        char buf[3] = {static_cast<char>(0xC0 | (cp >> 6)),
                       static_cast<char>(0x80 | (cp & 0x3F)), 0};
        table[i] = buf;
        ++n;
      }
    }
    return table;
  }();
  return b2u_map[b];
}

std::string UnescapeGpt2Bytes(std::string_view text) {
  static const auto u2b_map = []() {
    std::unordered_map<char32_t, std::uint8_t> m;
    for (int b = '!'; b <= '~'; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    for (int b = 161; b <= 172; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    for (int b = 174; b <= 255; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if ((b < '!' || b > '~') && (b < 161 || b > 172) &&
          (b < 174 || b > 255)) {
        m[static_cast<char32_t>(256 + n)] = static_cast<std::uint8_t>(b);
        ++n;
      }
    }
    return m;
  }();

  std::string result;
  result.reserve(text.size());

  std::size_t i = 0;
  while (i < text.size()) {
    const auto b0 = static_cast<unsigned char>(text[i]);
    char32_t cp = b0;
    std::size_t len = 1;

    if ((b0 & 0xE0) == 0xC0 && i + 1 < text.size()) {
      cp =
          ((b0 & 0x1F) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3F);
      len = 2;
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < text.size()) {
      cp = ((b0 & 0x0F) << 12) |
           ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
           (static_cast<unsigned char>(text[i + 2]) & 0x3F);
      len = 3;
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < text.size()) {
      cp = ((b0 & 0x07) << 18) |
           ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) |
           ((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) |
           (static_cast<unsigned char>(text[i + 3]) & 0x3F);
      len = 4;
    }

    auto it = u2b_map.find(cp);
    if (it != u2b_map.end()) {
      result.push_back(static_cast<char>(it->second));
    } else {
      result.append(text.substr(i, len));
    }
    i += len;
  }

  return result;
}

/// Gemma 4 tokens spell a space as U+2581 (three bytes). Decode turns every
/// occurrence back into an ASCII space; every other byte stays as stored.
std::string UnescapeGemma4Spaces(std::string_view text) {
  constexpr std::string_view kSpace = "\xE2\x96\x81";
  std::string result;
  result.reserve(text.size());
  std::size_t i = 0;
  while (i < text.size()) {
    if (text.substr(i).starts_with(kSpace)) {
      result.push_back(' ');
      i += kSpace.size();
    } else {
      result.push_back(text[i]);
      ++i;
    }
  }
  return result;
}

struct Utf8CodePoint {
  UChar32 value{0};
  std::size_t length{1};
};

Utf8CodePoint DecodeUtf8(std::string_view text, std::size_t offset) noexcept {
  const auto first = static_cast<std::uint8_t>(text[offset]);
  if (first < 0x80U) {
    return {.value = first, .length = 1};
  }

  std::size_t length = 0;
  UChar32 value = 0;
  if ((first & 0xE0U) == 0xC0U) {
    length = 2;
    value = static_cast<UChar32>(first & 0x1FU);
  } else if ((first & 0xF0U) == 0xE0U) {
    length = 3;
    value = static_cast<UChar32>(first & 0x0FU);
  } else if ((first & 0xF8U) == 0xF0U) {
    length = 4;
    value = static_cast<UChar32>(first & 0x07U);
  } else {
    return {.value = first, .length = 1};
  }
  if (offset + length > text.size()) {
    return {.value = first, .length = 1};
  }
  for (std::size_t index = 1; index < length; ++index) {
    const auto byte = static_cast<std::uint8_t>(text[offset + index]);
    if ((byte & 0xC0U) != 0x80U) {
      return {.value = first, .length = 1};
    }
    value = static_cast<UChar32>((value << 6U) | (byte & 0x3FU));
  }
  return {.value = value, .length = length};
}

bool IsUnicodeLetter(UChar32 value) noexcept {
  return (U_GET_GC_MASK(value) & U_GC_L_MASK) != 0;
}

bool IsUnicodeLetterOrMark(UChar32 value) noexcept {
  return (U_GET_GC_MASK(value) & (U_GC_L_MASK | U_GC_M_MASK)) != 0;
}

bool IsUnicodeMark(UChar32 value) noexcept {
  return (U_GET_GC_MASK(value) & U_GC_M_MASK) != 0;
}

bool IsUnicodeNumber(UChar32 value) noexcept {
  const auto category = static_cast<UCharCategory>(u_charType(value));
  return category == U_DECIMAL_DIGIT_NUMBER || category == U_LETTER_NUMBER ||
         category == U_OTHER_NUMBER;
}

bool IsUnicodeWhitespace(UChar32 value) noexcept {
  return u_isUWhiteSpace(value) != 0;
}

bool IsNewline(UChar32 value) noexcept {
  return value == '\r' || value == '\n';
}

// Flint tokenizer.json: [一-龥぀-ゟ゠-ヿ]
bool IsFlintCjk(UChar32 value) noexcept {
  return (value >= 0x4E00 && value <= 0x9FA5) ||
         (value >= 0x3040 && value <= 0x309F) ||
         (value >= 0x30A0 && value <= 0x30FF);
}

std::size_t Qwen35ContractionEnd(std::string_view text,
                                 std::size_t offset) noexcept {
  if (text[offset] != '\'') {
    return offset;
  }
  constexpr std::array<std::string_view, 7> kSuffixes = {
      "s", "t", "re", "ve", "m", "ll", "d",
  };
  for (const std::string_view suffix : kSuffixes) {
    std::size_t end = offset + 1;
    bool matches = true;
    for (const char letter : suffix) {
      if (end == text.size()) {
        matches = false;
        break;
      }
      const auto next = DecodeUtf8(text, end);
      if (u_foldCase(next.value, U_FOLD_CASE_DEFAULT) != letter) {
        matches = false;
        break;
      }
      end += next.length;
    }
    if (matches) {
      return end;
    }
  }
  return offset;
}

std::size_t Qwen35PieceEnd(std::string_view text, std::size_t offset) {
  if (const std::size_t contraction = Qwen35ContractionEnd(text, offset);
      contraction != offset) {
    return contraction;
  }

  const Utf8CodePoint first = DecodeUtf8(text, offset);
  if (IsUnicodeLetterOrMark(first.value)) {
    std::size_t end = offset + first.length;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeLetterOrMark(next.value)) {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (!IsNewline(first.value) && !IsUnicodeLetter(first.value) &&
      !IsUnicodeNumber(first.value) && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (IsUnicodeLetterOrMark(next.value)) {
      std::size_t end = offset + first.length + next.length;
      while (end < text.size()) {
        const Utf8CodePoint letter = DecodeUtf8(text, end);
        if (!IsUnicodeLetterOrMark(letter.value)) {
          break;
        }
        end += letter.length;
      }
      return end;
    }
  }

  if (IsUnicodeNumber(first.value)) {
    return offset + first.length;
  }

  std::size_t punctuation_start = offset;
  if (first.value == ' ' && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (!IsUnicodeWhitespace(next.value) &&
        !IsUnicodeLetterOrMark(next.value) && !IsUnicodeNumber(next.value)) {
      punctuation_start += first.length;
    }
  }
  const Utf8CodePoint punctuation = DecodeUtf8(text, punctuation_start);
  if (!IsUnicodeWhitespace(punctuation.value) &&
      !IsUnicodeLetterOrMark(punctuation.value) &&
      !IsUnicodeNumber(punctuation.value)) {
    std::size_t end = punctuation_start;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeWhitespace(next.value) ||
          IsUnicodeLetterOrMark(next.value) || IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsNewline(next.value)) {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (IsUnicodeWhitespace(first.value)) {
    std::size_t end = offset;
    std::size_t last_start = offset;
    std::size_t last_newline_end = offset;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeWhitespace(next.value)) {
        break;
      }
      last_start = end;
      end += next.length;
      if (IsNewline(next.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != offset) {
      return last_newline_end;
    }
    // \s+(?!\S) consumes all trailing whitespace, but backtracks one
    // codepoint before non-whitespace so the next piece can own its prefix.
    return end < text.size() && last_start > offset ? last_start : end;
  }

  return offset + first.length;
}

// LFM2: LLAMA3 pre-tokenizer piece split, implementing the regex
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
// ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+ as a copy of Qwen35PieceEnd
// with IsUnicodeLetter (not LetterOrMark) for the letter runs and the
// punctuation tests, and up-to-3 digits like Llama4PieceEnd.
std::size_t Llama3PieceEnd(std::string_view text, std::size_t offset) {
  if (const std::size_t contraction = Qwen35ContractionEnd(text, offset);
      contraction != offset) {
    return contraction;
  }

  const Utf8CodePoint first = DecodeUtf8(text, offset);
  if (IsUnicodeLetter(first.value)) {
    std::size_t end = offset + first.length;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeLetter(next.value)) {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (!IsNewline(first.value) && !IsUnicodeLetter(first.value) &&
      !IsUnicodeNumber(first.value) && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (IsUnicodeLetter(next.value)) {
      std::size_t end = offset + first.length + next.length;
      while (end < text.size()) {
        const Utf8CodePoint letter = DecodeUtf8(text, end);
        if (!IsUnicodeLetter(letter.value)) {
          break;
        }
        end += letter.length;
      }
      return end;
    }
  }

  if (IsUnicodeNumber(first.value)) {
    std::size_t end = offset;
    std::size_t count = 0;
    while (end < text.size() && count < 3) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
      ++count;
    }
    return end;
  }

  std::size_t punctuation_start = offset;
  if (first.value == ' ' && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (!IsUnicodeWhitespace(next.value) && !IsUnicodeLetter(next.value) &&
        !IsUnicodeNumber(next.value)) {
      punctuation_start += first.length;
    }
  }
  const Utf8CodePoint punctuation = DecodeUtf8(text, punctuation_start);
  if (!IsUnicodeWhitespace(punctuation.value) &&
      !IsUnicodeLetter(punctuation.value) &&
      !IsUnicodeNumber(punctuation.value)) {
    std::size_t end = punctuation_start;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeWhitespace(next.value) || IsUnicodeLetter(next.value) ||
          IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsNewline(next.value)) {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (IsUnicodeWhitespace(first.value)) {
    std::size_t end = offset;
    std::size_t last_start = offset;
    std::size_t last_newline_end = offset;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeWhitespace(next.value)) {
        break;
      }
      last_start = end;
      end += next.length;
      if (IsNewline(next.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != offset) {
      return last_newline_end;
    }
    // \s+(?!\S) consumes all trailing whitespace, but backtracks one
    // codepoint before non-whitespace so the next piece can own its prefix.
    return end < text.size() && last_start > offset ? last_start : end;
  }

  return offset + first.length;
}

// GLIMMER: llama4 selects LLAMA_VOCAB_PRE_TYPE_GPT4O in the fork
// (llama-vocab.cpp). Leftmost alternative wins. Contractions are a suffix of
// a letter piece, not a leading alternative.
bool IsLetterNotAsciiLower(UChar32 value) noexcept {
  return IsUnicodeLetter(value) && !(value >= U'a' && value <= U'z');
}

bool IsLetterNotAsciiUpper(UChar32 value) noexcept {
  return IsUnicodeLetter(value) && !(value >= U'A' && value <= U'Z');
}

std::size_t Gpt4oPrefixEnd(std::string_view text, std::size_t offset) noexcept {
  if (offset >= text.size()) {
    return offset;
  }
  const Utf8CodePoint cp = DecodeUtf8(text, offset);
  if (!IsNewline(cp.value) && !IsUnicodeLetter(cp.value) &&
      !IsUnicodeNumber(cp.value)) {
    return offset + cp.length;
  }
  return offset;
}

std::size_t Gpt4oAlt1End(std::string_view text, std::size_t start) {
  // Uncapped. A 256-cut stack missed a long non-lowercase run before a
  // lowercase tail (300 uppercase letters + "abc").
  std::vector<std::size_t> cuts;
  cuts.push_back(start);
  std::size_t pos = start;
  while (pos < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, pos);
    if (!IsLetterNotAsciiLower(cp.value)) {
      break;
    }
    pos += cp.length;
    cuts.push_back(pos);
  }
  for (std::size_t take = cuts.size(); take-- > 0;) {
    std::size_t end = cuts[take];
    std::size_t nlower = 0;
    while (end < text.size()) {
      const Utf8CodePoint cp = DecodeUtf8(text, end);
      if (!IsLetterNotAsciiUpper(cp.value)) {
        break;
      }
      end += cp.length;
      ++nlower;
    }
    if (nlower >= 1) {
      return Qwen35ContractionEnd(text, end);
    }
    if (take == 0) {
      break;
    }
  }
  return start;
}

std::size_t Gpt4oAlt2End(std::string_view text, std::size_t start) noexcept {
  std::size_t end = start;
  std::size_t nupper = 0;
  while (end < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, end);
    if (!IsLetterNotAsciiLower(cp.value)) {
      break;
    }
    end += cp.length;
    ++nupper;
  }
  if (nupper == 0) {
    return start;
  }
  while (end < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, end);
    if (!IsLetterNotAsciiUpper(cp.value)) {
      break;
    }
    end += cp.length;
  }
  return Qwen35ContractionEnd(text, end);
}

std::size_t Llama4PieceEnd(std::string_view text, std::size_t offset) {
  if (offset >= text.size()) {
    return offset;
  }
  const std::size_t prefixed = Gpt4oPrefixEnd(text, offset);
  if (prefixed != offset) {
    const std::size_t alt1 = Gpt4oAlt1End(text, prefixed);
    if (alt1 != prefixed) {
      return alt1;
    }
    const std::size_t alt2 = Gpt4oAlt2End(text, prefixed);
    if (alt2 != prefixed) {
      return alt2;
    }
  }
  const std::size_t alt1 = Gpt4oAlt1End(text, offset);
  if (alt1 != offset) {
    return alt1;
  }
  const std::size_t alt2 = Gpt4oAlt2End(text, offset);
  if (alt2 != offset) {
    return alt2;
  }

  const Utf8CodePoint first = DecodeUtf8(text, offset);
  if (IsUnicodeNumber(first.value)) {
    std::size_t end = offset;
    std::size_t count = 0;
    while (end < text.size() && count < 3) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
      ++count;
    }
    return end;
  }

  std::size_t punctuation_start = offset;
  if (first.value == ' ' && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (!IsUnicodeWhitespace(next.value) && !IsUnicodeLetter(next.value) &&
        !IsUnicodeNumber(next.value)) {
      punctuation_start += first.length;
    }
  }
  const Utf8CodePoint punctuation = DecodeUtf8(text, punctuation_start);
  if (!IsUnicodeWhitespace(punctuation.value) &&
      !IsUnicodeLetter(punctuation.value) &&
      !IsUnicodeNumber(punctuation.value)) {
    std::size_t end = punctuation_start;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeWhitespace(next.value) || IsUnicodeLetter(next.value) ||
          IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsNewline(next.value) && next.value != '/') {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (IsUnicodeWhitespace(first.value)) {
    std::size_t end = offset;
    std::size_t last_start = offset;
    std::size_t last_newline_end = offset;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeWhitespace(next.value)) {
        break;
      }
      last_start = end;
      end += next.length;
      if (IsNewline(next.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != offset) {
      return last_newline_end;
    }
    return end < text.size() && last_start > offset ? last_start : end;
  }

  return offset + first.length;
}

// Tekken pre-split (tokenizer.ggml.pre = "tekken-num3"): the stock words
// rule, digits grouped by three from the right, punctuation and whitespace,
// in that alternation order. The word rule differs from the GPT-4o split
// above in its letter classes: every letter or mark except ASCII a-z is
// upper-ish, every letter or mark except ASCII A-Z is lower-ish, so a
// non-ASCII lowercase letter stays upper-ish. There is no contraction
// suffix.
bool IsMarkOrLetterNotAsciiLower(UChar32 value) noexcept {
  return IsUnicodeLetterOrMark(value) && !(value >= U'a' && value <= U'z');
}

bool IsMarkOrLetterNotAsciiUpper(UChar32 value) noexcept {
  return IsUnicodeLetterOrMark(value) && !(value >= U'A' && value <= U'Z');
}

// <upperish>*<lowerish>+ with the longest upper-ish prefix that still leaves
// one lower-ish code point. No contraction suffix.
std::size_t TekkenAlt1End(std::string_view text, std::size_t start) {
  std::vector<std::size_t> cuts;
  cuts.push_back(start);
  std::size_t pos = start;
  while (pos < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, pos);
    if (!IsMarkOrLetterNotAsciiLower(cp.value)) {
      break;
    }
    pos += cp.length;
    cuts.push_back(pos);
  }
  for (std::size_t take = cuts.size(); take-- > 0;) {
    std::size_t end = cuts[take];
    std::size_t nlower = 0;
    while (end < text.size()) {
      const Utf8CodePoint cp = DecodeUtf8(text, end);
      if (!IsMarkOrLetterNotAsciiUpper(cp.value)) {
        break;
      }
      end += cp.length;
      ++nlower;
    }
    if (nlower >= 1) {
      return end;
    }
    if (take == 0) {
      break;
    }
  }
  return start;
}

// <upperish>+<lowerish>*.
std::size_t TekkenAlt2End(std::string_view text, std::size_t start) noexcept {
  std::size_t end = start;
  std::size_t nupper = 0;
  while (end < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, end);
    if (!IsMarkOrLetterNotAsciiLower(cp.value)) {
      break;
    }
    end += cp.length;
    ++nupper;
  }
  if (nupper == 0) {
    return start;
  }
  while (end < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, end);
    if (!IsMarkOrLetterNotAsciiUpper(cp.value)) {
      break;
    }
    end += cp.length;
  }
  return end;
}

// \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): the smallest group of one to three
// digits that leaves a multiple of three digits behind it.
std::size_t TekkenNumberEnd(std::string_view text,
                            std::size_t offset) noexcept {
  std::size_t run_end = offset;
  std::size_t count = 0;
  while (run_end < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, run_end);
    if (!IsUnicodeNumber(cp.value)) {
      break;
    }
    run_end += cp.length;
    ++count;
  }
  if (count == 0) {
    return offset;
  }
  const std::size_t take = ((count - 1) % 3) + 1;
  std::size_t end = offset;
  for (std::size_t k = 0; k < take; ++k) {
    end += DecodeUtf8(text, end).length;
  }
  return end;
}

std::size_t TekkenNum3PieceEnd(std::string_view text, std::size_t offset) {
  if (offset >= text.size()) {
    return offset;
  }
  const std::size_t prefixed = Gpt4oPrefixEnd(text, offset);
  if (prefixed != offset) {
    if (const std::size_t alt = TekkenAlt1End(text, prefixed);
        alt != prefixed) {
      return alt;
    }
    if (const std::size_t alt = TekkenAlt2End(text, prefixed);
        alt != prefixed) {
      return alt;
    }
  }
  if (const std::size_t alt = TekkenAlt1End(text, offset); alt != offset) {
    return alt;
  }
  if (const std::size_t alt = TekkenAlt2End(text, offset); alt != offset) {
    return alt;
  }

  const Utf8CodePoint first = DecodeUtf8(text, offset);
  if (IsUnicodeNumber(first.value)) {
    return TekkenNumberEnd(text, offset);
  }

  std::size_t punctuation_start = offset;
  if (first.value == ' ' && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (!IsUnicodeWhitespace(next.value) && !IsUnicodeLetter(next.value) &&
        !IsUnicodeNumber(next.value)) {
      punctuation_start += first.length;
    }
  }
  const Utf8CodePoint punctuation = DecodeUtf8(text, punctuation_start);
  if (!IsUnicodeWhitespace(punctuation.value) &&
      !IsUnicodeLetter(punctuation.value) &&
      !IsUnicodeNumber(punctuation.value)) {
    std::size_t end = punctuation_start;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeWhitespace(next.value) || IsUnicodeLetter(next.value) ||
          IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsNewline(next.value) && next.value != '/') {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (IsUnicodeWhitespace(first.value)) {
    std::size_t end = offset;
    std::size_t last_start = offset;
    std::size_t last_newline_end = offset;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeWhitespace(next.value)) {
        break;
      }
      last_start = end;
      end += next.length;
      if (IsNewline(next.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != offset) {
      return last_newline_end;
    }
    return end < text.size() && last_start > offset ? last_start : end;
  }

  return offset + first.length;
}

std::vector<std::string> TekkenNum3Pieces(std::string_view text) {
  std::vector<std::string> pieces;
  std::size_t offset = 0;
  while (offset < text.size()) {
    const std::size_t end = TekkenNum3PieceEnd(text, offset);
    if (end <= offset) {
      break;
    }
    pieces.emplace_back(text.substr(offset, end - offset));
    offset = end;
  }
  return pieces;
}

// Flint Sequence: Split \p{N}{1,3} Isolated, then CJK/kana Isolated, then
// the existing GPT-4o / kLlama4 split on each remaining piece.
std::vector<std::string> FlintPieces(std::string_view text) {
  std::vector<std::string> after_num;
  std::size_t i = 0;
  while (i < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, i);
    if (IsUnicodeNumber(cp.value)) {
      std::size_t end = i;
      std::size_t count = 0;
      while (end < text.size() && count < 3) {
        const Utf8CodePoint next = DecodeUtf8(text, end);
        if (!IsUnicodeNumber(next.value)) {
          break;
        }
        end += next.length;
        ++count;
      }
      after_num.emplace_back(text.substr(i, end - i));
      i = end;
      continue;
    }
    std::size_t end = i + cp.length;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    after_num.emplace_back(text.substr(i, end - i));
    i = end;
  }

  std::vector<std::string> after_cjk;
  after_cjk.reserve(after_num.size());
  for (const std::string& piece : after_num) {
    const std::string_view view = piece;
    std::size_t j = 0;
    while (j < view.size()) {
      const Utf8CodePoint cp = DecodeUtf8(view, j);
      if (IsFlintCjk(cp.value)) {
        std::size_t end = j;
        while (end < view.size()) {
          const Utf8CodePoint next = DecodeUtf8(view, end);
          if (!IsFlintCjk(next.value)) {
            break;
          }
          end += next.length;
        }
        after_cjk.emplace_back(view.substr(j, end - j));
        j = end;
        continue;
      }
      std::size_t end = j + cp.length;
      while (end < view.size()) {
        const Utf8CodePoint next = DecodeUtf8(view, end);
        if (IsFlintCjk(next.value)) {
          break;
        }
        end += next.length;
      }
      after_cjk.emplace_back(view.substr(j, end - j));
      j = end;
    }
  }

  std::vector<std::string> out;
  out.reserve(after_cjk.size());
  for (const std::string& piece : after_cjk) {
    const std::string_view view = piece;
    std::size_t offset = 0;
    while (offset < view.size()) {
      const std::size_t end = Llama4PieceEnd(view, offset);
      if (end <= offset) {
        break;
      }
      out.emplace_back(view.substr(offset, end - offset));
      offset = end;
    }
  }
  return out;
}

// MiniCPM5 (tokenizer.ggml.pre = "minicpm5"): two passes, in order.
// 1. \p{N}{1,3} — left-to-right groups of at most three numbers, gaps kept.
// 2. The GPT-2 regex with \p{N}+ on each piece. Number pieces are already
//    length 1-3 and the gaps contain no numbers, so Llama3PieceEnd (which
//    caps a number run at 3) is that second pass. No space cleaning.
std::vector<std::string> MiniCpm5Pieces(std::string_view text) {
  std::vector<std::string> after_num;
  std::size_t i = 0;
  while (i < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, i);
    if (IsUnicodeNumber(cp.value)) {
      std::size_t end = i;
      std::size_t count = 0;
      while (end < text.size() && count < 3) {
        const Utf8CodePoint next = DecodeUtf8(text, end);
        if (!IsUnicodeNumber(next.value)) {
          break;
        }
        end += next.length;
        ++count;
      }
      after_num.emplace_back(text.substr(i, end - i));
      i = end;
      continue;
    }
    std::size_t end = i + cp.length;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    after_num.emplace_back(text.substr(i, end - i));
    i = end;
  }

  std::vector<std::string> out;
  out.reserve(after_num.size());
  for (const std::string& piece : after_num) {
    std::size_t offset = 0;
    while (offset < piece.size()) {
      const std::size_t end = Llama3PieceEnd(piece, offset);
      if (end <= offset) {
        break;
      }
      out.emplace_back(piece.substr(offset, end - offset));
      offset = end;
    }
  }
  return out;
}

// North Mini Code (tokenizer.ggml.pre = "cohere2moe"): the reference
// engine's TINY_AYA split, in two passes. Pass 1 groups each \p{N} run by
// three from the right (1234567 -> 1, 234, 567), gaps kept. Pass 2 is
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//     (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?
// |
// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(...)?
// | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// on each pass-1 piece. No NFC, no space cleaning, no ignore_merges.
bool IsCohereUpperish(UChar32 value) noexcept {
  const auto type = u_charType(value);
  return type == U_UPPERCASE_LETTER || type == U_TITLECASE_LETTER ||
         type == U_MODIFIER_LETTER || type == U_OTHER_LETTER ||
         IsUnicodeMark(value);
}

bool IsCohereLowerish(UChar32 value) noexcept {
  const auto type = u_charType(value);
  return type == U_LOWERCASE_LETTER || type == U_MODIFIER_LETTER ||
         type == U_OTHER_LETTER || IsUnicodeMark(value);
}

std::size_t CohereAlt1End(std::string_view text, std::size_t start) {
  // Upperish prefix lengths, longest first: the prefix may shrink so the
  // lowerish run keeps at least one code point.
  std::vector<std::size_t> cuts;
  cuts.push_back(start);
  std::size_t pos = start;
  while (pos < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, pos);
    if (!IsCohereUpperish(cp.value)) {
      break;
    }
    pos += cp.length;
    cuts.push_back(pos);
  }
  for (std::size_t take = cuts.size(); take-- > 0;) {
    std::size_t end = cuts[take];
    std::size_t nlower = 0;
    while (end < text.size()) {
      const Utf8CodePoint cp = DecodeUtf8(text, end);
      if (!IsCohereLowerish(cp.value)) {
        break;
      }
      end += cp.length;
      ++nlower;
    }
    if (nlower >= 1) {
      return Qwen35ContractionEnd(text, end);
    }
    if (take == 0) {
      break;
    }
  }
  return start;
}

std::size_t CohereAlt2End(std::string_view text, std::size_t start) noexcept {
  std::size_t end = start;
  std::size_t nupper = 0;
  while (end < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, end);
    if (!IsCohereUpperish(cp.value)) {
      break;
    }
    end += cp.length;
    ++nupper;
  }
  if (nupper == 0) {
    return start;
  }
  while (end < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, end);
    if (!IsCohereLowerish(cp.value)) {
      break;
    }
    end += cp.length;
  }
  return Qwen35ContractionEnd(text, end);
}

std::size_t Cohere2MoePieceEnd(std::string_view text, std::size_t offset) {
  if (offset >= text.size()) {
    return offset;
  }
  const std::size_t prefixed = Gpt4oPrefixEnd(text, offset);
  if (prefixed != offset) {
    if (const std::size_t alt = CohereAlt1End(text, prefixed);
        alt != prefixed) {
      return alt;
    }
    if (const std::size_t alt = CohereAlt2End(text, prefixed);
        alt != prefixed) {
      return alt;
    }
  }
  if (const std::size_t alt = CohereAlt1End(text, offset); alt != offset) {
    return alt;
  }
  if (const std::size_t alt = CohereAlt2End(text, offset); alt != offset) {
    return alt;
  }

  const Utf8CodePoint first = DecodeUtf8(text, offset);
  if (IsUnicodeNumber(first.value)) {
    std::size_t end = offset;
    std::size_t count = 0;
    while (end < text.size() && count < 3) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
      ++count;
    }
    return end;
  }

  std::size_t punctuation_start = offset;
  if (first.value == ' ' && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (!IsUnicodeWhitespace(next.value) && !IsUnicodeLetter(next.value) &&
        !IsUnicodeNumber(next.value)) {
      punctuation_start += first.length;
    }
  }
  const Utf8CodePoint punctuation = DecodeUtf8(text, punctuation_start);
  if (!IsUnicodeWhitespace(punctuation.value) &&
      !IsUnicodeLetter(punctuation.value) &&
      !IsUnicodeNumber(punctuation.value)) {
    std::size_t end = punctuation_start;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeWhitespace(next.value) || IsUnicodeLetter(next.value) ||
          IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsNewline(next.value) && next.value != '/') {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (IsUnicodeWhitespace(first.value)) {
    std::size_t end = offset;
    std::size_t last_start = offset;
    std::size_t last_newline_end = offset;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeWhitespace(next.value)) {
        break;
      }
      last_start = end;
      end += next.length;
      if (IsNewline(next.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != offset) {
      return last_newline_end;
    }
    return end < text.size() && last_start > offset ? last_start : end;
  }

  return offset + first.length;
}

std::vector<std::string> Cohere2MoePieces(std::string_view text) {
  std::vector<std::string> after_num;
  std::size_t i = 0;
  while (i < text.size()) {
    const Utf8CodePoint cp = DecodeUtf8(text, i);
    if (IsUnicodeNumber(cp.value)) {
      std::size_t run_end = i;
      std::size_t count = 0;
      while (run_end < text.size()) {
        const Utf8CodePoint next = DecodeUtf8(text, run_end);
        if (!IsUnicodeNumber(next.value)) {
          break;
        }
        run_end += next.length;
        ++count;
      }
      std::size_t at = i;
      const std::size_t first = count % 3;
      if (first != 0) {
        std::size_t end = at;
        for (std::size_t k = 0; k < first; ++k) {
          end += DecodeUtf8(text, end).length;
        }
        after_num.emplace_back(text.substr(at, end - at));
        at = end;
      }
      while (at < run_end) {
        std::size_t end = at;
        for (int k = 0; k < 3; ++k) {
          end += DecodeUtf8(text, end).length;
        }
        after_num.emplace_back(text.substr(at, end - at));
        at = end;
      }
      i = run_end;
      continue;
    }
    std::size_t end = i + cp.length;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    after_num.emplace_back(text.substr(i, end - i));
    i = end;
  }

  std::vector<std::string> out;
  out.reserve(after_num.size());
  for (const std::string& piece : after_num) {
    std::size_t offset = 0;
    while (offset < piece.size()) {
      const std::size_t end = Cohere2MoePieceEnd(piece, offset);
      if (end <= offset) {
        break;
      }
      out.emplace_back(piece.substr(offset, end - offset));
      offset = end;
    }
  }
  return out;
}

// Raon-1 mini pre-tokenizer (tokenizer.ggml.pre = "raon"), the regex
//   ?[CJK]+
// | ?(?:(?:(?![CJK])\p{L})\p{M}*)+(?: (?:(?:(?![CJK])\p{L})\p{M}*)+)*
// | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
// | ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+ | \s+(?!\S) | \s+
// with CJK = U+4E00..U+9FA5, U+3040..U+309F, U+30A0..U+30FF, as a code-point
// walk: a CJK run is its own piece, a letter run keeps its marks and may span
// single spaces, digits are grouped by three from the right, punctuation takes
// the trailing newlines and slashes. The reference engine splits the same way
// (unicode_regex_split_custom_raon) because it has no regex engine for the
// pattern either; the alternatives are tried in this order at every position.
// The HF tokenizer applies an NFC normalizer before the split, and so does the
// reference engine for this pre type.
std::vector<std::string> RaonPieces(std::string_view text) {
  std::string normalized;
  if (std::ranges::any_of(text,
                          [](unsigned char byte) { return byte >= 0x80; })) {
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfc = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status)) {
      throw std::runtime_error("could not initialize NFC normalization");
    }
    icu::StringByteSink<std::string> sink(&normalized);
    nfc->normalizeUTF8(0, icu::StringPiece(text), sink, nullptr, status);
    if (U_FAILURE(status)) {
      throw std::runtime_error("NFC normalization failed");
    }
    text = normalized;
  }

  // One entry per code point with its byte offset in `text`. A malformed
  // sequence reads as U+FFFD one byte at a time, like the reference engine's
  // unicode_cpts_from_utf8, so nothing is dropped.
  struct CodePoint {
    UChar32 value;
    std::size_t offset;
  };
  std::vector<CodePoint> cps;
  cps.reserve(text.size());
  for (std::size_t offset = 0; offset < text.size();) {
    const auto first = static_cast<std::uint8_t>(text[offset]);
    const Utf8CodePoint cp = DecodeUtf8(text, offset);
    // DecodeUtf8 hands back a malformed sequence as its lead byte alone; the
    // reference engine reads U+FFFD there and steps one byte.
    bool valid = cp.length > 1 || first < 0x80;
    if (cp.length > 1) {
      // Overlong, surrogate and out-of-range encodings are rejected too.
      valid = cp.value <= 0x10FFFF &&
              !(cp.value >= 0xD800 && cp.value <= 0xDFFF) &&
              (cp.length == 2   ? cp.value >= 0x80
               : cp.length == 3 ? cp.value >= 0x800
                                : cp.value >= 0x10000);
    }
    if (!valid) {
      cps.push_back({0xFFFD, offset});
      offset += 1;
      continue;
    }
    cps.push_back({cp.value, offset});
    offset += cp.length;
  }
  const std::size_t n = cps.size();
  constexpr UChar32 kOutOfRange = -1;

  auto at = [&](std::size_t i) -> UChar32 {
    return i < n ? cps[i].value : kOutOfRange;
  };
  // [一-龥぀-ゟ゠-ヿ]
  auto is_cjk = [&](std::size_t i) {
    const UChar32 v = at(i);
    return (v >= 0x4E00 && v <= 0x9FA5) || (v >= 0x3040 && v <= 0x30FF);
  };
  // (?![CJK])\p{L}
  auto is_letter = [&](std::size_t i) {
    return i < n && IsUnicodeLetter(cps[i].value) && !is_cjk(i);
  };
  auto is_mark = [&](std::size_t i) {
    return i < n && IsUnicodeMark(cps[i].value);
  };
  auto is_number = [&](std::size_t i) {
    return i < n && IsUnicodeNumber(cps[i].value);
  };
  auto is_whitespace = [&](std::size_t i) {
    return i < n && IsUnicodeWhitespace(cps[i].value);
  };
  // [^\s\p{L}\p{N}]; CJK letters count as letters here.
  auto is_punct = [&](std::size_t i) {
    return i < n && !is_whitespace(i) && !IsUnicodeLetter(cps[i].value) &&
           !is_number(i);
  };

  std::vector<std::string> pieces;
  std::size_t prev_end = 0;
  // Emits code points [prev_end, end) as one piece.
  auto add_token = [&](std::size_t end) {
    if (end > prev_end) {
      const std::size_t begin_byte = cps[prev_end].offset;
      const std::size_t end_byte = end < n ? cps[end].offset : text.size();
      pieces.emplace_back(text.substr(begin_byte, end_byte - begin_byte));
    }
    prev_end = end;
  };

  for (std::size_t pos = 0; pos < n;) {
    const UChar32 c = at(pos);
    // The CJK, letter and punctuation alternatives take one leading space.
    std::size_t pos2 = pos + (c == ' ' ? 1 : 0);

    // ' ?[CJK]+'
    if (is_cjk(pos2)) {
      do {
        pos2++;
      } while (is_cjk(pos2));
      add_token(pos2);
      pos = pos2;
      continue;
    }

    // ' ?(?:(?:(?![CJK])\p{L})\p{M}*)+(?: (?:(?:(?![CJK])\p{L})\p{M}*)+)*'
    if (is_letter(pos2)) {
      while (true) {
        pos2++;
        while (is_mark(pos2)) {
          pos2++;
        }
        if (is_letter(pos2)) {
          continue;
        }
        // A single space joins two letter runs.
        if (at(pos2) == ' ' && is_letter(pos2 + 1)) {
          pos2++;
          continue;
        }
        break;
      }
      add_token(pos2);
      pos = pos2;
      continue;
    }

    // '\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))': groups of three from the right.
    if (is_number(pos)) {
      std::size_t count = 0;
      while (is_number(pos + count)) {
        ++count;
      }
      std::size_t current = pos;
      const std::size_t remainder = count % 3;
      if (remainder > 0) {
        add_token(current + remainder);
        current += remainder;
      }
      while (current < pos + count) {
        add_token(current + 3);
        current += 3;
      }
      pos += count;
      continue;
    }

    // ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
    if (is_punct(pos2)) {
      do {
        pos2++;
      } while (is_punct(pos2));
      UChar32 c2 = at(pos2);
      while (c2 == '\r' || c2 == '\n' || c2 == '/') {
        c2 = at(++pos2);
      }
      add_token(pos2);
      pos = pos2;
      continue;
    }

    // '\s*[\r\n]+': whitespace up to and including the last newline of the run.
    std::size_t num_ws = 0;
    std::size_t last_newline_end = 0;
    while (is_whitespace(pos + num_ws)) {
      const UChar32 c2 = at(pos + num_ws);
      if (c2 == '\r' || c2 == '\n') {
        last_newline_end = pos + num_ws + 1;
      }
      num_ws++;
    }
    if (last_newline_end > 0) {
      pos = last_newline_end;
      add_token(pos);
      continue;
    }
    // '\s+(?!\S)': all but the last space before a non-space.
    if (num_ws > 1 && at(pos + num_ws) != kOutOfRange) {
      pos += num_ws - 1;
      add_token(pos);
      continue;
    }
    // '\s+'
    if (num_ws > 0) {
      pos += num_ws;
      add_token(pos);
      continue;
    }

    // No alternative matched: one code point on its own.
    add_token(++pos);
  }
  return pieces;
}

// --- Hy4.1 Flash (tokenizer.ggml.pre "hy_v4") ---
//
// The tokenizer.json of Hy4.1 Flash has a pre_tokenizer that is a Sequence of
// three Splits (each Isolated, each one applied to the pieces of the one
// before it) and a ByteLevel:
//   1. \p{N}{1,3}
//   2. [一-龥぀-ゟ゠-ヿ]+
//   3. [!\"#$%&'()*+,\-./:;<=>?@\[\]\\^_`{|}~][A-Za-z]+
//      |[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//      | ?[\p{P}\p{S}]+[\r\n]*
//      |\s*[\r\n]+
//      |\s+(?!\S)
//      |\s+
// The ByteLevel part is the byte-to-unicode table the BPE works on, so it
// needs no code here.

// The control words of every public Hy4 file start with "<｜hy_start:",
// the fullwidth bar of U+FF5C among them. No other family spells them so.
constexpr std::string_view kHy4ControlPrefix =
    "<"
    "\xEF\xBD\x9C"
    "hy_start:";

bool IsUnicodePunctuation(UChar32 value) noexcept {
  const auto category = static_cast<UCharCategory>(u_charType(value));
  return category == U_CONNECTOR_PUNCTUATION ||
         category == U_DASH_PUNCTUATION || category == U_START_PUNCTUATION ||
         category == U_END_PUNCTUATION || category == U_INITIAL_PUNCTUATION ||
         category == U_FINAL_PUNCTUATION || category == U_OTHER_PUNCTUATION;
}

bool IsUnicodeSymbol(UChar32 value) noexcept {
  const auto category = static_cast<UCharCategory>(u_charType(value));
  return category == U_MATH_SYMBOL || category == U_CURRENCY_SYMBOL ||
         category == U_MODIFIER_SYMBOL || category == U_OTHER_SYMBOL;
}

// Hy4.1 Flash's CJK ranges, the same as the Flint tokenizer's.
bool IsHy4Cjk(UChar32 value) noexcept {
  return (value >= 0x4E00 && value <= 0x9FA5) ||
         (value >= 0x3040 && value <= 0x309F) ||
         (value >= 0x30A0 && value <= 0x30FF);
}

// The ASCII punctuation of the third pattern's first alternative.
bool IsHy4AsciiPunct(char value) noexcept {
  switch (value) {
    case '!':
    case '"':
    case '#':
    case '$':
    case '%':
    case '&':
    case '\'':
    case '(':
    case ')':
    case '*':
    case '+':
    case ',':
    case '-':
    case '.':
    case '/':
    case ':':
    case ';':
    case '<':
    case '=':
    case '>':
    case '?':
    case '@':
    case '[':
    case '\\':
    case ']':
    case '^':
    case '_':
    case '`':
    case '{':
    case '|':
    case '}':
    case '~':
      return true;
    default:
      return false;
  }
}

bool IsHy4AsciiLetter(char value) noexcept {
  return (value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z');
}

// The pieces of an Isolated split: every match is a piece of its own and the
// text between two matches is a piece as well.
template<typename MatchEnd>
std::vector<std::string> Hy4IsolatedSplit(std::string_view text,
                                          MatchEnd match_end) {
  std::vector<std::string> pieces;
  std::size_t pos = 0;
  std::size_t gap = 0;
  while (pos < text.size()) {
    const std::size_t end = match_end(text, pos);
    if (end == std::string_view::npos || end <= pos) {
      // No match here: one code point on its own.
      pos += DecodeUtf8(text, pos).length;
      continue;
    }
    if (gap < pos) {
      pieces.emplace_back(text.substr(gap, pos - gap));
    }
    pieces.emplace_back(text.substr(pos, end - pos));
    pos = end;
    gap = end;
  }
  if (gap < text.size()) {
    pieces.emplace_back(text.substr(gap));
  }
  return pieces;
}

// \p{N}{1,3}: the digits in groups of at most three, from the left.
std::size_t Hy4NumberEnd(std::string_view text, std::size_t pos) {
  const std::size_t size = text.size();
  std::size_t end = pos;
  std::size_t count = 0;
  while (end < size && count < 3) {
    const auto cp = DecodeUtf8(text, end);
    if (!IsUnicodeNumber(cp.value)) {
      break;
    }
    end += cp.length;
    ++count;
  }
  return end;
}

// [一-龥぀-ゟ゠-ヿ]+: the runs of CJK and kana.
std::size_t Hy4CjkEnd(std::string_view text, std::size_t pos) {
  const std::size_t size = text.size();
  std::size_t end = pos;
  while (end < size) {
    const auto cp = DecodeUtf8(text, end);
    if (!IsHy4Cjk(cp.value)) {
      break;
    }
    end += cp.length;
  }
  return end;
}

// The end of the third pattern's match at `pos`, or npos when the pattern
// does not match there. The alternation is tried in the order of the file and
// the first alternative that matches wins.
std::size_t Hy4PatternEnd(std::string_view text, std::size_t pos) {
  const std::size_t size = text.size();
  const auto letter_run = [&](std::size_t from) {
    std::size_t end = from;
    while (end < size) {
      const auto cp = DecodeUtf8(text, end);
      if (!IsUnicodeLetterOrMark(cp.value)) {
        break;
      }
      end += cp.length;
    }
    return end;
  };
  const auto punct_run = [&](std::size_t from) {
    std::size_t end = from;
    while (end < size) {
      const auto cp = DecodeUtf8(text, end);
      if (!IsUnicodePunctuation(cp.value) && !IsUnicodeSymbol(cp.value)) {
        break;
      }
      end += cp.length;
    }
    return end;
  };
  const auto newline_run = [&](std::size_t from) {
    std::size_t end = from;
    while (end < size && (text[end] == '\r' || text[end] == '\n')) {
      ++end;
    }
    return end;
  };

  // [!\"#$%&'()*+,\-./:;<=>?@\[\]\\^_`{|}~][A-Za-z]+
  if (pos < size && IsHy4AsciiPunct(text[pos])) {
    std::size_t end = pos + 1;
    while (end < size && IsHy4AsciiLetter(text[end])) {
      ++end;
    }
    if (end > pos + 1) {
      return end;
    }
  }

  // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
  if (pos < size) {
    const auto cp = DecodeUtf8(text, pos);
    if (cp.value != '\r' && cp.value != '\n' && !IsUnicodeLetter(cp.value) &&
        !IsUnicodePunctuation(cp.value) && !IsUnicodeSymbol(cp.value)) {
      const std::size_t end = letter_run(pos + cp.length);
      if (end > pos + cp.length) {
        return end;
      }
    }
    const std::size_t end = letter_run(pos);
    if (end > pos) {
      return end;
    }
  }

  //  ?[\p{P}\p{S}]+[\r\n]*
  if (pos < size) {
    if (text[pos] == ' ') {
      const std::size_t run = punct_run(pos + 1);
      if (run > pos + 1) {
        return newline_run(run);
      }
    }
    const std::size_t run = punct_run(pos);
    if (run > pos) {
      return newline_run(run);
    }
  }

  // \s*[\r\n]+ | \s+(?!\S) | \s+
  std::size_t run_end = pos;
  std::size_t last_space = std::string_view::npos;
  std::size_t last_newline_end = std::string_view::npos;
  while (run_end < size) {
    const auto cp = DecodeUtf8(text, run_end);
    if (!IsUnicodeWhitespace(cp.value)) {
      break;
    }
    last_space = run_end;
    if (cp.value == '\r' || cp.value == '\n') {
      last_newline_end = run_end + cp.length;
    }
    run_end += cp.length;
  }
  if (last_newline_end != std::string_view::npos) {
    // \s*[\r\n]+ ends after the last newline of the run.
    return last_newline_end;
  }
  if (run_end > pos) {
    if (run_end == size) {
      // \s+(?!\S): the run reaches the end of the text.
      return run_end;
    }
    if (last_space > pos) {
      // \s+(?!\S): all of the run but its last space.
      return last_space;
    }
    // \s+: one space before a non-space, where \s+(?!\S) cannot match.
    return run_end;
  }
  return std::string_view::npos;
}

// The three splits of Hy4.1 Flash, each one on the pieces of the one before.
std::vector<std::string> Hy4Pieces(std::string_view text) {
  std::vector<std::string> pieces = Hy4IsolatedSplit(text, Hy4NumberEnd);
  std::vector<std::string> after_cjk;
  after_cjk.reserve(pieces.size());
  for (const std::string& piece : pieces) {
    const auto part = Hy4IsolatedSplit(piece, Hy4CjkEnd);
    after_cjk.insert(after_cjk.end(), part.begin(), part.end());
  }
  std::vector<std::string> result;
  result.reserve(after_cjk.size());
  for (const std::string& piece : after_cjk) {
    const auto part = Hy4IsolatedSplit(piece, Hy4PatternEnd);
    result.insert(result.end(), part.begin(), part.end());
  }
  return result;
}

}  // namespace

std::unique_ptr<QwenTokenizer> QwenTokenizer::CreateFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  const auto token_views =
      reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  if (token_views.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "GGUF metadata missing 'tokenizer.ggml.tokens'";
    }
    return nullptr;
  }

  std::vector<std::string> tokens;
  tokens.reserve(token_views.size());
  for (const auto& tv : token_views) {
    tokens.emplace_back(tv);
  }

  const auto merge_views =
      reader.GetMetadataStringArray("tokenizer.ggml.merges");
  std::vector<std::string> merges;
  merges.reserve(merge_views.size());
  for (const auto& mv : merge_views) {
    merges.emplace_back(mv);
  }

  // Gemma 4 names its BPE in tokenizer.ggml.model (there is no
  // tokenizer.ggml.pre entry in the artifact).
  const auto tokenizer_model = reader.GetMetadataString("tokenizer.ggml.model");
  const bool is_gemma4 =
      tokenizer_model.has_value() && *tokenizer_model == "gemma4";

  std::unordered_map<std::string, TokenId> special_tokens;
  // Dynamic lookup of special tokens from GGUF vocabulary table
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const auto& t = tokens[i];
    if (t == kEndOfText || t == kImStart || t == kImEnd || t == "<tool_call>" ||
        t == "</tool_call>" || t == "<tool_response>" ||
        t == "</tool_response>" || t == "<think>" || t == "</think>" ||
        t == "<arg_key>" || t == "</arg_key>" || t == "<arg_value>" ||
        t == "</arg_value>" || t == "<tools>" || t == "</tools>" ||
        t == "<tts_pad>" || t == "<tts_text_bos>" || t == "<tts_text_eod>" ||
        t == "<tts_text_bos_single>" || t == kObjectRefStart ||
        t == kObjectRefEnd || t == kVisionStart || t == kVisionEnd ||
        t == kImagePad || t == kVideoPad || t == kQuadStart || t == kQuadEnd ||
        (t.size() >= 4 && t.starts_with("<|") && t.ends_with("|>")) ||
        // Hy4.1 Flash writes its turn markers with the fullwidth bar of
        // U+FF5C: "<｜hy_start:...｜>".
        (t.size() >= 9 && t.starts_with("<\xEF\xBD\x9C") &&
         t.ends_with("\xEF\xBD\x9C>")) ||
        t.starts_with("<atem:") || t.starts_with("</atem:")) {  // GLIMMER
      special_tokens[t] = static_cast<TokenId>(i);
    }
  }
  // GLIMMER: bos/eos/pad must stay one token when the renderer emits them.
  const auto mark_id = [&](std::optional<std::uint32_t> id) {
    if (id.has_value() && *id < tokens.size()) {
      special_tokens[tokens[*id]] = *id;
    }
  };
  mark_id(reader.GetMetadataUint32("tokenizer.ggml.bos_token_id"));
  mark_id(reader.GetMetadataUint32("tokenizer.ggml.eos_token_id"));
  mark_id(reader.GetMetadataUint32("tokenizer.ggml.padding_token_id"));
  // GGUF token_type 3 (CONTROL) is a special token in the reference engine
  // even when its spelling matches no pattern above (North Mini Code:
  // <MASK_TOKEN>, <EOS_TOKEN>, <UNK> beside <PAD>/<BOS_TOKEN>).
  // Only this family: the same pre names as the split below.
  const auto token_pre = reader.GetMetadataString("tokenizer.ggml.pre");
  if (token_pre == std::optional<std::string_view>{"cohere2moe"} ||
      token_pre == std::optional<std::string_view>{"tiny_aya"}) {
    const auto token_types =
        reader.GetMetadataUintArray("tokenizer.ggml.token_type");
    for (std::size_t index = 0; index < token_types.size(); ++index) {
      if (token_types[index] == 3U && index < tokens.size()) {
        special_tokens[tokens[index]] = static_cast<TokenId>(index);
      }
    }
  }

  // Hy4.1 Flash: the control words (<think:...>, <tool_call:...>,
  // <arg_key:...>, ...) are the file's control tokens, matched before BPE.
  if (reader.GetMetadataString("tokenizer.ggml.pre") ==
      std::optional<std::string_view>{"hy_v4"}) {
    const auto token_types =
        reader.GetMetadataUintArray("tokenizer.ggml.token_type");
    for (std::size_t index = 0; index < token_types.size(); ++index) {
      if (token_types[index] == 3U && index < tokens.size()) {
        special_tokens[tokens[index]] = static_cast<TokenId>(index);
      }
    }
  }

  // Gemma 4: the file's token_type array marks control (3), user-defined (4)
  // and unknown (2) entries. They are matched before BPE, and the template's
  // turn markers (<|turn>, <turn|>, <|channel>, ...) are exactly these.
  if (is_gemma4) {
    const auto token_types =
        reader.GetMetadataUintArray("tokenizer.ggml.token_type");
    for (std::size_t i = 0; i < token_types.size() && i < tokens.size(); ++i) {
      const std::uint64_t type = token_types[i];
      if (type == 2 || type == 3 || type == 4) {
        special_tokens[tokens[i]] = static_cast<TokenId>(i);
      }
    }
  }

  auto tokenizer =
      CreateFromVocabulary(tokens, merges, special_tokens, error_msg);
  if (tokenizer == nullptr) {
    return nullptr;
  }
  if (is_gemma4) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kGemma4;
    // The first pass ran before the mode was known; rebuild the byte table
    // from the file's `<0xXX>` spellings.
    tokenizer->InitializeByteTokens(true);
    // Official generation ends on both <eos> and <turn|>. A converter
    // stores one id and may re-type <eos> as normal, so <eos> is found
    // by name and <turn|> by control type and name.
    const auto eos_id = tokenizer->FindVocabToken("<eos>");
    if (!eos_id.has_value()) {
      if (error_msg != nullptr) {
        *error_msg = "gemma4 tokenizer missing special token <eos>";
      }
      return nullptr;
    }
    const auto turn_id = tokenizer->FindSpecialToken("<turn|>");
    if (!turn_id.has_value()) {
      if (error_msg != nullptr) {
        *error_msg = "gemma4 tokenizer missing special token <turn|>";
      }
      return nullptr;
    }
    tokenizer->gemma4_stop_ids_[0] = *eos_id;
    tokenizer->gemma4_stop_ids_[1] = *turn_id;
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
             std::optional<std::string_view>{"qwen35"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kQwen35;
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
             std::optional<std::string_view>{"qwen4"}) {
    // Qwen4 uses the same Unicode split regex as qwen35 with
    // ignore_merges=true and no NFC normalization (llama.cpp qwen4).
    tokenizer->pre_tokenizer_ = PreTokenizer::kQwen4;
    tokenizer->ignore_merges_ = true;
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
             std::optional<std::string_view>{"llama4"}) {  // GLIMMER
    tokenizer->pre_tokenizer_ = PreTokenizer::kLlama4;
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
             std::optional<std::string_view>{"lfm2"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kLlama3;
    tokenizer->ignore_merges_ = true;
    tokenizer->add_bos_token_ = true;
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
             std::optional<std::string_view>{"flint"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kFlint;
    constexpr std::array<std::string_view, 3> kFlintStopNames{
        "<|user|>", "<|observation|>", "<|developer|>"};
    for (std::size_t i = 0; i < kFlintStopNames.size(); ++i) {
      const auto id = tokenizer->FindSpecialToken(kFlintStopNames[i]);
      if (!id.has_value()) {
        if (error_msg != nullptr) {
          *error_msg = "flint tokenizer missing special token " +
                       std::string(kFlintStopNames[i]);
        }
        return nullptr;
      }
      tokenizer->flint_stop_ids_[i] = *id;
    }
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
             std::optional<std::string_view>{"minicpm5"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kMiniCpm5;
    tokenizer->ignore_merges_ = true;
    constexpr std::array<std::string_view, 2> kMiniCpm5StopNames{"<|im_end|>",
                                                                 "</s>"};
    for (std::size_t i = 0; i < kMiniCpm5StopNames.size(); ++i) {
      const auto id = tokenizer->FindSpecialToken(kMiniCpm5StopNames[i]);
      if (!id.has_value()) {
        if (error_msg != nullptr) {
          *error_msg = "minicpm5 tokenizer missing special token " +
                       std::string(kMiniCpm5StopNames[i]);
        }
        return nullptr;
      }
      tokenizer->minicpm5_stop_ids_[i] = *id;
    }
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
                 std::optional<std::string_view>{"cohere2moe"} ||
             reader.GetMetadataString("tokenizer.ggml.pre") ==
                 std::optional<std::string_view>{"tiny_aya"}) {
    // North Mini Code: the stock file spells the pre "cohere2moe", the
    // seat file "tiny_aya"; the reference engine maps both to its
    // TINY_AYA split (see Cohere2MoePieces). The GGUF eos (255001,
    // <|END_OF_TURN_TOKEN|>) is the stop; no extra stop list.
    tokenizer->pre_tokenizer_ = PreTokenizer::kCohere2Moe;
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
             std::optional<std::string_view>{"inkling2"}) {
    // INK: the GPT-4o split under another name. add_bos_token_ stays whatever
    // tokenizer.ggml.add_bos_token says (false for Inkling 2), so the turn
    // framing arrives only through the chat render.
    tokenizer->pre_tokenizer_ = PreTokenizer::kInkling2;
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
             std::optional<std::string_view>{"raon"}) {
    // Raon-1 mini: no BOS, ChatML framing arrives through the chat render.
    tokenizer->pre_tokenizer_ = PreTokenizer::kRaon;
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
             std::optional<std::string_view>{"tekken-num3"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kTekkenNum3;
  } else if (reader.GetMetadataString("tokenizer.ggml.pre") ==
             std::optional<std::string_view>{"hy_v4"}) {
    // Hy4.1 Flash: the numbers, the CJK runs and the GPT-4o pattern, each
    // one on the pieces of the one before it.
    tokenizer->pre_tokenizer_ = PreTokenizer::kHy4;
  } else if (const auto pre =  // audit
             reader.GetMetadataString("tokenizer.ggml.pre")) {
    std::fprintf(stderr,
                 "superroc tokenizer: unknown tokenizer.ggml.pre '%.*s'; using "
                 "whole-text BPE (no pre-split)\n",
                 static_cast<int>(pre->size()), pre->data());
  }
  if (const auto add_bos =
          reader.GetMetadataBool("tokenizer.ggml.add_bos_token")) {  // GLIMMER
    tokenizer->add_bos_token_ = *add_bos;
  }
  // Stop on <|eot|>. Do not read eom into the stop set.
  if (const auto eot =
          reader.GetMetadataUint32("tokenizer.ggml.eot_token_id")) {
    tokenizer->eot_token_id_ = *eot;
  }
  if (auto it = special_tokens.find("<|tts_eos|>"); it != special_tokens.end())
    tokenizer->speech_end_token_id_ = it->second;

  if (auto eos = reader.GetMetadataUint32("tokenizer.ggml.eos_token_id")) {
    tokenizer->eos_token_id_ = *eos;
  } else if (auto it = special_tokens.find(std::string(kImEnd));
             it != special_tokens.end()) {
    tokenizer->eos_token_id_ = it->second;
  } else if (auto it = special_tokens.find(std::string(kEndOfText));
             it != special_tokens.end()) {
    tokenizer->eos_token_id_ = it->second;
  }

  if (auto bos = reader.GetMetadataUint32("tokenizer.ggml.bos_token_id")) {
    tokenizer->bos_token_id_ = *bos;
  } else if (auto it = special_tokens.find(std::string(kImStart));
             it != special_tokens.end()) {
    tokenizer->bos_token_id_ = it->second;
  }

  if (auto pad = reader.GetMetadataUint32("tokenizer.ggml.padding_token_id")) {
    tokenizer->pad_token_id_ = *pad;
  } else if (auto it = special_tokens.find(std::string(kEndOfText));
             it != special_tokens.end()) {
    tokenizer->pad_token_id_ = it->second;
  }

  return tokenizer;
}

std::unique_ptr<QwenTokenizer> QwenTokenizer::CreateFromVocabulary(
    std::span<const std::string> tokens, std::span<const std::string> merges,
    const std::unordered_map<std::string, TokenId>& special_tokens,
    std::string* error_msg, VocabularyLoadOptions load_options) {
  if (tokens.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "Vocabulary cannot be empty";
    }
    return nullptr;
  }

  auto tokenizer = std::unique_ptr<QwenTokenizer>(new QwenTokenizer());
  tokenizer->id_to_token_.reserve(tokens.size());
  tokenizer->token_to_id_.reserve(tokens.size());

  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tokenizer->id_to_token_.push_back(tokens[i]);
    tokenizer->token_to_id_[tokens[i]] = static_cast<TokenId>(i);
  }

  // Parse BPE merges
  tokenizer->merge_ranks_.reserve(merges.size());
  for (std::uint32_t rank = 0; rank < merges.size(); ++rank) {
    const auto& merge = merges[rank];
    const auto space_pos = merge.find(' ');
    if (space_pos == std::string::npos) {
      continue;
    }
    const std::string part1 = merge.substr(0, space_pos);
    const std::string part2 = merge.substr(space_pos + 1);

    auto it1 = tokenizer->token_to_id_.find(part1);
    auto it2 = tokenizer->token_to_id_.find(part2);
    if (it1 != tokenizer->token_to_id_.end() &&
        it2 != tokenizer->token_to_id_.end()) {
      // The merged token is fixed by the pair, so resolve it once here
      // instead of rebuilding the string on every merge.
      const auto merged = tokenizer->token_to_id_.find(part1 + part2);
      tokenizer->merge_ranks_[{it1->second, it2->second}] = {
          .rank = rank,
          .token = merged != tokenizer->token_to_id_.end() ? merged->second
                                                           : kInvalidTokenId,
      };
    }
  }

  // Register special tokens
  tokenizer->special_token_list_.reserve(special_tokens.size());
  for (const auto& [name, id] : special_tokens) {
    tokenizer->special_token_list_.emplace_back(name, id);
    tokenizer->special_token_to_id_[name] = id;
    tokenizer->is_special_token_[id] = true;
    if (id < tokenizer->id_to_token_.size()) {
      tokenizer->id_to_token_[id] = name;
      tokenizer->token_to_id_[name] = id;
    }
  }
  for (const auto& [name, id] : special_tokens) {
    if (name.empty())
      continue;
    auto& shapes =
        tokenizer->special_shapes_[static_cast<unsigned char>(name.front())];
    auto at = std::ranges::find(shapes, name.size(), &SpecialShape::length);
    if (at == shapes.end())
      at = shapes.insert(shapes.end(), SpecialShape{.length = name.size()});
    at->last.set(static_cast<unsigned char>(name.back()));
    tokenizer->longest_special_ =
        std::max(tokenizer->longest_special_, name.size());
  }
  for (auto& shapes : tokenizer->special_shapes_)
    std::ranges::sort(shapes, std::ranges::greater{}, &SpecialShape::length);

  // Hy4.1 Flash (tokenizer.ggml.pre "hy_v4"): the vocabulary holds the
  // control words "<｜hy_start:...｜>", which no other family spells
  // that way, so the split is taken from the vocabulary itself.
  for (const std::string& token : tokens) {
    if (token.starts_with(kHy4ControlPrefix)) {
      tokenizer->pre_tokenizer_ = PreTokenizer::kHy4;
      break;
    }
  }

  tokenizer->endoftext_token_id_ =
      tokenizer->FindSpecialToken(kEndOfText).value_or(kInvalidTokenId);
  tokenizer->eos_token_id_ = tokenizer->FindSpecialToken(kImEnd).value_or(
      tokenizer->endoftext_token_id_);
  tokenizer->bos_token_id_ =
      tokenizer->FindSpecialToken(kImStart).value_or(kInvalidTokenId);
  tokenizer->pad_token_id_ = tokenizer->endoftext_token_id_;
  tokenizer->InitializeByteTokens(load_options.eager_decoded_tokens);
  return tokenizer;
}

void QwenTokenizer::InitializeByteTokens(bool eager_decoded_tokens) {
  const bool gemma4 = pre_tokenizer_ == PreTokenizer::kGemma4;
  byte_token_values_.clear();
  for (std::size_t b = 0; b < 256; ++b) {
    const auto byte_val = static_cast<std::uint8_t>(b);
    if (gemma4) {
      // Gemma 4 byte tokens are the SPM-style `<0xXX>` entries. A GPT-2
      // byte-to-Unicode mapping would pick up real text tokens such as "Ā".
      const auto hex_it = token_to_id_.find(FormatHexByteToken(byte_val));
      if (hex_it != token_to_id_.end()) {
        byte_tokens_[b] = hex_it->second;
        byte_token_values_[hex_it->second] = byte_val;
      } else {
        const std::string direct_char(1, static_cast<char>(byte_val));
        const auto direct_it = token_to_id_.find(direct_char);
        byte_tokens_[b] = direct_it != token_to_id_.end() ? direct_it->second
                                                          : kInvalidTokenId;
      }
      continue;
    }
    const std::string gpt2_utf8 = ByteToGpt2Utf8(byte_val);
    auto it = token_to_id_.find(gpt2_utf8);
    if (it != token_to_id_.end()) {
      byte_tokens_[b] = it->second;
    } else {
      const std::string direct_char(1, static_cast<char>(byte_val));
      auto direct_it = token_to_id_.find(direct_char);
      if (direct_it != token_to_id_.end()) {
        byte_tokens_[b] = direct_it->second;
      } else {
        const std::string hex_token = FormatHexByteToken(byte_val);
        auto hex_it = token_to_id_.find(hex_token);
        if (hex_it != token_to_id_.end()) {
          byte_tokens_[b] = hex_it->second;
        } else {
          byte_tokens_[b] = kInvalidTokenId;
        }
      }
    }
  }

  if (eager_decoded_tokens) {
    id_to_decoded_token_.resize(id_to_token_.size());
    for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
      if (is_special_token_.contains(static_cast<TokenId>(i))) {
        id_to_decoded_token_[i] = id_to_token_[i];
        continue;
      }
      const auto& tok = id_to_token_[i];
      if (gemma4) {
        const auto byte_it = byte_token_values_.find(static_cast<TokenId>(i));
        if (byte_it != byte_token_values_.end()) {
          id_to_decoded_token_[i] =
              std::string(1, static_cast<char>(byte_it->second));
          continue;
        }
        id_to_decoded_token_[i] = UnescapeGemma4Spaces(tok);
        continue;
      }
      if (tok.size() == 6 && tok.starts_with("<0x") && tok.ends_with('>')) {
        const int h1 = HexCharToInt(tok[3]);
        const int h2 = HexCharToInt(tok[4]);
        if (h1 >= 0 && h2 >= 0) {
          const auto byte_val = static_cast<std::uint8_t>((h1 << 4) | h2);
          id_to_decoded_token_[i] = std::string(1, static_cast<char>(byte_val));
          continue;
        }
      }
      id_to_decoded_token_[i] = UnescapeGpt2Bytes(tok);
    }
  }
}

std::optional<TokenId> QwenTokenizer::TryIgnoreMergesToken(
    std::string_view piece) const {
  if (!ignore_merges_) {
    return std::nullopt;
  }
  std::string s;
  s.reserve(piece.size() * 2);
  for (const unsigned char c : piece) {
    const TokenId byte_id = byte_tokens_[c];
    if (byte_id == kInvalidTokenId) {
      return std::nullopt;
    }
    s += id_to_token_[byte_id];
  }
  if (const auto it = token_to_id_.find(s); it != token_to_id_.end()) {
    return it->second;
  }
  return std::nullopt;
}

std::vector<TokenId> QwenTokenizer::BpeMergeChunk(
    std::string_view chunk) const {
  if (chunk.empty()) {
    return {};
  }

  // Initial tokenization at byte level
  std::vector<TokenId> word_tokens;
  word_tokens.reserve(chunk.size());

  for (const unsigned char c : chunk) {
    const TokenId tid = byte_tokens_[c];
    if (tid != kInvalidTokenId) {
      word_tokens.push_back(tid);
    }
  }

  if (word_tokens.size() <= 1) {
    return word_tokens;
  }

  // Merge the lowest-ranked adjacent pair repeatedly, leftmost first on a
  // tie. Rescanning the whole word per merge is quadratic in the piece, and
  // pre-tokenizer pieces are unbounded (a run of letters or of spaces is one
  // piece), so hold the symbols in a linked list and the candidate pairs in a
  // heap. Stale entries are discarded when popped.
  constexpr std::size_t kNoSymbol = std::numeric_limits<std::size_t>::max();
  const std::size_t count = word_tokens.size();
  std::vector<std::size_t> previous(count);
  std::vector<std::size_t> following(count);
  for (std::size_t i = 0; i < count; ++i) {
    previous[i] = i == 0 ? kNoSymbol : i - 1;
    following[i] = i + 1 < count ? i + 1 : kNoSymbol;
  }

  struct Candidate {
    std::uint32_t rank;
    std::size_t index;  ///< Left symbol; also the left-to-right tie-break.
    TokenId left;
    TokenId right;
  };
  const auto later = [](const Candidate& a, const Candidate& b) {
    return a.rank != b.rank ? a.rank > b.rank : a.index > b.index;
  };
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)>
      candidates(later);

  const auto offer = [&](std::size_t index, std::size_t right) {
    const auto merge =
        merge_ranks_.find({word_tokens[index], word_tokens[right]});
    if (merge != merge_ranks_.end()) {
      candidates.push({
          .rank = merge->second.rank,
          .index = index,
          .left = word_tokens[index],
          .right = word_tokens[right],
      });
    }
  };

  for (std::size_t i = 0; i + 1 < count; ++i) {
    offer(i, i + 1);
  }

  while (!candidates.empty()) {
    const Candidate best = candidates.top();
    candidates.pop();
    const std::size_t right = following[best.index];
    if (word_tokens[best.index] != best.left || right == kNoSymbol ||
        word_tokens[right] != best.right) {
      continue;  // A neighbouring merge already replaced this pair.
    }

    const auto merge = merge_ranks_.find({best.left, best.right});
    if (merge == merge_ranks_.end() || merge->second.token == kInvalidTokenId) {
      break;  // Ranked pair with no vocabulary entry: stop merging.
    }

    word_tokens[best.index] = merge->second.token;
    const std::size_t after = following[right];
    following[best.index] = after;
    if (after != kNoSymbol) {
      previous[after] = best.index;
    }
    word_tokens[right] = kInvalidTokenId;

    if (previous[best.index] != kNoSymbol) {
      offer(previous[best.index], best.index);
    }
    if (after != kNoSymbol) {
      offer(best.index, after);
    }
  }

  std::vector<TokenId> merged;
  merged.reserve(count);
  for (std::size_t i = 0; i != kNoSymbol; i = following[i]) {
    merged.push_back(word_tokens[i]);
  }
  return merged;
}

std::vector<TokenId> QwenTokenizer::BpeMergeGemma4Piece(
    std::string_view piece) const {
  if (piece.empty()) {
    return {};
  }

  struct Symbol {
    std::size_t start;
    std::size_t length;
    TokenId id;
  };
  // Start from UTF-8 code points, not bytes: a Gemma 4 token may spell any
  // whole code point, and its merges are keyed by such tokens. A code point
  // the vocabulary lacks stays a symbol with no id and cannot merge; it is
  // emitted as its `<0xXX>` bytes at the end (the file's byte fallback).
  std::vector<Symbol> symbols;
  symbols.reserve(piece.size());
  for (std::size_t offset = 0; offset < piece.size();) {
    const std::size_t length = DecodeUtf8(piece, offset).length;
    const auto found =
        token_to_id_.find(std::string(piece.substr(offset, length)));
    symbols.push_back(
        {offset, length,
         found != token_to_id_.end() ? found->second : kInvalidTokenId});
    offset += length;
  }

  const auto append_symbol = [&](const Symbol& symbol,
                                 std::vector<TokenId>* out) {
    if (symbol.id != kInvalidTokenId) {
      out->push_back(symbol.id);
      return;
    }
    for (std::size_t i = 0; i < symbol.length; ++i) {
      const auto byte = static_cast<unsigned char>(piece[symbol.start + i]);
      const TokenId byte_id = byte_tokens_[byte];
      if (byte_id != kInvalidTokenId) {
        out->push_back(byte_id);
      }
    }
  };

  const std::size_t count = symbols.size();
  if (count <= 1) {
    std::vector<TokenId> merged;
    for (const Symbol& symbol : symbols) {
      append_symbol(symbol, &merged);
    }
    return merged;
  }

  // Merge the lowest-ranked adjacent pair repeatedly, leftmost first on a
  // tie. The heap and the stale-entry check are the same shape as
  // BpeMergeChunk above. A pair with a symbol that has no vocabulary id is
  // never offered.
  constexpr std::size_t kNoSymbol = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> previous(count);
  std::vector<std::size_t> following(count);
  for (std::size_t i = 0; i < count; ++i) {
    previous[i] = i == 0 ? kNoSymbol : i - 1;
    following[i] = i + 1 < count ? i + 1 : kNoSymbol;
  }

  struct Candidate {
    std::uint32_t rank;
    std::size_t index;
    TokenId left;
    TokenId right;
  };
  const auto later = [](const Candidate& a, const Candidate& b) {
    return a.rank != b.rank ? a.rank > b.rank : a.index > b.index;
  };
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)>
      candidates(later);

  const auto offer = [&](std::size_t index, std::size_t right) {
    if (index == kNoSymbol || right == kNoSymbol) {
      return;
    }
    if (symbols[index].id == kInvalidTokenId ||
        symbols[right].id == kInvalidTokenId) {
      return;
    }
    const auto merge =
        merge_ranks_.find({symbols[index].id, symbols[right].id});
    if (merge != merge_ranks_.end()) {
      candidates.push({.rank = merge->second.rank,
                       .index = index,
                       .left = symbols[index].id,
                       .right = symbols[right].id});
    }
  };

  for (std::size_t i = 0; i + 1 < count; ++i) {
    offer(i, i + 1);
  }

  while (!candidates.empty()) {
    const Candidate best = candidates.top();
    candidates.pop();
    const std::size_t right = following[best.index];
    if (symbols[best.index].id != best.left || right == kNoSymbol ||
        symbols[right].id != best.right) {
      continue;  // A neighbouring merge already replaced this pair.
    }
    const auto merge =
        merge_ranks_.find({symbols[best.index].id, symbols[right].id});
    if (merge == merge_ranks_.end() || merge->second.token == kInvalidTokenId) {
      break;  // Ranked pair with no vocabulary entry: stop merging.
    }

    symbols[best.index].id = merge->second.token;
    symbols[best.index].length = symbols[right].start + symbols[right].length -
                                 symbols[best.index].start;
    const std::size_t after = following[right];
    following[best.index] = after;
    if (after != kNoSymbol) {
      previous[after] = best.index;
    }
    symbols[right].id = kInvalidTokenId;
    symbols[right].length = 0;

    if (previous[best.index] != kNoSymbol) {
      offer(previous[best.index], best.index);
    }
    if (after != kNoSymbol) {
      offer(best.index, after);
    }
  }

  std::vector<TokenId> merged;
  merged.reserve(count);
  for (std::size_t i = 0; i != kNoSymbol; i = following[i]) {
    append_symbol(symbols[i], &merged);
  }
  return merged;
}

std::vector<TokenId> QwenTokenizer::BpeEncodeGemma4(
    std::string_view text) const {
  // The normalizer escapes every ASCII space as U+2581 and leaves the rest
  // as is. The pre-splitter is the reference's "[^\n]+|[\n]+".
  std::string escaped;
  escaped.reserve(text.size() + text.size() / 8);
  for (const char c : text) {
    if (c == ' ') {
      escaped.append("\xE2\x96\x81");
    } else {
      escaped.push_back(c);
    }
  }

  std::vector<TokenId> tokens;
  std::size_t offset = 0;
  while (offset < escaped.size()) {
    const bool newline_run = escaped[offset] == '\n';
    std::size_t end = offset;
    while (end < escaped.size() && (escaped[end] == '\n') == newline_run) {
      ++end;
    }
    const std::string_view piece(escaped.data() + offset, end - offset);
    // A word made only of newlines is looked up whole before BPE (the
    // artifact has multi-newline tokens, and no merge crosses them).
    if (newline_run) {
      const auto whole = token_to_id_.find(std::string(piece));
      if (whole != token_to_id_.end()) {
        tokens.push_back(whole->second);
        offset = end;
        continue;
      }
    }
    const auto piece_tokens = BpeMergeGemma4Piece(piece);
    tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
    offset = end;
  }
  return tokens;
}

std::vector<std::string> QwenTokenizer::PreTokenizePieces(
    std::string_view text) const {
  std::vector<std::string> pieces;
  if (pre_tokenizer_ == PreTokenizer::kFlint) {
    return FlintPieces(text);
  }
  if (pre_tokenizer_ == PreTokenizer::kMiniCpm5) {
    return MiniCpm5Pieces(text);
  }
  if (pre_tokenizer_ == PreTokenizer::kCohere2Moe) {
    return Cohere2MoePieces(text);
  }
  if (pre_tokenizer_ == PreTokenizer::kRaon) {
    return RaonPieces(text);
  }
  if (pre_tokenizer_ == PreTokenizer::kTekkenNum3) {
    return TekkenNum3Pieces(text);
  }
  if (pre_tokenizer_ == PreTokenizer::kHy4) {
    return Hy4Pieces(text);
  }
  if (pre_tokenizer_ != PreTokenizer::kLlama4 &&
      pre_tokenizer_ != PreTokenizer::kLlama3 &&
      pre_tokenizer_ != PreTokenizer::kInkling2) {
    if (!text.empty()) {
      pieces.emplace_back(text);
    }
    return pieces;
  }
  const bool is_llama3 = (pre_tokenizer_ == PreTokenizer::kLlama3);
  std::size_t offset = 0;
  while (offset < text.size()) {
    const std::size_t end =
        is_llama3 ? Llama3PieceEnd(text, offset) : Llama4PieceEnd(text, offset);
    if (end <= offset) {
      break;
    }
    pieces.emplace_back(text.substr(offset, end - offset));
    offset = end;
  }
  return pieces;
}

std::size_t QwenTokenizer::MemoBytes() {
  constexpr std::size_t kDefaultMb = 32;
  constexpr std::size_t kMostMb = 1024;
  std::size_t mb = kDefaultMb;
  if (const char* value = std::getenv("SUPERROC_TOKEN_MEMO_MB")) {
    const std::string_view text(value);
    std::size_t read = 0;
    const auto [end, error] =
        std::from_chars(text.data(), text.data() + text.size(), read);
    if (error == std::errc{} && end == text.data() + text.size())
      mb = std::min(read, kMostMb);
  }
  return mb << 20;
}

std::vector<TokenId> QwenTokenizer::BpeEncodeText(std::string_view text) const {
  std::vector<TokenId> tokens;
  if (memo_ && memo_->Find(text, &tokens))
    return tokens;
  tokens = EncodeStretch(text);
  if (memo_)
    memo_->Keep(text, tokens);
  return tokens;
}

std::vector<TokenId> QwenTokenizer::EncodeStretch(std::string_view text) const {
  if (pre_tokenizer_ == PreTokenizer::kGemma4) {
    return BpeEncodeGemma4(text);
  }
  // LFM2: LLAMA3 pieces, no NFC. With ignore_merges_ a piece that spells
  // one vocabulary token (byte-level spelling) is emitted as that one id.
  if (pre_tokenizer_ == PreTokenizer::kLlama3) {
    std::vector<TokenId> tokens;
    std::size_t offset = 0;
    while (offset < text.size()) {
      const std::size_t end = Llama3PieceEnd(text, offset);
      if (end <= offset) {
        break;
      }
      const std::string_view piece = text.substr(offset, end - offset);
      if (const auto direct = TryIgnoreMergesToken(piece)) {
        tokens.push_back(*direct);
        offset = end;
        continue;
      }
      const auto piece_tokens = BpeMergeChunk(piece);
      tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
      offset = end;
    }
    return tokens;
  }
  // MiniCPM5: two-pass pieces, no NFC, no space cleaning. With ignore_merges_
  // a piece whose byte-level spelling is one vocabulary entry is that one id.
  if (pre_tokenizer_ == PreTokenizer::kMiniCpm5) {
    std::vector<TokenId> tokens;
    for (const std::string& piece : MiniCpm5Pieces(text)) {
      if (ignore_merges_) {
        std::string spelled;
        spelled.reserve(piece.size() * 2);
        bool bytes_ok = true;
        for (unsigned char c : piece) {
          const TokenId byte_id = byte_tokens_[c];
          if (byte_id >= id_to_token_.size()) {
            bytes_ok = false;
            break;
          }
          spelled += id_to_token_[byte_id];
        }
        if (bytes_ok) {
          if (const auto it = token_to_id_.find(spelled);
              it != token_to_id_.end()) {
            tokens.push_back(it->second);
            continue;
          }
        }
      }
      const auto piece_tokens = BpeMergeChunk(piece);
      tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
    }
    return tokens;
  }
  // These splitters return a stable vector of strings. Reuse merges only
  // inside that vector, after normalization and splitting. Keys never outlive
  // the pieces and exact equality guards against hash collisions.
  const auto merge_pieces = [&](const std::vector<std::string>& pieces) {
    std::vector<TokenId> tokens;
    tokens.reserve(pieces.size());
    // Stop probing when the first sample shows little repetition.
    std::unordered_map<std::string_view, std::vector<TokenId>> memo;
    bool use_memo = pieces.size() >= 128;
    std::size_t probes = 0;
    std::size_t hits = 0;
    if (use_memo)
      memo.reserve(128);
    for (const auto& piece : pieces) {
      if (piece.size() == 1) {
        const auto id = byte_tokens_[static_cast<unsigned char>(piece[0])];
        if (id != kInvalidTokenId)
          tokens.push_back(id);
        continue;
      }
      if (use_memo && probes == 128 && hits < 24)
        use_memo = false;
      const bool cache = use_memo && piece.size() <= 64;
      if (cache) {
        ++probes;
        if (const auto it = memo.find(piece); it != memo.end()) {
          ++hits;
          tokens.insert(tokens.end(), it->second.begin(), it->second.end());
          continue;
        }
      }
      auto ids = BpeMergeChunk(piece);
      tokens.insert(tokens.end(), ids.begin(), ids.end());
      if (cache && memo.size() < 128)
        memo.emplace(piece, std::move(ids));
    }
    return tokens;
  };
  if (pre_tokenizer_ == PreTokenizer::kCohere2Moe)
    return merge_pieces(Cohere2MoePieces(text));
  if (pre_tokenizer_ == PreTokenizer::kFlint)
    return merge_pieces(FlintPieces(text));
  if (pre_tokenizer_ == PreTokenizer::kRaon)
    return merge_pieces(RaonPieces(text));
  if (pre_tokenizer_ == PreTokenizer::kTekkenNum3)
    return merge_pieces(TekkenNum3Pieces(text));
  if (pre_tokenizer_ == PreTokenizer::kHy4)
    return merge_pieces(Hy4Pieces(text));
  // GLIMMER: GPT-4o pieces, no NFC. Qwen35 still normalizes below.
  // INK: inkling2 is the same GPT-4o split under another pre name.
  if (pre_tokenizer_ == PreTokenizer::kLlama4 ||
      pre_tokenizer_ == PreTokenizer::kInkling2) {
    std::vector<TokenId> tokens;
    std::size_t offset = 0;
    while (offset < text.size()) {
      const std::size_t end = Llama4PieceEnd(text, offset);
      if (end <= offset) {
        break;
      }
      const auto piece_tokens =
          BpeMergeChunk(text.substr(offset, end - offset));
      tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
      offset = end;
    }
    return tokens;
  }
  if (pre_tokenizer_ != PreTokenizer::kQwen35 &&
      pre_tokenizer_ != PreTokenizer::kQwen4) {
    return BpeMergeChunk(text);
  }

  // Qwen3.5's tokenizer.json normalizes each non-special span with NFC before
  // applying its Unicode split regex. Qwen4 keeps raw bytes (no NFC), matching
  // llama.cpp's qwen4 pre-tokenizer. ASCII needs neither conversion nor alloc.
  std::string normalized;
  if (pre_tokenizer_ == PreTokenizer::kQwen35 &&
      std::ranges::any_of(text,
                          [](unsigned char byte) { return byte >= 0x80; })) {
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfc = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status))
      throw std::runtime_error("could not initialize Qwen NFC normalization");
    icu::StringByteSink<std::string> sink(&normalized);
    nfc->normalizeUTF8(0, icu::StringPiece(text), sink, nullptr, status);
    if (U_FAILURE(status))
      throw std::runtime_error("Qwen NFC normalization failed");
    text = normalized;
  }

  std::vector<TokenId> tokens;
  // Repeated words have identical BPE merges within this span.
  // Keep a small request-local memo: no cross-request state or lock, and no
  // retained copies of long/unbounded pieces.
  std::unordered_map<std::string_view, std::vector<TokenId>> pieces;
  if (text.size() >= 1024)
    pieces.reserve(128);
  std::size_t offset = 0;
  while (offset < text.size()) {
    const std::size_t end = Qwen35PieceEnd(text, offset);
    const auto piece = text.substr(offset, end - offset);
    if (text.size() >= 1024 && piece.size() > 1 && piece.size() <= 64) {
      if (const auto found = pieces.find(piece); found != pieces.end()) {
        tokens.insert(tokens.end(), found->second.begin(), found->second.end());
        offset = end;
        continue;
      }
    }
    std::vector<TokenId> piece_tokens;
    if (const auto direct = TryIgnoreMergesToken(piece)) {
      piece_tokens.push_back(*direct);
    } else {
      piece_tokens = BpeMergeChunk(piece);
    }
    tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
    if (text.size() >= 1024 && piece.size() > 1 && piece.size() <= 64 &&
        pieces.size() < 128)
      pieces.emplace(piece, std::move(piece_tokens));
    offset = end;
  }
  return tokens;
}

QwenTokenizer::SpecialMatch QwenTokenizer::SpecialAt(std::string_view text,
                                                     std::size_t pos) const {
  for (const auto& shape :
       special_shapes_[static_cast<unsigned char>(text[pos])]) {
    if (shape.length > text.size() - pos ||
        !shape.last[static_cast<unsigned char>(text[pos + shape.length - 1])])
      continue;
    const auto found =
        special_token_to_id_.find(std::string(text.substr(pos, shape.length)));
    if (found != special_token_to_id_.end())
      return {pos, shape.length, found->second};
  }
  return {};
}

QwenTokenizer::SpecialMatch QwenTokenizer::NextSpecial(std::string_view text,
                                                       std::size_t pos) const {
  for (; pos < text.size(); ++pos) {
    if (const auto match = SpecialAt(text, pos); match.length != 0)
      return match;
  }
  return {};
}

bool QwenTokenizer::SpecialOverlaps(std::string_view text, std::size_t begin,
                                    std::size_t end) const {
  end = std::min(end, text.size());
  std::size_t pos =
      begin - std::min(begin, std::max<std::size_t>(longest_special_, 1) - 1);
  for (; pos < end; ++pos) {
    // The longest one that starts here reaches furthest.
    const auto match = SpecialAt(text, pos);
    if (match.length != 0 && pos + match.length > begin)
      return true;
  }
  return false;
}

std::vector<TokenId> QwenTokenizer::Encode(
    std::string_view text, const TokenizerOptions& options) const {
  std::vector<TokenId> tokens;
  if (text.empty()) {
    if (options.add_bos && bos_token_id_ != kInvalidTokenId) {
      tokens.push_back(bos_token_id_);
    }
    if (options.add_eos && eos_token_id_ != kInvalidTokenId) {
      tokens.push_back(eos_token_id_);
    }
    return tokens;
  }

  if (options.add_bos && bos_token_id_ != kInvalidTokenId) {
    tokens.push_back(bos_token_id_);
  }

  if (!options.parse_special_tokens || special_token_to_id_.empty()) {
    const auto chunk_tokens = BpeEncodeText(text);
    tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
  } else {
    // One walk over the text finds the special tokens. A search for each of
    // them would read a long conversation again for every special the
    // vocabulary has, and some have thousands.
    std::size_t pos = 0;
    while (pos < text.size()) {
      const auto [next_special_pos, matched_length, matched_id] =
          NextSpecial(text, pos);

      if (next_special_pos == std::string_view::npos) {
        // No more special tokens; encode remainder
        const auto chunk = text.substr(pos);
        const auto chunk_tokens = BpeEncodeText(chunk);
        tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
        break;
      }

      if (next_special_pos > pos) {
        const auto chunk = text.substr(pos, next_special_pos - pos);
        const auto chunk_tokens = BpeEncodeText(chunk);
        tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
      }

      tokens.push_back(matched_id);
      pos = next_special_pos + matched_length;
    }
  }

  if (options.add_eos && eos_token_id_ != kInvalidTokenId) {
    tokens.push_back(eos_token_id_);
  }

  return tokens;
}

std::string QwenTokenizer::Decode(std::span<const TokenId> tokens) const {
  std::string result;
  for (const TokenId id : tokens) {
    result.append(DecodeTokenCopy(id));
  }
  return result;
}

std::string_view QwenTokenizer::DecodeToken(TokenId token_id) const noexcept {
  if (token_id < id_to_decoded_token_.size()) {
    return id_to_decoded_token_[token_id];
  }
  if (token_id < id_to_token_.size()) {
    return id_to_token_[token_id];
  }
  return "";
}

std::string QwenTokenizer::DecodeTokenCopy(TokenId token_id) const {
  if (token_id >= id_to_token_.size()) {
    return {};
  }
  if (!id_to_decoded_token_.empty()) {
    return id_to_decoded_token_[token_id];
  }
  if (is_special_token_.contains(token_id)) {
    return id_to_token_[token_id];
  }
  const std::string& token = id_to_token_[token_id];
  if (pre_tokenizer_ == PreTokenizer::kGemma4) {
    const auto byte_it = byte_token_values_.find(token_id);
    if (byte_it != byte_token_values_.end()) {
      return std::string(1, static_cast<char>(byte_it->second));
    }
    return UnescapeGemma4Spaces(token);
  }
  if (token.size() == 6 && token.starts_with("<0x") && token.ends_with('>')) {
    const int high = HexCharToInt(token[3]);
    const int low = HexCharToInt(token[4]);
    if (high >= 0 && low >= 0) {
      return std::string(
          1, static_cast<char>(static_cast<std::uint8_t>((high << 4) | low)));
    }
  }
  return UnescapeGpt2Bytes(token);
}

std::optional<TokenId> QwenTokenizer::FindSpecialToken(
    std::string_view token_str) const noexcept {
  auto it = special_token_to_id_.find(std::string(token_str));
  if (it != special_token_to_id_.end()) {
    return it->second;
  }
  return std::nullopt;
}

std::optional<TokenId> QwenTokenizer::FindVocabToken(
    std::string_view text) const {
  const auto it = token_to_id_.find(std::string(text));
  if (it == token_to_id_.end()) {
    return std::nullopt;
  }
  return it->second;
}

bool QwenTokenizer::IsSpecialToken(TokenId id) const noexcept {
  return is_special_token_.contains(id);
}

}  // namespace superroc::tokenization
