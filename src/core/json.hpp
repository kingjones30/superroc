#ifndef SUPERROC_CORE_JSON_HPP_
#define SUPERROC_CORE_JSON_HPP_

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <ostream>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace superroc::json {

/// Minimal, ordered JSON value with a recursive-descent parser and serializer.
/// Object member order is preserved via a vector of (key, value) pairs.
class Value {
public:
  enum class Type : std::uint8_t {
    kNull,
    kBool,
    kNumber,
    kString,
    kArray,
    kObject
  };

  using Array = std::vector<Value>;
  using Member = std::pair<std::string, Value>;
  using Object = std::vector<Member>;

  Value() = default;
  Value(std::nullptr_t) {}
  Value(bool v) : data_(v) {}
  Value(double v) : data_(v) {}
  Value(int v) : data_(static_cast<double>(v)) {}
  Value(long v) : data_(static_cast<double>(v)) {}
  Value(long long v) : data_(static_cast<double>(v)) {}
  Value(unsigned long long v) : data_(static_cast<double>(v)) {}
  Value(std::size_t v) : data_(static_cast<double>(v)) {}
  Value(const char* v) : data_(std::string(v)) {}
  Value(const std::string& v) : data_(v) {}
  Value(std::string&& v) : data_(std::move(v)) {}

  static Value object() {
    Value v;
    v.data_.emplace<Object>();
    return v;
  }
  static Value array() {
    Value v;
    v.data_.emplace<Array>();
    return v;
  }
  /// A number that is written back as `text` instead of being spelled from
  /// the double. The parser uses it for integers a double cannot hold
  /// (9007199254740993) and, in parse_as_written, for every number.
  static Value number(double v, std::string text) {
    Value value;
    value.data_ = WrittenNumber{v, std::move(text)};
    return value;
  }

  Type type() const noexcept {
    return is_number() ? Type::kNumber : static_cast<Type>(data_.index());
  }
  bool is_null() const noexcept { return holds<std::monostate>(); }
  bool is_bool() const noexcept { return holds<bool>(); }
  bool is_number() const noexcept {
    return holds<double>() || holds<WrittenNumber>();
  }
  bool is_string() const noexcept { return holds<std::string>(); }
  bool is_array() const noexcept { return holds<Array>(); }
  bool is_object() const noexcept { return holds<Object>(); }

  // ---- Object access ----
  /// Returns the member for `key`, inserting a null value if absent.
  Value& operator[](const std::string& key) {
    Object& object = become<Object>();
    for (auto& kv : object) {
      if (kv.first == key)
        return kv.second;
    }
    object.emplace_back(key, Value());
    return object.back().second;
  }
  const Value* find(const std::string& key) const noexcept {
    for (const auto& kv : members()) {
      if (kv.first == key)
        return &kv.second;
    }
    return nullptr;
  }
  bool contains(const std::string& key) const noexcept {
    return find(key) != nullptr;
  }
  /// The members, none if this is not an object.
  const Object& members() const noexcept { return get_or_empty<Object>(); }
  void append_member(std::string key, Value value) {
    become<Object>().emplace_back(std::move(key), std::move(value));
  }
  /// String value of member `key` (or `def` if missing / not a string).
  std::string member_str(const std::string& key,
                         const std::string& def = "") const {
    const Value* v = find(key);
    return (v && v->is_string()) ? v->str() : def;
  }
  /// Numeric value of member `key` as size_t.
  std::size_t member_size(const std::string& key, std::size_t def = 0) const {
    const Value* v = find(key);
    return (v && v->is_number()) ? v->as_size(def) : def;
  }
  /// Numeric value of member `key` as double.
  double member_double(const std::string& key, double def = 0.0) const {
    const Value* v = find(key);
    return (v && v->is_number()) ? v->as_double(def) : def;
  }

  // ---- Array access ----
  void push_back(Value v) { become<Array>().push_back(std::move(v)); }
  void push_back() { become<Array>().emplace_back(); }
  /// The items, none if this is not an array.
  const Array& items() const noexcept { return get_or_empty<Array>(); }
  std::size_t size() const noexcept {
    return is_array() ? items().size() : members().size();
  }
  bool empty() const noexcept { return size() == 0; }

  // ---- Typed getters (on the value itself) ----
  bool as_bool(bool def = false) const noexcept {
    const bool* value = std::get_if<bool>(&data_);
    return value != nullptr ? *value : def;
  }
  double as_double(double def = 0.0) const noexcept {
    if (const double* value = std::get_if<double>(&data_))
      return *value;
    const auto* written = std::get_if<WrittenNumber>(&data_);
    return written != nullptr ? written->value : def;
  }
  std::size_t as_size(std::size_t def = 0) const noexcept {
    // The largest size_t rounds up when converted to double on x86-64.
    // Compare against the exclusive power-of-two bound before conversion.
    const double number = as_double(-1.0);
    if (!std::isfinite(number) || number < 0.0 ||
        std::floor(number) != number ||
        number >= std::ldexp(1.0, std::numeric_limits<std::size_t>::digits)) {
      return def;
    }
    return static_cast<std::size_t>(number);
  }
  /// The string payload (empty string if this is not a string).
  const std::string& str() const noexcept {
    return get_or_empty<std::string>();
  }
  /// The string payload, or `def` if not a string.
  std::string get_str(const std::string& def = "") const {
    return is_string() ? str() : def;
  }

  std::string dump() const {
    std::ostringstream o;
    dump_to(o, false);
    return o.str();
  }

  /// Jinja's `tojson` spelling, as Python's json.dumps(ensure_ascii=False)
  /// writes it: ", " between items and ": " after keys. Chat templates render
  /// non-string tool arguments this way, so models generate it.
  std::string tojson() const {
    std::ostringstream o;
    dump_to(o, true);
    return o.str();
  }

private:
  struct WrittenNumber {
    double value{0.0};
    std::string text;
  };

  template<typename T>
  [[nodiscard]] bool holds() const noexcept {
    return std::holds_alternative<T>(data_);
  }
  template<typename T>
  [[nodiscard]] const T& get_or_empty() const noexcept {
    static const T kEmpty;
    const T* value = std::get_if<T>(&data_);
    return value != nullptr ? *value : kEmpty;
  }
  template<typename T>
  T& become() {
    T* value = std::get_if<T>(&data_);
    return value != nullptr ? *value : data_.template emplace<T>();
  }

  // NOLINTNEXTLINE(misc-no-recursion)
  void dump_to(std::ostream& os, bool spaced) const {
    switch (type()) {
      case Type::kNull:
        os << "null";
        break;
      case Type::kBool:
        os << (as_bool() ? "true" : "false");
        break;
      case Type::kNumber: {
        const double number = as_double();
        if (!std::isfinite(number)) {
          throw std::invalid_argument("JSON numbers must be finite");
        }
        if (const auto* written = std::get_if<WrittenNumber>(&data_)) {
          os << written->text;
          break;
        }
        // Integers keep their decimal spelling, as Python's json.dumps and
        // chat templates write them. The shortest round-trip form would spell
        // 100000 as 1e+05: clients that declared an integer get a float, and
        // replayed tool calls no longer match the tokens the model generated.
        constexpr double kExactIntegers = 9007199254740992.0;  // 2^53
        const bool integral = std::trunc(number) == number &&
                              std::fabs(number) <= kExactIntegers &&
                              !(number == 0.0 && std::signbit(number));
        char buffer[64];
        const auto [end, error] =
            integral ? std::to_chars(buffer, buffer + sizeof(buffer),
                                     static_cast<std::int64_t>(number))
                     : std::to_chars(buffer, buffer + sizeof(buffer), number);
        if (error != std::errc{}) {
          throw std::runtime_error("JSON number serialization failed");
        }
        os.write(buffer, end - buffer);
        break;
      }
      case Type::kString:
        os << '"' << escape(str()) << '"';
        break;
      case Type::kArray: {
        const Array& array = items();
        os << '[';
        for (std::size_t i = 0; i < array.size(); ++i) {
          if (i)
            os << (spaced ? ", " : ",");
          array[i].dump_to(os, spaced);
        }
        os << ']';
        break;
      }
      case Type::kObject: {
        const Object& object = members();
        os << '{';
        for (std::size_t i = 0; i < object.size(); ++i) {
          if (i)
            os << (spaced ? ", " : ",");
          os << '"' << escape(object[i].first) << (spaced ? "\": " : "\":");
          object[i].second.dump_to(os, spaced);
        }
        os << '}';
        break;
      }
    }
  }

  static std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (const unsigned char c : s) {
      switch (c) {
        case '"':
          out += "\\\"";
          break;
        case '\\':
          out += "\\\\";
          break;
        case '\b':
          out += "\\b";
          break;
        case '\f':
          out += "\\f";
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
          if (c < 0x20) {
            char buf[8];
            (void)std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
          } else {
            out += static_cast<char>(c);
          }
      }
    }
    return out;
  }

  // In the order of Type. One of them at a time: a list of numbers takes half
  // of the memory that a value with a place for each kind needs.
  std::variant<std::monostate, bool, double, std::string, Array, Object,
               WrittenNumber>
      data_;
};

namespace detail {
// True when `token` is an integer literal that its nearest double `parsed`
// does not hold exactly, such as 9007199254740993 (2^53 + 1). Up to 15 digits
// always fit.
inline bool IntegerBeyondDouble(std::string_view token, double parsed) {
  const auto digits = token.substr(token.starts_with('-') ? 1 : 0);
  if (digits.size() <= 15 ||
      digits.find_first_not_of("0123456789") != std::string_view::npos) {
    return false;
  }
  char exact[512];  // The largest double has 309 digits.
  const auto [end, error] =
      std::to_chars(exact, exact + sizeof(exact), std::fabs(parsed),
                    std::chars_format::fixed, 0);
  return error != std::errc{} ||
         std::string_view(exact, static_cast<std::size_t>(end - exact)) !=
             digits;
}

struct Parser {
  std::string_view s;
  std::size_t i = 0;
  // Keep the text of every number, not only of integers beyond a double.
  bool numbers_as_written = false;

  [[noreturn]] void fail(const char* msg) const {
    throw std::runtime_error(std::string("JSON parse error: ") + msg);
  }
  void skip_ws() {
    while (i < s.size()) {
      const char c = s[i];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++i;
      } else {
        break;
      }
    }
  }
  // NOLINTNEXTLINE(misc-no-recursion)
  Value parse_value(std::size_t depth = 0) {
    skip_ws();
    if (i >= s.size())
      fail("unexpected end of input");
    const char c = s[i];
    if ((c == '{' || c == '[') && depth >= 128) {
      fail("maximum nesting depth exceeded");
    }
    if (c == '{')
      return parse_object(depth + 1);
    if (c == '[')
      return parse_array(depth + 1);
    if (c == '"')
      return Value(parse_string());
    if (c == 't' || c == 'f')
      return parse_bool();
    if (c == 'n')
      return parse_null();
    return parse_number();
  }
  // Compares the keys and never hashes them: the time of an object follows its
  // size, whatever a sender calls its members.
  void refuse_duplicate_keys(const Value::Object& members) const {
    constexpr std::size_t kCompareAll = 16;
    if (members.size() <= kCompareAll) {
      for (std::size_t later = 1; later < members.size(); ++later) {
        for (std::size_t earlier = 0; earlier < later; ++earlier) {
          if (members[earlier].first == members[later].first)
            fail("duplicate object key");
        }
      }
      return;
    }
    std::vector<std::string_view> keys;
    keys.reserve(members.size());
    for (const auto& [key, value] : members)
      keys.emplace_back(key);
    std::ranges::sort(keys);
    if (std::ranges::adjacent_find(keys) != keys.end())
      fail("duplicate object key");
  }
  // NOLINTNEXTLINE(misc-no-recursion)
  Value parse_object(std::size_t depth) {
    Value v = Value::object();
    ++i;  // {
    skip_ws();
    if (i < s.size() && s[i] == '}') {
      ++i;
      return v;
    }
    while (true) {
      skip_ws();
      if (i >= s.size() || s[i] != '"')
        fail("expected object key string");
      std::string key = parse_string();
      skip_ws();
      if (i >= s.size() || s[i] != ':')
        fail("expected ':' after key");
      ++i;
      v.append_member(std::move(key), parse_value(depth));
      skip_ws();
      if (i >= s.size())
        fail("unterminated object");
      if (s[i] == ',') {
        ++i;
        continue;
      }
      if (s[i] == '}') {
        ++i;
        refuse_duplicate_keys(v.members());
        return v;
      }
      fail("expected ',' or '}' in object");
    }
  }
  // NOLINTNEXTLINE(misc-no-recursion)
  Value parse_array(std::size_t depth) {
    Value v = Value::array();
    ++i;  // [
    skip_ws();
    if (i < s.size() && s[i] == ']') {
      ++i;
      return v;
    }
    while (true) {
      v.push_back(parse_value(depth));
      skip_ws();
      if (i >= s.size())
        fail("unterminated array");
      if (s[i] == ',') {
        ++i;
        continue;
      }
      if (s[i] == ']') {
        ++i;
        return v;
      }
      fail("expected ',' or ']' in array");
    }
  }
  unsigned parse_hex_quad() {
    if (i + 4 > s.size())
      fail("bad \\u");
    unsigned code = 0;
    for (int k = 0; k < 4; ++k) {
      const char h = s[i++];
      code <<= 4;
      if (h >= '0' && h <= '9')
        code |= h - '0';
      else if (h >= 'a' && h <= 'f')
        code |= h - 'a' + 10;
      else if (h >= 'A' && h <= 'F')
        code |= h - 'A' + 10;
      else
        fail("bad hex");
    }
    return code;
  }
  std::string parse_string() {
    ++i;  // opening quote
    std::string out;
    while (i < s.size()) {
      const char c = s[i++];
      if (c == '"')
        return out;
      if (c == '\\') {
        if (i >= s.size())
          fail("bad escape");
        const char e = s[i++];
        switch (e) {
          case '"':
            out += '"';
            break;
          case '\\':
            out += '\\';
            break;
          case '/':
            out += '/';
            break;
          case 'b':
            out += '\b';
            break;
          case 'f':
            out += '\f';
            break;
          case 'n':
            out += '\n';
            break;
          case 'r':
            out += '\r';
            break;
          case 't':
            out += '\t';
            break;
          case 'u': {
            unsigned code = parse_hex_quad();
            if (code >= 0xD800 && code <= 0xDBFF) {
              if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u')
                fail("unpaired high surrogate");
              i += 2;
              const unsigned low = parse_hex_quad();
              if (low < 0xDC00 || low > 0xDFFF)
                fail("invalid low surrogate");
              code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
            } else if (code >= 0xDC00 && code <= 0xDFFF) {
              fail("unpaired low surrogate");
            }
            if (code < 0x80) {
              out += static_cast<char>(code);
            } else if (code < 0x800) {
              out += static_cast<char>(0xC0 | (code >> 6));
              out += static_cast<char>(0x80 | (code & 0x3F));
            } else if (code < 0x10000) {
              out += static_cast<char>(0xE0 | (code >> 12));
              out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
              out += static_cast<char>(0x80 | (code & 0x3F));
            } else {
              out += static_cast<char>(0xF0 | (code >> 18));
              out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
              out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
              out += static_cast<char>(0x80 | (code & 0x3F));
            }
            break;
          }
          default:
            fail("bad escape");
        }
      } else {
        const auto lead = static_cast<unsigned char>(c);
        if (lead < 0x20)
          fail("unescaped control character");
        if (lead < 0x80) {
          out += c;
          continue;
        }
        const unsigned length = lead >= 0xC2 && lead <= 0xDF   ? 2
                                : lead >= 0xE0 && lead <= 0xEF ? 3
                                : lead >= 0xF0 && lead <= 0xF4 ? 4
                                                               : 0;
        if (length == 0 || length - 1 > s.size() - i)
          fail("invalid UTF-8");
        for (unsigned j = 1; j < length; ++j) {
          const auto byte = static_cast<unsigned char>(s[i + j - 1]);
          if (byte < 0x80 || byte > 0xBF ||
              (j == 1 && ((lead == 0xE0 && byte < 0xA0) ||
                          (lead == 0xED && byte > 0x9F) ||
                          (lead == 0xF0 && byte < 0x90) ||
                          (lead == 0xF4 && byte > 0x8F))))
            fail("invalid UTF-8");
        }
        out.append(s.substr(i - 1, length));
        i += length - 1;
      }
    }
    fail("unterminated string");
  }
  Value parse_bool() {
    if (s.compare(i, 4, "true") == 0) {
      i += 4;
      return Value(true);
    }
    if (s.compare(i, 5, "false") == 0) {
      i += 5;
      return Value(false);
    }
    fail("bad literal");
  }
  Value parse_null() {
    if (s.compare(i, 4, "null") == 0) {
      i += 4;
      return Value();
    }
    fail("bad literal");
  }
  Value parse_number() {
    const std::size_t start = i;
    if (i < s.size() && s[i] == '-')
      ++i;
    if (i >= s.size())
      fail("bad number");
    if (s[i] == '0') {
      ++i;
      if (i < s.size() && s[i] >= '0' && s[i] <= '9')
        fail("bad number");
    } else if (s[i] >= '1' && s[i] <= '9') {
      while (i < s.size() && s[i] >= '0' && s[i] <= '9')
        ++i;
    } else {
      fail("bad number");
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9')
        fail("bad number");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9')
        ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '-' || s[i] == '+'))
        ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9')
        fail("bad number");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9')
        ++i;
    }
    const std::string tok(s.substr(start, i - start));
    double value = 0.0;
    const auto [end, error] =
        std::from_chars(tok.data(), tok.data() + tok.size(), value);
    if (error != std::errc{} || end != tok.data() + tok.size() ||
        !std::isfinite(value)) {
      fail("bad number");
    }
    if (numbers_as_written || IntegerBeyondDouble(tok, value))
      return Value::number(value, tok);
    return Value(value);
  }
};
}  // namespace detail

/// Parses `text` into a Value. Throws std::runtime_error on malformed input.
/// Numbers are written back from their double, in one spelling whatever the
/// input was (1.0, 1e0 and 1 all dump as 1), except an integer a double
/// cannot hold exactly, which keeps its digits.
[[nodiscard]] inline Value parse(std::string_view text) {
  detail::Parser p;
  p.s = text;
  Value value = p.parse_value();
  p.skip_ws();
  if (p.i != text.size())
    p.fail("trailing input");
  return value;
}

/// As parse, but every number is written back exactly as `text` spells it
/// (1.0 stays 1.0, 1e5 stays 1e5). For text that is handed on to its reader
/// unchanged, such as the arguments of a generated tool call.
[[nodiscard]] inline Value parse_as_written(std::string_view text) {
  detail::Parser p;
  p.s = text;
  p.numbers_as_written = true;
  Value value = p.parse_value();
  p.skip_ws();
  if (p.i != text.size())
    p.fail("trailing input");
  return value;
}

}  // namespace superroc::json

#endif  // SUPERROC_CORE_JSON_HPP_
