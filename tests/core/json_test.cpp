#include "src/core/json.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <locale>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using superroc::json::parse;
using superroc::json::Value;

void ExpectInvalid(std::string_view input) {
  try {
    (void)parse(input);
  } catch (const std::runtime_error&) {
    return;
  }
  std::cerr << "Accepted malformed JSON: " << input << '\n';
  std::abort();
}

void TestNumbers() {
  for (const double number :
       {0.0, -0.0, 0.12345678901234568, 9007199254740991.0, 1e-100, 1e100,
        std::numeric_limits<double>::max(), std::numeric_limits<double>::min(),
        std::numeric_limits<double>::denorm_min()}) {
    const auto serialized = Value(number).dump();
    assert(parse(serialized).as_double() == number);
  }
  for (const double number : {-1.0, 1.5, 1e100, std::ldexp(1.0, 64),
                              std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
    assert(Value(number).as_size(777) == 777);
  }
  // Integers keep their decimal spelling (Python's json.dumps, chat
  // templates), not the shortest round-trip form 1e+05.
  for (const auto& [input, expected] :
       std::initializer_list<std::pair<const char*, const char*>>{
           {"100000", "100000"},
           {"-1000000", "-1000000"},
           {"1e+05", "100000"},
           {"1E5", "100000"},
           {"1.0", "1"},
           {"1e15", "1000000000000000"},
           {"9007199254740992", "9007199254740992"},
           {"-0", "-0"},
           {"0.5", "0.5"},
           {"12345.678", "12345.678"},
           {"1e16", "1e+16"},
           {"1e-7", "1e-07"}}) {
    assert(parse(input).dump() == expected);
    assert(parse(input).tojson() == expected);
  }
  assert(Value(100000).dump() == "100000");
  assert(parse(R"({"limit":100000})").tojson() == R"({"limit": 100000})");
  assert(Value(0).as_size(777) == 0);
  assert(Value(4096).as_size(777) == 4096);
  const double largest = std::nextafter(std::ldexp(1.0, 64), 0.0);
  assert(Value(largest).as_size(777) == static_cast<std::size_t>(largest));

  for (const double number : {std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
    bool rejected = false;
    try {
      (void)Value(number).dump();
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  struct CommaDecimal final : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
  };
  const auto original = std::locale::global(
      std::locale(std::locale::classic(), new CommaDecimal));
  const auto serialized = Value(1.25).dump();
  std::locale::global(original);
  assert(serialized == "1.25");
}

// A default parse writes numbers back from the double, in one spelling,
// except an integer the double cannot hold: that one keeps its digits.
// parse_as_written keeps every number as its text spelled it.
void TestNumberText() {
  using superroc::json::parse_as_written;
  // Integers a double cannot hold exactly keep every digit.
  for (const auto* input :
       {"9007199254740993", "-9007199254740993", "12345678901234567890",
        "123456789012345678901234567890"}) {
    assert(parse(input).dump() == input);
    assert(parse(input).tojson() == input);
    assert(parse(input).is_number() && !parse(input).is_string());
  }
  assert(
      parse(R"({"id":9007199254740993,"n":[1.0,9007199254740995]})").dump() ==
      R"({"id":9007199254740993,"n":[1,9007199254740995]})");
  // Integers the double holds, and every other number, keep the spelling a
  // double gets (TestNumbers has the table).
  for (const auto& [input, expected] :
       std::initializer_list<std::pair<const char*, const char*>>{
           {"9007199254740992", "9007199254740992"},
           {"9007199254740994", "9007199254740994"},
           {"10000000000000000000", "1e+19"},
           {"1.0", "1"},
           {"1e5", "100000"},
           {"0.10", "0.1"},
           {"-0", "-0"},
           {"9007199254740993.0", "9007199254740992"}}) {
    assert(parse(input).dump() == expected);
    assert(parse(input).tojson() == expected);
  }
  // As written: every number is returned as its text.
  for (const auto* input : {"9007199254740993", "1.0", "1e5", "-0", "0.10",
                            "1E+05", "-2.50e-3", "10000000000000000000"}) {
    assert(parse_as_written(input).dump() == input);
    assert(parse_as_written(input).tojson() == input);
  }
  assert(parse_as_written(R"({"id":9007199254740993,"r":[1.0,1e5,{"z":0.10}]})")
             .dump() == R"({"id":9007199254740993,"r":[1.0,1e5,{"z":0.10}]})");
  assert(parse_as_written(R"({"id":1.0,"r":[1.0,-0]})").tojson() ==
         R"({"id": 1.0, "r": [1.0, -0]})");
  // The value is unchanged, and a number with text is not a string.
  const auto written = parse_as_written("1.0");
  assert(written.is_number() && !written.is_string());
  assert(written.as_double() == 1.0);
  assert(written.str().empty() && written.get_str("none") == "none");
  assert(parse_as_written(R"({"n":1.0})").member_str("n", "none") == "none");
  assert(parse_as_written(R"({"n":1.0})").member_double("n") == 1.0);
  // A copy keeps the text; a C++ number assigned over it has none.
  assert(Value(written).dump() == "1.0");
  auto object = parse_as_written(R"({"n":1.0})");
  object["n"] = 1.0;
  assert(object.dump() == R"({"n":1})");
  // A second default parse of as-written output gives the default spelling.
  assert(parse(parse_as_written(R"({"a":1.0,"b":1e5})").dump()).dump() ==
         R"({"a":1,"b":100000})");
}

void TestStructures() {
  for (char c = 0; c < 0x20; ++c)
    ExpectInvalid(std::string{'"', c, '"'});
  for (const auto bytes :
       {"\x80", "\xC0\xAF", "\xE0\x80\xAF", "\xED\xA0\x80", "\xF4\x90\x80\x80",
        "\xF5\x80\x80\x80", "\xC2", "\xE2\x82", "\xC2x"}) {
    ExpectInvalid(std::string("\"") + bytes + '"');
    ExpectInvalid(std::string("{\"") + bytes + "\":0}");
  }
  const std::string utf8 = "\xC2\x80\xE0\xA0\x80\xF4\x8F\xBF\xBF";
  assert(parse('"' + utf8 + '"').str() == utf8);
  for (const auto input :
       {"", "01", "1.", "+1", "1e999", "[1,]", "{\"x\":1,}", R"({"x":1,"x":2})",
        R"({"x":1,"\u0078":2})", R"("\uD800")", R"("\uDC00")",
        R"("\uD800\u0041")", R"("\uD800\uD800")", "true false"}) {
    ExpectInvalid(input);
  }
  const auto unicode = parse(R"({"text":"\uD83D\uDE00\n\t\\\""})");
  assert(unicode.member_str("text") == "\xF0\x9F\x98\x80\n\t\\\"");
  assert(parse(unicode.dump()).member_str("text") ==
         unicode.member_str("text"));
  const auto ordered = parse(R"({"z":1,"a":[true,null,{"n":2}]})");
  assert(ordered.members()[0].first == "z");
  assert(ordered.members()[1].first == "a");
  assert(ordered.dump() == R"({"z":1,"a":[true,null,{"n":2}]})");
  // Jinja tojson, as Python json.dumps(ensure_ascii=False) and llama.cpp's
  // Jinja runtime write it: spaced separators, raw UTF-8, ordered keys.
  assert(ordered.tojson() == R"({"z": 1, "a": [true, null, {"n": 2}]})");
  assert(parse(R"({"e":[],"o":{},"t":"\u00e9\n"})").tojson() ==
         "{\"e\": [], \"o\": {}, \"t\": \"\xC3\xA9\\n\"}");

  const auto bounded = std::string(128, '[') + "null" + std::string(128, ']');
  assert(parse(bounded).is_array());
  ExpectInvalid("[" + bounded + "]");
  std::string wide = "{";
  for (int i = 0; i < 4096; ++i) {
    if (i != 0)
      wide += ',';
    wide += '"' + std::to_string(i) + "\":" + std::to_string(i);
  }
  wide += '}';
  const auto metadata = parse(wide);
  assert(metadata.size() == 4096);
  assert(metadata.member_size("4095") == 4095);
}

// Names that cost a parser far more than others where it hashes them.
std::vector<std::string> UnfavourableNames(std::size_t count,
                                           std::uint64_t buckets) {
  constexpr std::uint64_t kFactor = (0xc6a4a793ULL << 32) + 0x5bd1e995ULL;
  std::uint64_t inverse = kFactor;
  for (int i = 0; i < 6; ++i)
    inverse *= 2 - kFactor * inverse;
  const auto mix = [](std::uint64_t value) { return value ^ (value >> 47); };
  std::vector<std::string> keys;
  std::mt19937_64 random(1);
  while (keys.size() < count) {
    std::uint64_t hash = mix(random() / buckets * buckets);
    hash = mix(hash * inverse) * inverse;
    hash ^= 0xc70f6907ULL ^ (8 * kFactor);
    const std::uint64_t word = mix(hash * inverse) * inverse;
    std::string key(8, '\0');
    std::memcpy(key.data(), &word, key.size());
    if (key.find_first_of("\"\\") == std::string::npos &&
        std::ranges::all_of(key, [](char c) { return c >= ' ' && c < '\x7f'; }))
      keys.push_back(std::move(key));
  }
  return keys;
}

// The time of a large object follows its size, not the names of its members.
void TestTimeOfLargeObjects() {
  constexpr std::size_t kKeys = 42043;
  const auto milliseconds = [](const std::vector<std::string>& keys) {
    std::string text;
    for (const auto& key : keys)
      text += (text.empty() ? "{\"" : ",\"") + key + "\":0";
    text += '}';
    const auto start = std::chrono::steady_clock::now();
    const Value value = parse(text);
    const std::chrono::duration<double, std::milli> spent =
        std::chrono::steady_clock::now() - start;
    assert(value.size() == kKeys && value.contains(keys.back()));
    return spent.count();
  };
  std::vector<std::string> plain;
  for (std::size_t i = 0; i < kKeys; ++i)
    plain.push_back(std::to_string(10000000 + i));
  const double usual = milliseconds(plain);
  const double chosen = milliseconds(UnfavourableNames(kKeys, kKeys));
  if (chosen > 25 * usual + 100) {
    std::cerr << kKeys << " members took " << chosen << " ms, others " << usual
              << " ms\n";
    std::abort();
  }
}

// Equal keys are refused in small and in large objects, wherever they stand.
void TestDuplicateKeys() {
  for (const std::size_t count : {2U, 3U, 16U, 17U, 18U, 500U}) {
    for (const auto& [first, second] :
         {std::pair<std::size_t, std::size_t>{0, 1},
          {0, count - 1},
          {count - 2, count - 1},
          {count / 2, count - 1}}) {
      std::string text = "{";
      std::string unique = "{";
      for (std::size_t i = 0; i < count; ++i) {
        const std::string comma = i == 0 ? "\"k" : ",\"k";
        text += comma + std::to_string(i == second ? first : i) + "\":0";
        unique += comma + std::to_string(i) + "\":0";
      }
      if (first != second)
        ExpectInvalid(text + "}");
      assert(parse(unique + "}").size() == count);
    }
  }
  // An escape does not make a key another one.
  ExpectInvalid(R"({"ab":1,"\u0061b":2})");
  ExpectInvalid(R"([{"x":{"a":1,"b":2,"a":3}}])");
  assert(parse(R"({"a":{"a":1},"b":{"a":1}})").size() == 2);
}

}  // namespace

// A list of numbers in a request body becomes one value for each of them.
void TestSizeOfAValue() {
  using superroc::json::Value;
  static_assert(sizeof(Value) <= 48);
  // Each kind takes the place of the one before it.
  Value value = superroc::json::parse(R"({"a":[1,2.5,"x"]})");
  assert(value.is_object() && value.size() == 1 && value.items().empty());
  value.push_back(7);
  assert(value.is_array() && value.size() == 1 && value.members().empty());
  value["b"] = std::string("y");
  assert(value.dump() == R"({"b":"y"})" && value.str().empty());
  value = 3;
  assert(value.is_number() && value.type() == Value::Type::kNumber &&
         value.size() == 0 && value.find("b") == nullptr);
  value = superroc::json::parse("9007199254740993");
  assert(value.is_number() && value.type() == Value::Type::kNumber &&
         value.dump() == "9007199254740993" && value.as_double() > 9e15);
  value = nullptr;
  assert(value.is_null() && value.dump() == "null" && !value.as_bool(false));
}

int main() {
  TestNumbers();
  TestNumberText();
  TestStructures();
  TestDuplicateKeys();
  TestTimeOfLargeObjects();
  TestSizeOfAValue();
  std::cout << "Shared JSON checks passed.\n";
}
