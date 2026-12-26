#ifndef SUPERROC_CORE_JSON_SCHEMA_LEXEME_HPP_
#define SUPERROC_CORE_JSON_SCHEMA_LEXEME_HPP_

#include <bitset>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/core/json.hpp"

namespace superroc::sampling {

class JsonSchemaEmpty : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

// Incremental constraints on a single primitive. A complete value can also be
// a prefix (e.g. 1 / 1.5); the grammar retains both continuations.
class JsonSchemaLexeme {
public:
  struct Match {
    bool prefix{false};
    bool complete{false};
  };
  virtual ~JsonSchemaLexeme() = default;
  // Reject impossible bytes before copying request state. This alphabet is a
  // superset of every valid transition, not a replacement for the predicate.
  bool AllowsByte(unsigned char byte) const { return alphabet_.test(byte); }
  virtual Match Check(std::string_view bytes) const = 0;
  virtual Match Advance(std::string& state, unsigned char byte) const {
    state += static_cast<char>(byte);
    return Check(state);
  }
  virtual bool CacheTransitions() const { return false; }
  virtual void CanonicalMaskState(std::string&, std::size_t) const {}
  // Native reasoning can consume any nonempty token without '<' while neither
  // reasoning terminator has a pending prefix. Other lexemes must opt out.
  virtual bool PlainReasoning(std::string_view) const { return false; }
  // The bytes are a thought's, up to one of its ends.
  virtual bool IsReasoning() const { return false; }
  // Optional whitespace between JSON tokens.
  virtual bool Layout() const { return false; }
  // Text up to a delimiter, as native tool parameters have it.
  virtual bool Raw() const { return false; }
  // In front of a value that may begin on the line of its tag: the line break
  // the template puts there. Empty elsewhere.
  virtual std::string_view LikelyStart(std::string_view) const { return {}; }
  // The rest of the delimiter that ends this value, once `state` holds enough
  // of it that the value may be over. Empty elsewhere. The bytes read so far
  // may still belong to the value.
  virtual std::string_view LikelyEnd(std::string_view) const { return {}; }
  virtual bool AcceptValue(const json::Value& value) const {
    return Check(value.dump()).complete;
  }
  static std::shared_ptr<const JsonSchemaLexeme> String(
      const json::Value& schema);
  /// How a raw text stands between its tags.
  enum class RawPlace {
    /// Up to its delimiter; every byte is text.
    kPlain,
    /// Behind a tag and its line break. A line break in front of the closing
    /// tag belongs to the tags as well.
    kOwnLines,
    /// On the line of its opening tag: it does not begin with a line break.
    kSameLine,
  };
  /// Text that holds none of `delimiters`.
  static std::shared_ptr<const JsonSchemaLexeme> RawString(
      const json::Value& schema, std::vector<std::string> delimiters,
      RawPlace place = RawPlace::kPlain);
  static std::shared_ptr<const JsonSchemaLexeme> Number(
      const json::Value& schema, bool integer);
  static std::shared_ptr<const JsonSchemaLexeme> Whitespace();
  enum class ReasoningEnd { kExplicit, kTool, kUnfinished };
  static std::shared_ptr<const JsonSchemaLexeme> Reasoning(
      std::string tool_prefix, ReasoningEnd end);
  static json::Value IntersectMultipleOf(const json::Value& a,
                                         const json::Value& b);
  static json::Value Format(std::string_view format);

protected:
  JsonSchemaLexeme() : alphabet_(~std::bitset<256>{}) {}
  explicit JsonSchemaLexeme(std::string_view alphabet) {
    for (unsigned char byte : alphabet)
      alphabet_.set(byte);
  }

private:
  std::bitset<256> alphabet_;
};

}  // namespace superroc::sampling
#endif
