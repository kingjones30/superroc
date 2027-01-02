#include "src/core/json_constraint.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include "src/core/grammar_draft.hpp"
#include "src/core/json_schema_regex.hpp"

namespace superroc::sampling {
namespace {
constexpr std::uint32_t kTerminal = 1U << 31;
constexpr std::uint32_t kLexeme = 1U << 30;
constexpr std::uint32_t kArguments = 1U << 29;
constexpr std::uint32_t kLeaf = kTerminal | kLexeme;
constexpr std::size_t kMaxSchemaBytes = 2 * 1024 * 1024;
constexpr std::size_t kMaxRules = 262144;
static constexpr std::size_t kMaxConjoinCalls = 100000;
// Work units (schema nodes visited, member lookups, value comparisons) that
// all intersections of one compile may spend. Bounds the cost of a single
// Conjoin over wide objects, which the call count alone does not.
static constexpr std::size_t kMaxConjoinWork = 10000000;
constexpr std::size_t kMaxDepth = 16;
constexpr std::size_t kMaxStates = 8192;
constexpr std::size_t kMaxStack = 16384;
constexpr std::size_t kMaxWork = 2000000;
// Stacks that the mask of one state may move. Other requests wait for a mask.
// A choice of 900 words takes 270,000 of them.
constexpr std::size_t kMaxMaskStacks = 2000000;

// A choice of whitespace bytes and nothing else, such as the padding that may
// come before a required native call. One given byte is ordinary text.
bool IsLayoutClass(const std::bitset<256>& bytes) {
  std::size_t layout = 0;
  for (const unsigned char byte : std::string_view(" \t\r\n"))
    layout += bytes.test(byte) ? 1 : 0;
  return layout > 1 && layout == bytes.count();
}

[[noreturn]] void Invalid(std::string_view message) {
  throw std::invalid_argument("JSON Schema: " + std::string(message));
}

// Grammars of earlier requests. A client that sends its tools again gets the
// same grammar and with it the token masks that belong to it. When they weigh
// more than `limit` together, the one unused for longest goes. A grammar is
// built outside the lock, so that unrelated requests proceed.
template<typename Key>
class GrammarCache {
public:
  using Grammar = std::shared_ptr<const JsonConstraint>;
  explicit GrammarCache(std::size_t limit) : limit_(limit) {}

  Grammar Find(const Key& key) {
    const std::lock_guard lock(mutex_);
    const auto found = entries_.find(key);
    if (found == entries_.end())
      return {};
    found->second.used = ++uses_;
    return found->second.grammar;
  }

  // Returns the grammar that another thread has kept meanwhile, if any.
  Grammar Keep(Key key, Grammar grammar, std::size_t weight = 1) {
    const std::lock_guard lock(mutex_);
    const auto [entry, added] =
        entries_.try_emplace(std::move(key), std::move(grammar), weight);
    entry->second.used = ++uses_;
    if (added)
      weight_ += weight;
    while (weight_ > limit_ && entries_.size() > 1) {
      const auto oldest = std::ranges::min_element(
          entries_, {}, [](const auto& other) { return other.second.used; });
      weight_ -= oldest->second.weight;
      entries_.erase(oldest);
    }
    return entry->second.grammar;
  }

private:
  struct Entry {
    Grammar grammar;
    std::size_t weight{0};
    std::uint64_t used{0};
  };
  const std::size_t limit_;
  std::mutex mutex_;
  std::map<Key, Entry> entries_;
  std::size_t weight_{0};
  std::uint64_t uses_{0};
};

// Some unsupported applicators admit fields outside "properties". Ignoring
// them must not turn a best-effort tool into a closed, empty object.
bool HasPropertySchemas(const json::Value& schema) {
  for (const auto* name :
       {"patternProperties", "dependentSchemas", "dependencies", "if", "then",
        "else", "oneOf", "allOf"}) {
    if (const auto* value = schema.find(name); value && !value->empty())
      return true;
  }
  return false;
}

bool AdmitsExtraProperties(const json::Value& schema) {
  if (HasPropertySchemas(schema))
    return true;
  const auto* unevaluated = schema.find("unevaluatedProperties");
  return unevaluated && (!unevaluated->is_bool() || unevaluated->as_bool());
}

bool ClosedProperties(const json::Value& schema, bool best_effort) {
  if (best_effort && AdmitsExtraProperties(schema))
    return false;
  const auto* extra = schema.find("additionalProperties");
  if (extra)
    return extra->is_bool() && !extra->as_bool();
  const auto* unevaluated = schema.find("unevaluatedProperties");
  return best_effort && unevaluated && unevaluated->is_bool() &&
         !unevaluated->as_bool();
}

std::string RegexLiteral(std::string_view text) {
  std::string result;
  for (unsigned char byte : text) {
    if (byte < 0x20) {
      constexpr char hex[] = "0123456789abcdef";
      result += "\\x";
      result += hex[byte >> 4];
      result += hex[byte & 15];
    } else {
      if (std::string_view("^$\\.*+?()[]{}|/").find(byte) !=
          std::string_view::npos)
        result += '\\';
      result += static_cast<char>(byte);
    }
  }
  return result;
}

// A Qwen text value on lines of its own may hold quoted calls: a line
// `<function=NAME>` whose next line begins with `<parameter=` opens one, and
// up to and including the next `</function>` line no end of the wrapped raw
// string is looked for. The reader classifies the same lines. While a quoted
// call is open the wrapped lexeme is frozen; at the boundaries its state is
// reset, so ends behind a quoted call read as if it were not there. Outside
// quoted calls every byte reaches the wrapped lexeme unchanged, with its
// masks.
class QuotedCallRawString final : public JsonSchemaLexeme {
public:
  explicit QuotedCallRawString(std::shared_ptr<const JsonSchemaLexeme> inner)
      : inner_(std::move(inner)) {}
  bool CacheTransitions() const override { return true; }
  bool Raw() const override { return true; }
  std::string_view LikelyStart(std::string_view state) const override {
    if (state.size() < kPrefix)
      return inner_->LikelyStart({});
    return inner_->LikelyStart(state.substr(kPrefix));
  }
  std::string_view LikelyEnd(std::string_view state) const override {
    if (state.size() < kPrefix)
      return inner_->LikelyEnd({});
    if ((static_cast<unsigned char>(state[0]) & kQuoted) != 0)
      return {};
    return inner_->LikelyEnd(state.substr(kPrefix));
  }
  bool AcceptValue(const json::Value& value) const override {
    return inner_->AcceptValue(value);
  }
  void CanonicalMaskState(std::string& encoded,
                          std::size_t token_bytes) const override {
    if (encoded.size() < kPrefix)
      return;
    auto inner = encoded.substr(kPrefix);
    inner_->CanonicalMaskState(inner, token_bytes);
    encoded.replace(kPrefix, std::string::npos, inner);
  }
  Match Check(std::string_view bytes) const override {
    std::string state;
    Match result{true, inner_->Check("").complete};
    for (const unsigned char byte : bytes) {
      result = Advance(state, byte);
      if (!result.prefix)
        break;
    }
    return result;
  }
  Match Advance(std::string& encoded, unsigned char byte) const override {
    unsigned flags = 0;
    unsigned func = 0;
    unsigned param = 0;
    unsigned close = 0;
    std::string inner;
    if (!encoded.empty()) {
      flags = static_cast<unsigned char>(encoded[0]);
      func = static_cast<unsigned char>(encoded[1]);
      param = static_cast<unsigned char>(encoded[2]);
      close = static_cast<unsigned char>(encoded[3]);
      inner = encoded.substr(kPrefix);
    }
    bool quoted = (flags & kQuoted) != 0;
    bool pending = (flags & kPending) != 0;
    if (byte == '\n') {
      if (quoted) {
        if (close == kCloseDone) {
          quoted = false;
          inner.clear();
        }
      } else {
        pending = func == kFuncDone;
      }
      func = param = close = 0;
    } else if (byte != '\r') {
      if (!quoted) {
        func = AdvanceFunc(func, byte);
        param = AdvanceParam(param, byte);
      }
      close = AdvanceClose(close, byte);
      if (!quoted && pending && param == kParamDone) {
        quoted = true;
        pending = false;
        inner.clear();
      }
    }
    Match result{true, false};
    if (!quoted) {
      result = inner_->Advance(inner, byte);
      if (!result.prefix)
        return {};
    }
    flags = (quoted ? kQuoted : 0) | (pending ? kPending : 0);
    encoded.assign(1, static_cast<char>(flags));
    encoded += static_cast<char>(func);
    encoded += static_cast<char>(param);
    encoded += static_cast<char>(close);
    encoded += inner;
    return result;
  }

private:
  static constexpr std::size_t kPrefix = 4;
  static constexpr unsigned kQuoted = 1;
  static constexpr unsigned kPending = 2;
  static constexpr unsigned kDead = 255;
  // `<function=` is 10 bytes; then a name, then one `>`.
  static constexpr unsigned kFuncDone = 12;
  // `<parameter=` is 11 bytes; `</function>` is 11 bytes.
  static constexpr unsigned kParamDone = 11;
  static constexpr unsigned kCloseDone = 11;
  static unsigned AdvanceFunc(unsigned state, unsigned char byte) {
    constexpr std::string_view kOpen = "<function=";
    if (state <= 9)
      return byte == kOpen[state] ? state + 1 : kDead;
    if (state == 10)
      return byte == '>' ? kFuncDone : 11;
    if (state == 11)
      return byte == '>' ? kFuncDone : 11;
    return kDead;
  }
  static unsigned AdvanceParam(unsigned state, unsigned char byte) {
    constexpr std::string_view kOpen = "<parameter=";
    if (state <= 10)
      return byte == kOpen[state] ? state + 1 : kDead;
    return state;
  }
  static unsigned AdvanceClose(unsigned state, unsigned char byte) {
    constexpr std::string_view kClose = "</function>";
    if (state <= 10)
      return byte == kClose[state] ? state + 1 : kDead;
    return kDead;
  }
  std::shared_ptr<const JsonSchemaLexeme> inner_;
};
}  // namespace

const json::Value* JsonConstraint::ResolveReference(
    const json::Value& root, const json::Value& reference) {
  if (!reference.is_string() ||
      (reference.str() != "#" && !reference.str().starts_with("#/")))
    Invalid("only local JSON pointer references are supported");
  const auto* target = &root;
  std::string_view pointer(reference.str());
  pointer.remove_prefix(1);
  while (!pointer.empty()) {
    pointer.remove_prefix(1);
    const auto slash = pointer.find('/');
    const auto segment = pointer.substr(0, slash);
    std::string decoded;
    for (std::size_t i = 0; i < segment.size(); ++i) {
      if (segment[i] == '~') {
        if (++i == segment.size() || (segment[i] != '0' && segment[i] != '1'))
          Invalid("invalid JSON pointer escape");
        decoded += segment[i] == '0' ? '~' : '/';
      } else
        decoded += segment[i];
    }
    if (target->is_array()) {
      std::size_t index = 0;
      const auto result = std::from_chars(
          decoded.data(), decoded.data() + decoded.size(), index);
      target = result.ec == std::errc{} &&
                       result.ptr == decoded.data() + decoded.size() &&
                       index < target->size()
                   ? &target->items()[index]
                   : nullptr;
    } else
      target = target->find(decoded);
    if (!target)
      Invalid("local reference does not exist");
    if (slash == std::string_view::npos)
      break;
    pointer.remove_prefix(slash);
  }
  return target;
}

class JsonConstraintCompiler {
public:
  using Sequence = JsonConstraint::Sequence;
  using Rule = JsonConstraint::Rule;
  explicit JsonConstraintCompiler(const json::Value& schema, bool strict,
                                  bool tool = false,
                                  bool open_response_objects = false)
      : schema_(schema),
        strict_(strict),
        open_objects_(tool && !strict),
        open_response_objects_(open_response_objects) {
    // Literal bytes occupy the first 256 terminal classes.
    for (unsigned i = 0; i < 256; ++i) {
      std::bitset<256> bits;
      bits.set(i);
      grammar_->classes_.push_back(bits);
    }
    ws_ = Optional(Lexeme(JsonSchemaLexeme::Whitespace()));
    const auto digits = Class("0123456789");
    const auto hex = Class("0123456789abcdefABCDEF");
    const auto hex_tail = Seq({hex, hex});
    const auto unicode = Alt({
        Seq({Class("0123456789abcefABCEF"), hex, hex, hex}),
        Seq({Class("dD"), Class("01234567"), hex_tail}),
        Seq({Class("dD"), Class("89abAB"), hex_tail, Literal("\\u"),
             Class("dD"), Class("cdefCDEF"), hex_tail}),
    });
    const auto continuation = Range(0x80, 0xbf);
    const auto character = Alt({
        Range(0x20, 0x21),
        Range(0x23, 0x5b),
        Range(0x5d, 0x7f),
        Seq({Range(0xc2, 0xdf), continuation}),
        Seq({Byte(0xe0), Range(0xa0, 0xbf), continuation}),
        Seq({Range(0xe1, 0xec), continuation, continuation}),
        Seq({Byte(0xed), Range(0x80, 0x9f), continuation}),
        Seq({Range(0xee, 0xef), continuation, continuation}),
        Seq({Byte(0xf0), Range(0x90, 0xbf), continuation, continuation}),
        Seq({Range(0xf1, 0xf3), continuation, continuation, continuation}),
        Seq({Byte(0xf4), Range(0x80, 0x8f), continuation, continuation}),
        Seq({Byte('\\'), Class("\"\\/bfnrt")}),
        Seq({Literal("\\u"), unicode}),
    });
    string_ = Seq({Byte('"'), Repeat(character), Byte('"')});
    const auto positive =
        Alt({Byte('0'), Seq({Range('1', '9'), Repeat(digits)})});
    integer_ = Seq({Optional(Byte('-')), positive});
    const auto fraction = Seq({Byte('.'), digits, Repeat(digits)});
    const auto exponent =
        Seq({Class("eE"), Optional(Class("+-")), digits, Repeat(digits)});
    number_ = Seq({integer_, Optional(fraction), Optional(exponent)});
    bool_ = Alt({Literal("true"), Literal("false")});
    null_ = Literal("null");
  }

  std::shared_ptr<const JsonConstraint> Compile(
      bool object_only, bool ignore_unknown_keys = false) {
    ignore_unknown_keys_ = ignore_unknown_keys && open_objects_;
    if (object_only) {
      grammar_->root_ = Seq({ws_, GenericObject(kMaxDepth), ws_});
      grammar_->prompt_ = "Respond with a single valid JSON object.";
    } else {
      const auto* root = &schema_;
      std::set<const json::Value*> roots;
      while (const auto* reference = root->find("$ref")) {
        if (!roots.insert(root).second)
          Invalid("root reference cycle");
        root = Reference(*reference);
      }
      if (!root->is_object() || root->member_str("type") != "object" ||
          root->contains("anyOf"))
        Invalid("the root must have type object");
      grammar_->root_ = Seq({ws_, Visit(schema_, 0), ws_});
      grammar_->prompt_ =
          "Respond with a single JSON object matching this JSON Schema:\n" +
          schema_.dump();
      grammar_->schema_ = schema_.tojson();
    }
    return Finish();
  }

private:
  std::shared_ptr<const JsonConstraint> Finish() {
    // Native parameters need the same productivity check as JSON. Otherwise
    // an impossible required field can admit its tag and then dead-end.
    // A recursive schema must have a finite witness. References that recurse
    // without first consuming input are invalid for a predictive grammar.
    std::vector<bool> productive(grammar_->rules_.size()), nullable(productive);
    const auto is_productive = [&](std::uint32_t symbol) {
      if (symbol & kLeaf)
        return true;
      if (symbol & kArguments) {
        const auto& arguments =
            grammar_->argument_sets_.at(symbol & ~kArguments);
        for (std::size_t i = 0; i < arguments.members.size(); ++i)
          if ((arguments.required[i / 64] & (1ULL << (i % 64))) &&
              !productive[arguments.members[i]])
            return false;
        return true;
      }
      return static_cast<bool>(productive[symbol]);
    };
    const auto is_nullable = [&](std::uint32_t symbol) {
      if (symbol & kLeaf)
        return false;
      if (symbol & kArguments) {
        const auto& arguments =
            grammar_->argument_sets_.at(symbol & ~kArguments);
        // Every member starts with a nonempty native parameter tag.
        return std::ranges::all_of(arguments.required,
                                   [](auto word) { return word == 0; });
      }
      return static_cast<bool>(nullable[symbol]);
    };
    bool changed = true;
    while (changed) {
      changed = false;
      for (std::size_t id = 0; id < grammar_->rules_.size(); ++id) {
        for (const auto& sequence : grammar_->rules_[id]) {
          const bool p = std::ranges::all_of(sequence, is_productive);
          const bool n = std::ranges::all_of(sequence, is_nullable);
          changed |= (p && !productive[id]) || (n && !nullable[id]);
          productive[id] = productive[id] || p;
          nullable[id] = nullable[id] || n;
        }
      }
    }
    std::vector<unsigned char> visited(grammar_->rules_.size());
    auto check = [&](auto&& self, std::uint32_t id) -> void {
      if (visited[id] == 1)
        Invalid("reference cycle does not consume input");
      if (visited[id] == 2)
        return;
      visited[id] = 1;
      for (const auto& sequence : grammar_->rules_[id]) {
        for (const auto symbol : sequence) {
          if (symbol & kLeaf)
            break;
          if (symbol & kArguments) {
            for (const auto member :
                 grammar_->argument_sets_.at(symbol & ~kArguments).members)
              self(self, member);
          } else {
            self(self, symbol);
          }
          if (!is_nullable(symbol))
            break;
        }
      }
      visited[id] = 2;
    };
    for (std::size_t id = 0; id < grammar_->rules_.size(); ++id)
      check(check, id);
    if (!productive[grammar_->root_])
      throw JsonSchemaEmpty("JSON Schema: schema has no finite value");
    // Discard impossible alternatives before they can admit dead prefixes.
    for (auto& rule : grammar_->rules_)
      std::erase_if(rule, [&](const auto& sequence) {
        return std::ranges::any_of(
            sequence, [&](auto symbol) { return !is_productive(symbol); });
      });
    (void)grammar_->Start();
    return std::move(grammar_);
  }

public:
  // LFM2 (Super Roc): see JsonConstraint::Lfm2RequiredCall. Every piece is
  // one the parser in lfm2_tool_parse.cpp accepts.
  std::shared_ptr<const JsonConstraint> Lfm2Calls(
      const std::vector<JsonConstraint::Lfm2Tool>& tools, bool parallel) {
    const auto hex = Class("0123456789abcdefABCDEF");
    const auto hex_tail = Seq({hex, hex});
    const auto unicode = Alt({
        Seq({Class("0123456789abcefABCEF"), hex, hex, hex}),
        Seq({Class("dD"), Class("01234567"), hex_tail}),
        Seq({Class("dD"), Class("89abAB"), hex_tail, Literal("\\u"),
             Class("dD"), Class("cdefCDEF"), hex_tail}),
    });
    const auto continuation = Range(0x80, 0xbf);
    const auto multibyte = Alt({
        Seq({Range(0xc2, 0xdf), continuation}),
        Seq({Byte(0xe0), Range(0xa0, 0xbf), continuation}),
        Seq({Range(0xe1, 0xec), continuation, continuation}),
        Seq({Byte(0xed), Range(0x80, 0x9f), continuation}),
        Seq({Range(0xee, 0xef), continuation, continuation}),
        Seq({Byte(0xf0), Range(0x90, 0xbf), continuation, continuation}),
        Seq({Range(0xf1, 0xf3), continuation, continuation, continuation}),
        Seq({Byte(0xf4), Range(0x80, 0x8f), continuation, continuation}),
    });
    const auto escape = Alt({Seq({Byte('\\'), Class("\"'\\/bfnrt")}),
                             Seq({Literal("\\u"), unicode})});
    const auto double_quoted = Alt({Range(0x20, 0x21), Range(0x23, 0x5b),
                                    Range(0x5d, 0x7f), multibyte, escape});
    const auto single_quoted = Alt({Range(0x20, 0x26), Range(0x28, 0x5b),
                                    Range(0x5d, 0x7f), multibyte, escape});
    lfm2_string_ = Alt({Seq({Byte('"'), Repeat(double_quoted), Byte('"')}),
                        Seq({Byte('\''), Repeat(single_quoted), Byte('\'')})});
    lfm2_true_ = Alt({Literal("True"), Literal("true")});
    lfm2_false_ = Alt({Literal("False"), Literal("false")});
    lfm2_none_ = Alt({Literal("None"), Literal("null")});
    lfm2_ident_ = Seq({Class(kLfm2NameFirst), Repeat(Class(kLfm2NameRest))});
    lfm2_space_ = Optional(Byte(' '));
    Sequence calls;
    for (std::size_t i = 0; i < tools.size(); ++i) {
      const auto arguments = Lfm2Arguments(tools[i].parameters);
      if (Lfm2ValidName(tools[i].name))
        calls.push_back(
            Seq({Literal(tools[i].name + "("), arguments, Byte(')')}));
    }
    if (calls.empty())
      Invalid("no LFM2 tool has a pythonic name");
    const auto call = Alt(calls);
    const auto end = Literal("]<|tool_call_end|>");
    const auto tail =
        parallel ? Seq({Repeat(Seq({Byte(','), lfm2_space_, call})), end})
                 : end;
    grammar_->root_ = Seq({Byte('['), call, tail});
    return Finish();
  }

private:
  // LFM2: a pythonic name, [A-Za-z_][A-Za-z0-9_.-]* (ParseName).
  static constexpr std::string_view kLfm2NameFirst =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_";
  static constexpr std::string_view kLfm2NameRest =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-";
  static constexpr std::size_t kLfm2Depth = 4;
  static bool Lfm2ValidName(std::string_view name) {
    return !name.empty() &&
           kLfm2NameFirst.find(name.front()) != std::string_view::npos &&
           std::ranges::all_of(name, [](char c) {
             return kLfm2NameRest.find(c) != std::string_view::npos;
           });
  }
  static std::string Lfm2SingleQuoted(std::string_view text) {
    std::string out = "'";
    for (const unsigned char c : text) {
      if (c == '\\')
        out += "\\\\";
      else if (c == '\'')
        out += "\\'";
      else if (c == '\n')
        out += "\\n";
      else if (c == '\r')
        out += "\\r";
      else if (c == '\t')
        out += "\\t";
      else if (c < 0x20) {
        char escaped[8];
        std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
        out += escaped;
      } else
        out.push_back(static_cast<char>(c));
    }
    return out + "'";
  }
  // LFM2: a Python literal; lists and dicts nest up to `depth` levels.
  std::uint32_t Lfm2Value(std::size_t depth) {
    if (const auto found = lfm2_values_.find(depth);
        found != lfm2_values_.end())
      return found->second;
    Sequence alternatives{lfm2_string_, number_, lfm2_true_, lfm2_false_,
                          lfm2_none_};
    if (depth) {
      const auto value = Lfm2Value(depth - 1);
      auto items = [&](std::uint32_t item) {
        return Optional(Seq(
            {item, Repeat(Seq({lfm2_space_, Byte(','), lfm2_space_, item}))}));
      };
      alternatives.push_back(
          Seq({Byte('['), lfm2_space_, items(value), lfm2_space_, Byte(']')}));
      const auto member = Seq({Alt({lfm2_string_, lfm2_ident_}), lfm2_space_,
                               Byte(':'), lfm2_space_, value});
      alternatives.push_back(
          Seq({Byte('{'), lfm2_space_, items(member), lfm2_space_, Byte('}')}));
    }
    const auto value = Alt(alternatives);
    lfm2_values_[depth] = value;
    return value;
  }
  // LFM2: the value of one declared property.
  std::uint32_t Lfm2Typed(const json::Value& schema) {
    if (!schema.is_object())
      return Lfm2Value(kLfm2Depth);
    if (const auto* values = schema.find("enum");
        values && values->is_array() && !values->items().empty() &&
        std::ranges::all_of(values->items(),
                            [](const auto& v) { return v.is_string(); })) {
      // '<' is spelled \u003c in both spellings, so an enum
      // value can never write a tool-call marker (<|tool_call_end|>) into
      // the call body; the reader decodes it back to '<'.
      const auto no_lt = [](std::string text) {
        std::string out;
        for (const char c : text) {
          if (c == '<')
            out += "\\u003c";
          else
            out.push_back(c);
        }
        return out;
      };
      Sequence alternatives;
      for (const auto& value : values->items()) {
        alternatives.push_back(Literal(no_lt(json::Value(value.str()).dump())));
        alternatives.push_back(Literal(no_lt(Lfm2SingleQuoted(value.str()))));
      }
      return Alt(alternatives);
    }
    if (const auto* type = schema.find("type"); type && type->is_string()) {
      const auto& name = type->str();
      if (name == "string")
        return lfm2_string_;
      if (name == "integer")
        return integer_;
      if (name == "number")
        return number_;
      if (name == "boolean")
        return Alt({lfm2_true_, lfm2_false_});
      if (name == "null")
        return lfm2_none_;
    }
    return Lfm2Value(kLfm2Depth);
  }
  // LFM2: "key=value" pairs joined by "," and an optional space. Declared
  // properties give the keys; an empty "properties" takes no arguments; no
  // "properties" admits any pythonic key.
  std::uint32_t Lfm2Arguments(const json::Value& parameters) {
    const auto* properties =
        parameters.is_object() ? parameters.find("properties") : nullptr;
    std::uint32_t pair = 0;
    if (properties == nullptr || !properties->is_object()) {
      pair = Seq({lfm2_ident_, Byte('='), Lfm2Value(kLfm2Depth)});
    } else {
      Sequence pairs;
      for (const auto& [key, schema] : properties->members())
        if (Lfm2ValidName(key))
          pairs.push_back(Seq({Literal(key + "="), Lfm2Typed(schema)}));
      if (pairs.empty() && properties->members().empty())
        return Seq({});
      pair = pairs.empty()
                 ? Seq({lfm2_ident_, Byte('='), Lfm2Value(kLfm2Depth)})
                 : Alt(pairs);
    }
    return Optional(Seq({pair, Repeat(Seq({Byte(','), lfm2_space_, pair}))}));
  }

  // Native parameter framing. Qwen and Flint share the raw-value semantics (a
  // parameter admitting strings stays text) and differ only in the tag
  // literals; DeepSeek keeps its own attribute form.
  static bool QwenLike(JsonConstraint::ToolFormat format) {
    return format == JsonConstraint::ToolFormat::kQwen ||
           format == JsonConstraint::ToolFormat::kFlint ||
           format == JsonConstraint::ToolFormat::kMiniCpm5;
  }
  // The bytes that close one parameter value. Flint's chat template writes
  // "<arg_key>K</arg_key><arg_value>V</arg_value>" with no framing newline.
  // MiniCPM5 writes <param name="P">VALUE</param>.
  static std::string ParameterClose(JsonConstraint::ToolFormat format) {
    return format == JsonConstraint::ToolFormat::kMiniCpm5 ? "</param>"
           : format == JsonConstraint::ToolFormat::kFlint  ? "</arg_value>"
           : format == JsonConstraint::ToolFormat::kQwen
               ? "\n</parameter>\n"
               : "</｜DSML｜parameter>";
  }
  // The opening tag up to and including the value delimiter, for the
  // Qwen-like dialects.
  static std::string ParameterOpen(JsonConstraint::ToolFormat format,
                                   const std::string& name) {
    return format == JsonConstraint::ToolFormat::kMiniCpm5
               ? "<param name=\"" + name + "\">"
           : format == JsonConstraint::ToolFormat::kFlint
               ? "<arg_key>" + name + "</arg_key><arg_value>"
               : "<parameter=" + name + ">\n";
  }
  // Whether the parser reads `value` back: its first closing delimiter is the
  // one behind it. The line break of Qwen's opening tag can be the first byte
  // of a delimiter.
  static bool Delimited(const std::string& value, const std::string& close) {
    const std::string before = close.starts_with('\n') ? "\n" : "";
    return (before + value + close).find(close) == before.size() + value.size();
  }
  std::uint32_t RawText(std::shared_ptr<const JsonSchemaLexeme> lexeme) {
    const bool empty = lexeme->Check("").complete;
    const auto text = Lexeme(std::move(lexeme));
    return empty ? Optional(text) : text;
  }
  // A text value up to its closing delimiter.
  std::uint32_t RawText(const json::Value& schema, const std::string& close) {
    return RawText(JsonSchemaLexeme::RawString(schema, {close}));
  }
  // A Qwen text value from the end of its opening tag to the end of its
  // closing one, read as the parser reads it. The template puts the value on
  // lines of its own. Some models close such a value on its last line or write
  // all of it on the line of the tag, and go on with the call: held to the
  // template's form, their call would never end. So a value on lines of its
  // own ends at a closing tag on a line of its own, or at one that the rest of
  // the call follows; any other closing tag in it is text, as in code. A value
  // on the line of the tag ends at the first closing tag.
  std::uint32_t QwenText(const json::Value& schema) {
    using Lexemes = JsonSchemaLexeme;
    const std::string close = "</parameter>";
    std::vector<std::string> ends = {
        ParameterClose(JsonConstraint::ToolFormat::kQwen),
        "\n" + close + "\r\n"};
    for (const std::string line_break : {"", "\n", "\r\n"})
      for (const std::string next : {"</function>", "<parameter="})
        ends.push_back(close + line_break + next);
    // A value on lines of its own may hold quoted calls; while one is open no
    // end is looked for.
    const auto lines = std::make_shared<QuotedCallRawString>(
        Lexemes::RawString(schema, ends, Lexemes::RawPlace::kOwnLines));
    const auto same_line =
        Lexemes::RawString(schema, {close}, Lexemes::RawPlace::kSameLine);
    return Seq({Alt({Seq({Byte('\n'), RawText(lines)}), RawText(same_line)}),
                Literal(close), Optional(Alt({Byte('\n'), Literal("\r\n")}))});
  }

public:
  std::shared_ptr<const JsonConstraint> ToolParameters(
      JsonConstraint::ToolFormat format, bool best_effort = false) {
    ignore_unknown_keys_ = best_effort && !strict_;
    // Native envelope/typed-parameter approach: llama.cpp common/parsers/
    // qwen3-coder.cpp and deepseek.cpp at
    // 6a2743f028f78bfb88a7189607b49bde30df3769. Unlike an injected JSON
    // envelope, this retains the syntax already taught by each model's chat
    // template.
    using Format = JsonConstraint::ToolFormat;
    const auto* root = NativeSchema(schema_);
    if (!root)
      return {};
    // Object-level unions/finite values need the loose native route.
    if (root->member_str("type") != "object" || root->contains("anyOf") ||
        root->contains("const") || root->contains("enum"))
      return {};
    const auto* properties = root->find("properties");
    if (!properties || !properties->is_object())
      return {};
    const bool open = !strict_ && !ClosedProperties(*root, best_effort) &&
                      (root->contains("additionalProperties") ||
                       (best_effort && AdmitsExtraProperties(*root)));
    // Qwen has no type flag for wildcard parameters. Unknown names are text
    // in its parser: emitting native tags would turn 1/true/null/[]/{} into
    // strings. Preserve JSON types instead of guessing from their spelling.
    if (open && QwenLike(format))
      return {};
    if (const auto* extra = root->find("additionalProperties");
        extra && !extra->is_bool() &&
        !(best_effort && AdmitsExtraProperties(*root)))
      return {};
    std::set<std::string> required;
    if (const auto* fields = root->find("required")) {
      if (!fields->is_array())
        return {};
      for (const auto& field : fields->items()) {
        if (!field.is_string() || !properties->contains(field.str()))
          return {};
        required.insert(field.str());
      }
    }
    std::vector<std::pair<std::string, std::uint32_t>> members;
    for (const auto& [name, original] : properties->members()) {
      if (name.empty() || name.find_first_of("<>\"=\r\n") != std::string::npos)
        return {};
      // The loose route handles literal names outside this simple subset.
      if (QwenLike(format) && (std::string_view(" \t\f\v").find(name.front()) !=
                                   std::string_view::npos ||
                               std::string_view(" \t\f\v").find(name.back()) !=
                                   std::string_view::npos))
        return {};
      const std::string close = ParameterClose(format);
      const auto* schema = NativeSchema(original);
      const auto* type = schema ? schema->find("type") : nullptr;
      if (!type || !type->is_string() || schema->contains("anyOf")) {
        // Strict unions use the loose native route below.
        if (strict_)
          return {};
        // Agent harnesses routinely declare unions. Switching the whole
        // request to a JSON envelope contradicts the chat template and the
        // native calls in history; long conversations then mix both syntaxes
        // (#383). Keep native framing as llama.cpp common/parsers/
        // qwen3-coder.cpp does at 46ca246de: a union admitting strings is raw
        // text, and the HTTP parser tries its typed alternatives first.
        const auto types = ValueTypes(original, 0);
        if (types.none())
          return {};
        const bool text = types[kStringType];
        if (format == Format::kQwen && text) {
          members.emplace_back(name, Seq({Literal("<parameter=" + name + ">"),
                                          QwenText(json::Value::object())}));
          continue;
        }
        std::uint32_t typed = 0;
        if (!text || !QwenLike(format)) {
          bool supported = true;
          try {
            auto probe = JsonConstraintCompiler(schema_, strict_, true);
            probe.ignore_unknown_keys_ = ignore_unknown_keys_;
            (void)probe.Visit(original, 1);
          } catch (const std::invalid_argument&) {
            supported = false;
          }
          typed = supported ? Visit(original, 1) : GenericValue(kMaxDepth);
        }
        const auto raw = RawText(json::Value::object(), close);
        std::uint32_t value;
        if (QwenLike(format)) {
          value =
              Seq({Literal(ParameterOpen(format, name)), text ? raw : typed});
        } else {
          const auto open =
              "<｜DSML｜parameter name=\"" + name + "\" string=\"";
          Sequence choices;
          if (text)
            choices.push_back(Seq({Literal(open + "true\">"), raw}));
          if (types.count() > (text ? 1U : 0U))
            choices.push_back(Seq({Literal(open + "false\">"), typed}));
          value = Alt(choices);
        }
        members.emplace_back(
            name,
            Seq({value, Literal(QwenLike(format) ? close : close + "\n")}));
        continue;
      }
      const bool string = type->str() == "string";
      std::uint32_t value;
      if (string) {
        Sequence choices;
        if (schema->contains("const") || schema->contains("enum")) {
          auto values = schema->contains("enum")
                            ? schema->find("enum")->items()
                            : json::Value::Array{*schema->find("const")};
          for (const auto& item : values) {
            if (!Delimited(item.str(), close))
              return {};
            if (ValueFor(*schema, item))
              choices.push_back(Literal(item.str()));
          }
          value = Alt(choices);
        } else {
          // A regex may require the raw parameter delimiter itself. Its
          // intersection with native framing could then be empty even though
          // the JSON schema is satisfiable. Use the loose native route.
          if (schema->contains("pattern"))
            return {};
          if (format == Format::kQwen) {
            members.emplace_back(name,
                                 Seq({Literal("<parameter=" + name + ">"),
                                      QwenText(StringPredicate(*schema))}));
            continue;
          }
          value = RawText(StringPredicate(*schema), close);
        }
      } else if (best_effort) {
        // An unsupported keyword elsewhere must not erase this parameter's
        // supported nested constraints. Probe separately: a failed Visit can
        // leave unfinished recursive rules in its compiler.
        bool supported = true;
        try {
          auto probe = JsonConstraintCompiler(schema_, strict_, true);
          probe.ignore_unknown_keys_ = ignore_unknown_keys_;
          (void)probe.Visit(original, 1);
        } catch (const std::invalid_argument&) {
          supported = false;
        }
        value = supported                 ? Visit(original, 1)
                : type->str() == "array"  ? GenericArray(kMaxDepth)
                : type->str() == "object" ? GenericObject(kMaxDepth)
                                          : Primitive(type->str());
      } else {
        value = Visit(original, 1);
      }
      const std::string open =
          format == Format::kMiniCpm5 ? "<param name=\"" + name + "\">"
          : format == Format::kQwen   ? "<parameter=" + name + ">\n"
          : format == Format::kFlint
              ? "<arg_key>" + name + "</arg_key><arg_value>"
              : "<｜DSML｜parameter name=\"" + name + "\" string=\"" +
                    (string ? "true" : "false") + "\">";
      members.emplace_back(
          name, Seq({Literal(open), value,
                     Literal(QwenLike(format) ? close : close + "\n")}));
    }
    const auto body = Arguments(members, required);
    grammar_->root_ =
        open ? Seq({body, Repeat(OpenToolParameter(format, *properties))})
             : body;
    return Finish();
  }

  // Native parameters for schemas ToolParameters cannot enforce exactly, as
  // llama.cpp common/parsers/qwen3-coder.cpp and deepseek.cpp build them: only
  // the root object's declared properties are parameters, a parameter
  // admitting strings is raw text, and other values follow the supported parts
  // of their schema. The request keeps the template's native syntax instead of
  // a JSON envelope.
  std::shared_ptr<const JsonConstraint> LooseToolParameters(
      JsonConstraint::ToolFormat format) {
    using Format = JsonConstraint::ToolFormat;
    ignore_unknown_keys_ = true;
    const bool qwen = format == Format::kQwen;
    const bool qwen_like = QwenLike(format);
    const std::string close = ParameterClose(format);
    // A root reference is followed as ToolParameters does; other roots that
    // are not objects declare no parameters, as in llama.cpp.
    const auto* root = &schema_;
    std::set<const json::Value*> seen;
    while (const auto* reference = root->find("$ref")) {
      if (!seen.insert(root).second)
        break;
      try {
        root = Reference(*reference);
      } catch (const std::invalid_argument&) {
        break;
      }
    }
    const auto* properties = root->find("properties");
    if (!properties || !properties->is_object() || root->contains("anyOf") ||
        root->contains("oneOf") || root->contains("const") ||
        root->contains("enum"))
      properties = nullptr;
    std::set<std::string> required;
    if (const auto* fields = root->find("required");
        properties && fields && fields->is_array())
      for (const auto& field : fields->items())
        if (field.is_string() && properties->contains(field.str()))
          required.insert(field.str());
    static const auto kNone = json::Value::object();
    std::vector<std::pair<std::string, std::uint32_t>> members;
    for (const auto& [name, original] :
         (properties ? *properties : kNone).members()) {
      // A name holding the tag's own delimiter cannot be read back. Other
      // names, including surrounding spaces, are written literally as llama.cpp
      // does; the parser matches declared names exactly. Flint's name is
      // delimited by "</arg_key>", so a leading "<" is the hazard there.
      const std::string_view name_ban = format == Format::kMiniCpm5 ? "\"<>\r\n"
                                        : format == Format::kFlint  ? "<\r\n"
                                        : qwen                      ? ">\r\n"
                                                                    : "\"\r\n";
      if (name.empty() || name.find_first_of(name_ban) != std::string::npos) {
        required.erase(name);
        continue;
      }
      auto types = ValueTypes(original, 0);
      if (types.none())
        types.set();
      const bool text = types[kStringType];
      std::uint32_t typed = 0;
      if (!text || !qwen_like) {
        // Probe separately, including productivity: an unsatisfiable value
        // is guidance here and must not make the whole tool uncallable.
        bool supported = true;
        try {
          auto probe = JsonConstraintCompiler(schema_, strict_, true);
          probe.ignore_unknown_keys_ = true;
          probe.grammar_->root_ = probe.Visit(original, 1);
          (void)probe.Finish();
        } catch (const std::invalid_argument&) {
          supported = false;
        }
        typed = supported ? Visit(original, 1) : GenericValue(kMaxDepth);
      }
      auto limits = json::Value::object();
      std::optional<std::uint32_t> finite;
      // A plain string keeps the finite values, lengths and formats
      // ToolParameters enforces, so another parameter needing this route
      // never relaxes it. Patterns stay raw, as on both routes.
      if (types.count() == 1 && text) {
        try {
          const auto* schema = NativeSchema(original);
          const auto* type = schema ? schema->find("type") : nullptr;
          if (type && type->is_string() && type->str() == "string" &&
              !schema->contains("anyOf") && !schema->contains("pattern")) {
            if (schema->contains("const") || schema->contains("enum")) {
              const auto values =
                  schema->contains("enum")
                      ? schema->find("enum")->items()
                      : json::Value::Array{*schema->find("const")};
              Sequence choices;
              bool literal = true;
              for (const auto& item : values) {
                literal =
                    literal && item.is_string() && Delimited(item.str(), close);
                if (literal && ValueFor(*schema, item))
                  choices.push_back(Literal(item.str()));
              }
              if (literal && !choices.empty())
                finite = Alt(choices);
            } else {
              auto predicate = StringPredicate(*schema);
              (void)JsonSchemaLexeme::RawString(predicate, {close});
              limits = std::move(predicate);
            }
          }
        } catch (const std::invalid_argument&) {
        }
      }
      if (qwen && text && !finite) {
        members.emplace_back(
            name, Seq({Literal("<parameter=" + name + ">"), QwenText(limits)}));
        continue;
      }
      const auto raw = finite ? *finite : RawText(limits, close);
      std::uint32_t value;
      if (qwen_like) {
        value = Seq({Literal(ParameterOpen(format, name)), text ? raw : typed});
      } else {
        const auto open = "<｜DSML｜parameter name=\"" + name + "\" string=\"";
        Sequence choices;
        if (text)
          choices.push_back(Seq({Literal(open + "true\">"), raw}));
        if (types.count() > (text ? 1U : 0U))
          choices.push_back(Seq({Literal(open + "false\">"), typed}));
        value = Alt(choices);
      }
      members.emplace_back(
          name, Seq({value, Literal(qwen_like ? close : close + "\n")}));
    }
    grammar_->root_ = Arguments(members, required);
    return Finish();
  }

  std::shared_ptr<const JsonConstraint> OpenToolParameters(
      JsonConstraint::ToolFormat format) {
    grammar_->root_ = Repeat(OpenToolParameter(format, json::Value::object()));
    return Finish();
  }

private:
  // Native models choose argument order. Keep the small-object grammar, but
  // represent wide objects with a request-local subset instead of compiling
  // all 2^N subsets or forcing declaration order. Required fields and one-use
  // parameter names keep the same contract in both representations.
  std::uint32_t Arguments(
      const std::vector<std::pair<std::string, std::uint32_t>>& members,
      const std::set<std::string>& required) {
    if (members.size() > 10) {
      JsonConstraint::ArgumentSet arguments;
      arguments.required.resize((members.size() + 63) / 64);
      for (std::size_t i = 0; i < members.size(); ++i) {
        arguments.members.push_back(members[i].second);
        if (required.contains(members[i].first))
          arguments.required[i / 64] |= 1ULL << (i % 64);
      }
      const auto id = grammar_->argument_sets_.size();
      grammar_->argument_sets_.push_back(std::move(arguments));
      return Seq({static_cast<std::uint32_t>(kArguments | id)});
    }
    std::map<unsigned, std::uint32_t> suffixes;
    auto suffix = [&](auto&& self, unsigned used) -> std::uint32_t {
      if (auto found = suffixes.find(used); found != suffixes.end())
        return found->second;
      Rule alternatives;
      bool complete = true;
      for (unsigned i = 0; i < members.size(); ++i) {
        if (used & (1U << i))
          continue;
        complete &= !required.contains(members[i].first);
        alternatives.push_back(
            {members[i].second, self(self, used | (1U << i))});
      }
      if (complete)
        alternatives.push_back({});
      return suffixes[used] = New(std::move(alternatives));
    };
    return suffix(suffix, 0);
  }

  std::uint32_t OpenToolParameter(JsonConstraint::ToolFormat format,
                                  const json::Value& properties) {
    using Format = JsonConstraint::ToolFormat;
    const bool qwen = format == Format::kQwen;
    const bool flint = format == Format::kFlint;
    const bool minicpm5 = format == Format::kMiniCpm5;
    // Dynamic names must survive the native parser's trimming and cannot
    // contain tag/attribute delimiters. Values retain literal UTF-8 text.
    auto name_schema = json::parse(
        R"({"type":"string","pattern":"^[^<>\"=\\s](?:[^<>\"=\\r\\n]*[^<>\"=\\s])?$"})");
    if (!properties.empty()) {
      std::string excluded = "^(?!(?:";
      bool separator = false;
      for (const auto& [name, value] : properties.members()) {
        (void)value;
        if (separator)
          excluded += '|';
        separator = true;
        excluded += RegexLiteral(name);
      }
      excluded += ")$)";
      name_schema["pattern"] =
          excluded + name_schema.find("pattern")->str().substr(1);
    }
    // Flint's name ends at its closing tag, so "<" delimits the lexeme.
    const auto name =
        Lexeme(JsonSchemaLexeme::RawString(name_schema, {flint  ? "<"
                                                         : qwen ? ">"
                                                                : "\""}));
    const std::string close = ParameterClose(format);
    if (qwen)
      return Seq({Literal("<parameter="), name, Literal(">"),
                  QwenText(json::Value::object())});
    const auto raw = RawText(json::Value::object(), close);
    const auto value = minicpm5 ? Seq({Literal("\">"), raw})
                       : flint
                           ? Seq({Literal("</arg_key><arg_value>"), raw})
                           : Alt({Seq({Literal("\" string=\"true\">"), raw}),
                                  Seq({Literal("\" string=\"false\">"),
                                       GenericValue(kMaxDepth)})});
    return Seq({Literal(minicpm5 ? "<param name=\""
                        : flint  ? "<arg_key>"
                                 : "<｜DSML｜parameter name=\""),
                name, value, Literal(QwenLike(format) ? close : close + "\n")});
  }

  // JSON value kinds a parameter admits, as llama.cpp common/json-schema.cpp
  // value_types() computes them: unions add, untyped schemas admit all.
  static constexpr std::size_t kStringType = 0;
  using ValueTypeSet = std::bitset<6>;
  // A definition that refers to itself through several allOf or anyOf
  // branches fans out at every level; without a memo the depth cap alone
  // allows 3^16 visits. The result depends only on the node and its depth,
  // so one memo per top-level call keeps every answer and bounds the work.
  using ValueTypeMemo =
      std::map<std::pair<const json::Value*, std::size_t>, ValueTypeSet>;
  ValueTypeSet ValueTypes(const json::Value& schema, std::size_t depth) const {
    ValueTypeMemo memo;
    return ValueTypes(schema, depth, memo);
  }
  ValueTypeSet ValueTypes(const json::Value& schema, std::size_t depth,
                          ValueTypeMemo& memo) const {
    const auto child_types = [&](const json::Value& child) -> ValueTypeSet {
      const auto key = std::pair(&child, depth + 1);
      if (const auto found = memo.find(key); found != memo.end())
        return found->second;
      const auto types = ValueTypes(child, depth + 1, memo);
      memo.emplace(key, types);
      return types;
    };
    static constexpr std::array<std::string_view, 6> kNames{
        "string", "number", "boolean", "null", "array", "object"};
    const auto of = [&](const json::Value& value) {
      ValueTypeSet types;
      types.set(value.is_string()   ? 0
                : value.is_number() ? 1
                : value.is_bool()   ? 2
                : value.is_null()   ? 3
                : value.is_array()  ? 4
                                    : 5);
      return types;
    };
    if (schema.is_bool())
      return schema.as_bool() ? ValueTypeSet().set() : ValueTypeSet();
    if (!schema.is_object() || depth > kMaxDepth)
      return ValueTypeSet().set();
    if (const auto* reference = schema.find("$ref")) {
      try {
        if (const auto* target = Reference(*reference))
          return child_types(*target);
      } catch (const std::invalid_argument&) {
      }
      return ValueTypeSet().set();
    }
    if (const auto* value = schema.find("const"))
      return of(*value);
    if (const auto* values = schema.find("enum");
        values && values->is_array()) {
      ValueTypeSet types;
      for (const auto& value : values->items())
        types |= of(value);
      return types;
    }
    if (const auto* type = schema.find("type")) {
      ValueTypeSet types;
      const auto add = [&](const json::Value& name) {
        if (!name.is_string())
          return;
        const auto spelling = name.str() == "integer" ? "number" : name.str();
        for (std::size_t i = 0; i < kNames.size(); ++i)
          types[i] = types[i] || kNames[i] == spelling;
      };
      if (type->is_array())
        for (const auto& name : type->items())
          add(name);
      else
        add(*type);
      return types;
    }
    for (const auto* key : {"anyOf", "oneOf"}) {
      if (const auto* choices = schema.find(key);
          choices && choices->is_array()) {
        ValueTypeSet types;
        for (const auto& choice : choices->items())
          types |= child_types(choice);
        return types;
      }
    }
    if (schema.contains("properties") ||
        (schema.contains("additionalProperties") &&
         !(schema.find("additionalProperties")->is_bool() &&
           schema.find("additionalProperties")->as_bool())))
      return ValueTypeSet().set(5);
    if (const auto* parts = schema.find("allOf"); parts && parts->is_array()) {
      auto types = ValueTypeSet().set();
      for (const auto& part : parts->items())
        types &= child_types(part);
      return types;
    }
    if (schema.contains("items") || schema.contains("prefixItems"))
      return ValueTypeSet().set(4);
    if (schema.contains("pattern") || schema.contains("minLength") ||
        schema.contains("maxLength"))
      return ValueTypeSet().set(kStringType);
    return ValueTypeSet().set();
  }

  const json::Value* NativeSchema(const json::Value& original) const {
    const auto* schema = &original;
    const json::Value* type = nullptr;
    std::set<const json::Value*> seen;
    while (const auto* ref = schema->find("$ref")) {
      if (!seen.insert(schema).second)
        return nullptr;
      for (const auto& [key, value] : schema->members()) {
        if (key == "$ref" || key == "$defs" || Annotation(key))
          continue;
        if (strict_)
          return nullptr;
        if (key == "$schema" || key == "$id" || key == "$comment" ||
            key == "definitions" || key == "examples" || key == "default" ||
            key == "deprecated" || key == "readOnly" || key == "writeOnly")
          continue;
        if (key != "type" || (type && !EqualValue(*type, value)))
          return nullptr;
        type = &value;
      }
      schema = Reference(*ref);
    }
    if (type && (!schema->contains("type") ||
                 !EqualValue(*type, *schema->find("type"))))
      return nullptr;
    return schema;
  }

  json::Value StringPredicate(const json::Value& schema) const {
    if (ignore_unknown_keys_) {
      if (const auto* format = schema.find("format");
          format && format->is_string()) {
        try {
          (void)JsonSchemaLexeme::Format(format->str());
        } catch (const std::invalid_argument&) {
          return Without(schema, {"format"});
        }
      }
    }
    return schema;
  }

  static std::uint32_t Byte(unsigned char byte) { return kTerminal | byte; }
  std::uint32_t New(Rule rule = {}) {
    if (grammar_->rules_.size() >= kMaxRules)
      Invalid("compiled grammar exceeds the rule limit");
    grammar_->rules_.push_back(std::move(rule));
    return static_cast<std::uint32_t>(grammar_->rules_.size() - 1);
  }
  std::uint32_t Seq(Sequence sequence) { return New({std::move(sequence)}); }
  std::uint32_t Alt(const Sequence& alternatives) {
    Rule rule;
    for (auto id : alternatives)
      rule.push_back({id});
    return New(std::move(rule));
  }
  std::uint32_t Class(std::string_view characters) {
    std::bitset<256> bits;
    for (unsigned char byte : characters)
      bits.set(byte);
    grammar_->classes_.push_back(bits);
    return kTerminal | (grammar_->classes_.size() - 1);
  }
  std::uint32_t Range(unsigned first, unsigned last) {
    std::string bytes;
    for (unsigned c = first; c <= last; ++c)
      bytes.push_back(static_cast<char>(c));
    return Class(bytes);
  }
  std::uint32_t Literal(std::string_view value) {
    Sequence chunks;
    for (std::size_t offset = 0; offset < value.size(); offset += 64) {
      Sequence bytes;
      for (unsigned char byte : value.substr(offset, 64))
        bytes.push_back(Byte(byte));
      chunks.push_back(Seq(std::move(bytes)));
    }
    return Seq(std::move(chunks));
  }
  std::uint32_t Optional(std::uint32_t rule) { return New({{}, {rule}}); }
  std::uint32_t Repeat(std::uint32_t rule) {
    const auto id = New();
    grammar_->rules_[id] = {{}, {rule, id}};
    return id;
  }
  std::uint32_t Exact(std::uint32_t item, std::size_t count) {
    Sequence parts;
    while (count) {
      if (count & 1)
        parts.push_back(item);
      count >>= 1;
      if (count)
        item = Seq({item, item});
    }
    return Seq(std::move(parts));
  }
  std::uint32_t AtMost(std::uint32_t item, std::size_t count) {
    if (!count)
      return Seq({});
    if (count == 1)
      return Optional(item);
    // All counts 0..N: pairs cover the even counts; a final item covers the
    // odd counts. For even N the longest pair sequence must have no extra item.
    if (count & 1)
      return Seq({AtMost(Seq({item, item}), count / 2), Optional(item)});
    return Alt({AtMost(item, count - 1), Exact(item, count)});
  }
  std::uint32_t GenericValue(std::size_t depth) {
    if (generic_values_.contains(depth))
      return generic_values_.at(depth);
    Sequence alternatives{string_, number_, bool_, null_};
    if (depth) {
      alternatives.push_back(GenericArray(depth));
      alternatives.push_back(GenericObject(depth));
    }
    return generic_values_[depth] = Alt(alternatives);
  }
  std::uint32_t GenericArray(std::size_t depth) {
    const auto value = GenericValue(depth - 1);
    const auto tail = Repeat(Seq({ws_, Byte(','), ws_, value}));
    return Seq({Byte('['), ws_, Optional(Seq({value, tail})), ws_, Byte(']')});
  }
  std::uint32_t GenericObject(std::size_t depth) {
    const auto value = GenericValue(depth - 1);
    const auto member = Seq({string_, ws_, Byte(':'), ws_, value});
    const auto members =
        Seq({member, Repeat(Seq({ws_, Byte(','), ws_, member}))});
    return Seq({Byte('{'), ws_, Optional(members), ws_, Byte('}')});
  }
  static bool MatchesType(const json::Value& value, std::string_view type) {
    if (type == "object")
      return value.is_object();
    if (type == "array")
      return value.is_array();
    if (type == "string")
      return value.is_string();
    if (type == "boolean")
      return value.is_bool();
    if (type == "null")
      return value.is_null();
    if (type == "number")
      return value.is_number();
    if (type == "integer")
      return value.is_number() &&
             std::floor(value.as_double()) == value.as_double();
    return false;
  }
  static bool EqualValue(const json::Value& a, const json::Value& b) {
    if (a.is_number() && b.is_number())
      return a.as_double() == b.as_double();
    if (a.is_string() && b.is_string())
      return a.str() == b.str();
    if (a.is_object() && b.is_object()) {
      if (a.size() != b.size())
        return false;
      return std::ranges::all_of(a.members(), [&](const auto& member) {
        const auto* other = b.find(member.first);
        return other && EqualValue(member.second, *other);
      });
    }
    if (a.is_array() && b.is_array())
      return a.size() == b.size() &&
             std::equal(a.items().begin(), a.items().end(), b.items().begin(),
                        EqualValue);
    return a.dump() == b.dump();
  }
  const json::Value& Store(json::Value schema) {
    if (derived_.size() >= kMaxRules)
      Invalid("schema expansion exceeds its resource budget");
    derived_.push_back(std::move(schema));
    return derived_.back();
  }
  static json::Value Without(const json::Value& schema,
                             std::initializer_list<std::string_view> keys) {
    auto result = json::Value::object();
    for (const auto& [key, value] : schema.members())
      if (std::ranges::find(keys, key) == keys.end())
        result.append_member(key, value);
    return result;
  }
  // Annotation keywords describe a value but never constrain it, so they are
  // accepted in every schema and add nothing to the grammar.
  static bool Annotation(std::string_view key) {
    return key == "title" || key == "description" || key == "$schema" ||
           key == "$comment" || key == "default" || key == "examples" ||
           key == "deprecated" || key == "readOnly" || key == "writeOnly";
  }
  // The schema without `keys` and without any annotation keyword.
  static json::Value Constraints(const json::Value& schema,
                                 std::initializer_list<std::string_view> keys) {
    auto result = json::Value::object();
    for (const auto& [key, value] : schema.members())
      if (!Annotation(key) && std::ranges::find(keys, key) == keys.end())
        result.append_member(key, value);
    return result;
  }
  void ChargeWork(std::size_t units) {
    if (units > kMaxConjoinWork - conjoin_work_)
      Invalid("schema expansion exceeds its resource budget");
    conjoin_work_ += units;
  }
  // Charged before a value is copied or walked, so the cost of counting is
  // itself bounded by the budget.
  void ChargeNodes(const json::Value& value) {
    ChargeWork(1);
    if (value.is_object()) {
      for (const auto& member : value.members())
        ChargeNodes(member.second);
    } else if (value.is_array()) {
      for (const auto& item : value.items())
        ChargeNodes(item);
    }
  }
  json::Value Conjoin(const json::Value& left, const json::Value& right,
                      unsigned depth = 0) {
    if (++conjoin_calls_ > kMaxConjoinCalls)
      Invalid("schema expansion exceeds its resource budget");
    ChargeNodes(left);
    ChargeNodes(right);
    if (depth > 64)
      Invalid("schema intersection exceeds its reference budget");
    Keys(left);
    Keys(right);
    if (const auto* ref = left.find("$ref"))
      return Conjoin(Conjoin(*Reference(*ref), Without(left, {"$ref", "$defs"}),
                             depth + 1),
                     right, depth + 1);
    if (const auto* ref = right.find("$ref"))
      return Conjoin(left,
                     Conjoin(*Reference(*ref),
                             Without(right, {"$ref", "$defs"}), depth + 1),
                     depth + 1);
    if (const auto* any = left.find("anyOf")) {
      auto result = json::Value::object();
      auto branches = json::Value::array();
      const auto siblings = Conjoin(Without(left, {"anyOf"}), right, depth + 1);
      for (const auto& branch : any->items()) {
        try {
          branches.push_back(Conjoin(branch, siblings, depth + 1));
        } catch (const JsonSchemaEmpty&) {
        }
      }
      if (branches.empty())
        throw JsonSchemaEmpty("JSON Schema: schema intersection is empty");
      result["anyOf"] = std::move(branches);
      return result;
    }
    if (right.contains("anyOf"))
      return Conjoin(right, left, depth + 1);
    if (const auto* format = right.find("format");
        format && left.contains("format") &&
        !EqualValue(*left.find("format"), *format)) {
      if (!format->is_string())
        Invalid("format must be a string");
      return Conjoin(
          left,
          Conjoin(Without(right, {"format"}),
                  JsonSchemaLexeme::Format(format->str()), depth + 1),
          depth + 1);
    }
    auto result = left;
    for (const auto& [key, value] : right.members()) {
      const auto* previous = left.find(key);
      if (Annotation(key) || !previous) {
        result[key] = value;
        continue;
      }
      if (EqualValue(*previous, value))
        continue;
      if (key == "minimum" || key == "exclusiveMinimum" || key == "minLength" ||
          key == "minItems" || key == "maximum" || key == "exclusiveMaximum" ||
          key == "maxLength" || key == "maxItems") {
        if (!previous->is_number() || !value.is_number())
          Invalid("bounds must be numbers");
        const bool lower = key.starts_with("min") || key == "exclusiveMinimum";
        result[key] = lower
                          ? std::max(previous->as_double(), value.as_double())
                          : std::min(previous->as_double(), value.as_double());
      } else if (key == "multipleOf") {
        result[key] = JsonSchemaLexeme::IntersectMultipleOf(*previous, value);
      } else if (key == "pattern") {
        if (!previous->is_string() || !value.is_string())
          Invalid("pattern must be a string");
        result[key] = "(?=[\\s\\S]*(?:" + previous->str() +
                      "))(?=[\\s\\S]*(?:" + value.str() + "))";
      } else if (key == "required") {
        if (!previous->is_array() || !value.is_array())
          Invalid("required must be an array");
        ChargeWork(previous->size() * value.size());
        for (const auto& field : value.items())
          if (std::ranges::none_of(previous->items(), [&](const auto& old) {
                return EqualValue(old, field);
              }))
            result[key].push_back(field);
      } else if (key == "enum") {
        if (!previous->is_array() || !value.is_array())
          Invalid("enum must be an array");
        ChargeWork(previous->size() * value.size());
        result[key] = json::Value::array();
        for (const auto& item : previous->items())
          if (std::ranges::any_of(value.items(), [&](const auto& other) {
                return EqualValue(item, other);
              }))
            result[key].push_back(item);
        if (result[key].empty())
          throw JsonSchemaEmpty("JSON Schema: enum intersection is empty");
      } else if (key == "type") {
        auto types = [](const json::Value& t) {
          return t.is_array() ? t.items() : json::Value::Array{t};
        };
        auto common = json::Value::array();
        for (const auto& a : types(*previous))
          for (const auto& b : types(value))
            if (EqualValue(a, b))
              common.push_back(a);
            else if ((a.str() == "number" && b.str() == "integer") ||
                     (a.str() == "integer" && b.str() == "number"))
              common.push_back("integer");
        if (common.empty())
          throw JsonSchemaEmpty(
              "JSON Schema: schema constraints have no common type");
        result[key] = common.size() == 1 ? common.items()[0] : common;
      } else if (key == "items") {
        result[key] = Conjoin(*previous, value, depth + 1);
      } else if (key == "properties") {
        if (!previous->is_object() || !value.is_object())
          Invalid("properties must be an object");
        const bool left_closed = left.contains("additionalProperties") &&
                                 left.find("additionalProperties")->is_bool() &&
                                 !left.find("additionalProperties")->as_bool();
        const bool right_closed =
            right.contains("additionalProperties") &&
            right.find("additionalProperties")->is_bool() &&
            !right.find("additionalProperties")->as_bool();
        // find() is a linear scan of the members.
        ChargeWork(2 * previous->size() * value.size());
        auto properties = json::Value::object();
        for (const auto& [name, child] : previous->members()) {
          if (const auto* other = value.find(name))
            properties.append_member(name, Conjoin(child, *other, depth + 1));
          else if (!right_closed)
            properties.append_member(name, child);
        }
        if (!left_closed)
          for (const auto& [name, child] : value.members())
            if (!previous->contains(name))
              properties.append_member(name, child);
        result[key] = std::move(properties);
      } else {
        if (key == "const")
          throw JsonSchemaEmpty("JSON Schema: const intersection is empty");
        Invalid("incompatible schema constraints for " + key);
      }
    }
    if (const auto* properties = result.find("properties")) {
      const auto* left_fields = left.find("properties");
      const auto* right_fields = right.find("properties");
      ChargeWork(properties->size() *
                 (1 + (left_fields ? left_fields->size() : 0) +
                  (right_fields ? right_fields->size() : 0)));
      auto allowed = json::Value::object();
      for (const auto& [name, child] : properties->members()) {
        const auto permits = [&](const json::Value& schema) {
          const auto* closed = schema.find("additionalProperties");
          const auto* fields = schema.find("properties");
          return !closed || !closed->is_bool() || closed->as_bool() ||
                 (fields && fields->contains(name));
        };
        if (permits(left) && permits(right))
          allowed.append_member(name, child);
      }
      result["properties"] = std::move(allowed);
    }
    return result;
  }
  // Finite enum/const values still have to satisfy every sibling constraint.
  // Return objects in schema property order, independent of enum key order.
  std::optional<json::Value> ValueFor(const json::Value& schema,
                                      const json::Value& value,
                                      std::size_t depth = 0) {
    if (depth > 256)
      Invalid("enum/const reference expansion exceeds its resource budget");
    auto result = value;
    if (const auto* ref = schema.find("$ref")) {
      auto referenced = ValueFor(*Reference(*ref), value, depth + 1);
      if (!referenced)
        return {};
      result = std::move(*referenced);
    }
    if (const auto* any = schema.find("anyOf")) {
      bool matched = false;
      for (const auto& branch : any->items()) {
        try {
          if (auto candidate = ValueFor(branch, value, depth + 1)) {
            result = std::move(*candidate);
            matched = true;
            break;
          }
        } catch (const JsonSchemaEmpty&) {
        }
      }
      if (!matched)
        return {};
    }
    if (const auto* type = schema.find("type")) {
      if (type->is_string()
              ? !MatchesType(value, type->str())
              : !std::ranges::any_of(type->items(), [&](const auto& t) {
                  return MatchesType(value, t.str());
                }))
        return {};
    }
    if (const auto* enumeration = schema.find("enum");
        enumeration &&
        !std::ranges::any_of(enumeration->items(), [&](const auto& item) {
          return EqualValue(value, item);
        }))
      return {};
    if (const auto* constant = schema.find("const");
        constant && !EqualValue(value, *constant))
      return {};
    if (value.is_string() || value.is_number()) {
      // An untyped schema can admit both strings and numbers; cache each kind.
      auto& check = value_checks_[{&schema, value.is_string()}];
      if (!check)
        check = value.is_string()
                    ? JsonSchemaLexeme::String(StringPredicate(schema))
                    : JsonSchemaLexeme::Number(schema, false);
      if (!check->AcceptValue(value))
        return {};
    } else if (value.is_array()) {
      if ((schema.contains("minItems") &&
           value.size() < schema.find("minItems")->as_size()) ||
          (schema.contains("maxItems") &&
           value.size() > schema.find("maxItems")->as_size()))
        return {};
      if (const auto* items = schema.find("items")) {
        result = json::Value::array();
        for (const auto& item : value.items()) {
          auto candidate = ValueFor(*items, item, depth + 1);
          if (!candidate)
            return {};
          result.push_back(std::move(*candidate));
        }
      }
    } else if (value.is_object()) {
      if (const auto* required = schema.find("required"))
        for (const auto& key : required->items())
          if (!value.contains(key.str()))
            return {};
      static const auto no_properties = json::Value::object();
      const auto* properties = schema.find("properties");
      const auto* additional = schema.find("additionalProperties");
      if (!properties && additional)
        properties = &no_properties;
      if (properties) {
        result = json::Value::object();
        for (const auto& [name, child] : properties->members()) {
          if (const auto* item = value.find(name)) {
            auto candidate = ValueFor(child, *item, depth + 1);
            if (!candidate)
              return {};
            result.append_member(name, std::move(*candidate));
          }
        }
        for (const auto& [name, item] : value.members())
          if (!properties->contains(name)) {
            if (ClosedProperties(schema, ignore_unknown_keys_))
              return {};
            if (additional && additional->is_object() &&
                !(ignore_unknown_keys_ && AdmitsExtraProperties(schema))) {
              auto candidate = ValueFor(*additional, item, depth + 1);
              if (!candidate)
                return {};
              result.append_member(name, std::move(*candidate));
            } else
              result.append_member(name, item);
          }
      }
    }
    return result;
  }
  std::uint32_t ValueLiteral(const json::Value& value) {
    if (!value.is_object() && !value.is_array())
      return Literal(value.dump());
    Sequence parts{Byte(value.is_object() ? '{' : '['), ws_};
    bool comma = false;
    auto separator = [&] {
      if (comma)
        parts.insert(parts.end(), {ws_, Byte(','), ws_});
      comma = true;
    };
    if (value.is_object()) {
      for (const auto& [name, item] : value.members()) {
        separator();
        parts.insert(parts.end(), {Literal(json::Value(name).dump()), ws_,
                                   Byte(':'), ws_, ValueLiteral(item)});
      }
    } else {
      for (const auto& item : value.items()) {
        separator();
        parts.push_back(ValueLiteral(item));
      }
    }
    parts.insert(parts.end(), {ws_, Byte(value.is_object() ? '}' : ']')});
    return Seq(std::move(parts));
  }
  std::uint32_t Primitive(std::string_view type) {
    if (type == "string")
      return string_;
    if (type == "integer")
      return integer_;
    if (type == "number")
      return number_;
    if (type == "boolean")
      return bool_;
    if (type == "null")
      return null_;
    Invalid("unsupported or missing type");
  }
  std::uint32_t Lexeme(std::shared_ptr<const JsonSchemaLexeme> lexeme) {
    const auto symbol = kLexeme | grammar_->lexemes_.size();
    grammar_->lexemes_.push_back(std::move(lexeme));
    return static_cast<std::uint32_t>(symbol);
  }
  // Compile an unsigned interval using shared digit prefixes. Work grows with
  // the number of digits, not the number of integers between the bounds.
  std::uint32_t DigitsBetween(std::string_view low, std::string_view high) {
    if (low.empty())
      return Seq({});
    if (low.find_first_not_of('0') == std::string_view::npos &&
        high.find_first_not_of('9') == std::string_view::npos)
      return Seq(Sequence(low.size(), Range('0', '9')));
    if (low.front() == high.front())
      return Seq(
          {Byte(low.front()), DigitsBetween(low.substr(1), high.substr(1))});
    Sequence choices;
    const std::string zeros(low.size() - 1, '0');
    const std::string nines(low.size() - 1, '9');
    choices.push_back(
        Seq({Byte(low.front()), DigitsBetween(low.substr(1), nines)}));
    if (low.front() + 1 < high.front()) {
      Sequence middle{Range(low.front() + 1, high.front() - 1)};
      middle.insert(middle.end(), low.size() - 1, Range('0', '9'));
      choices.push_back(Seq(std::move(middle)));
    }
    choices.push_back(
        Seq({Byte(high.front()), DigitsBetween(zeros, high.substr(1))}));
    return Alt(choices);
  }
  std::uint32_t UnsignedInterval(const std::string& low,
                                 const std::optional<std::string>& high) {
    Sequence choices;
    const auto last = high ? high->size() : low.size();
    for (std::size_t length = low.size(); length <= last; ++length) {
      const auto first =
          length == low.size() ? low : "1" + std::string(length - 1, '0');
      const auto end =
          high && length == high->size() ? *high : std::string(length, '9');
      if (first <= end)
        choices.push_back(DigitsBetween(first, end));
    }
    if (!high) {
      Sequence longer{Range('1', '9')};
      longer.insert(longer.end(), low.size(), Range('0', '9'));
      longer.push_back(Repeat(Range('0', '9')));
      choices.push_back(Seq(std::move(longer)));
    }
    if (choices.empty())
      throw JsonSchemaEmpty(
          "JSON Schema: numeric bounds describe an empty interval");
    return Alt(choices);
  }
  std::uint32_t Integer(const json::Value& schema) {
    std::optional<double> minimum, maximum;
    for (const auto* key :
         {"minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"}) {
      const auto* value = schema.find(key);
      if (!value)
        continue;
      if (!value->is_number() || !std::isfinite(value->as_double()))
        Invalid(std::string(key) + " must be finite");
      const double number = value->as_double();
      const bool lower = std::string_view(key).ends_with("Minimum") ||
                         std::string_view(key) == "minimum";
      double rounded = lower ? std::ceil(number) : std::floor(number);
      auto& bound = lower ? minimum : maximum;
      if (!bound || (lower ? rounded > *bound : rounded < *bound))
        bound = rounded;
    }
    if (!minimum && !maximum)
      return integer_;
    // JSON stores finite doubles. Fixed notation gives the exact represented
    // integer even for bounds outside int64, without a narrowing conversion.
    auto decimal = [](double value) {
      std::array<char, 512> buffer;
      auto [end, error] =
          std::to_chars(buffer.data(), buffer.data() + buffer.size(),
                        std::abs(value), std::chars_format::fixed, 0);
      if (error != std::errc{})
        Invalid("numeric bound cannot be represented");
      return std::string(buffer.data(), end);
    };
    auto increment = [](std::string value) {
      for (auto i = value.size(); i > 0; --i) {
        if (value[i - 1] != '9') {
          ++value[i - 1];
          return value;
        }
        value[i - 1] = '0';
      }
      return "1" + value;
    };
    auto decrement = [](std::string value) {
      for (auto i = value.size(); i > 0; --i) {
        if (value[i - 1] != '0') {
          --value[i - 1];
          break;
        }
        value[i - 1] = '9';
      }
      if (value.size() > 1 && value.front() == '0')
        value.erase(0, 1);
      return value;
    };
    struct Bound {
      bool negative;
      std::string digits;
    };
    auto bound = [&](std::optional<double> value, const char* exclusive,
                     bool lower) -> std::optional<Bound> {
      if (!value)
        return {};
      Bound result{*value < 0, decimal(*value)};
      const auto* excluded = schema.find(exclusive);
      if (excluded && excluded->as_double() == *value) {
        if (result.digits == "0") {
          result = {!lower, "1"};
        } else if (lower == result.negative) {
          result.digits = decrement(result.digits);
          if (result.digits == "0")
            result.negative = false;
        } else {
          result.digits = increment(result.digits);
        }
      }
      return result;
    };
    const auto low = bound(minimum, "exclusiveMinimum", true);
    const auto high = bound(maximum, "exclusiveMaximum", false);
    auto compare = [](const std::string& a, const std::string& b) {
      return a.size() != b.size() ? (a.size() < b.size() ? -1 : 1)
                                  : a.compare(b);
    };
    if (low && high &&
        (low->negative != high->negative
             ? !low->negative
             : (low->negative ? compare(low->digits, high->digits) < 0
                              : compare(low->digits, high->digits) > 0)))
      throw JsonSchemaEmpty(
          "JSON Schema: numeric bounds describe an empty interval");
    Sequence choices;
    if (!high || !high->negative) {
      choices.push_back(
          UnsignedInterval(low && !low->negative ? low->digits : "0",
                           high ? std::optional(high->digits) : std::nullopt));
    }
    if (!low || low->negative) {
      choices.push_back(Seq(
          {Byte('-'),
           UnsignedInterval(high && high->negative ? high->digits : "1",
                            low ? std::optional(low->digits) : std::nullopt)}));
    }
    if ((!low || low->negative || low->digits == "0") &&
        (!high || !high->negative))
      choices.push_back(Literal("-0"));
    return Alt(choices);
  }
  void Keys(const json::Value& schema) {
    if (!schema.is_object())
      Invalid("each schema must be an object");
    static const std::set<std::string_view> allowed{"type",
                                                    "properties",
                                                    "required",
                                                    "additionalProperties",
                                                    "items",
                                                    "minItems",
                                                    "maxItems",
                                                    "enum",
                                                    "const",
                                                    "anyOf",
                                                    "$defs",
                                                    "$ref",
                                                    "title",
                                                    "description",
                                                    "$schema",
                                                    "$comment",
                                                    "default",
                                                    "examples",
                                                    "deprecated",
                                                    "readOnly",
                                                    "writeOnly",
                                                    "minimum",
                                                    "maximum",
                                                    "exclusiveMinimum",
                                                    "exclusiveMaximum",
                                                    "multipleOf",
                                                    "pattern",
                                                    "format",
                                                    "minLength",
                                                    "maxLength"};
    for (const auto& [key, value] : schema.members()) {
      if (!allowed.contains(key) && !ignore_unknown_keys_)
        Invalid("unsupported keyword: " + key);
      if ((key == "title" || key == "description") && !value.is_string())
        Invalid(key + " must be a string");
      // Best-effort compiles ignore unknown keywords; a malformed annotation
      // there is ignored too rather than discarding the typed grammar.
      if ((key == "$schema" || key == "$comment") && !value.is_string() &&
          !ignore_unknown_keys_)
        Invalid(key + " must be a string");
      if (key == "anyOf" && (!value.is_array() || value.empty()))
        Invalid("anyOf needs at least one branch");
    }
  }
  std::uint32_t Visit(const json::Value& schema, std::size_t depth) {
    if (const auto found = compiled_.find(&schema); found != compiled_.end())
      return found->second;
    const auto id = New();
    compiled_[&schema] = id;
    try {
      const auto body = VisitBody(schema, depth);
      grammar_->rules_[id] = {{body}};
    } catch (const JsonSchemaEmpty&) {
      grammar_->rules_[id] = {};
    }
    return id;
  }
  void CountStrings(std::string_view value) {
    string_characters_ += std::ranges::count_if(
        value, [](unsigned char c) { return (c & 0xc0) != 0x80; });
    if (string_characters_ > 120000)
      Invalid(
          "property/definition names and enum/const strings exceed 120000 "
          "characters");
  }
  void CountValueStrings(const json::Value& value) {
    if (value.is_string())
      CountStrings(value.str());
    else if (value.is_array())
      for (const auto& item : value.items())
        CountValueStrings(item);
    else if (value.is_object())
      for (const auto& [name, item] : value.members()) {
        CountStrings(name);
        CountValueStrings(item);
      }
  }
  std::uint32_t VisitBody(const json::Value& schema, std::size_t depth) {
    if (!schema.is_object())
      Invalid("each schema must be an object");
    if (depth > kMaxDepth)
      Invalid("maximum schema depth is 16");
    Keys(schema);
    if (const auto* defs = schema.find("$defs")) {
      if (!defs->is_object())
        Invalid("$defs must be an object");
      for (const auto& [name, value] : defs->members()) {
        CountStrings(name);
        Visit(value, depth);
      }
    }
    if (const auto* ref = schema.find("$ref")) {
      const auto siblings = Constraints(schema, {"$ref", "$defs"});
      return siblings.empty()
                 ? Visit(*Reference(*ref), depth)
                 : Visit(Store(Conjoin(*Reference(*ref), siblings)), depth);
    }
    if (const auto* any = schema.find("anyOf")) {
      if (!any->is_array() || any->size() == 0)
        Invalid("anyOf needs at least one branch");
      const auto siblings = Constraints(schema, {"anyOf", "$defs"});
      Sequence branches;
      for (const auto& value : any->items()) {
        try {
          branches.push_back(
              Visit(siblings.empty() ? value : Store(Conjoin(value, siblings)),
                    depth + 1));
        } catch (const JsonSchemaEmpty&) {
        }
      }
      return Alt(branches);
    }
    const auto* type = schema.find("type");
    // An unconstrained leaf is a valid JSON Schema, not a reason to discard
    // the requirements on its containing array/object.
    if (!type && open_objects_ && Constraints(schema, {}).empty())
      return GenericValue(kMaxDepth - depth);
    std::vector<std::string> types;
    if (type && type->is_string())
      types.push_back(type->str());
    else if (type && type->is_array() && type->size() > 0 &&
             type->size() <= 2) {
      for (const auto& value : type->items()) {
        if (!value.is_string())
          Invalid("type members must be strings");
        types.push_back(value.str());
      }
      if (types.size() == 2 &&
          std::count(types.begin(), types.end(), "null") != 1)
        Invalid("type unions must be nullable; use anyOf otherwise");
    } else
      Invalid("type must be a string or nullable type array");
    const bool object = std::ranges::find(types, "object") != types.end();
    const bool array = std::ranges::find(types, "array") != types.end();
    for (const auto& [key, value] : schema.members()) {
      (void)value;
      if ((key == "properties" || key == "required" ||
           key == "additionalProperties") &&
          !object)
        Invalid("object keyword on a non-object schema");
      if ((key == "items" || key == "minItems" || key == "maxItems") && !array)
        Invalid("array keyword on a non-array schema");
      if ((key == "minimum" || key == "maximum" || key == "exclusiveMinimum" ||
           key == "exclusiveMaximum" || key == "multipleOf") &&
          std::ranges::find(types, "integer") == types.end() &&
          std::ranges::find(types, "number") == types.end())
        Invalid("numeric constraint on a non-numeric schema");
      if ((key == "pattern" || key == "format" || key == "minLength" ||
           key == "maxLength") &&
          std::ranges::find(types, "string") == types.end() &&
          !(ignore_unknown_keys_ && key == "format"))
        Invalid("string constraint on a non-string schema");
    }
    if (schema.contains("enum") || schema.contains("const")) {
      // Validate the entire underlying schema even when the finite choices
      // would otherwise hide malformed properties, items or predicates.
      const auto& base = Store(Without(schema, {"enum", "const", "$defs"}));
      Visit(base, depth);
      json::Value::Array values;
      if (const auto* enumeration = schema.find("enum")) {
        if (!enumeration->is_array() || enumeration->size() == 0)
          Invalid("enum must be a nonempty array");
        values = enumeration->items();
      } else
        values.push_back(*schema.find("const"));
      enum_values_ += values.size();
      if (enum_values_ > 1000)
        Invalid("maximum enum/const value count is 1000");
      Sequence choices;
      std::size_t enum_characters = 0;
      for (const auto& value : values) {
        CountValueStrings(value);
        if (!std::ranges::any_of(
                types, [&](const auto& t) { return MatchesType(value, t); }))
          Invalid("enum/const value does not match its type");
        if (value.is_string()) {
          enum_characters += std::ranges::count_if(
              value.str(), [](unsigned char c) { return (c & 0xc0) != 0x80; });
          if (values.size() > 250 && enum_characters > 15000)
            Invalid(
                "an enum with more than 250 entries is limited to 15000 string "
                "characters");
        }
        if (const auto* constant = schema.find("const");
            constant && !EqualValue(value, *constant))
          continue;
        try {
          if (auto canonical = ValueFor(base, value))
            choices.push_back(ValueLiteral(*canonical));
        } catch (const JsonSchemaEmpty&) {
        }
      }
      if (choices.empty())
        throw JsonSchemaEmpty(
            "JSON Schema: enum/const has no value satisfying its constraints");
      return Alt(choices);
    }
    Sequence alternatives;
    for (const auto& name : types) {
      if (name == "object")
        alternatives.push_back(Object(schema, depth));
      else if (name == "array")
        alternatives.push_back(Array(schema, depth));
      else if ((name == "integer" && schema.contains("multipleOf")) ||
               (name == "number" &&
                (schema.contains("minimum") || schema.contains("maximum") ||
                 schema.contains("exclusiveMinimum") ||
                 schema.contains("exclusiveMaximum") ||
                 schema.contains("multipleOf"))))
        alternatives.push_back(
            Lexeme(JsonSchemaLexeme::Number(schema, name == "integer")));
      else if (name == "string" &&
               (schema.contains("pattern") || schema.contains("format") ||
                schema.contains("minLength") || schema.contains("maxLength")))
        alternatives.push_back(
            Lexeme(JsonSchemaLexeme::String(StringPredicate(schema))));
      else if (name == "integer")
        alternatives.push_back(Integer(schema));
      else
        alternatives.push_back(Primitive(name));
    }
    return Alt(alternatives);
  }
  const json::Value* Reference(const json::Value& reference) const {
    return JsonConstraint::ResolveReference(schema_, reference);
  }
  std::uint32_t Object(const json::Value& schema, std::size_t depth) {
    static const auto empty_properties = json::Value::object();
    const auto* properties = schema.find("properties");
    if (!properties)
      properties = &empty_properties;
    const auto* additional = schema.find("additionalProperties");
    // As in llama.cpp common/json-schema.cpp at 23b0202a1, a response object
    // that declares properties without additionalProperties stays closed.
    const bool closed = ClosedProperties(schema, ignore_unknown_keys_) ||
                        (open_response_objects_ && !additional &&
                         schema.contains("properties"));
    if (!properties->is_object() ||
        (additional && !additional->is_bool() && !additional->is_object()))
      Invalid("invalid object properties or additionalProperties");
    if (!closed && !open_objects_ && !open_response_objects_)
      Invalid("objects require properties and additionalProperties: false");
    properties_ += properties->size();
    if (properties_ > 5000)
      Invalid("maximum property count is 5000");
    std::set<std::string> required;
    if (const auto* fields = schema.find("required")) {
      if (!fields->is_array())
        Invalid("required must be an array");
      for (const auto& field : fields->items()) {
        if (!field.is_string() || !properties->contains(field.str()) ||
            !required.insert(field.str()).second)
          Invalid("required contains an unknown or duplicate property");
      }
    }
    if (strict_ && required.size() != properties->size())
      Invalid(
          "strict schemas require every property (use null for optional "
          "values)");
    // Two suffix states represent whether a comma is needed. Optional fields
    // remain in schema order without enumerating every property subset.
    std::array<std::uint32_t, 2> suffix{Seq({}), Seq({})};
    if (!closed) {
      // Open-object approach: llama.cpp common/json-schema-to-grammar.cpp at
      // e358d59178377be4c58ba567925e05faadbccb57. Retain declared field schemas
      // and allow extra keys after them. Exclude declared names from
      // the wildcard rule: otherwise an extra, incorrectly typed duplicate
      // could overwrite the validated field. Match decoded Unicode so JSON
      // escapes cannot bypass the exclusion.
      std::uint32_t key = string_;
      if (!properties->empty()) {
        std::string pattern = "^(?!(?:";
        bool separator = false;
        for (const auto& [name, value] : properties->members()) {
          (void)value;
          if (separator)
            pattern += '|';
          separator = true;
          pattern += RegexLiteral(name);
        }
        pattern += ")$)";
        auto predicate = json::Value::object();
        predicate["pattern"] = std::move(pattern);
        key = Lexeme(JsonSchemaLexeme::String(predicate));
      }
      const auto value =
          additional && additional->is_object() &&
                  !(ignore_unknown_keys_ && AdmitsExtraProperties(schema))
              ? Visit(*additional, depth + 1)
              : GenericValue(kMaxDepth - depth);
      const auto member = Seq({key, ws_, Byte(':'), ws_, value});
      const auto tail = Repeat(Seq({ws_, Byte(','), ws_, member}));
      suffix = {Optional(Seq({member, tail})), tail};
    }
    for (auto it = properties->members().rbegin();
         it != properties->members().rend(); ++it) {
      const auto& [key, value] = *it;
      CountStrings(key);
      const auto member = Seq({Literal(json::Value(key).dump()), ws_, Byte(':'),
                               ws_, Visit(value, depth + 1)});
      std::array<std::uint32_t, 2> next;
      for (unsigned comma = 0; comma < 2; ++comma) {
        Sequence sequence;
        if (comma)
          sequence = {ws_, Byte(','), ws_};
        sequence.insert(sequence.end(), {member, suffix[1]});
        Rule rule{std::move(sequence)};
        if (!required.contains(key))
          rule.push_back({suffix[comma]});
        next[comma] = New(std::move(rule));
      }
      suffix = next;
    }
    return Seq({Byte('{'), ws_, suffix[0], ws_, Byte('}')});
  }
  std::uint32_t Array(const json::Value& schema, std::size_t depth) {
    const auto* items = schema.find("items");
    if (!items)
      Invalid("arrays require an items schema");
    auto bound = [&](const char* name, std::size_t fallback) {
      const auto* value = schema.find(name);
      if (!value)
        return fallback;
      if (!value->is_number() || value->as_double() < 0 ||
          value->as_double() > std::numeric_limits<std::uint32_t>::max() ||
          std::floor(value->as_double()) != value->as_double())
        Invalid("array bounds must be nonnegative 32-bit integers");
      return value->as_size();
    };
    const auto minimum = bound("minItems", 0);
    const auto maximum =
        bound("maxItems", std::numeric_limits<std::uint32_t>::max());
    if (minimum > maximum)
      throw JsonSchemaEmpty("JSON Schema: minItems exceeds maxItems");
    const auto item = Visit(*items, depth + 1);
    if (maximum == 0)
      return Seq({Byte('['), ws_, Byte(']')});
    const auto additional = Seq({ws_, Byte(','), ws_, item});
    const auto required = minimum ? minimum - 1 : 0;
    const auto tail = schema.contains("maxItems")
                          ? AtMost(additional, maximum - required - 1)
                          : Repeat(additional);
    auto members = Seq({item, Exact(additional, required), tail});
    if (!minimum)
      members = Optional(members);
    return Seq({Byte('['), ws_, members, ws_, Byte(']')});
  }
  const json::Value& schema_;
  bool strict_;
  bool open_objects_;
  // Unlike open_objects_, this admits undeclared keys only when
  // additionalProperties is true or a schema, or the object declares no
  // properties. Untyped leaves and unsupported keywords remain errors.
  bool open_response_objects_;
  bool ignore_unknown_keys_{false};
  std::shared_ptr<JsonConstraint> grammar_{new JsonConstraint};
  std::uint32_t ws_, string_, integer_, number_, bool_, null_;
  std::map<std::size_t, std::uint32_t> generic_values_;
  // LFM2: pythonic literal pieces, built by Lfm2Calls.
  std::uint32_t lfm2_string_{0}, lfm2_true_{0}, lfm2_false_{0}, lfm2_none_{0},
      lfm2_ident_{0}, lfm2_space_{0};
  std::map<std::size_t, std::uint32_t> lfm2_values_;
  std::map<const json::Value*, std::uint32_t> compiled_;
  std::deque<json::Value> derived_;
  std::size_t conjoin_calls_ = 0;
  std::size_t conjoin_work_ = 0;
  std::map<std::pair<const json::Value*, bool>,
           std::shared_ptr<const JsonSchemaLexeme>>
      value_checks_;
  std::size_t properties_{0}, enum_values_{0}, string_characters_{0};
};

std::shared_ptr<const JsonConstraint> JsonConstraint::Compile(
    const json::Value& schema, bool strict, bool open_objects) {
  const auto key = std::string(strict ? "strict:" : "schema:") +
                   (open_objects ? "open:" : "") + schema.dump();
  if (key.size() > kMaxSchemaBytes)
    Invalid("maximum schema size is 2 MiB");
  static GrammarCache<std::string> cache(16);
  if (auto found = cache.Find(key))
    return found;
  const JsonSchemaRegex::SharedWork patterns;
  auto grammar = JsonConstraintCompiler(schema, strict, false, open_objects)
                     .Compile(false);
  return cache.Keep(key, std::move(grammar));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::Lfm2RequiredCall(
    const std::vector<Lfm2Tool>& tools, bool parallel) {
  if (tools.empty())
    Invalid("an LFM2 required call needs a tool");
  const json::Value schema;
  return JsonConstraintCompiler(schema, true).Lfm2Calls(tools, parallel);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::Object() {
  static const auto grammar = [] {
    const json::Value schema;
    return JsonConstraintCompiler(schema, false).Compile(true);
  }();
  return grammar;
}

std::shared_ptr<const JsonConstraint> JsonConstraint::ToolParameters(
    const json::Value& schema, bool strict, ToolFormat format) {
  // Ordinary agent tools leave nested objects open. Preserve their declared
  // requirements/types and native framing without relaxing strict output
  // schemas or injecting a second protocol into the model's chat template.
  using Key = std::tuple<std::string, bool, ToolFormat>;
  // Every tool of a request has its own grammar, and an agent may send a
  // hundred of them on every turn: the limit is their memory, not a number.
  static GrammarCache<Key> cache(std::size_t{64} << 20);
  const Key key{schema.dump(), strict, format};
  if (std::get<0>(key).size() > kMaxSchemaBytes)
    Invalid("maximum schema size is 2 MiB");
  if (auto found = cache.Find(key))
    return found;
  const JsonSchemaRegex::SharedWork patterns;
  const auto* properties = schema.find("properties");
  const auto* additional = schema.find("additionalProperties");
  const bool untyped = !strict && (!properties || properties->empty()) &&
                       (!additional || additional->is_bool());
  auto normalized = schema;
  // A root reference already supplies the object schema. Injecting an empty,
  // closed sibling object would intersect away its declared arguments.
  if (!strict && !normalized.contains("$ref")) {
    if (!normalized.contains("type"))
      normalized["type"] = "object";
    // Finite object values also supply their own fields.
    if (!normalized.contains("const") && !normalized.contains("enum")) {
      if (!normalized.contains("properties"))
        normalized["properties"] = json::Value::object();
      if (!normalized.contains("additionalProperties"))
        normalized["additionalProperties"] = false;
    }
  }
  std::shared_ptr<const JsonConstraint> grammar;
  bool best_effort = false;
  // As in llama.cpp, a required call uses the same argument grammar as an
  // optional one; tool_choice only decides whether a call must happen.
  try {
    // Validation-only on native models; generic JSON models keep this grammar.
    grammar = JsonConstraintCompiler(normalized, strict, true).Compile(false);
  } catch (const std::invalid_argument&) {
    if (strict)
      throw;
    best_effort = true;
    // Unsupported non-strict keywords are guidance, but must not discard
    // supported nested requirements, bounds or finite values.
    try {
      grammar =
          JsonConstraintCompiler(normalized, strict, true).Compile(false, true);
    } catch (const std::invalid_argument&) {
      grammar.reset();
    }
  }
  const bool preserve_root =
      grammar && (schema.contains("const") || schema.contains("enum") ||
                  schema.contains("anyOf") || schema.contains("$ref"));
  const bool open =
      additional && additional->is_bool() && additional->as_bool();
  // Use the same untyped decision on both routes: a JSON-only neighbor must
  // not turn a best-effort tool into an empty-arguments grammar (#324).
  const bool open_untyped =
      grammar && untyped && !preserve_root &&
      !ClosedProperties(schema, best_effort) && (best_effort || open) &&
      !((format == ToolFormat::kQwen || format == ToolFormat::kFlint ||
         format == ToolFormat::kMiniCpm5) &&
        HasPropertySchemas(schema));
  if (open_untyped) {
    grammar = OpenToolParameters(format);
  } else if (grammar && format != ToolFormat::kJson) {
    try {
      grammar = JsonConstraintCompiler(normalized, strict, true)
                    .ToolParameters(format, best_effort);
    } catch (const std::invalid_argument&) {
      if (strict)
        throw;
      grammar.reset();
      best_effort = true;
    }
  }
  if (!grammar && format == ToolFormat::kJson && !strict)
    grammar = Object();
  if (!grammar && best_effort && open_untyped)
    grammar = OpenToolParameters(format);
  // Never switch a native model to a JSON envelope: one tool's schema would
  // change every call's syntax and contradict the chat template and history
  // (#383). Keep native tags and enforce what they can carry, as llama.cpp.
  if (!grammar && format != ToolFormat::kJson) {
    try {
      grammar = JsonConstraintCompiler(normalized, strict, true)
                    .LooseToolParameters(format);
    } catch (const std::invalid_argument&) {
      grammar = OpenToolParameters(format);
    }
  }
  // About the bytes it takes: a rule 100, a lexeme with its tables 16 KiB.
  const std::size_t weight =
      std::max(std::size_t{64} << 10, std::get<0>(key).size() +
                                          (grammar->rules_.size() * 100) +
                                          (grammar->lexemes_.size() << 14));
  return cache.Keep(key, std::move(grammar), weight);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::OpenToolParameters(
    ToolFormat format) {
  if (format == ToolFormat::kJson)
    return Object();
  static const auto qwen = [] {
    const auto schema = json::Value::object();
    return JsonConstraintCompiler(schema, false)
        .OpenToolParameters(ToolFormat::kQwen);
  }();
  static const auto deepseek = [] {
    const auto schema = json::Value::object();
    return JsonConstraintCompiler(schema, false)
        .OpenToolParameters(ToolFormat::kDeepSeek);
  }();
  static const auto flint = [] {
    const auto schema = json::Value::object();
    return JsonConstraintCompiler(schema, false)
        .OpenToolParameters(ToolFormat::kFlint);
  }();
  static const auto minicpm5 = [] {
    const auto schema = json::Value::object();
    return JsonConstraintCompiler(schema, false)
        .OpenToolParameters(ToolFormat::kMiniCpm5);
  }();
  return format == ToolFormat::kMiniCpm5 ? minicpm5
         : format == ToolFormat::kFlint  ? flint
         : format == ToolFormat::kQwen   ? qwen
                                         : deepseek;
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithReasoning(
    std::shared_ptr<const JsonConstraint> answer, std::string_view end) {
  if (end.empty())
    Invalid("a thought grammar needs its end");
  // Cache separately from schema compilation. No mutable phase belongs to the
  // model or cache: the normal grammar stack carries it through sampler copies,
  // draft rejection and request restart. The key carries the end, so two
  // families that share a compiled schema keep their own thought ends.
  using Key = std::pair<std::shared_ptr<const JsonConstraint>, std::string>;
  static GrammarCache<Key> cache(16);
  const Key key{answer, std::string(end)};
  if (auto found = cache.Find(key))
    return found;
  auto grammar = std::shared_ptr<JsonConstraint>(new JsonConstraint(*answer));
  grammar->admits_reasoning_ = true;
  if (!answer->reasoning_tool_prefix_.empty()) {
    grammar->follows_thought_ = true;
    using End = JsonSchemaLexeme::ReasoningEnd;
    const auto lexeme = [&](End close) {
      const auto id =
          static_cast<std::uint32_t>(kLexeme | grammar->lexemes_.size());
      grammar->lexemes_.push_back(
          JsonSchemaLexeme::Reasoning(answer->reasoning_tool_prefix_, close));
      return id;
    };
    Rule roots{{lexeme(End::kExplicit), answer->root_},
               {lexeme(End::kTool), answer->reasoning_tool_root_}};
    if (grammar->automatic_tools_) {
      roots.push_back({});
      roots.push_back({lexeme(End::kUnfinished)});
    }
    grammar->root_ = grammar->rules_.size();
    grammar->rules_.push_back(std::move(roots));
    return cache.Keep(key, std::move(grammar));
  }
  // The table below is sized for the longest end a runner names (the channel
  // markers are 10 bytes); a longer one is refused rather than truncated.
  constexpr std::size_t kMaxEndBytes = 32;
  if (end.size() > kMaxEndBytes)
    Invalid("a thought end longer than 32 bytes is not supported");
  const auto base = static_cast<std::uint32_t>(grammar->rules_.size());
  grammar->rules_.resize(base + end.size());
  std::array<std::bitset<256>, kMaxEndBytes + 1> transitions;
  for (std::size_t prefix = 0; prefix < end.size(); ++prefix) {
    // Automatic calls must not turn a natural reasoning-only stop into a
    // mandatory call. The request's output cap also remains independent.
    if (grammar->automatic_tools_)
      grammar->rules_[base + prefix].push_back({});
    for (auto& row : transitions)
      row.reset();
    for (unsigned byte = 0; byte < 256; ++byte) {
      std::string candidate(end.substr(0, prefix));
      candidate += static_cast<char>(byte);
      std::size_t matched = std::min(candidate.size(), end.size());
      while (matched && !candidate.ends_with(end.substr(0, matched)))
        --matched;
      transitions[matched].set(byte);
    }
    for (std::size_t matched = 0; matched <= end.size(); ++matched) {
      if (transitions[matched].none())
        continue;
      const auto terminal = kTerminal | grammar->classes_.size();
      grammar->classes_.push_back(transitions[matched]);
      grammar->rules_[base + prefix].push_back(
          {static_cast<std::uint32_t>(terminal),
           matched == end.size() ? answer->root_
                                 : base + static_cast<std::uint32_t>(matched)});
    }
  }
  grammar->root_ = base;
  return cache.Keep(key, std::move(grammar));
}

JsonConstraint::Thought JsonConstraint::ThoughtAt(const State& state) const {
  if (!follows_thought_)
    return Thought::kUnknown;
  auto place = Thought::kOutside;
  for (const auto& stack : state) {
    if (stack.symbols.empty())
      continue;
    const auto symbol = stack.symbols.back();
    if ((symbol & kTerminal) != 0 &&
        (symbol & ~kTerminal) >= thought_classes_begin_ &&
        (symbol & ~kTerminal) < thought_classes_end_)
      return Thought::kInside;
    if (!(symbol & kLexeme))
      continue;
    const auto& lexeme = *lexemes_.at(symbol & ~kLexeme);
    if (!lexeme.IsReasoning())
      continue;
    if (!lexeme.PlainReasoning(stack.lexeme))
      return Thought::kBoundary;
    place = Thought::kInside;
  }
  return place;
}

JsonConstraint::State JsonConstraint::WithoutThought(State state) const {
  if (thought_rule_ == UINT32_MAX || ThoughtAt(state) != Thought::kOutside)
    return state;
  const auto thinks = [&](const Stack& stack) {
    return std::ranges::find(stack.symbols, thought_rule_) !=
           stack.symbols.end();
  };
  if (!std::ranges::all_of(state, thinks))
    std::erase_if(state, thinks);
  return state;
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithOptionalReasoning(
    std::shared_ptr<const JsonConstraint> answer, std::string_view opener,
    std::string_view end) {
  // The model MAY open its own thought block. Behind it follows what may
  // follow a block the prompt opened: the answer or, where WithTools recorded
  // a native call prefix, a call as well. The key carries both tags, so two
  // families that share a compiled schema keep their own framing.
  using Key = std::tuple<std::shared_ptr<const JsonConstraint>, std::string,
                         std::string>;
  if (!answer)
    return answer;
  if (opener.empty() || end.empty())
    Invalid("an optional thought grammar needs its tags");
  static GrammarCache<Key> cache(16);
  const Key key{answer, std::string(opener), std::string(end)};
  if (auto found = cache.Find(key))
    return found;
  const bool calls = !answer->reasoning_tool_prefix_.empty();
  // A copy: the rules of `answer` keep their numbers in it.
  auto grammar = std::shared_ptr<JsonConstraint>(
      new JsonConstraint(calls ? *answer : *WithReasoning(answer, end)));
  grammar->admits_reasoning_ = true;
  grammar->follows_thought_ = calls;
  using End = JsonSchemaLexeme::ReasoningEnd;
  const auto lexeme = [&](End close) {
    const auto id =
        static_cast<std::uint32_t>(kLexeme | grammar->lexemes_.size());
    grammar->lexemes_.push_back(
        JsonSchemaLexeme::Reasoning(answer->reasoning_tool_prefix_, close));
    return id;
  };
  // A byte-literal rule for the opening tag, as WithTools' literal lambda:
  // terminals are single bytes and the vocabulary pieces span them.
  const auto think = [&] {
    Sequence bytes;
    for (const unsigned char byte : opener)
      bytes.push_back(kTerminal | byte);
    const auto id = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({std::move(bytes)});
    return id;
  }();
  // Answer directly, or think and then answer, call, or (automatic tools) stop
  // inside the thought.
  Rule roots{{answer->root_}};
  if (calls) {
    roots.push_back({think, lexeme(End::kExplicit), answer->root_});
    roots.push_back({think, lexeme(End::kTool), answer->reasoning_tool_root_});
    if (grammar->automatic_tools_)
      roots.push_back({think, lexeme(End::kUnfinished)});
  } else {
    roots.push_back({think, grammar->root_});
  }
  grammar->root_ = grammar->rules_.size();
  grammar->rules_.push_back(std::move(roots));
  return cache.Keep(key, std::move(grammar));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithChannels(
    std::shared_ptr<const JsonConstraint> answer, const Channels& channels) {
  const auto& [start, header, header_end, end, written, thought, answer_to,
               updates, calls, call_start, call_end, call_close] = channels;
  if (start.empty() || header.empty() || header_end.empty() || end.empty() ||
      !(start + header).starts_with(written) ||
      (answer_to.empty() && calls.empty()))
    throw std::invalid_argument(
        "a channel grammar needs its framing and a recipient");
  // Shared like the other wrappers, so a schema keeps its token masks from one
  // request to the next.
  using Key = std::pair<std::shared_ptr<const JsonConstraint>, Channels>;
  static GrammarCache<Key> cache(16);
  Key key{answer, channels};
  if (auto found = cache.Find(key))
    return found;
  auto grammar = std::shared_ptr<JsonConstraint>(
      answer ? new JsonConstraint(*answer) : new JsonConstraint());
  auto& rules = grammar->rules_;
  auto& classes = grammar->classes_;
  grammar->admits_reasoning_ = !thought.empty();
  grammar->free_classes_ = static_cast<std::uint32_t>(classes.size());
  if (!answer) {
    // Free text holds every token, those without text too, so that nothing is
    // left for the sampler to mask in it.
    grammar->stop_only_when_complete_ = !call_end.empty();
    grammar->automatic_tools_ = true;
  }
  const auto rule = [&](Rule alternatives) {
    if (rules.size() >= kMaxRules)
      Invalid("channel grammar exceeds its resource budget");
    rules.push_back(std::move(alternatives));
    return static_cast<std::uint32_t>(rules.size() - 1);
  };
  const auto terminal = [&](const std::bitset<256>& bytes) {
    classes.push_back(bytes);
    return static_cast<std::uint32_t>(kTerminal | (classes.size() - 1));
  };
  std::array<std::uint32_t, 256> single{};
  const auto byte = [&](char value) {
    const auto index = static_cast<unsigned char>(value);
    if (single[index] == 0)
      single[index] = terminal(std::bitset<256>().set(index));
    return single[index];
  };
  const auto literal = [&](std::string_view text) {
    Sequence bytes;
    for (const char value : text)
      bytes.push_back(byte(value));
    return rule({std::move(bytes)});
  };
  // One rule for each place in the header; the last one is the choice of the
  // recipient.
  const auto new_headers = [&] {
    std::vector<std::uint32_t> places;
    for (std::size_t i = 0; i <= header.size(); ++i)
      places.push_back(rule({}));
    return places;
  };
  const auto headers = new_headers();
  const auto next_message = headers.front();
  // A reply that has to be a call thinks once. A model that would rather talk
  // opened one empty thought after the other until the reply was full.
  const bool thinks_once = answer_to.empty() && !thought.empty();
  const auto later = thinks_once ? new_headers() : headers;
  const auto behind_thought = later.front();
  // A spent thought budget closes the message it finds, and that can be a
  // header the reply has only begun.
  Sequence closed;
  if (!thought.empty())
    closed = {literal(end + start), behind_thought};
  const auto close_early = [&](std::uint32_t id) {
    if (!closed.empty())
      rules[id].push_back(closed);
  };
  for (std::size_t i = 0; i < headers.size(); ++i) {
    if (i < header.size())
      rules[headers[i]].push_back({byte(header[i]), headers[i + 1]});
    close_early(headers[i]);
    if (thinks_once && i < header.size())
      rules[later[i]].push_back({byte(header[i]), later[i + 1]});
  }
  // Free text that knows how much of the next message's start its last bytes
  // are: one rule for each of those lengths.
  const std::string next = end + start;
  const auto text = [&](bool may_end, std::uint32_t behind) {
    std::vector<std::uint32_t> places;
    for (std::size_t i = 0; i < next.size(); ++i)
      places.push_back(rule({}));
    for (std::size_t i = 0; i < next.size(); ++i) {
      std::map<std::uint32_t, std::bitset<256>> to;
      for (unsigned value = 0; value < 256; ++value) {
        const auto seen = next.substr(0, i) + static_cast<char>(value);
        std::size_t skip = 0;
        while (!next.starts_with(std::string_view(seen).substr(skip)))
          ++skip;
        const auto length = seen.size() - skip;
        to[length == next.size() ? behind : places[length]].set(value);
      }
      if (may_end)
        rules[places[i]].push_back({});
      for (const auto& [target, bytes] : to)
        rules[places[i]].push_back({terminal(bytes), target});
    }
    return places.front();
  };
  // The text of the only call: free up to its end, which has to come before
  // the end of the message.
  const auto one_call_body = [&] {
    std::map<std::string, std::uint32_t> places;
    for (const auto& tag : {call_end, end})
      for (std::size_t i = 0; i < tag.size(); ++i)
        if (!places.contains(tag.substr(0, i)))
          places.emplace(tag.substr(0, i), rule({}));
    const auto close = literal(call_close);
    for (const auto& [seen, place] : places) {
      std::map<std::uint32_t, std::bitset<256>> to;
      for (unsigned value = 0; value < 256; ++value) {
        auto now = seen + static_cast<char>(value);
        if (now.ends_with(end))
          continue;
        const bool done = now.ends_with(call_end);
        while (!done && !places.contains(now))
          now.erase(0, 1);
        to[done ? close : places.at(now)].set(value);
      }
      for (const auto& [target, bytes] : to)
        rules[place].push_back({terminal(bytes), target});
    }
    return places.at("");
  };
  const bool either = !answer_to.empty() && !calls.empty();
  const auto name_end = literal(header_end);
  Rule recipients;
  if (!thought.empty()) {
    auto place = rule({{name_end, text(either, behind_thought)}});
    close_early(place);
    for (std::size_t i = thought.size(); i-- > 0;) {
      place = rule({{byte(thought[i]), place}});
      close_early(place);
    }
    recipients.push_back({place});
  }
  if (!answer_to.empty()) {
    auto body = answer ? answer->root_ : rule({{}});
    if (!answer)
      rules[body].push_back({terminal(std::bitset<256>().set()), body});
    recipients.push_back({literal(answer_to), name_end, body});
  }
  const auto add_rest = [&](Rule& to, std::uint32_t behind) {
    if (!updates.empty()) {
      const auto body = text(either, behind);
      for (const auto& name : updates)
        to.push_back({literal(name), name_end, body});
    }
    if (!calls.empty()) {
      const auto body =
          call_end.empty() ? text(/*may_end=*/true, behind) : one_call_body();
      const auto open = literal(call_start);
      for (const auto& name : calls)
        to.push_back({literal(name), name_end, open, body});
    }
  };
  add_rest(recipients, next_message);
  if (thinks_once) {
    Rule rest;
    add_rest(rest, behind_thought);
    rules[later.back()] = std::move(rest);
  }
  auto& choice = rules[headers.back()];
  choice.insert(choice.end(), recipients.begin(), recipients.end());
  grammar->root_ =
      written.size() >= start.size()
          ? headers[written.size() - start.size()]
          : rule({{literal(start.substr(written.size())), next_message}});
  return cache.Keep(key, std::move(grammar));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithTools(
    std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
    bool required, bool parallel, ToolFormat format) {
  const bool messages = format == ToolFormat::kInkling2;
  if (tools.empty() && !(messages && answer))
    return answer;
  using Key = std::tuple<std::shared_ptr<const JsonConstraint>,
                         std::vector<Tool>, bool, bool, ToolFormat>;
  static GrammarCache<Key> cache(16);
  const Key key{answer, tools, required, parallel, format};
  if (auto found = cache.Find(key))
    return found;
  const bool plain_answer = !answer;
  auto grammar = std::shared_ptr<JsonConstraint>(
      new JsonConstraint(answer ? *answer : *Object()));
  grammar->stop_only_when_complete_ = !plain_answer && !parallel;
  grammar->automatic_tools_ = plain_answer && !required;
  Rule alternatives;
  if (!required && answer && !messages)
    alternatives.push_back({answer->root_});
  auto check_capacity = [&](std::size_t rules, std::size_t classes,
                            std::size_t lexemes,
                            std::size_t argument_sets = 0) {
    auto fits = [](std::size_t current, std::size_t extra) {
      return current <= kMaxRules && extra <= kMaxRules - current;
    };
    if (!fits(grammar->rules_.size(), rules) ||
        !fits(grammar->classes_.size(), classes) ||
        !fits(grammar->lexemes_.size(), lexemes) ||
        !fits(grammar->argument_sets_.size(), argument_sets))
      Invalid("combined tool grammar exceeds its resource budget");
  };
  auto literal = [&](std::string_view text) {
    check_capacity(1, 0, 0);
    Sequence bytes;
    for (unsigned char byte : text)
      bytes.push_back(kTerminal | byte);
    const auto id = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({std::move(bytes)});
    return id;
  };
  const bool deepseek = format == ToolFormat::kDeepSeek;
  const bool minicpm5 = format == ToolFormat::kMiniCpm5;
  const bool json_calls = format == ToolFormat::kJson || messages;
  const std::string_view marker = deepseek   ? "<｜DSML｜tool_calls>"
                                  : minicpm5 ? "<function name=\""
                                  : messages ? "<|message_model|>"
                                             : "<tool_call>";
  const auto end = literal(format == ToolFormat::kJson       ? "}</tool_call>"
                           : format == ToolFormat::kFlint    ? "</tool_call>"
                           : format == ToolFormat::kMiniCpm5 ? "</function>"
                           : messages ? "}<|end_message|>"
                           : deepseek ? "</｜DSML｜invoke>"
                                      : "</function>\n</tool_call>");
  const auto calls = static_cast<std::uint32_t>(grammar->rules_.size());
  grammar->rules_.push_back({});
  // In tool-only mode ordinary text remains unconstrained until a canonical
  // call marker. The small prefix automaton is carried by the request grammar,
  // including across tokens, speculative rollback and sampler copies.
  auto text = [&](std::string_view marker, std::uint32_t target,
                  bool may_end = true) {
    check_capacity(marker.size(), marker.size() * 256, 0);
    const auto base = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.resize(base + marker.size());
    for (std::size_t prefix = 0; prefix < marker.size(); ++prefix) {
      if (may_end)
        grammar->rules_[base + prefix].push_back({});
      std::vector<std::bitset<256>> transitions(marker.size() + 1);
      for (unsigned byte = 0; byte < 256; ++byte) {
        std::string candidate(marker.substr(0, prefix));
        candidate += static_cast<char>(byte);
        auto matched = std::min(candidate.size(), marker.size());
        while (matched && !candidate.ends_with(marker.substr(0, matched)))
          --matched;
        transitions[matched].set(byte);
      }
      for (std::size_t matched = 0; matched <= marker.size(); ++matched) {
        if (transitions[matched].none() ||
            (matched == marker.size() && target == UINT32_MAX))
          continue;
        const auto terminal = kTerminal | grammar->classes_.size();
        grammar->classes_.push_back(transitions[matched]);
        grammar->rules_[base + prefix].push_back(
            {static_cast<std::uint32_t>(terminal),
             matched == marker.size()
                 ? target
                 : base + static_cast<std::uint32_t>(matched)});
      }
    }
    return base;
  };
  const auto prose =
      plain_answer && !messages ? text(marker, calls) : UINT32_MAX;
  // As in llama.cpp's DeepSeek V4 and Qwen3-Coder parsers, calls end the
  // output: parallel calls share one DeepSeek block, Qwen calls may follow
  // each other, and no text may follow them. Text after a call is where
  // echoed framing used to leak into content (#383, #438).
  // Flint writes its calls back to back like Qwen; only the tag literals
  // differ, so it shares the ending and whitespace rules.
  const bool qwen_like = format == ToolFormat::kQwen ||
                         format == ToolFormat::kFlint ||
                         format == ToolFormat::kMiniCpm5;
  const bool ends_output = deepseek || qwen_like || messages || !plain_answer;
  auto after = ends_output ? static_cast<std::uint32_t>(grammar->rules_.size())
               : parallel  ? prose
                           : text(marker, UINT32_MAX);
  if (ends_output) {
    grammar->rules_.push_back({{}});
    if (qwen_like) {
      // llama.cpp SPACE_RULE: empty, one space, or 1–2 newlines followed
      // by up to 20 spaces/tabs (common/json-schema-to-grammar.cpp).
      const auto space = static_cast<std::uint32_t>(grammar->rules_.size());
      grammar->rules_.push_back({{}});
      const auto single_space = literal(" ");
      const auto newline = literal("\n");
      const auto double_newline = literal("\n\n");
      std::bitset<256> indentation;
      indentation.set(' ');
      indentation.set('\t');
      const auto indent =
          static_cast<std::uint32_t>(kTerminal | grammar->classes_.size());
      grammar->classes_.push_back(indentation);
      auto padding = static_cast<std::uint32_t>(grammar->rules_.size());
      grammar->rules_.push_back({{}});
      for (unsigned count = 0; count < 20; ++count) {
        const auto next = static_cast<std::uint32_t>(grammar->rules_.size());
        grammar->rules_.push_back({{}, {indent, padding}});
        padding = next;
      }
      grammar->rules_[space].push_back({single_space});
      grammar->rules_[space].push_back({newline, padding});
      grammar->rules_[space].push_back({double_newline, padding});
      grammar->rules_[after] = {{space}};
      if (parallel)
        grammar->rules_[after].push_back({space, literal(marker), calls});
    } else if (parallel && !deepseek) {
      const auto begin = literal(marker);
      grammar->rules_[after].push_back({begin, calls});
    }
  }
  if (deepseek) {
    const auto finish = literal("\n</｜DSML｜tool_calls>");
    const auto tail = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{finish, after}});
    if (parallel)
      grammar->rules_[tail].push_back({calls});
    after = tail;
  }
  std::map<const JsonConstraint*, std::uint32_t> imported;
  if (answer)
    imported.emplace(answer.get(), answer->root_);
  // Where the offered calls stand: behind the marker, or behind a header.
  auto bodies = calls;
  if (messages) {
    // The grammar admits thoughts whatever the request says of thinking: with
    // thinking off the sampler closes the first at once and lets no other open.
    // Behind a call only another call follows.
    grammar->admits_reasoning_ = true;
    grammar->follows_thought_ = true;
    const auto header = literal(marker);
    const auto open = literal("<|content_thinking|>");
    const auto message = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{header, message + 1}});
    grammar->rules_.push_back({{calls}});
    grammar->thought_classes_begin_ =
        static_cast<std::uint32_t>(grammar->classes_.size());
    const auto thought = text("<|end_message|>", message, false);
    grammar->thought_classes_end_ =
        static_cast<std::uint32_t>(grammar->classes_.size());
    grammar->thought_rule_ = thought;
    grammar->rules_[message + 1].push_back({open, thought});
    if (answer && !required) {
      const auto opens_text = literal("<|content_text|>");
      grammar->rules_[message + 1].push_back({opens_text, answer->root_});
    }
    alternatives.push_back({message});
    // The header may name another offered tool than the payload. The payload is
    // the call, so its name picks the arguments.
    if (!tools.empty()) {
      Rule names;
      for (const auto& tool : tools)
        names.push_back({literal(tool.first)});
      const auto named = static_cast<std::uint32_t>(grammar->rules_.size());
      grammar->rules_.push_back(std::move(names));
      bodies = static_cast<std::uint32_t>(grammar->rules_.size());
      grammar->rules_.push_back({});
      grammar->rules_[calls].push_back({named, bodies});
    }
  } else if (!json_calls) {
    grammar->reasoning_tool_prefix_ =
        deepseek ? "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\""
        : format == ToolFormat::kMiniCpm5 ? "<function name=\""
        : format == ToolFormat::kFlint    ? "<tool_call>"
                                          : "<tool_call>\n<function=";
    grammar->reasoning_tool_root_ = grammar->rules_.size();
    grammar->rules_.push_back({});
  }
  for (const auto& [name, arguments] : tools) {
    const auto begin = literal(
        format == ToolFormat::kJson
            ? "{\"name\":" + json::Value(name).dump() + ",\"arguments\":"
        : messages ? "<|content_invoke_tool_json|>{\"name\":" +
                         json::Value(name).dump() + ",\"args\":"
        : format == ToolFormat::kMiniCpm5 ? name + "\">"
        : format == ToolFormat::kFlint    ? name
        : deepseek ? "\n<｜DSML｜invoke name=\"" + name + "\">\n"
                   : "\n<function=" + name + ">\n");
    if (const auto found = imported.find(arguments.get());
        found != imported.end()) {
      grammar->rules_[bodies].push_back({begin, found->second, end, after});
      if (!json_calls) {
        const auto named =
            literal(name + (deepseek                          ? "\">\n"
                            : format == ToolFormat::kMiniCpm5 ? "\">"
                            : format == ToolFormat::kFlint    ? ""
                                                              : ">\n"));
        grammar->rules_[grammar->reasoning_tool_root_].push_back(
            {named, found->second, end, after});
      }
      continue;
    }
    check_capacity(arguments->rules_.size(), arguments->classes_.size(),
                   arguments->lexemes_.size(),
                   arguments->argument_sets_.size());
    const auto rules = grammar->rules_.size();
    const auto classes = grammar->classes_.size();
    const auto lexemes = grammar->lexemes_.size();
    const auto argument_sets = grammar->argument_sets_.size();
    grammar->classes_.insert(grammar->classes_.end(),
                             arguments->classes_.begin(),
                             arguments->classes_.end());
    grammar->lexemes_.insert(grammar->lexemes_.end(),
                             arguments->lexemes_.begin(),
                             arguments->lexemes_.end());
    for (auto set : arguments->argument_sets_) {
      for (auto& member : set.members)
        member += rules;
      grammar->argument_sets_.push_back(std::move(set));
    }
    for (auto rule : arguments->rules_) {
      for (auto& sequence : rule)
        for (auto& symbol : sequence)
          symbol = (symbol & kTerminal)
                       ? kTerminal | ((symbol & ~kTerminal) + classes)
                   : (symbol & kLexeme)
                       ? kLexeme | ((symbol & ~kLexeme) + lexemes)
                   : (symbol & kArguments)
                       ? kArguments | ((symbol & ~kArguments) + argument_sets)
                       : symbol + rules;
      grammar->rules_.push_back(std::move(rule));
    }
    const auto root = static_cast<std::uint32_t>(arguments->root_ + rules);
    imported.emplace(arguments.get(), root);
    grammar->rules_[bodies].push_back({begin, root, end, after});
    if (!json_calls) {
      const auto named =
          literal(name + (deepseek                          ? "\">\n"
                          : format == ToolFormat::kMiniCpm5 ? "\">"
                          : format == ToolFormat::kFlint    ? ""
                                                            : ">\n"));
      grammar->rules_[grammar->reasoning_tool_root_].push_back(
          {named, root, end, after});
    }
  }
  if (messages) {
    // The root is the first message, see above.
  } else if (plain_answer && !required)
    alternatives.push_back({prose});
  else if (format == ToolFormat::kJson)
    alternatives.push_back({literal(marker), calls});
  else {
    std::bitset<256> whitespace;
    for (const unsigned char byte : std::string_view(" \t\r\n"))
      whitespace.set(byte);
    const auto terminal =
        static_cast<std::uint32_t>(kTerminal | grammar->classes_.size());
    grammar->classes_.push_back(whitespace);
    // At most 8 whitespace bytes before a required call. An unbounded run let a
    // model that closed its own thinking emit whitespace until max_tokens.
    auto ws = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{}});
    for (unsigned count = 0; count < 8; ++count) {
      const auto next = static_cast<std::uint32_t>(grammar->rules_.size());
      grammar->rules_.push_back({{}, {terminal, ws}});
      ws = next;
    }
    alternatives.push_back({ws, literal(marker), calls});
  }
  check_capacity(1, 0, 0);
  grammar->root_ = grammar->rules_.size();
  grammar->rules_.push_back(std::move(alternatives));
  return cache.Keep(key, std::move(grammar));
}

JsonConstraint::State JsonConstraint::Expand(State pending,
                                             std::size_t* total) const {
  State output;
  std::size_t work = 0;
  while (!pending.empty()) {
    if (total != nullptr)
      ++*total;
    if (++work > kMaxWork || pending.size() + output.size() > kMaxStates)
      throw ConstraintLimitError();
    auto stack = std::move(pending.back());
    pending.pop_back();
    if (stack.symbols.empty() || (stack.symbols.back() & kLeaf)) {
      output.push_back(std::move(stack));
      continue;
    }
    const auto rule = stack.symbols.back();
    stack.symbols.pop_back();
    if (rule & kArguments) {
      const auto& arguments = argument_sets_.at(rule & ~kArguments);
      if (stack.used_parameters.empty())
        stack.used_parameters.resize(arguments.required.size());
      if (stack.symbols.size() + 2 > kMaxStack)
        throw ConstraintLimitError();
      bool complete = true;
      for (std::size_t word = 0; word < arguments.required.size(); ++word)
        complete &= (stack.used_parameters[word] & arguments.required[word]) ==
                    arguments.required[word];
      for (std::size_t i = 0; i < arguments.members.size(); ++i) {
        const auto bit = 1ULL << (i % 64);
        if (stack.used_parameters[i / 64] & bit)
          continue;
        if (pending.size() + output.size() >= kMaxStates)
          throw ConstraintLimitError();
        auto next = stack;
        next.used_parameters[i / 64] |= bit;
        next.symbols.push_back(rule);
        next.symbols.push_back(arguments.members[i]);
        pending.push_back(std::move(next));
      }
      if (complete) {
        stack.used_parameters.clear();
        pending.push_back(std::move(stack));
      }
      continue;
    }
    for (const auto& sequence : rules_.at(rule)) {
      if (stack.symbols.size() + sequence.size() > kMaxStack)
        throw ConstraintLimitError();
      auto next = stack;
      next.symbols.insert(next.symbols.end(), sequence.rbegin(),
                          sequence.rend());
      pending.push_back(std::move(next));
    }
  }
  std::ranges::sort(output);
  output.erase(std::unique(output.begin(), output.end()), output.end());
  return output;
}

JsonConstraint::State JsonConstraint::Start() const {
  return Expand({{{root_}, {}, {}}});
}

JsonConstraint::State JsonConstraint::Advance(const State& state,
                                              unsigned char byte) const {
  return Advance(state, byte, nullptr);
}

JsonConstraint::State JsonConstraint::Advance(const State& state,
                                              unsigned char byte,
                                              std::size_t* work) const {
  if (work != nullptr)
    *work += state.size();
  State next;
  for (const auto& stack : state) {
    if (stack.symbols.empty())
      continue;
    const auto symbol = stack.symbols.back();
    if (symbol & kLexeme) {
      const auto& lexeme = lexemes_.at(symbol & ~kLexeme);
      if (!lexeme->AllowsByte(byte))
        continue;
      auto candidate = stack;
      const auto result = lexeme->Advance(candidate.lexeme, byte);
      if (result.prefix)
        next.push_back(candidate);
      if (result.complete) {
        candidate.symbols.pop_back();
        candidate.lexeme.clear();
        next.push_back(std::move(candidate));
      }
    } else if (classes_.at(symbol & ~kTerminal).test(byte)) {
      next.push_back(stack);
      next.back().symbols.pop_back();
    }
  }
  return Expand(std::move(next), work);
}

bool JsonConstraint::Complete(const State& state) const {
  return std::ranges::any_of(
      state, [](const auto& stack) { return stack.symbols.empty(); });
}

bool JsonConstraint::ClosedOutput(const State& state) const {
  return stop_only_when_complete_ &&
         (free_classes_ == UINT32_MAX ||
          std::ranges::none_of(state, [&](const auto& stack) {
            return !stack.symbols.empty() &&
                   (stack.symbols.back() & kTerminal) != 0 &&
                   (stack.symbols.back() & ~kTerminal) >= free_classes_;
          }));
}

JsonConstraint::NextByte JsonConstraint::Next(const State& state) const {
  NextByte next;
  const auto add = [&](unsigned byte) {
    if (next.value < 0)
      next.value = static_cast<int>(byte);
    else if (next.value != static_cast<int>(byte))
      next.many = true;
    return next.many;
  };
  for (const auto& stack : state) {
    if (stack.symbols.empty())
      continue;
    const auto symbol = stack.symbols.back();
    if (symbol & kLexeme) {
      const auto& lexeme = *lexemes_.at(symbol & ~kLexeme);
      if (lexeme.Layout()) {
        next.layout = true;
        continue;
      }
      for (unsigned byte = 0; byte < 256 && !next.many; ++byte) {
        if (static_cast<int>(byte) == next.value ||
            !lexeme.AllowsByte(static_cast<unsigned char>(byte)))
          continue;
        auto candidate = stack.lexeme;
        const auto result =
            lexeme.Advance(candidate, static_cast<unsigned char>(byte));
        if (result.prefix || result.complete)
          add(byte);
      }
    } else {
      const auto& bytes = classes_.at(symbol & ~kTerminal);
      if (IsLayoutClass(bytes)) {
        next.layout = true;
        continue;
      }
      for (unsigned byte = 0; byte < 256; ++byte)
        if (next.many || (bytes.test(byte) && add(byte)))
          break;
    }
  }
  return next;
}

bool JsonConstraint::AdmitsLayout(const State& state) const {
  return std::ranges::any_of(state, [&](const auto& stack) {
    if (stack.symbols.empty())
      return false;
    const auto symbol = stack.symbols.back();
    return (symbol & kLexeme) ? lexemes_.at(symbol & ~kLexeme)->Layout()
                              : IsLayoutClass(classes_.at(symbol & ~kTerminal));
  });
}

JsonConstraint::RawValue JsonConstraint::OpenValue(const State& state) const {
  RawValue value;
  for (const auto& stack : state) {
    if (stack.symbols.empty() || !(stack.symbols.back() & kLexeme))
      continue;
    const auto& lexeme = *lexemes_.at(stack.symbols.back() & ~kLexeme);
    if (!lexeme.Raw())
      continue;
    value.open = true;
    if (value.start.empty())
      value.start = lexeme.LikelyStart(stack.lexeme);
    if (value.end.empty())
      value.end = lexeme.LikelyEnd(stack.lexeme);
  }
  return value;
}

JsonConstraint::State JsonConstraint::CanonicalMaskState(
    const State& state, std::size_t token_bytes) const {
  auto canonical = state;
  for (auto& stack : canonical)
    if (!stack.symbols.empty() && (stack.symbols.back() & kLexeme))
      lexemes_.at(stack.symbols.back() & ~kLexeme)
          ->CanonicalMaskState(stack.lexeme, token_bytes);
  std::ranges::sort(canonical);
  canonical.erase(std::unique(canonical.begin(), canonical.end()),
                  canonical.end());
  return canonical;
}

ConstraintVocabulary::ConstraintVocabulary(std::uint32_t size,
                                           const Reader& reader) {
  if (size == 0 || size > 1048576)
    throw std::invalid_argument("constraint vocabulary size is unsupported");
  pieces_.reserve(size);
  // Flat links avoid tiny heap allocations. Temporary dense indexes accelerate
  // high-fanout prefixes during construction; retained traversal needs only
  // the compact child lists.
  trie_.reserve(std::min<std::size_t>(size * 4ULL, 4000000));
  next_token_.resize(size, UINT32_MAX);
  std::vector<std::uint32_t> dense_ids{0};
  dense_ids.reserve(trie_.capacity());
  std::vector<std::array<std::uint32_t, 256>> dense(1);
  dense.front().fill(UINT32_MAX);
  std::size_t total_bytes = 0;
  for (std::uint32_t token = 0; token < size; ++token) {
    pieces_.push_back(reader(token));
    const auto& piece = pieces_.back();
    has_stop_ = has_stop_ || piece.stop;
    if (piece.stop || piece.text.empty() ||
        piece.text.find('<') != std::string::npos)
      reasoning_boundary_tokens_.push_back(token);
    total_bytes += piece.text.size();
    if (total_bytes > 64 * 1024 * 1024)
      throw std::invalid_argument("constraint vocabulary exceeds 64 MiB");
    if (piece.stop || piece.text.empty())
      continue;
    if (piece.text.size() > 4096)
      throw std::invalid_argument(
          "constraint vocabulary token exceeds 4096 bytes");
    max_token_bytes_ = std::max(max_token_bytes_, piece.text.size());
    std::uint32_t node = 0;
    for (unsigned char byte : piece.text) {
      auto index = dense_ids[node];
      auto child = index == UINT32_MAX ? trie_[node].child : dense[index][byte];
      if (index == UINT32_MAX) {
        unsigned searched = 0;
        while (child != UINT32_MAX && trie_[child].byte != byte) {
          child = trie_[child].sibling;
          ++searched;
        }
        if (searched >= 8 && dense.size() < 8192) {
          index = static_cast<std::uint32_t>(dense.size());
          dense_ids[node] = index;
          auto& entries = dense.emplace_back();
          entries.fill(UINT32_MAX);
          for (auto edge = trie_[node].child; edge != UINT32_MAX;
               edge = trie_[edge].sibling)
            entries[trie_[edge].byte] = edge;
        }
      }
      if (child == UINT32_MAX) {
        if (trie_.size() >= 4000000)
          throw std::invalid_argument(
              "constraint token trie exceeds its node limit");
        child = static_cast<std::uint32_t>(trie_.size());
        const auto sibling = trie_[node].child;
        trie_[node].child = child;
        if (index != UINT32_MAX)
          dense[index][byte] = child;
        trie_.push_back({UINT32_MAX, sibling, UINT32_MAX, byte});
        dense_ids.push_back(UINT32_MAX);
      }
      node = child;
    }
    next_token_[token] = trie_[node].token;
    trie_[node].token = token;
  }
  // Every mask walks most of the nodes. In the order of that walk they lie
  // side by side; in the order of the tokens each step was a cache miss.
  struct Link {
    std::uint32_t node;
    std::uint32_t from;
    std::uint32_t Node::* place;
  };
  std::vector<Node> ordered;
  ordered.reserve(trie_.size());
  std::vector<Link> pending{{0, 0, nullptr}};
  while (!pending.empty()) {
    const auto [node, from, place] = pending.back();
    pending.pop_back();
    const auto index = static_cast<std::uint32_t>(ordered.size());
    ordered.push_back(trie_[node]);
    if (place != nullptr)
      ordered[from].*place = index;
    if (trie_[node].sibling != UINT32_MAX)
      pending.push_back({trie_[node].sibling, index, &Node::sibling});
    if (trie_[node].child != UINT32_MAX)
      pending.push_back({trie_[node].child, index, &Node::child});
  }
  trie_ = std::move(ordered);
}

bool JsonConstraint::PlainThought(const State& state) const {
  return std::ranges::any_of(state, [&](const auto& stack) {
    return !stack.symbols.empty() && (stack.symbols.back() & kLexeme) &&
           lexemes_.at(stack.symbols.back() & ~kLexeme)
               ->PlainReasoning(stack.lexeme);
  });
}

bool ConstraintVocabulary::RefusesStop(
    const JsonConstraint& grammar, const JsonConstraint::State& state) const {
  return has_stop_ && !grammar.Complete(state) && !grammar.PlainThought(state);
}

std::vector<std::uint8_t> ConstraintVocabulary::Allowed(
    const JsonConstraint& grammar, const JsonConstraint::State& state) const {
  if (grammar.PlainThought(state)) {
    // Neither native boundary can begin without '<'. Most vocabulary entries
    // are therefore provably valid without walking their bytes. Boundary,
    // empty and stop tokens still use the complete grammar, including tokens
    // that contain both a boundary and constrained output.
    std::vector<std::uint8_t> mask(pieces_.size(), 1);
    for (const auto token : reasoning_boundary_tokens_)
      mask[token] = Allows(grammar, state, token);
    return mask;
  }
  std::vector<std::uint8_t> mask(pieces_.size());
  if (grammar.Complete(state)) {
    for (std::size_t i = 0; i < pieces_.size(); ++i)
      mask[i] = pieces_[i].stop ||
                (grammar.automatic_tools_ && pieces_[i].text.empty());
    if (grammar.ClosedOutput(state))
      return mask;
  }
  // Intern the grammar states reached while walking the token trie. Long word
  // tokens share both trie prefixes and string-body transitions; expanding a
  // pushdown state once per byte edge would otherwise dominate decode time.
  struct CachedState {
    JsonConstraint::State state;
    bool numeric;
    std::array<std::uint32_t, 256> next;
    CachedState(JsonConstraint::State s, bool has_number)
        : state(std::move(s)), numeric(has_number) {
      next.fill(UINT32_MAX);
    }
  };
  const auto numeric = [&](const JsonConstraint::State& reached) {
    return std::ranges::any_of(reached, [&](const auto& stack) {
      return !stack.symbols.empty() && (stack.symbols.back() & kLexeme) &&
             !grammar.lexemes_.at(stack.symbols.back() & ~kLexeme)
                  ->CacheTransitions();
    });
  };
  std::deque<CachedState> states;
  states.emplace_back(JsonConstraint::State{}, false);
  states.emplace_back(state, numeric(state));
  std::map<JsonConstraint::State, std::uint32_t> intern{{{}, 0}, {state, 1}};
  std::size_t work = 0;
  std::size_t stacks = 0;
  const auto advance = [&](const JsonConstraint::State& from,
                           unsigned char byte) {
    auto next = grammar.Advance(from, byte, &stacks);
    if (stacks > kMaxMaskStacks)
      throw ConstraintLimitError();
    return next;
  };
  // Numeric predicates retain their scalar text; strings use compact lexer/DFA
  // states. Walk numeric branches with depth-bounded scratch rather than
  // allocating a 256-way transition table for every vocabulary prefix.
  auto direct = [&](auto&& self, std::uint32_t node,
                    const JsonConstraint::State& current) -> void {
    if (++work > kMaxWork)
      throw ConstraintLimitError();
    for (auto token = trie_[node].token; token != UINT32_MAX;
         token = next_token_[token])
      mask[token] = 1;
    for (auto child = trie_[node].child; child != UINT32_MAX;
         child = trie_[child].sibling) {
      auto next = advance(current, trie_[child].byte);
      if (!next.empty())
        self(self, child, next);
    }
  };
  auto walk = [&](auto&& self, std::uint32_t node,
                  std::uint32_t current) -> void {
    if (states[current].numeric) {
      direct(direct, node, states[current].state);
      return;
    }
    if (++work > kMaxWork)
      throw ConstraintLimitError();
    for (auto token = trie_[node].token; token != UINT32_MAX;
         token = next_token_[token])
      mask[token] = 1;
    for (auto child = trie_[node].child; child != UINT32_MAX;
         child = trie_[child].sibling) {
      const auto byte = trie_[child].byte;
      auto& transition = states[current].next[byte];
      if (transition == UINT32_MAX) {
        auto next = advance(states[current].state, byte);
        if (states.size() >= 8192 && !intern.contains(next)) {
          // Cache capacity is an optimization limit, not a language limit.
          if (!next.empty())
            direct(direct, child, next);
          continue;
        }
        auto [found, inserted] = intern.emplace(next, states.size());
        transition = found->second;
        if (inserted) {
          const bool has_number = numeric(next);
          states.emplace_back(std::move(next), has_number);
        }
      }
      if (transition != 0)
        self(self, child, transition);
    }
  };
  walk(walk, 0, 1);
  if (std::ranges::none_of(mask, [](auto value) { return value != 0; }))
    throw std::runtime_error("JSON constraint has no valid token");
  return mask;
}

JsonConstraint::State ConstraintVocabulary::Accept(
    const JsonConstraint& grammar, const JsonConstraint::State& state,
    std::uint32_t token, JsonLayout* layout) const {
  const auto& piece = pieces_.at(token);
  if ((piece.stop || (grammar.automatic_tools_ && piece.text.empty())) &&
      grammar.Complete(state))
    return state;
  if (piece.stop || piece.text.empty())
    throw std::runtime_error("invalid token accepted by JSON constraint");
  return Read(grammar, state, piece.text, layout);
}

JsonConstraint::State ConstraintVocabulary::Read(
    const JsonConstraint& grammar, const JsonConstraint::State& state,
    std::string_view text, JsonLayout* layout) {
  auto next = state;
  for (unsigned char byte : text)
    next = layout != nullptr ? layout->Follow(grammar, next, byte)
                             : grammar.Advance(next, byte);
  if (next.empty())
    throw std::runtime_error("invalid token accepted by JSON constraint");
  return next;
}

std::vector<std::uint32_t> ConstraintVocabulary::LongestTokens(
    std::string_view text, int following) const {
  const auto child = [&](std::uint32_t node, unsigned char byte) {
    auto edge = trie_[node].child;
    while (edge != UINT32_MAX && trie_[edge].byte != byte)
      edge = trie_[edge].sibling;
    return edge;
  };
  std::vector<std::uint32_t> tokens;
  while (!text.empty()) {
    std::uint32_t node = 0;
    std::uint32_t token = UINT32_MAX;
    std::size_t length = 0;
    std::size_t depth = 0;
    while (depth < text.size() &&
           (node = child(node, static_cast<unsigned char>(text[depth]))) !=
               UINT32_MAX) {
      ++depth;
      if (trie_[node].token != UINT32_MAX) {
        token = trie_[node].token;
        length = depth;
      }
    }
    if (token == UINT32_MAX ||
        (depth == text.size() && node != UINT32_MAX && following >= 0 &&
         child(node, static_cast<unsigned char>(following)) != UINT32_MAX))
      break;
    tokens.push_back(token);
    text.remove_prefix(length);
  }
  return tokens;
}

bool ConstraintVocabulary::Allows(const JsonConstraint& grammar,
                                  const JsonConstraint::State& state,
                                  std::uint32_t token) const {
  const auto& piece = pieces_.at(token);
  if (grammar.ClosedOutput(state) && grammar.Complete(state))
    return piece.stop;
  if (piece.stop)
    return grammar.Complete(state);
  if (piece.text.empty())
    return grammar.automatic_tools_ && grammar.Complete(state);
  auto next = state;
  for (const unsigned char byte : piece.text) {
    next = grammar.Advance(next, byte);
    if (next.empty())
      return false;
  }
  return true;
}

std::size_t TokenConstraint::MaskLimit() {
  static const std::size_t limit = [] {
    const char* text = std::getenv("SUPERROC_GRAMMAR_MASKS");
    const long count = text != nullptr ? std::strtol(text, nullptr, 10) : 0;
    return static_cast<std::size_t>(std::clamp(count, 16L, 512L));
  }();
  return limit;
}

std::shared_ptr<const std::vector<std::uint8_t>> TokenConstraint::Allowed(
    const JsonConstraint::State& state) const {
  auto canonical =
      grammar->CanonicalMaskState(state, vocabulary->max_token_bytes_);
  {
    const std::lock_guard lock(mutex_);
    if (initial_state_.empty())
      initial_state_ = grammar->CanonicalMaskState(
          grammar->Start(), vocabulary->max_token_bytes_);
    if (const auto found = masks_.find(canonical); found != masks_.end()) {
      found->second.used = ++uses_;
      return found->second.mask;
    }
  }
  auto mask = std::make_shared<const std::vector<std::uint8_t>>(
      vocabulary->Allowed(*grammar, canonical));
  const std::lock_guard lock(mutex_);
  if (const auto found = masks_.find(canonical); found != masks_.end())
    return found->second.mask;
  // A limit of 0 keeps one mask: nothing can be erased from an empty store.
  if (!masks_.empty() && masks_.size() >= mask_limit) {
    // The mask used longest ago goes: a long string value moves between a few
    // states, and those have to stay. Every request needs the initial mask,
    // even when the model state is cached. Keep it within the same budget
    // instead of rebuilding the entire vocabulary mask after each completed
    // native call.
    masks_.erase(std::ranges::min_element(
        masks_, {}, [&](const auto& entry) -> std::uint64_t {
          return entry.first == initial_state_ ? UINT64_MAX : entry.second.used;
        }));
  }
  return masks_
      .emplace(std::move(canonical), CachedMask{std::move(mask), ++uses_})
      .first->second.mask;
}
}  // namespace superroc::sampling
