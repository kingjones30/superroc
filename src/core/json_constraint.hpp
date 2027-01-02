#ifndef SUPERROC_CORE_JSON_CONSTRAINT_HPP_
#define SUPERROC_CORE_JSON_CONSTRAINT_HPP_

#include <bitset>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"
#include "src/core/json_schema_lexeme.hpp"

namespace superroc::sampling {

class JsonLayout;

/// A grammar with more alternatives open at one place of a reply than one
/// request may take the time or memory for. Never a wrong mask instead.
class ConstraintLimitError : public std::invalid_argument {
public:
  ConstraintLimitError()
      : std::invalid_argument(
            "the JSON schema of the reply or of a tool leaves too many "
            "alternatives open at one place; use fewer choices (anyOf) or "
            "simpler patterns and lengths in them") {}
};

// Byte grammar: token boundaries may split UTF-8 characters and JSON escapes.
// Programs and vocabulary tries are immutable and shared; stacks belong to a
// request and are copied along with its sampler during speculative
// verification.
class JsonConstraint {
public:
  enum class ToolFormat {
    kJson,
    kQwen,
    kDeepSeek,
    kFlint,
    kMiniCpm5,
    kCohere2Moe,
    // Messages, each behind a header: thoughts, then the calls or the answer.
    // For WithTools only, with an answer or a required call.
    kInkling2
  };
  struct Stack {
    std::vector<std::uint32_t> symbols;
    std::string lexeme;
    // Wide native argument sets retain only the subset chosen by this request.
    // Sampler copies and speculative rollback copy this state with the stack.
    std::vector<std::uint64_t> used_parameters;
    auto operator<=>(const Stack&) const = default;
  };
  using State = std::vector<Stack>;
  using Sequence = std::vector<std::uint32_t>;
  using Rule = std::vector<Sequence>;

  // Response formats pass open_objects: as in llama.cpp, an object then admits
  // extra keys after its declared properties when additionalProperties is
  // true or a schema, or when it declares no properties. Omitting
  // additionalProperties beside properties still closes the object. Tool
  // admission and argument recovery keep closed objects.
  static std::shared_ptr<const JsonConstraint> Compile(
      const json::Value& schema, bool strict, bool open_objects = false);
  static std::shared_ptr<const JsonConstraint> Object();
  // Resolve a local JSON pointer using the same rules as schema compilation.
  // Throws invalid_argument for malformed or missing references.
  static const json::Value* ResolveReference(const json::Value& root,
                                             const json::Value& reference);
  // Native models always retain native parameter tags. Unsupported tool
  // schemas use best-effort arguments without relaxing response-format schemas.
  // Tool choice changes the call envelope, not this cached argument grammar.
  static std::shared_ptr<const JsonConstraint> ToolParameters(
      const json::Value& schema, bool strict, ToolFormat format);
  // Best-effort native framing for non-strict tools with no declared argument
  // types. It preserves the model's native string/DSML typed-value semantics.
  static std::shared_ptr<const JsonConstraint> OpenToolParameters(
      ToolFormat format);
  // A thought the prompt opened: free text, then `end`, then the answer (or a
  // native call, where WithTools recorded one). The default end is the
  // Qwen families' `</think>`.
  static std::shared_ptr<const JsonConstraint> WithReasoning(
      std::shared_ptr<const JsonConstraint> answer,
      std::string_view end = "</think>");
  // For models that open their thought block themselves: the reply MAY start
  // with `opener`, in front of the answer or a native call. The defaults are
  // the Qwen families' tags.
  static std::shared_ptr<const JsonConstraint> WithOptionalReasoning(
      std::shared_ptr<const JsonConstraint> answer,
      std::string_view opener = "<think>", std::string_view end = "</think>");
  // A reply written as messages. Each stands behind a header that names who it
  // is for: START HEADER name HEADER_END text END START HEADER name ...
  // Every header has to name one of the recipients below.
  struct Channels {
    std::string start;       // what begins a message
    std::string header;      // the rest of its header up to the name
    std::string header_end;  // behind the name
    std::string end;         // between two messages
    // What the prompt already wrote of START HEADER.
    std::string written;
    // Whom a thought is for; empty when the reply must not think.
    std::string thought;
    // Whom the answer is for; empty when the reply has to be a call.
    std::string answer;
    // Messages the reply goes on after, such as a word before a call.
    std::vector<std::string> updates;
    std::vector<std::string> calls;
    // What the message to one of `calls` begins with.
    std::string call_start;
    // For a reply of at most one call: the first `call_end` closes it, and
    // `call_close` ends the reply. Empty: as many calls as the model writes.
    std::string call_end;
    std::string call_close;
    auto operator<=>(const Channels&) const = default;
  };
  // `answer` constrains the message to the answer's recipient, null leaves it
  // free; the texts of the other messages are free, so no thought budget and
  // no call syntax can conflict with a schema. The reply ends with the answer
  // or behind a call. Where it may do either, it may end anywhere, as it can
  // without a grammar.
  static std::shared_ptr<const JsonConstraint> WithChannels(
      std::shared_ptr<const JsonConstraint> answer, const Channels& channels);
  // Whether a reply may hold a thought before the constrained part. Tags of a
  // thought in any other grammar are the client's data.
  [[nodiscard]] bool AdmitsReasoning() const { return admits_reasoning_; }
  using Tool = std::pair<std::string, std::shared_ptr<const JsonConstraint>>;
  static std::shared_ptr<const JsonConstraint> WithTools(
      std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
      bool required, bool parallel = false,
      ToolFormat format = ToolFormat::kJson);
  // LFM2 (Super Roc): a required LFM2.5 pythonic call. The grammar starts
  // after the rendered prefill "<|tool_call_start|>" with the "[" itself (the
  // LFM2 vocabulary merges "[" with the name, e.g. "[get", so the model must
  // emit it) and ends with "]<|tool_call_end|>". Names
  // are the offered ones, keys the declared properties, values the Python
  // literals the LFM2 parser accepts, typed by string/integer/number/boolean/
  // null and string enums.
  struct Lfm2Tool {
    std::string name;
    json::Value parameters;
  };
  static std::shared_ptr<const JsonConstraint> Lfm2RequiredCall(
      const std::vector<Lfm2Tool>& tools, bool parallel);

  [[nodiscard]] State Start() const;
  [[nodiscard]] State Advance(const State& state, unsigned char byte) const;
  [[nodiscard]] bool Complete(const State& state) const;
  /// What may follow `state`. Whitespace between JSON tokens is optional
  /// everywhere, so it is reported apart from the byte it may precede.
  struct NextByte {
    int value{-1};       ///< The first legal byte found, or -1 for none.
    bool many{false};    ///< Another byte is legal besides `value`.
    bool layout{false};  ///< Whitespace between JSON tokens is legal.
  };
  [[nodiscard]] NextByte Next(const State& state) const;
  [[nodiscard]] bool AdmitsLayout(const State& state) const;
  /// A raw parameter value that `state` stands in: the line break the template
  /// puts in front of it, while it is empty, and the rest of the closing tag it
  /// has begun. Legal but not certain: a value may contain those bytes.
  struct RawValue {
    bool open{false};
    std::string_view start;
    std::string_view end;
  };
  [[nodiscard]] RawValue OpenValue(const State& state) const;
  [[nodiscard]] const std::string& prompt() const { return prompt_; }
  /// The schema of the answer as chat templates write JSON; empty for "any
  /// JSON object".
  [[nodiscard]] const std::string& schema() const { return schema_; }
  /// Where a reply stands with its thought. A grammar with native calls or with
  /// messages knows it byte by byte: a call, or the end of the message, ends
  /// the thought there however the vocabulary spells it, and a call that the
  /// thought only quotes does not.
  enum class Thought : std::uint8_t {
    kUnknown,   ///< this grammar does not follow thoughts
    kInside,    ///< in the thought
    kBoundary,  ///< in the thought, in the middle of what may be its end
    kOutside,   ///< before the thought or behind it
  };
  [[nodiscard]] Thought ThoughtAt(const State& state) const;
  /// `state` for a reply that may open no further thought. The sampler refuses
  /// the token that opens one; the same tag in other tokens, letter by letter,
  /// is only text to it. Changes nothing where only a thought can follow, and
  /// in grammars where a thought can only come first.
  [[nodiscard]] State WithoutThought(State state) const;

private:
  JsonConstraint() = default;
  friend class JsonConstraintCompiler;
  friend class ConstraintVocabulary;
  friend class SamplerState;
  friend struct TokenConstraint;
  // Whether the reply is inside a JSON document, or done with it: a finished
  // one is followed by the stop token only. Tool and prose grammars and the
  // free part of WithChannels are not.
  [[nodiscard]] bool ClosedOutput(const State& state) const;
  // In a thought, with no part of its end read yet.
  [[nodiscard]] bool PlainThought(const State& state) const;
  State CanonicalMaskState(const State& state, std::size_t token_bytes) const;
  // `work` counts the stacks that were moved.
  State Advance(const State& state, unsigned char byte,
                std::size_t* work) const;
  State Expand(State state, std::size_t* work = nullptr) const;
  std::vector<Rule> rules_;
  std::vector<std::bitset<256>> classes_;
  std::vector<std::shared_ptr<const JsonSchemaLexeme>> lexemes_;
  // Only outer native parameter lists use these sets; their values remain
  // ordinary JSON/string rules, so sets never nest within a request stack.
  struct ArgumentSet {
    Sequence members;
    std::vector<std::uint64_t> required;
  };
  std::vector<ArgumentSet> argument_sets_;
  std::uint32_t root_{0};
  std::string prompt_;
  std::string schema_;
  bool stop_only_when_complete_{true};
  bool automatic_tools_{false};
  bool admits_reasoning_{false};
  // WithChannels only: the free part owns the classes from this one on.
  std::uint32_t free_classes_{UINT32_MAX};
  bool follows_thought_{false};
  // WithTools for messages only: the classes that the text of a thought owns.
  std::uint32_t thought_classes_begin_{UINT32_MAX};
  std::uint32_t thought_classes_end_{UINT32_MAX};
  // The rule of that text.
  std::uint32_t thought_rule_{UINT32_MAX};
  std::string reasoning_tool_prefix_;
  std::uint32_t reasoning_tool_root_{0};
};

class ConstraintVocabulary {
public:
  struct Piece {
    std::string text;
    bool stop{false};
  };
  using Reader = std::function<Piece(std::uint32_t)>;
  explicit ConstraintVocabulary(std::uint32_t size, const Reader& reader);

  [[nodiscard]] std::vector<std::uint8_t> Allowed(
      const JsonConstraint& grammar, const JsonConstraint::State& state) const;
  /// `layout`, when given, follows the whitespace of the accepted bytes.
  [[nodiscard]] JsonConstraint::State Accept(
      const JsonConstraint& grammar, const JsonConstraint::State& state,
      std::uint32_t token, JsonLayout* layout = nullptr) const;
  /// The same for a text that is not the token's own.
  [[nodiscard]] static JsonConstraint::State Read(
      const JsonConstraint& grammar, const JsonConstraint::State& state,
      std::string_view text, JsonLayout* layout = nullptr);
  [[nodiscard]] bool Allows(const JsonConstraint& grammar,
                            const JsonConstraint::State& state,
                            std::uint32_t token) const;
  /// The reply may not end here, so the mask of `state` refuses the tokens that
  /// would end it. Tells that without building the mask. False in an open
  /// thought, whose mask costs little and is asked itself.
  [[nodiscard]] bool RefusesStop(const JsonConstraint& grammar,
                                 const JsonConstraint::State& state) const;
  [[nodiscard]] std::size_t size() const { return pieces_.size(); }
  [[nodiscard]] const Piece& piece(std::uint32_t token) const {
    return pieces_.at(token);
  }
  /// Split `text` into the longest tokens from the left. The last one is
  /// left out when a longer token goes on with `following` (-1: unknown).
  [[nodiscard]] std::vector<std::uint32_t> LongestTokens(std::string_view text,
                                                         int following) const;

private:
  friend struct TokenConstraint;
  struct Node {
    std::uint32_t child{UINT32_MAX};
    std::uint32_t sibling{UINT32_MAX};
    std::uint32_t token{UINT32_MAX};
    unsigned char byte{0};
  };
  std::vector<Node> trie_{1};
  std::vector<Piece> pieces_;
  std::vector<std::uint32_t> next_token_;
  std::vector<std::uint32_t> reasoning_boundary_tokens_;
  std::size_t max_token_bytes_{0};
  bool has_stop_{false};
};

struct TokenConstraint {
  std::shared_ptr<const JsonConstraint> grammar;
  std::shared_ptr<const ConstraintVocabulary> vocabulary;
  /// The tokenizer's encoding of a text without framing tokens. Proposals
  /// split known text the way the model writes it; without this they take the
  /// longest tokens.
  std::function<std::vector<std::uint32_t>(std::string_view)> encode;
  [[nodiscard]] std::shared_ptr<const std::vector<std::uint8_t>> Allowed(
      const JsonConstraint::State& state) const;
  /// The most masks kept, a byte per token each. The requests with one set of
  /// tools share them, and one call passes some ten to twenty states, so with
  /// 16 the end of a call pushes out what the next call starts with.
  /// SUPERROC_GRAMMAR_MASKS, 16 to 512; 16 without it.
  [[nodiscard]] static std::size_t MaskLimit();
  std::size_t mask_limit{MaskLimit()};
  /// How many masks are kept: 0 as long as no reply needed one.
  [[nodiscard]] std::size_t kept_masks() const {
    const std::lock_guard lock(mutex_);
    return masks_.size();
  }

private:
  mutable std::mutex mutex_;
  mutable JsonConstraint::State initial_state_;
  struct CachedMask {
    std::shared_ptr<const std::vector<std::uint8_t>> mask;
    std::uint64_t used{0};
  };
  mutable std::map<JsonConstraint::State, CachedMask> masks_;
  mutable std::uint64_t uses_{0};
};

}  // namespace superroc::sampling

#endif
