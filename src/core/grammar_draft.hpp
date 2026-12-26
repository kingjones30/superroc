#ifndef SUPERROC_CORE_GRAMMAR_DRAFT_HPP_
#define SUPERROC_CORE_GRAMMAR_DRAFT_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/core/json_constraint.hpp"

namespace superroc::sampling {

/// SUPERROC_GRAMMAR_DRAFT=0 keeps the text a schema or a tool grammar already
/// fixes out of the draft. Read once per process.
[[nodiscard]] bool GrammarDraftEnabled();

/// The whitespace a reply puts between its JSON tokens. A schema leaves that
/// whitespace open, but a reply keeps to one style: `", "` and `": "` on one
/// line, or one member per line. This follows the committed bytes and names
/// the gap expected next. It also remembers whether the raw parameter value
/// that is open holds closing tags of its own, as markup does. It only shapes
/// proposals; the target verifies them.
class JsonLayout {
public:
  /// Reads `byte`, which the reply has after `state`, and returns the state
  /// behind it; an empty one when the grammar refuses the byte.
  [[nodiscard]] JsonConstraint::State Follow(const JsonConstraint& grammar,
                                             const JsonConstraint::State& state,
                                             unsigned char byte);
  /// What is left of the gap before `next`; 0 when the next byte is open.
  /// Nothing when the whitespace so far fits no style, such as blank lines:
  /// then there is no telling what comes next.
  [[nodiscard]] std::optional<std::string> Gap(unsigned char next) const;
  /// A closing tag in the open raw value turned out not to be the end of it.
  [[nodiscard]] bool HoldsTags() const { return holds_tags_; }
  bool operator==(const JsonLayout&) const = default;

private:
  static constexpr std::uint32_t kLevels = 64;
  static constexpr std::size_t kMaxGap = 64;
  /// `before` / `after`: whether the grammar admits such whitespace just
  /// before and just after this byte, which tells the JSON structure from
  /// the inside of a string or number.
  void Observe(unsigned char byte, bool before, bool after);
  [[nodiscard]] std::string Line(std::uint32_t depth) const;
  [[nodiscard]] bool Lines(std::uint32_t level) const {
    return level < kLevels && ((lines_ >> level) & 1U) != 0;
  }
  void SetLines(std::uint32_t level, bool lines);
  void CloseGap(unsigned char next);

  std::string gap_;
  std::string colon_{" "};
  std::string comma_{" "};
  std::string indent_{"  "};
  /// Spaces a reply leaves between a comma and the end of the line.
  std::string trail_;
  /// One bit per open object or array: its members stand on their own lines.
  std::uint64_t lines_{0};
  std::uint32_t depth_{0};
  /// The structural byte the current gap follows, or 0 after a value.
  unsigned char last_{0};
  /// How the last object / array of this reply opened: -1 not seen yet.
  std::array<std::int8_t, 2> opened_{-1, -1};
  bool holds_tags_{false};
};

/// The bytes every continuation of `state` starts with. Ends where two bytes
/// are legal, where the reply may end, or at `max_bytes`; whitespace between
/// JSON tokens is optional and therefore ends it too.
[[nodiscard]] std::string ForcedText(const JsonConstraint& grammar,
                                     JsonConstraint::State state,
                                     std::size_t max_bytes);

struct ExpectedText {
  std::string text;
  /// The bytes in front of the first one that is only a guess.
  std::size_t fixed{0};
};

/// ForcedText with the whitespace this reply has used so far filled in. Once a
/// native tool parameter has begun a closing tag, the rest of it is guessed,
/// unless this value has closed other tags before. `state` and `layout`
/// advance through the returned text.
[[nodiscard]] ExpectedText LikelyText(const JsonConstraint& grammar,
                                      JsonConstraint::State* state,
                                      JsonLayout* layout,
                                      std::size_t max_bytes);

struct GrammarProposal {
  /// How many of the given drafted tokens the grammar admits.
  std::size_t legal{0};
  /// The tokens expected after them, or after the last admitted one.
  std::vector<std::uint32_t> tokens;
  /// How many of `tokens` stand in front of the first guess.
  std::size_t fixed{0};
};

/// Tokens the grammar expects after `drafted`. The bytes are (nearly) certain
/// and their split into tokens is not: it is the tokenizer's own encoding, and
/// a pass over the target decides about each token.
[[nodiscard]] GrammarProposal ProposeFromGrammar(
    const TokenConstraint& constraint, JsonConstraint::State state,
    JsonLayout layout, std::span<const std::uint32_t> drafted,
    std::size_t max_tokens);

/// How many tokens the grammar must fix for a round to be verified without
/// asking the draft head, which would propose `head_tokens`. The fixed text is
/// nearly certain and costs no draft pass, but a shorter round commits less:
/// it has to reach what the head would propose, or `enough` tokens, from where
/// on it is the cheaper round per token even beside a head that is always
/// right. A round without a head takes any expected token.
[[nodiscard]] constexpr std::size_t GrammarAloneNeeds(
    std::size_t head_tokens, std::size_t enough) noexcept {
  return std::max<std::size_t>(std::min(head_tokens, enough), 1);
}

}  // namespace superroc::sampling

#endif  // SUPERROC_CORE_GRAMMAR_DRAFT_HPP_
