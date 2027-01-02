#ifndef SUPERROC_CORE_MAKER_PROFILE_HPP_
#define SUPERROC_CORE_MAKER_PROFILE_HPP_

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "src/core/reasoning.hpp"

/// What the maker of a model says about its thinking and its sampling, from
/// the maker's own page and chat template. This table is the only place that
/// holds these facts: the chat formatters, the sampling defaults, the answer's
/// header, /props and the table in docs/SERVER.md all follow it.
namespace superroc {

enum class MakerModel : std::uint8_t {
  /// Thinks by itself, and its template has a switch but no levels.
  kUnspecified,
  kNeverThinks,
  kQwen4,
  kAgentVenus,
  kQwen38,
  /// A Qwen3.8 or Flash-Next file whose own template has no levels.
  kQwen38NoLevels,
  /// Files with the template of Qwen3.5 or Qwen3.6, which leaves the thoughts
  /// of earlier questions out: any size, and the size of the 27B.
  kQwen35,
  kQwen35Size27B,
  /// The small Qwen3.5: the same template, but it opens a thought only when a
  /// request asks for one.
  kQwen35OnRequest,
  /// Files whose template also leaves those thoughts out, but writes an empty
  /// one in front of every earlier reply: thinking by itself, and only when a
  /// request asks for it.
  kMiniCpmV47,
  kMiniCpmO55,
  kGemma4,
  kGlimmer15,
  kGlimmer1,
  kNemoChonk,
  kInkling2,
  kFlint,
  kLfm25Opened,
  kLfm25,
  kDeepSeekV4Flash,
  kLing3,
  kRaon1,
  kHy4Flash,
};

/// One level: the word a request names, and what the template writes for it.
struct MakerLevel {
  std::string_view word;
  std::string_view written;
};

/// Unset is a value the maker does not name.
struct MakerSampling {
  std::optional<float> temperature;
  std::optional<float> top_p;
  std::optional<std::int32_t> top_k;
  std::optional<float> min_p;
  std::optional<float> presence_penalty;
};

struct MakerProfile {
  MakerModel model{MakerModel::kUnspecified};
  /// As the table in docs/SERVER.md names it.
  std::string_view name;
  /// Weakest first; the rest of the array is empty.
  std::array<MakerLevel, 7> level{};
  /// What a request that says nothing gets: a level, "on", "off", or "model"
  /// where the model itself decides whether to think.
  std::string_view standard{"on"};
  /// The level that our server starts with instead, one of `level`; empty where
  /// the maker's default counts. For models that our coding tasks showed to be
  /// as good, and much faster, below their maker's default.
  std::string_view start{};
  /// The maker has a way to answer without a thought.
  bool can_turn_off{true};
  /// The template also takes a number, up to 0.99. A request for 0 is off.
  bool takes_number{false};
  /// The template writes any word as it comes.
  bool takes_any_word{false};
  /// Thinking asked for by name opens the thought in the prompt all the same.
  bool opened_on_request{false};
  /// A word that the maker himself maps to another level than the nearest.
  MakerLevel own_mapping{};
  MakerSampling sampling{};
  /// Without a thought, where the maker names other values for it.
  std::optional<MakerSampling> sampling_off{};
  /// These values win over the ones in the model file.
  bool sampling_over_file{false};
  /// The template leaves the thoughts of earlier questions out unless a
  /// request says `preserve_thinking`.
  bool drops_old_thoughts{false};
  /// It writes an empty thought in their place, also where there was none.
  bool closes_old_thoughts{false};

  [[nodiscard]] std::span<const MakerLevel> Levels() const noexcept;
  /// Null for a word that is none of the levels.
  [[nodiscard]] const MakerLevel* Level(std::string_view word) const noexcept;
  /// What the template writes for a level, or for the default when `word` is
  /// empty; a word that is no level comes back as it is.
  [[nodiscard]] std::string_view Written(std::string_view word) const noexcept;
};

/// The table says nothing about this model beyond its template.
[[nodiscard]] constexpr bool IsUnnamedMaker(MakerModel model) noexcept {
  return model == MakerModel::kUnspecified || model == MakerModel::kQwen35 ||
         model == MakerModel::kQwen35OnRequest ||
         model == MakerModel::kMiniCpmV47;
}

[[nodiscard]] std::span<const MakerProfile> MakerProfiles() noexcept;
[[nodiscard]] const MakerProfile& MakerProfileOf(MakerModel model) noexcept;

/// The words a request can name, weakest first. "none" is thinking off.
inline constexpr std::array<std::string_view, 7> kReasoningWords{
    "none", "minimal", "low", "medium", "high", "xhigh", "max"};

/// The level for one of kReasoningWords: the word itself where the maker has
/// it, else the nearest one he has, the higher of two that are as near. Null
/// for a model without levels and for any other word.
[[nodiscard]] const MakerLevel* NearestLevel(const MakerProfile& maker,
                                             std::string_view word) noexcept;

/// The number that a template takes in place of a level, spelled as it writes
/// it; empty for anything but a number from 0 to 0.99.
[[nodiscard]] std::string TemplateNumber(std::string_view text);

/// SUPERROC_FORCE_THINK_OFF=1: thinking off closes the thought of a model whose
/// maker has no off, in the prompt and in the earlier turns of a chat.
[[nodiscard]] bool ForceThinkOff();

/// Whether thinking off reaches this model as thinking off.
[[nodiscard]] bool CanTurnOff(const MakerProfile& maker);

/// A server whose flags name no level starts at the model's `start`, as if
/// --reasoning-effort had named it: a request's own level still wins.
void TakeStartLevel(ReasoningOptions* server);

/// What the thinking settings come to for one model.
struct AppliedThinking {
  /// The prompt says that the model does not think.
  bool off{false};
  /// The level for the template; empty for a model without levels.
  std::string level;
  /// What the answer reports: the level, "on", "off" or "model".
  std::string word;
};

/// The one rule for every model:
///
///  - nothing said: the maker's default;
///  - a level: NearestLevel. A `reasoning_strength` that is a number or a free
///    word goes to the templates that take one;
///  - off, also as a token limit of 0: off where the maker has it. Any other
///    model always thinks, so the wish has no effect: it runs as if nobody had
///    said it, at the server's level or the maker's default.
///
/// Settings that went through SettleThinking come to the same again.
[[nodiscard]] AppliedThinking ApplyThinking(const MakerProfile& maker,
                                            const ReasoningOptions& wish);

/// Rewrites merged settings so that they say what the model of
/// `options->maker` is told. Off stays off or goes, and a level becomes the
/// maker's.
void SettleThinking(ReasoningOptions* options);

/// Why the answer runs with something else than what was asked for, in plain
/// words; empty when the two agree. `options` are settled.
[[nodiscard]] std::string ThinkingNote(const ReasoningOptions& options);

/// The value of the answer's X-SuperRoc-Reasoning header for settled options:
/// `applied=<level|on|off|model>; asked=<word|->; source=<who>`.
/// `format_first`: a required format starts this reply, so there is no thought.
[[nodiscard]] std::string ThinkingHeader(const ReasoningOptions& options,
                                         bool format_first = false);

/// The row of this model in docs/SERVER.md.
[[nodiscard]] std::string MakerTableRow(const MakerProfile& maker);

}  // namespace superroc

#endif  // SUPERROC_CORE_MAKER_PROFILE_HPP_
