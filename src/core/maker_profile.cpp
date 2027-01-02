#include "src/core/maker_profile.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>

#include "src/core/env.hpp"
#include "src/core/reasoning_fields.hpp"

namespace superroc {
namespace {

constexpr MakerLevel Same(std::string_view word) {
  return {word, word};
}

constexpr MakerSampling kQwenThinks{.temperature = 1.0F,
                                    .top_p = 0.95F,
                                    .top_k = 20,
                                    .min_p = 0.0F,
                                    .presence_penalty = 0.0F};
constexpr MakerSampling kQwenAnswers{.temperature = 0.7F,
                                     .top_p = 0.8F,
                                     .top_k = 20,
                                     .min_p = 0.0F,
                                     .presence_penalty = 1.5F};
constexpr MakerSampling kTopK64{
    .temperature = 1.0F, .top_p = 0.95F, .top_k = 64};
constexpr MakerSampling kTopK20{
    .temperature = 1.0F, .top_p = 0.95F, .top_k = 20};

constexpr std::array kProfiles{
    MakerProfile{.model = MakerModel::kUnspecified,
                 .name = "Other models that think"},
    MakerProfile{.model = MakerModel::kNeverThinks,
                 .name = "Models that never think",
                 .standard = "off",
                 .can_turn_off = false},
    MakerProfile{.model = MakerModel::kQwen4,
                 .name = "Qwen4",
                 .level = {Same("low"), Same("high"), Same("xhigh")},
                 .standard = "high",
                 .sampling = kQwenThinks,
                 .sampling_off = kQwenAnswers,
                 .sampling_over_file = true},
    // The page names one set of values and nothing for thinking off.
    MakerProfile{.model = MakerModel::kAgentVenus,
                 .name = "Agent Venus 35B",
                 .level = {Same("low"), Same("high"), Same("xhigh")},
                 .standard = "xhigh",
                 .sampling = kTopK20,
                 .sampling_over_file = true},
    MakerProfile{.model = MakerModel::kQwen38,
                 .name = "Qwen3.8 27B, Flash-Next",
                 .level = {Same("low"), Same("medium"), Same("xhigh")},
                 .standard = "xhigh",
                 .sampling = kQwenThinks,
                 .sampling_off = kQwenAnswers,
                 .sampling_over_file = true},
    MakerProfile{.model = MakerModel::kQwen38NoLevels,
                 .name = "Qwen3.8 files whose template has no levels",
                 .sampling = kQwenThinks,
                 .sampling_off = kQwenAnswers,
                 .sampling_over_file = true},
    MakerProfile{.model = MakerModel::kQwen35,
                 .name = "Qwen3.5, Qwen3.6",
                 .drops_old_thoughts = true},
    MakerProfile{.model = MakerModel::kQwen35Size27B,
                 .name = "Qwen3.5 27B, Qwen3.6 27B",
                 .sampling = kQwenThinks,
                 .sampling_off = kQwenAnswers,
                 .sampling_over_file = true,
                 .drops_old_thoughts = true},
    MakerProfile{.model = MakerModel::kQwen35OnRequest,
                 .name = "Qwen3.5 0.8B, 2B",
                 .standard = "off",
                 .drops_old_thoughts = true},
    MakerProfile{.model = MakerModel::kMiniCpmV47,
                 .name = "MiniCPM-V 4.7",
                 .drops_old_thoughts = true,
                 .closes_old_thoughts = true},
    MakerProfile{.model = MakerModel::kMiniCpmO55,
                 .name = "MiniCPM-o 5.5",
                 .standard = "off",
                 .sampling = {.temperature = 0.6F, .top_p = 0.95F, .top_k = 20},
                 .drops_old_thoughts = true,
                 .closes_old_thoughts = true},
    MakerProfile{.model = MakerModel::kGemma4,
                 .name = "Gemma 4",
                 .standard = "off",
                 .sampling = kTopK64},
    MakerProfile{
        .model = MakerModel::kGlimmer15,
        .name = "Muse Glimmer 1.5",
        .level = {MakerLevel{"low", "8"}, MakerLevel{"medium", "32"},
                  MakerLevel{"high", "256"}, MakerLevel{"xhigh", "512"}},
        .standard = "xhigh",
        .start = "low",
        .can_turn_off = false,
        .sampling = kTopK64},
    MakerProfile{
        .model = MakerModel::kGlimmer1,
        .name = "Muse Glimmer 1.0",
        .level = {Same("low"), Same("medium"), Same("high"), Same("xhigh")},
        .standard = "high",
        .start = "low",
        .can_turn_off = false,
        .takes_any_word = true,
        .sampling = kTopK64},
    MakerProfile{
        .model = MakerModel::kNemoChonk,
        .name = "NemoChonk",
        .level = {Same("low"), Same("high"), Same("max")},
        .standard = "high",
        .can_turn_off = false,
        .sampling = {.temperature = 1.0F, .top_p = 1.0F, .min_p = 0.005F}},
    // The template also has "none", written as 0. The model thinks there too,
    // so it is no off, and a request that says it has asked for off.
    MakerProfile{
        .model = MakerModel::kInkling2,
        .name = "Inkling 2 Mini",
        .level = {MakerLevel{"minimal", "0.1"}, MakerLevel{"low", "0.2"},
                  MakerLevel{"medium", "0.7"}, MakerLevel{"high", "0.9"},
                  MakerLevel{"xhigh", "0.99"}, MakerLevel{"max", "0.99"}},
        .standard = "high",
        .start = "low",
        .can_turn_off = false,
        .takes_number = true,
        .sampling = {.temperature = 1.0F}},
    MakerProfile{.model = MakerModel::kFlint,
                 .name = "Flint",
                 .standard = "model",
                 .can_turn_off = false,
                 .opened_on_request = true,
                 .sampling = kTopK20},
    MakerProfile{.model = MakerModel::kLfm25Opened,
                 .name = "LFM2.5 24B",
                 .can_turn_off = false},
    MakerProfile{.model = MakerModel::kLfm25,
                 .name = "LFM2.5 8B, 1.2B Thinking",
                 .standard = "model",
                 .can_turn_off = false},
    MakerProfile{.model = MakerModel::kDeepSeekV4Flash,
                 .name = "DeepSeek V4 Flash 0731",
                 .level = {Same("low"), Same("high"), Same("max")},
                 .standard = "high",
                 .own_mapping = {"xhigh", "high"},
                 .sampling = {.temperature = 1.0F, .top_p = 0.95F},
                 .sampling_over_file = true},
    // The generic values are hot enough for this model to drift into the tool
    // tags of another one, which no parser accepts.
    MakerProfile{.model = MakerModel::kLing3,
                 .name = "Ling 3",
                 .sampling = {.temperature = 0.6F, .top_p = 0.95F, .top_k = 20},
                 .sampling_over_file = true},
    MakerProfile{.model = MakerModel::kRaon1,
                 .name = "Raon 1",
                 .sampling = kTopK20,
                 .sampling_over_file = true},
    MakerProfile{.model = MakerModel::kHy4Flash,
                 .name = "Hy4.1 Flash",
                 .level = {Same("high")},
                 .standard = "high",
                 .sampling = {.temperature = 0.9F, .top_p = 1.0F, .top_k = 0}},
};

bool IsReasoningWord(std::string_view word) {
  return std::ranges::find(kReasoningWords, word) != kReasoningWords.end();
}

// The level that a wish names, for a model with levels; empty for none.
std::string LevelOf(const MakerProfile& maker, const ReasoningOptions& wish) {
  if (wish.reasoning_strength && !wish.reasoning_strength->empty()) {
    const std::string& strength = *wish.reasoning_strength;
    if (const MakerLevel* level = NearestLevel(maker, strength))
      return std::string(level->word);
    if (maker.takes_number) {
      if (std::string number = TemplateNumber(strength); !number.empty())
        return number;
    }
    if (maker.takes_any_word)
      return strength;
  }
  if (wish.effort)
    return std::string(
        NearestLevel(maker, ReasoningEffortName(*wish.effort))->word);
  return {};
}

// A header must not carry what a client can write into a free word.
std::string Printable(std::string_view word) {
  constexpr std::size_t kLongest = 32;
  std::string out;
  for (const char c : word.substr(0, kLongest)) {
    const bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                       (c >= '0' && c <= '9') || c == '.' || c == '-' ||
                       c == '_';
    out.push_back(plain ? c : '?');
  }
  return out;
}

const MakerProfile& MakerOf(const ReasoningOptions& options) {
  return options.maker != nullptr ? *options.maker : kProfiles.front();
}

std::string LevelList(const MakerProfile& maker) {
  std::string out;
  for (const MakerLevel& level : maker.Levels()) {
    if (!out.empty())
      out += ", ";
    out += level.word;
  }
  return out;
}

}  // namespace

std::span<const MakerLevel> MakerProfile::Levels() const noexcept {
  const auto end = std::ranges::find_if(
      level, [](const MakerLevel& entry) { return entry.word.empty(); });
  return {level.data(), static_cast<std::size_t>(end - level.begin())};
}

const MakerLevel* MakerProfile::Level(std::string_view word) const noexcept {
  for (const MakerLevel& entry : Levels()) {
    if (entry.word == word)
      return &entry;
  }
  return nullptr;
}

std::string_view MakerProfile::Written(std::string_view word) const noexcept {
  const std::string_view named = word.empty() ? standard : word;
  const MakerLevel* entry = Level(named);
  return entry != nullptr ? entry->written : named;
}

std::span<const MakerProfile> MakerProfiles() noexcept {
  return kProfiles;
}

const MakerProfile& MakerProfileOf(MakerModel model) noexcept {
  const auto found = std::ranges::find(kProfiles, model, &MakerProfile::model);
  return found != kProfiles.end() ? *found : kProfiles.front();
}

const MakerLevel* NearestLevel(const MakerProfile& maker,
                               std::string_view word) noexcept {
  const auto place = [](std::string_view name) {
    return std::ranges::find(kReasoningWords, name) - kReasoningWords.begin();
  };
  if (!IsReasoningWord(word))
    return nullptr;
  if (word == maker.own_mapping.word)
    return maker.Level(maker.own_mapping.written);
  const MakerLevel* nearest = nullptr;
  for (const MakerLevel& level : maker.Levels()) {
    // Weakest first, so the later one of two that are as near is the higher.
    if (nearest == nullptr || std::abs(place(level.word) - place(word)) <=
                                  std::abs(place(nearest->word) - place(word)))
      nearest = &level;
  }
  return nearest;
}

std::string TemplateNumber(std::string_view text) {
  const std::string copy(text);
  char* end = nullptr;
  const double value = std::strtod(copy.c_str(), &end);
  if (copy.empty() || end != copy.c_str() + copy.size() ||
      !std::isfinite(value) || value < 0.0 || value > 0.99)
    return {};
  // The shortest form that reads back as the same number, as Python writes it.
  char buffer[32];
  const auto [written, error] =
      std::to_chars(buffer, buffer + sizeof(buffer), std::fabs(value));
  return error == std::errc{} ? std::string(buffer, written) : std::string();
}

bool ForceThinkOff() {
  const char* value = core::GetEnv("SUPERROC_FORCE_THINK_OFF");
  return value != nullptr && std::string_view(value) == "1";
}

bool CanTurnOff(const MakerProfile& maker) {
  return maker.can_turn_off ||
         (maker.model != MakerModel::kNeverThinks && ForceThinkOff());
}

void TakeStartLevel(ReasoningOptions* server) {
  if (server->maker == nullptr || server->maker->start.empty() ||
      server->effort.has_value() || server->reasoning_strength.has_value())
    return;
  server->effort = ReasoningEffortFromName(server->maker->start);
}

AppliedThinking ApplyThinking(const MakerProfile& maker,
                              const ReasoningOptions& wish) {
  const auto levels = maker.Levels();
  if (maker.model == MakerModel::kNeverThinks)
    return {.word = "off"};
  const bool asked_off =
      wish.enabled == false || wish.budget_tokens == std::size_t{0};
  if (CanTurnOff(maker) &&
      (asked_off || (maker.standard == "off" && wish.enabled != true))) {
    const std::string lowest(maker.can_turn_off || levels.empty()
                                 ? std::string_view()
                                 : levels.front().word);
    return {.off = true, .level = lowest, .word = "off"};
  }
  if (levels.empty()) {
    const bool opened = wish.enabled == true && maker.opened_on_request;
    return {.word = opened || maker.standard == "off"
                        ? "on"
                        : std::string(maker.standard)};
  }
  std::string level = LevelOf(maker, wish);
  if (level.empty())
    level = maker.standard;
  return {.level = level, .word = level};
}

void SettleThinking(ReasoningOptions* options) {
  const AppliedThinking applied = ApplyThinking(MakerOf(*options), *options);
  if (applied.off)
    options->effort.reset();
  else if (options->enabled == false)
    options->enabled.reset();
  options->reasoning_strength.reset();
  if (!applied.off && !applied.level.empty())
    options->reasoning_strength = applied.level;
}

std::string ThinkingNote(const ReasoningOptions& options) {
  if (options.source == ReasoningSource::kStuck)
    return {};
  const MakerProfile& maker = MakerOf(options);
  const std::string applied = ApplyThinking(maker, options).word;
  const std::string& asked = options.asked;
  if (asked.empty() || asked == applied || (asked == "on" && applied != "off"))
    return {};
  const std::string wish =
      asked == "off"  ? "thinking off was asked for; "
      : asked == "on" ? "thinking was asked for; "
                      : "the level '" + Printable(asked) + "' was asked for; ";
  if (maker.model == MakerModel::kNeverThinks)
    return wish + "this model does not think";
  if (asked == "off")
    return wish + "this model always thinks, so nothing changes";
  if (maker.Levels().empty()) {
    return wish + "this model has no levels, " +
           (applied == "model" ? "it decides itself how long it thinks"
                               : "its thinking is " + applied);
  }
  return wish + "this model has " + LevelList(maker) + ", so it runs at '" +
         Printable(applied) + "'";
}

std::string ThinkingHeader(const ReasoningOptions& options, bool format_first) {
  const std::string applied =
      format_first ? "off" : ApplyThinking(MakerOf(options), options).word;
  std::string out = "applied=" + Printable(applied) + "; asked=";
  out += options.asked.empty() ? "-" : Printable(options.asked);
  out += "; source=";
  switch (options.source) {
    case ReasoningSource::kStuck:
      return out + "stuck";
    case ReasoningSource::kRequest:
      return out + "request";
    case ReasoningSource::kServer:
      return out + "server";
    case ReasoningSource::kMaker:
      break;
  }
  return out + "maker";
}

std::string MakerTableRow(const MakerProfile& maker) {
  std::string levels = LevelList(maker);
  if (levels.empty())
    levels = "-";
  if (maker.takes_number)
    levels += ", or a number above 0, up to 0.99";
  std::string standard = maker.standard == "model"
                             ? "the model decides"
                             : std::string(maker.standard);
  if (!maker.start.empty())
    standard = std::string(maker.start) + " (maker: " + standard + ")";
  return "| " + std::string(maker.name) + " | " + levels + " | " + standard +
         " | " + (maker.can_turn_off ? "yes" : "no") + " |";
}

}  // namespace superroc
