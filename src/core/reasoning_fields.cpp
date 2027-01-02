#include "src/core/reasoning_fields.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <limits>
#include <utility>

#include "src/core/maker_profile.hpp"

namespace superroc {
namespace {

constexpr std::array<std::pair<std::string_view, ReasoningEffort>, 6> kEfforts{
    {{"minimal", ReasoningEffort::kMinimal},
     {"low", ReasoningEffort::kLow},
     {"medium", ReasoningEffort::kMedium},
     {"high", ReasoningEffort::kHigh},
     {"xhigh", ReasoningEffort::kXHigh},
     {"max", ReasoningEffort::kMax}}};

constexpr std::string_view kKwargs = "chat_template_kwargs";
constexpr std::string_view kCloseMessage = "reasoning_budget_message";
constexpr std::string_view kDecider = "reasoning_decider";
constexpr std::array<std::string_view, 8> kKwargsNames{
    "enable_thinking", "thinking",         "thinking_mode",
    "thinking_option", "reasoning_effort", "reasoning_strength",
    "thinking_budget", "preserve_thinking"};
constexpr std::array<std::string_view, 3> kThinkingMembers{
    "type", "budget_tokens", "display"};
// A summary is asked for by clients that show the thought; it is always sent.
constexpr std::array<std::string_view, 5> kReasoningMembers{
    "effort", "enabled", "max_tokens", "summary", "generate_summary"};

bool IsOffWord(std::string_view word) {
  return word == "none" || word == "off";
}

// A strength is a word or a number, and zero is the number for no thinking.
bool IsOffStrength(const std::string& strength) {
  if (IsOffWord(strength))
    return true;
  char* end = nullptr;
  const double value = std::strtod(strength.c_str(), &end);
  return end != strength.c_str() && *end == '\0' && value == 0.0;
}

// The words that templates use for a switch; nullopt for any other word.
std::optional<bool> SwitchWord(std::string_view word) {
  if (word == "on" || word == "thinking" || word == "enabled")
    return true;
  if (word == "off" || word == "none" || word == "chat" || word == "disabled")
    return false;
  return std::nullopt;
}

// `body.name` when it is present and not null.
const json::Value* Given(const json::Value& body, std::string_view name) {
  const json::Value* value = body.find(std::string(name));
  return value == nullptr || value->is_null() ? nullptr : value;
}

// What becomes of a value that a field cannot have.
enum class Wrong : std::uint8_t { kRefuse, kIgnore };

bool KeepBudgetWhenOff(const MakerProfile* maker) {
  return maker && maker->model != MakerModel::kNeverThinks &&
         !CanTurnOff(*maker);
}

// Collects the wishes of one source. The fields come in the order of their
// precedence. Fields that contradict each other are no error: off wins over
// everything, else the first field that speaks counts, and a note says so.
class Reader {
public:
  // `server` is set for the server's own defaults: nothing in them is refused,
  // and a level there is the one of the requests that think.
  Reader(ReasoningOptions* wish, std::vector<std::string>* notes,
         std::string* error, bool server = false)
      : wish_(wish), notes_(notes), error_(error), server_(server) {}

  // A wrong value ends the reading with an error, or the field is ignored with
  // a note.
  bool Bad(Wrong wrong, std::string message) {
    if (wrong == Wrong::kIgnore) {
      notes_->push_back(std::move(message) + "; the field is ignored");
      return true;
    }
    *error_ = std::move(message);
    return false;
  }

  void Switch(std::string_view field, bool on) {
    std::string& first = on ? on_field_ : off_field_;
    if (first.empty())
      first = field;
  }

  // A level that switches nothing.
  void Level(std::string_view field, ReasoningEffort effort) {
    if (!wish_->effort.has_value()) {
      wish_->effort = effort;
      level_field_ = field;
    } else if (*wish_->effort != effort) {
      notes_->push_back(Quoted(level_field_, field) +
                        " name different levels: '" + level_field_ +
                        "' counts");
    }
  }

  bool Bool(std::string_view field, const json::Value* value, Wrong wrong) {
    if (value == nullptr)
      return true;
    if (!value->is_bool())
      return Bad(wrong, "'" + std::string(field) + "' must be a boolean");
    Switch(field, value->as_bool());
    return true;
  }

  bool Effort(std::string_view field, const json::Value* value, Wrong wrong) {
    if (value == nullptr)
      return true;
    if (!value->is_string())
      return Bad(wrong, "'" + std::string(field) + "' must be a string");
    if (IsOffWord(value->str())) {
      Switch(field, false);
      return true;
    }
    const auto effort = ReasoningEffortFromName(value->str());
    if (!effort.has_value())
      return Bad(wrong,
                 std::string(field) +
                     " must be none, minimal, low, medium, high, xhigh, or "
                     "max");
    Level(field, *effort);
    Switch(field, true);
    return true;
  }

  bool CloseMessage(std::string_view field, const json::Value* value) {
    if (value == nullptr)
      return true;
    if (!value->is_string())
      return Bad(Wrong::kRefuse,
                 "'" + std::string(field) + "' must be a string");
    wish_->close_message = value->str();
    return true;
  }

  // The first limit that is present decides; -1 leaves the server's.
  bool Budget(std::string_view field, const json::Value* value, Wrong wrong,
              bool counts = true, bool positive = false) {
    if (value == nullptr)
      return true;
    const double tokens = value->is_number()
                              ? value->as_double()
                              : std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(tokens) || tokens < (positive ? 1.0 : -1.0) ||
        tokens > std::numeric_limits<std::int32_t>::max() ||
        std::floor(tokens) != tokens)
      return Bad(
          wrong,
          "'" + std::string(field) +
              (positive ? "' must be a positive integer at most 2147483647"
                        : "' must be an integer between -1 and 2147483647"));
    if (!counts)
      return true;
    if (limit_field_.empty()) {
      limit_field_ = field;
      limit_ = tokens;
    } else if (limit_ != tokens) {
      notes_->push_back(Quoted(limit_field_, field) +
                        " name different limits: '" + limit_field_ +
                        "' counts");
    }
    return true;
  }

  // Every format but Messages.
  bool Thinking(const json::Value* thinking, Wrong wrong) {
    if (thinking == nullptr)
      return true;
    if (thinking->is_bool()) {
      Switch("thinking", thinking->as_bool());
      return true;
    }
    if (!thinking->is_object())
      return Bad(wrong, "'thinking' must be an object or a boolean");
    const json::Value* type = Given(*thinking, "type");
    const std::string word = type == nullptr ? "" : type->get_str();
    // Adaptive and auto leave the choice to the server.
    if (word != "enabled" && word != "disabled" && word != "adaptive" &&
        word != "auto")
      return Bad(
          wrong,
          "'thinking.type' must be enabled, disabled, adaptive, or auto");
    if (word == "enabled" || word == "disabled")
      Switch("thinking", word == "enabled");
    // A negative limit beside a type that this format checks is a slip that the
    // client has to see; other wrong values here never were an error.
    const json::Value* limit = Given(*thinking, "budget_tokens");
    const bool below =
        limit != nullptr && limit->is_number() && limit->as_double() < -1.0;
    return Budget("thinking.budget_tokens", limit,
                  below ? wrong : Wrong::kIgnore, word != "disabled");
  }

  // Messages selects thinking with thinking.type; adaptive leaves the choice
  // to the server and takes no budget_tokens. The thought is returned for
  // every display, because replayed thinking blocks restore it.
  bool MessagesThinking(const json::Value* thinking) {
    if (thinking == nullptr)
      return true;
    const json::Value* type =
        thinking->is_object() ? Given(*thinking, "type") : nullptr;
    const std::string word = type == nullptr ? "" : type->get_str();
    if (word != "enabled" && word != "adaptive" && word != "disabled")
      return Bad(Wrong::kRefuse,
                 "'thinking.type' must be enabled, adaptive, or disabled");
    if (!Budget("thinking.budget_tokens", Given(*thinking, "budget_tokens"),
                Wrong::kRefuse, word == "enabled", true))
      return false;
    if (const json::Value* display = Given(*thinking, "display")) {
      const std::string shown = display->get_str();
      if (shown != "summarized" && shown != "omitted" && shown != "updates")
        return Bad(Wrong::kRefuse,
                   "'thinking.display' must be summarized, omitted, or "
                   "updates");
    }
    if (word != "adaptive")
      Switch("thinking", word == "enabled");
    return true;
  }

  // An effort here does not select thinking, so it never enables it; it is
  // the level of a thought that something else switched on.
  bool MessagesOutputConfig(const json::Value* config) {
    if (config == nullptr)
      return true;
    if (!config->is_object())
      return Bad(Wrong::kRefuse, "'output_config' must be an object");
    for (const auto& [key, value] : config->members()) {
      if (key == "format")
        continue;  // The server's ParseAnthropicOutputFormat reads it.
      if (key != "effort")
        return Bad(Wrong::kRefuse, "unsupported output_config member: " + key);
      if (value.is_null())
        continue;
      const auto effort = value.str() == "minimal"
                              ? std::nullopt
                              : ReasoningEffortFromName(value.str());
      if (!effort.has_value())
        return Bad(
            Wrong::kRefuse,
            "'output_config.effort' must be low, medium, high, xhigh, or max");
      Level("output_config.effort", *effort);
    }
    return true;
  }

  bool ReasoningObject(const json::Value* reasoning, ReasoningFormat format) {
    if (reasoning == nullptr)
      return true;
    const bool chat =
        format == ReasoningFormat::kChat || format == ReasoningFormat::kLocal;
    // These two never looked at this field.
    const Wrong wrong = chat ? Wrong::kIgnore : Wrong::kRefuse;
    if (reasoning->is_bool() && chat) {
      Switch("reasoning", reasoning->as_bool());
      return true;
    }
    if (!reasoning->is_object())
      return Bad(wrong, "'reasoning' must be an object");
    if (format == ReasoningFormat::kResponses) {
      for (const auto& [key, unused] : reasoning->members()) {
        (void)unused;
        if (key != "effort" && key != "enabled" && key != "max_tokens" &&
            key != "summary")
          return Bad(wrong, "unsupported reasoning member: " + key);
      }
    }
    const json::Value* limit = Given(*reasoning, "max_tokens");
    // In this object a limit alone is also a wish to think.
    limit_turns_on_ = limit != nullptr && limit->is_number() &&
                      limit->as_double() >= 1.0 &&
                      std::floor(limit->as_double()) == limit->as_double();
    return Effort("reasoning.effort", Given(*reasoning, "effort"), wrong) &&
           Bool("reasoning.enabled", Given(*reasoning, "enabled"), wrong) &&
           Budget("reasoning.max_tokens", limit, wrong);
  }

  bool Think(const json::Value* think, Wrong wrong) {
    if (think == nullptr)
      return true;
    if (think->is_bool()) {
      Switch("think", think->as_bool());
      return true;
    }
    if (!think->is_string())
      return Bad(wrong, "'think' must be a boolean or a reasoning effort");
    return Effort("think", think, wrong);
  }

  // `wrong` is for the names that Chat has always checked.
  bool Kwargs(const json::Value* kwargs, std::string_view prefix, Wrong wrong) {
    if (kwargs == nullptr)
      return true;
    if (!kwargs->is_object())
      return Bad(wrong, "'" + std::string(kKwargs) + "' must be an object");
    const auto name = [&](std::string_view key) {
      return std::string(prefix) + std::string(key);
    };
    if (!Bool(name("enable_thinking"), Given(*kwargs, "enable_thinking"),
              wrong))
      return false;
    for (const std::string_view key :
         {"thinking", "thinking_mode", "thinking_option"}) {
      const json::Value* value = Given(*kwargs, key);
      if (value == nullptr || value->str() == "auto")
        continue;
      const auto on = value->is_bool() && key == "thinking"
                          ? std::optional<bool>(value->as_bool())
                          : SwitchWord(value->str());
      if (on.has_value())
        Switch(name(key), *on);
      else if (!Bad(key == "thinking_mode" ? wrong : Wrong::kIgnore,
                    "'" + name(key) +
                        (key == "thinking" ? "' must be a boolean"
                                           : "' must be one of auto, "
                                             "thinking, on, chat, off, none")))
        return false;
    }
    if (const json::Value* preserve = Given(*kwargs, "preserve_thinking")) {
      if (preserve->is_bool())
        wish_->preserve_thinking = preserve->as_bool();
      else if (!Bad(wrong,
                    "'" + name("preserve_thinking") + "' must be a boolean"))
        return false;
    }
    return Budget(name("thinking_budget"), Given(*kwargs, "thinking_budget"),
                  Wrong::kIgnore) &&
           Effort(name("reasoning_effort"), Given(*kwargs, "reasoning_effort"),
                  wrong) &&
           Strength(name("reasoning_strength"),
                    Given(*kwargs, "reasoning_strength"), wrong);
  }

  bool UsesServerBudget() const {
    return !limit_field_.empty() && limit_ == -1.0;
  }

  // Settles what the fields ask for together.
  void Finish(bool may_recover = false) {
    if (limit_ >= 0.0)
      wish_->budget_tokens = static_cast<std::size_t>(limit_);
    if (!off_field_.empty()) {
      wish_->enabled = false;
      // If off cannot apply, losing the request limit can expand it to
      // thousands of tokens when the server defaults are filled in.
      const bool keep_limit =
          !server_ && limit_ > 0.0 && KeepBudgetWhenOff(wish_->maker);
      if (keep_limit)
        notes_->push_back("'" + off_field_ +
                          "' cannot turn thinking off. Keeping '" +
                          limit_field_ + "'");
      else if (!server_ && may_recover && limit_ > 0.0)
        notes_->push_back("'" + limit_field_ +
                          "' prevents automatic command recovery");
      else if (!on_field_.empty())
        notes_->push_back(Quoted(off_field_, on_field_) +
                          " disagree: thinking is off");
      else if (limit_ > 0.0 && !server_)
        notes_->push_back("'" + off_field_ + "' turns thinking off: '" +
                          limit_field_ + "' is not used");
      // The server's levels wait for the requests that think.
      if (!server_) {
        wish_->effort.reset();
        wish_->reasoning_strength.reset();
        if (!keep_limit && !(may_recover && limit_ > 0.0))
          wish_->budget_tokens.reset();
      }
    } else if (!on_field_.empty() || limit_turns_on_) {
      wish_->enabled = true;
    }
  }

private:
  // The strength is a model's own word or number, so it is passed on as it is
  // written, except the ones that say off.
  bool Strength(const std::string& field, const json::Value* strength,
                Wrong wrong) {
    if (strength == nullptr)
      return true;
    if (!strength->is_string() || strength->str().empty())
      return Bad(wrong, "'" + field + "' must be a non-empty string");
    if (IsOffStrength(strength->str())) {
      Switch(field, false);
      return true;
    }
    wish_->reasoning_strength = strength->str();
    if (!server_)
      Switch(field, true);
    if (wish_->effort.has_value() &&
        ReasoningEffortName(*wish_->effort) != strength->str())
      notes_->push_back(Quoted(level_field_, field) +
                        " name different levels: '" + field +
                        "' counts on a model that has strengths");
    return true;
  }

  static std::string Quoted(std::string_view first, std::string_view second) {
    return "'" + std::string(first) + "' and '" + std::string(second) + "'";
  }

  ReasoningOptions* wish_;
  std::vector<std::string>* notes_;
  std::string* error_;
  // The first field that asked for each part.
  std::string on_field_;
  std::string off_field_;
  std::string level_field_;
  std::string limit_field_;
  double limit_{-1.0};
  bool limit_turns_on_{false};
  bool server_;
};

bool LooksLikeThinking(std::string_view name) {
  std::string lower(name);
  std::transform(lower.begin(), lower.end(), lower.begin(), [](char c) {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  });
  return lower.find("think") != std::string::npos ||
         lower.find("reason") != std::string::npos;
}

template<typename Names>
bool Contains(const Names& names, std::string_view name) {
  return std::find(std::begin(names), std::end(names), name) != std::end(names);
}

}  // namespace

std::optional<ReasoningEffort> ReasoningEffortFromName(std::string_view name) {
  for (const auto& [word, effort] : kEfforts) {
    if (word == name)
      return effort;
  }
  return std::nullopt;
}

std::string_view ReasoningEffortName(ReasoningEffort effort) {
  for (const auto& [word, value] : kEfforts) {
    if (value == effort)
      return word;
  }
  return "high";
}

const std::vector<std::string_view>& ReasoningFieldNames() {
  static const std::vector<std::string_view> names{"thinking",
                                                   "reasoning_effort",
                                                   "reasoning",
                                                   "enable_thinking",
                                                   "think",
                                                   "reasoning_budget_tokens",
                                                   "thinking_budget_tokens",
                                                   "thinking_budget",
                                                   "thinking_token_budget",
                                                   kCloseMessage,
                                                   kDecider,
                                                   kKwargs};
  return names;
}

static bool ReadReasoningOverrides(const json::Value& body,
                                   ReasoningFormat format,
                                   ReasoningOptions* wish,
                                   std::vector<std::string>* notes,
                                   std::string* error, bool* use_server_budget,
                                   bool may_recover) {
  if (!body.is_object())
    return true;
  Reader reader(wish, notes, error);
  if (const auto* value = Given(body, kDecider)) {
    const auto mode = value->get_str();
    if (mode == "off")
      wish->decider = ReasoningDecider::kOff;
    else if (mode == "observe")
      wish->decider = ReasoningDecider::kObserve;
    else if (mode == "close")
      wish->decider = ReasoningDecider::kClose;
    else if (mode == "loops")
      wish->decider = ReasoningDecider::kLoops;
    else
      return reader.Bad(
          Wrong::kRefuse,
          "'reasoning_decider' must be off, observe, loops or close");
  }
  const bool messages = format == ReasoningFormat::kMessages;
  const bool responses = format == ReasoningFormat::kResponses;
  const bool local = format == ReasoningFormat::kLocal;
  // The fields that Chat has always checked; the /api routes never did.
  const Wrong checked = local ? Wrong::kIgnore : Wrong::kRefuse;
  // The order is the precedence: the format's own field before the others.
  if (messages && (!reader.MessagesThinking(Given(body, "thinking")) ||
                   !reader.MessagesOutputConfig(Given(body, "output_config"))))
    return false;
  if (responses && !reader.ReasoningObject(Given(body, "reasoning"), format))
    return false;
  if (local && !reader.Think(Given(body, "think"), Wrong::kRefuse))
    return false;
  for (const std::string_view field :
       {"reasoning_budget_tokens", "thinking_budget_tokens"}) {
    // Messages never looked at these two.
    if (!reader.Budget(field, Given(body, field),
                       messages ? Wrong::kIgnore : checked))
      return false;
  }
  if ((!messages && !reader.Thinking(Given(body, "thinking"), checked)) ||
      !reader.Effort("reasoning_effort", Given(body, "reasoning_effort"),
                     checked) ||
      (!responses &&
       !reader.ReasoningObject(Given(body, "reasoning"), format)) ||
      !reader.Bool("enable_thinking", Given(body, "enable_thinking"),
                   Wrong::kIgnore) ||
      (!local && !reader.Think(Given(body, "think"), Wrong::kIgnore)) ||
      !reader.Budget("thinking_budget", Given(body, "thinking_budget"),
                     Wrong::kIgnore) ||
      !reader.Budget("thinking_token_budget",
                     Given(body, "thinking_token_budget"), Wrong::kIgnore) ||
      !reader.CloseMessage(kCloseMessage, Given(body, kCloseMessage)) ||
      !reader.Kwargs(Given(body, kKwargs), "chat_template_kwargs.", checked))
    return false;
  reader.Finish(may_recover);
  if (use_server_budget)
    *use_server_budget = reader.UsesServerBudget();
  return true;
}

bool ReadReasoningFields(const json::Value& body, ReasoningFormat format,
                         ReasoningOptions* wish,
                         std::vector<std::string>* notes, std::string* error,
                         bool may_recover) {
  return ReadReasoningOverrides(body, format, wish, notes, error, nullptr,
                                may_recover);
}

std::vector<std::string> UnreadReasoningFields(const json::Value& body) {
  std::vector<std::string> names;
  const auto scan = [&](const json::Value* object, const std::string& prefix,
                        const auto& known, bool every_member) {
    if (object == nullptr || !object->is_object())
      return;
    for (const auto& [name, value] : object->members()) {
      if (!value.is_null() && !Contains(known, name) &&
          (every_member || LooksLikeThinking(name)))
        names.push_back(prefix + name);
    }
  };
  scan(&body, "", ReasoningFieldNames(), false);
  scan(Given(body, kKwargs), "chat_template_kwargs.", kKwargsNames, false);
  scan(Given(body, "thinking"), "thinking.", kThinkingMembers, true);
  scan(Given(body, "reasoning"), "reasoning.", kReasoningMembers, true);
  return names;
}

namespace {

// A limit of nothing is thinking off.
void NoLimitIsOff(ReasoningOptions* options) {
  if (options->budget_tokens != std::size_t{0})
    return;
  options->budget_tokens.reset();
  options->enabled = false;
}

std::string AskedFor(const ReasoningOptions& options) {
  if (options.enabled == false)
    return "off";
  if (options.reasoning_strength && !options.reasoning_strength->empty())
    return *options.reasoning_strength;
  if (options.effort)
    return std::string(ReasoningEffortName(*options.effort));
  return options.enabled == true ? "on" : "";
}

}  // namespace

void ApplyReasoningDefaults(const ReasoningOptions& server,
                            ReasoningOptions* request) {
  ReasoningOptions defaults = server;
  NoLimitIsOff(&defaults);
  NoLimitIsOff(request);
  if (request->enabled == false) {
    request->effort.reset();
    request->reasoning_strength.reset();
  }
  request->maker = defaults.maker;
  request->asked = AskedFor(*request);
  request->source = ReasoningSource::kRequest;
  if (request->asked.empty()) {
    request->asked = AskedFor(defaults);
    request->source = request->asked.empty() ? ReasoningSource::kMaker
                                             : ReasoningSource::kServer;
  }
  if (request->maker != nullptr && !CanTurnOff(*request->maker)) {
    // The model always thinks: an off from either side decides nothing.
    if (defaults.enabled == false)
      defaults.enabled.reset();
    if (request->asked == "off") {
      request->enabled.reset();
      request->source = AskedFor(defaults).empty() ? ReasoningSource::kMaker
                                                   : ReasoningSource::kServer;
    }
  }
  if (!request->effort.has_value() && !request->reasoning_strength.has_value())
    request->reasoning_strength = defaults.reasoning_strength;
  if (!request->enabled.has_value())
    request->enabled = defaults.enabled;
  if (!request->effort.has_value())
    request->effort = defaults.effort;
  if (!request->preserve_thinking.has_value())
    request->preserve_thinking = defaults.preserve_thinking;
  if (!request->budget_tokens.has_value()) {
    request->budget_tokens = defaults.budget_tokens;
    request->budget_from_server = true;
  }
  if (!request->close_message.has_value())
    request->close_message = defaults.close_message;
  request->open_message = defaults.open_message;
  if (!request->decider)
    request->decider = defaults.decider;
  if (request->enabled == false)
    request->reasoning_strength.reset();
  if (request->maker != nullptr)
    SettleThinking(request);
}

// The shortest reply that holds the smallest reserve twice.
static constexpr std::size_t kLeastReply = 512;

bool NoAnswerReserve(std::size_t reply_tokens,
                     const ReasoningOptions& options) {
  if (reply_tokens == 0 || reply_tokens >= kLeastReply ||
      options.budget_tokens.value_or(reply_tokens) < reply_tokens ||
      !options.maker || IsUnnamedMaker(options.maker->model) ||
      options.maker->model == MakerModel::kNeverThinks)
    return false;
  return !ApplyThinking(*options.maker, options).off;
}

// What a thought may take of a reply of `reply_tokens`, from kLeastReply on.
// `reserve` is the most that it leaves.
static std::size_t RoomForThought(std::size_t reply_tokens,
                                  std::size_t reserve = 2048) {
  return reply_tokens -
         std::clamp<std::size_t>(reply_tokens / 4, kLeastReply / 2, reserve);
}

void LeaveRoomForAnswer(std::size_t reply_tokens, ReasoningOptions* request) {
  if (!request->budget_from_server || !request->budget_tokens.has_value() ||
      request->enabled == false || reply_tokens < kLeastReply)
    return;
  const std::size_t room = RoomForThought(reply_tokens);
  if (*request->budget_tokens > room)
    request->shortened_from = std::exchange(request->budget_tokens, room);
}

void ReserveAnswer(std::size_t reply_tokens, bool may_call,
                   ReasoningOptions* request) {
  if (reply_tokens == 0 || request->maker == nullptr ||
      IsUnnamedMaker(request->maker->model) ||
      request->maker->model == MakerModel::kNeverThinks ||
      request->enabled == false ||
      (request->budget_tokens && !request->budget_from_server) ||
      ApplyThinking(*request->maker, *request).off)
    return;
  const std::size_t room =
      reply_tokens < kLeastReply
          ? std::max<std::size_t>(1, reply_tokens / 2)
          : RoomForThought(reply_tokens, may_call ? 8192 : 2048);
  if (request->budget_tokens && *request->budget_tokens <= room)
    return;
  if (!request->budget_tokens)
    request->answer_reserve = true;
  else if (!request->shortened_from)
    request->shortened_from = request->budget_tokens;
  request->budget_tokens = room;
  request->budget_from_server = true;
}

bool WriteMergedReasoningFields(const json::Value& request,
                                const json::Value& task, json::Value* chat,
                                std::vector<std::string>* notes,
                                std::string* error, ReasoningFormat format,
                                const MakerProfile* maker, bool may_recover) {
  ReasoningOptions defaults;
  ReasoningOptions wish;
  defaults.maker = wish.maker = maker;
  bool use_server_budget = false;
  if (!ReadReasoningFields(request, format, &defaults, notes, error,
                           may_recover) ||
      !ReadReasoningOverrides(task, ReasoningFormat::kChat, &wish, notes, error,
                              &use_server_budget, may_recover))
    return false;
  // A task's -1 selects the server limit. Omitted and null inherit the parent.
  if (use_server_budget)
    defaults.budget_tokens.reset();
  // Merge the two requests without inserting the model's default level.
  // Chat settles the actual level once it has the server settings.
  defaults.maker = nullptr;
  ApplyReasoningDefaults(defaults, &wish);
  if (wish.enabled == false) {
    wish.effort.reset();
    if (!may_recover && !KeepBudgetWhenOff(maker))
      wish.budget_tokens.reset();
  }
  json::Value kwargs = json::Value::object();
  for (const json::Value* source : {&request, &task}) {
    const json::Value* given = Given(*source, kKwargs);
    if (given == nullptr)
      continue;
    for (const auto& [name, value] : given->members()) {
      if (!Contains(kKwargsNames, name))
        kwargs[name] = value;
    }
  }
  if (wish.enabled.has_value())
    kwargs["enable_thinking"] = *wish.enabled;
  if (wish.effort.has_value())
    kwargs["reasoning_effort"] = std::string(ReasoningEffortName(*wish.effort));
  if (wish.reasoning_strength.has_value())
    kwargs["reasoning_strength"] = *wish.reasoning_strength;
  if (wish.preserve_thinking.has_value())
    kwargs["preserve_thinking"] = *wish.preserve_thinking;
  if (!kwargs.empty())
    (*chat)[std::string(kKwargs)] = std::move(kwargs);
  if (wish.budget_tokens.has_value())
    (*chat)["reasoning_budget_tokens"] = *wish.budget_tokens;
  if (wish.close_message.has_value())
    (*chat)[std::string(kCloseMessage)] = *wish.close_message;
  if (wish.decider)
    (*chat)[std::string(kDecider)] =
        std::string(ReasoningDeciderName(*wish.decider));
  return true;
}

std::optional<ReasoningOptions> ResolveReasoningFlags(
    const ReasoningFlags& flags, std::vector<std::string>* notes,
    std::string* error) {
  ReasoningOptions options;
  const auto fail = [&](std::string_view message) {
    *error = message;
    return std::nullopt;
  };
  if (flags.think != "on" && flags.think != "off" && flags.think != "auto")
    return fail("--think must be on, off, or auto");
  if (flags.think != "auto")
    options.enabled = flags.think == "on";

  if (flags.effort != "auto") {
    options.effort = ReasoningEffortFromName(flags.effort);
    if (!options.effort.has_value())
      return fail(
          "--reasoning-effort must be auto, minimal, low, medium, high, "
          "xhigh, or max");
    if (options.enabled == false)
      return fail("--reasoning-effort cannot be set while --think is off");
    options.enabled = true;
  }

  if (flags.preserve != "on" && flags.preserve != "off" &&
      flags.preserve != "auto")
    return fail("--preserve-thinking must be on, off, or auto");
  if (flags.preserve != "auto")
    options.preserve_thinking = flags.preserve == "on";

  if (flags.budget < -1)
    return fail("--reasoning-budget must be -1 or nonnegative");
  if (flags.budget >= 0)
    options.budget_tokens = static_cast<std::size_t>(flags.budget);
  if (flags.close_message.has_value())
    options.close_message = std::string(*flags.close_message);
  if (flags.open_message.has_value() && !flags.open_message->empty())
    options.open_message = std::string(*flags.open_message);
  if (flags.decider == "observe")
    options.decider = ReasoningDecider::kObserve;
  else if (!flags.decider.empty() && flags.decider != "off")
    return fail("SUPERROC_REASONING_DECIDER must be off or observe");

  if (!flags.template_kwargs.empty()) {
    json::Value kwargs;
    try {
      kwargs = json::parse(std::string(flags.template_kwargs));
    } catch (const std::exception& exception) {
      return fail(std::string("--chat-template-kwargs: ") + exception.what());
    }
    if (!kwargs.is_object())
      return fail("--chat-template-kwargs must be a JSON object");
    ReasoningOptions wish;
    Reader reader(&wish, notes, error, true);
    (void)reader.Kwargs(&kwargs, "--chat-template-kwargs ", Wrong::kIgnore);
    reader.Finish();
    // Where a flag of its own says something else, the flag counts.
    const auto fill = [&](auto* mine, const auto& theirs, std::string_view flag,
                          std::string_view what) {
      if (!mine->has_value())
        *mine = theirs;
      else if (theirs.has_value() && *mine != theirs)
        notes->push_back("--chat-template-kwargs and " + std::string(flag) +
                         " disagree about " + std::string(what) + ": " +
                         std::string(flag) + " counts");
    };
    fill(&options.enabled, wish.enabled,
         flags.think != "auto" ? "--think" : "--reasoning-effort",
         "whether thinking is on");
    fill(&options.effort, wish.effort, "--reasoning-effort", "the level");
    fill(&options.preserve_thinking, wish.preserve_thinking,
         "--preserve-thinking", "earlier thoughts");
    fill(&options.budget_tokens, wish.budget_tokens, "--reasoning-budget",
         "the limit");
    options.reasoning_strength = wish.reasoning_strength;
    for (const auto& [name, unused] : kwargs.members()) {
      (void)unused;
      if (!Contains(kKwargsNames, name))
        notes->push_back("--chat-template-kwargs " + name +
                         " is not a setting this server reads; it has no "
                         "effect");
    }
  }
  if (options.enabled == false &&
      (options.effort.has_value() || options.reasoning_strength.has_value()))
    notes->push_back(
        "thinking is off by default; the level in --chat-template-kwargs is "
        "for requests that turn it on");
  if (options.budget_tokens == std::size_t{0} && options.enabled == true)
    notes->push_back("--reasoning-budget 0 turns thinking off by default");
  NoLimitIsOff(&options);
  return options;
}

}  // namespace superroc
