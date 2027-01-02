#ifndef SUPERROC_CORE_REASONING_FIELDS_HPP_
#define SUPERROC_CORE_REASONING_FIELDS_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"
#include "src/core/reasoning.hpp"

/// The one place that reads how a client or an operator asks for thinking.
///
/// Clients spell the same wish in many ways. Every endpoint, `n` above one,
/// the task endpoints and the server's own flags read them here, so a
/// spelling works everywhere or nowhere, and a server default yields to a
/// request in one way for every model.
namespace superroc {

[[nodiscard]] std::optional<ReasoningEffort> ReasoningEffortFromName(
    std::string_view name);
[[nodiscard]] std::string_view ReasoningEffortName(ReasoningEffort effort);

/// The request format of a body. The spellings below are read in all of them;
/// a format adds its own rules for its own fields, and those come first where
/// two fields name different levels or limits.
enum class ReasoningFormat : std::uint8_t {
  /// Chat Completions.
  kChat,
  /// Messages: `thinking` with a type and a positive budget, and
  /// `output_config.effort`, which names a level and switches nothing.
  kMessages,
  /// Responses: a member of `reasoning` that is not known is an error.
  kResponses,
  /// The `/api` routes, whose own field is `think`.
  kLocal,
};

/// Reads the thinking settings of a request body into `wish`, which must be
/// empty. A field that is absent or null leaves its part unset.
///
/// On or off: `thinking` (an object with a type; a boolean on Chat and
/// Responses), `enable_thinking`, `think`, `reasoning.enabled`, and in
/// `chat_template_kwargs`: `enable_thinking`, `thinking`, `thinking_mode`,
/// `thinking_option`.
///
/// Level: `reasoning_effort`, `reasoning.effort`, `think`,
/// `output_config.effort`, `chat_template_kwargs.reasoning_effort` and
/// `chat_template_kwargs.reasoning_strength`. A level also turns thinking on,
/// and none or off turns it off.
///
/// Token limit: `reasoning_budget_tokens`,
/// `thinking_budget_tokens`, `thinking.budget_tokens`,
/// `reasoning.max_tokens`, `thinking_budget`, `thinking_token_budget`,
/// `chat_template_kwargs.thinking_budget`. Zero ends a thought at once and -1
/// leaves the server's limit.
///
/// Words in front of a forced end: `reasoning_budget_message`; empty for none.
/// Thought controls: `reasoning_decider` (off, observe, loops or close).
///
/// Fields that contradict each other are no error, because gateways send
/// several spellings at once. Off wins over everything; else the first field in
/// the order above counts. Thinking that is off carries no level and no limit.
/// Supply wish->maker when known so an unsupported off request keeps its
/// explicit positive token limit if the model still thinks. With command
/// recovery enabled, retain a positive limit so recovery cannot replace it
/// with an unbounded or larger server allowance.
///
/// Returns false with a message that names the field on a wrong value in a
/// field that was always checked. A wrong value in a spelling that was ignored
/// before stays ignored. `notes` receives one line for each contradiction and
/// each ignored value; the lines hold field names only.
[[nodiscard]] bool ReadReasoningFields(const json::Value& body,
                                       ReasoningFormat format,
                                       ReasoningOptions* wish,
                                       std::vector<std::string>* notes,
                                       std::string* error,
                                       bool may_recover = false);

/// The names of `ReadReasoningFields` that are members of the body itself.
[[nodiscard]] const std::vector<std::string_view>& ReasoningFieldNames();

/// Names in `body` that look like a thinking setting (they hold "think" or
/// "reason") and that no reader knows, so the server can say that it did not
/// read them. Usually empty.
[[nodiscard]] std::vector<std::string> UnreadReasoningFields(
    const json::Value& body);

/// Fills what the request left open from the server's defaults, and says in
/// `asked` and `source` what was asked for and by whom. A request that names a
/// level keeps the server's reasoning_strength out, thinking that is off
/// carries no strength, and a limit of 0 is thinking off. Where `defaults`
/// names the model (`maker`), the result says what that model is told
/// (SettleThinking).
void ApplyReasoningDefaults(const ReasoningOptions& defaults,
                            ReasoningOptions* request);

/// Whether a short output limit could be spent entirely on thought.
/// This describes the settled request and never changes its budget.
[[nodiscard]] bool NoAnswerReserve(std::size_t reply_tokens,
                                   const ReasoningOptions& options);

/// Where the limit is the server's own: ends the thought early enough that a
/// reply of `reply_tokens` has room for an answer too, a quarter of it but 256
/// to 2048 tokens. Changes nothing with thinking off and for a reply below 512
/// tokens; 0 stands for a reply without a length.
void LeaveRoomForAnswer(std::size_t reply_tokens, ReasoningOptions* request);

/// For a request without a required format or call: a reply with a length has
/// room for an answer even where nobody limits the thought, a part of it as
/// above and half of one below 512 tokens. Where the reply may be a call, which
/// can hold a whole file, up to 8192 tokens. A limit of the request itself
/// stays, and so does a model that does not think.
void ReserveAnswer(std::size_t reply_tokens, bool may_call,
                   ReasoningOptions* request);

/// Sets the thinking settings of a chat body to what `request` asks for, with
/// `task` winning where both speak, and keeps every other template argument of
/// either. One wish goes into one spelling, so a request and a task that use
/// different names for it cannot contradict each other in `chat`. False with a
/// message when one of the two is wrong in itself. `format` is the one of
/// `request`; tasks and `chat` are Chat bodies. The maker tells us whether
/// an off request can supersede a positive token limit.
[[nodiscard]] bool WriteMergedReasoningFields(
    const json::Value& request, const json::Value& task, json::Value* chat,
    std::vector<std::string>* notes, std::string* error,
    ReasoningFormat format = ReasoningFormat::kChat,
    const MakerProfile* maker = nullptr, bool may_recover = false);

/// The server's thinking flags as they were typed.
struct ReasoningFlags {
  std::string_view think{"auto"};
  std::string_view effort{"auto"};
  std::string_view preserve{"auto"};
  /// --reasoning-budget; -1 sets none.
  std::int64_t budget{-1};
  /// --reasoning-close-message or its variable; an empty one writes nothing.
  std::optional<std::string_view> close_message;
  /// --reasoning-open-message or its variable; an empty one writes nothing.
  std::optional<std::string_view> open_message;
  /// SUPERROC_REASONING_DECIDER, off or observe only.
  std::string_view decider;
  /// The JSON object of --chat-template-kwargs, or empty.
  std::string_view template_kwargs;
};

/// The defaults that the server's flags ask for, or nullopt with a message
/// that names the flag. The template arguments yield to a flag of their own
/// name, and a wrong value in them is ignored. `notes` receives one line for
/// each part that has no effect as typed.
[[nodiscard]] std::optional<ReasoningOptions> ResolveReasoningFlags(
    const ReasoningFlags& flags, std::vector<std::string>* notes,
    std::string* error);

}  // namespace superroc

#endif  // SUPERROC_CORE_REASONING_FIELDS_HPP_
