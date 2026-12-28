#ifndef SUPERROC_SERVER_ORCHESTRATION_HPP_
#define SUPERROC_SERVER_ORCHESTRATION_HPP_

// Bounded DAG executor for dependent text tasks. No HTTP, no transport, no
// threads beyond the call: Run schedules Plan.tasks over ChatFn with at most
// max_concurrency generations at once, the calling thread working as one of
// them. See docs/ORCHESTRATOR.md for the HTTP mapping.

#include <chrono>
#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"
#include "src/core/maker_profile.hpp"

namespace superroc::server::orchestration {

struct Task {
  std::string id;
  // Full chat request body (model, messages, sampling). Run sets
  // body["max_tokens"] from max_tokens and body["seed"] for best_of tries.
  json::Value body;
  std::vector<std::string> depends_on;
  std::size_t max_tokens{0};
  // 1..4. 1 means a single run. >1 runs n candidates then a judge run.
  int best_of{1};
  // Judge instruction appended after the candidates. Empty selects the
  // default ("Reply with only the number of the best candidate.").
  std::string judge;
  // False: braces in the messages are text, no result is put in.
  bool references{true};
  // Results are put only into what was written for this task: the messages from
  // `own_from` on, and its part of the system message `own_system`, which
  // starts at this byte, or at this entry of a list of parts. Everything else
  // belongs to the whole plan and stays as it is, whatever braces it holds.
  std::size_t own_from{0};
  std::size_t own_system{std::string::npos};
  std::size_t own_system_at{0};
};

// Token limit of the judge run of best_of. It runs with thinking off; the
// room above the one number is for families that write an empty thought first.
inline constexpr std::size_t kJudgeMaxTokens = 32;
// The judge of a model that always thinks: its thought ends early enough that
// the number fits behind it.
inline constexpr std::size_t kThinkingJudgeMaxTokens = 1024;
inline constexpr std::size_t kThinkingJudgeThought = 768;

// How the judge run of a model goes.
struct Judge {
  std::size_t max_tokens{kJudgeMaxTokens};
  // Tokens of its thought; 0 is thinking off.
  std::size_t thought{0};
  // The level of its thought; empty leaves it to the model.
  std::string effort;
};

// Thinking off, or the weakest level of a model without an off. `maker` is null
// for a model that has no row in the makers' table.
[[nodiscard]] Judge JudgeOf(const MakerProfile* maker);

// Completion-token limits for the tasks that name none (0 in `limits`): an
// equal part of what the others leave of `total`, `per_task` at most. runs[i]
// is the number of candidates of task i; more than one also costs a judge of
// `judge` tokens.
// False, with `limits` as it was, when the named limits do not fit or the parts
// would be too small for a reply.
bool ShareTokenBudget(std::size_t total, std::size_t per_task,
                      std::span<const int> runs,
                      std::vector<std::size_t>* limits,
                      std::size_t judge = kJudgeMaxTokens);

struct Plan {
  std::vector<Task> tasks;
  Judge judge;
  // Generations at once: single runs, best_of candidates and judges alike.
  std::size_t max_concurrency{4};
  // Aggregate completion-token cap, checked by the HTTP layer before Run.
  // The executor does not enforce it.
  std::size_t max_total_tokens{16384};
  // Time from Run start after which running tasks see cancelled() true and
  // unstarted tasks are marked cancelled with code "deadline_exceeded".
  // Non-positive means no deadline.
  std::chrono::milliseconds deadline{0};
};

struct Event {
  enum Kind {
    kTaskStarted,
    kTaskDelta,
    kTaskCompleted,
    kTaskFailed,
    kTaskSkipped,
    kTaskCancelled,
    kTaskReasoningDelta
  } kind;
  // Index into Plan.tasks.
  std::size_t task{0};
  // Completed/failed/skipped/cancelled: the result of the task, as in
  // Result.results[task]. Each task has one of these, sent when it ends and
  // before any task that waits for it starts. Started: {}. Deltas:
  // {"delta": "<content or reasoning piece>"}.
  json::Value data;
};

// Returns the chat.completion object for chat_body, or
// {"error": {"message", "type", "code"}}; code "cancelled" when the generation
// stopped because cancelled() became true. on_delta, when set, gets each piece
// of the thought and of the content. May throw; Run fails only that task.
using DeltaFn = std::function<void(std::string_view piece, bool reasoning)>;
using ChatFn = std::function<json::Value(
    const json::Value& chat_body, const DeltaFn& on_delta,
    const std::function<bool()>& cancelled)>;

struct Result {
  // One per Plan.tasks, in input order. Completed:
  // {id, status, [reasoning_content], content, finish_reason, usage,
  //  depends_on, started_ms, finished_ms, [best_of]}. Others:
  // {id, status, error, depends_on, started_ms, finished_ms}. A reply whose
  // limit was used up before its first word is failed with code "no_text" and
  // keeps content, reasoning_content, finish_reason and usage.
  // best_of: {n, chosen, judged}; judged is false when the first candidate with
  // a text was taken without a verdict of the judge.
  // started_ms/finished_ms are system-clock epoch milliseconds.
  std::vector<json::Value> results;
  // {prompt_tokens, completion_tokens, total_tokens,
  //  completion_tokens_details: {reasoning_tokens},
  //  orchestration: {wall_ms, task_ms_sum, max_parallel,
  //                  cached_prompt_tokens}}. Sums the tasks that have a
  //  usage, including their candidate and judge runs. max_parallel: the most
  //  generations that ran at once.
  json::Value usage;
  // {total, completed, failed, cancelled, skipped}.
  json::Value counts;
};

// usage.completion_tokens_details.reasoning_tokens; 0 when absent.
std::size_t ThinkingTokens(const json::Value& usage);
void SetThinkingTokens(json::Value* usage, std::size_t tokens);

// Runs the plan to completion. emit is called under one mutex, in order,
// never after Run returns. No detached threads. Never throws.
Result Run(const Plan& plan, const ChatFn& chat,
           const std::function<void(const Event&)>& emit,
           const std::function<bool()>& cancelled);

}  // namespace superroc::server::orchestration

#endif  // SUPERROC_SERVER_ORCHESTRATION_HPP_
