#ifndef SUPERROC_SERVER_TEAM_HPP_
#define SUPERROC_SERVER_TEAM_HPP_

// Team mode (`MODEL:team`): one extra `delegate` tool on the lead request.
// Pure helpers, no HTTP. The lead loop in openai_chat.cpp owns transport.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/orchestration.hpp"
#include "src/cli/serve/text_generation_backend.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::server::team {

// Model suffix for team mode. Removes one trailing ":team".
bool StripTeamSuffix(std::string* model);

// The extra tool offered to the lead model only.
tokenization::ChatTool DelegateTool();

// One delegated subtask parsed from the `delegate` tool arguments.
struct TeamTask {
  std::string id;
  std::string prompt;
  std::vector<std::string> depends_on;
  enum class Context : std::uint8_t { kConversation, kNone };
  Context context{Context::kConversation};
  // Limit the model asked for, within the limit of one task (0 = none).
  std::size_t max_tokens{0};
  // The limit in force: that one, or a share of the total (> 0 on success).
  std::size_t effective_max_tokens{0};
};

// Parses the `delegate` tool arguments. Ids, cycles and unknown dependencies
// are checked as on POST /v1/orchestrations. A model writes these arguments and
// every error costs it a turn, so two things differ: `{{id}}` of another part
// adds the dependency by itself (braces that name no part are text), and token
// limits are cut or shared out instead of refused. Returns false with *error.
bool ParseDelegateArguments(const std::string& arguments_json,
                            const SubagentOptions& options,
                            std::vector<TeamTask>* out, std::string* error);

// Fit the server default to the output length of this lead or worker turn.
void SetTurnBudget(ChatRequest* request, std::size_t length);

// Builds the worker ChatRequest for one task. Context "conversation" copies
// the lead request (same messages, tools, tool_choice) plus one user message;
// context "none" sends only that message with no tools.
ChatRequest WorkerRequest(const ChatRequest& lead, const TeamTask& task);

// Compact results object for one tool result:
// {"results":[{"id","status","content"|"error","wants_tool"?}]}.
// A worker whose reply holds tool calls is not run; its calls surface as
// "wants_tool":[{"name","arguments"}] so the lead can call the tool itself.
std::string DelegateResult(const orchestration::Result& result);

// Marker framing the wants_tool payload a worker ChatFn embeds in its
// chat.completion content (orchestration::Run only carries content, so tool
// calls ride inside it and DelegateResult splits them back out).
inline constexpr std::string_view kWantsToolMarkerPrefix =
    "\n<!--team:wants_tool=";
inline constexpr std::string_view kWantsToolMarkerSuffix = "-->";

}  // namespace superroc::server::team

#endif  // SUPERROC_SERVER_TEAM_HPP_
