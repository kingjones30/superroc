#ifndef SUPERROC_SERVER_OPENAI_CHAT_HPP_
#define SUPERROC_SERVER_OPENAI_CHAT_HPP_

#include "src/cli/serve/http_server.hpp"
#include "src/core/image.hpp"
#include "src/core/reasoning_fields.hpp"

namespace superroc::server {

/// Model-name policy for text requests. Off (default): a request whose
/// "model" differs from the served model ID gets 404 model_not_found. On
/// (`serve llm --accept-any-model-name`): any "model" string is accepted, as
/// llama-server does, for launchers that forward their own model names.
void SetAcceptAnyModelName(bool accept);
[[nodiscard]] bool AcceptAnyModelName();

/// Team mode (`MODEL:team`) needs the orchestrator limits. The HTTP server
/// registers its live subagent options once at startup; a null or disabled
/// value means `:team` models are unknown (404 model_not_found).
void SetTeamSubagentOptions(const SubagentOptions* options);
/// Forgets `options` when they are the registered ones (server shutdown).
void ClearTeamSubagentOptions(const SubagentOptions* options);
[[nodiscard]] bool TeamModelEnabled();

/// Handles the supported OpenAI Chat Completions subset. Streaming responses
/// consume scheduler-published token pieces from HttpResponse::streaming_body;
/// socket writes never own or execute model state.
HttpResponse HandleOpenAiChat(const HttpRequest& request,
                              TextGenerationBackend& backend);

/// A piece of a reply as it is written: of the thought, or of the text.
using TaskTextFn = std::function<void(std::string_view piece, bool reasoning)>;

/// One task of a larger request: a Chat Completions body in, its
/// `chat.completion` object or {"error": {message, type, code}} out. Never
/// throws. With `on_text` the pieces are reported while they are written; the
/// object is the same with and without it. The generation stops when
/// `request.is_cancelled` says so, and the task then answers with the error
/// code `cancelled`, whatever text came before.
json::Value RunTaskChat(const HttpRequest& request,
                        TextGenerationBackend& backend,
                        const TaskTextFn& on_text);

/// POST /apply-template: a Chat Completions body in, {"prompt"} out: the text
/// the model's template renders for its messages and tools, exactly as a
/// generation would prepare it. Nothing is generated.
HttpResponse HandleApplyTemplate(const HttpRequest& request,
                                 TextGenerationBackend& backend);

/// Request fields the Chat Completions endpoint accepts, mirroring
/// ParseRequest (plus the sampling fields ParseSamplingConfig reads). The
/// /props support list and the parser-acceptance test share it.
std::vector<std::string_view> ChatAcceptedFields();

/// Responses nests output schema under text.format and effort under reasoning.
/// `chat` arrives with the server's reasoning defaults.
/// Shared controls stay validated as in Chat Completions, but the Responses
/// adapter tolerates standard Responses fields with no native effect (hosted
/// tool types, include, reasoning.summary, text.verbosity) rather than reject
/// the whole request, because conforming Responses clients routinely send them.
std::optional<HttpResponse> ParseOpenAiResponseControls(const json::Value& body,
                                                        ChatRequest* chat);
bool ParseOpenAiResponseMessage(const json::Value& item,
                                tokenization::ChatMessage* message,
                                core::ImageReadBudget& budget,
                                std::string* error);
/// Logs what ReadReasoningFields noted about a request, once for each line.
void LogReasoningNotes(const std::vector<std::string>& notes);
/// Says in the log which fields of `body` look like a thinking setting and are
/// not read, once for each name.
void WarnUnreadReasoningFields(const json::Value& body);
/// Reads every thinking setting of `body`, and the other template arguments,
/// into `chat` and completes them with the server's `defaults`. Chat,
/// Messages and Responses all come through here.
std::optional<HttpResponse> ParseReasoningControls(
    const json::Value& body, ReasoningFormat format,
    const ReasoningOptions& defaults, ChatRequest* chat);

/// Messages tools and tool_choice, mapped onto the Chat tool declarations so
/// framing, schema constraints and replayed tool turns match Chat.
std::optional<HttpResponse> ParseAnthropicToolControls(const json::Value& body,
                                                       ChatRequest* chat);
/// One Messages image block (base64 or HTTPS URL source), appended to the
/// message at the current end of its text.
bool ParseAnthropicImage(const json::Value& block,
                         tokenization::ChatMessage* message,
                         core::ImageReadBudget& budget, std::string* error);
/// One Messages turn with tool_use or tool_result blocks. Each tool_result
/// becomes a tool message, with its images; text and images in the same user
/// turn follow as a user message.
bool ParseAnthropicToolMessage(const json::Value& item,
                               std::vector<tokenization::ChatMessage>* messages,
                               core::ImageReadBudget& budget,
                               std::string* error);
/// Responses text output uses the same reasoning/UTF-8 filter and scheduler
/// as Chat Completions, including streaming cancellation and cache retention.
HttpResponse CreateOpenAiResponse(const HttpRequest& request,
                                  TextGenerationBackend& backend,
                                  const ChatRequest& chat,
                                  std::size_t max_tokens,
                                  const sampling::SamplingConfig& sampling,
                                  bool stream);
/// Messages output through the same path: content blocks when buffered,
/// Anthropic SSE events when streamed.
HttpResponse CreateAnthropicMessage(const HttpRequest& request,
                                    TextGenerationBackend& backend,
                                    const ChatRequest& chat,
                                    std::size_t max_tokens,
                                    const sampling::SamplingConfig& sampling,
                                    bool stream);

/// Turns `chat` into what the lead of a `MODEL:team` request reads first: a
/// delegation of an earlier turn restored, the `delegate` tool added. An error
/// response when team mode cannot run it.
std::optional<HttpResponse> MakeTeamLead(const HttpRequest& request,
                                         ChatRequest* chat);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_OPENAI_CHAT_HPP_
