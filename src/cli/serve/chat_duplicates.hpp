#ifndef SUPERROC_SERVER_CHAT_DUPLICATES_HPP_
#define SUPERROC_SERVER_CHAT_DUPLICATES_HPP_

#include <string_view>

#include "src/cli/serve/http_server.hpp"

namespace superroc::server {

/// True when a chat request asks for more than one reply (`n` other than 1).
/// A body that does not parse answers false: the chat handler reports it.
bool WantsChatDuplicates(std::string_view body);

/// `n > 1` on POST /v1/chat/completions: n duplicates of one request,
/// generated at the same time over ONE read of the shared prompt. Every
/// message but the last is the shared context; each duplicate continues
/// from it with the last message, on its own seed (`seed + i` when the
/// request carries a seed; sampled text is not promised to repeat). The reply
/// is a normal chat completion with `choices[0..n-1]`; a stream carries one
/// choice index per duplicate, so a client can show them side by side as they
/// are written. Runs on the batch executor and under its limits (workers at
/// once, tokens per task and in total). Tools are refused here: an agent that
/// needs tools delegates through the `:team` model.
HttpResponse HandleChatDuplicates(const HttpRequest& request,
                                  TextGenerationBackend& backend,
                                  const SubagentOptions& options);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_CHAT_DUPLICATES_HPP_
