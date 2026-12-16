#ifndef SUPERROC_SERVER_SUBAGENT_API_HPP_
#define SUPERROC_SERVER_SUBAGENT_API_HPP_

#include "src/cli/serve/http_server.hpp"

namespace superroc::server {

/// Handles POST /v1/subagents: one opt-in request carrying a shared,
/// immutable message context plus a bounded set of independent named
/// tasks. Each task runs as an ordinary in-process buffered chat
/// completion (shared messages + the task prompt as a final user
/// message) through the same backend and scheduler as
/// /v1/chat/completions. No tools are declared, so a subagent can only
/// generate text: it gains no filesystem, shell or network access, and
/// no task can observe another task's prompt or output.
///
/// The route exists only when HttpServerOptions::subagents.enabled is
/// set (serve llm --enable-subagents); this handler additionally
/// answers 404 when called with disabled options.
HttpResponse HandleSubagents(const HttpRequest& request,
                             TextGenerationBackend& backend,
                             const SubagentOptions& options);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_SUBAGENT_API_HPP_
