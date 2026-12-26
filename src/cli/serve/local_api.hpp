#ifndef SUPERROC_SERVER_LOCAL_API_HPP_
#define SUPERROC_SERVER_LOCAL_API_HPP_

#include "src/cli/serve/http_server.hpp"

namespace superroc::server {

/// The `/api/*` dialect many local-model clients speak: newline-delimited
/// JSON, `options` for sampling, tool-call arguments as objects, streaming
/// unless `stream` is false. Each route is a translation in front of the
/// chat pipeline, so templates, tools, reasoning, caching and scheduling are
/// the ones `/v1/chat/completions` uses.
///
///   GET  /api/version   {"version"}
///   GET  /api/tags      the served model
///   GET  /api/ps        the served model while it is loaded and ready
///   POST /api/show      context length and capabilities of the served model
///   POST /api/chat      messages (text, images, tool calls) -> message lines
///   POST /api/generate  prompt (+ system, images) -> response lines
HttpResponse HandleLocalApiVersion(const HttpRequest& request,
                                   TextGenerationBackend& backend);
HttpResponse HandleLocalApiTags(const HttpRequest& request,
                                TextGenerationBackend& backend);
HttpResponse HandleLocalApiPs(const HttpRequest& request,
                              TextGenerationBackend& backend);
HttpResponse HandleLocalApiShow(const HttpRequest& request,
                                TextGenerationBackend& backend);
HttpResponse HandleLocalApiChat(const HttpRequest& request,
                                TextGenerationBackend& backend);
HttpResponse HandleLocalApiGenerate(const HttpRequest& request,
                                    TextGenerationBackend& backend);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_LOCAL_API_HPP_
