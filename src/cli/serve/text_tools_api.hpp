#ifndef SUPERROC_SERVER_TEXT_TOOLS_API_HPP_
#define SUPERROC_SERVER_TEXT_TOOLS_API_HPP_

#include "src/cli/serve/http_server.hpp"

namespace superroc::server {

/// The served model's tokenizer over HTTP. No generation, no GPU work.
///
///   POST /tokenize    {"content", "add_special"?, "with_pieces"?}
///                     -> {"tokens": [id, ...]} or
///                        {"tokens": [{"id", "piece"}, ...]} with pieces. A
///                        piece that is not whole UTF-8 is a list of bytes.
///   POST /detokenize  {"tokens": [id, ...]} -> {"content"}
HttpResponse HandleTokenize(const HttpRequest& request,
                            TextGenerationBackend& backend);
HttpResponse HandleDetokenize(const HttpRequest& request,
                              TextGenerationBackend& backend);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_TEXT_TOOLS_API_HPP_
