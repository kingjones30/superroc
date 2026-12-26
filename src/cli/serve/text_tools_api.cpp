#include "src/cli/serve/text_tools_api.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/json.hpp"

namespace superroc::server {

namespace {

// One request may not ask for more than this many ids back or in.
constexpr std::size_t kMaxTokens = 1U << 20;

HttpResponse Json(int status, const char* reason, const json::Value& body) {
  return {.status = status, .reason = reason, .body = body.dump()};
}

HttpResponse Fail(int status, const char* reason, std::string message,
                  const char* code) {
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] =
      status == 501 ? "not_implemented_error" : "invalid_request_error";
  error["code"] = code;
  json::Value body = json::Value::object();
  body["error"] = std::move(error);
  return Json(status, reason, body);
}

bool ParseBody(const HttpRequest& request, json::Value* body,
               HttpResponse* error) {
  try {
    *body = json::parse(request.body);
  } catch (const std::exception& exception) {
    *error = Fail(400, "Bad Request", exception.what(), "parse_error");
    return false;
  }
  if (!body->is_object()) {
    *error = Fail(400, "Bad Request", "request body must be a JSON object",
                  "invalid_body");
    return false;
  }
  return true;
}

// Whole, well-formed UTF-8 (no overlong forms, no surrogates).
bool IsUtf8(std::string_view text) {
  std::size_t i = 0;
  while (i < text.size()) {
    const auto lead = static_cast<unsigned char>(text[i]);
    std::size_t extra = 0;
    std::uint32_t point = 0;
    if (lead < 0x80) {
      ++i;
      continue;
    }
    if (lead >= 0xC2 && lead <= 0xDF) {
      extra = 1;
      point = lead & 0x1FU;
    } else if (lead >= 0xE0 && lead <= 0xEF) {
      extra = 2;
      point = lead & 0x0FU;
    } else if (lead >= 0xF0 && lead <= 0xF4) {
      extra = 3;
      point = lead & 0x07U;
    } else {
      return false;
    }
    if (i + extra >= text.size()) {
      return false;
    }
    for (std::size_t k = 1; k <= extra; ++k) {
      const auto next = static_cast<unsigned char>(text[i + k]);
      if ((next & 0xC0U) != 0x80U) {
        return false;
      }
      point = (point << 6U) | (next & 0x3FU);
    }
    if ((extra == 2 && point < 0x800U) || (extra == 3 && point < 0x10000U) ||
        point > 0x10FFFFU || (point >= 0xD800U && point <= 0xDFFFU)) {
      return false;
    }
    i += extra + 1;
  }
  return true;
}

}  // namespace

HttpResponse HandleTokenize(const HttpRequest& request,
                            TextGenerationBackend& backend) {
  json::Value body;
  HttpResponse error;
  if (!ParseBody(request, &body, &error)) {
    return error;
  }
  const json::Value* content = body.find("content");
  if (content == nullptr || !content->is_string()) {
    return Fail(400, "Bad Request", "'content' must be a string",
                "invalid_content");
  }
  for (const char* flag : {"add_special", "with_pieces"}) {
    if (const json::Value* value = body.find(flag);
        value != nullptr && !value->is_bool()) {
      return Fail(400, "Bad Request",
                  std::string("'") + flag + "' must be true or false",
                  "invalid_flag");
    }
  }
  const bool add_special = body.find("add_special") != nullptr &&
                           body.find("add_special")->as_bool();
  const bool with_pieces = body.find("with_pieces") != nullptr &&
                           body.find("with_pieces")->as_bool();
  const auto tokens = backend.tokenize(content->str(), add_special);
  if (!tokens) {
    return Fail(501, "Not Implemented",
                "this model's tokenizer is not available over HTTP",
                "tokenizer_unavailable");
  }
  json::Value list = json::Value::array();
  for (const std::uint32_t token : *tokens) {
    if (!with_pieces) {
      list.push_back(json::Value(static_cast<double>(token)));
      continue;
    }
    json::Value entry = json::Value::object();
    entry["id"] = static_cast<double>(token);
    const std::uint32_t one[1] = {token};
    const auto piece = backend.detokenize(one);
    if (piece && IsUtf8(*piece)) {
      entry["piece"] = *piece;
    } else {
      // Part of a character: its bytes, as the client has to join them.
      json::Value bytes = json::Value::array();
      for (const char byte : piece.value_or(std::string())) {
        bytes.push_back(
            json::Value(static_cast<double>(static_cast<unsigned char>(byte))));
      }
      entry["piece"] = std::move(bytes);
    }
    list.push_back(std::move(entry));
  }
  json::Value out = json::Value::object();
  out["tokens"] = std::move(list);
  return Json(200, "OK", out);
}

HttpResponse HandleDetokenize(const HttpRequest& request,
                              TextGenerationBackend& backend) {
  json::Value body;
  HttpResponse error;
  if (!ParseBody(request, &body, &error)) {
    return error;
  }
  const json::Value* list = body.find("tokens");
  if (list == nullptr || !list->is_array()) {
    return Fail(400, "Bad Request", "'tokens' must be a list of token ids",
                "invalid_tokens");
  }
  if (list->size() > kMaxTokens) {
    return Fail(400, "Bad Request", "too many tokens in one request",
                "too_many_tokens");
  }
  std::vector<std::uint32_t> tokens;
  tokens.reserve(list->size());
  for (const json::Value& item : list->items()) {
    const double value = item.is_number() ? item.as_double(-1.0) : -1.0;
    if (value < 0.0 || value > 4294967295.0 || std::floor(value) != value) {
      return Fail(400, "Bad Request",
                  "'tokens' must hold whole, non-negative token ids",
                  "invalid_tokens");
    }
    tokens.push_back(static_cast<std::uint32_t>(value));
  }
  if (!backend.tokenize("", false)) {
    return Fail(501, "Not Implemented",
                "this model's tokenizer is not available over HTTP",
                "tokenizer_unavailable");
  }
  const auto text = backend.detokenize(tokens);
  if (!text) {
    return Fail(400, "Bad Request",
                "a token id is outside this model's vocabulary",
                "token_out_of_range");
  }
  json::Value out = json::Value::object();
  out["content"] = *text;
  return Json(200, "OK", out);
}

}  // namespace superroc::server
