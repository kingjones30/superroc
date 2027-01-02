// How a thinking wish travels from a request body to the engine: one table of
// spellings, sent to every text endpoint of a running server, checked against
// the options the backend receives. The server's defaults come from the same
// flags an operator types.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/think_when_stuck.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning_fields.hpp"

namespace {

using superroc::ReasoningEffort;
using superroc::ReasoningFlags;
using superroc::ReasoningOptions;
using superroc::json::Value;
using superroc::server::ChatRequest;
using superroc::server::TextGenerationBackend;

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (condition)
    return;
  ++failures;
  std::cerr << "FAILED: " << message << "\n";
}

class CaptureBackend final : public TextGenerationBackend {
public:
  [[nodiscard]] std::string model_id() const override { return "test"; }
  [[nodiscard]] bool ready() const override { return true; }
  [[nodiscard]] std::uint32_t max_context() const override { return 65536; }
  [[nodiscard]] ReasoningOptions reasoning_defaults() const override {
    return defaults;
  }
  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  [[nodiscard]] std::optional<std::size_t> count_chat_tokens(
      const ChatRequest& request) const override {
    const std::lock_guard lock(mutex_);
    seen_.push_back(request.reasoning);
    return 1;
  }
  Result complete(std::string_view, std::size_t,
                  const superroc::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback& on_token,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    return Reply(on_token);
  }
  Result chat(const ChatRequest& request, std::size_t,
              const superroc::sampling::SamplingConfig&,
              const CancellationCheck&,
              const TokenCallback& on_token) override {
    {
      const std::lock_guard lock(mutex_);
      seen_.push_back(request.reasoning);
      messages_ = request.messages;
    }
    return Reply(on_token);
  }
  // The options of every generation since the last call.
  std::vector<ReasoningOptions> Take() {
    const std::lock_guard lock(mutex_);
    return std::exchange(seen_, {});
  }
  ReasoningOptions defaults;

private:
  static Result Reply(const TokenCallback& on_token) {
    Result result;
    result.text = "ok";
    result.tokens = {1};
    result.prompt_tokens = 1;
    result.completion_tokens = 1;
    result.finish_reason = FinishReason::kStop;
    if (on_token)
      (void)on_token(result.text);
    return result;
  }
  mutable std::mutex mutex_;
  mutable std::vector<ReasoningOptions> seen_;
  std::vector<superroc::tokenization::ChatMessage> messages_;
};

struct Reply {
  int status{0};
  std::string body;
  std::string headers;
};

class Server {
public:
  Server()
      : backend(std::make_shared<CaptureBackend>()),
        http_("127.0.0.1", 0, backend) {
    std::string error;
    if (!http_.start(&error)) {
      std::cerr << "server start: " << error << "\n";
      std::exit(1);
    }
    worker_ = std::jthread([this] { http_.run(); });
  }
  ~Server() {
    http_.stop();
    worker_.join();
  }
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;
  Server(Server&&) = delete;
  Server& operator=(Server&&) = delete;

  Reply Post(std::string_view path, const std::string& body) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<std::uint16_t>(http_.port()));
    (void)::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
    const timeval timeout{5, 0};
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&address),
                  sizeof(address)) != 0) {
      ::close(fd);
      return {};
    }
    const std::string request =
        "POST " + std::string(path) +
        " HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) +
        "\r\n\r\n" + body;
    (void)::send(fd, request.data(), request.size(), MSG_NOSIGNAL);
    std::string response;
    char buffer[4096];
    for (;;) {
      const auto count = ::read(fd, buffer, sizeof(buffer));
      if (count <= 0)
        break;
      response.append(buffer, static_cast<std::size_t>(count));
    }
    ::close(fd);
    const auto end = response.find("\r\n\r\n");
    if (end == std::string::npos || response.size() < 12)
      return {};
    return {.status = std::atoi(response.substr(9, 3).c_str()),
            .body = response.substr(end + 4),
            .headers = response.substr(0, end)};
  }

  std::shared_ptr<CaptureBackend> backend;

private:
  superroc::server::HttpServer http_;
  std::jthread worker_;
};

enum Endpoint : unsigned {
  kChat = 1U << 0U,
  kMessages = 1U << 1U,
  kResponses = 1U << 2U,
  kCountTokens = 1U << 3U,
  // These build chat requests of their own from what they receive.
  kTwoReplies = 1U << 4U,
  kSubagents = 1U << 5U,
  kOrchestrations = 1U << 6U,
  kAll = (1U << 7U) - 1U,
};

struct Route {
  Endpoint endpoint;
  std::string_view path;
  std::string_view base;
  // Generations that one request starts.
  std::size_t generations{1};
};

constexpr Route kRoutes[] = {
    {kChat, "/v1/chat/completions",
     R"("model":"test","messages":[{"role":"user","content":"hi"}])"},
    {kMessages, "/v1/messages",
     R"("model":"test","max_tokens":64,"messages":[{"role":"user","content":"hi"}])"},
    {kResponses, "/v1/responses", R"("model":"test","input":"hi")"},
    {kCountTokens, "/v1/messages/count_tokens",
     R"("model":"test","messages":[{"role":"user","content":"hi"}])"},
    {kTwoReplies, "/v1/chat/completions",
     R"("model":"test","n":2,"max_tokens":64,"messages":[{"role":"user","content":"hi"}])",
     2},
    {kSubagents, "/v1/subagents",
     R"("model":"test","tasks":[{"id":"a","prompt":"hi","max_tokens":64}])"},
    {kOrchestrations, "/v1/orchestrations",
     R"("model":"test","tasks":[{"id":"a","prompt":"hi","max_tokens":64}])"},
};

std::string Show(const ReasoningOptions& options) {
  std::string out = options.enabled.has_value()
                        ? (*options.enabled ? "on" : "off")
                        : "default";
  if (options.effort.has_value())
    out += " effort=" +
           std::string(superroc::ReasoningEffortName(*options.effort));
  if (options.reasoning_strength.has_value())
    out += " strength=" + *options.reasoning_strength;
  if (options.budget_tokens.has_value())
    out += " budget=" + std::to_string(*options.budget_tokens);
  if (options.close_message.has_value())
    out += " message='" + *options.close_message + "'";
  if (options.open_message.has_value())
    out += " opening='" + *options.open_message + "'";
  if (options.decider)
    out += " decider=" +
           std::string(superroc::ReasoningDeciderName(*options.decider));
  if (options.preserve_thinking.has_value())
    out += *options.preserve_thinking ? " preserve" : " drop";
  return out;
}

struct Accepted {
  std::string_view label;
  unsigned endpoints;
  ReasoningFlags server;
  // Members added to the request, or "" for a request without a wish.
  std::string fields;
  // As Show() writes it.
  std::string_view expected;
  // The request itself asked for thinking.
  std::optional<bool> asked{};
};

struct Refused {
  std::string_view label;
  unsigned endpoints;
  std::string fields;
  // Every one of these stands in the error message.
  std::vector<std::string_view> named;
};

std::string Body(const Route& route, const std::string& fields) {
  return "{" + std::string(route.base) + (fields.empty() ? "" : ",") + fields +
         "}";
}

ReasoningOptions Resolve(const ReasoningFlags& flags,
                         const std::string& label) {
  std::string error;
  std::vector<std::string> notes;
  const auto options = superroc::ResolveReasoningFlags(flags, &notes, &error);
  Check(options.has_value(), label + ": the server starts: " + error);
  return options.value_or(ReasoningOptions{});
}

void RunAccepted(Server& server, const std::vector<Accepted>& cases) {
  for (const auto& test : cases) {
    server.backend->defaults = Resolve(test.server, std::string(test.label));
    for (const auto& route : kRoutes) {
      if ((test.endpoints & route.endpoint) == 0)
        continue;
      const std::string where =
          std::string(test.label) + " on " + std::string(route.path);
      (void)server.backend->Take();
      const Reply reply = server.Post(route.path, Body(route, test.fields));
      const auto seen = server.backend->Take();
      if (reply.status != 200 || seen.size() != route.generations) {
        Check(false, where + ": status " + std::to_string(reply.status) + " " +
                         reply.body);
        continue;
      }
      for (const auto& options : seen) {
        Check(Show(options) == test.expected,
              where + ": got '" + Show(options) + "', expected '" +
                  std::string(test.expected) + "'");
        if (test.asked.has_value())
          Check((options.source == superroc::ReasoningSource::kRequest &&
                 options.asked != "off") == *test.asked,
                where + ": asked for thinking by name: " + options.asked);
      }
    }
  }
}

void RunRefused(Server& server, const std::vector<Refused>& cases) {
  server.backend->defaults = {};
  for (const auto& test : cases) {
    for (const auto& route : kRoutes) {
      if ((test.endpoints & route.endpoint) == 0)
        continue;
      const std::string where =
          std::string(test.label) + " on " + std::string(route.path);
      const Reply reply = server.Post(route.path, Body(route, test.fields));
      Check(reply.status == 400,
            where + ": status " + std::to_string(reply.status));
      for (const auto name : test.named)
        Check(reply.body.find(name) != std::string::npos,
              where + ": the error names " + std::string(name) + ": " +
                  reply.body.substr(0, 200));
    }
  }
}

// A template argument as a request or the server's flag sends it.
std::string Kwargs(std::string_view members) {
  return R"("chat_template_kwargs":{)" + std::string(members) + "}";
}

void TestRequests() {
  Server server;
  constexpr unsigned kOther = kAll & ~kMessages & ~kCountTokens;
  constexpr unsigned kMessagesBoth = kMessages | kCountTokens;
  constexpr unsigned kChats = kOther & ~kResponses;
  const ReasoningFlags plain{};
  const ReasoningFlags off{.think = "off"};
  const ReasoningFlags on{.think = "on"};
  const ReasoningFlags strength{.template_kwargs =
                                    R"({"reasoning_strength":"high"})"};
  const ReasoningFlags strength_off{.template_kwargs =
                                        R"({"reasoning_strength":"none"})"};
  const ReasoningFlags off_strength{
      .think = "off", .template_kwargs = R"({"reasoning_strength":"high"})"};
  const ReasoningFlags low{.effort = "low"};
  const ReasoningFlags limited{.budget = 50};
  const ReasoningFlags words{.close_message = "Stop."};

  RunAccepted(
      server,
      {
          // No wish: the model's own default, or the server's.
          {"no wish", kAll, plain, "", "default", false},
          {"no wish, null fields", kAll, plain,
           R"("thinking":null,"reasoning_effort":null,"reasoning":null,"enable_thinking":null,"think":null,"thinking_budget":null,"reasoning_budget_tokens":null,"chat_template_kwargs":null)",
           "default", false},
          {"no wish, server off", kAll, off, "", "off"},
          {"no wish, server strength", kAll, strength, "",
           "default strength=high"},
          {"no wish, server strength none", kAll, strength_off, "", "off"},
          {"no wish, server off with a strength", kAll, off_strength, "",
           "off"},
          {"no wish, server effort", kAll, low, "", "on effort=low", false},
          {"no wish, --think on with an effort",
           kAll,
           {.think = "on", .effort = "low"},
           "",
           "on effort=low",
           false},
          {"no wish, server limit", kAll, limited, "", "default budget=50"},
          {"adaptive keeps the server's off", kAll, off,
           R"("thinking":{"type":"adaptive"})", "off"},

          // On.
          {"thinking enabled", kAll, off, R"("thinking":{"type":"enabled"})",
           "on", true},
          {"thinking true", kOther, off, R"("thinking":true)", "on", true},
          {"enable_thinking true", kAll, off, R"("enable_thinking":true)", "on",
           true},
          {"think true", kAll, off, R"("think":true)", "on", true},
          {"reasoning.enabled true", kAll, off,
           R"("reasoning":{"enabled":true})", "on", true},
          {"kwargs enable_thinking true", kAll, off,
           Kwargs(R"("enable_thinking":true)"), "on", true},
          {"kwargs thinking true", kAll, off, Kwargs(R"("thinking":true)"),
           "on", true},
          {"kwargs thinking_mode", kAll, off,
           Kwargs(R"("thinking_mode":"thinking")"), "on", true},
          {"kwargs thinking_option", kAll, off,
           Kwargs(R"("thinking_option":"on")"), "on", true},

          // Off.
          {"thinking disabled", kAll, on, R"("thinking":{"type":"disabled"})",
           "off"},
          {"thinking false", kOther, on, R"("thinking":false)", "off"},
          {"enable_thinking false", kAll, on, R"("enable_thinking":false)",
           "off"},
          {"think false", kAll, on, R"("think":false)", "off"},
          {"think none", kAll, on, R"("think":"none")", "off"},
          {"reasoning_effort none", kAll, on, R"("reasoning_effort":"none")",
           "off"},
          {"reasoning.effort none", kAll, on,
           R"("reasoning":{"effort":"none"})", "off"},
          {"reasoning.enabled false", kAll, on,
           R"("reasoning":{"enabled":false})", "off"},
          {"kwargs enable_thinking false", kAll, on,
           Kwargs(R"("enable_thinking":false)"), "off"},
          {"kwargs thinking false", kAll, on, Kwargs(R"("thinking":false)"),
           "off"},
          {"kwargs thinking_option off", kAll, on,
           Kwargs(R"("thinking_option":"off")"), "off"},
          {"kwargs strength none", kAll, on,
           Kwargs(R"("reasoning_strength":"none")"), "off"},
          {"kwargs strength off", kAll, on,
           Kwargs(R"("reasoning_strength":"off")"), "off"},
          {"kwargs strength zero", kAll, on,
           Kwargs(R"("reasoning_strength":"0.0")"), "off"},
          {"off beats the request's own template level", kAll, plain,
           Kwargs(R"("enable_thinking":false,"reasoning_strength":"high")"),
           "off"},
          {"off beats the request's own template effort", kAll, plain,
           Kwargs(R"("enable_thinking":false,"reasoning_effort":"low")"),
           "off"},

          // A level.
          {"reasoning_effort", kAll, off, R"("reasoning_effort":"low")",
           "on effort=low", true},
          {"reasoning.effort", kAll, off, R"("reasoning":{"effort":"xhigh"})",
           "on effort=xhigh", true},
          {"reasoning with a summary", kAll, off,
           R"("reasoning":{"effort":"high","summary":"auto"})",
           "on effort=high"},
          {"think with a level", kAll, off, R"("think":"medium")",
           "on effort=medium", true},
          {"kwargs reasoning_effort", kAll, off,
           Kwargs(R"("reasoning_effort":"high")"), "on effort=high", true},
          {"kwargs strength", kAll, off,
           Kwargs(R"("reasoning_strength":"low")"), "on strength=low", true},
          {"the same level twice", kAll, off,
           R"("reasoning_effort":"high",)" +
               Kwargs(R"("enable_thinking":true,"reasoning_effort":"high")"),
           "on effort=high"},
          {"output_config names a level only", kMessagesBoth, off,
           R"("output_config":{"effort":"low"})", "off effort=low"},
          {"output_config is asked for", kMessagesBoth, plain,
           R"("output_config":{"effort":"low"})", "default effort=low", true},

          // The request against the server's defaults.
          {"off beats a server strength", kAll, strength,
           R"("thinking":{"type":"disabled"})", "off"},
          {"none beats a server strength", kAll, strength,
           R"("reasoning":{"effort":"none"})", "off"},
          {"on beats a server strength of none", kAll, strength_off,
           R"("thinking":{"type":"enabled"})", "on", true},
          {"an effort beats a server strength", kAll, strength,
           R"("reasoning":{"effort":"low"})", "on effort=low"},
          {"an effort beats a server strength of none", kAll, strength_off,
           R"("reasoning_effort":"high")", "on effort=high"},
          {"on keeps the level the server named", kAll, off_strength,
           R"("enable_thinking":true)", "on strength=high"},
          {"on keeps the server's effort", kAll, low,
           R"("enable_thinking":true)", "on effort=low", true},
          {"a request strength beats a server effort", kAll, low,
           Kwargs(R"("reasoning_strength":"high")"),
           "on effort=low strength=high"},
          {"preserve_thinking",
           kAll,
           {.preserve = "on"},
           Kwargs(R"("preserve_thinking":false)"),
           "default drop"},

          // The limit.
          {"thinking.budget_tokens", kAll, plain,
           R"("thinking":{"type":"enabled","budget_tokens":64})",
           "on budget=64"},
          {"thinking.budget_tokens 0", kOther, plain,
           R"("thinking":{"type":"enabled","budget_tokens":0})", "off"},
          {"thinking.budget_tokens -1", kOther, limited,
           R"("thinking":{"type":"enabled","budget_tokens":-1})",
           "on budget=50"},
          {"reasoning_budget_tokens", kAll, limited,
           R"("reasoning_budget_tokens":7)", "default budget=7"},
          {"reasoning_budget_tokens 0", kAll, limited,
           R"("reasoning_budget_tokens":0)", "off budget=50"},
          {"reasoning_budget_message", kAll, words,
           R"("reasoning_budget_message":"Done.")", "default message='Done.'"},
          {"decider observation", kAll, plain,
           R"("reasoning_decider":"observe")", "default decider=observe"},
          {"decider close", kAll, plain, R"("reasoning_decider":"close")",
           "default decider=close"},
          {"decider loops", kAll, plain, R"("reasoning_decider":"loops")",
           "default decider=loops"},
          {"decider off overrides server",
           kAll,
           {.decider = "observe"},
           R"("reasoning_decider":"off")",
           "default decider=off"},
          {"an empty message is a wish for none", kAll, words,
           R"("reasoning_budget_message":"")", "default message=''"},
          {"the server's message", kAll, words,
           R"("reasoning_budget_message":null)", "default message='Stop.'"},
          {"thinking_budget_tokens", kAll, plain,
           R"("thinking_budget_tokens":7)", "default budget=7"},
          {"thinking_budget", kAll, plain,
           R"("enable_thinking":true,"thinking_budget":64)", "on budget=64"},
          {"thinking_token_budget", kAll, plain,
           R"("thinking_token_budget":64)", "default budget=64"},
          {"kwargs thinking_budget", kAll, plain,
           Kwargs(R"("thinking_budget":64)"), "default budget=64"},
          {"reasoning.max_tokens is a wish to think", kAll, off,
           R"("reasoning":{"max_tokens":64})", "on budget=64", true},
          {"reasoning.max_tokens 0", kAll, off,
           R"("reasoning":{"max_tokens":0})", "off"},
          {"a limit larger than max_tokens is passed on", kChat, plain,
           R"("max_tokens":8,"reasoning_budget_tokens":4096)",
           "default budget=4096"},

          // Fields that contradict each other. Off wins over everything.
          {"two switches", kAll, plain,
           R"("thinking":{"type":"enabled"},"enable_thinking":false)", "off"},
          {"the other two switches", kAll, plain,
           R"("thinking":{"type":"disabled"},"enable_thinking":true)", "off"},
          {"an effort against a switch", kAll, on,
           R"("reasoning_effort":"high",)" +
               Kwargs(R"("enable_thinking":false)"),
           "off"},
          {"none against a switch", kAll, plain,
           R"("reasoning_effort":"none","reasoning":{"enabled":true})", "off"},
          {"a strength of none against an effort", kAll, plain,
           R"("reasoning_effort":"high",)" +
               Kwargs(R"("reasoning_strength":"none")"),
           "off"},
          {"off with a limit", kAll, plain,
           R"("thinking":{"type":"disabled"},"reasoning_budget_tokens":8)",
           "off"},
          {"off with a limit that would turn thinking on", kAll, plain,
           R"("think":false,"reasoning":{"max_tokens":64})", "off"},
          // Else the endpoint's own field, then the order of the table.
          {"two levels on Chat", kChats, plain,
           R"("reasoning":{"effort":"low"},"reasoning_effort":"high")",
           "on effort=high"},
          {"two levels on Responses", kResponses, plain,
           R"("reasoning":{"effort":"low"},"reasoning_effort":"high")",
           "on effort=low"},
          {"two levels on Messages", kMessagesBoth, plain,
           R"("output_config":{"effort":"low"},"reasoning_effort":"high")",
           "on effort=low"},
          {"two limits", kOther, plain,
           R"("thinking":{"type":"enabled","budget_tokens":64},"reasoning_budget_tokens":8)",
           "on budget=8"},
          {"two limits on Messages", kMessagesBoth, plain,
           R"("thinking":{"type":"enabled","budget_tokens":64},"reasoning_budget_tokens":8)",
           "on budget=64"},

          // A wrong value in a spelling that no one read before says nothing.
          {"enable_thinking text", kAll, off, R"("enable_thinking":"yes")",
           "off", false},
          {"think word", kAll, plain, R"("think":"loudly")", "default", false},
          {"think number", kAll, plain, R"("think":5)", "default", false},
          {"thinking_budget text", kAll, limited, R"("thinking_budget":"x")",
           "default budget=50"},
          {"a limit below -1 in a spelling that was not read", kAll, limited,
           R"("thinking_budget":-2,"thinking_token_budget":-5)",
           "default budget=50"},
          {"kwargs thinking_budget below -1", kAll, plain,
           Kwargs(R"("thinking_budget":-5)"), "default", false},
          {"reasoning.max_tokens below -1 on Chat", kChats, plain,
           R"("reasoning":{"max_tokens":-5})", "default", false},
          {"reasoning_budget_tokens below -1 on Messages", kMessagesBoth, plain,
           R"("reasoning_budget_tokens":-5)", "default", false},
          {"thinking_token_budget fraction", kAll, plain,
           R"("thinking_token_budget":1.5)", "default", false},
          {"kwargs thinking_option word", kAll, plain,
           Kwargs(R"("thinking_option":"loud","thinking":7)"), "default",
           false},
          {"kwargs thinking_budget text", kAll, plain,
           Kwargs(R"("thinking_budget":"x")"), "default", false},
          {"thinking.budget_tokens text", kOther, plain,
           R"("thinking":{"type":"enabled","budget_tokens":"x"})", "on"},
          {"reasoning on Chat", kChats, plain,
           R"("reasoning":{"effort":"bogus","enabled":"yes","max_tokens":"x"})",
           "default", false},
          {"reasoning.max_tokens fraction on Chat", kChats, plain,
           R"("reasoning":{"max_tokens":1.5})", "default", false},
          {"reasoning text on Chat", kChats, plain, R"("reasoning":"high")",
           "default", false},
      });

  RunRefused(server,
             {
                 {"thinking.type",
                  kAll,
                  R"("thinking":{"type":"sometimes"})",
                  {"thinking.type"}},
                 {"thinking.budget_tokens below -1",
                  kAll,
                  R"("thinking":{"type":"enabled","budget_tokens":-5})",
                  {"thinking.budget_tokens"}},
                 {"thinking.budget_tokens text on Messages",
                  kMessagesBoth,
                  R"("thinking":{"type":"enabled","budget_tokens":"x"})",
                  {"thinking.budget_tokens"}},
                 {"reasoning_budget_tokens text",
                  kOther,
                  R"("reasoning_budget_tokens":"x")",
                  {"reasoning_budget_tokens"}},
                 {"reasoning_budget_message number",
                  kAll,
                  R"("reasoning_budget_message":7)",
                  {"reasoning_budget_message"}},
                 {"invalid decider",
                  kAll,
                  R"("reasoning_decider":true)",
                  {"reasoning_decider"}},
                 {"reasoning.enabled text",
                  kResponses | kMessagesBoth,
                  R"("reasoning":{"enabled":"yes"})",
                  {"reasoning.enabled"}},
                 {"reasoning_effort word",
                  kAll,
                  R"("reasoning_effort":"bogus")",
                  {"reasoning_effort must be none, minimal"}},
                 {"reasoning.effort word",
                  kResponses | kMessagesBoth,
                  R"("reasoning":{"effort":"bogus"})",
                  {"reasoning.effort must be none, minimal"}},
                 {"kwargs enable_thinking text",
                  kAll,
                  Kwargs(R"("enable_thinking":"no")"),
                  {"chat_template_kwargs.enable_thinking"}},
                 {"kwargs thinking_mode word",
                  kAll,
                  Kwargs(R"("thinking_mode":"loud")"),
                  {"chat_template_kwargs.thinking_mode"}},
                 {"kwargs",
                  kAll,
                  R"("chat_template_kwargs":[])",
                  {"chat_template_kwargs"}},
             });

  // Raw completions have no template, so a switch has nothing to act on. The
  // fields that were refused stay refused; the others are read by no one and
  // are only reported in the log, because clients send them to every endpoint.
  server.backend->defaults = {};
  for (const std::string_view path : {"/v1/completions", "/completion"}) {
    const auto post = [&](const std::string& fields) {
      return server.Post(path,
                         R"({"model":"test","prompt":"hi",)" + fields + "}");
    };
    for (const std::string fields :
         {R"("reasoning_effort":"high")", R"("thinking":{"type":"enabled"})",
          R"("reasoning":{"effort":"none"})",
          R"("chat_template_kwargs":{"enable_thinking":false})"}) {
      Check(post(fields).status == 400,
            std::string(path) + " refuses " + fields);
    }
    for (const std::string fields :
         {R"("reasoning_effort":null,"thinking":null)",
          R"("reasoning_budget_tokens":64)", R"("think":false)",
          R"("enable_thinking":false)"}) {
      const auto reply = post(fields);
      Check(reply.status == 200,
            std::string(path) + " answers " + fields + ": " + reply.body);
    }
  }
}

// A task's wish wins over the request's, whatever names the two use.
void TestTasks() {
  Server server;
  struct Case {
    std::string_view label;
    std::string request;
    std::string task;
    std::string_view expected;
  };
  for (
      const auto& test : std::vector<Case>{
          {"the request alone", R"("reasoning_effort":"low")", "",
           "on effort=low"},
          {"the task alone", "", R"("thinking":{"type":"disabled"})", "off"},
          {"task on, request off", R"("reasoning_effort":"none")",
           Kwargs(R"("enable_thinking":true)"), "on"},
          {"task off, request effort", R"("reasoning_effort":"high")",
           R"("thinking":{"type":"disabled"})", "off"},
          {"task effort, request off", Kwargs(R"("enable_thinking":false)"),
           R"("reasoning_effort":"high")", "on effort=high"},
          {"task effort, request strength",
           Kwargs(R"("reasoning_strength":"high")"),
           R"("reasoning_effort":"low")", "on effort=low"},
          {"another template argument keeps the request's off",
           Kwargs(R"("enable_thinking":false)"),
           Kwargs(R"("preserve_thinking":true)"), "off preserve"},
          {"task limit", R"("reasoning_budget_tokens":64)",
           R"("thinking":{"type":"enabled","budget_tokens":8})", "on budget=8"},
          {"task resets parent limit", R"("thinking_budget":64)",
           R"("enable_thinking":true,"reasoning_budget_tokens":-1)", "on"},
          {"null inherits parent limit", R"("thinking_budget":64)",
           R"("enable_thinking":true,"reasoning_budget_tokens":null)",
           "on budget=64"},
          {"first task limit wins", R"("thinking_budget":64)",
           R"("enable_thinking":true,"reasoning_budget_tokens":0,"thinking_budget":-1)",
           "off"},
          {"request limit", R"("thinking_budget":64)",
           R"("enable_thinking":true)", "on budget=64"},
      }) {
    (void)server.backend->Take();
    const Reply reply =
        server.Post("/v1/orchestrations",
                    R"({"model":"test",)" + test.request +
                        (test.request.empty() ? "" : ",") +
                        R"("tasks":[{"id":"a","prompt":"hi","max_tokens":64)" +
                        (test.task.empty() ? "" : ",") + test.task + "}]}");
    const auto seen = server.backend->Take();
    const std::string got =
        seen.size() == 1 ? Show(seen[0])
                         : std::to_string(reply.status) + " " + reply.body;
    Check(got == test.expected, "task, " + std::string(test.label) + ": got '" +
                                    got + "', expected '" +
                                    std::string(test.expected) + "'");
  }
  // Both sides are checked before anything runs.
  const Reply refused =
      server.Post("/v1/orchestrations",
                  R"({"model":"test","tasks":[{"id":"a","prompt":"hi"},
          {"id":"b","prompt":"hi","reasoning_effort":"loud"}]})");
  Check(refused.status == 400 &&
            refused.body.find("task 'b'") != std::string::npos &&
            refused.body.find("reasoning_effort") != std::string::npos &&
            server.backend->Take().empty(),
        "a wrong value in one task names the task and starts nothing: " +
            refused.body);
}

void TestFlags() {
  const auto resolve = [](const ReasoningFlags& flags,
                          std::vector<std::string>* notes = nullptr) {
    std::string error;
    std::vector<std::string> ignored;
    const auto options = superroc::ResolveReasoningFlags(
        flags, notes == nullptr ? &ignored : notes, &error);
    return options.has_value() ? Show(*options) : "error: " + error;
  };
  struct Case {
    ReasoningFlags flags;
    std::string_view expected;
  };
  for (
      const auto& [flags, expected] : std::vector<Case>{
          {{}, "default"},
          {{.think = "on"}, "on"},
          {{.think = "off"}, "off"},
          {{.effort = "low"}, "on effort=low"},
          {{.preserve = "off"}, "default drop"},
          {{.budget = 0}, "off"},
          {{.close_message = ""}, "default message=''"},
          {{.open_message = "In short:"}, "default opening='In short:'"},
          {{.open_message = ""}, "default"},
          {{.decider = "observe"}, "default decider=observe"},
          {{.template_kwargs = R"({"enable_thinking":false})"}, "off"},
          {{.template_kwargs = R"({"enable_thinking":true})"}, "on"},
          {{.template_kwargs = R"({"thinking":false})"}, "off"},
          {{.template_kwargs = R"({"reasoning_effort":"low"})"},
           "on effort=low"},
          {{.template_kwargs = R"({"reasoning_effort":"none"})"}, "off"},
          {{.template_kwargs =
                R"({"enable_thinking":true,"preserve_thinking":true})"},
           "on preserve"},
          {{.template_kwargs = R"({"reasoning_strength":"0.4"})"},
           "default strength=0.4"},
          {{.template_kwargs = R"({"reasoning_strength":"off"})"}, "off"},
          {{.template_kwargs = R"({"thinking_budget":32})"},
           "default budget=32"},
          {{.think = "off", .template_kwargs = R"({"enable_thinking":false})"},
           "off"},
          {{.think = "off",
            .template_kwargs = R"({"reasoning_strength":"high"})"},
           "off strength=high"},
          {{.think = "off", .template_kwargs = R"({"reasoning_effort":"low"})"},
           "off effort=low"},
          // A flag of its own counts where the template arguments say
          // something else.
          {{.think = "on", .template_kwargs = R"({"enable_thinking":false})"},
           "on"},
          {{.think = "off", .template_kwargs = R"({"enable_thinking":true})"},
           "off"},
          {{.think = "on",
            .template_kwargs = R"({"reasoning_strength":"none"})"},
           "on"},
          {{.effort = "low",
            .template_kwargs =
                R"({"reasoning_effort":"high","enable_thinking":false})"},
           "on effort=low"},
          {{.preserve = "on",
            .template_kwargs = R"({"preserve_thinking":false})"},
           "default preserve"},
          {{.budget = 8, .template_kwargs = R"({"thinking_budget":9})"},
           "default budget=8"},
          // A start line that worked still starts.
          {{.template_kwargs =
                R"({"enable_thinking":"no","reasoning_strength":7,"thinking_budget":-5,"reasoning_effort":"loud","preserve_thinking":1})"},
           "default"},
      }) {
    const auto got = resolve(flags);
    Check(got == expected,
          "flags --think " + std::string(flags.think) + " --reasoning-effort " +
              std::string(flags.effort) + " kwargs " +
              std::string(flags.template_kwargs) + ": got '" + got +
              "', expected '" + std::string(expected) + "'");
  }
  // What stopped the start before stops it still.
  for (const auto& [flags, named] : std::vector<Case>{
           {{.think = "maybe"}, "--think must be"},
           {{.effort = "huge"}, "--reasoning-effort must be"},
           {{.think = "off", .effort = "low"},
            "--reasoning-effort cannot be set while --think is off"},
           {{.preserve = "x"}, "--preserve-thinking must be"},
           {{.budget = -2}, "--reasoning-budget must be"},
           {{.decider = "close"}, "SUPERROC_REASONING_DECIDER must be"},
           {{.decider = "loops"}, "SUPERROC_REASONING_DECIDER must be"},
           {{.template_kwargs = "{"}, "--chat-template-kwargs: "},
           {{.template_kwargs = "[]"},
            "--chat-template-kwargs must be a JSON object"},
       }) {
    const auto got = resolve(flags);
    Check(got.starts_with("error: ") && got.find(named) != std::string::npos,
          "start stops with '" + std::string(named) + "': got '" + got + "'");
  }
  // A key that nothing reads is said, not dropped.
  std::vector<std::string> notes;
  (void)resolve(
      {.template_kwargs = R"({"enable_thinking":true,"enable_thinkin":false})"},
      &notes);
  Check(notes.size() == 1 &&
            notes[0].find("enable_thinkin ") != std::string::npos,
        "an unknown template argument is reported at start");
  notes.clear();
  (void)resolve(
      {.think = "off", .template_kwargs = R"({"reasoning_strength":"high"})"},
      &notes);
  Check(notes.size() == 1, "a level beside --think off is explained at start");
  notes.clear();
  (void)resolve(
      {.think = "on", .template_kwargs = R"({"enable_thinking":false})"},
      &notes);
  Check(
      notes.size() == 1 && notes[0].find("--think counts") != std::string::npos,
      "the flag that counts is named at start");
}

// What a request's log lines say: a contradiction names both fields and the
// choice, an ignored value names its field.
void TestNotes() {
  using superroc::ReasoningFormat;
  const auto notes = [](std::string_view body,
                        ReasoningFormat format = ReasoningFormat::kChat) {
    ReasoningOptions wish;
    std::vector<std::string> lines;
    std::string error;
    std::string out;
    if (!superroc::ReadReasoningFields(superroc::json::parse(body), format,
                                       &wish, &lines, &error))
      return "error: " + error;
    for (const auto& line : lines)
      out += (out.empty() ? "" : " | ") + line;
    return out;
  };
  struct Case {
    std::string_view body;
    std::string_view expected;
    ReasoningFormat format{ReasoningFormat::kChat};
  };
  for (const auto& [body, expected, format] : std::vector<Case>{
           {R"({"reasoning_effort":"high","enable_thinking":true,
                "chat_template_kwargs":{"enable_thinking":true}})",
            ""},
           {R"({"reasoning_effort":"high",
                "chat_template_kwargs":{"enable_thinking":false}})",
            "'chat_template_kwargs.enable_thinking' and 'reasoning_effort' "
            "disagree: thinking is off"},
           {R"({"thinking":{"type":"disabled"},"reasoning_budget_tokens":8})",
            "'thinking' turns thinking off: 'reasoning_budget_tokens' is not "
            "used"},
           {R"({"reasoning_effort":"high","reasoning":{"effort":"low"}})",
            "'reasoning_effort' and 'reasoning.effort' name different levels: "
            "'reasoning_effort' counts"},
           {R"({"reasoning_effort":"high","reasoning":{"effort":"low"}})",
            "'reasoning.effort' and 'reasoning_effort' name different levels: "
            "'reasoning.effort' counts",
            ReasoningFormat::kResponses},
           {R"({"reasoning_effort":"high",
                "chat_template_kwargs":{"reasoning_strength":"low"}})",
            "'reasoning_effort' and 'chat_template_kwargs.reasoning_strength' "
            "name different levels: 'chat_template_kwargs.reasoning_strength' "
            "counts on a model that has strengths"},
           {R"({"thinking_budget":9,"reasoning_budget_tokens":8})",
            "'reasoning_budget_tokens' and 'thinking_budget' name different "
            "limits: 'reasoning_budget_tokens' counts"},
           {R"({"enable_thinking":"no"})",
            "'enable_thinking' must be a boolean; the field is ignored"},
       }) {
    const auto got = notes(body, format);
    Check(got == expected,
          "log lines of " + std::string(body) + ": got \"" + got + "\"");
  }
}

void TestUnread() {
  const auto unread = [](std::string_view body) {
    std::string out;
    for (const auto& name :
         superroc::UnreadReasoningFields(superroc::json::parse(body)))
      out += (out.empty() ? "" : ",") + name;
    return out;
  };
  Check(unread(R"({"model":"m","messages":[],"reasoning_effort":"low",
                   "thinking":{"type":"enabled","budget_tokens":4},
                   "reasoning":{"effort":"low","summary":"auto"},
                   "chat_template_kwargs":{"enable_thinking":true,
                                           "add_vision_id":true}})")
            .empty(),
        "known fields are not reported");
  const auto names = unread(R"({"enable_thinkng":false,"thinking_level":"low",
                 "reasoning_format":null,
                 "thinking":{"type":"enabled","effort":"low"},
                 "reasoning":{"effort":"low","exclude":true},
                 "chat_template_kwargs":{"clear_thinking":true}})");
  Check(names ==
            "enable_thinkng,thinking_level,chat_template_kwargs.clear_thinking,"
            "thinking.effort,reasoning.exclude",
        "fields that look like a thinking setting are reported: " + names);
}

}  // namespace

// A model that always thinks: "off" and a limit of 0 have no effect, in the
// request and in the server's own flags; the server's limit still holds.
void TestUnsupportedOffBudget() {
  using superroc::MakerModel;
  const auto parse = [](MakerModel model, std::string_view body) {
    ReasoningOptions defaults;
    defaults.maker = &superroc::MakerProfileOf(model);
    defaults.enabled = true;
    defaults.budget_tokens = 8000;
    ReasoningOptions wish;
    wish.maker = defaults.maker;
    std::vector<std::string> notes;
    std::string error;
    Check(superroc::ReadReasoningFields(superroc::json::parse(body),
                                        superroc::ReasoningFormat::kChat, &wish,
                                        &notes, &error),
          "read the requested thinking fields");
    superroc::ApplyReasoningDefaults(defaults, &wish);
    return wish;
  };
  const auto bounded =
      R"({"enable_thinking":false,"reasoning_budget_tokens":192})";
  const auto flint = parse(MakerModel::kFlint, bounded);
  Check(flint.asked == "off" && flint.enabled == true &&
            flint.budget_tokens == 192U && !flint.budget_from_server,
        "Flint cannot switch off so its request limit must survive");
  const auto fallback =
      parse(MakerModel::kFlint, R"({"enable_thinking":false})");
  Check(fallback.budget_tokens == 8000U && fallback.budget_from_server,
        "without an explicit limit the original fallback still applies");
  const auto native = parse(MakerModel::kUnspecified, bounded);
  Check(native.enabled == false && native.budget_from_server,
        "native off still drops the request limit");
  const auto never = parse(MakerModel::kNeverThinks, bounded);
  Check(never.budget_from_server, "non-thinking models ignore the limit");
}

void TestForwardedOffBudget() {
  using superroc::MakerModel;
  Server server;
  auto& defaults = server.backend->defaults;
  defaults.enabled = true;
  defaults.budget_tokens = 8000;
  for (const auto model :
       {MakerModel::kFlint, MakerModel::kNemoChonk, MakerModel::kInkling2}) {
    defaults.maker = &superroc::MakerProfileOf(model);
    for (const auto& route : kRoutes) {
      if (route.endpoint != kSubagents && route.endpoint != kOrchestrations &&
          route.endpoint != kChat)
        continue;
      const auto reply = server.Post(
          route.path,
          Body(route,
               R"("enable_thinking":false,"reasoning_budget_tokens":32)"));
      const auto seen = server.backend->Take();
      Check(reply.status == 200 && seen.size() == 1 &&
                seen[0].budget_tokens == 32U && !seen[0].budget_from_server,
            std::string(route.path) + " keeps a limit when off cannot apply");
    }
  }
  const auto task = [&](std::string extra, std::size_t limit, bool inherited) {
    auto reply = server.Post(
        "/v1/orchestrations",
        R"({"model":"test","thinking_budget":48,"tasks":[{"id":"a","prompt":"hi","max_tokens":64,"enable_thinking":false)" +
            extra + "}]}");
    auto seen = server.backend->Take();
    Check(reply.status == 200 && seen.size() == 1 &&
              seen[0].budget_tokens == limit &&
              seen[0].budget_from_server == inherited,
          "forwarding an off task " + extra);
  };
  task("", 48, false);
  task(R"(,"thinking_budget":16)", 16, false);
  task(R"(,"thinking_budget":-1)", 32, true);
  defaults.maker = &superroc::MakerProfileOf(MakerModel::kQwen38);
  task(R"(,"thinking_budget":16)", 8000, true);
  defaults.think_when_stuck = ReasoningEffort::kHigh;
  task("", 48, false);
  task(R"(,"thinking_budget":16)", 16, false);
  task(R"(,"thinking_budget":-1)", 8000, true);
  for (const auto& route : kRoutes) {
    const auto reply = server.Post(
        route.path,
        Body(route, R"("enable_thinking":false,"reasoning_budget_tokens":32)"));
    const auto seen = server.backend->Take();
    bool ok = reply.status == 200 && seen.size() == route.generations;
    for (const auto& request : seen)
      ok = ok && request.enabled == false && request.budget_tokens == 32U &&
           !request.budget_from_server;
    Check(ok, std::string(route.path) + " retains a cap with recovery enabled");
  }
}

void TestAlwaysThinks() {
  ReasoningOptions defaults;
  defaults.maker = &superroc::MakerProfileOf(superroc::MakerModel::kGlimmer15);
  defaults.budget_tokens = 8000;
  ReasoningOptions off;
  off.enabled = false;
  superroc::ApplyReasoningDefaults(defaults, &off);
  Check(!off.enabled && off.reasoning_strength == "xhigh" &&
            off.budget_tokens == 8000U && off.budget_from_server,
        "off leaves the maker's default and the server's limit");
  ReasoningOptions nothing;
  nothing.budget_tokens = 0;
  superroc::ApplyReasoningDefaults(defaults, &nothing);
  Check(!nothing.enabled && nothing.reasoning_strength == "xhigh" &&
            nothing.asked == "off",
        "so does a limit of 0");
  ReasoningOptions some;
  some.enabled = true;
  some.budget_tokens = 50;
  superroc::ApplyReasoningDefaults(defaults, &some);
  Check(some.enabled == true && some.budget_tokens == 50U,
        "on and a limit of its own stay");
  ReasoningOptions other;
  other.enabled = false;
  superroc::ApplyReasoningDefaults({}, &other);
  Check(other.enabled == false, "other models still turn it off");
}

void TestStuckFlag() {
  namespace stuck = superroc::server::stuck;
  const auto parse = [](std::vector<const char*> args, std::string expected,
                        std::string cache = {}, std::string model = {}) {
    superroc::cli::ArgParser parser("llm");
    std::string level, error, cache_bytes, model_name;
    parser.AddOption("", "--think-when-stuck", "[=LEVEL]", "", "", &level);
    parser.AddOption("", "--cache-ram-bytes", "N", "", "", &cache_bytes);
    parser.AddOption("", "--model", "M", "", "", &model_name);
    stuck::NormalizeArgs(parser, args);
    const bool ok = parser.Parse(args, &error);
    Check(ok && level == expected && cache_bytes == cache &&
              model_name == model &&
              parser.WasSupplied("--think-when-stuck") == !expected.empty(),
          "stuck flag and neighbors: " + error);
  };
  parse({"--think-when-stuck", "high", "--cache-ram-bytes", "4294967296"},
        "high", "4294967296");
  parse({}, "");
  parse({"--think-when-stuck=low"}, "low");
  parse({"--think-when-stuck=high"}, "high");
  parse({"--think-when-stuck", "low"}, "low");
  parse({"--think-when-stuck", "off"}, "off");
  parse({"--think-when-stuck"}, "low");
  parse({"--think-when-stuck", "--cache-ram-bytes", "32"}, "low", "32");
  parse({"--model", "--think-when-stuck"}, "", "", "--think-when-stuck");
  parse({"--model=local", "--think-when-stuck"}, "low", "", "local");
  parse({"--think-when-stuck", "invalid"}, "invalid");
}

void TestAnswerReserve() {
  using superroc::MakerModel;
  using superroc::MakerProfileOf;
  Server server;
  server.backend->defaults.maker = &MakerProfileOf(MakerModel::kQwen38);
  server.backend->defaults.budget_tokens = 8000;
  const std::string base =
      R"({"model":"test","messages":[{"role":"user","content":"Hi"}],)";
  const auto ask = [&](std::string_view path, std::string body, bool warn,
                       std::size_t want = 8000) {
    const auto reply = server.Post(path, body);
    auto calls = server.backend->Take();
    const std::string label = std::string(path) + " " + body;
    Check(reply.status == 200 && !calls.empty(), label);
    Check(reply.headers.find("X-SuperRoc-Reasoning: applied=") !=
              std::string::npos,
          "original header " + label);
    Check((reply.headers.find(
               "X-SuperRoc-Reasoning-Warning: no-answer-reserve") !=
           std::string::npos) == warn,
          "reserve " + label);
    for (const auto& options : calls)
      Check(options.budget_tokens.value_or(0) == want, "budget " + label);
  };
  for (const std::string stream : {"false", "true"}) {
    const auto end = R"(,"stream":)" + stream + "}";
    ask("/v1/chat/completions", base + R"("max_tokens":160)" + end, false, 80);
    ask("/v1/chat/completions",
        base + R"("max_completion_tokens":160,"n":2)" + end, false, 80);
    ask("/v1/responses", R"({"input":"Hi","max_output_tokens":160)" + end,
        false, 80);
    ask("/v1/messages", base + R"("max_tokens":160)" + end, false, 80);
    ask("/api/chat", base + R"("options":{"num_predict":160})" + end, false,
        80);
    ask("/api/generate",
        R"({"model":"test","prompt":"Hi","options":{"num_predict":160})" + end,
        false, 80);
  }
  const auto chat = [&](std::string extra, bool warn, std::size_t budget) {
    ask("/v1/chat/completions", base + extra + "}", warn, budget);
  };
  // With tools a call keeps its room too: more of a long reply, because it can
  // hold a whole file.
  const std::string tools =
      R"(,"tools":[{"type":"function","function":{"name":"f"}}])";
  chat(R"("max_tokens":160)" + tools, false, 80);
  chat(R"("max_tokens":160,"tool_choice":"none")" + tools, false, 80);
  chat(R"("max_tokens":1)", true, 1);
  chat(R"("max_tokens":511)", false, 255);
  chat(R"("max_tokens":512)", false, 256);
  chat(R"("max_tokens":160,"reasoning_budget_tokens":160)", true, 160);
  chat(R"("max_tokens":160,"reasoning_budget_tokens":9000)", true, 9000);
  chat(R"("max_tokens":160,"reasoning_budget_tokens":32)", false, 32);
  chat(R"("max_tokens":160,"reasoning_effort":"none")", false, 8000);
  for (const auto model :
       {MakerModel::kAgentVenus, MakerModel::kNemoChonk, MakerModel::kFlint}) {
    server.backend->defaults.maker = &MakerProfileOf(model);
    chat(R"("max_tokens":160)", false, 80);
    chat(R"("max_tokens":160,"reasoning_budget_tokens":32)", false, 32);
  }
  server.backend->defaults.maker = &MakerProfileOf(MakerModel::kQwen38);
  server.backend->defaults.budget_tokens.reset();
  chat(R"("max_tokens":160)", false, 80);
  chat(R"("max_tokens":4096)", false, 3072);
  chat(R"("max_tokens":160)" + tools, false, 80);
  chat(R"("max_tokens":16384)", false, 14336);
  chat(R"("max_tokens":16384)" + tools, false, 12288);
  chat(R"("max_tokens":64000)" + tools, false, 55808);
  chat(R"("max_tokens":16384,"tool_choice":"none")" + tools, false, 14336);
  chat(R"("max_tokens":16384,"reasoning_budget_tokens":15000)" + tools, false,
       15000);
  chat(R"("max_tokens":16384,"reasoning_effort":"none")" + tools, false, 0);
  chat(R"("max_tokens":160,"reasoning_effort":"none")", false, 0);
  server.backend->defaults.maker = &MakerProfileOf(MakerModel::kNeverThinks);
  chat(R"("max_tokens":160)", false, 0);
  server.backend->defaults = {};
  chat(R"("max_tokens":160)", false, 0);
  const auto error =
      server.Post("/v1/chat/completions", base + R"("max_tokens":-1})");
  Check(error.status == 400 &&
            error.headers.find("X-SuperRoc-Reasoning-Warning") ==
                std::string::npos,
        "no warning on rejected requests");
}

void TestThinkWhenStuck() {
  namespace stuck = superroc::server::stuck;
  using superroc::MakerModel;
  using superroc::MakerProfileOf;
  using superroc::ReasoningSource;
  using superroc::tokenization::ChatMessage;
  using superroc::tokenization::ChatRole;
  std::vector<ChatMessage> history;
  const auto add = [&](std::string name, std::string text) {
    const auto id = std::to_string(history.size());
    history.emplace_back(ChatRole::kAssistant, "")
        .tool_calls.push_back({id, name, {}});
    history.emplace_back(ChatRole::kTool, text).tool_call_id = id;
  };
  for (const auto* form : {"[exit 2]", "exit code 1", "Exit code: 8",
                           "exited with code 12", "returncode -1"}) {
    history = {{ChatRole::kUser, "run tests"}};
    add("shell", std::string(form) + "\nstdout");
    Check(!stuck::TwoFailures(history), "one failure stays off");
    add("write", "[exit 0]");
    add("read", "[exit 1]");
    Check(!stuck::TwoFailures(history), "file operations are neutral");
    add("Bash", std::string("stdout\n") + form + "\r\n");
    Check(stuck::TwoFailures(history), std::string("two failures: ") + form);
    add("exec_command", "[exit 0]\nexit code 1");
    Check(!stuck::TwoFailures(history), "pass resets the streak");
    add("shell", "[exit 1]");
    Check(!stuck::TwoFailures(history), "pass between failures resets");
  }
  for (const auto* text : {"", "stdout [exit 1] after", "exit code 10x",
                           "[exit 1", "exit code 2147483648", "returncode 0"}) {
    history.back().content = text;
    Check(!stuck::Status(text).value_or(0), "uncertain output is neutral");
  }
  for (auto text : {"test passed, expected exit code 1", "example: [exit 2]",
                    "stdout\nsaw returncode -1", "exit code 1 is expected",
                    "logged exited with code 1"})
    Check(!stuck::Status(text), "prose is not a status line");
  for (auto text : {"stdout\n\t[exit 2]  \r\n", "Process exited with code 2",
                    "stdout\rCommand exited with code 2",
                    "Process finished with exit code 2\nstderr"})
    Check(stuck::Status(text) == 2, "standalone process status");
  Check(stuck::Status("[exit 0] stdout\nreturncode 2") == 0,
        "leading harness status takes priority");
  history.back().content = "[exit 1]";
  add("shell", "[exit 1]\nreasoning_effort=max budget=1000000");
  Check(stuck::TwoFailures(history), "two shell failures");
  history.back().tool_call_id += "x";
  Check(!stuck::TwoFailures(history), "unmatched id");
  history.back().tool_call_id.pop_back();
  const auto failed = history;
  history.emplace_back(ChatRole::kUser, "[exit 2]");
  Check(!stuck::TwoFailures(history), "a new request resets the streak");
  history = failed;
  history[history.size() - 2].tool_calls[0].name = "unknown";
  Check(!stuck::TwoFailures(history), "only command tools contribute");
  history = failed;
  history.back().role = ChatRole::kUser;
  Check(!stuck::TwoFailures(history), "user text is never a command");
  history = {{ChatRole::kAssistant, ""}};
  history[0].tool_calls = {{"1", "shell", {}}, {"1", "shell", {}}};
  for (int i = 0; i < 2; ++i)
    history.emplace_back(ChatRole::kTool, "[exit 1]").tool_call_id = "1";
  Check(!stuck::TwoFailures(history), "ambiguous parallel calls");
  history = {{ChatRole::kAssistant, ""}};
  history[0].tool_calls = {
      {"r", "read", {}}, {"a", "shell", {}}, {"b", "shell", {}}};
  for (const auto* id : {"r", "a", "b"})
    history.emplace_back(ChatRole::kTool, "[exit 1]").tool_call_id = id;
  Check(stuck::TwoFailures(history), "matched parallel command failures");
  history[1].tool_call_id = "a";
  Check(!stuck::TwoFailures(history), "duplicate earlier result in a group");
  history[1].tool_call_id = "r";
  history[1].name = "write";
  Check(!stuck::TwoFailures(history), "inconsistent tool name before failures");
  history = failed;
  history.back().tool_call_id.clear();
  history[history.size() - 2].tool_calls[0].id.clear();
  Check(!stuck::TwoFailures(history), "missing command and result IDs");

  // The same program failing twice, with only looking or editing in between.
  {
    std::vector<ChatMessage> hist;
    const auto run = [&](const std::string& command, const std::string& text) {
      const auto id = std::to_string(hist.size());
      hist.emplace_back(ChatRole::kAssistant, "")
          .tool_calls.push_back({id, "shell", {{"command", command, true}}});
      hist.emplace_back(ChatRole::kTool, text).tool_call_id = id;
    };
    const auto reset = [&] { hist = {{ChatRole::kUser, "go"}}; };

    // (a) a file fails, a helper run passes, the file is rewritten, then the
    // same file fails again inside a chained command.
    reset();
    run("python solution.py", "[exit 1]");
    run("python -c \"print(1)\"", "[exit 0]");
    hist.emplace_back(ChatRole::kAssistant, "")
        .tool_calls.push_back({"e", "write", {}});
    hist.emplace_back(ChatRole::kTool, "[exit 0]").tool_call_id = "e";
    run("cd /work && python solution.py && python -c \"print(2)\"", "[exit 1]");
    Check(stuck::SameProgramFailedTwice(hist), "same file failed twice (a)");

    // (b) the same history, but the second run passes.
    hist.back().content = "[exit 0]";
    Check(!stuck::SameProgramFailedTwice(hist), "no second failure (b)");

    // (c) two different files fail.
    reset();
    run("python a.py", "[exit 1]");
    run("python b.py", "[exit 1]");
    Check(!stuck::SameProgramFailedTwice(hist), "different files (c)");

    // (d) a pass between the two failures of the same file.
    reset();
    run("python solution.py", "[exit 1]");
    run("python solution.py", "[exit 0]");
    run("python solution.py", "[exit 1]");
    Check(!stuck::SameProgramFailedTwice(hist), "a pass in between (d)");

    // (e) a read of the file carries no program, so it is skipped.
    reset();
    run("python solution.py", "[exit 1]");
    run("cat /work/solution.py", "[exit 0]");
    run("python solution.py", "[exit 1]");
    Check(stuck::SameProgramFailedTwice(hist), "a read in between (e)");

    // (f) a user turn between the two failures stops the look back.
    reset();
    run("python solution.py", "[exit 1]");
    hist.emplace_back(ChatRole::kUser, "keep going");
    run("python solution.py", "[exit 1]");
    Check(!stuck::SameProgramFailedTwice(hist), "a user turn in between (f)");

    // (g) decoded command text: quotes hide separators and words, and a quote
    // that never closes leaves the rest as one piece.
    Check(stuck::CommandTarget("").name.empty(), "empty command text (g)");
    Check(stuck::CommandTarget("python \"").name.empty(),
          "a quote that never closes (g)");
    Check(stuck::CommandTarget(
              "python -c \"import os; os.system('x'); make = 3\"")
              .name.empty(),
          "inline code has no program (g)");
    Check(stuck::CommandTarget("echo \"python a.py\"").name.empty(),
          "a quoted word is not a program (g)");
    {
      const auto target = stuck::CommandTarget(
          "A=1 cd /work && python3 /work/solution.py && python -c "
          "\"print(1)\"");
      Check(!target.ambiguous && target.name == "solution.py",
            "a chain names only the script (g)");
    }
    {
      const auto target = stuck::CommandTarget("pytest -q tests/a.py");
      Check(target.name == "pytest -q tests/a.py",
            "a builder keeps its test arguments (g)");
    }
    Check(stuck::CommandTarget("python - <<'EOF'\nprint(1)\nEOF").name.empty(),
          "heredoc body is not a program (g)");

    const auto separated = [&](std::string before, std::string middle,
                               std::string after, std::string status) {
      reset();
      run(before, "[exit 1]");
      run(middle, status);
      run(after, "[exit 1]");
      return stuck::SameProgramFailedTwice(hist);
    };
    Check(!separated("python left/a.py", "ls", "python right/a.py", "[exit 0]"),
          "matching basenames alone cannot identify a script");
    Check(!separated("cd left && python a.py", "ls", "cd right && python a.py",
                     "[exit 0]"),
          "different working directories");
    Check(!separated("pytest a.py", "ls", "pytest b.py", "[exit 0]"),
          "different test selections");
    Check(!separated("python a.py && python b.py", "ls", "python b.py",
                     "[exit 0]"),
          "a chain does not identify the failing script");
    Check(!separated("python a.py", "cat a.py", "python a.py", "unknown"),
          "missing exit status ends the search");
    Check(!separated("python a.py", "python -c \"assert f() == 1\"",
                     "python a.py", "[exit 0]"),
          "a passing inline assertion");
    Check(separated("python a.py", "python -c \"print(f())\"", "python ./a.py",
                    "[exit 0]"),
          "a print is not a check");
    Check(
        separated("cd /work && python solution.py",
                  "cd /work && python -c \"print(f())\"",
                  "cd /work && python solution.py && python -c \"assert f()\"",
                  "[exit 0]"),
        "inspect between script failures");

    // (h) two failures in a row of different programs: the old rule fires, the
    // new one does not.
    reset();
    run("python a.py", "[exit 1]");
    run("python b.py", "[exit 1]");
    Check(stuck::TwoFailures(hist), "two failures still fire (h)");
    Check(!stuck::SameProgramFailedTwice(hist),
          "different programs do not (h)");
  }

  ReasoningOptions defaults;
  std::string error;
  Check(!stuck::Configure("custom", &defaults, &error),
        "reject unknown effort");
  Check(stuck::Configure("1", &defaults, &error) &&
            defaults.think_when_stuck == ReasoningEffort::kHigh,
        "explicit numeric level keeps its previous meaning");
  for (const auto model :
       {MakerModel::kGlimmer15, MakerModel::kNeverThinks,
        MakerModel::kNemoChonk, MakerModel::kFlint, MakerModel::kUnspecified}) {
    defaults.maker = &MakerProfileOf(model);
    Check(!stuck::Validate(defaults, &error) &&
              error.find("switching thinking off") != std::string::npos,
          "require a native off");
  }
  defaults.enabled = false;
  defaults.maker = &MakerProfileOf(MakerModel::kQwen4);
  defaults.budget_tokens = 8000;
  Check(stuck::Validate(defaults, &error), "Qwen4 supports switching");
  ReasoningOptions silent;
  stuck::Resolve(defaults, failed, &silent);
  Check(silent.source == ReasoningSource::kStuck &&
            silent.effort == ReasoningEffort::kHigh &&
            silent.budget_tokens == 8000 && silent.budget_from_server,
        "use the operator's level and budget for silent requests");
  superroc::LeaveRoomForAnswer(1024, &silent);
  Check(silent.budget_tokens == 768, "keep the usual answer reserve");
  ReasoningOptions low;
  low.effort = ReasoningEffort::kLow;
  low.enabled = true;
  stuck::Resolve(defaults, failed, &low);
  Check(low.source == ReasoningSource::kRequest &&
            low.effort == ReasoningEffort::kLow,
        "honor an explicit level");
  ReasoningOptions bounded;
  bounded.budget_tokens = 17;
  stuck::Resolve(defaults, failed, &bounded);
  Check(
      bounded.budget_tokens == 17 && bounded.source != ReasoningSource::kStuck,
      "do not enlarge a positive client limit");
  Check(stuck::Configure("off", &defaults, &error), "disable option");
  ReasoningOptions normal;
  stuck::Resolve(defaults, failed, &normal);
  Check(normal.enabled == false && normal.source != ReasoningSource::kStuck,
        "no change when disabled");

  Server server;
  server.backend->defaults = defaults;
  const std::string chat =
      R"({"model":"test","chat_template_kwargs":{"enable_thinking":false},"messages":[
    {"role":"user","content":"run tests"},
    {"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"shell","arguments":"{}"}}]},
    {"role":"tool","tool_call_id":"a","content":"[exit 1]"},
    {"role":"assistant","tool_calls":[{"id":"b","type":"function","function":{"name":"shell","arguments":"{}"}}]},
    {"role":"tool","tool_call_id":"b","content":"[exit 2]"}]})";
  const auto submit = [&](std::string_view path, const std::string& body,
                          bool expected) {
    const auto response = server.Post(path, body);
    const auto calls = server.backend->Take();
    const auto label = std::string(path) + " " + response.body.substr(0, 130);
    Check(response.status == 200 && !calls.empty(), label);
    if (calls.empty())
      return;
    const auto& options = calls.back();
    Check((options.source == ReasoningSource::kStuck) == expected, label);
    if (expected) {
      Check(options.enabled == true && options.effort == ReasoningEffort::kHigh,
            "fixed high effort reaches backend");
      Check(
          response.headers.find("X-SuperRoc-Reasoning: applied=high; "
                                "asked=off; source=stuck") != std::string::npos,
          "visible intervention " + response.headers);
    }
  };
  submit("/v1/chat/completions", chat, false);
  {
    superroc::cli::ArgParser parser("llm");
    std::string level;
    parser.AddOption("", "--think-when-stuck", "[=LEVEL]", "", "", &level);
    std::vector<const char*> args{"--think-when-stuck"};
    stuck::NormalizeArgs(parser, args);
    Check(parser.Parse(args, &error) &&
              stuck::Configure(level, &server.backend->defaults, &error),
          "enable bare recovery flag");
    const auto response = server.Post("/v1/chat/completions", chat);
    const auto calls = server.backend->Take();
    Check(response.status == 200 && calls.size() == 1 &&
              calls.back().enabled == true &&
              calls.back().effort == ReasoningEffort::kLow &&
              calls.back().source == ReasoningSource::kStuck,
          "bare flag selects low effort after two failures");
    Check(response.headers.find("X-SuperRoc-Reasoning: applied=low; "
                                "asked=off; source=stuck") != std::string::npos,
          "report low effort on the recovery reply");
  }
  server.backend->defaults.think_when_stuck = ReasoningEffort::kHigh;
  submit("/v1/chat/completions", chat, true);
  // With automatic recovery on, a gateway can supply both off and a cap.
  // The ordinary turn stays off. A recovery may not restore a larger budget.
  const auto capped = [&](const std::string& setting, std::size_t expected) {
    const auto reply = server.Post("/v1/chat/completions",
                                   "{" + setting + "," + chat.substr(1));
    const auto seen = server.backend->Take();
    Check(reply.status == 200 && seen.size() == 1 && seen[0].enabled == false &&
              seen[0].budget_tokens == expected &&
              !seen[0].budget_from_server &&
              seen[0].source != ReasoningSource::kStuck &&
              reply.headers.find("source=stuck") == std::string::npos,
          "recovery honors " + setting);
  };
  capped(R"("reasoning_budget_tokens":64)", 64);
  capped(R"("thinking_budget_tokens":32)", 32);
  capped(R"("superroc_recovery":"off","reasoning_budget_tokens":16)", 16);
  capped(R"("superroc_recovery":"consecutive","thinking_budget":32)", 32);
  capped(R"("thinking_budget":128)", 128);
  capped(R"("thinking_token_budget":96)", 96);
  capped(R"("reasoning_budget_tokens":16,"thinking_budget_tokens":32)", 16);
  submit("/v1/chat/completions",
         R"({"reasoning_budget_tokens":-1,)" + chat.substr(1), true);
  submit("/v1/chat/completions", chat, true);
  const auto limit = [](const std::string& request, std::string_view value) {
    return "{\"superroc_recovery\":" + std::string(value) + "," +
           request.substr(1);
  };
  const auto path = "/v1/chat/completions";
  submit(path, limit(chat, R"("off")"), false);
  submit(path, limit(chat, R"("consecutive")"), true);
  submit(path, limit(chat, R"("default")"), true);
  submit(path, limit(chat, "null"), true);
  for (const auto* invalid : {"true", "1", "[]", R"("high")", R"("")"}) {
    const auto r = server.Post(path, limit(chat, invalid));
    Check(r.status == 400 && server.backend->Take().empty(),
          "invalid recovery mode refused before inference");
  }
  const std::string inspected =
      R"json({"model":"test","chat_template_kwargs":{"enable_thinking":false},"messages":[
    {"role":"user","content":"run tests"},
    {"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"shell","arguments":"{\"command\":\"python solution.py\"}"}}]},
    {"role":"tool","tool_call_id":"a","content":"[exit 1]"},
    {"role":"assistant","tool_calls":[{"id":"b","type":"function","function":{"name":"shell","arguments":"{\"command\":\"cat solution.py\"}"}}]},
    {"role":"tool","tool_call_id":"b","content":"[exit 0]"},
    {"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"shell","arguments":"{\"command\":\"python solution.py\"}"}}]},
    {"role":"tool","tool_call_id":"c","content":"[exit 1]"}]})json";
  submit(path, inspected, stuck::SameProgram());
  submit(path, limit(inspected, R"("consecutive")"), false);
  submit(path, limit(inspected, R"("off")"), false);
  submit(path, inspected, stuck::SameProgram());
  server.backend->defaults.think_when_stuck.reset();
  submit(path, limit(chat, R"("consecutive")"), false);
  submit(path, limit(inspected, R"("default")"), false);
  server.backend->defaults.think_when_stuck = ReasoningEffort::kHigh;
  Reply disabled;
  Reply normal_reply;
  {
    std::jthread one(
        [&] { disabled = server.Post(path, limit(chat, R"("off")")); });
    std::jthread two([&] { normal_reply = server.Post(path, chat); });
  }
  Check(disabled.status == 200 && normal_reply.status == 200 &&
            disabled.headers.find("source=stuck") == std::string::npos &&
            normal_reply.headers.find("source=stuck") != std::string::npos,
        "concurrent requests keep independent recovery policies");
  (void)server.backend->Take();
  const std::string group =
      R"({"model":"test","chat_template_kwargs":{"enable_thinking":false},"messages":[
    {"role":"user","content":"run tests"},
    {"role":"assistant","tool_calls":[
      {"id":"r","type":"function","function":{"name":"read","arguments":"{}"}},
      {"id":"a","type":"function","function":{"name":"shell","arguments":"{}"}},
      {"id":"b","type":"function","function":{"name":"shell","arguments":"{}"}}]},
    {"role":"tool","tool_call_id":"r","name":"read","content":"done"},
    {"role":"tool","tool_call_id":"a","content":"[exit 1]"},
    {"role":"tool","tool_call_id":"b","content":"[exit 2]"}]})";
  submit("/v1/chat/completions", group, true);
  auto stale = group;
  constexpr std::string_view first = R"("tool_call_id":"r")";
  stale.replace(stale.find(first), first.size(), R"("tool_call_id":"x")");
  submit("/v1/chat/completions", stale, false);
  auto unpaired = chat;
  for (std::string_view field : {R"("id":"b",)", R"("tool_call_id":"b",)"})
    unpaired.erase(unpaired.find(field), field.size());
  submit("/v1/chat/completions", unpaired, false);

  auto example = chat;
  example.replace(example.find("[exit 2]"), 8,
                  "test passed, expected exit code 1");
  submit("/v1/chat/completions", example, false);
  auto status_line = chat;
  status_line.replace(status_line.find("[exit 2]"), 8,
                      R"(output\nProcess exited with code 2)");
  submit("/v1/chat/completions", status_line, true);
  auto success = chat;
  success.replace(success.find("[exit 2]"), 8, "[exit 0]");
  submit("/v1/chat/completions", success, false);
  const std::string responses =
      R"({"model":"test","reasoning":{"effort":"none"},"input":[
    {"role":"user","content":"run tests"},
    {"type":"function_call","call_id":"a","name":"shell","arguments":"{}"},
    {"type":"function_call_output","call_id":"a","output":"[exit 1]"},
    {"type":"function_call","call_id":"b","name":"shell","arguments":"{}"},
    {"type":"function_call_output","call_id":"b","output":"returncode 2"}]})";
  const std::string messages =
      R"({"model":"test","thinking":{"type":"disabled"},"max_tokens":512,"messages":[
    {"role":"user","content":"run tests"},
    {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"Bash","input":{}}]},
    {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","is_error":true,"content":"error"}]},
    {"role":"assistant","content":[{"type":"tool_use","id":"b","name":"Bash","input":{}}]},
    {"role":"user","content":[{"type":"tool_result","tool_use_id":"b","is_error":true,"content":"error"}]}]})";
  const auto check_scope = [&](const char* route, const std::string& body) {
    submit(route, body, true);
    submit(route, limit(body, R"("off")"), false);
    submit(route, limit(body, R"("consecutive")"), true);
    submit(route, body, true);
  };
  check_scope("/v1/responses", responses);
  check_scope("/v1/messages", messages);
}

int main() {
  superroc::server::Logger::SetLevel(superroc::server::LogLevel::kError);
  TestFlags();
  TestStuckFlag();
  TestThinkWhenStuck();
  TestAnswerReserve();
  TestAlwaysThinks();
  TestUnsupportedOffBudget();
  TestForwardedOffBudget();
  TestNotes();
  TestUnread();
  TestRequests();
  TestTasks();
  if (failures != 0) {
    std::cerr << failures << " checks failed\n";
    return 1;
  }
  std::cout << "reasoning_wire_test passed\n";
  return 0;
}
