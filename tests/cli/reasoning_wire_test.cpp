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
            .body = response.substr(end + 4)};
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

int main() {
  superroc::server::Logger::SetLevel(superroc::server::LogLevel::kError);
  TestFlags();
  TestAlwaysThinks();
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
