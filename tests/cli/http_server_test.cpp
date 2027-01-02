#include "src/cli/serve/http_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/environment.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/recipe.hpp"
#include "src/cli/serve/shutdown_signals.hpp"
#include "src/cli/serve/trace.hpp"

namespace {

using superroc::server::HttpServer;
using superroc::server::Logger;
using superroc::server::LogLevel;
using superroc::server::LogLevelFromName;
using superroc::server::LogLevelName;
using superroc::server::TextGenerationBackend;

/// Reports an optional admission and fixed prompt progress before delegating
/// token generation.
class ProgressRequest final : public TextGenerationBackend::GenerationRequest {
public:
  ProgressRequest(std::shared_ptr<GenerationRequest> inner,
                  std::vector<TextGenerationBackend::PromptProgress> progress,
                  bool admit = false)
      : inner_(std::move(inner)),
        progress_(std::move(progress)),
        admit_(admit) {}

  TextGenerationBackend::Result Wait(
      const TextGenerationBackend::TokenCallback& on_token,
      const TextGenerationBackend::ProgressCallback& on_progress,
      const TextGenerationBackend::StartCallback& on_start) override {
    if (admit_ && on_start && !on_start())
      inner_->Cancel();
    for (const auto& value : progress_) {
      if (on_progress && !on_progress(value)) {
        inner_->Cancel();
        break;
      }
    }
    // Mirror the scheduler for an armed request: one fabricated meta per
    // streamed piece, delivered before the piece. Only tests that set the
    // transport callback observe it.
    std::size_t index = 0;
    auto wrapped = [&](std::string_view piece) {
      if (meta_callback_) {
        TextGenerationBackend::TokenMeta meta;
        meta.token = static_cast<superroc::tokenization::TokenId>(index);
        meta.piece = std::string(piece);
        meta.logprobs.token = meta.token;
        meta.logprobs.logprob = -0.1 * static_cast<double>(index + 1);
        meta.logprobs.text = std::string(piece);
        meta.logprobs.top.push_back(
            {meta.token, meta.logprobs.logprob, std::string(piece)});
        if (!meta_callback_(meta)) {
          inner_->Cancel();
          return false;
        }
      }
      ++index;
      return !on_token || on_token(piece);
    };
    return inner_->Wait(wrapped, on_progress, on_start);
  }
  void SetTokenMetaCallback(
      const TextGenerationBackend::TokenMetaCallback& callback) override {
    meta_callback_ = callback;
  }
  void Cancel() noexcept override { inner_->Cancel(); }

private:
  std::shared_ptr<GenerationRequest> inner_;
  std::vector<TextGenerationBackend::PromptProgress> progress_;
  bool admit_;
  TextGenerationBackend::TokenMetaCallback meta_callback_;
};

class FakeBackend final : public TextGenerationBackend {
public:
  struct Call {
    std::string prompt;
    superroc::server::ChatRequest chat;
    std::size_t max_tokens = 0;
    superroc::sampling::SamplingConfig sampling;
    std::string client_id;
    std::vector<std::string> stop_sequences;
    std::string trace_request;
  };
  Call LastCall() {
    const std::lock_guard lock(mutex_);
    return last_;
  }
  void SetOutput(std::string text) {
    const std::lock_guard lock(mutex_);
    output_ = std::move(text);
  }
  std::string model_id() const override { return "test"; }
  bool ready() const override { return true; }
  bool device_lost() const override { return lost.load(); }
  bool supports_images() const override { return image_support.load(); }
  std::atomic<bool> image_support{false};
  std::uint32_t max_context() const override { return 65536; }
  std::vector<SessionState> session_states() const override { return sessions; }
  std::vector<SessionState> sessions;
  std::string model_path() const override { return served_path; }
  std::string build_info() const override { return served_build; }
  std::string served_path;
  std::string served_build;
  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const superroc::sampling::SamplingConfig& sampling,
      const CancellationCheck& cancellation, bool stream, bool ignore_eos,
      std::string_view client_id,
      const std::vector<std::string>& stop_sequences, bool return_progress,
      bool cache_prompt) override {
    last_ignore_eos = ignore_eos;
    return std::make_shared<ProgressRequest>(
        TextGenerationBackend::start_complete(
            prompt, max_tokens, sampling, cancellation, stream, false,
            client_id, stop_sequences, return_progress, cache_prompt),
        progress, admit.load());
  }
  std::shared_ptr<GenerationRequest> start_chat(
      const superroc::server::ChatRequest& request, std::size_t max_tokens,
      const superroc::sampling::SamplingConfig& sampling,
      const CancellationCheck& cancellation, bool stream) override {
    return std::make_shared<ProgressRequest>(
        TextGenerationBackend::start_chat(request, max_tokens, sampling,
                                          cancellation, stream),
        std::vector<PromptProgress>{}, admit.load());
  }
  SamplingDefaults sampling_defaults() const override { return defaults; }
  SamplingDefaults defaults;
  superroc::ReasoningOptions reasoning_defaults() const override {
    return reasoning;
  }
  bool format_starts_reply(
      const superroc::server::ChatRequest& request) const override {
    return format_first && request.response_format;
  }
  bool format_first{false};
  std::optional<std::string> response_format_refusal(
      const superroc::server::ChatRequest& /*request*/) const override {
    return format_refusal;
  }
  std::optional<std::string> format_refusal;
  InitialOutputState initial_output_state(
      const superroc::server::ChatRequest& request) const override {
    return initial_output_state_override.value_or(
        TextGenerationBackend::initial_output_state(request));
  }
  std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  std::optional<std::size_t> count_chat_tokens(
      const superroc::server::ChatRequest& request) const override {
    counted_messages = request.messages.size();
    counted_tools = request.tools.size();
    last_format = request.response_format;
    return chat_token_count;
  }
  std::optional<std::size_t> chat_token_count;
  mutable std::size_t counted_messages{0};
  mutable std::size_t counted_tools{0};
  mutable std::shared_ptr<const superroc::sampling::JsonConstraint> last_format;
  Result complete(std::string_view prompt, std::size_t limit,
                  const superroc::sampling::SamplingConfig& sampling,
                  const CancellationCheck& cancel, const TokenCallback& token,
                  std::string_view client_id = "anonymous",
                  const std::vector<std::string>& stop_sequences = {},
                  bool cache_prompt = true) override {
    ++calls;
    last_cache_prompt = cache_prompt;
    if (failure == 1)
      throw std::length_error("context exceeded");
    if (failure == 2)
      throw std::invalid_argument("invalid prompt");
    if (failure == 10)
      throw superroc::server::TextGenerationError(
          superroc::server::TextGenerationErrorCode::kSchemaTooComplex,
          "too many alternatives");
    // A failed probe: the scheduler reports device loss from then on.
    if (failure == 3) {
      lost = true;
      throw superroc::server::TextGenerationError(
          superroc::server::TextGenerationErrorCode::kDeviceLost,
          superroc::server::kDeviceLostMessage);
    }
    // A failure on a device that still accepts work.
    if (failure == 4)
      throw std::runtime_error("unspecified launch failure");
    if (failure == 5)
      throw std::runtime_error("");
    Result result;
    if (wait_for_disconnect) {
      entered.release();
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!(disconnected = cancel && cancel()) &&
             std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      finished.release();
      result.cancelled = disconnected;
      return result;
    }
    {
      const std::lock_guard lock(mutex_);
      last_ = {.prompt = std::string(prompt),
               .max_tokens = limit,
               .sampling = sampling,
               .client_id = std::string(client_id),
               .stop_sequences = stop_sequences,
               .trace_request = superroc::server::Trace::CurrentRequest()};
      result.text = output_;
    }
    result.prompt_tokens = 10;
    // Fixed generated ids so completion tests can pin the tokens array.
    result.tokens = {7, 8, 9};
    result.cached_prompt_tokens = 8;
    result.cache_hit = true;
    result.draft_accepted_tokens = 4;
    result.draft_rounds = 2;
    result.draft_tokens = 8;
    result.prefill_tokens = 2;
    result.prefill_ms = 4;
    result.completion_tokens = 1;
    if (sampling.logprobs) {
      for (std::size_t i = 0; i < result.tokens.size(); ++i) {
        superroc::sampling::CapturedTokenLogprobs logged;
        logged.token = result.tokens[i];
        logged.logprob = -0.1 * static_cast<double>(i + 1);
        logged.text = "tok" + std::to_string(i);
        // Mirror the runner: the top list holds at most logprobs_top_n
        // alternatives, so depth 0 reports only the sampled token.
        if (sampling.logprobs_top_n >= 1) {
          logged.top.push_back({result.tokens[i], logged.logprob, logged.text});
        }
        if (sampling.logprobs_top_n >= 2) {
          logged.top.push_back(
              {static_cast<superroc::sampling::TokenId>(1000 + i), -1.0,
               "runner-top"});
        }
        result.token_logprobs.push_back(std::move(logged));
      }
    }
    result.decode_ms = 2;
    result.finish_reason =
        limit == 1 ? FinishReason::kLength : FinishReason::kStop;
    if (!forced_stop_sequence.empty()) {
      result.finish_reason = FinishReason::kStopSequence;
      result.stop_sequence = forced_stop_sequence;
    }
    if (token && failure != 8) {
      std::this_thread::sleep_for(token_delay);
      if (stream_pieces.empty()) {
        (void)token(result.text);
      } else {
        for (const auto& piece : stream_pieces) {
          if (!token(piece))
            break;
        }
      }
    }
    if (failure == 6)
      throw std::runtime_error("context exceeded");
    if (failure == 9)
      throw std::runtime_error("HIP error in /secret/path.cpp:12");
    if (failure == 7) {
      lost = true;
      throw superroc::server::TextGenerationError(
          superroc::server::TextGenerationErrorCode::kDeviceLost,
          superroc::server::kDeviceLostMessage);
    }
    return result;
  }
  Result chat(const superroc::server::ChatRequest& request, std::size_t limit,
              const superroc::sampling::SamplingConfig& sampling,
              const CancellationCheck& cancel,
              const TokenCallback& token) override {
    auto result = complete("", limit, sampling, cancel, token,
                           request.client_id, request.stop_sequences);
    {
      const std::lock_guard lock(mutex_);
      last_.chat = request;
    }
    return result;
  }
  std::atomic<int> calls{0};
  std::atomic<bool> last_ignore_eos{false};
  std::atomic<bool> last_cache_prompt{true};
  std::vector<PromptProgress> progress;
  // Report a scheduler admission before generation, as the HIP backend does.
  std::atomic<bool> admit{false};
  std::chrono::milliseconds token_delay{0};
  std::atomic<int> failure{0};
  std::atomic<bool> lost{false};
  std::string forced_stop_sequence;
  // When set, a stream delivers these pieces one by one instead of the whole
  // output at once.
  std::vector<std::string> stream_pieces;
  superroc::ReasoningOptions reasoning;
  std::optional<InitialOutputState> initial_output_state_override;
  bool wait_for_disconnect{false};
  std::atomic<bool> disconnected{false};
  std::binary_semaphore entered{0};
  std::binary_semaphore finished{0};

private:
  std::mutex mutex_;
  Call last_;
  std::string output_{"ok"};
};

class RunningServer {
public:
  explicit RunningServer(superroc::server::HttpServerOptions options = {},
                         bool handle_signals = false,
                         std::string host = "127.0.0.1")
      : backend(std::make_shared<FakeBackend>()),
        server(std::move(host), 0, backend, nullptr, nullptr, nullptr,
               std::move(options)) {
    server.add("GET", "/peer", [](const auto& request, auto&) {
      return superroc::server::HttpResponse{.body = request.client_id};
    });
    server.add("POST", "/echo", [](const auto& request, auto&) {
      return superroc::server::HttpResponse{.body = request.body};
    });
    server.add("POST", "/stream-error", [](const auto&, auto&) {
      return superroc::server::HttpResponse{
          .streaming_body = [](const auto& write) {
            (void)write("first chunk");
            throw std::runtime_error("injected stream failure");
          }};
    });
    server.add("POST", "/stream", [](const auto& request, auto&) {
      auto log = std::make_shared<superroc::server::HttpResponse::StreamLog>();
      return superroc::server::HttpResponse{
          .streaming_body =
              [log, fail = !request.body.empty(),
               reported = request.body == "reported"](const auto& write) {
                (void)write(std::string_view("a\0b", 3));
                (void)write("");
                (void)write("end");
                if (fail)
                  log->error_code = "injected";
                log->error_event_sent = reported;
              },
          .stream_log = log,
      };
    });
    server.add("POST", "/sse-idle", [](const auto&, auto&) {
      return superroc::server::HttpResponse{
          .headers = {{"Content-Type", "text/event-stream"}},
          .streaming_body =
              [](const auto& write) {
                (void)write("data: first\n\n");
                std::this_thread::sleep_for(std::chrono::milliseconds(90));
                (void)write("data: last\n\n");
                (void)write("data: [DONE]\n\n");
              },
      };
    });
    server.add("POST", "/sse-idle-data", [](const auto&, auto&) {
      return superroc::server::HttpResponse{
          .headers = {{"Content-Type", "text/event-stream"}},
          .streaming_body =
              [](const auto& write) {
                (void)write("data: first\n\n");
                std::this_thread::sleep_for(std::chrono::milliseconds(90));
                (void)write("data: last\n\n");
                (void)write("data: [DONE]\n\n");
              },
          .sse_heartbeat_payload = "data: {\"keepalive\":true}\n\n",
      };
    });
    server.add("POST", "/sse-finish", [](const auto& request, auto&) {
      return superroc::server::HttpResponse{
          .headers = {{"Content-Type", "text/event-stream"}},
          .streaming_body = [fail = !request.body.empty()](const auto& write) {
            (void)write("data: first\n\n");
            if (fail)
              throw std::runtime_error("injected SSE failure");
            (void)write("data: [DONE]\n\n");
          }};
    });
    std::string error;
    assert(server.start(&error));
    worker = std::jthread([this, handle_signals] {
      server.run(handle_signals);
      run_finished.release();
    });
  }
  ~RunningServer() {
    server.stop();
    worker.join();
  }

  int Connect(const std::string& peer = "127.0.0.1") {
    sockaddr_storage address{};
    socklen_t length = 0;
    auto* ipv4 = reinterpret_cast<sockaddr_in*>(&address);
    auto* ipv6 = reinterpret_cast<sockaddr_in6*>(&address);
    if (::inet_pton(AF_INET, peer.c_str(), &ipv4->sin_addr) == 1) {
      ipv4->sin_family = AF_INET;
      ipv4->sin_port = htons(server.port());
      length = sizeof(*ipv4);
    } else {
      assert(::inet_pton(AF_INET6, peer.c_str(), &ipv6->sin6_addr) == 1);
      ipv6->sin6_family = AF_INET6;
      ipv6->sin6_port = htons(server.port());
      length = sizeof(*ipv6);
    }
    const int fd = ::socket(address.ss_family, SOCK_STREAM, 0);
    assert(fd >= 0);
    const timeval timeout{3, 0};
    assert(::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout,
                        sizeof(timeout)) == 0);
    assert(::connect(fd, reinterpret_cast<const sockaddr*>(&address), length) ==
           0);
    return fd;
  }
  std::string Send(std::string_view request, bool half_close = false,
                   const std::string& peer = "127.0.0.1") {
    const int fd = Connect(peer);
    while (!request.empty()) {
      const auto count =
          ::send(fd, request.data(), request.size(), MSG_NOSIGNAL);
      assert(count > 0);
      request.remove_prefix(static_cast<std::size_t>(count));
    }
    // A half-close allows malformed/truncated-body tests to complete without
    // timing-dependent sleeps.
    if (half_close)
      ::shutdown(fd, SHUT_WR);
    std::string response;
    char buffer[4096];
    for (;;) {
      const auto count = ::read(fd, buffer, sizeof(buffer));
      assert(count >= 0);
      if (count == 0) {
        break;
      }
      response.append(buffer, static_cast<std::size_t>(count));
    }
    ::close(fd);
    return response;
  }

  std::string Post(std::string_view path, std::string_view body) {
    return Send("POST " + std::string(path) + " HTTP/1.1\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + std::string(body));
  }

  std::shared_ptr<FakeBackend> backend;
  HttpServer server;
  std::binary_semaphore run_finished{0};
  std::jthread worker;
};

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

void ExpectStatus(const std::string& response, int status) {
  if (!response.starts_with("HTTP/1.1 " + std::to_string(status) + " ")) {
    std::cerr << response << '\n';
    std::abort();
  }
}

void TestAuthorization() {
  RunningServer secured({.api_key = "test-secret"});
  for (const std::string path :
       {"/health", "/ready", "/v1/models", "/v1/chat/completions",
        "/v1/responses", "/v1/messages", "/v1/audio/speech",
        "/v1/audio/transcriptions", "/v1/video/generations", "/echo"}) {
    ExpectStatus(secured.Send("POST " + path + " HTTP/1.1\r\n\r\n"), 401);
  }
  for (const std::string header :
       {"", "Authorization: Bearer wrong\r\n",
        "Authorization: Basic test-secret\r\n",
        "Authorization: Bearer test-secret\r\nAuthorization: Bearer "
        "test-secret\r\n"}) {
    const auto response =
        secured.Send("GET /v1/models HTTP/1.1\r\n" + header + "\r\n");
    ExpectStatus(response, 401);
    assert(response.find("WWW-Authenticate: Bearer") != std::string::npos);
    assert(response.find("test-secret") == std::string::npos);
  }
  assert(secured.backend->calls == 0);
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\naUtHoRiZaTiOn: bEaReR  "
                            "test-secret\r\n\r\n"),
               200);
  ExpectStatus(secured.Send("OPTIONS /v1/chat/completions HTTP/1.1\r\n\r\n"),
               204);
  const std::string body = R"({"prompt":"hi","max_tokens":1})";
  ExpectStatus(secured.Send("POST /v1/completions HTTP/1.1\r\nAuthorization: "
                            "Bearer test-secret\r\n"
                            "Content-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body),
               200);
  assert(secured.backend->calls == 1);
}

// The `x-api-key` header is an alternative credential with the same
// SHA-256 + constant-time comparison, and either header's valid credential
// authorizes when both are present. Health and readiness answer without a
// key so probe configuration works unmodified.
void TestApiKeyHeaderAndProbes() {
  RunningServer secured({.api_key = "test-secret"});
  // Probe routes need no key at all, with or without credentials.
  for (const std::string path : {"/health", "/v1/health", "/healthz", "/ready",
                                 "/v1/ready", "/readyz"}) {
    ExpectStatus(secured.Send("GET " + path + " HTTP/1.1\r\n\r\n"), 200);
    ExpectStatus(
        secured.Send("GET " + path + " HTTP/1.1\r\nx-api-key: wrong\r\n\r\n"),
        200);
  }
  // A valid `x-api-key` authorizes like a bearer token.
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\nx-api-key: "
                            "test-secret\r\n\r\n"),
               200);
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\nX-API-KEY:  "
                            "test-secret\r\n\r\n"),
               200);
  // Wrong, empty and duplicated keys are rejected.
  for (const std::string header :
       {"x-api-key: wrong\r\n", "x-api-key: \r\n",
        "x-api-key: test-secret\r\nx-api-key: test-secret\r\n"}) {
    const auto response =
        secured.Send("GET /v1/models HTTP/1.1\r\n" + header + "\r\n");
    ExpectStatus(response, 401);
    assert(response.find("WWW-Authenticate: Bearer") != std::string::npos);
    assert(response.find("test-secret") == std::string::npos);
  }
  // Either valid credential is enough when both headers are present.
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer "
                            "wrong\r\nx-api-key: test-secret\r\n\r\n"),
               200);
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer "
                            "test-secret\r\nx-api-key: wrong\r\n\r\n"),
               200);
  // Neither credential valid: rejected, and a Basic scheme does not leak the
  // key through the comparison order.
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\nAuthorization: Basic "
                            "test-secret\r\nx-api-key: wrong\r\n\r\n"),
               401);
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer "
                            "wrong\r\nx-api-key: wrong\r\n\r\n"),
               401);
  assert(secured.backend->calls == 0);
}

// CORS headers are opt-in (SEC-A-01): absent unless cors_origin is set, and
// a handler exception's text never reaches the client (U-02).
void TestCorsAndInternalErrors() {
  {
    RunningServer server;
    const auto health = server.Send("GET /health HTTP/1.1\r\n\r\n");
    ExpectStatus(health, 200);
    assert(health.find("Access-Control-Allow-Origin") == std::string::npos);
    const auto preflight =
        server.Send("OPTIONS /v1/chat/completions HTTP/1.1\r\n\r\n");
    ExpectStatus(preflight, 204);
    assert(preflight.find("Access-Control-Allow-Origin") == std::string::npos);

    server.server.add("GET", "/throw",
                      [](const auto&, auto&) -> superroc::server::HttpResponse {
                        throw std::runtime_error("secret /path");
                      });
    const auto failed = server.Send("GET /throw HTTP/1.1\r\n\r\n");
    ExpectStatus(failed, 500);
    const auto body = failed.substr(failed.find("\r\n\r\n") + 4);
    assert(body.find("secret") == std::string::npos);
    assert(body.find("/path") == std::string::npos);
    assert(body.find("\"message\":\"internal server error\"") !=
           std::string::npos);
  }
  {
    RunningServer server({.cors_origin = "https://example.test"});
    const auto health = server.Send("GET /health HTTP/1.1\r\n\r\n");
    ExpectStatus(health, 200);
    assert(
        health.find("Access-Control-Allow-Origin: https://example.test\r\n") !=
        std::string::npos);
    assert(health.find("Vary: Origin\r\n") != std::string::npos);
    const auto preflight =
        server.Send("OPTIONS /v1/chat/completions HTTP/1.1\r\n\r\n");
    ExpectStatus(preflight, 204);
    assert(preflight.find(
               "Access-Control-Allow-Origin: https://example.test\r\n") !=
           std::string::npos);
    assert(preflight.find("Access-Control-Allow-Headers: Content-Type, "
                          "Authorization, Range\r\n") != std::string::npos);
    // The headers that a browser client asks for are the ones it may send.
    const auto asked = server.Send(
        "OPTIONS /v1/chat/completions HTTP/1.1\r\n"
        "Access-Control-Request-Headers: authorization,x-stainless-lang\r\n"
        "\r\n");
    ExpectStatus(asked, 204);
    assert(asked.find("Access-Control-Allow-Headers: "
                      "authorization,x-stainless-lang\r\n") !=
           std::string::npos);
    assert(asked.find("Range") == std::string::npos);
    const auto odd = server.Send(
        "OPTIONS /v1/chat/completions HTTP/1.1\r\n"
        "Access-Control-Request-Headers: a;b=\"c\"\r\n\r\n");
    assert(odd.find("Access-Control-Allow-Headers: Content-Type, "
                    "Authorization, Range\r\n") != std::string::npos);
  }
}

// Clients of the /api/* dialect ask with these whether a server is there.
void TestServerIsThere() {
  RunningServer server({.api_key = "secret"});
  const auto root = server.Send("GET / HTTP/1.1\r\n\r\n");
  ExpectStatus(root, 200);
  assert(root.find("Content-Type: text/plain") != std::string::npos);
  assert(root.ends_with("\r\n\r\nSuper Roc is running"));
  const auto head = server.Send("HEAD / HTTP/1.1\r\n\r\n");
  ExpectStatus(head, 200);
  assert(head.find("Content-Length: 20\r\n") != std::string::npos);
  assert(head.ends_with("\r\n\r\n"));
  ExpectStatus(server.Send("HEAD /api/tags HTTP/1.1\r\n\r\n"), 401);
  for (const std::string path : {"/api/tags", "/api/version"}) {
    const auto reply = server.Send(
        "HEAD " + path + " HTTP/1.1\r\nAuthorization: Bearer secret\r\n\r\n");
    ExpectStatus(reply, 200);
    assert(reply.ends_with("\r\n\r\n"));
    assert(reply.find("Content-Length: 0") == std::string::npos);
  }
  const auto missing = server.Send(
      "HEAD /nothing HTTP/1.1\r\nAuthorization: Bearer secret\r\n\r\n");
  ExpectStatus(missing, 404);
  assert(missing.ends_with("\r\n\r\n"));
}

struct CapturedLogs {
  std::string text;
  std::string request_id;
};

// Drives one pass of traffic at a fixed verbosity. The process-wide filter is
// shared by every test in this binary, so the previous level is restored.
CapturedLogs CaptureTraffic(LogLevel level) {
  const LogLevel previous = Logger::Level();
  Logger::SetLevel(level);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  CapturedLogs captured;
  {
    RunningServer server;
    ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
    const auto response = server.Post(
        "/v1/chat/completions?private-query",
        R"({"model":"test","messages":[{"role":"user","content":"private-prompt"}],"stream":true})");
    ExpectStatus(response, 200);
    const auto header = response.find("X-Request-ID: ");
    assert(header != std::string::npos);
    const auto begin = header + std::string("X-Request-ID: ").size();
    captured.request_id =
        response.substr(begin, response.find("\r\n", begin) - begin);

    const auto failed = server.Post("/stream-error", "");
    ExpectStatus(failed, 200);
    assert(failed.find("first chunk") != std::string::npos);
    assert(failed.find("HTTP/1.1", 1) == std::string::npos);

    ExpectStatus(server.Send("GET /not-a-route HTTP/1.1\r\n\r\n"), 404);
  }
  Logger::Info("test", "escaped\n\x1b[31m");
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous);
  captured.text = output.str();
  return captured;
}

// A server's own thinking limit above the reply length never acts, and the
// thought takes the whole reply: 5 of 8 replies of Flint 1.1 were empty with
// --reasoning-budget 8000 and "max_tokens": 6000.
void TestServerThinkingLimitLeavesRoom() {
  std::ostringstream output;
  std::streambuf* const previous_sink = std::clog.rdbuf(output.rdbuf());
  const LogLevel previous = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  {
    RunningServer server;
    server.backend->reasoning.budget_tokens = 8000;
    struct Route {
      std::string_view path;
      std::string_view body;
      std::string_view length;
    };
    constexpr Route kRoutes[] = {
        {"/v1/chat/completions",
         R"({"model":"test","messages":[{"role":"user","content":"hi"}]})",
         "max_tokens"},
        {"/v1/chat/completions",
         R"({"model":"test","messages":[{"role":"user","content":"hi"}]})",
         "max_completion_tokens"},
        {"/v1/responses", R"({"input":"hi"})", "max_output_tokens"},
        {"/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})",
         "max_tokens"},
        {"/api/chat",
         R"({"model":"test","messages":[{"role":"user","content":"hi"}]})",
         "num_predict"}};
    const auto limit = [&](const Route& route, std::size_t length,
                           std::string_view field = {},
                           std::string_view value = {}) {
      auto body = superroc::json::parse(std::string(route.body));
      if (route.length == "num_predict") {
        body["stream"] = false;
        body["options"] = superroc::json::Value::object();
        body["options"]["num_predict"] = length;
      } else {
        body[std::string(route.length)] = length;
      }
      if (!field.empty())
        body[std::string(field)] = superroc::json::parse(std::string(value));
      ExpectStatus(server.Post(std::string(route.path), body.dump()), 200);
      const auto call = server.backend->LastCall();
      assert(call.max_tokens == length);
      return call.chat.reasoning.budget_tokens;
    };
    for (const Route& route : kRoutes) {
      // A quarter of the reply, 256 to 2048 tokens, stays for the answer.
      assert(limit(route, 6000) == std::size_t{4500});
      assert(limit(route, 512) == std::size_t{256});
      assert(limit(route, 1000) == std::size_t{744});
      assert(limit(route, 9000) == std::size_t{6952});
      // The limit acts in time as it is, or no share of the reply is enough.
      assert(limit(route, 10048) == std::size_t{8000});
      assert(limit(route, 32000) == std::size_t{8000});
      assert(limit(route, 511) == std::size_t{8000});
      // What the client asks for is not touched; -1 asks for the server's.
      const std::string_view own =
          route.path == "/v1/messages" ? "thinking" : "reasoning_budget_tokens";
      const auto wish = [&](std::string_view tokens) {
        return own == "thinking" ? R"({"type":"enabled","budget_tokens":)" +
                                       std::string(tokens) + "}"
                                 : std::string(tokens);
      };
      assert(limit(route, 6000, own, wish("7000")) == std::size_t{7000});
      assert(limit(route, 6000, own, wish("100")) == std::size_t{100});
      if (own != "thinking")
        assert(limit(route, 6000, own, "-1") == std::size_t{4500});
    }
    // The server's own reply length counts where the request names none.
    const auto open = [&](const Route& route) {
      auto body = superroc::json::parse(std::string(route.body));
      body["stream"] = false;
      ExpectStatus(server.Post(std::string(route.path), body.dump()), 200);
      return server.backend->LastCall().chat.reasoning.budget_tokens;
    };
    for (const Route& route : kRoutes)
      assert(open(route) == std::size_t{8000});
    server.backend->defaults.max_tokens = 6000;
    for (const Route& route : kRoutes) {
      assert(open(route) == std::size_t{4500});
      assert(limit(route, 2000) == std::size_t{1500});
      assert(limit(route, 32000) == std::size_t{8000});
    }
    server.backend->defaults.max_tokens = 0;
    // With thinking off and without a limit of the server everything stays as
    // it was.
    assert(limit(kRoutes[0], 6000, "enable_thinking", "false") ==
           std::size_t{8000});
    // A limit of nothing is thinking off, not a limit.
    server.backend->reasoning.budget_tokens = 0;
    assert(!limit(kRoutes[0], 6000));
    assert(server.backend->LastCall().chat.reasoning.enabled == false);
    server.backend->reasoning.budget_tokens.reset();
    assert(!limit(kRoutes[0], 6000));
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous);
  // The completed line of a reply says it, and only where it happened.
  const std::string log = output.str();
  const auto count = [&](std::string_view text) {
    std::size_t found = 0;
    for (auto at = log.find(text); at != std::string::npos;
         at = log.find(text, at + 1))
      ++found;
    return found;
  };
  assert(count("reasoning_budget=4500 reasoning_budget_shortened_from=8000") ==
         9 + 5);
  assert(count("shortened_from=") == 9 + 5 + 4 * 5);
}

void TestRequestLogging() {
  const CapturedLogs info = CaptureTraffic(LogLevel::kInfo);
  const std::string& log = info.text;
  assert(log.find("request=" + info.request_id + " event=received") !=
         std::string::npos);
  assert(log.find("request=" + info.request_id + " event=completed") !=
         std::string::npos);
  assert(log.find("cache=memory") != std::string::npos);
  assert(log.find("acceptance_pct=50.0") != std::string::npos);
  assert(log.find("rss_mib=") != std::string::npos);
  // The request log line names the canonical cache mode of the server.
  const char* canonical_env = std::getenv("SUPERROC_CANONICAL_CACHE");
  const bool canonical_on =
      canonical_env != nullptr && std::string(canonical_env) == "1";
  assert((log.find("canonical=1") != std::string::npos) == canonical_on);
  assert(log.find("error_code=server_exception") != std::string::npos);
  // A successful poll is quiet at the default level, and so is the received
  // line for a GET that is not on the inference list.
  assert(log.find("path=/health") == std::string::npos);
  // Statuses never are: 4xx keeps escalating to WARN under any filter.
  assert(log.find("path=/not-a-route status=404") != std::string::npos);
  assert(log.find("[WARN]") != std::string::npos);
  assert(log.find("private-query") == std::string::npos);
  assert(log.find("private-prompt") == std::string::npos);
  assert(log.find("escaped\\x0a\\x1b[31m") != std::string::npos);
  // The startup confirmation is INFO-tier, so the default level reports it.
  // TestQuietTiersSuppressLifecycle covers the tiers that do not.
  assert(log.find("event=listening") != std::string::npos);

  const CapturedLogs debug = CaptureTraffic(LogLevel::kDebug);
  assert(debug.text.find("[DEBUG]") != std::string::npos);
  assert(debug.text.find("event=received method=GET path=/health") !=
         std::string::npos);
  assert(debug.text.find("path=/health status=200") != std::string::npos);
  // Debug adds lines; it must not downgrade an inference completion to DEBUG,
  // nor pull a refused 4xx back under the threshold.
  assert(debug.text.find("[INFO] [http] request=" + debug.request_id +
                         " event=completed") != std::string::npos);
  assert(debug.text.find("path=/not-a-route status=404") != std::string::npos);
  // The higher tier must still hide every byte of the request.
  assert(debug.text.find("private-query") == std::string::npos);
  assert(debug.text.find("private-prompt") == std::string::npos);
  // Options are echoed by `superroc serve`, not by the HTTP layer itself.
  assert(debug.text.find("event=options") == std::string::npos);
}

std::string ResponseRequestId(const std::string& response) {
  const auto header = response.find("X-Request-ID: ");
  assert(header != std::string::npos);
  const auto begin = header + std::string("X-Request-ID: ").size();
  return response.substr(begin, response.find("\r\n", begin) - begin);
}

// The body of a chunked HTTP/1.1 response, as the client reassembles it.
std::string ChunkedBody(const std::string& response) {
  std::size_t cursor = response.find("\r\n\r\n");
  assert(cursor != std::string::npos);
  cursor += 4;
  std::string body;
  for (;;) {
    const auto line_end = response.find("\r\n", cursor);
    assert(line_end != std::string::npos);
    const auto size =
        std::stoul(response.substr(cursor, line_end - cursor), nullptr, 16);
    if (size == 0) {
      return body;
    }
    body += response.substr(line_end + 2, size);
    cursor = line_end + 2 + size + 2;
  }
}

// `--trace` keeps what a text request carried in and out under the id the
// logs name. Polls, other routes and unauthenticated requests stay out.
void TestContentTrace() {
  namespace fs = std::filesystem;
  using superroc::server::Trace;
  const auto path =
      fs::temp_directory_path() /
      ("superroc-trace-test-" + std::to_string(::getpid()) + ".jsonl");
  fs::remove(path);
  assert(!Trace::Open(path.string()).has_value());
  std::string plain_id;
  std::string stream_id;
  std::string stream_wire;
  std::string invalid_id;
  {
    RunningServer server(
        {.api_key = "test-secret",
         .sse_heartbeat_interval = std::chrono::milliseconds(5)});
    server.backend->SetOutput("<tool_call>leak");
    const auto post = [&](std::string_view route, std::string_view body,
                          bool authorized = true) {
      return server.Send(
          "POST " + std::string(route) + " HTTP/1.1\r\n" +
          (authorized ? "Authorization: Bearer test-secret\r\n" : "") +
          "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" +
          std::string(body));
    };
    const auto plain = post("/v1/completions",
                            R"({"prompt":"private-prompt","max_tokens":8})");
    ExpectStatus(plain, 200);
    plain_id = ResponseRequestId(plain);
    // The id is bound where the backend generates, so the scheduler's record
    // can name it.
    assert(server.backend->LastCall().trace_request == plain_id);
    // Admission commits the stream before a slow first token, so keepalives
    // reach the client and must reach the trace too.
    server.backend->admit = true;
    server.backend->token_delay = std::chrono::milliseconds(40);
    const auto streamed =
        post("/v1/completions",
             R"({"prompt":"streamed-prompt","max_tokens":8,"stream":true})");
    ExpectStatus(streamed, 200);
    stream_id = ResponseRequestId(streamed);
    stream_wire = ChunkedBody(streamed);
    // Completions keepalives are empty-text data chunks, not SSE comments:
    // one lands before the delayed first token.
    const auto keepalive = stream_wire.find("\"text\":\"\"");
    assert(keepalive != std::string::npos);
    assert(keepalive < stream_wire.find("<tool_call>leak"));
    assert(stream_wire.find(": ping") == std::string::npos);
    assert(server.backend->LastCall().trace_request == stream_id);
    const auto invalid = post("/v1/completions", "{");
    ExpectStatus(invalid, 400);
    invalid_id = ResponseRequestId(invalid);
    ExpectStatus(
        post("/v1/completions", R"({"prompt":"unauthorized-prompt"})", false),
        401);
    ExpectStatus(post("/echo", "echo-body"), 200);
    ExpectStatus(server.Send("GET /health HTTP/1.1\r\nAuthorization: Bearer "
                             "test-secret\r\n\r\n"),
                 200);
  }
  Trace::Close();

  assert((fs::status(path).permissions() & fs::perms::all) ==
         (fs::perms::owner_read | fs::perms::owner_write));
  std::vector<superroc::json::Value> records;
  {
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
      assert(line.find("unauthorized-prompt") == std::string::npos);
      assert(line.find("echo-body") == std::string::npos);
      records.push_back(superroc::json::parse(line));
    }
  }
  fs::remove(path);
  assert(records.size() == 6);
  const auto record =
      [&](std::string_view event,
          const std::string& id) -> const superroc::json::Value& {
    for (const auto& candidate : records) {
      if (candidate.member_str("event") == event &&
          candidate.member_str("request") == id) {
        assert(!candidate.member_str("time").empty());
        return candidate;
      }
    }
    std::abort();
  };

  const auto& request = record("request", plain_id);
  assert(request.member_str("method") == "POST");
  assert(request.member_str("path") == "/v1/completions");
  assert(request.member_str("body") ==
         R"({"prompt":"private-prompt","max_tokens":8})");
  const auto& reply = record("response", plain_id);
  assert(reply.member_size("status") == 200);
  assert(reply.member_str("outcome") == "completed");
  assert(!reply.find("stream")->as_bool());
  const auto body = superroc::json::parse(reply.member_str("body"));
  assert(body.find("choices")->items()[0].member_str("text") ==
         "<tool_call>leak");

  assert(
      record("request", stream_id).member_str("body").find("streamed-prompt") !=
      std::string::npos);
  const auto& streamed = record("response", stream_id);
  assert(streamed.find("stream")->as_bool());
  assert(streamed.member_str("body") == stream_wire);
  assert(stream_wire.find("<tool_call>leak") != std::string::npos);

  assert(record("request", invalid_id).member_str("body") == "{");
  assert(record("response", invalid_id).member_size("status") == 400);
}

// The threshold covers the lifecycle lines too: `--log-level=warn|error` boots
// and stops without a word, which docs/SERVER.md states, while an escalation
// keeps its own tier and a filtered INFO receipt line never reaches the log.
void TestQuietTiersSuppressLifecycle() {
  const CapturedLogs warn = CaptureTraffic(LogLevel::kWarn);
  assert(warn.text.find("event=listening") == std::string::npos);
  assert(warn.text.find("event=received") == std::string::npos);
  assert(warn.text.find("path=/not-a-route status=404") != std::string::npos);

  const CapturedLogs error = CaptureTraffic(LogLevel::kError);
  assert(error.text.find("event=listening") == std::string::npos);
  assert(error.text.find("event=received") == std::string::npos);
  assert(error.text.find("path=/not-a-route status=404") == std::string::npos);
}

void TestLogLevelFilter() {
  const LogLevel previous = Logger::Level();
  assert(previous == LogLevel::kInfo);

  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  Logger::SetLevel(LogLevel::kError);
  Logger::Debug("probe", "hidden-debug");
  Logger::Info("probe", "hidden-info");
  Logger::Warn("probe", "hidden-warn");
  Logger::Error("probe", "visible-error");
  // The printf-style entry point the imported runtime uses has to
  // filter before it formats: an INFO loader line stays silent at an absolute
  // threshold while an ERROR line survives.
  Logger::LogFormatted(LogLevel::kInfo, "ds4", "hidden-ds4-info %d", 1);
  Logger::LogFormatted(LogLevel::kError, "ds4", "visible-ds4-error %d", 2);
  Logger::LogRequest("r-quiet", "GET", "/health", 200, 1.0, "", "completed",
                     LogLevel::kDebug);
  Logger::LogRequest("r-404", "GET", "/missing", 404, 1.0);
  Logger::LogRequest("r-500", "POST", "/boom", 500, 1.0);
  Logger::SetLevel(LogLevel::kWarn);
  Logger::Debug("probe", "still-hidden-debug");
  Logger::Warn("probe", "visible-at-warn");
  Logger::LogFormatted(LogLevel::kInfo, "ds4", "still-hidden-ds4-info");
  Logger::LogFormatted(LogLevel::kWarn, "ds4", "visible-ds4-warn");
  Logger::LogRequest("r-404b", "GET", "/missing", 404, 1.0);
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous);

  const std::string log = output.str();
  assert(log.find("hidden-debug") == std::string::npos);
  assert(log.find("hidden-info") == std::string::npos);
  assert(log.find("hidden-warn") == std::string::npos);
  assert(log.find("still-hidden-debug") == std::string::npos);
  assert(log.find("hidden-ds4-info") == std::string::npos);
  assert(log.find("still-hidden-ds4-info") == std::string::npos);
  assert(log.find("visible-error") != std::string::npos);
  assert(log.find("visible-at-warn") != std::string::npos);
  assert(log.find("visible-ds4-error 2") != std::string::npos);
  assert(log.find("visible-ds4-warn") != std::string::npos);
  assert(log.find("[DEBUG]") == std::string::npos);
  // A poll that is quiet by default stays filtered, while an escalation keeps
  // its own tier: `--log-level error` means errors only, not "hide failures".
  assert(log.find("request=r-quiet event=completed") == std::string::npos);
  assert(log.find("request=r-404 event=completed") == std::string::npos);
  assert(log.find("request=r-500 event=completed") != std::string::npos);
  assert(log.find("request=r-404b event=completed") != std::string::npos);
  assert(Logger::Level() == LogLevel::kInfo);
}

void TestLogLevelNames() {
  assert(LogLevelFromName("debug") == LogLevel::kDebug);
  assert(LogLevelFromName("info") == LogLevel::kInfo);
  assert(LogLevelFromName("warn") == LogLevel::kWarn);
  assert(LogLevelFromName("error") == LogLevel::kError);
  assert(!LogLevelFromName("trace").has_value());
  assert(!LogLevelFromName("DEBUG").has_value());
  assert(!LogLevelFromName("").has_value());
  assert(LogLevelName(LogLevel::kDebug) == "debug");
  assert(LogLevelName(LogLevel::kError) == "error");
}

void TestFramingAndMetrics() {
  RunningServer server({.max_request_body_bytes = 8192});
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  for (const std::string header :
       {"Content-Length: nope", "Content-Length: -1", "Content-Length: 4junk",
        "Content-Length: 18446744073709551616",
        "Content-Length: 4\r\nContent-Length: 3", "Transfer-Encoding: chunked",
        "broken-header", "Transfer-Encoding : chunked", "Content-Length\t: 5",
        "X-Test: one\r\n folded", "Bad Name: x"}) {
    ExpectStatus(server.Send("POST /echo HTTP/1.1\r\n" + header + "\r\n\r\n"),
                 400);
  }
  ExpectStatus(server.Send("POST /echo\r\n\r\n"), 400);
  ExpectStatus(server.Send("POST /echo HTTP/1.1 extra\r\n\r\n"), 400);
  ExpectStatus(
      server.Send("POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nx", true),
      400);
  ExpectStatus(
      server.Send("POST /echo HTTP/1.1\r\nContent-Length: 8193\r\n\r\n"), 413);
  const std::string payload(5000, 'x');
  const auto echo = server.Send(
      "POST /echo HTTP/1.1\r\nContent-Length: 5000\r\nContent-Length: "
      "5000\r\n\r\n" +
      payload);
  ExpectStatus(echo, 200);
  assert(echo.substr(echo.find("\r\n\r\n") + 4) == payload);

  const std::string body = R"({"prompt":"hi","n_predict":1})";
  const auto response =
      server.Send("POST /completion HTTP/1.1\r\nContent-Length: " +
                  std::to_string(body.size()) + "\r\n\r\n" + body);
  ExpectStatus(response, 200);
  const auto parsed =
      superroc::json::parse(response.substr(response.find("\r\n\r\n") + 4));
  const auto* timings = parsed.find("timings");
  assert(timings != nullptr);
  assert(timings->member_double("prompt_n") == 2);
  assert(timings->member_double("cache_n") == 8);
  assert(timings->member_double("prompt_per_second") == 500);
  assert(timings->member_double("prompt_per_token_ms") == 2);
}

// curl sends "Expect: 100-continue" before a body over 1 MiB and waits for
// the interim response; without it, every large upload stalls for a second.
void TestExpectContinue() {
  RunningServer server({.max_request_body_bytes = 8192});
  for (const std::string expect :
       {"Expect: 100-continue", "expect: 100-Continue"}) {
    const int fd = server.Connect();
    const std::string head =
        "POST /echo HTTP/1.1\r\n" + expect + "\r\nContent-Length: 5\r\n\r\n";
    assert(::send(fd, head.data(), head.size(), MSG_NOSIGNAL) ==
           static_cast<ssize_t>(head.size()));
    // The interim response arrives before any body byte is sent.
    const std::string_view interim = "HTTP/1.1 100 Continue\r\n\r\n";
    std::string response;
    char buffer[4096];
    while (response.size() < interim.size()) {
      const auto count = ::read(fd, buffer, interim.size() - response.size());
      assert(count > 0);
      response.append(buffer, static_cast<std::size_t>(count));
    }
    assert(response == interim);
    assert(::send(fd, "hello", 5, MSG_NOSIGNAL) == 5);
    response.clear();
    for (;;) {
      const auto count = ::read(fd, buffer, sizeof(buffer));
      assert(count >= 0);
      if (count == 0)
        break;
      response.append(buffer, static_cast<std::size_t>(count));
    }
    ::close(fd);
    ExpectStatus(response, 200);
    assert(response.substr(response.find("\r\n\r\n") + 4) == "hello");
  }
  // An oversized body gets its final status instead of the interim one.
  ExpectStatus(server.Send("POST /echo HTTP/1.1\r\nExpect: 100-continue\r\n"
                           "Content-Length: 8193\r\n\r\n"),
               413);
}

void TestFallbackBackendMetrics() {
  namespace metrics = superroc::server::detail;
  RunningServer server;
  struct Endpoint {
    const char* path;
    const char* body;
  };
  for (const auto& endpoint : {
           Endpoint{"/v1/chat/completions",
                    R"({"messages":[{"role":"user","content":"hi"}]})"},
           Endpoint{"/v1/completions", R"({"prompt":"hi"})"},
           Endpoint{"/v1/responses", R"({"input":"hi"})"},
       }) {
    for (const bool stream : {false, true}) {
      const auto prompt_before = metrics::TotalPromptTokens().load();
      const auto generated_before = metrics::TotalGenTokens().load();
      const auto cached_before = metrics::TotalCachedPromptTokens().load();
      const auto rounds_before = metrics::TotalDraftRounds().load();
      const auto drafts_before = metrics::TotalDraftTokens().load();
      const auto accepted_before = metrics::TotalDraftAcceptedTokens().load();
      const auto prompt_seconds_before = metrics::TotalPromptSeconds().load();
      const auto gen_seconds_before = metrics::TotalGenSeconds().load();
      auto body = superroc::json::parse(endpoint.body);
      body["model"] = "test";
      body["stream"] = stream;
      ExpectStatus(server.Post(endpoint.path, body.dump()), 200);
      const auto response = server.Send("GET /metrics HTTP/1.1\r\n\r\n");
      ExpectStatus(response, 200);
      // The backend reports 10 prompt tokens, of which 8 were cached.
      assert(response.find("llamacpp:prompt_tokens_total " +
                           std::to_string(prompt_before + 2) + "\n") !=
             std::string::npos);
      assert(response.find("llamacpp:prompt_tokens_cached_total " +
                           std::to_string(cached_before + 8) + "\n") !=
             std::string::npos);
      assert(response.find("llamacpp:spec_decode_num_drafts_total " +
                           std::to_string(rounds_before + 2) + "\n") !=
             std::string::npos);
      assert(response.find("llamacpp:spec_decode_num_draft_tokens_total " +
                           std::to_string(drafts_before + 8) + "\n") !=
             std::string::npos);
      assert(response.find("llamacpp:spec_decode_num_accepted_tokens_total " +
                           std::to_string(accepted_before + 4) + "\n") !=
             std::string::npos);
      assert(metrics::TotalPromptSeconds().load() - prompt_seconds_before >
                 0.0039 &&
             metrics::TotalGenSeconds().load() - gen_seconds_before > 0.0019);
      assert(metrics::MaxSequenceTokens().load() >= 11);
      assert(response.find("llamacpp:tokens_predicted_total " +
                           std::to_string(generated_before + 1) + "\n") !=
             std::string::npos);
    }
  }
  struct Case {
    std::size_t prefill, cached;
    bool cancelled;
    std::size_t expected_prompt;
  };
  for (const auto& test : {
           Case{6, 4, false, 6},
           Case{0, 4, false, 6},
           Case{0, 10, false, 0},
           Case{0, 20, false, 0},
           Case{0, 0, true, 0},
           Case{3, 0, true, 3},
       }) {
    const auto prompt_before = metrics::TotalPromptTokens().load();
    const auto generated_before = metrics::TotalGenTokens().load();
    TextGenerationBackend::Result result;
    result.prompt_tokens = 10;
    result.cached_prompt_tokens = test.cached;
    result.prefill_tokens = test.prefill;
    result.completion_tokens = 2;
    result.cancelled = test.cancelled;
    superroc::server::RecordServerMetrics(result);
    assert(metrics::TotalPromptTokens().load() ==
           prompt_before + test.expected_prompt);
    assert(metrics::TotalGenTokens().load() == generated_before + 2);
  }
}

// /props reports what the server runs, as llama-server's does, so a client
// can record which model, build and settings answered it.
void TestLlamaProps() {
  RunningServer server;
  const auto props = [&](const std::string& path) {
    const auto response = server.Send("GET " + path + " HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 200);
    return superroc::json::parse(
        response.substr(response.find("\r\n\r\n") + 4));
  };

  // Nothing is invented for what the backend does not report.
  const auto bare = props("/props");
  assert(bare.member_str("model") == "test");
  assert(bare.member_str("model_alias") == "test");
  assert(!bare.contains("model_path"));
  assert(!bare.contains("build_info"));
  assert(!bare.contains("total_slots"));
  // The canonical cache switch is reported, so a client can record which
  // mode answered it.
  const char* canonical_env = std::getenv("SUPERROC_CANONICAL_CACHE");
  const bool canonical_expected =
      canonical_env != nullptr && std::string(canonical_env) == "1";
  assert(bare.contains("canonical_cache"));
  assert(bare.find("canonical_cache")->as_bool() == canonical_expected);
  const auto* generation = bare.find("default_generation_settings");
  assert(generation != nullptr && generation->member_size("n_ctx") == 65536);
  const auto* params = generation->find("params");
  assert(params->contains("temperature"));
  assert(params->find("n_predict")->as_double() == -1.0);
  assert(params->find("max_tokens")->as_double() == -1.0);
  assert(!bare.find("modalities")->find("vision")->as_bool(true));
  assert(!bare.contains("chat_template_caps"));

  server.backend->served_path = "/models/model-00001-of-00002.gguf";
  server.backend->served_build = "0.2.0 (abc1234)";
  server.backend->sessions.resize(2);
  server.backend->image_support = true;
  server.backend->defaults.max_tokens = 512;
  server.backend->reasoning.maker =
      &superroc::MakerProfileOf(superroc::MakerModel::kNemoChonk);
  const auto full = props("/props");
  assert(full.member_str("model_path") == "model-00001-of-00002.gguf");
  assert(full.member_str("model_path").find('/') == std::string::npos);
  assert(full.member_str("build_info") == "0.2.0 (abc1234)");
  assert(full.member_size("total_slots") == 2);
  assert(full.find("default_generation_settings")
             ->find("params")
             ->member_size("n_predict") == 512);
  assert(full.find("modalities")->find("vision")->as_bool());
  const auto* levels =
      full.find("chat_template_caps")->find("reasoning_effort_levels");
  assert(levels->is_array() && levels->size() == 3);
  assert(levels->items()[0].str() == "low");
  assert(levels->items()[1].str() == "high");
  assert(levels->items()[2].str() == "max");
  assert(!bare.contains("reasoning"));

  // How the model thinks, for every kind of model.
  using superroc::MakerModel;
  const auto caps = [&](MakerModel model) {
    server.backend->reasoning.maker = &superroc::MakerProfileOf(model);
    const auto reply = props("/props");
    const auto* found = reply.find("reasoning");
    return found != nullptr ? found->dump() : std::string();
  };
  Expect(
      caps(MakerModel::kNemoChonk) ==
          R"({"levels":["low","high","max"],"default":"high","can_turn_off":false})",
      "levels without an off: " + caps(MakerModel::kNemoChonk));
  Expect(
      caps(MakerModel::kGlimmer15) ==
          R"({"levels":["low","medium","high","xhigh"],"default":"xhigh","can_turn_off":false})",
      "every level is listed: " + caps(MakerModel::kGlimmer15));
  Expect(
      caps(MakerModel::kQwen4) ==
          R"({"levels":["low","high","xhigh"],"default":"high","can_turn_off":true})",
      "levels and an off: " + caps(MakerModel::kQwen4));
  Expect(caps(MakerModel::kGemma4) ==
             R"({"levels":[],"default":"off","can_turn_off":true})",
         "a switch that is off: " + caps(MakerModel::kGemma4));
  Expect(caps(MakerModel::kFlint) ==
             R"({"levels":[],"default":"model","can_turn_off":false})",
         "neither: " + caps(MakerModel::kFlint));
  Expect(caps(MakerModel::kNeverThinks).empty(), "a model without thoughts");
  // The default is what a request without a setting gets from this server.
  server.backend->reasoning.enabled = false;
  Expect(caps(MakerModel::kGlimmer15).find(R"("default":"xhigh")") !=
                 std::string::npos &&
             caps(MakerModel::kQwen4).find(R"("default":"off")") !=
                 std::string::npos,
         "the operator's flags count in the default, but not an off that the "
         "maker does not have");
  Expect(
      caps(MakerModel::kInkling2) ==
          R"({"levels":["minimal","low","medium","high","xhigh","max"],"default":"high","can_turn_off":false})",
      "no word for off among the levels: " + caps(MakerModel::kInkling2));
  setenv("SUPERROC_FORCE_THINK_OFF", "1", 1);
  Expect(caps(MakerModel::kGlimmer15)
                 .find(R"("default":"off","can_turn_off":true)") !=
             std::string::npos,
         "forced off can be turned off");
  unsetenv("SUPERROC_FORCE_THINK_OFF");
  server.backend->reasoning.enabled.reset();
  server.backend->reasoning.maker =
      &superroc::MakerProfileOf(MakerModel::kNemoChonk);

  // ?model= is accepted and not required, as outside llama-server router mode.
  const auto named = props("/props?model=alias");
  assert(named.member_str("model") == "alias");
  assert(named.member_str("model_alias") == "test");
  assert(named.member_str("build_info") == "0.2.0 (abc1234)");

  // The applied recipe's files report file names, never folders: the overlay
  // one name per file of its ';'-separated value, in order, every other
  // variable the one name of its single path.
  superroc::cli::AppliedRecipe applied;
  applied.active = true;
  applied.file = "/models/family/superroc-recipe.json";
  applied.files = {{"SUPERROC_TENSOR_OVERLAY", "/models/family/a.gguf"},
                   {"SUPERROC_FN_DFLASH_MODEL", "/models/family/sub/d.gguf"}};
  superroc::cli::SetAppliedRecipe(applied);
  // Kept: a pointer into a reply lives as long as the reply.
  auto reply = props("/props");
  const auto* recipe = reply.find("recipe");
  assert(recipe != nullptr && recipe->contains("file"));
  assert(recipe->member_str("file") == "superroc-recipe.json");
  const auto* files = recipe->find("files");
  assert(files != nullptr);
  assert(files->member_str("SUPERROC_TENSOR_OVERLAY") == "a.gguf");
  assert(files->member_str("SUPERROC_FN_DFLASH_MODEL") == "d.gguf");

  applied.files = {{"SUPERROC_TENSOR_OVERLAY",
                    "/models/family/a.gguf;/models/family/b.gguf"}};
  superroc::cli::SetAppliedRecipe(applied);
  reply = props("/props");
  files = reply.find("recipe")->find("files");
  assert(files->member_str("SUPERROC_TENSOR_OVERLAY") == "a.gguf;b.gguf");

  // An empty piece adds no name, as it adds no file.
  applied.files = {{"SUPERROC_TENSOR_OVERLAY",
                    "/models/family/a.gguf;;/models/family/b.gguf;"}};
  superroc::cli::SetAppliedRecipe(applied);
  reply = props("/props");
  files = reply.find("recipe")->find("files");
  assert(files->member_str("SUPERROC_TENSOR_OVERLAY") == "a.gguf;b.gguf");

  // Another variable keeps its whole value, ';' included: it is one path.
  applied.files = {{"SUPERROC_INT4_WEIGHTS", "/models/family/x;y.gguf"}};
  superroc::cli::SetAppliedRecipe(applied);
  reply = props("/props");
  files = reply.find("recipe")->find("files");
  assert(files->member_str("SUPERROC_INT4_WEIGHTS") == "x;y.gguf");

  // Left unset again: /props reports an empty recipe for the next server.
  superroc::cli::SetAppliedRecipe(superroc::cli::AppliedRecipe{});
  reply = props("/props");
  const auto* cleared = reply.find("recipe");
  assert(cleared != nullptr && cleared->is_object() && cleared->size() == 0);
}

void TestKfdCwsrParser() {
  using superroc::server::CheckKfdCwsrOk;
  using superroc::server::IsKfdGpuNode;
  using superroc::server::ParseKfdNodeProperties;
  // A Strix Halo GPU node (Radeon 8060S): simd_count 80, cwsr_size 19185664,
  // ctl_stack_size 16384, capability 0x2803A280.
  const auto gpu = ParseKfdNodeProperties(
      "cpu_cores_count 1\nsimd_count 80\nmem_banks_count 16\n"
      "caches_count 8\nio_links_count 5\ncpu_core_id_base 32\n"
      "simd_id_base 2147483648\nmax_waves_per_simd 32\nlds_size_in_kb "
      "64\ngfx_target_version 110501\nvendor_id 4098\ndevice_id "
      "29888\nlocation_id 9\ndomain 0\ndrm_render_minor 129\n"
      "num_sdma_engines 2\nnum_sdma_xgmi_engines 0\nnum_sdma_queues_per_engine "
      "2\nnum_cp_queues 8\ncwsr_size 19185664\nctl_stack_size 16384\n"
      "capability 671326848\ndebug_prop 12\nsram_edc_support 1\n");
  assert(gpu.simd_count == 80 && gpu.cwsr_size == 19185664 &&
         gpu.ctl_stack_size == 16384 && gpu.capability == 671326848);
  assert(IsKfdGpuNode(gpu));
  assert(CheckKfdCwsrOk(gpu));
  const auto cpu = ParseKfdNodeProperties("cpu_cores_count 32\nsimd_count 0\n");
  assert(!IsKfdGpuNode(cpu));
  auto no_bit = gpu;
  no_bit.capability &= ~std::uint64_t{0x08000000};
  assert(!CheckKfdCwsrOk(no_bit));
  auto short_cwsr = gpu;
  short_cwsr.cwsr_size -= 479232;
  assert(!CheckKfdCwsrOk(short_cwsr));
  const auto garbage =
      ParseKfdNodeProperties("simd_count many\n\nno-space-here\n");
  assert(garbage.simd_count == 0 && garbage.cwsr_size == 0);
}

void TestCompletionsLogprobsValidation() {
  RunningServer server;
  const auto post = [&](std::string_view body) {
    return server.Post("/v1/completions", body);
  };
  ExpectStatus(post(R"({"prompt":"hi","logprobs":"yes"})"), 400);
  ExpectStatus(post(R"({"prompt":"hi","logprobs":true})"), 400);
  ExpectStatus(post(R"({"prompt":"hi","logprobs":21})"), 400);
  ExpectStatus(post(R"({"prompt":"hi","logprobs":6})"), 400);
  ExpectStatus(post(R"({"prompt":"hi","logprobs":-1})"), 400);
  ExpectStatus(post(R"({"prompt":"hi","logprobs":2.5})"), 400);
  ExpectStatus(post(R"({"prompt":"hi","top_logprobs":2})"), 400);
  ExpectStatus(post(R"({"prompt":"hi"})"), 200);
  ExpectStatus(post(R"({"prompt":"hi","logprobs":null})"), 200);
  ExpectStatus(post(R"({"prompt":"hi","logprobs":0})"), 200);
  ExpectStatus(post(R"({"prompt":"hi","logprobs":5})"), 200);
}

// The route that streams plain text joins it as asked, and every route that
// takes `stream_interval` refuses a value it does not know.
void TestStreamIntervalRoutes() {
  RunningServer server;
  server.backend->SetOutput("hello");
  const auto texts = [&](const char* interval) {
    const std::string response = server.Post(
        "/v1/completions",
        std::string(R"({"prompt":"hi","max_tokens":8,"stream":true,)"
                    R"("stream_interval":)") +
            interval + "}");
    ExpectStatus(response, 200);
    std::vector<std::string> found;
    std::size_t cursor = 0;
    while ((cursor = response.find("data: {", cursor)) != std::string::npos) {
      const auto event = superroc::json::parse(response.substr(
          cursor + 6, response.find('\n', cursor) - cursor - 6));
      ++cursor;
      const auto text = event.find("choices")->items()[0].member_str("text");
      if (!text.empty())
        found.push_back(text);
    }
    assert(response.find("data: [DONE]") != std::string::npos);
    return found;
  };
  const auto token = texts(R"("token")");
  std::string whole;
  for (const auto& text : token)
    whole += text;
  assert(whole == "hello");
  assert(texts("null") == token && texts("1") == token &&
         texts(R"("step")") == token);
  assert(texts(R"("end")") == std::vector<std::string>{"hello"} &&
         texts("100") == std::vector<std::string>{"hello"});
  for (const char* route :
       {R"(/v1/completions {"prompt":"hi",)",
        R"(/v1/chat/completions {"messages":[{"role":"user","content":"hi"}],)",
        R"(/v1/responses {"input":"hi",)",
        R"(/v1/messages {"max_tokens":8,"messages":[{"role":"user",)"
        R"("content":"hi"}],)"}) {
    const std::string line(route);
    const auto split = line.find(' ');
    const auto post = [&](const char* interval) {
      return server.Post(
          line.substr(0, split),
          line.substr(split + 1) + R"("stream_interval":)" + interval + "}");
    };
    ExpectStatus(post(R"("step")"), 200);
    const auto refused = post(R"("often")");
    ExpectStatus(refused, 400);
    assert(refused.find("stream_interval") != std::string::npos);
    ExpectStatus(post("0"), 400);
  }
}

// Several prompts, several replies and an echoed prompt in one request; what
// cannot be done is refused before anything runs.
void TestCompletionSets() {
  RunningServer server;
  server.backend->SetOutput("hello");
  const auto body_of = [](const std::string& response) {
    ExpectStatus(response, 200);
    return superroc::json::parse(
        response.substr(response.find("\r\n\r\n") + 4));
  };
  const auto post = [&](const std::string& body) {
    return server.Post("/v1/completions", body);
  };
  const auto four =
      body_of(post(R"({"prompt":["a","b"],"n":2,"max_tokens":8,"seed":3})"));
  const auto& choices = four.find("choices")->items();
  assert(choices.size() == 4);
  for (std::size_t i = 0; i < choices.size(); ++i) {
    assert(choices[i].find("index")->as_double() == static_cast<double>(i));
    assert(choices[i].member_str("text") == "hello");
  }
  assert(four.find("usage")->find("total_tokens") != nullptr);
  auto calls = server.backend->calls.load();
  assert(calls == 4);
  const auto echoed =
      body_of(post(R"({"prompt":"say ","echo":true,"max_tokens":8})"));
  assert(echoed.find("choices")->items()[0].member_str("text") == "say hello");
  const auto only =
      body_of(post(R"({"prompt":"say ","echo":true,"max_tokens":0})"));
  assert(only.find("choices")->items()[0].member_str("text") == "say ");
  assert(server.backend->calls == ++calls);
  // Replies larger than a socket send buffer must arrive in full.
  const std::string large(600 * 1024, 'x');
  server.backend->SetOutput(large);
  const auto long_reply =
      body_of(post(R"({"prompt":"a","n":2,"max_tokens":8})"));
  const auto& long_choices = long_reply.find("choices")->items();
  assert(long_choices.size() == 2);
  for (const auto& choice : long_choices)
    assert(choice.member_str("text") == large);
  calls += 2;
  assert(server.backend->calls == calls);
  for (const char* refused :
       {R"({"prompt":["a","b"],"stream":true})",
        R"({"prompt":"a","n":2,"stream":true})",
        R"({"prompt":"a","echo":true,"stream":true})",
        R"({"prompt":"a","n":2,"return_progress":true})",
        R"({"prompt":"a","n":9})", R"({"prompt":"a","n":0})",
        R"({"prompt":"a","n":2,"best_of":3})", R"({"prompt":"a","best_of":2})",
        R"({"prompt":"a","max_tokens":0})", R"({"prompt":["a",""]})",
        R"({"prompt":[]})", R"({"prompt":[1,2]})",
        R"({"prompt":"a","echo":"yes"})"})
    ExpectStatus(post(refused), 400);
  assert(server.backend->calls == calls);
}

void TestCompletionsLogprobsShape() {
  RunningServer server;
  server.backend->SetOutput("hello");
  using superroc::json::parse;
  const auto body_of = [](const std::string& response) {
    ExpectStatus(response, 200);
    return parse(response.substr(response.find("\r\n\r\n") + 4));
  };
  const auto armed = body_of(server.Post(
      "/v1/completions",
      R"({"prompt":"hi","max_tokens":8,"logprobs":2,"stream":false})"));
  const auto& choice = armed.find("choices")->items()[0];
  assert(choice.member_str("text") == "hello");
  const auto* logprobs = choice.find("logprobs");
  assert(logprobs != nullptr);
  assert(logprobs->find("tokens")->dump() == R"(["tok0","tok1","tok2"])");
  const auto& tlps = logprobs->find("token_logprobs")->items();
  assert(tlps.size() == 3);
  for (std::size_t i = 0; i < 3; ++i)
    assert(tlps[i].as_double() == -0.1 * static_cast<double>(i + 1));
  const auto& tops = logprobs->find("top_logprobs")->items();
  assert(tops.size() == 3);
  assert(tops[1].find("tok1")->as_double() == -0.2);
  assert(tops[1].find("runner-top")->as_double() == -1.0);
  assert(logprobs->find("text_offset")->dump() == "[0,4,8]");
  const auto plain = body_of(server.Post(
      "/v1/completions", R"({"prompt":"hi","max_tokens":8,"stream":false})"));
  assert(plain.find("choices")->items()[0].find("logprobs")->is_null());
  // Depth 0 arms reporting with only the sampled token's logprob: the token
  // logprobs stay, every top list is empty.
  const auto zero = body_of(server.Post(
      "/v1/completions",
      R"({"prompt":"hi","max_tokens":8,"logprobs":0,"stream":false})"));
  const auto* zero_logprobs = zero.find("choices")->items()[0].find("logprobs");
  assert(zero_logprobs != nullptr && !zero_logprobs->is_null());
  const auto& zero_tlps = zero_logprobs->find("token_logprobs")->items();
  assert(zero_tlps.size() == 3);
  for (std::size_t i = 0; i < 3; ++i)
    assert(zero_tlps[i].as_double() == -0.1 * static_cast<double>(i + 1));
  for (const auto& top : zero_logprobs->find("top_logprobs")->items())
    assert(top.members().empty());
  // Explicit null stays off, exactly like an omitted field.
  const auto nulled = body_of(server.Post(
      "/v1/completions",
      R"({"prompt":"hi","max_tokens":8,"logprobs":null,"stream":false})"));
  assert(nulled.find("choices")->items()[0].find("logprobs")->is_null());
}

void TestCompletionsLogprobsStreamingShape() {
  RunningServer server;
  server.backend->SetOutput("Hi");
  using superroc::json::parse;
  const auto response = server.Post(
      "/v1/completions",
      R"({"prompt":"hi","max_tokens":8,"stream":true,"logprobs":1})");
  ExpectStatus(response, 200);
  std::vector<superroc::json::Value> events;
  std::size_t offset = 0;
  while ((offset = response.find("data: ", offset)) != std::string::npos) {
    const auto begin = offset + 6;
    const auto end = response.find("\n\n", begin);
    assert(end != std::string::npos);
    const auto data = std::string_view(response).substr(begin, end - begin);
    if (data != "[DONE]")
      events.push_back(parse(data));
    offset = end + 2;
  }
  assert(!events.empty());
  const auto& first = events[0].find("choices")->items()[0];
  assert(first.member_str("text") == "Hi");
  const auto* logprobs = first.find("logprobs");
  assert(logprobs != nullptr);
  assert(logprobs->find("tokens")->dump() == R"(["Hi"])");
  assert(logprobs->find("token_logprobs")->items()[0].as_double() == -0.1);
  assert(logprobs->find("text_offset")->dump() == "[0]");
  const auto* top = logprobs->find("top_logprobs")->items()[0].find("Hi");
  assert(top != nullptr && top->as_double() == -0.1);
}

// A character split across two tokens is sent once it is complete, with both
// tokens' entries beside it and offsets that count each token's own bytes.
void TestCompletionsLogprobsFollowSplitCharacters() {
  RunningServer server;
  server.backend->SetOutput("\xE2\x82\xAC!");
  server.backend->stream_pieces = {"\xE2", "\x82\xAC", "!"};
  using superroc::json::parse;
  const auto response = server.Post(
      "/v1/completions",
      R"({"prompt":"hi","max_tokens":8,"stream":true,"logprobs":1})");
  ExpectStatus(response, 200);
  std::string text;
  std::vector<superroc::json::Value> reported;
  std::size_t offset = 0;
  while ((offset = response.find("data: ", offset)) != std::string::npos) {
    const auto begin = offset + 6;
    const auto end = response.find("\n\n", begin);
    assert(end != std::string::npos);
    const auto data = std::string_view(response).substr(begin, end - begin);
    offset = end + 2;
    if (data == "[DONE]")
      continue;
    const auto event = parse(data);
    const auto* choices = event.find("choices");
    if (choices == nullptr || choices->items().empty())
      continue;
    const auto& choice = choices->items()[0];
    text += choice.member_str("text");
    const auto* logprobs = choice.find("logprobs");
    if (logprobs != nullptr && !logprobs->is_null()) {
      // No entry may arrive ahead of its text.
      assert(!choice.member_str("text").empty());
      reported.push_back(choice);
    }
  }
  assert(text == "\xE2\x82\xAC!");
  assert(reported.size() == 2);
  assert(reported[0].member_str("text") == "\xE2\x82\xAC");
  assert(reported[0].find("logprobs")->find("tokens")->dump() ==
         R"(["bytes:\\xe2","bytes:\\x82\\xac"])");
  assert(reported[0].find("logprobs")->find("text_offset")->dump() == "[0,1]");
  assert(reported[1].member_str("text") == "!");
  assert(reported[1].find("logprobs")->find("text_offset")->dump() == "[3]");
}

void TestPropsEnvironmentAndSupport() {
  RunningServer server;
  const auto response = server.Send("GET /props HTTP/1.1\r\n\r\n");
  ExpectStatus(response, 200);
  const auto props =
      superroc::json::parse(response.substr(response.find("\r\n\r\n") + 4));
  const auto* environment = props.find("environment");
  assert(environment != nullptr);
  assert(environment->find("gpu_arch") != nullptr);
  assert(environment->find("rocm_version") != nullptr);
  assert(environment->find("kernel") != nullptr);
  assert(environment->find("cwsr_ok")->is_bool());
  assert(environment->find("hip_launch_blocking")->is_bool());
  const auto* support = props.find("support");
  assert(support != nullptr);
  bool chat_logprobs = false, chat_tools = false, chat_stop = false,
       chat_response_format = false;
  for (const auto& field : support->find("chat_completions")->items()) {
    const auto name = field.str();
    chat_logprobs |= name == "logprobs";
    chat_tools |= name == "tools";
    chat_stop |= name == "stop";
    chat_response_format |= name == "response_format";
  }
  assert(chat_logprobs && chat_tools && chat_stop && chat_response_format);
  bool completions_logprobs = false;
  for (const auto& field : support->find("completions")->items()) {
    completions_logprobs |= field.str() == "logprobs";
  }
  assert(completions_logprobs);
}

void TestCompletionsSupportListIsAccepted() {
  RunningServer server;
  server.backend->SetOutput("ok");
  using superroc::json::parse;
  auto body = parse(R"({
    "model": "test", "prompt": "hi", "max_tokens": 16,
    "stream": false, "ignore_eos": false, "return_progress": false,
    "echo": false, "store": false, "background": false, "n": 1, "best_of": 1,
    "cache_prompt": true, "stop": ["STOP"], "logprobs": 5,
    "temperature": 0.7, "top_k": 40, "top_p": 0.9, "min_p": 0.05,
    "min_keep": 1, "seed": 7, "repeat_penalty": 1.1, "repeat_last_n": 64,
    "frequency_penalty": 0.1, "presence_penalty": 0.1,
    "logit_bias": {"5": 1},
    "stream_interval": "token"
  })");
  body["stream_options"] = parse(R"({"include_usage": false})");
  body["stream"] = true;
  for (const std::string_view field :
       superroc::server::CompletionsAcceptedFields()) {
    Expect(body.find(std::string(field)) != nullptr,
           std::string("support list field present in probe: ") +
               std::string(field));
  }
  ExpectStatus(server.Post("/v1/completions", body.dump()), 200);
}

void TestLlamaSlotsAndMetrics() {
  RunningServer server;
  const auto get = [&](const std::string& path) {
    const auto response = server.Send("GET " + path + " HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 200);
    return response.substr(response.find("\r\n\r\n") + 4);
  };
  const auto expect_slot = [](const superroc::json::Value& slot, std::size_t id,
                              bool processing) {
    assert(slot.member_size("id", 99) == id);
    assert(slot.member_size("n_ctx") == 65536);
    assert(slot.find("speculative")->is_bool());
    assert(slot.find("is_processing")->as_bool(!processing) == processing);
    assert(slot.find("state")->as_double() == (processing ? 1 : 0));
    assert(slot.find("task_id")->as_double() ==
           slot.find("id_task")->as_double());
    for (const char* key : {"n_prompt_tokens", "n_prompt_tokens_cache",
                            "n_prompt_tokens_processed"}) {
      assert(slot.find(key)->is_number());
    }
    assert(slot.find("prompt")->is_string() &&
           slot.member_str("prompt").empty());
    assert(slot.member_str("model") == "test");
    const auto* next = slot.find("next_token");
    assert(next != nullptr && next->is_array() && next->size() == 1);
    const auto& token = next->items().front();
    assert(token.find("has_next_token")->as_bool(!processing) == processing);
    assert(token.find("has_new_line")->is_bool());
    assert(token.find("n_remain")->is_number() &&
           token.find("n_decoded")->is_number());
  };

  // Backends without a session pool report one idle slot.
  auto slots = superroc::json::parse(get("/slots"));
  assert(slots.is_array() && slots.size() == 1);
  const auto& fallback = slots.items().front();
  expect_slot(fallback, 0, false);
  assert(fallback.find("id_task")->as_double() == -1);
  assert(fallback.member_size("n_prompt_tokens", 99) == 0);
  assert(fallback.find("next_token")
             ->items()
             .front()
             .find("n_remain")
             ->as_double() == -1);
  assert(get("/metrics").find("llamacpp:kv_cache_usage_ratio 0\n") !=
         std::string::npos);

  server.backend->sessions.resize(2);
  server.backend->sessions[1] = {
      .processing = true,
      .speculative = true,
      .request_id = 42,
      .prompt_tokens = 10,
      .cached_prompt_tokens = 8,
      .processed_prompt_tokens = 2,
      .generated_tokens = 3,
      .remaining_tokens = 5,
  };
  slots = superroc::json::parse(get("/v1/slots"));
  assert(slots.size() == 2);
  expect_slot(slots.items()[0], 0, false);
  const auto& busy = slots.items()[1];
  expect_slot(busy, 1, true);
  assert(busy.find("speculative")->as_bool() &&
         busy.member_size("id_task") == 42 &&
         busy.member_size("n_prompt_tokens") == 10 &&
         busy.member_size("n_prompt_tokens_cache") == 8 &&
         busy.member_size("n_prompt_tokens_processed") == 2);
  const auto& token = busy.find("next_token")->items().front();
  assert(token.member_size("n_remain") == 5 &&
         token.member_size("n_decoded") == 3);

  const auto metrics = get("/metrics");
  assert(metrics.find("# HELP superroc_device_lost_total ") !=
         std::string::npos);
  assert(metrics.find("# TYPE superroc_device_lost_total counter\n") !=
         std::string::npos);
  assert(metrics.find("superroc_device_lost_total 0\n") != std::string::npos);
  for (const std::string counter :
       {"superroc_spec_lookup_tokens_total",
        "superroc_spec_lookup_accepted_tokens_total"}) {
    assert(metrics.find("# TYPE " + counter + " counter\n") !=
           std::string::npos);
  }
  const std::string ratio_prefix = "llamacpp:kv_cache_usage_ratio ";
  const auto ratio_pos = metrics.find("\n" + ratio_prefix);
  assert(ratio_pos != std::string::npos);
  assert(std::stod(metrics.substr(ratio_pos + 1 + ratio_prefix.size())) ==
         13.0 / (2.0 * 65536));
  for (const std::string counter :
       {"prompt_tokens_total", "prompt_tokens_cached_total",
        "prompt_seconds_total", "tokens_predicted_total",
        "tokens_predicted_seconds_total", "n_tokens_max",
        "spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total",
        "spec_decode_num_accepted_tokens_total"}) {
    assert(metrics.find("# HELP llamacpp:" + counter + " ") !=
           std::string::npos);
    assert(metrics.find("# TYPE llamacpp:" + counter + " counter\n") !=
           std::string::npos);
  }
  assert(metrics.find("# TYPE llamacpp:kv_cache_usage_ratio gauge\n") !=
         std::string::npos);
}

// A text file in a message or in what a function returned reaches the model
// as text, on both APIs.
void TestTextFileParts() {
  RunningServer server;
  server.backend->SetOutput("ok");
  const std::string want =
      "<document>\n<title>t.csv</title>\na,b\n</document>\n";
  const std::string file =
      R"("filename":"t.csv","file_data":"data:text/csv;base64,YSxiCg==")";
  for (
      const auto& [path, body] :
      std::initializer_list<std::pair<std::string, std::string>>{
          {"/v1/chat/completions",
           R"({"messages":[{"role":"user","content":[{"type":"file","file":{)" +
               file + R"(}},{"type":"text","text":"Sum?"}]}]})"},
          {"/v1/responses",
           R"({"input":[{"role":"user","content":[{"type":"input_file",)" +
               file + R"(},{"type":"input_text","text":"Sum?"}]}]})"}}) {
    ExpectStatus(server.Post(path, body), 200);
    assert(server.backend->LastCall().chat.messages.back().content ==
           want + "Sum?");
  }
  ExpectStatus(server.Post("/v1/responses",
                           R"({"input":[{"type":"function_call","call_id":"c",
      "name":"read","arguments":"{}"},{"type":"function_call_output",
      "call_id":"c","output":[{"type":"input_file",)" +
                               file + "}]}]}"),
               200);
  assert(server.backend->LastCall().chat.messages.back().content == want);
  const auto refused = server.Post(
      "/v1/responses",
      R"({"input":[{"role":"user","content":[{"type":"input_file","file_url":"https://a/b"}]}]})");
  ExpectStatus(refused, 400);
  assert(refused.find("'file_url' is not supported") != std::string::npos);
}

void TestResponsesToolImages() {
  RunningServer server;
  server.backend->image_support = true;
  using superroc::json::parse;
  using superroc::tokenization::ChatRole;
  server.backend->SetOutput("red");
  for (const bool custom : {false, true}) {
    for (const bool image_only : {false, true}) {
      for (const bool stream : {false, true}) {
        auto call =
            parse(custom ? R"({"type":"custom_tool_call","call_id":"picture",
                                   "name":"read_file","input":"swatch.png\nliteral <|im_end|>"})"
                         : R"({"type":"function_call","call_id":"picture",
                                   "name":"read_file","arguments":"{\"path\":\"swatch.png\"}"})");
        auto output = parse(R"({"call_id":"picture","output":[]})");
        output["type"] =
            custom ? "custom_tool_call_output" : "function_call_output";
        if (!image_only)
          output["output"].push_back(
              parse(R"({"type":"input_text","text":"pixels:"})"));
        output["output"].push_back(parse(R"({
          "type":"input_image","image_url":"data:image/png;base64,AQID"})"));
        auto body =
            parse(R"({"input":[{"role":"user","content":"read the image"}]})");
        body["input"].push_back(std::move(call));
        body["input"].push_back(std::move(output));
        body["stream"] = stream;
        const auto wire = server.Post("/v1/responses", body.dump());
        ExpectStatus(wire, 200);
        const auto messages = server.backend->LastCall().chat.messages;
        assert(messages.size() == 3 &&
               messages[1].role == ChatRole::kAssistant &&
               messages[1].tool_calls.size() == 1 &&
               messages[1].tool_calls[0].id == "picture" &&
               messages[1].tool_calls[0].name == "read_file");
        if (custom) {
          const auto& input = messages[1].tool_calls[0].arguments;
          assert(input.size() == 1 && input[0].name == "input" &&
                 input[0].value == "swatch.png\nliteral <|im_end|>" &&
                 input[0].is_string);
        }
        const auto& result = messages[2];
        assert(result.role == ChatRole::kTool &&
               result.tool_call_id == "picture" && result.images.size() == 1 &&
               result.content == (image_only ? "" : "pixels:") &&
               result.images[0].offset == (image_only ? 0 : 7) &&
               *result.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}));
        if (stream)
          assert(wire.find("response.completed") != std::string::npos);
      }
    }
  }
  const auto calls_before = server.backend->calls.load();
  for (
      const auto* item :
      {R"({"type":"custom_tool_call","call_id":"picture","name":"read_file","input":3})",
       R"({"type":"custom_tool_call","name":"read_file","input":"file.png"})",
       R"({"type":"custom_tool_call_output","output":[]})",
       R"({"type":"custom_tool_call_output","call_id":"picture","output":3})",
       R"({"type":"function_call_output","call_id":"picture","output":[{"type":"input_file","file_id":"x"}]})",
       R"({"type":"custom_tool_call_output","call_id":"picture","output":[{"type":"input_image","file_id":"x"}]})"}) {
    auto body = parse(R"({"input":[]})");
    body["input"].push_back(parse(item));
    ExpectStatus(server.Post("/v1/responses", body.dump()), 400);
  }
  assert(server.backend->calls == calls_before);
}

// A text-only model refuses image blocks before any image is read, so a
// client cannot make the server fetch a URL for a request that cannot succeed.
void TestTextOnlyBackendRefusesImagesBeforeReading() {
  RunningServer server;
  server.backend->image_support = false;
  const int calls = server.backend->calls;
  // An unresolvable host or invalid base64 would produce a different error
  // if the image were fetched or decoded.
  for (const auto* url : {"https://image-fetch-must-not-happen.invalid/x.png",
                          "data:image/png;base64,!!!not-base64!!!"}) {
    const std::string messages =
        std::string(R"({"messages":[{"role":"user","content":[{"type":"image",)"
                    R"("source":{"type":"url","url":")") +
        url + R"("}}]}]})";
    const std::string responses =
        std::string(
            R"({"input":[{"role":"user","content":[{"type":"input_image",)"
            R"("image_url":")") +
        url + R"("}]}]})";
    for (const auto& [path, body] :
         {std::pair<std::string, std::string>{"/v1/messages", messages},
          {"/v1/messages/count_tokens", messages},
          {"/v1/responses", responses}}) {
      const auto rejected = server.Post(path, body);
      ExpectStatus(rejected, 400);
      assert(rejected.find("does not support image input") !=
             std::string::npos);
    }
  }
  assert(server.backend->calls == calls);
}

void TestCompatibilityRequests() {
  RunningServer server;
  server.backend->image_support = true;
  using superroc::json::parse;
  const auto response_body = [](const std::string& response) {
    ExpectStatus(response, 200);
    return parse(response.substr(response.find("\r\n\r\n") + 4));
  };
  struct Endpoint {
    const char *path, *body, *limit;
  };
  for (const auto& endpoint : {
           Endpoint{"/v1/completions", R"({"prompt":"hi"})", "max_tokens"},
           Endpoint{"/v1/responses", R"({"input":"hi"})", "max_output_tokens"},
           Endpoint{"/v1/messages",
                    R"({"messages":[{"role":"user","content":"hi"}]})",
                    "max_tokens"},
           Endpoint{"/completion", R"({"prompt":"hi"})", "n_predict"},
       }) {
    auto body = parse(endpoint.body);
    response_body(server.Post(endpoint.path, body.dump()));
    // The additive tokens array carries the backend's generated ids on
    // the completion routes (missing or prompt ids would fail this).
    if (std::string_view(endpoint.path) == "/v1/completions" ||
        std::string_view(endpoint.path) == "/completion") {
      const auto completed =
          response_body(server.Post(endpoint.path, body.dump()));
      const auto* tokens = completed.find("tokens");
      assert(tokens != nullptr && tokens->is_array());
      const auto& ids = tokens->items();
      assert(ids.size() == 3 && ids[0].as_double() == 7.0 &&
             ids[1].as_double() == 8.0 && ids[2].as_double() == 9.0);
    }
    assert(server.backend->LastCall().max_tokens == 0);
    server.backend->defaults.model = superroc::MakerModel::kQwen38;
    server.backend->defaults.supplied = {};
    server.backend->reasoning.enabled = false;
    response_body(server.Post(endpoint.path, body.dump()));
    const auto preset = server.backend->LastCall().sampling;
    assert(preset.temperature == 0.7F && preset.top_p == 0.8F &&
           preset.top_k == 20 && preset.presence_penalty == 1.5F);
    server.backend->defaults.sampling.top_k = 0;
    server.backend->defaults.supplied.top_k = true;
    body["temperature"] = 0;
    body["presence_penalty"] = 0;
    response_body(server.Post(endpoint.path, body.dump()));
    const auto overridden = server.backend->LastCall().sampling;
    assert(overridden.temperature == 0 && overridden.top_k == 0 &&
           overridden.top_p == 0.8F && overridden.presence_penalty == 0);
    server.backend->defaults = {};
    server.backend->reasoning = {};
    body["model"] = "test";
    body[endpoint.limit] = 1;
    body["temperature"] = 0.6;
    body["top_k"] = 40;
    body["top_p"] = 0.9;
    body["seed"] = 123;
    body["repeat_penalty"] = 1.1;
    const auto output = response_body(server.Post(endpoint.path, body.dump()));
    const auto last = server.backend->LastCall();
    for (int failure : {1, 2}) {
      server.backend->failure = failure;
      const auto rejected = server.Post(endpoint.path, body.dump());
      ExpectStatus(rejected, 400);
      assert(rejected.find(failure == 1
                               ? "context_length_exceeded"
                               : "invalid_prompt") != std::string::npos);
    }
    server.backend->failure = 0;
    assert(last.client_id == "127.0.0.1");
    assert(last.max_tokens == 1 && last.sampling.temperature == 0.6F &&
           last.sampling.top_k == 40 && last.sampling.top_p == 0.9F &&
           last.sampling.seed == 123 && last.sampling.repeat_penalty == 1.1F);
    if (std::string_view(endpoint.path) == "/v1/responses") {
      assert(output.member_str("status") == "incomplete");
      assert(output.find("incomplete_details")->member_str("reason") ==
             "max_output_tokens");
      assert(output.find("usage")->contains("input_tokens_details"));
    } else if (std::string_view(endpoint.path) == "/v1/messages") {
      assert(output.member_str("stop_reason") == "max_tokens");
      // input_tokens excludes cache reads; together they cover the prompt.
      assert(output.find("usage")->member_size("input_tokens") == 2 &&
             output.find("usage")->member_size("cache_read_input_tokens") == 8);
    } else if (std::string_view(endpoint.path) == "/completion") {
      assert(output.find("stopped_length")->as_bool());
      assert(!output.find("stopped_eos")->as_bool());
    } else {
      assert(output.find("choices")->items()[0].member_str("finish_reason") ==
             "length");
    }
    {
      // Clients send these sampler fields with their off values on every
      // request; every endpoint accepts them, and still refuses an on value.
      auto neutral = body;
      neutral["mirostat"] = 0;
      neutral["typical_p"] = 1;
      neutral["dry_multiplier"] = 0;
      neutral["dry_sequence_breakers"] = parse(R"(["\n"])");
      ExpectStatus(server.Post(endpoint.path, neutral.dump()), 200);
      neutral["mirostat"] = 1;
      const auto refused = server.Post(endpoint.path, neutral.dump());
      ExpectStatus(refused, 400);
      assert(refused.find("unsupported_sampling") != std::string::npos);
    }
    const int calls = server.backend->calls;
    for (const auto& [field, value] :
         {std::pair{"temperature", 2.01}, std::pair{"presence_penalty", 2.01},
          std::pair{"frequency_penalty", -2.01}}) {
      auto invalid = body;
      invalid[field] = value;
      ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    }
    for (const auto value : {"0", "-1", "1.5", "1e100", "\"1\"", "null"}) {
      auto invalid = body;
      invalid[endpoint.limit] = parse(value);
      ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    }
    for (const auto field :
         {"stream", "echo", "store", "background", "tools", "stop", "reasoning",
          "output_config", "logit_bias", "ignore_eos"}) {
      const std::string_view path(endpoint.path);
      const std::string_view name(field);
      if ((path == "/v1/responses" || path == "/v1/completions" ||
           path == "/v1/messages") &&
          name == "stream")
        continue;
      if (path == "/v1/completions" && (name == "ignore_eos" || name == "echo"))
        continue;
      // True is the default of the Responses API (TestResponsesOwnDefaults).
      if (path == "/v1/responses" && name == "store")
        continue;
      auto invalid = body;
      invalid[field] = true;
      ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    }
    const bool streams = std::string_view(endpoint.path) != "/completion";
    if (streams) {
      auto invalid = body;
      invalid["stream"] = "true";
      const auto rejected = server.Post(endpoint.path, invalid.dump());
      ExpectStatus(rejected, 400);
      assert(rejected.find("'stream' must be a boolean") != std::string::npos);
    }
    auto invalid = body;
    invalid["n"] = 1.4;
    ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    invalid = body;
    invalid["model"] = "wrong";
    ExpectStatus(server.Post(endpoint.path, invalid.dump()), 404);
    ExpectStatus(server.Post(endpoint.path, "[]"), 400);
    ExpectStatus(server.Post(endpoint.path, "{"), 400);
    assert(server.backend->calls == calls);
    if (streams) {
      // A null stream is unset, as on Chat Completions.
      auto unset = body;
      unset["stream"] = superroc::json::Value();
      const auto buffered = server.Post(endpoint.path, unset.dump());
      assert(buffered.find("text/event-stream") == std::string::npos);
      response_body(buffered);
    }
    // Clients that serialize unset options send null; it means absent.
    for (const auto field : {"stream",
                             "echo",
                             "store",
                             "background",
                             "n",
                             "best_of",
                             "stream_options",
                             "stop",
                             "stop_sequences",
                             "ignore_eos",
                             "logprobs",
                             "top_logprobs",
                             "suffix",
                             "tools",
                             "tool_choice",
                             "parallel_tool_calls",
                             "response_format",
                             "output_config",
                             "text",
                             "previous_response_id",
                             "conversation",
                             "include",
                             "truncation",
                             "modalities",
                             "audio",
                             "reasoning_effort",
                             "max_tokens",
                             "max_completion_tokens",
                             "max_output_tokens",
                             "temperature",
                             "top_p",
                             "seed",
                             "metadata",
                             "user",
                             "service_tier",
                             "prompt_cache_key",
                             "safety_identifier",
                             "instructions",
                             "system",
                             "logit_bias"}) {
      if (body.find(field) != nullptr && body.find(field)->is_number())
        continue;
      std::clog << endpoint.path << ' ' << field << ": null\n";
      auto unset = body;
      unset[field] = superroc::json::Value();
      response_body(server.Post(endpoint.path, unset.dump()));
    }
    auto echoed = body;
    echoed["echo"] = true;
    const auto answer = server.Post(endpoint.path, echoed.dump());
    // Only Completions repeats a prompt (TestCompletionSets).
    if (std::string_view(endpoint.path) == "/v1/completions") {
      response_body(answer);
      continue;
    }
    ExpectStatus(answer, 400);
    assert(answer.find("'echo' must be false") != std::string::npos);
  }
  const int calls = server.backend->calls;
  ExpectStatus(server.Post("/v1/completions", R"({"prompt":["one",2]})"), 400);
  ExpectStatus(server.Post("/v1/responses",
                           R"({"input":[{"role":"assistant","content":[
                           {"type":"input_text","text":"describe"},
                           {"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]})"),
               400);
  ExpectStatus(server.Post("/v1/messages",
                           R"({"messages":[{"role":"tool","content":"hi"}]})"),
               400);
  ExpectStatus(server.Post("/v1/messages", R"({"messages":[]})"), 400);
  // Messages failures use the Anthropic {"type":"error","error":{...}} shape.
  for (const auto* path : {"/v1/messages", "/v1/messages/count_tokens"}) {
    const auto rejected = server.Post(path, R"({"max_tokens":64})");
    ExpectStatus(rejected, 400);
    const auto parsed = parse(rejected.substr(rejected.find("\r\n\r\n") + 4));
    assert(parsed.member_str("type") == "error");
    const auto* error = parsed.find("error");
    assert(error != nullptr && error->is_object());
    assert(!error->member_str("type").empty());
    assert(!error->member_str("message").empty());
    // Malformed JSON must keep the same shape, with a code.
    const auto malformed = server.Post(path, "{");
    ExpectStatus(malformed, 400);
    const auto malformed_parsed =
        parse(malformed.substr(malformed.find("\r\n\r\n") + 4));
    assert(malformed_parsed.member_str("type") == "error");
    const auto* malformed_error = malformed_parsed.find("error");
    assert(malformed_error != nullptr && malformed_error->is_object());
    assert(!malformed_error->member_str("code").empty());
  }
  // Generation failures on /v1/messages keep the Anthropic shape
  // (previously the dispatcher's OpenAI shape), with the stable code.
  {
    RunningServer failing;
    failing.backend->failure = 3;
    const auto body = R"({"messages":[{"role":"user","content":"hi"}]})";
    const auto failed = failing.Post("/v1/messages", body);
    ExpectStatus(failed, 503);
    const auto parsed = parse(failed.substr(failed.find("\r\n\r\n") + 4));
    assert(parsed.member_str("type") == "error");
    const auto* error = parsed.find("error");
    assert(error != nullptr && error->is_object());
    assert(!error->member_str("type").empty());
    assert(!error->member_str("message").empty());
    assert(error->member_str("code") == "device_lost");
    // Device loss latches: the next request takes the DeviceLost branch,
    // which must also keep the Anthropic shape.
    const auto lost = failing.Post("/v1/messages", body);
    ExpectStatus(lost, 503);
    const auto lost_parsed = parse(lost.substr(lost.find("\r\n\r\n") + 4));
    assert(lost_parsed.member_str("type") == "error");
    assert(lost_parsed.find("error")->member_str("code") == "device_lost");
  }
  ExpectStatus(
      server.Post("/infill", R"({"input_prefix":"one","input_suffix":"two"})"),
      501);
  ExpectStatus(server.Post("/v1/messages/count_tokens",
                           R"({"messages":[{"role":"user","content":"hi"}]})"),
               501);
  assert(server.backend->calls == calls);

  // With a backend that can count, count_tokens reports the prompt size of
  // the same parsed request Messages would generate from, without generating.
  server.backend->chat_token_count = 1234;
  const auto counted = response_body(
      server.Post("/v1/messages/count_tokens", R"({"system":"Be brief.",
      "messages":[{"role":"user","content":[
        {"type":"text","text":"what is it?"}]}],
      "tools":[{"name":"look","input_schema":{"type":"object"}}]})"));
  assert(counted.find("input_tokens") != nullptr &&
         counted.find("input_tokens")->as_double() == 1234.0);
  assert(server.backend->counted_messages == 2 &&
         server.backend->counted_tools == 1);
  assert(server.backend->calls == calls);
  // count_tokens shares the Messages validation, so null is unset there too.
  response_body(server.Post("/v1/messages/count_tokens",
                            R"({"echo":null,"store":null,"background":null,
                            "n":null,"best_of":null,
                            "messages":[{"role":"user","content":"hi"}]})"));
  for (const auto* invalid :
       {R"({"stream":true,"messages":[{"role":"user","content":"hi"}]})",
        R"({"messages":[]})",
        R"({"messages":[{"role":"user","content":"hi"}],"thinking":true})"})
    ExpectStatus(server.Post("/v1/messages/count_tokens", invalid), 400);
  ExpectStatus(server.Post("/v1/messages/count_tokens",
                           R"({"model":"other","messages":[
                             {"role":"user","content":"hi"}]})"),
               404);
  server.backend->chat_token_count.reset();

  for (const auto& [url, expected] :
       {std::pair{"data:image/gif;base64,AA==", "image/gif"},
        std::pair{"data:image/png,AA==", "base64"},
        std::pair{"data:image/png;base64,A===", "base64"}}) {
    const auto input = parse(
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":)" +
        superroc::json::Value(url).dump() +
        R"(},{"type":"input_text","text":"describe"}]}]})");
    const auto rejected = server.Post("/v1/responses", input.dump());
    ExpectStatus(rejected, 400);
    const auto parsed = parse(rejected.substr(rejected.find("\r\n\r\n") + 4));
    const auto& error = *parsed.find("error");
    assert(error.member_str("code") == "invalid_request");
    assert(error.member_str("message").find(expected) != std::string::npos);
  }
  assert(server.backend->calls == calls);

  const auto structured =
      response_body(server.Post("/v1/responses",
                                R"({"input":[{"role":"user","content":[
        {"type":"input_text","text":"describe"},
        {"type":"input_image","image_url":"data:image/png;base64,AA=="}]}],
        "reasoning":{"effort":"none"},
        "text":{"format":{"type":"json_schema","name":"answer","strict":true,
          "schema":{"type":"object","properties":{"score":{"type":"integer","minimum":1,"maximum":5}},
          "required":["score"],"additionalProperties":false}}}})"));
  const auto request = server.backend->LastCall().chat;
  assert(request.response_format && request.reasoning.enabled == false &&
         request.messages.back().images.size() == 1 &&
         request.messages.back().images[0].offset == 8);

  const auto response = response_body(server.Post(
      "/v1/responses",
      R"({"instructions":"Be concise.","input":[{"role":"user","content":[
          {"type":"input_text","text":"hi"}]}],"max_output_tokens":2,"store":false})"));
  assert(response.member_str("status") == "completed");
  const auto messages = server.backend->LastCall().chat.messages;
  assert(messages.size() == 2);
  assert(messages[0].role == superroc::tokenization::ChatRole::kSystem &&
         messages[0].content == "Be concise." && messages[1].content == "hi");
  for (const auto limit : {1, 2}) {
    const auto streaming = server.Post(
        "/v1/responses",
        std::string(R"({"input":"hi","stream":true,"max_output_tokens":)") +
            std::to_string(limit) + "}");
    ExpectStatus(streaming, 200);
    assert(streaming.find("text/event-stream") != std::string::npos);
    assert(streaming.find("event: response.created") != std::string::npos);
    assert(streaming.find("event: response.output_text.delta") !=
           std::string::npos);
    assert(streaming.find(limit == 1 ? "event: response.incomplete"
                                     : "event: response.completed") !=
           std::string::npos);
  }
  server.backend->failure = 6;
  const auto failed_stream =
      server.Post("/v1/responses", R"({"input":"hi","stream":true})");
  ExpectStatus(failed_stream, 200);  // Fake backend fails after headers.
  assert(failed_stream.find("event: response.failed") != std::string::npos);
  assert(failed_stream.find("event: response.completed") == std::string::npos);
  const auto failed_data = failed_stream.find(
      "data: ", failed_stream.find("event: response.failed"));
  assert(failed_data != std::string::npos);
  const auto failed_event = superroc::json::parse(
      std::string_view(failed_stream)
          .substr(failed_data + 6,
                  failed_stream.find("\n\n", failed_data) - failed_data - 6));
  assert(failed_event.find("response")->find("error")->member_str("code") ==
         "server_error");
  assert(failed_stream.ends_with("0\r\n\r\n"));
  server.backend->failure = 0;
  const auto continued = response_body(
      server.Post("/v1/responses",
                  R"({"input":[{"role":"user","content":"First question"},
        {"type":"reasoning","id":"rs_1","status":"completed",
         "summary":[{"type":"summary_text","text":"Thoughts"}]},
        {"type":"message","role":"assistant","content":[
          {"type":"output_text","text":"Answer","annotations":[]}]},
        {"role":"user","content":"Next question"}]})"));
  assert(continued.member_str("status") == "completed");
  const auto replay_messages = server.backend->LastCall().chat.messages;
  assert(replay_messages.size() == 3 &&
         replay_messages[1].thought == "Thoughts" &&
         replay_messages[1].content == "Answer");

  // Codex replays reasoning items with the null content and encrypted_content
  // fields it serialized from the response.
  const auto null_replay = response_body(
      server.Post("/v1/responses",
                  R"({"input":[{"role":"user","content":"First question"},
        {"type":"reasoning","id":"rs_1","status":"completed",
         "summary":[{"type":"summary_text","text":"Thoughts"}],
         "content":null,"encrypted_content":null},
        {"type":"message","role":"assistant","content":[
          {"type":"output_text","text":"Answer","annotations":[]}]}]})"));
  assert(null_replay.member_str("status") == "completed");
  const auto null_replay_messages = server.backend->LastCall().chat.messages;
  assert(null_replay_messages.size() == 2 &&
         null_replay_messages[1].thought == "Thoughts" &&
         null_replay_messages[1].content == "Answer");
  // A reasoning item never ends a conversation: no summary, a null or empty
  // one, the full text in content, or a text only another provider can read.
  const auto reasoning_replay = [&](std::string_view fields) {
    const auto reply = response_body(
        server.Post("/v1/responses",
                    R"({"input":[{"role":"user","content":"First question"},
        {"type":"reasoning","id":"rs_1")" +
                        std::string(fields) +
                        R"(},{"type":"message","role":"assistant","content":[
          {"type":"output_text","text":"Answer","annotations":[]}]},
        {"role":"user","content":"Next question"}]})"));
    assert(reply.member_str("status") == "completed");
    const auto messages = server.backend->LastCall().chat.messages;
    assert(messages.size() == 3 && messages[1].content == "Answer");
    return messages[1].thought;
  };
  assert(reasoning_replay("").empty());
  assert(reasoning_replay(R"(,"summary":null)").empty());
  assert(reasoning_replay(R"(,"summary":[],"content":[])").empty());
  assert(
      reasoning_replay(R"(,"summary":[],"encrypted_content":"gAAAA")").empty());
  assert(reasoning_replay(R"(,"content":[],"summary":[
             {"type":"summary_text","text":"Short"}])") == "Short");
  assert(reasoning_replay(R"(,"summary":[{"type":"summary_text",
             "text":"Short"}],"content":[{"type":"reasoning_text",
             "text":"The whole thought"}])") == "The whole thought");
  ExpectStatus(server.Post("/v1/responses",
                           R"({"input":[{"role":"user","content":"question"},
        {"type":"reasoning","summary":7}]})"),
               400);

  // An item type this server does not know is left out, tools announced in
  // an item count like the request's own, and a reference to a stored item
  // is refused, because a turn would be missing.
  const auto unknown = response_body(
      server.Post("/v1/responses",
                  R"({"input":[{"type":"additional_tools","role":"developer",
        "tools":[{"type":"namespace","name":"functions","tools":[
          {"type":"function","name":"lookup","parameters":{"type":"object",
           "properties":{"key":{"type":"string"}}}}]}]},
        {"type":"context_marker","id":"cm_1","data":{"a":1}},
        {"role":"user","content":"question"}]})"));
  assert(unknown.member_str("status") == "completed");
  const auto unknown_chat = server.backend->LastCall().chat;
  assert(unknown_chat.messages.size() == 1 &&
         unknown_chat.messages[0].content == "question" &&
         unknown_chat.tools.size() == 1 &&
         unknown_chat.tools[0].name == "lookup");
  ExpectStatus(server.Post("/v1/responses",
                           R"({"input":[{"type":"item_reference","id":"rs_1"},
        {"role":"user","content":"question"}]})"),
               400);
  ExpectStatus(
      server.Post("/v1/responses", R"({"input":[{"type":"context_marker"}]})"),
      400);

  // Codex re-sends developer items mid-conversation. They stay in place, so
  // the prompt before them is unchanged and reusable.
  const auto in_place =
      response_body(server.Post("/v1/responses",
                                R"({"instructions":"Base rules.","input":[
        {"role":"user","content":"first"},
        {"type":"message","role":"assistant","content":[
          {"type":"output_text","text":"noted","annotations":[]}]},
        {"type":"message","role":"developer","content":[
          {"type":"input_text","text":"Compacted state"}]},
        {"role":"user","content":"second"}]})"));
  assert(in_place.member_str("status") == "completed");
  const auto in_place_messages = server.backend->LastCall().chat.messages;
  assert(in_place_messages.size() == 5 &&
         in_place_messages[0].role ==
             superroc::tokenization::ChatRole::kSystem &&
         in_place_messages[0].content == "Base rules." &&
         in_place_messages[1].content == "first" &&
         in_place_messages[2].content == "noted" &&
         in_place_messages[3].role ==
             superroc::tokenization::ChatRole::kDeveloper &&
         in_place_messages[3].content == "Compacted state" &&
         in_place_messages[4].content == "second");

  // A developer item inside a replayed reasoning/function_call group waits
  // for the group to end instead of splitting the assistant turn.
  const auto replay_items = superroc::json::parse(R"([
      {"role":"user","content":"Check state."},
      {"type":"reasoning","summary":[
        {"type":"summary_text","text":"I will inspect."}]},
      {"type":"function_call","call_id":"call_1","name":"lookup",
       "arguments":"{\"key\":\"state\"}"},
      {"type":"function_call_output","call_id":"call_1","output":"OK"}])");
  const auto developer = superroc::json::parse(
      R"({"role":"developer","content":"Follow policy."})");
  for (const std::size_t position : {2U, 3U}) {
    auto input = superroc::json::Value::array();
    for (std::size_t i = 0; i < replay_items.size(); ++i) {
      if (i == position)
        input.push_back(developer);
      input.push_back(replay_items.items()[i]);
    }
    auto body = superroc::json::Value::object();
    body["input"] = std::move(input);
    const auto replay =
        response_body(server.Post("/v1/responses", body.dump()));
    assert(replay.member_str("status") == "completed");
    const auto grouped = server.backend->LastCall().chat.messages;
    assert(grouped.size() == 4);
    assert(grouped[0].role == superroc::tokenization::ChatRole::kUser &&
           grouped[1].role == superroc::tokenization::ChatRole::kAssistant &&
           grouped[1].content.empty() &&
           grouped[1].thought == "I will inspect." &&
           grouped[1].tool_calls.size() == 1 &&
           grouped[1].tool_calls[0].id == "call_1" &&
           grouped[2].role == superroc::tokenization::ChatRole::kDeveloper &&
           grouped[2].content == "Follow policy." &&
           grouped[3].role == superroc::tokenization::ChatRole::kTool &&
           grouped[3].tool_call_id == "call_1" && grouped[3].content == "OK");
  }

  // A developer item keeps its place when the next request repeats the history
  // and adds what the model did after it, with and without reasoning items.
  const auto messages_for = [&](std::string_view items) {
    const auto reply = response_body(server.Post(
        "/v1/responses", R"({"input":[)" + std::string(items) + "]}"));
    assert(reply.member_str("status") == "completed");
    return server.backend->LastCall().chat.messages;
  };
  const std::string served =
      R"({"role":"user","content":"Check state."},
         {"type":"message","role":"assistant","content":[
           {"type":"output_text","text":"Checked.","annotations":[]}]},
         {"role":"developer","content":"Go on."})";
  const std::string call =
      R"(,{"type":"function_call","call_id":"call_1","name":"lookup",
          "arguments":"{}"},
         {"type":"function_call_output","call_id":"call_1","output":"OK"})";
  const std::string reasoning =
      R"(,{"type":"reasoning","summary":[
          {"type":"summary_text","text":"I will look."}]})";
  const auto served_messages = messages_for(served);
  assert(served_messages.size() == 3);
  for (const auto& after : {call, reasoning + call}) {
    const auto repeated = messages_for(served + after);
    assert(repeated.size() == 5);
    for (std::size_t i = 0; i < served_messages.size(); ++i)
      assert(repeated[i].role == served_messages[i].role &&
             repeated[i].content == served_messages[i].content &&
             repeated[i].tool_calls.empty());
    assert(repeated[3].role == superroc::tokenization::ChatRole::kAssistant &&
           repeated[3].tool_calls.size() == 1 &&
           repeated[4].role == superroc::tokenization::ChatRole::kTool);
  }

  // The Responses API carries request-only fields with no native effect here
  // (hosted tool types, include, reasoning.summary, text.verbosity). Accept
  // them and keep every executable function tool, flattening the client-side
  // namespace grouping. Codex is one such client.
  const auto hosted = response_body(server.Post(
      "/v1/responses",
      R"({"model":"test","instructions":"You are a coding agent.","input":[
          {"type":"message","role":"developer","content":[
            {"type":"input_text","text":"AGENTS instructions"}]},
          {"type":"message","role":"user","content":[
            {"type":"input_text","text":"say hi"}]}],
        "reasoning":{"effort":"medium","summary":"auto"},
        "text":{"verbosity":"low"},
        "tool_choice":"auto","parallel_tool_calls":true,
        "store":false,"stream":false,
        "include":["reasoning.encrypted_content"],
        "prompt_cache_key":"cache-1","client_metadata":{"thread_id":"t-1"},
        "tools":[
          {"type":"function","name":"exec_command","strict":false,
           "parameters":{"type":"object",
             "properties":{"cmd":{"type":"string"}},"required":["cmd"]}},
          {"type":"namespace","name":"multi_agent_v1","tools":[
            {"type":"function","name":"close_agent","strict":false,
             "parameters":{"type":"object","properties":{}}}]},
          {"type":"web_search","external_web_access":false}]})"));
  assert(hosted.member_str("status") == "completed");
  const auto hosted_call = server.backend->LastCall();
  assert(hosted_call.chat.tools.size() == 2 &&
         hosted_call.chat.tools[0].name == "exec_command" &&
         hosted_call.chat.tools[1].name == "close_agent");
  assert(hosted_call.chat.reasoning.enabled == true &&
         hosted_call.chat.reasoning.effort ==
             superroc::ReasoningEffort::kMedium);
  assert(hosted_call.chat.messages.size() == 3 &&
         hosted_call.chat.messages[0].role ==
             superroc::tokenization::ChatRole::kSystem &&
         hosted_call.chat.messages[0].content == "You are a coding agent." &&
         hosted_call.chat.messages[2].content == "say hi");

  // Responses replays function calls and their outputs between turns under the
  // same call_id; the adapter folds them back into the prompt.
  const auto tool_replay = response_body(server.Post("/v1/responses",
                                                     R"({"input":[
          {"type":"message","role":"user","content":[
            {"type":"input_text","text":"list files"}]},
          {"type":"function_call","id":"fc_1","call_id":"call_1",
           "name":"exec_command","arguments":"{\"cmd\":\"ls\"}",
           "status":"completed"},
          {"type":"function_call_output","call_id":"call_1","output":"file.txt"},
          {"type":"message","role":"assistant","content":[
            {"type":"output_text","text":"Here are the files.",
             "annotations":[]}]}]})"));
  assert(tool_replay.member_str("status") == "completed");
  const auto tool_messages = server.backend->LastCall().chat.messages;
  assert(tool_messages.size() == 4);
  assert(tool_messages[1].role ==
             superroc::tokenization::ChatRole::kAssistant &&
         tool_messages[1].tool_calls.size() == 1 &&
         tool_messages[1].tool_calls[0].id == "call_1" &&
         tool_messages[1].tool_calls[0].name == "exec_command");
  assert(tool_messages[2].content == "file.txt" &&
         tool_messages[3].content == "Here are the files.");

  // The include leniency is Responses-only: endpoints that run the shared
  // compatibility validator (Messages) still reject it.
  ExpectStatus(
      server.Post(
          "/v1/messages",
          R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2,
                      "include":["x"]})"),
      400);

  const auto anthropic = response_body(
      server.Post("/v1/messages",
                  R"({"system":[{"type":"text","text":"Be concise."}],
          "messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],
          "max_tokens":2})"));
  assert(anthropic.member_str("stop_reason") == "end_turn");
  assert(server.backend->LastCall().chat.messages[0].content == "Be concise.");

  // Messages reports reasoning in its own block and restores replayed blocks
  // as the assistant thought.
  server.backend->SetOutput("<think>plan</think>answer");
  const auto thinking = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}],
          "thinking":{"type":"enabled","budget_tokens":1024}})"));
  const auto blocks = thinking.find("content")->items();
  assert(blocks.size() == 2 && blocks[0].member_str("type") == "thinking" &&
         blocks[0].member_str("thinking") == "plan" &&
         blocks[0].contains("signature") &&
         blocks[1].member_str("type") == "text" &&
         blocks[1].member_str("text") == "answer");
  assert(server.backend->LastCall().chat.reasoning.enabled == true);
  // budget_tokens caps the reasoning that the sampler allows (#266).
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{1024});
  response_body(server.Post("/v1/messages", R"({"messages":[
      {"role":"user","content":"hi"},
      {"role":"assistant","content":[
        {"type":"thinking","thinking":"plan","signature":""},
        {"type":"text","text":"answer"}]},
      {"role":"user","content":"next"}],
    "thinking":{"type":"disabled"}})"));
  const auto replayed = server.backend->LastCall().chat;
  assert(replayed.reasoning.enabled == false &&
         !replayed.reasoning.budget_tokens);

  // --reasoning-budget is a server default for Chat, Responses and Messages;
  // Messages budget_tokens overrides it per request.
  server.backend->reasoning.budget_tokens = 50;
  response_body(server.Post("/v1/responses", R"({"input":"hi"})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  response_body(
      server.Post("/v1/chat/completions", R"({"model":"test","messages":[
      {"role":"user","content":"hi"}]})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  response_body(server.Post("/v1/messages", R"({"messages":[
      {"role":"user","content":"hi"}],
      "thinking":{"type":"enabled","budget_tokens":8}})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{8});
  // As in llama.cpp, adaptive thinking takes no budget_tokens.
  response_body(server.Post("/v1/messages", R"({"messages":[
      {"role":"user","content":"hi"}],
      "thinking":{"type":"adaptive","budget_tokens":8}})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  // llama.cpp's thinking_budget_tokens sets it on Chat and Responses; -1
  // keeps the server default and 0 is thinking off.
  response_body(
      server.Post("/v1/chat/completions", R"({"model":"test","messages":[
      {"role":"user","content":"hi"}],"thinking_budget_tokens":0})"));
  assert(server.backend->LastCall().chat.reasoning.enabled == false);
  response_body(
      server.Post("/v1/chat/completions", R"({"model":"test","messages":[
      {"role":"user","content":"hi"}],"thinking_budget_tokens":-1})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  response_body(server.Post("/v1/responses",
                            R"({"input":"hi","thinking_budget_tokens":12})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{12});
  for (const auto* invalid : {"-2", "1.5", "\"8\""}) {
    const auto rejected = server.Post(
        "/v1/chat/completions", std::string(R"({"model":"test","messages":[
        {"role":"user","content":"hi"}],"thinking_budget_tokens":)") +
                                    invalid + "}");
    ExpectStatus(rejected, 400);
    assert(rejected.find("thinking_budget_tokens") != std::string::npos);
  }
  for (const auto* path : {"/v1/chat/completions", "/v1/responses"}) {
    const auto input = superroc::json::parse(
        std::string_view(path) == "/v1/responses"
            ? R"({"input":"hi"})"
            : R"({"model":"test","messages":[{"role":"user","content":"hi"}]})");
    for (const auto* field :
         {"reasoning_budget_tokens", "thinking_budget_tokens"}) {
      for (const auto* value : {"-1", "0", "16", "2147483647"}) {
        auto body = input;
        body[field] = superroc::json::parse(value);
        response_body(server.Post(path, body.dump()));
        // 0 is thinking off, and the server's limit stands beside it.
        assert((server.backend->LastCall().chat.reasoning.enabled == false) ==
               (std::string_view(value) == "0"));
        const auto expected =
            std::string_view(value) == "-1" || std::string_view(value) == "0"
                ? std::size_t{50}
                : static_cast<std::size_t>(body[field].as_double());
        assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
               expected);
      }
      for (const auto* invalid : {"-2", "1.5", "\"8\"", "2147483648", "1e30"}) {
        auto body = input;
        body[field] = superroc::json::parse(invalid);
        const auto rejected = server.Post(path, body.dump());
        ExpectStatus(rejected, 400);
        assert(rejected.find(field) != std::string::npos);
      }
    }
    auto body = input;
    body["reasoning_budget_tokens"] = 4;
    body["thinking_budget_tokens"] = 16;
    response_body(server.Post(path, body.dump()));
    assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
           std::size_t{4});
    body["reasoning_budget_tokens"] = -1;
    response_body(server.Post(path, body.dump()));
    assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
           std::size_t{50});
    body["reasoning_budget_tokens"] = superroc::json::Value{};
    response_body(server.Post(path, body.dump()));
    assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
           std::size_t{16});
  }
  for (const auto* invalid : {"2147483648", "18446744073709551616", "1e30"}) {
    const auto rejected =
        server.Post("/v1/messages",
                    std::string(R"({"messages":[{"role":"user","content":"hi"}],
        "thinking":{"type":"enabled","budget_tokens":)") +
                        invalid + "}}");
    ExpectStatus(rejected, 400);
    assert(rejected.find("thinking.budget_tokens") != std::string::npos);
  }
  server.backend->reasoning.budget_tokens.reset();
  assert(replayed.messages.size() == 3 &&
         replayed.messages[1].thought == "plan" &&
         replayed.messages[1].content == "answer");

  // An explicit content phase preserves requested literal reasoning tags.
  // The default automatic phase above still recognizes reasoning blocks.
  server.backend->initial_output_state_override =
      FakeBackend::InitialOutputState::kContent;
  const std::string literal_thinking = "<think>literal example</think>";
  server.backend->SetOutput(literal_thinking);
  const auto literal = response_body(
      server.Post("/v1/messages", R"({"messages":[{"role":"user","content":
        "Copy this XML exactly: <think>literal example</think>"}],
        "thinking":{"type":"disabled"}})"));
  assert(server.backend->LastCall().chat.reasoning.enabled == false);
  const auto literal_blocks = literal.find("content")->items();
  assert(literal_blocks.size() == 1 &&
         literal_blocks[0].member_str("type") == "text" &&
         literal_blocks[0].member_str("text") == literal_thinking &&
         "disabled thinking preserves literal tags as one text block");
  server.backend->initial_output_state_override.reset();

  server.backend->SetOutput("answer");
  const auto plain = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})"));
  assert(plain.find("content")->items().size() == 1 &&
         plain.find("content")->items()[0].member_str("text") == "answer");
  for (const auto* invalid :
       {R"({"messages":[{"role":"user","content":[
           {"type":"thinking","thinking":"plan"}]}]})",
        R"({"messages":[{"role":"user","content":"hi"}],"thinking":true})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "thinking":{"type":"enabled","budget_tokens":0}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "thinking":{"type":"adaptive","display":"full"}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":{"effort":"adaptive"}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":{"effort":"minimal"}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":"high"})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":{"format":{"type":"json_schema"}}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "reasoning_effort":"highest"})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "chat_template_kwargs":{"enable_thinking":"yes"}})"})
    ExpectStatus(server.Post("/v1/messages", invalid), 400);

  // The reasoning fields Claude Code sends on every request. Adaptive keeps
  // the server's thinking default and the reasoning is still returned.
  server.backend->SetOutput("<think>plan</think>answer");
  for (const bool server_thinking : {false, true}) {
    server.backend->reasoning.enabled = server_thinking;
    server.backend->reasoning.effort = superroc::ReasoningEffort::kLow;
    const auto adaptive = response_body(
        server.Post("/v1/messages", R"({"max_tokens":256,"stream":false,
            "thinking":{"type":"adaptive","display":"omitted"},
            "output_config":{"effort":"xhigh"},
            "messages":[{"role":"user","content":"hi"}]})"));
    if (server_thinking)
      assert(adaptive.find("content")->items()[0].member_str("thinking") ==
             "plan");
    const auto reasoning = server.backend->LastCall().chat.reasoning;
    assert(reasoning.enabled == server_thinking);
    assert(reasoning.effort == superroc::ReasoningEffort::kXHigh);
  }
  server.backend->reasoning = {};
  const auto updates = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}],
          "thinking":{"type":"enabled","display":"updates"}})"));
  assert(updates.find("content")->items()[0].member_str("thinking") == "plan");
  // Effort never enables thinking, and thinking that is off has no level.
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "thinking":{"type":"disabled"},"output_config":{"effort":"low"}})"));
  assert(server.backend->LastCall().chat.reasoning.enabled == false);
  assert(!server.backend->LastCall().chat.reasoning.effort.has_value());

  // Messages tools map onto the Chat tool path: declarations, tool_choice,
  // tool_use output and replayed tool_use/tool_result history.
  const std::string weather_tool = R"([{"name":"get_weather",
      "description":"Get weather","input_schema":{"type":"object",
      "properties":{"city":{"type":"string"}},"required":["city"]}}])";
  server.backend->SetOutput(
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>");
  const auto called = response_body(server.Post(
      "/v1/messages", R"({"max_tokens":64,"tool_choice":{"type":"any"},
          "messages":[{"role":"user","content":"weather in Rome?"}],
          "tools":)" + weather_tool +
                          "}"));
  assert(called.member_str("stop_reason") == "tool_use");
  const auto call_blocks = called.find("content")->items();
  assert(call_blocks.size() == 1 &&
         call_blocks[0].member_str("type") == "tool_use" &&
         !call_blocks[0].member_str("id").empty() &&
         call_blocks[0].member_str("name") == "get_weather" &&
         call_blocks[0].find("input")->member_str("city") == "Rome");
  const auto declared = server.backend->LastCall().chat;
  assert(declared.tools.size() == 1 &&
         declared.tools[0].name == "get_weather" &&
         declared.tools[0].description == "Get weather" &&
         declared.tool_choice ==
             superroc::server::ChatRequest::ToolChoice::kRequired &&
         declared.constrained_tools);
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "tool_choice":{"type":"tool","name":"get_weather"},
          "tools":)" + weather_tool +
                                "}"));
  assert(server.backend->LastCall().chat.forced_tool_name == "get_weather" &&
         !server.backend->LastCall().chat.parallel_tool_calls);
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "tool_choice":{"type":"auto","disable_parallel_tool_use":true},
          "tools":)" + weather_tool +
                                "}"));
  assert(server.backend->LastCall().chat.tool_choice ==
             superroc::server::ChatRequest::ToolChoice::kAuto &&
         !server.backend->LastCall().chat.parallel_tool_calls);
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "tool_choice":{"type":"none"},"tools":)" +
                                weather_tool + "}"));
  assert(server.backend->LastCall().chat.tool_choice ==
             superroc::server::ChatRequest::ToolChoice::kNone &&
         !server.backend->LastCall().chat.constrained_tools);

  server.backend->SetOutput("It is sunny.");
  const auto answered = response_body(server.Post("/v1/messages", R"({
      "tools":)" + weather_tool + R"(,"messages":[
        {"role":"user","content":"weather in Rome?"},
        {"role":"assistant","content":[
          {"type":"thinking","thinking":"look it up","signature":""},
          {"type":"text","text":"Checking."},
          {"type":"tool_use","id":"toolu_1","name":"get_weather",
           "input":{"city":"Rome"}}]},
        {"role":"user","content":[
          {"type":"tool_result","tool_use_id":"toolu_1","content":"sunny"},
          {"type":"tool_result","tool_use_id":"toolu_2","is_error":true,
           "content":[{"type":"text","text":"timeout"}]},
          {"type":"text","text":"thanks"}]}]})"));
  assert(answered.member_str("stop_reason") == "end_turn" &&
         answered.find("content")->items()[0].member_str("text") ==
             "It is sunny.");
  const auto history = server.backend->LastCall().chat.messages;
  assert(history.size() == 5);
  assert(history[1].role == superroc::tokenization::ChatRole::kAssistant &&
         history[1].thought == "look it up" &&
         history[1].content == "Checking." &&
         history[1].tool_calls.size() == 1 &&
         history[1].tool_calls[0].id == "toolu_1" &&
         history[1].tool_calls[0].name == "get_weather" &&
         history[1].tool_calls[0].arguments.size() == 1 &&
         history[1].tool_calls[0].arguments[0].name == "city" &&
         history[1].tool_calls[0].arguments[0].value == "Rome");
  assert(history[2].role == superroc::tokenization::ChatRole::kTool &&
         history[2].tool_call_id == "toolu_1" && history[2].content == "sunny");
  assert(history[3].role == superroc::tokenization::ChatRole::kTool &&
         history[3].tool_call_id == "toolu_2" &&
         history[3].content == "timeout");
  assert(history[4].role == superroc::tokenization::ChatRole::kUser &&
         history[4].content == "thanks");

  const auto calls_before = server.backend->calls.load();
  for (const auto& invalid : std::vector<std::string>{
           R"({"messages":[{"role":"user","content":"hi"}],"tools":{}})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tools":[{"type":"web_search_20250305","name":"web_search"}]})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tools":[{"name":"f"}]})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tool_choice":{"type":"any"}})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tool_choice":"auto","tools":)" +
               weather_tool + "}",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tool_choice":{"type":"auto","disable_parallel_tool_use":1},
               "tools":)" +
               weather_tool + "}",
           R"({"messages":[{"role":"assistant","content":[{"type":"tool_use",
               "id":"toolu_1","name":"f","input":"{}"}]}]})",
           R"({"messages":[{"role":"assistant","content":[{"type":"tool_use",
               "name":"f","input":{}}]}]})",
           R"({"messages":[{"role":"user","content":[{"type":"tool_result",
               "content":"x"}]}]})",
           R"({"messages":[{"role":"user","content":[{"type":"tool_result",
               "tool_use_id":"toolu_1","content":[{"type":"image"}]}]}]})",
       })
    ExpectStatus(server.Post("/v1/messages", invalid), 400);
  assert(server.backend->calls == calls_before);
  // Results of parallel calls come back in the order they finished. They reach
  // the model in the order of the calls, whichever API sent them; a run that
  // holds a result for another call stays as it was sent.
  server.backend->SetOutput("done");
  const auto results = [&](std::string_view path, const std::string& body) {
    response_body(server.Post(path, body));
    std::string order;
    for (const auto& message : server.backend->LastCall().chat.messages)
      if (message.role == superroc::tokenization::ChatRole::kTool)
        order += message.tool_call_id + "=" + message.content + " ";
    return order;
  };
  for (const auto& [first, second, expected] :
       {std::array<std::string, 3>{"b", "a", "a=ra b=rb "},
        std::array<std::string, 3>{"a", "b", "a=ra b=rb "},
        std::array<std::string, 3>{"x", "a", "x=rx a=ra "}}) {
    const auto chat_call = [](const std::string& id) {
      return R"({"id":")" + id +
             R"(","type":"function","function":{"name":"f","arguments":"{}"}})";
    };
    const auto chat_result = [](const std::string& id) {
      return R"(,{"role":"tool","tool_call_id":")" + id + R"(","content":"r)" +
             id + R"("})";
    };
    assert(
        results("/v1/chat/completions",
                R"({"model":"test","messages":[{"role":"user","content":"go"},
                       {"role":"assistant","content":null,"tool_calls":[)" +
                    chat_call("a") + "," + chat_call("b") + "]}" +
                    chat_result(first) + chat_result(second) + "]}") ==
        expected);
    const auto messages_call = [](const std::string& id) {
      return R"({"type":"tool_use","id":")" + id +
             R"(","name":"f","input":{}})";
    };
    const auto messages_result = [](const std::string& id) {
      return R"({"type":"tool_result","tool_use_id":")" + id +
             R"(","content":"r)" + id + R"("})";
    };
    assert(results("/v1/messages",
                   R"({"max_tokens":8,"messages":[
                       {"role":"user","content":"go"},
                       {"role":"assistant","content":[)" +
                       messages_call("a") + "," + messages_call("b") +
                       R"(]},{"role":"user","content":[)" +
                       messages_result(first) + "," + messages_result(second) +
                       "]}]}") == expected);
    const auto item_call = [](const std::string& id) {
      return R"(,{"type":"function_call","call_id":")" + id +
             R"(","name":"f","arguments":"{}"})";
    };
    const auto item_result = [](const std::string& id) {
      return R"(,{"type":"function_call_output","call_id":")" + id +
             R"(","output":"r)" + id + R"("})";
    };
    assert(results("/v1/responses",
                   R"({"input":[{"role":"user","content":"go"})" +
                       item_call("a") + item_call("b") + item_result(first) +
                       item_result(second) + "]}") == expected);
  }

  // Image blocks in a user turn and in a tool result reach the backend as
  // images at their place in the text, from a base64 source.
  server.backend->SetOutput("seen");
  response_body(server.Post("/v1/messages", R"({"max_tokens":8,"messages":[
      {"role":"user","content":[
        {"type":"text","text":"look: "},
        {"type":"image","source":{"type":"base64","media_type":"image/png",
          "data":"AQID"}},
        {"type":"text","text":"what is it?"}]}]})"));
  {
    const auto sent = server.backend->LastCall().chat.messages.back();
    assert(sent.role == superroc::tokenization::ChatRole::kUser &&
           sent.content == "look: what is it?" && sent.images.size() == 1 &&
           sent.images[0].offset == 6 &&
           *sent.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}));
  }
  response_body(server.Post("/v1/messages", R"({"max_tokens":8,"messages":[
      {"role":"user","content":"read it"},
      {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1",
        "name":"read","input":{}}]},
      {"role":"user","content":[
        {"type":"tool_result","tool_use_id":"toolu_1","content":[
          {"type":"text","text":"swatch.png"},
          {"type":"image","source":{"type":"base64","media_type":"image/jpeg",
            "data":"BAUG"}}]},
        {"type":"text","text":"which color?"}]}]})"));
  {
    const auto sent = server.backend->LastCall().chat.messages;
    assert(sent.size() == 4 &&
           sent[2].role == superroc::tokenization::ChatRole::kTool &&
           sent[2].tool_call_id == "toolu_1" &&
           sent[2].content == "swatch.png" && sent[2].images.size() == 1 &&
           sent[2].images[0].offset == 10 &&
           *sent[2].images[0].bytes == std::vector<std::uint8_t>({4, 5, 6}) &&
           sent[3].role == superroc::tokenization::ChatRole::kUser &&
           sent[3].images.empty() && sent[3].content == "which color?");
  }
  // The streamed path takes the same parsed turn.
  const auto streamed_image = server.Post("/v1/messages", R"({"stream":true,
      "max_tokens":8,"messages":[{"role":"user","content":[
        {"type":"image","source":{"type":"base64","media_type":"image/png",
          "data":"AQID"}},
        {"type":"text","text":"what is it?"}]}]})");
  ExpectStatus(streamed_image, 200);
  assert(streamed_image.find("event: message_start\n") != std::string::npos);
  {
    const auto sent = server.backend->LastCall().chat.messages.back();
    assert(sent.content == "what is it?" && sent.images.size() == 1 &&
           sent.images[0].offset == 0);
  }
  // Unsupported spellings stay errors that name the problem.
  const auto calls_before_images = server.backend->calls.load();
  for (const auto& [body, expected] :
       {std::pair<std::string, std::string>{
            R"({"messages":[{"role":"user","content":[{"type":"image",
                 "source":{"type":"base64","media_type":"image/gif",
                 "data":"AA=="}}]}]})",
            "image/gif"},
        {R"({"messages":[{"role":"user","content":[{"type":"image",
              "source":{"type":"url","url":"file:///tmp/x.png"}}]}]})",
         "HTTPS"},
        {R"({"messages":[{"role":"user","content":[{"type":"image",
              "source":{"type":"file","file_id":"f"}}]}]})",
         "base64 or url source"},
        {R"({"messages":[{"role":"assistant","content":[{"type":"image",
              "source":{"type":"base64","media_type":"image/png",
              "data":"AQID"}}]}]})",
         "'image' block is not supported in this turn"}}) {
    const auto rejected = server.Post("/v1/messages", body);
    ExpectStatus(rejected, 400);
    const auto error = parse(rejected.substr(rejected.find("\r\n\r\n") + 4));
    assert(error.find("error")->member_str("message").find(expected) !=
           std::string::npos);
  }
  assert(server.backend->calls == calls_before_images);
  // A turn cut by max_tokens reports the cut, as Chat finish_reason does,
  // even when a complete call precedes it.
  server.backend->SetOutput(
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>");
  const auto truncated = response_body(server.Post(
      "/v1/messages", R"({"max_tokens":1,"tool_choice":{"type":"auto"},
          "messages":[{"role":"user","content":"weather in Rome?"}],
          "tools":)" + weather_tool +
                          "}"));
  assert(truncated.member_str("stop_reason") == "max_tokens");
  // Without declared tools, call markup stays visible text as before.
  server.backend->SetOutput("<tool_call>leak");
  const auto undeclared = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})"));
  assert(undeclared.member_str("stop_reason") == "end_turn" &&
         undeclared.find("content")->items().size() == 1 &&
         undeclared.find("content")->items()[0].member_str("text") ==
             "<tool_call>leak");

  // Streamed Messages use Anthropic SSE events over the same filters.
  const auto sse_events = [](const std::string& wire) {
    std::vector<superroc::json::Value> events;
    for (auto data = wire.find("data: "); data != std::string::npos;
         data = wire.find("data: ", data + 6)) {
      const auto end = wire.find("\n\n", data);
      events.push_back(superroc::json::parse(
          std::string_view(wire).substr(data + 6, end - data - 6)));
    }
    return events;
  };
  server.backend->SetOutput("<think>plan</think>answer");
  const auto streamed_text =
      server.Post("/v1/messages", R"({"stream":true,"max_tokens":64,
          "thinking":{"type":"enabled","budget_tokens":1024},
          "messages":[{"role":"user","content":"hi"}]})");
  ExpectStatus(streamed_text, 200);
  assert(streamed_text.find("text/event-stream") != std::string::npos &&
         streamed_text.find("event: message_start\n") != std::string::npos);
  std::vector<std::string> types;
  std::string thought, answer;
  const auto text_events = sse_events(streamed_text);
  for (const auto& event : text_events) {
    types.push_back(event.member_str("type"));
    if (const auto* delta = event.find("delta");
        delta && delta->member_str("type") == "thinking_delta")
      thought += delta->member_str("thinking");
    else if (delta && delta->member_str("type") == "text_delta")
      answer += delta->member_str("text");
  }
  assert(thought == "plan" && answer == "answer");
  // Thinking blocks keep the trimmed reasoning Messages reported before
  // streaming, buffered and streamed alike.
  server.backend->SetOutput("<think>\nplan\n\nmore\n</think>\n\nanswer");
  for (const bool stream : {false, true}) {
    const auto framed =
        server.Post("/v1/messages",
                    std::string(R"({"max_tokens":64,"stream":)") +
                        (stream ? "true" : "false") +
                        R"(,"thinking":{"type":"enabled","budget_tokens":1024},
            "messages":[{"role":"user","content":"hi"}]})");
    ExpectStatus(framed, 200);
    std::string framed_thought;
    if (stream) {
      for (const auto& event : sse_events(framed))
        if (const auto* delta = event.find("delta");
            delta && delta->member_str("type") == "thinking_delta")
          framed_thought += delta->member_str("thinking");
    } else {
      framed_thought =
          response_body(framed).find("content")->items()[0].member_str(
              "thinking");
    }
    assert(framed_thought == "plan\n\nmore");
  }
  assert(types.front() == "message_start" && types.back() == "message_stop");
  assert(text_events[1].find("content_block")->member_str("type") ==
             "thinking" &&
         text_events[1].member_size("index") == 0);
  const auto& text_done = text_events[text_events.size() - 2];
  assert(text_done.member_str("type") == "message_delta" &&
         text_done.find("delta")->member_str("stop_reason") == "end_turn" &&
         text_done.find("usage")->member_size("input_tokens") == 2 &&
         text_done.find("usage")->member_size("cache_read_input_tokens") == 8);
  assert(std::ranges::count(types, "content_block_start") == 2 &&
         std::ranges::count(types, "content_block_stop") == 2);

  server.backend->SetOutput(
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>");
  const auto streamed_tool = server.Post(
      "/v1/messages", R"({"stream":true,"tool_choice":{"type":"any"},
          "messages":[{"role":"user","content":"weather in Rome?"}],
          "tools":)" + weather_tool +
                          "}");
  ExpectStatus(streamed_tool, 200);
  assert(streamed_tool.find("<tool_call>") == std::string::npos);
  bool tool_started = false;
  std::string partial_json, stop_reason;
  for (const auto& event : sse_events(streamed_tool)) {
    if (const auto* block = event.find("content_block"))
      tool_started |= block->member_str("type") == "tool_use" &&
                      block->member_str("name") == "get_weather";
    if (const auto* delta = event.find("delta")) {
      if (delta->member_str("type") == "input_json_delta")
        partial_json += delta->member_str("partial_json");
      if (event.member_str("type") == "message_delta")
        stop_reason = delta->member_str("stop_reason");
    }
  }
  assert(tool_started && stop_reason == "tool_use" &&
         superroc::json::parse(partial_json).member_str("city") == "Rome");

  server.backend->failure = 6;
  const auto failed_messages = server.Post(
      "/v1/messages",
      R"({"stream":true,"messages":[{"role":"user","content":"hi"}]})");
  ExpectStatus(failed_messages, 200);  // Fake backend fails after headers.
  const auto failed_events = sse_events(failed_messages);
  assert(failed_events.back().member_str("type") == "error" &&
         failed_events.back().find("error")->member_str("type") ==
             "api_error" &&
         failed_messages.find("event: message_stop") == std::string::npos);
  server.backend->failure = 0;
  server.backend->SetOutput("ok");
}

void TestTeamPromptCount() {
  RunningServer server;
  server.backend->chat_token_count = 1234;
  // The team mode of the model reads the tool it hands tasks over with too.
  const auto counted =
      server.Post("/v1/messages/count_tokens", R"({"model":"test:team",
      "messages":[{"role":"user","content":"hi"}],
      "tools":[{"name":"look","input_schema":{"type":"object"}}]})");
  ExpectStatus(counted, 200);
  assert(counted.find(R"({"input_tokens":1234})") != std::string::npos);
  assert(server.backend->counted_tools == 2 && server.backend->calls == 0);
  ExpectStatus(server.Post("/v1/messages/count_tokens",
                           R"({"model":"other:team","messages":[
                             {"role":"user","content":"hi"}]})"),
               404);
  ExpectStatus(server.Post("/v1/messages/count_tokens",
                           R"({"model":"test:team",
      "messages":[{"role":"user","content":"hi"}],
      "tools":[{"name":"delegate","input_schema":{"type":"object"}}]})"),
               400);
}

void TestModelInputModalities() {
  RunningServer server;
  // Keep the same model ID: capability follows the loaded backend, not its
  // name.
  for (const bool images : {false, true, false}) {
    server.backend->image_support = images;
    const auto response = server.Send("GET /v1/models HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 200);
    const auto listing =
        superroc::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    assert(listing.member_str("object") == "list");
    const auto& models = listing.find("data")->items();
    // The model itself comes first, then its team mode.
    assert(models.size() == 2);
    assert(models[1].member_str("id") == "test:team");
    const auto& model = models[0];
    assert(model.member_str("id") == "test");
    assert(model.member_str("owned_by") == "superroc");
    assert(model.member_size("context_length") == 65536);
    const auto* architecture = model.find("architecture");
    assert(architecture != nullptr);
    const auto* modalities = architecture->find("input_modalities");
    assert(modalities != nullptr);
    assert(modalities->dump() ==
           (images ? R"(["text","image"])" : R"(["text"])"));
  }
}

void TestRawCompletionStreaming() {
  RunningServer server;
  using superroc::json::parse;
  const auto models = server.Send("GET /v1/models HTTP/1.1\r\n\r\n");
  ExpectStatus(models, 200);
  const auto listing = parse(models.substr(models.find("\r\n\r\n") + 4));
  assert(listing.find("data")->items()[0].member_size("context_length") ==
         65536);

  // One model by id: the same entry the list holds, or 404.
  const auto first_id = listing.find("data")->items()[0].member_str("id");
  const auto one =
      server.Send("GET /v1/models/" + first_id + " HTTP/1.1\r\n\r\n");
  ExpectStatus(one, 200);
  const auto entry = parse(one.substr(one.find("\r\n\r\n") + 4));
  assert(entry.member_str("id") == first_id &&
         entry.member_size("context_length") == 65536);
  const auto none =
      server.Send("GET /v1/models/no-such-model HTTP/1.1\r\n\r\n");
  ExpectStatus(none, 404);
  assert(parse(none.substr(none.find("\r\n\r\n") + 4))
             .find("error")
             ->member_str("code") == "model_not_found");

  const auto response = server.Post(
      "/v1/completions",
      R"({"prompt":"hello","max_tokens":256,"stream":true,"stream_options":{"include_usage":true},"ignore_eos":true})");
  ExpectStatus(response, 200);
  assert(response.find("text/event-stream") != std::string::npos);
  std::vector<superroc::json::Value> events;
  std::size_t offset = 0;
  while ((offset = response.find("data: ", offset)) != std::string::npos) {
    const auto begin = offset + 6;
    const auto end = response.find("\n\n", begin);
    assert(end != std::string::npos);
    const auto data = std::string_view(response).substr(begin, end - begin);
    if (data != "[DONE]")
      events.push_back(parse(data));
    offset = end + 2;
  }
  assert(events.size() == 3);
  const auto& content = events[0];
  assert(content.member_str("object") == "text_completion");
  assert(content.find("choices")->items().size() == 1);
  assert(content.find("choices")->items()[0].member_str("text") == "ok");
  assert(content.find("choices")->items()[0].find("finish_reason")->is_null());
  assert(content.find("usage") == nullptr);
  const auto& terminal = events[1];
  assert(terminal.find("choices")->items().size() == 1);
  assert(terminal.find("choices")->items()[0].member_str("text").empty());
  assert(terminal.find("choices")->items()[0].member_str("finish_reason") ==
         "stop");
  assert(terminal.find("usage") == nullptr);
  const auto* timings = terminal.find("timings");
  assert(timings != nullptr);
  assert(timings->member_size("prompt_n") == 2);
  assert(timings->member_double("prompt_ms") == 4);
  assert(timings->member_size("predicted_n") == 1);
  assert(timings->member_size("cache_n") == 8);
  const auto& usage = events[2];
  assert(usage.find("choices")->items().empty());
  assert(usage.find("usage")->member_size("completion_tokens") == 1);
  assert(timings->member_double("predicted_per_second", -1) == 0.0);
  assert(usage.find("usage")->member_double("completion_tokens_per_second",
                                            -1) == 0.0);
  assert(usage.find("usage")->member_size("cached_tokens") == 8);
  assert(response.find("data: [DONE]\n\n") != std::string::npos);
  assert(server.backend->last_ignore_eos);
  assert(server.backend->LastCall().max_tokens == 256);

  const auto without_usage =
      server.Post("/v1/completions", R"({"prompt":"hello","stream":true})");
  ExpectStatus(without_usage, 200);
  assert(without_usage.find("\"timings\":") != std::string::npos);
  assert(without_usage.find("\"usage\":") == std::string::npos);

  for (const int failure : {1, 5, 6}) {
    server.backend->failure = failure;
    // Before streaming, the client gets the fixed internal-error text;
    // the thrown cause stays in the server log. A failure after streaming
    // starts keeps its in-stream error event, also with fixed text.
    const std::string message =
        failure == 6 ? "generation failed" : "internal server error";
    for (
        const auto& [path, body] : {
            std::pair{
                "/v1/completions",
                R"({"prompt":"hello","stream":true,"stream_options":{"include_usage":true}})"},
            std::pair{
                "/v1/chat/completions",
                R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
            std::pair{"/v1/responses", R"({"input":"hello","stream":true})"},
        }) {
      const auto failed = server.Post(path, body);
      ExpectStatus(failed, failure == 6 ? 200 : 500);
      assert(failed.find("\"message\":\"" + message + "\"") !=
             std::string::npos);
      if (failure != 6) {
        assert(failed.find("Content-Type: application/json") !=
               std::string::npos);
        assert(failed.find("data: ") == std::string::npos);
        assert(failed.find("\"code\":\"server_exception\"") !=
               std::string::npos);
        continue;
      }
      const bool responses = std::string_view(path) == "/v1/responses";
      assert(failed.find(responses ? "\"code\":\"server_error\""
                                   : "\"code\":\"generation_failed\"") !=
             std::string::npos);
      assert(failed.find(responses ? "event: response.failed"
                                   : "data: [DONE]\n\n") != std::string::npos);
      assert(failed.find("event: response.completed") == std::string::npos);
      assert(failed.ends_with("0\r\n\r\n"));
    }
  }
  server.backend->failure = 0;

  for (
      const auto* body : {
          R"({"prompt":"hello","stream_options":{"include_usage":true}})",
          R"({"prompt":"hello","stream":true,"stream_options":{"include_usage":"true"}})",
          R"({"prompt":"hello","stream":true,"stream_options":{"other":true}})",
          R"({"prompt":"hello","ignore_eos":1})",
          R"({"prompt":"hello","stream":true,"text":{"format":{"type":"json_object"}}})",
          R"({"prompt":"hello","stream":true,"reasoning":{"effort":"none"}})",
      })
    ExpectStatus(server.Post("/v1/completions", body), 400);

  // Raw Completions owns the fixed-length contract; every other text endpoint
  // rejects the field instead of silently generating a shorter run.
  ExpectStatus(
      server.Post(
          "/v1/chat/completions",
          R"({"model":"test","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"ignore_eos":true})"),
      400);
}

// A generic failure keeps its cause in the server log, not only in the
// client's response, whether it happens before or after streaming starts.
void TestTooComplexSchemaIsBadRequest() {
  RunningServer server;
  server.backend->failure = 10;
  for (const std::string stream : {"false", "true"})
    for (
        const auto& [path, body] : {
            std::pair{"/v1/completions", R"("prompt":"hello")"},
            std::pair{
                "/v1/chat/completions",
                R"("model":"test","messages":[{"role":"user","content":"hello"}])"},
            std::pair{"/v1/responses", R"("input":"hello")"},
            std::pair{
                "/v1/messages",
                R"("max_tokens":4,"messages":[{"role":"user","content":"hello"}])"},
        }) {
      const auto refused =
          server.Post(path, R"({"stream":)" + stream + "," + body + "}");
      ExpectStatus(refused, 400);
      assert(refused.find("400 Bad Request") != std::string::npos);
      assert(refused.find("too many alternatives") != std::string::npos);
      assert(refused.find("invalid_request_error") != std::string::npos);
      assert(refused.find("schema_too_complex") != std::string::npos);
      assert(refused.find("Retry-After") == std::string::npos);
    }
}

void TestGenerationFailureLogsCause() {
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  {
    RunningServer server;
    for (const int failure : {1, 6}) {
      server.backend->failure = failure;
      for (const auto* path :
           {"/v1/completions", "/v1/chat/completions", "/v1/responses"}) {
        const std::string body =
            std::string_view(path) == "/v1/chat/completions"
                ? R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"
            : std::string_view(path) == "/v1/responses"
                ? R"({"input":"hello","stream":true})"
                : R"({"prompt":"hello","stream":true})";
        ExpectStatus(server.Post(path, body), failure == 6 ? 200 : 500);
      }
    }
  }
  std::clog.rdbuf(previous_sink);
  const std::string log = output.str();
  const auto count = [&log](std::string_view needle) {
    std::size_t found = 0;
    for (auto at = log.find(needle); at != std::string::npos;
         at = log.find(needle, at + 1))
      ++found;
    return found;
  };
  // Before streaming, the HTTP handler logs the cause with the request ID.
  assert(count("event=server_exception reason=context exceeded") == 3);
  // After streaming starts, each endpoint logs it once beside its stable code.
  assert(count("[ERROR] [chat] context exceeded") == 3);
}

// SR-02: a backend failure mid-stream reaches the SSE error event only as
// fixed text; backend internals (paths, HIP errors) stay in the server log.
void TestStreamErrorEventHidesBackendDetail() {
  RunningServer server;
  server.backend->failure = 9;
  for (
      const auto& [path, body] : {
          std::pair{"/v1/completions", R"({"prompt":"hello","stream":true})"},
          std::pair{
              "/v1/chat/completions",
              R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
          std::pair{"/v1/responses", R"({"input":"hello","stream":true})"},
      }) {
    const auto failed = server.Post(path, body);
    ExpectStatus(failed, 200);
    assert(failed.find("\"message\":\"generation failed\"") !=
           std::string::npos);
    assert(failed.find("/secret/path") == std::string::npos);
    assert(failed.find("HIP error") == std::string::npos);
  }
  server.backend->failure = 0;
}

void TestDeviceLoss() {
  std::atomic<int> hook_calls{0};
  RunningServer server({.on_device_lost = [&] { ++hook_calls; }});
  const std::string chat =
      R"({"model":"test","messages":[{"role":"user","content":"hi"}]})";

  // A failure while the device still accepts work keeps the existing contract.
  server.backend->failure = 4;
  const auto failed = server.Post("/v1/completions", R"({"prompt":"hello"})");
  ExpectStatus(failed, 500);
  assert(failed.find("\"code\":\"server_exception\"") != std::string::npos);
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  ExpectStatus(server.Send("GET /ready HTTP/1.1\r\n\r\n"), 200);
  assert(hook_calls == 0);

  // A stream has committed its status; the terminal event names the loss.
  server.backend->failure = 7;
  const auto stream =
      server.Post("/v1/completions", R"({"prompt":"hello","stream":true})");
  ExpectStatus(stream, 200);
  assert(stream.find("\"code\":\"device_lost\"") != std::string::npos);
  assert(stream.find(superroc::server::kDeviceLostMessage) !=
         std::string::npos);
  assert(hook_calls == 1);

  server.backend->failure = 0;
  for (const std::string path : {"/health", "/v1/health", "/healthz", "/ready",
                                 "/v1/ready", "/readyz"}) {
    const auto response = server.Send("GET " + path + " HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 503);
    assert(response.find("\"status\":\"device_lost\"") != std::string::npos);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
  }
  const int calls = server.backend->calls;
  for (const auto& [path, body] :
       {std::pair<std::string, std::string>{"/v1/chat/completions", chat},
        {"/v1/completions", R"({"prompt":"hello","stream":true})"},
        {"/v1/embeddings", R"({"input":"hello"})"}}) {
    const auto response = server.Post(path, body);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(response.find("Retry-After") == std::string::npos);
  }
  assert(server.backend->calls == calls);
  // Routes that never reach the device keep answering.
  ExpectStatus(server.Send("GET /v1/models HTTP/1.1\r\n\r\n"), 200);
  ExpectStatus(server.Send("GET /metrics HTTP/1.1\r\n\r\n"), 200);
  assert(hook_calls == 1);

  // Before a response starts, the failing request itself gets the 503.
  std::atomic<int> first_hook_calls{0};
  RunningServer first({.on_device_lost = [&] { ++first_hook_calls; }});
  first.backend->failure = 3;
  for (const auto& [path, body] :
       {std::pair<std::string, std::string>{"/v1/completions",
                                            R"({"prompt":"hello"})"},
        {"/v1/chat/completions", chat}}) {
    const auto response = first.Post(path, body);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(response.find(superroc::server::kDeviceLostMessage) !=
           std::string::npos);
    assert(response.find("Retry-After") == std::string::npos);
  }
  assert(first.backend->calls == 1);
  assert(first_hook_calls == 1);
  for (
      const auto& [path, body] :
      {std::pair{"/v1/completions", R"({"prompt":"hello","stream":true})"},
       std::pair{
           "/v1/chat/completions",
           R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
       std::pair{"/v1/responses", R"({"input":"hello","stream":true})"}}) {
    RunningServer early;
    early.backend->failure = 3;
    const auto response = early.Post(path, body);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(response.find("data: ") == std::string::npos);
  }
}

void TestDeviceLossWhileWriterBlocked() {
  std::atomic<int> hook_calls{0};
  std::binary_semaphore hook_called{0};
  std::binary_semaphore writing{0};
  std::atomic<bool> write_finished{false};
  RunningServer server({.sse_heartbeat_interval = std::chrono::milliseconds(0),
                        .on_device_lost = [&] {
                          ++hook_calls;
                          hook_called.release();
                        }});
  server.server.add("POST", "/blocked", [&](const auto&, auto&) {
    return superroc::server::HttpResponse{
        .headers = {{"Content-Type", "text/event-stream"}},
        .streaming_body = [&](const auto& write) {
          const std::string chunk(8 * 1024 * 1024, 'x');
          writing.release();
          (void)write(chunk);
          write_finished = true;
        }};
  });
  const int fd = server.Connect();
  const int receive_buffer = 1024;
  assert(::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &receive_buffer,
                      sizeof(receive_buffer)) == 0);
  const std::string request = "POST /blocked HTTP/1.1\r\n\r\n";
  assert(::send(fd, request.data(), request.size(), MSG_NOSIGNAL) ==
         static_cast<ssize_t>(request.size()));
  assert(writing.try_acquire_for(std::chrono::seconds(2)));
  // The peer never drains the response. No health request or completed write
  // is available to trigger shutdown; the listener must observe the loss.
  server.backend->lost = true;
  assert(hook_called.try_acquire_for(std::chrono::seconds(2)));
  assert(hook_calls == 1 && !write_finished);
  ::shutdown(fd, SHUT_RDWR);
  ::close(fd);
}

void TestInvalidBindSettings() {
  for (const int port : {-1, 65536}) {
    HttpServer server("127.0.0.1", port, nullptr);
    std::string error;
    assert(!server.start(&error));
    assert(!error.empty());
  }
  HttpServer invalid("bad.address", 0, nullptr);
  std::string error;
  assert(!invalid.start(&error));
  assert(!error.empty());
}

// Some CI containers have no IPv6 loopback; listener checks skip there.
bool HasIpv6Loopback() {
  const int fd = ::socket(AF_INET6, SOCK_STREAM, 0);
  if (fd < 0)
    return false;
  sockaddr_in6 address{};
  address.sin6_family = AF_INET6;
  address.sin6_addr = in6addr_loopback;
  const bool bound = ::bind(fd, reinterpret_cast<const sockaddr*>(&address),
                            sizeof(address)) == 0;
  ::close(fd);
  return bound;
}

void TestListenAddresses() {
  using superroc::server::IsListenAddress;
  for (const char* host : {"127.0.0.1", "0.0.0.0", "::", "::1", "fe80::1%lo"})
    assert(IsListenAddress(host));
  for (const char* host : {"", "localhost", "127.1", "[::1]", "bad.address"})
    assert(!IsListenAddress(host));
  if (!HasIpv6Loopback()) {
    std::cout << "IPv6 loopback unavailable; skipping IPv6 listener checks.\n";
    return;
  }
  const auto peer = [](RunningServer& server, const std::string& address) {
    const auto response =
        server.Send("GET /peer HTTP/1.1\r\n\r\n", false, address);
    ExpectStatus(response, 200);
    return response.substr(response.find("\r\n\r\n") + 4);
  };
  {
    RunningServer loopback({}, false, "::1");
    assert(peer(loopback, "::1") == "::1");
  }
  // `::` is dual-stack, and an IPv4 peer keeps its IPv4 client ID.
  RunningServer dual({}, false, "::");
  assert(peer(dual, "::1") == "::1");
  assert(peer(dual, "127.0.0.1") == "127.0.0.1");
}

// Binds port 0 to find a free port, then releases it for the code under test.
int FreePort(const std::string& host = "127.0.0.1") {
  sockaddr_storage address{};
  socklen_t length = 0;
  auto* ipv4 = reinterpret_cast<sockaddr_in*>(&address);
  auto* ipv6 = reinterpret_cast<sockaddr_in6*>(&address);
  if (::inet_pton(AF_INET, host.c_str(), &ipv4->sin_addr) == 1) {
    ipv4->sin_family = AF_INET;
    length = sizeof(*ipv4);
  } else {
    assert(::inet_pton(AF_INET6, host.c_str(), &ipv6->sin6_addr) == 1);
    ipv6->sin6_family = AF_INET6;
    length = sizeof(*ipv6);
  }
  const int fd = ::socket(address.ss_family, SOCK_STREAM, 0);
  assert(fd >= 0);
  assert(::bind(fd, reinterpret_cast<const sockaddr*>(&address), length) == 0);
  assert(::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length) ==
         0);
  ::close(fd);
  return ntohs(address.ss_family == AF_INET6 ? ipv6->sin6_port
                                             : ipv4->sin_port);
}

int ConnectTo(const std::string& host, int port) {
  sockaddr_storage address{};
  socklen_t length = 0;
  auto* ipv4 = reinterpret_cast<sockaddr_in*>(&address);
  auto* ipv6 = reinterpret_cast<sockaddr_in6*>(&address);
  if (::inet_pton(AF_INET, host.c_str(), &ipv4->sin_addr) == 1) {
    ipv4->sin_family = AF_INET;
    ipv4->sin_port = htons(static_cast<std::uint16_t>(port));
    length = sizeof(*ipv4);
  } else {
    assert(::inet_pton(AF_INET6, host.c_str(), &ipv6->sin6_addr) == 1);
    ipv6->sin6_family = AF_INET6;
    ipv6->sin6_port = htons(static_cast<std::uint16_t>(port));
    length = sizeof(*ipv6);
  }
  const int fd = ::socket(address.ss_family, SOCK_STREAM, 0);
  assert(fd >= 0);
  const timeval timeout{3, 0};
  assert(::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ==
         0);
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&address), length) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

// Sends each part separately, pausing between them, and reads to EOF.
std::string SendParts(const std::string& host, int port,
                      const std::vector<std::string>& parts) {
  const int fd = ConnectTo(host, port);
  assert(fd >= 0);
  for (std::size_t index = 0; index < parts.size(); ++index) {
    if (index > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    assert(::send(fd, parts[index].data(), parts[index].size(), MSG_NOSIGNAL) ==
           static_cast<ssize_t>(parts[index].size()));
  }
  std::string response;
  char buffer[4096];
  for (;;) {
    const auto count = ::read(fd, buffer, sizeof(buffer));
    assert(count >= 0);
    if (count == 0)
      break;
    response.append(buffer, static_cast<std::size_t>(count));
  }
  ::close(fd);
  return response;
}

void ExpectLoading(const std::string& response) {
  ExpectStatus(response, 503);
  assert(response.find("\r\nRetry-After: 1\r\n") != std::string::npos);
  const auto body = response.substr(response.find("\r\n\r\n") + 4);
  assert(body ==
         R"({"error":{"message":"Loading model","type":"unavailable_error",)"
         R"("code":"loading"}})");
}

void TestLoadingResponder() {
  using superroc::server::LoadingResponder;
  // Nothing to hold for an ephemeral port or an address HttpServer rejects.
  assert(!LoadingResponder("127.0.0.1", 0).listening());
  assert(!LoadingResponder("127.0.0.1", 65536).listening());
  assert(!LoadingResponder("localhost", FreePort()).listening());

  const int port = FreePort();
  LoadingResponder loading("127.0.0.1", port);
  assert(loading.listening());
  // Health and readiness included: a 200 would read as ready to llama-swap
  // and other pollers, then their requests would fail.
  for (const std::string path : {"/health", "/v1/health", "/healthz", "/ready",
                                 "/v1/ready", "/readyz", "/v1/models"}) {
    ExpectLoading(
        SendParts("127.0.0.1", port, {"GET " + path + " HTTP/1.1\r\n\r\n"}));
  }
  ExpectLoading(SendParts(
      "127.0.0.1", port,
      {"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}"}));
  // A request head split across segments is answered after it completes.
  ExpectLoading(
      SendParts("127.0.0.1", port, {"GET /hea", "lth HTTP/1.1\r\n", "\r\n"}));

  // The port is held: the real server cannot bind it until stop().
  {
    HttpServer early("127.0.0.1", port, nullptr);
    std::string error;
    assert(!early.start(&error));
  }

  // A client that connects and sends nothing delays neither the next client
  // nor stop() beyond the bounded request wait.
  const int idle = ConnectTo("127.0.0.1", port);
  assert(idle >= 0);
  auto started = std::chrono::steady_clock::now();
  ExpectLoading(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}));
  assert(std::chrono::steady_clock::now() - started < std::chrono::seconds(2));
  const int idle_during_stop = ConnectTo("127.0.0.1", port);
  assert(idle_during_stop >= 0);
  started = std::chrono::steady_clock::now();
  loading.stop();
  assert(std::chrono::steady_clock::now() - started < std::chrono::seconds(2));
  assert(!loading.listening());
  ::close(idle);
  ::close(idle_during_stop);

  // Handoff: the real server binds the same address and answers health.
  HttpServer server("127.0.0.1", port, nullptr);
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&server] { server.run(); });
  const auto health =
      SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"});
  ExpectStatus(health, 200);
  assert(health.ends_with(R"({"status":"ok"})"));
  server.stop();
  worker.join();

  // A port already in use leaves the responder idle and the owner unaffected.
  {
    RunningServer owner;
    LoadingResponder blocked("127.0.0.1", owner.server.port());
    assert(!blocked.listening());
    ExpectStatus(owner.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  }

  if (!HasIpv6Loopback()) {
    std::cout << "IPv6 loopback unavailable; skipping IPv6 loading checks.\n";
    return;
  }
  const int ipv6_port = FreePort("::1");
  LoadingResponder ipv6("::1", ipv6_port);
  assert(ipv6.listening());
  ExpectLoading(SendParts("::1", ipv6_port, {"GET /health HTTP/1.1\r\n\r\n"}));
}

// A connection reset between the listener's poll and its accept must not
// block the responder's only thread: stop() still has to return.
void TestLoadingResponderStopSurvivesConnectionResets() {
  using superroc::server::LoadingResponder;
  const int port = FreePort();
  LoadingResponder loading("127.0.0.1", port);
  assert(loading.listening());

  sockaddr_storage address{};
  socklen_t length = 0;
  auto* ipv4 = reinterpret_cast<sockaddr_in*>(&address);
  ipv4->sin_family = AF_INET;
  ipv4->sin_port = htons(static_cast<std::uint16_t>(port));
  assert(::inet_pton(AF_INET, "127.0.0.1", &ipv4->sin_addr) == 1);
  length = sizeof(*ipv4);

  const linger reset{.l_onoff = 1, .l_linger = 0};
  // An idle client parks the responder in its bounded read loop while the
  // resets queue up behind it, so the poll-to-accept window also runs with
  // reset connections already waiting in the backlog.
  const int idle = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(idle >= 0);
  assert(::connect(idle, reinterpret_cast<const sockaddr*>(&address), length) ==
         0);
  std::size_t resets = 0;
  while (resets < 200) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    assert(::setsockopt(fd, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)) == 0);
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&address), length) !=
        0) {
      ::close(fd);
      break;
    }
    ::close(fd);
    ++resets;
  }
  ::close(idle);
  std::cout << "loading responder connection resets: " << resets << '\n';

  auto stopped = std::async(std::launch::async, [&] { loading.stop(); });
  Expect(stopped.wait_for(std::chrono::seconds(3)) == std::future_status::ready,
         "stop() returns while reset connections race the listener accept");
}

void TestCompatibilityUtf8() {
  RunningServer server;
  server.backend->SetOutput("é中😀\xE2\x94!\xF0\x9F");
  const std::string expected = "é中😀\xEF\xBF\xBD!\xEF\xBF\xBD";
  for (const auto& [path, input] : {
           std::pair{"/v1/completions", R"({"prompt":"hi"})"},
           std::pair{"/v1/responses", R"({"input":"hi"})"},
           std::pair{"/v1/messages",
                     R"({"messages":[{"role":"user","content":"hi"}]})"},
           std::pair{"/completion", R"({"prompt":"hi"})"},
       }) {
    const auto response = server.Post(path, input);
    ExpectStatus(response, 200);
    const auto output =
        superroc::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    std::string text;
    if (std::string_view(path) == "/v1/completions")
      text = output.find("choices")->items()[0].member_str("text");
    else if (std::string_view(path) == "/v1/responses")
      text = output.find("output")
                 ->items()[0]
                 .find("content")
                 ->items()[0]
                 .member_str("text");
    else if (std::string_view(path) == "/v1/messages")
      text = output.find("content")->items()[0].member_str("text");
    else
      text = output.member_str("content");
    assert(text == expected);
  }
}

void TestQueryParameters() {
  superroc::server::HttpRequest request;
  request.query = "notafter=wrong&note=after=wrong&after=right+value%26x";
  assert(request.query_param("after") == "right value&x");
  request.query = "notafter=wrong&note=after=wrong";
  assert(request.query_param("after").empty());
  request.query = "%61fter=encoded&broken=%xz&empty";
  assert(request.query_param("after") == "encoded");
  assert(request.query_param("broken") == "%xz");
  assert(request.query_param("empty").empty());
}

void TestPeerDisconnect() {
  RunningServer server;
  server.backend->wait_for_disconnect = true;
  const int fd = server.Connect();
  const std::string body = R"({"prompt":"hi","max_tokens":128})";
  const std::string request =
      "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
      "Content-Type: application/json\r\nContent-Length: " +
      std::to_string(body.size()) + "\r\n\r\n" + body;
  assert(::send(fd, request.data(), request.size(), MSG_NOSIGNAL) ==
         static_cast<ssize_t>(request.size()));
  assert(server.backend->entered.try_acquire_for(std::chrono::seconds(2)));
  ::close(fd);
  assert(server.backend->finished.try_acquire_for(std::chrono::seconds(2)));
  assert(server.backend->disconnected);
}

// A client that closes only its sending side counts as gone, so the server
// cancels its generation. It still reads, and must get an error rather than
// a cut-short reply that looks complete.
void TestHalfClosedBufferedReplyGetsCancelledError() {
  RunningServer server;
  server.backend->wait_for_disconnect = true;
  struct Endpoint {
    const char *path, *body;
  };
  for (const auto& endpoint : {
           Endpoint{"/v1/completions", R"({"prompt":"hi"})"},
           Endpoint{"/completion", R"({"prompt":"hi"})"},
           Endpoint{"/v1/chat/completions",
                    R"({"model":"test","messages":[{"role":"user",)"
                    R"("content":"hi"}]})"},
           Endpoint{"/v1/responses", R"({"input":"hi"})"},
           Endpoint{"/v1/messages",
                    R"({"messages":[{"role":"user","content":"hi"}]})"},
       }) {
    const std::string body = endpoint.body;
    const auto response = server.Send(
        "POST " + std::string(endpoint.path) + " HTTP/1.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body,
        true);
    const std::string path = endpoint.path;
    Expect(response.starts_with("HTTP/1.1 499 "),
           path + " answers a cancelled buffered reply with 499");
    assert(server.backend->entered.try_acquire_for(std::chrono::seconds(2)));
    assert(server.backend->finished.try_acquire_for(std::chrono::seconds(2)));
    assert(server.backend->disconnected);
    const auto output =
        superroc::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    const auto* error = output.find("error");
    Expect(error != nullptr &&
               error->member_str("code", "") == "request_cancelled" &&
               error->member_str("type", "") == "server_error",
           path + " reports code request_cancelled");
    if (path == "/v1/messages")
      Expect(output.member_str("type", "") == "error",
             "/v1/messages keeps the Messages error shape");
  }
}

void TestCompatibilityStopSequences() {
  RunningServer server;
  server.backend->forced_stop_sequence = "END";
  for (
      const auto& [path, body] : {
          std::pair{"/v1/completions", R"({"prompt":"hello","stop":"END"})"},
          std::pair{"/completion", R"({"prompt":"hello","stop":["END"]})"},
          std::pair{
              "/v1/messages",
              R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32,"stop_sequences":["END"]})"},
      }) {
    const auto response = server.Post(path, body);
    ExpectStatus(response, 200);
    assert(server.backend->LastCall().stop_sequences ==
           std::vector<std::string>{"END"});
    const auto output =
        superroc::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    if (std::string_view(path) == "/v1/messages") {
      assert(output.member_str("stop_reason") == "stop_sequence");
      assert(output.member_str("stop_sequence") == "END");
    } else if (std::string_view(path) == "/completion") {
      assert(output.find("stopped_word")->as_bool());
      assert(!output.find("stopped_eos")->as_bool());
      assert(output.member_str("stopping_word") == "END");
    } else {
      assert(output.find("choices")->items()[0].member_str("finish_reason") ==
             "stop");
    }
  }
  const auto before = server.backend->calls.load();
  for (const auto* stop : {"\"END\"", "[null]", "[\"\"]", "true"}) {
    auto body = superroc::json::parse(
        R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32})");
    body["stop_sequences"] = superroc::json::parse(stop);
    ExpectStatus(server.Post("/v1/messages", body.dump()), 400);
  }
  ExpectStatus(server.Post("/v1/responses", R"({"input":"hi","stop":"END"})"),
               400);
  assert(server.backend->calls == before);
  auto body = superroc::json::parse(
      R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32,"stop_sequences":[]})");
  for (int i = 0; i < 65; ++i)
    body["stop_sequences"].push_back(std::to_string(i));
  ExpectStatus(server.Post("/v1/messages", body.dump()), 400);
  body["stop_sequences"] = superroc::json::Value::array();
  for (int i = 0; i < 5; ++i)
    body["stop_sequences"].push_back(std::string(4096, 'x'));
  ExpectStatus(server.Post("/v1/messages", body.dump()), 400);
  server.backend->forced_stop_sequence.clear();
  for (const int limit : {1, 32}) {
    body["stop_sequences"] = superroc::json::Value::array();
    body["max_tokens"] = limit;
    const auto response = server.Post("/v1/messages", body.dump());
    ExpectStatus(response, 200);
    const auto output =
        superroc::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    assert(output.member_str("stop_reason") ==
           (limit == 1 ? "max_tokens" : "end_turn"));
    assert(output.find("stop_sequence")->is_null());
  }
}

void TestCompatibilityThinkingDefaults() {
  RunningServer server;
  for (const bool enabled : {false, true}) {
    server.backend->reasoning = {
        .enabled = enabled,
        .effort = superroc::ReasoningEffort::kHigh,
        .preserve_thinking = true,
    };
    for (
        const auto& [path, body] : {
            std::pair{"/v1/responses", R"({"input":"hello"})"},
            std::pair{
                "/v1/messages",
                R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32})"},
        }) {
      ExpectStatus(server.Post(path, body), 200);
      const auto reasoning = server.backend->LastCall().chat.reasoning;
      assert(reasoning.enabled == enabled);
      assert(reasoning.effort == superroc::ReasoningEffort::kHigh);
      assert(reasoning.preserve_thinking == true);
    }
  }
}

// What the Responses API sends when a client leaves its defaults in: each of
// these is accepted when it changes nothing here, and refused by name when the
// server would do something else.
void TestResponsesOwnDefaults() {
  RunningServer server;
  const auto post = [&](std::string_view fields) {
    return server.Post("/v1/responses",
                       R"({"input":"hi",)" + std::string(fields) + "}");
  };
  const auto body = [](const std::string& reply) {
    ExpectStatus(reply, 200);
    return superroc::json::parse(reply.substr(reply.find("\r\n\r\n") + 4));
  };
  for (const auto* fields :
       {R"("store":true)", R"("store":false)", R"("truncation":"disabled")",
        R"("stream_options":{"include_obfuscation":false})",
        R"("stream_options":{})",
        R"("stream_options":{"include_obfuscation":null})",
        R"("top_logprobs":0)", R"("include":["reasoning.encrypted_content"])",
        R"("store":true,"truncation":"disabled","background":false,
           "top_logprobs":0,"include":[],"previous_response_id":null)"}) {
    std::clog << fields << '\n';
    const auto reply = body(post(fields));
    // Nothing is kept and nothing is cut, and the reply says so.
    assert(reply.find("store")->is_bool() && !reply.find("store")->as_bool());
    assert(reply.member_str("truncation") == "disabled");
    assert(!server.backend->LastCall().sampling.logprobs);
  }
  const auto streamed = post(
      R"("stream":true,"store":true,
         "stream_options":{"include_obfuscation":false})");
  ExpectStatus(streamed, 200);
  assert(streamed.find("response.completed") != std::string::npos);
  assert(streamed.find("obfuscation") == std::string::npos);

  const int calls = server.backend->calls;
  for (const auto& [fields, reason] :
       {std::pair{R"("store":"yes")", "'store' must be a boolean"},
        std::pair{R"("truncation":"auto")", "does not drop older items"},
        std::pair{R"("truncation":true)", "'truncation' must be"},
        std::pair{R"("stream_options":true)", "must be an object"},
        std::pair{R"("stream_options":{"include_obfuscation":true})",
                  "adds no padding"},
        std::pair{R"("stream_options":{"include_usage":true})",
                  "unsupported stream_options member: include_usage"},
        std::pair{R"("previous_response_id":"resp_1")", "keeps no responses"},
        std::pair{R"("conversation":"conv_1")", "'conversation'"},
        std::pair{R"("background":true)", "'background' must be false"},
        std::pair{R"("top_logprobs":21)", "between 0 and 20"},
        std::pair{R"("top_logprobs":true)", "between 0 and 20"}}) {
    std::clog << fields << '\n';
    const auto refused = post(fields);
    ExpectStatus(refused, 400);
    assert(refused.find(reason) != std::string::npos);
  }
  assert(server.backend->calls == calls);
}

// The log probabilities of the answer: in the text part of a buffered reply,
// in every text delta of a stream, and never for the reasoning.
void TestResponsesLogprobs() {
  RunningServer server;
  server.backend->SetOutput("<think>plan</think>Hello world");
  server.backend->stream_pieces = {"<think>", "plan", "</think>", "Hello",
                                   " world"};
  const auto post = [&](std::string_view fields) {
    return server.Post("/v1/responses",
                       R"({"input":"hi",)" + std::string(fields) + "}");
  };
  const auto body = [](const std::string& reply) {
    ExpectStatus(reply, 200);
    return superroc::json::parse(reply.substr(reply.find("\r\n\r\n") + 4));
  };
  const auto tokens = [](const superroc::json::Value& logprobs) {
    std::string text;
    for (const auto& entry : logprobs.items()) {
      assert(entry.find("logprob")->is_number());
      assert(entry.find("bytes")->is_array());
      assert(entry.find("top_logprobs")->is_array());
      text += entry.member_str("token") + "|";
    }
    return text;
  };
  // Either field asks for them.
  for (const auto& [fields, alternatives] :
       {std::pair{R"("top_logprobs":2)", 2U},
        std::pair{R"("include":["message.output_text.logprobs"])", 0U},
        std::pair{R"("include":["message.output_text.logprobs"],
                     "top_logprobs":3)",
                  3U}}) {
    std::clog << fields << '\n';
    const auto reply = body(post(fields));
    const auto sampling = server.backend->LastCall().sampling;
    assert(sampling.logprobs && sampling.logprobs_top_n == alternatives);
    const auto& output = reply.find("output")->items();
    assert(output.size() == 2 && output[0].member_str("type") == "reasoning");
    assert(output[0].find("summary")->items()[0].find("logprobs") == nullptr);
    const auto& part = output[1].find("content")->items()[0];
    assert(part.member_str("text") == "Hello world");
    assert(tokens(*part.find("logprobs")) == "Hello| world|");
  }
  // Without the wish the arrays stay empty, as before.
  const auto plain = body(post(R"("store":false)"));
  assert(plain.find("output")
             ->items()[1]
             .find("content")
             ->items()[0]
             .find("logprobs")
             ->empty());

  const auto stream = post(R"("stream":true,"top_logprobs":1)");
  ExpectStatus(stream, 200);
  std::string deltas;
  std::string done;
  std::istringstream lines(stream);
  for (std::string line; std::getline(lines, line);) {
    if (!line.starts_with("data: "))
      continue;
    const auto event = superroc::json::parse(line.substr(6));
    if (event.member_str("type") == "response.output_text.delta")
      deltas +=
          event.member_str("delta") + "=" + tokens(*event.find("logprobs"));
    if (event.member_str("type") == "response.output_text.done")
      done = tokens(*event.find("logprobs"));
  }
  assert(deltas == "Hello=Hello| world= world|");
  assert(done == "Hello| world|");

  // A generation that fails half-way is an error, not an empty reply.
  server.backend->failure = 9;
  ExpectStatus(post(R"("top_logprobs":2)"), 500);
}

// Messages takes a JSON schema for its reply, like Chat Completions and
// Responses, and count_tokens counts what the schema adds to the prompt.
void TestContinueFinalMessage() {
  RunningServer server;
  // The reply is what comes behind the text, its first space included.
  server.backend->SetOutput(" Anna!\n");
  server.backend->initial_output_state_override =
      superroc::server::TextGenerationBackend::InitialOutputState::kContent;
  const auto post = [&](const std::string& messages,
                        const std::string& fields) {
    return server.Post("/v1/chat/completions",
                       R"({"messages":[)" + messages + "]," + fields + "}");
  };
  const std::string user = R"({"role":"user","content":"Greet Anna."})";
  const std::string open = user + R"(,{"role":"assistant","content":"Hello,"})";
  const std::string on = R"("continue_final_message":true)";
  for (const auto& fields :
       {on, on + R"(,"add_generation_prompt":true)",
        on + R"(,"add_generation_prompt":false)",
        on + R"(,"response_format":{"type":"text"},"tool_choice":"none")"}) {
    std::clog << fields << '\n';
    const auto reply = post(open, fields);
    ExpectStatus(reply, 200);
    const auto chat = server.backend->LastCall().chat;
    assert(chat.continue_final_message);
    assert(chat.messages.size() == 2 && chat.messages[1].content == "Hello,");
    const auto body =
        superroc::json::parse(reply.substr(reply.find("\r\n\r\n") + 4));
    assert(body.find("choices")->items()[0].find("message")->member_str(
               "content") == " Anna!\n");
  }
  const auto streamed = post(open, on + R"(,"stream":true)");
  ExpectStatus(streamed, 200);
  assert(streamed.find(R"("content":" Anna!)") != std::string::npos);
  // Off is the request without the field.
  for (const std::string fields :
       {R"("continue_final_message":false)", R"("continue_final_message":null)",
        R"("add_generation_prompt":true)"}) {
    ExpectStatus(post(open, fields), 200);
    assert(!server.backend->LastCall().chat.continue_final_message);
  }
  const std::string tools = R"("tools":[{"type":"function","function":{
      "name":"look","parameters":{"type":"object","properties":{}}}}])";
  const std::string call = R"({"role":"assistant","content":"Hello,",
      "tool_calls":[{"id":"c1","type":"function","function":{"name":"look",
      "arguments":"{}"}}]})";
  const int calls = server.backend->calls;
  for (const auto& [messages, fields, reason] :
       {std::tuple{open, std::string(R"("continue_final_message":"yes")"),
                   "must be a boolean"},
        std::tuple{user, on, "needs an assistant message"},
        std::tuple{user + R"(,{"role":"assistant","content":" \n"})", on,
                   "needs text in the last assistant message"},
        std::tuple{user + "," + call, on + "," + tools, "has tool calls"},
        std::tuple{open, on + R"(,"response_format":{"type":"json_object"})",
                   "cannot be used with 'response_format'"},
        std::tuple{open, on + R"(,"tool_choice":"required",)" + tools,
                   "cannot be used with a required tool call"}}) {
    std::clog << reason << '\n';
    const auto refused = post(messages, fields);
    ExpectStatus(refused, 400);
    assert(refused.find(reason) != std::string::npos);
  }
  assert(server.backend->calls == calls);
}

void TestMessagesOutputFormat() {
  RunningServer server;
  server.backend->SetOutput(R"({"name":"John"})");
  server.backend->chat_token_count = 12;
  const std::string schema = R"({"type":"object","properties":{
      "name":{"type":"string"},"age":{"type":"integer"}},
      "required":["name"],"additionalProperties":false})";
  const auto post = [&](const std::string& fields, bool count = false) {
    return server.Post(
        count ? "/v1/messages/count_tokens" : "/v1/messages",
        R"({"messages":[{"role":"user","content":"hi"}],)" + fields + "}");
  };
  const std::string format =
      R"({"type":"json_schema","schema":)" + schema + "}";
  // The same schema on Chat Completions: one grammar for both endpoints.
  ExpectStatus(server.Post("/v1/chat/completions",
                           R"({"messages":[{"role":"user","content":"hi"}],
          "response_format":{"type":"json_schema","json_schema":{"name":"r",
          "schema":)" + schema +
                               "}}}"),
               200);
  const auto chat_format = server.backend->LastCall().chat.response_format;
  assert(chat_format != nullptr);
  for (const auto& fields :
       {R"("output_config":{"format":)" + format + "}",
        R"("output_config":{"effort":"low","format":)" + format + "}",
        R"("output_config":{"format":)" + format + R"(},"output_format":null)",
        // The beta name of the field, alone and beside the new one, which wins.
        R"("output_format":)" + format,
        R"("output_format":{"type":"json_schema","schema":{"type":"string"}},
           "output_config":{"format":)" +
            format + "}"}) {
    std::clog << fields << '\n';
    server.backend->last_format.reset();
    const auto reply = post(fields);
    ExpectStatus(reply, 200);
    assert(server.backend->LastCall().chat.response_format == chat_format);
    const auto body =
        superroc::json::parse(reply.substr(reply.find("\r\n\r\n") + 4));
    const auto& block = body.find("content")->items()[0];
    assert(block.member_str("type") == "text" &&
           block.member_str("text") == R"({"name":"John"})");
    ExpectStatus(post(fields, true), 200);
    assert(server.backend->last_format == chat_format);
  }
  const auto streamed =
      post(R"("stream":true,"output_config":{"format":)" + format + "}");
  ExpectStatus(streamed, 200);
  assert(streamed.find("text_delta") != std::string::npos);

  // No format, no grammar. The beta name had no effect here for a long time: a
  // client that sends one that cannot be honoured keeps its reply.
  for (const auto& fields :
       {R"("output_config":{"format":null})", R"("output_config":{})",
        R"("output_format":"json")",
        R"("output_format":{"type":"json_schema","schema":{"type":"date"}})"}) {
    ExpectStatus(post(fields), 200);
    assert(server.backend->LastCall().chat.response_format == nullptr);
  }
  server.backend->format_refusal = "this model has no grammar";
  ExpectStatus(post(R"("output_format":)" + format), 200);
  assert(server.backend->LastCall().chat.response_format == nullptr);
  ExpectStatus(post(R"("output_config":{"format":)" + format + "}"), 200);
  assert(server.backend->LastCall().chat.response_format == chat_format);
  server.backend->format_refusal.reset();
  const int calls = server.backend->calls;
  for (const auto& [fields, reason] :
       {std::pair{std::string(R"("output_config":{"format":"json"})"),
                  "'output_config.format.type' must be json_schema"},
        std::pair{std::string(R"("output_config":{"format":{
                      "type":"json_object"}})"),
                  "'output_config.format.type' must be json_schema"},
        std::pair{std::string(R"("output_config":{"format":{
                      "type":"json_schema"}})"),
                  "'output_config.format.schema' is required"},
        std::pair{std::string(R"("output_config":{"format":{
                      "type":"json_schema","schema":{"type":"date"}}})"),
                  "'output_config.format.schema': "},
        std::pair{std::string(R"("output_config":{"format":{
                      "type":"json_schema","schema":{},"grammar":"x"}})"),
                  "unsupported output_config.format member: grammar"},
        std::pair{std::string(R"("output_config":{"task_budget":{}})"),
                  "unsupported output_config member: task_budget"}}) {
    std::clog << fields << '\n';
    const auto refused = post(fields);
    ExpectStatus(refused, 400);
    assert(refused.find(reason) != std::string::npos);
    assert(refused.find(R"("type":"error")") != std::string::npos);
  }
  assert(server.backend->calls == calls);
}

// Documents and search results are text with a title: they go into the prompt
// where they stand. A thought that only its own service can read is left out.
void TestMessagesDocuments() {
  RunningServer server;
  server.backend->image_support = true;
  server.backend->chat_token_count = 12;
  const auto post = [&](const std::string& messages, bool count = false) {
    return server.Post(count ? "/v1/messages/count_tokens" : "/v1/messages",
                       R"({"messages":)" + messages + "}");
  };
  const auto turns = [&](const std::string& messages) {
    std::clog << messages << '\n';
    ExpectStatus(post(messages), 200);
    ExpectStatus(post(messages, true), 200);
    return server.backend->LastCall().chat.messages;
  };
  const auto user = [](const std::string& blocks) {
    return R"([{"role":"user","content":[)" + blocks + "]}]";
  };
  const std::string question = R"({"type":"text","text":"Which colour?"})";

  // The block of the API's own example, between two pieces of text.
  auto read = turns(user(R"({"type":"text","text":"Read this:"},
      {"type":"document","source":{"type":"text","media_type":"text/plain",
       "data":"The grass is green."},"title":"My Document",
       "context":"A trustworthy document.","citations":{"enabled":false},
       "cache_control":{"type":"ephemeral"}},)" +
                         question));
  assert(read.size() == 1 &&
         read[0].content ==
             "Read this:\n<document>\n<title>My Document</title>\n"
             "<context>A trustworthy document.</context>\n"
             "The grass is green.\n</document>\nWhich colour?");
  // No title, no line for it. The text keeps its own last line break.
  read = turns(user(R"({"type":"document","title":null,"context":null,
      "citations":null,"source":{"type":"text","data":"a\nb\n"}})"));
  assert(read[0].content == "<document>\na\nb\n</document>\n");
  read = turns(user(R"({"type":"document","source":{"type":"content",
      "content":"one string"}})"));
  assert(read[0].content == "<document>\none string\n</document>\n");
  // Blocks of a content source stay apart, and a picture keeps its place.
  read = turns(user(R"({"type":"document","source":{"type":"content",
      "content":[{"type":"text","text":"First"},{"type":"text","text":"Second"},
      {"type":"image","source":{"type":"base64","media_type":"image/png",
       "data":"AQID"}}]}},)" +
                    question));
  assert(read[0].content ==
         "<document>\nFirst\nSecond\n</document>\nWhich colour?");
  assert(read[0].images.size() == 1 &&
         read[0].images[0].offset ==
             std::string_view("<document>\nFirst\nSecond").size());

  // Claude Code's search for tools, and its notes that tools came and went.
  const auto call = [&](const std::string& found) {
    return R"([{"role":"user","content":"Add a date."},{"role":"assistant",
      "content":[{"type":"tool_use","id":"t1","name":"ToolSearch",
      "input":{"query":"calendar"}}]},{"role":"user","content":[{"type":
      "tool_result","tool_use_id":"t1","content":[)" +
           found + "]}]}]";
  };
  read = turns(call(R"({"type":"tool_reference","tool_name":"add_event"},
      {"type":"tool_reference","tool_name":"list_events"})"));
  assert(read.back().content ==
         "The tool add_event is loaded. You can call it now.\n"
         "The tool list_events is loaded. You can call it now.");
  ExpectStatus(post(call(R"({"type":"tool_reference"})")), 400);
  const auto changes = [](const std::string& blocks) {
    return R"([{"role":"user","content":"Hi"},{"role":"system","content":[)" +
           blocks + R"(]},{"role":"user","content":"Go on."}])";
  };
  read = turns(changes(R"({"type":"text","text":"Tools changed."},
      {"type":"tool_addition","tool":{"type":"tool_definition","definition":
       {"name":"db_query","description":"Asks the database.","input_schema":
        {"type":"object","properties":{"sql":{"type":"string"}}}}}},
      {"type":"tool_removal","tool":{"type":"tool_reference",
       "name":"get_weather"}},{"type":"text","text":"Work on."})"));
  assert(read.size() == 3 &&
         read[1].content ==
             "Tools changed.\n"
             "The tool db_query is available from now on.\n"
             "The tool get_weather is no longer available.\n"
             "Work on.");
  {
    const auto tools = server.backend->LastCall().chat.tools;
    assert(tools.size() == 1 && tools[0].name == "db_query" &&
           tools[0].description == "Asks the database.");
  }

  const std::string result = R"({"type":"search_result",
      "source":"https://example.com/a","title":"Colours",
      "content":[{"type":"text","text":"Grass is green."},
                 {"type":"text","text":"Sky is blue."}]})";
  const std::string result_text =
      "<search_result>\n<title>Colours</title>\n"
      "<source>https://example.com/a</source>\nGrass is green.\n"
      "Sky is blue.\n</search_result>\n";
  read = turns(user(result + "," + question));
  assert(read[0].content == result_text + "Which colour?");

  // The same blocks in a tool result, and a later turn over that history. The
  // redacted thoughts are gone, the readable one stays.
  const std::string history = R"([{"role":"user","content":"hi"},
      {"role":"assistant","content":[
        {"type":"redacted_thinking","data":"EmwKAhgB"},
        {"type":"thinking","thinking":"look it up","signature":""},
        {"type":"tool_use","id":"c1","name":"search","input":{"q":"x"}}]},
      {"role":"user","content":[{"type":"tool_result","tool_use_id":"c1",
        "content":[)" + result +
                              R"(,{"type":"document","title":"D",
          "source":{"type":"text","data":"text"}}]},)" +
                              question + R"(]},
      {"role":"assistant","content":[
        {"type":"redacted_thinking","data":"EmwKAhgB"},
        {"type":"text","text":"Green."}]},
      {"role":"user","content":"And the sky?"}])";
  read = turns(history);
  assert(read.size() == 6);
  assert(read[1].thought == "look it up" && read[1].tool_calls.size() == 1 &&
         read[1].content.empty());
  assert(read[2].tool_call_id == "c1" &&
         read[2].content ==
             result_text + "<document>\n<title>D</title>\ntext\n</document>\n");
  assert(read[3].content == "Which colour?");
  assert(read[4].content == "Green." && read[4].thought.empty());

  const int calls = server.backend->calls;
  const auto document = [&](const std::string& rest) {
    return user(R"({"type":"document",)" + rest + "}");
  };
  for (const auto& [messages, reason] :
       {std::pair{document(R"("source":{"type":"base64",
                      "media_type":"application/pdf","data":"JVBERi0="})"),
                  "send the text of the document"},
        std::pair{document(R"("source":{"type":"url",
                      "url":"https://example.com/a.pdf"})"),
                  "'url' source"},
        std::pair{document(R"("source":{"type":"file","file_id":"f"})"),
                  "'file' source"},
        std::pair{document(R"("title":"t")"), "require a source"},
        std::pair{document(R"("source":{"type":"text"})"), "string data"},
        std::pair{document(R"("source":{"type":"content","content":[
                      {"type":"document"}]})"),
                  "text and image blocks"},
        std::pair{document(R"("title":7,"source":{"type":"text",
                      "data":"x"})"),
                  "'title' must be a string"},
        std::pair{document(R"("citations":{"enabled":true},
                      "source":{"type":"text","data":"x"})"),
                  "returns no citations"},
        std::pair{user(R"({"type":"search_result","source":"s","content":[]})"),
                  "require a string 'title'"},
        std::pair{user(R"({"type":"search_result","source":"s","title":"t",
                      "content":[{"type":"image"}]})"),
                  "search_result content must be text blocks"},
        std::pair{user(R"({"type":"redacted_thinking","data":"x"})"),
                  "'redacted_thinking' block is not supported in this turn"},
        std::pair{R"([{"role":"assistant","content":[)" + result + "]}]",
                  "'search_result' block is not supported in this turn"},
        std::pair{std::string(R"([{"role":"user","content":[
                      {"type":"tool_result","tool_use_id":"c1","content":[
                        {"type":"document","source":{"type":"base64",
                         "media_type":"application/pdf","data":"JVBERi0="}}
                      ]}]}])"),
                  "send the text of the document"}}) {
    std::clog << messages << '\n';
    const auto refused = post(messages);
    ExpectStatus(refused, 400);
    assert(refused.find(reason) != std::string::npos);
  }
  assert(server.backend->calls == calls);
}

// Every endpoint that generates says with which thinking it did, before the
// first byte of a stream. What it says is what the prompt was made with.
void TestReasoningHeader() {
  using superroc::MakerModel;
  RunningServer server;
  const auto header = [](const std::string& response) {
    const std::string name = "X-SuperRoc-Reasoning: ";
    const auto end = response.find("\r\n\r\n");
    const auto at = response.find(name);
    if (at == std::string::npos || at > end)
      return std::string("no header");
    const auto from = at + name.size();
    return response.substr(from, response.find("\r\n", from) - from);
  };
  struct Endpoint {
    std::string path;
    std::string body;  // without its end
    std::string off;   // how this dialect turns thinking off
  };
  const std::string messages =
      R"("model":"test","messages":[{"role":"user","content":"Hi"}])";
  const std::vector<Endpoint> endpoints{
      {"/v1/chat/completions", "{" + messages, R"("reasoning_effort":"none")"},
      {"/v1/chat/completions", R"({"n":2,)" + messages,
       R"("reasoning_effort":"none")"},
      {"/v1/responses", R"({"input":"Hi")", R"("reasoning":{"effort":"none"})"},
      {"/v1/messages", R"({"max_tokens":8,)" + messages,
       R"("thinking":{"type":"disabled"})"},
      {"/api/chat", "{" + messages, R"("think":false)"},
      {"/api/generate", R"({"model":"test","prompt":"Hi")", R"("think":false)"},
  };
  for (const auto& endpoint : endpoints) {
    for (const std::string stream : {"false", "true"}) {
      const auto ask = [&](MakerModel model, const std::string& field) {
        server.backend->reasoning.maker = &superroc::MakerProfileOf(model);
        const auto response =
            server.Post(endpoint.path, endpoint.body + R"(,"stream":)" +
                                           stream + "," + field + "}");
        ExpectStatus(response, 200);
        const auto said = header(response);
        const auto call = server.backend->LastCall();
        const auto applied = superroc::ApplyThinking(
            superroc::MakerProfileOf(model), call.chat.reasoning);
        Expect(said.starts_with("applied=" + applied.word + ";"),
               endpoint.path + ": the header says what the model was told, " +
                   said + " and not " + applied.word);
        return said;
      };
      const auto expect = [&](MakerModel model, const std::string& field,
                              const std::string& want) {
        const auto got = ask(model, field);
        Expect(got == want, endpoint.path + ", stream " + stream + ", " +
                                field + ": " + got);
      };
      expect(MakerModel::kGlimmer15, R"("cache_prompt":true)",
             "applied=xhigh; asked=-; source=maker");
      expect(MakerModel::kGlimmer15, endpoint.off,
             "applied=xhigh; asked=off; source=maker");
      expect(MakerModel::kInkling2, endpoint.off,
             "applied=high; asked=off; source=maker");
      expect(MakerModel::kNemoChonk, endpoint.off,
             "applied=high; asked=off; source=maker");
      expect(MakerModel::kFlint, endpoint.off,
             "applied=model; asked=off; source=maker");
      expect(MakerModel::kQwen4, endpoint.off,
             "applied=off; asked=off; source=request");
      expect(MakerModel::kGlimmer15, R"("reasoning_effort":"high")",
             "applied=high; asked=high; source=request");
      expect(MakerModel::kQwen4, R"("reasoning_effort":"medium")",
             "applied=high; asked=medium; source=request");
      server.backend->reasoning.effort = superroc::ReasoningEffort::kLow;
      server.backend->reasoning.enabled = true;
      expect(MakerModel::kQwen4, R"("cache_prompt":true)",
             "applied=low; asked=low; source=server");
      server.backend->reasoning.effort.reset();
      server.backend->reasoning.enabled.reset();
    }
  }
  // A reply that generated nothing has no thinking to speak of.
  Expect(header(server.Post("/v1/chat/completions", "{}")) == "no header",
         "a refused request");

  // The Responses object names the level where its schema has a word for it.
  const auto effort = [&](MakerModel model, const std::string& field) {
    server.backend->reasoning.maker = &superroc::MakerProfileOf(model);
    const auto response =
        server.Post("/v1/responses", R"({"input":"Hi",)" + field + "}");
    const auto body =
        superroc::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    return body.find("reasoning")->find("effort")->dump();
  };
  const std::string none = R"("reasoning":{"effort":"none"})";
  Expect(effort(MakerModel::kQwen4, none) == R"("none")", "off is none");
  Expect(effort(MakerModel::kGlimmer15, none) == R"("xhigh")",
         "off has no effect where there is no off");
  Expect(effort(MakerModel::kGlimmer15, R"("store":false)") == R"("xhigh")",
         "the default has a name");
  Expect(effort(MakerModel::kFlint, none) == "null" &&
             effort(MakerModel::kNemoChonk,
                    R"("reasoning":{"effort":"xhigh"})") == "null",
         "no word for a model that decides itself, nor for max");

  // Where a model that always thinks does so before a required format, half of
  // a reply with a length stays for the format, on every endpoint.
  const auto limit = [&](const std::string& path, const std::string& body) {
    ExpectStatus(server.Post(path, body), 200);
    return server.backend->LastCall().chat.reasoning.budget_tokens;
  };
  const std::string chat_format =
      "{" + messages + R"(,"response_format":{"type":"json_object"})";
  server.backend->reasoning.maker =
      &superroc::MakerProfileOf(MakerModel::kInkling2);
  Expect(limit("/v1/chat/completions", chat_format + R"(,"max_tokens":300})") ==
                 150U &&
             limit("/v1/responses",
                   R"({"input":"Hi","max_output_tokens":300,"text":{"format":)"
                   R"({"type":"json_schema","name":"r","schema":{"type":)"
                   R"("object"}}}})") == 150U &&
             limit("/v1/messages",
                   R"({"max_tokens":300,)" + messages +
                       R"(,"output_config":{"format":{"type":"json_schema",)"
                       R"("schema":{"type":"object"}}}})") == 150U,
         "half of the reply");
  Expect(!limit("/v1/chat/completions", chat_format + "}") &&
             !limit("/v1/chat/completions", "{" + messages + "}"),
         "no limit without a length");
  Expect(limit("/v1/chat/completions",
               "{" + messages + R"(,"max_tokens":300})") == 150U,
         "a plain question keeps room for its answer");
  Expect(
      limit("/v1/chat/completions",
            chat_format +
                R"(,"max_tokens":300,"reasoning_budget_tokens":200})") == 200U,
      "the request's own limit counts");
  server.backend->reasoning.budget_tokens = 8000;
  Expect(limit("/v1/chat/completions", chat_format + R"(,"max_tokens":300})") ==
             150U,
         "the server's larger one is shortened");
  server.backend->reasoning.budget_tokens.reset();
  server.backend->reasoning.maker =
      &superroc::MakerProfileOf(MakerModel::kQwen4);
  Expect(!limit("/v1/chat/completions", chat_format + R"(,"max_tokens":300})"),
         "a model with an off keeps its reply");

  // A call that the request requires needs its room as a format does.
  const std::string tool = R"("tools":[{"type":"function","function":{)"
                           R"("name":"book","parameters":{"type":"object"}}}],)"
                           R"("max_tokens":300)";
  // The reply of this backend holds no call, so only the request counts here.
  const auto asked = [&](const std::string& path, const std::string& body) {
    (void)server.Post(path, body);
    return server.backend->LastCall().chat.reasoning.budget_tokens;
  };
  const auto required = [&](MakerModel model, const std::string& more) {
    server.backend->reasoning.maker = &superroc::MakerProfileOf(model);
    return asked("/v1/chat/completions",
                 "{" + messages + "," + tool + more + "}");
  };
  const std::string must = R"(,"tool_choice":"required")";
  Expect(required(MakerModel::kInkling2, must) == 150U &&
             required(MakerModel::kInkling2,
                      R"(,"tool_choice":{"type":"function","function":{)"
                      R"("name":"book"}})") == 150U &&
             required(MakerModel::kQwen4, must) == 150U,
         "half of the reply for the call");
  Expect(
      required(MakerModel::kInkling2, "") == 150U &&
          !required(MakerModel::kQwen4, must + R"(,"enable_thinking":false)"),
      "so does a free choice, and a model that does not think keeps the reply");
  Expect(required(MakerModel::kInkling2,
                  must + R"(,"reasoning_budget_tokens":200)") == 200U,
         "the request's own limit counts here too");
  server.backend->reasoning.maker =
      &superroc::MakerProfileOf(MakerModel::kInkling2);
  Expect(asked("/v1/messages",
               R"({"max_tokens":300,)" + messages +
                   R"(,"tools":[{"name":"book","input_schema":{"type":)"
                   R"("object"}}],"tool_choice":{"type":"any"}})") == 150U &&
             asked("/v1/responses",
                   R"({"input":"Hi","max_output_tokens":300,"tools":[{)"
                   R"("type":"function","name":"book","parameters":{"type":)"
                   R"("object"}}],"tool_choice":"required"})") == 150U,
         "on every endpoint");

  // A required format that starts the reply leaves no room for a thought.
  server.backend->format_first = true;
  server.backend->reasoning.maker =
      &superroc::MakerProfileOf(MakerModel::kInkling2);
  Expect(
      header(server.Post(
          "/v1/chat/completions",
          "{" + messages + R"(,"response_format":{"type":"json_object"}})")) ==
          "applied=off; asked=-; source=maker",
      "a format that starts the reply");
}

void TestResponseSamplingDefaults() {
  RunningServer server;
  using superroc::MakerModel;
  for (const auto model : {MakerModel::kQwen38, MakerModel::kDeepSeekV4Flash}) {
    server.backend->defaults.model = model;
    for (const bool server_thinking : {false, true}) {
      server.backend->reasoning.enabled = server_thinking;
      for (const char* effort :
           {"null", "\"none\"", "\"minimal\"", "\"low\"", "\"medium\"",
            "\"high\"", "\"xhigh\"", "\"max\""}) {
        auto body = superroc::json::parse(
            R"({"input":"hello","max_output_tokens":1,"temperature":null,"top_p":null,"presence_penalty":null,"reasoning":{},"text":{"format":{"type":"json_object"}}})");
        body["reasoning"]["effort"] = superroc::json::parse(effort);
        const bool thinking = std::string_view(effort) == "null"
                                  ? server_thinking
                                  : std::string_view(effort) != "\"none\"";
        const bool qwen_off = model == MakerModel::kQwen38 && !thinking;
        server.backend->defaults.supplied = {};
        ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
        auto call = server.backend->LastCall();
        assert(call.chat.reasoning.enabled == thinking);
        assert(call.chat.response_format);
        assert(call.sampling.temperature == (qwen_off ? 0.7F : 1.0F));
        assert(call.sampling.top_p == (qwen_off ? 0.8F : 0.95F));
        assert(call.sampling.presence_penalty == (qwen_off ? 1.5F : 0.0F));
        assert(call.sampling.top_k == (model == MakerModel::kQwen38 ? 20 : 0));
        // Explicit CLI values survive reasoning changes and SDK nulls.
        server.backend->defaults.sampling.temperature = 0.25F;
        server.backend->defaults.sampling.top_k = 0;
        server.backend->defaults.supplied = {.temperature = true,
                                             .top_k = true};
        ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
        call = server.backend->LastCall();
        assert(call.sampling.temperature == 0.25F && call.sampling.top_k == 0);
        assert(call.sampling.top_p == (qwen_off ? 0.8F : 0.95F));
        // Per-request zero overrides both CLI and model values, also streamed.
        body["temperature"] = 0;
        body["presence_penalty"] = 0;
        body["top_k"] = 3;
        body["stream"] = true;
        ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
        call = server.backend->LastCall();
        assert(call.sampling.temperature == 0 && call.sampling.top_k == 3);
        assert(call.sampling.presence_penalty == 0);
      }
    }
  }
  // Responses must preserve the same request-owned cache control as Chat.
  auto body =
      superroc::json::parse(R"({"input":"hello","max_output_tokens":1})");
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_prompt);
  for (const bool stream : {false, true}) {
    body["stream"] = stream;
    for (const bool cache : {false, true}) {
      body["cache_prompt"] = cache;
      ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
      assert(server.backend->LastCall().chat.cache_prompt == cache);
    }
  }
  // As in llama-server, null keeps the default.
  body["cache_prompt"] = false;
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  body["cache_prompt"] = superroc::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_prompt);
  for (const char* invalid : {"0", "\"false\""}) {
    body["cache_prompt"] = superroc::json::parse(invalid);
    const int calls = server.backend->calls;
    ExpectStatus(server.Post("/v1/responses", body.dump()), 400);
    assert(server.backend->calls == calls);
  }
}

void TestStreamingFraming() {
  RunningServer server;
  const std::string chunks = std::string("3\r\na\0b\r\n", 8) + "3\r\nend\r\n";
  for (const std::string body : {"", "fail", "reported"}) {
    const auto response = server.Post("/stream", body);
    ExpectStatus(response, 200);
    assert(response.find("Transfer-Encoding: chunked\r\n") !=
           std::string::npos);
    assert(response.substr(response.find("\r\n\r\n") + 4) ==
           chunks + (body == "fail" ? "" : "0\r\n\r\n"));
  }
  const auto thrown = server.Post("/stream-error", "");
  assert(thrown.substr(thrown.find("\r\n\r\n") + 4) == "b\r\nfirst chunk\r\n");
  // Existing HTTP/1.0 clients retain close-delimited framing.
  const auto legacy = server.Send("POST /stream HTTP/1.0\r\n\r\n");
  assert(legacy.find("Transfer-Encoding:") == std::string::npos);
  assert(legacy.substr(legacy.find("\r\n\r\n") + 4) ==
         std::string("a\0bend", 6));
}

// A deferred SSE stream still frames exactly: headers join the first event
// on the wire, a multi-buffer event reassembles byte-for-byte, and the body
// ends with a single terminating chunk.
void TestDeferredSseChunkFraming() {
  RunningServer server;
  const std::string first = "data: first\n\n";
  std::string filler;
  filler.reserve(256 * 1024);
  for (std::size_t i = 0; i < 256 * 1024; ++i)
    filler.push_back(static_cast<char>('a' + (i % 26)));
  const std::string large = "data: " + filler + "\n\n";
  const std::string last = "data: last\n\n";
  const std::string expected = first + large + last;
  server.server.add("POST", "/sse-chunks",
                    [first, large, last](const auto&, auto&) {
                      return superroc::server::HttpResponse{
                          .headers = {{"Content-Type", "text/event-stream"}},
                          .streaming_body =
                              [first, large, last](const auto& write) {
                                (void)write(first);
                                (void)write(large);
                                (void)write(last);
                              },
                          .defer_stream_headers = true};
                    });
  const auto response = server.Post("/sse-chunks", "");
  ExpectStatus(response, 200);
  assert(response.find("Transfer-Encoding: chunked\r\n") != std::string::npos);
  assert(ChunkedBody(response) == expected);
  assert(response.find("HTTP/1.1", 1) == std::string::npos);
  assert(response.ends_with("0\r\n\r\n"));

  // HTTP/1.0 keeps close-delimited framing for the same deferred stream.
  const auto legacy = server.Send("POST /sse-chunks HTTP/1.0\r\n\r\n");
  assert(legacy.find("Transfer-Encoding:") == std::string::npos);
  assert(legacy.find("HTTP/1.1", 1) == std::string::npos);
  assert(legacy.substr(legacy.find("\r\n\r\n") + 4) == expected);
}

void TestSseHeartbeat() {
  RunningServer server(
      {.sse_heartbeat_interval = std::chrono::milliseconds(20)});
  const auto response = server.Post("/sse-idle", "");
  ExpectStatus(response, 200);
  const auto first = response.find("data: first\n\n");
  const auto ping = response.find(": ping\n\n", first);
  const auto second_ping = response.find(": ping\n\n", ping + 1);
  const auto last = response.find("data: last\n\n", second_ping);
  assert(first != std::string::npos);
  assert(ping != std::string::npos);
  assert(second_ping != std::string::npos);
  assert(last != std::string::npos);
  assert(response.find("data: [DONE]\n\n", last) != std::string::npos);
  assert(response.ends_with("0\r\n\r\n"));

  const auto legacy = server.Send("POST /sse-idle HTTP/1.0\r\n\r\n");
  assert(legacy.find("Transfer-Encoding:") == std::string::npos);
  assert(legacy.find(": ping\n\n") != std::string::npos);
  assert(legacy.ends_with("data: [DONE]\n\n"));

  // A handler-supplied data payload replaces the comment: proxies that drop
  // comment lines still forward data lines, so the stream stays non-silent.
  const auto data_response = server.Post("/sse-idle-data", "");
  ExpectStatus(data_response, 200);
  const auto data_first = data_response.find("data: first\n\n");
  const auto keepalive =
      data_response.find("data: {\"keepalive\":true}\n\n", data_first);
  const auto data_last = data_response.find("data: last\n\n", keepalive);
  assert(data_first != std::string::npos);
  assert(keepalive != std::string::npos);
  assert(data_last != std::string::npos);
  assert(data_response.find(": ping") == std::string::npos);
  assert(data_response.find("data: [DONE]\n\n", data_last) !=
         std::string::npos);

  RunningServer disabled({.sse_heartbeat_interval = {}});
  assert(disabled.Post("/sse-idle", "").find(": ping") == std::string::npos);
}

void TestDeferredStreamHeaders() {
  RunningServer server(
      {.sse_heartbeat_interval = std::chrono::milliseconds(5)});
  server.server.add("POST", "/early-failure", [](const auto&, auto&) {
    return superroc::server::HttpResponse{
        .headers = {{"Content-Type", "text/event-stream"}},
        .streaming_body =
            [](const auto&) {
              std::this_thread::sleep_for(std::chrono::milliseconds(30));
              throw std::runtime_error("early generation failure");
            },
        .defer_stream_headers = true};
  });
  const auto failed = server.Post("/early-failure", "");
  ExpectStatus(failed, 500);
  assert(failed.find(": ping") == std::string::npos);
  for (
      const auto& [path, body] :
      {std::pair{"/v1/completions", R"({"prompt":"hello","stream":true})"},
       std::pair{
           "/v1/chat/completions",
           R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
       std::pair{"/v1/responses", R"({"input":"hello","stream":true})"}}) {
    server.backend->failure =
        8;  // Successful termination without a token callback.
    server.backend->SetOutput("");
    const auto empty = server.Post(path, body);
    ExpectStatus(empty, 200);
    assert(empty.ends_with("0\r\n\r\n"));
  }
  // Opt-in progress deliberately starts the stream before tokens exist.
  server.backend->progress = {{.total = 100, .processed = 10}};
  server.backend->failure = 4;
  const auto progress =
      server.Post("/v1/completions",
                  R"({"prompt":"hello","stream":true,"return_progress":true})");
  ExpectStatus(progress, 200);
  assert(progress.find("prompt_progress") != std::string::npos);
  assert(progress.find("\"code\":\"generation_failed\"") != std::string::npos);
  server.backend->progress.clear();
  for (
      const auto& [path, body] :
      {std::pair{"/v1/completions",
                 R"({"prompt":"hello","stream":true,"return_progress":true})"},
       std::pair{
           "/v1/chat/completions",
           R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true,"return_progress":true})"},
       std::pair{
           "/v1/responses",
           R"({"input":"hello","stream":true,"return_progress":true})"}}) {
    const auto failure = server.Post(path, body);
    ExpectStatus(failure, 200);
    assert(failure.find(std::string_view(path) == "/v1/responses"
                            ? "\"code\":\"server_error\""
                            : "\"code\":\"generation_failed\"") !=
           std::string::npos);
    assert(failure.ends_with("0\r\n\r\n"));
  }
}

void TestAdmittedStreamHeaders() {
  RunningServer server(
      {.sse_heartbeat_interval = std::chrono::milliseconds(5)});
  server.backend->admit = true;
  const std::pair<const char*, const char*> requests[] = {
      {"/v1/completions", R"({"prompt":"hello","stream":true})"},
      {"/v1/chat/completions",
       R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
      {"/v1/responses", R"({"input":"hello","stream":true})"}};
  // Admission commits headers, so keepalives cover prefill before a token.
  // Chat and completions keepalives are no-op data chunks; the Responses
  // dialect still uses an SSE comment.
  server.backend->token_delay = std::chrono::milliseconds(40);
  for (const auto& [path, body] : requests) {
    const auto response = server.Post(path, body);
    ExpectStatus(response, 200);
    const std::string_view keepalive =
        std::string_view(path) == "/v1/completions"        ? "\"text\":\"\""
        : std::string_view(path) == "/v1/chat/completions" ? "\"delta\":{}"
                                                           : ": ping\n\n";
    const auto ping = response.find(keepalive);
    assert(ping != std::string::npos);
    const auto token = response.find(R"("ok")");
    assert(token != std::string::npos);
    assert(ping < token);
    assert(response.ends_with("0\r\n\r\n"));
  }
  // After admission, failures before any token are terminal SSE errors.
  for (const auto& [path, body] : requests) {
    RunningServer lost;
    lost.backend->admit = true;
    lost.backend->failure = 3;
    const auto failed = lost.Post(path, body);
    ExpectStatus(failed, 200);
    // SR-02: the Responses dialect sends fixed "generation failed" for every
    // stream failure; the other dialects keep the typed device-lost message.
    assert(failed.find(std::string_view(path) == "/v1/responses"
                           ? "generation failed"
                           : superroc::server::kDeviceLostMessage) !=
           std::string::npos);
    assert(failed.find("data: ") != std::string::npos);
    assert(failed.ends_with("0\r\n\r\n"));
  }
}

void TestSseHeartbeatShutdown() {
  // Quick completion and exceptions can request stop while the heartbeat
  // thread is entering its wait. Cleanup must not wait for this deadline:
  // Send() has a three-second socket timeout.
  RunningServer server({.sse_heartbeat_interval = std::chrono::seconds(30)});
  std::vector<std::jthread> clients;
  for (int client = 0; client < 8; ++client) {
    clients.emplace_back([&] {
      for (int request = 0; request < 16; ++request) {
        const bool fail = request % 2 != 0;
        const auto response = server.Post("/sse-finish", fail ? "fail" : "");
        ExpectStatus(response, 200);
        assert(response.find("data: first\n\n") != std::string::npos);
        assert(response.find(": ping") == std::string::npos);
        assert(response.ends_with("0\r\n\r\n") == !fail);
        assert((response.find("data: [DONE]\n\n") != std::string::npos) ==
               !fail);
      }
    });
  }
}

void TestSignalShutdown() {
  // Process signals must never terminate the test runner itself. Prove that
  // both idle listeners and active generation return through normal cleanup.
  for (const int signal : {SIGINT, SIGTERM}) {
    for (const bool active : {false, true}) {
      const pid_t child = ::fork();
      assert(child >= 0);
      if (child == 0) {
        ::alarm(5);
        {
          const superroc::server::ShutdownSignals signals;
          RunningServer server({}, true);
          // Accepting a request proves that run() watches for a signal.
          ExpectStatus(server.Post("/echo", "ready"), 200);
          int fd = -1;
          if (active) {
            server.backend->wait_for_disconnect = true;
            fd = server.Connect();
            const std::string body = R"({"prompt":"hello"})";
            const std::string request =
                "POST /v1/completions HTTP/1.1\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + body;
            assert(::send(fd, request.data(), request.size(), MSG_NOSIGNAL) ==
                   static_cast<ssize_t>(request.size()));
            assert(server.backend->entered.try_acquire_for(
                std::chrono::seconds(2)));
          }
          assert(::kill(::getpid(), signal) == 0);
          assert(server.run_finished.try_acquire_for(std::chrono::seconds(2)));
          if (active) {
            assert(server.backend->disconnected);
            ::close(fd);
          }
        }
        ::_exit(0);
      }
      int status = 0;
      assert(::waitpid(child, &status, 0) == child);
      assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
  }
}

// What the server does when nobody waits for its step any more: it is ending
// and writes conversations to the disk. A further signal ends it at once and
// leaves a line in the log.
void TestSignalBehindTheServer() {
  using superroc::server::ShutdownSignals;
  for (const int signal : {SIGINT, SIGTERM}) {
    int log[2];
    assert(::pipe(log) == 0);
    const pid_t child = ::fork();
    assert(child >= 0);
    if (child == 0) {
      ::alarm(5);
      assert(::dup2(log[1], STDERR_FILENO) == STDERR_FILENO);
      ::close(log[0]);
      ::close(log[1]);
      const ShutdownSignals signals;
      {
        RunningServer server({}, true);
        ExpectStatus(server.Post("/echo", "ready"), 200);
        assert(::raise(signal) == 0);
        assert(server.run_finished.try_acquire_for(std::chrono::seconds(2)));
      }
      assert(ShutdownSignals::Requested() == signal);
      {
        // While somebody waits for a step, a further one changes nothing.
        const ShutdownSignals::Watch watch;
        assert(::raise(signal) == 0 && ::raise(signal) == 0);
      }
      (void)::raise(signal);
      ::_exit(0);
    }
    ::close(log[1]);
    std::string text;
    char part[256];
    for (ssize_t count; (count = ::read(log[0], part, sizeof(part))) > 0;)
      text.append(part, static_cast<std::size_t>(count));
    ::close(log[0]);
    int status = 0;
    assert(::waitpid(child, &status, 0) == child);
    assert(WIFSIGNALED(status) && WTERMSIG(status) == signal);
    assert(text.ends_with("[WARN] [server] event=shutdown_at_once signal=" +
                          std::to_string(signal) + "\n"));
  }
}

}  // namespace

void TestRawCompletionCachePrompt() {
  RunningServer server;
  for (const auto* path : {"/v1/completions", "/completion"}) {
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_prompt":false})"), 200);
    assert(!server.backend->last_cache_prompt);
    ExpectStatus(server.Post(path, R"({"prompt":"hello"})"), 200);
    assert(server.backend->last_cache_prompt);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_prompt":false})"), 200);
    ExpectStatus(server.Post(path, R"({"prompt":"hello","cache_prompt":true})"),
                 200);
    assert(server.backend->last_cache_prompt);
    // As in llama-server, null keeps the default.
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_prompt":false})"), 200);
    ExpectStatus(server.Post(path, R"({"prompt":"hello","cache_prompt":null})"),
                 200);
    assert(server.backend->last_cache_prompt);
    const auto before = server.backend->calls.load();
    for (const auto* value : {"\"false\"", "0"}) {
      const auto rejected = server.Post(
          path,
          std::string(R"({"prompt":"hello","cache_prompt":)") + value + "}");
      ExpectStatus(rejected, 400);
      assert(rejected.find("'cache_prompt' must be a boolean") !=
             std::string::npos);
    }
    assert(server.backend->calls == before);
  }
}

void TestRawCompletionPromptProgress() {
  RunningServer server;
  server.backend->progress = {
      {.total = 4, .cache = 1, .processed = 4, .time_ms = 2}};
  const auto response =
      server.Post("/v1/completions",
                  R"({"prompt":"hello","stream":true,"return_progress":true})");
  ExpectStatus(response, 200);
  const auto progress = response.find(
      R"("choices":[{"text":"","index":0,"logprobs":null,"finish_reason":null}],)"
      R"("prompt_progress":{"total":4,"cache":1,"processed":4,"time_ms":2}})");
  assert(progress != std::string::npos);
  assert(progress < response.find(R"("text":"ok")"));

  const auto plain =
      server.Post("/v1/completions", R"({"prompt":"hello","stream":true})");
  ExpectStatus(plain, 200);
  assert(plain.find("prompt_progress") == std::string::npos);
  const auto null_progress =
      server.Post("/v1/completions",
                  R"({"prompt":"hello","stream":true,"return_progress":null})");
  ExpectStatus(null_progress, 200);
  assert(null_progress.find("prompt_progress") == std::string::npos);
  const auto buffered = server.Post(
      "/v1/completions", R"({"prompt":"hello","return_progress":true})");
  ExpectStatus(buffered, 200);
  assert(buffered.find("prompt_progress") == std::string::npos);
  ExpectStatus(server.Post("/v1/completions",
                           R"({"prompt":"hello","return_progress":1})"),
               400);
}

// An early error answer is written while request bytes are still queued: a
// bare close would reset the connection and the client would never read the
// reply, so a size or load problem looks like a crash.
void TestEarlyErrorReplySurvivesUnreadRequestBytes() {
  {
    // A body over the limit is answered 413 without being read; a client
    // that keeps writing (no Expect: 100-continue) must still read it.
    RunningServer server({.max_request_body_bytes = 1024});
    const int fd = server.Connect();
    // A body far past the limit and past the socket buffers, so the writer
    // is still writing when the server answers: a bare close resets the
    // connection mid-write and the writer sees a broken pipe instead of the
    // size error.
    const std::string head =
        "POST /echo HTTP/1.1\r\nContent-Length: 16777216\r\n\r\n";
    std::string packet = head;
    packet.resize(packet.size() + 16 * 1024 * 1024, 'x');
    std::size_t sent = 0;
    bool write_failed = false;
    while (sent < packet.size()) {
      const auto count =
          ::send(fd, packet.data() + sent, packet.size() - sent, MSG_NOSIGNAL);
      if (count <= 0) {
        write_failed = true;
        break;
      }
      sent += static_cast<std::size_t>(count);
    }
    (void)::shutdown(fd, SHUT_WR);
    std::string response;
    char buffer[4096];
    while (response.size() < 8192) {
      const auto count = ::recv(fd, buffer, sizeof(buffer), 0);
      if (count <= 0)
        break;
      response.append(buffer, static_cast<std::size_t>(count));
      if (response.find("\r\n\r\n") != std::string::npos)
        break;
    }
    ::close(fd);
    Expect(!write_failed,
           "a writer whose body was refused is not reset mid-write");
    Expect(response.starts_with("HTTP/1.1 413 "),
           "a refused body still reports the 413 to its writer");
  }
  {
    // The same on a slow link: the body takes longer than the server waits
    // for a client that has stopped.
    RunningServer server({.max_request_body_bytes = 1024});
    const int fd = server.Connect();
    constexpr std::size_t kPieces = 12, kPiece = 65536;
    const std::string head = "POST /echo HTTP/1.1\r\nContent-Length: " +
                             std::to_string(kPieces * kPiece) + "\r\n\r\n";
    Expect(::send(fd, head.data(), head.size(), MSG_NOSIGNAL) ==
               static_cast<ssize_t>(head.size()),
           "the slow writer sends its head");
    const std::string piece(kPiece, 'x');
    bool write_failed = false;
    for (std::size_t at = 0; at < kPieces && !write_failed; ++at) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      write_failed = ::send(fd, piece.data(), piece.size(), MSG_NOSIGNAL) !=
                     static_cast<ssize_t>(piece.size());
    }
    (void)::shutdown(fd, SHUT_WR);
    char buffer[4096];
    const auto count = ::recv(fd, buffer, sizeof(buffer), 0);
    ::close(fd);
    Expect(!write_failed, "a slow writer whose body was refused is not reset");
    Expect(
        count > 0 && std::string_view(buffer, static_cast<std::size_t>(count))
                         .starts_with("HTTP/1.1 413 "),
        "a slow writer reads the 413");
  }
  {
    // The connection-limit answer is written before the request line is
    // read, on a socket the server then closes.
    RunningServer server({.max_connections = 1});
    const int held = server.Connect();
    const int refused = server.Connect();
    const std::string request = "GET /v1/models HTTP/1.1\r\n\r\n";
    (void)::send(refused, request.data(), request.size(), MSG_NOSIGNAL);
    std::string response;
    char buffer[4096];
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      pollfd descriptor{.fd = refused, .events = POLLIN, .revents = 0};
      if (::poll(&descriptor, 1, 100) <= 0)
        continue;
      const auto count = ::recv(refused, buffer, sizeof(buffer), 0);
      if (count <= 0)
        break;
      response.append(buffer, static_cast<std::size_t>(count));
      if (response.find("\r\n\r\n") != std::string::npos)
        break;
    }
    ::close(refused);
    ::close(held);
    Expect(response.starts_with("HTTP/1.1 503 "),
           "a refused connection still reports the 503");
  }
}

void TestSubagentsRoute() {
  const std::string batch =
      R"({"model":"test","messages":[{"role":"system","content":"S"}],)"
      R"("tasks":[{"id":"a","prompt":"one"},{"id":"b","prompt":"two"}]})";
  // Disabled via options: the route is absent and nothing is dispatched.
  {
    RunningServer server({.subagents = {.enabled = false}});
    const std::string response = server.Post("/v1/subagents", batch);
    ExpectStatus(response, 404);
    Expect(server.backend->calls.load() == 0,
           "disabled subagents never reach the backend");
  }
  // Enabled: one buffered reply with stable order and aggregate usage.
  {
    RunningServer server(
        {.subagents = {.enabled = true, .max_tasks = 4, .max_concurrency = 2}});
    const std::string response = server.Post("/v1/subagents", batch);
    ExpectStatus(response, 200);
    Expect(response.find(R"("object":"subagents.batch")") != std::string::npos,
           "batch object kind: " + response);
    const auto first = response.find(R"("id":"a")");
    const auto second = response.find(R"("id":"b")");
    Expect(first != std::string::npos && second != std::string::npos &&
               first < second,
           "results keep input order");
    Expect(response.find(R"("content":"ok")") != std::string::npos,
           "task content from the backend");
    Expect(response.find(R"("completed":2)") != std::string::npos,
           "both tasks completed");
    Expect(server.backend->calls.load() == 2, "one backend call per task");
    // Malformed batches fail before dispatch.
    const std::string duplicate =
        R"({"model":"test","tasks":[{"id":"a","prompt":"x"},)"
        R"({"id":"a","prompt":"y"}]})";
    ExpectStatus(server.Post("/v1/subagents", duplicate), 400);
    Expect(server.backend->calls.load() == 2,
           "duplicate ids never reach the backend");
  }
  // The normal API key gate covers the batch route unchanged.
  {
    RunningServer secured(
        {.api_key = "test-secret", .subagents = {.enabled = true}});
    ExpectStatus(secured.Post("/v1/subagents", batch), 401);
    Expect(secured.backend->calls.load() == 0,
           "unauthenticated batches never dispatch");
    const std::string authorized = secured.Send(
        "POST /v1/subagents HTTP/1.1\r\nAuthorization: Bearer "
        "test-secret\r\nContent-Length: " +
        std::to_string(batch.size()) + "\r\n\r\n" + batch);
    ExpectStatus(authorized, 200);
  }
}

namespace {

void TestAuditHeaderDeadline() {
  superroc::server::HttpServerOptions opts;
  opts.header_deadline = std::chrono::seconds(2);
  RunningServer server(opts);
  const int fd = server.Connect();
  const std::string part = "GET /health HTTP/1.1\r\n";
  assert(::send(fd, part.data(), part.size(), MSG_NOSIGNAL) ==
         static_cast<ssize_t>(part.size()));
  const auto start = std::chrono::steady_clock::now();
  bool done = false;
  std::string got;
  char buf[4096];
  // One byte per second, never finishing the headers. The server must cut
  // the connection (400 then close, or close) within 4 s of accept.
  for (int tick = 0; tick < 40 && !done; ++tick) {
    if (tick % 10 == 0) {
      char c = 'X';
      (void)::send(fd, &c, 1, MSG_NOSIGNAL);
    }
    pollfd pfd{fd, POLLIN, 0};
    const int ready = ::poll(&pfd, 1, 100);
    if (ready > 0) {
      const ssize_t n = ::read(fd, buf, sizeof(buf));
      if (n == 0) {
        done = true;
        break;
      }
      if (n > 0) {
        got.append(buf, static_cast<std::size_t>(n));
        // Drain until the peer closes: a 400 followed by close counts.
        for (int drain = 0; drain < 10; ++drain) {
          pollfd qfd{fd, POLLIN, 0};
          if (::poll(&qfd, 1, 100) <= 0)
            break;
          const ssize_t m = ::read(fd, buf, sizeof(buf));
          if (m == 0) {
            done = true;
            break;
          }
          if (m > 0)
            got.append(buf, static_cast<std::size_t>(m));
          else
            break;
        }
        if (!got.empty())
          done = true;
      }
    }
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(4))
      break;
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  ::close(fd);
  assert(done);
  assert(elapsed <= std::chrono::milliseconds(4500));
}

void TestAuditLargeHeaders() {
  RunningServer server;
  // Raw socket: a reject may arrive as RST, which Send does not tolerate.
  const char crlf[] = {13, 10, 0};
  std::string req = std::string("GET /health HTTP/1.1") + crlf + "X-Pad: ";
  req.append(70 * 1024, 'x');
  req += crlf;
  req += crlf;
  const int fd = server.Connect();
  std::size_t sent = 0;
  while (sent < req.size()) {
    const ssize_t n =
        ::send(fd, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
    if (n <= 0)
      break;
    sent += static_cast<std::size_t>(n);
  }
  std::string resp;
  char buf[4096];
  bool settled = false;
  for (int i = 0; i < 50 && !settled; ++i) {
    pollfd pfd{fd, POLLIN, 0};
    if (::poll(&pfd, 1, 100) <= 0)
      continue;
    const ssize_t m = ::read(fd, buf, sizeof(buf));
    if (m <= 0) {
      settled = true;
      break;
    }
    resp.append(buf, static_cast<std::size_t>(m));
    if (resp.size() > 8192)
      settled = true;
  }
  ::close(fd);
  assert(settled || !resp.empty());
  assert(!resp.starts_with("HTTP/1.1 200 "));
}

void TestAuditHeaderCount() {
  RunningServer server;
  std::string many = "GET /health HTTP/1.1\r\n";
  for (int i = 0; i < 101; ++i) {
    many += "X-H" + std::to_string(i) + ": v\r\n";
  }
  many += "\r\n";
  assert(!server.Send(many).starts_with("HTTP/1.1 200 "));
  std::string ok101 = "GET /health HTTP/1.1\r\n";
  for (int i = 0; i < 100; ++i) {
    ok101 += "X-H" + std::to_string(i) + ": v\r\n";
  }
  ok101 += "\r\n";
  ExpectStatus(server.Send(ok101), 200);
}

void TestAuditAuthConstantTime() {
  RunningServer secured({.api_key = "test-secret"});
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\n"
                            "Authorization: Bearer test-secret\r\n\r\n"),
               200);
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\n"
                            "Authorization: Bearer wrong\r\n\r\n"),
               401);
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\n"
                            "Authorization: Bearer test-secreX\r\n\r\n"),
               401);
  ExpectStatus(secured.Send("GET /v1/models HTTP/1.1\r\n"
                            "Authorization: Bearer xxxxxxxxxxx\r\n\r\n"),
               401);
}

void TestAuditBodyRate() {
  superroc::server::HttpServerOptions opts;
  opts.header_deadline = std::chrono::seconds(2);
  opts.body_min_bytes_per_second = 65536;
  RunningServer server(opts);
  const std::string body(64 * 1024, 'y');
  const std::string head =
      "POST /echo HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) +
      "\r\n\r\n";
  // Slow body at ~10 KiB/s must be cut off (not 200).
  {
    const int fd = server.Connect();
    const timeval tv{10, 0};
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    assert(::send(fd, head.data(), head.size(), MSG_NOSIGNAL) ==
           static_cast<ssize_t>(head.size()));
    bool send_failed = false;
    std::size_t sent = 0;
    const std::size_t chunk = 1024;
    while (sent < body.size()) {
      const std::size_t n = std::min(chunk, body.size() - sent);
      const ssize_t r = ::send(fd, body.data() + sent, n, MSG_NOSIGNAL);
      if (r <= 0) {
        send_failed = true;
        break;
      }
      sent += static_cast<std::size_t>(r);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::string resp;
    char buf[4096];
    for (;;) {
      const ssize_t m = ::read(fd, buf, sizeof(buf));
      if (m == 0)
        break;
      if (m < 0)
        break;
      resp.append(buf, static_cast<std::size_t>(m));
      if (resp.find("\r\n\r\n") != std::string::npos) {
        // Drain the rest briefly, then decide on the status line.
        for (int i = 0; i < 5; ++i) {
          pollfd pfd{fd, POLLIN, 0};
          if (::poll(&pfd, 1, 100) <= 0)
            break;
          const ssize_t k = ::read(fd, buf, sizeof(buf));
          if (k <= 0)
            break;
          resp.append(buf, static_cast<std::size_t>(k));
        }
        break;
      }
      if (resp.size() > 8192)
        break;
    }
    ::close(fd);
    const bool cut =
        send_failed || resp.empty() || !resp.starts_with("HTTP/1.1 200 ");
    assert(cut);
    if (!resp.empty())
      assert(!resp.starts_with("HTTP/1.1 200 "));
  }
  // The same body at full speed succeeds.
  {
    const std::string resp = server.Send(head + body);
    ExpectStatus(resp, 200);
    assert(resp.substr(resp.find("\r\n\r\n") + 4) == body);
  }
}

// Bytes that arrive within `wait`, up to the end of the connection.
std::string ReadFor(int fd, std::chrono::milliseconds wait) {
  std::string reply;
  const auto deadline = std::chrono::steady_clock::now() + wait;
  for (;;) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now());
    pollfd descriptor{fd, POLLIN, 0};
    if (left.count() <= 0 ||
        ::poll(&descriptor, 1, static_cast<int>(left.count())) <= 0)
      return reply;
    char buffer[4096];
    const ssize_t count = ::read(fd, buffer, sizeof(buffer));
    if (count <= 0)
      return reply;
    reply.append(buffer, static_cast<std::size_t>(count));
  }
}

void SendText(int fd, std::string_view text) {
  assert(::send(fd, text.data(), text.size(), MSG_NOSIGNAL) ==
         static_cast<ssize_t>(text.size()));
}

// A body has to keep its lowest rate all the time: a client that announces a
// large one and sends nothing does not hold its connection for the time that
// the whole body may take.
void TestSilentBodyEndsEarly() {
  superroc::server::HttpServerOptions options;
  options.header_deadline = std::chrono::seconds(1);
  options.body_min_bytes_per_second = 1024;
  RunningServer server(options);
  const std::string head =
      "POST /echo HTTP/1.1\r\nContent-Length: 8192\r\n\r\n";
  const int silent = server.Connect();
  SendText(silent, head);
  ExpectStatus(ReadFor(silent, std::chrono::seconds(4)), 400);
  ::close(silent);
  // 8 KiB in 1.6 s, with a break shorter than the grace time.
  const int steady = server.Connect();
  SendText(steady, head);
  for (int part = 0; part < 8; ++part) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    SendText(steady, std::string(1024, 'y'));
  }
  ExpectStatus(ReadFor(steady, std::chrono::seconds(4)), 200);
  ::close(steady);
}

// Without the key nobody makes the server wait for a body or keep one.
void TestKeyComesBeforeTheBody() {
  RunningServer server({.api_key = "secret"});
  const auto reply = [&](const std::string& headers) {
    const int fd = server.Connect();
    SendText(fd, "POST /echo HTTP/1.1\r\nContent-Length: 4000000\r\n" +
                     headers + "\r\n");
    const std::string answer = ReadFor(fd, std::chrono::seconds(2));
    ::close(fd);
    return answer;
  };
  ExpectStatus(reply(""), 401);
  ExpectStatus(reply("Expect: 100-continue\r\n"), 401);
  ExpectStatus(reply("Authorization: Bearer wrong\r\n"), 401);
  assert(reply("Authorization: Bearer secret\r\nExpect: 100-continue\r\n")
             .starts_with("HTTP/1.1 100 "));
}

// Clients that stay silent after they were refused do not hold up the next.
void TestRefusedConnectionsDoNotHoldTheOthers() {
  superroc::server::HttpServerOptions options;
  options.max_connections = 1;
  RunningServer server(options);
  std::vector<int> silent;
  for (int i = 0; i < 12; ++i)
    silent.push_back(server.Connect());
  const int next = server.Connect();
  SendText(next, "GET /v1/models HTTP/1.1\r\n\r\n");
  const std::string reply = ReadFor(next, std::chrono::seconds(2));
  ExpectStatus(reply, 503);
  assert(reply.find("connection limit reached") != std::string::npos);
  ::close(next);
  // A busy server is a healthy one: who only asks how it is gets the answer.
  for (const std::string path : {"/health", "/healthz", "/ready"}) {
    const int asks = server.Connect();
    SendText(asks, "GET " + path + " HTTP/1.1\r\n\r\n");
    const std::string answer = ReadFor(asks, std::chrono::seconds(2));
    assert(answer.find("connection limit reached") == std::string::npos);
    if (path != "/ready")
      ExpectStatus(answer, 200);
    ::close(asks);
  }
  for (const int fd : silent)
    ::close(fd);
  // With all of them gone the server answers again.
  for (int attempt = 0;; ++attempt) {
    if (server.Send("GET /health HTTP/1.1\r\n\r\n")
            .starts_with("HTTP/1.1 200 "))
      break;
    assert(attempt < 40);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

// A process that has no descriptor left waits for one instead of asking again
// and again.
void TestNoDescriptorLeft() {
  RunningServer server;
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  const int client = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(client >= 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(server.server.port());
  assert(::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
  rlimit usual{};
  assert(::getrlimit(RLIMIT_NOFILE, &usual) == 0);
  rlimit none = usual;
  none.rlim_cur = 1;  // Open descriptors stay, new ones are refused.
  assert(::setrlimit(RLIMIT_NOFILE, &none) == 0);
  const auto processor_ms = [] {
    timespec spent{};
    assert(::clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &spent) == 0);
    return spent.tv_sec * 1000 + spent.tv_nsec / 1000000;
  };
  const auto before = processor_ms();
  assert(::connect(client, reinterpret_cast<const sockaddr*>(&address),
                   sizeof(address)) == 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  const auto spent = processor_ms() - before;
  assert(::setrlimit(RLIMIT_NOFILE, &usual) == 0);
  SendText(client, "GET /health HTTP/1.1\r\n\r\n");
  ExpectStatus(ReadFor(client, std::chrono::seconds(3)), 200);
  ::close(client);
  Expect(spent < 100, "the server waits for a descriptor, it took " +
                          std::to_string(spent) + " ms of the processor");
}

// Without memory for another thread a client is turned away; the server and
// the connections that it has go on.
void TestNoThreadLeft() {
#ifndef __SANITIZE_ADDRESS__  // It takes terabytes of address space.
  superroc::server::HttpServerOptions options;
  options.max_connections = 256;
  RunningServer server(options);
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  std::ifstream status("/proc/self/statm");
  rlim_t pages = 0;
  status >> pages;
  rlimit usual{};
  assert(::getrlimit(RLIMIT_AS, &usual) == 0);
  rlimit tight = usual;
  tight.rlim_cur = (pages + 1024) * static_cast<rlim_t>(::getpagesize());
  assert(::setrlimit(RLIMIT_AS, &tight) == 0);
  std::vector<int> clients;
  for (int i = 0; i < 24; ++i)
    clients.push_back(server.Connect());
  const std::string last = ReadFor(clients.back(), std::chrono::seconds(2));
  assert(::setrlimit(RLIMIT_AS, &usual) == 0);
  assert(last.empty());  // Closed, no thread was there to answer.
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  for (const int fd : clients)
    ::close(fd);
#endif
}

// A page of another site, or a site that gives its name the address of this
// machine, does not reach a server on localhost without a key.
void TestHostCheck() {
  const auto ask = [](RunningServer& server, const std::string& headers,
                      const std::string& start = "GET /health") {
    return server.Send(start + " HTTP/1.1\r\n" + headers + "\r\n");
  };
  RunningServer server;
  for (const std::string headers :
       {"", "Host: localhost:8080\r\n", "Host: LOCALHOST\r\n",
        "Host: ui.localhost.:80\r\n", "Host: 127.0.0.1:8080\r\n",
        "Host: [::1]:8080\r\n", "Host: 192.168.1.5:8080\r\n",
        "Host: localhost\r\nOrigin: http://localhost:8377\r\n",
        "Origin: http://127.0.0.1:13305\r\n", "Origin: http://[::1]:3000\r\n",
        "Origin: https://ui.localhost\r\n", "Origin: null\r\n",
        "Origin: vscode-webview://abc\r\n", "Origin: app://-\r\n",
        "Origin: chrome-extension://abc\r\n"})
    ExpectStatus(ask(server, headers), 200);
  for (const std::string headers :
       {"Origin: https://example.com\r\n", "Origin: HTTP://Example.com:80\r\n",
        "Host: example.com:8080\r\n", "host: localhost.example.com\r\n",
        "Host: localhost\r\nHost: example.com\r\n",
        "Host: 127.0.0.1.example.com\r\n", "Host: localhost@example.com\r\n",
        "Host: localhost\r\nOrigin: http://192.168.1.5:3000\r\n",
        "Origin: http://[2001:db8::1]:3000\r\n"}) {
    for (const std::string start :
         {"GET /health", "GET /metrics", "GET /", "OPTIONS /v1/models",
          "POST /v1/chat/completions"})
      ExpectStatus(ask(server, headers, start), 403);
  }
  assert(server.backend->calls == 0);
  assert(ask(server, "Origin: https://chat.example.com:8443\r\n")
             .find("--allowed-hosts chat.example.com\"") != std::string::npos);
  assert(ask(server, "Host: a\x1b[31m\r\n").find("--allowed-hosts NAME\"") !=
         std::string::npos);
  const auto anthropic =
      ask(server, "Origin: https://example.com\r\n", "POST /v1/messages");
  ExpectStatus(anthropic, 403);
  assert(anthropic.find("\"type\":\"error\"") != std::string::npos);
  // The refusal does not wait for the body.
  const int fd = server.Connect();
  SendText(fd,
           "POST /echo HTTP/1.1\r\nOrigin: https://example.com\r\n"
           "Content-Length: 4000000\r\n\r\n");
  ExpectStatus(ReadFor(fd, std::chrono::seconds(2)), 403);
  ::close(fd);

  const std::string page =
      "Host: chat.example.com\r\nOrigin: https://chat.example.com\r\n";
  {
    RunningServer named(
        {.allowed_hosts = {"other.example", "Chat.Example.com"}});
    ExpectStatus(ask(named, page), 200);
    ExpectStatus(ask(named, "Host: example.com\r\n"), 403);
  }
  {
    RunningServer cors({.cors_origin = "https://chat.example.com"});
    ExpectStatus(ask(cors,
                     "Host: localhost\r\n"
                     "Origin: https://chat.example.com\r\n"),
                 200);
    ExpectStatus(ask(cors, "Origin: https://example.com\r\n"), 403);
  }
  for (const auto& options : std::vector<superroc::server::HttpServerOptions>{
           {.allowed_hosts = {"*"}},
           {.cors_origin = "*"},
           {.api_key = "key"}}) {
    RunningServer open(options);
    ExpectStatus(ask(open, page), 200);
  }
  RunningServer everywhere({}, false, "0.0.0.0");
  ExpectStatus(ask(everywhere, page), 200);

  using superroc::server::ParseAllowedHosts;
  assert(ParseAllowedHosts("a.example,b") ==
         (std::vector<std::string>{"a.example", "b"}));
  for (const std::string list : {"", "a,", ",a", "a, b", "a\n"})
    assert(!ParseAllowedHosts(list));
}

// A server that nobody asks anything lets the processor sleep, and gives the
// threads of its last requests back.
void TestIdleServerSleeps() {
  RunningServer server;
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  const auto wakeups = [] {
    long total = 0;
    for (const auto& task :
         std::filesystem::directory_iterator("/proc/self/task")) {
      std::ifstream status(task.path() / "status");
      for (std::string word; status >> word;) {
        if (word == "voluntary_ctxt_switches:") {
          long count = 0;
          status >> count;
          total += count;
        }
      }
    }
    return total;
  };
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  const long before = wakeups();
  std::this_thread::sleep_for(std::chrono::seconds(2));
  const long count = wakeups() - before;
  Expect(count <= 6, "an idle server woke up " + std::to_string(count) +
                         " times in two seconds");
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
}

}  // namespace

int main() {
  for (const char* mode : {"off", "auto", "on"}) {
    ::setenv("SUPERROC_NPU", mode, 1);
    RunningServer server;
    const auto reply = server.Send("GET /v1/models HTTP/1.1\r\n\r\n");
    ExpectStatus(reply, 200);
    const bool enabled = std::string_view(mode) != "off";
    assert((reply.find("npu_prefill") != std::string::npos) == enabled);
    assert((reply.find("gpu_only") != std::string::npos) == enabled);
    assert(reply.find("device_observed") == std::string::npos);
  }
  ::unsetenv("SUPERROC_NPU");
  // The log assertions below match "[LEVEL] [component]" text written to a
  // redirected stderr sink, so the real stderr's TTY state must not add ANSI
  // tint around the level tag.
  ::setenv("NO_COLOR", "1", 1);
  TestRequestLogging();
  TestServerThinkingLimitLeavesRoom();
  TestContentTrace();
  TestQuietTiersSuppressLifecycle();
  TestLogLevelFilter();
  TestLogLevelNames();
  TestInvalidBindSettings();
  TestListenAddresses();
  TestLoadingResponder();
  TestLoadingResponderStopSurvivesConnectionResets();
  TestQueryParameters();
  TestAuthorization();
  TestApiKeyHeaderAndProbes();
  TestCorsAndInternalErrors();
  TestServerIsThere();
  TestFramingAndMetrics();
  TestExpectContinue();
  TestFallbackBackendMetrics();
  TestLlamaProps();
  TestKfdCwsrParser();
  TestCompletionsLogprobsValidation();
  TestCompletionSets();
  TestStreamIntervalRoutes();
  TestCompletionsLogprobsShape();
  TestCompletionsLogprobsStreamingShape();
  TestCompletionsLogprobsFollowSplitCharacters();
  TestPropsEnvironmentAndSupport();
  TestCompletionsSupportListIsAccepted();
  TestLlamaSlotsAndMetrics();
  TestCompatibilityRequests();
  TestTextOnlyBackendRefusesImagesBeforeReading();
  TestTextFileParts();
  TestResponsesToolImages();
  TestTeamPromptCount();
  TestModelInputModalities();
  TestRawCompletionStreaming();
  TestTooComplexSchemaIsBadRequest();
  TestGenerationFailureLogsCause();
  TestStreamErrorEventHidesBackendDetail();
  TestDeviceLoss();
  TestDeviceLossWhileWriterBlocked();
  TestRawCompletionPromptProgress();
  TestEarlyErrorReplySurvivesUnreadRequestBytes();
  TestRawCompletionCachePrompt();
  TestCompatibilityStopSequences();
  TestCompatibilityThinkingDefaults();
  TestReasoningHeader();
  TestResponseSamplingDefaults();
  TestResponsesOwnDefaults();
  TestResponsesLogprobs();
  TestMessagesOutputFormat();
  TestContinueFinalMessage();
  TestMessagesDocuments();
  TestCompatibilityUtf8();
  TestPeerDisconnect();
  TestHalfClosedBufferedReplyGetsCancelledError();
  TestStreamingFraming();
  TestDeferredSseChunkFraming();
  TestSseHeartbeat();
  TestSseHeartbeatShutdown();
  TestDeferredStreamHeaders();
  TestAdmittedStreamHeaders();
  TestSignalShutdown();
  TestSignalBehindTheServer();
  TestSubagentsRoute();
  TestAuditHeaderDeadline();
  TestAuditLargeHeaders();
  TestAuditHeaderCount();
  TestAuditAuthConstantTime();
  TestAuditBodyRate();
  TestSilentBodyEndsEarly();
  TestKeyComesBeforeTheBody();
  TestRefusedConnectionsDoNotHoldTheOthers();
  TestNoDescriptorLeft();
  TestNoThreadLeft();
  TestHostCheck();
  TestIdleServerSleeps();
  std::cout << "HTTP transport checks passed.\n";
}
