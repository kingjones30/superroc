#ifndef SUPERROC_SERVER_HTTP_SERVER_HPP_
#define SUPERROC_SERVER_HTTP_SERVER_HPP_

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/environment.hpp"
#include "src/cli/serve/generation_metrics.hpp"
#include "src/cli/serve/host_check.hpp"
#include "src/cli/serve/text_generation_backend.hpp"
#include "src/core/json.hpp"

namespace superroc::server {

class VideoJobService;
class TtsService;
class AsrService;
class ImageService;
class WebSocket;

struct HttpRequest {
  std::string method;  // "GET" / "POST" / ...
  std::string path;    // "/v1/chat/completions" (no query)
  std::string query;   // raw query string (no leading '?')
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
  TextGenerationBackend::CancellationCheck is_cancelled;
  std::string request_id{};
  /// Transport-derived peer address, never read from client headers.
  std::string client_id{"anonymous"};
  /// Set only on in-process child requests, never parsed from the wire.
  bool subagent{false};

  /// URL-decoded value of a query param, or "" if absent.
  std::string query_param(const std::string& key) const;
  /// Case-insensitive request-header lookup, or "" if absent.
  std::string header(std::string_view name) const {
    const auto equal_case_insensitive = [](std::string_view lhs,
                                           std::string_view rhs) {
      if (lhs.size() != rhs.size()) {
        return false;
      }
      for (std::size_t index = 0; index < lhs.size(); ++index) {
        if (std::tolower(static_cast<unsigned char>(lhs[index])) !=
            std::tolower(static_cast<unsigned char>(rhs[index]))) {
          return false;
        }
      }
      return true;
    };
    for (const auto& [header_name, value] : headers) {
      if (equal_case_insensitive(header_name, name)) {
        return value;
      }
    }
    return "";
  }
};

struct HttpResponse {
  using BodyWriter = std::function<bool(std::string_view)>;
  using StreamingBody = std::function<void(const BodyWriter&)>;

  int status = 200;
  std::string reason = "OK";
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
  StreamingBody streaming_body;
  std::string log_details;
  struct StreamLog {
    std::string details;
    std::string error_code;
    /// A terminal error was successfully written in the stream's protocol.
    bool error_event_sent{false};
  };
  std::shared_ptr<StreamLog> stream_log{};
  std::function<void(WebSocket&)> websocket{};
  /// Text streams commit headers when generation starts or has queued for a
  /// bounded time, so failures before that return a real 5xx while
  /// keepalives still cover prefill and queue waits.
  bool defer_stream_headers{false};
  /// Keepalive the transport heartbeat writes while an event stream is idle.
  /// Empty selects an SSE comment; a handler whose dialect has a harmless
  /// no-op data chunk sets that chunk instead, because some proxies drop
  /// comment lines and their clients then see a silent stream during a long
  /// prefill.
  std::string sse_heartbeat_payload;
};

using Handler =
    std::function<HttpResponse(const HttpRequest&, TextGenerationBackend&)>;

/// Bounds for POST /v1/subagents and POST /v1/orchestrations. Enabled by
/// default: both routes exist. --no-orchestrator removes both routes.
/// --enable-subagents is accepted for compatibility and changes nothing.
/// Every limit must be positive when enabled.
struct SubagentOptions {
  bool enabled{true};
  /// Maximum tasks accepted in one request.
  std::size_t max_tasks{16};
  /// Maximum tasks generating at once. The scheduler still applies its
  /// own admission and session limits; 1 dispatches sequentially.
  std::size_t max_concurrency{4};
  /// Hard per-task completion-token cap. Also the effective limit when
  /// neither the task, the request nor the server default bounds a
  /// task, so a subagent generation is always finite.
  std::size_t max_completion_tokens_per_task{4096};
  /// Hard cap on the sum of per-task completion-token limits in one
  /// request, checked before any task is dispatched.
  std::size_t max_total_completion_tokens{16384};
  /// Maximum bytes in one task prompt.
  std::size_t max_task_prompt_bytes{65536};
  /// Maximum messages in the shared context.
  std::size_t max_shared_messages{256};
  /// Request timeout. The HTTP layer turns it into the executor deadline.
  std::chrono::milliseconds timeout{std::chrono::seconds(600)};
  /// Highest best_of a task may ask for (1..4).
  std::size_t max_best_of{4};
};

/// Handles POST /v1/orchestrations: a DAG of dependent text tasks over one
/// shared context, with optional SSE streaming. Declared here so the route
/// table sees it without touching the subagent header. With `literal_text` the
/// tasks carry text nobody wrote as a plan: `{{ID}}` in it is text like any
/// other, not a reference to check.
HttpResponse HandleOrchestrations(const HttpRequest& request,
                                  TextGenerationBackend& backend,
                                  const SubagentOptions& options,
                                  bool literal_text = false);

/// Team model routing for the compatibility APIs. Strips a trailing
/// ":team" model suffix in place: kPlain leaves the body alone, kTeam
/// rewrote it to the base model, kUnknown means 404 model_not_found
/// (disabled orchestrator, or a base model this process does not serve).
enum class TeamModelRoute : std::uint8_t { kPlain, kTeam, kUnknown };
TeamModelRoute RouteTeamModel(json::Value* body,
                              TextGenerationBackend& backend);
/// The `NAME:team` entry `GET /v1/models` lists next to the base model.
json::Value TeamModelEntry(TextGenerationBackend& backend);

struct HttpServerOptions {
  std::size_t max_request_body_bytes{static_cast<std::size_t>(8) * 1024 * 1024};
  std::size_t max_connections{16};
  std::string api_key;
  /// Origin allowed by the CORS response headers. Empty (the default) sends
  /// no CORS headers at all.
  std::string cors_origin;
  /// Further host names for a server on a loopback address without a key; "*"
  /// lets every name and every web page in (see HostCheck).
  std::vector<std::string> allowed_hosts;
  // Bound slowloris and huge-header resource use.
  std::chrono::seconds header_deadline{30};
  std::size_t body_min_bytes_per_second{65536};
  std::size_t max_header_bytes{65536};
  std::size_t max_header_count{100};
  std::chrono::milliseconds sse_heartbeat_interval{std::chrono::seconds(15)};
  /// Called once, on the listener or a request thread, when the backend reports
  /// a lost device. Health, readiness and generation answer 503 `device_lost`
  /// from then on; the hook decides how the process exits.
  std::function<void()> on_device_lost{};
  /// Opt-in subagent batch endpoint limits; disabled by default.
  SubagentOptions subagents{};
  // Opt-in supervised AMD Loom text worker. Use only after authentication,
  // with the same public health and readiness probes as the native backend.
  std::function<HttpResponse(const HttpRequest&)> loom_handler{};
};

/// True for a numeric IPv4 or IPv6 literal `HttpServer` can bind. Host names
/// are not resolved; IPv6 link-local literals may carry a `%<interface>` scope.
bool IsListenAddress(const std::string& host);

/// Minimal bounded HTTP/1.1 server for trusted-LAN model serving.
class HttpServer {
public:
  HttpServer(std::string host, int port,
             std::shared_ptr<TextGenerationBackend> backend,
             std::shared_ptr<VideoJobService> video_jobs = nullptr,
             std::shared_ptr<TtsService> tts = nullptr,
             std::shared_ptr<AsrService> asr = nullptr,
             HttpServerOptions options = {},
             std::shared_ptr<ImageService> images = nullptr);
  ~HttpServer();

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;
  HttpServer(HttpServer&&) = delete;
  HttpServer& operator=(HttpServer&&) = delete;

  void add(const std::string& method, const std::string& path, Handler handler);

  /// Bind + listen. Returns false and sets *error on failure.
  bool start(std::string* error);

  /// Blocking accept loop. With `handle_signals` it ends on a signal that a
  /// ShutdownSignals of the caller takes, as the CLI does; embedded callers
  /// retain their own process signal handlers and call stop() explicitly.
  void run(bool handle_signals = false);

  void stop();

  [[nodiscard]] int port() const noexcept { return port_; }

private:
  struct ConnectionWorker;

  HttpResponse handle_request(const HttpRequest& req);
  bool device_lost();
  void handle_connection(int client_fd);
  void refuse_connection(int client_fd);
  void reap_workers();
  void register_routes();

  std::string host_;
  int port_;
  std::shared_ptr<TextGenerationBackend> backend_;
  std::shared_ptr<VideoJobService> video_jobs_;
  std::shared_ptr<TtsService> tts_;
  std::shared_ptr<AsrService> asr_;
  std::shared_ptr<ImageService> images_;
  HttpServerOptions options_;
  std::string api_key_hash_;
  HostCheck host_check_;
  int listen_fd_ = -1;
  std::atomic<bool> stopped_{false};
  std::atomic<bool> device_lost_reported_{false};
  std::mutex workers_mutex_;
  std::vector<std::unique_ptr<ConnectionWorker>> workers_;
  std::vector<std::pair<std::pair<std::string, std::string>, Handler>> routes_;
};

/// Holds the listen port while a model loads and answers every request with
/// llama-server's loading reply: 503 `Loading model`, `/health` included. A
/// poller can tell a loading server from a dead one, and a client that treats
/// a 200 health check as readiness (llama-swap, the functional runner) keeps
/// waiting instead of sending work to a server that cannot serve it.
///
/// Best effort: when the address cannot be bound, or for port 0, nothing
/// listens and the caller proceeds exactly as without it. stop() closes the
/// socket so `HttpServer::start` can bind the same address.
class LoadingResponder {
public:
  LoadingResponder(const std::string& host, int port);
  ~LoadingResponder();

  LoadingResponder(const LoadingResponder&) = delete;
  LoadingResponder& operator=(const LoadingResponder&) = delete;
  LoadingResponder(LoadingResponder&&) = delete;
  LoadingResponder& operator=(LoadingResponder&&) = delete;

  /// True while the responder owns the listen socket.
  [[nodiscard]] bool listening() const noexcept { return listen_fd_ >= 0; }

  /// Stops answering and releases the port. Returns within one poll interval
  /// plus the bounded wait for a request that is still arriving.
  void stop();

private:
  void serve();

  int listen_fd_ = -1;
  std::atomic<bool> stopped_{false};
  std::thread thread_;
};

/// Reads the live box for GET /props "environment" (sysfs KFD topology,
/// uname, HIP runtime, environment). Never throws. serve.cpp calls it once
/// at startup for the CWSR warning; the /props handler caches its own copy.
ServerEnvironment CollectServerEnvironment() noexcept;

/// Request fields the Completions endpoint accepts, mirroring its parser.
/// The /props support list and the parser-acceptance test share it.
std::vector<std::string_view> CompletionsAcceptedFields();

/// Scheduled requests are recorded by the scheduler when they finish. Other
/// backends contribute here, at completion.
inline void RecordServerMetrics(const TextGenerationBackend::Result& result) {
  if (result.token_metrics_recorded)
    return;
  // Older backends may only report prompt/cache totals. Infer their completed
  // uncached prompt, but never infer work for a partially cancelled request.
  const auto prompt_tokens =
      result.prefill_tokens > 0 || result.cancelled
          ? result.prefill_tokens
          : result.prompt_tokens -
                std::min(result.prompt_tokens, result.cached_prompt_tokens);
  detail::TotalPromptTokens().fetch_add(prompt_tokens,
                                        std::memory_order_relaxed);
  detail::TotalGenTokens().fetch_add(result.completion_tokens,
                                     std::memory_order_relaxed);
  RecordRequestMetrics(result);
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_HTTP_SERVER_HPP_
