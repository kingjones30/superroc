#include "src/cli/serve/http_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>

#include "src/npu/serve_status.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

#include "src/cli/serve/asr_service.hpp"
#include "src/cli/serve/audio_asr_api.hpp"
#include "src/cli/serve/audio_tts_api.hpp"
#include "src/cli/serve/audio_websocket.hpp"
#include "src/cli/serve/chat_duplicates.hpp"
#include "src/cli/serve/completion_set.hpp"
#include "src/cli/serve/environment.hpp"
#include "src/cli/serve/image_api.hpp"
#include "src/cli/serve/local_api.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/logprobs_json.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/recipe.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include "src/cli/serve/shutdown_signals.hpp"
#include "src/cli/serve/spoken_audio.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/cli/serve/stream_output.hpp"
#include "src/cli/serve/subagent_api.hpp"
#include "src/cli/serve/team.hpp"
#include "src/cli/serve/text_tools_api.hpp"
#include "src/cli/serve/trace.hpp"
#include "src/cli/serve/tts_service.hpp"
#include "src/cli/serve/video_api.hpp"
#include "src/cli/serve/video_jobs.hpp"
#include "src/cli/serve/websocket.hpp"
#include "src/core/canonical.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/core/utf8.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::server {

TeamModelRoute RouteTeamModel(json::Value* body,
                              TextGenerationBackend& backend) {
  if (body == nullptr)
    return TeamModelRoute::kPlain;
  const json::Value* model = body->find("model");
  if (model == nullptr || !model->is_string())
    return TeamModelRoute::kPlain;
  std::string base = model->str();
  if (!team::StripTeamSuffix(&base))
    return TeamModelRoute::kPlain;
  if (!TeamModelEnabled() ||
      (!AcceptAnyModelName() && base != backend.model_id()))
    return TeamModelRoute::kUnknown;
  (*body)["model"] = std::move(base);
  return TeamModelRoute::kTeam;
}

json::Value TeamModelEntry(TextGenerationBackend& backend) {
  json::Value team_model = json::Value::object();
  team_model["id"] = backend.model_id() + ":team";
  team_model["object"] = "model";
  team_model["created"] = static_cast<long long>(std::time(nullptr));
  team_model["owned_by"] = "superroc";  // Super Roc
  if (backend.max_context() > 0)
    team_model["context_length"] =
        static_cast<std::size_t>(backend.max_context());
  json::Value modalities = json::Value::array();
  modalities.push_back("text");
  if (backend.supports_images())
    modalities.push_back("image");
  if (backend.supports_audio_input())
    modalities.push_back("audio");
  json::Value architecture = json::Value::object();
  architecture["input_modalities"] = std::move(modalities);
  team_model["architecture"] = std::move(architecture);
  return team_model;
}

ServerEnvironment CollectServerEnvironment() noexcept {
  ServerEnvironment env;
  try {
    // One properties file per KFD topology node; cwsr_ok conjoins the GPU
    // nodes. Nothing here throws: every unreadable source keeps its default.
    std::size_t gpu_nodes = 0;
    bool all_ok = true;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(
             "/sys/class/kfd/kfd/topology/nodes", ec)) {
      if (ec) {
        break;
      }
      std::ifstream file(entry.path() / "properties");
      if (!file.is_open()) {
        continue;
      }
      const std::string contents((std::istreambuf_iterator<char>(file)),
                                 std::istreambuf_iterator<char>());
      const auto props = ParseKfdNodeProperties(contents);
      if (!IsKfdGpuNode(props)) {
        continue;
      }
      ++gpu_nodes;
      all_ok = all_ok && CheckKfdCwsrOk(props);
    }
    env.cwsr_ok = gpu_nodes > 0 && all_ok && !ec;
    struct utsname name{};
    if (::uname(&name) == 0) {
      env.kernel = name.release;
    }
    if (std::ifstream version("/opt/rocm/.info/version"); version.is_open()) {
      std::string line;
      if (std::getline(version, line)) {
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r' ||
                                 line.back() == ' ' || line.back() == '\t')) {
          line.pop_back();
        }
        if (!line.empty()) {
          env.rocm_version = line;
        }
      }
    }
    if (const char* blocking = std::getenv("HIP_LAUNCH_BLOCKING")) {
      env.hip_launch_blocking = std::string_view(blocking) == "1";
    }
#if defined(ENGINE_ENABLE_HIP)
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) == hipSuccess &&
        prop.gcnArchName[0] != '\0') {
      env.gpu_arch = prop.gcnArchName;
    }
#endif
  } catch (...) {
  }
  return env;
}

/// The /props environment object, collected once: the sysfs walk plus HIP
/// device query behind CollectServerEnvironment is per-process state, so the
/// first request pays for it and every later request reuses the result.
/// Function-local statics initialize exactly once, thread-safely.
const ServerEnvironment& CachedServerEnvironment() {
  static const ServerEnvironment cached = CollectServerEnvironment();
  return cached;
}

/// Request fields the Completions endpoint accepts, mirroring the parser
/// above (ReadCompatibilityOptions allowances plus the fields parsed after
/// it). The /props support list and the parser-acceptance test share it.
std::vector<std::string_view> CompletionsAcceptedFields() {
  // Note: stream_options is only accepted together with stream:true; the
  // parser-acceptance test probes them jointly. store and background are
  // accepted only as false or null, best_of only as 1, `n` or null.
  return {"model",
          "prompt",
          "max_tokens",
          "stream",
          "stream_interval",
          "stream_options",
          "echo",
          "store",
          "background",
          "n",
          "best_of",
          "ignore_eos",
          "return_progress",
          "cache_prompt",
          "stop",
          "logprobs",
          "temperature",
          "top_k",
          "top_p",
          "min_p",
          "min_keep",
          "seed",
          "repeat_penalty",
          "repeat_last_n",
          "frequency_penalty",
          "presence_penalty",
          "logit_bias"};
}

namespace {

// ---------------------------------------------------------------------------
// Socket I/O helpers
// ---------------------------------------------------------------------------

// Header/body reads are bounded by an absolute deadline.
bool ReadUntil(std::string& out, int fd, std::string_view delim,
               std::chrono::steady_clock::time_point deadline,
               std::size_t max_bytes) {
  char buf[4096];
  while (out.find(delim) == std::string::npos) {
    const auto remaining_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now())
            .count();
    if (remaining_ms <= 0)
      return false;
    pollfd descriptor{.fd = fd, .events = POLLIN, .revents = 0};
    int timeout_ms = remaining_ms > std::numeric_limits<int>::max()
                         ? std::numeric_limits<int>::max()
                         : static_cast<int>(remaining_ms);
    for (;;) {
      const int ready = ::poll(&descriptor, 1, timeout_ms);
      if (ready == 0)
        return false;
      if (ready < 0) {
        if (errno == EINTR)
          continue;
        return false;
      }
      break;
    }
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n <= 0)
      return false;
    out.append(buf, static_cast<std::size_t>(n));
    if (out.find(delim) == std::string::npos && out.size() > max_bytes)
      return false;
  }
  return true;
}

// Reads the rest of a body of `size` bytes behind what `body` holds already.
// The client has until `grace_ends` plus the time that the bytes received so
// far may take at the lowest rate: one that sends nothing gets no more time
// for having announced a large body.
bool ReadBody(std::string& body, int fd, std::size_t size,
              std::chrono::steady_clock::time_point grace_ends,
              std::size_t min_bytes_per_second) {
  body.reserve(size);
  char buf[4096];
  while (body.size() < size) {
    const auto deadline =
        grace_ends + std::chrono::milliseconds(
                         body.size() * 1000 /
                         std::max<std::size_t>(1, min_bytes_per_second));
    const auto remaining_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now())
            .count();
    if (remaining_ms <= 0)
      return false;
    pollfd descriptor{.fd = fd, .events = POLLIN, .revents = 0};
    int timeout_ms = remaining_ms > std::numeric_limits<int>::max()
                         ? std::numeric_limits<int>::max()
                         : static_cast<int>(remaining_ms);
    for (;;) {
      const int ready = ::poll(&descriptor, 1, timeout_ms);
      if (ready == 0)
        return false;
      if (ready < 0) {
        if (errno == EINTR)
          continue;
        return false;
      }
      break;
    }
    const std::size_t want = std::min(sizeof(buf), size - body.size());
    const ssize_t r = ::read(fd, buf, want);
    if (r <= 0)
      return false;
    body.append(buf, static_cast<std::size_t>(r));
  }
  return true;
}

bool SendAll(int fd, std::string_view data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, flags);
    if (n <= 0)
      return false;
    sent += static_cast<std::size_t>(n);
  }
  return true;
}

// An early error answer (a refused body, a refused connection) is written
// while request bytes are still unread. Closing such a socket makes the
// kernel reset it, and the reset discards the reply the client has not read
// yet, so a size problem is indistinguishable from a crash. Shut the write
// side down and drain what arrives, bounded, so the answer reaches its
// reader before the socket is closed. A client on a slow link reads the answer
// only when its whole body is out: the wait goes on while bytes arrive, up to
// `longest`, and ends half a second after the last one.
void DrainRequestBytes(int fd, std::chrono::milliseconds longest) {
  (void)::shutdown(fd, SHUT_WR);
  constexpr std::chrono::milliseconds kQuiet{500};
  std::array<char, 65536> sink;
  const auto last = std::chrono::steady_clock::now() + longest;
  auto deadline = std::min(last, std::chrono::steady_clock::now() + kQuiet);
  while (std::chrono::steady_clock::now() < deadline) {
    pollfd descriptor{.fd = fd, .events = POLLIN, .revents = 0};
    const int ready = ::poll(&descriptor, 1, 50);
    if (ready < 0) {
      if (errno == EINTR)
        continue;
      break;
    }
    if (ready == 0)
      continue;
    if ((descriptor.revents & (POLLERR | POLLNVAL)) != 0)
      break;
    const auto received = ::recv(fd, sink.data(), sink.size(), MSG_DONTWAIT);
    if (received == 0)
      break;  // The peer stopped sending; nothing more will queue.
    if (received > 0)
      deadline = std::min(last, std::chrono::steady_clock::now() + kQuiet);
    if (received < 0) {
      // An empty queue is not an end: a writing client refills it.
      if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)
        continue;
      break;
    }
  }
}

bool SendChunk(int fd, std::string_view data, std::string_view prefix = {}) {
  if (data.empty())
    return prefix.empty() || SendAll(fd, prefix);
  char header[2 * sizeof(std::size_t) + 2];
  const auto length =
      std::to_chars(header, header + sizeof(header) - 2, data.size(), 16);
  *length.ptr = '\r';
  *(length.ptr + 1) = '\n';
  // Deferred headers and the first event travel in one sendmsg, avoiding a
  // separate small packet before the client can start parsing the stream.
  const std::size_t header_len =
      static_cast<std::size_t>(length.ptr + 2 - header);
  static constexpr char kCrlf[] = "\r\n";
  struct iovec iov[4];
  std::size_t niov = 0;
  if (!prefix.empty()) {
    iov[niov].iov_base = const_cast<char*>(prefix.data());
    iov[niov].iov_len = prefix.size();
    ++niov;
  }
  iov[niov].iov_base = header;
  iov[niov].iov_len = header_len;
  ++niov;
  iov[niov].iov_base = const_cast<char*>(data.data());
  iov[niov].iov_len = data.size();
  ++niov;
  iov[niov].iov_base = const_cast<char*>(kCrlf);
  iov[niov].iov_len = 2;
  ++niov;
  std::size_t idx = 0;
  while (idx < niov) {
    struct msghdr msg{};
    msg.msg_iov = &iov[idx];
    msg.msg_iovlen = niov - idx;
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    ssize_t n;
    do {
      n = ::sendmsg(fd, &msg, flags);
    } while (n < 0 && errno == EINTR);
    if (n <= 0)
      return false;
    std::size_t left = static_cast<std::size_t>(n);
    while (left > 0 && idx < niov) {
      if (left >= iov[idx].iov_len) {
        left -= iov[idx].iov_len;
        ++idx;
      } else {
        iov[idx].iov_base = static_cast<char*>(iov[idx].iov_base) + left;
        iov[idx].iov_len -= left;
        left = 0;
      }
    }
  }
  return true;
}

bool IsPeerDisconnected(int fd) noexcept {
  pollfd descriptor{
      .fd = fd,
      .events = POLLIN | POLLERR | POLLHUP,
      .revents = 0,
  };
#ifdef POLLRDHUP
  descriptor.events |= POLLRDHUP;
#endif
  const int ready = ::poll(&descriptor, 1, 0);
  if (ready <= 0)
    return false;
  if ((descriptor.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0)
    return true;
#ifdef POLLRDHUP
  if ((descriptor.revents & POLLRDHUP) != 0)
    return true;
#endif
  if ((descriptor.revents & POLLIN) == 0)
    return false;
  char byte;
  const auto count = ::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
  return count == 0 || (count < 0 && errno != EAGAIN && errno != EWOULDBLOCK &&
                        errno != EINTR);
}

// ---------------------------------------------------------------------------
// Request / response helpers
// ---------------------------------------------------------------------------

std::string ToLower(std::string_view s) {
  std::string out(s);
  for (auto& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string UrlDecode(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '+') {
      out += ' ';
    } else if (c == '%' && i + 2 < s.size()) {
      auto hexval = [](char h) {
        if (h >= '0' && h <= '9')
          return h - '0';
        if (h >= 'a' && h <= 'f')
          return h - 'a' + 10;
        if (h >= 'A' && h <= 'F')
          return h - 'A' + 10;
        return -1;
      };
      const int high = hexval(s[i + 1]);
      const int low = hexval(s[i + 2]);
      if (high >= 0 && low >= 0) {
        out += static_cast<char>((high << 4) | low);
        i += 2;
      } else {
        out += c;
      }
    } else {
      out += c;
    }
  }
  return out;
}

std::optional<std::size_t> ParseContentLength(const HttpRequest& request) {
  std::optional<std::size_t> length;
  for (const auto& [name, value] : request.headers) {
    const auto lowered = ToLower(name);
    // Chunked transfer is not implemented. Never interpret its encoded bytes
    // as an empty or partial inference request.
    if (lowered == "transfer-encoding") {
      return std::nullopt;
    }
    if (lowered != "content-length") {
      continue;
    }
    std::size_t parsed = 0;
    const auto [end, error] =
        std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size() ||
        (length.has_value() && *length != parsed)) {
      return std::nullopt;
    }
    length = parsed;
  }
  return length.value_or(0);
}

// Constant-time digest comparison.
static bool ConstantTimeEquals(std::string_view a, std::string_view b) {
  if (a.size() != b.size())
    return false;
  unsigned char diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  }
  return diff == 0;
}
/// RFC 9110 10.1.1: a client that sends "Expect: 100-continue" (curl does for
/// bodies over 1 MiB) waits for an interim 100 response before the body.
bool ExpectsContinue(const HttpRequest& request) {
  return std::ranges::any_of(request.headers, [](const auto& header) {
    return ToLower(header.first) == "expect" &&
           ToLower(header.second) == "100-continue";
  });
}

std::string CredentialHash(std::string_view value) {
  return crypto::Sha256Hex(std::span(
      reinterpret_cast<const std::uint8_t*>(value.data()), value.size()));
}

bool IsHealthRoute(const HttpRequest& request) {
  return request.method == "GET" &&
         (request.path == "/health" || request.path == "/v1/health" ||
          request.path == "/healthz");
}

bool IsReadyRoute(const HttpRequest& request) {
  return request.method == "GET" &&
         (request.path == "/ready" || request.path == "/v1/ready" ||
          request.path == "/readyz");
}

/// Names of headers with commas between them, short enough to send back.
bool IsHeaderNameList(std::string_view value) {
  return !value.empty() && value.size() <= 4096 &&
         std::ranges::all_of(value, [](unsigned char c) {
           return std::isalnum(c) != 0 || c == '-' || c == '_' || c == ',' ||
                  c == ' ';
         });
}

/// Whether the client's whole head has arrived and asks how the server is.
/// Looks at the bytes without taking them.
bool AsksForStatus(int fd, std::chrono::milliseconds longest) {
  pollfd readable{.fd = fd, .events = POLLIN, .revents = 0};
  if (::poll(&readable, 1, static_cast<int>(longest.count())) <= 0)
    return false;
  std::array<char, 4096> bytes{};
  const auto count =
      ::recv(fd, bytes.data(), bytes.size(), MSG_PEEK | MSG_DONTWAIT);
  if (count <= 0)
    return false;
  const std::string_view head(bytes.data(), static_cast<std::size_t>(count));
  const auto path_end = head.find_first_of(" ?\r\n", 4);
  if (!head.starts_with("GET ") || path_end == std::string_view::npos ||
      head.find("\r\n\r\n") == std::string_view::npos)
    return false;
  const HttpRequest request{.method = "GET",
                            .path = std::string(head.substr(4, path_end - 4))};
  return IsHealthRoute(request) || IsReadyRoute(request) ||
         request.path == "/metrics";
}

/// The requests that handle_request answers before it asks for the key.
bool AnswersWithoutKey(const HttpRequest& request) {
  return request.method == "OPTIONS" || IsHealthRoute(request) ||
         IsReadyRoute(request) ||
         (request.method == "GET" && request.path == "/");
}

bool IsAuthorized(const HttpRequest& request, const std::string& key_hash) {
  if (key_hash.empty()) {
    return true;
  }
  std::string_view authorization;
  std::string_view api_key;
  bool authorization_found = false;
  bool api_key_found = false;
  for (const auto& [name, value] : request.headers) {
    const std::string lowered = ToLower(name);
    if (lowered == "authorization") {
      if (authorization_found) {
        return false;
      }
      authorization_found = true;
      authorization = value;
    } else if (lowered == "x-api-key") {
      if (api_key_found) {
        return false;
      }
      api_key_found = true;
      api_key = value;
    }
  }
  // Either credential authorizes when both headers are present: compare
  // each candidate's digest against the configured digest in constant time.
  if (authorization_found) {
    std::string_view credential = authorization;
    const auto space = credential.find(' ');
    if (space != std::string_view::npos &&
        ToLower(credential.substr(0, space)) == "bearer") {
      credential.remove_prefix(space + 1);
      while (credential.starts_with(' ')) {
        credential.remove_prefix(1);
      }
      if (ConstantTimeEquals(CredentialHash(credential), key_hash)) {
        return true;
      }
    }
  }
  if (api_key_found) {
    return ConstantTimeEquals(CredentialHash(api_key), key_hash);
  }
  return false;
}

bool HasHeader(const HttpResponse& response, std::string_view name) {
  const std::string lowered = ToLower(name);
  return std::ranges::any_of(response.headers, [&](const auto& header) {
    return ToLower(header.first) == lowered;
  });
}

// Text generation routes, whose bodies and replies `--trace` records. Media
// routes carry audio, image and video payloads the trace does not explain.
bool IsTracedRoute(const HttpRequest& req) {
  return req.method == "POST" &&
         (req.path == "/v1/completions" || req.path == "/v1/chat/completions" ||
          req.path == "/v1/responses" || req.path == "/v1/messages" ||
          req.path == "/v1/subagents" || req.path == "/v1/orchestrations" ||
          req.path == "/completion");
}

// The Messages routes answer Anthropic-shaped errors, including
// generation failures and device loss (the dispatcher below otherwise
// replies with the OpenAI shape Anthropic clients do not parse).
bool IsAnthropicApiPath(std::string_view path) {
  return path == "/v1/messages" || path == "/v1/messages/count_tokens";
}

void TraceRequest(const HttpRequest& req) {
  auto record = Trace::Record("request", req.request_id);
  record["method"] = req.method;
  record["path"] = req.path;
  record["body"] = Trace::Text(req.body);
  Trace::Write(record);
}

void TraceResponse(std::string_view request_id, int status,
                   std::string_view outcome, bool stream,
                   std::string_view body) {
  auto record = Trace::Record("response", request_id);
  record["status"] = status;
  record["outcome"] = std::string(outcome);
  record["stream"] = stream;
  record["body"] = Trace::Text(body);
  Trace::Write(record);
}

bool IsEventStream(const HttpResponse& response) {
  return std::ranges::any_of(response.headers, [](const auto& header) {
    return ToLower(header.first) == "content-type" &&
           ToLower(header.second).starts_with("text/event-stream");
  });
}

std::string BuildResponseHead(const HttpResponse& resp,
                              std::optional<std::size_t> content_length,
                              std::string_view cors_origin) {
  std::string out;
  out.reserve(256);
  out += "HTTP/1.1 ";
  out += std::to_string(resp.status);
  out += ' ';
  out += resp.reason;
  out += "\r\n";
  if (resp.status != 101 && !HasHeader(resp, "content-type")) {
    out += "Content-Type: application/json\r\n";
  }
  if (content_length.has_value()) {
    out += "Content-Length: " + std::to_string(*content_length) + "\r\n";
  }
  if (!cors_origin.empty()) {
    out += "Access-Control-Allow-Origin: ";
    out += cors_origin;
    out += "\r\n";
    out += "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n";
    if (!HasHeader(resp, "access-control-allow-headers"))
      out +=
          "Access-Control-Allow-Headers: Content-Type, Authorization, "
          "Range\r\n";
    if (cors_origin != "*")
      out += "Vary: Origin\r\n";
  }
  for (const auto& [name, value] : resp.headers) {
    out += name;
    out += ": ";
    out += value;
    out += "\r\n";
  }
  if (!HasHeader(resp, "connection"))
    out += "Connection: close\r\n";
  out += "\r\n";
  return out;
}

std::string BuildResponse(const HttpResponse& resp,
                          std::string_view cors_origin) {
  std::string out = BuildResponseHead(resp, resp.body.size(), cors_origin);
  out += resp.body;
  return out;
}

// ---------------------------------------------------------------------------
// Response constructors
// ---------------------------------------------------------------------------

long long Now() {
  return static_cast<long long>(std::time(nullptr));
}

std::string RandomId() {
  static constexpr char kChars[] = "abcdefghijklmnopqrstuvwxyz0123456789";
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<std::size_t> dist(0, 35);
  std::string out;
  out.reserve(12);
  for (int i = 0; i < 12; ++i) {
    out += kChars[dist(gen)];
  }
  return out;
}

HttpResponse Ok(const json::Value& v) {
  return {.status = 200, .reason = "OK", .body = v.dump()};
}

json::Value UsageJson(const TextGenerationBackend::Result& result) {
  json::Value usage = json::Value::object();
  usage["prompt_tokens"] = result.prompt_tokens;
  usage["completion_tokens"] = result.completion_tokens;
  usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
  json::Value prompt_details = json::Value::object();
  prompt_details["cached_tokens"] = result.cached_prompt_tokens;
  usage["prompt_tokens_details"] = std::move(prompt_details);

  const double prompt_per_second = PrefillTokensPerSecond(result);

  usage["cached_tokens"] = result.cached_prompt_tokens;
  usage["prompt_tokens_per_second"] = prompt_per_second;
  usage["completion_tokens_per_second"] = DecodeTokensPerSecond(result);
  usage["draft_tokens"] = result.draft_tokens;
  usage["draft_tokens_accepted"] = result.draft_accepted_tokens;
  return usage;
}

HttpResponse WithTiming(HttpResponse response,
                        const TextGenerationBackend::Result& result) {
  RecordServerMetrics(result);

  std::ostringstream value;
  value << std::fixed << std::setprecision(3) << "ttft;dur=" << result.ttft_ms
        << ", inter_token;dur=" << result.mean_inter_token_ms
        << ", max_inter_token;dur=" << result.max_inter_token_ms;
  response.headers.emplace_back("Server-Timing", value.str());

  response.log_details = GenerationLogDetails(result);
  return response;
}

HttpResponse Err(int status, const char* reason, const char* message,
                 const char* type, const char* code) {
  json::Value e = json::Value::object();
  json::Value obj = json::Value::object();
  obj["message"] = message;
  obj["type"] = type;
  obj["code"] = code;
  e["error"] = std::move(obj);
  return {.status = status, .reason = reason, .body = e.dump()};
}

// Anthropic errors use {"type":"error","error":{"type":...,"message":...}};
// `code`, when set, keeps the machine-readable reason the OpenAI routes give.
HttpResponse AnthropicErr(int status, const std::string& reason,
                          std::string message, std::string type,
                          std::string code = {}) {
  json::Value body = json::Value::object();
  json::Value error = json::Value::object();
  error["type"] = std::move(type);
  error["message"] = std::move(message);
  if (!code.empty())
    error["code"] = std::move(code);
  body["type"] = "error";
  body["error"] = std::move(error);
  return {.status = status, .reason = reason, .body = body.dump()};
}

// Validation for the Messages routes is shared with the OpenAI-compatible
// routes, so its failures arrive in the {"error":...} shape. Translate them
// at the Anthropic boundary.
HttpResponse ToAnthropicError(HttpResponse response) {
  try {
    const json::Value parsed = json::parse(response.body);
    const json::Value* error = parsed.find("error");
    if (error == nullptr || !error->is_object())
      return response;
    return AnthropicErr(response.status, response.reason,
                        error->member_str("message", ""),
                        error->member_str("type", "invalid_request_error"),
                        error->member_str("code", ""));
  } catch (...) {
    return response;
  }
}

// Health, readiness and generation share one body once the device is lost:
// `status` matches the health/readiness shape and `error` the API error shape.
HttpResponse DeviceLost() {
  json::Value error = json::Value::object();
  error["message"] = kDeviceLostMessage;
  error["type"] = "server_error";
  error["code"] = "device_lost";
  json::Value body = json::Value::object();
  body["status"] = "device_lost";
  body["error"] = std::move(error);
  return {.status = 503, .reason = "Service Unavailable", .body = body.dump()};
}

HttpResponse NotImplemented(const HttpRequest&, TextGenerationBackend&) {
  return Err(501, "Not Implemented",
             "endpoint not implemented on this text model", "server_error",
             "not_implemented");
}

// Parse a role string into a ChatRole.
tokenization::ChatRole RoleFrom(const std::string& r) {
  if (r == "system")
    return tokenization::ChatRole::kSystem;
  if (r == "developer")
    return tokenization::ChatRole::kDeveloper;
  if (r == "assistant")
    return tokenization::ChatRole::kAssistant;
  if (r == "tool")
    return tokenization::ChatRole::kTool;
  return tokenization::ChatRole::kUser;
}

/// The tool that a `tool_addition` or `tool_removal` block names, or that it
/// defines; empty for a block of another shape.
std::string ChangedTool(const json::Value& part) {
  if (!part.is_object())
    return {};
  const auto* tool = part.find("tool");
  if (tool == nullptr || !tool->is_object())
    return part.member_str("name");
  const auto* definition = tool->find("definition");
  auto name = definition != nullptr && definition->is_object()
                  ? definition->member_str("name")
                  : tool->member_str("name");
  return name.empty() ? tool->member_str("server_name") : name;
}

/// Clients whose list of tools changes in the middle of a conversation say so
/// in a system message. The model reads each change as a line of its own.
bool ReadToolChange(const json::Value& part, std::string* out) {
  const auto type = part.is_object() ? part.member_str("type") : std::string();
  if (type != "tool_addition" && type != "tool_removal")
    return false;
  const auto name = ChangedTool(part);
  if (name.empty())
    return true;
  if (!out->empty() && out->back() != '\n')
    *out += '\n';
  *out += type == "tool_addition"
              ? "The tool " + name + " is available from now on."
              : "The tool " + name + " is no longer available.";
  return true;
}

// Messages replays assistant reasoning as thinking blocks. Restore it as the
// turn's thought so the prompt reproduces the generated tokens.
bool ReadTextContent(const json::Value* content, std::string* out,
                     std::string* thought = nullptr,
                     tokenization::ChatMessage* image_message = nullptr,
                     core::ImageReadBudget* image_budget = nullptr,
                     std::string* error = nullptr, bool tool_changes = false) {
  if (content == nullptr)
    return false;
  if (content->is_string()) {
    *out = content->get_str();
  } else if (content->is_array()) {
    bool changed = false;
    for (const auto& part : content->items()) {
      if (tool_changes && ReadToolChange(part, out)) {
        changed = true;
        continue;
      }
      if (thought != nullptr && part.is_object() &&
          part.member_str("type") == "thinking") {
        const auto* thinking = part.find("thinking");
        if (thinking == nullptr || !thinking->is_string())
          return false;
        *thought += thinking->str();
        continue;
      }
      // A thought that only its own service can read is left out.
      if (thought != nullptr && part.is_object() &&
          part.member_str("type") == "redacted_thinking")
        continue;
      // Messages images ride along with the text of a user turn; `out` is
      // that message's content, so the image lands at its current end.
      if (image_message != nullptr && part.is_object() &&
          part.member_str("type") == "image") {
        std::string ignored;
        if (!ParseAnthropicImage(part, image_message, *image_budget,
                                 error != nullptr ? error : &ignored))
          return false;
        continue;
      }
      if (image_message != nullptr && part.is_object() &&
          (part.member_str("type") == "document" ||
           part.member_str("type") == "search_result")) {
        std::string ignored;
        if (!ParseAnthropicSource(part, image_message, *image_budget,
                                  error != nullptr ? error : &ignored))
          return false;
        continue;
      }
      const auto* text = part.find("text");
      const auto type = part.member_str("type");
      if (!part.is_object() || text == nullptr || !text->is_string() ||
          (type != "text" && type != "input_text" && type != "output_text")) {
        if (error != nullptr && !type.empty() && type != "text")
          *error = "a '" + type + "' block is not supported in this turn";
        return false;
      }
      if (std::exchange(changed, false) && !out->empty())
        *out += '\n';
      *out += text->str();
    }
  } else {
    return false;
  }
  return true;
}

bool ReadTextMessages(const json::Value* input,
                      std::vector<tokenization::ChatMessage>* messages,
                      const TextGenerationBackend& backend,
                      bool responses = false,
                      std::string* parse_error = nullptr) {
  core::ImageReadBudget image_budget;
  image_budget.accepts_images = backend.supports_images();
  image_budget.accepts_audio = backend.supports_audio_input();
  image_budget.join_parts_with_newlines = backend.joins_chat_parts();
  if (input == nullptr || !input->is_array() || input->empty())
    return false;
  // Responses replays one assistant turn as several reasoning, message and
  // function_call items. A system/developer item between them would split
  // that turn, so it waits until the next item that starts a new message.
  std::vector<tokenization::ChatMessage> deferred;
  const auto push = [&](tokenization::ChatMessage message) {
    for (auto& system : deferred)
      messages->push_back(std::move(system));
    deferred.clear();
    messages->push_back(std::move(message));
  };
  for (const auto& item : input->items()) {
    if (!responses && item.is_object() && item.find("content") &&
        item.find("content")->is_array() &&
        std::ranges::any_of(item.find("content")->items(),
                            [](const auto& part) {
                              return part.is_object() &&
                                     (part.member_str("type") == "tool_use" ||
                                      part.member_str("type") == "tool_result");
                            })) {
      std::string error;
      if (!ParseAnthropicToolMessage(item, messages, image_budget, &error)) {
        if (parse_error && !error.empty())
          *parse_error = std::move(error);
        return false;
      }
      continue;
    }
    if (responses && (item.member_str("type") == "function_call" ||
                      item.member_str("type") == "function_call_output" ||
                      item.member_str("type") == "custom_tool_call" ||
                      item.member_str("type") == "custom_tool_call_output")) {
      tokenization::ChatMessage message;
      std::string error;
      if (!ParseOpenAiResponseMessage(item, &message, image_budget, &error)) {
        if (parse_error && !error.empty())
          *parse_error = std::move(error);
        return false;
      }
      // A call after a finished text reply and a system item belongs to the
      // reply that followed the system item. Joining it to the earlier reply
      // would move the system item behind the call, away from the place it
      // had in the request that produced the call.
      const bool next_reply = !deferred.empty() && !messages->empty() &&
                              !messages->back().content.empty() &&
                              messages->back().tool_calls.empty();
      if (message.role == tokenization::ChatRole::kAssistant &&
          !messages->empty() && !next_reply &&
          messages->back().role == tokenization::ChatRole::kAssistant) {
        auto& calls = messages->back().tool_calls;
        calls.insert(calls.end(), message.tool_calls.begin(),
                     message.tool_calls.end());
      } else {
        push(std::move(message));
      }
      continue;
    }
    if (responses && item.member_str("type") == "reasoning") {
      // Clients send these items back as they got them, also from another
      // provider: a missing, null or empty summary, a null or empty content,
      // or an encrypted_content only that provider can read. None of it is a
      // reason to refuse the conversation. The full text (reasoning_text)
      // goes before its summary; an item without readable text is left out.
      tokenization::ChatMessage reasoning;
      reasoning.role = tokenization::ChatRole::kAssistant;
      for (const auto& [field, kind] : {std::pair{"content", "reasoning_text"},
                                        std::pair{"summary", "summary_text"}}) {
        const auto* parts = item.find(field);
        if (parts == nullptr || parts->is_null()) {
          continue;
        }
        if (!parts->is_array()) {
          return false;
        }
        for (const auto& part : parts->items()) {
          const auto* text = part.find("text");
          if (part.member_str("type") != kind || text == nullptr ||
              !text->is_string())
            return false;
          reasoning.thought += text->str();
        }
        if (!reasoning.thought.empty()) {
          break;
        }
      }
      if (!reasoning.thought.empty()) {
        push(std::move(reasoning));
      }
      continue;
    }
    // Clients add item types faster than servers learn them. One that holds no
    // turn of the conversation is left out with one line in the log. An
    // item_reference stands for a turn this server does not have: refused.
    if (responses && item.is_object()) {
      const auto type = item.member_str("type");
      if (type == "additional_tools") {
        continue;  // AddToolsFromInput has moved them to the tools
      }
      if (!type.empty() && type != "message" && type != "item_reference" &&
          item.member_str("role").empty()) {
        std::fprintf(stderr,
                     "[responses] input item of type '%.60s' left out: this "
                     "server does not know it\n",
                     type.c_str());
        continue;
      }
    }
    const auto role = item.member_str("role");
    if (!item.is_object() ||
        (role != "user" && role != "assistant" && role != "system" &&
         role != "developer") ||
        item.member_str("type", "message") != "message" ||
        item.contains("tool_calls")) {
      return false;
    }
    tokenization::ChatMessage message;
    message.role = RoleFrom(role);
    if (responses) {
      std::string error;
      if (!ParseOpenAiResponseMessage(item, &message, image_budget, &error)) {
        if (parse_error && !error.empty())
          *parse_error = std::move(error);
        return false;
      }
    } else {
      std::string error;
      if (!ReadTextContent(item.find("content"), &message.content,
                           message.role == tokenization::ChatRole::kAssistant
                               ? &message.thought
                               : nullptr,
                           message.role == tokenization::ChatRole::kUser
                               ? &message
                               : nullptr,
                           &image_budget, &error,
                           message.role == tokenization::ChatRole::kSystem)) {
        if (parse_error && !error.empty())
          *parse_error = std::move(error);
        return false;
      }
    }
    if (responses &&
        (message.role == tokenization::ChatRole::kSystem ||
         message.role == tokenization::ChatRole::kDeveloper) &&
        !messages->empty() &&
        messages->back().role == tokenization::ChatRole::kAssistant) {
      deferred.push_back(std::move(message));
      continue;
    }
    if (responses && message.role == tokenization::ChatRole::kAssistant &&
        !messages->empty() &&
        messages->back().role == tokenization::ChatRole::kAssistant &&
        messages->back().content.empty() && !messages->back().thought.empty()) {
      messages->back().content = std::move(message.content);
    } else {
      push(std::move(message));
    }
  }
  for (auto& system : deferred)
    messages->push_back(std::move(system));
  tokenization::OrderToolResults(messages);
  return !messages->empty();
}

// Codex can announce tools in an input item ({"type":"additional_tools",
// "tools":[...]}) instead of the request's own list. They are the same tools.
void AddToolsFromInput(json::Value* body) {
  const auto* input = body->find("input");
  if (input == nullptr || !input->is_array()) {
    return;
  }
  auto tools = json::Value::array();
  if (const auto* own = body->find("tools"); own && own->is_array()) {
    tools = *own;
  }
  const std::size_t before = tools.size();
  for (const auto& item : input->items()) {
    if (!item.is_object() || item.member_str("type") != "additional_tools") {
      continue;
    }
    if (const auto* more = item.find("tools"); more && more->is_array()) {
      for (const auto& tool : more->items()) {
        tools.push_back(tool);
      }
    }
  }
  if (tools.size() != before) {
    (*body)["tools"] = std::move(tools);
  }
}

// A tool that a `tool_addition` block defines is not in the request's list. It
// joins the list: models call the tools that their prompt declares, and not all
// of them call one that they read about further down. The last definition of a
// name counts. Null when the messages define none.
std::optional<json::Value> ToolsWithAdditions(const json::Value& body) {
  const auto* messages = body.find("messages");
  if (messages == nullptr || !messages->is_array())
    return std::nullopt;
  std::vector<const json::Value*> added;
  for (const auto& message : messages->items()) {
    const auto* content =
        message.is_object() && message.member_str("role") == "system"
            ? message.find("content")
            : nullptr;
    if (content == nullptr || !content->is_array())
      continue;
    for (const auto& part : content->items()) {
      const auto* tool =
          part.is_object() && part.member_str("type") == "tool_addition"
              ? part.find("tool")
              : nullptr;
      const auto* definition = tool != nullptr && tool->is_object()
                                   ? tool->find("definition")
                                   : nullptr;
      // Tools that a service runs itself are none of this server's.
      if (definition != nullptr && definition->is_object() &&
          definition->contains("input_schema") &&
          !definition->member_str("name").empty())
        added.push_back(definition);
    }
  }
  if (added.empty())
    return std::nullopt;
  const auto name = [](const json::Value& tool) {
    return tool.is_object() ? tool.member_str("name") : std::string();
  };
  // A definition that says nothing new leaves the prompt as it was.
  if (const auto* own = body.find("tools"); own != nullptr && own->is_array())
    std::erase_if(added, [&](const auto* tool) {
      return std::ranges::any_of(own->items(), [&](const auto& other) {
        return name(other) == name(*tool) && other.dump() == tool->dump();
      });
    });
  if (added.empty())
    return std::nullopt;
  auto tools = json::Value::array();
  const auto replaced = [&](const json::Value& tool) {
    return std::ranges::any_of(
        added, [&](const auto* other) { return name(*other) == name(tool); });
  };
  if (const auto* own = body.find("tools"); own != nullptr && own->is_array())
    for (const auto& tool : own->items())
      if (!replaced(tool))
        tools.push_back(tool);
  for (std::size_t i = 0; i < added.size(); ++i)
    if (std::none_of(
            added.begin() + static_cast<std::ptrdiff_t>(i) + 1, added.end(),
            [&](const auto* later) { return name(*later) == name(*added[i]); }))
      tools.push_back(*added[i]);
  return tools;
}

HttpResponse InvalidCompatibilityRequest(std::string_view message) {
  return Err(400, "Bad Request", std::string(message).c_str(),
             "invalid_request_error", "invalid_request");
}

// Per-endpoint allowances for the shared compatibility validator. Every field
// left false rejects its request field on that endpoint.
struct CompatibilityAllowances {
  /// Request field carrying stop sequences, empty when the endpoint has none.
  std::string_view stop_field;
  bool stream{false};
  bool stream_options{false};
  bool ignore_eos{false};
  bool response_controls{false};
  /// The thinking settings; ParseReasoningControls reads them.
  bool reasoning{false};
  bool output_config{false};
  /// Messages tools and tool_choice; Responses uses response_controls.
  bool tools{false};
  /// Integer `logprobs` (the Completions dialect); chat parses its own.
  bool logprobs{false};
  /// `echo`, `n` and `best_of`, and with `echo` a token limit of 0.
  bool sets{false};
};

// Validate the text subset before dispatch so a client never gets an answer
// to a different request. Responses also supports streamed output.
std::optional<HttpResponse> ReadCompatibilityOptions(
    const json::Value& body, TextGenerationBackend& backend,
    std::string_view token_field, std::size_t* max_tokens,
    sampling::SamplingConfig* sampling_config, std::optional<bool> thinking,
    const CompatibilityAllowances& allowances = {}) {
  if (!body.is_object())
    return InvalidCompatibilityRequest("request body must be an object");
  if (const auto* model = body.find("model"); model != nullptr) {
    if (!model->is_string())
      return InvalidCompatibilityRequest("'model' must be a string");
    if (!AcceptAnyModelName() && model->str() != backend.model_id())
      return Err(404, "Not Found", "requested model is not loaded",
                 "invalid_request_error", "model_not_found");
  }
  for (const std::string field : {"stream", "echo", "store", "background"}) {
    const auto* value = body.find(field);
    // Clients that serialize unset options send null; it means absent.
    if (value == nullptr || value->is_null())
      continue;
    if (field == "stream" && allowances.stream) {
      // As on Chat Completions, null leaves streaming off.
      if (!value->is_null() && !value->is_bool())
        return InvalidCompatibilityRequest("'stream' must be a boolean");
      continue;
    }
    if (field == "echo" && allowances.sets) {
      if (!value->is_bool())
        return InvalidCompatibilityRequest("'echo' must be a boolean");
      continue;
    }
    if (field == "store" && allowances.response_controls) {
      // True is that API's own default. No response is kept here, and the
      // reply says so with "store": false.
      if (!value->is_bool())
        return InvalidCompatibilityRequest("'store' must be a boolean");
      continue;
    }
    if (!value->is_bool() || value->as_bool())
      return InvalidCompatibilityRequest("'" + field + "' must be false");
  }
  for (const std::string field : {"n", "best_of"}) {
    if (const auto* value = body.find(field);
        value != nullptr && !value->is_null() && !allowances.sets &&
        (!value->is_number() || value->as_double() != 1.0)) {
      return InvalidCompatibilityRequest("only '" + field + "=1' is supported");
    }
  }
  // Clients that serialize unset options send null; it means absent.
  const auto given = [&](const std::string& field) {
    const auto* value = body.find(field);
    return value != nullptr && !value->is_null();
  };
  if (allowances.response_controls && given("previous_response_id"))
    return InvalidCompatibilityRequest(
        "'previous_response_id' is not supported: this server keeps no "
        "responses. Send the earlier items in 'input'");
  for (const std::string field :
       {"stream_options", "ignore_eos", "stop", "stop_sequences", "logprobs",
        "top_logprobs", "suffix", "tools", "tool_choice", "parallel_tool_calls",
        "response_format", "output_config", "text", "previous_response_id",
        "conversation", "include", "truncation", "modalities", "audio"}) {
    if (field != allowances.stop_field &&
        !(field == "stream_options" && allowances.stream_options) &&
        !(field == "ignore_eos" && allowances.ignore_eos) &&
        !(field == "output_config" && allowances.output_config) &&
        !(field == "logprobs" && allowances.logprobs) &&
        !((field == "tools" || field == "tool_choice") && allowances.tools) &&
        given(field) &&
        !(allowances.response_controls &&
          (field == "text" || field == "tools" || field == "tool_choice" ||
           field == "parallel_tool_calls" || field == "truncation" ||
           field == "stream_options" || field == "top_logprobs" ||
           // include is a standard Responses field (for example encrypted
           // reasoning); superroc keeps no server-side conversation, so its
           // values are accepted and ignored, but for the one that asks for
           // logprobs (ParseOpenAiResponseLogprobs).
           field == "include"))) {
      return InvalidCompatibilityRequest("request field '" + field +
                                         "' is not supported on this endpoint");
    }
  }
  if (!allowances.reasoning) {
    // A raw prompt has no template that a thinking setting could act on.
    for (const std::string field : {"reasoning", "reasoning_effort", "thinking",
                                    "chat_template_kwargs"}) {
      if (const auto* value = body.find(field);
          value != nullptr && !value->is_null())
        return InvalidCompatibilityRequest(
            "request field '" + field + "' is not supported on this endpoint");
    }
    // These were always let through, and clients send one set of fields to
    // every endpoint, so they get a line in the log and not an error.
    for (const std::string_view field : ReasoningFieldNames()) {
      if (const auto* value = body.find(std::string(field));
          value != nullptr && !value->is_null())
        Logger::WarnOnce("reasoning",
                         "request field '" + std::string(field) +
                             "' has no effect on a raw prompt; use a chat "
                             "endpoint to set thinking");
    }
  }
  for (const std::string field : {"max_tokens", "max_completion_tokens",
                                  "max_output_tokens", "n_predict"}) {
    if (field != token_field && given(field)) {
      return InvalidCompatibilityRequest("use '" + std::string(token_field) +
                                         "' on this endpoint");
    }
  }
  const auto defaults = backend.sampling_defaults();
  *max_tokens = defaults.max_tokens;
  const auto* echo = allowances.sets ? body.find("echo") : nullptr;
  const bool echoes = echo != nullptr && echo->is_bool() && echo->as_bool();
  if (const auto error = detail::ReadSamplingInteger(
          body, token_field, std::size_t{echoes ? 0U : 1U},
          std::size_t{std::numeric_limits<std::uint32_t>::max()}, max_tokens)) {
    return InvalidCompatibilityRequest(error->message);
  }
  if (const auto error = ParseSamplingConfig(body, defaults.Resolve(thinking),
                                             sampling_config)) {
    return Err(400, "Bad Request", error->message.c_str(),
               "invalid_request_error", error->code.c_str());
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Endpoint handlers
// ---------------------------------------------------------------------------

HttpResponse ListModels(TextGenerationBackend* backend,
                        const VideoJobService* video_jobs,
                        const TtsService* tts, const AsrService* asr,
                        const ImageService* images) {
  json::Value resp = json::Value::object();
  resp["object"] = "list";
  json::Value data = json::Value::array();
  if (backend != nullptr) {
    json::Value model = json::Value::object();
    model["id"] = backend->model_id();
    if (::superroc::npu::Requested()) {
      const auto& s = ::superroc::npu::ProcessStatus();
      json::Value info = json::Value::object();
      info["scope"] = "server_process";
      info["state"] = s.State();
      info["reason"] = s.Reason();
      info["completed_device_waits"] = s.completed_waits.load();
      model["npu_prefill"] = std::move(info);
    }
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "superroc";  // Super Roc
    if (backend->max_context() > 0)
      model["context_length"] =
          static_cast<std::size_t>(backend->max_context());
    json::Value input_modalities = json::Value::array();
    input_modalities.push_back("text");
    if (backend->supports_images())
      input_modalities.push_back("image");
    if (backend->supports_audio_input())
      input_modalities.push_back("audio");
    json::Value architecture = json::Value::object();
    architecture["input_modalities"] = std::move(input_modalities);
    if (!backend->voices().empty()) {
      auto output = json::Value::array();
      output.push_back("text");
      output.push_back("audio");
      architecture["output_modalities"] = output;
      model["output_modalities"] = std::move(output);
    }
    model["architecture"] = std::move(architecture);
    data.push_back(std::move(model));
    if (TeamModelEnabled())
      data.push_back(TeamModelEntry(*backend));
  }
  if (video_jobs != nullptr && video_jobs->ready()) {
    json::Value root_model = json::Value::object();
    root_model["id"] = "minimax-h3";
    root_model["object"] = "model";
    root_model["created"] = Now();
    root_model["owned_by"] = "operator-supplied-minimax";
    root_model["capability"] = "video";
    data.push_back(std::move(root_model));
    for (const std::string_view preset :
         {"minimax-h3-exact", "minimax-h3-fast", "minimax-h3-aggressive",
          "minimax-h3-dev", "minimax-h3-fullres"}) {
      json::Value model = json::Value::object();
      model["id"] = std::string(preset);
      model["object"] = "model";
      model["created"] = Now();
      model["owned_by"] = "operator-supplied-minimax";
      model["root"] = "minimax-h3";
      model["capability"] = "video";
      data.push_back(std::move(model));
    }
  }
  if (tts != nullptr && tts->ready() && !tts->read_aloud()) {
    json::Value model = json::Value::object();
    model["id"] = tts->model_id();
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "operator-supplied-qwen";
    model["capability"] = "audio_tts";
    data.push_back(std::move(model));
  }
  if (asr != nullptr && asr->ready()) {
    json::Value model = json::Value::object();
    model["id"] = asr->model_id();
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "operator-supplied-qwen";
    model["capability"] = "audio_asr";
    data.push_back(std::move(model));
  }
  if (images != nullptr) {
    auto model = json::Value::object();
    model["id"] = images->model_id();
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "operator-supplied-qwen";
    model["capability"] = "image";
    data.push_back(std::move(model));
  }
  resp["data"] = std::move(data);
  return Ok(resp);
}

HttpResponse OpenAiCompletions(const HttpRequest& req,
                               TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }

  std::size_t max_tokens = 0;
  sampling::SamplingConfig sampling_config;
  if (auto error = ReadCompatibilityOptions(body, b, "max_tokens", &max_tokens,
                                            &sampling_config,
                                            b.reasoning_defaults().enabled,
                                            {
                                                .stop_field = "stop",
                                                .stream = true,
                                                .stream_options = true,
                                                .ignore_eos = true,
                                                .logprobs = true,
                                                .sets = true,
                                            })) {
    return std::move(*error);
  }
  sampling_config.logprobs = false;
  sampling_config.logprobs_top_n = 0;
  if (const auto* logprobs = body.find("logprobs");
      logprobs != nullptr && !logprobs->is_null()) {
    // The Completions dialect takes an integer: how many top alternatives to
    // report per position (0 reports only the sampled token's logprob with an
    // empty top list). `top_logprobs` is a chat-only field and stays rejected
    // on this endpoint. The legacy OpenAI maximum is 5.
    if (!logprobs->is_number() || !std::isfinite(logprobs->as_double()) ||
        std::floor(logprobs->as_double()) != logprobs->as_double() ||
        logprobs->as_double() < 0.0 || logprobs->as_double() > 5.0) {
      return InvalidCompatibilityRequest(
          "'logprobs' must be an integer between 0 and 5");
    }
    const auto top_n = static_cast<std::uint32_t>(logprobs->as_double());
    sampling_config.logprobs = true;
    sampling_config.logprobs_top_n = top_n;
  }
  const auto* stream_field = body.find("stream");
  const bool stream = stream_field != nullptr && stream_field->as_bool();
  std::optional<std::size_t> stream_interval;
  if (!ReadStreamInterval(body, &stream_interval))
    return Err(400, "Bad Request", kStreamIntervalError,
               "invalid_request_error", "invalid_stream_interval");
  bool include_usage = false;
  if (const auto* options = body.find("stream_options");
      options != nullptr && !options->is_null()) {
    if (!stream || !options->is_object())
      return InvalidCompatibilityRequest(
          "'stream_options' requires streaming and must be an object");
    for (const auto& [key, value] : options->members()) {
      if (key != "include_usage" || !value.is_bool())
        return InvalidCompatibilityRequest(
            "only boolean 'stream_options.include_usage' is supported");
      include_usage = value.as_bool();
    }
  }
  bool ignore_eos = false;
  if (const auto* value = body.find("ignore_eos");
      value != nullptr && !value->is_null()) {
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'ignore_eos' must be a boolean");
    ignore_eos = value->as_bool();
  }
  bool return_progress = false;
  if (const auto* value = body.find("return_progress");
      value != nullptr && !value->is_null()) {
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'return_progress' must be a boolean");
    return_progress = value->as_bool();
  }
  bool cache_prompt = true;
  if (const auto* value = body.find("cache_prompt");
      value != nullptr && !value->is_null()) {
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'cache_prompt' must be a boolean");
    cache_prompt = value->as_bool();
  }
  std::vector<std::string> stop_sequences;
  if (const auto error = ParseStopSequences(
          body.find("stop"), StopSequenceFormat::kOpenAi, &stop_sequences))
    return InvalidCompatibilityRequest(*error);

  std::vector<RawPrompt> prompts;
  if (const auto error = ReadRawPrompts(body.find("prompt"), &prompts))
    return InvalidCompatibilityRequest(*error);
  for (const auto& prompt : prompts) {
    if (!prompt.ids && prompt.text.empty())
      return Err(400, "Bad Request", "'prompt' is required",
                 "invalid_request_error", "missing_prompt");
    if (prompt.ids && !b.detokenize(prompt.tokens))
      return InvalidCompatibilityRequest(
          "'prompt' holds a token id this model does not have");
  }
  std::size_t copies = 1;
  // Null is an option that was not set, as for the other fields.
  if (const auto* n = body.find("n"); n != nullptr && !n->is_null()) {
    if (const auto error = detail::ReadSamplingInteger(
            body, "n", std::size_t{1}, std::size_t{8}, &copies))
      return InvalidCompatibilityRequest(error->message);
  }
  if (const auto* best_of = body.find("best_of");
      best_of != nullptr && !best_of->is_null() &&
      (!best_of->is_number() ||
       (best_of->as_double() != 1.0 &&
        best_of->as_double() != static_cast<double>(copies))))
    return InvalidCompatibilityRequest(
        "'best_of' must be 1 or the same as 'n': every reply is returned");
  const auto* echo_field = body.find("echo");
  const bool echo =
      echo_field != nullptr && echo_field->is_bool() && echo_field->as_bool();
  const bool set = echo || copies > 1 || prompts.size() > 1;
  if (set && (stream || return_progress))
    return InvalidCompatibilityRequest(
        "'stream' and 'return_progress' need one prompt, 'n' 1 and no 'echo'");

  const std::string id = "cmpl-" + RandomId();
  const long long created = Now();
  const std::string model = b.model_id();
  if (set) {
    const auto* limit = body.find("max_tokens");
    auto reply = RunCompletionSet(
        b,
        {.prompts = std::move(prompts),
         .copies = copies,
         .echo = echo,
         .generate = limit == nullptr || limit->is_null() || max_tokens > 0,
         .max_tokens = max_tokens,
         .sampling = sampling_config,
         .ignore_eos = ignore_eos,
         .cache_prompt = cache_prompt,
         .client_id = req.client_id,
         .stop_sequences = stop_sequences,
         .is_cancelled = req.is_cancelled},
        [](const TextGenerationBackend::Result& run) {
          RecordServerMetrics(run);
        });
    if (reply.total.cancelled)
      return Err(499, "Client Closed Request", "request cancelled",
                 "server_error", "request_cancelled");
    json::Value resp = json::Value::object();
    resp["id"] = id;
    resp["object"] = "text_completion";
    resp["created"] = created;
    resp["model"] = model;
    resp["choices"] = std::move(reply.choices);
    resp["usage"] = UsageJson(reply.total);
    resp["timings"] = GenerationTimings(reply.total);
    auto response = Ok(resp);
    response.log_details = GenerationLogDetails(reply.total);
    return response;
  }
  const auto& prompt = prompts.front();
  auto generation =
      prompt.ids
          ? b.start_tokens(prompt.tokens, max_tokens, sampling_config,
                           req.is_cancelled, stream, ignore_eos, req.client_id,
                           stop_sequences, return_progress, cache_prompt)
          : b.start_complete(prompt.text, max_tokens, sampling_config,
                             req.is_cancelled, stream, ignore_eos,
                             req.client_id, stop_sequences, return_progress,
                             cache_prompt);
  if (stream) {
    auto stream_log = std::make_shared<HttpResponse::StreamLog>();
    // An empty-text chunk is this dialect's no-op data chunk: it parses as a
    // completion chunk that adds no text, and unlike an SSE comment it
    // survives proxies that forward only data lines during a long prefill.
    json::Value heartbeat_chunk = json::Value::object();
    heartbeat_chunk["id"] = id;
    heartbeat_chunk["object"] = "text_completion";
    heartbeat_chunk["created"] = created;
    heartbeat_chunk["model"] = model;
    json::Value heartbeat_choices = json::Value::array();
    json::Value heartbeat_choice = json::Value::object();
    heartbeat_choice["text"] = "";
    heartbeat_choice["index"] = 0;
    heartbeat_choice["logprobs"] = json::Value();
    heartbeat_choice["finish_reason"] = json::Value();
    heartbeat_choices.push_back(std::move(heartbeat_choice));
    heartbeat_chunk["choices"] = std::move(heartbeat_choices);
    const std::string heartbeat = "data: " + heartbeat_chunk.dump() + "\n\n";
    return {
        .status = 200,
        .reason = "OK",
        .body = {},
        .headers = {{"Content-Type", "text/event-stream"},
                    {"Cache-Control", "no-cache"},
                    {"X-Accel-Buffering", "no"}},
        .streaming_body =
            [generation = std::move(generation), id, created, model,
             include_usage, return_progress, sampling_config, stream_interval,
             stream_log](const HttpResponse::BodyWriter& writer) {
              const bool drains = generation->reports_drained();
              StreamBatch batch(writer, drains);
              bool started = return_progress;
              const auto write_chunk =
                  [&](std::string_view piece, std::string_view finish_reason,
                      const json::Value* usage = nullptr,
                      const json::Value* timings = nullptr,
                      const json::Value* progress = nullptr,
                      const json::Value* logprobs = nullptr) {
                    json::Value chunk = json::Value::object();
                    chunk["id"] = id;
                    chunk["object"] = "text_completion";
                    chunk["created"] = created;
                    chunk["model"] = model;
                    json::Value choices = json::Value::array();
                    if (usage == nullptr) {
                      json::Value choice = json::Value::object();
                      choice["text"] = std::string(piece);
                      choice["index"] = 0;
                      if (logprobs != nullptr) {
                        choice["logprobs"] = *logprobs;
                      } else {
                        choice["logprobs"] = json::Value();
                      }
                      choice["finish_reason"] =
                          finish_reason.empty()
                              ? json::Value()
                              : json::Value(std::string(finish_reason));
                      choices.push_back(std::move(choice));
                    }
                    chunk["choices"] = std::move(choices);
                    if (usage != nullptr)
                      chunk["usage"] = *usage;
                    if (timings != nullptr)
                      chunk["timings"] = *timings;
                    if (progress != nullptr)
                      chunk["prompt_progress"] = *progress;
                    started = true;
                    return batch.Write("data: " + chunk.dump() + "\n\n");
                  };
              core::Utf8Decoder decoder;
              bool connected = true;
              TextGenerationBackend::ProgressCallback on_progress;
              if (return_progress) {
                on_progress =
                    [&](const TextGenerationBackend::PromptProgress& value) {
                      const auto progress = PromptProgressJson(value);
                      connected =
                          write_chunk({}, {}, nullptr, nullptr, &progress) &&
                          batch.Flush();
                      return connected;
                    };
              }
              std::optional<TextGenerationBackend::TokenMeta> pending_meta;
              if (sampling_config.logprobs) {
                generation->SetTokenMetaCallback(
                    [&](const TextGenerationBackend::TokenMeta& meta) {
                      pending_meta = meta;
                      return true;
                    });
              }
              // Reports wait for text: a token whose text is still held back
              // (a possible stop sequence, an unfinished character) reports
              // with the chunk that carries it, and never if the stop
              // sequence swallows it.
              std::vector<sampling::CapturedTokenLogprobs> held_reports;
              std::size_t logprobs_offset = 0;
              const auto take_reports = [&] {
                auto logged =
                    CompletionLogprobsJson(held_reports, logprobs_offset);
                for (const auto& report : held_reports)
                  logprobs_offset += report.text.size();
                held_reports.clear();
                return logged;
              };
              // Log probabilities belong to one token each.
              StreamJoin join(
                  sampling_config.logprobs
                      ? kStreamPerToken
                      : stream_interval.value_or(DefaultStreamInterval()),
                  [&](std::string_view text, bool) {
                    return write_chunk(text, {});
                  });
              const auto end_step = [&] {
                connected = join.EndStep() && batch.Flush();
                return connected;
              };
              const auto end_token = [&] {
                connected =
                    connected && join.EndToken() && (drains || end_step());
                return connected;
              };
              generation->SetDrainedCallback(end_step);
              try {
                const auto result = generation->Wait(
                    [&](std::string_view piece) {
                      const auto text = decoder.Push(piece, false);
                      auto meta = std::move(pending_meta);
                      pending_meta.reset();
                      if (!sampling_config.logprobs) {
                        connected = join.Text(text, false);
                        return end_token();
                      }
                      if (meta.has_value())
                        held_reports.push_back(std::move(meta->logprobs));
                      if (text.empty())
                        return end_token();
                      if (held_reports.empty()) {
                        connected = write_chunk(text, {});
                        logprobs_offset += text.size();
                      } else {
                        const auto logged = take_reports();
                        connected = write_chunk(text, {}, nullptr, nullptr,
                                                nullptr, &logged);
                      }
                      return end_token();
                    },
                    on_progress,
                    [&] {
                      // Admitted or long-queued: later failures are SSE.
                      started = true;
                      connected = writer({});
                      return connected;
                    });
                stream_log->details = GenerationLogDetails(result);
                RecordServerMetrics(result);
                if (!join.Send() || !connected || result.cancelled) {
                  (void)batch.Flush();
                  return;
                }
                const auto trailing = decoder.Push({}, true);
                const auto timings = GenerationTimings(result);
                // Reports still waiting belong to the end of the text, unless
                // a stop sequence swallowed their tokens.
                std::optional<json::Value> last_reports;
                if (!held_reports.empty() && result.stop_sequence.empty())
                  last_reports = take_reports();
                if (!write_chunk(
                        trailing,
                        result.finish_reason ==
                                TextGenerationBackend::FinishReason::kLength
                            ? "length"
                            : "stop",
                        nullptr, &timings, nullptr,
                        last_reports ? &*last_reports : nullptr))
                  return;
                if (include_usage) {
                  const auto usage = UsageJson(result);
                  if (!write_chunk({}, {}, &usage))
                    return;
                }
                (void)(batch.Write("data: [DONE]\n\n") && batch.Flush());
              } catch (const TextGenerationError& error) {
                if (!started)
                  throw;
                stream_log->error_code = error.stable_code();
                json::Value detail = json::Value::object();
                detail["message"] = error.what();
                detail["type"] = "server_error";
                detail["code"] = error.stable_code();
                json::Value event = json::Value::object();
                event["error"] = std::move(detail);
                (void)(join.Send() &&
                       batch.Write("data: " + event.dump() + "\n\n") &&
                       batch.Write("data: [DONE]\n\n"));
                stream_log->error_event_sent = batch.Flush();
              } catch (const std::exception& error) {
                if (!started)
                  throw;
                // Retain the cause in logs alongside the client's stable code.
                Logger::Error("chat", error.what());
                stream_log->error_code = "generation_failed";
                json::Value detail = json::Value::object();
                detail["message"] = "generation failed";
                detail["type"] = "server_error";
                detail["code"] = "generation_failed";
                json::Value event = json::Value::object();
                event["error"] = std::move(detail);
                (void)(join.Send() &&
                       batch.Write("data: " + event.dump() + "\n\n") &&
                       batch.Write("data: [DONE]\n\n"));
                stream_log->error_event_sent = batch.Flush();
              }
            },
        .stream_log = std::move(stream_log),
        .defer_stream_headers = !return_progress,
        .sse_heartbeat_payload = heartbeat,
    };
  }

  const auto res = generation->Wait();
  // A cancelled generation stopped early, so its text is cut short. Answer
  // with an error instead of a success that looks complete.
  if (res.cancelled)
    return WithTiming(Err(499, "Client Closed Request", "request cancelled",
                          "server_error", "request_cancelled"),
                      res);

  json::Value resp = json::Value::object();
  resp["id"] = id;
  resp["object"] = "text_completion";
  resp["created"] = created;
  resp["model"] = model;
  json::Value choices = json::Value::array();
  json::Value c = json::Value::object();
  c["text"] = core::Utf8Decoder{}.Push(res.text, true);
  c["index"] = 0;
  if (sampling_config.logprobs) {
    c["logprobs"] = CompletionLogprobsJson(res.token_logprobs);
  } else {
    c["logprobs"] = json::Value();
  }
  c["finish_reason"] =
      res.finish_reason == TextGenerationBackend::FinishReason::kLength
          ? "length"
          : "stop";
  choices.push_back(std::move(c));
  resp["choices"] = std::move(choices);
  resp["usage"] = UsageJson(res);
  resp["timings"] = GenerationTimings(res);
  json::Value token_ids = json::Value::array();
  for (const auto token : res.tokens) {
    token_ids.push_back(static_cast<long long>(token));
  }
  resp["tokens"] = std::move(token_ids);
  return WithTiming(Ok(resp), res);
} catch (const std::length_error& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "invalid_prompt");
}

static std::optional<HttpResponse> ReadResponseHistory(const json::Value& body,
                                                       TextGenerationBackend& b,
                                                       ChatRequest& chat) {
  std::vector<tokenization::ChatMessage> messages;
  if (const auto* instructions = body.find("instructions");
      instructions != nullptr && !instructions->is_null()) {
    if (!instructions->is_string()) {
      return InvalidCompatibilityRequest("'instructions' must be a string");
    }
    messages.push_back(
        {tokenization::ChatRole::kSystem, instructions->str(), "", ""});
  }
  const auto* input = body.find("input");
  std::string input_error =
      "'input' must contain text, message items with text/images, reasoning "
      "items, function calls or function outputs";
  if (input != nullptr && input->is_string() && !input->str().empty()) {
    messages.push_back({tokenization::ChatRole::kUser, input->str(), "", ""});
  } else if (!ReadTextMessages(input, &messages, b, true, &input_error)) {
    return InvalidCompatibilityRequest(input_error);
  }

  chat.messages = std::move(messages);
  return std::nullopt;
}

HttpResponse OpenAiResponses(const HttpRequest& req,
                             TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }

  // Team mode (`MODEL:team`) runs the lead loop behind the same output.
  // The compatibility parser below only knows the base model, so strip
  // the suffix up front; a disabled orchestrator keeps the 404.
  const TeamModelRoute team_route = RouteTeamModel(&body, b);
  if (team_route == TeamModelRoute::kUnknown) {
    return Err(404, "Not Found", "requested model is not loaded",
               "invalid_request_error", "model_not_found");
  }
  const bool team_request = team_route == TeamModelRoute::kTeam;
  AddToolsFromInput(&body);

  ChatRequest chat;
  chat.reasoning = b.reasoning_defaults();
  const bool needs_history = chat.reasoning.think_when_stuck.has_value();
  if (needs_history) {
    if (auto error = ReadResponseHistory(body, b, chat))
      return std::move(*error);
  }
  if (auto error = ParseOpenAiResponseControls(body, &chat))
    return std::move(*error);
  std::size_t max_tokens = 0;
  sampling::SamplingConfig sampling_config;
  if (auto error = ReadCompatibilityOptions(
          body, b, "max_output_tokens", &max_tokens, &sampling_config,
          chat.reasoning.enabled,
          {.stream = true, .response_controls = true, .reasoning = true})) {
    return std::move(*error);
  }
  LeaveRoomForAnswer(max_tokens, &chat.reasoning);
  LeaveRoomForFormat(b, max_tokens, &chat);
  if (auto error =
          ParseOpenAiResponseLogprobs(body, team_request, &sampling_config))
    return std::move(*error);
  if (!needs_history) {
    if (auto error = ReadResponseHistory(body, b, chat))
      return std::move(*error);
  }
  chat.client_id = req.client_id;
  chat.team = team_request;
  if (!ReadStreamInterval(body, &chat.stream_interval))
    return Err(400, "Bad Request", kStreamIntervalError,
               "invalid_request_error", "invalid_stream_interval");
  return CreateOpenAiResponse(
      req, b, chat, max_tokens, sampling_config,
      body.find("stream") != nullptr && body.find("stream")->as_bool());
} catch (const std::length_error& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "invalid_prompt");
}

static std::optional<HttpResponse> ReadMessagesHistory(const json::Value& body,
                                                       TextGenerationBackend& b,
                                                       ChatRequest& chat) {
  std::vector<tokenization::ChatMessage> messages;
  if (const auto* system = body.find("system");
      system != nullptr && !system->is_null()) {
    std::string text;
    if (!ReadTextContent(system, &text)) {
      return InvalidCompatibilityRequest("'system' must contain only text");
    }
    messages.push_back(
        {tokenization::ChatRole::kSystem, std::move(text), "", ""});
  }
  std::string messages_error =
      "'messages' must contain text, image, document, search_result, thinking, "
      "tool_use or tool_result blocks";
  if (!ReadTextMessages(body.find("messages"), &messages, b, false,
                        &messages_error)) {
    return InvalidCompatibilityRequest(messages_error);
  }

  chat.messages = std::move(messages);
  return std::nullopt;
}

// The request fields Messages and count_tokens share: sampling and reasoning
// controls, tools, system text and the turns.
std::optional<HttpResponse> ReadAnthropicChat(
    const json::Value& body, TextGenerationBackend& b, ChatRequest* chat,
    std::size_t* max_tokens, sampling::SamplingConfig* sampling_config) {
  const auto defaults = b.reasoning_defaults();
  const bool needs_history = defaults.think_when_stuck.has_value();
  if (needs_history) {
    if (auto error = ReadMessagesHistory(body, b, *chat))
      return error;
  }
  if (auto error = ParseReasoningControls(body, ReasoningFormat::kMessages,
                                          defaults, chat))
    return error;
  if (auto error =
          ReadCompatibilityOptions(body, b, "max_tokens", max_tokens,
                                   sampling_config, chat->reasoning.enabled,
                                   {.stop_field = "stop_sequences",
                                    .stream = true,
                                    .reasoning = true,
                                    .output_config = true,
                                    .tools = true})) {
    return error;
  }
  LeaveRoomForAnswer(*max_tokens, &chat->reasoning);
  if (auto tools = ToolsWithAdditions(body)) {
    auto controls = json::Value::object();
    controls["tools"] = std::move(*tools);
    if (const auto* choice = body.find("tool_choice"))
      controls["tool_choice"] = *choice;
    if (auto error = ParseAnthropicToolControls(controls, chat))
      return error;
  } else if (auto error = ParseAnthropicToolControls(body, chat)) {
    return error;
  }
  if (auto error = ParseAnthropicOutputFormat(body, b, chat))
    return error;
  LeaveRoomForFormat(b, *max_tokens, chat);
  if (!needs_history) {
    if (auto error = ReadMessagesHistory(body, b, *chat))
      return error;
  }
  if (const auto error = ParseStopSequences(body.find("stop_sequences"),
                                            StopSequenceFormat::kAnthropic,
                                            &chat->stop_sequences))
    return InvalidCompatibilityRequest(*error);
  return std::nullopt;
}

HttpResponse AnthropicMessages(const HttpRequest& req,
                               TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return AnthropicErr(400, "Bad Request", e.what(), "invalid_request_error",
                        "parse_error");
  }

  // Team mode (`MODEL:team`) runs the lead loop behind the same
  // output. Strip the suffix up front; a disabled orchestrator keeps
  // the 404.
  const TeamModelRoute team_route = RouteTeamModel(&body, b);
  if (team_route == TeamModelRoute::kUnknown) {
    return ToAnthropicError(Err(404, "Not Found",
                                "requested model is not loaded",
                                "invalid_request_error", "model_not_found"));
  }
  const bool team_request = team_route == TeamModelRoute::kTeam;

  ChatRequest chat;
  std::size_t max_tokens = 0;
  sampling::SamplingConfig sampling_config;
  if (auto error =
          ReadAnthropicChat(body, b, &chat, &max_tokens, &sampling_config))
    return ToAnthropicError(std::move(*error));
  chat.client_id = req.client_id;
  chat.team = team_request;
  if (!ReadStreamInterval(body, &chat.stream_interval))
    return ToAnthropicError(Err(400, "Bad Request", kStreamIntervalError,
                                "invalid_request_error",
                                "invalid_stream_interval"));
  return CreateAnthropicMessage(
      req, b, chat, max_tokens, sampling_config,
      body.find("stream") != nullptr && body.find("stream")->as_bool());
} catch (const std::length_error& error) {
  return AnthropicErr(400, "Bad Request", error.what(), "invalid_request_error",
                      "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return AnthropicErr(400, "Bad Request", error.what(), "invalid_request_error",
                      "invalid_prompt");
}

// The prompt size a Messages request would have, without generating.
HttpResponse AnthropicCountTokens(const HttpRequest& req,
                                  TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return AnthropicErr(400, "Bad Request", e.what(), "invalid_request_error",
                        "parse_error");
  }

  const TeamModelRoute team_route = RouteTeamModel(&body, b);
  if (team_route == TeamModelRoute::kUnknown) {
    return ToAnthropicError(Err(404, "Not Found",
                                "requested model is not loaded",
                                "invalid_request_error", "model_not_found"));
  }

  ChatRequest chat;
  std::size_t max_tokens = 0;
  sampling::SamplingConfig sampling_config;
  if (auto error =
          ReadAnthropicChat(body, b, &chat, &max_tokens, &sampling_config))
    return ToAnthropicError(std::move(*error));
  if (body.find("stream") != nullptr && body.find("stream")->as_bool())
    return AnthropicErr(400, "Bad Request", "'stream' must be false",
                        "invalid_request_error");
  chat.client_id = req.client_id;
  if (team_route == TeamModelRoute::kTeam) {
    if (auto error = MakeTeamLead(req, &chat))
      return ToAnthropicError(std::move(*error));
  }
  const auto tokens = b.count_chat_tokens(chat);
  if (!tokens)
    return ToAnthropicError(NotImplemented(req, b));
  json::Value resp = json::Value::object();
  resp["input_tokens"] = *tokens;
  return Ok(resp);
} catch (const std::length_error& error) {
  return AnthropicErr(400, "Bad Request", error.what(), "invalid_request_error",
                      "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return AnthropicErr(400, "Bad Request", error.what(), "invalid_request_error",
                      "invalid_prompt");
}

HttpResponse LlamaCompletion(const HttpRequest& req,
                             TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }

  std::size_t max_tokens = 0;
  sampling::SamplingConfig sampling_config;
  if (auto error = ReadCompatibilityOptions(
          body, b, "n_predict", &max_tokens, &sampling_config,
          b.reasoning_defaults().enabled, {.stop_field = "stop"})) {
    return std::move(*error);
  }

  const auto* input = body.find("prompt");
  if (input == nullptr || !input->is_string() || input->str().empty()) {
    return InvalidCompatibilityRequest("'prompt' must be a nonempty string");
  }
  const std::string prompt = input->str();
  std::vector<std::string> stop_sequences;
  if (const auto error = ParseStopSequences(
          body.find("stop"), StopSequenceFormat::kOpenAi, &stop_sequences))
    return InvalidCompatibilityRequest(*error);
  bool cache_prompt = true;
  if (const auto* value = body.find("cache_prompt");
      value != nullptr && !value->is_null()) {
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'cache_prompt' must be a boolean");
    cache_prompt = value->as_bool();
  }

  const auto res =
      b.complete(prompt, max_tokens, sampling_config, req.is_cancelled, {},
                 req.client_id, stop_sequences, cache_prompt);
  // A cancelled generation stopped early, so its text is cut short. Answer
  // with an error instead of a success that looks complete.
  if (res.cancelled)
    return WithTiming(Err(499, "Client Closed Request", "request cancelled",
                          "server_error", "request_cancelled"),
                      res);

  json::Value resp = json::Value::object();
  resp["content"] = core::Utf8Decoder{}.Push(res.text, true);
  resp["stop"] = true;
  const bool limited =
      res.finish_reason == TextGenerationBackend::FinishReason::kLength;
  const bool matched =
      res.finish_reason == TextGenerationBackend::FinishReason::kStopSequence;
  resp["stopped_eos"] = !limited && !res.cancelled && !matched;
  resp["stopped_length"] = limited;
  resp["stopped_word"] = matched;
  resp["stopped_limit"] = limited;
  resp["stopping_word"] = res.stop_sequence;
  resp["tokens_predicted"] = res.completion_tokens;
  resp["tokens_evaluated"] = res.prompt_tokens;
  resp["tokens_cached"] = res.cached_prompt_tokens;
  json::Value token_ids = json::Value::array();
  for (const auto token : res.tokens) {
    token_ids.push_back(static_cast<long long>(token));
  }
  resp["tokens"] = std::move(token_ids);
  resp["timings"] = GenerationTimings(res);
  resp["usage"] = UsageJson(res);
  return WithTiming(Ok(resp), res);
} catch (const std::length_error& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "invalid_prompt");
}

/// The file names a recipe's `files` entry reports in /props: the file name
/// of every piece of the overlay's ';'-separated value, of the one path for
/// the other variables. Never a folder: a piece without a file name is
/// dropped.
std::string RecipeFileNames(const std::string& key, const std::string& value) {
  const std::vector<std::string> pieces =
      key == "SUPERROC_TENSOR_OVERLAY" ? superroc::cli::SplitOverlayFiles(value)
                                       : std::vector<std::string>{value};
  std::string names;
  for (const std::string& piece : pieces) {
    const std::string name = std::filesystem::path(piece).filename().string();
    if (name.empty()) {
      continue;
    }
    if (!names.empty()) {
      names += ';';
    }
    names += name;
  }
  return names;
}

/// llama-server props for a single-model server: what it runs, so a client
/// can record which model, build and settings answered it. `?model=` is
/// accepted and not required, as in llama-server outside router mode. Fields
/// the backend does not report are omitted rather than sent as zero.
HttpResponse LlamaProps(const HttpRequest& req, TextGenerationBackend& b) {
  const std::string requested = req.query_param("model");
  json::Value resp = json::Value::object();
  resp["model"] = requested.empty() ? b.model_id() : requested;
  resp["model_alias"] = b.model_id();
  resp["template"] = "";
  // Whether the canonical cache switch is on for this server, so a client can
  // record which mode answered it.
  resp["canonical_cache"] = superroc::core::CanonicalCacheOn();
  resp["model_info"] = json::Value::object();
  if (auto path = b.model_path(); !path.empty()) {
    resp["model_path"] = std::filesystem::path(path).filename().string();
  }
  if (auto build = b.build_info(); !build.empty()) {
    resp["build_info"] = std::move(build);
  }
  if (const auto sessions = b.session_states().size(); sessions > 0) {
    resp["total_slots"] = sessions;
  }

  // What a request without sampling fields gets.
  const auto defaults = b.sampling_defaults();
  const auto sampling = defaults.Resolve(b.reasoning_defaults().enabled);
  json::Value params = json::Value::object();
  params["temperature"] = static_cast<double>(sampling.temperature);
  params["top_k"] = static_cast<int>(sampling.top_k);
  params["top_p"] = static_cast<double>(sampling.top_p);
  params["min_p"] = static_cast<double>(sampling.min_p);
  params["seed"] = static_cast<long long>(sampling.seed);
  params["repeat_penalty"] = static_cast<double>(sampling.repeat_penalty);
  params["repeat_last_n"] = sampling.repeat_last_n;
  params["frequency_penalty"] = static_cast<double>(sampling.frequency_penalty);
  params["presence_penalty"] = static_cast<double>(sampling.presence_penalty);
  // -1 means no default limit, as in llama-server, which reports both keys.
  const auto n_predict = defaults.max_tokens > 0
                             ? static_cast<std::int64_t>(defaults.max_tokens)
                             : std::int64_t{-1};
  params["max_tokens"] = n_predict;
  params["n_predict"] = n_predict;
  json::Value generation = json::Value::object();
  if (const std::size_t context = b.max_context(); context > 0) {
    generation["n_ctx"] = context;
  }
  generation["params"] = std::move(params);
  resp["default_generation_settings"] = std::move(generation);

  json::Value modalities = json::Value::object();
  modalities["vision"] = b.supports_images();
  modalities["video"] = false;
  modalities["audio"] = b.supports_audio_input();
  resp["modalities"] = std::move(modalities);
  // Only for a model with levels: a client offers a choice when it sees them.
  if (auto reasoning = ReasoningCaps(b); reasoning.is_object()) {
    if (const auto& levels = reasoning["levels"]; levels.size() != 0) {
      json::Value caps = json::Value::object();
      caps["reasoning_effort_levels"] = levels;
      resp["chat_template_caps"] = std::move(caps);
    }
    resp["reasoning"] = std::move(reasoning);
  }
  // The applied recipe: the recipe file's part, when one is loaded, and the
  // built-in family switches under "family" (--recipe off reports {}).
  json::Value recipe = json::Value::object();
  {
    const superroc::cli::AppliedRecipe& applied =
        superroc::cli::GetAppliedRecipe();
    if (applied.active) {
      recipe["file"] = std::filesystem::path(applied.file).filename().string();
      json::Value env = json::Value::object();
      for (const auto& kv : applied.env) {
        env[kv.first] = kv.second;
      }
      recipe["env"] = std::move(env);
      json::Value files = json::Value::object();
      for (const auto& kv : applied.files) {
        files[kv.first] = RecipeFileNames(kv.first, kv.second);
      }
      recipe["files"] = std::move(files);
      json::Value file_args = json::Value::object();
      for (const auto& kv : applied.file_args) {
        file_args[kv.first] = kv.second;
      }
      recipe["file_args"] = std::move(file_args);
      json::Value args = json::Value::array();
      for (const auto& arg : applied.args) {
        args.push_back(arg);
      }
      recipe["args"] = std::move(args);
      json::Value ignored = json::Value::array();
      for (const auto& key : applied.ignored) {
        ignored.push_back(key);
      }
      recipe["ignored"] = std::move(ignored);
    }
    if (applied.family_active) {
      json::Value family = json::Value::object();
      family["architecture"] = applied.family_arch;
      family["tier"] = applied.family_held
                           ? "held"
                           : (applied.family_tuned ? "tuned" : "exact");
      family["layout_id"] = applied.family_layout_id;
      family["layout_checked"] = applied.family_layout_checked;
      json::Value family_env = json::Value::object();
      for (const auto& kv : applied.family_env) {
        family_env[kv.first] = kv.second;
      }
      family["env"] = std::move(family_env);
      recipe["family"] = std::move(family);
    }
  }
  resp["recipe"] = std::move(recipe);

  const ServerEnvironment& environment = CachedServerEnvironment();
  json::Value environment_json = json::Value::object();
  environment_json["gpu_arch"] = environment.gpu_arch;
  environment_json["rocm_version"] = environment.rocm_version;
  environment_json["kernel"] = environment.kernel;
  environment_json["cwsr_ok"] = environment.cwsr_ok;
  environment_json["hip_launch_blocking"] = environment.hip_launch_blocking;
  resp["environment"] = std::move(environment_json);

  // Request fields this build accepts, so clients need no 400-probing. The
  // two lists are kept by hand beside their parsers: Chat fields follow
  // ParseRequest (plus the sampling fields), Completions fields follow
  // ReadCompatibilityOptions and the fields parsed after it. A field that is
  // accepted in one value only (modalities ["text"], echo false, n 1) is
  // listed too.
  json::Value support = json::Value::object();
  json::Value chat_fields = json::Value::array();
  for (const auto field : ChatAcceptedFields()) {
    chat_fields.push_back(std::string(field));
  }
  support["chat_completions"] = std::move(chat_fields);
  json::Value completion_fields = json::Value::array();
  for (const auto field : CompletionsAcceptedFields()) {
    completion_fields.push_back(std::string(field));
  }
  support["completions"] = std::move(completion_fields);
  resp["support"] = std::move(support);
  return Ok(resp);
}

/// llama-server slots, one per execution session. `task_id`, `state` and an
/// always-empty `prompt` remain for older clients; prompt text is not exposed.
HttpResponse LlamaSlots(const HttpRequest&, TextGenerationBackend& b) {
  auto sessions = b.session_states();
  if (sessions.empty()) {
    sessions.emplace_back();
  }
  const std::size_t context = b.max_context();
  const std::string model = b.model_id();
  json::Value resp = json::Value::array();
  for (std::size_t index = 0; index < sessions.size(); ++index) {
    const auto& session = sessions[index];
    const std::int64_t task =
        session.processing ? static_cast<std::int64_t>(session.request_id) : -1;
    json::Value next_token = json::Value::object();
    next_token["has_next_token"] = session.processing;
    next_token["has_new_line"] = false;
    next_token["n_remain"] =
        session.processing ? static_cast<std::int64_t>(session.remaining_tokens)
                           : std::int64_t{-1};
    next_token["n_decoded"] = session.generated_tokens;
    json::Value slot = json::Value::object();
    slot["id"] = index;
    slot["n_ctx"] = context;
    slot["speculative"] = session.speculative;
    slot["is_processing"] = session.processing;
    slot["id_task"] = task;
    slot["task_id"] = task;
    slot["state"] = session.processing ? 1 : 0;
    slot["n_prompt_tokens"] = session.prompt_tokens;
    slot["n_prompt_tokens_cache"] = session.cached_prompt_tokens;
    slot["n_prompt_tokens_processed"] = session.processed_prompt_tokens;
    slot["prompt"] = "";
    slot["next_token"] = json::Value::array();
    slot["next_token"].push_back(std::move(next_token));
    slot["model"] = model;
    resp.push_back(std::move(slot));
  }
  return Ok(resp);
}

/// Context held by in-flight requests across all sessions.
double KvCacheUsageRatio(const TextGenerationBackend& b) {
  const auto sessions = b.session_states();
  const std::size_t capacity = sessions.size() * b.max_context();
  if (capacity == 0) {
    return 0.0;
  }
  std::size_t used = 0;
  for (const auto& session : sessions) {
    used += session.prompt_tokens + session.generated_tokens;
  }
  return static_cast<double>(used) / static_cast<double>(capacity);
}

HttpResponse LlamaMetrics(const HttpRequest&, TextGenerationBackend& b) {
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  out << "# HELP superroc_device_lost_total Confirmed GPU context losses\n"
      << "# TYPE superroc_device_lost_total counter\n"
      << "superroc_device_lost_total "
      << detail::DeviceLostTotal().load(std::memory_order_relaxed) << "\n";
  out << "# HELP llamacpp:prompt_tokens_total Total prompt tokens processed, "
         "excluding cache hits\n"
      << "# TYPE llamacpp:prompt_tokens_total counter\n"
      << "llamacpp:prompt_tokens_total "
      << detail::TotalPromptTokens().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:prompt_tokens_cached_total Total prompt tokens "
         "reused from cache\n"
      << "# TYPE llamacpp:prompt_tokens_cached_total counter\n"
      << "llamacpp:prompt_tokens_cached_total "
      << detail::TotalCachedPromptTokens().load(std::memory_order_relaxed)
      << "\n"
      << "# HELP llamacpp:prompt_seconds_total Prompt process time\n"
      << "# TYPE llamacpp:prompt_seconds_total counter\n"
      << "llamacpp:prompt_seconds_total "
      << detail::TotalPromptSeconds().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:tokens_predicted_total Total tokens generated\n"
      << "# TYPE llamacpp:tokens_predicted_total counter\n"
      << "llamacpp:tokens_predicted_total "
      << detail::TotalGenTokens().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:tokens_predicted_seconds_total Predict process "
         "time\n"
      << "# TYPE llamacpp:tokens_predicted_seconds_total counter\n"
      << "llamacpp:tokens_predicted_seconds_total "
      << detail::TotalGenSeconds().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:n_tokens_max Largest observed n_tokens.\n"
      << "# TYPE llamacpp:n_tokens_max counter\n"
      << "llamacpp:n_tokens_max "
      << detail::MaxSequenceTokens().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:spec_decode_num_drafts_total Total speculative "
         "verification rounds\n"
      << "# TYPE llamacpp:spec_decode_num_drafts_total counter\n"
      << "llamacpp:spec_decode_num_drafts_total "
      << detail::TotalDraftRounds().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:spec_decode_num_draft_tokens_total Total draft "
         "tokens proposed\n"
      << "# TYPE llamacpp:spec_decode_num_draft_tokens_total counter\n"
      << "llamacpp:spec_decode_num_draft_tokens_total "
      << detail::TotalDraftTokens().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:spec_decode_num_accepted_tokens_total Total draft "
         "tokens accepted\n"
      << "# TYPE llamacpp:spec_decode_num_accepted_tokens_total counter\n"
      << "llamacpp:spec_decode_num_accepted_tokens_total "
      << detail::TotalDraftAcceptedTokens().load(std::memory_order_relaxed)
      << "\n"
      << "# HELP superroc_spec_lookup_tokens_total Total prompt-lookup copies "
         "proposed\n"
      << "# TYPE superroc_spec_lookup_tokens_total counter\n"
      << "superroc_spec_lookup_tokens_total "
      << detail::TotalLookupTokens().load(std::memory_order_relaxed) << "\n"
      << "# HELP superroc_spec_lookup_accepted_tokens_total Total "
         "prompt-lookup "
         "copies accepted\n"
      << "# TYPE superroc_spec_lookup_accepted_tokens_total counter\n"
      << "superroc_spec_lookup_accepted_tokens_total "
      << detail::TotalLookupAcceptedTokens().load(std::memory_order_relaxed)
      << "\n"
      << "# HELP llamacpp:prompt_tokens_seconds Prompt processing speed in "
         "tokens per second\n"
      << "# TYPE llamacpp:prompt_tokens_seconds gauge\n"
      << "llamacpp:prompt_tokens_seconds "
      << detail::LastPromptSpeed().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:predicted_tokens_seconds Generation speed in tokens "
         "per second\n"
      << "# TYPE llamacpp:predicted_tokens_seconds gauge\n"
      << "llamacpp:predicted_tokens_seconds "
      << detail::LastGenSpeed().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:requests_processing Number of admitted requests, "
         "including cache preparation\n"
      << "# TYPE llamacpp:requests_processing gauge\n"
      << "llamacpp:requests_processing "
      << detail::RequestsProcessing().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:requests_deferred Number of requests waiting for a "
         "session\n"
      << "# TYPE llamacpp:requests_deferred gauge\n"
      << "llamacpp:requests_deferred "
      << detail::RequestsDeferred().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:kv_cache_usage_ratio In-flight prompt and generated "
         "tokens over sessions times context; excludes retained cache\n"
      << "# TYPE llamacpp:kv_cache_usage_ratio gauge\n"
      << "llamacpp:kv_cache_usage_ratio " << KvCacheUsageRatio(b) << "\n";
  return {.status = 200,
          .reason = "OK",
          .body = out.str(),
          .headers = {{"Content-Type", "text/plain; version=0.0.4"}}};
}

// Numeric literals only, so the listener never depends on name resolution.
// IPv4 is parsed strictly, without inet_aton shorthand such as `127.1`; IPv6
// goes through getaddrinfo so link-local scopes (`fe80::1%eth0`) resolve.
bool ParseListenAddress(const std::string& host, int port,
                        sockaddr_storage* address, socklen_t* length) {
  *address = {};
  const auto network_port = htons(static_cast<std::uint16_t>(port));
  auto* ipv4 = reinterpret_cast<sockaddr_in*>(address);
  if (::inet_pton(AF_INET, host.c_str(), &ipv4->sin_addr) == 1) {
    ipv4->sin_family = AF_INET;
    ipv4->sin_port = network_port;
    *length = sizeof(sockaddr_in);
    return true;
  }
  addrinfo hints{};
  hints.ai_family = AF_INET6;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_NUMERICHOST;
  addrinfo* result = nullptr;
  if (::getaddrinfo(host.c_str(), nullptr, &hints, &result) != 0)
    return false;
  const bool parsed = result != nullptr && result->ai_family == AF_INET6 &&
                      result->ai_addrlen <= sizeof(sockaddr_storage);
  if (parsed) {
    std::memcpy(address, result->ai_addr, result->ai_addrlen);
    reinterpret_cast<sockaddr_in6*>(address)->sin6_port = network_port;
    *length = static_cast<socklen_t>(result->ai_addrlen);
  }
  ::freeaddrinfo(result);
  return parsed;
}

// Client IDs key per-client scheduling, so one client keeps one ID whichever
// listener it reaches: an IPv4 peer of a dual-stack `::` listener arrives as
// `::ffff:a.b.c.d` and is reported as `a.b.c.d`. Empty when unavailable.
std::string PeerAddress(int client_fd) {
  sockaddr_storage peer{};
  socklen_t length = sizeof(peer);
  if (::getpeername(client_fd, reinterpret_cast<sockaddr*>(&peer), &length) !=
      0)
    return {};
  if (peer.ss_family == AF_INET6) {
    const auto& ipv6 = reinterpret_cast<const sockaddr_in6&>(peer);
    if (IN6_IS_ADDR_V4MAPPED(&ipv6.sin6_addr)) {
      sockaddr_in ipv4{};
      ipv4.sin_family = AF_INET;
      ipv4.sin_port = ipv6.sin6_port;
      std::memcpy(&ipv4.sin_addr, &ipv6.sin6_addr.s6_addr[12],
                  sizeof(ipv4.sin_addr));
      std::memcpy(&peer, &ipv4, sizeof(ipv4));
      length = sizeof(ipv4);
    }
  }
  char text[NI_MAXHOST]{};
  if (::getnameinfo(reinterpret_cast<const sockaddr*>(&peer), length, text,
                    sizeof(text), nullptr, 0, NI_NUMERICHOST) != 0)
    return {};
  return text;
}

std::shared_ptr<TtsService> ReadAloudService(
    const std::shared_ptr<TextGenerationBackend>& backend) {
  TtsServiceOptions options;
  options.voices = backend->voices();
  if (options.voices.empty())
    return {};
  options.validate_model = false;
  options.read_aloud = true;
  options.model_id = backend->model_id();
  options.runner = [backend](
                       const models::qwen3_tts::SynthesisRequest& input,
                       const models::qwen3_tts::CancellationCheck& cancelled,
                       models::qwen3_tts::SynthesisResult* result,
                       std::string* error) {
    try {
      ChatRequest chat;
      chat.spoken = std::make_shared<SpokenAudio>();
      chat.spoken->voice = input.speaker;
      chat.spoken->read_aloud = true;
      chat.messages.emplace_back(tokenization::ChatRole::kUser,
                                 "Please read the text below.\n" + input.text);
      auto sampling = backend->sampling_defaults().sampling;
      sampling.seed = input.sampling.seed;
      result->sample_rate = 24000;
      auto generation =
          backend->start_chat(chat, input.max_new_tokens, sampling, cancelled,
                              bool(input.on_audio));
      auto drain = [&] {
        auto samples = chat.spoken->Take();
        result->sample_count += samples.size();
        if (samples.empty())
          return true;
        if (input.on_audio)
          return input.on_audio(samples);
        result->samples.insert(result->samples.end(), samples.begin(),
                               samples.end());
        return true;
      };
      auto reply = generation->Wait([&](std::string_view) { return drain(); });
      return !reply.cancelled && drain();
    } catch (const std::exception& failure) {
      if (error)
        *error = failure.what();
      return false;
    }
  };
  return std::make_shared<TtsService>(std::move(options));
}

}  // namespace

LoadingResponder::LoadingResponder(const std::string& host, int port) {
  sockaddr_storage addr{};
  socklen_t addr_length = 0;
  if (port <= 0 || port > 65535 ||
      !ParseListenAddress(host, port, &addr, &addr_length))
    return;
  const int fd = ::socket(addr.ss_family, SOCK_STREAM, 0);
  if (fd < 0)
    return;
  // Match HttpServer::start, which binds the same address after stop().
  const int yes = 1;
  const int no = 0;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  if ((addr.ss_family == AF_INET6 &&
       ::setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &no, sizeof(no)) != 0) ||
      ::bind(fd, reinterpret_cast<sockaddr*>(&addr), addr_length) < 0 ||
      ::listen(fd, 16) < 0) {
    const int error = errno;
    Logger::Debug("server", "event=loading_listener_unavailable host=" + host +
                                " port=" + std::to_string(port) +
                                " errno=" + std::to_string(error));
    ::close(fd);
    return;
  }
  // Nonblocking accept, like the main listener below: a connection that
  // vanishes between poll and accept must not leave this thread blocked in
  // accept, because stop() joins it before the socket is closed.
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
    const int error = errno;
    Logger::Debug("server", "event=loading_listener_unavailable host=" + host +
                                " port=" + std::to_string(port) +
                                " errno=" + std::to_string(error));
    ::close(fd);
    return;
  }
  listen_fd_ = fd;
  thread_ = std::thread([this] { serve(); });
}

LoadingResponder::~LoadingResponder() {
  stop();
}

void LoadingResponder::stop() {
  stopped_.store(true, std::memory_order_release);
  if (thread_.joinable())
    thread_.join();
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

void LoadingResponder::serve() {
  HttpResponse loading = Err(503, "Service Unavailable", "Loading model",
                             "unavailable_error", "loading");
  loading.headers.emplace_back("Retry-After", "1");
  const std::string reply = BuildResponse(loading, "");
  // One connection at a time is enough for probes. Read the request head
  // before replying so closing does not reset an unread request, but bound
  // the wait: a client that connects and sends nothing must not delay stop().
  constexpr auto kRequestWait = std::chrono::milliseconds(500);
  while (!stopped_.load(std::memory_order_acquire)) {
    pollfd listener{.fd = listen_fd_, .events = POLLIN, .revents = 0};
    if (::poll(&listener, 1, 100) <= 0)
      continue;
    const int client_fd = ::accept(listen_fd_, nullptr, nullptr);
    if (client_fd < 0) {
      // The listener is nonblocking, so a vanished connection (ECONNABORTED)
      // or a stop() race (EAGAIN / EINTR) only means the next poll decides
      // again.
      continue;
    }
    std::string head;
    const auto deadline = std::chrono::steady_clock::now() + kRequestWait;
    while (head.find("\r\n\r\n") == std::string::npos && head.size() < 8192 &&
           !stopped_.load(std::memory_order_acquire)) {
      const auto remaining =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              deadline - std::chrono::steady_clock::now())
              .count();
      pollfd client{.fd = client_fd, .events = POLLIN, .revents = 0};
      if (remaining <= 0 ||
          ::poll(&client, 1, static_cast<int>(remaining)) <= 0)
        break;
      char buffer[2048];
      const ssize_t received = ::recv(client_fd, buffer, sizeof(buffer), 0);
      if (received <= 0)
        break;
      head.append(buffer, static_cast<std::size_t>(received));
    }
    (void)SendAll(client_fd, reply);
    ::shutdown(client_fd, SHUT_WR);
    ::close(client_fd);
  }
}

bool IsListenAddress(const std::string& host) {
  sockaddr_storage address{};
  socklen_t length = 0;
  return ParseListenAddress(host, 0, &address, &length);
}

// ---------------------------------------------------------------------------
// HttpRequest
// ---------------------------------------------------------------------------

std::string HttpRequest::query_param(const std::string& key) const {
  std::string_view remaining = query;
  while (!remaining.empty()) {
    const auto end = remaining.find('&');
    const auto parameter = remaining.substr(0, end);
    const auto equals = parameter.find('=');
    if (UrlDecode(parameter.substr(0, equals)) == key) {
      return equals == std::string_view::npos
                 ? ""
                 : UrlDecode(parameter.substr(equals + 1));
    }
    if (end == std::string_view::npos) {
      break;
    }
    remaining.remove_prefix(end + 1);
  }
  return "";
}

// ---------------------------------------------------------------------------
// HttpServer
// ---------------------------------------------------------------------------

struct HttpServer::ConnectionWorker {
  int fd{-1};  // Protected by workers_mutex_, including shutdown and close.
  bool refused{false};  // Only tells its client that the server is full.
  std::atomic<bool> done{false};
  std::jthread thread;
};

HttpServer::HttpServer(std::string host, int port,
                       std::shared_ptr<TextGenerationBackend> backend,
                       std::shared_ptr<VideoJobService> video_jobs,
                       std::shared_ptr<TtsService> tts,
                       std::shared_ptr<AsrService> asr,
                       HttpServerOptions options,
                       std::shared_ptr<ImageService> images)
    : host_(std::move(host)),
      port_(port),
      backend_(std::move(backend)),
      video_jobs_(std::move(video_jobs)),
      tts_(std::move(tts)),
      asr_(std::move(asr)),
      images_(std::move(images)),
      options_(std::move(options)),
      host_check_(host_, !options_.api_key.empty(), options_.cors_origin,
                  options_.allowed_hosts) {
  if (!tts_ && backend_)
    tts_ = ReadAloudService(backend_);
  if (options_.max_request_body_bytes == 0 || options_.max_connections == 0) {
    throw std::invalid_argument("HTTP server limits must be positive");
  }
  if (options_.subagents.enabled &&
      (options_.subagents.max_tasks == 0 ||
       options_.subagents.max_concurrency == 0 ||
       options_.subagents.max_completion_tokens_per_task == 0 ||
       options_.subagents.max_total_completion_tokens == 0 ||
       options_.subagents.max_task_prompt_bytes == 0 ||
       options_.subagents.max_shared_messages == 0 ||
       options_.subagents.timeout.count() <= 0 ||
       options_.subagents.max_best_of == 0 ||
       options_.subagents.max_best_of > 4)) {
    throw std::invalid_argument("subagent limits must be positive");
  }
  if (!options_.api_key.empty()) {
    api_key_hash_ = CredentialHash(options_.api_key);
  }
  SetTeamSubagentOptions(&options_.subagents);
  register_routes();
}

HttpServer::~HttpServer() {
  stop();
  ClearTeamSubagentOptions(&options_.subagents);
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
  }
}

void HttpServer::add(const std::string& method, const std::string& path,
                     Handler handler) {
  routes_.emplace_back(std::make_pair(method, path), std::move(handler));
}

void HttpServer::register_routes() {
  if (backend_ == nullptr) {
    return;
  }
  // ---- OpenAI ----
  add("POST", "/v1/completions", OpenAiCompletions);
  if (options_.subagents.enabled) {
    // n > 1: duplicates of one request in parallel over one read of the
    // prompt (chat_duplicates.hpp). Everything else is the plain handler.
    add("POST", "/v1/chat/completions",
        [subagents = options_.subagents](const HttpRequest& request,
                                         TextGenerationBackend& backend) {
          if (WantsChatDuplicates(request.body)) {
            return HandleChatDuplicates(request, backend, subagents);
          }
          return HandleOpenAiChat(request, backend);
        });
  } else {
    add("POST", "/v1/chat/completions", HandleOpenAiChat);
  }
  add("POST", "/v1/responses", OpenAiResponses);
  // The /api/* dialect (local_api.hpp): translations in front of the chat
  // pipeline.
  add("GET", "/api/version", HandleLocalApiVersion);
  add("GET", "/api/tags", HandleLocalApiTags);
  add("GET", "/api/ps", HandleLocalApiPs);
  add("POST", "/api/show", HandleLocalApiShow);
  add("POST", "/api/chat", HandleLocalApiChat);
  add("POST", "/api/generate", HandleLocalApiGenerate);
  add("POST", "/v1/embeddings", NotImplemented);
  // Batch endpoints: absent when --no-orchestrator disables them, so a
  // disabled server answers them like any other unknown path.
  if (options_.subagents.enabled) {
    add("POST", "/v1/subagents",
        [subagents = options_.subagents](const HttpRequest& request,
                                         TextGenerationBackend& backend) {
          return HandleSubagents(request, backend, subagents);
        });
    add("POST", "/v1/orchestrations",
        [subagents = options_.subagents](const HttpRequest& request,
                                         TextGenerationBackend& backend) {
          return HandleOrchestrations(request, backend, subagents);
        });
  }

  // ---- Anthropic ----
  add("POST", "/v1/messages", AnthropicMessages);
  add("POST", "/v1/messages/count_tokens", AnthropicCountTokens);

  // ---- llama-server ----
  add("POST", "/v1/rerank", NotImplemented);
  add("POST", "/v1/reranking", NotImplemented);
  add("POST", "/rerank", NotImplemented);
  add("POST", "/infill", NotImplemented);
  add("POST", "/completion", LlamaCompletion);
  add("POST", "/tokenize", HandleTokenize);
  add("POST", "/detokenize", HandleDetokenize);
  add("POST", "/apply-template", HandleApplyTemplate);
  add("GET", "/props", LlamaProps);
  add("GET", "/slots", LlamaSlots);
  add("GET", "/v1/slots", LlamaSlots);
  add("GET", "/metrics", LlamaMetrics);
  add("GET", "/v1/metrics", LlamaMetrics);

  // ---- sdapi ----
  add("POST", "/sdapi/v1/txt2img", NotImplemented);
  add("POST", "/sdapi/v1/img2img", NotImplemented);
  add("GET", "/sdapi/v1/loras", NotImplemented);
}

bool HttpServer::start(std::string* error) {
  if (listen_fd_ >= 0 || stopped_.load(std::memory_order_acquire)) {
    if (error != nullptr) {
      *error = "HTTP server has already been started or stopped";
    }
    return false;
  }
  sockaddr_storage addr{};
  socklen_t addr_length = 0;
  if (port_ < 0 || port_ > 65535 ||
      !ParseListenAddress(host_, port_, &addr, &addr_length)) {
    if (error != nullptr) {
      *error =
          "host must be an IPv4 or IPv6 address and port must be between "
          "0 and 65535";
    }
    return false;
  }
  (void)::signal(SIGPIPE, SIG_IGN);
  listen_fd_ = ::socket(addr.ss_family, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    if (error != nullptr)
      *error = "socket() failed";
    return false;
  }
  const int yes = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  // `::` serves IPv4 clients too. Set it explicitly: the kernel default
  // follows net.ipv6.bindv6only, which differs between hosts.
  const int no = 0;
  if (addr.ss_family == AF_INET6 &&
      ::setsockopt(listen_fd_, IPPROTO_IPV6, IPV6_V6ONLY, &no, sizeof(no)) !=
          0) {
    if (error != nullptr)
      *error = "setsockopt(IPV6_V6ONLY) failed";
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }

  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), addr_length) < 0) {
    if (error != nullptr) {
      *error = "bind() failed on " + host_ + ":" + std::to_string(port_);
    }
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  if (::listen(listen_fd_, 16) < 0) {
    if (error != nullptr)
      *error = "listen() failed";
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  if (port_ == 0) {
    sockaddr_storage bound{};
    socklen_t length = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound),
                      &length) != 0) {
      if (error != nullptr) {
        *error = "getsockname() failed";
      }
      ::close(listen_fd_);
      listen_fd_ = -1;
      return false;
    }
    port_ = ntohs(bound.ss_family == AF_INET6
                      ? reinterpret_cast<sockaddr_in6&>(bound).sin6_port
                      : reinterpret_cast<sockaddr_in&>(bound).sin_port);
  }
  return true;
}

void HttpServer::run(bool handle_signals) {
  std::optional<ShutdownSignals::Watch> watch;
  if (handle_signals)
    watch.emplace();
  // Poll even without signal handling so device loss is observed while a
  // request worker is blocked writing to a slow client. Nonblocking accept
  // also keeps a vanished connection from wedging this observation loop.
  const int flags = ::fcntl(listen_fd_, F_GETFL, 0);
  if (flags < 0 || ::fcntl(listen_fd_, F_SETFL, flags | O_NONBLOCK) != 0)
    throw std::system_error(errno, std::generic_category(),
                            "configure HTTP listener");
  Logger::Info(
      "server",
      "event=listening address=http://" +
          (host_.find(':') == std::string::npos ? host_ : "[" + host_ + "]") +
          ":" + std::to_string(port_) +
          " auth=" + (options_.api_key.empty() ? "off" : "bearer") +
          " max_connections=" + std::to_string(options_.max_connections) +
          " max_body_bytes=" + std::to_string(options_.max_request_body_bytes));
  if (host_check_.on())
    Logger::Info("server",
                 "event=host_check web pages of other sites and other host "
                 "names than localhost are refused; --allowed-hosts lets "
                 "further names in");
  while (!stopped_.load(std::memory_order_acquire)) {
    (void)device_lost();
    if (handle_signals) {
      const int signal = ShutdownSignals::Requested();
      if (signal != 0) {
        Logger::Info("server", "event=shutdown_requested signal=" +
                                   std::to_string(signal));
        stop();
        break;
      }
    }
    pollfd descriptor{.fd = listen_fd_, .events = POLLIN, .revents = 0};
    // With no request there is little to watch: a client or a signal ends the
    // wait at once, so only a signal that comes just before it has to wait.
    bool idle = false;
    {
      const std::lock_guard<std::mutex> lock(workers_mutex_);
      idle = workers_.empty();
    }
    const int ready = ::poll(&descriptor, 1, idle ? 1000 : 100);
    if (ready < 0 && errno != EINTR)
      throw std::system_error(errno, std::generic_category(),
                              "poll HTTP listener");
    if (ready <= 0) {
      reap_workers();
      continue;
    }
    const int client_fd = ::accept(listen_fd_, nullptr, nullptr);
    if (client_fd < 0) {
      const int error = errno;
      if (stopped_.load(std::memory_order_acquire)) {
        break;
      }
      // The client stays in the queue, so poll would return at once again:
      // wait until a descriptor or some memory is free.
      if (error == EMFILE || error == ENFILE || error == ENOBUFS ||
          error == ENOMEM) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      continue;
    }
    if (stopped_.load(std::memory_order_acquire)) {
      ::close(client_fd);
      break;
    }

    reap_workers();
    auto worker = std::make_unique<ConnectionWorker>();
    ConnectionWorker* const worker_ptr = worker.get();
    const std::lock_guard<std::mutex> lock(workers_mutex_);
    const auto refusals = static_cast<std::size_t>(std::ranges::count_if(
        workers_, [](const auto& other) { return other->refused; }));
    worker->refused = stopped_.load(std::memory_order_acquire) ||
                      workers_.size() - refusals >= options_.max_connections;
    // A full server still tells the next clients so, on threads of their own:
    // one that does not read its answer must not hold up the others.
    constexpr std::size_t kMostRefusals = 32;
    if (worker->refused && refusals >= kMostRefusals) {
      ::close(client_fd);
      continue;
    }
    worker->fd = client_fd;
    try {
      worker->thread = std::jthread([this, worker_ptr, client_fd] {
        if (worker_ptr->refused)
          refuse_connection(client_fd);
        else
          handle_connection(client_fd);
        {
          const std::lock_guard<std::mutex> lock(workers_mutex_);
          ::close(worker_ptr->fd);
          worker_ptr->fd = -1;
        }
        worker_ptr->done.store(true, std::memory_order_release);
      });
    } catch (const std::system_error& error) {
      // No thread left for this client: the server goes on with the others.
      Logger::Warn("server", std::string("event=connection_dropped reason=") +
                                 error.what());
      ::close(client_fd);
      continue;
    }
    workers_.push_back(std::move(worker));
  }
  reap_workers();
}

void HttpServer::refuse_connection(int client_fd) {
  // A server with work on every connection is well: a supervisor that heard
  // "overloaded" from its health check would end it with all that work.
  if (!stopped_.load(std::memory_order_acquire) &&
      AsksForStatus(client_fd, std::chrono::milliseconds(200))) {
    handle_connection(client_fd);
    return;
  }
  HttpResponse response =
      Err(503, "Service Unavailable", "connection limit reached",
          "server_error", "overloaded");
  response.headers.emplace_back("Retry-After", "1");
  (void)SendAll(client_fd, BuildResponse(response, options_.cors_origin));
  // The request line and whatever followed are still unread: a bare close
  // would reset the connection and take the 503 with it.
  DrainRequestBytes(client_fd, std::chrono::milliseconds(500));
}

void HttpServer::stop() {
  const bool was_stopped = stopped_.exchange(true, std::memory_order_acq_rel);
  if (!was_stopped && listen_fd_ >= 0) {
    // Keep the descriptor owned until destruction: run() may still be inside
    // accept(). Closing here allows it to observe a reused descriptor.
    (void)::shutdown(listen_fd_, SHUT_RDWR);
  }

  std::vector<std::unique_ptr<ConnectionWorker>> workers;
  {
    const std::lock_guard<std::mutex> lock(workers_mutex_);
    workers = std::move(workers_);
    for (const auto& worker : workers) {
      if (worker->fd >= 0) {
        (void)::shutdown(worker->fd, SHUT_RDWR);
      }
    }
  }
}

void HttpServer::reap_workers() {
  std::vector<std::unique_ptr<ConnectionWorker>> finished;
  {
    const std::lock_guard<std::mutex> lock(workers_mutex_);
    auto iterator = workers_.begin();
    while (iterator != workers_.end()) {
      if ((*iterator)->done.load(std::memory_order_acquire)) {
        finished.push_back(std::move(*iterator));
        iterator = workers_.erase(iterator);
      } else {
        ++iterator;
      }
    }
  }
}

HttpResponse HttpServer::handle_request(const HttpRequest& req) {
  // `/health` and `/ready` are the native spelling and match llama-server's
  // `/health`. `/healthz` and `/readyz` are aliases so Kubernetes-style probe
  // configuration works unmodified. They answer without an API key.
  if (IsHealthRoute(req)) {
    if (options_.loom_handler)
      return options_.loom_handler(req);
    if (device_lost())
      return DeviceLost();
    json::Value body = json::Value::object();
    body["status"] = "ok";
    if (backend_ != nullptr) {
      // KAT-MTP: a configured MTP draft head is greedy-only; the string
      // says whether sampled requests get drafted.
      const std::string speculative = backend_->speculative_status();
      if (!speculative.empty())
        body["speculative"] = speculative;
    }
    return Ok(body);
  }
  if (IsReadyRoute(req)) {
    if (options_.loom_handler)
      return options_.loom_handler(req);
    if (device_lost())
      return DeviceLost();
    const bool ready = (backend_ != nullptr && backend_->ready()) ||
                       (video_jobs_ != nullptr && video_jobs_->ready()) ||
                       (tts_ != nullptr && tts_->ready()) ||
                       (asr_ != nullptr && asr_->ready()) || images_ != nullptr;
    if (!ready) {
      return Err(503, "Service Unavailable", "model service is not ready",
                 "server_error", "not_ready");
    }
    json::Value body = json::Value::object();
    body["status"] = "ready";
    if (backend_ != nullptr && backend_->ready()) {
      body["model"] = backend_->model_id();
    } else if (asr_ != nullptr && asr_->ready()) {
      body["model"] = asr_->model_id();
    } else if (tts_ != nullptr && tts_->ready()) {
      body["model"] = tts_->model_id();
    } else if (images_ != nullptr) {
      body["model"] = images_->model_id();
    } else {
      body["model"] = "minimax-h3";
    }
    return Ok(body);
  }
  // Clients of the /api/* dialect ask here whether a server is there at all.
  if (req.method == "GET" && req.path == "/") {
    return {.status = 200,
            .reason = "OK",
            .body = "Super Roc is running",
            .headers = {{"Content-Type", "text/plain; charset=utf-8"}}};
  }
  if (!IsAuthorized(req, api_key_hash_)) {
    auto response = Err(401, "Unauthorized", "missing or invalid API key",
                        "authentication_error", "invalid_api_key");
    response.headers.emplace_back("WWW-Authenticate", "Bearer");
    return response;
  }
  if (options_.loom_handler)
    return options_.loom_handler(req);
  if (req.method == "GET" &&
      (req.path == "/v1/models" || req.path == "/models")) {
    return ListModels(backend_.get(), video_jobs_.get(), tts_.get(), asr_.get(),
                      images_.get());
  }
  if (req.method == "GET" && (req.path.starts_with("/v1/models/") ||
                              req.path.starts_with("/models/"))) {
    // One entry of the model list, by id (ids may hold ':' and '/').
    const std::string id =
        UrlDecode(req.path.substr(req.path.find("/models/") + 8));
    const HttpResponse list = ListModels(backend_.get(), video_jobs_.get(),
                                         tts_.get(), asr_.get(), images_.get());
    const json::Value all = json::parse(list.body);
    if (const json::Value* data = all.find("data");
        data != nullptr && data->is_array()) {
      for (const json::Value& entry : data->items()) {
        if (entry.member_str("id") == id) {
          return {.status = 200, .reason = "OK", .body = entry.dump()};
        }
      }
    }
    const std::string message = "The model '" + id + "' does not exist";
    return Err(404, "Not Found", message.c_str(), "invalid_request_error",
               "model_not_found");
  }
  if (req.path == "/v1/images/generations" || req.path == "/v1/images/edits") {
    if (!images_)
      return Err(503, "Service Unavailable", "image service is not configured",
                 "server_error", "image_service_unavailable");
    return HandleImageApiRequest(req, *images_);
  }
  if (req.path == "/v1/audio/speech/stream") {
    if (!tts_ || !tts_->ready() || tts_->read_aloud())
      return Err(503, "Service Unavailable", "TTS is not configured",
                 "server_error", "tts_service_unavailable");
    return HandleTtsWebSocket(req, *tts_);
  }
  if (req.path == "/v1/realtime") {
    if (!asr_ || !asr_->ready())
      return Err(503, "Service Unavailable", "ASR is not configured",
                 "server_error", "asr_service_unavailable");
    return HandleAsrWebSocket(req, *asr_);
  }
  if (IsVideoApiPath(req.path)) {
    if (video_jobs_ == nullptr || !video_jobs_->ready()) {
      return Err(503, "Service Unavailable",
                 "MiniMax H3 video service is not configured", "server_error",
                 "video_service_unavailable");
    }
    return HandleVideoApiRequest(req, *video_jobs_);
  }
  if (IsAudioTtsApiPath(req.path)) {
    if (tts_ == nullptr || !tts_->ready()) {
      return Err(503, "Service Unavailable",
                 "Qwen3-TTS audio service is not configured", "server_error",
                 "tts_service_unavailable");
    }
    return HandleAudioTtsApiRequest(req, *tts_);
  }
  if (IsAudioAsrApiPath(req.path)) {
    if (asr_ == nullptr || !asr_->ready()) {
      return Err(503, "Service Unavailable",
                 "Qwen3-ASR service is not configured", "server_error",
                 "asr_service_unavailable");
    }
    return HandleAudioAsrApiRequest(req, *asr_);
  }
  for (const auto& entry : routes_) {
    if (entry.first.first == req.method && entry.first.second == req.path) {
      if (req.method == "POST" && device_lost()) {
        auto lost = DeviceLost();
        return IsAnthropicApiPath(req.path) ? ToAnthropicError(std::move(lost))
                                            : lost;
      }
      return entry.second(req, *backend_);
    }
  }
  return Err(404, "Not Found", "no route for this path",
             "invalid_request_error", "not_found");
}

bool HttpServer::device_lost() {
  if (backend_ == nullptr || !backend_->device_lost())
    return false;
  if (options_.on_device_lost &&
      !device_lost_reported_.exchange(true, std::memory_order_acq_rel)) {
    try {
      options_.on_device_lost();
    } catch (const std::exception& error) {
      Logger::Error("server", "event=device_lost_hook_failed reason=" +
                                  std::string(error.what()));
    }
  }
  return true;
}

void HttpServer::handle_connection(int client_fd) {
  const struct timeval tv{120, 0};
  // Some systems pass O_NONBLOCK from the listener to accepted sockets.
  // Workers use bounded blocking writes, including after a short send.
  const int flags = ::fcntl(client_fd, F_GETFL, 0);
  if (flags < 0 ||
      ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0 ||
      ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0 ||
      ((flags & O_NONBLOCK) != 0 &&
       ::fcntl(client_fd, F_SETFL, flags & ~O_NONBLOCK) != 0)) {
    Logger::Warn("server", "event=connection_dropped reason=socket_setup");
    return;
  }

  const auto start_time = std::chrono::steady_clock::now();
  HttpRequest req;
  static std::atomic<std::uint64_t> next_request{0};
  if (auto peer = PeerAddress(client_fd); !peer.empty())
    req.client_id = std::move(peer);
  req.request_id = "r" + std::to_string(next_request.fetch_add(1) + 1);
  // Set for routes `--trace` records; `traced_stream` collects the body bytes
  // a streaming reply delivered.
  bool traced = false;
  std::string traced_stream;
  bool response_started = false;
  bool http11 = false;
  int response_status = 0;
  // Set when the reply answers a request whose declared body was never
  // read: the bytes are still queued, and closing would reset them away.
  bool unread_request_bytes = false;
  const auto elapsed_ms = [&] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start_time)
        .count();
  };
  // A failure after a stream started keeps the bytes it already delivered.
  const auto trace_failure = [&](const HttpResponse& error) {
    if (traced)
      TraceResponse(
          req.request_id, response_started ? response_status : error.status,
          response_started ? "stream_error" : "failed", response_started,
          response_started ? traced_stream : error.body);
  };
  // Generation submitted on this thread, by the handler or by a stream body
  // that defers it, names this request in its trace record.
  const Trace::RequestScope trace_scope(req.request_id);
  try {
    bool ok = false;
    bool payload_too_large = false;
    std::optional<std::string> refusal;
    {
      std::string buffer;
      // Headers must arrive within header_deadline.
      if (ReadUntil(buffer, client_fd, "\r\n\r\n",
                    start_time + options_.header_deadline,
                    options_.max_header_bytes)) {
        // ReadUntil over-reads: `buffer` holds the headers, the blank line, and
        // possibly some body bytes already. Split at the blank line and carry
        // the over-read body bytes forward so we only read the remainder from
        // the socket.
        const auto delim_pos = buffer.find("\r\n\r\n");
        const std::string headers = buffer.substr(0, delim_pos);
        std::string body = buffer.substr(delim_pos + 4);

        const auto eol = headers.find("\r\n");
        const std::string line =
            (eol == std::string::npos) ? headers : headers.substr(0, eol);
        std::istringstream ls(line);
        std::string target;
        std::string version;
        std::string extra;
        ls >> req.method >> target >> version;
        http11 = version == "HTTP/1.1";
        bool valid_headers = !req.method.empty() && target.starts_with('/') &&
                             (version == "HTTP/1.0" || version == "HTTP/1.1") &&
                             !(ls >> extra);
        const auto qpos = target.find('?');
        if (qpos != std::string::npos) {
          req.query = target.substr(qpos + 1);
          req.path = target.substr(0, qpos);
        } else {
          req.path = target;
        }

        std::size_t cursor =
            eol == std::string::npos ? headers.size() : eol + 2;
        // Bound the number of header lines.
        std::size_t header_count = 0;
        while (cursor < headers.size()) {
          ++header_count;
          if (header_count > options_.max_header_count) {
            valid_headers = false;
          }
          const std::size_t next = headers.find("\r\n", cursor);
          const std::size_t line_end =
              next == std::string::npos ? headers.size() : next;
          const std::string_view header_line(headers.data() + cursor,
                                             line_end - cursor);
          const std::size_t colon = header_line.find(':');
          // RFC 9112 5.1: reject whitespace before the colon and obsolete
          // line folding instead of storing a name no lookup would match.
          const auto token = [](char c) {
            return std::isalnum(static_cast<unsigned char>(c)) != 0 ||
                   std::string_view("!#$%&'*+-.^_`|~").find(c) !=
                       std::string_view::npos;
          };
          if (colon != std::string_view::npos && colon > 0 &&
              std::ranges::all_of(header_line.substr(0, colon), token)) {
            std::string name(header_line.substr(0, colon));
            std::string_view raw_value = header_line.substr(colon + 1);
            while (!raw_value.empty() &&
                   std::isspace(
                       static_cast<unsigned char>(raw_value.front())) != 0) {
              raw_value.remove_prefix(1);
            }
            while (!raw_value.empty() &&
                   std::isspace(static_cast<unsigned char>(raw_value.back())) !=
                       0) {
              raw_value.remove_suffix(1);
            }
            req.headers.emplace_back(std::move(name), std::string(raw_value));
          } else {
            valid_headers = false;
          }
          if (next == std::string::npos) {
            break;
          }
          cursor = next + 2;
        }

        const auto parsed_length = ParseContentLength(req);
        const std::size_t content_length = parsed_length.value_or(0);
        const std::size_t remaining =
            content_length > body.size() ? content_length - body.size() : 0;
        if (!valid_headers || !parsed_length.has_value()) {
          ok = false;
        } else if (content_length > options_.max_request_body_bytes) {
          payload_too_large = true;
        } else if ((refusal = host_check_.Refusal(req.headers)) ||
                   (remaining > 0 && !AnswersWithoutKey(req) &&
                    !IsAuthorized(req, api_key_hash_))) {
          // The answer will be 403 or 401: do not wait for the body or keep it.
          ok = true;
          unread_request_bytes = true;
          body.clear();
        } else if (content_length > 0) {
          if (remaining > 0) {
            ok = (!http11 || !ExpectsContinue(req) ||
                  SendAll(client_fd, "HTTP/1.1 100 Continue\r\n\r\n")) &&
                 ReadBody(body, client_fd, content_length,
                          start_time + options_.header_deadline,
                          options_.body_min_bytes_per_second);
          } else {
            ok = true;
          }
          if (body.size() > content_length) {
            body.resize(content_length);
          }
        } else {
          ok = true;
          if (!IsWebSocketUpgrade(req))
            body.clear();
        }
        if (ok) {
          req.body = std::move(body);
          req.is_cancelled = [client_fd] {
            return IsPeerDisconnected(client_fd);
          };
        }
      }
    }

    // Successful health/metrics polling and video status polling stay quiet at
    // the default level. Under --log-level=debug they become visible, because
    // "is anything actually arriving?" is the first question an operator asks
    // when a client reports a hang.
    const bool log_request =
        req.method == "POST" || req.method == "DELETE" ||
        req.path == "/v1/models" || req.path.ends_with("/content") ||
        req.path == "/v1/realtime" || req.path == "/v1/audio/speech/stream";
    const LogLevel request_level =
        log_request ? LogLevel::kInfo : LogLevel::kDebug;
    // The tier check subsumes the method test: receipt lines are kInfo for
    // the methods above and kDebug otherwise, so a quiet tier that discards
    // the line also skips the concatenation that would build it.
    if (ok && Logger::Enabled(request_level)) {
      Logger::Log(request_level, "http",
                  "request=" + req.request_id + " event=received method=" +
                      req.method + " path=" + req.path +
                      " body_bytes=" + std::to_string(req.body.size()));
    }

    HttpResponse resp;
    if (payload_too_large) {
      // The declared body was never read; drain it before the worker closes.
      unread_request_bytes = true;
      resp = Err(413, "Payload Too Large", "request body is too large",
                 "invalid_request_error", "payload_too_large");
    } else if (!ok) {
      // Invalid framing may leave request bytes queued as well.
      unread_request_bytes = true;
      resp = Err(400, "Bad Request", "malformed request",
                 "invalid_request_error", "bad_request");
    } else if (refusal) {
      resp = Err(403, "Forbidden", refusal->c_str(), "invalid_request_error",
                 "host_not_allowed");
      if (IsAnthropicApiPath(req.path))
        resp = ToAnthropicError(std::move(resp));
    } else if (req.method == "OPTIONS") {
      resp = {.status = 204, .reason = "No Content"};
      // Browser clients send headers of their own (`x-api-key`,
      // `x-stainless-...`): the page that --cors-origin lets in may send the
      // ones it asks for.
      if (const auto asked = req.header("access-control-request-headers");
          !options_.cors_origin.empty() && IsHeaderNameList(asked))
        resp.headers.emplace_back("Access-Control-Allow-Headers", asked);
    } else {
      // A client without the API key cannot write into the trace.
      traced = Trace::Enabled() && IsTracedRoute(req) &&
               IsAuthorized(req, api_key_hash_);
      if (traced) {
        TraceRequest(req);
      }
      // HEAD asks for the head of what GET would answer.
      const bool head = req.method == "HEAD" &&
                        (req.path == "/" || req.path == "/api/version" ||
                         req.path == "/api/tags");
      if (head)
        req.method = "GET";
      resp = handle_request(req);
      if (head)
        req.method = "HEAD";
    }

    resp.headers.emplace_back("X-Request-ID", req.request_id);
    response_status = resp.status;
    bool connected = true;
    if (resp.websocket) {
      response_started = true;
      connected = SendAll(client_fd, BuildResponseHead(resp, std::nullopt,
                                                       options_.cors_origin));
      if (connected) {
        WebSocket socket(client_fd, std::move(req.body));
        resp.websocket(socket);
      }
    } else if (resp.streaming_body) {
      const bool chunked = http11 && !HasHeader(resp, "content-length");
      if (chunked)
        resp.headers.emplace_back("Transfer-Encoding", "chunked");
      const auto head =
          BuildResponseHead(resp, std::nullopt, options_.cors_origin);
      if (IsEventStream(resp)) {
        // SSE events are small and latency-sensitive; disable Nagle so each
        // chunk leaves without delay. Best effort: ignored for non-TCP test
        // fds.
        int nodelay = 1;
        (void)::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay,
                           sizeof(nodelay));
      }
      if (!resp.defer_stream_headers) {
        response_started = true;
        connected = SendAll(client_fd, head);
      }
      if (connected) {
        std::mutex write_mutex;
        std::condition_variable_any write_cv;
        auto last_write = std::chrono::steady_clock::now();
        const auto send_body = [&](std::string_view chunk) {
          const std::lock_guard lock(write_mutex);
          if (!connected)
            return false;
          if (!response_started) {
            response_started = true;
            connected = chunked ? SendChunk(client_fd, chunk, head)
                                : SendAll(client_fd, head + std::string(chunk));
            write_cv.notify_all();
          } else {
            connected = chunked ? SendChunk(client_fd, chunk)
                                : SendAll(client_fd, chunk);
          }
          if (connected && !chunk.empty()) {
            last_write = std::chrono::steady_clock::now();
            if (traced)
              traced_stream.append(chunk);
          }
          return connected;
        };
        std::jthread heartbeat;
        if (IsEventStream(resp) &&
            options_.sse_heartbeat_interval.count() > 0) {
          heartbeat = std::jthread([&](std::stop_token stop) {
            std::unique_lock lock(write_mutex);
            write_cv.wait(lock, stop,
                          [&] { return response_started || !connected; });
            while (!stop.stop_requested() && connected) {
              const auto deadline =
                  last_write + options_.sse_heartbeat_interval;
              // Stop-aware waiting cannot miss a stop requested just before
              // sleeping. Ordinary writes only move the deadline; they need
              // not wake a second thread for every generated token.
              write_cv.wait_until(lock, stop, deadline,
                                  [&] { return !connected; });
              if (!stop.stop_requested() && connected &&
                  std::chrono::steady_clock::now() >=
                      last_write + options_.sse_heartbeat_interval) {
                // The default SSE comment carries bytes without changing the
                // API event stream. A handler may supply a no-op data chunk
                // instead for proxies that drop comment lines.
                const std::string_view payload =
                    resp.sse_heartbeat_payload.empty()
                        ? std::string_view(": ping\n\n")
                        : std::string_view(resp.sse_heartbeat_payload);
                connected = chunked ? SendChunk(client_fd, payload)
                                    : SendAll(client_fd, payload);
                last_write = std::chrono::steady_clock::now();
                if (traced && connected)
                  traced_stream.append(payload);
              }
            }
          });
        }
        resp.streaming_body(send_body);
        heartbeat.request_stop();
        if (heartbeat.joinable())
          heartbeat.join();
        // An SSE error is a complete protocol response. A failed raw PCM
        // stream must remain incomplete, or it looks like valid shorter audio.
        if (connected && response_started && chunked &&
            (!resp.stream_log || resp.stream_log->error_code.empty() ||
             resp.stream_log->error_event_sent))
          connected = SendAll(client_fd, "0\r\n\r\n");
      }
    } else {
      const auto payload =
          req.method == "HEAD"
              ? BuildResponseHead(resp, resp.body.size(), options_.cors_origin)
              : BuildResponse(resp, options_.cors_origin);
      response_started = true;
      connected = SendAll(client_fd, payload);
      if (unread_request_bytes)
        DrainRequestBytes(client_fd, std::chrono::seconds(10));
    }
    std::string outcome = connected ? "completed" : "disconnected";
    if (resp.stream_log) {
      resp.log_details = resp.stream_log->details;
      if (!resp.stream_log->error_code.empty()) {
        outcome = "stream_error";
        resp.log_details += " error_code=" + resp.stream_log->error_code;
      }
    }
    if (resp.status >= 400) {
      try {
        const auto body = json::parse(resp.body);
        if (const auto* error = body.find("error"))
          resp.log_details += " error_code=" + error->member_str("code");
      } catch (const std::exception&) {
        // The status remains useful for an endpoint returning a non-JSON error.
      }
    }
    if (Logger::Enabled(request_level) || resp.status >= 400 || !connected) {
      Logger::LogRequest(req.request_id, req.method, req.path, resp.status,
                         elapsed_ms(), resp.log_details, outcome,
                         request_level);
    }
    if (traced) {
      const bool stream = static_cast<bool>(resp.streaming_body);
      TraceResponse(req.request_id, resp.status, outcome, stream,
                    stream ? traced_stream : resp.body);
    }
  } catch (const TextGenerationError& exception) {
    const auto duration_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start_time)
                                 .count();
    const char* reason = "Service Unavailable";
    if (exception.http_status() == 408) {
      reason = "Request Timeout";
    } else if (exception.http_status() == 429) {
      reason = "Too Many Requests";
    } else if (exception.http_status() == 400) {
      reason = "Bad Request";
    }
    HttpResponse resp =
        Err(exception.http_status(), reason, exception.what(),
            exception.http_status() == 400 ? "invalid_request_error"
                                           : "server_error",
            exception.stable_code());
    // Generation failures on the Messages routes must keep the
    // Anthropic {"type":"error",...} shape, not the OpenAI one above.
    if (IsAnthropicApiPath(req.path))
      resp = ToAnthropicError(std::move(resp));
    resp.headers.emplace_back("X-Request-ID", req.request_id);
    if (exception.retryable()) {
      resp.headers.emplace_back("Retry-After", "1");
    }
    Logger::LogRequest(req.request_id, req.method, req.path,
                       response_started ? response_status : resp.status,
                       duration_ms,
                       std::string("error_code=") + exception.stable_code(),
                       response_started ? "stream_error" : "failed");
    trace_failure(resp);
    if (!response_started)
      (void)SendAll(client_fd, BuildResponse(resp, options_.cors_origin));
  } catch (const std::exception& e) {
    const auto duration_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start_time)
                                 .count();
    const char* message = *e.what() ? e.what() : "generation failed";
    // Retain the cause in logs; the client gets only the fixed text below,
    // never the exception message.
    Logger::Error("http", "request=" + req.request_id +
                              " event=server_exception reason=" + message);
    HttpResponse resp =
        Err(500, "Internal Server Error", "internal server error",
            "internal_error", "server_exception");
    // Same Anthropic-shape rule as generation failures above.
    if (IsAnthropicApiPath(req.path))
      resp = ToAnthropicError(std::move(resp));
    resp.headers.emplace_back("X-Request-ID", req.request_id);
    Logger::LogRequest(req.request_id, req.method, req.path,
                       response_started ? response_status : resp.status,
                       duration_ms, "error_code=server_exception",
                       response_started ? "stream_error" : "failed");
    trace_failure(resp);
    if (!response_started)
      (void)SendAll(client_fd, BuildResponse(resp, options_.cors_origin));
  } catch (...) {
    const auto duration_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start_time)
                                 .count();
    HttpResponse resp =
        Err(500, "Internal Server Error", "unknown server error",
            "internal_error", "server_exception");
    // Same Anthropic-shape rule as generation failures above.
    if (IsAnthropicApiPath(req.path))
      resp = ToAnthropicError(std::move(resp));
    resp.headers.emplace_back("X-Request-ID", req.request_id);
    Logger::LogRequest(req.request_id, req.method, req.path,
                       response_started ? response_status : resp.status,
                       duration_ms, "error_code=server_exception",
                       response_started ? "stream_error" : "failed");
    trace_failure(resp);
    if (!response_started)
      (void)SendAll(client_fd, BuildResponse(resp, options_.cors_origin));
  }
  // Act on a loss found by this request now, not at the next health probe.
  (void)device_lost();
}

}  // namespace superroc::server
