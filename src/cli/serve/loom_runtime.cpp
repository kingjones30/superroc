#include "src/cli/serve/loom_runtime.hpp"

#include <curl/curl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/json.hpp"

namespace superroc::server {
namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;
using json::Value;
constexpr std::string_view kChat = "/v1/chat/completions";
constexpr std::string_view kCount = "/v1/chat/completions/input_tokens";

std::string Reason(int status) {
  switch (status) {
    case 200:
      return "OK";
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 413:
      return "Payload Too Large";
    case 422:
      return "Unprocessable Content";
    case 429:
      return "Too Many Requests";
    case 500:
      return "Internal Server Error";
    case 501:
      return "Not Implemented";
    case 502:
      return "Bad Gateway";
    case 503:
      return "Service Unavailable";
    case 504:
      return "Gateway Timeout";
    default:
      return "Loom response";
  }
}

HttpResponse Error(int status, std::string code, std::string message) {
  Value body = Value::object();
  body["error"]["code"] = std::move(code);
  body["error"]["message"] = std::move(message);
  body["error"]["type"] =
      status >= 500 ? "server_error" : "invalid_request_error";
  HttpResponse out;
  out.status = status;
  out.reason = Reason(status);
  out.body = body.dump();
  return out;
}

HttpResponse Unavailable() {
  return Error(503, "loom_unavailable",
               "Loom worker is unavailable or not ready");
}

// One curl transfer per inbound request. Stop at the first SSE bytes so
// request validation errors still have their real HTTP status. Resume on
// the same request thread when HttpServer is ready to write the stream.
class Exchange {
public:
  ~Exchange() {
    if (multi_ && easy_)
      (void)curl_multi_remove_handle(multi_, easy_);
    if (easy_)
      curl_easy_cleanup(easy_);
    if (multi_)
      curl_multi_cleanup(multi_);
    curl_slist_free_all(headers_);
  }
  Exchange() = default;
  Exchange(const Exchange&) = delete;
  Exchange& operator=(const Exchange&) = delete;

  bool Start(const std::string& socket, const std::string& path,
             const HttpRequest* req, bool stream) {
    if (!easy_ || !multi_)
      return false;
    wants_stream_ = stream;
    const std::string url = "http://localhost" + path;
    // Refuse proxy environment and redirects. Only the internal Unix socket
    // and fixed routes chosen by the handler are reachable.
    if (curl_easy_setopt(easy_, CURLOPT_URL, url.c_str()) ||
        curl_easy_setopt(easy_, CURLOPT_UNIX_SOCKET_PATH, socket.c_str()) ||
        curl_easy_setopt(easy_, CURLOPT_PROXY, "") ||
        curl_easy_setopt(easy_, CURLOPT_FOLLOWLOCATION, 0L) ||
        curl_easy_setopt(easy_, CURLOPT_NOSIGNAL, 1L) ||
        curl_easy_setopt(easy_, CURLOPT_CONNECTTIMEOUT_MS, 1000L) ||
        curl_easy_setopt(easy_, CURLOPT_TIMEOUT, req ? 1800L : 3L) ||
        curl_easy_setopt(easy_, CURLOPT_WRITEFUNCTION, Write) ||
        curl_easy_setopt(easy_, CURLOPT_WRITEDATA, this))
      return false;
    if (req) {
      cancelled_ = req->is_cancelled;
      headers_ = curl_slist_append(nullptr, "Content-Type: application/json");
      if (!headers_ || curl_easy_setopt(easy_, CURLOPT_HTTPHEADER, headers_) ||
          curl_easy_setopt(easy_, CURLOPT_POSTFIELDSIZE_LARGE,
                           static_cast<curl_off_t>(req->body.size())) ||
          curl_easy_setopt(easy_, CURLOPT_COPYPOSTFIELDS, req->body.c_str()))
        return false;
    }
    return curl_multi_add_handle(multi_, easy_) == CURLM_OK && Pump();
  }

  void Stream(const HttpResponse::BodyWriter& writer,
              HttpResponse::StreamLog& log) {
    writer_ = &writer;
    paused_ = false;
    const bool ok =
        curl_easy_pause(easy_, CURLPAUSE_CONT) == CURLE_OK && Pump();
    writer_ = nullptr;
    if (!ok || !done_) {
      log.error_code = "loom_incomplete_stream";
      if (!disconnected_ && !done_)
        log.error_event_sent = writer(
            "\n\ndata: {\"error\":{\"code\":\"loom_incomplete_stream\","
            "\"message\":\"Loom stream interrupted\"}}\n\ndata: [DONE]\n\n");
    }
  }

  HttpResponse response;
  bool paused() const { return paused_; }

private:
  bool Pump() {
    for (;;) {
      if (cancelled_ && cancelled_()) {
        disconnected_ = true;
        return false;
      }
      int running = 0;
      if (curl_multi_perform(multi_, &running) != CURLM_OK)
        return false;
      if (paused_)
        return true;
      if (!running) {
        int count = 0;
        auto* msg = curl_multi_info_read(multi_, &count);
        long status = 0;
        if (!msg || msg->msg != CURLMSG_DONE || msg->data.result != CURLE_OK ||
            curl_easy_getinfo(easy_, CURLINFO_RESPONSE_CODE, &status) ||
            (status != 200 && (status < 400 || status > 599)))
          return false;
        response.status = static_cast<int>(status);
        response.reason = Reason(response.status);
        return true;
      }
      int active = 0;
      if (curl_multi_wait(multi_, nullptr, 0, 100, &active) != CURLM_OK)
        return false;
    }
  }

  static size_t Write(char* data, size_t size, size_t count,
                      void* opaque) noexcept {
    auto& x = *static_cast<Exchange*>(opaque);
    const size_t n = size * count;
    try {
      long status = 0;
      if (curl_easy_getinfo(x.easy_, CURLINFO_RESPONSE_CODE, &status))
        return 0;
      if (x.wants_stream_ && status == 200) {
        if (!x.writer_) {
          char* type = nullptr;
          if (curl_easy_getinfo(x.easy_, CURLINFO_CONTENT_TYPE, &type) ||
              !type || !std::string_view(type).starts_with("text/event-stream"))
            return 0;
          x.paused_ = true;
          return CURL_WRITEFUNC_PAUSE;
        }
        if (!(*x.writer_)(std::string_view(data, n))) {
          x.disconnected_ = true;
          return 0;
        }
        x.tail_.append(data, n);
        x.done_ |= x.tail_.find("\ndata: [DONE]\n\n") != std::string::npos ||
                   x.tail_.find("\ndata: [DONE]\r\n\r\n") != std::string::npos;
        if (x.tail_.size() > 32)
          x.tail_.erase(0, x.tail_.size() - 32);
      } else {
        if (n > 32 * 1024 * 1024 - x.response.body.size())
          return 0;
        x.response.body.append(data, n);
      }
      return n;
    } catch (...) {
      return 0;
    }
  }

  CURL* easy_ = curl_easy_init();
  CURLM* multi_ = curl_multi_init();
  curl_slist* headers_ = nullptr;
  TextGenerationBackend::CancellationCheck cancelled_;
  const HttpResponse::BodyWriter* writer_ = nullptr;
  bool wants_stream_ = false, paused_ = false, disconnected_ = false,
       done_ = false;
  std::string tail_{"\n"};
};

void CheckCard(const fs::path& path) {
  if (!fs::is_regular_file(path) || fs::file_size(path) > 16 * 1024 * 1024)
    throw std::runtime_error("expected a local Loom card up to 16 MiB");
  std::ifstream in(path);
  const auto card =
      json::parse(std::string(std::istreambuf_iterator<char>(in), {}));
  const auto* model = card.find("model");
  const auto* services = card.find("services");
  if (card.member_double("schema_version") != 1 || !model ||
      model->member_str("id").empty() || !services)
    throw std::runtime_error(
        "expected an installed Loom model.json card (schema 1)");
  for (const auto& [name, service] : services->members()) {
    if (service.member_str("kind") != "text")
      continue;
    const double abi = service.member_double("version", -1);
    if (!service.contains("version") || abi == 1 || abi == 2)
      return;
  }
  throw std::runtime_error(
      "Loom card needs a text service compatible with ABI 1 or 2");
}

class Worker {
public:
  ~Worker() {
    if (pid_ > 0 && !Exited()) {
      (void)kill(pid_, SIGTERM);
      for (int i = 0; i < 100 && !Exited(); ++i)
        std::this_thread::sleep_for(20ms);
      if (pid_ > 0) {
        (void)kill(pid_, SIGKILL);
        while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {
        }
      }
    }
    if (!socket_.empty())
      (void)unlink(socket_.c_str());
    if (!dir_.empty())
      (void)rmdir(dir_.c_str());
  }

  void Start(const LoomOptions& options) {
    if (options.device != "amdgpu" && options.device != "task")
      throw std::runtime_error("--loom-device expects amdgpu or task");
    if (options.model.empty() || !options.executable.is_absolute())
      throw std::runtime_error(
          "--model and an absolute --loom-serve path are required");
    const auto model = fs::canonical(fs::is_directory(options.model)
                                         ? options.model / "model.json"
                                         : options.model);
    CheckCard(model);
    const auto exe = fs::canonical(options.executable);
    const auto relative = exe.lexically_relative(model.parent_path());
    if (!fs::is_regular_file(exe) || access(exe.c_str(), X_OK) != 0 ||
        relative.empty() || *relative.begin() != "..")
      throw std::runtime_error(
          "use an executable AMD loom-serve outside the package");
    if (options.preset.size() > 256 ||
        options.preset.find_first_of("\r\n") != std::string::npos)
      throw std::runtime_error("invalid Loom preset");
    static const auto init = curl_global_init(CURL_GLOBAL_DEFAULT);
    if (init != CURLE_OK)
      throw std::runtime_error("cannot initialize libcurl");
    char pattern[] = "/tmp/superroc-loom-XXXXXX";
    if (!mkdtemp(pattern))
      throw std::runtime_error("cannot create private Loom socket directory");
    dir_ = pattern;
    socket_ = dir_ + "/worker.sock";
    std::vector<std::string> args{
        exe.string(), "--model=" + model.string(), "--device=" + options.device,
        "--listen=unix:" + socket_, "--model_capacity=1"};
    if (options.device == "task") {
      args.push_back("--pool_backing=fixed");
      args.push_back("--workers=1");
    }
    if (!options.preset.empty())
      args.push_back("--preset=" + options.preset);
    std::vector<char*> argv;
    for (auto& a : args)
      argv.push_back(a.data());
    argv.push_back(nullptr);
    // Keep server API keys, Hub tokens and loader injection variables out.
    std::vector<std::string> environment{"PATH=/usr/bin:/bin",
                                         "PYTHONNOUSERSITE=1"};
    for (const char* key :
         {"HOME", "LANG", "XDG_CACHE_HOME", "ROCR_VISIBLE_DEVICES",
          "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"}) {
      if (const char* value = std::getenv(key))
        environment.push_back(std::string(key) + "=" + value);
    }
    std::vector<char*> envp;
    for (auto& e : environment)
      envp.push_back(e.data());
    envp.push_back(nullptr);
    pid_t child = -1;
    if (posix_spawn(&child, exe.c_str(), nullptr, nullptr, argv.data(),
                    envp.data()))
      throw std::runtime_error("cannot launch AMD loom-serve");
    pid_ = child;
    const auto deadline = std::chrono::steady_clock::now() + 300s;
    while (std::chrono::steady_clock::now() < deadline) {
      if (Exited())
        throw std::runtime_error("loom-serve exited during model loading");
      if (fs::is_socket(socket_)) {
        Exchange q;
        if (q.Start(socket_, "/v1/models", nullptr, false) &&
            q.response.status == 200) {
          const auto catalog = json::parse(q.response.body);
          const auto* data = catalog.find("data");
          if (!data || !data->is_array() || data->size() > 1)
            throw std::runtime_error("unexpected Loom catalog");
          if (data->size()) {
            const auto& entry = data->items().front();
            const auto* caps = entry.find("loom");
            id_ = entry.member_str("id");
            if (id_.empty() || !caps || caps->member_str("kind") != "text" ||
                caps->member_str("endpoint") != kChat)
              throw std::runtime_error(
                  "selected Loom preset is not a text chat service");
            tokenizer_ =
                caps->find("tokenize") && caps->find("tokenize")->as_bool();
            count_ = caps->find("input_tokens") &&
                     caps->find("input_tokens")->as_bool();
            return;
          }
        }
      }
      std::this_thread::sleep_for(100ms);
    }
    throw std::runtime_error(
        "Loom model preparation timed out after 300 seconds");
  }

  HttpResponse Handle(const HttpRequest& req) const;

private:
  bool Exited() {
    if (pid_ <= 0)
      return true;
    pid_t result;
    do {
      result = waitpid(pid_, nullptr, WNOHANG);
    } while (result < 0 && errno == EINTR);
    if (result == 0)
      return false;
    pid_ = -1;
    return true;
  }
  pid_t pid_ = -1;
  std::string dir_, socket_, id_;
  bool tokenizer_ = false, count_ = false;
};

bool TextMessages(const Value* messages) {
  if (!messages || !messages->is_array() || messages->size() == 0)
    return false;
  for (const auto& message : messages->items()) {
    const auto* content = message.find("content");
    if (!content || content->is_null() || content->is_string())
      continue;
    if (!content->is_array())
      return false;
    for (const auto& part : content->items())
      if (part.member_str("type") != "text")
        return false;
  }
  return true;
}

HttpResponse Worker::Handle(const HttpRequest& req) const {
  std::string route;
  bool streaming = false;
  if (req.method == "GET") {
    if (req.path == "/health" || req.path == "/healthz" ||
        req.path == "/v1/health")
      route = "/health";
    if (req.path == "/ready" || req.path == "/readyz" ||
        req.path == "/v1/ready")
      route = "/ready";
    if (req.path == "/v1/models" || req.path == "/models")
      route = "/v1/models";
  }
  const bool chat = req.path == kChat || req.path == kCount;
  const bool tokens = req.path == "/tokenize" || req.path == "/detokenize";
  if (req.method == "POST" && (chat || tokens)) {
    if ((req.path == kCount && !count_) || (tokens && !tokenizer_))
      return Error(501, "loom_capability_unavailable",
                   "Unsupported package operation");
    Value body;
    try {
      body = json::parse(req.body);
    } catch (const std::runtime_error&) {
      return Error(400, "invalid_json", "Expected a valid JSON request");
    }
    if (!body.is_object())
      return Error(400, "invalid_request", "Expected a JSON object");
    if ((chat || body.contains("model")) && body.member_str("model") != id_)
      return Error(404, "model_not_found", "Use the ID from /v1/models");
    if (chat && !TextMessages(body.find("messages")))
      return Error(400, "text_required", "Expected text-only messages");
    if (const auto* stream = body.find("stream");
        stream && !stream->is_null()) {
      if (!stream->is_bool() || (stream->as_bool() && req.path != kChat))
        return Error(400, "invalid_stream",
                     "Only chat completions support streaming");
      streaming = stream->as_bool();
    }
    if (chat && (body.member_double("n", 1) != 1 ||
                 (body.find("logprobs") && body.find("logprobs")->as_bool()) ||
                 body.member_double("top_logprobs") > 0))
      return Error(400, "unsupported_option",
                   "Loom chat requires n=1 and no logprobs");
    route = req.path;
  }
  if (route.empty())
    return Error(404, "unsupported_route",
                 "Route unavailable for Loom text packages");
  auto exchange = std::make_shared<Exchange>();
  if (!exchange->Start(socket_, route, req.method == "POST" ? &req : nullptr,
                       streaming))
    return Unavailable();
  if (!exchange->paused()) {
    if (streaming && exchange->response.status == 200)
      return Error(502, "missing_stream", "Loom returned no event stream");
    try {
      (void)json::parse(exchange->response.body);
    } catch (const std::runtime_error&) {
      return Error(502, "invalid_runtime_response", "Invalid Loom response");
    }
    return std::move(exchange->response);
  }
  HttpResponse out;
  out.headers = {{"Content-Type", "text/event-stream"},
                 {"Cache-Control", "no-cache"}};
  out.stream_log = std::make_shared<HttpResponse::StreamLog>();
  out.streaming_body =
      [exchange, log = out.stream_log](const HttpResponse::BodyWriter& writer) {
        exchange->Stream(writer, *log);
      };
  return out;
}

}  // namespace

std::function<HttpResponse(const HttpRequest&)> StartLoom(
    const LoomOptions& options) {
  auto worker = std::make_shared<Worker>();
  worker->Start(options);
  return [worker](const HttpRequest& req) { return worker->Handle(req); };
}

}  // namespace superroc::server
