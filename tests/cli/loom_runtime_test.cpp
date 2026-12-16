#include "src/cli/serve/loom_runtime.hpp"

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace superroc::server;

void Check(bool ok, const char* detail) {
  if (!ok)
    throw std::runtime_error(detail);
}

int main(int argc, char** argv) {
  if (argc != 2)
    return 2;
  char path[] = "/tmp/superroc-loom-test-XXXXXX";
  Check(mkdtemp(path), "temporary directory");
  const fs::path dir(path);
  const fs::path model = dir / "model.json";
  setenv("HF_TOKEN", "fixture-secret", 1);
  try {
    for (int abi : {3, 1, 2}) {
      std::ofstream(model)
          << R"({"schema_version":1,"model":{"id":"local/text"},)"
             R"("services":{"chat":{"kind":"text","version":)"
          << abi << "}}}";
      LoomOptions opts{dir, fs::absolute(argv[1]), "chat"};
      if (abi == 2)
        opts.device = "task";
      if (abi == 3) {
        bool rejected = false;
        try {
          (void)StartLoom(opts);
        } catch (const std::runtime_error&) {
          rejected = true;
        }
        Check(rejected && !fs::exists(dir / "socket"), "unsupported ABI");
        continue;
      }
      auto handler = StartLoom(opts);
      std::string socket;
      std::ifstream(dir / "socket") >> socket;
      Check(fs::is_socket(socket), "socket start");
      auto request = [&](std::string route, std::string body = "") {
        HttpRequest req;
        req.method = body.empty() ? "GET" : "POST";
        req.path = route;
        req.body = body;
        req.headers = {{"Authorization", "Bearer secret"},
                       {"Cookie", "secret"}};
        return handler(req);
      };
      const std::string route = "/v1/chat/completions";
      const std::string prefix =
          R"({"model":"local/text","messages":[{"role":"user","content":"hi"}])";
      const auto stream = prefix + R"(,"stream":true)";
      Check(request("/v1/models").body.find("2048") != std::string::npos,
            "catalog");
      Check(request("/readyz").status == 200, "ready");
      Check(request("/v1/models/register", "{}").status == 404,
            "administration");
      Check(request(route, "{").status == 400, "malformed request");
      Check(request(route, R"({"model":"wrong"})").status == 404,
            "unknown model");
      Check(request(route, prefix + R"(,"n":2})").status == 400,
            "unsupported n");
      Check(request(route, prefix + "}").body.find("ok") != std::string::npos,
            "chat");
      Check(request("/tokenize", "{}").body.find("123") != std::string::npos,
            "tokenizer");
      Check(request("/detokenize", "{}").body.find("ok") != std::string::npos,
            "detokenize");
      Check(request(route + "/input_tokens", prefix + "}").status ==
                (abi == 2 ? 200 : 501),
            "input token capability");
      Check(request(route, stream + R"(,"max_tokens":9999})").status == 400,
            "before SSE");
      for (const int cap : {24, 33}) {
        auto out = request(
            route, stream + ",\"max_tokens\":" + std::to_string(cap) + "}");
        Check(out.status == 200 && out.streaming_body, "stream response");
        std::string body;
        int chunks = 0;
        out.streaming_body([&](std::string_view piece) {
          ++chunks;
          body.append(piece);
          return true;
        });
        Check(chunks >= 2 && body.find("Hi") != std::string::npos &&
                  body.ends_with("data: [DONE]\n\n"),
              "SSE chunks");
        Check((cap == 33) == out.stream_log->error_event_sent, "cut stream");
      }
      {
        auto out = request(route, stream + "}");
        out.streaming_body([](std::string_view) { return false; });
        Check(!out.stream_log->error_code.empty(), "disconnected");
      }
      handler = {};
      Check(!fs::exists(fs::path(socket).parent_path()),
            "private socket cleanup");
    }
    std::cout << "Loom CPU worker tests passed\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    fs::remove_all(dir);
    return 1;
  }
  fs::remove_all(dir);
  return 0;
}
