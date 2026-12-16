#ifndef SUPERROC_CLI_SERVE_LOOM_RUNTIME_HPP_
#define SUPERROC_CLI_SERVE_LOOM_RUNTIME_HPP_

#include <filesystem>
#include <functional>
#include <string>

#include "src/cli/serve/http_server.hpp"

namespace superroc::server {

struct LoomOptions {
  std::filesystem::path model;
  std::filesystem::path executable;
  std::string preset;
  std::string device{"amdgpu"};
};

// Owns one local AMD SDK worker. The last reference shuts the worker down.
std::function<HttpResponse(const HttpRequest&)> StartLoom(const LoomOptions&);

}  // namespace superroc::server
#endif
