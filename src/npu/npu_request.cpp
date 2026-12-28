#include "src/npu/npu_request.hpp"

#include <charconv>
#include <cstdio>
#include <fstream>
#include <string_view>

#include "src/core/env.hpp"

namespace superroc::npu {
namespace {

std::string_view Text(const char* name) {
  const char* e = ::superroc::core::GetEnv(name);
  return e != nullptr ? e : "";
}

}  // namespace

bool UnofferedPathRequested(const char* name) {
  return Text(name) == "1";
}

std::optional<NpuRequest> ReadNpuRequest(std::string* why) {
  const std::string_view mode = Text("SUPERROC_NPU");
  if (mode.empty() || mode == "off") {
    *why = "off";
    return std::nullopt;
  }
  if (mode != "on" && mode != "auto") {
    *why = "SUPERROC_NPU must be off, auto or on";
    return std::nullopt;
  }
  NpuRequest request;
  request.programs = Text("SUPERROC_NPU_DIR");
  if (request.programs.empty()) {
    *why = "no program files (SUPERROC_NPU_DIR)";
    return std::nullopt;
  }
  request.facts = ReadPlatformFacts();
  const OverlapVerdict verdict = MayOverlapNpuAndGpu(request.facts);
  if (verdict != OverlapVerdict::Allowed &&
      Text("SUPERROC_NPU_PLUGIN").empty()) {
    *why = VerdictExplanation(verdict);
    return std::nullopt;
  }
  request.keep_free =
      std::size_t{NumberFromEnv("SUPERROC_NPU_KEEP_FREE_GIB", 20, 1, 1024)}
      << 30;
  return request;
}

std::uint32_t NumberFromEnv(const char* name, std::uint32_t fallback,
                            std::uint32_t low, std::uint32_t high) {
  const std::string_view text = Text(name);
  if (text.empty()) {
    return fallback;
  }
  std::uint32_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc() && end == text.data() + text.size() &&
                 value >= low && value <= high
             ? value
             : 0;
}

std::size_t AvailableMemory() {
  std::ifstream info("/proc/meminfo");
  for (std::string word; info >> word;) {
    if (word == "MemAvailable:") {
      std::size_t kib = 0;
      info >> kib;
      return kib * 1024;
    }
  }
  return 0;
}

std::string Gib(std::size_t bytes) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.1f GiB",
                static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
  return text;
}

}  // namespace superroc::npu
