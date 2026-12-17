#ifndef SUPERROC_CORE_SPEC_REQUEST_TAG_HPP_
#define SUPERROC_CORE_SPEC_REQUEST_TAG_HPP_

#include <string>
#include <string_view>
#include <utility>

namespace superroc::core {

/// The request id this thread is decoding for, empty when none. The text
/// scheduler binds it around a request's decode step; speculative round traces
/// (SUPERROC_SPEC_TRACE) print it so they join the server's per-request
/// records.
inline std::string& SpecRequestTagSlot() {
  thread_local std::string tag;
  return tag;
}

/// The bound id, or "-" when none is bound.
[[nodiscard]] inline const char* SpecRequestTag() {
  const std::string& tag = SpecRequestTagSlot();
  return tag.empty() ? "-" : tag.c_str();
}

class SpecRequestTagScope {
public:
  explicit SpecRequestTagScope(std::string_view id)
      : previous_(std::exchange(SpecRequestTagSlot(), std::string(id))) {}
  ~SpecRequestTagScope() { SpecRequestTagSlot() = std::move(previous_); }
  SpecRequestTagScope(const SpecRequestTagScope&) = delete;
  SpecRequestTagScope& operator=(const SpecRequestTagScope&) = delete;

private:
  std::string previous_;
};

}  // namespace superroc::core

#endif  // SUPERROC_CORE_SPEC_REQUEST_TAG_HPP_
