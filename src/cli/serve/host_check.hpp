#ifndef SUPERROC_CLI_SERVE_HOST_CHECK_HPP_
#define SUPERROC_CLI_SERVE_HOST_CHECK_HPP_

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superroc::server {

/// Keeps the pages of other web sites away from a server on this machine. A
/// browser sends what a page asks for to localhost as well, and a site can
/// give its own name the address 127.0.0.1. The headers Origin and Host tell
/// such a request from one of a program or of a page of this machine.
class HostCheck {
public:
  /// On only for a server on a loopback address without a key: elsewhere the
  /// names are not known, and a page does not have the key. `allowed` holds
  /// further names; "*" turns the check off, as `cors_origin` "*" does.
  HostCheck(const std::string& listen_address, bool has_key,
            std::string_view cors_origin,
            const std::vector<std::string>& allowed);

  [[nodiscard]] bool on() const noexcept { return on_; }

  /// Why a request with these headers is refused, nothing when it is let in.
  [[nodiscard]] std::optional<std::string> Refusal(
      std::span<const std::pair<std::string, std::string>> headers) const;

private:
  [[nodiscard]] bool Allowed(std::string_view name) const;

  bool on_{false};
  std::string cors_origin_;
  std::vector<std::string> allowed_;
};

/// The names of a comma-separated list, nothing when one is empty or holds a
/// space or a control character.
std::optional<std::vector<std::string>> ParseAllowedHosts(
    std::string_view list);

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_HOST_CHECK_HPP_
