#include "src/cli/serve/host_check.hpp"

#include <arpa/inet.h>

#include <algorithm>
#include <cctype>

namespace superroc::server {
namespace {

std::string Lower(std::string_view text) {
  std::string lower(text);
  std::ranges::transform(lower, lower.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return lower;
}

// The name in `https://name:port/`, `name:port` or `[::1]:port`, in lower
// case and without the dot that may end a full name.
std::string NameOf(std::string_view text) {
  if (const auto scheme = text.find("://"); scheme != std::string_view::npos)
    text.remove_prefix(scheme + 3);
  text = text.substr(0, text.find('/'));
  if (text.starts_with('['))
    return Lower(text.substr(1, text.find(']') - 1));
  // More than one colon: an IPv6 address without its brackets.
  if (const auto colon = text.find(':');
      colon != std::string_view::npos && colon == text.rfind(':'))
    text = text.substr(0, colon);
  if (text.ends_with('.'))
    text.remove_suffix(1);
  return Lower(text);
}

bool IsAddress(const std::string& name) {
  in6_addr address{};
  return ::inet_pton(AF_INET, name.c_str(), &address) == 1 ||
         ::inet_pton(AF_INET6, name.c_str(), &address) == 1;
}

bool IsThisMachine(const std::string& name) {
  if (name == "localhost" || name.ends_with(".localhost"))
    return true;
  in_addr ipv4{};
  if (::inet_pton(AF_INET, name.c_str(), &ipv4) == 1)
    return ntohl(ipv4.s_addr) >> 24 == 127;
  in6_addr ipv6{};
  if (::inet_pton(AF_INET6, name.c_str(), &ipv6) != 1)
    return false;
  return IN6_IS_ADDR_LOOPBACK(&ipv6) ||
         (IN6_IS_ADDR_V4MAPPED(&ipv6) && ipv6.s6_addr[12] == 127);
}

// The way to let `name` in. The name comes from the request: it stands in the
// message only when it can be one.
std::string Remedy(const std::string& name) {
  const bool plausible = !name.empty() && name.size() <= 253 &&
                         std::ranges::all_of(name, [](unsigned char c) {
                           return std::isalnum(c) != 0 || c == '.' ||
                                  c == '-' || c == '_' || c == ':';
                         });
  return "; to allow it, start the server with --allowed-hosts " +
         (plausible ? name : std::string("NAME"));
}

}  // namespace

HostCheck::HostCheck(const std::string& listen_address, bool has_key,
                     std::string_view cors_origin,
                     const std::vector<std::string>& allowed)
    : on_(IsThisMachine(listen_address) && !has_key && cors_origin != "*" &&
          std::ranges::find(allowed, "*") == allowed.end()),
      cors_origin_(Lower(cors_origin)) {
  for (const std::string& name : allowed)
    allowed_.push_back(NameOf(name));
}

bool HostCheck::Allowed(std::string_view name) const {
  return std::ranges::find(allowed_, name) != allowed_.end();
}

std::optional<std::string> HostCheck::Refusal(
    std::span<const std::pair<std::string, std::string>> headers) const {
  if (!on_)
    return std::nullopt;
  for (const auto& [key, value] : headers) {
    const std::string header = Lower(key);
    if (header == "origin") {
      // Desktop programs and extensions have schemes of their own.
      const std::string origin = Lower(value);
      if (!origin.starts_with("http://") && !origin.starts_with("https://"))
        continue;
      const std::string name = NameOf(origin);
      if (!IsThisMachine(name) && !Allowed(name) && origin != cors_origin_)
        return "a web page of another site may not use this server" +
               Remedy(name);
    } else if (header == "host" && !value.empty()) {
      // No site can make a browser send an address here, so a proxy may.
      const std::string name = NameOf(value);
      if (!IsThisMachine(name) && !IsAddress(name) && !Allowed(name))
        return "this server does not answer under that host name" +
               Remedy(name);
    }
  }
  return std::nullopt;
}

std::optional<std::vector<std::string>> ParseAllowedHosts(
    std::string_view list) {
  std::vector<std::string> names;
  while (true) {
    const auto comma = list.find(',');
    const std::string_view name = list.substr(0, comma);
    if (name.empty() || std::ranges::any_of(name, [](unsigned char c) {
          return c <= 0x20 || c == 0x7f;
        }))
      return std::nullopt;
    names.emplace_back(name);
    if (comma == std::string_view::npos)
      return names;
    list.remove_prefix(comma + 1);
  }
}

}  // namespace superroc::server
