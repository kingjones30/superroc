#include "src/cli/fetch/fetch.hpp"

#include <curl/curl.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/arg_parser.hpp"
#include "src/cli/fetch/fetch_plan.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/core/loom_gguf.hpp"

namespace superroc::cli {
namespace {

namespace fs = std::filesystem;
using fetch::ExistingDecision;
using fetch::PageSpec;
using fetch::Plan;
using fetch::PlanError;
using fetch::RemoteFile;
using fetch::Tree;
using fetch::TreeEntry;

// huggingface.co is the only host this command talks to. The redirects its
// resolve endpoints issue go to its own download hosts, and libcurl drops the
// authorization header when a redirect crosses hosts.
constexpr std::string_view kHost = "https://huggingface.co/";
constexpr std::size_t kMaxCardBytes = 8U << 20;
constexpr std::size_t kMaxTreePageBytes = 64U << 20;
constexpr std::uint64_t kReserveBytes = 5'000'000'000ULL;
constexpr long kApiTimeoutMs = 60'000;
constexpr long kDownloadTimeoutMs = 6L * 60 * 60 * 1000;
constexpr long kConnectTimeoutMs = 30'000;

bool IsHex64(std::string_view text) {
  return text.size() == 64 && std::ranges::all_of(text, [](char c) {
           return std::isxdigit(static_cast<unsigned char>(c)) != 0;
         });
}

std::string Lower(std::string text) {
  std::ranges::transform(text, text.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return text;
}

// Card and listing text on the way to the screen. Anything outside plain
// printable writing comes out as \xNN, so no escape order reaches the
// screen from a file written by someone else.
std::string Clean(std::string_view text) {
  return core::loom_gguf::EscapeForTerminal(text);
}

// Releases the folder lock when the fetch ends, however it ends.
struct FetchLockGuard {
  fetch::PackageLock lock;
  bool held{false};
  ~FetchLockGuard() {
    if (held)
      fetch::ReleasePackageLock(&lock);
  }
};

std::string Short(const std::string& revision) {
  return revision.size() > 12 ? revision.substr(0, 12) : revision;
}

std::string Size(std::uint64_t bytes) {
  char text[64];
  const double value = static_cast<double>(bytes);
  if (bytes >= 1'000'000'000ULL)
    std::snprintf(text, sizeof text, "%.2f GB", value / 1e9);
  else if (bytes >= 1'000'000ULL)
    std::snprintf(text, sizeof text, "%.1f MB", value / 1e6);
  else if (bytes >= 1'000ULL)
    std::snprintf(text, sizeof text, "%.1f KB", value / 1e3);
  else
    std::snprintf(text, sizeof text, "%llu B",
                  static_cast<unsigned long long>(bytes));
  return text;
}

std::string Padded(std::string text, std::size_t width) {
  while (text.size() < width)
    text.push_back(' ');
  return text;
}

std::string RoleLabel(const std::string& role) {
  if (role == "model")
    return "model";
  if (role == "mtp" || role == "draft" || role == "draft2" || role == "draft3")
    return "drafter";
  if (role == "vision")
    return "picture";
  if (role == "card")
    return "card";
  if (role == "tokenizer")
    return "tokenizer";
  return role;
}

std::string PercentEncode(std::string_view path) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(path.size());
  for (const unsigned char c : path) {
    if (std::isalnum(c) != 0 || c == '-' || c == '_' || c == '.' || c == '~' ||
        c == '/') {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('%');
      out.push_back(kHex[c >> 4]);
      out.push_back(kHex[c & 0x0f]);
    }
  }
  return out;
}

std::string ResolveUrl(const std::string& repository,
                       const std::string& revision, const std::string& path) {
  return std::string(kHost) + repository + "/resolve/" + revision + "/" +
         PercentEncode(path);
}

std::string TreeUrl(const std::string& repository,
                    const std::string& revision) {
  return std::string(kHost) + "api/models/" + repository + "/tree/" + revision +
         "?recursive=true";
}

std::string RevisionUrl(const std::string& repository,
                        const std::string& revision) {
  return std::string(kHost) + "api/models/" + repository + "/revision/" +
         revision;
}

std::string HuggingFaceToken() {
  const char* token = std::getenv("HF_TOKEN");
  return token == nullptr ? std::string() : std::string(token);
}

curl_socket_t PublicSocket(void*, curlsocktype purpose,
                           struct curl_sockaddr* endpoint) {
  if (purpose != CURLSOCKTYPE_IPCXN)
    return CURL_SOCKET_BAD;
  std::span<const std::uint8_t> ip;
  if (endpoint->family == AF_INET && endpoint->addrlen >= sizeof(sockaddr_in)) {
    const auto* v4 = reinterpret_cast<const sockaddr_in*>(&endpoint->addr);
    ip = {reinterpret_cast<const std::uint8_t*>(&v4->sin_addr), 4};
  } else if (endpoint->family == AF_INET6 &&
             endpoint->addrlen >= sizeof(sockaddr_in6)) {
    const auto* v6 = reinterpret_cast<const sockaddr_in6*>(&endpoint->addr);
    if (v6->sin6_scope_id != 0)
      return CURL_SOCKET_BAD;
    ip = {reinterpret_cast<const std::uint8_t*>(&v6->sin6_addr), 16};
  } else {
    return CURL_SOCKET_BAD;
  }
  if (!core::IsPublicImageAddress(ip))
    return CURL_SOCKET_BAD;
#if defined(SOCK_CLOEXEC)
  return ::socket(endpoint->family, endpoint->socktype | SOCK_CLOEXEC,
                  endpoint->protocol);
#else
  const curl_socket_t fd =
      ::socket(endpoint->family, endpoint->socktype, endpoint->protocol);
  if (fd != CURL_SOCKET_BAD)
    ::fcntl(fd, F_SETFD, FD_CLOEXEC);
  return fd;
#endif
}

bool Configure(CURL* curl, const std::string& token, long timeout_ms,
               std::size_t max_bytes, std::string* err) {
  bool ok = true;
  const auto set = [&](CURLoption option, auto value) {
    ok = ok && curl_easy_setopt(curl, option, value) == CURLE_OK;
  };
  set(CURLOPT_PROTOCOLS_STR, "https");
  set(CURLOPT_REDIR_PROTOCOLS_STR, "https");
  // The bearer credential stays on the first host; a redirect elsewhere
  // goes without it.
  set(CURLOPT_UNRESTRICTED_AUTH, 0L);
  set(CURLOPT_DISALLOW_USERNAME_IN_URL, 1L);
  // A proxy would hide the destination address from PublicSocket.
  set(CURLOPT_PROXY, "");
  set(CURLOPT_FOLLOWLOCATION, 1L);
  set(CURLOPT_MAXREDIRS, 5L);
  set(CURLOPT_TIMEOUT_MS, timeout_ms);
  set(CURLOPT_CONNECTTIMEOUT_MS, kConnectTimeoutMs);
  set(CURLOPT_NOSIGNAL, 1L);
  set(CURLOPT_OPENSOCKETFUNCTION, &PublicSocket);
  if (max_bytes > 0)
    set(CURLOPT_MAXFILESIZE_LARGE, static_cast<curl_off_t>(max_bytes));
  if (!token.empty()) {
    // The token is a bearer credential for huggingface.co; it is never
    // printed, and libcurl does not carry it across a redirect to another
    // host.
    set(CURLOPT_XOAUTH2_BEARER, token.c_str());
    set(CURLOPT_HTTPAUTH, CURLAUTH_BEARER);
  }
  if (!ok && err != nullptr)
    *err = "cannot configure the network request";
  return ok;
}

struct Body {
  std::string text;
  std::size_t max{0};
};

struct Headers {
  std::vector<std::string> lines;
};

std::size_t WriteBody(char* data, std::size_t size, std::size_t count,
                      void* opaque) {
  auto& body = *static_cast<Body*>(opaque);
  const std::size_t length = size * count;
  if (length == 0)
    return 0;
  if (length > body.max || body.text.size() > body.max - length)
    return 0;
  try {
    body.text.append(data, length);
  } catch (const std::exception&) {
    return 0;
  }
  return length;
}

std::size_t WriteHeader(char* data, std::size_t size, std::size_t count,
                        void* opaque) {
  auto& headers = *static_cast<Headers*>(opaque);
  const std::size_t length = size * count;
  if (length == 0)
    return 0;
  if (headers.lines.size() >= 512)
    return length;
  try {
    headers.lines.emplace_back(data, length);
  } catch (const std::exception&) {
    return 0;
  }
  return length;
}

long StatusOfLine(std::string_view line) {
  if (!line.starts_with("HTTP/"))
    return 0;
  const auto space = line.find(' ');
  if (space == std::string_view::npos)
    return 0;
  long status = 0;
  for (const char c : line.substr(space + 1)) {
    if (std::isdigit(static_cast<unsigned char>(c)) == 0)
      break;
    if (status < 1000)
      status = status * 10 + (c - '0');
  }
  return status;
}

std::optional<std::string> NextLink(const std::vector<std::string>& lines) {
  for (const std::string& line : lines) {
    if (line.size() < 6 || Lower(line.substr(0, 5)) != "link:")
      continue;
    const auto open = line.find('<');
    const auto close = open == std::string::npos ? open : line.find('>', open);
    if (open == std::string::npos || close == std::string::npos)
      continue;
    if (line.find("rel=\"next\"", close) == std::string::npos)
      continue;
    return line.substr(open + 1, close - open - 1);
  }
  return std::nullopt;
}

bool HttpGet(const std::string& url, std::size_t max_bytes, long timeout_ms,
             const std::string& token, std::string* text,
             std::vector<std::string>* headers, std::string* err) {
  if (!url.starts_with(kHost)) {
    *err = "refusing a request outside huggingface.co";
    return false;
  }
  const std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(
      curl_easy_init(), curl_easy_cleanup);
  if (!curl) {
    *err = "cannot start a network request";
    return false;
  }
  if (!Configure(curl.get(), token, timeout_ms, max_bytes, err))
    return false;
  Body body{text != nullptr ? *text : std::string(), max_bytes};
  Headers received;
  bool ok = true;
  const auto set = [&](CURLoption option, auto value) {
    ok = ok && curl_easy_setopt(curl.get(), option, value) == CURLE_OK;
  };
  set(CURLOPT_URL, url.c_str());
  set(CURLOPT_WRITEDATA, &body);
  set(CURLOPT_WRITEFUNCTION, &WriteBody);
  set(CURLOPT_HEADERDATA, &received);
  set(CURLOPT_HEADERFUNCTION, &WriteHeader);
  const CURLcode code = ok ? curl_easy_perform(curl.get()) : CURLE_FAILED_INIT;
  long status = 0;
  curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
  if (!ok) {
    *err = "cannot configure the network request";
    return false;
  }
  if (headers != nullptr)
    *headers = std::move(received.lines);
  if (text != nullptr)
    *text = std::move(body.text);
  if (status != 200) {
    *err =
        status == 0
            ? std::string("network request failed: ") + curl_easy_strerror(code)
            : "huggingface.co answered HTTP " + std::to_string(status);
    return false;
  }
  if (code != CURLE_OK) {
    *err = std::string("network request failed: ") + curl_easy_strerror(code);
    return false;
  }
  return true;
}

bool ResolveCommit(const PageSpec& spec, const std::string& token,
                   std::string* commit, std::string* err) {
  const std::string revision = spec.has_revision ? spec.revision : "main";
  std::string text;
  std::vector<std::string> headers;
  if (!HttpGet(RevisionUrl(spec.id(), revision), kMaxTreePageBytes,
               kApiTimeoutMs, token, &text, &headers, err))
    return false;
  try {
    const json::Value info = json::parse(text);
    *commit = info.member_str("sha");
  } catch (const std::exception&) {
    *err = "huggingface.co sent an unreadable revision record";
    return false;
  }
  if (commit->empty())
    *commit = revision;
  if (commit->size() > 128 ||
      commit->find_first_of("/\\?# \t\r\n") != std::string::npos) {
    *err = "huggingface.co sent an unusable commit name";
    return false;
  }
  return true;
}

bool FetchTree(const std::string& repository, const std::string& revision,
               const std::string& token, Tree* tree, std::string* err) {
  std::string url = TreeUrl(repository, revision);
  for (int page = 0; page < 200; ++page) {
    std::string text;
    std::vector<std::string> headers;
    if (!HttpGet(url, kMaxTreePageBytes, kApiTimeoutMs, token, &text, &headers,
                 err))
      return false;
    json::Value listing;
    try {
      listing = json::parse(text);
    } catch (const std::exception&) {
      *err = "huggingface.co sent an unreadable file list";
      return false;
    }
    if (!listing.is_array()) {
      *err = "huggingface.co sent no file list";
      return false;
    }
    for (const auto& item : listing.items()) {
      if (!item.is_object() || item.member_str("type") != "file")
        continue;
      const std::string path = item.member_str("path");
      if (path.empty())
        continue;
      TreeEntry entry;
      // Sizes arrive as plain numbers; anything that is not a whole number
      // of bytes the machine can hold stops the fetch outright.
      if (!fetch::ParseFileSize(item.member_double("size", -1.0),
                                &entry.size)) {
        *err = "huggingface.co sent an unusable size for " +
               core::loom_gguf::EscapeForTerminal(path);
        return false;
      }
      if (const auto* lfs = item.find("lfs");
          lfs != nullptr && lfs->is_object()) {
        const std::string oid = lfs->member_str("oid");
        if (IsHex64(oid))
          entry.sha256 = Lower(oid);
        if (lfs->contains("size")) {
          std::uint64_t large = 0;
          if (!fetch::ParseFileSize(lfs->member_double("size", -1.0), &large)) {
            *err = "huggingface.co sent an unusable size for " +
                   core::loom_gguf::EscapeForTerminal(path);
            return false;
          }
          if (large > 0)
            entry.size = large;
        }
      }
      (*tree)[path] = std::move(entry);
    }
    const std::optional<std::string> next = NextLink(headers);
    if (!next.has_value())
      return true;
    if (!next->starts_with(kHost)) {
      *err = "refusing to follow a file list outside huggingface.co";
      return false;
    }
    url = *next;
  }
  *err = "the file list is longer than expected";
  return false;
}

struct DownloadSink {
  FILE* file{nullptr};
  long status{0};
  bool resumed{false};
  bool restarted{false};
  std::uint64_t base{0};
  std::uint64_t written{0};
  std::uint64_t total{0};
  bool progress_tty{false};
  std::string label;
  std::chrono::steady_clock::time_point last{};
};

void ShowProgress(DownloadSink& sink) {
  const std::uint64_t done = sink.base + sink.written;
  const bool finished = sink.total > 0 && done >= sink.total;
  const auto now = std::chrono::steady_clock::now();
  const auto interval =
      sink.progress_tty ? std::chrono::seconds(1) : std::chrono::seconds(30);
  if (!finished && now - sink.last < interval)
    return;
  sink.last = now;
  const double percent = sink.total == 0 ? 0.0
                                         : 100.0 * static_cast<double>(done) /
                                               static_cast<double>(sink.total);
  char line[256];
  std::snprintf(line, sizeof line, "%s  %5.1f%%  %s / %s", sink.label.c_str(),
                percent, Size(done).c_str(), Size(sink.total).c_str());
  if (sink.progress_tty)
    std::fprintf(stderr, "\r%-84s", line);
  else
    std::fprintf(stderr, "%s\n", line);
  std::fflush(stderr);
}

std::size_t WriteDownload(char* data, std::size_t size, std::size_t count,
                          void* opaque) {
  auto& sink = *static_cast<DownloadSink*>(opaque);
  const std::size_t length = size * count;
  if (length == 0)
    return 0;
  if (sink.status != 200 && sink.status != 206)
    return 0;
  if (sink.resumed && !sink.restarted && sink.status == 200) {
    // The server ignored the Range request: start the file again.
    if (::ftruncate(::fileno(sink.file), 0) != 0)
      return 0;
    std::fseek(sink.file, 0, SEEK_SET);
    sink.base = 0;
    sink.restarted = true;
  }
  if (std::fwrite(data, 1, length, sink.file) != length)
    return 0;
  sink.written += length;
  ShowProgress(sink);
  return length;
}

std::size_t DownloadHeader(char* data, std::size_t size, std::size_t count,
                           void* opaque) {
  auto& sink = *static_cast<DownloadSink*>(opaque);
  const long code = StatusOfLine(std::string_view(data, size * count));
  if (code != 0)
    sink.status = code;
  return size * count;
}

bool Download(const std::string& url, std::uint64_t expected,
              std::uint64_t resume_from, const fs::path& part,
              const std::string& label, const std::string& token,
              bool progress_tty, std::string* err) {
  if (!url.starts_with(kHost)) {
    *err = "refusing a request outside huggingface.co";
    return false;
  }
  const bool resuming = resume_from > 0;
  FILE* file = std::fopen(part.c_str(), resuming ? "ab" : "wb");
  if (file == nullptr) {
    *err = "cannot open " + part.string() + " for writing";
    return false;
  }
  const std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(
      curl_easy_init(), curl_easy_cleanup);
  if (!curl) {
    std::fclose(file);
    *err = "cannot start a network request";
    return false;
  }
  // The full size bounds the transfer: a server that ignores the Range
  // request sends the whole file, and the sink starts it over.
  if (!Configure(curl.get(), token, kDownloadTimeoutMs,
                 static_cast<std::size_t>(expected), err)) {
    std::fclose(file);
    return false;
  }
  DownloadSink sink;
  sink.file = file;
  sink.resumed = resuming;
  sink.base = resume_from;
  sink.total = expected;
  sink.progress_tty = progress_tty;
  sink.label = label;
  sink.last = std::chrono::steady_clock::now() - std::chrono::seconds(2);
  bool ok = true;
  const auto set = [&](CURLoption option, auto value) {
    ok = ok && curl_easy_setopt(curl.get(), option, value) == CURLE_OK;
  };
  set(CURLOPT_URL, url.c_str());
  set(CURLOPT_WRITEDATA, &sink);
  set(CURLOPT_WRITEFUNCTION, &WriteDownload);
  set(CURLOPT_HEADERDATA, &sink);
  set(CURLOPT_HEADERFUNCTION, &DownloadHeader);
  // A stalled link ends the download instead of holding it open for hours.
  set(CURLOPT_LOW_SPEED_LIMIT, 1L);
  set(CURLOPT_LOW_SPEED_TIME, 300L);
  if (resuming)
    set(CURLOPT_RESUME_FROM_LARGE, static_cast<curl_off_t>(resume_from));
  const CURLcode code = ok ? curl_easy_perform(curl.get()) : CURLE_FAILED_INIT;
  const bool flushed = std::fflush(file) == 0 && std::ferror(file) == 0;
  std::fclose(file);
  if (!ok) {
    *err = "cannot configure the network request";
    return false;
  }
  if (sink.status == 416) {
    if (resuming && resume_from == expected)
      return true;  // the part already holds every byte
    *err = "huggingface.co refused to continue " + label;
    return false;
  }
  if (sink.status != 200 && sink.status != 206) {
    *err = sink.status == 0
               ? std::string("download failed: ") + curl_easy_strerror(code)
               : "huggingface.co answered HTTP " + std::to_string(sink.status) +
                     " for " + label;
    return false;
  }
  if (code != CURLE_OK) {
    *err = std::string("download failed: ") + curl_easy_strerror(code);
    return false;
  }
  if (!flushed) {
    *err = "cannot write " + part.string();
    return false;
  }
  return true;
}

struct Item {
  const RemoteFile* file{nullptr};
  ExistingDecision decision{ExistingDecision::kDownload};
  std::uint64_t part_size{0};
};

// What is already on disk for one declared file.
Item InspectFile(const fs::path& root, const RemoteFile& remote) {
  Item item;
  item.file = &remote;
  std::error_code ec;
  const fs::path dest = root / remote.package_path;
  fetch::LocalFileState local;
  local.full_exists = fs::is_regular_file(dest, ec) && !ec;
  if (local.full_exists) {
    local.full_size = fs::file_size(dest, ec);
    if (ec) {
      local.full_exists = false;
      local.full_size = 0;
    }
  }
  if (local.full_exists && local.full_size == remote.size &&
      !remote.sha256.empty()) {
    try {
      local.full_sha256 = crypto::Sha256FileHex(dest);
    } catch (const std::exception&) {
      local.full_sha256.clear();
    }
  }
  const fs::path part = root / (remote.package_path + ".part");
  local.part_exists = fs::is_regular_file(part, ec) && !ec;
  if (local.part_exists) {
    local.part_size = fs::file_size(part, ec);
    if (ec) {
      local.part_exists = false;
      local.part_size = 0;
    }
  }
  item.decision = fetch::DecideExisting(local, remote.size, remote.sha256);
  item.part_size = local.part_size;
  return item;
}

// One download. Returns the process exit code: 0 on success or when the file
// was already right, 1 on a failed download or verification.
int FetchOneFile(const fs::path& root, const Item& item,
                 const std::string& token, bool progress_tty) {
  const RemoteFile& remote = *item.file;
  std::error_code ec;
  const fs::path dest = root / remote.package_path;
  const fs::path part = root / (remote.package_path + ".part");
  fs::create_directories(dest.parent_path(), ec);
  if (ec) {
    std::cerr << "Error: cannot create " << Clean(dest.parent_path().string())
              << "\n";
    return 1;
  }
  const fs::path parent = fs::weakly_canonical(dest.parent_path(), ec);
  const fs::path inside = ec ? fs::path() : parent.lexically_relative(root);
  if (ec || inside.empty() || *inside.begin() == "..") {
    std::cerr << "Error: " << Clean(remote.package_path)
              << " leads out of the package folder\n";
    return 1;
  }
  struct stat info{};
  if (::lstat(dest.c_str(), &info) == 0 && S_ISLNK(info.st_mode)) {
    std::cerr << "Error: refusing to replace the link " << Clean(dest.string())
              << "\n";
    return 1;
  }
  if (::lstat(part.c_str(), &info) == 0 && S_ISLNK(info.st_mode)) {
    std::cerr << "Error: refusing to write through the link "
              << Clean(part.string()) << "\n";
    return 1;
  }
  if (item.decision == ExistingDecision::kKeep) {
    std::cout << "  kept      " << Clean(remote.package_path) << "\n";
    return 0;
  }
  const std::uint64_t resume_from =
      item.decision == ExistingDecision::kResume ? item.part_size : 0;
  const std::string url =
      ResolveUrl(remote.repository, remote.revision, remote.repo_path);
  std::string err;
  if (!Download(url, remote.size, resume_from, part, remote.package_path, token,
                progress_tty, &err)) {
    std::cerr << "Error: " << Clean(err) << "\n";
    return 1;
  }
  if (progress_tty)
    std::fprintf(stderr, "\r%-84s\r", "");
  const std::uint64_t got = fs::file_size(part, ec);
  if (ec || got != remote.size) {
    std::cerr << "Error: " << Clean(remote.package_path) << " is "
              << (ec ? std::string("missing") : Size(got)) << ", expected "
              << Size(remote.size) << "\n";
    return 1;
  }
  if (!remote.sha256.empty()) {
    std::string sha;
    try {
      sha = crypto::Sha256FileHex(part);
    } catch (const std::exception& e) {
      std::cerr << "Error: cannot check " << Clean(remote.package_path) << ": "
                << Clean(e.what()) << "\n";
      return 1;
    }
    if (sha != remote.sha256) {
      fs::remove(part, ec);
      std::cerr << "Error: sha256 mismatch for " << Clean(remote.package_path)
                << ": got " << sha << ", expected " << remote.sha256 << "\n";
      return 1;
    }
  }
  fs::rename(part, dest, ec);
  if (ec) {
    std::cerr << "Error: cannot move " << Clean(part.string()) << " to "
              << Clean(dest.string()) << "\n";
    return 1;
  }
  std::cout << "  done      " << Clean(remote.package_path) << "\n";
  return 0;
}

void PrintFetchHelp(std::string_view program) {
  std::cout << "Usage: " << program
            << " loom:OWNER/PAGE[@REVISION] [--preset NAME] [--dir DIR] "
               "[--yes]\n\n"
            << "Downloads one Loom page from huggingface.co into a local\n"
            << "package folder: the page's model.json, its tokenizer.json and\n"
            << "the weight, drafter and picture files of one text preset.\n"
            << "The page's program, gen and .loom files are never fetched.\n\n"
            << "  --preset NAME  the preset to download, when the card lists\n"
            << "                 more than one text target\n"
            << "  --dir DIR      the package folder (default:\n"
            << "                 $SUPERROC_MODEL_DIR/loom/OWNER--PAGE)\n"
            << "  --yes          download without asking\n\n"
            << "Then serve it with:\n"
            << "  " << program << " serve llm -m loom:OWNER/PAGE\n";
}

// The download question's "yes"; a terminal or --yes decides.
bool ConfirmDownload(std::string_view retry_command) {
  if (::isatty(STDIN_FILENO) != 1 || ::isatty(STDOUT_FILENO) != 1) {
    std::cout << "No terminal to ask. To download, run:\n  "
              << Clean(retry_command) << "\n";
    return false;
  }
  std::cout << "Download? [y/N] " << std::flush;
  std::string answer;
  const bool accepted =
      std::getline(std::cin, answer) && fetch::AcceptedAnswer(answer);
  if (!accepted)
    std::cout << "Download cancelled.\n";
  return accepted;
}

}  // namespace

int RunFetch(std::span<const char* const> args) {
  std::string preset;
  std::string dir_arg;
  bool yes = false;
  std::vector<std::string> positional;
  ArgParser parser("superroc fetch",
                   "Download a Loom page from huggingface.co for local use.");
  parser.AddOption("", "--preset", "NAME",
                   "Preset to download when the card lists several text "
                   "targets",
                   "Options", &preset);
  parser.AddOption("", "--dir", "DIR",
                   "Package folder (default: "
                   "$SUPERROC_MODEL_DIR/loom/OWNER--PAGE)",
                   "Options", &dir_arg);
  parser.AddFlag("", "--yes", "Download without asking", "Options", &yes);
  parser.CollectPositionals(&positional);
  std::string parse_err;
  if (!parser.Parse(args, &parse_err)) {
    std::cerr << "Error: " << Clean(parse_err) << "\n";
    return 2;
  }
  if (parser.IsHelpRequested()) {
    PrintFetchHelp("superroc");
    return 0;
  }
  if (positional.empty()) {
    std::cerr << "Error: missing loom:OWNER/PAGE\n";
    PrintFetchHelp("superroc");
    return 2;
  }
  if (positional.size() > 1) {
    std::cerr << "Error: unexpected argument '" << Clean(positional[1])
              << "'\n";
    return 2;
  }
  PageSpec spec;
  std::string err;
  if (!fetch::ParsePageSpec(positional.front(), /*allow_revision=*/true, &spec,
                            &err)) {
    std::cerr << "Error: " << Clean(err) << "\n";
    return 2;
  }
  if (!preset.empty()) {
    if (!fetch::ValidName(preset)) {
      std::cerr << "Error: --preset takes letters, digits, '.', '_' or '-'\n";
      return 2;
    }
    spec.preset = preset;
    spec.has_preset = true;
  }

  const std::string token = HuggingFaceToken();
  std::string commit;
  if (!ResolveCommit(spec, token, &commit, &err)) {
    std::cerr << "Error: " << Clean(err) << "\n";
    return 1;
  }
  Tree page_tree;
  if (!FetchTree(spec.id(), commit, token, &page_tree, &err)) {
    std::cerr << "Error: " << Clean(err) << "\n";
    return 1;
  }
  const auto card_entry = page_tree.find("model.json");
  if (card_entry == page_tree.end()) {
    std::cerr << "Error: the page has no model.json\n";
    return 2;
  }
  if (card_entry->second.size == 0 || card_entry->second.size > kMaxCardBytes) {
    std::cerr << "Error: the page's model.json is not a card up to 8 MiB\n";
    return 2;
  }
  std::string card_text;
  if (!HttpGet(ResolveUrl(spec.id(), commit, "model.json"), kMaxCardBytes,
               kApiTimeoutMs, token, &card_text, nullptr, &err)) {
    std::cerr << "Error: cannot read the page's model.json: " << Clean(err)
              << "\n";
    return 1;
  }
  json::Value card;
  try {
    card = json::parse(card_text);
  } catch (const std::exception& e) {
    std::cerr << "Error: the page's model.json is not readable: "
              << Clean(e.what()) << "\n";
    return 2;
  }

  // Every origin the card names, so the plan can resolve each declared file
  // through the repository it actually lives in.
  fetch::PlanInputs inputs;
  std::map<std::string, Tree> origin_trees;
  inputs.page_tree = &page_tree;
  inputs.trees.emplace(spec.id() + "@" + commit, &page_tree);
  if (spec.has_revision && spec.revision != commit)
    inputs.trees.emplace(spec.id() + "@" + spec.revision, &page_tree);
  if (const auto* origins = card.find("origins");
      origins != nullptr && origins->is_object()) {
    for (const auto& [alias, entry] : origins->members()) {
      (void)alias;
      if (!entry.is_object() || entry.member_str("kind") != "hf")
        continue;
      const std::string repository = entry.member_str("repository");
      const std::string revision = entry.member_str("revision");
      if (!fetch::ValidRepository(repository) ||
          !fetch::ValidRevision(revision))
        continue;
      const std::string key = repository + "@" + revision;
      if (inputs.trees.contains(key) || origin_trees.contains(key))
        continue;
      Tree tree;
      std::string tree_err;
      if (!FetchTree(repository, revision, token, &tree, &tree_err)) {
        std::cerr << "Warning: cannot list " << Clean(repository) << "@"
                  << Clean(Short(revision)) << ": " << Clean(tree_err) << "\n";
        continue;
      }
      origin_trees.emplace(key, std::move(tree));
      inputs.trees.emplace(key, &origin_trees.at(key));
    }
  }

  Plan plan;
  std::string plan_err;
  const PlanError plan_code =
      fetch::PlanFromCard(card, spec, commit, inputs, &plan, &plan_err);
  if (plan_code != PlanError::kNone) {
    std::cerr << "Error: " << Clean(plan_err) << "\n";
    if (plan_code == PlanError::kPresetNeeded)
      std::cerr << "Use --preset NAME to choose one.\n";
    return 2;
  }

  std::error_code ec;
  const fs::path dir =
      dir_arg.empty() ? fetch::PageDir(spec) : fs::path(dir_arg);
  fs::create_directories(dir, ec);
  if (ec || !fs::is_directory(dir, ec)) {
    std::cerr << "Error: cannot create the folder " << Clean(dir.string())
              << "\n";
    return 1;
  }
  const fs::path root = fs::weakly_canonical(dir, ec);
  if (ec) {
    std::cerr << "Error: cannot use the folder " << Clean(dir.string()) << "\n";
    return 1;
  }

  std::cout << "Loom page " << Clean(plan.page) << " at "
            << Clean(Short(plan.commit)) << " (preset " << Clean(plan.preset)
            << ")\n";
  std::vector<Item> items;
  items.reserve(plan.page_files.size() + plan.files.size());
  for (const RemoteFile& file : plan.page_files)
    items.push_back(InspectFile(root, file));
  for (const RemoteFile& file : plan.files)
    items.push_back(InspectFile(root, file));
  std::size_t pending = 0;
  std::uint64_t model_bytes = 0;
  std::uint64_t drafter_bytes = 0;
  std::uint64_t picture_bytes = 0;
  std::uint64_t page_bytes = 0;
  for (const Item& item : items) {
    const RemoteFile& file = *item.file;
    const std::string label = RoleLabel(file.role);
    std::cout << "  " << Padded(label, 10) << " " << Padded(Size(file.size), 11)
              << "  " << Clean(file.repository) << "@"
              << Clean(Short(file.revision)) << ":" << Clean(file.repo_path)
              << "\n";
    if (label == "model")
      model_bytes += file.size;
    else if (label == "drafter")
      drafter_bytes += file.size;
    else if (label == "picture")
      picture_bytes += file.size;
    else
      page_bytes += file.size;
    if (item.decision != ExistingDecision::kKeep)
      ++pending;
  }
  const std::uint64_t weights_bytes = model_bytes + drafter_bytes;
  std::cout << "  Weights " << Size(weights_bytes) << " (" << weights_bytes
            << " bytes): model " << Size(model_bytes) << ", drafter "
            << Size(drafter_bytes) << ", picture " << Size(picture_bytes)
            << "\n  Total " << Size(plan.total) << " (" << plan.total
            << " bytes)";
  if (page_bytes > 0)
    std::cout << ", with " << Size(page_bytes) << " of card and tokenizer";
  std::cout << "\n";

  const fs::space_info space = fs::space(root, ec);
  if (ec) {
    std::cerr << "Error: cannot read free space at " << Clean(root.string())
              << "\n";
    return 1;
  }
  std::cout << "  Free " << Size(space.available) << " in "
            << Clean(root.string()) << "\n";
  const std::uint64_t free_bytes = space.available;
  if (free_bytes < plan.total || free_bytes - plan.total < kReserveBytes) {
    std::cerr << "Error: not enough free space: " << Size(free_bytes)
              << " free, " << Size(plan.total) << " to download, "
              << Size(kReserveBytes) << " kept free\n";
    return 1;
  }
  if (pending == 0) {
    std::cout << "Everything is already there.\n";
    return 0;
  }

  const bool progress_tty = ::isatty(STDERR_FILENO) == 1;
  if (!yes) {
    std::string retry = "superroc fetch loom:" + spec.id();
    if (spec.has_revision)
      retry += "@" + spec.revision;
    retry += " --preset " + plan.preset;
    if (!dir_arg.empty())
      retry += " --dir " + dir_arg;
    retry += " --yes";
    if (!ConfirmDownload(retry))
      return 0;
  }

  // One writer per folder: a second fetch that arrives now is told so and
  // stops instead of mixing its bytes into the same part files.
  FetchLockGuard folder_lock;
  if (!fetch::AcquirePackageLock(root, &folder_lock.lock, &err)) {
    std::cerr << "Error: " << Clean(err) << "\n";
    return 1;
  }
  folder_lock.held = true;

  for (const Item& item : items) {
    if (FetchOneFile(root, item, token, progress_tty) != 0)
      return 1;
  }

  json::Value record = json::Value::object();
  record["page"] = plan.page;
  record["commit"] = plan.commit;
  record["preset"] = plan.preset;
  json::Value files = json::Value::array();
  for (const Item& item : items) {
    const RemoteFile& file = *item.file;
    json::Value one = json::Value::object();
    one["path"] = file.package_path;
    one["role"] = file.role;
    one["repository"] = file.repository;
    one["revision"] = file.revision;
    one["repo_path"] = file.repo_path;
    one["size"] = file.size;
    one["sha256"] = file.sha256;
    files.push_back(std::move(one));
  }
  record["files"] = std::move(files);
  const fs::path record_tmp = root / "superroc-fetch.json.part";
  const fs::path record_path = root / "superroc-fetch.json";
  {
    std::ofstream out(record_tmp, std::ios::binary | std::ios::trunc);
    out << record.dump() << "\n";
    out.flush();
    if (!out) {
      std::cerr << "Error: cannot write " << Clean(record_tmp.string()) << "\n";
      return 1;
    }
  }
  fs::rename(record_tmp, record_path, ec);
  if (ec) {
    std::cerr << "Error: cannot write " << Clean(record_path.string()) << "\n";
    return 1;
  }

  std::cout << "\nFetched " << Clean(plan.page) << " (preset "
            << Clean(plan.preset) << ") into " << Clean(root.string()) << "\n";
  const fs::path default_root = fs::weakly_canonical(fetch::PageDir(spec), ec);
  if (!ec && default_root == root) {
    std::cout << "Serve it with:\n  superroc serve llm -m loom:"
              << Clean(spec.id()) << "\n";
  } else {
    std::cout << "Serve it with:\n  superroc serve llm -m loom-gguf:"
              << Clean(root.string()) << "#" << Clean(plan.preset) << "\n";
  }
  return 0;
}

}  // namespace superroc::cli
