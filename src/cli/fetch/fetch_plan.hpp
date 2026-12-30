#ifndef SUPERROC_CLI_FETCH_FETCH_PLAN_HPP_
#define SUPERROC_CLI_FETCH_FETCH_PLAN_HPP_

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"

// Turning a Loom page into a download list. Pure: the card, the origin
// repository trees and the page spec go in; a plan or an error comes out. No
// socket is opened here, so the unit test runs it offline.
namespace superroc::cli::fetch {

inline constexpr std::string_view kLoomPrefix = "loom:";

// `loom:OWNER/PAGE[@REVISION]` from the command line.
struct PageSpec {
  std::string owner;
  std::string page;
  std::string revision;  // empty means the repository's default branch
  bool has_revision{false};
  std::string preset;  // --preset; empty means choose automatically
  bool has_preset{false};

  [[nodiscard]] std::string id() const { return owner + "/" + page; }
  [[nodiscard]] std::string fetch_command() const;
};

// Parses a page spec. `allow_revision` is false for `-m loom:...`, which never
// names a revision. Sets `err` and returns false on a malformed spec.
[[nodiscard]] bool ParsePageSpec(std::string_view spec, bool allow_revision,
                                 PageSpec* out, std::string* err);

// `-m loom:OWNER/PAGE[#PRESET]` for the local package: the value itself, the
// fetched page's preset (or the `#PRESET` given), and a loom-gguf: spec.
[[nodiscard]] bool ParseModelSpec(std::string_view spec, PageSpec* out,
                                  std::string* err);

// ${SUPERROC_MODEL_DIR:-~/.local/share/superroc/models}
[[nodiscard]] std::filesystem::path ModelsRoot();
// .../loom/OWNER--PAGE
[[nodiscard]] std::filesystem::path PageDir(const PageSpec& spec);

// [A-Za-z0-9._-] only, not "." or "..".
[[nodiscard]] bool ValidName(std::string_view name);
// OWNER/NAME with both halves ValidName.
[[nodiscard]] bool ValidRepository(std::string_view repository);
// A commit sha or a branch or tag name this command can put in a URL:
// [A-Za-z0-9._-], 1..128 bytes, not "." or "..".
[[nodiscard]] bool ValidRevision(std::string_view revision);

// A relative path inside the package or inside an origin repository: no
// absolute path, no "..", no drive, backslash, colon, NUL or newline.
[[nodiscard]] bool SafeRelativePath(std::string_view path, std::string* err);

// A file size from a file list, which arrives as a plain number. Refuses
// anything that is not a whole number of bytes the machine can hold.
[[nodiscard]] inline bool ParseFileSize(double value, std::uint64_t* out) {
  if (out == nullptr)
    return false;
  if (!std::isfinite(value) || value < 0.0 || std::floor(value) != value)
    return false;
  if (value >= std::ldexp(1.0, 64))
    return false;
  *out = static_cast<std::uint64_t>(value);
  return true;
}

// One package folder takes one writer at a time. The lock lives in a small
// file inside the folder and lifts itself when the holder ends, even when
// the holder is stopped halfway.
struct PackageLock {
  int fd{-1};
};

[[nodiscard]] bool AcquirePackageLock(const std::filesystem::path& root,
                                      PackageLock* lock, std::string* err);
void ReleasePackageLock(PackageLock* lock);

// One entry of /api/models/REPO/tree/REV?recursive=true.
struct TreeEntry {
  std::uint64_t size{0};
  std::string sha256;  // LFS oid; empty for a normal git blob
};

// Repository-relative path -> entry.
using Tree = std::map<std::string, TreeEntry>;

struct RemoteFile {
  std::string package_path;  // destination, relative to the package folder
  std::string role;          // "card", "tokenizer", "model", "draft", "vision"
  std::string repository;    // OWNER/NAME
  std::string revision;      // commit sha or branch name
  std::string repo_path;     // path inside that repository
  std::uint64_t size{0};
  std::string sha256;
};

struct Plan {
  std::string page;
  std::string commit;
  std::string preset;
  std::vector<RemoteFile> page_files;  // model.json, tokenizer.json
  std::vector<RemoteFile> files;       // declared weights, drafters, pictures
  std::uint64_t total{0};              // every byte the download writes
  std::uint64_t weights_total{0};      // model + drafter + picture bytes
};

enum class PlanError {
  kNone,
  kInvalid,       // the card itself is not usable; exit 2
  kPresetNeeded,  // several text targets; the message lists the presets
};

struct PlanInputs {
  // "repository@revision" -> tree. The page's own tree is stored under
  // "OWNER/PAGE@<commit>".
  std::map<std::string, const Tree*, std::less<>> trees;
  // The page tree at the commit, used for model.json and tokenizer.json.
  const Tree* page_tree{nullptr};
};

// Chooses the preset (or reports that one must be named), resolves every
// declared file through the card's origins, and fills the sizes and digests
// from the trees. On kPresetNeeded, `err` lists the text presets.
[[nodiscard]] PlanError PlanFromCard(const json::Value& card,
                                     const PageSpec& spec,
                                     const std::string& commit,
                                     const PlanInputs& inputs, Plan* plan,
                                     std::string* err);

// How an existing local copy is used.
enum class ExistingDecision {
  kDownload,  // start from scratch in FILE.part
  kKeep,      // the file is already right
  kResume,    // a shorter FILE.part can continue with a Range request
};

struct LocalFileState {
  bool full_exists{false};
  std::uint64_t full_size{0};
  std::string full_sha256;  // empty when not computed
  bool part_exists{false};
  std::uint64_t part_size{0};
};

// Right size and, when the tree names one, the right sha256 keep the file; a
// shorter .part resumes; anything else starts over.
[[nodiscard]] ExistingDecision DecideExisting(const LocalFileState& local,
                                              std::uint64_t want_size,
                                              const std::string& want_sha256);

// The "Download? [y/N]" answer. Only y or yes, in any case, accept.
[[nodiscard]] bool AcceptedAnswer(std::string_view answer);

// `superroc fetch loom:OWNER/PAGE ...` for the error message of an unfetched
// page, and the preset the fetched page recorded (empty when there is none).
[[nodiscard]] std::string ReadFetchedPreset(const std::filesystem::path& dir);

// The exact command that fetches `spec`, including its preset when named.
[[nodiscard]] std::string FetchCommandFor(const PageSpec& spec);

}  // namespace superroc::cli::fetch

#endif  // SUPERROC_CLI_FETCH_FETCH_PLAN_HPP_
