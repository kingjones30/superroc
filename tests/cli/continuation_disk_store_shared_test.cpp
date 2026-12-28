// Tests for saved conversations that share their rows on the disk (version 3):
// a `.kvs` file per copy, `.kvp` packs with the blocks the copies have in
// common. Whatever happens to the files, a restore either gives the payload
// that was saved, byte for byte, or misses. CPU only.
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/continuation_disk_store.hpp"

namespace {
/// Renames that still work before one fails as on a full disk; -1: all work.
int renames_left = -1;
}  // namespace

extern "C" int renameat(int from, const char* old_name, int to,
                        const char* new_name) noexcept {
  using Function = int (*)(int, const char*, int, const char*);
  static const auto original =
      reinterpret_cast<Function>(::dlsym(RTLD_NEXT, "renameat"));
  if (renames_left == 0) {
    renames_left = -1;
    errno = ENOSPC;
    return -1;
  }
  if (renames_left > 0)
    --renames_left;
  return original(from, old_name, to, new_name);
}

namespace {

namespace server = ::superroc::server;
using server::ContinuationDiskEvent;
using server::ContinuationDiskEventAction;
using server::ContinuationDiskStore;
using server::TextRunnerToken;
using Bytes = std::vector<std::uint8_t>;
using Tokens = std::vector<TextRunnerToken>;

constexpr std::size_t kMiB = std::size_t{1} << 20;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

class TemporaryDirectory {
public:
  TemporaryDirectory() {
    std::string pattern = (std::filesystem::temp_directory_path() /
                           "superroc-continuation-disk-shared-XXXXXX")
                              .string();
    if (::mkdtemp(pattern.data()) == nullptr)
      throw std::runtime_error("failed to create temporary directory");
    path_ = pattern;
  }
  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }
  TemporaryDirectory(const TemporaryDirectory&) = delete;
  TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

private:
  std::filesystem::path path_;
};

/// A model state in the layout of the real families: a head that names the
/// position, the last rows of a window, three layers whose rows only grow, and
/// the values of the last row. Every row depends on all tokens before it.
constexpr std::size_t kHead = 64;
constexpr std::size_t kWindow = 64;
constexpr std::size_t kLayers = 3;
constexpr std::size_t kRow = 512;
constexpr std::size_t kEnd = 5000;

std::uint64_t Mix(std::uint64_t value) {
  value ^= value >> 30U;
  value *= 0xbf58476d1ce4e5b9U;
  value ^= value >> 27U;
  value *= 0x94d049bb133111ebU;
  return value ^ (value >> 31U);
}

/// `pass` stands for the last bits that another way of reading the same
/// tokens leaves in the rows.
Bytes Payload(std::span<const TextRunnerToken> tokens, std::uint64_t pass) {
  std::vector<std::uint64_t> history;
  std::uint64_t state = 0x9e3779b97f4a7c15U + pass;
  for (const auto token : tokens)
    history.push_back(state = Mix(state + token));
  Bytes out;
  const auto fill = [&](std::size_t bytes, std::uint64_t seed) {
    for (std::size_t offset = 0; offset < bytes; offset += 8) {
      seed = Mix(seed + 0x9e3779b97f4a7c15U);
      for (std::size_t byte = 0;
           byte < std::min<std::size_t>(8, bytes - offset); ++byte)
        out.push_back(static_cast<std::uint8_t>(seed >> (8 * byte)));
    }
  };
  fill(kHead, tokens.size());
  for (std::size_t row = 0; row < kWindow; ++row)
    fill(kRow, row < tokens.size() ? history[tokens.size() - 1 - row] : 0);
  for (std::size_t layer = 0; layer < kLayers; ++layer)
    for (const auto row : history)
      fill(kRow, row ^ (layer + 1));
  fill(kEnd, history.back() ^ 77);
  return out;
}

class ChatState final : public server::TextRunnerState {
public:
  void Invalidate() noexcept override { bytes.clear(); }
  Bytes bytes;
};

class ChatSnapshot final : public server::TextRunnerSnapshot {
public:
  ChatSnapshot(Bytes payload, std::size_t count)
      : bytes(std::move(payload)), tokens(count) {}
  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return bytes.size();
  }
  Bytes bytes;
  std::size_t tokens;
};

class ChatRunner final : public server::TextModelRunner {
public:
  enum class Ranges { kLayers, kNone, kOverlap, kOutside, kWholePayload };

  explicit ChatRunner(Ranges ranges = Ranges::kLayers, bool this_build = true)
      : ranges_(ranges) {
    const std::string_view name = "chat-model";
    identity_.assign(name.begin(), name.end());
    if (this_build)
      server::AppendEngineBuildIdentity(identity_);
  }

  ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>"}};
  }
  [[nodiscard]] server::TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "chat-model",
            .state_abi = "chat-state-v1",
            .max_context = 65536,
            .capabilities = {.snapshot = true, .fork = true},
            .persistence = server::TextRunnerPersistenceDescriptor{
                .compatibility_identity = identity_, .payload_version = 3}};
  }
  [[nodiscard]] server::TextRunnerResourceClaim ResourceClaim() const override {
    return {};
  }
  [[nodiscard]] std::vector<server::TextExecutionPlan> SupportedPlans()
      const override {
    return {
        {.kind = server::TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }
  [[nodiscard]] Tokens Tokenize(std::string_view) const override { return {}; }
  [[nodiscard]] Tokens TokenizeText(std::string_view) const override {
    return {};
  }
  [[nodiscard]] std::optional<Tokens> RenderAndTokenize(
      const server::ChatRequest&) const override {
    return std::nullopt;
  }
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken>) const override {
    return {};
  }
  [[nodiscard]] std::unique_ptr<server::TextRunnerState> CreateState()
      const override {
    return std::make_unique<ChatState>();
  }
  [[nodiscard]] server::TextPrefillStep Prefill(
      server::TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t) const override {
    throw std::logic_error("unused");
  }
  [[nodiscard]] server::TextDecodeSelection SelectNext(
      server::TextRunnerState&,
      superroc::sampling::SamplerState&) const override {
    throw std::logic_error("unused");
  }
  void Advance(server::TextRunnerState&, TextRunnerToken) const override {
    throw std::logic_error("unused");
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const server::TextRunnerState&) const override {
    return 0;
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const server::TextRunnerSnapshot& snapshot) const override {
    return snapshot.PayloadBytes();
  }
  /// Ragged on purpose: how a model splits its stream must not matter.
  void StreamPersistentSnapshot(const server::TextRunnerSnapshot& snapshot,
                                const SnapshotSink& sink) const override {
    const std::span<const std::uint8_t> bytes =
        dynamic_cast<const ChatSnapshot&>(snapshot).bytes;
    std::size_t step = 700001;
    for (std::size_t offset = 0; offset < bytes.size();) {
      const auto count = std::min(step, bytes.size() - offset);
      sink(bytes.subspan(offset, count));
      offset += count;
      step = step == 700001 ? 4099 : 700001;
    }
  }
  [[nodiscard]] std::vector<SnapshotRows> PersistentSnapshotRows(
      const server::TextRunnerSnapshot& snapshot) const override {
    const std::size_t tokens =
        dynamic_cast<const ChatSnapshot&>(snapshot).tokens;
    const std::size_t first = kHead + kWindow * kRow;
    const std::size_t rows = tokens * kRow;
    switch (ranges_) {
      case Ranges::kNone:
        return {};
      case Ranges::kOverlap:
        return {{first, rows}, {first + rows - 8, rows}};
      case Ranges::kOutside:
        return {{first, snapshot.PayloadBytes()}};
      case Ranges::kWholePayload:
        return {{0, snapshot.PayloadBytes()}};
      case Ranges::kLayers:
        break;
    }
    std::vector<SnapshotRows> out;
    for (std::size_t layer = 0; layer < kLayers; ++layer)
      out.push_back({first + layer * rows, rows});
    return out;
  }
  void RestorePersistentSnapshot(
      server::TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    dynamic_cast<ChatState&>(state).bytes.assign(payload.begin(),
                                                 payload.end());
  }

private:
  Bytes identity_;
  Ranges ranges_;
};

server::ContinuationDiskStoreOptions Options(
    const std::filesystem::path& directory, bool share = true,
    std::size_t capacity = 512 * kMiB) {
  return {.directory = directory,
          .capacity_bytes = capacity,
          .staging_capacity_bytes = std::min(capacity, 256 * kMiB),
          .share_rows = share};
}

/// Turn `turn` of chat `chat`; every turn begins with the one before it, and
/// all chats with the same 1,100 tokens.
Tokens Turn(std::uint64_t chat, std::size_t turn) {
  std::size_t count = 1500;
  for (std::size_t step = 1; step <= turn; ++step)
    count += 700 + Mix(chat * 100 + step) % 1500;
  Tokens tokens;
  for (std::size_t index = 0; index < count; ++index)
    tokens.push_back(static_cast<TextRunnerToken>(
        Mix((index < 1100 ? 0 : chat) * 1000003 + index) % 50000));
  return tokens;
}

/// A chat of 1,500 tokens (2.2 MiB) that shares no row with any other.
Tokens Apart(std::uint64_t chat) {
  Tokens tokens;
  for (std::size_t index = 0; index < 1500; ++index)
    tokens.push_back(
        static_cast<TextRunnerToken>(Mix(chat * 1000033 + index) % 50000));
  return tokens;
}

bool Save(ContinuationDiskStore& store, const ChatRunner& runner,
          const Tokens& tokens, std::uint64_t pass = 0) {
  return store
      .Save(runner, tokens, ChatSnapshot(Payload(tokens, pass), tokens.size()))
      .stored;
}

/// The number of tokens restored for `prompt`, 0 for a miss. Whatever comes
/// back has to be the payload that was saved for them.
std::size_t Restore(ContinuationDiskStore& store, const ChatRunner& runner,
                    const Tokens& prompt, std::string_view what,
                    std::uint64_t pass = 0) {
  ChatState state;
  const auto result = store.RestoreLongestPrefix(runner, state, prompt);
  if (!result.restored)
    return 0;
  Expect(
      state.bytes == Payload(std::span(prompt).first(result.token_count), pass),
      std::string(what) + ": the restored bytes are not the saved ones");
  return result.token_count;
}

std::size_t DirectoryBytes(const std::filesystem::path& directory) {
  std::size_t bytes = 0;
  for (const auto& entry : std::filesystem::directory_iterator(directory))
    bytes += entry.file_size();
  return bytes;
}

std::vector<std::filesystem::path> Files(const std::filesystem::path& directory,
                                         std::string_view extension) {
  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator(directory))
    if (entry.path().extension() == extension)
      files.push_back(entry.path());
  std::ranges::sort(files);
  return files;
}

void FlipByte(const std::filesystem::path& path, std::size_t offset) {
  std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
  file.seekg(static_cast<std::streamoff>(offset));
  const int value = file.get();
  file.seekp(static_cast<std::streamoff>(offset));
  file.put(static_cast<char>(value ^ 1));
}

/// Ten turns with and without sharing, a restart after the fifth: the same
/// bytes come back every time, and only what is new is written.
void GrowingChatWithRestart() {
  const TemporaryDirectory shared_directory;
  const TemporaryDirectory whole_directory;
  const ChatRunner runner;
  std::size_t written = 0;
  auto shared = std::make_unique<ContinuationDiskStore>(
      Options(shared_directory.path()),
      [&](const ContinuationDiskEvent& event) {
        if (event.action == ContinuationDiskEventAction::kStored)
          written = event.written_bytes;
      });
  ContinuationDiskStore whole(Options(whole_directory.path(), false));
  constexpr std::size_t kTurns = 10;
  std::size_t last_tokens = 0;
  for (std::size_t turn = 0; turn < kTurns; ++turn) {
    if (turn == 5) {
      const auto entries = shared->entry_count();
      const auto retained = shared->retained_bytes();
      shared.reset();
      shared = std::make_unique<ContinuationDiskStore>(
          Options(shared_directory.path()),
          [&](const ContinuationDiskEvent& event) {
            if (event.action == ContinuationDiskEventAction::kStored)
              written = event.written_bytes;
          });
      Expect(shared->entry_count() == entries &&
                 shared->retained_bytes() == retained,
             "a restart finds every copy and counts the same bytes");
    }
    const Tokens tokens = Turn(1, turn);
    Expect(Save(*shared, runner, tokens) && Save(whole, runner, tokens),
           "a turn is saved");
    const std::size_t fresh = (tokens.size() - last_tokens) * kRow * kLayers;
    const std::size_t own =
        kHead + kWindow * kRow + kEnd + tokens.size() * 4 + 64 * 1024;
    Expect(written <= fresh + own + 2 * kLayers * 256 * 1024,
           "a turn writes its new rows and one open block a layer, not all");
    last_tokens = tokens.size();
    Expect(shared->retained_bytes() == DirectoryBytes(shared_directory.path()),
           "the store counts every byte on the disk once");
    Tokens prompt = tokens;
    prompt.push_back(1);
    Expect(Restore(*shared, runner, prompt, "shared") == tokens.size() &&
               Restore(whole, runner, prompt, "whole") == tokens.size(),
           "the longest copy is restored");
  }
  for (std::size_t turn = 0; turn < kTurns; ++turn)
    Expect(Restore(*shared, runner, Turn(1, turn), "older turn") ==
               Turn(1, turn).size(),
           "every older copy is still whole");
  Expect(Files(shared_directory.path(), ".kvs").size() == kTurns &&
             Files(shared_directory.path(), ".kvc").empty(),
         "shared copies have their own suffix");
  Expect(shared->retained_bytes() * 3 < whole.retained_bytes(),
         "ten turns take less than a third of ten whole copies");
  std::cout << "ten turns: " << shared->retained_bytes() / kMiB
            << " MiB shared, " << whole.retained_bytes() / kMiB
            << " MiB whole\n";
}

/// Rows of the same tokens with other last bits must not be mixed up.
void SameTokensOtherBytes() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  ContinuationDiskStore store(Options(directory.path()));
  Expect(Save(store, runner, Turn(2, 1), 0), "first pass saved");
  const auto before = store.retained_bytes();
  Expect(Save(store, runner, Turn(2, 3), 9), "other pass saved");
  Expect(store.retained_bytes() - before > Turn(2, 3).size() * kRow * kLayers,
         "rows with other bytes are written whole");
  Expect(Restore(store, runner, Turn(2, 3), "other pass", 9) ==
                 Turn(2, 3).size() &&
             Restore(store, runner, Turn(2, 1), "first pass", 0) ==
                 Turn(2, 1).size(),
         "both come back as they were saved");
}

/// Two servers on one directory, each with its own index. Whatever one removes
/// under the other, the other misses or restores the right bytes.
void TwoServers() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  ContinuationDiskStore early(Options(directory.path()));
  ContinuationDiskStore first(Options(directory.path(), true, 20 * kMiB));
  for (std::size_t turn = 0; turn < 4; ++turn)
    Expect(Save(first, runner, Turn(3, turn)), "first server saves");
  const auto of_first = Files(directory.path(), ".kvp");
  ContinuationDiskStore second(Options(directory.path()));
  const auto before = DirectoryBytes(directory.path());
  Expect(Save(second, runner, Turn(3, 4)), "second server saves");
  Expect(DirectoryBytes(directory.path()) - before <
             Turn(3, 4).size() * kRow * kLayers,
         "a server that starts later shares the rows of the first one");
  Expect(Save(early, runner, Turn(3, 4)), "a server that knows no rows saves");
  // The first server fills its small budget with another chat. The packs that
  // the second one still names stay.
  for (std::size_t turn = 0; turn < 6; ++turn)
    Expect(Save(first, runner, Turn(4, turn)), "first server saves on");
  Expect(Restore(second, runner, Turn(3, 4), "named by the second") ==
             Turn(3, 4).size(),
         "a pack that another server names is not removed");
  // Someone else removes them: a program before this rule, or a person.
  for (const auto& pack : of_first)
    std::filesystem::remove(pack);
  Expect(Save(second, runner, Turn(3, 6)) &&
             Restore(second, runner, Turn(3, 6), "saved over gone packs") ==
                 Turn(3, 6).size(),
         "a save does not name packs that are gone");
  Expect(Restore(second, runner, Turn(3, 4), "removed under it") == 0,
         "a copy whose pack is gone is a miss");
  Expect(Restore(early, runner, Turn(3, 4), "own packs") == Turn(3, 4).size(),
         "a copy that names only its own packs is untouched");
  Expect(Save(second, runner, Turn(3, 5)) &&
             Restore(second, runner, Turn(3, 5), "written again") ==
                 Turn(3, 5).size(),
         "rows whose pack is gone are written again");
  // Both at once, on their own threads.
  std::vector<std::thread> servers;
  for (auto* store : {&second, &early})
    servers.emplace_back([&runner, store, chat = store == &early ? 5U : 6U] {
      for (std::size_t turn = 0; turn < 6; ++turn) {
        Expect(Save(*store, runner, Turn(chat, turn)), "saves side by side");
        Expect(Restore(*store, runner, Turn(chat, turn), "side by side") ==
                   Turn(chat, turn).size(),
               "restores side by side");
      }
    });
  for (auto& server : servers)
    server.join();
}

bool Unfinished(const std::filesystem::path& directory) {
  std::error_code error;
  for (std::filesystem::directory_iterator entry(directory, error), end;
       !error && entry != end; entry.increment(error))
    if (entry->path().filename().string().starts_with(".tmp-"))
      return true;
  return false;
}

/// A server killed at any moment of its writing. The next one restores only
/// whole copies, and nothing without an owner stays on the disk.
void KilledWhileWriting() {
  std::size_t with_copies = 0;
  std::size_t interrupted = 0;
  for (int round = 0; round < 8; ++round) {
    const TemporaryDirectory directory;
    const pid_t child = ::fork();
    Expect(child >= 0, "fork");
    if (child == 0) {
      const ChatRunner runner;
      ContinuationDiskStore store(Options(directory.path()));
      for (std::size_t turn = 0; turn < 40; ++turn)
        (void)Save(store, runner, Turn(7, turn % 8 + 8 * (turn / 8)));
      ::_exit(0);
    }
    // Some time later, and then as soon as a file is being written.
    ::usleep(static_cast<useconds_t>(round * 27000));
    for (int wait = 0; wait < 20000 && !Unfinished(directory.path()); ++wait)
      ::usleep(100);
    ::kill(child, SIGKILL);
    int status = 0;
    Expect(::waitpid(child, &status, 0) == child, "waitpid");
    interrupted += Unfinished(directory.path());
    const ChatRunner runner;
    ContinuationDiskStore store(Options(directory.path()));
    Expect(store.retained_bytes() == DirectoryBytes(directory.path()),
           "nothing without an owner stays after a crash");
    with_copies += store.entry_count() != 0;
    for (std::size_t turn = 0; turn < 40; ++turn)
      (void)Restore(store, runner, Turn(7, turn), "after a crash");
    Expect(
        Save(store, runner, Turn(8, 2)) &&
            Restore(store, runner, Turn(8, 2), "saves on") == Turn(8, 2).size(),
        "the next server saves on");
  }
  std::cout << "killed 8 times: " << with_copies << " with copies, "
            << interrupted << " in the middle of a file\n";
  Expect(with_copies >= 2 && interrupted >= 2,
         "the kills hit servers that were writing");
}

/// A write that fails half way, as on a full disk, for the pack and for the
/// copy's own file: no file and no byte of the budget stays behind.
void FullDisk() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  ContinuationDiskStore store(Options(directory.path()));
  Expect(Save(store, runner, Turn(9, 0)), "there was room once");
  const auto retained = store.retained_bytes();
  const auto files = Files(directory.path(), ".kvs").size() +
                     Files(directory.path(), ".kvp").size();
  std::signal(SIGXFSZ, SIG_IGN);
  rlimit limit{};
  Expect(::getrlimit(RLIMIT_FSIZE, &limit) == 0, "getrlimit");
  for (const rlim_t room : {rlim_t{1000}, rlim_t{20000}, rlim_t{600000}}) {
    rlimit small = limit;
    small.rlim_cur = room;
    Expect(::setrlimit(RLIMIT_FSIZE, &small) == 0, "setrlimit");
    const bool saved = Save(store, runner, Turn(9, 3));
    Expect(::setrlimit(RLIMIT_FSIZE, &limit) == 0, "setrlimit back");
    Expect(!saved, "a save without room fails");
    Expect(store.retained_bytes() == retained &&
               DirectoryBytes(directory.path()) == retained &&
               Files(directory.path(), ".kvs").size() +
                       Files(directory.path(), ".kvp").size() ==
                   files,
           "a failed save leaves nothing");
  }
  // The pack is published already when the copy that names it fails.
  for (const int renames : {0, 1}) {
    renames_left = renames;
    Expect(!Save(store, runner, Turn(9, 3)) && renames_left == -1,
           "a save that cannot be published fails");
    Expect(store.retained_bytes() == retained &&
               DirectoryBytes(directory.path()) == retained,
           "nor does it leave its pack");
  }
  Expect(Restore(store, runner, Turn(9, 3), "after a full disk") ==
             Turn(9, 0).size(),
         "older copies are untouched");
  // The failed saves named the first copy's pack; they must not hold it.
  FlipByte(Files(directory.path(), ".kvs").front(), 9000);
  Expect(Restore(store, runner, Turn(9, 0), "its only copy") == 0 &&
             DirectoryBytes(directory.path()) == 0,
         "a pack goes with the last copy that names it");
  Expect(store.retained_bytes() == 0, "and its bytes with it");
  Expect(
      Save(store, runner, Turn(9, 3)) &&
          Restore(store, runner, Turn(9, 3), "room again") == Turn(9, 3).size(),
      "with room again the turn is saved");
}

/// The budget: old copies go first, a pack goes with its last copy, and what
/// is left is whole.
void Eviction() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  constexpr std::size_t kCapacity = 40 * kMiB;
  ContinuationDiskStore store(Options(directory.path(), true, kCapacity));
  std::size_t last = 0;
  for (std::size_t turn = 0; turn < 8; ++turn) {
    for (const std::uint64_t chat : {10U, 11U, 12U}) {
      Expect(Save(store, runner, Turn(chat, turn)), "a turn is saved");
      Expect(store.retained_bytes() <= kCapacity &&
                 store.retained_bytes() == DirectoryBytes(directory.path()),
             "the budget holds and counts what is on the disk");
      last = Restore(store, runner, Turn(chat, turn), "newest");
      Expect(last == Turn(chat, turn).size(), "the newest copy is there");
    }
  }
  std::size_t left = 0;
  for (const std::uint64_t chat : {10U, 11U, 12U})
    for (std::size_t turn = 0; turn < 8; ++turn)
      left += Restore(store, runner, Turn(chat, turn), "what is left") != 0;
  Expect(left != 0 && store.entry_count() < 24, "some copies had to go");
  ContinuationDiskStore small(Options(directory.path(), true, 16 * kMiB));
  Expect(small.retained_bytes() <= 16 * kMiB &&
             small.retained_bytes() == DirectoryBytes(directory.path()),
         "a smaller budget holds from the start");
}

/// Damage of every kind is a miss, at once, and is gone afterwards.
void Damage() {
  const ChatRunner runner;
  const auto fill = [&](const std::filesystem::path& directory) {
    ContinuationDiskStore store(Options(directory));
    for (std::size_t turn = 0; turn < 6; ++turn)
      Expect(Save(store, runner, Turn(13, turn)), "a turn is saved");
  };
  const auto oldest_pack = [](const std::filesystem::path& directory) {
    // Named by every turn: the pack of the first save.
    auto packs = Files(directory, ".kvp");
    return *std::ranges::min_element(packs, {}, [](const auto& path) {
      return std::filesystem::last_write_time(path);
    });
  };
  {
    const TemporaryDirectory directory;
    fill(directory.path());
    FlipByte(oldest_pack(directory.path()), 1000);
    int misses = 0;
    ContinuationDiskStore store(
        Options(directory.path()), [&](const ContinuationDiskEvent& event) {
          misses +=
              event.action == ContinuationDiskEventAction::kMiss &&
              event.reason != server::ContinuationDiskEventReason::kNotFound;
        });
    Expect(Restore(store, runner, Turn(13, 5), "damaged pack") == 0,
           "a damaged block is a miss");
    Expect(misses == 1 && store.entry_count() == 0,
           "one read finds it, and no other copy is tried with it");
    Expect(DirectoryBytes(directory.path()) == store.retained_bytes(),
           "the damaged files are gone");
    Expect(Save(store, runner, Turn(13, 5)) &&
               Restore(store, runner, Turn(13, 5), "saved again") ==
                   Turn(13, 5).size(),
           "the rows are written again");
  }
  {
    const TemporaryDirectory directory;
    fill(directory.path());
    std::filesystem::remove(oldest_pack(directory.path()));
    ContinuationDiskStore store(Options(directory.path()));
    Expect(store.entry_count() == 0 && DirectoryBytes(directory.path()) == 0,
           "without a pack no copy that names it is kept, nor their packs");
  }
  {
    const TemporaryDirectory directory;
    fill(directory.path());
    const auto pack = oldest_pack(directory.path());
    std::filesystem::resize_file(pack, std::filesystem::file_size(pack) - 1);
    ContinuationDiskStore store(Options(directory.path()));
    Expect(Restore(store, runner, Turn(13, 5), "short pack") == 0,
           "a pack that was cut is a miss");
  }
  {
    // The same while the server runs: the next turn must not name it.
    const TemporaryDirectory directory;
    ContinuationDiskStore store(Options(directory.path()));
    Expect(Save(store, runner, Turn(13, 0)), "a turn is saved");
    std::filesystem::resize_file(Files(directory.path(), ".kvp").front(), 9);
    Expect(Save(store, runner, Turn(13, 1)) &&
               Restore(store, runner, Turn(13, 1), "saved over a short pack") ==
                   Turn(13, 1).size(),
           "a save does not name a pack that was cut");
  }
  for (const std::size_t offset :
       {std::size_t{9}, std::size_t{40}, std::size_t{200}, std::size_t{9000}}) {
    const TemporaryDirectory directory;
    fill(directory.path());
    const auto copies = Files(directory.path(), ".kvs");
    FlipByte(copies.front(), offset);
    ContinuationDiskStore store(Options(directory.path()));
    Expect(store.entry_count() == copies.size() - 1,
           "a copy with damaged metadata is dropped, the others stay");
    for (std::size_t turn = 0; turn < 6; ++turn)
      (void)Restore(store, runner, Turn(13, turn), "damaged metadata");
  }
  {
    // A pack without a copy: what a crash between the two files leaves.
    const TemporaryDirectory directory;
    fill(directory.path());
    const auto pack = directory.path() / "0123456789abcdef0123456789abcdef.kvp";
    std::ofstream(pack) << "rows of nobody";
    ContinuationDiskStore store(Options(directory.path()));
    Expect(!std::filesystem::exists(pack) && store.entry_count() == 6,
           "a pack that no copy names is removed at the start");
  }
}

/// Off is the old format, and either setting reads what the other wrote.
void SwitchAndRanges() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  {
    ContinuationDiskStore off(Options(directory.path(), false));
    Expect(Save(off, runner, Turn(14, 1)), "saved without sharing");
    Expect(Files(directory.path(), ".kvc").size() == 1 &&
               Files(directory.path(), ".kvs").empty() &&
               Files(directory.path(), ".kvp").empty(),
           "off writes one whole file");
  }
  {
    ContinuationDiskStore on(Options(directory.path()));
    Expect(Restore(on, runner, Turn(14, 1), "whole file") == Turn(14, 1).size(),
           "on reads whole files");
    Expect(Save(on, runner, Turn(14, 3)), "saved with sharing");
  }
  ContinuationDiskStore off(Options(directory.path(), false));
  Expect(off.entry_count() == 2 && Restore(off, runner, Turn(14, 3),
                                           "shared file") == Turn(14, 3).size(),
         "off reads shared files");

  // A family that names its rows wrongly loses the saving, not the bytes.
  for (const auto ranges :
       {ChatRunner::Ranges::kNone, ChatRunner::Ranges::kOverlap,
        ChatRunner::Ranges::kOutside, ChatRunner::Ranges::kWholePayload}) {
    const TemporaryDirectory other;
    const ChatRunner wrong(ranges);
    ContinuationDiskStore store(Options(other.path()));
    for (std::size_t turn = 0; turn < 3; ++turn)
      Expect(Save(store, wrong, Turn(15, turn)) &&
                 Restore(store, wrong, Turn(15, turn), "wrong ranges") ==
                     Turn(15, turn).size(),
             "wrong ranges still restore the saved bytes");
    Expect(ranges == ChatRunner::Ranges::kWholePayload ||
               Files(other.path(), ".kvs").empty(),
           "ranges that make no sense are written whole");
  }

  // Copies of another build are kept, counted and never restored.
  const TemporaryDirectory builds;
  const ChatRunner other_build(ChatRunner::Ranges::kLayers, false);
  {
    ContinuationDiskStore store(Options(builds.path()));
    Expect(Save(store, other_build, Turn(16, 1)), "another build saves");
  }
  ContinuationDiskStore store(Options(builds.path()));
  Expect(store.entry_count() == 1 &&
             store.retained_bytes() == DirectoryBytes(builds.path()) &&
             Restore(store, other_build, Turn(16, 1), "other build") == 0,
         "another build's copy is kept and not restored");
}

/// Two stores on one directory: the second names the first one's pack, and
/// the first one's eviction must not break the second one's longer turn.
void CrossServerPackSharing() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  ContinuationDiskStore first(Options(directory.path(), true, 20 * kMiB));
  Expect(Save(first, runner, Turn(30, 0)), "first server saves a chat");
  ContinuationDiskStore second(Options(directory.path()));
  Expect(Restore(second, runner, Turn(30, 0), "second sees it") ==
             Turn(30, 0).size(),
         "the second server restores the first one's chat");
  const auto before = DirectoryBytes(directory.path());
  Expect(Save(second, runner, Turn(30, 1)), "second saves a longer turn");
  Expect(DirectoryBytes(directory.path()) - before <
             Turn(30, 1).size() * kRow * kLayers,
         "the longer turn names the first one's pack");
  for (std::uint64_t chat = 310; chat < 322; ++chat)
    Expect(Save(first, runner, Apart(chat)), "first saves on");
  Expect(Restore(first, runner, Turn(30, 0), "first dropped it") == 0,
         "the first server evicted its own copy");
  Expect(Restore(second, runner, Turn(30, 1), "longer turn survives") ==
             Turn(30, 1).size(),
         "the longer turn still restores byte for byte");
}

/// After both servers drop every entry that names a pack, its file is gone.
void PackGoneWhenNoServerNamesIt() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  ContinuationDiskStore first(Options(directory.path(), true, 20 * kMiB));
  Expect(Save(first, runner, Turn(40, 0)), "first saves");
  ContinuationDiskStore second(Options(directory.path(), true, 20 * kMiB));
  Expect(Save(second, runner, Turn(40, 1)), "second saves longer");
  const auto packs_before = Files(directory.path(), ".kvp");
  Expect(!packs_before.empty(), "packs are on the disk");
  for (std::uint64_t chat = 410; chat < 422; ++chat) {
    Expect(Save(first, runner, Apart(chat)), "first saves on");
    Expect(Save(second, runner, Apart(chat + 100)), "second saves on");
  }
  Expect(Restore(first, runner, Turn(40, 0), "first gone") == 0 &&
             Restore(second, runner, Turn(40, 1), "second gone") == 0,
         "both dropped every entry that names the pack");
  for (const auto& pack : packs_before)
    Expect(!std::filesystem::exists(pack), "the pack file is gone");
}

/// A save that cannot fit even after evicting everything is refused and the
/// old entry stays.
void BudgetKeepsOldEntry() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  const Tokens old_tokens = Turn(50, 0);
  const Tokens new_tokens = Turn(50, 1);
  const Bytes new_payload = Payload(new_tokens, 0);
  const auto descriptor = runner.Descriptor();
  const std::size_t identity_bytes =
      descriptor.persistence->compatibility_identity.size();
  const std::size_t file_bytes_new = ContinuationDiskStore::FileBytesFor(
      identity_bytes, new_tokens.size(), new_payload.size());
  ContinuationDiskStore store(Options(directory.path(), true, file_bytes_new));
  Expect(Save(store, runner, old_tokens), "the old entry is saved");
  Expect(!Save(store, runner, new_tokens), "the save is refused");
  Expect(Restore(store, runner, old_tokens, "old entry") == old_tokens.size(),
         "the old entry can still be restored");
}

/// While another server saves, no pack may go, so evicting gives no room: the
/// save is refused and the other chats stay. Afterwards it works again.
void BusyDirectoryKeepsEntries() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  ContinuationDiskStore store(Options(directory.path(), true, 20 * kMiB));
  std::uint64_t chat = 700;
  for (; chat < 712; ++chat)
    Expect(Save(store, runner, Apart(chat)), "a chat is saved");
  const std::size_t kept = Files(directory.path(), ".kvs").size();
  Expect(kept > 2 && kept < 12, "the budget is full");
  const int other = ::open(directory.path().c_str(), O_RDONLY | O_DIRECTORY);
  Expect(other >= 0 && ::flock(other, LOCK_SH) == 0, "another server saves");
  // The file of the first evicted chat gives a little room, its pack none.
  std::size_t saved = 0;
  for (std::uint64_t next = 720; next < 726; ++next)
    saved += Save(store, runner, Apart(next)) ? 1 : 0;
  Expect(saved <= 1, "no room while it saves");
  Expect(Files(directory.path(), ".kvs").size() + 1 >= kept,
         "at most one chat went");
  ::close(other);
  Expect(Save(store, runner, Apart(730)), "room again afterwards");
}

/// A file of a later format may name any pack, so none is deleted while it is
/// there. A damaged one names none: its owner cannot use it either.
void FilesOfOtherServers() {
  const auto keeps = [](std::uint32_t version) {
    const TemporaryDirectory directory;
    const ChatRunner runner;
    ContinuationDiskStore store(Options(directory.path(), true, 20 * kMiB));
    Expect(Save(store, runner, Turn(80, 0)), "a chat is saved");
    const auto packs = Files(directory.path(), ".kvp");
    std::ifstream stored(Files(directory.path(), ".kvs").front(),
                         std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(stored)), {});
    std::memcpy(bytes.data() + 8, &version, sizeof(version));
    std::ofstream(directory.path() / "of-another-server.kvs", std::ios::binary)
        << bytes;
    for (std::uint64_t chat = 800; chat < 812; ++chat)
      (void)Save(store, runner, Apart(chat));
    Expect(Restore(store, runner, Turn(80, 0), "the first chat") == 0,
           "the first chat was evicted");
    return std::ranges::all_of(
        packs, [](const auto& pack) { return std::filesystem::exists(pack); });
  };
  Expect(keeps(4), "a later format may name the pack: it stays");
  Expect(!keeps(2), "a damaged file names no pack: it goes");
}

/// A stored file never changes, so what another server's file names is read
/// from the disk once and not again for every chat that is evicted.
void FilesOfOtherServersAreReadOnce() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  ContinuationDiskStore store(Options(directory.path(), true, 20 * kMiB));
  Expect(Save(store, runner, Turn(80, 0)), "a chat is saved");
  std::ifstream stored(Files(directory.path(), ".kvs").front(),
                       std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(stored)), {});
  const auto write = [&](const char* name, std::uint32_t version) {
    std::memcpy(bytes.data() + 8, &version, sizeof(version));
    std::ofstream(directory.path() / name, std::ios::binary) << bytes;
  };
  const auto evict_all = [&](std::uint64_t first) {
    const auto packs = Files(directory.path(), ".kvp");
    for (std::uint64_t chat = first; chat < first + 12; ++chat)
      (void)Save(store, runner, Apart(chat));
    return std::ranges::none_of(
        packs, [](const auto& pack) { return std::filesystem::exists(pack); });
  };
  write("of-another-server.kvs", 2);
  Expect(evict_all(800), "the packs go with their chats");
  // A later format under the same name would stop that if it were read.
  write("of-another-server.kvs", 4);
  Expect(evict_all(900), "the file is not read a second time");
  write("of-a-third-server.kvs", 4);
  Expect(!evict_all(1000), "a new file is");
}

/// A copy over the staging budget is not restored and nothing else is lost.
void StagingRefusesLargeCopy() {
  const TemporaryDirectory directory;
  const ChatRunner runner;
  ContinuationDiskStore big(Options(directory.path()));
  Expect(Save(big, runner, Turn(60, 0)), "a small turn is saved");
  Expect(Save(big, runner, Turn(60, 3)), "a larger turn is saved");
  const Tokens small = Turn(60, 0);
  const Tokens large = Turn(60, 3);
  const Bytes small_payload = Payload(small, 0);
  const Bytes large_payload = Payload(large, 0);
  const auto descriptor = runner.Descriptor();
  const std::size_t identity_bytes =
      descriptor.persistence->compatibility_identity.size();
  const std::size_t small_bytes = ContinuationDiskStore::FileBytesFor(
      identity_bytes, small.size(), small_payload.size());
  const std::size_t large_bytes = ContinuationDiskStore::FileBytesFor(
      identity_bytes, large.size(), large_payload.size());
  Expect(small_bytes < large_bytes, "the turns differ in size");
  const std::size_t staging = (small_bytes + large_bytes) / 2;
  auto options = Options(directory.path());
  options.staging_capacity_bytes = staging;
  ContinuationDiskStore small_store(options);
  Expect(
      Restore(small_store, runner, large, "large over staging") == small.size(),
      "the large copy is left out, the smaller one of its chat is used");
  Expect(Restore(small_store, runner, small, "small turn") == small.size(),
         "nothing else is dropped");
}

}  // namespace

int main() {
  // First, while this process has one thread: it forks.
  KilledWhileWriting();
  GrowingChatWithRestart();
  SameTokensOtherBytes();
  TwoServers();
  FullDisk();
  Eviction();
  Damage();
  SwitchAndRanges();
  CrossServerPackSharing();
  PackGoneWhenNoServerNamesIt();
  BudgetKeepsOldEntry();
  BusyDirectoryKeepsEntries();
  FilesOfOtherServers();
  FilesOfOtherServersAreReadOnce();
  StagingRefusesLargeCopy();
  std::cout << "continuation disk store shared tests passed\n";
  return 0;
}
