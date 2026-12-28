// Which instruction stream a prompt piece gets: the one for its rows rounded
// up, loaded once, and none that the manifest does not vouch for. CPU only.
#include "src/npu/npu_program_cache.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/npu/npu_config.hpp"

using superroc::npu::ProgramCache;
using superroc::npu::ProgramLoader;

namespace {

int g_failures = 0;

void Check(bool cond, const char* name, int line) {
  if (cond)
    return;
  ++g_failures;
  std::cerr << "FAIL " << name << " (line " << line << ")\n";
}
#define CHECK(cond) Check((cond), #cond, __LINE__)

struct Installed {
  std::filesystem::path root;
  std::filesystem::path xclbin;
};

// Writes one image, the streams for `shapes` and a manifest with their real
// digests.
Installed MakeInstall(
    const std::filesystem::path& root,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& shapes) {
  Installed installed;
  installed.root = root;
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  installed.xclbin = root / "gemm.xclbin";
  std::ofstream(installed.xclbin) << "image";
  std::string entries;
  for (const auto& shape : shapes) {
    const std::string name = "gemm-" + std::to_string(shape.first) + "x" +
                             std::to_string(shape.second) + ".insts";
    const std::filesystem::path path = root / name;
    std::ofstream(path) << "stream " << name;
    const std::string digest = superroc::crypto::Sha256FileHex(path);
    if (!entries.empty()) {
      entries += ",";
    }
    entries += "{\"M\":" + std::to_string(shape.first) +
               ",\"K\":" + std::to_string(shape.second) + ",\"file\":\"" +
               name + "\",\"sha256\":\"" + digest + "\"}";
  }
  std::ofstream manifest(root / "programs.manifest.json");
  manifest << "{\"xclbin\":{\"file\":\"gemm.xclbin\","
              "\"sha256\":\""
           << superroc::crypto::Sha256FileHex(installed.xclbin)
           << "\"},\"files\":[" << entries << "]}";
  return installed;
}

// A loader that hands out ids 7, 8, ... and records every stream it was
// asked to load.
struct CountingLoader {
  std::vector<std::string> streams;
  int next_id{7};

  ProgramLoader Loader() {
    return [this](const std::string& insts, std::string*) {
      streams.push_back(insts);
      return next_id++;
    };
  }
};

// A stream is loaded once per (M, K); the same chunk gets the same handle
// back, and a different M loads a different stream.
void TestLoadsEachProgramOnce() {
  const Installed installed = MakeInstall(
      std::filesystem::temp_directory_path() / "superroc-npu-program-cache-hit",
      {{1536, 5120}, {2048, 5120}});
  ProgramCache cache;
  CountingLoader loader;
  std::string error;

  const int first =
      cache.Get(1536, 5120, installed.root.string(), loader.Loader(), &error);
  CHECK(first == 7);
  CHECK(error.empty());
  CHECK(loader.streams.size() == 1);
  CHECK(loader.streams[0] ==
        (installed.root / "gemm-1536x5120.insts").string());

  const int again =
      cache.Get(1536, 5120, installed.root.string(), loader.Loader(), &error);
  CHECK(again == first);
  CHECK(loader.streams.size() == 1);
  CHECK(cache.size() == 1);

  const int other =
      cache.Get(2048, 5120, installed.root.string(), loader.Loader(), &error);
  CHECK(other == 8);
  CHECK(loader.streams.size() == 2);
  CHECK(cache.size() == 2);

  std::filesystem::remove_all(installed.root);
}

// A (M, K) with no installed stream is a miss: the loader is never called,
// no other M is tried, and the miss is remembered.
void TestMissingProgramIsAMiss() {
  const Installed installed =
      MakeInstall(std::filesystem::temp_directory_path() /
                      "superroc-npu-program-cache-miss",
                  {{1536, 5120}});
  ProgramCache cache;
  CountingLoader loader;
  std::string error;

  CHECK(cache.Get(2048, 5120, installed.root.string(), loader.Loader(),
                  &error) == -1);
  CHECK(!error.empty());
  CHECK(loader.streams.empty());
  CHECK(cache.Contains(2048, 5120));
  // The cached miss is not re-checked (and still not loaded).
  CHECK(cache.Get(2048, 5120, installed.root.string(), loader.Loader(),
                  &error) == -1);
  CHECK(loader.streams.empty());

  std::filesystem::remove_all(installed.root);
}

// A stream the manifest does not vouch for (a digest mismatch) is a miss.
void TestUnvouchedStreamIsAMiss() {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / "superroc-npu-program-cache-bad";
  const Installed installed = MakeInstall(root, {{1536, 5120}});
  // Corrupt the stream after the manifest was written: its digest no longer
  // matches.
  std::ofstream(root / "gemm-1536x5120.insts") << "tampered";
  ProgramCache cache;
  CountingLoader loader;
  std::string error;

  CHECK(cache.Get(1536, 5120, installed.root.string(), loader.Loader(),
                  &error) == -1);
  CHECK(!error.empty());
  CHECK(loader.streams.empty());

  std::filesystem::remove_all(installed.root);
}

// A loader failure is a miss and is not retried on the next layer.
void TestLoaderFailureIsAMiss() {
  const Installed installed =
      MakeInstall(std::filesystem::temp_directory_path() /
                      "superroc-npu-program-cache-fail",
                  {{1536, 5120}});
  ProgramCache cache;
  int calls = 0;
  const ProgramLoader loader = [&calls](const std::string&,
                                        std::string* error) {
    ++calls;
    if (error != nullptr) {
      *error = "the runtime refused the program";
    }
    return -1;
  };
  std::string error;

  CHECK(cache.Get(1536, 5120, installed.root.string(), loader, &error) == -1);
  CHECK(!error.empty());
  CHECK(calls == 1);
  CHECK(cache.Get(1536, 5120, installed.root.string(), loader, &error) == -1);
  CHECK(calls == 1);

  std::filesystem::remove_all(installed.root);
}

// The primary program of the runtime is remembered, not loaded again.
void TestRememberedProgramIsNotLoaded() {
  ProgramCache cache;
  CountingLoader loader;
  std::string error;
  cache.Remember(4096, 5120, 0);
  CHECK(cache.Contains(4096, 5120));
  CHECK(cache.Get(4096, 5120, "/nonexistent", loader.Loader(), &error) == 0);
  CHECK(error.empty());
  CHECK(loader.streams.empty());
}

}  // namespace

int main() {
  TestLoadsEachProgramOnce();
  TestMissingProgramIsAMiss();
  TestUnvouchedStreamIsAMiss();
  TestLoaderFailureIsAMiss();
  TestRememberedProgramIsNotLoaded();
  if (g_failures != 0) {
    std::cerr << g_failures << " checks failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}
