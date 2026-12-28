#include "src/core/driver_memory.hpp"

#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using superroc::core::DriverMemoryLimit;
using superroc::core::FitsDriverMemory;
using superroc::core::kDriverMemoryReserve;
using superroc::core::ModelFileBytes;

void Expect(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}

class Directory {
public:
  Directory()
      : path_(std::filesystem::temp_directory_path() /
              ("driver_memory_test-" + std::to_string(::getpid()))) {
    std::filesystem::create_directories(path_);
  }
  ~Directory() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }
  Directory(const Directory&) = delete;
  Directory& operator=(const Directory&) = delete;

  std::string File(const std::string& name, std::size_t bytes) const {
    const std::filesystem::path file = path_ / name;
    std::ofstream(file) << std::string(bytes, 'x');
    return file.string();
  }

private:
  std::filesystem::path path_;
};

std::uint64_t Bytes(const std::vector<std::string>& args) {
  std::vector<const char*> pointers;
  for (const std::string& arg : args)
    pointers.push_back(arg.c_str());
  return ModelFileBytes(pointers);
}

void TestCountsEveryModelFileOnce() {
  const Directory directory;
  const std::string model = directory.File("model.gguf", 1000);
  const std::string drafter = directory.File("drafter.gguf", 200);
  const std::string text = directory.File("notes.txt", 5000);
  Expect(Bytes({"superroc", "serve", "llm", "-m", model}) == 1000, "one file");
  Expect(Bytes({"-m", model, "--mtp-model=" + drafter}) == 1200,
         "a drafter given with an equals sign counts too");
  Expect(Bytes({"-m", model, "--mtp-model", model}) == 1000,
         "the same file counts once");
  Expect(Bytes({"-m", text}) == 0, "other files do not count");
  Expect(Bytes({"-m", "/no/such/model.gguf"}) == 0, "nor does a missing one");
  Expect(Bytes({}) == 0, "nor does nothing");
}

void TestCountsAllPartsOfASplitFile() {
  const Directory directory;
  const std::string first = directory.File("big-00001-of-00003.gguf", 100);
  (void)directory.File("big-00002-of-00003.gguf", 100);
  (void)directory.File("big-00003-of-00003.gguf", 50);
  (void)directory.File("big-00004-of-00004.gguf", 7);
  Expect(Bytes({"-m", first}) == 250, "every part of the set, no other file");
  const std::string lone = directory.File("lone-00001-of-99999.gguf", 3);
  Expect(Bytes({"-m", lone}) == 3, "the count ends at the first missing part");
  const std::string odd = directory.File("odd-0000x-of-00003.gguf", 9);
  Expect(Bytes({"-m", odd}) == 9, "a name that only looks like a part");
}

void TestLimit() {
  const Directory directory;
  const auto page = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
  Expect(DriverMemoryLimit(directory.File("limit", 0)) == 0, "empty file");
  Expect(DriverMemoryLimit("/no/such/file") == 0, "missing file");
  const std::string path = directory.File("pages", 0);
  std::ofstream(path) << "33554432\n";
  Expect(DriverMemoryLimit(path) == 33554432 * page, "pages times page size");
}

void TestFitsWithRoomForSavedChats() {
  constexpr std::uint64_t kGiB = 1ULL << 30;
  Expect(FitsDriverMemory(22 * kGiB, 62 * kGiB),
         "22 GiB fit when the driver has half of 124 GiB");
  Expect(!FitsDriverMemory(23 * kGiB, 62 * kGiB), "23 GiB do not");
  Expect(FitsDriverMemory(80 * kGiB, 128 * kGiB), "80 GiB fit in 128 GiB");
  Expect(!FitsDriverMemory(0, 128 * kGiB), "an unknown size does not count");
  Expect(!FitsDriverMemory(kGiB, 0), "an unknown limit does not count");
  Expect(!FitsDriverMemory(1, kDriverMemoryReserve), "the reserve alone");
}

}  // namespace

int main() {
  try {
    TestCountsEveryModelFileOnce();
    TestCountsAllPartsOfASplitFile();
    TestLimit();
    TestFitsWithRoomForSavedChats();
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
  return 0;
}
