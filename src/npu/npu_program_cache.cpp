#include "src/npu/npu_program_cache.hpp"

#include <cstdio>
#include <string>
#include <utility>

#include "src/npu/npu_config.hpp"

namespace superroc::npu {

int ProgramCache::Get(std::uint32_t m, std::uint32_t k,
                      const std::string& npu_dir, const ProgramLoader& load,
                      std::string* error) {
  const std::pair<std::uint32_t, std::uint32_t> key{m, k};
  const auto cached = entries_.find(key);
  if (cached != entries_.end()) {
    if (error != nullptr) {
      *error = cached->second.error;
    }
    return cached->second.id;
  }
  Entry entry;
  const ProgramFiles program = ProgramFilesFor(npu_dir, m, k);
  std::string reason;
  if (VerifyProgram(program, m, k, &reason)) {
    const int id = load(program.insts, &reason);
    if (id >= 0) {
      entry.found = true;
      entry.id = id;
      reason.clear();
      if (TraceOn()) {
        std::fprintf(stderr, "npu-program: M=%u K=%u id=%d insts=%s\n", m, k,
                     id, program.insts.c_str());
        std::fflush(stderr);
      }
    }
  }
  if (!entry.found) {
    if (reason.empty()) {
      reason = "the program was refused";
    }
    entry.error = reason;
  }
  entries_.emplace(key, entry);
  if (error != nullptr) {
    *error = entry.error;
  }
  return entry.id;
}

void ProgramCache::Remember(std::uint32_t m, std::uint32_t k, int id) {
  Entry entry;
  entry.found = id >= 0;
  entry.id = id;
  entries_[std::make_pair(m, k)] = std::move(entry);
}

bool ProgramCache::Contains(std::uint32_t m, std::uint32_t k) const {
  return entries_.find(std::make_pair(m, k)) != entries_.end();
}

}  // namespace superroc::npu
