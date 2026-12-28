// The loaded programs of one runtime, one for every row count M and input width
// K that a prompt needed.
//
// A stream is loaded only when the manifest beside it names it with the right
// sha256. When there is none for (M, K), the answer is "no": a stream made for
// fewer rows would leave the rest of the rows out.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>

namespace superroc::npu {

// Loads the instruction stream `insts`; returns its program number, or -1 with
// the reason in `error`.
using ProgramLoader =
    std::function<int(const std::string& insts, std::string* error)>;

class ProgramCache {
public:
  // The program for (m, k), loaded with `load` on the first call. -1 with the
  // reason in `error` when there is none; that answer is kept too.
  int Get(std::uint32_t m, std::uint32_t k, const std::string& npu_dir,
          const ProgramLoader& load, std::string* error);

  // Enters a program that is loaded already.
  void Remember(std::uint32_t m, std::uint32_t k, int id);

  bool Contains(std::uint32_t m, std::uint32_t k) const;
  std::size_t size() const noexcept { return entries_.size(); }

private:
  struct Entry {
    bool found{false};
    int id{-1};
    std::string error;
  };

  std::map<std::pair<std::uint32_t, std::uint32_t>, Entry> entries_;
};

}  // namespace superroc::npu
