#pragma once

#include <cstdint>
#include <filesystem>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/logits/ids.hpp"
#include "src/cli/logits/rows.hpp"

namespace superroc::cli::logits {

struct ManifestInfo {
  std::string version;
  std::string commit;
  std::string model;
  std::uint64_t file_size = 0;
  std::string architecture;
  std::size_t vocabulary = 0;
  std::string path;
  std::string recipe;
  std::string overlay;
  std::vector<std::pair<std::string, std::string>> env;
  std::string device;
};

// Writes one vocabulary row as little-endian float32. False on a stream
// error. A non-finite value is reported separately by the caller.
bool WriteRowBytes(std::ostream& out, std::span<const float> row);

bool FiniteRow(std::span<const float> row);

std::size_t RowsFor(std::size_t ids, bool all_rows);

std::uint64_t BytesNeeded(const std::vector<Text>& texts, std::size_t vocab,
                          bool all_rows);

// Creates `dir` if missing. Refuses when a file this run would write already
// exists. Code 2 on those refusals.
int PrepareOutDir(const std::filesystem::path& dir,
                  const std::vector<Text>& texts, std::string* error);

int CheckFreeSpace(const std::filesystem::path& dir, std::uint64_t needed,
                   std::string* error);

// Runs every text, writes window files, then the manifest. `source` may be
// null only when every text asks for zero rows. Returns 0, 1 or 2.
int WriteLogits(const std::filesystem::path& dir,
                const std::vector<Text>& texts, bool all_rows,
                RowSource* source, const ManifestInfo& info, std::ostream& err,
                std::string* error);

}  // namespace superroc::cli::logits
