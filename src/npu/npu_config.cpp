#include "src/npu/npu_config.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

#include "src/core/crypto/sha256.hpp"
#include "src/core/env.hpp"
#include "src/core/json.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"

namespace superroc::npu {
namespace {

std::string BaseName(const std::string& path) {
  const std::string::size_type slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

}  // namespace

std::uint32_t ProgramRowsForRows(std::uint32_t rows) {
  // 64 bits, so that a row count near the 32-bit maximum cannot wrap.
  const std::uint64_t wide = rows;
  const std::uint64_t rounded =
      ((wide + kProgramRowQuantum - 1) / kProgramRowQuantum) *
      kProgramRowQuantum;
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(
      std::max<std::uint64_t>(rounded, kProgramRowsMin), kProgramRows));
}

std::uint32_t BalancedSlices(std::uint32_t slices, std::uint32_t most,
                             double gpu, double npu) {
  if (!(npu > 0.0) || !(gpu > 0.0)) {
    return slices;
  }
  const double balanced = static_cast<double>(slices) * gpu / npu;
  return static_cast<std::uint32_t>(
      std::clamp(balanced, 1.0, static_cast<double>(most)));
}

std::uint32_t ShareWithoutWaits(std::uint32_t share, std::uint32_t all,
                                double npu, double waited) {
  if (share == 0 || share >= all || !(npu > waited) || !(waited > 0.0)) {
    return share;
  }
  // One part less is less work for the NPU and more for the GPU.
  const double npu_part = npu / share;
  const double gpu_part = (npu - waited) / (all - share);
  const double parts = std::nearbyint(waited / (npu_part + gpu_part));
  return static_cast<std::uint32_t>(std::max(1.0, share - parts));
}

std::uint32_t SlicesThatFit(std::uint32_t wanted, std::size_t per_slice,
                            std::size_t fixed, std::size_t available,
                            std::size_t reserve) {
  if (available < reserve || available - reserve < fixed || per_slice == 0) {
    return 0;
  }
  return static_cast<std::uint32_t>(
      std::min<std::size_t>(wanted, (available - reserve - fixed) / per_slice));
}

std::uint32_t RunTimeoutMs(const char* text) {
  constexpr std::uint32_t kDefault = 8000;
  constexpr long kLongest = 600000;
  const std::string_view view = text != nullptr ? text : "";
  long value = 0;
  const auto [end, error] =
      std::from_chars(view.data(), view.data() + view.size(), value);
  if (view.empty() || error != std::errc() || end != view.data() + view.size())
    return kDefault;
  return static_cast<std::uint32_t>(std::clamp(value, 1L, kLongest));
}

std::uint32_t RunTimeoutMs() {
  return RunTimeoutMs(::superroc::core::GetEnv("SUPERROC_NPU_TIMEOUT_MS"));
}

bool TraceOn() {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_NPU_TRACE");
    return e != nullptr && std::string_view(e) == "1";
  }();
  return on;
}

ProgramFiles ProgramFilesFor(const std::string& npu_dir, std::uint32_t m,
                             std::uint32_t k) {
  return {npu_dir + "/gemm.xclbin",
          npu_dir + "/gemm-" + std::to_string(m) + "x" + std::to_string(k) +
              ".insts",
          npu_dir + "/programs.manifest.json"};
}

ProgramFiles LevelFilesFor(const std::string& npu_dir) {
  // One image per step set; set 1 keeps the names it has always had.
  const int set = core::CurrentFp4Steps();
  if (set == 1) {
    return {npu_dir + "/levels.xclbin", "", npu_dir + "/levels.manifest.json"};
  }
  const std::string base = npu_dir + "/levels-set" + std::to_string(set);
  return {base + ".xclbin", "", base + ".manifest.json"};
}

namespace {

bool Refuse(std::string* error, const std::string& reason) {
  if (error != nullptr) {
    *error = reason;
  }
  return false;
}

bool ReadManifest(const std::string& path, superroc::json::Value* manifest,
                  std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open()) {
    return Refuse(error, "cannot open the program manifest: " + path);
  }
  std::ostringstream text;
  text << input.rdbuf();
  if (input.bad()) {
    return Refuse(error, "cannot read the program manifest: " + path);
  }
  try {
    *manifest = superroc::json::parse(text.str());
  } catch (const std::exception& parse_error) {
    return Refuse(error, "cannot parse the program manifest: " +
                             std::string(parse_error.what()));
  }
  return manifest->is_object() ||
         Refuse(error, "the program manifest is not a JSON object");
}

// `file` has the sha256 of its entry in the manifest.
bool VerifyFile(const std::string& file, const superroc::json::Value& entry,
                std::string* error) {
  const std::string name = BaseName(file);
  std::string digest;
  try {
    digest = superroc::crypto::Sha256FileHex(file);
  } catch (const std::exception& hash_error) {
    return Refuse(error, "cannot hash " + name + ": " + hash_error.what());
  }
  return digest == entry.member_str("sha256") ||
         Refuse(error, "the sha256 of " + name +
                           " does not match the program manifest");
}

bool VerifyImage(const std::string& file, const superroc::json::Value& manifest,
                 std::string* error) {
  const superroc::json::Value* xclbin = manifest.find("xclbin");
  if (xclbin == nullptr || !xclbin->is_object()) {
    return Refuse(error, "the program manifest names no xclbin");
  }
  const std::string name = BaseName(file);
  if (xclbin->member_str("file") != name) {
    return Refuse(error, "the program manifest xclbin entry names " +
                             xclbin->member_str("file") + ", not " + name);
  }
  return VerifyFile(file, *xclbin, error);
}

}  // namespace

bool VerifyImage(const ProgramFiles& files, std::string* error) {
  superroc::json::Value manifest;
  return ReadManifest(files.manifest, &manifest, error) &&
         VerifyImage(files.xclbin, manifest, error);
}

bool VerifyProgram(const ProgramFiles& files, std::uint32_t m, std::uint32_t k,
                   std::string* error) {
  superroc::json::Value manifest;
  if (!ReadManifest(files.manifest, &manifest, error)) {
    return false;
  }
  const superroc::json::Value* entries = manifest.find("files");
  if (entries == nullptr || !entries->is_array()) {
    return Refuse(error, "the program manifest has no files array");
  }
  const superroc::json::Value* entry = nullptr;
  for (const superroc::json::Value& candidate : entries->items()) {
    if (candidate.is_object() && candidate.member_size("M") == m &&
        candidate.member_size("K") == k) {
      entry = &candidate;
      break;
    }
  }
  const std::string shape =
      "M=" + std::to_string(m) + " K=" + std::to_string(k);
  if (entry == nullptr) {
    return Refuse(error, "the program manifest has no entry for " + shape);
  }
  const std::string insts_name = BaseName(files.insts);
  if (entry->member_str("file") != insts_name) {
    return Refuse(error, "the program manifest entry for " + shape + " names " +
                             entry->member_str("file") + ", not " + insts_name);
  }
  return VerifyFile(files.insts, *entry, error) &&
         VerifyImage(files.xclbin, manifest, error);
}

}  // namespace superroc::npu
