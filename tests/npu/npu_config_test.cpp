// The settings of the NPU path and the check of its program files. No NPU.
#include "src/npu/npu_config.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "src/core/crypto/sha256.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"

namespace {

int g_failures = 0;

void Check(bool cond, const char* name, int line) {
  if (cond)
    return;
  ++g_failures;
  std::cerr << "FAIL " << name << " (line " << line << ")\n";
}
#define CHECK(cond) Check((cond), #cond, __LINE__)

// The bound on a run: a number between 1 and 600000, else the default.
void TestTimeout() {
  using superroc::npu::RunTimeoutMs;
  CHECK(RunTimeoutMs(nullptr) == 8000);
  CHECK(RunTimeoutMs("") == 8000);
  CHECK(RunTimeoutMs("2500") == 2500);
  CHECK(RunTimeoutMs("0") == 1);
  CHECK(RunTimeoutMs("-4") == 1);
  CHECK(RunTimeoutMs("900000") == 600000);
  CHECK(RunTimeoutMs("8 s") == 8000);
  CHECK(RunTimeoutMs("soon") == 8000);
}

// A run takes the stream of the row count it rounds up to.
void TestProgramRows() {
  using superroc::npu::ProgramRowsForRows;
  CHECK(ProgramRowsForRows(1) == 1024);
  CHECK(ProgramRowsForRows(1024) == 1024);
  CHECK(ProgramRowsForRows(1025) == 1536);
  CHECK(ProgramRowsForRows(3917) == 4096);
  CHECK(ProgramRowsForRows(4096) == 4096);
  CHECK(ProgramRowsForRows(0xFFFFFFFFU) == 4096);
}

void TestBalancedSlices() {
  using superroc::npu::BalancedSlices;
  // A fast NPU waits for the GPU: more columns, but not more than it has.
  CHECK(BalancedSlices(8, 17, 3.0, 2.0) == 12);
  CHECK(BalancedSlices(13, 13, 3.0, 2.0) == 13);
  // The GPU waits for a slow one: fewer, rounded down.
  CHECK(BalancedSlices(13, 13, 2.0, 3.0) == 8);
  CHECK(BalancedSlices(2, 13, 0.1, 5.0) == 1);
  // Nothing was measured.
  CHECK(BalancedSlices(13, 13, 1.0, 0.0) == 13);
}

void TestShareWithoutWaits() {
  using superroc::npu::ShareWithoutWaits;
  // 20 of 40 parts, the NPU 100 ms, the GPU done after 60: 5 ms and 3 ms a
  // part, so 5 parts less make both 75 ms.
  CHECK(ShareWithoutWaits(20, 40, 0.100, 0.040) == 15);
  CHECK(ShareWithoutWaits(20, 40, 0.100, 0.0) == 20);
  CHECK(ShareWithoutWaits(20, 40, 0.0, 0.0) == 20);
  CHECK(ShareWithoutWaits(2, 40, 0.100, 0.099) >= 1);
  CHECK(ShareWithoutWaits(40, 40, 0.100, 0.040) == 40);
}

void TestSlicesThatFit() {
  using superroc::npu::SlicesThatFit;
  constexpr std::size_t kGib = std::size_t{1} << 30;
  CHECK(SlicesThatFit(13, kGib, 0, 64 * kGib, 20 * kGib) == 13);
  // Fewer when all of them would reach into the reserve.
  CHECK(SlicesThatFit(13, kGib, 0, 25 * kGib, 20 * kGib) == 5);
  CHECK(SlicesThatFit(13, kGib, 1, 25 * kGib, 20 * kGib) == 4);
  // None, and nothing wraps around, when the reserve is not even there.
  CHECK(SlicesThatFit(13, kGib, 0, 20 * kGib, 20 * kGib) == 0);
  CHECK(SlicesThatFit(13, kGib, 0, 3 * kGib, 20 * kGib) == 0);
  CHECK(SlicesThatFit(13, kGib, 6 * kGib, 25 * kGib, 20 * kGib) == 0);
}

// One image serves every shape; a stream is named for its rows and its width.
void TestProgramFileNames() {
  const auto files = superroc::npu::ProgramFilesFor("/opt/npu", 1536, 5120);
  CHECK(files.xclbin == "/opt/npu/gemm.xclbin");
  CHECK(files.insts == "/opt/npu/gemm-1536x5120.insts");
  CHECK(files.manifest == "/opt/npu/programs.manifest.json");
}

// The load-time manifest check, fail-closed: only a manifest that parses,
// names the exact (M, K) stream and whose digests match the installed files
// vouches for a program.
void TestProgramManifestCheck() {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / "superroc-npu-manifest-check";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  const superroc::npu::ProgramFiles files =
      superroc::npu::ProgramFilesFor(root.string(), 1536, 5120);
  std::ofstream(files.insts) << "stream";
  std::ofstream(files.xclbin) << "image";
  const std::string insts_sha = superroc::crypto::Sha256FileHex(files.insts);
  const std::string xclbin_sha = superroc::crypto::Sha256FileHex(files.xclbin);
  const std::string& manifest = files.manifest;
  const auto write_manifest = [&](const std::string& insts_digest) {
    std::ofstream out(manifest);
    out << "{\"xclbin\":{\"file\":\"gemm.xclbin\","
           "\"sha256\":\""
        << xclbin_sha
        << "\"},\"files\":[{\"M\":1536,\"K\":5120,"
           "\"file\":\"gemm-1536x5120.insts\","
           "\"sha256\":\""
        << insts_digest << "\"}]}";
  };

  write_manifest(insts_sha);
  std::string error;
  CHECK(superroc::npu::VerifyProgram(files, 1536, 5120, &error));
  CHECK(error.empty());

  // A (M, K) the manifest does not name is a miss.
  CHECK(!superroc::npu::VerifyProgram(files, 2048, 5120, &error));
  CHECK(!error.empty());

  // A digest that does not match the installed stream is refused.
  // An image alone: the same manifest, no stream.
  CHECK(superroc::npu::VerifyImage(files, &error));
  superroc::npu::ProgramFiles other = files;
  other.xclbin = files.insts;
  CHECK(!superroc::npu::VerifyImage(other, &error));
  CHECK(superroc::npu::LevelFilesFor("/opt/npu").xclbin ==
        "/opt/npu/levels.xclbin");

  // The image of the step set in use; set 1 keeps its names, and a set
  // whose image is not installed is refused by name.
  CHECK(superroc::core::SelectFp4Steps(2));
  const auto set2 = superroc::npu::LevelFilesFor("/opt/npu");
  CHECK(set2.xclbin == "/opt/npu/levels-set2.xclbin");
  CHECK(set2.manifest == "/opt/npu/levels-set2.manifest.json");
  error.clear();
  CHECK(!superroc::npu::VerifyImage(set2, &error));
  CHECK(error.find("levels-set2") != std::string::npos);
  CHECK(superroc::core::SelectFp4Steps(3));
  CHECK(superroc::npu::LevelFilesFor("/opt/npu").xclbin ==
        "/opt/npu/levels-set3.xclbin");
  CHECK(superroc::core::SelectFp4Steps(1));

  write_manifest(std::string(64, '0'));
  error.clear();
  CHECK(!superroc::npu::VerifyProgram(files, 1536, 5120, &error));
  CHECK(!error.empty());

  // A malformed manifest is refused.
  std::ofstream(manifest) << "not json";
  error.clear();
  CHECK(!superroc::npu::VerifyProgram(files, 1536, 5120, &error));
  CHECK(!error.empty());

  // A missing manifest is refused.
  std::filesystem::remove(manifest);
  error.clear();
  CHECK(!superroc::npu::VerifyProgram(files, 1536, 5120, &error));
  CHECK(!error.empty());

  std::filesystem::remove_all(root);
}

}  // namespace

int main() {
  TestTimeout();
  TestProgramRows();
  TestBalancedSlices();
  TestShareWithoutWaits();
  TestSlicesThatFit();
  TestProgramFileNames();
  TestProgramManifestCheck();
  if (g_failures != 0) {
    std::cerr << g_failures << " checks failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}
