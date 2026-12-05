// LFM2 fp16 decode attention: the wide-read split pass
// (SUPERROC_ATTN_LFM2_WIDE=1) must write the same partial bytes and the same
// output bytes as the default split pass on the same inputs. The launcher
// reads the switch once per process, so the test runs each form in its own
// child process (forked before any HIP call), each child writes every
// partial and output buffer to a file, and the parent compares the files
// byte by byte. Cases: depths 2048, 2049, 8192, 16384, 16411 and 32768
// (2049 and 16411 end their split ranges on a partial 32-position tile) for
// groups 1, 2, 4 and 8 query heads per KV head, on layer 1 of a two-layer
// cache. Exit 0 pass, 1 fail, 77 no HIP device.
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "src/models/lfm2/hip/lfm2_attention.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL lfm2_wide_split_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kLayer = 1;
constexpr std::uint32_t kKvHeads = 8;
constexpr std::uint32_t kHeadDim = 64;
constexpr std::uint32_t kSplits = 32;
constexpr std::uint32_t kMaxCtx = 32800;
constexpr std::uint32_t kDepths[] = {2048, 2049, 8192, 16384, 16411, 32768};
constexpr std::uint32_t kGroups[] = {1, 2, 4, 8};

// fp16 bits of x, rounded to nearest even.
std::uint16_t HalfBits(float x) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(x));
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err)
            << "\n";
  return false;
}

// One form: fill the cache and queries from a fixed seed, run every case and
// append the case's partial and output bytes to `path`. Returns the exit code.
int RunForm(const char* wide_value, const std::string& path) {
  if (wide_value == nullptr) {
    unsetenv("SUPERROC_ATTN_LFM2_WIDE");
  } else {
    setenv("SUPERROC_ATTN_LFM2_WIDE", wide_value, 1);
  }
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "lfm2_wide_split_test");
  if (gate != 0) {
    return gate;
  }
  std::mt19937 rng(20261205);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  const std::size_t plane =
      static_cast<std::size_t>(kLayers) * kMaxCtx * kKvHeads * kHeadDim;
  std::vector<std::uint16_t> h_k(plane);
  std::vector<std::uint16_t> h_v(plane);
  for (std::size_t i = 0; i < plane; ++i) {
    h_k[i] = HalfBits(dist(rng) * 1.5F);
    h_v[i] = HalfBits(dist(rng));
  }
  const std::uint32_t max_heads = kKvHeads * 8U;
  std::vector<float> h_q(static_cast<std::size_t>(max_heads) * kHeadDim);
  for (float& x : h_q) {
    x = dist(rng) * 2.0F;
  }
  std::uint16_t* d_k = nullptr;
  std::uint16_t* d_v = nullptr;
  float* d_q = nullptr;
  float* d_partial = nullptr;
  float* d_out = nullptr;
  std::uint32_t* d_pos = nullptr;
  const std::size_t partial_floats =
      static_cast<std::size_t>(max_heads) * kSplits * (kHeadDim + 2U);
  if (!HipOk(hipMalloc(&d_k, plane * 2), "malloc k") ||
      !HipOk(hipMalloc(&d_v, plane * 2), "malloc v") ||
      !HipOk(hipMalloc(&d_q, h_q.size() * 4), "malloc q") ||
      !HipOk(hipMalloc(&d_partial, partial_floats * 4), "malloc partial") ||
      !HipOk(hipMalloc(&d_out, static_cast<std::size_t>(max_heads) *
                                   kHeadDim * 4),
             "malloc out") ||
      !HipOk(hipMalloc(&d_pos, 4), "malloc pos") ||
      !HipOk(hipMemcpy(d_k, h_k.data(), plane * 2, hipMemcpyHostToDevice),
             "copy k") ||
      !HipOk(hipMemcpy(d_v, h_v.data(), plane * 2, hipMemcpyHostToDevice),
             "copy v") ||
      !HipOk(hipMemcpy(d_q, h_q.data(), h_q.size() * 4,
                       hipMemcpyHostToDevice),
             "copy q")) {
    return 1;
  }
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    std::cerr << "FAIL open " << path << "\n";
    return 1;
  }
  int rc = 0;
  for (const std::uint32_t group : kGroups) {
    const std::uint32_t heads = kKvHeads * group;
    const std::size_t floats =
        static_cast<std::size_t>(heads) * kSplits * (kHeadDim + 2U);
    for (const std::uint32_t depth : kDepths) {
      const std::uint32_t pos = depth - 1U;
      if (!HipOk(hipMemcpy(d_pos, &pos, 4, hipMemcpyHostToDevice), "pos") ||
          !HipOk(hipMemset(d_partial, 0xFF, floats * 4), "clear partial") ||
          !HipOk(hipMemset(d_out, 0xFF,
                           static_cast<std::size_t>(heads) * kHeadDim * 4),
                 "clear out")) {
        rc = 1;
        break;
      }
      const auto st = superroc::hip::LaunchLfm2DecodeAttentionF16(
          d_q, d_k, d_v, d_out, kLayer, d_pos, kMaxCtx, heads, kKvHeads,
          kHeadDim, kSplits, d_partial, nullptr);
      if (!st.ok || !HipOk(hipDeviceSynchronize(), "sync")) {
        std::cerr << "FAIL launch group=" << group << " depth=" << depth
                  << " " << (st.error != nullptr ? st.error : "") << "\n";
        rc = 1;
        break;
      }
      std::vector<float> partial(floats);
      std::vector<float> out(static_cast<std::size_t>(heads) * kHeadDim);
      if (!HipOk(hipMemcpy(partial.data(), d_partial, floats * 4,
                           hipMemcpyDeviceToHost),
                 "read partial") ||
          !HipOk(hipMemcpy(out.data(), d_out, out.size() * 4,
                           hipMemcpyDeviceToHost),
                 "read out")) {
        rc = 1;
        break;
      }
      std::fwrite(partial.data(), 4, partial.size(), f);
      std::fwrite(out.data(), 4, out.size(), f);
    }
    if (rc != 0) {
      break;
    }
  }
  std::fclose(f);
  return rc;
}

int RunChild(const char* wide_value, const std::string& path) {
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) {
    std::cerr << "FAIL fork\n";
    return 1;
  }
  if (pid == 0) {
    std::_Exit(RunForm(wide_value, path));
  }
  int status = 0;
  if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) {
    std::cerr << "FAIL child did not exit\n";
    return 1;
  }
  return WEXITSTATUS(status);
}

std::vector<unsigned char> ReadAll(const std::string& path) {
  std::vector<unsigned char> bytes;
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    return bytes;
  }
  unsigned char buf[65536];
  std::size_t n = 0;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
    bytes.insert(bytes.end(), buf, buf + n);
  }
  std::fclose(f);
  return bytes;
}

}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const std::string dir = tmp != nullptr && tmp[0] != '\0' ? tmp : "/tmp";
  const std::string stem =
      dir + "/lfm2_wide_split_test." + std::to_string(getpid());
  const std::string base_path = stem + ".base";
  const std::string wide_path = stem + ".wide";
  const int base_rc = RunChild(nullptr, base_path);
  const int wide_rc = base_rc == 0 ? RunChild("1", wide_path) : base_rc;
  if (base_rc != 0 || wide_rc != 0) {
    std::remove(base_path.c_str());
    std::remove(wide_path.c_str());
    if (base_rc == 77 || wide_rc == 77) {
      std::cout << "SKIP lfm2_wide_split_test: no HIP device\n";
      return 77;
    }
    std::cout << "FAIL lfm2_wide_split_test: child exit " << base_rc << " / "
              << wide_rc << "\n";
    return 1;
  }
  const std::vector<unsigned char> base = ReadAll(base_path);
  const std::vector<unsigned char> wide = ReadAll(wide_path);
  std::remove(base_path.c_str());
  std::remove(wide_path.c_str());
  if (base.empty() || base.size() != wide.size()) {
    std::cout << "FAIL lfm2_wide_split_test: dump sizes " << base.size()
              << " / " << wide.size() << "\n";
    return 1;
  }
  int fail = 0;
  std::size_t offset = 0;
  for (const std::uint32_t group : kGroups) {
    const std::uint32_t heads = kKvHeads * group;
    const std::size_t bytes =
        (static_cast<std::size_t>(heads) * kSplits * (kHeadDim + 2U) +
         static_cast<std::size_t>(heads) * kHeadDim) *
        4U;
    for (const std::uint32_t depth : kDepths) {
      std::size_t diff = 0;
      for (std::size_t i = 0; i < bytes; ++i) {
        diff += base[offset + i] != wide[offset + i] ? 1U : 0U;
      }
      std::cout << (diff == 0 ? "PASS" : "FAIL") << " group=" << group
                << " depth=" << depth << " bytes=" << bytes
                << " differing=" << diff << "\n";
      fail |= diff != 0 ? 1 : 0;
      offset += bytes;
    }
  }
  std::cout << (fail == 0 ? "ALL LFM2_WIDE_SPLIT OK" : "LFM2_WIDE_SPLIT FAILED")
            << "\n";
  return fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
