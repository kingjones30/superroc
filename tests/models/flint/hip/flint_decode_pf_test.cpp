// Flint fp16 decode attention at long context: the switches that change only
// how the split-K pass and its combine read memory (SUPERROC_FLINT_COMBINE_PF)
// must write the same partial bytes and the same
// output bytes as the tuned-tier kernels (SUPERROC_FLINT_ATTN_SWAWIN,
// SUPERROC_FLINT_ATTN_WIDE, SUPERROC_FLINT_SWA_WIDEV) on the same inputs.
// The launchers read the switches once per process, so each form runs in its
// own child process (forked before any HIP call); each child writes every
// partial and output buffer to a file and the parent compares byte by byte.
// Geometry: 4 KV heads, head_dim 128, a 65,536-position cache of two layers
// with V one full plane past K (the decode layout), layer 1. Cases: groups
// 8 and 4; depths 1 .. 65,536 (tile and split edges included); full layers
// with the tuned split count (512 keys per split, 16 .. 128) and with 32
// splits, window layers (513) with 16 splits; with and without sinks; the
// one-token launcher and the rows launcher (3 rows at consecutive depths).
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <sys/wait.h>
#include <unistd.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/flint/hip/flint_attention.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL flint_decode_pf_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kLayer = 1;
constexpr std::uint32_t kKvHeads = 4;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kMaxCtx = 65536;
constexpr std::uint32_t kMaxSplits = 128;
constexpr std::uint32_t kWindow = 513;
constexpr std::uint32_t kRows = 3;
constexpr std::uint32_t kDepths[] = {
    1,    2,    31,    32,    33,    127,   513,   975,   1853, 2049,
    7515, 8192, 16411, 29167, 32769, 33300, 60001, 65534, 65536};
constexpr std::uint32_t kGroups[] = {8, 4};
// The switches under test, all set to "1" in the second child.
constexpr const char* kNewSwitches[] = {"SUPERROC_FLINT_COMBINE_PF"};

struct Case {
  std::uint32_t group;
  std::uint32_t depth;
  std::uint32_t window;
  std::uint32_t splits;
  bool sinks;
  bool rows;
};

std::uint32_t AutoSplits(std::uint32_t depth) {
  std::uint32_t need = (depth + 511U) / 512U;
  std::uint32_t p2 = 1U;
  while (p2 < need) {
    p2 <<= 1U;
  }
  return p2 < 16U ? 16U : (p2 > 128U ? 128U : p2);
}

std::vector<Case> Cases() {
  std::vector<Case> cases;
  for (const std::uint32_t group : kGroups) {
    for (const std::uint32_t depth : kDepths) {
      cases.push_back({group, depth, 0U, AutoSplits(depth), true, false});
      cases.push_back({group, depth, 0U, 32U, false, false});
      cases.push_back({group, depth, kWindow, 16U, true, false});
      if (depth >= kRows &&
          AutoSplits(depth) * kRows <= superroc::hip::kFlintAttnPartialSplits) {
        cases.push_back({group, depth, 0U, AutoSplits(depth), true, true});
      }
      if (group == 8U && depth >= kRows) {
        cases.push_back({group, depth, kWindow, 16U, true, true});
      }
    }
  }
  return cases;
}

std::uint16_t HalfBits(float x) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(x));
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  return false;
}

std::size_t CaseFloats(const Case& c) {
  const std::size_t heads = static_cast<std::size_t>(kKvHeads) * c.group;
  const std::size_t rows = c.rows ? kRows : 1U;
  return rows * (heads * c.splits * (kHeadDim + 2U) + heads * kHeadDim);
}

int RunForm(bool with_new, const std::string& path) {
  setenv("SUPERROC_FLINT_ATTN_SWAWIN", "1", 1);
  setenv("SUPERROC_FLINT_ATTN_WIDE", "1", 1);
  setenv("SUPERROC_FLINT_SWA_WIDEV", "1", 1);
  for (const char* key : kNewSwitches) {
    if (with_new) {
      setenv(key, "1", 1);
    } else {
      unsetenv(key);
    }
  }
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional, "flint_decode_pf_test");
  if (gate != 0) {
    return gate;
  }
  std::mt19937 rng(20261207);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  const std::size_t plane =
      static_cast<std::size_t>(kLayers) * kMaxCtx * kKvHeads * kHeadDim;
  std::vector<std::uint16_t> h_kv(2U * plane);
  for (std::size_t i = 0; i < plane; ++i) {
    h_kv[i] = HalfBits(dist(rng) * 1.5F);
    h_kv[plane + i] = HalfBits(dist(rng));
  }
  const std::uint32_t max_heads = kKvHeads * 8U;
  std::vector<float> h_q(static_cast<std::size_t>(kRows) * max_heads *
                         kHeadDim);
  for (float& x : h_q) {
    x = dist(rng) * 2.0F;
  }
  std::vector<float> h_sinks(max_heads);
  for (float& x : h_sinks) {
    x = dist(rng) * 3.0F;
  }
  std::uint16_t* d_kv = nullptr;
  float* d_q = nullptr;
  float* d_sinks = nullptr;
  float* d_partial = nullptr;
  float* d_out = nullptr;
  std::uint32_t* d_pos = nullptr;
  // Sized for the largest case: kRows rows x every head x kMaxSplits splits.
  const std::size_t partial_floats = static_cast<std::size_t>(kRows) *
                                     max_heads * kMaxSplits * (kHeadDim + 2U);
  const std::size_t out_floats =
      static_cast<std::size_t>(kRows) * max_heads * kHeadDim;
  if (!HipOk(hipMalloc(&d_kv, 2U * plane * 2U), "malloc kv") ||
      !HipOk(hipMalloc(&d_q, h_q.size() * 4), "malloc q") ||
      !HipOk(hipMalloc(&d_sinks, h_sinks.size() * 4), "malloc sinks") ||
      !HipOk(hipMalloc(&d_partial, partial_floats * 4), "malloc partial") ||
      !HipOk(hipMalloc(&d_out, out_floats * 4), "malloc out") ||
      !HipOk(hipMalloc(&d_pos, kRows * 4), "malloc pos") ||
      !HipOk(
          hipMemcpy(d_kv, h_kv.data(), 2U * plane * 2U, hipMemcpyHostToDevice),
          "copy kv") ||
      !HipOk(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice),
             "copy q") ||
      !HipOk(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4,
                       hipMemcpyHostToDevice),
             "copy sinks")) {
    return 1;
  }
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    std::cerr << "FAIL open " << path << "\n";
    return 1;
  }
  int rc = 0;
  for (const Case& c : Cases()) {
    const std::uint32_t heads = kKvHeads * c.group;
    const std::uint32_t rows = c.rows ? kRows : 1U;
    const std::size_t pfloats =
        static_cast<std::size_t>(rows) * heads * c.splits * (kHeadDim + 2U);
    const std::size_t ofloats =
        static_cast<std::size_t>(rows) * heads * kHeadDim;
    if (pfloats > partial_floats || ofloats > out_floats) {
      std::cerr << "FAIL case exceeds the test buffers\n";
      rc = 1;
      break;
    }
    std::uint32_t pos[kRows];
    for (std::uint32_t r = 0; r < rows; ++r) {
      pos[r] = c.depth - rows + r;  // the last row is at depth - 1
    }
    if (!HipOk(hipMemcpy(d_pos, pos, rows * 4, hipMemcpyHostToDevice), "pos") ||
        !HipOk(hipMemset(d_partial, 0xFF, pfloats * 4), "clear partial") ||
        !HipOk(hipMemset(d_out, 0xFF, ofloats * 4), "clear out")) {
      rc = 1;
      break;
    }
    const auto st =
        c.rows ? superroc::hip::LaunchFlintDecodeAttentionF16Rows(
                     d_q, d_kv, d_kv + plane, d_out, kLayer, d_pos, rows,
                     c.window, kMaxCtx, heads, kKvHeads, kHeadDim, c.splits,
                     d_partial, c.sinks ? d_sinks : nullptr, nullptr)
               : superroc::hip::LaunchFlintDecodeAttentionF16(
                     d_q, d_kv, d_kv + plane, d_out, kLayer, d_pos, c.window,
                     kMaxCtx, heads, kKvHeads, kHeadDim, c.splits, d_partial,
                     c.sinks ? d_sinks : nullptr, nullptr);
    if (!st.ok || !HipOk(hipDeviceSynchronize(), "sync")) {
      std::cerr << "FAIL launch group=" << c.group << " depth=" << c.depth
                << " rows=" << rows << " "
                << (st.error != nullptr ? st.error : "") << "\n";
      rc = 1;
      break;
    }
    std::vector<float> partial(pfloats);
    std::vector<float> out(ofloats);
    if (!HipOk(hipMemcpy(partial.data(), d_partial, pfloats * 4,
                         hipMemcpyDeviceToHost),
               "read partial") ||
        !HipOk(
            hipMemcpy(out.data(), d_out, out.size() * 4, hipMemcpyDeviceToHost),
            "read out")) {
      rc = 1;
      break;
    }
    std::fwrite(partial.data(), 4, partial.size(), f);
    std::fwrite(out.data(), 4, out.size(), f);
  }
  std::fclose(f);
  return rc;
}

int RunChild(bool with_new, const std::string& path) {
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) {
    std::cerr << "FAIL fork\n";
    return 1;
  }
  if (pid == 0) {
    std::_Exit(RunForm(with_new, path));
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
      dir + "/flint_decode_pf_test." + std::to_string(getpid());
  const std::string base_path = stem + ".base";
  const std::string new_path = stem + ".new";
  const int base_rc = RunChild(false, base_path);
  const int new_rc = base_rc == 0 ? RunChild(true, new_path) : base_rc;
  if (base_rc != 0 || new_rc != 0) {
    std::remove(base_path.c_str());
    std::remove(new_path.c_str());
    if (base_rc == 77 || new_rc == 77) {
      std::cout << "SKIP flint_decode_pf_test: no HIP device\n";
      return 77;
    }
    std::cout << "FAIL flint_decode_pf_test: child exit " << base_rc << " / "
              << new_rc << "\n";
    return 1;
  }
  const std::vector<unsigned char> base = ReadAll(base_path);
  const std::vector<unsigned char> fresh = ReadAll(new_path);
  std::remove(base_path.c_str());
  std::remove(new_path.c_str());
  if (base.empty() || base.size() != fresh.size()) {
    std::cout << "FAIL flint_decode_pf_test: dump sizes " << base.size()
              << " / " << fresh.size() << "\n";
    return 1;
  }
  int fail = 0;
  std::size_t offset = 0;
  std::size_t cases = 0;
  for (const Case& c : Cases()) {
    const std::size_t bytes = CaseFloats(c) * 4U;
    std::size_t diff = 0;
    for (std::size_t i = 0; i < bytes; ++i) {
      diff += base[offset + i] != fresh[offset + i] ? 1U : 0U;
    }
    if (diff != 0) {
      std::cout << "FAIL group=" << c.group << " depth=" << c.depth
                << " window=" << c.window << " splits=" << c.splits
                << " sinks=" << (c.sinks ? 1 : 0)
                << " rows=" << (c.rows ? kRows : 1U) << " bytes=" << bytes
                << " differing=" << diff << "\n";
    }
    fail |= diff != 0 ? 1 : 0;
    offset += bytes;
    ++cases;
  }
  std::cout << (fail == 0 ? "ALL FLINT_DECODE_PF OK" : "FLINT_DECODE_PF FAILED")
            << " cases=" << cases << " bytes=" << offset << "\n";
  return fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
