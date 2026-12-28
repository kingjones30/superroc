// The Qwen 27B lane route vs today's large tile: the lane kernels
// must return today's bits exactly on every 27B shape, the pair with its
// sigmoid included, and the public launchers must
// route to them. Each case runs in two worker
// processes (SUPERROC_QWEN_FP4_LANE=0 vs 1: the switch is read
// once per process), whose outputs the parent memcmps, once more for every
// value `superroc tune` can choose for this route. With "time"
// the workers print median-of-7 microseconds for the full shapes at
// batch 4096 instead. SKIP (77) without a device, or off gfx1151,
// where the lane route declines.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include "src/cli/tune/tune.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

using superroc::core::GgmlType;

const char* g_argv0 = nullptr;
int g_failed = 0;
int g_passed = 0;
int g_skipped = 0;

#define HIP_OK(call)                          \
  do {                                        \
    if ((call) != hipSuccess) {               \
      std::printf("hip failed: %s\n", #call); \
      std::exit(1);                           \
    }                                         \
  } while (0)

std::uint64_t RngNext(std::uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

bool NoDevice() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess || n < 1) {
    return true;
  }
  return false;
}

struct Case {
  const char* epi;   // store|half|residual|pair
  const char* type;  // 100|101
  std::size_t m, k, batch;
  bool full;  // full m (timing) vs capped m (memcmp)
};

GgmlType ToType(const char* t) {
  return std::strcmp(t, "101") == 0 ? GgmlType::kQ4_0_ROCMFP4_FAST
                                    : GgmlType::kQ4_0_ROCMFP4;
}

// Deterministic seed shared by both workers of a case.
std::uint64_t CaseSeed(const Case& c) {
  std::uint64_t s = 0x51f7u;
  for (const char* p = c.epi; *p; ++p) {
    s = s * 131 + (std::uint64_t)*p;
  }
  s = s * 131 + (std::uint64_t)(c.type[0] * 7 + c.type[1]);
  s = s * 131 + c.m;
  s = s * 131 + c.k;
  s = s * 131 + c.batch;
  return s ? s : 1;
}

void FillFp4(std::vector<std::uint8_t>& w, std::size_t m, std::size_t k,
             bool fast, std::uint64_t seed) {
  const std::size_t bb = fast ? 17 : 18;
  w.resize(m * (k / 32) * bb);
  // Random codes; the scale bytes of a block (the last one, or the last two)
  // are small normal numbers (2^-6 to 2^-3), so that no product leaves the
  // half-precision range. Random scale bytes would compare infinities.
  std::uint64_t s = seed;
  for (std::size_t i = 0; i < w.size(); ++i) {
    const std::uint64_t v = RngNext(s);
    w[i] = i % bb < 16 ? (std::uint8_t)v
                       : (std::uint8_t)((2 + (v >> 8) % 3) * 8 + (v & 7U));
  }
}

void FillFloats(std::vector<float>& v, std::uint64_t seed, float amp) {
  std::uint64_t s = seed;
  for (auto& x : v) {
    x = amp * ((float)(RngNext(s) % 2000) / 1000.0F - 1.0F);
  }
}

void* Upload(const void* data, std::size_t bytes) {
  void* d = nullptr;
  HIP_OK(hipMalloc(&d, bytes ? bytes : 1));
  if (bytes != 0) {
    HIP_OK(hipMemcpy(d, data, bytes, hipMemcpyHostToDevice));
  }
  return d;
}

// Runs one side of a case through the public launcher; the lane
// worker also runs the core lane launcher and requires both outputs
// to match, proving the public route fired.
/// `setting`: "NAME=VALUE", one more switch of the lane worker, or empty.
int RunCase(const char* which, const Case& c, const char* out_path,
            bool check_route, const std::string& setting) {
  if (NoDevice()) {
    return 77;
  }
  const bool lane = std::strcmp(which, "lane") == 0;
  if (lane) {
    setenv("SUPERROC_QWEN_FP4_LANE", "1", 1);
    if (const std::size_t at = setting.find('='); at != std::string::npos) {
      setenv(setting.substr(0, at).c_str(), setting.c_str() + at + 1, 1);
    }
  } else {
    setenv("SUPERROC_QWEN_FP4_LANE", "0", 1);
  }
  const GgmlType type = ToType(c.type);
  const bool fast = type == GgmlType::kQ4_0_ROCMFP4_FAST;
  namespace qlane = superroc::models::qwen38_flash_next::rocm;
  const bool pair = std::strcmp(c.epi, "pair") == 0;
  const bool half =
      std::strcmp(c.epi, "half") == 0 || std::strcmp(c.epi, "pair") == 0;
  const bool residual = std::strcmp(c.epi, "residual") == 0;
  std::uint64_t seed = CaseSeed(c);
  std::vector<std::uint8_t> wg, wu;
  FillFp4(wg, c.m, c.k, fast, seed);
  if (pair) {
    FillFp4(wu, c.m, c.k, fast, seed ^ 0x9e3779b97f4a7c15ULL);
  }
  std::vector<float> xf(c.batch * c.k);
  FillFloats(xf, seed ^ 0x12345, 1.0F);
  void* dw = Upload(wg.data(), wg.size());
  void* dwu = pair ? Upload(wu.data(), wu.size()) : nullptr;
  void* dxf = Upload(xf.data(), xf.size() * 4);
  void* dx = nullptr;
  HIP_OK(hipMalloc(&dx, xf.size() * 2));
  superroc::hip::LaunchFloatToFp16(static_cast<float*>(dxf), dx, xf.size(),
                                   nullptr);
  const std::size_t out_floats = c.batch * c.m;
  const std::size_t out_bytes = out_floats * (half ? 2 : 4);
  std::vector<float> init(out_floats, 0.0F);
  if (residual) {
    FillFloats(init, seed ^ 0x777, 4.0F);
  }
  void* dy = Upload(init.data(), out_bytes);
  bool ok = false;
  if (pair) {
    ok = superroc::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
        type, type, dw, dwu, dx, dy, c.batch, c.m, c.k, nullptr);
  } else if (residual) {
    superroc::hip::LaunchBatchedQuantGEMMResidualFp16(
        type, dw, dx, static_cast<float*>(dy), c.batch, c.m, c.k, nullptr);
    ok = true;
  } else if (half) {
    superroc::hip::LaunchBatchedQuantGEMMFp16Half(
        type, dw, dx, static_cast<__half*>(dy), c.batch, c.m, c.k, nullptr);
    ok = true;
  } else {
    superroc::hip::LaunchBatchedQuantGEMMFp16(
        type, dw, dx, static_cast<float*>(dy), c.batch, c.m, c.k, nullptr);
    ok = true;
  }
  HIP_OK(hipGetLastError());
  HIP_OK(hipStreamSynchronize(nullptr));
  if (!ok) {
    std::printf("launcher declined %s %s %s m=%zu k=%zu n=%zu\n", which, c.epi,
                c.type, c.m, c.k, c.batch);
    return 1;
  }
  std::vector<std::uint8_t> got(out_bytes);
  HIP_OK(hipMemcpy(got.data(), dy, out_bytes, hipMemcpyDeviceToHost));
  if (check_route) {
    // The lane route must have fired: the core launcher takes, and
    // the public output matches it bit for bit.
    void* dy2 = nullptr;
    HIP_OK(hipMalloc(&dy2, out_bytes));
    HIP_OK(hipMemcpy(dy2, init.data(), out_bytes, hipMemcpyHostToDevice));
    const auto* hx = static_cast<const __half*>(dx);
    bool took = false;
    if (pair) {
      took = qlane::QwenFp4LanePairGemm(dw, dwu, hx, static_cast<__half*>(dy2),
                                        c.batch, c.m, c.k, fast, nullptr);
    } else if (residual) {
      took = qlane::QwenFp4LaneResidualGemm(dw, hx, (float*)dy2, c.batch, c.m,
                                            c.k, fast, nullptr);
    } else if (half) {
      took = qlane::QwenFp4LaneHalfGemm(dw, hx, (__half*)dy2, c.batch, c.m, c.k,
                                        fast, nullptr);
    } else {
      took = qlane::QwenFp4LaneStoreGemm(dw, hx, (float*)dy2, c.batch, c.m, c.k,
                                         fast, nullptr);
    }
    HIP_OK(hipGetLastError());
    HIP_OK(hipStreamSynchronize(nullptr));
    if (lane && setting == "SUPERROC_QWEN_FP4_LANE=6144" && c.k > 6144) {
      // Wider than the setting allows: the large tile has to take it.
      HIP_OK(hipFree(dy2));
      if (took) {
        std::printf("lane took k=%zu with %s\n", c.k, setting.c_str());
        return 1;
      }
    } else if (lane) {
      if (!took) {
        HIP_OK(hipFree(dy2));
        return 2;  // lane declined: wrong device or shape gate
      }
      std::vector<std::uint8_t> direct(out_bytes);
      HIP_OK(hipMemcpy(direct.data(), dy2, out_bytes, hipMemcpyDeviceToHost));
      HIP_OK(hipFree(dy2));
      if (direct != got) {
        std::printf("route mismatch %s %s m=%zu k=%zu n=%zu\n", c.epi, c.type,
                    c.m, c.k, c.batch);
        return 1;
      }
    } else {
      // Under env=0 the lane route must stay off.
      HIP_OK(hipFree(dy2));
      if (took) {
        std::printf("lane took with env=0 %s %s m=%zu k=%zu n=%zu\n", c.epi,
                    c.type, c.m, c.k, c.batch);
        return 1;
      }
    }
  }
  if (out_path != nullptr) {
    FILE* f = std::fopen(out_path, "wb");
    if (f == nullptr) {
      return 1;
    }
    const std::size_t n = std::fwrite(got.data(), 1, out_bytes, f);
    std::fclose(f);
    if (n != out_bytes) {
      return 1;
    }
  }
  HIP_OK(hipFree(dw));
  if (dwu != nullptr) {
    HIP_OK(hipFree(dwu));
  }
  HIP_OK(hipFree(dxf));
  HIP_OK(hipFree(dx));
  HIP_OK(hipFree(dy));
  return 0;
}

// Median-of-7 microseconds of the public launcher for one side.
int RunTime(const char* which, const Case& c) {
  if (NoDevice()) {
    return 77;
  }
  if (std::strcmp(which, "lane") == 0) {
    setenv("SUPERROC_QWEN_FP4_LANE", "1", 1);
  } else {
    setenv("SUPERROC_QWEN_FP4_LANE", "0", 1);
  }
  const GgmlType type = ToType(c.type);
  const bool fast = type == GgmlType::kQ4_0_ROCMFP4_FAST;
  const bool pair = std::strcmp(c.epi, "pair") == 0;
  const bool half = std::strcmp(c.epi, "half") == 0 || pair;
  const bool residual = std::strcmp(c.epi, "residual") == 0;
  std::uint64_t seed = CaseSeed(c);
  std::vector<std::uint8_t> wg, wu;
  FillFp4(wg, c.m, c.k, fast, seed);
  if (pair) {
    FillFp4(wu, c.m, c.k, fast, seed ^ 0x9e3779b97f4a7c15ULL);
  }
  std::vector<float> xf(c.batch * c.k);
  FillFloats(xf, seed ^ 0x12345, 1.0F);
  void* dw = Upload(wg.data(), wg.size());
  void* dwu = pair ? Upload(wu.data(), wu.size()) : nullptr;
  void* dxf = Upload(xf.data(), xf.size() * 4);
  void* dx = nullptr;
  HIP_OK(hipMalloc(&dx, xf.size() * 2));
  superroc::hip::LaunchFloatToFp16(static_cast<float*>(dxf), dx, xf.size(),
                                   nullptr);
  std::vector<float> init(c.batch * c.m, 0.0F);
  if (residual) {
    FillFloats(init, seed ^ 0x777, 4.0F);
  }
  void* dy = Upload(init.data(), init.size() * (half ? 2 : 4));
  const auto go = [&] {
    if (pair) {
      return superroc::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
          type, type, dw, dwu, dx, dy, c.batch, c.m, c.k, nullptr);
    }
    if (residual) {
      superroc::hip::LaunchBatchedQuantGEMMResidualFp16(
          type, dw, dx, static_cast<float*>(dy), c.batch, c.m, c.k, nullptr);
      return true;
    }
    if (half) {
      superroc::hip::LaunchBatchedQuantGEMMFp16Half(
          type, dw, dx, static_cast<__half*>(dy), c.batch, c.m, c.k, nullptr);
      return true;
    }
    superroc::hip::LaunchBatchedQuantGEMMFp16(
        type, dw, dx, static_cast<float*>(dy), c.batch, c.m, c.k, nullptr);
    return true;
  };
  if (!go()) {
    std::printf("launcher declined\n");
    return 1;
  }
  HIP_OK(hipStreamSynchronize(nullptr));
  hipEvent_t a, b;
  HIP_OK(hipEventCreate(&a));
  HIP_OK(hipEventCreate(&b));
  double us[7];
  for (int r = 0; r < 7; ++r) {
    HIP_OK(hipEventRecord(a, nullptr));
    if (!go()) {
      return 1;
    }
    HIP_OK(hipEventRecord(b, nullptr));
    HIP_OK(hipEventSynchronize(b));
    float ms = 0.0F;
    HIP_OK(hipEventElapsedTime(&ms, a, b));
    HIP_OK(hipGetLastError());
    us[r] = (double)ms * 1000.0;
  }
  std::sort(us, us + 7);
  std::printf("%s %lld\n", which, (long long)us[3]);
  return 0;
}

std::string TmpDir() {
  const char* t = std::getenv("TMPDIR");
  return t != nullptr && *t != '\0' ? t : "/tmp";
}

// Absolute path of this binary for worker re-exec.
std::string ExePath() {
  char buf[4096];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n > 0) {
    buf[n] = '\0';
    return buf;
  }
  return g_argv0;
}

// Runs this binary as a worker; returns its exit code, or -1.
int Spawn(const std::vector<std::string>& args) {
  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t pid = fork();
  if (pid < 0) {
    std::printf("fork failed\n");
    std::exit(1);
  }
  if (pid == 0) {
    const std::string exe = ExePath();
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(exe.c_str()));
    for (const auto& a : args) {
      argv.push_back(const_cast<char*>(a.c_str()));
    }
    argv.push_back(nullptr);
    execv(exe.c_str(), argv.data());
    _exit(127);
  }
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
  }
  if (!WIFEXITED(status)) {
    return -1;
  }
  return WEXITSTATUS(status);
}

std::string OutPath(int i) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "%s/qwen_lane_%d_%d.bin", TmpDir().c_str(),
                (int)getpid(), i);
  return buf;
}

std::vector<std::uint8_t> ReadFile(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  std::vector<std::uint8_t> out;
  if (f == nullptr) {
    return out;
  }
  std::uint8_t chunk[65536];
  std::size_t n = 0;
  while ((n = std::fread(chunk, 1, sizeof(chunk), f)) != 0) {
    out.insert(out.end(), chunk, chunk + n);
  }
  std::fclose(f);
  return out;
}

float HalfBitsToFloat(std::uint16_t h) {
  const unsigned s = (h >> 15) & 1;
  const unsigned e = (h >> 10) & 0x1f;
  const unsigned mnt = h & 0x3ff;
  double v;
  if (e == 0) {
    v = (double)mnt / 1024.0 * 6.103515625e-05;
  } else if (e == 31) {
    v = mnt == 0 ? HUGE_VAL : __builtin_nan("");
  } else {
    v = std::ldexp((1024.0 + (double)mnt) / 1024.0, (int)e - 15);
  }
  return (float)(s ? -v : v);
}

void CompareLane(const Case& c, const std::string& setting, int rt,
                 const std::vector<std::uint8_t>& a, const std::string& lane) {
  char mb[32], kb[32], nb[32];
  std::snprintf(mb, sizeof(mb), "%zu", c.m);
  std::snprintf(kb, sizeof(kb), "%zu", c.k);
  std::snprintf(nb, sizeof(nb), "%zu", c.batch);
  const int rl =
      Spawn({"dump", "lane", c.epi, c.type, mb, kb, nb, lane, setting});
  const std::string label =
      (c.full ? "full" : "memcmp") + (setting.empty() ? "" : " " + setting);
  const char* name = label.c_str();
  if (rt == 77 || rl == 77) {
    std::printf("SKIP %s %s %s m=%zu k=%zu n=%zu (no device)\n", name, c.epi,
                c.type, c.m, c.k, c.batch);
    std::remove(lane.c_str());
    std::exit(77);
  }
  if (rl == 2) {
    std::printf("SKIP %s %s %s m=%zu k=%zu n=%zu (lane declined)\n", name,
                c.epi, c.type, c.m, c.k, c.batch);
    ++g_skipped;
    std::remove(lane.c_str());
    return;
  }
  if (rt != 0 || rl != 0) {
    std::printf("FAIL %s %s %s m=%zu k=%zu n=%zu (worker %d/%d)\n", name, c.epi,
                c.type, c.m, c.k, c.batch, rt, rl);
    ++g_failed;
    std::remove(lane.c_str());
    return;
  }
  const auto b = ReadFile(lane);
  std::remove(lane.c_str());
  if (a.size() != b.size() || a.empty() ||
      std::memcmp(a.data(), b.data(), a.size()) != 0) {
    std::size_t ndiff = 0;
    double max_diff = 0.0;
    double max_exp = 0.0;
    std::size_t first = 0;
    if (a.size() == b.size() && !a.empty()) {
      const bool is_half =
          std::strcmp(c.epi, "pair") == 0 || std::strcmp(c.epi, "half") == 0;
      if (is_half && a.size() % 2 == 0) {
        const std::size_t n = a.size() / 2;
        const auto* pa = reinterpret_cast<const std::uint16_t*>(a.data());
        const auto* pb = reinterpret_cast<const std::uint16_t*>(b.data());
        for (std::size_t i = 0; i < n; ++i) {
          if (pa[i] != pb[i]) {
            if (ndiff == 0) {
              first = i;
            }
            ++ndiff;
            const double fa = HalfBitsToFloat(pa[i]);
            const double fb = HalfBitsToFloat(pb[i]);
            max_diff =
                std::max(max_diff, superroc::test::OrInf(std::fabs(fa - fb)));
            max_exp = std::max(max_exp, std::fabs(fa));
          }
        }
      } else if (!is_half && a.size() % 4 == 0) {
        const std::size_t n = a.size() / 4;
        const auto* pa = reinterpret_cast<const float*>(a.data());
        const auto* pb = reinterpret_cast<const float*>(b.data());
        for (std::size_t i = 0; i < n; ++i) {
          std::uint32_t xa = 0, xb = 0;
          std::memcpy(&xa, &pa[i], 4);
          std::memcpy(&xb, &pb[i], 4);
          if (xa != xb) {
            if (ndiff == 0) {
              first = i;
            }
            ++ndiff;
            max_diff = std::max(max_diff, superroc::test::OrInf(std::fabs(
                                              (double)pa[i] - (double)pb[i])));
            max_exp = std::max(max_exp, std::fabs((double)pa[i]));
          }
        }
      }
    }
    const std::size_t first_tok = c.m != 0 ? first / c.m : 0;
    const std::size_t first_row = c.m != 0 ? first % c.m : 0;
    std::printf(
        "FAIL %s %s %s m=%zu k=%zu n=%zu (bits differ ndiff=%zu maxdiff=%g "
        "maxexp=%g first=%zu tok=%zu row=%zu)\n",
        name, c.epi, c.type, c.m, c.k, c.batch, ndiff, max_diff, max_exp, first,
        first_tok, first_row);
    ++g_failed;
    return;
  }
  ++g_passed;
  std::printf("PASS %s %s %s m=%zu k=%zu n=%zu\n", name, c.epi, c.type, c.m,
              c.k, c.batch);
}

void CompareOne(const Case& c, const std::vector<std::string>& settings,
                int& serial) {
  const std::string today = OutPath(serial++);
  char mb[32], kb[32], nb[32];
  std::snprintf(mb, sizeof(mb), "%zu", c.m);
  std::snprintf(kb, sizeof(kb), "%zu", c.k);
  std::snprintf(nb, sizeof(nb), "%zu", c.batch);
  const int rt = Spawn({"dump", "today", c.epi, c.type, mb, kb, nb, today});
  const auto a = ReadFile(today);
  std::remove(today.c_str());
  for (const std::string& setting : settings) {
    CompareLane(c, setting, rt, a, OutPath(serial++));
  }
}

void AddMemcmp(std::vector<Case>& cases) {
  const char* epis[] = {"store", "half"};
  const std::size_t pairs[][2] = {{2560, 5120}, {2560, 6144}, {2560, 17408}};
  const std::size_t batches[] = {512, 1000, 4096};
  const char* types[] = {"100", "101"};
  for (const char* epi : epis) {
    for (const auto& p : pairs) {
      for (auto batch : batches) {
        for (const char* t : types) {
          cases.push_back({epi, t, p[0], p[1], batch, false});
        }
      }
    }
  }
  for (auto batch : batches) {
    for (const char* t : types) {
      cases.push_back({"residual", t, 2560, 17408, batch, false});
      cases.push_back({"pair", t, 2560, 5120, batch, false});
    }
  }
}

void AddTiming(std::vector<Case>& cases) {
  const std::size_t singles[][2] = {
      {5120, 5120},  {5120, 6144},  {6144, 5120},  {6144, 6144}, {10240, 5120},
      {10240, 6144}, {12288, 5120}, {12288, 6144}, {5120, 17408}};
  for (const auto& p : singles) {
    cases.push_back({"store", "101", p[0], p[1], 4096, true});
  }
  cases.push_back({"residual", "101", 5120, 17408, 4096, true});
  cases.push_back({"pair", "101", 17408, 5120, 4096, true});
}

}  // namespace

int main(int argc, char** argv) {
  g_argv0 = argv[0];
  if (argc >= 2 && std::strcmp(argv[1], "dump") == 0) {
    // dump <today|lane> <epi> <type> <m> <k> <batch> <out> [NAME=VALUE]
    if (argc != 9 && argc != 10) {
      return 1;
    }
    const Case c = {argv[3],
                    argv[4],
                    (std::size_t)std::strtoul(argv[5], nullptr, 10),
                    (std::size_t)std::strtoul(argv[6], nullptr, 10),
                    (std::size_t)std::strtoul(argv[7], nullptr, 10),
                    false};
    return RunCase(argv[2], c, argv[8], true, argc == 10 ? argv[9] : "");
  }
  if (argc == 3 && std::strcmp(argv[1], "time") == 0) {
    // Full-shape timing table.
    std::vector<Case> cases;
    AddTiming(cases);
    for (const auto& c : cases) {
      char mb[32], kb[32];
      std::snprintf(mb, sizeof(mb), "%zu", c.m);
      std::snprintf(kb, sizeof(kb), "%zu", c.k);
      std::printf("%s m=%zu k=%zu n=%zu: ", c.epi, c.m, c.k, c.batch);
      std::fflush(stdout);
      const int rt = Spawn({"timeone", "today", c.epi, c.type, mb, kb, "4096"});
      const int rl = Spawn({"timeone", "lane", c.epi, c.type, mb, kb, "4096"});
      if (rt != 0 || rl != 0) {
        std::printf("worker failed %d/%d\n", rt, rl);
        return 1;
      }
    }
    return 0;
  }
  if (argc >= 2 && std::strcmp(argv[1], "timeone") == 0) {
    // timeone <today|lane> <epi> <type> <m> <k> <batch>
    if (argc != 8) {
      return 1;
    }
    const Case c = {argv[3],
                    argv[4],
                    (std::size_t)std::strtoul(argv[5], nullptr, 10),
                    (std::size_t)std::strtoul(argv[6], nullptr, 10),
                    (std::size_t)std::strtoul(argv[7], nullptr, 10),
                    true};
    return RunTime(argv[2], c);
  }
  // Default: bit-equality over the capped shapes.
  std::vector<Case> cases;
  AddMemcmp(cases);
  std::vector<std::string> settings = {""};
  for (const auto& choice : superroc::cli::TuneChoices()) {
    if (choice.same_bits_test != "qwen_fp4_lane_test") {
      continue;
    }
    for (const std::string_view value : choice.values) {
      settings.push_back(std::string(choice.env) + "=" + std::string(value));
    }
  }
  int serial = 0;
  for (const auto& c : cases) {
    CompareOne(c, settings, serial);
  }
  std::printf("qwen fp4 lane: %d passed, %d failed, %d skipped\n", g_passed,
              g_failed, g_skipped);
  if (g_failed != 0) {
    return 1;
  }
  if (g_passed == 0) {
    return 77;
  }
  return 0;
}

#else

int main() {
  return 0;
}
#endif
