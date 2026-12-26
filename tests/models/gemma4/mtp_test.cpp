// gemma4_mtp_gpu_test -- the gemma4 drafter's GPU operators.
//
//   gemma4_mtp_gpu_test
//       Synthetic checks (ctest label gemma4_unit, no model file):
//        * Gemma4MtpQNormRope against the CPU formula of the target's
//          q norm + RoPE (square sum and rotation in double, the angle's
//          running product in f32) at positions 1, 1023, 1024 and 32768,
//          head dim 256 (no factors) and 512 (the 64 x 1.0 and 192 x 1e30
//          factors): the error of a head is at most 1e-5 of its norm.
//        * Gemma4MtpMapIds: the listed ids, an index at the end of the map,
//          an index past it, and the refusals (null, empty list, empty map).
//        * The device argmax on ties (the lower id wins), all-equal logits,
//          one entry, and a maximum at the last entry.
//        * A gathered Q8_0 row list of length 1..16 matches the product of
//          the whole matrix on those rows, bit for bit, for random rows and
//          for structured rows.
//   gemma4_mtp_gpu_test --rows-check DRAFTER
//       The same check on rows copied from the drafter's tied head.
//   gemma4_mtp_gpu_test --model TARGET DRAFTER --ref DIR --prompts NAMES
//       [--tokens 200] [--depth 4]
//       The model test (ctest label gemma4_model; it needs both files, the
//       prompt records and a free GPU). Each prompt record is run through the
//       target's CPU reference, which continues greedily for --tokens tokens
//       and keeps the hidden row before its output norm; the GPU drafter then
//       drafts --depth-deep chains at every cycle position against the same
//       target state. The bars: the CPU hybrid step's top-1 token equals the
//       GPU drafter's top-1 at at least 95 % of the drafted positions, and
//       the accepted share at every depth stays within one point of the float
//       CPU drafter's published acceptance (81.76, 74.58, 66.33 and 60.00 %
//       at depths 1 .. 4). The logits' relative L2 is reported, not judged.
//   gemma4_mtp_gpu_test --model TARGET DRAFTER [--positions "1 700 1023 1024
//   3000"] [--dump-stages]
//       Stage dump (a diagnostic, no bar): one step at each position with the
//       GPU trace on, printed row by row against the CPU float, q8_1 and
//       hybrid pipelines.
//   gemma4_mtp_gpu_test --model TARGET DRAFTER --bench-pos N [--bench-steps N]
//       The step and a depth-3 chain at position N; numbers only.
//
// The sliding-window lower bound is checked first (DrafterSlidingLo against
// the plain rule pos + 1 > window), then the miss window (3 misses inside
// 64 stay on the list, the 4th scores the full head, 63 clean tokens stay
// there, the 64th returns to the list, and a saved copy takes the same
// steps). No device and no model file. A miss exits 1 before any GPU work.
//
// Exit 0 = pass, 1 = a check failed, 77 = no GPU or no arguments.

#include "src/models/gemma4/mtp.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/gemma4/config.hpp"
#include "src/models/gemma4/hip/gemma4_mtp.hpp"
#include "src/models/gemma4/reference.hpp"
#include "src/models/gemma4/weights.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace core = superroc::core;
namespace gpu = superroc::models::gemma4::gpu;
namespace gemma4 = superroc::models::gemma4;
namespace quant = superroc::quant;
using core::GgmlType;

namespace {

int g_failures = 0;
int g_checks = 0;

#define G4_CHECK(cond, ...)                                    \
  do {                                                         \
    ++g_checks;                                                \
    if (!(cond)) {                                             \
      ++g_failures;                                            \
      std::fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                       \
      std::fprintf(stderr, "\n");                              \
    }                                                          \
  } while (0)

constexpr float kEps = 1e-6F;
/// A RoPE factor above this marks an identity pair.
constexpr float kIdentityFactor = 1e20F;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kSlidingHeads = 8;
constexpr std::uint32_t kSlidingDim = 256;
constexpr std::uint32_t kFullHeads = 2;
constexpr std::uint32_t kFullDim = 512;
constexpr double kHeadTolerance = 1e-5;
constexpr double kTop1Bar = 0.95;
/// The float CPU drafter's published acceptance over the three prompts (200
/// greedy tokens, depths 1 .. 4), in percent. The GPU path must stay within
/// one point of it at every depth.
constexpr double kFloatAcceptance[] = {81.76, 74.58, 66.33, 60.00};
constexpr double kAcceptanceTolerance = 1.0;

bool HipOk(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "FAIL hip %s: %s\n", what, hipGetErrorString(e));
    ++g_failures;
    return false;
  }
  return true;
}

template<typename T>
class DeviceBuffer {
public:
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    if (hipMalloc(&ptr_, std::max<std::size_t>(count, 1) * sizeof(T)) !=
        hipSuccess) {
      ptr_ = nullptr;
    }
  }
  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      (void)hipFree(ptr_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  [[nodiscard]] T* get() const { return static_cast<T*>(ptr_); }
  [[nodiscard]] bool ok() const { return ptr_ != nullptr; }
  bool Upload(const std::vector<T>& h) {
    return HipOk(
        hipMemcpy(ptr_, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
        "upload");
  }
  bool UploadRaw(const void* src, std::size_t bytes) {
    return HipOk(hipMemcpy(ptr_, src, bytes, hipMemcpyHostToDevice), "upload");
  }
  bool Download(std::vector<T>& h) {
    h.resize(count_);
    return HipOk(
        hipMemcpy(h.data(), ptr_, count_ * sizeof(T), hipMemcpyDeviceToHost),
        "download");
  }

private:
  void* ptr_{nullptr};
  std::size_t count_{0};
};

/// splitmix64 with normal samples by Box-Muller.
class Rng {
public:
  explicit Rng(std::uint64_t seed) : s_(seed) {}
  std::uint64_t Next() {
    std::uint64_t z = (s_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double Uniform() {
    return (static_cast<double>(Next() >> 11) + 0.5) * 0x1.0p-53;
  }
  float Normal() {
    const double u = Uniform();
    const double v = Uniform();
    return static_cast<float>(std::sqrt(-2.0 * std::log(u)) *
                              std::cos(6.283185307179586 * v));
  }
  std::uint32_t Below(std::uint32_t n) {
    return static_cast<std::uint32_t>(
        (static_cast<double>(Next() >> 11) * 0x1.0p-53) *
        static_cast<double>(n));
  }

private:
  std::uint64_t s_;
};

// ---------------------------------------------------------------------------
// Synthetic checks.
// ---------------------------------------------------------------------------

/// The CPU formula of the query's per-head RMS norm with weight and the NEOX
/// RoPE by the running product: the square sum and every rotation in double,
/// the angle's running product in f32.
std::vector<double> CpuQNormRope(const std::vector<float>& q,
                                 const std::vector<float>& q_norm,
                                 const std::vector<float>* factors, float base,
                                 std::uint32_t dim, std::uint32_t heads,
                                 std::uint32_t pos) {
  const std::uint32_t half = dim / 2;
  const float theta_scale = std::pow(base, -2.0F / static_cast<float>(dim));
  std::vector<double> out(q.size());
  for (std::uint32_t h = 0; h < heads; ++h) {
    const float* src = q.data() + static_cast<std::size_t>(h) * dim;
    double ss = 0.0;
    for (std::uint32_t i = 0; i < dim; ++i) {
      ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
    }
    const double scale = 1.0 / std::sqrt(ss / static_cast<double>(dim) + kEps);
    float theta = static_cast<float>(pos);
    for (std::uint32_t i = 0; i < half; ++i) {
      const double a = static_cast<double>(src[i]) * scale * q_norm[i];
      const double b =
          static_cast<double>(src[i + half]) * scale * q_norm[i + half];
      const float factor = factors != nullptr ? (*factors)[i] : 1.0F;
      double ra = a;
      double rb = b;
      if (!(factor > kIdentityFactor)) {
        const double angle =
            static_cast<double>(theta) / static_cast<double>(factor);
        const double cs = std::cos(angle);
        const double sn = std::sin(angle);
        ra = a * cs - b * sn;
        rb = a * sn + b * cs;
      }
      out[static_cast<std::size_t>(h) * dim + i] = ra;
      out[static_cast<std::size_t>(h) * dim + i + half] = rb;
      theta = theta * theta_scale;
    }
  }
  return out;
}

void TestQNormRope() {
  const std::uint32_t positions[] = {1, 1023, 1024, 32768};
  Rng rng(0x4D545051554E4F52ULL);
  for (const std::uint32_t dim : {kSlidingDim, kFullDim}) {
    const std::uint32_t half = dim / 2;
    const float base = dim == kSlidingDim ? 1e4F : 1e6F;
    std::vector<float> factors;
    if (dim == kFullDim) {
      factors.assign(half, 1.0F);
      for (std::uint32_t i = 64; i < half; ++i) {
        factors[i] = 1e30F;
      }
    }
    std::vector<float> q_norm(dim);
    for (float& v : q_norm) {
      v = 0.5F + rng.Uniform();
    }
    std::vector<float> q(static_cast<std::size_t>(kHeads) * dim);
    for (float& v : q) {
      v = rng.Normal();
    }
    DeviceBuffer<float> d_q(q.size());
    DeviceBuffer<float> d_norm(dim);
    DeviceBuffer<float> d_fac(std::max<std::size_t>(factors.size(), 1));
    if (!d_q.ok() || !d_norm.ok() || !d_fac.ok() || !d_norm.Upload(q_norm) ||
        (!factors.empty() && !d_fac.Upload(factors))) {
      G4_CHECK(false, "q norm rope: device buffers, dim %u", dim);
      return;
    }
    const float* fac = factors.empty() ? nullptr : d_fac.get();
    for (const std::uint32_t pos : positions) {
      const std::vector<double> want =
          CpuQNormRope(q, q_norm, factors.empty() ? nullptr : &factors, base,
                       dim, kHeads, pos);
      bool ok = d_q.Upload(q);
      ok = ok && gpu::Gemma4MtpQNormRope(d_q.get(), d_norm.get(), fac, kEps,
                                         base, dim, kHeads, pos,
                                         nullptr) == gpu::Gemma4Status::kOk;
      ok = ok && HipOk(hipDeviceSynchronize(), "q norm rope sync");
      std::vector<float> got;
      ok = ok && d_q.Download(got);
      if (!ok) {
        G4_CHECK(false, "q norm rope: dim %u pos %u run", dim, pos);
        continue;
      }
      double worst_ratio = 0.0;
      double worst_diff = 0.0;
      double worst_norm = 0.0;
      for (std::uint32_t h = 0; h < kHeads; ++h) {
        double norm = 0.0;
        double diff = 0.0;
        for (std::uint32_t i = 0; i < dim; ++i) {
          const std::size_t at = static_cast<std::size_t>(h) * dim + i;
          const double w = want[at];
          norm += w * w;
          diff =
              std::max(diff, OrInf(std::abs(static_cast<double>(got[at]) - w)));
        }
        norm = std::sqrt(norm);
        const double ratio = diff / norm;
        if (OrInf(ratio) > worst_ratio) {
          worst_ratio = OrInf(ratio);
          worst_diff = diff;
          worst_norm = norm;
        }
      }
      G4_CHECK(worst_ratio <= kHeadTolerance,
               "q norm rope: dim %u pos %u max error %.3e of norm %.6e", dim,
               pos, worst_diff, worst_norm);
    }
  }
  // Refusals.
  float dummy = 0.0F;
  G4_CHECK(
      gpu::Gemma4MtpQNormRope(nullptr, &dummy, nullptr, kEps, 1e4F, kSlidingDim,
                              1, 1, nullptr) == gpu::Gemma4Status::kBadArgument,
      "q norm rope: null q must be refused");
  G4_CHECK(
      gpu::Gemma4MtpQNormRope(&dummy, &dummy, nullptr, kEps, 1e4F, 128, 1, 1,
                              nullptr) == gpu::Gemma4Status::kBadArgument,
      "q norm rope: head dim 128 must be refused");
  G4_CHECK(
      gpu::Gemma4MtpQNormRope(&dummy, &dummy, nullptr, kEps, 0.0F, kSlidingDim,
                              1, 1, nullptr) == gpu::Gemma4Status::kBadArgument,
      "q norm rope: base 0 must be refused");
}

void TestMapIds() {
  const std::vector<std::int32_t> map{40, 41, 42, 43, 44};
  const std::vector<std::uint32_t> index{0, 4, 2, 5, 0xFFFFFFFFU};
  const std::uint32_t want[] = {40, 44, 42, 0, 0};
  DeviceBuffer<std::uint32_t> d_index(5);
  DeviceBuffer<std::uint32_t> d_out(5);
  DeviceBuffer<std::int32_t> d_map(5);
  if (!d_index.ok() || !d_out.ok() || !d_map.ok() || !d_index.Upload(index) ||
      !d_map.Upload(map)) {
    G4_CHECK(false, "map ids: device buffers");
    return;
  }
  bool ok = gpu::Gemma4MtpMapIds(d_index.get(), d_map.get(), 5, 5, d_out.get(),
                                 nullptr) == gpu::Gemma4Status::kOk;
  ok = ok && HipOk(hipDeviceSynchronize(), "map ids sync");
  std::vector<std::uint32_t> got;
  ok = ok && d_out.Download(got);
  G4_CHECK(ok, "map ids: run");
  if (ok) {
    for (std::size_t i = 0; i < 5; ++i) {
      G4_CHECK(got[i] == want[i], "map ids: entry %zu is %u, want %u", i,
               got[i], want[i]);
    }
  }
  G4_CHECK(gpu::Gemma4MtpMapIds(nullptr, d_map.get(), 5, 5, d_out.get(),
                                nullptr) == gpu::Gemma4Status::kBadArgument,
           "map ids: null index must be refused");
  G4_CHECK(gpu::Gemma4MtpMapIds(d_index.get(), d_map.get(), 0, 5, d_out.get(),
                                nullptr) == gpu::Gemma4Status::kBadArgument,
           "map ids: empty map must be refused");
  G4_CHECK(gpu::Gemma4MtpMapIds(d_index.get(), d_map.get(), 5, 0, d_out.get(),
                                nullptr) == gpu::Gemma4Status::kBadArgument,
           "map ids: empty list must be refused");
}

/// One argmax run over `logits`; returns the winner or 0xFFFFFFFF on error.
std::uint32_t RunArgmax(const std::vector<float>& logits) {
  DeviceBuffer<float> d(logits.size());
  DeviceBuffer<std::uint32_t> d_out(1);
  if (!d.ok() || !d_out.ok() || !d.Upload(logits)) {
    return 0xFFFFFFFFU;
  }
  superroc::hip::LaunchGPUArgmax(d.get(), d_out.get(), logits.size(), nullptr);
  if (!HipOk(hipDeviceSynchronize(), "argmax sync")) {
    return 0xFFFFFFFFU;
  }
  std::vector<std::uint32_t> got;
  if (!d_out.Download(got)) {
    return 0xFFFFFFFFU;
  }
  return got[0];
}

bool RunGemv(const void* a, std::size_t a_bytes, std::uint32_t rows,
             std::uint32_t k, const std::vector<float>& x,
             std::vector<float>* y) {
  DeviceBuffer<std::uint8_t> da(a_bytes);
  DeviceBuffer<float> dx(k);
  DeviceBuffer<float> dy(rows);
  if (!da.ok() || !dx.ok() || !dy.ok() || !da.UploadRaw(a, a_bytes) ||
      !dx.Upload(x)) {
    return false;
  }
  superroc::hip::LaunchGEMV(da.get(), core::GgmlType::kQ8_0, dx.get(), dy.get(),
                            rows, k, nullptr);
  if (!HipOk(hipDeviceSynchronize(), "head row product")) {
    return false;
  }
  return dy.Download(*y);
}

/// `which` indexes rows of `matrix` (K quantised as Q8_0). An odd count is
/// padded so the product uses the same even-row kernel as a full head.
/// Every listed row must match bit for bit. `full_cache`, when it already
/// holds `n_rows` products, is reused instead of scoring the whole matrix
/// again.
bool MatchHeadRows(const std::uint8_t* matrix, std::uint32_t n_rows,
                   std::uint32_t k, const std::vector<float>& x,
                   const std::vector<std::uint32_t>& which, const char* tag,
                   std::vector<float>* full_cache) {
  constexpr std::size_t kBlockBytes = 34;
  const std::size_t rb = (static_cast<std::size_t>(k) / 32) * kBlockBytes;
  std::vector<float> owned;
  std::vector<float>* full = full_cache != nullptr ? full_cache : &owned;
  if (full->size() != n_rows) {
    const std::size_t bytes = static_cast<std::size_t>(n_rows) * rb;
    if (!RunGemv(matrix, bytes, n_rows, k, x, full)) {
      G4_CHECK(false, "%s: full product", tag);
      return false;
    }
  }
  std::vector<std::uint8_t> sub;
  for (const std::uint32_t id : which) {
    if (id >= n_rows) {
      G4_CHECK(false, "%s: row %u past %u", tag, id, n_rows);
      return false;
    }
    const std::size_t at = static_cast<std::size_t>(id) * rb;
    sub.insert(sub.end(), matrix + at, matrix + at + rb);
  }
  std::uint32_t sub_rows = static_cast<std::uint32_t>(which.size());
  if (sub_rows % 2 == 1) {
    sub.insert(sub.end(), sub.begin(), sub.begin() + rb);
    ++sub_rows;
  }
  std::vector<float> got;
  if (!RunGemv(sub.data(), sub.size(), sub_rows, k, x, &got)) {
    G4_CHECK(false, "%s N %zu: gathered product", tag, which.size());
    return false;
  }
  int differ = 0;
  for (std::size_t i = 0; i < which.size(); ++i) {
    if (std::memcmp(&(*full)[which[i]], &got[i], sizeof(float)) != 0) {
      ++differ;
    }
  }
  G4_CHECK(differ == 0, "%s N %zu: %d rows differ", tag, which.size(), differ);
  return differ == 0;
}

void FillQ8(std::vector<std::uint8_t>* bytes, std::uint32_t rows,
            std::uint32_t k, bool structured, Rng* rng) {
  constexpr std::size_t kBlockBytes = 34;
  const std::size_t rb = (static_cast<std::size_t>(k) / 32) * kBlockBytes;
  bytes->assign(static_cast<std::size_t>(rows) * rb, 0);
  for (std::uint32_t r = 0; r < rows; ++r) {
    std::uint8_t* row = bytes->data() + static_cast<std::size_t>(r) * rb;
    for (std::uint32_t b = 0; b < k / 32; ++b) {
      std::uint8_t* blk = row + static_cast<std::size_t>(b) * kBlockBytes;
      const float scale = structured
                              ? (0.01F * static_cast<float>(r + 1) + 0.001F * b)
                              : (rng->Normal() * 0.05F);
      const std::uint16_t half = quant::FloatToFp16(scale);
      std::memcpy(blk, &half, sizeof(half));
      for (int i = 0; i < 32; ++i) {
        blk[2 + i] =
            structured
                ? static_cast<std::uint8_t>((r * 17U + b * 3U + i * 5U) % 251U)
                : static_cast<std::uint8_t>(rng->Below(256));
      }
    }
  }
}

void TestHeadRows() {
  constexpr std::uint32_t kK = 1024;
  constexpr std::uint32_t kM = 32;
  Rng rng(0x4E554D31ULL);
  std::vector<std::uint8_t> bytes;
  FillQ8(&bytes, kM, kK, false, &rng);
  std::vector<float> x(kK);
  for (float& v : x) {
    v = rng.Normal();
  }
  std::vector<std::uint32_t> order(kM);
  for (std::uint32_t i = 0; i < kM; ++i) {
    order[i] = i;
  }
  for (std::uint32_t i = kM; i > 1; --i) {
    const std::uint32_t j = rng.Below(i);
    std::swap(order[i - 1], order[j]);
  }
  for (std::uint32_t n = 1; n <= 16; ++n) {
    MatchHeadRows(bytes.data(), kM, kK, x,
                  std::vector<std::uint32_t>(order.begin(), order.begin() + n),
                  "random", nullptr);
  }
  Rng real_rng(0xA1C0DEULL);
  FillQ8(&bytes, kM, kK, true, &real_rng);
  for (float& v : x) {
    v = real_rng.Normal();
  }
  std::vector<std::uint32_t> real;
  for (std::uint32_t i = 0; i < kM / 2; ++i) {
    real.push_back(i);
    real.push_back(kM - 1 - i);
  }
  for (std::uint32_t n = 1; n <= 16; ++n) {
    MatchHeadRows(bytes.data(), kM, kK, x,
                  std::vector<std::uint32_t>(real.begin(), real.begin() + n),
                  "real", nullptr);
  }
}

/// Thirty-two rows of the drafter's tied head: a fixed set, then draws,
/// each compared with the whole-matrix product at lengths 1..16.
int RowsCheck(const char* path) {
  std::string error;
  const auto reader = core::GgufReader::OpenFile(
      path, &error, core::GgufReader::FileRole::kMetadata);
  if (!reader) {
    std::fprintf(stderr, "rows: open: %s\n", error.c_str());
    G4_CHECK(false, "rows: open");
    return 1;
  }
  const core::GgufTensorInfo* t = reader->FindTensor("token_embd.weight");
  if (t == nullptr || t->data == nullptr || t->dimensions.size() < 2) {
    std::fprintf(stderr, "rows: token embedding missing\n");
    G4_CHECK(false, "rows: token embedding");
    return 1;
  }
  const std::uint64_t dim0 = t->dimensions[0];
  const std::uint64_t dim1 = t->dimensions[1];
  constexpr std::size_t kBlockBytes = 34;
  const bool shape = t->type == GgmlType::kQ8_0 && dim0 == 1024 && dim1 > 0 &&
                     dim1 <= 0xFFFFFFFFULL && dim0 % 32 == 0;
  const std::size_t rb =
      shape ? (static_cast<std::size_t>(dim0) / 32) * kBlockBytes : 0;
  const std::size_t need = rb * static_cast<std::size_t>(dim1);
  if (!shape || rb == 0 || t->size_bytes != need) {
    std::fprintf(stderr, "rows: type %u dim0 %llu dim1 %llu bytes %zu\n",
                 static_cast<unsigned>(t->type),
                 static_cast<unsigned long long>(dim0),
                 static_cast<unsigned long long>(dim1), t->size_bytes);
    G4_CHECK(false, "rows: head shape");
    return 1;
  }
  const auto n_rows = static_cast<std::uint32_t>(dim1);
  std::vector<std::uint32_t> which;
  auto push = [&](std::uint32_t id) {
    if (id >= n_rows) {
      return;
    }
    if (std::find(which.begin(), which.end(), id) == which.end()) {
      which.push_back(id);
    }
  };
  const std::uint32_t fixed[] = {
      0U,         1U,         2U,         3U,         17U,    255U,
      1023U,      4095U,      8191U,      16383U,     32767U, 65535U,
      n_rows / 2, n_rows / 3, n_rows - 1, n_rows - 32};
  for (const std::uint32_t id : fixed) {
    push(id);
  }
  Rng rng(0x524F5753ULL);
  while (which.size() < 32 && which.size() < n_rows) {
    push(rng.Below(n_rows));
  }
  std::vector<float> x(static_cast<std::size_t>(dim0));
  for (float& v : x) {
    v = rng.Normal();
  }
  const auto* bytes = static_cast<const std::uint8_t*>(t->data);
  std::vector<float> full;
  const std::uint32_t limit =
      std::min<std::uint32_t>(16, static_cast<std::uint32_t>(which.size()));
  for (std::uint32_t n = 1; n <= limit; ++n) {
    MatchHeadRows(bytes, n_rows, static_cast<std::uint32_t>(dim0), x,
                  std::vector<std::uint32_t>(which.begin(), which.begin() + n),
                  "rows", &full);
  }
  return g_failures == 0 ? 0 : 1;
}

void TestArgmax() {
  {
    std::vector<float> logits(1000, 0.0F);
    logits[3] = 5.0F;
    logits[700] = 5.0F;
    G4_CHECK(RunArgmax(logits) == 3U,
             "argmax: a tied maximum must pick the lower id");
  }
  {
    std::vector<float> logits(512, 1.5F);
    G4_CHECK(RunArgmax(logits) == 0U, "argmax: all-equal logits pick id 0");
  }
  {
    std::vector<float> logits(1, -3.0F);
    G4_CHECK(RunArgmax(logits) == 0U, "argmax: one entry");
  }
  {
    std::vector<float> logits(4096, -1.0F);
    logits[4095] = -0.5F;
    G4_CHECK(RunArgmax(logits) == 4095U, "argmax: maximum at the last entry");
  }
  {
    std::vector<float> logits(999, -1.0F);
    logits[500] = 2.0F;
    logits[501] = 2.0F;
    G4_CHECK(RunArgmax(logits) == 500U, "argmax: a tie away from id 0");
  }
}

// ---------------------------------------------------------------------------
// Shared helpers: argmax, relative L2, the synthetic target state and its
// device views (used by the stage dump and the bench).
// ---------------------------------------------------------------------------

std::int32_t Argmax(const std::vector<float>& x) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < x.size(); ++i) {
    if (x[i] > x[best]) {
      best = i;
    }
  }
  return static_cast<std::int32_t>(best);
}

/// The synthetic target state: random F16 ring rows and F16 V-hat rows for
/// every row the state can hold, the f32 images and the formed K of the
/// present positions for the CPU side, and the full block's k_norm.
struct SynthState {
  std::vector<std::uint16_t> ring_k, ring_v;  // [ring_rows][8][256]
  std::vector<std::uint16_t> vhat;            // [capacity][2][512]
  std::vector<float> ring_kf, ring_vf;        // rows 0 .. pos - 1
  std::vector<float> k_full, v_full;          // [pos][2][512]
  std::vector<float> k_norm;                  // [512]
};

void FillState(Rng& rng, const gemma4::MtpConfig& c, std::uint32_t capacity,
               std::uint32_t ring_rows, std::uint32_t pos,
               const std::vector<float>& factors, SynthState* s) {
  const float k_scale = 1.0F / std::sqrt(static_cast<float>(kSlidingDim));
  s->ring_k.assign(
      static_cast<std::size_t>(ring_rows) * kSlidingHeads * kSlidingDim, 0);
  s->ring_v.assign(s->ring_k.size(), 0);
  for (std::size_t i = 0; i < s->ring_k.size(); ++i) {
    s->ring_k[i] = quant::FloatToFp16(rng.Normal() * k_scale);
    s->ring_v[i] = quant::FloatToFp16(rng.Normal());
  }
  s->vhat.assign(static_cast<std::size_t>(capacity) * kFullHeads * kFullDim, 0);
  for (std::size_t i = 0; i < s->vhat.size(); ++i) {
    s->vhat[i] = quant::FloatToFp16(rng.Normal());
  }
  s->k_norm.resize(kFullDim);
  for (float& v : s->k_norm) {
    v = 0.5F + rng.Normal() * 0.25F;
  }
  const std::size_t ring_row =
      static_cast<std::size_t>(kSlidingHeads) * kSlidingDim;
  s->ring_kf.assign(static_cast<std::size_t>(pos) * ring_row, 0.0F);
  s->ring_vf.assign(s->ring_kf.size(), 0.0F);
  for (std::uint32_t t = 0; t < pos; ++t) {
    const std::size_t row = static_cast<std::size_t>(t % ring_rows) * ring_row;
    for (std::size_t i = 0; i < ring_row; ++i) {
      s->ring_kf[static_cast<std::size_t>(t) * ring_row + i] =
          quant::Fp16ToFloat(s->ring_k[row + i]);
      s->ring_vf[static_cast<std::size_t>(t) * ring_row + i] =
          quant::Fp16ToFloat(s->ring_v[row + i]);
    }
  }
  const std::size_t full_row = static_cast<std::size_t>(kFullHeads) * kFullDim;
  s->v_full.assign(static_cast<std::size_t>(pos) * full_row, 0.0F);
  s->k_full.assign(s->v_full.size(), 0.0F);
  const float theta_scale =
      std::pow(c.rope_freq_base, -2.0F / static_cast<float>(kFullDim));
  std::vector<float> y(kFullDim);
  for (std::uint32_t t = 0; t < pos; ++t) {
    for (std::uint32_t kv = 0; kv < kFullHeads; ++kv) {
      const std::size_t base =
          (static_cast<std::size_t>(t) * kFullHeads + kv) * kFullDim;
      for (std::uint32_t i = 0; i < kFullDim; ++i) {
        const float v = quant::Fp16ToFloat(s->vhat[base + i]);
        s->v_full[base + i] = v;
        y[i] = v * s->k_norm[i];
      }
      float theta = static_cast<float>(t);
      for (std::uint32_t i = 0; i < kFullDim / 2; ++i) {
        const double a = y[i];
        const double b = y[i + kFullDim / 2];
        const float factor = i < factors.size() ? factors[i] : 1.0F;
        double ra = a;
        double rb = b;
        if (!(factor > kIdentityFactor)) {
          const double angle =
              static_cast<double>(theta) / static_cast<double>(factor);
          const double cs = std::cos(angle);
          const double sn = std::sin(angle);
          ra = a * cs - b * sn;
          rb = a * sn + b * cs;
        }
        s->k_full[base + i] = static_cast<float>(ra);
        s->k_full[base + i + kFullDim / 2] = static_cast<float>(rb);
        theta = theta * theta_scale;
      }
    }
  }
}

double RelativeL2(const float* a, const std::vector<float>& b) {
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    num += d * d;
    den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? 1.0 : 0.0);
}

struct Options {
  std::string target;
  std::string drafter;
  std::string ref_dir;
  std::vector<std::string> prompts;
  std::vector<std::uint32_t> positions{1, 700, 1023, 1024, 3000};
  std::uint32_t tokens{200};
  std::uint32_t depth{4};
  std::uint64_t seed{1};
  std::uint32_t max_context{4096};
  std::uint32_t bench_pos{0};
  std::uint32_t bench_steps{20};
  bool dump_stages{false};
};

bool ParsePositions(const std::string& text, std::vector<std::uint32_t>* out) {
  std::vector<std::uint32_t> values;
  const char* p = text.c_str();
  while (*p != '\0') {
    char* end = nullptr;
    const unsigned long v = std::strtoul(p, &end, 10);
    if (end == p || v == 0) {
      return false;
    }
    values.push_back(static_cast<std::uint32_t>(v));
    p = end;
    while (*p == ' ' || *p == ',') {
      ++p;
    }
  }
  if (values.empty()) {
    return false;
  }
  *out = values;
  return true;
}

/// The state's ring rows (the contract's ring: window plus a prompt chunk).
std::uint32_t RingRows(const gemma4::MtpConfig& c) {
  return 3U * c.sliding_window;
}

/// The device copy of the target's token embedding, with its type.
bool UploadEmbedding(const core::GgufReader& reader, std::uint64_t cols,
                     std::unique_ptr<DeviceBuffer<char>>* out, GgmlType* type,
                     std::string* error) {
  const auto* info = reader.FindTensor("token_embd.weight");
  if (info == nullptr) {
    *error = "target file has no token_embd.weight";
    return false;
  }
  gemma4::TensorRef ref;
  ref.data = info->data;
  ref.type = info->type;
  ref.cols = cols;
  ref.rows = info->ElementCount() / cols;
  ref.name = info->name;
  const std::size_t bytes = ref.SizeBytes();
  if (bytes == 0 || info->size_bytes != bytes) {
    *error = "target token_embd shape and bytes disagree";
    return false;
  }
  if (info->type != core::GgmlType::kQ6_K &&
      info->type != core::GgmlType::kQ8_0) {
    *error = "target token_embd type " +
             std::string(core::ToString(info->type)) +
             " is not one the embedding lookup serves";
    return false;
  }
  *out = std::make_unique<DeviceBuffer<char>>(bytes);
  if (!(*out)->ok() || hipMemcpy((*out)->get(), info->data, bytes,
                                 hipMemcpyHostToDevice) != hipSuccess) {
    *error = "target token_embd upload failed";
    return false;
  }
  *type = info->type;
  return true;
}

/// The device views of one synthetic state.
struct StateViews {
  DeviceBuffer<std::uint16_t> ring_k;
  DeviceBuffer<std::uint16_t> ring_v;
  DeviceBuffer<std::uint16_t> vhat;
  DeviceBuffer<float> k_norm;
  explicit StateViews(const SynthState& s)
      : ring_k(s.ring_k.size()),
        ring_v(s.ring_v.size()),
        vhat(s.vhat.size()),
        k_norm(kFullDim) {}
  bool Upload(const SynthState& s) {
    return ring_k.ok() && ring_v.ok() && vhat.ok() && k_norm.ok() &&
           ring_k.Upload(s.ring_k) && ring_v.Upload(s.ring_v) &&
           vhat.Upload(s.vhat) && k_norm.Upload(s.k_norm);
  }
};

gpu::MtpTargetView MakeView(const StateViews& v, std::uint32_t ring_rows,
                            std::uint32_t capacity, std::uint32_t window,
                            const void* d_embd, GgmlType embd_type,
                            std::uint32_t target_hidden) {
  gpu::MtpTargetView view;
  view.swa = gpu::Gemma4RingView{v.ring_k.get(), v.ring_v.get(), ring_rows,
                                 kSlidingHeads,  kSlidingDim,    window};
  view.full =
      gpu::Gemma4FullPlaneView{v.vhat.get(), capacity, kFullHeads, kFullDim};
  view.full_k_norm = v.k_norm.get();
  view.embd = d_embd;
  view.embd_type = embd_type;
  view.target_hidden = target_hidden;
  return view;
}

// ---------------------------------------------------------------------------
// Stage dump: one step with the GPU trace on against the CPU pipeline, one
// row per stage. A diagnostic, not a check: it answers where the GPU step
// first leaves the CPU path and by how much.
// ---------------------------------------------------------------------------

/// A decoded matrix ([rows][cols] f32, row-major).
struct CpuMat {
  std::size_t rows{0};
  std::size_t cols{0};
  std::vector<float> w;
};

/// Decodes row `row` of `t` into `out` (t.cols floats).
bool DecodeRowTo(const gemma4::TensorRef& t, std::uint64_t row, float* out) {
  const std::size_t k = static_cast<std::size_t>(t.cols);
  const std::uint8_t* src =
      static_cast<const std::uint8_t*>(t.data) + row * t.RowBytes();
  switch (t.type) {
    case GgmlType::kF32:
      std::memcpy(out, src, k * sizeof(float));
      return true;
    case GgmlType::kQ8_0:
      quant::DequantizeQ8_0(src, out, k);
      return true;
    case GgmlType::kQ8_0_ROCMFPX:
      quant::DequantizeQ8_0_ROCMFPX(src, out, k);
      return true;
    case GgmlType::kQ6_K:
      quant::DequantizeQ6_K(src, out, k);
      return true;
    default:
      return false;
  }
}

bool DecodeMat(const gemma4::TensorRef& t, CpuMat* m) {
  m->rows = static_cast<std::size_t>(t.rows);
  m->cols = static_cast<std::size_t>(t.cols);
  m->w.resize(m->rows * m->cols);
  for (std::size_t r = 0; r < m->rows; ++r) {
    if (!DecodeRowTo(t, r, m->w.data() + r * m->cols)) {
      return false;
    }
  }
  return true;
}

std::vector<float> VectorOf(const gemma4::VectorRef& v) {
  const auto* p = static_cast<const float*>(v.tensor.data);
  return {p, p + v.tensor.cols};
}

/// Q8_1 blocks of 32 exactly as MtpReference rounds them: d = mx / 127 with
/// mx the signed value of largest magnitude.
void RoundQ8_1(const float* x, float* out, std::size_t n) {
  for (std::size_t b = 0; b < n / 32; ++b) {
    const float* blk = x + b * 32;
    float amax = 0.0F;
    float mx = 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      const float a = std::abs(blk[j]);
      if (a > amax) {
        amax = a;
        mx = blk[j];
      }
    }
    const float d = mx / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      out[b * 32 + j] = d * std::round(blk[j] * id);
    }
  }
  for (std::size_t i = (n / 32) * 32; i < n; ++i) {
    out[i] = x[i];
  }
}

void CpuRmsNorm(const float* x, const float* w, std::size_t n, float eps,
                float* y) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum += static_cast<double>(x[i] * x[i]);
  }
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  const float scale = 1.0F / std::sqrt(mean + eps);
  for (std::size_t i = 0; i < n; ++i) {
    y[i] = x[i] * scale;
    if (w != nullptr) {
      y[i] = y[i] * w[i];
    }
  }
}

void CpuRope(float* x, std::uint32_t dim, std::uint32_t pos, float base,
             const float* factors) {
  const float theta_scale = std::pow(base, -2.0F / static_cast<float>(dim));
  const std::uint32_t half = dim / 2;
  float theta = static_cast<float>(pos);
  for (std::uint32_t i = 0; i < half; ++i) {
    const float ff = factors != nullptr ? factors[i] : 1.0F;
    const float angle = theta / ff;
    const float cs = std::cos(angle);
    const float sn = std::sin(angle);
    const float x0 = x[i];
    const float x1 = x[i + half];
    x[i] = x0 * cs - x1 * sn;
    x[i + half] = x0 * sn + x1 * cs;
    theta *= theta_scale;
  }
}

float CpuGeluTanh(float x) {
  constexpr float kCoefA = 0.044715F;
  constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876F;
  return 0.5F * x *
         (1.0F + std::tanh(kSqrt2OverPi * x * (1.0F + kCoefA * x * x)));
}

/// y = m * x; `q8_1` rounds the activation row first (MtpReference's Apply).
void CpuApply(const CpuMat& m, const float* x, bool q8_1, float* y) {
  static thread_local std::vector<float> xr;
  const float* a = x;
  if (q8_1) {
    xr.resize(m.cols);
    RoundQ8_1(x, xr.data(), m.cols);
    a = xr.data();
  }
  for (std::size_t r = 0; r < m.rows; ++r) {
    const float* wr = m.w.data() + r * m.cols;
    double s = 0.0;
    for (std::size_t i = 0; i < m.cols; ++i) {
      s += static_cast<double>(wr[i] * a[i]);
    }
    y[r] = static_cast<float>(s);
  }
}

/// Which activation mode a stage uses: the reference's two global modes plus
/// the GPU's actual mix (float-activation GEMVs, int8 feed-forward).
enum class ActMode { kF32, kQ8_1, kHybrid };

/// Every row of one CPU draft step.
struct CpuRows {
  std::vector<float> embedding, pre;
  std::vector<std::vector<float>> x_in, n, q, att, o, o_norm, attn_out, m, ffn,
      ffn_norm, x_out;
  std::vector<float> final_n, logits, h_out;
};

/// The drafter's weights decoded once, plus the target embedding table.
struct CpuWeights {
  CpuMat head, pre, post;
  std::vector<float> output_norm, rope_freqs;
  struct Layer {
    bool sliding{true};
    std::uint32_t head_dim{0};
    std::vector<float> attn_norm, q_norm, post_attn_norm, ffn_norm,
        post_ffw_norm;
    float out_scale{1.0F};
    CpuMat q, o, gate, up, down;
  };
  std::vector<Layer> layers;
  gemma4::TensorRef target_embd;
};

bool DecodeWeights(const gemma4::MtpWeights& w,
                   const gemma4::TensorRef& target_embd, CpuWeights* cw) {
  cw->target_embd = target_embd;
  if (!DecodeMat(w.token_embd, &cw->head) ||
      !DecodeMat(w.pre_projection, &cw->pre) ||
      !DecodeMat(w.post_projection, &cw->post)) {
    return false;
  }
  cw->output_norm = VectorOf(w.output_norm);
  cw->rope_freqs = VectorOf(w.rope_freqs);
  for (std::uint32_t i = 0; i < w.config.block_count; ++i) {
    const gemma4::MtpLayerWeights& s = w.layers[i];
    CpuWeights::Layer l;
    l.sliding = s.sliding;
    l.head_dim = w.config.HeadDim(i);
    l.attn_norm = VectorOf(s.attn_norm);
    l.q_norm = VectorOf(s.attn_q_norm);
    l.post_attn_norm = VectorOf(s.post_attention_norm);
    l.ffn_norm = VectorOf(s.ffn_norm);
    l.post_ffw_norm = VectorOf(s.post_ffw_norm);
    l.out_scale =
        static_cast<const float*>(s.layer_output_scale.tensor.data)[0];
    if (!DecodeMat(s.attn_q, &l.q) || !DecodeMat(s.attn_output, &l.o) ||
        !DecodeMat(s.ffn_gate, &l.gate) || !DecodeMat(s.ffn_up, &l.up) ||
        !DecodeMat(s.ffn_down, &l.down)) {
      return false;
    }
    cw->layers.push_back(std::move(l));
  }
  return true;
}

/// One CPU draft step of `mode`, every stage captured (the formulas of
/// MtpReference::Step).
void RunCpuStep(const CpuWeights& cw, const gemma4::MtpConfig& c, ActMode mode,
                std::uint32_t token, const float* h_in, std::uint32_t pos,
                const std::vector<float>& ring_kf,
                const std::vector<float>& ring_vf,
                const std::vector<float>& k_full,
                const std::vector<float>& v_full, CpuRows* out) {
  const std::size_t H = c.hidden_size;
  const std::size_t TH = c.target_hidden_size;
  const float eps = c.rms_eps;
  const bool gemv_q8 = mode == ActMode::kQ8_1;
  const bool ffn_q8 = mode != ActMode::kF32;
  const auto blocks = static_cast<std::size_t>(c.block_count);
  out->x_in.resize(blocks);
  out->n.resize(blocks);
  out->q.resize(blocks);
  out->att.resize(blocks);
  out->o.resize(blocks);
  out->o_norm.resize(blocks);
  out->attn_out.resize(blocks);
  out->m.resize(blocks);
  out->ffn.resize(blocks);
  out->ffn_norm.resize(blocks);
  out->x_out.resize(blocks);

  out->embedding.assign(2 * TH, 0.0F);
  if (!DecodeRowTo(cw.target_embd, token, out->embedding.data())) {
    return;
  }
  const float embed_scale =
      gemma4::EmbeddingScale(static_cast<std::uint32_t>(TH));
  for (std::size_t i = 0; i < TH; ++i) {
    out->embedding[i] = out->embedding[i] * embed_scale;
  }
  std::copy_n(h_in, TH, out->embedding.data() + TH);

  std::vector<float> x(H), n(H), attn_out(H), m(H), f(c.feed_forward_length),
      g(c.feed_forward_length), u(c.feed_forward_length);
  out->pre.resize(H);
  CpuApply(cw.pre, out->embedding.data(), gemv_q8, out->pre.data());
  x = out->pre;

  for (std::size_t b = 0; b < blocks; ++b) {
    const CpuWeights::Layer& l = cw.layers[b];
    const std::size_t d = l.head_dim;
    const std::size_t nq = c.num_heads;
    std::vector<float>& q = out->q[b];
    std::vector<float>& att = out->att[b];
    out->x_in[b] = x;
    out->n[b].resize(H);
    CpuRmsNorm(x.data(), l.attn_norm.data(), H, eps, out->n[b].data());
    n = out->n[b];
    q.assign(nq * d, 0.0F);
    CpuApply(l.q, n.data(), gemv_q8, q.data());
    for (std::size_t h = 0; h < nq; ++h) {
      float* qh = q.data() + h * d;
      CpuRmsNorm(qh, l.q_norm.data(), d, eps, qh);
      CpuRope(qh, static_cast<std::uint32_t>(d), pos,
              l.sliding ? c.rope_freq_base_swa : c.rope_freq_base,
              l.sliding ? nullptr : cw.rope_freqs.data());
    }
    const std::uint32_t lo =
        l.sliding ? gemma4::DrafterSlidingLo(pos, c.sliding_window) : 0;
    const bool full = !l.sliding;
    const std::size_t kv_heads = full ? kFullHeads : kSlidingHeads;
    const std::size_t group = nq / kv_heads;
    const std::size_t kv_row = kv_heads * d;
    const float* kvk = full ? k_full.data() : ring_kf.data();
    const float* kvv = full ? v_full.data() : ring_vf.data();
    att.assign(nq * d, 0.0F);
    for (std::size_t h = 0; h < nq; ++h) {
      const std::size_t kvh = h / group;
      const float* qh = q.data() + h * d;
      std::vector<float> sc(pos - lo);
      float mx = -INFINITY;
      for (std::uint32_t t = lo; t < pos; ++t) {
        const float* kr = kvk + t * kv_row + kvh * d;
        double s = 0.0;
        for (std::size_t i = 0; i < d; ++i) {
          s += static_cast<double>(qh[i] * kr[i]);
        }
        sc[t - lo] = static_cast<float>(s);
        mx = std::max(mx, sc[t - lo]);
      }
      double sum = 0.0;
      for (float& s : sc) {
        s = std::exp(s - mx);
        sum += static_cast<double>(s);
      }
      const float inv = static_cast<float>(1.0 / sum);
      for (float& s : sc) {
        s *= inv;
      }
      float* dst = att.data() + h * d;
      for (std::size_t i = 0; i < d; ++i) {
        double s = 0.0;
        for (std::uint32_t t = lo; t < pos; ++t) {
          s += static_cast<double>(sc[t - lo] * kvv[t * kv_row + kvh * d + i]);
        }
        dst[i] = static_cast<float>(s);
      }
    }
    out->o[b].resize(H);
    CpuApply(l.o, att.data(), gemv_q8, out->o[b].data());
    out->o_norm[b].resize(H);
    CpuRmsNorm(out->o[b].data(), l.post_attn_norm.data(), H, eps,
               out->o_norm[b].data());
    out->attn_out[b].resize(H);
    for (std::size_t i = 0; i < H; ++i) {
      out->attn_out[b][i] = out->o_norm[b][i] + x[i];
    }
    attn_out = out->attn_out[b];
    out->m[b].resize(H);
    CpuRmsNorm(attn_out.data(), l.ffn_norm.data(), H, eps, out->m[b].data());
    m = out->m[b];
    CpuApply(l.gate, m.data(), ffn_q8, g.data());
    CpuApply(l.up, m.data(), ffn_q8, u.data());
    for (std::size_t i = 0; i < g.size(); ++i) {
      g[i] = CpuGeluTanh(g[i]) * u[i];
    }
    out->ffn[b].resize(H);
    CpuApply(l.down, g.data(), ffn_q8, out->ffn[b].data());
    f = out->ffn[b];
    out->ffn_norm[b].resize(H);
    CpuRmsNorm(f.data(), l.post_ffw_norm.data(), H, eps,
               out->ffn_norm[b].data());
    out->x_out[b].resize(H);
    for (std::size_t i = 0; i < H; ++i) {
      out->x_out[b][i] = (out->ffn_norm[b][i] + attn_out[i]) * l.out_scale;
    }
    x = out->x_out[b];
  }
  out->final_n.resize(H);
  CpuRmsNorm(x.data(), cw.output_norm.data(), H, eps, out->final_n.data());
  out->logits.resize(cw.head.rows);
  CpuApply(cw.head, out->final_n.data(), gemv_q8, out->logits.data());
  out->h_out.resize(TH);
  CpuApply(cw.post, out->final_n.data(), gemv_q8, out->h_out.data());
}

// ---------------------------------------------------------------------------
// Acceptance: the GPU drafter drafting against the target's greedy tokens.
// The target reference runs each prompt and continues greedily, keeping the
// hidden row before its output norm; the GPU drafter then drafts chains at
// every cycle position against the target state that run produced. Two
// numbers are judged: the CPU hybrid step and the GPU step must pick the same
// top-1 token at at least 95 % of the drafted positions, and the accepted
// share at every depth must stay within one point of the float CPU drafter's
// published acceptance.
// ---------------------------------------------------------------------------

/// The prompt record's magic (the reference forward test's format).
constexpr std::int32_t kPromptMagic = 0x47344c47;

bool ReadPrompt(const std::string& path, std::vector<std::int32_t>* prompt,
                std::string* error) {
  std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "rb"),
                                          &std::fclose);
  if (!f) {
    *error = "cannot open " + path;
    return false;
  }
  std::int32_t hdr[4] = {};
  if (std::fread(hdr, sizeof(std::int32_t), 4, f.get()) != 4 ||
      hdr[0] != kPromptMagic || hdr[2] <= 0) {
    *error = "bad header in " + path;
    return false;
  }
  prompt->resize(static_cast<std::size_t>(hdr[2]));
  if (std::fread(prompt->data(), sizeof(std::int32_t), prompt->size(),
                 f.get()) != prompt->size()) {
    *error = "short read in " + path;
    return false;
  }
  return true;
}

/// K = rope_t(V-hat * k_norm) over positions 0 .. pos - 1 of the full block,
/// the NEOX pairs with the running-product angle (the reference's formula,
/// with the drafter's base and factors as the GPU forms the keys).
void FormFullK(const std::uint16_t* vhat, std::uint32_t pos,
               const float* k_norm, float base,
               const std::vector<float>& factors, float* out) {
  const float theta_scale =
      std::pow(base, -2.0F / static_cast<float>(kFullDim));
  const std::uint32_t half = kFullDim / 2;
  std::vector<float> y(kFullDim);
  for (std::uint32_t t = 0; t < pos; ++t) {
    for (std::uint32_t kv = 0; kv < kFullHeads; ++kv) {
      const std::size_t at =
          (static_cast<std::size_t>(t) * kFullHeads + kv) * kFullDim;
      for (std::uint32_t i = 0; i < kFullDim; ++i) {
        y[i] = quant::Fp16ToFloat(vhat[at + i]) * k_norm[i];
      }
      float theta = static_cast<float>(t);
      for (std::uint32_t i = 0; i < half; ++i) {
        const double a = y[i];
        const double b = y[i + half];
        const float factor = i < factors.size() ? factors[i] : 1.0F;
        double ra = a;
        double rb = b;
        if (!(factor > kIdentityFactor)) {
          const double angle =
              static_cast<double>(theta) / static_cast<double>(factor);
          const double cs = std::cos(angle);
          const double sn = std::sin(angle);
          ra = a * cs - b * sn;
          rb = a * sn + b * cs;
        }
        out[at + i] = static_cast<float>(ra);
        out[at + half + i] = static_cast<float>(rb);
        theta = theta * theta_scale;
      }
    }
  }
}

/// One real target state's device copies: the sliding ring's F16 keys and
/// values, the full block's F16 V-hat plane and its k_norm.
struct RealStateViews {
  DeviceBuffer<std::uint16_t> ring_k;
  DeviceBuffer<std::uint16_t> ring_v;
  DeviceBuffer<std::uint16_t> vhat;
  DeviceBuffer<float> k_norm;
  RealStateViews(std::size_t ring, std::size_t plane)
      : ring_k(ring), ring_v(ring), vhat(plane), k_norm(kFullDim) {}
};

/// The acceptance run over every prompt in `o.prompts`.
void RunAcceptance(const Options& o, const gemma4::MtpConfig& mc,
                   const gemma4::Weights& tw, gpu::MtpGpu& mtp,
                   const void* d_embd, GgmlType embd_type,
                   const std::vector<float>& factors, const CpuWeights& cw) {
  const gemma4::Config& tc = tw.config;
  const std::size_t TH = mc.target_hidden_size;
  std::uint32_t swa_block = tc.block_count;
  std::uint32_t full_block = tc.block_count;
  for (std::uint32_t b = 0; b < tc.block_count; ++b) {
    if (tc.IsSliding(b)) {
      swa_block = b;
    } else {
      full_block = b;
    }
  }
  if (swa_block == tc.block_count || full_block == tc.block_count ||
      tc.HeadCountKv(swa_block) != kSlidingHeads ||
      tc.HeadDim(swa_block) != kSlidingDim ||
      tc.HeadCountKv(full_block) != kFullHeads ||
      tc.HeadDim(full_block) != kFullDim || tc.hidden_size != TH ||
      tc.vocab_size != mc.vocab_size) {
    G4_CHECK(false, "acceptance: the target's blocks or shape differ");
    return;
  }
  const std::vector<float> k_norm = VectorOf(tw.layers[full_block].attn_k_norm);
  const std::uint32_t ring_rows = RingRows(mc);
  const std::size_t swa_row =
      static_cast<std::size_t>(kSlidingHeads) * kSlidingDim;
  const std::size_t full_row = static_cast<std::size_t>(kFullHeads) * kFullDim;

  std::vector<std::size_t> tot_prop(o.depth + 1, 0);
  std::vector<std::size_t> tot_acc(o.depth + 1, 0);
  std::vector<std::size_t> tot_cycles(o.depth + 1, 0);
  std::uint64_t top1_equal = 0;
  std::uint64_t top1_total = 0;
  double l2_sum = 0.0;
  double l2_worst = 0.0;

  for (const std::string& name : o.prompts) {
    std::vector<std::int32_t> prompt;
    std::string error;
    if (!ReadPrompt(o.ref_dir + "/" + name + ".bin", &prompt, &error)) {
      G4_CHECK(false, "acceptance: %s", error.c_str());
      return;
    }
    const std::size_t P = prompt.size();
    if (P < 2) {
      G4_CHECK(false, "acceptance: prompt %s too short", name.c_str());
      return;
    }
    gemma4::ReferenceOptions ropt;
    ropt.numerics = gemma4::Numerics::kFloat;
    ropt.ApplyPreset();
    // The engine's target keeps F16 keys and values; make the reference do
    // the same, so the target's own greedy tokens and the state the drafter
    // reads are the numbers the GPU stores.
    ropt.kv_half = true;
    ropt.max_context = static_cast<std::uint32_t>(P + o.tokens + 8);
    gemma4::ReferenceModel model(tw, ropt);
    std::vector<float> h;
    const std::int32_t last = static_cast<std::int32_t>(tc.block_count) - 1;
    model.SetTrace([&](std::int32_t block, const char* tname, const float* d,
                       std::size_t width, std::size_t rows) {
      if (block == last && std::strcmp(tname, "l_out") == 0 &&
          width == tc.hidden_size) {
        h.insert(h.end(), d, d + width * rows);
      }
    });
    std::vector<std::int32_t> seq = prompt;
    std::vector<float> logits;
    const auto t0 = std::chrono::steady_clock::now();
    if (!model.Forward(prompt, false, logits, &error)) {
      G4_CHECK(false, "acceptance: %s", error.c_str());
      return;
    }
    seq.push_back(Argmax(logits));
    while (seq.size() < P + o.tokens) {
      if (!model.Step(seq.back(), logits, &error)) {
        G4_CHECK(false, "acceptance: %s", error.c_str());
        return;
      }
      seq.push_back(Argmax(logits));
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    if (h.size() != (seq.size() - 1) * TH) {
      G4_CHECK(false, "acceptance: %zu hidden rows for %zu positions",
               h.size() / TH, seq.size() - 1);
      return;
    }
    const std::uint32_t need = static_cast<std::uint32_t>(seq.size() - 1);
    std::printf("%s: prompt %zu, generated %u greedy tokens in %.1f s\n",
                name.c_str(), P, o.tokens, seconds);

    // The F16 target state the GPU reads, and the same numbers for the CPU.
    std::vector<std::uint16_t> ring_k(static_cast<std::size_t>(ring_rows) *
                                      swa_row);
    std::vector<std::uint16_t> ring_v(ring_k.size());
    for (std::uint32_t t = 0; t < need; ++t) {
      const float* kh =
          model.KHistory(swa_block) + static_cast<std::size_t>(t) * swa_row;
      const float* vh =
          model.VHistory(swa_block) + static_cast<std::size_t>(t) * swa_row;
      const std::size_t slot =
          static_cast<std::size_t>(t % ring_rows) * swa_row;
      for (std::size_t i = 0; i < swa_row; ++i) {
        ring_k[slot + i] = quant::FloatToFp16(kh[i]);
        ring_v[slot + i] = quant::FloatToFp16(vh[i]);
      }
    }
    std::vector<std::uint16_t> vhat(static_cast<std::size_t>(need) * full_row);
    for (std::uint32_t t = 0; t < need; ++t) {
      const float* vh =
          model.VHistory(full_block) + static_cast<std::size_t>(t) * full_row;
      for (std::size_t i = 0; i < full_row; ++i) {
        vhat[static_cast<std::size_t>(t) * full_row + i] =
            quant::FloatToFp16(vh[i]);
      }
    }
    std::vector<float> ring_kf(static_cast<std::size_t>(need) * swa_row);
    std::vector<float> ring_vf(ring_kf.size());
    for (std::uint32_t t = 0; t < need; ++t) {
      const std::size_t slot =
          static_cast<std::size_t>(t % ring_rows) * swa_row;
      for (std::size_t i = 0; i < swa_row; ++i) {
        ring_kf[static_cast<std::size_t>(t) * swa_row + i] =
            quant::Fp16ToFloat(ring_k[slot + i]);
        ring_vf[static_cast<std::size_t>(t) * swa_row + i] =
            quant::Fp16ToFloat(ring_v[slot + i]);
      }
    }
    std::vector<float> v_full(static_cast<std::size_t>(need) * full_row);
    for (std::uint32_t t = 0; t < need; ++t) {
      for (std::size_t i = 0; i < full_row; ++i) {
        v_full[static_cast<std::size_t>(t) * full_row + i] = quant::Fp16ToFloat(
            vhat[static_cast<std::size_t>(t) * full_row + i]);
      }
    }
    std::vector<float> k_full(v_full.size());
    FormFullK(vhat.data(), need, k_norm.data(), mc.rope_freq_base, factors,
              k_full.data());
    {
      double worst = 0.0;
      const float* kref = model.KHistory(full_block);
      for (std::size_t i = 0; i < k_full.size(); ++i) {
        worst = std::max(
            worst, OrInf(std::abs(static_cast<double>(k_full[i]) - kref[i])));
      }
      std::printf(
          "%s: full K, drafter RoPE vs the target's own, max abs "
          "%.3e\n",
          name.c_str(), worst);
    }

    RealStateViews views(static_cast<std::size_t>(ring_rows) * swa_row,
                         static_cast<std::size_t>(need) * full_row);
    DeviceBuffer<std::uint32_t> d_token(1);
    DeviceBuffer<std::uint32_t> d_next(1);
    DeviceBuffer<float> d_h(TH);
    if (!views.ring_k.ok() || !views.ring_v.ok() || !views.vhat.ok() ||
        !views.k_norm.ok() || !d_token.ok() || !d_next.ok() || !d_h.ok() ||
        !views.ring_k.Upload(ring_k) || !views.ring_v.Upload(ring_v) ||
        !views.vhat.Upload(vhat) || !views.k_norm.Upload(k_norm)) {
      G4_CHECK(false, "acceptance: device buffers");
      return;
    }
    gpu::MtpTargetView view;
    view.swa = gpu::Gemma4RingView{views.ring_k.get(), views.ring_v.get(),
                                   ring_rows,          kSlidingHeads,
                                   kSlidingDim,        mc.sliding_window};
    view.full =
        gpu::Gemma4FullPlaneView{views.vhat.get(), need, kFullHeads, kFullDim};
    view.full_k_norm = views.k_norm.get();
    view.embd = d_embd;
    view.embd_type = embd_type;
    view.target_hidden = static_cast<std::uint32_t>(TH);

    // The chain at cycle position cs: the GPU drafts `depth` tokens, each
    // step fed the proposal before it and that step's own hidden row; the
    // CPU hybrid runs the same steps on the same input. Cached, because the
    // walks for the shallower depths revisit the same positions.
    std::map<std::size_t, std::vector<std::int32_t>> chains;
    auto chain = [&](std::size_t cs) -> const std::vector<std::int32_t>& {
      auto it = chains.find(cs);
      if (it != chains.end()) {
        return it->second;
      }
      std::vector<std::int32_t> out;
      std::vector<float> cur_h(
          h.begin() + static_cast<std::ptrdiff_t>((cs - 1) * TH),
          h.begin() + static_cast<std::ptrdiff_t>(cs * TH));
      std::uint32_t cur_token = static_cast<std::uint32_t>(seq[cs]);
      std::string perror;
      bool ok = true;
      for (std::uint32_t i = 0; i < o.depth && ok; ++i) {
        std::vector<std::uint32_t> tok{cur_token};
        ok = d_token.Upload(tok) && d_h.Upload(cur_h);
        ok = ok && mtp.Step(view, d_token.get(), d_h.get(),
                            static_cast<std::uint32_t>(cs), d_next.get(),
                            nullptr, &perror);
        ok = ok && hipStreamSynchronize(nullptr) == hipSuccess;
        std::vector<std::uint32_t> next;
        std::vector<float> gpu_h(TH);
        std::vector<float> gpu_logits(mtp.LogitCount());
        ok = ok && d_next.Download(next);
        ok = ok && hipMemcpy(gpu_h.data(), mtp.HiddenOut(), TH * sizeof(float),
                             hipMemcpyDeviceToHost) == hipSuccess;
        ok = ok && hipMemcpy(gpu_logits.data(), mtp.Logits(),
                             gpu_logits.size() * sizeof(float),
                             hipMemcpyDeviceToHost) == hipSuccess;
        if (!ok) {
          break;
        }
        CpuRows rows;
        RunCpuStep(cw, mc, ActMode::kHybrid, cur_token, cur_h.data(),
                   static_cast<std::uint32_t>(cs), ring_kf, ring_vf, k_full,
                   v_full, &rows);
        if (rows.logits.size() != gpu_logits.size()) {
          G4_CHECK(false, "acceptance: CPU logits %zu, GPU %zu",
                   rows.logits.size(), gpu_logits.size());
          ok = false;
          break;
        }
        const double l2 = RelativeL2(gpu_logits.data(), rows.logits);
        l2_sum += l2;
        l2_worst = std::max(l2_worst, OrInf(l2));
        ++top1_total;
        if (Argmax(gpu_logits) == Argmax(rows.logits)) {
          ++top1_equal;
        }
        out.push_back(static_cast<std::int32_t>(next[0]));
        cur_token = next[0];
        cur_h = gpu_h;
      }
      if (!ok) {
        G4_CHECK(false, "acceptance: pos %zu step: %s", cs, perror.c_str());
      }
      return chains.emplace(cs, std::move(out)).first->second;
    };

    const std::size_t end = seq.size() - 1;
    for (std::uint32_t d = 1; d <= o.depth; ++d) {
      std::size_t prop = 0;
      std::size_t acc = 0;
      std::size_t cycles = 0;
      std::size_t cs = P;
      while (cs + d <= end) {
        const auto& ch = chain(cs);
        std::size_t a = 0;
        while (a < d && a < ch.size() && ch[a] == seq[cs + 1 + a]) {
          ++a;
        }
        prop += d;
        acc += a;
        ++cycles;
        cs += a + 1;
      }
      tot_prop[d] += prop;
      tot_acc[d] += acc;
      tot_cycles[d] += cycles;
      std::printf(
          "%s depth %u: proposed %zu accepted %zu rate %.2f %% tokens/cycle "
          "%.3f\n",
          name.c_str(), d, prop, acc, prop ? 100.0 * acc / prop : 0.0,
          cycles ? static_cast<double>(acc + cycles) / cycles : 0.0);
    }
  }

  const double top1 =
      top1_total ? static_cast<double>(top1_equal) / top1_total : 0.0;
  std::printf(
      "top-1 GPU vs CPU hybrid: %llu/%llu (%.2f %%); logits L2 max %.3e "
      "mean %.3e\n",
      static_cast<unsigned long long>(top1_equal),
      static_cast<unsigned long long>(top1_total), top1 * 100.0, l2_worst,
      top1_total ? l2_sum / static_cast<double>(top1_total) : 0.0);
  for (std::uint32_t d = 1; d <= o.depth; ++d) {
    const double rate =
        tot_prop[d] ? 100.0 * tot_acc[d] / static_cast<double>(tot_prop[d])
                    : 0.0;
    std::printf(
        "ALL depth %u: proposed %zu accepted %zu rate %.2f %% tokens/cycle "
        "%.3f\n",
        d, tot_prop[d], tot_acc[d], rate,
        tot_cycles[d]
            ? static_cast<double>(tot_acc[d] + tot_cycles[d]) / tot_cycles[d]
            : 0.0);
  }
  G4_CHECK(top1_total > 0 && top1 >= kTop1Bar,
           "acceptance: top-1 %.4f below %.2f", top1, kTop1Bar);
  for (std::uint32_t d = 1; d <= o.depth && d <= 4; ++d) {
    const double rate =
        tot_prop[d] ? 100.0 * tot_acc[d] / static_cast<double>(tot_prop[d])
                    : 0.0;
    G4_CHECK(std::abs(rate - kFloatAcceptance[d - 1]) <= kAcceptanceTolerance,
             "acceptance: depth %u rate %.2f %% is %.2f points from %.2f", d,
             rate, std::abs(rate - kFloatAcceptance[d - 1]),
             kFloatAcceptance[d - 1]);
  }
}

/// Downloads one trace row and prints its relative L2 against each mode.
double PrintStageRow(const char* name, const float* gpu, std::size_t n,
                     const std::vector<float>* const* rows, int modes) {
  std::vector<float> got(n);
  if (hipMemcpy(got.data(), gpu, n * sizeof(float), hipMemcpyDeviceToHost) !=
      hipSuccess) {
    std::printf("%-14s download failed\n", name);
    return 0.0;
  }
  double rel[3] = {0.0, 0.0, 0.0};
  for (int k = 0; k < modes; ++k) {
    rel[k] = RelativeL2(got.data(), *rows[k]);
  }
  double max_abs = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    max_abs = std::max(
        max_abs, OrInf(std::abs(static_cast<double>(got[i]) - (*rows[0])[i])));
  }
  std::printf("%-14s %.3e  %.3e  %.3e  %.3e\n", name, rel[0],
              modes > 1 ? rel[1] : 0.0, modes > 2 ? rel[2] : 0.0, max_abs);
  return rel[0];
}

/// One trailed step at `pos`: the GPU stage rows against the CPU float,
/// q8_1 and hybrid pipelines, printed row by row.
void DumpStages(const Options& o, const gemma4::MtpConfig& c, gpu::MtpGpu& mtp,
                const void* d_embd, GgmlType embd_type,
                const std::vector<float>& factors, const CpuWeights& cw,
                std::uint32_t pos) {
  const std::size_t TH = c.target_hidden_size;
  const std::size_t H = c.hidden_size;
  const std::uint32_t ring_rows = RingRows(c);
  Rng rng(o.seed + pos);
  SynthState s;
  FillState(rng, c, o.max_context, ring_rows, pos, factors, &s);
  StateViews views(s);
  DeviceBuffer<std::uint32_t> d_token(1);
  DeviceBuffer<std::uint32_t> d_next(1);
  DeviceBuffer<float> d_h(TH);
  if (!views.Upload(s) || !d_token.ok() || !d_next.ok() || !d_h.ok()) {
    std::printf("dump pos %u: device buffers\n", pos);
    return;
  }
  const gpu::MtpTargetView view =
      MakeView(views, ring_rows, o.max_context, c.sliding_window, d_embd,
               embd_type, static_cast<std::uint32_t>(TH));
  const std::uint32_t token = rng.Below(c.vocab_size);
  std::vector<float> h(TH);
  for (float& v : h) {
    v = rng.Normal();
  }
  std::vector<std::uint32_t> tok{token};
  if (!d_token.Upload(tok) || !d_h.Upload(h)) {
    std::printf("dump pos %u: input upload\n", pos);
    return;
  }
  mtp.SetTrace(true);
  std::string error;
  if (!mtp.Step(view, d_token.get(), d_h.get(), pos, d_next.get(), nullptr,
                &error) ||
      hipStreamSynchronize(nullptr) != hipSuccess) {
    std::printf("dump pos %u: step: %s\n", pos, error.c_str());
    return;
  }
  const gpu::MtpStageRows& r = mtp.TraceRows();

  CpuRows rows[3];
  RunCpuStep(cw, c, ActMode::kF32, token, h.data(), pos, s.ring_kf, s.ring_vf,
             s.k_full, s.v_full, &rows[0]);
  RunCpuStep(cw, c, ActMode::kQ8_1, token, h.data(), pos, s.ring_kf, s.ring_vf,
             s.k_full, s.v_full, &rows[1]);
  RunCpuStep(cw, c, ActMode::kHybrid, token, h.data(), pos, s.ring_kf,
             s.ring_vf, s.k_full, s.v_full, &rows[2]);

  std::printf("DUMP pos %u token %u\n", pos, token);
  std::printf("%-14s %-9s  %-9s  %-9s  %-9s\n", "stage", "vs-f32", "vs-q8_1",
              "vs-hybrid", "maxabs-f32");
  auto compare = [&](const char* name, const float* gpu, std::size_t n,
                     auto member) {
    const std::vector<float> r0 = member(rows[0]);
    const std::vector<float> r1 = member(rows[1]);
    const std::vector<float> r2 = member(rows[2]);
    const std::vector<float>* all[3] = {&r0, &r1, &r2};
    if (r0.size() < n) {
      std::printf("%-14s cpu row short (%zu of %zu)\n", name, r0.size(), n);
      return;
    }
    (void)PrintStageRow(name, gpu, n, all, 3);
  };
  compare("embedding", r.embedding, 2 * TH,
          [](const CpuRows& x) { return x.embedding; });
  compare("pre", r.pre, H, [](const CpuRows& x) { return x.pre; });
  for (std::uint32_t b = 0; b < r.blocks; ++b) {
    const std::uint32_t d = c.HeadDim(b);
    const std::size_t qw = static_cast<std::size_t>(c.num_heads) * d;
    const std::size_t at = static_cast<std::size_t>(b);
    char name[32];
    std::snprintf(name, sizeof(name), "b%u.x_in", b);
    compare(name, r.block_x_in + at * H, H,
            [at](const CpuRows& x) { return x.x_in[at]; });
    std::snprintf(name, sizeof(name), "b%u.n", b);
    compare(name, r.block_n + at * H, H,
            [at](const CpuRows& x) { return x.n[at]; });
    std::snprintf(name, sizeof(name), "b%u.q", b);
    compare(name, r.block_q + at * r.q_stride, qw,
            [at](const CpuRows& x) { return x.q[at]; });
    std::snprintf(name, sizeof(name), "b%u.att", b);
    compare(name, r.block_att + at * r.q_stride, qw,
            [at](const CpuRows& x) { return x.att[at]; });
    std::snprintf(name, sizeof(name), "b%u.o", b);
    compare(name, r.block_o + at * H, H,
            [at](const CpuRows& x) { return x.o[at]; });
    std::snprintf(name, sizeof(name), "b%u.o_norm", b);
    compare(name, r.block_o_norm + at * H, H,
            [at](const CpuRows& x) { return x.o_norm[at]; });
    std::snprintf(name, sizeof(name), "b%u.attn_out", b);
    compare(name, r.block_attn_out + at * H, H,
            [at](const CpuRows& x) { return x.attn_out[at]; });
    std::snprintf(name, sizeof(name), "b%u.m", b);
    compare(name, r.block_m + at * H, H,
            [at](const CpuRows& x) { return x.m[at]; });
    std::snprintf(name, sizeof(name), "b%u.ffn", b);
    compare(name, r.block_ffn + at * H, H,
            [at](const CpuRows& x) { return x.ffn[at]; });
    std::snprintf(name, sizeof(name), "b%u.x_out", b);
    compare(name, r.block_x_out + at * H, H,
            [at](const CpuRows& x) { return x.x_out[at]; });
  }
  compare("final_n", r.final_n, H, [](const CpuRows& x) { return x.final_n; });
  compare("logits", r.logits, mtp.LogitCount(),
          [](const CpuRows& x) { return x.logits; });
  compare("h_out", r.h_out, TH, [](const CpuRows& x) { return x.h_out; });
  mtp.SetTrace(false);
}

/// The step and a depth-3 chain at `pos`; numbers only, no check.
void RunBench(const Options& o, const gemma4::MtpConfig& c, gpu::MtpGpu& mtp,
              const void* d_embd, GgmlType embd_type,
              const std::vector<float>& factors, std::uint32_t pos) {
  const std::size_t TH = c.target_hidden_size;
  const std::uint32_t ring_rows = RingRows(c);
  Rng rng(0x42454E434800ULL + pos);
  SynthState s;
  FillState(rng, c, o.max_context, ring_rows, pos, factors, &s);
  StateViews views(s);
  DeviceBuffer<std::uint32_t> d_token(1);
  DeviceBuffer<std::uint32_t> d_next(1);
  DeviceBuffer<float> d_h(TH);
  if (!views.Upload(s) || !d_token.ok() || !d_next.ok() || !d_h.ok()) {
    G4_CHECK(false, "bench pos %u: device buffers", pos);
    return;
  }
  const gpu::MtpTargetView view =
      MakeView(views, ring_rows, o.max_context, c.sliding_window, d_embd,
               embd_type, static_cast<std::uint32_t>(TH));
  std::vector<float> h(TH);
  for (float& v : h) {
    v = rng.Normal();
  }
  std::vector<std::uint32_t> tok{1};
  if (!d_token.Upload(tok) || !d_h.Upload(h)) {
    G4_CHECK(false, "bench pos %u: input upload", pos);
    return;
  }
  std::string error;
  hipEvent_t begin = nullptr;
  hipEvent_t end = nullptr;
  if (hipEventCreate(&begin) != hipSuccess ||
      hipEventCreate(&end) != hipSuccess) {
    G4_CHECK(false, "bench pos %u: events", pos);
    return;
  }
  for (int i = 0; i < 3; ++i) {
    (void)mtp.Step(view, d_token.get(), d_h.get(), pos, d_next.get(), nullptr,
                   &error);
  }
  (void)hipStreamSynchronize(nullptr);
  const std::uint32_t steps = std::max<std::uint32_t>(o.bench_steps, 1);
  (void)hipEventRecord(begin, nullptr);
  for (std::uint32_t i = 0; i < steps; ++i) {
    if (!mtp.Step(view, d_token.get(), d_h.get(), pos, d_next.get(), nullptr,
                  &error)) {
      G4_CHECK(false, "bench pos %u: step: %s", pos, error.c_str());
      break;
    }
  }
  (void)hipEventRecord(end, nullptr);
  (void)hipStreamSynchronize(nullptr);
  float ms = 0.0F;
  (void)hipEventElapsedTime(&ms, begin, end);
  std::printf("bench pos %u: step %.3f ms (%u steps)\n", pos,
              static_cast<double>(ms) / steps, steps);
  std::int32_t chain_out[3] = {0, 0, 0};
  for (int i = 0; i < 2; ++i) {
    (void)mtp.Draft(view, 1, d_h.get(), pos, 3, chain_out, nullptr, &error);
  }
  (void)hipStreamSynchronize(nullptr);
  const int reps = 5;
  (void)hipEventRecord(begin, nullptr);
  for (int i = 0; i < reps; ++i) {
    if (!mtp.Draft(view, 1, d_h.get(), pos, 3, chain_out, nullptr, &error)) {
      G4_CHECK(false, "bench pos %u: draft: %s", pos, error.c_str());
      break;
    }
  }
  (void)hipEventRecord(end, nullptr);
  (void)hipStreamSynchronize(nullptr);
  (void)hipEventElapsedTime(&ms, begin, end);
  std::printf("bench pos %u: depth-3 chain %.3f ms (%.3f ms per step)\n", pos,
              static_cast<double>(ms) / reps,
              static_cast<double>(ms) / reps / 3.0);
  (void)hipEventDestroy(begin);
  (void)hipEventDestroy(end);
}

int ModelMain(const Options& o) {
  std::string error;
  const bool acceptance = !o.ref_dir.empty() || !o.prompts.empty();
  std::uint32_t max_pos = o.bench_pos;
  if (!acceptance) {
    for (const std::uint32_t p : o.positions) {
      max_pos = std::max(max_pos, p);
    }
  }
  if (!acceptance && (o.dump_stages || o.bench_pos != 0) &&
      (max_pos == 0 || max_pos > o.max_context)) {
    std::fprintf(stderr,
                 "gemma4_mtp_gpu_test: position %u outside "
                 "--max-context %u\n",
                 max_pos, o.max_context);
    return 1;
  }
  auto mtp = gpu::MtpGpu::Load(o.drafter, o.max_context, &error);
  if (!mtp) {
    std::fprintf(stderr, "gemma4_mtp_gpu_test: %s\n", error.c_str());
    return 1;
  }
  const gemma4::MtpConfig& c = mtp->config();
  std::printf(
      "drafter: blocks %u hidden %u target hidden %u heads %u "
      "window %u vocab %u, %.1f MB of weights\n",
      c.block_count, c.hidden_size, c.target_hidden_size, c.num_heads,
      c.sliding_window, c.vocab_size,
      static_cast<double>(mtp->WeightBytes()) / 1e6);
  if (c.num_heads != kHeads || c.key_length_swa != kSlidingDim ||
      c.key_length != kFullDim || c.head_count_kv.size() != c.block_count ||
      c.head_count_kv.front() != kSlidingHeads ||
      c.head_count_kv.back() != kFullHeads) {
    std::fprintf(stderr,
                 "gemma4_mtp_gpu_test: the drafter's geometry is not "
                 "the one this test builds\n");
    return 1;
  }

  // The CPU comparator binds the same file once more and decodes its rows.
  auto drafter_reader = core::GgufReader::OpenFile(
      o.drafter, &error, core::GgufReader::FileRole::kMetadata);
  if (!drafter_reader) {
    std::fprintf(stderr, "gemma4_mtp_gpu_test: %s\n", error.c_str());
    return 1;
  }
  const auto mconfig = gemma4::MtpConfig::FromGguf(*drafter_reader, &error);
  const auto mweights =
      mconfig ? gemma4::MtpWeights::Bind(*drafter_reader, *mconfig, &error)
              : std::nullopt;
  if (!mweights) {
    std::fprintf(stderr, "gemma4_mtp_gpu_test: %s\n", error.c_str());
    return 1;
  }
  const auto* fptr =
      static_cast<const float*>(mweights->rope_freqs.tensor.data);
  std::vector<float> factors(fptr, fptr + mweights->rope_freqs.tensor.cols);

  auto target_reader = core::GgufReader::OpenFile(
      o.target, &error, core::GgufReader::FileRole::kMetadata);
  if (!target_reader) {
    std::fprintf(stderr, "gemma4_mtp_gpu_test: %s\n", error.c_str());
    return 1;
  }
  const auto* embd_info = target_reader->FindTensor("token_embd.weight");
  if (embd_info == nullptr || embd_info->dimensions.size() < 2 ||
      embd_info->dimensions[0] != c.target_hidden_size) {
    std::fprintf(stderr,
                 "gemma4_mtp_gpu_test: the target file has no "
                 "token_embd.weight of width %u\n",
                 c.target_hidden_size);
    return 1;
  }
  gemma4::TensorRef target_embd;
  target_embd.data = embd_info->data;
  target_embd.type = embd_info->type;
  target_embd.cols = c.target_hidden_size;
  target_embd.rows = c.vocab_size;
  target_embd.name = embd_info->name;
  std::unique_ptr<DeviceBuffer<char>> d_embd;
  GgmlType embd_type = embd_info->type;
  if (!UploadEmbedding(*target_reader, c.target_hidden_size, &d_embd,
                       &embd_type, &error)) {
    std::fprintf(stderr, "gemma4_mtp_gpu_test: %s\n", error.c_str());
    return 1;
  }
  std::printf("target embedding: %s, %llu bytes\n",
              std::string(core::ToString(embd_type)).c_str(),
              static_cast<unsigned long long>(target_embd.SizeBytes()));

  if (acceptance) {
    if (o.ref_dir.empty() || o.prompts.empty()) {
      std::fprintf(stderr,
                   "gemma4_mtp_gpu_test: acceptance needs both --ref and "
                   "--prompts\n");
      return 1;
    }
    if (o.tokens < 2 || o.depth == 0 || o.depth > 16) {
      std::fprintf(stderr, "gemma4_mtp_gpu_test: bad --tokens or --depth\n");
      return 1;
    }
    const auto tconfig = gemma4::Config::FromGguf(*target_reader, &error);
    const auto tweights =
        tconfig ? gemma4::Weights::Bind(*target_reader, *tconfig, &error)
                : std::nullopt;
    if (!tweights) {
      std::fprintf(stderr, "gemma4_mtp_gpu_test: %s\n", error.c_str());
      return 1;
    }
    CpuWeights cw;
    if (!DecodeWeights(*mweights, target_embd, &cw)) {
      std::fprintf(stderr,
                   "gemma4_mtp_gpu_test: drafter weight decode failed\n");
      return 1;
    }
    std::printf(
        "CPU comparator: float target, hybrid drafter step; ring rows %u\n",
        RingRows(c));
    RunAcceptance(o, c, *tweights, *mtp, d_embd->get(), embd_type, factors, cw);
    return 0;
  }
  if (o.bench_pos != 0) {
    RunBench(o, c, *mtp, d_embd->get(), embd_type, factors, o.bench_pos);
    return 0;
  }
  if (o.dump_stages) {
    CpuWeights cw;
    if (!DecodeWeights(*mweights, target_embd, &cw)) {
      std::fprintf(stderr,
                   "gemma4_mtp_gpu_test: drafter weight decode failed\n");
      return 1;
    }
    for (const std::uint32_t pos : o.positions) {
      DumpStages(o, c, *mtp, d_embd->get(), embd_type, factors, cw, pos);
    }
    return 0;
  }
  std::fprintf(stderr,
               "gemma4_mtp_gpu_test: give --ref with --prompts, --bench-pos "
               "or --dump-stages\n");
  return 77;
}

/// No model. Miss flags: 0 is in the list, 1 is absent. A copy of the POD
/// at the switch stands in for SaveDraftMode / RestoreDraftMode.
int TestDraftMode() {
  auto run = [](const std::vector<std::uint8_t>& miss, gpu::DraftModeState in) {
    gpu::DraftModeObserve(&in, miss.data(),
                          static_cast<std::uint32_t>(miss.size()));
    return in;
  };
  const auto same = [](const gpu::DraftModeState& a,
                       const gpu::DraftModeState& b) {
    return a.count == b.count && a.mode == b.mode &&
           std::memcmp(a.window, b.window, gpu::kDraftMissWindow) == 0;
  };
  constexpr std::uint32_t kLimit = gpu::kDraftMissLimit;
  constexpr std::uint32_t kReturn = gpu::kDraftMissReturn;
  constexpr std::uint32_t kWindow = gpu::kDraftMissWindow;
  static_assert(kReturn < kLimit && kLimit < kWindow);
  gpu::DraftModeState state{};
  std::vector<std::uint8_t> prefix(kWindow - kLimit + 1, 0);
  prefix.insert(prefix.end(), kLimit - 1, 1);
  state = run(prefix, state);
  const bool below = state.mode == gpu::kDraftModeList &&
                     gpu::DraftModeMisses(state) == kLimit - 1;
  std::printf("DRAFT-MODE %u misses in 64: %s\n", kLimit - 1,
              below ? "list" : "FULL");
  const std::uint8_t miss = 1;
  gpu::DraftModeObserve(&state, &miss, 1);
  const bool reached = state.mode == gpu::kDraftModeFull &&
                       gpu::DraftModeMisses(state) == kLimit;
  std::printf("DRAFT-MODE one more: %s\n", reached ? "full" : "LIST");
  // The misses are the window's last tokens; they leave it one by one once it
  // is full of hits, and the list returns with kReturn of them left.
  const gpu::DraftModeState saved = state;
  const std::vector<std::uint8_t> hits(kWindow - kReturn - 1, 0);
  state = run(hits, state);
  const bool still = state.mode == gpu::kDraftModeFull &&
                     gpu::DraftModeMisses(state) == kReturn + 1;
  std::printf("DRAFT-MODE %u left: %s\n", kReturn + 1, still ? "full" : "LIST");
  const std::uint8_t hit = 0;
  gpu::DraftModeObserve(&state, &hit, 1);
  const bool back = state.mode == gpu::kDraftModeList &&
                    gpu::DraftModeMisses(state) == kReturn;
  std::printf("DRAFT-MODE %u left: %s\n", kReturn, back ? "list" : "FULL");
  gpu::DraftModeState restored = saved;
  restored = run(hits, restored);
  const bool mid = restored.mode == gpu::kDraftModeFull;
  gpu::DraftModeObserve(&restored, &hit, 1);
  const bool round = mid && same(restored, state);
  std::printf("DRAFT-MODE save/restore: %s\n", round ? "same" : "DIFFER");
  // Misses that age out of the window never reach the full head, and as many
  // new ones still do not.
  gpu::DraftModeState aged{};
  std::vector<std::uint8_t> early(kLimit - 1, 1);
  early.insert(early.end(), kWindow, 0);
  early.insert(early.end(), kLimit - 1, 1);
  aged = run(early, aged);
  const bool stayed = aged.mode == gpu::kDraftModeList &&
                      gpu::DraftModeMisses(aged) == kLimit - 1;
  std::printf("DRAFT-MODE aged misses: %s\n", stayed ? "list" : "FULL");
  // Before the window is full a few hits do not bring the list back.
  gpu::DraftModeState young{};
  young = run(std::vector<std::uint8_t>(kLimit, 1), young);
  young = run(std::vector<std::uint8_t>(kWindow - kLimit - 1, 0), young);
  const bool waits = young.mode == gpu::kDraftModeFull;
  std::printf("DRAFT-MODE young window: %s\n", waits ? "full" : "LIST");
  gpu::DraftModeReset(&aged);
  const bool cleared = aged.mode == gpu::kDraftModeList && aged.count == 0 &&
                       gpu::DraftModeMisses(aged) == 0;
  const bool ok =
      below && reached && still && back && round && stayed && waits && cleared;
  std::printf("DRAFT-MODE %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

/// Window 1024. The expected lower bound is written here, not taken from
/// DrafterSlidingLo. Key count is pos - lo, which must be min(pos, window-1).
int TestDrafterWindow() {
  constexpr std::uint32_t kWindow = 1024;
  constexpr std::uint32_t kPos[] = {0, 1, 1022, 1023, 1024, 1025, 2047, 32768};
  bool ok = true;
  for (const std::uint32_t pos : kPos) {
    const std::uint32_t lo = gemma4::DrafterSlidingLo(pos, kWindow);
    const std::uint32_t expect = pos + 1 > kWindow ? pos + 1 - kWindow : 0;
    const std::uint32_t keys = pos - lo;
    const std::uint32_t keys_expect = std::min(pos, kWindow - 1);
    std::printf("WINDOW pos=%u lo=%u expect=%u\n", pos, lo, expect);
    if (lo != expect || keys != keys_expect) {
      ok = false;
    }
  }
  return ok ? 0 : 1;
}

int Usage() {
  std::fprintf(stderr,
               "usage: gemma4_mtp_gpu_test\n"
               "       gemma4_mtp_gpu_test --rows-check DRAFTER\n"
               "       gemma4_mtp_gpu_test --model TARGET DRAFTER --ref DIR "
               "--prompts NAMES\n"
               "                            [--tokens N] [--depth D]"
               " [--max-context N]\n"
               "       gemma4_mtp_gpu_test --model TARGET DRAFTER "
               "[--positions \"P...\"]"
               " [--seed S]\n"
               "                            [--max-context N]"
               " [--dump-stages]\n"
               "       gemma4_mtp_gpu_test --model TARGET DRAFTER "
               "--bench-pos P"
               " [--bench-steps N] [--seed S]\n"
               "                            [--max-context N]\n");
  return 77;
}

/// EmbeddingScale is the float square root of the width, bit for bit
/// (2816 -> 53.065998, not the bfloat16 53.0 the checkpoint's code rounds
/// to; see config.hpp for the measurements behind that choice).
int TestEmbeddingScale() {
  constexpr std::uint32_t kHidden[] = {2816, 5376, 3840, 2560, 256};
  bool ok = true;
  for (const std::uint32_t h : kHidden) {
    const float got = gemma4::EmbeddingScale(h);
    const float expect = std::sqrt(static_cast<float>(h));
    std::printf("EMBED hidden=%u scale=%.6f expect=%.6f\n", h,
                static_cast<double>(got), static_cast<double>(expect));
    ok = ok && std::memcmp(&got, &expect, sizeof(got)) == 0;
  }
  const float g4 = gemma4::EmbeddingScale(2816);
  ok = ok && g4 > 53.0659F && g4 < 53.0661F;
  std::printf("EMBED %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (TestDrafterWindow() != 0 || TestEmbeddingScale() != 0 ||
      TestDraftMode() != 0) {
    return 1;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  if (argc == 1) {
    TestQNormRope();
    TestMapIds();
    TestArgmax();
    TestHeadRows();
    std::printf("RESULT %s checks=%d failures=%d\n",
                g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
  }
  if (argc == 3 && std::strcmp(argv[1], "--rows-check") == 0) {
    const int rc = RowsCheck(argv[2]);
    std::printf("RESULT %s checks=%d failures=%d\n",
                g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return rc != 0 || g_failures != 0 ? 1 : 0;
  }
  Options o;
  bool have_model = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "gemma4_mtp_gpu_test: %s needs a value\n", name);
        std::exit(1);
      }
      return argv[++i];
    };
    if (arg == "--model") {
      have_model = true;
      if (i + 2 >= argc) {
        return Usage();
      }
      o.target = argv[++i];
      o.drafter = argv[++i];
    } else if (arg == "--positions") {
      if (!ParsePositions(value("--positions"), &o.positions)) {
        std::fprintf(stderr, "gemma4_mtp_gpu_test: bad --positions\n");
        return 1;
      }
    } else if (arg == "--ref") {
      o.ref_dir = value("--ref");
    } else if (arg == "--prompts") {
      std::string list = value("--prompts");
      std::size_t start = 0;
      while (start < list.size()) {
        const std::size_t comma = list.find(',', start);
        const std::size_t stop =
            comma == std::string::npos ? list.size() : comma;
        if (stop > start) {
          o.prompts.push_back(list.substr(start, stop - start));
        }
        start = stop + 1;
      }
    } else if (arg == "--tokens") {
      o.tokens = static_cast<std::uint32_t>(
          std::strtoul(value("--tokens"), nullptr, 10));
    } else if (arg == "--depth") {
      o.depth = static_cast<std::uint32_t>(
          std::strtoul(value("--depth"), nullptr, 10));
    } else if (arg == "--seed") {
      o.seed = std::strtoull(value("--seed"), nullptr, 10);
    } else if (arg == "--max-context") {
      o.max_context = static_cast<std::uint32_t>(
          std::strtoul(value("--max-context"), nullptr, 10));
    } else if (arg == "--bench-pos") {
      o.bench_pos = static_cast<std::uint32_t>(
          std::strtoul(value("--bench-pos"), nullptr, 10));
    } else if (arg == "--bench-steps") {
      o.bench_steps = static_cast<std::uint32_t>(
          std::strtoul(value("--bench-steps"), nullptr, 10));
    } else if (arg == "--dump-stages") {
      o.dump_stages = true;
    } else {
      std::fprintf(stderr, "gemma4_mtp_gpu_test: unknown argument %s\n",
                   arg.c_str());
      return Usage();
    }
  }
  if (!have_model) {
    return Usage();
  }
  const int rc = ModelMain(o);
  std::printf("RESULT %s checks=%d failures=%d\n",
              g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
  return rc != 0 || g_failures != 0 ? 1 : 0;
}
