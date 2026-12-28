// Fused tails of the gemma4 decode block on synthetic data (no model file).
//
// gemma4_ops_test (label gemma4_unit):
//  * Bit identity. Sixteen rows of the model width 2816 are filled from a
//    fixed seed with a wide dynamic range, and one row carries one huge
//    value in each of the two block inputs. Every row runs through the
//    unfused sequence -- the shared RMS norm, the shared residual add, the
//    router input and the shared add-and-scale, in the order the decode
//    block runs them -- and through Gemma4AttnTail / Gemma4FfnTail, once
//    with every traced output and once with the optional outputs null. Each
//    output of the fused form is compared with the unfused one by memcmp,
//    so equality is required bit for bit, not within a tolerance.
//  * Cost. 10,000 launches of each form on one row, timed with HIP events,
//    printed as microseconds per block tail (attention tail and feed-forward
//    tail, unfused against fused).
//  * Prompt chunks. 1 to 2,048 rows through the two rows launches and
//    through the nine launches they replace in the prompt pass, compared bit
//    for bit, with the time of both at 2,048 rows.
//
// Exit 0 = all checks passed, 1 = a check failed, 77 = no GPU.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/gemma4/hip/gemma4_ops.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "tests/testing/guarded_alloc.hpp"
#include "tests/testing/step_set.hpp"

namespace {

namespace gpu = superroc::models::gemma4::gpu;
namespace hipops = superroc::hip;

constexpr std::size_t kDim = 2816;
constexpr float kEps = 1e-6F;
constexpr int kRows = 16;
constexpr int kTimedLaunches = 10000;

int g_failures = 0;
int g_checks = 0;

void Check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

bool HipOk(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::printf("FAIL hip %s: %s\n", what, hipGetErrorString(e));
    ++g_failures;
    return false;
  }
  return true;
}

template<typename T>
class DeviceBuffer {
public:
  explicit DeviceBuffer(std::size_t count)
      : ptr_(superroc::test::GuardedAlloc(std::max<std::size_t>(count, 1) *
                                          sizeof(T))),
        count_(count) {
    if (ptr_ == nullptr) {
      Check(false, "device buffer");
    }
  }
  ~DeviceBuffer() { Free(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(other.ptr_), count_(other.count_) {
    other.ptr_ = nullptr;
    other.count_ = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Free();
      ptr_ = other.ptr_;
      count_ = other.count_;
      other.ptr_ = nullptr;
      other.count_ = 0;
    }
    return *this;
  }
  [[nodiscard]] T* get() const { return static_cast<T*>(ptr_); }
  [[nodiscard]] bool valid() const { return ptr_ != nullptr; }
  bool Upload(const std::vector<T>& h) {
    return HipOk(
        hipMemcpy(ptr_, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
        "upload");
  }
  bool Download(std::vector<T>& h) {
    h.resize(count_);
    return HipOk(
        hipMemcpy(h.data(), ptr_, count_ * sizeof(T), hipMemcpyDeviceToHost),
        "download");
  }

private:
  void Free() {
    if (ptr_ != nullptr && !superroc::test::GuardedFree(ptr_)) {
      Check(false, "a kernel wrote outside a buffer of " +
                       std::to_string(count_ * sizeof(T)) + " bytes");
    }
  }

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

private:
  std::uint64_t s_;
};

/// Normals whose magnitude spans 2^-12 .. 2^12, so a row's square sum mixes
/// values that would lose the small ones against the large ones under any
/// other reduction order.
std::vector<float> WideRow(Rng& rng) {
  std::vector<float> v(kDim);
  for (auto& e : v) {
    const double exponent = 12.0 * (2.0 * rng.Uniform() - 1.0);
    e = static_cast<float>(static_cast<double>(rng.Normal()) *
                           std::exp2(exponent));
  }
  return v;
}

/// Norm weights around one, like the block's norm weights.
std::vector<float> NearOne(Rng& rng) {
  std::vector<float> v(kDim);
  for (auto& e : v) {
    e = 1.0F + 0.25F * rng.Normal();
  }
  return v;
}

struct Row {
  std::vector<float> o;
  std::vector<float> x;
  std::vector<float> w_post_attn;
  std::vector<float> w_ffn_norm;
  std::vector<float> w_router;
  std::vector<float> w_pre_ffw2;
  std::vector<float> w_post_ffw2;
  std::vector<float> w_post_ffw;
  std::vector<float> layer_scale;
};

Row MakeRow(std::uint64_t seed, bool huge) {
  Rng rng(seed);
  Row r;
  r.o = WideRow(rng);
  r.x = WideRow(rng);
  r.w_post_attn = NearOne(rng);
  r.w_ffn_norm = NearOne(rng);
  r.w_router = NearOne(rng);
  r.w_pre_ffw2 = NearOne(rng);
  r.w_post_ffw2 = NearOne(rng);
  r.w_post_ffw = NearOne(rng);
  r.layer_scale = {static_cast<float>(0.5 * (1.0 + 0.25 * rng.Normal()))};
  if (huge) {
    // One value that dominates the square sum of its input, in each of the
    // two block inputs.
    r.o[3] = 3.0e4F;
    r.x[7] = -2.0e4F;
  }
  return r;
}

void CheckSameBits(const std::string& what, const std::vector<float>& ref,
                   const std::vector<float>& got) {
  const bool same =
      ref.size() == got.size() &&
      std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
  if (!same && ref.size() == got.size()) {
    for (std::size_t i = 0; i < ref.size(); ++i) {
      if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
        std::printf("  %s: first difference at %zu: %.9g vs %.9g\n",
                    what.c_str(), i, static_cast<double>(ref[i]),
                    static_cast<double>(got[i]));
        break;
      }
    }
  }
  Check(same, what);
}

/// One row's worth of device buffers: the block inputs, the norm weights and
/// the unfused (unfused_) and fused outputs.
struct Buffers {
  DeviceBuffer<float> o{kDim};
  DeviceBuffer<float> x{kDim};
  DeviceBuffer<float> w_post_attn{kDim};
  DeviceBuffer<float> w_ffn_norm{kDim};
  DeviceBuffer<float> w_router{kDim};
  DeviceBuffer<float> w_pre_ffw2{kDim};
  DeviceBuffer<float> w_post_ffw2{kDim};
  DeviceBuffer<float> w_post_ffw{kDim};
  DeviceBuffer<float> layer_scale{1};
  DeviceBuffer<float> attn_post_norm{kDim};
  DeviceBuffer<float> attn_out{kDim};
  DeviceBuffer<float> m{kDim};
  DeviceBuffer<float> router_in{kDim};
  DeviceBuffer<float> moe_in{kDim};
  DeviceBuffer<float> ffn_moe{kDim};
  DeviceBuffer<float> combined{kDim};
  DeviceBuffer<float> post_norm{kDim};
  DeviceBuffer<float> x_out{kDim};
  DeviceBuffer<float> fused_attn_post_norm{kDim};
  DeviceBuffer<float> fused_attn_out{kDim};
  DeviceBuffer<float> fused_m{kDim};
  DeviceBuffer<float> fused_router_in{kDim};
  DeviceBuffer<float> fused_moe_in{kDim};
  DeviceBuffer<float> fused_ffn_moe{kDim};
  DeviceBuffer<float> fused_combined{kDim};
  DeviceBuffer<float> fused_post_norm{kDim};
  DeviceBuffer<float> fused_x_out{kDim};

  [[nodiscard]] bool valid() const {
    return o.valid() && x.valid() && w_post_attn.valid() &&
           w_ffn_norm.valid() && w_router.valid() && w_pre_ffw2.valid() &&
           w_post_ffw2.valid() && w_post_ffw.valid() && layer_scale.valid() &&
           attn_post_norm.valid() && attn_out.valid() && m.valid() &&
           router_in.valid() && moe_in.valid() && ffn_moe.valid() &&
           combined.valid() && post_norm.valid() && x_out.valid() &&
           fused_attn_post_norm.valid() && fused_attn_out.valid() &&
           fused_m.valid() && fused_router_in.valid() && fused_moe_in.valid() &&
           fused_ffn_moe.valid() && fused_combined.valid() &&
           fused_post_norm.valid() && fused_x_out.valid();
  }
};

/// The block's attention tail, unfused: the sequence the reference engine
/// runs between the output projection and the feed-forward branch.
void UnfusedAttnTail(Buffers& b) {
  hipops::LaunchRMSNorm(b.o.get(), b.w_post_attn.get(), b.attn_post_norm.get(),
                        kDim, kEps, nullptr);
  hipops::LaunchResidualAdd(b.attn_post_norm.get(), b.x.get(), b.attn_out.get(),
                            kDim, nullptr);
  hipops::LaunchRMSNorm(b.attn_out.get(), b.w_ffn_norm.get(), b.m.get(), kDim,
                        kEps, nullptr);
  const float router_s = 1.0F / std::sqrt(static_cast<float>(kDim));
  (void)gpu::Gemma4RouterInput(b.attn_out.get(), b.w_router.get(), router_s,
                               kEps, kDim, 1, b.router_in.get(), nullptr);
  hipops::LaunchRMSNorm(b.attn_out.get(), b.w_pre_ffw2.get(), b.moe_in.get(),
                        kDim, kEps, nullptr);
}

/// The block's feed-forward tail, unfused.
void UnfusedFfnTail(Buffers& b) {
  hipops::LaunchRMSNorm(b.moe_in.get(), b.w_post_ffw2.get(), b.ffn_moe.get(),
                        kDim, kEps, nullptr);
  hipops::LaunchResidualAdd(b.m.get(), b.ffn_moe.get(), b.combined.get(), kDim,
                            nullptr);
  hipops::LaunchRMSNorm(b.combined.get(), b.w_post_ffw.get(), b.post_norm.get(),
                        kDim, kEps, nullptr);
  (void)gpu::Gemma4AddScale(b.post_norm.get(), b.attn_out.get(),
                            b.layer_scale.get(), kDim, b.x_out.get(), nullptr);
}

bool UploadRow(const Row& r, Buffers& b) {
  return b.o.Upload(r.o) && b.x.Upload(r.x) &&
         b.w_post_attn.Upload(r.w_post_attn) &&
         b.w_ffn_norm.Upload(r.w_ffn_norm) && b.w_router.Upload(r.w_router) &&
         b.w_pre_ffw2.Upload(r.w_pre_ffw2) &&
         b.w_post_ffw2.Upload(r.w_post_ffw2) &&
         b.w_post_ffw.Upload(r.w_post_ffw) &&
         b.layer_scale.Upload(r.layer_scale);
}

bool DownloadRefs(Buffers& b, std::vector<float>& attn_post_norm,
                  std::vector<float>& attn_out, std::vector<float>& m,
                  std::vector<float>& router_in, std::vector<float>& moe_in,
                  std::vector<float>& ffn_moe, std::vector<float>& combined,
                  std::vector<float>& post_norm, std::vector<float>& x_out) {
  return b.attn_post_norm.Download(attn_post_norm) &&
         b.attn_out.Download(attn_out) && b.m.Download(m) &&
         b.router_in.Download(router_in) && b.moe_in.Download(moe_in) &&
         b.ffn_moe.Download(ffn_moe) && b.combined.Download(combined) &&
         b.post_norm.Download(post_norm) && b.x_out.Download(x_out);
}

void TestBitIdentity() {
  Buffers b;
  if (!b.valid()) {
    Check(false, "device buffers");
    return;
  }
  const float router_s = 1.0F / std::sqrt(static_cast<float>(kDim));
  for (int row = 0; row < kRows; ++row) {
    const Row r =
        MakeRow(9000 + static_cast<std::uint64_t>(row) * 17, row == kRows - 1);
    if (!UploadRow(r, b)) {
      return;
    }

    UnfusedAttnTail(b);
    UnfusedFfnTail(b);
    if (!HipOk(hipDeviceSynchronize(), "unfused sequence")) {
      return;
    }

    std::vector<float> ref_attn_post_norm;
    std::vector<float> ref_attn_out;
    std::vector<float> ref_m;
    std::vector<float> ref_router_in;
    std::vector<float> ref_moe_in;
    std::vector<float> ref_ffn_moe;
    std::vector<float> ref_combined;
    std::vector<float> ref_post_norm;
    std::vector<float> ref_x_out;
    if (!DownloadRefs(b, ref_attn_post_norm, ref_attn_out, ref_m, ref_router_in,
                      ref_moe_in, ref_ffn_moe, ref_combined, ref_post_norm,
                      ref_x_out)) {
      return;
    }

    // Fused, every traced output written.
    Check(gpu::Gemma4AttnTail(
              b.o.get(), b.x.get(), b.w_post_attn.get(), b.w_ffn_norm.get(),
              b.w_router.get(), router_s, b.w_pre_ffw2.get(), kEps, kDim,
              b.fused_attn_post_norm.get(), b.fused_attn_out.get(),
              b.fused_m.get(), b.fused_router_in.get(), b.fused_moe_in.get(),
              nullptr) == gpu::Gemma4Status::kOk,
          "attn tail launches");
    // The feed-forward tail reads the fused residual and the fused first
    // norm, which is what the wiring does.
    Check(gpu::Gemma4FfnTail(
              b.fused_moe_in.get(), b.fused_m.get(), b.fused_attn_out.get(),
              b.w_post_ffw2.get(), b.w_post_ffw.get(), b.layer_scale.get(),
              kEps, kDim, b.fused_ffn_moe.get(), b.fused_combined.get(),
              b.fused_post_norm.get(), b.fused_x_out.get(),
              nullptr) == gpu::Gemma4Status::kOk,
          "feed-forward tail launches");
    if (!HipOk(hipDeviceSynchronize(), "fused sequence")) {
      return;
    }

    std::vector<float> got;
    b.fused_attn_post_norm.Download(got);
    CheckSameBits("row " + std::to_string(row) + " attn_post_norm",
                  ref_attn_post_norm, got);
    b.fused_attn_out.Download(got);
    CheckSameBits("row " + std::to_string(row) + " attn_out", ref_attn_out,
                  got);
    b.fused_m.Download(got);
    CheckSameBits("row " + std::to_string(row) + " ffn_norm_1", ref_m, got);
    b.fused_router_in.Download(got);
    CheckSameBits("row " + std::to_string(row) + " router_in", ref_router_in,
                  got);
    b.fused_moe_in.Download(got);
    CheckSameBits("row " + std::to_string(row) + " ffn_norm_2", ref_moe_in,
                  got);
    b.fused_ffn_moe.Download(got);
    CheckSameBits("row " + std::to_string(row) + " ffn_moe", ref_ffn_moe, got);
    b.fused_combined.Download(got);
    CheckSameBits("row " + std::to_string(row) + " ffn_moe_combined",
                  ref_combined, got);
    b.fused_post_norm.Download(got);
    CheckSameBits("row " + std::to_string(row) + " ffn_post_norm",
                  ref_post_norm, got);
    b.fused_x_out.Download(got);
    CheckSameBits("row " + std::to_string(row) + " l_out", ref_x_out, got);

    // Fused again with the optional trace outputs null: the required outputs
    // must not move.
    Check(gpu::Gemma4AttnTail(b.o.get(), b.x.get(), b.w_post_attn.get(),
                              b.w_ffn_norm.get(), b.w_router.get(), router_s,
                              b.w_pre_ffw2.get(), kEps, kDim, nullptr,
                              b.fused_attn_out.get(), b.fused_m.get(),
                              b.fused_router_in.get(), b.fused_moe_in.get(),
                              nullptr) == gpu::Gemma4Status::kOk,
          "attn tail launches without the trace output");
    Check(gpu::Gemma4FfnTail(
              b.fused_moe_in.get(), b.fused_m.get(), b.fused_attn_out.get(),
              b.w_post_ffw2.get(), b.w_post_ffw.get(), b.layer_scale.get(),
              kEps, kDim, nullptr, nullptr, nullptr, b.fused_x_out.get(),
              nullptr) == gpu::Gemma4Status::kOk,
          "feed-forward tail launches without the trace outputs");
    if (!HipOk(hipDeviceSynchronize(), "fused sequence without traces")) {
      return;
    }
    b.fused_attn_out.Download(got);
    CheckSameBits("row " + std::to_string(row) + " attn_out without trace",
                  ref_attn_out, got);
    b.fused_m.Download(got);
    CheckSameBits("row " + std::to_string(row) + " ffn_norm_1 without trace",
                  ref_m, got);
    b.fused_router_in.Download(got);
    CheckSameBits("row " + std::to_string(row) + " router_in without trace",
                  ref_router_in, got);
    b.fused_moe_in.Download(got);
    CheckSameBits("row " + std::to_string(row) + " ffn_norm_2 without trace",
                  ref_moe_in, got);
    b.fused_x_out.Download(got);
    CheckSameBits("row " + std::to_string(row) + " l_out without trace",
                  ref_x_out, got);
  }
}

double TimeUs(const std::function<void()>& fn, int iters) {
  hipEvent_t a = nullptr;
  hipEvent_t b = nullptr;
  (void)hipEventCreate(&a);
  (void)hipEventCreate(&b);
  for (int i = 0; i < 100; ++i) {
    fn();
  }
  (void)hipEventRecord(a, nullptr);
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  (void)hipEventRecord(b, nullptr);
  (void)hipEventSynchronize(b);
  float ms = 0.0F;
  (void)hipEventElapsedTime(&ms, a, b);
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  return static_cast<double>(ms) * 1000.0 / iters;
}

void TestCost() {
  Buffers b;
  if (!b.valid()) {
    Check(false, "device buffers");
    return;
  }
  const float router_s = 1.0F / std::sqrt(static_cast<float>(kDim));
  const Row r = MakeRow(77, false);
  if (!UploadRow(r, b)) {
    return;
  }
  UnfusedAttnTail(b);
  UnfusedFfnTail(b);
  if (!HipOk(hipDeviceSynchronize(), "cost inputs")) {
    return;
  }

  const double attn_unfused =
      TimeUs([&] { UnfusedAttnTail(b); }, kTimedLaunches);
  const double attn_fused = TimeUs(
      [&] {
        (void)gpu::Gemma4AttnTail(
            b.o.get(), b.x.get(), b.w_post_attn.get(), b.w_ffn_norm.get(),
            b.w_router.get(), router_s, b.w_pre_ffw2.get(), kEps, kDim, nullptr,
            b.fused_attn_out.get(), b.fused_m.get(), b.fused_router_in.get(),
            b.fused_moe_in.get(), nullptr);
      },
      kTimedLaunches);
  const double ffn_unfused = TimeUs([&] { UnfusedFfnTail(b); }, kTimedLaunches);
  const double ffn_fused = TimeUs(
      [&] {
        (void)gpu::Gemma4FfnTail(
            b.moe_in.get(), b.m.get(), b.attn_out.get(), b.w_post_ffw2.get(),
            b.w_post_ffw.get(), b.layer_scale.get(), kEps, kDim, nullptr,
            nullptr, nullptr, b.fused_x_out.get(), nullptr);
      },
      kTimedLaunches);
  if (!HipOk(hipDeviceSynchronize(), "cost runs")) {
    return;
  }
  std::printf(
      "attn tail: %.3f us unfused (5 launches), %.3f us fused (1 launch)\n",
      attn_unfused, attn_fused);
  std::printf(
      "ffn tail:  %.3f us unfused (4 launches), %.3f us fused (1 launch)\n",
      ffn_unfused, ffn_fused);
  std::printf("each figure: %d launches on one row of %zu, HIP events\n",
              kTimedLaunches, kDim);
}

/// The areas around a test buffer must notice one changed byte on either side.
void TestGuards() {
  for (const bool behind : {false, true}) {
    auto* const p =
        static_cast<std::uint8_t*>(superroc::test::GuardedAlloc(100));
    Check(p != nullptr && hipMemset(p, 1, 100) == hipSuccess, "guard buffer");
    if (p == nullptr) {
      return;
    }
    Check(hipMemset(behind ? p + 100 : p - 1, 1, 1) == hipSuccess,
          "guard write");
    Check(!superroc::test::GuardedFree(p),
          behind ? "a write behind the buffer is found"
                 : "a write in front of the buffer is found");
  }
}

/// The tails of a whole prompt chunk: two launches against the launches they
/// replace, bit for bit, and what both take.
void TestPromptTails(std::uint32_t rows, bool timed) {
  const std::size_t n = static_cast<std::size_t>(rows) * kDim;
  const Row weights = MakeRow(500 + rows, false);
  std::vector<float> o(n);
  std::vector<float> x(n);
  std::vector<float> moe(n);
  std::vector<float> dense(n);
  for (std::uint32_t r = 0; r < rows; ++r) {
    // 64 different rows in turn, each at its own scale.
    const Row row = MakeRow(700 + r % 64, false);
    const float s = 1.0F + 0.001F * static_cast<float>(r);
    for (std::size_t i = 0; i < kDim; ++i) {
      const std::size_t at = static_cast<std::size_t>(r) * kDim + i;
      o[at] = row.o[i] * s;
      x[at] = row.x[i];
      moe[at] = row.o[kDim - 1 - i] * 0.25F;
      dense[at] = row.x[kDim - 1 - i] * s;
    }
  }
  Buffers w;
  DeviceBuffer<float> d_o(n);
  DeviceBuffer<float> d_x(n);
  DeviceBuffer<float> d_moe(n);
  DeviceBuffer<float> d_dense(n);
  if (!w.valid() || !UploadRow(weights, w) || !d_o.Upload(o) ||
      !d_x.Upload(x) || !d_moe.Upload(moe) || !d_dense.Upload(dense)) {
    Check(false, "prompt tail buffers");
    return;
  }
  struct Out {
    explicit Out(std::size_t count)
        : attn(count),
          m(count),
          router(count),
          moe_in(count),
          x(count),
          t1(count),
          t2(count),
          t3(count) {}
    DeviceBuffer<float> attn, m, router, moe_in, x, t1, t2, t3;
  };
  Out ref(n);
  Out got(n);
  const float router_s = 1.0F / std::sqrt(static_cast<float>(kDim));
  const auto separate = [&] {
    hipops::LaunchBatchedRMSNorm(d_o.get(), w.w_post_attn.get(), ref.t1.get(),
                                 nullptr, rows, kDim, kEps, nullptr);
    hipops::LaunchBatchedResidualAdd(ref.t1.get(), d_x.get(), ref.attn.get(),
                                     rows, kDim, nullptr);
    hipops::LaunchBatchedRMSNorm(ref.attn.get(), w.w_ffn_norm.get(),
                                 ref.m.get(), nullptr, rows, kDim, kEps,
                                 nullptr);
    (void)gpu::Gemma4RouterInput(ref.attn.get(), w.w_router.get(), router_s,
                                 kEps, kDim, rows, ref.router.get(), nullptr);
    hipops::LaunchBatchedRMSNorm(ref.attn.get(), w.w_pre_ffw2.get(),
                                 ref.moe_in.get(), nullptr, rows, kDim, kEps,
                                 nullptr);
    hipops::LaunchBatchedRMSNorm(d_moe.get(), w.w_post_ffw2.get(), ref.t1.get(),
                                 nullptr, rows, kDim, kEps, nullptr);
    hipops::LaunchBatchedResidualAdd(d_dense.get(), ref.t1.get(), ref.t2.get(),
                                     rows, kDim, nullptr);
    hipops::LaunchBatchedRMSNorm(ref.t2.get(), w.w_post_ffw.get(), ref.t3.get(),
                                 nullptr, rows, kDim, kEps, nullptr);
    (void)gpu::Gemma4AddScale(ref.t3.get(), ref.attn.get(), w.layer_scale.get(),
                              n, ref.x.get(), nullptr);
  };
  const auto fused = [&] {
    (void)gpu::Gemma4AttnTailRows(d_o.get(), d_x.get(), w.w_post_attn.get(),
                                  w.w_ffn_norm.get(), w.w_router.get(),
                                  router_s, w.w_pre_ffw2.get(), kEps, kDim,
                                  rows, nullptr, got.attn.get(), got.m.get(),
                                  got.router.get(), got.moe_in.get(), nullptr);
    (void)gpu::Gemma4FfnTailRows(d_moe.get(), d_dense.get(), got.attn.get(),
                                 w.w_post_ffw2.get(), w.w_post_ffw.get(),
                                 w.layer_scale.get(), kEps, kDim, rows, nullptr,
                                 nullptr, nullptr, got.x.get(), nullptr);
  };
  separate();
  fused();
  if (!HipOk(hipDeviceSynchronize(), "prompt tails")) {
    return;
  }
  const std::string tag = "prompt tails rows=" + std::to_string(rows) + " ";
  std::vector<float> a;
  std::vector<float> b;
  const auto same = [&](DeviceBuffer<float>& r, DeviceBuffer<float>& g,
                        const char* what) {
    if (!r.Download(a) || !g.Download(b)) {
      Check(false, tag + what + " download");
      return;
    }
    const auto live = std::count_if(a.begin(), a.end(), [](float v) {
      return std::isfinite(v) && v != 0.0F;
    });
    Check(static_cast<std::size_t>(live) * 10 > n * 9,
          tag + what + " has finite, nonzero values");
    CheckSameBits(tag + what, a, b);
  };
  same(ref.attn, got.attn, "after attention");
  same(ref.m, got.m, "dense input");
  same(ref.router, got.router, "router input");
  same(ref.moe_in, got.moe_in, "expert input");
  same(ref.x, got.x, "layer output");
  if (timed) {
    const double us9 = TimeUs(separate, 200);
    const double us2 = TimeUs(fused, 200);
    std::printf(
        "prompt tails of %u rows: %.1f us in nine launches, %.1f us in two\n",
        rows, us9, us2);
  }
}

/// Grouped q/k/v verify against three separate verify_m_xq launches.
/// Activations are random floats; both sides quantise them to Q8_1 with the
/// same per-32 recipe, then the grouped launch's y is compared byte for byte.
/// Weights are the real projection shapes (sliding q 4096, k/v 2048; full q
/// 8192, k 1024; every matrix is 2816 wide). N runs from 2 to 16.
void TestQkvGroup() {
  const int before = g_failures;
  constexpr int kK = 2816;
  constexpr int kQtype = SUPERROC_FP4_Q4_0_ROCMFP4;
  const std::size_t rb = superroc_fp4_row_bytes(kQtype, kK);
  Check(rb == static_cast<std::size_t>(kK / 32) * 18, "fp4 row bytes");
  if (superroc_fp4_verify_m_reserve(16 * kK) != SUPERROC_FP4_OK) {
    Check(false, "verify reserve");
    return;
  }
  const auto refused = gpu::Gemma4Status::kBadArgument;
  Check(gpu::Gemma4QkvVerifyGroup(kQtype, nullptr, 3, nullptr, nullptr, nullptr,
                                  kK, 4, nullptr) == refused,
        "qkv group refuses null arguments");
  Check(gpu::Gemma4QkvVerifyGroup(kQtype, nullptr, 3, nullptr, nullptr, nullptr,
                                  kK, 1, nullptr) == refused,
        "qkv group refuses m outside 2..16");

  struct Shape {
    const char* name;
    int nq;
    int nk;
    int nv;
  };
  const Shape shapes[] = {
      {"sliding", 4096, 2048, 2048},
      {"full", 8192, 1024, 0},
  };
  Rng rng(0x514B5601ULL);
  for (const Shape& shape : shapes) {
    const int outs[3] = {shape.nq, shape.nk, shape.nv};
    const int count = shape.nv > 0 ? 3 : 2;
    std::vector<std::uint8_t> host_w[3];
    DeviceBuffer<std::uint8_t> dev_w[3] = {
        DeviceBuffer<std::uint8_t>(1),
        DeviceBuffer<std::uint8_t>(1),
        DeviceBuffer<std::uint8_t>(1),
    };
    bool weights_ok = true;
    for (int i = 0; i < count; ++i) {
      host_w[i].assign(static_cast<std::size_t>(outs[i]) * rb + 64, 0);
      for (std::size_t b = 0; b < static_cast<std::size_t>(outs[i]) * rb; ++b) {
        host_w[i][b] = static_cast<std::uint8_t>(rng.Next());
      }
      DeviceBuffer<std::uint8_t> uploaded(host_w[i].size());
      if (!uploaded.valid() || !uploaded.Upload(host_w[i])) {
        weights_ok = false;
        break;
      }
      dev_w[i] = std::move(uploaded);
    }
    if (!weights_ok) {
      Check(false, std::string("qkv weights ") + shape.name);
      return;
    }
    DeviceBuffer<float> x(static_cast<std::size_t>(16) * kK);
    DeviceBuffer<std::int8_t> xq(static_cast<std::size_t>(16) * kK);
    DeviceBuffer<float> xd(static_cast<std::size_t>(16) * (kK / 32));
    const std::size_t yv_n =
        shape.nv > 0 ? static_cast<std::size_t>(16) * outs[2] : 1;
    DeviceBuffer<float> y_ref[3] = {
        DeviceBuffer<float>(static_cast<std::size_t>(16) * outs[0]),
        DeviceBuffer<float>(static_cast<std::size_t>(16) * outs[1]),
        DeviceBuffer<float>(yv_n),
    };
    DeviceBuffer<float> y_got[3] = {
        DeviceBuffer<float>(static_cast<std::size_t>(16) * outs[0]),
        DeviceBuffer<float>(static_cast<std::size_t>(16) * outs[1]),
        DeviceBuffer<float>(yv_n),
    };
    DeviceBuffer<float> y_slot(static_cast<std::size_t>(16) * outs[0]);
    if (!x.valid() || !xq.valid() || !xd.valid() || !y_slot.valid()) {
      Check(false, std::string("qkv buffers ") + shape.name);
      return;
    }
    for (int i = 0; i < count; ++i) {
      if (!y_ref[i].valid() || !y_got[i].valid()) {
        Check(false, std::string("qkv y buffers ") + shape.name);
        return;
      }
    }
    for (int n = 2; n <= 16; ++n) {
      std::vector<float> hx(static_cast<std::size_t>(n) * kK);
      for (std::size_t i = 0; i < hx.size(); ++i) {
        const double exponent = 8.0 * (2.0 * rng.Uniform() - 1.0);
        hx[i] = static_cast<float>(static_cast<double>(rng.Normal()) *
                                   std::exp2(exponent));
      }
      hx[0] = 0.0F;
      hx[1] = -4.0F;
      hx[31] = 3.0e3F;
      if (n > 1) {
        hx[static_cast<std::size_t>(kK) + 7] = -2.0e3F;
      }
      if (!x.Upload(hx)) {
        return;
      }
      const std::string tag =
          std::string("qkv-group ") + shape.name + " N=" + std::to_string(n);
      const int qrc =
          superroc_fp4_gemv_verify_m(kQtype, dev_w[0].get(), x.get(),
                                     y_slot.get(), kK, outs[0], n, nullptr);
      if (qrc != SUPERROC_FP4_OK) {
        Check(false, tag + " verify_m rc " + std::to_string(qrc));
        return;
      }
      bool ref_ok = true;
      for (int i = 0; i < count; ++i) {
        const int rc = superroc_fp4_gemv_verify_m_xq(kQtype, dev_w[i].get(),
                                                     x.get(), y_ref[i].get(),
                                                     kK, outs[i], n, nullptr);
        if (rc != SUPERROC_FP4_OK) {
          Check(false, tag + " verify_m_xq " + std::to_string(i) + " rc " +
                           std::to_string(rc));
          ref_ok = false;
          break;
        }
      }
      if (!ref_ok) {
        return;
      }
      gpu::Gemma4QkvDesc desc[3];
      for (int i = 0; i < count; ++i) {
        desc[i] = {dev_w[i].get(), rb, outs[i], y_got[i].get()};
      }
      const gpu::Gemma4Status st = gpu::Gemma4QkvVerifyGroup(
          kQtype, desc, count, x.get(), xq.get(), xd.get(), kK, n, nullptr);
      Check(st == gpu::Gemma4Status::kOk, tag + " launch");
      if (st != gpu::Gemma4Status::kOk) {
        return;
      }
      if (!HipOk(hipDeviceSynchronize(), "qkv group sync")) {
        return;
      }
      for (int i = 0; i < count; ++i) {
        const std::size_t nout = static_cast<std::size_t>(n) * outs[i];
        std::vector<float> href(nout);
        std::vector<float> hgot(nout);
        if (!HipOk(hipMemcpy(href.data(), y_ref[i].get(), nout * sizeof(float),
                             hipMemcpyDeviceToHost),
                   "qkv ref download") ||
            !HipOk(hipMemcpy(hgot.data(), y_got[i].get(), nout * sizeof(float),
                             hipMemcpyDeviceToHost),
                   "qkv got download")) {
          return;
        }
        const char* which = i == 0 ? "q" : (i == 1 ? "k" : "v");
        CheckSameBits(tag + " " + which, href, hgot);
      }
      if (g_failures == before) {
        std::printf("%s: byte-identical (%d matrices)\n", tag.c_str(), count);
      } else {
        return;
      }
    }
  }
  std::printf("%s qkv group N=2..16 sliding and full\n",
              g_failures == before ? "PASS" : "FAIL");
}

float ToFloat(float v) {
  return v;
}
float ToFloat(__half v) {
  return __half2float(v);
}

void ExactHalves(std::vector<float>& v) {
  for (float& x : v) {
    x = __half2float(__float2half(x));
  }
}

/// The half-row kernels join a product and a sum that the F32 ones round apart.
/// `rel`: allowed error of a value against itself, beside 1e-6 of the RMS.
template<typename T>
void CheckNear(const std::string& what, const std::vector<float>& ref,
               const std::vector<T>& got, double rel) {
  double square = 0.0;
  for (const float v : ref) {
    square += static_cast<double>(v) * v;
  }
  const double rms = std::sqrt(square / static_cast<double>(ref.size()));
  std::size_t wrong = ref.size() == got.size() ? 0 : 1;
  for (std::size_t i = 0; wrong == 0 && i < ref.size(); ++i) {
    const double want = ref[i];
    const double err = std::fabs(static_cast<double>(ToFloat(got[i])) - want);
    wrong += err <= rel * std::fabs(want) + 1e-6 * rms ? 0 : 1;
  }
  Check(wrong == 0, what);
}

void TestHalfRows(std::uint32_t rows) {
  const int before = g_failures;
  const std::size_t n = static_cast<std::size_t>(rows) * kDim;
  std::vector<float> o(n);
  std::vector<float> x(n);
  std::vector<float> moe(n);
  std::vector<float> dense(n);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const Row row = MakeRow(900 + r, r == 0);
    for (std::size_t i = 0; i < kDim; ++i) {
      const std::size_t at = static_cast<std::size_t>(r) * kDim + i;
      o[at] = row.o[i];
      x[at] = row.x[i];
      moe[at] = row.o[kDim - 1 - i] * 0.25F;
      dense[at] = row.x[kDim - 1 - i];
    }
  }
  ExactHalves(o);
  ExactHalves(dense);
  std::vector<__half> o_half(n);
  std::vector<__half> dense_half(n);
  for (std::size_t i = 0; i < n; ++i) {
    o_half[i] = __float2half(o[i]);
    dense_half[i] = __float2half(dense[i]);
  }
  const Row weights = MakeRow(11, false);
  Buffers w;
  DeviceBuffer<float> d_o(n);
  DeviceBuffer<float> d_x(n);
  DeviceBuffer<float> d_moe(n);
  DeviceBuffer<float> d_dense(n);
  DeviceBuffer<__half> d_o_half(n);
  DeviceBuffer<__half> d_dense_half(n);
  DeviceBuffer<float> ref_attn(n);
  DeviceBuffer<float> ref_m(n);
  DeviceBuffer<float> ref_router(n);
  DeviceBuffer<float> ref_moe_in(n);
  DeviceBuffer<float> ref_normed(n);
  DeviceBuffer<float> ref_x(n);
  DeviceBuffer<float> got_attn(n);
  DeviceBuffer<float> got_router(n);
  DeviceBuffer<float> got_x(n);
  DeviceBuffer<__half> got_m(n);
  DeviceBuffer<__half> got_moe_in(n);
  DeviceBuffer<__half> got_norm(n);
  DeviceBuffer<float> d_norm_w(kDim);
  if (!w.valid() || !UploadRow(weights, w) || !d_o.Upload(o) ||
      !d_x.Upload(x) || !d_moe.Upload(moe) || !d_dense.Upload(dense) ||
      !d_o_half.Upload(o_half) || !d_dense_half.Upload(dense_half) ||
      !d_norm_w.Upload(weights.w_post_attn)) {
    Check(false, "half-row buffers");
    return;
  }
  const float router_s = 1.0F / std::sqrt(static_cast<float>(kDim));
  Check(gpu::Gemma4AttnTailRows(
            d_o.get(), d_x.get(), w.w_post_attn.get(), w.w_ffn_norm.get(),
            w.w_router.get(), router_s, w.w_pre_ffw2.get(), kEps, kDim, rows,
            nullptr, ref_attn.get(), ref_m.get(), ref_router.get(),
            ref_moe_in.get(), nullptr) == gpu::Gemma4Status::kOk,
        "float attn tail");
  Check(gpu::Gemma4AttnTailRowsHalf(
            d_o_half.get(), d_x.get(), w.w_post_attn.get(), w.w_ffn_norm.get(),
            w.w_router.get(), router_s, w.w_pre_ffw2.get(), kEps, kDim, rows,
            got_attn.get(), got_m.get(), got_router.get(), got_moe_in.get(),
            nullptr) == gpu::Gemma4Status::kOk,
        "half attn tail");
  hipops::LaunchBatchedRMSNorm(d_dense.get(), w.w_post_attn.get(),
                               ref_normed.get(), nullptr, rows, kDim, kEps,
                               nullptr);
  Check(gpu::Gemma4FfnTailRows(
            d_moe.get(), ref_normed.get(), ref_attn.get(), w.w_post_ffw2.get(),
            w.w_post_ffw.get(), w.layer_scale.get(), kEps, kDim, rows, nullptr,
            nullptr, nullptr, ref_x.get(), nullptr) == gpu::Gemma4Status::kOk,
        "float ffn tail");
  Check(
      gpu::Gemma4FfnTailRowsHalf(
          d_moe.get(), d_dense_half.get(), ref_attn.get(), w.w_post_attn.get(),
          w.w_post_ffw2.get(), w.w_post_ffw.get(), w.layer_scale.get(), kEps,
          kDim, rows, got_x.get(), nullptr) == gpu::Gemma4Status::kOk,
      "half ffn tail");
  hipops::LaunchBatchedRMSNorm(d_x.get(), d_norm_w.get(), ref_normed.get(),
                               nullptr, rows, kDim, kEps, nullptr);
  Check(gpu::Gemma4NormRowsHalf(d_x.get(), d_norm_w.get(), kEps, kDim, rows,
                                got_norm.get(),
                                nullptr) == gpu::Gemma4Status::kOk,
        "half norm rows");
  if (!HipOk(hipDeviceSynchronize(), "half rows")) {
    return;
  }
  const std::string tag = "half rows=" + std::to_string(rows) + " ";
  std::vector<float> a;
  std::vector<float> b;
  std::vector<__half> h;
  Check(ref_attn.Download(a) && got_attn.Download(b), tag + "attn download");
  CheckNear(tag + "attn_out", a, b, 1e-6);
  Check(ref_router.Download(a) && got_router.Download(b),
        tag + "router download");
  CheckNear(tag + "router_in", a, b, 1e-6);
  Check(ref_m.Download(a) && got_m.Download(h), tag + "m download");
  CheckNear(tag + "m_out", a, h, 0x1.01p-11);
  Check(ref_moe_in.Download(a) && got_moe_in.Download(h),
        tag + "moe_in download");
  CheckNear(tag + "moe_in", a, h, 0x1.01p-11);
  Check(ref_x.Download(a) && got_x.Download(b), tag + "x download");
  CheckNear(tag + "x_out", a, b, 1e-6);
  Check(ref_normed.Download(a) && got_norm.Download(h), tag + "norm download");
  CheckNear(tag + "norm", a, h, 0x1.01p-11);
  Check(gpu::Gemma4AttnTailRowsHalf(nullptr, nullptr, nullptr, nullptr, nullptr,
                                    1.0F, nullptr, kEps, kDim, rows, nullptr,
                                    nullptr, nullptr, nullptr,
                                    nullptr) == gpu::Gemma4Status::kBadArgument,
        tag + "attn refuses null");
  Check(gpu::Gemma4FfnTailRowsHalf(nullptr, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, kEps, kDim, rows, nullptr,
                                   nullptr) == gpu::Gemma4Status::kBadArgument,
        tag + "ffn refuses null");
  Check(gpu::Gemma4NormRowsHalf(nullptr, nullptr, kEps, kDim, rows, nullptr,
                                nullptr) == gpu::Gemma4Status::kBadArgument,
        tag + "norm refuses null");
  std::printf("%s half rows %u\n", g_failures == before ? "PASS" : "FAIL",
              rows);
}

void TestArgumentChecks() {
  const int before = g_failures;
  Check(gpu::Gemma4AttnTail(nullptr, nullptr, nullptr, nullptr, nullptr, 1.0F,
                            nullptr, kEps, kDim, nullptr, nullptr, nullptr,
                            nullptr, nullptr,
                            nullptr) == gpu::Gemma4Status::kBadArgument,
        "attn tail refuses null required pointers");
  Check(
      gpu::Gemma4AttnTail(nullptr, nullptr, nullptr, nullptr, nullptr, 1.0F,
                          nullptr, kEps, 0, nullptr, nullptr, nullptr, nullptr,
                          nullptr, nullptr) == gpu::Gemma4Status::kBadArgument,
      "attn tail refuses a zero width");
  Check(gpu::Gemma4FfnTail(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                           kEps, kDim, nullptr, nullptr, nullptr, nullptr,
                           nullptr) == gpu::Gemma4Status::kBadArgument,
        "feed-forward tail refuses null required pointers");
  Check(gpu::Gemma4FfnTail(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                           kEps, 0, nullptr, nullptr, nullptr, nullptr,
                           nullptr) == gpu::Gemma4Status::kBadArgument,
        "feed-forward tail refuses a zero width");
  std::printf("%s argument checks\n", g_failures == before ? "PASS" : "FAIL");
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("SKIP no HIP device\n");
    return 77;
  }
  TestArgumentChecks();
  TestGuards();
  TestBitIdentity();
  TestQkvGroup();
  TestCost();
  TestPromptTails(1, false);
  TestPromptTails(17, false);
  TestPromptTails(1000, false);
  TestPromptTails(2048, true);
  TestHalfRows(1);
  TestHalfRows(3);
  TestHalfRows(128);
  std::printf("RESULT %d/%d passed\n", g_checks - g_failures, g_checks);
  return g_failures == 0 ? 0 : 1;
}
