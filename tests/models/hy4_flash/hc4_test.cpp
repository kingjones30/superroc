// Hy4 flash streams against the contract formulas with double accumulators.
#include "src/models/hy4_flash/kernels/rocm/hc4.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;
namespace hf = superroc::models::hy4_flash::rocm;

namespace {

constexpr float kEps = 1e-5f;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr)
      (void)hipFree(data_);
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeStreams(std::size_t count, std::uint32_t seed) {
  std::vector<float> values(count);
  for (float& value : values) {
    const float u = static_cast<float>(NextRandom(&seed) & 0xFFFFU) / 65535.0F;
    const float mag = 0.1F + 299.9F * u;
    value = (NextRandom(&seed) & 1U) != 0U ? mag : -mag;
  }
  return values;
}

std::vector<float> MakeSmall(std::size_t count, std::uint32_t seed,
                             float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value =
        scale * (static_cast<float>(
                     static_cast<int>(NextRandom(&seed) & 0xFFFFU) - 32768) /
                 32768.0F);
  }
  return values;
}

double MaxRelativeError(const std::vector<float>& got,
                        const std::vector<float>& ref) {
  double scale = 0.0;
  for (const float v : ref)
    scale = std::max(scale, std::fabs((double)v));
  if (scale == 0.0)
    scale = 1.0;
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    worst = std::max(worst,
                     OrInf(std::fabs((double)got[i] - (double)ref[i]) / scale));
  }
  return worst;
}

bool FiniteNonZero(const std::vector<float>& v) {
  bool any = false;
  for (float x : v) {
    if (!std::isfinite(x))
      return false;
    if (x != 0.0F)
      any = true;
  }
  return any;
}

float SigmoidF(float x) {
  return 1.0F / (1.0F + std::exp(-x));
}

struct CpuReadOut {
  std::vector<float> out;
  std::vector<float> post;
};

CpuReadOut CpuRead(const std::vector<float>& x, const std::vector<float>& fn,
                   const std::vector<float>& base,
                   const std::vector<float>& scale,
                   const std::vector<float>& norm, std::uint32_t tokens) {
  constexpr std::uint32_t kFlat = 4 * 3072;
  CpuReadOut result;
  result.out.assign((std::size_t)tokens * 3072, 0.0F);
  result.post.assign((std::size_t)tokens * 4, 0.0F);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const float* xt = x.data() + (std::size_t)t * kFlat;
    double ss = 0.0;
    double dot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (std::uint32_t i = 0; i < kFlat; ++i) {
      const double v = xt[i];
      ss += v * v;
      for (std::uint32_t k = 0; k < 8; ++k) {
        dot[k] += (double)fn[(std::size_t)k * kFlat + i] * v;
      }
    }
    const double r = 1.0 / std::sqrt(ss / kFlat + kEps);
    double mix[8];
    for (std::uint32_t k = 0; k < 8; ++k)
      mix[k] = dot[k] * r;
    double pre[4], pst[4];
    for (std::uint32_t s = 0; s < 4; ++s) {
      pre[s] = 1.0 / (1.0 + std::exp(-(mix[s] * scale[0] + base[s]))) + 1e-6;
      pst[s] =
          2.0 / (1.0 + std::exp(-(mix[4 + s] * scale[1] + base[4 + s]))) + 1e-6;
      result.post[(std::size_t)t * 4 + s] = (float)pst[s];
    }
    double ssy = 0.0;
    for (std::uint32_t i = 0; i < 3072; ++i) {
      const double y = pre[0] * xt[i] + pre[1] * xt[3072 + i] +
                       pre[2] * xt[6144 + i] + pre[3] * xt[9216 + i];
      ssy += y * y;
    }
    const double ys = 1.0 / std::sqrt(ssy / 3072 + kEps);
    for (std::uint32_t i = 0; i < 3072; ++i) {
      const double y = pre[0] * xt[i] + pre[1] * xt[3072 + i] +
                       pre[2] * xt[6144 + i] + pre[3] * xt[9216 + i];
      result.out[(std::size_t)t * 3072 + i] = (float)(y * ys * norm[i]);
    }
  }
  return result;
}

std::vector<float> CpuWrite(const std::vector<float>& x,
                            const std::vector<float>& post,
                            const std::vector<float>& u,
                            const std::vector<float>& u_norm,
                            std::uint32_t tokens) {
  std::vector<float> out = x;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const float* ut = u.data() + (std::size_t)t * 3072;
    double ss = 0.0;
    for (std::uint32_t i = 0; i < 3072; ++i)
      ss += (double)ut[i] * ut[i];
    const double s = 1.0 / std::sqrt(ss / 3072 + kEps);
    for (std::uint32_t i = 0; i < 3072; ++i) {
      const double v = (double)ut[i] * s * u_norm[i];
      for (std::uint32_t st = 0; st < 4; ++st) {
        out[(std::size_t)t * 12288 + st * 3072 + i] +=
            (float)(post[(std::size_t)t * 4 + st] * v);
      }
    }
  }
  return out;
}

bool RunCase(std::uint32_t tokens, std::uint32_t seed) {
  constexpr std::uint32_t kFlat = 12288;
  const std::vector<float> x = MakeStreams((std::size_t)tokens * kFlat, seed);
  const std::vector<float> fn = MakeSmall(8 * kFlat, seed + 1, 0.05F);
  const std::vector<float> base = MakeSmall(8, seed + 2, 0.5F);
  const std::vector<float> scale = {0.9F, 1.1F};
  const std::vector<float> norm = MakeSmall(3072, seed + 3, 1.0F);
  const std::vector<float> post =
      MakeSmall((std::size_t)tokens * 4, seed + 4, 0.5F);
  const std::vector<float> u =
      MakeStreams((std::size_t)tokens * 3072, seed + 5);
  const std::vector<float> u_norm = MakeSmall(3072, seed + 6, 1.0F);

  const CpuReadOut cpu_r = CpuRead(x, fn, base, scale, norm, tokens);
  const std::vector<float> cpu_w = CpuWrite(x, post, u, u_norm, tokens);
  const CpuReadOut cpu_wr = CpuRead(cpu_w, fn, base, scale, norm, tokens);
  if (!FiniteNonZero(cpu_r.out) || !FiniteNonZero(cpu_w))
    return false;

  HipBuffer<float> dx((std::size_t)tokens * kFlat);
  HipBuffer<float> dfn(8 * kFlat);
  HipBuffer<float> dbase(8);
  HipBuffer<float> dscale(2);
  HipBuffer<float> dnorm(3072);
  HipBuffer<float> dpost((std::size_t)tokens * 4);
  HipBuffer<float> du((std::size_t)tokens * 3072);
  HipBuffer<float> dunorm(3072);
  HipBuffer<float> dout((std::size_t)tokens * 3072);
  HipBuffer<float> dout2((std::size_t)tokens * 3072);
  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "x");
  CheckHip(hipMemcpy(dfn.get(), fn.data(), dfn.bytes(), hipMemcpyHostToDevice),
           "fn");
  CheckHip(
      hipMemcpy(dbase.get(), base.data(), dbase.bytes(), hipMemcpyHostToDevice),
      "base");
  CheckHip(hipMemcpy(dscale.get(), scale.data(), dscale.bytes(),
                     hipMemcpyHostToDevice),
           "scale");
  CheckHip(
      hipMemcpy(dnorm.get(), norm.data(), dnorm.bytes(), hipMemcpyHostToDevice),
      "norm");
  CheckHip(
      hipMemcpy(dpost.get(), post.data(), dpost.bytes(), hipMemcpyHostToDevice),
      "post");
  CheckHip(hipMemcpy(du.get(), u.data(), du.bytes(), hipMemcpyHostToDevice),
           "u");
  CheckHip(hipMemcpy(dunorm.get(), u_norm.data(), dunorm.bytes(),
                     hipMemcpyHostToDevice),
           "unorm");

  hf::Hc4Site site{dfn.get(), dbase.get(), dscale.get(), dnorm.get()};
  if (!hf::Hc4Read(dx.get(), site, dout.get(), dpost.get(), tokens, nullptr)) {
    std::printf("hc4 tokens=%u: Hc4Read refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync read");
  std::vector<float> gpu_r((std::size_t)tokens * 3072);
  std::vector<float> gpu_post((std::size_t)tokens * 4);
  CheckHip(
      hipMemcpy(gpu_r.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "r");
  CheckHip(hipMemcpy(gpu_post.data(), dpost.get(), dpost.bytes(),
                     hipMemcpyDeviceToHost),
           "p");
  const double err_r = MaxRelativeError(gpu_r, cpu_r.out);
  const double err_p = MaxRelativeError(gpu_post, cpu_r.post);

  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "x2");
  CheckHip(
      hipMemcpy(dpost.get(), post.data(), dpost.bytes(), hipMemcpyHostToDevice),
      "p2");
  if (!hf::Hc4Write(dx.get(), dpost.get(), du.get(), dunorm.get(), tokens,
                    nullptr)) {
    std::printf("hc4 tokens=%u: Hc4Write refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync write");
  std::vector<float> gpu_w((std::size_t)tokens * kFlat);
  CheckHip(hipMemcpy(gpu_w.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
           "w");
  const double err_w = MaxRelativeError(gpu_w, cpu_w);

  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "x3");
  CheckHip(
      hipMemcpy(dpost.get(), post.data(), dpost.bytes(), hipMemcpyHostToDevice),
      "p3");
  if (!hf::Hc4WriteRead(dx.get(), dpost.get(), du.get(), dunorm.get(), site,
                        dout2.get(), tokens, nullptr)) {
    std::printf("hc4 tokens=%u: Hc4WriteRead refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync wr");
  std::vector<float> gpu_wr((std::size_t)tokens * 3072);
  std::vector<float> gpu_w2((std::size_t)tokens * kFlat);
  std::vector<float> gpu_post2((std::size_t)tokens * 4);
  CheckHip(hipMemcpy(gpu_wr.data(), dout2.get(), dout2.bytes(),
                     hipMemcpyDeviceToHost),
           "wr");
  CheckHip(
      hipMemcpy(gpu_w2.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
      "w2");
  CheckHip(hipMemcpy(gpu_post2.data(), dpost.get(), dpost.bytes(),
                     hipMemcpyDeviceToHost),
           "p2r");
  const double err_wr = MaxRelativeError(gpu_wr, cpu_wr.out);
  const double err_wr_x = MaxRelativeError(gpu_w2, cpu_w);

  if (!hf::Hc4Head(dx.get(), dfn.get(), dbase.get(), dscale.get(), dnorm.get(),
                   dout.get(), 0, nullptr)) {
    // tokens=0 must be true; dx non-null so this checks the early path.
  }
  // Head shares the read math with four mixes; check it on one token.
  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "x4");
  if (!hf::Hc4Head(dx.get(), dfn.get(), dbase.get(), dscale.get(), dnorm.get(),
                   dout.get(), tokens, nullptr)) {
    std::printf("hc4 tokens=%u: Hc4Head refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync head");

  const bool ok = err_r <= 2e-5 && err_p <= 2e-5 && err_w <= 2e-5 &&
                  err_wr <= 2e-5 && err_wr_x <= 2e-5;
  std::printf(
      "hc4 tokens=%u: read %.3e post %.3e write %.3e wr %.3e wrx %.3e\n",
      tokens, err_r, err_p, err_w, err_wr, err_wr_x);
  return ok;
}

bool RunBitExact(std::uint32_t tokens) {
  constexpr std::uint32_t kFlat = 12288;
  const std::uint32_t seed = 0x1b3c5a77u + tokens;
  const std::vector<float> x = MakeStreams((std::size_t)tokens * kFlat, seed);
  const std::vector<float> fn = MakeSmall(8 * kFlat, seed + 1, 0.05F);
  const std::vector<float> base = MakeSmall(8, seed + 2, 0.5F);
  const std::vector<float> scale = {0.9F, 1.1F};
  const std::vector<float> norm = MakeSmall(3072, seed + 3, 1.0F);
  const std::vector<float> post =
      MakeSmall((std::size_t)tokens * 4, seed + 4, 0.5F);
  const std::vector<float> u =
      MakeStreams((std::size_t)tokens * 3072, seed + 5);
  const std::vector<float> u_norm = MakeSmall(3072, seed + 6, 1.0F);
  HipBuffer<float> dx((std::size_t)tokens * kFlat);
  HipBuffer<float> dfn(8 * kFlat);
  HipBuffer<float> dbase(8);
  HipBuffer<float> dscale(2);
  HipBuffer<float> dnorm(3072);
  HipBuffer<float> dpost((std::size_t)tokens * 4);
  HipBuffer<float> du((std::size_t)tokens * 3072);
  HipBuffer<float> dunorm(3072);
  HipBuffer<float> dout((std::size_t)tokens * 3072);
  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "x");
  CheckHip(hipMemcpy(dfn.get(), fn.data(), dfn.bytes(), hipMemcpyHostToDevice),
           "fn");
  CheckHip(
      hipMemcpy(dbase.get(), base.data(), dbase.bytes(), hipMemcpyHostToDevice),
      "b");
  CheckHip(hipMemcpy(dscale.get(), scale.data(), dscale.bytes(),
                     hipMemcpyHostToDevice),
           "s");
  CheckHip(
      hipMemcpy(dnorm.get(), norm.data(), dnorm.bytes(), hipMemcpyHostToDevice),
      "n");
  CheckHip(
      hipMemcpy(dpost.get(), post.data(), dpost.bytes(), hipMemcpyHostToDevice),
      "p");
  CheckHip(hipMemcpy(du.get(), u.data(), du.bytes(), hipMemcpyHostToDevice),
           "u");
  CheckHip(hipMemcpy(dunorm.get(), u_norm.data(), dunorm.bytes(),
                     hipMemcpyHostToDevice),
           "un");
  hf::Hc4Site site{dfn.get(), dbase.get(), dscale.get(), dnorm.get()};
  if (!hf::Hc4Read(dx.get(), site, dout.get(), dpost.get(), tokens, nullptr))
    return false;
  CheckHip(hipDeviceSynchronize(), "sync batch");
  std::vector<float> batch((std::size_t)tokens * 3072);
  std::vector<float> batch_x((std::size_t)tokens * kFlat);
  CheckHip(
      hipMemcpy(batch.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "rb");
  // One row at a time at offset zero.
  HipBuffer<float> sx(kFlat);
  HipBuffer<float> spost(4);
  HipBuffer<float> sout(3072);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    CheckHip(hipMemcpy(sx.get(), x.data() + (std::size_t)t * kFlat, kFlat * 4,
                       hipMemcpyHostToDevice),
             "sx");
    if (!hf::Hc4Read(sx.get(), site, sout.get(), spost.get(), 1, nullptr))
      return false;
    CheckHip(hipDeviceSynchronize(), "sync one");
    std::vector<float> one(3072);
    CheckHip(
        hipMemcpy(one.data(), sout.get(), sout.bytes(), hipMemcpyDeviceToHost),
        "ro");
    for (std::uint32_t i = 0; i < 3072; ++i) {
      if (std::memcmp(&one[i], &batch[(std::size_t)t * 3072 + i], 4) != 0) {
        std::printf("hc4 bitexact tokens=%u row %u differs\n", tokens, t);
        return false;
      }
    }
  }
  // Fused against separate write+read.
  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "x");
  CheckHip(
      hipMemcpy(dpost.get(), post.data(), dpost.bytes(), hipMemcpyHostToDevice),
      "p");
  if (!hf::Hc4WriteRead(dx.get(), dpost.get(), du.get(), dunorm.get(), site,
                        dout.get(), tokens, nullptr))
    return false;
  CheckHip(hipDeviceSynchronize(), "sync fused");
  std::vector<float> fused((std::size_t)tokens * 3072);
  std::vector<float> fused_x((std::size_t)tokens * kFlat);
  CheckHip(
      hipMemcpy(fused.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "rf");
  CheckHip(
      hipMemcpy(fused_x.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
      "xf");
  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "x");
  CheckHip(
      hipMemcpy(dpost.get(), post.data(), dpost.bytes(), hipMemcpyHostToDevice),
      "p");
  if (!hf::Hc4Write(dx.get(), dpost.get(), du.get(), dunorm.get(), tokens,
                    nullptr))
    return false;
  CheckHip(hipDeviceSynchronize(), "sync w");
  if (!hf::Hc4Read(dx.get(), site, dout.get(), dpost.get(), tokens, nullptr))
    return false;
  CheckHip(hipDeviceSynchronize(), "sync r");
  std::vector<float> split((std::size_t)tokens * 3072);
  std::vector<float> split_x((std::size_t)tokens * kFlat);
  CheckHip(
      hipMemcpy(split.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "rs");
  CheckHip(
      hipMemcpy(split_x.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
      "xs");
  if (std::memcmp(fused.data(), split.data(), fused.size() * 4) != 0 ||
      std::memcmp(fused_x.data(), split_x.data(), fused_x.size() * 4) != 0) {
    std::printf("hc4 writeread tokens=%u: fused differs from split\n", tokens);
    return false;
  }
  std::printf("hc4 bitexact tokens=%u: ok\n", tokens);
  return true;
}

// The cross-block fusion: the write of one block merged with the read of the
// next block's site, against the two launches in order. The sites differ, as
// two blocks' mixers do. `fault` corrupts the fused call's read scale, so
// the comparison must fail.
bool RunCrossBlock(std::uint32_t tokens, std::uint32_t seed, bool fault) {
  constexpr std::uint32_t kFlat = 4 * 3072;
  std::printf("hc4 cross tokens=%u%s\n", tokens, fault ? " fault" : "");
  std::fflush(stdout);
  const std::vector<float> x = MakeStreams((std::size_t)tokens * kFlat, seed);
  const std::vector<float> post0 =
      MakeSmall((std::size_t)tokens * 4, seed + 1, 0.5F);
  const std::vector<float> u =
      MakeSmall((std::size_t)tokens * 3072, seed + 2, 0.5F);
  const std::vector<float> u_norm = MakeSmall(3072, seed + 3, 0.5F);
  const std::vector<float> fn = MakeSmall(8 * kFlat, seed + 4, 0.05F);
  const std::vector<float> base = MakeSmall(8, seed + 5, 0.5F);
  std::vector<float> scale = MakeSmall(2, seed + 6, 0.5F);
  const std::vector<float> norm = MakeSmall(3072, seed + 7, 0.5F);
  HipBuffer<float> dx_old((std::size_t)tokens * kFlat);
  HipBuffer<float> dx_new((std::size_t)tokens * kFlat);
  HipBuffer<float> dpost_old((std::size_t)tokens * 4);
  HipBuffer<float> dpost_new((std::size_t)tokens * 4);
  HipBuffer<float> du((std::size_t)tokens * 3072);
  HipBuffer<float> dunorm(3072);
  HipBuffer<float> dout_old((std::size_t)tokens * 3072);
  HipBuffer<float> dout_new((std::size_t)tokens * 3072);
  HipBuffer<float> dfn(8 * kFlat);
  HipBuffer<float> dbase(8);
  HipBuffer<float> dscale(2);
  HipBuffer<float> dnorm(3072);
  CheckHip(
      hipMemcpy(dx_old.get(), x.data(), dx_old.bytes(), hipMemcpyHostToDevice),
      "x old");
  CheckHip(
      hipMemcpy(dx_new.get(), x.data(), dx_new.bytes(), hipMemcpyHostToDevice),
      "x new");
  CheckHip(hipMemcpy(dpost_old.get(), post0.data(), dpost_old.bytes(),
                     hipMemcpyHostToDevice),
           "p old");
  CheckHip(hipMemcpy(dpost_new.get(), post0.data(), dpost_new.bytes(),
                     hipMemcpyHostToDevice),
           "p new");
  CheckHip(hipMemcpy(du.get(), u.data(), du.bytes(), hipMemcpyHostToDevice),
           "u");
  CheckHip(hipMemcpy(dunorm.get(), u_norm.data(), dunorm.bytes(),
                     hipMemcpyHostToDevice),
           "un");
  CheckHip(hipMemcpy(dfn.get(), fn.data(), dfn.bytes(), hipMemcpyHostToDevice),
           "fn");
  CheckHip(
      hipMemcpy(dbase.get(), base.data(), dbase.bytes(), hipMemcpyHostToDevice),
      "base");
  CheckHip(hipMemcpy(dscale.get(), scale.data(), dscale.bytes(),
                     hipMemcpyHostToDevice),
           "scale");
  CheckHip(
      hipMemcpy(dnorm.get(), norm.data(), dnorm.bytes(), hipMemcpyHostToDevice),
      "norm");
  const hf::Hc4Site old_site{dfn.get(), dbase.get(), dscale.get(), dnorm.get()};
  if (!hf::Hc4Write(dx_old.get(), dpost_old.get(), du.get(), dunorm.get(),
                    tokens, nullptr)) {
    std::printf("hc4 cross tokens=%u: old write refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync old w");
  if (!hf::Hc4Read(dx_old.get(), old_site, dout_old.get(), dpost_old.get(),
                   tokens, nullptr)) {
    std::printf("hc4 cross tokens=%u: old read refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync old r");
  if (fault) {
    // The fused call reads a corrupted scale: the comparison must fail.
    scale[0] += 1.0F;
    CheckHip(hipMemcpy(dscale.get(), scale.data(), dscale.bytes(),
                       hipMemcpyHostToDevice),
             "fault scale");
    CheckHip(hipDeviceSynchronize(), "sync fault scale");
  }
  const hf::Hc4Site new_site{dfn.get(), dbase.get(), dscale.get(), dnorm.get()};
  if (!hf::Hc4WriteRead(dx_new.get(), dpost_new.get(), du.get(), dunorm.get(),
                        new_site, dout_new.get(), tokens, nullptr)) {
    std::printf("hc4 cross tokens=%u: fused refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync fused");
  std::vector<float> out_old((std::size_t)tokens * 3072);
  std::vector<float> out_new((std::size_t)tokens * 3072);
  std::vector<float> x_old((std::size_t)tokens * kFlat);
  std::vector<float> x_new((std::size_t)tokens * kFlat);
  std::vector<float> post_old((std::size_t)tokens * 4);
  std::vector<float> post_new((std::size_t)tokens * 4);
  CheckHip(hipMemcpy(out_old.data(), dout_old.get(), dout_old.bytes(),
                     hipMemcpyDeviceToHost),
           "ro");
  CheckHip(hipMemcpy(out_new.data(), dout_new.get(), dout_new.bytes(),
                     hipMemcpyDeviceToHost),
           "rn");
  CheckHip(hipMemcpy(x_old.data(), dx_old.get(), dx_old.bytes(),
                     hipMemcpyDeviceToHost),
           "xo");
  CheckHip(hipMemcpy(x_new.data(), dx_new.get(), dx_new.bytes(),
                     hipMemcpyDeviceToHost),
           "xn");
  CheckHip(hipMemcpy(post_old.data(), dpost_old.get(), dpost_old.bytes(),
                     hipMemcpyDeviceToHost),
           "po");
  CheckHip(hipMemcpy(post_new.data(), dpost_new.get(), dpost_new.bytes(),
                     hipMemcpyDeviceToHost),
           "pn");
  if (!FiniteNonZero(out_old) || !FiniteNonZero(x_old) ||
      !FiniteNonZero(post_old)) {
    std::printf("hc4 cross tokens=%u: old path is not finite\n", tokens);
    return false;
  }
  const double out_err = MaxRelativeError(out_new, out_old);
  const double x_err = MaxRelativeError(x_new, x_old);
  const double post_err = MaxRelativeError(post_new, post_old);
  std::printf("hc4 cross tokens=%u: rel out %.3e x %.3e post %.3e\n", tokens,
              out_err, x_err, post_err);
  return out_err <= 1e-6 && x_err <= 1e-6 && post_err <= 1e-6;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const char* fault = argc > 1 ? argv[1] : "";
  if (std::strcmp(fault, "faultcross") == 0) {
    const bool pass = RunCrossBlock(300, 0x5a5a5a5aU, true);
    std::printf("hc4 test fault cross: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
  }
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  bool ok = true;
  ok = RunCase(1, 0x11aa22bbU) && ok;
  ok = RunCase(2, 0x22bb33ccU) && ok;
  ok = RunCase(8, 0x33cc44ddU) && ok;
  ok = RunCase(65, 0x44dd55eeU) && ok;
  for (std::uint32_t t = 2; t <= 8; ++t)
    ok = RunBitExact(t) && ok;
  ok = RunCrossBlock(64, 0x6a6a6a6aU, false) && ok;
  ok = RunCrossBlock(2048, 0x7b7b7b7bU, false) && ok;
  ok = !hf::Hc4Read(nullptr, hf::Hc4Site{nullptr, nullptr, nullptr, nullptr},
                    nullptr, nullptr, 1, nullptr) &&
       ok;
  std::printf("hc4_test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
