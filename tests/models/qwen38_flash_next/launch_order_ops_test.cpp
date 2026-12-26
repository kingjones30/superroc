// Launch order of the prompt-pass projections: every `tok_group` of a
// launcher (0 = the grid order, n = groups of n token tiles walking every
// row tile) must give the default order's bytes, at the 2560-wide
// (Flash-Next) and 2048-wide (Qwen4) shapes, for full and partial token
// tiles. Synthetic weights and activations.
//
// launch_order_ops_test            the bit-identity checks (ctest)
// launch_order_ops_test --bench    4,096 rows, each form timed against the
//                                  default, interleaved, five repeats
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace {

namespace rocm = superroc::models::qwen38_flash_next::rocm;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

std::uint32_t Next(std::uint32_t* s) {
  *s ^= *s << 13;
  *s ^= *s >> 17;
  *s ^= *s << 5;
  return *s;
}

struct Dev {
  void* p = nullptr;
  std::size_t bytes = 0;
  explicit Dev(std::size_t n) : bytes(n) {
    if (n == 0)
      throw std::runtime_error("zero-sized buffer");
    Check(hipMalloc(&p, n), "hipMalloc");
    Check(hipMemset(p, 0, n), "hipMemset");
  }
  ~Dev() { (void)hipFree(p); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  void Up(const void* h) {
    Check(hipMemcpy(p, h, bytes, hipMemcpyHostToDevice), "upload");
  }
  std::vector<std::uint8_t> Down() const {
    std::vector<std::uint8_t> h(bytes);
    Check(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost), "download");
    return h;
  }
  void Clear() { Check(hipMemset(p, 0x5A, bytes), "clear"); }
};

// Q8_0 rows: 34-byte blocks, F16 scale 0.01 then 32 random codes.
std::vector<std::uint8_t> Q8Weights(std::size_t rows, std::size_t cols,
                                    std::uint32_t seed) {
  const std::size_t blocks = rows * cols / 32;
  std::vector<std::uint8_t> w(blocks * 34);
  const __half scale = __float2half(0.01F);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::memcpy(&w[b * 34], &scale, 2);
    for (int i = 0; i < 32; ++i)
      w[b * 34 + 2 + i] = static_cast<std::uint8_t>(Next(&seed));
  }
  return w;
}

// ROCmFP4 rows: 16 bytes of codes then one (type 101) or two (type 100)
// block-scale bytes, set to 1.0 (0x38).
std::vector<std::uint8_t> Fp4Weights(std::size_t rows, std::size_t cols,
                                     bool fast, std::uint32_t seed) {
  const std::size_t bb = fast ? 17 : 18;
  const std::size_t blocks = rows * cols / 32;
  std::vector<std::uint8_t> w(blocks * bb);
  for (std::size_t b = 0; b < blocks; ++b) {
    for (std::size_t i = 0; i < 16; ++i)
      w[b * bb + i] = static_cast<std::uint8_t>(Next(&seed));
    for (std::size_t i = 16; i < bb; ++i)
      w[b * bb + i] = 0x38;
  }
  return w;
}

std::vector<__half> Halves(std::size_t n, std::uint32_t seed) {
  std::vector<__half> h(n);
  for (auto& v : h)
    v = __float2half(static_cast<float>(Next(&seed) & 0xFFFF) / 32768.0F -
                     1.0F);
  return h;
}

std::vector<float> Floats(std::size_t n, std::uint32_t seed, float scale) {
  std::vector<float> h(n);
  for (auto& v : h)
    v = scale * (static_cast<float>(Next(&seed) & 0xFFFF) / 32768.0F - 1.0F);
  return h;
}

// One launcher under test: run(group) launches into the outputs, which
// clear() resets to the same pattern (rows a form leaves unwritten keep it).
struct Form {
  std::string name;
  std::vector<std::uint32_t> groups;  // groups[0] = the default order
  std::function<bool(std::uint32_t)> run;
  std::function<void()> clear;
  std::function<std::vector<std::vector<std::uint8_t>>()> outputs;
};

void CheckForm(const Form& f, std::uint32_t rows) {
  f.clear();
  if (!f.run(f.groups[0]))
    throw std::runtime_error(f.name + ": default launch rejected");
  Check(hipDeviceSynchronize(), "sync");
  const auto ref = f.outputs();
  for (std::size_t i = 1; i < f.groups.size(); ++i) {
    f.clear();
    if (!f.run(f.groups[i]))
      throw std::runtime_error(f.name + ": group " +
                               std::to_string(f.groups[i]) + " rejected");
    Check(hipDeviceSynchronize(), "sync");
    if (f.outputs() != ref)
      throw std::runtime_error(
          f.name + ": group " + std::to_string(f.groups[i]) +
          " changed the output at " + std::to_string(rows) + " rows");
  }
  std::printf("%-28s rows %5u: groups", f.name.c_str(), rows);
  for (auto g : f.groups)
    std::printf(" %u", g);
  std::printf(" byte-identical\n");
}

void BenchForm(const Form& f) {
  hipEvent_t e0;
  hipEvent_t e1;
  Check(hipEventCreate(&e0), "event");
  Check(hipEventCreate(&e1), "event");
  std::vector<std::vector<float>> ms(f.groups.size());
  for (auto g : f.groups) {
    if (!f.run(g))
      throw std::runtime_error(f.name + ": bench launch rejected");
  }
  Check(hipDeviceSynchronize(), "warm-up");
  for (int rep = 0; rep < 5; ++rep) {
    for (std::size_t i = 0; i < f.groups.size(); ++i) {
      Check(hipEventRecord(e0, nullptr), "record");
      for (int it = 0; it < 10; ++it)
        f.run(f.groups[i]);
      Check(hipEventRecord(e1, nullptr), "record");
      Check(hipEventSynchronize(e1), "sync");
      float t = 0.0F;
      Check(hipEventElapsedTime(&t, e0, e1), "elapsed");
      ms[i].push_back(t / 10.0F);
    }
  }
  for (std::size_t i = 0; i < f.groups.size(); ++i) {
    float sum = 0.0F;
    std::printf("BENCH %-28s group %2u ms", f.name.c_str(), f.groups[i]);
    for (float t : ms[i]) {
      std::printf(" %.3f", t);
      sum += t;
    }
    std::printf("  mean %.3f\n", sum / 5.0F);
  }
  (void)hipEventDestroy(e0);
  (void)hipEventDestroy(e1);
}

void RunAll(std::uint32_t rows, bool bench) {
  std::uint32_t seed = 0xC0FFEEU + rows;
  std::vector<Form> forms;

  // Mixer up projection + epilogue, 2560 / rank 320 and 2048 / rank 256.
  struct MixBufs {
    std::unique_ptr<Dev> up, low, xn, mixed, half, q8;
  };
  std::vector<std::shared_ptr<MixBufs>> mix_keep;
  for (const auto [hidden, rank] :
       {std::pair<std::uint32_t, std::uint32_t>{2560, 320}, {2048, 256}}) {
    auto b = std::make_shared<MixBufs>();
    const auto w = Q8Weights(4 * hidden, rank, ++seed);
    b->up = std::make_unique<Dev>(w.size());
    b->up->Up(w.data());
    const auto low = Halves(std::size_t{rows} * rank, ++seed);
    b->low = std::make_unique<Dev>(low.size() * 2);
    b->low->Up(low.data());
    const auto xn = Halves(std::size_t{rows} * 4 * hidden, ++seed);
    b->xn = std::make_unique<Dev>(xn.size() * 2);
    b->xn->Up(xn.data());
    b->mixed = std::make_unique<Dev>(std::size_t{rows} * hidden * 4);
    b->half = std::make_unique<Dev>(std::size_t{rows} * hidden * 2);
    b->q8 = std::make_unique<Dev>(rocm::Q8TiledBytes(rows, hidden));
    mix_keep.push_back(b);
    Form f;
    f.name = "HcMixF16Gemm " + std::to_string(hidden);
    f.groups = {rocm::kTokGroupDefault, 0, 1, 2, 4, 8, 0x101, 0x102, 0x104};
    const std::uint32_t h = hidden;
    const std::uint32_t r = rank;
    f.run = [b, h, r, rows](std::uint32_t g) {
      return rocm::HcMixF16Gemm(b->up->p, static_cast<const __half*>(b->low->p),
                                static_cast<const __half*>(b->xn->p), nullptr,
                                static_cast<float*>(b->mixed->p),
                                static_cast<__half*>(b->half->p), b->q8->p,
                                nullptr, rows, h, r, nullptr, g);
    };
    f.clear = [b] {
      b->mixed->Clear();
      b->half->Clear();
      b->q8->Clear();
    };
    f.outputs = [b] {
      return std::vector<std::vector<std::uint8_t>>{
          b->mixed->Down(), b->half->Down(), b->q8->Down()};
    };
    forms.push_back(f);
  }

  // Mixer down projections over the tiled Q8 norm rows.
  struct DownBufs {
    std::unique_ptr<Dev> w, x, out;
  };
  std::vector<std::shared_ptr<DownBufs>> down_keep;
  for (const auto [m, k, fp4] :
       {std::tuple<std::uint32_t, std::uint32_t, bool>{320, 10240, false},
        {320, 10240, true},
        {256, 8192, false},
        {256, 8192, true}}) {
    auto b = std::make_shared<DownBufs>();
    const auto w =
        fp4 ? Fp4Weights(m, k, true, ++seed) : Q8Weights(m, k, ++seed);
    b->w = std::make_unique<Dev>(w.size());
    b->w->Up(w.data());
    const auto xf = Floats(std::size_t{rows} * k, ++seed, 1.0F);
    Dev xfd(xf.size() * 4);
    xfd.Up(xf.data());
    b->x = std::make_unique<Dev>(rocm::Q8TiledBytes(rows, k));
    rocm::QuantizeQ8Tiled(static_cast<const float*>(xfd.p), b->x->p, rows, k,
                          nullptr);
    Check(hipDeviceSynchronize(), "quantize");
    b->out = std::make_unique<Dev>(std::size_t{rows} * m * 2);
    down_keep.push_back(b);
    Form f;
    f.name = std::string(fp4 ? "Fp4HcDownF16Gemm " : "HcDownF16Gemm ") +
             std::to_string(m) + "x" + std::to_string(k);
    f.groups = {rocm::kTokGroupDefault, 0, 1, 2, 4, 8, 0x101, 0x102, 0x104};
    const std::uint32_t mm = m;
    const std::uint32_t kk = k;
    if (fp4) {
      f.run = [b, rows, mm, kk](std::uint32_t g) {
        return rocm::Fp4HcDownF16Gemm(b->w->p, b->x->p,
                                      static_cast<__half*>(b->out->p), rows,
                                      nullptr, mm, kk, g);
      };
    } else {
      f.run = [b, rows, mm, kk](std::uint32_t g) {
        return rocm::HcDownF16Gemm(b->w->p, b->x->p,
                                   static_cast<__half*>(b->out->p), rows,
                                   nullptr, mm, kk, g);
      };
    }
    f.clear = [b] { b->out->Clear(); };
    f.outputs = [b] {
      return std::vector<std::vector<std::uint8_t>>{b->out->Down()};
    };
    forms.push_back(f);
  }

  // Linear-attention input projections fused with the causal convolution.
  struct SsmBufs {
    std::unique_ptr<Dev> w0, w1, x, conv_w, hist, qkvz, conv;
  };
  std::vector<std::shared_ptr<SsmBufs>> ssm_keep;
  if (rows >= 128) {
    struct SsmShape {
      const char* name;
      std::uint32_t qkv, gate, k, channels;
      int kind;  // 0 FP4 q100/g101, 1 FP4 q101/g101, 2 FP4 2048 q100/g100,
                 // 3 Q8_0 stacked
    };
    for (const SsmShape sh :
         {SsmShape{"Fp4SsmF16Gemm 2560 q100", 10240, 6144, 2560, 10240, 0},
          SsmShape{"Fp4SsmF16Gemm 2560 q101", 10240, 6144, 2560, 10240, 1},
          SsmShape{"Fp4SsmF16Gemm 2048", 8192, 4096, 2048, 8192, 2},
          SsmShape{"DenseF16SsmGemm 2560 Q8_0", 10240, 6144, 2560, 10240, 3},
          SsmShape{"DenseF16SsmGemm 2048 Q8_0", 8192, 4096, 2048, 8192, 3}}) {
      auto b = std::make_shared<SsmBufs>();
      const std::uint32_t m = sh.qkv + sh.gate;
      if (sh.kind == 3) {
        const auto w = Q8Weights(m, sh.k, ++seed);
        b->w0 = std::make_unique<Dev>(w.size());
        b->w0->Up(w.data());
      } else {
        const auto w0 = Fp4Weights(sh.qkv, sh.k, sh.kind == 1, ++seed);
        const auto w1 = Fp4Weights(sh.gate, sh.k, sh.kind != 2, ++seed);
        b->w0 = std::make_unique<Dev>(w0.size());
        b->w0->Up(w0.data());
        b->w1 = std::make_unique<Dev>(w1.size());
        b->w1->Up(w1.data());
      }
      const auto x = Halves(std::size_t{rows} * sh.k, ++seed);
      b->x = std::make_unique<Dev>(x.size() * 2);
      b->x->Up(x.data());
      const auto cw = Floats(std::size_t{sh.channels} * 4, ++seed, 0.5F);
      b->conv_w = std::make_unique<Dev>(cw.size() * 4);
      b->conv_w->Up(cw.data());
      const auto hist = Floats(std::size_t{sh.channels} * 3, ++seed, 1.0F);
      b->hist = std::make_unique<Dev>(hist.size() * 4);
      b->hist->Up(hist.data());
      b->qkvz = std::make_unique<Dev>(std::size_t{rows} * m * 4);
      b->conv = std::make_unique<Dev>(std::size_t{rows} * sh.channels * 4);
      ssm_keep.push_back(b);
      Form f;
      f.name = sh.name;
      f.groups = {rocm::kTokGroupDefault, 0, 1, 2, 4, 8, 0x101, 0x102, 0x104};
      const SsmShape s = sh;
      f.run = [b, s, m, rows](std::uint32_t g) {
        if (s.kind == 3)
          return rocm::DenseF16SsmGemm(
              b->w0->p, static_cast<const __half*>(b->x->p),
              static_cast<const float*>(b->conv_w->p),
              static_cast<const float*>(b->hist->p),
              static_cast<float*>(b->qkvz->p), static_cast<float*>(b->conv->p),
              rows, m, s.k, s.channels, 4, nullptr, 0, g);
        return rocm::Fp4SsmF16Gemm(
            b->w0->p, b->w1->p, static_cast<const __half*>(b->x->p),
            static_cast<const float*>(b->conv_w->p),
            static_cast<const float*>(b->hist->p),
            static_cast<float*>(b->qkvz->p), static_cast<float*>(b->conv->p),
            rows, m, s.k, s.channels, 4, nullptr, s.kind == 1, s.kind != 2, 0,
            0, g);
      };
      f.clear = [b] {
        b->qkvz->Clear();
        b->conv->Clear();
      };
      f.outputs = [b] {
        return std::vector<std::vector<std::uint8_t>>{b->qkvz->Down(),
                                                      b->conv->Down()};
      };
      forms.push_back(f);
    }
  }

  // The shared-expert down projections (2560 x 640, 2048 x 512) and the
  // fused shared-expert gate|up|SwiGLU (512 x 2048).
  struct ShBufs {
    std::unique_ptr<Dev> w, x, out;
  };
  std::vector<std::shared_ptr<ShBufs>> sh_keep;
  {
    for (const auto [m, k] :
         {std::pair<std::uint32_t, std::uint32_t>{2560, 640}, {2048, 512}}) {
      auto b = std::make_shared<ShBufs>();
      const auto w = Q8Weights(m, k, ++seed);
      b->w = std::make_unique<Dev>(w.size());
      b->w->Up(w.data());
      const auto x = Halves(std::size_t{rows} * k, ++seed);
      b->x = std::make_unique<Dev>(x.size() * 2);
      b->x->Up(x.data());
      b->out = std::make_unique<Dev>(std::size_t{rows} * m * 4);
      sh_keep.push_back(b);
      Form f;
      f.name = "SharedDown " + std::to_string(m) + "x" + std::to_string(k);
      f.groups = {rocm::kTokGroupDefault, 0, 1, 2, 4, 8, 0x101, 0x102, 0x104};
      const std::uint32_t mm = m;
      const std::uint32_t kk = k;
      f.run = [b, mm, kk, rows](std::uint32_t g) {
        return rocm::DenseF16Gemm(b->w->p, static_cast<const __half*>(b->x->p),
                                  static_cast<float*>(b->out->p), rows, mm, kk,
                                  nullptr, 0, g);
      };
      f.clear = [b] { b->out->Clear(); };
      f.outputs = [b] {
        return std::vector<std::vector<std::uint8_t>>{b->out->Down()};
      };
      forms.push_back(f);
    }
  }

  struct SwigluBufs {
    std::unique_ptr<Dev> wg, wu, x, out;
  };
  std::vector<std::shared_ptr<SwigluBufs>> swiglu_keep;
  if (rows >= 96) {
    constexpr std::uint32_t m = 512;
    constexpr std::uint32_t k = 2048;
    auto b = std::make_shared<SwigluBufs>();
    const auto wg = Q8Weights(m, k, ++seed);
    const auto wu = Q8Weights(m, k, ++seed);
    b->wg = std::make_unique<Dev>(wg.size());
    b->wg->Up(wg.data());
    b->wu = std::make_unique<Dev>(wu.size());
    b->wu->Up(wu.data());
    const auto xf = Floats(std::size_t{rows} * k, ++seed, 1.0F);
    Dev xfd(xf.size() * 4);
    xfd.Up(xf.data());
    b->x = std::make_unique<Dev>(rocm::Q8TiledBytes(rows, k));
    rocm::QuantizeQ8Tiled(static_cast<const float*>(xfd.p), b->x->p, rows, k,
                          nullptr);
    Check(hipDeviceSynchronize(), "quantize");
    b->out = std::make_unique<Dev>(std::size_t{rows} * m * 2);
    swiglu_keep.push_back(b);
    Form f;
    f.name = "W8A8SwigluHalfGemm 512x2048";
    f.groups = {rocm::kTokGroupDefault, 0, 1, 2, 4, 8, 0x101, 0x102, 0x104};
    f.run = [b, rows](std::uint32_t g) {
      return rocm::W8A8SwigluHalfGemm(b->wg->p, b->wu->p, b->x->p,
                                      static_cast<__half*>(b->out->p), rows, m,
                                      k, nullptr, g);
    };
    f.clear = [b] { b->out->Clear(); };
    f.outputs = [b] {
      return std::vector<std::vector<std::uint8_t>>{b->out->Down()};
    };
    forms.push_back(f);
  }

  for (const Form& f : forms) {
    CheckForm(f, rows);
    if (bench)
      BenchForm(f);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (bench) {
      RunAll(argc > 2 ? static_cast<std::uint32_t>(std::stoul(argv[2])) : 4096,
             true);
      return 0;
    }
    for (const std::uint32_t rows : {96U, 1161U, 2049U, 4096U})
      RunAll(rows, false);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
