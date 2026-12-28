// The F16 routed-expert route's overflow guard (LaunchQwenMoeRoutedF16).
// Synthetic type-101 experts, no model file. Two weight sets:
//   small  the expert products stay far inside the F16 range at shift 0;
//   large  gate and up carry a 2^2 block scale, so the gate x up products
//          pass 65504 at shift 0 (checked on the float reference) but fit
//          at shift 8.
// Default (guard on, no SUPERROC_MOE_F16_SHIFT): both sets come back finite
// and within 3e-2 of a double reference on the first tokens. A 256-token
// case plants one overflowing token: every other token's bytes must not
// depend on how the call is split ({256} against {128,128}) and must equal a
// call where no token overflows. The same with a token that fits at no shift:
// it alone takes the grouped experts. With the argument "off" (run under
// SUPERROC_MOE_F16_GUARD=0) the large set must come back non-finite: that is
// the failure the guard exists for.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/models/qwen/moe/qwen_moe_prefill.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

using superroc::test::OrInf;

namespace {

void Expect(bool ok, const std::string& msg) {
  if (!ok) {
    std::cerr << "FAIL " << msg << "\n";
    std::exit(1);
  }
}

#define HIP_REQUIRE(expr)                                          \
  do {                                                             \
    const hipError_t err_ = (expr);                                \
    if (err_ != hipSuccess) {                                      \
      std::cerr << "FAIL hip " << hipGetErrorString(err_) << "\n"; \
      std::exit(1);                                                \
    }                                                              \
  } while (0)

struct DeviceBuf {
  void* p = nullptr;
  explicit DeviceBuf(std::size_t bytes) { HIP_REQUIRE(hipMalloc(&p, bytes)); }
  ~DeviceBuf() {
    const hipError_t e = hipFree(p);
    (void)e;
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
};

std::uint32_t Mix(std::uint32_t x) {
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return x;
}

constexpr int kHidden = 512;
constexpr int kFf = 256;
constexpr int kExperts = 8;
constexpr int kTokens = 128;
constexpr int kUsed = 2;
constexpr int kRefTokens = 4;
constexpr std::size_t kRowK = static_cast<std::size_t>(kHidden / 32) * 17;
constexpr std::size_t kRowFf = static_cast<std::size_t>(kFf / 32) * 17;
constexpr float kF16Max = 65504.0F;

// Random codes, one ue4m3 scale byte per 17-byte block.
std::vector<std::uint8_t> Fp4Tensor(std::size_t bytes, std::uint8_t scale,
                                    std::uint32_t seed) {
  std::vector<std::uint8_t> out(bytes);
  std::uint32_t s = seed;
  for (std::size_t i = 0; i < bytes; ++i) {
    s = Mix(s);
    out[i] = (i % 17 == 16) ? scale : static_cast<std::uint8_t>(s >> 24);
  }
  return out;
}

double RowDot(const std::uint8_t* row, const double* x, int k) {
  std::vector<float> w(static_cast<std::size_t>(k));
  superroc_fp4_dequant_row(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, row, w.data(), k);
  double acc = 0.0;
  for (int i = 0; i < k; ++i) {
    acc += static_cast<double>(w[static_cast<std::size_t>(i)]) * x[i];
  }
  return acc;
}

struct Case {
  std::vector<std::uint8_t> gate, up, down;
  std::vector<float> x, w;
  std::vector<int> ids;
  int n = 0;
  // Double reference: y for the first kRefTokens tokens, the largest
  // SwiGLU output and down output over every token, and those maxima per
  // token (the F16 stores hold the SwiGLU output and the down output).
  std::vector<double> ref;
  double act_max = 0.0;
  double down_max = 0.0;
  std::vector<double> token_act, token_down;
};

Case MakeCase(std::uint8_t pair_scale, std::uint32_t seed,
              int n_tokens = kTokens) {
  Case c;
  c.n = n_tokens;
  c.gate = Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf * kRowK,
                     pair_scale, seed + 1);
  c.up = Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf * kRowK, pair_scale,
                   seed + 2);
  c.down = Fp4Tensor(static_cast<std::size_t>(kExperts) * kHidden * kRowFf,
                     0x18 /* 2^-5 */, seed + 3);
  c.x.resize(static_cast<std::size_t>(n_tokens) * kHidden);
  std::uint32_t s = seed + 4;
  for (float& v : c.x) {
    s = Mix(s);
    v = static_cast<float>(static_cast<int>(s % 2001) - 1000) / 1000.0F;
  }
  c.ids.resize(static_cast<std::size_t>(n_tokens) * kUsed);
  c.w.resize(c.ids.size());
  for (int t = 0; t < n_tokens; ++t) {
    for (int u = 0; u < kUsed; ++u) {
      const std::size_t at = static_cast<std::size_t>(t) * kUsed + u;
      c.ids[at] = (t * kUsed + u) % kExperts;
      c.w[at] = 1.0F / static_cast<float>(u + 1);
    }
  }
  c.ref.assign(static_cast<std::size_t>(kRefTokens) * kHidden, 0.0);
  c.token_act.assign(static_cast<std::size_t>(n_tokens), 0.0);
  c.token_down.assign(static_cast<std::size_t>(n_tokens), 0.0);
  std::vector<double> xt(kHidden);
  std::vector<double> act(kFf);
  for (int t = 0; t < n_tokens; ++t) {
    for (int i = 0; i < kHidden; ++i) {
      // The route narrows the token rows to F16 first.
      xt[static_cast<std::size_t>(i)] = static_cast<double>(__half2float(
          __float2half(c.x[static_cast<std::size_t>(t) * kHidden + i])));
    }
    for (int u = 0; u < kUsed; ++u) {
      const std::size_t at = static_cast<std::size_t>(t) * kUsed + u;
      const std::size_t e = static_cast<std::size_t>(c.ids[at]);
      for (int r = 0; r < kFf; ++r) {
        const std::size_t row = e * kFf + static_cast<std::size_t>(r);
        const double g =
            RowDot(c.gate.data() + row * kRowK, xt.data(), kHidden);
        const double v = RowDot(c.up.data() + row * kRowK, xt.data(), kHidden);
        act[static_cast<std::size_t>(r)] = g / (1.0 + std::exp(-g)) * v;
        const double a = std::fabs(act[static_cast<std::size_t>(r)]);
        c.act_max = std::max(c.act_max, a);
        c.token_act[static_cast<std::size_t>(t)] =
            std::max(c.token_act[static_cast<std::size_t>(t)], a);
      }
      for (int i = 0; i < kHidden; ++i) {
        const std::size_t row = e * kHidden + static_cast<std::size_t>(i);
        const double d = RowDot(c.down.data() + row * kRowFf, act.data(), kFf);
        c.down_max = std::max(c.down_max, std::fabs(d));
        c.token_down[static_cast<std::size_t>(t)] =
            std::max(c.token_down[static_cast<std::size_t>(t)], std::fabs(d));
        if (t < kRefTokens) {
          c.ref[static_cast<std::size_t>(t) * kHidden + i] += c.w[at] * d;
        }
      }
    }
  }
  return c;
}

// Runs the route once over `count` tokens starting at `first`; returns its y
// (and the route's return code). `grouped` runs the grouped experts instead.
std::vector<float> RunRange(const Case& c, int first, int count, int* rc,
                            bool grouped = false) {
  DeviceBuf gate(c.gate.size());
  DeviceBuf up(c.up.size());
  DeviceBuf down(c.down.size());
  DeviceBuf x(static_cast<std::size_t>(count) * kHidden * sizeof(float));
  DeviceBuf ids(static_cast<std::size_t>(count) * kUsed * sizeof(int));
  DeviceBuf w(static_cast<std::size_t>(count) * kUsed * sizeof(float));
  DeviceBuf y(static_cast<std::size_t>(count) * kHidden * sizeof(float));
  HIP_REQUIRE(
      hipMemcpy(gate.p, c.gate.data(), c.gate.size(), hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(up.p, c.up.data(), c.up.size(), hipMemcpyHostToDevice));
  HIP_REQUIRE(
      hipMemcpy(down.p, c.down.data(), c.down.size(), hipMemcpyHostToDevice));
  HIP_REQUIRE(
      hipMemcpy(x.p, c.x.data() + static_cast<std::size_t>(first) * kHidden,
                static_cast<std::size_t>(count) * kHidden * sizeof(float),
                hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(ids.p,
                        c.ids.data() + static_cast<std::size_t>(first) * kUsed,
                        static_cast<std::size_t>(count) * kUsed * sizeof(int),
                        hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(w.p,
                        c.w.data() + static_cast<std::size_t>(first) * kUsed,
                        static_cast<std::size_t>(count) * kUsed * sizeof(float),
                        hipMemcpyHostToDevice));
  const auto launch = [&](const auto& route) {
    return route(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, gate.p, up.p, down.p,
                 static_cast<const float*>(x.p), static_cast<const int*>(ids.p),
                 static_cast<const float*>(w.p), count, kUsed, kExperts,
                 kHidden, kFf, static_cast<float*>(y.p), nullptr);
  };
  *rc = grouped ? launch(LaunchKatMoeRoutedGrouped)
                : launch([](const auto&... args) {
                    return LaunchQwenMoeRoutedF16(args...);
                  });
  HIP_REQUIRE(hipDeviceSynchronize());
  std::vector<float> out(static_cast<std::size_t>(count) * kHidden);
  HIP_REQUIRE(hipMemcpy(out.data(), y.p, out.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
  return out;
}

std::vector<float> RunRoute(const Case& c, int* rc) {
  return RunRange(c, 0, c.n, rc);
}

bool AllFinite(const std::vector<float>& v) {
  return std::all_of(v.begin(), v.end(),
                     [](float f) { return std::isfinite(f); });
}

double RelToRef(const Case& c, const std::vector<float>& y) {
  double diff = 0.0;
  double top = 0.0;
  for (std::size_t i = 0; i < c.ref.size(); ++i) {
    diff =
        std::max(diff, OrInf(std::fabs(static_cast<double>(y[i]) - c.ref[i])));
    top = std::max(top, std::fabs(c.ref[i]));
  }
  return top > 0.0 ? diff / top : 0.0;
}

// A scale byte of the first step set as the set in use writes it: the third
// has the first one's steps and a quarter of its scales.
std::uint8_t LargeScale(std::uint8_t first) {
  return superroc::core::CurrentFp4Steps() == 3 ? first + 0x10 : first;
}

// QwenMoeRowTail against the five passes it stands for: the routed sum, the
// shared expert, the residual, the RMS norm and its F16 rows. 2048 wide. With
// `plant`, a few token rows are scaled up: at 2^4 their products need the
// second pass at a larger shift, at 2^12 no shift is large enough.
void TailCase(int count, float plant, bool ready_half, bool with_norm,
              std::uint32_t seed) {
  constexpr int kWide = 2048;
  constexpr float kEps = 1e-6F;
  constexpr int kStep = 37;  // every 37th token is a planted one
  const std::size_t row_k = kWide / 32 * 17;
  const auto fill = [&seed](std::size_t n, float scale) {
    std::vector<float> v(n);
    for (float& f : v) {
      seed = Mix(seed);
      f = static_cast<float>(static_cast<int>(seed % 20001) - 10000) * 1e-4F *
          scale;
    }
    return v;
  };
  const std::size_t n = static_cast<std::size_t>(count) * kWide;
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> x = fill(n, 1.0F);
  for (int t = 0; t < count; ++t) {
    const float f = t % kStep == 5 ? plant : 0.0625F;
    for (int i = 0; i < kWide; ++i) {
      x[static_cast<std::size_t>(t) * kWide + i] *= f;
    }
  }
  std::vector<int> ids(static_cast<std::size_t>(count) * kUsed);
  std::vector<float> w(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    ids[i] = static_cast<int>(i % kExperts);
    w[i] = 1.0F / static_cast<float>(i % 3 + 1);
  }
  const auto load = [](const DeviceBuf& d, const auto& v) {
    HIP_REQUIRE(hipMemcpy(d.p, v.data(), v.size() * sizeof(v[0]),
                          hipMemcpyHostToDevice));
  };
  const auto read = [](const DeviceBuf& d, std::size_t size) {
    std::vector<std::uint8_t> v(size);
    HIP_REQUIRE(hipDeviceSynchronize());
    HIP_REQUIRE(hipMemcpy(v.data(), d.p, size, hipMemcpyDeviceToHost));
    return v;
  };
  const auto gate_host =
      Fp4Tensor(kExperts * kFf * row_k, LargeScale(0x30), seed + 1);
  const auto up_host =
      Fp4Tensor(kExperts * kFf * row_k, LargeScale(0x30), seed + 2);
  const auto down_host = Fp4Tensor(
      static_cast<std::size_t>(kExperts) * kWide * kRowFf, 0x18, seed + 3);
  const auto shared_host = fill(n, 3.0F);
  const auto hidden_host = fill(n, 40.0F);
  const auto norm_host = fill(kWide, 2.0F);
  DeviceBuf gate(gate_host.size()), up(up_host.size()), down(down_host.size());
  DeviceBuf d_x(bytes), d_half(n * 2), d_ids(ids.size() * 4), d_w(w.size() * 4);
  DeviceBuf y(bytes), shared(bytes), hidden(bytes), norm(kWide * 4);
  DeviceBuf normed(bytes), out(n * 2), tail_hidden(bytes), tail_out(n * 2);
  load(gate, gate_host);
  load(up, up_host);
  load(down, down_host);
  load(d_x, x);
  load(d_ids, ids);
  load(d_w, w);
  load(shared, shared_host);
  load(hidden, hidden_host);
  load(tail_hidden, hidden_host);
  load(norm, norm_host);
  HIP_REQUIRE(hipMemset(tail_out.p, 0x5A, n * 2));
  superroc::hip::LaunchFloatToFp16(static_cast<const float*>(d_x.p), d_half.p,
                                   n, nullptr);

  const auto run = [&](float* sum, QwenMoeRowTail* tail) {
    return LaunchQwenMoeRoutedF16(
        SUPERROC_FP4_Q4_0_ROCMFP4_FAST, gate.p, up.p, down.p,
        tail != nullptr && tail->x_half != nullptr
            ? nullptr
            : static_cast<const float*>(d_x.p),
        static_cast<const int*>(d_ids.p), static_cast<const float*>(d_w.p),
        count, kUsed, kExperts, kWide, kFf, sum, nullptr, tail);
  };
  Expect(run(static_cast<float*>(y.p), nullptr) == SUPERROC_FP4_OK,
         "tail case taken");

  QwenMoeRowTail tail;
  tail.x_half = ready_half ? d_half.p : nullptr;
  tail.shared = static_cast<const float*>(shared.p);
  tail.hidden = static_cast<float*>(tail_hidden.p);
  tail.next_norm = with_norm ? static_cast<const float*>(norm.p) : nullptr;
  tail.next_half = with_norm ? tail_out.p : nullptr;
  tail.eps = kEps;
  const int rc = run(nullptr, &tail);
  // Gate times up grows with the square of the input: 16 fits at a larger
  // shift, 256 at none.
  Expect(rc == (plant >= 256.0F ? 1 : SUPERROC_FP4_OK),
         "tokens are left only when no shift fits them");
  Expect(tail.partial == (rc == 1), "the tail says when tokens are left");
  if (rc == 1) {
    // The planted tokens are left as they were, everything else is done. The
    // grouped experts give the sums of those.
    const std::vector<std::uint8_t> now = read(tail_hidden, bytes);
    for (int t = 0; t < count; ++t) {
      const std::size_t at = static_cast<std::size_t>(t) * kWide;
      Expect((std::memcmp(now.data() + at * 4, hidden_host.data() + at,
                          kWide * 4) == 0) == (t % kStep == 5),
             "only the planted tokens keep their residual rows");
    }
    DeviceBuf grouped(bytes);
    Expect(
        LaunchKatMoeRoutedGrouped(
            SUPERROC_FP4_Q4_0_ROCMFP4_FAST, gate.p, up.p, down.p,
            static_cast<const float*>(d_x.p), static_cast<const int*>(d_ids.p),
            static_cast<const float*>(d_w.p), count, kUsed, kExperts, kWide,
            kFf, static_cast<float*>(grouped.p), nullptr) == SUPERROC_FP4_OK,
        "the grouped experts run");
    HIP_REQUIRE(hipDeviceSynchronize());
    Expect(LaunchQwenMoeRowTail(static_cast<const float*>(grouped.p), tail,
                                count, kWide, nullptr) == SUPERROC_FP4_OK,
           "the tail of the tokens left");
    HIP_REQUIRE(hipDeviceSynchronize());
  }

  auto* d_hidden = static_cast<float*>(hidden.p);
  auto* d_y = static_cast<float*>(y.p);
  superroc::hip::LaunchBatchedResidualAdd(
      d_y, static_cast<const float*>(shared.p), d_y, count, kWide, nullptr);
  superroc::hip::LaunchBatchedResidualAdd(d_hidden, d_y, d_hidden, count, kWide,
                                          nullptr);
  Expect(read(hidden, bytes) == read(tail_hidden, bytes),
         "tail residual rows equal the separate passes");
  if (with_norm) {
    superroc::hip::LaunchBatchedRMSNorm(
        d_hidden, static_cast<const float*>(norm.p),
        static_cast<float*>(normed.p), nullptr, count, kWide, kEps, nullptr);
    superroc::hip::LaunchFloatToFp16(static_cast<const float*>(normed.p), out.p,
                                     n, nullptr);
    Expect(read(out, n * 2) == read(tail_out, n * 2),
           "tail norm rows equal the separate passes");
  }
  // Rows that are ready, without a shared expert: an attention output.
  load(hidden, hidden_host);
  load(tail_hidden, hidden_host);
  QwenMoeRowTail plain = tail;
  plain.shared = nullptr;
  plain.partial = false;
  Expect(LaunchQwenMoeRowTail(static_cast<const float*>(shared.p), plain, count,
                              kWide, nullptr) == SUPERROC_FP4_OK,
         "plain tail");
  superroc::hip::LaunchBatchedResidualAdd(d_hidden,
                                          static_cast<const float*>(shared.p),
                                          d_hidden, count, kWide, nullptr);
  Expect(read(hidden, bytes) == read(tail_hidden, bytes),
         "plain tail residual rows equal the separate pass");
  if (with_norm) {
    superroc::hip::LaunchBatchedRMSNorm(
        d_hidden, static_cast<const float*>(norm.p),
        static_cast<float*>(normed.p), nullptr, count, kWide, kEps, nullptr);
    superroc::hip::LaunchFloatToFp16(static_cast<const float*>(normed.p), out.p,
                                     n, nullptr);
    Expect(read(out, n * 2) == read(tail_out, n * 2),
           "plain tail norm rows equal the separate passes");
  }
  std::cout << "tail tokens=" << count << " plant=" << plant << " rc=" << rc
            << " ready_half=" << ready_half << " norm=" << with_norm
            << " equal\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  const bool guard_off = argc > 1 && std::string(argv[1]) == "off";
  const char* shift_env = std::getenv("SUPERROC_MOE_F16_SHIFT");
  Expect(shift_env == nullptr, "run without SUPERROC_MOE_F16_SHIFT");

  // A 35B-A3B layer: 8 of 256 experts, 2048 wide, 512 inside, one shared
  // expert. The route and the shared expert beside it need less than half of
  // the grouped route's memory at every pass size.
  Expect(QwenMoeRoutedF16ScratchHeldBytes() == 0, "nothing held at the start");
  for (int tokens = 512; tokens <= 4096; tokens *= 2) {
    const std::size_t grouped =
        KatMoeGroupedScratchBytes(tokens, 8, 256, 2048, 512, 512);
    const std::size_t f16 =
        QwenMoeRoutedF16ScratchBytes(tokens, 8, 256, 2048, 512);
    const std::size_t shared =
        KatMoeGroupedScratchBytes(tokens, 1, 1, 2048, 512, 512);
    std::cout << "scratch bytes, pass " << tokens << ": grouped " << grouped
              << ", F16 " << f16 << " with the shared expert " << f16 + shared
              << "\n";
    Expect(2 * (f16 + shared) < grouped, "the F16 route needs less memory");
  }

  const Case small = MakeCase(0x18 /* 2^-5 */, 0x51A0u);
  const std::uint8_t large_scale = LargeScale(0x50);  // 2^2
  const Case large = MakeCase(large_scale, 0x51B0u);
  std::cout << "small act_max=" << small.act_max
            << " down_max=" << small.down_max << "\n"
            << "large act_max=" << large.act_max
            << " down_max=" << large.down_max << "\n";
  Expect(small.act_max < kF16Max / 16 && small.down_max < kF16Max / 16,
         "small case stays inside F16 at shift 0");
  Expect(large.act_max > kF16Max, "large case overflows F16 at shift 0");
  Expect(
      large.act_max < kF16Max * 256 / 4 && large.down_max < kF16Max * 256 / 4,
      "large case fits at shift 8");

  // What a load takes is all that the passes need: with it no request has to ask
  // for memory. A size that cannot fit is refused in words of its own.
  Expect(!ReserveQwenMoeRoutedF16Scratch(1 << 20, kUsed, kExperts, 1 << 20,
                                         kFf),
         "more than the machine has is refused");
  Expect(ReserveQwenMoeRoutedF16Scratch(kTokens, kUsed, kExperts, kHidden, kFf),
         "the scratch of the route is taken before the first pass");
  const std::size_t reserved = QwenMoeRoutedF16ScratchHeldBytes();
  Expect(ReserveKatMoeGroupedScratch(4096, 1, 1, 2048, 512),
         "and that of the shared expert beside it");
  Expect(KatMoeGroupedScratchHeldBytes() ==
             KatMoeGroupedScratchBytes(4096, 1, 1, 2048, 512, 512),
         "the shared expert's part is the one a session is planned with");
  Expect(std::string(QwenMoePassError("x failed", SUPERROC_FP4_ERR_MEMORY)
                         .what()) == "x failed: out of memory",
         "an error names missing memory");
  Expect(std::string(QwenMoePassError("x failed", SUPERROC_FP4_ERR_HIP)
                         .what()) == "x failed",
         "and only that");

  int rc = -1;
  const std::vector<float> ys = RunRoute(small, &rc);
  Expect(rc == SUPERROC_FP4_OK, "small case taken");
  Expect(QwenMoeRoutedF16ScratchHeldBytes() == reserved,
         "a pass after that asks for nothing more");
  Expect(
      QwenMoeRoutedF16ScratchHeldBytes() ==
          QwenMoeRoutedF16ScratchBytes(kTokens, kUsed, kExperts, kHidden, kFf),
      "the size a session is planned with is the size allocated");
  Expect(AllFinite(ys), "small case finite");
  const double rel_small = RelToRef(small, ys);
  std::cout << "small rel_vs_ref=" << rel_small << "\n";
  Expect(rel_small <= 3.0e-2, "small case matches the reference");

  const std::vector<float> yl = RunRoute(large, &rc);
  Expect(rc == SUPERROC_FP4_OK, "large case taken");
  if (guard_off) {
    std::cout << "large (guard off) finite=" << AllFinite(yl) << "\n";
    Expect(!AllFinite(yl), "large case overflows with the guard off");
    std::cout << "PASS moe_f16_guard off\n";
    return 0;
  }
  Expect(AllFinite(yl), "large case finite with the guard");
  const double rel_large = RelToRef(large, yl);
  std::cout << "large rel_vs_ref=" << rel_large << "\n";
  Expect(rel_large <= 3.0e-2, "large case matches the reference");
  // A second call with the same inputs gives the same bits (the guard's
  // rerun leaves no state behind).
  const std::vector<float> yl2 = RunRoute(large, &rc);
  Expect(rc == SUPERROC_FP4_OK &&
             std::memcmp(yl.data(), yl2.data(), yl.size() * sizeof(float)) == 0,
         "large case repeats bit for bit");
  const std::vector<float> ys2 = RunRoute(small, &rc);
  Expect(rc == SUPERROC_FP4_OK &&
             std::memcmp(ys.data(), ys2.data(), ys.size() * sizeof(float)) == 0,
         "small case repeats bit for bit after an overflowing call");

  // Partition invariance of the row-local retry. One token is scaled up so
  // its SwiGLU output overflows the F16 store at shift 0; every other token
  // is scaled down so it cannot. The retry reruns the GEMMs over the whole
  // call but the sum kernel rewrites only the overflowing token, so the
  // other tokens' bytes must not depend on how the call was split -- and
  // must equal what a call with no overflow at all produces for the same
  // rows (that first pass is the code the guard did not change).
  const Case base = MakeCase(large_scale, 0x51C0u, 2 * kTokens);
  int t0 = 0;
  for (int t = 1; t < base.n; ++t) {
    if (base.token_act[static_cast<std::size_t>(t)] >
        base.token_act[static_cast<std::size_t>(t0)]) {
      t0 = t;
    }
  }
  float plant = 1.0F;
  for (int e = 0; e < 12; ++e) {
    const double v =
        base.token_act[static_cast<std::size_t>(t0)] * plant * plant;
    if (v > 4.0 * kF16Max)
      break;
    plant *= 2.0F;
  }
  const double planted =
      base.token_act[static_cast<std::size_t>(t0)] * plant * plant;
  const double planted_down =
      base.token_down[static_cast<std::size_t>(t0)] * plant * plant;
  std::cout << "partition plant token=" << t0 << " scale=" << plant
            << " act=" << planted << " down=" << planted_down << "\n";
  Expect(planted > 4.0 * kF16Max &&
             std::max(planted, planted_down) < kF16Max * 256,
         "planted token overflows shift 0 and fits shift 8");
  float shrink = 1.0F;
  bool shrink_ok = false;
  for (int e = 4; e <= 16 && !shrink_ok; e += 2) {
    shrink = std::ldexp(1.0F, -e);
    shrink_ok = true;
    for (int t = 0; t < base.n && shrink_ok; ++t) {
      if (t == t0)
        continue;
      const double f = static_cast<double>(shrink) * shrink;
      if (base.token_act[static_cast<std::size_t>(t)] * f >= kF16Max / 4 ||
          base.token_down[static_cast<std::size_t>(t)] * f >= kF16Max / 4) {
        shrink_ok = false;
      }
    }
  }
  Expect(shrink_ok, "unplanted tokens fit F16 at shift 0 when shrunk");
  Case planted_case = base;
  Case quiet_case = base;
  for (int t = 0; t < base.n; ++t) {
    const float f = (t == t0) ? plant : shrink;
    for (int i = 0; i < kHidden; ++i) {
      const std::size_t at = static_cast<std::size_t>(t) * kHidden + i;
      planted_case.x[at] = base.x[at] * f;
      quiet_case.x[at] = base.x[at] * shrink;
    }
  }
  const std::vector<float> whole = RunRoute(planted_case, &rc);
  Expect(rc == SUPERROC_FP4_OK, "planted whole call taken");
  const std::vector<float> quiet = RunRoute(quiet_case, &rc);
  Expect(rc == SUPERROC_FP4_OK && AllFinite(quiet),
         "quiet call stays finite without a retry");
  const std::vector<float> half_a = RunRange(planted_case, 0, kTokens, &rc);
  Expect(rc == SUPERROC_FP4_OK, "planted first half taken");
  const std::vector<float> half_b =
      RunRange(planted_case, kTokens, kTokens, &rc);
  Expect(rc == SUPERROC_FP4_OK, "planted second half taken");
  Expect(half_a.size() + half_b.size() == whole.size(),
         "split covers the whole call");
  std::vector<float> joined(whole.size());
  std::memcpy(joined.data(), half_a.data(), half_a.size() * sizeof(float));
  std::memcpy(joined.data() + half_a.size(), half_b.data(),
              half_b.size() * sizeof(float));
  Expect(std::memcmp(whole.data(), joined.data(),
                     whole.size() * sizeof(float)) == 0,
         "planted rows identical across {256} and {128,128}");
  bool quiet_bytes = true;
  for (int t = 0; t < base.n && quiet_bytes; ++t) {
    if (t == t0)
      continue;
    const std::size_t at = static_cast<std::size_t>(t) * kHidden;
    quiet_bytes =
        std::memcmp(whole.data() + at, quiet.data() + at,
                    static_cast<std::size_t>(kHidden) * sizeof(float)) == 0;
  }
  Expect(quiet_bytes, "unplanted rows keep the no-overflow bytes");
  bool t0_finite = true;
  for (int i = 0; i < kHidden; ++i) {
    t0_finite =
        t0_finite &&
        std::isfinite(whole[static_cast<std::size_t>(t0) * kHidden + i]);
  }
  Expect(t0_finite, "planted token retried until finite");

  // A token that overflows at every shift takes the grouped experts, and it
  // alone: the others keep the bytes of the call without it.
  const auto row_equal = [](const std::vector<float>& a, int ta,
                            const std::vector<float>& b, int tb) {
    return std::memcmp(a.data() + static_cast<std::size_t>(ta) * kHidden,
                       b.data() + static_cast<std::size_t>(tb) * kHidden,
                       static_cast<std::size_t>(kHidden) * sizeof(float)) == 0;
  };
  const auto beyond = [&](int t) {
    float f = 1.0F;
    while (base.token_act[static_cast<std::size_t>(t)] * f * f <
           4.0 * 256.0 * kF16Max) {
      f *= 2.0F;
    }
    Expect(f <= 4096.0F, "the scaled row still fits F16");
    return f;
  };
  Case beyond_case = quiet_case;
  Case all_beyond = base;
  for (int t = 0; t < base.n; ++t) {
    const float f = beyond(t);
    for (int i = 0; i < kHidden; ++i) {
      const std::size_t at = static_cast<std::size_t>(t) * kHidden + i;
      all_beyond.x[at] = base.x[at] * f;
      if (t == t0)
        beyond_case.x[at] = base.x[at] * f;
    }
  }
  const std::vector<float> with = RunRoute(beyond_case, &rc);
  Expect(rc == SUPERROC_FP4_OK, "a call with a token beyond F16 is taken");
  const std::vector<float> alone =
      RunRange(beyond_case, t0, 1, &rc, /*grouped=*/true);
  Expect(rc == SUPERROC_FP4_OK && AllFinite(alone), "the grouped experts run");
  Expect(row_equal(with, t0, alone, 0),
         "a token beyond F16 gets what the grouped experts give it alone");
  for (int t = 0; t < base.n; ++t) {
    Expect(t == t0 || row_equal(with, t, quiet, t),
           "the tokens beside it keep their bytes");
  }
  for (const int first : {0, kTokens}) {
    const std::vector<float> half = RunRange(beyond_case, first, kTokens, &rc);
    Expect(rc == SUPERROC_FP4_OK, "half a call with it is taken");
    for (int t = 0; t < kTokens; ++t) {
      Expect(row_equal(half, t, with, first + t),
             "its call may be split without a change");
    }
  }
  // More such tokens than one gathered call holds.
  const std::vector<float> every = RunRoute(all_beyond, &rc);
  Expect(rc == SUPERROC_FP4_OK, "a call of tokens beyond F16 is taken");
  const std::vector<float> every_grouped =
      RunRange(all_beyond, 0, all_beyond.n, &rc, /*grouped=*/true);
  Expect(rc == SUPERROC_FP4_OK && AllFinite(every_grouped) &&
             std::memcmp(every.data(), every_grouped.data(),
                         every.size() * sizeof(float)) == 0,
         "all of them get what the grouped experts give");
  const std::vector<float> quiet2 = RunRoute(quiet_case, &rc);
  Expect(
      rc == SUPERROC_FP4_OK && std::memcmp(quiet.data(), quiet2.data(),
                                           quiet.size() * sizeof(float)) == 0,
      "a later call is not touched by it");

  int seen = 0;
  for (const float scale : {0.0625F, 1.0F, 16.0F, 256.0F, 4096.0F}) {
    TailCase(131 + 64 * seen, scale, seen % 2 == 0, true, 0x71B0u + seen);
    ++seen;
  }
  TailCase(2048, 16.0F, true, false, 0x71C0u);
  TailCase(2048, 1.0F, true, true, 0x71C1u);
  std::cout << "PASS moe_f16_guard\n";
  return 0;
}
