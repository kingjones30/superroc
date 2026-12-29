// ROCmFP5 (file type 141, 5.25 bits) routed experts of Inkling 2: the wide
// decode route (InkMoeWideGatePlan + InkMoeWideDown) and the prompt route
// (InkMoeF16Pipeline) with 141 weights, beside the same routes with 136
// (fine) and Q8_0, on fixed-seed synthetic weights (no model file):
//  - host checks: the FP5 scale byte against an independent formula, and the
//    FP5 code of a block against a direct decode and against the kernels'
//    spread-and-code pair;
//  - the wide decode route for rows 1 to 8 against a double reference: the
//    gate stage's Q8_1 h (hq, hd) and the down stage's y;
//  - one row = many rows, bit for bit: row 0's h and y do not depend on the
//    row count of the pass;
//  - the union route (the slow production path) with 141 weights;
//  - one flipped weight byte must break the check;
//  - type 136 beside it: the same checks with the fine weights, unchanged;
//  - the prompt route for rows 9, 64 and 600 against a double reference over
//    the F16 weights the kernel decodes;
//  - timings of the 141, 136 and Q8_0 routes at 1, 4 and 600 rows.
// Exit 0 pass, 1 fail.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/inkling2/hip/inkling2_prefill.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  std::fprintf(stderr, "FAIL inkling2-moe-wide-five-test built without HIP\n");
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

void Report(const std::string& cas, bool pass, const std::string& numbers) {
  std::printf("%s %s: %s\n", pass ? "PASS" : "FAIL", cas.c_str(),
              numbers.c_str());
  if (!pass) {
    g_fail = 1;
  }
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::fprintf(stderr, "FAIL hip %s code=%d (%s)\n", what,
               static_cast<int>(err), hipGetErrorString(err));
  g_fail = 1;
  return false;
}

// A device buffer that owns its memory. The weights are uploaded into it
// before any launch: no host pointer ever reaches a GPU call.
template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* p = nullptr;
    if (hipMalloc(&p, bytes()) != hipSuccess) {
      p = nullptr;
    }
    data_ = static_cast<T*>(p);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  T* get() const noexcept { return data_; }
  bool ok() const noexcept { return data_ != nullptr; }
  std::size_t count() const noexcept { return count_; }
  std::size_t bytes() const noexcept { return count_ * sizeof(T); }
  bool Upload(const std::vector<T>& host) {
    if (!ok() || host.size() != count_) {
      return false;
    }
    return hipMemcpy(data_, host.data(), bytes(), hipMemcpyHostToDevice) ==
           hipSuccess;
  }
  bool Read(std::vector<T>& host) const {
    host.assign(count_, T{});
    if (!ok()) {
      return false;
    }
    return hipMemcpy(host.data(), data_, bytes(), hipMemcpyDeviceToHost) ==
           hipSuccess;
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

constexpr int kHidden = 2304;
constexpr int kFf = 1152;
constexpr int kUsed = 8;
constexpr int kExperts = 16;
constexpr float kBeta = 4.0F;
constexpr float kLinearBeta = 25.0F;
constexpr int kGateBlocks = kHidden / 32;  // 72 blocks a gate or up row
constexpr int kDownBlocks = kFf / 32;      // 36 blocks a down row

// The weight kinds the routes take.
enum Kind { kFive = 0, kFine = 1, kQ8 = 2 };

struct KindInfo {
  Kind kind;
  int qtype;             // the SUPERROC_FP4_* type of the route
  std::size_t gate_row;  // bytes of a gate or up row
  std::size_t down_row;  // bytes of a down row
  int block_bytes;       // bytes of one block
  const char* name;
};

constexpr KindInfo kKinds[3] = {
    {kFive, SUPERROC_FP4_Q5_0_ROCMFP5, 1512, 756, 21, "141"},
    {kFine, SUPERROC_FP4_Q4_0_ROCMFP4_FINE, 1296, 648, 18, "136"},
    {kQ8, SUPERROC_FP4_Q8_0, 2448, 1224, 34, "q8_0"},
};

// The F16 value of a float, as the kernel's F16 planes hold it.
double ToF16(double v) {
  return static_cast<double>(__half2float(__float2half(static_cast<float>(v))));
}

// The gated activation, in the order of the kernels' wide_situ.
double Situ(double g, double u) {
  const double s = 1.0 / (1.0 + std::exp(-g));
  const double a = static_cast<double>(kBeta) * std::tanh(g / kBeta);
  const double v =
      static_cast<double>(kLinearBeta) * std::tanh(u / kLinearBeta);
  return a * s * v;
}

// The 32 weights of one block, in double. FP5: the code of the block times
// its one scale. Fine: the codebook step times the scale of the half. Q8_0:
// the int8 code times the block's half scale.
void DecodeBlock(Kind k, const std::uint8_t* blk, double* w) {
  if (k == kFive) {
    const double s = superroc::core::Fp5ScaleOf(blk[20]);
    for (int i = 0; i < 32; ++i) {
      const int low = i < 16 ? (blk[i] & 15) : (blk[i - 16] >> 4);
      const int fifth = (blk[16 + (i >> 3)] >> (i & 7)) & 1;
      w[i] = static_cast<double>(2 * (low | (fifth << 4)) - 31) * s;
    }
  } else if (k == kFine) {
    const double lo = superroc_fp4_fine_half(blk[16]);
    const double hi = superroc_fp4_fine_half(blk[17]);
    for (int i = 0; i < 32; ++i) {
      const int nib = i < 16 ? (blk[i] & 15) : (blk[i - 16] >> 4);
      const int step =
          superroc_fp4_rocmfp4_code(static_cast<std::uint32_t>(nib));
      w[i] = static_cast<double>(step) * (i < 16 ? lo : hi);
    }
  } else {
    std::uint16_t bits = 0;
    std::memcpy(&bits, blk, 2);
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    const double s = __half2float(h);
    for (int i = 0; i < 32; ++i) {
      w[i] = static_cast<double>(static_cast<std::int8_t>(blk[2 + i])) * s;
    }
  }
}

// The F16 weight of one element, as the prompt route's F16 decode produces
// it: FP5 (2u - 31) * s as one fused product, fine the codebook step times
// the half's scale, Q8_0 the int8 code times the block's half scale.
double F16Weight(Kind k, const std::uint8_t* blk, int i) {
  if (k == kFive) {
    const int low = i < 16 ? (blk[i] & 15) : (blk[i - 16] >> 4);
    const int fifth = (blk[16 + (i >> 3)] >> (i & 7)) & 1;
    const int u = low | (fifth << 4);
    const float s = superroc::core::Fp5ScaleOf(blk[20]);
    const float two = __half2float(__float2half(2.0F * s));
    const float bias = __half2float(__float2half(-31.0F * s));
    return ToF16(static_cast<double>(u) * static_cast<double>(two) +
                 static_cast<double>(bias));
  }
  if (k == kFine) {
    const int nib = i < 16 ? (blk[i] & 15) : (blk[i - 16] >> 4);
    const int step = superroc_fp4_rocmfp4_code(static_cast<std::uint32_t>(nib));
    const float scale = ToF16(i < 16 ? superroc_fp4_fine_half(blk[16])
                                     : superroc_fp4_fine_half(blk[17]));
    return ToF16(static_cast<double>(step) * static_cast<double>(scale));
  }
  std::uint16_t bits = 0;
  std::memcpy(&bits, blk, 2);
  __half h;
  std::memcpy(&h, &bits, sizeof(h));
  const double s = __half2float(h);
  return ToF16(static_cast<double>(static_cast<std::int8_t>(blk[2 + i])) * s);
}

// The dot of one weight row with an activation, in double.
double DotRow(Kind k, const std::uint8_t* row, int nblocks, const double* act) {
  double acc = 0.0;
  double w[32];
  for (int b = 0; b < nblocks; ++b) {
    DecodeBlock(k, row + static_cast<std::size_t>(b) * kKinds[k].block_bytes,
                w);
    for (int i = 0; i < 32; ++i) {
      acc += w[i] * act[b * 32 + i];
    }
  }
  return acc;
}

// The F16 dot of one weight row with an F16 activation, in double.
double DotRowF16(Kind k, const std::uint8_t* row, int nblocks,
                 const double* act) {
  double acc = 0.0;
  for (int b = 0; b < nblocks; ++b) {
    const std::uint8_t* blk =
        row + static_cast<std::size_t>(b) * kKinds[k].block_bytes;
    for (int i = 0; i < 32; ++i) {
      acc += F16Weight(k, blk, i) * act[b * 32 + i];
    }
  }
  return acc;
}

// The Q8_1 quantization of one group of 32 values, as the kernels do it: the
// value with the largest magnitude (the lowest index on a tie) sets the
// scale, and the scale keeps that value's sign.
void QuantGroup(const double* v, std::int8_t* hq, float* hd) {
  int best = 0;
  double m = std::fabs(v[0]);
  for (int i = 1; i < 32; ++i) {
    const double a = std::fabs(v[i]);
    if (a > m) {
      m = a;
      best = i;
    }
  }
  const double maxv = v[best];
  const double dd = (m > 0.0) ? maxv / 127.0 : 0.0;
  const double id = (dd != 0.0) ? 1.0 / dd : 0.0;
  for (int i = 0; i < 32; ++i) {
    hq[i] = static_cast<std::int8_t>(std::round(v[i] * id));
  }
  *hd = static_cast<float>(dd);
}

// One row's activation Q8_1, seeded by the row alone, so a row's inputs are
// the same in every row-count pass.
void FillRowAct(int r, std::vector<std::int8_t>& xq, std::vector<float>& xd) {
  std::mt19937 lrng(0x5000u + static_cast<unsigned>(r));
  std::uniform_real_distribution<float> vdist(-2.0F, 2.0F);
  const std::size_t blocks = static_cast<std::size_t>(kHidden) / 32;
  const std::size_t base = static_cast<std::size_t>(r) * blocks;
  for (std::size_t b = 0; b < blocks; ++b) {
    float amax = 0.0F;
    float vals[32];
    for (int i = 0; i < 32; ++i) {
      vals[i] = vdist(lrng);
      amax = std::max(amax, std::fabs(vals[i]));
    }
    if (amax == 0.0F) {
      amax = 1.0F;
    }
    xd[base + b] = amax / 127.0F;
    for (int i = 0; i < 32; ++i) {
      xq[(base + b) * 32 + i] =
          static_cast<std::int8_t>(std::lround(vals[i] / xd[base + b]));
    }
  }
}

// Row r of the shared id/weight design, seeded by r alone: expert 3 in every
// row (so every row's y depends on it), the rest from a pool of nine, so
// experts 10..15 stay unused.
void RowIds(int r, std::vector<int>& ids, std::vector<float>& wts, int n_used) {
  static const int kPool[9] = {0, 1, 2, 4, 5, 6, 7, 8, 9};
  std::mt19937 lrng(0x5100u + static_cast<unsigned>(r));
  std::uniform_real_distribution<float> wdist(0.05F, 1.0F);
  float sum = 0.0F;
  for (int j = 0; j < n_used; ++j) {
    ids[static_cast<std::size_t>(r) * n_used + j] =
        (j == 0) ? 3 : kPool[(r + j) % 9];
    const float w = wdist(lrng);
    wts[static_cast<std::size_t>(r) * n_used + j] = w;
    sum += w;
  }
  for (int j = 0; j < n_used; ++j) {
    wts[static_cast<std::size_t>(r) * n_used + j] /= sum;
  }
}

// The weights of one kind: experts of 2 * kFf gate/up rows and kHidden down
// rows. The FP5 scale bytes are random in 1..126, the fine scale bytes in
// 1..255, the Q8_0 half scales random bytes.
void FillWeights(const KindInfo& info, std::mt19937& rng,
                 std::vector<std::uint8_t>& gate_up,
                 std::vector<std::uint8_t>& down) {
  const std::size_t bb = static_cast<std::size_t>(info.block_bytes);
  const std::size_t gate_row = info.gate_row;
  const std::size_t down_row = info.down_row;
  gate_up.assign(static_cast<std::size_t>(kExperts) * 2 * kFf * gate_row, 0);
  down.assign(static_cast<std::size_t>(kExperts) * kHidden * down_row, 0);
  std::uniform_int_distribution<int> bdist(0, 255);
  std::uniform_int_distribution<int> sdist(1, 126);
  std::uniform_int_distribution<int> fdist(1, 255);
  for (int e = 0; e < kExperts; ++e) {
    for (int pass = 0; pass < 2; ++pass) {
      const std::size_t rows = pass == 0 ? 2 * kFf : kHidden;
      const std::size_t row_bytes = pass == 0 ? gate_row : down_row;
      std::vector<std::uint8_t>& dst = pass == 0 ? gate_up : down;
      const std::size_t base = static_cast<std::size_t>(e) * rows * row_bytes;
      for (std::size_t b = 0; b < rows * (row_bytes / bb); ++b) {
        std::uint8_t* blk = dst.data() + base + b * bb;
        if (info.kind == kFive) {
          for (int i = 0; i < 20; ++i) {
            blk[i] = static_cast<std::uint8_t>(bdist(rng));
          }
          blk[20] = static_cast<std::uint8_t>(sdist(rng));
        } else if (info.kind == kFine) {
          for (int i = 0; i < 16; ++i) {
            blk[i] = static_cast<std::uint8_t>(bdist(rng));
          }
          blk[16] = static_cast<std::uint8_t>(fdist(rng));
          blk[17] = static_cast<std::uint8_t>(fdist(rng));
        } else {
          // A Q8_0 block: a half scale and 32 int8 codes.
          const std::uint16_t hb = static_cast<std::uint16_t>(bdist(rng));
          blk[0] = static_cast<std::uint8_t>(hb & 0xffu);
          blk[1] = static_cast<std::uint8_t>(hb >> 8);
          for (int i = 0; i < 32; ++i) {
            blk[2 + i] = static_cast<std::uint8_t>(bdist(rng));
          }
        }
      }
    }
  }
}

// The double reference of the wide decode route: the gate stage's h (the
// situated values), its Q8_1 form, the down stage's partials and the routed
// sum over the slots.
struct RefWide {
  std::vector<std::vector<double>> h;        // [pair][kFf]
  std::vector<std::vector<std::int8_t>> hq;  // [pair][kFf]
  std::vector<std::vector<float>> hd;        // [pair][kFf / 32]
  std::vector<std::vector<double>> partial;  // [pair][kHidden]
  std::vector<double> y;                     // [rows * kHidden]
};

RefWide RefWideRoute(const KindInfo& info,
                     const std::vector<std::uint8_t>& gate_up,
                     const std::vector<std::uint8_t>& down,
                     const std::vector<int>& ids, const std::vector<float>& wts,
                     const std::vector<std::int8_t>& xq,
                     const std::vector<float>& xd, int rows) {
  RefWide ref;
  const int pairs = rows * kUsed;
  ref.h.resize(static_cast<std::size_t>(pairs));
  ref.hq.resize(static_cast<std::size_t>(pairs));
  ref.hd.resize(static_cast<std::size_t>(pairs));
  ref.partial.resize(static_cast<std::size_t>(pairs));
  std::vector<double> act(static_cast<std::size_t>(kHidden));
  std::vector<double> hact(static_cast<std::size_t>(kFf));
  for (int r = 0; r < rows; ++r) {
    for (int i = 0; i < kHidden; ++i) {
      act[static_cast<std::size_t>(i)] =
          static_cast<double>(xq[static_cast<std::size_t>(r) * kHidden + i]) *
          static_cast<double>(
              xd[static_cast<std::size_t>(r) * (kHidden / 32) + i / 32]);
    }
    for (int s = 0; s < kUsed; ++s) {
      const int f = r * kUsed + s;
      const int e = ids[static_cast<std::size_t>(f)];
      std::vector<double>& h = ref.h[static_cast<std::size_t>(f)];
      h.assign(static_cast<std::size_t>(kFf), 0.0);
      for (int j = 0; j < kFf; ++j) {
        const double g = DotRow(
            info.kind,
            gate_up.data() +
                (static_cast<std::size_t>(e) * 2 * kFf + j) * info.gate_row,
            kGateBlocks, act.data());
        const double u = DotRow(
            info.kind,
            gate_up.data() + (static_cast<std::size_t>(e) * 2 * kFf + kFf + j) *
                                 info.gate_row,
            kGateBlocks, act.data());
        h[static_cast<std::size_t>(j)] = Situ(g, u);
      }
      std::vector<std::int8_t>& hq = ref.hq[static_cast<std::size_t>(f)];
      std::vector<float>& hd = ref.hd[static_cast<std::size_t>(f)];
      hq.assign(static_cast<std::size_t>(kFf), 0);
      hd.assign(static_cast<std::size_t>(kFf / 32), 0.0F);
      for (int b = 0; b < kFf / 32; ++b) {
        QuantGroup(h.data() + b * 32, hq.data() + b * 32, hd.data() + b);
      }
      // The down stage with the reference's own h.
      for (int j = 0; j < kFf; ++j) {
        hact[static_cast<std::size_t>(j)] =
            static_cast<double>(hq[static_cast<std::size_t>(j)]) *
            static_cast<double>(hd[static_cast<std::size_t>(j / 32)]);
      }
      std::vector<double>& part = ref.partial[static_cast<std::size_t>(f)];
      part.assign(static_cast<std::size_t>(kHidden), 0.0);
      for (int c = 0; c < kHidden; ++c) {
        part[static_cast<std::size_t>(c)] =
            DotRow(info.kind,
                   down.data() + (static_cast<std::size_t>(e) * kHidden + c) *
                                     info.down_row,
                   kDownBlocks, hact.data());
      }
    }
  }
  ref.y.assign(static_cast<std::size_t>(rows) * kHidden, 0.0);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < kHidden; ++c) {
      double a = 0.0;
      for (int s = 0; s < kUsed; ++s) {
        const int f = r * kUsed + s;
        a += static_cast<double>(wts[static_cast<std::size_t>(f)]) *
             ref.partial[static_cast<std::size_t>(f)]
                        [static_cast<std::size_t>(c)];
      }
      ref.y[static_cast<std::size_t>(r) * kHidden + c] = a;
    }
  }
  return ref;
}

// The routed y of the down stage over a given Q8_1 h: the tight reference
// (the device's own h) and the loose one (the reference's own h) differ
// only in the h they use.
std::vector<double> RefWideYFromHq(const KindInfo& info,
                                   const std::vector<std::uint8_t>& down,
                                   const std::vector<int>& ids,
                                   const std::vector<float>& wts,
                                   const std::vector<std::int8_t>& hq,
                                   const std::vector<float>& hd, int rows) {
  std::vector<double> y(static_cast<std::size_t>(rows) * kHidden, 0.0);
  std::vector<double> hact(static_cast<std::size_t>(kFf));
  for (int r = 0; r < rows; ++r) {
    for (int s = 0; s < kUsed; ++s) {
      const int f = r * kUsed + s;
      const int e = ids[static_cast<std::size_t>(f)];
      for (int j = 0; j < kFf; ++j) {
        hact[static_cast<std::size_t>(j)] =
            static_cast<double>(hq[static_cast<std::size_t>(f) * kFf + j]) *
            static_cast<double>(
                hd[static_cast<std::size_t>(f) * (kFf / 32) + j / 32]);
      }
      for (int c = 0; c < kHidden; ++c) {
        const double p =
            DotRow(info.kind,
                   down.data() + (static_cast<std::size_t>(e) * kHidden + c) *
                                     info.down_row,
                   kDownBlocks, hact.data());
        y[static_cast<std::size_t>(r) * kHidden + c] +=
            static_cast<double>(wts[static_cast<std::size_t>(f)]) * p;
      }
    }
  }
  return y;
}

// The double reference of the prompt route for one token: the F16 gate and up
// dots, the F16 situated h, the F16 down dot and the routed sum over the
// slots.
std::vector<double> RefPromptToken(const KindInfo& info,
                                   const std::vector<std::uint8_t>& gate_up,
                                   const std::vector<std::uint8_t>& down,
                                   const std::vector<int>& ids,
                                   const std::vector<float>& wts,
                                   const std::vector<double>& x16, int token,
                                   int n_used) {
  std::vector<double> y(static_cast<std::size_t>(kHidden), 0.0);
  std::vector<double> part(static_cast<std::size_t>(kHidden), 0.0);
  std::vector<double> h16(static_cast<std::size_t>(kFf), 0.0);
  for (int s = 0; s < n_used; ++s) {
    const int f = token * n_used + s;
    const int e = ids[static_cast<std::size_t>(f)];
    for (int j = 0; j < kFf; ++j) {
      const double g = DotRowF16(
          info.kind,
          gate_up.data() +
              (static_cast<std::size_t>(e) * 2 * kFf + j) * info.gate_row,
          kGateBlocks, x16.data());
      const double u = DotRowF16(
          info.kind,
          gate_up.data() +
              (static_cast<std::size_t>(e) * 2 * kFf + kFf + j) * info.gate_row,
          kGateBlocks, x16.data());
      h16[static_cast<std::size_t>(j)] = ToF16(Situ(g, u));
    }
    for (int c = 0; c < kHidden; ++c) {
      part[static_cast<std::size_t>(c)] =
          DotRowF16(info.kind,
                    down.data() + (static_cast<std::size_t>(e) * kHidden + c) *
                                      info.down_row,
                    kDownBlocks, h16.data());
    }
    for (int c = 0; c < kHidden; ++c) {
      y[static_cast<std::size_t>(c)] +=
          static_cast<double>(wts[static_cast<std::size_t>(f)]) *
          part[static_cast<std::size_t>(c)];
    }
  }
  return y;
}

// What one wide-route run produced.
struct WideRun {
  bool ok = false;
  std::vector<float> y;         // [rows * kHidden]
  std::vector<std::int8_t> hq;  // [pairs * kFf]
  std::vector<float> hd;        // [pairs * kFf / 32]
};

// The wide decode route for the given rows: the union plan, the gate + up,
// the down and the routed combine.
WideRun RunWide(const KindInfo& info, const std::uint8_t* d_gate_up,
                const std::uint8_t* d_down, const int* d_ids,
                const float* d_wts, const std::int8_t* d_xq, const float* d_xd,
                int rows) {
  WideRun run;
  const int pairs = rows * kUsed;
  HipBuffer<int> d_plan(129 + 64 * 64);
  HipBuffer<int> d_rc(1);
  HipBuffer<std::int8_t> d_hq(static_cast<std::size_t>(pairs) * kFf);
  HipBuffer<float> d_hd(static_cast<std::size_t>(pairs) * (kFf / 32));
  HipBuffer<float> d_part(static_cast<std::size_t>(pairs) * kHidden);
  HipBuffer<float> d_y(static_cast<std::size_t>(rows) * kHidden);
  if (!d_plan.ok() || !d_rc.ok() || !d_hq.ok() || !d_hd.ok() || !d_part.ok() ||
      !d_y.ok()) {
    return run;
  }
  bool ok =
      superroc_ink_moe_wide_plan(d_ids, rows, kUsed, kExperts, d_plan.get(),
                                 d_rc.get(), nullptr) == SUPERROC_FP4_OK;
  if (ok) {
    ok = superroc_ink_moe_wide_gate_plan(
             d_gate_up, info.gate_row, d_plan.get(), rows, d_xq, d_xd,
             d_hq.get(), d_hd.get(), kFf, kUsed, kHidden, kBeta, kLinearBeta,
             info.qtype, nullptr) == SUPERROC_FP4_OK;
  }
  if (ok) {
    ok = superroc_ink_moe_wide_down(info.qtype, d_down, info.down_row,
                                    d_hq.get(), d_hd.get(), d_part.get(),
                                    d_plan.get(), rows * kUsed,
                                    nullptr) == SUPERROC_FP4_OK;
  }
  if (ok) {
    ok = superroc_fp4_moe_union_combine_only(d_part.get(), d_wts, d_y.get(),
                                             rows, kUsed, kHidden,
                                             nullptr) == SUPERROC_FP4_OK;
  }
  ok = ok && HipOk(hipDeviceSynchronize(), "sync wide");
  if (ok) {
    run.ok = d_y.Read(run.y) && d_hq.Read(run.hq) && d_hd.Read(run.hd);
  }
  return run;
}

// The union route (the slow production path) for the given rows.
bool RunUnion(const KindInfo& info, const std::uint8_t* d_gate_up,
              const std::uint8_t* d_down, const std::int8_t* d_xq,
              const float* d_xd, const int* d_ids, const float* d_wts, int rows,
              float* d_y) {
  const int rc = superroc_fp4_expert_ffn_dev_union_situ_xq(
      info.qtype, d_gate_up, d_down, d_xq, d_xd, d_ids, d_wts, rows, kUsed,
      kExperts, kHidden, kFf, kBeta, kLinearBeta, d_y, nullptr);
  return rc == SUPERROC_FP4_OK && HipOk(hipDeviceSynchronize(), "sync union");
}

// The worst relative error of the rows of y against the largest value of the
// reference row.
double WorstRow(const std::vector<double>& ref, const std::vector<float>& got,
                int rows) {
  double worst = 0.0;
  for (int r = 0; r < rows; ++r) {
    double rowmax = 1e-6;
    for (int j = 0; j < kHidden; ++j) {
      rowmax = std::max(
          rowmax, std::fabs(ref[static_cast<std::size_t>(r) * kHidden + j]));
    }
    for (int j = 0; j < kHidden; ++j) {
      const std::size_t i = static_cast<std::size_t>(r) * kHidden + j;
      worst = std::max(
          worst, superroc::test::OrInf(
                     std::fabs(static_cast<double>(got[i]) - ref[i]) / rowmax));
    }
  }
  return worst;
}

double MedianOf(std::vector<float>& v) {
  if (v.empty()) {
    return 0.0;
  }
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return static_cast<double>(v[v.size() / 2]);
}

// The host checks: the FP5 scale byte against an independent formula, and the
// FP5 code of a block against a direct decode and against the kernels' own
// spread-and-code pair.
void HostChecks() {
  int bad_scale = 0;
  for (int e = 0; e < 256; ++e) {
    float want = 0.0F;
    if (e <= 126) {
      if (e < 8) {
        want = static_cast<float>(e) * 0x1p-14F;
      } else {
        want = static_cast<float>(
            std::ldexp(1.0 + static_cast<double>(e & 7) / 8.0, (e >> 3) - 12));
      }
    }
    const float got = superroc::core::Fp5ScaleOf(static_cast<std::uint32_t>(e));
    if (got != want) {
      if (bad_scale < 5) {
        std::printf("FAIL fp5-scale e=%d want=%a got=%a\n", e,
                    static_cast<double>(want), static_cast<double>(got));
      }
      ++bad_scale;
    }
  }
  Report("fp5-host-scale-256", bad_scale == 0,
         "mismatches=" + std::to_string(bad_scale) + " of 256");
  // The codes: the header's helper, the kernels' spread-and-code pair and a
  // direct decode must agree on every weight of a random block.
  std::mt19937 rng(0x5F1Eu);
  std::uniform_int_distribution<int> bdist(0, 255);
  int bad_code = 0;
  for (int t = 0; t < 64; ++t) {
    std::uint8_t blk[21];
    for (int i = 0; i < 21; ++i) {
      blk[i] = static_cast<std::uint8_t>(bdist(rng));
    }
    blk[20] = 64;  // a scale byte of its own
    const std::uint32_t high =
        blk[16] | (blk[17] << 8) | (blk[18] << 16) | (blk[19] << 24);
    // The kernels' form: the four nibble words and the fifth-bit word, one
    // quarter of the block at a time (the low nibbles and the high nibbles
    // of each word, with the fifth bits of the matching weights).
    for (int l = 0; l < 4; ++l) {
      std::uint32_t word = 0;
      for (int b = 0; b < 4; ++b) {
        word |= static_cast<std::uint32_t>(blk[4 * l + b]) << (8 * b);
      }
      const std::uint32_t lo_codes = superroc::core::Fp5Codes(
          superroc::core::Fp5Levels(word, high >> (4 * l)));
      const std::uint32_t hi_codes = superroc::core::Fp5Codes(
          superroc::core::Fp5Levels(word >> 4, high >> (16 + 4 * l)));
      for (int j = 0; j < 4; ++j) {
        const int i = 4 * l + j;
        const int low = i < 16 ? (blk[i] & 15) : (blk[i - 16] >> 4);
        const int fifth = (blk[16 + (i >> 3)] >> (i & 7)) & 1;
        const int want = 2 * (low | (fifth << 4)) - 31;
        const int got_header = superroc::core::Fp5CodeAt(blk, i);
        const int got_bits = static_cast<int>(
            static_cast<std::int8_t>((lo_codes >> (8 * j)) & 0xffu));
        // The high half: the weight is i + 16, its low nibble is the high
        // nibble of byte i and its fifth bit is bit i + 16 of the word.
        const int ih = i + 16;
        const int low_hi = blk[i] >> 4;
        const int fifth_hi = (blk[16 + (ih >> 3)] >> (ih & 7)) & 1;
        const int want_hi = 2 * (low_hi | (fifth_hi << 4)) - 31;
        const int got_bits_hi = static_cast<int>(
            static_cast<std::int8_t>((hi_codes >> (8 * j)) & 0xffu));
        if (want != got_header || want != got_bits || want_hi != got_bits_hi) {
          if (bad_code < 5) {
            std::printf(
                "FAIL fp5-code i=%d want=%d header=%d bits=%d want_hi=%d "
                "bits_hi=%d\n",
                i, want, got_header, got_bits, want_hi, got_bits_hi);
          }
          ++bad_code;
        }
      }
    }
  }
  Report("fp5-host-code-4096", bad_code == 0,
         "mismatches=" + std::to_string(bad_code) + " of 4096");
}

// The wide decode route of one kind: the checks against the double
// reference, the row independence and the negative control.
void CheckWideRoute(const KindInfo& info, std::vector<std::uint8_t>& gate_up,
                    std::vector<std::uint8_t>& down) {
  // The rows' inputs: seeded by the row alone, so row r is the same in every
  // row-count pass.
  const int kRows[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int> ids(static_cast<std::size_t>(8) * kUsed);
  std::vector<float> wts(static_cast<std::size_t>(8) * kUsed);
  std::vector<std::int8_t> xq(static_cast<std::size_t>(8) * kHidden);
  std::vector<float> xd(static_cast<std::size_t>(8) * (kHidden / 32));
  for (int r = 0; r < 8; ++r) {
    RowIds(r, ids, wts, kUsed);
    FillRowAct(r, xq, xd);
  }
  const RefWide ref = RefWideRoute(info, gate_up, down, ids, wts, xq, xd, 8);

  HipBuffer<std::uint8_t> d_gate_up(gate_up.size());
  HipBuffer<std::uint8_t> d_down(down.size());
  HipBuffer<int> d_ids(ids.size());
  HipBuffer<float> d_wts(wts.size());
  HipBuffer<std::int8_t> d_xq(xq.size());
  HipBuffer<float> d_xd(xd.size());
  if (!d_gate_up.ok() || !d_down.ok() || !d_ids.ok() || !d_wts.ok() ||
      !d_xq.ok() || !d_xd.ok() || !d_gate_up.Upload(gate_up) ||
      !d_down.Upload(down) || !d_ids.Upload(ids) || !d_wts.Upload(wts) ||
      !d_xq.Upload(xq) || !d_xd.Upload(xd)) {
    Report("wide-" + std::string(info.name) + "-upload", false, "upload");
    return;
  }

  std::vector<WideRun> runs;
  for (int ri = 0; ri < 8; ++ri) {
    const int rows = kRows[ri];
    const WideRun run =
        RunWide(info, d_gate_up.get(), d_down.get(), d_ids.get(), d_wts.get(),
                d_xq.get(), d_xd.get(), rows);
    if (!run.ok) {
      Report("wide-" + std::string(info.name) + " rows=" + std::to_string(rows),
             false, "run");
      return;
    }
    runs.push_back(run);
    // The gate stage's h against the double reference. The device sums in
    // float, so its Q8_1 codes may differ from the reference's by a step,
    // and its scale may come out with the other sign when two values of the
    // group tie for the largest magnitude (the device takes the lowest lane,
    // the reference the lowest index). What must agree is the h the down
    // stage sees: the reconstructed hq * hd, within the quantization step of
    // the device's own scale, and the scale's magnitude.
    int h_bad = 0;          // the elements more than half a step off
    int code_over = 0;      // the codes more than one step apart
    int code_worst = 0;     // the largest raw difference of the codes
    double hd_worst = 0.0;  // the relative difference of the scale magnitudes
    double h_worst = 0.0;  // the largest error of the reconstructed h, in steps
    int shown = 0;
    for (int f = 0; f < rows * kUsed; ++f) {
      for (int b = 0; b < kFf / 32; ++b) {
        const double dref = static_cast<double>(
            ref.hd[static_cast<std::size_t>(f)][static_cast<std::size_t>(b)]);
        const double ddev = static_cast<double>(
            run.hd[static_cast<std::size_t>(f) * (kFf / 32) + b]);
        hd_worst = std::max(
            hd_worst,
            superroc::test::OrInf(std::fabs(std::fabs(ddev) - std::fabs(dref)) /
                                  std::max(std::fabs(dref), 1e-30)));
        const double step = 0.5 * std::fabs(ddev);
        int bad = 0;
        int over = 0;
        for (int i = 0; i < 32; ++i) {
          const int j = b * 32 + i;
          const int dq = std::abs(
              static_cast<int>(run.hq[static_cast<std::size_t>(f) * kFf + j]) -
              static_cast<int>(ref.hq[static_cast<std::size_t>(f)]
                                     [static_cast<std::size_t>(j)]));
          code_worst = std::max(code_worst, superroc::test::OrInf(dq));
          if (dq > 1) {
            ++over;
          }
          const double dev_h =
              static_cast<double>(
                  run.hq[static_cast<std::size_t>(f) * kFf + j]) *
              ddev;
          const double err = std::fabs(
              dev_h -
              ref.h[static_cast<std::size_t>(f)][static_cast<std::size_t>(j)]);
          h_worst = std::max(
              h_worst, superroc::test::OrInf(err / (step > 0.0 ? step : 1.0)));
          if (err > step * (1.0 + 1e-3) + 1e-6 * std::fabs(dref) + 1e-30) {
            ++bad;
          }
        }
        h_bad += bad;
        code_over += over;
        // The diagnostic: the first group whose codes or scale differ. The
        // device's h is float and the reference's h is double, so the two
        // can pick different elements of a group of tied values (the
        // saturated ones) for the scale: the codes then differ in sign and
        // the reconstructed h does not.
        if (ri == 0 && shown < 1 && (over > 0 || (ddev * dref < 0.0))) {
          ++shown;
          std::printf(
              "DIAG %s pair=%d group=%d dev_hd=%a ref_hd=%a (the codes differ "
              "in sign where the group ties)\n",
              info.name, f, b, ddev, dref);
          for (int i = 0; i < 32; ++i) {
            const int j = b * 32 + i;
            const int dev =
                static_cast<int>(run.hq[static_cast<std::size_t>(f) * kFf + j]);
            const int rf =
                static_cast<int>(ref.hq[static_cast<std::size_t>(f)]
                                       [static_cast<std::size_t>(j)]);
            if (dev == rf) {
              continue;
            }
            std::printf(
                "DIAG %s pair=%d group=%d i=%2d ref_h=%12.6g dev_hq=%4d "
                "ref_hq=%4d\n",
                info.name, f, b, i,
                ref.h[static_cast<std::size_t>(f)][static_cast<std::size_t>(j)],
                dev, rf);
          }
        }
      }
    }
    char buf[200];
    std::snprintf(buf, sizeof(buf),
                  "rows=%d h over half a step=%d (worst %.3g steps) codes over "
                  "one step=%d (worst %d) scale rel=%.3g",
                  rows, h_bad, h_worst, code_over, code_worst, hd_worst);
    Report(
        "wide-" + std::string(info.name) + "-hq rows=" + std::to_string(rows),
        h_bad == 0 && hd_worst < 1e-3, buf);

    // One row = many rows, bit for bit: the h and the y of row 0 do not
    // depend on the row count of the pass.
    if (ri > 0) {
      const std::size_t n0 = static_cast<std::size_t>(kUsed) * kFf;
      const bool h_same =
          std::memcmp(runs[0].hq.data(), run.hq.data(), n0) == 0 &&
          std::memcmp(runs[0].hd.data(), run.hd.data(),
                      static_cast<std::size_t>(kUsed) * (kFf / 32) *
                          sizeof(float)) == 0;
      const bool y_same =
          std::memcmp(runs[0].y.data(), run.y.data(),
                      static_cast<std::size_t>(kHidden) * sizeof(float)) == 0;
      std::snprintf(buf, sizeof(buf),
                    "rows=%d row 0's h and y bit identical to rows=1", rows);
      Report("wide-" + std::string(info.name) +
                 "-rowindep rows=" + std::to_string(rows),
             h_same && y_same, buf);
    }
  }

  // The tight reference: the down stage over the device's own h. The h of
  // row 0 does not depend on the row count, so one reference serves every
  // pass.
  const std::vector<double> tight =
      RefWideYFromHq(info, down, ids, wts, runs[7].hq, runs[7].hd, 8);
  for (int ri = 0; ri < 8; ++ri) {
    const int rows = kRows[ri];
    // The device's y against the tight reference (the same h) and against the
    // reference's own h (the h the device may have rounded one step away).
    const std::vector<double> ref_rows(
        ref.y.begin(),
        ref.y.begin() + static_cast<std::size_t>(rows) * kHidden);
    const double loose = WorstRow(ref_rows, runs[ri].y, rows);
    double tight_worst = 0.0;
    for (int r = 0; r < rows; ++r) {
      double rowmax = 1e-6;
      for (int j = 0; j < kHidden; ++j) {
        rowmax = std::max(
            rowmax,
            std::fabs(tight[static_cast<std::size_t>(r) * kHidden + j]));
      }
      for (int j = 0; j < kHidden; ++j) {
        const std::size_t i = static_cast<std::size_t>(r) * kHidden + j;
        tight_worst = std::max(
            tight_worst,
            superroc::test::OrInf(
                std::fabs(static_cast<double>(runs[ri].y[i]) - tight[i]) /
                rowmax));
      }
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "rows=%d y of the device's h rel=%.3g, end to end rel=%.3g",
                  rows, tight_worst, loose);
    Report("wide-" + std::string(info.name) + "-y rows=" + std::to_string(rows),
           tight_worst < 1e-5 && loose < 5e-3, buf);
  }

  // The union route (the slow production path) with the same weights.
  {
    const int rows = 4;
    if (superroc_fp4_slots_warm_moe(8 * kUsed * kFf, 0, 0) != SUPERROC_FP4_OK) {
      Report("wide-" + std::string(info.name) + "-warm", false, "warm");
      return;
    }
    HipBuffer<float> d_y(static_cast<std::size_t>(rows) * kHidden);
    bool ok = d_y.ok();
    if (ok) {
      ok = RunUnion(info, d_gate_up.get(), d_down.get(), d_xq.get(), d_xd.get(),
                    d_ids.get(), d_wts.get(), rows, d_y.get());
    }
    std::vector<float> y;
    if (ok) {
      ok = d_y.Read(y);
    }
    double worst = 0.0;
    double vs_wide = 0.0;
    if (ok) {
      const std::vector<double> ref_rows(
          ref.y.begin(),
          ref.y.begin() + static_cast<std::size_t>(rows) * kHidden);
      worst = WorstRow(ref_rows, y, rows);
      vs_wide = WorstRow(ref_rows, runs[3].y, rows);
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "rows=%d worst of row max=%.3g, wide route %.3g", rows, worst,
                  vs_wide);
    Report("wide-" + std::string(info.name) + "-union",
           ok && worst < 5e-3 && vs_wide < 1e-5, buf);
  }

  // Negative control: one flipped weight byte must break the check. The byte
  // is in the down weights of expert 3 (every row uses it), so the change
  // reaches the routed y. Two bytes are flipped: a code byte (one weight of
  // one block) and the block's scale byte (all 32 weights of the block).
  {
    const int rows = 4;
    const std::size_t block = static_cast<std::size_t>(info.block_bytes);
    const std::size_t row_at =
        (static_cast<std::size_t>(3) * kHidden + 100) * info.down_row;
    const std::size_t code_at = row_at + block * 5 + 3;
    // The scale byte of a block: the FP5 scale, the fine block's low half
    // scale, the Q8_0 half scale.
    const std::size_t scale_at =
        row_at + block * 5 +
        (info.kind == kFive ? 20 : (info.kind == kFine ? 16 : 0));
    for (int which = 0; which < 2; ++which) {
      const std::size_t at = which == 0 ? code_at : scale_at;
      std::vector<std::uint8_t> broken = down;
      broken[at] = static_cast<std::uint8_t>(broken[at] ^ 0xffu);
      HipBuffer<std::uint8_t> d_broken(broken.size());
      bool ok = d_broken.ok() && d_broken.Upload(broken);
      WideRun run;
      if (ok) {
        run = RunWide(info, d_gate_up.get(), d_broken.get(), d_ids.get(),
                      d_wts.get(), d_xq.get(), d_xd.get(), rows);
        ok = run.ok;
      }
      double worst = 0.0;
      if (ok) {
        const std::vector<double> ref_rows(
            ref.y.begin(),
            ref.y.begin() + static_cast<std::size_t>(rows) * kHidden);
        worst = WorstRow(ref_rows, run.y, rows);
      }
      char buf[160];
      std::snprintf(buf, sizeof(buf),
                    "rows=%d one flipped %s byte changes the y by %.3g of the "
                    "row max",
                    rows, which == 0 ? "code" : "scale", worst);
      // The thresholds sit above the noise of the wide route (the y of the
      // rows that do not change agrees to about 1e-7) and below the change
      // one flipped byte makes: a code byte moves the y by 4.7e-4 (141) and
      // 1.0e-3 (136), the scale byte by 1.2e-3 (141) and 1.3e-2 (136).
      Report("wide-" + std::string(info.name) +
                 (which == 0 ? "-negative-flip" : "-negative-scale"),
             ok && worst > (which == 0 ? 1e-5 : 3e-4), buf);
    }
  }
}

// The prompt route of one kind: rows 9, 64 and 600 against the double
// reference over the F16 weights the kernel decodes.
void CheckPromptRoute(const KindInfo& info, std::vector<std::uint8_t>& gate_up,
                      std::vector<std::uint8_t>& down) {
  const int kRows[3] = {9, 64, 600};
  const int kSampled[3] = {4, 3, 2};
  const auto type =
      info.kind == kFive
          ? superroc::models::qwen38_flash_next::rocm::WeightType::kQ5_0_ROCMFP5
          : (info.kind == kFine ? superroc::models::qwen38_flash_next::rocm::
                                      WeightType::kQ4_0_ROCMFP4_FINE
                                : superroc::models::qwen38_flash_next::rocm::
                                      WeightType::kQ8_0);
  for (int ri = 0; ri < 3; ++ri) {
    const int rows = kRows[ri];
    std::vector<int> ids(static_cast<std::size_t>(rows) * kUsed);
    std::vector<float> wts(static_cast<std::size_t>(rows) * kUsed);
    std::vector<float> x(static_cast<std::size_t>(rows) * kHidden);
    std::mt19937 rng(0x6000u + static_cast<unsigned>(rows));
    std::uniform_real_distribution<float> vdist(-1.0F, 1.0F);
    for (int t = 0; t < rows; ++t) {
      RowIds(t, ids, wts, kUsed);
      for (int j = 0; j < kHidden; ++j) {
        x[static_cast<std::size_t>(t) * kHidden + j] = vdist(rng);
      }
    }
    HipBuffer<std::uint8_t> d_gate_up(gate_up.size());
    HipBuffer<std::uint8_t> d_down(down.size());
    HipBuffer<int> d_ids(ids.size());
    HipBuffer<float> d_wts(wts.size());
    HipBuffer<float> d_x(x.size());
    HipBuffer<float> d_y(static_cast<std::size_t>(rows) * kHidden);
    bool ok = d_gate_up.ok() && d_down.ok() && d_ids.ok() && d_wts.ok() &&
              d_x.ok() && d_y.ok() && d_gate_up.Upload(gate_up) &&
              d_down.Upload(down) && d_ids.Upload(ids) && d_wts.Upload(wts) &&
              d_x.Upload(x);
    if (ok) {
      const int rc = superroc::hip::InkMoeF16Pipeline(
          d_gate_up.get(), d_down.get(), type, d_x.get(), d_ids.get(),
          d_wts.get(), rows, kUsed, kExperts, kHidden, kFf, kBeta, kLinearBeta,
          d_y.get(), nullptr);
      ok =
          rc == SUPERROC_FP4_OK && HipOk(hipDeviceSynchronize(), "sync prompt");
    }
    std::vector<float> y;
    if (ok) {
      ok = d_y.Read(y);
    }
    double worst = 0.0;
    int sampled = 0;
    if (ok) {
      // The reference of the sampled tokens.
      const int step = rows / kSampled[ri] > 0 ? rows / kSampled[ri] : 1;
      for (int t = 0; t < rows && sampled < kSampled[ri]; t += step) {
        ++sampled;
        std::vector<double> x16(static_cast<std::size_t>(kHidden), 0.0);
        for (int j = 0; j < kHidden; ++j) {
          x16[static_cast<std::size_t>(j)] = ToF16(static_cast<double>(
              x[static_cast<std::size_t>(t) * kHidden + j]));
        }
        const std::vector<double> refy =
            RefPromptToken(info, gate_up, down, ids, wts, x16, t, kUsed);
        double rowmax = 1e-6;
        for (int j = 0; j < kHidden; ++j) {
          rowmax =
              std::max(rowmax, std::fabs(refy[static_cast<std::size_t>(j)]));
        }
        for (int j = 0; j < kHidden; ++j) {
          const std::size_t i = static_cast<std::size_t>(t) * kHidden + j;
          worst =
              std::max(worst, superroc::test::OrInf(
                                  std::fabs(static_cast<double>(y[i]) -
                                            refy[static_cast<std::size_t>(j)]) /
                                  rowmax));
        }
      }
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "rows=%d sampled=%d worst of row max=%.3g",
                  rows, sampled, worst);
    Report("prompt-" + std::string(info.name) + " rows=" + std::to_string(rows),
           ok && worst < 3e-4, buf);
  }
}

// The timings of the routes: the wide decode route at 1 and 4 rows and the
// prompt route at 600 rows.
void TimeRoutes() {
  for (int ki = 0; ki < 3; ++ki) {
    const KindInfo& info = kKinds[ki];
    std::mt19937 rng(0x7000u + static_cast<unsigned>(ki));
    std::vector<std::uint8_t> gate_up;
    std::vector<std::uint8_t> down;
    FillWeights(info, rng, gate_up, down);
    HipBuffer<std::uint8_t> d_gate_up(gate_up.size());
    HipBuffer<std::uint8_t> d_down(down.size());
    if (!d_gate_up.ok() || !d_down.ok() || !d_gate_up.Upload(gate_up) ||
        !d_down.Upload(down)) {
      Report("time-" + std::string(info.name), false, "upload");
      continue;
    }
    const int kWideRows[2] = {1, 4};
    for (int ri = 0; ri < 2; ++ri) {
      const int rows = kWideRows[ri];
      std::vector<int> ids(static_cast<std::size_t>(rows) * kUsed);
      std::vector<float> wts(static_cast<std::size_t>(rows) * kUsed);
      std::vector<std::int8_t> xq(static_cast<std::size_t>(rows) * kHidden);
      std::vector<float> xd(static_cast<std::size_t>(rows) * (kHidden / 32));
      for (int r = 0; r < rows; ++r) {
        RowIds(r, ids, wts, kUsed);
        FillRowAct(r, xq, xd);
      }
      HipBuffer<int> d_ids(ids.size());
      HipBuffer<float> d_wts(wts.size());
      HipBuffer<std::int8_t> d_xq(xq.size());
      HipBuffer<float> d_xd(xd.size());
      if (!d_ids.ok() || !d_wts.ok() || !d_xq.ok() || !d_xd.ok() ||
          !d_ids.Upload(ids) || !d_wts.Upload(wts) || !d_xq.Upload(xq) ||
          !d_xd.Upload(xd)) {
        Report("time-" + std::string(info.name), false, "upload");
        continue;
      }
      hipEvent_t t0 = nullptr;
      hipEvent_t t1 = nullptr;
      std::vector<float> us;
      if (HipOk(hipEventCreate(&t0), "event") &&
          HipOk(hipEventCreate(&t1), "event")) {
        for (int it = 0; it < 24; ++it) {
          const WideRun warm =
              RunWide(info, d_gate_up.get(), d_down.get(), d_ids.get(),
                      d_wts.get(), d_xq.get(), d_xd.get(), rows);
          if (!warm.ok) {
            break;
          }
          if (it < 3) {
            continue;
          }
          float ms = 0.0F;
          (void)hipEventRecord(t0, nullptr);
          const WideRun timed =
              RunWide(info, d_gate_up.get(), d_down.get(), d_ids.get(),
                      d_wts.get(), d_xq.get(), d_xd.get(), rows);
          (void)hipEventRecord(t1, nullptr);
          (void)hipEventSynchronize(t1);
          (void)hipEventElapsedTime(&ms, t0, t1);
          if (!timed.ok) {
            break;
          }
          us.push_back(ms * 1000.0F);
        }
      }
      if (t0 != nullptr) {
        (void)hipEventDestroy(t0);
      }
      if (t1 != nullptr) {
        (void)hipEventDestroy(t1);
      }
      char buf[128];
      std::snprintf(buf, sizeof(buf), "wide rows=%d median=%.1f us", rows,
                    MedianOf(us));
      Report("time-wide-" + std::string(info.name) +
                 " rows=" + std::to_string(rows),
             !us.empty(), buf);
    }
    // The prompt route at 600 rows.
    {
      const int rows = 600;
      std::vector<int> ids(static_cast<std::size_t>(rows) * kUsed);
      std::vector<float> wts(static_cast<std::size_t>(rows) * kUsed);
      std::vector<float> x(static_cast<std::size_t>(rows) * kHidden);
      std::mt19937 prng(0x7100u + static_cast<unsigned>(ki));
      std::uniform_real_distribution<float> vdist(-1.0F, 1.0F);
      for (int t = 0; t < rows; ++t) {
        RowIds(t, ids, wts, kUsed);
        for (int j = 0; j < kHidden; ++j) {
          x[static_cast<std::size_t>(t) * kHidden + j] = vdist(prng);
        }
      }
      HipBuffer<int> d_ids(ids.size());
      HipBuffer<float> d_wts(wts.size());
      HipBuffer<float> d_x(x.size());
      HipBuffer<float> d_y(static_cast<std::size_t>(rows) * kHidden);
      if (!d_ids.ok() || !d_wts.ok() || !d_x.ok() || !d_y.ok() ||
          !d_ids.Upload(ids) || !d_wts.Upload(wts) || !d_x.Upload(x)) {
        Report("time-prompt-" + std::string(info.name), false, "upload");
        continue;
      }
      const auto type =
          info.kind == kFive
              ? superroc::models::qwen38_flash_next::rocm::WeightType::
                    kQ5_0_ROCMFP5
              : (info.kind == kFine ? superroc::models::qwen38_flash_next::
                                          rocm::WeightType::kQ4_0_ROCMFP4_FINE
                                    : superroc::models::qwen38_flash_next::
                                          rocm::WeightType::kQ8_0);
      hipEvent_t t0 = nullptr;
      hipEvent_t t1 = nullptr;
      std::vector<float> us;
      if (HipOk(hipEventCreate(&t0), "event") &&
          HipOk(hipEventCreate(&t1), "event")) {
        for (int it = 0; it < 8; ++it) {
          const int rc = superroc::hip::InkMoeF16Pipeline(
              d_gate_up.get(), d_down.get(), type, d_x.get(), d_ids.get(),
              d_wts.get(), rows, kUsed, kExperts, kHidden, kFf, kBeta,
              kLinearBeta, d_y.get(), nullptr);
          if (rc != SUPERROC_FP4_OK) {
            break;
          }
          if (it < 2) {
            (void)hipDeviceSynchronize();
            continue;
          }
          float ms = 0.0F;
          (void)hipEventRecord(t0, nullptr);
          const int rc2 = superroc::hip::InkMoeF16Pipeline(
              d_gate_up.get(), d_down.get(), type, d_x.get(), d_ids.get(),
              d_wts.get(), rows, kUsed, kExperts, kHidden, kFf, kBeta,
              kLinearBeta, d_y.get(), nullptr);
          (void)hipEventRecord(t1, nullptr);
          (void)hipEventSynchronize(t1);
          (void)hipEventElapsedTime(&ms, t0, t1);
          if (rc2 != SUPERROC_FP4_OK) {
            break;
          }
          us.push_back(ms * 1000.0F);
        }
      }
      if (t0 != nullptr) {
        (void)hipEventDestroy(t0);
      }
      if (t1 != nullptr) {
        (void)hipEventDestroy(t1);
      }
      char buf[128];
      std::snprintf(buf, sizeof(buf), "prompt rows=%d median=%.1f us", rows,
                    MedianOf(us));
      Report("time-prompt-" + std::string(info.name), !us.empty(), buf);
    }
  }
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  HostChecks();
  // The wide decode route with the 141 weights and the 136 weights beside it,
  // and the prompt route of both.
  for (int ki = 0; ki < 2; ++ki) {
    const KindInfo& info = kKinds[ki];
    std::mt19937 rng(0x7200u + static_cast<unsigned>(ki));
    std::vector<std::uint8_t> gate_up;
    std::vector<std::uint8_t> down;
    FillWeights(info, rng, gate_up, down);
    std::printf("wide-%s k=%d n_ff=%d experts=%d used=%d beta=%.1f lb=%.1f\n",
                info.name, kHidden, kFf, kExperts, kUsed, kBeta, kLinearBeta);
    CheckWideRoute(info, gate_up, down);
    CheckPromptRoute(info, gate_up, down);
  }
  TimeRoutes();
  return g_fail;
}
#endif
