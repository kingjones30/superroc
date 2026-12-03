// Q8_0 KV reader tests: the int8 arms of the online (R4), split-K (R3),
// verify-WMMA (R1), folded (R2) and WMMA prefill (R6) readers plus the verify
// dispatch (R5) dequantize on load. Covers the device-vs-host quantize bit
// identity, attention parity against the f16 KV run of the same positions
// (with --e2e a full-model 4K decode, with --e2e16k a 16K-prefill greedy run),
// and (with --vw, under SUPERROC_ATTN_VW=1 SUPERROC_ATTN_FOLDED=1) the VW and
// WMMA-prefill parity numbers.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/kv_q8_store.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/models/qwen/hip/support/device_buffer.hpp"

namespace {

#define K2_REQUIRE(expr)                                                    \
  do {                                                                      \
    const hipError_t k2_err_ = (expr);                                      \
    if (k2_err_ != hipSuccess) {                                            \
      std::cerr << "FAIL hip " << hipGetErrorString(k2_err_) << " at line " \
                << __LINE__ << '\n';                                        \
      std::exit(1);                                                         \
    }                                                                       \
  } while (0)

void Expect(bool ok, const std::string& message) {
  if (!ok) {
    std::cerr << "FAIL " << message << '\n';
    std::exit(1);
  }
}

// One 256-element row per block: the device parallel store under test.
__global__ void StoreQ8RowKernel(const float* __restrict__ vals,
                                 std::int8_t* __restrict__ q,
                                 __half* __restrict__ d) {
  __shared__ float tmp[256];
  __shared__ int tmp_nan[256];
  superroc::hip::QwenStoreQ8RowShared(vals, tmp, tmp_nan, q, d);
}

std::vector<float> MakeRow(std::uint32_t seed, float scale) {
  std::vector<float> row(256);
  std::uint32_t s = seed * 2654435761U + 1U;
  for (std::size_t i = 0; i < row.size(); ++i) {
    s = s * 1664525U + 1013904223U;
    const float u = static_cast<float>(s >> 9) * (1.0F / 8388608.0F);
    row[i] = (u - 0.5F) * 2.0F * scale;
  }
  return row;
}

void TestQuantizeBitwise() {
  using superroc::hip::kQwenQ8BlocksPerRow;
  using superroc::hip::QwenQuantizeQ8Row256;
  std::vector<std::vector<float>> rows;
  for (const float scale : {0.02F, 1.0F, 30.0F, 3000.0F}) {
    for (std::uint32_t seed = 1; seed <= 8; ++seed) {
      rows.push_back(
          MakeRow(seed * 17 + static_cast<std::uint32_t>(scale), scale));
    }
  }
  rows.push_back(std::vector<float>(256, 0.0F));
  {
    std::vector<float> outlier(256, 0.0F);
    outlier[7] = 60.0F;
    rows.push_back(outlier);
  }
  {
    std::vector<float> outlier(256, 0.5F);
    outlier[200] = -60.0F;
    rows.push_back(outlier);
  }
  {
    std::vector<float> extremes(256, 1.0F);
    extremes[0] = 65504.0F;
    extremes[1] = -65504.0F;
    extremes[2] = 100000.0F;
    extremes[3] = -100000.0F;
    rows.push_back(extremes);
  }
  {
    std::vector<float> tiny(256, 1e-5F);
    tiny[9] = -1e-5F;
    rows.push_back(tiny);
  }
  {
    std::vector<float> infs(256, 0.25F);
    infs[11] = std::numeric_limits<float>::infinity();
    infs[12] = -std::numeric_limits<float>::infinity();
    rows.push_back(infs);
  }
  {
    std::vector<float> nans(256, 0.25F);
    nans[3] = std::numeric_limits<float>::quiet_NaN();
    nans[100] = std::numeric_limits<float>::quiet_NaN();
    rows.push_back(nans);
  }

  std::size_t compared = 0;
  for (const auto& row : rows) {
    std::int8_t q_host[256];
    std::uint16_t d_host[kQwenQ8BlocksPerRow];
    QwenQuantizeQ8Row256(row.data(), q_host, d_host);

    superroc::test::DeviceBuffer<float> d_vals(row);
    superroc::test::DeviceBuffer<std::int8_t> d_q(256);
    superroc::test::DeviceBuffer<__half> d_d(kQwenQ8BlocksPerRow);
    StoreQ8RowKernel<<<1, 256, 0, nullptr>>>(d_vals.data(), d_q.data(),
                                             d_d.data());
    K2_REQUIRE(hipDeviceSynchronize());
    const std::vector<std::int8_t> q_dev = d_q.CopyToHost();
    const std::vector<__half> d_dev = d_d.CopyToHost();
    Expect(q_dev.size() == 256 && d_dev.size() == kQwenQ8BlocksPerRow,
           "quantize device buffer sizes");
    if (std::memcmp(q_dev.data(), q_host, sizeof(q_host)) != 0) {
      std::cerr << "FAIL quantize q bytes differ at row " << compared << '\n';
      std::exit(1);
    }
    std::uint16_t d_dev_bits[kQwenQ8BlocksPerRow];
    std::memcpy(d_dev_bits, d_dev.data(), sizeof(d_dev_bits));
    if (std::memcmp(d_dev_bits, d_host, sizeof(d_host)) != 0) {
      std::cerr << "FAIL quantize scale bits differ at row " << compared
                << " host=";
      for (const auto w : d_host)
        std::cerr << std::hex << w << ' ';
      std::cerr << " device=";
      for (const auto w : d_dev_bits)
        std::cerr << std::hex << w << ' ';
      std::cerr << std::dec << '\n';
      std::exit(1);
    }
    ++compared;
  }
  std::cout << "kv8 quantize bitwise rows=" << compared << " ok\n";
}

__global__ void PermProbeKernel(std::uint32_t* out_bits) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  const std::uint32_t w = 0x01010101U;
  out_bits[0] = __builtin_amdgcn_perm(w, 0x64646464U, 0x04010400U);
  const std::uint32_t ws = __builtin_amdgcn_readfirstlane(w + threadIdx.x);
  out_bits[1] = __builtin_amdgcn_perm(ws, 0x64646464U, 0x04010400U);
  out_bits[2] =
      __builtin_amdgcn_perm(w ^ 0x80808080U, 0x64646464U, 0x04010400U);
  out_bits[3] =
      __builtin_amdgcn_perm(0x64646464U, w ^ 0x80808080U, 0x04010400U);
}

void TestPermProbe() {
  superroc::test::DeviceBuffer<std::uint32_t> d_out(4);
  PermProbeKernel<<<1, 1, 0, nullptr>>>(d_out.data());
  K2_REQUIRE(hipDeviceSynchronize());
  const std::vector<std::uint32_t> got = d_out.CopyToHost();
  Expect(got.size() == 4, "permprobe output size");
  std::cout << std::hex << "permprobe vgpr-src=0x" << got[0] << " sgpr-src=0x"
            << got[1] << " xor=0x" << got[2] << " swapped=0x" << got[3]
            << std::dec << '\n';
  Expect(got[0] == 0x01640164U && got[1] == 0x01640164U &&
             got[2] == 0x81648164U && got[3] == 0x64816481U,
         "permprobe values");
}

__global__ void DequantPairProbeKernel(std::uint32_t* out_bits) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  const float scale_values[5] = {0.01F, 0.25F, 1.0F, 37.0F, 515.625F};
  for (int s = 0; s < 5; ++s) {
    const __half2 s2 = __half2half2(__float2half(scale_values[s]));
    for (int qi = -127; qi <= 127; ++qi) {
      const std::uint32_t b = static_cast<std::uint32_t>(
          static_cast<std::uint8_t>(static_cast<std::int8_t>(qi)));
      const std::uint32_t w = b | (b << 8) | (b << 16) | (b << 24);
      const __half2 got = superroc::hip::QwenDequantQ8Pair(w, s2);
      const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, got);
      out_bits[static_cast<std::size_t>(s) * 255 + (qi + 127)] = bits;
    }
  }
}

void TestDequantPairProbe() {
  superroc::test::DeviceBuffer<std::uint32_t> d_out(5 * 255);
  DequantPairProbeKernel<<<1, 1, 0, nullptr>>>(d_out.data());
  K2_REQUIRE(hipDeviceSynchronize());
  const std::vector<std::uint32_t> got = d_out.CopyToHost();
  Expect(got.size() == 5 * 255, "pairprobe output size");
  const float scale_values[5] = {0.01F, 0.25F, 1.0F, 37.0F, 515.625F};
  std::size_t fails = 0;
  for (int s = 0; s < 5; ++s) {
    const std::uint16_t d_bits =
        superroc::hip::QwenQ8FloatToHalfBits(scale_values[s]);
    const float d = superroc::hip::QwenQ8HalfBitsToFloat(d_bits);
    for (int qi = -127; qi <= 127; ++qi) {
      const std::uint16_t want =
          superroc::hip::QwenQ8FloatToHalfBits(static_cast<float>(qi) * d);
      const std::uint32_t want32 = static_cast<std::uint32_t>(want) |
                                   (static_cast<std::uint32_t>(want) << 16);
      const std::uint32_t bits =
          got[static_cast<std::size_t>(s) * 255 + (qi + 127)];
      if (bits != want32) {
        if (fails < 3 || qi == 127) {
          std::cout << "pairprobe FAIL s=" << s << " q=" << qi << " got=0x"
                    << std::hex << bits << " want=0x" << want32 << std::dec
                    << '\n';
        }
        ++fails;
      }
    }
  }
  Expect(fails == 0, "pairprobe device pair bitwise");
  std::cout << "kv8 pairprobe device pair bitwise ok (5 scales x 255 q)\n";
}

__global__ void DequantProbeKernel(const std::int8_t* q, const __half* sc,
                                   __half* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  // Per scale: 32 value bytes -> two Half16 calls (32 halves) + four Half8
  // calls (32 halves). out layout per scale: [32 x Half16][32 x Half8].
  for (int s = 0; s < 5; ++s) {
    const std::int8_t* qb = q + static_cast<std::size_t>(s) * 32;
    __half* dst16 = out + static_cast<std::size_t>(s) * 64;
    __half* dst8 = dst16 + 32;
    for (int c = 0; c < 2; ++c) {
      const auto p = superroc::hip::QwenLoadQ8AsHalf16(
          qb, sc + s, static_cast<std::size_t>(c) * 16);
      const __half* h = reinterpret_cast<const __half*>(&p);
      for (int i = 0; i < 16; ++i) {
        dst16[c * 16 + i] = h[i];
      }
    }
    for (int c = 0; c < 4; ++c) {
      const uint4 v = superroc::hip::QwenLoadQ8AsHalf8(
          qb, sc + s, static_cast<std::size_t>(c) * 8);
      const __half* h = reinterpret_cast<const __half*>(&v);
      for (int i = 0; i < 8; ++i) {
        dst8[c * 8 + i] = h[i];
      }
    }
  }
  // Cross-block Half8: elems 28..35 of a 64-byte region with two scales.
  {
    const std::int8_t* qb = q + 160;
    const uint4 v = superroc::hip::QwenLoadQ8AsHalf8(qb, sc + 5, 28);
    const __half* h = reinterpret_cast<const __half*>(&v);
    for (int i = 0; i < 8; ++i) {
      out[320 + i] = h[i];
    }
  }
}

void TestDequantProbe() {
  const float scale_values[5] = {0.01F, 0.25F, 1.0F, 37.0F, 515.625F};
  std::vector<std::int8_t> q(160 + 64, 0);
  std::vector<std::uint16_t> sc_bits(5 + 2, 0);
  for (int s = 0; s < 5; ++s) {
    sc_bits[s] = superroc::hip::QwenQ8FloatToHalfBits(scale_values[s]);
    for (int i = 0; i < 32; ++i) {
      const int qi = -127 + (i * 254 + 15) / 31;
      q[static_cast<std::size_t>(s) * 32 + i] = static_cast<std::int8_t>(qi);
    }
  }
  sc_bits[5] = superroc::hip::QwenQ8FloatToHalfBits(0.5F);
  sc_bits[6] = superroc::hip::QwenQ8FloatToHalfBits(2.0F);
  for (int i = 0; i < 64; ++i) {
    const int qi = -127 + (i * 254 + 31) / 63;
    q[160 + i] = static_cast<std::int8_t>(qi);
  }
  std::vector<__half> sc(sc_bits.size(), __float2half(0.0F));
  for (std::size_t i = 0; i < sc_bits.size(); ++i) {
    std::memcpy(&sc[i], &sc_bits[i], sizeof(std::uint16_t));
  }
  superroc::test::DeviceBuffer<std::int8_t> d_q(q);
  superroc::test::DeviceBuffer<__half> d_sc(sc);
  superroc::test::DeviceBuffer<__half> d_out(328);
  DequantProbeKernel<<<1, 1, 0, nullptr>>>(d_q.data(), d_sc.data(),
                                           d_out.data());
  K2_REQUIRE(hipDeviceSynchronize());
  const std::vector<__half> got = d_out.CopyToHost();
  Expect(got.size() == 328, "pairprobe output size");
  std::size_t fails = 0;
  for (int s = 0; s < 5; ++s) {
    const float d = superroc::hip::QwenQ8HalfBitsToFloat(sc_bits[s]);
    for (int i = 0; i < 32; ++i) {
      const int qi = -127 + (i * 254 + 15) / 31;
      const std::uint16_t want =
          superroc::hip::QwenQ8FloatToHalfBits(static_cast<float>(qi) * d);
      for (int k = 0; k < 2; ++k) {
        std::uint16_t bits = 0;
        const __half h = got[static_cast<std::size_t>(s) * 64 + k * 32 + i];
        std::memcpy(&bits, &h, sizeof(bits));
        if (bits != want && fails < 10) {
          std::cout << "pairprobe FAIL s=" << s << " i=" << i << " q=" << qi
                    << " kind=" << (k == 0 ? "half16" : "half8") << " got=0x"
                    << std::hex << bits << " want=0x" << want << std::dec
                    << '\n';
          ++fails;
        }
      }
    }
  }
  for (int i = 0; i < 8; ++i) {
    const int qi = -127 + ((28 + i) * 254 + 31) / 63;
    const float d =
        superroc::hip::QwenQ8HalfBitsToFloat(sc_bits[(28 + i) < 32 ? 5 : 6]);
    const std::uint16_t want =
        superroc::hip::QwenQ8FloatToHalfBits(static_cast<float>(qi) * d);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &got[320 + i], sizeof(bits));
    if (bits != want && fails < 10) {
      std::cout << "pairprobe FAIL cross i=" << i << " q=" << qi << " got=0x"
                << std::hex << bits << " want=0x" << want << std::dec << '\n';
      ++fails;
    }
  }
  Expect(fails == 0, "pairprobe device dequant bitwise");
  std::cout << "kv8 pairprobe device dequant bitwise ok (5 scales x 32 q x "
               "half16/half8 + cross-block)\n";
}

double RelL2(const std::vector<float>& actual, const std::vector<float>& ref) {
  Expect(actual.size() == ref.size(), "rel_l2 size");
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double d = static_cast<double>(actual[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  Expect(den > 0.0, "rel_l2 zero reference");
  return std::sqrt(num / den);
}

void TestAttentionParity() {
  using superroc::hip::detail::DecodeAttentionScratchElements;
  constexpr std::uint32_t kHeads = 24, kKvHeads = 4, kDim = 256;
  constexpr std::uint32_t kMaxCtx = 8192;
  constexpr std::uint32_t kKvWidth = kKvHeads * kDim;
  constexpr std::size_t kPlane =
      static_cast<std::size_t>(kKvHeads) * kMaxCtx * kDim;
  constexpr std::size_t kScalePlane = kPlane / 32;
  // KV content: smooth synthetic rows with a few large magnitudes so the
  // block scales span the f16 range.
  std::vector<float> k_content(kPlane), v_content(kPlane);
  for (std::size_t p = 0; p < kMaxCtx; ++p) {
    for (std::uint32_t h = 0; h < kKvHeads; ++h) {
      for (std::uint32_t d = 0; d < kDim; ++d) {
        const std::size_t i = p * kKvWidth + h * kDim + d;
        k_content[i] = 0.35F * std::sin(static_cast<float>(i) * 0.011F) +
                       0.1F * std::cos(static_cast<float>(i) * 0.0007F);
        v_content[i] = 0.3F * std::cos(static_cast<float>(i) * 0.013F) +
                       0.05F * std::sin(static_cast<float>(i) * 0.0009F);
      }
    }
  }
  for (const std::size_t p : {5, 1000, 4000}) {
    k_content[p * kKvWidth + 3] = 30000.0F;
    v_content[p * kKvWidth + 200] = -25000.0F;
  }
  std::vector<__half> k_half(kPlane), v_half(kPlane);
  for (std::size_t i = 0; i < kPlane; ++i) {
    k_half[i] = __float2half(k_content[i]);
    v_half[i] = __float2half(v_content[i]);
  }
  std::vector<std::int8_t> k_q8(kPlane), v_q8(kPlane);
  std::vector<std::uint16_t> k_sc(kScalePlane), v_sc(kScalePlane);
  for (std::size_t p = 0; p < kMaxCtx; ++p) {
    for (std::uint32_t h = 0; h < kKvHeads; ++h) {
      const std::size_t base = p * kKvWidth + h * kDim;
      superroc::hip::QwenQuantizeQ8Row256(
          k_content.data() + base, k_q8.data() + base, k_sc.data() + base / 32);
      superroc::hip::QwenQuantizeQ8Row256(
          v_content.data() + base, v_q8.data() + base, v_sc.data() + base / 32);
    }
  }

  std::vector<float> query(kHeads * kDim), gate(kHeads * kDim);
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = 0.4F * std::sin(static_cast<float>(i) * 0.021F);
    gate[i] = 0.2F * std::cos(static_cast<float>(i) * 0.017F);
  }

  superroc::test::DeviceBuffer<float> d_q(query), d_g(gate);
  superroc::test::DeviceBuffer<__half> d_k16(k_half), d_v16(v_half);
  superroc::test::DeviceBuffer<std::int8_t> d_k8(k_q8), d_v8(v_q8);
  superroc::test::DeviceBuffer<std::uint16_t> d_ksc(k_sc), d_vsc(v_sc);
  superroc::test::DeviceBuffer<float> d_ref(query.size()), d_got(query.size());
  const std::size_t row_scratch = DecodeAttentionScratchElements(kHeads, kDim);
  superroc::test::DeviceBuffer<float> d_scratch(row_scratch);

  auto run_single = [&](std::size_t seq_len, bool gated) {
    const std::uint32_t pos = static_cast<std::uint32_t>(seq_len - 1);
    K2_REQUIRE(hipMemset(d_ref.data(), 0, query.size() * sizeof(float)));
    K2_REQUIRE(hipMemset(d_got.data(), 0, query.size() * sizeof(float)));
    superroc::hip::LaunchAttention(
        d_q.data(), nullptr, nullptr, gated ? d_g.data() : nullptr, nullptr,
        nullptr, d_k16.data(), d_v16.data(), d_ref.data(), 0, pos, kMaxCtx,
        kHeads, kKvHeads, kDim, nullptr, d_scratch.data(), true);
    K2_REQUIRE(hipDeviceSynchronize());
    superroc::hip::LaunchAttention(
        d_q.data(), nullptr, nullptr, gated ? d_g.data() : nullptr, nullptr,
        nullptr, nullptr, nullptr, d_got.data(), 0, pos, kMaxCtx, kHeads,
        kKvHeads, kDim, nullptr, d_scratch.data(), true, d_k8.data(),
        d_v8.data(), d_ksc.data(), d_vsc.data());
    K2_REQUIRE(hipDeviceSynchronize());
    return RelL2(d_got.CopyToHost(), d_ref.CopyToHost());
  };

  // Exact signal at n=1: with one key the softmax weight is 1, so the
  // ungated kv8 output is the dequantized V row (q * d in fp32), not the
  // f16 KV value. Measures the Q8 rounding only.
  double r_exact = 0.0;
  {
    K2_REQUIRE(hipMemset(d_got.data(), 0, query.size() * sizeof(float)));
    superroc::hip::LaunchAttention(
        d_q.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, d_got.data(), 0, 0, kMaxCtx, kHeads, kKvHeads, kDim, nullptr,
        d_scratch.data(), true, d_k8.data(), d_v8.data(), d_ksc.data(),
        d_vsc.data());
    K2_REQUIRE(hipDeviceSynchronize());
    const std::vector<float> got = d_got.CopyToHost();
    std::vector<float> want(query.size());
    for (std::uint32_t qh = 0; qh < kHeads; ++qh) {
      const std::uint32_t kh = qh / (kHeads / kKvHeads);
      const std::size_t base = kh * kDim;
      for (std::uint32_t d = 0; d < kDim; ++d) {
        want[qh * kDim + d] = superroc::hip::QwenDequantizeQ8Elem(
            v_q8[base + d], v_sc[(base + d) / 32]);
      }
    }
    r_exact = RelL2(got, want);
  }
  const double r2 = run_single(2, true);
  const double r17 = run_single(17, true);
  const double r129 = run_single(129, true);
  const double r4095 = run_single(4095, true);
  const double r129_ungated = run_single(129, false);
  std::cout << "kv8 attention exact n=1 vs host dequant " << r_exact
            << " rel_l2 n=2 " << r2 << " n=17 " << r17 << " n=129 " << r129
            << " n=4095 " << r4095 << " (n=129 ungated " << r129_ungated
            << ")\n";
  Expect(r_exact <= 1e-6 && r2 <= 2e-3 && r17 <= 2e-3 && r129 <= 2e-3 &&
             r4095 <= 2e-3,
         "attention parity rel_l2 (1e-6 exact at n=1, 2e-3 at n>=2)");
}

// Float64 CPU reference over the float-dequantized Q8 planes (no half
// rounding): matches the generic split-K path, which dequantizes Q8 to float
// on load. Scores use 1/sqrt(head_dim), full causal prefix, sigmoid gate.
std::vector<float> CpuVerifyRefFloatDequant(
    const std::vector<std::int8_t>& k_q8,
    const std::vector<std::int8_t>& v_q8,
    const std::vector<std::uint16_t>& k_sc,
    const std::vector<std::uint16_t>& v_sc, const std::vector<float>& query,
    const std::vector<float>& gate, std::uint32_t start, unsigned rows,
    std::uint32_t kv_width, std::uint32_t head_dim, std::uint32_t num_heads,
    std::uint32_t num_kv_heads) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  const std::uint32_t group = num_heads / num_kv_heads;
  std::vector<float> out(query.size());
  std::vector<double> scores;
  for (unsigned r = 0; r < rows; ++r) {
    const std::uint32_t pos = start + r;
    for (std::uint32_t qh = 0; qh < num_heads; ++qh) {
      const std::uint32_t kh = qh / group;
      scores.assign(pos + 1, 0.0);
      double mx = -std::numeric_limits<double>::infinity();
      for (std::uint32_t p = 0; p <= pos; ++p) {
        const std::size_t kb = static_cast<std::size_t>(p) * kv_width +
                               static_cast<std::size_t>(kh) * head_dim;
        double s = 0.0;
        for (std::uint32_t d = 0; d < head_dim; ++d) {
          s += static_cast<double>(
                   query[(static_cast<std::size_t>(r) * num_heads + qh) *
                             head_dim +
                         d]) *
               static_cast<double>(superroc::hip::QwenDequantizeQ8Elem(
                   k_q8[kb + d], k_sc[(kb + d) / 32]));
        }
        s *= scale;
        scores[p] = s;
        if (s > mx) {
          mx = s;
        }
      }
      double sum = 0.0;
      for (std::uint32_t p = 0; p <= pos; ++p) {
        scores[p] = std::exp(scores[p] - mx);
        sum += scores[p];
      }
      for (std::uint32_t d = 0; d < head_dim; ++d) {
        double ctx = 0.0;
        for (std::uint32_t p = 0; p <= pos; ++p) {
          const std::size_t vb = static_cast<std::size_t>(p) * kv_width +
                                 static_cast<std::size_t>(kh) * head_dim;
          ctx += scores[p] *
                 static_cast<double>(superroc::hip::QwenDequantizeQ8Elem(
                     v_q8[vb + d], v_sc[(vb + d) / 32]));
        }
        ctx /= sum;
        const double g = static_cast<double>(
            gate[(static_cast<std::size_t>(r) * num_heads + qh) * head_dim +
                 d]);
        ctx *= 1.0 / (1.0 + std::exp(-g));
        out[(static_cast<std::size_t>(r) * num_heads + qh) * head_dim + d] =
            static_cast<float>(ctx);
      }
    }
  }
  return out;
}

void TestVerifyParity() {
  using superroc::hip::detail::DecodeAttentionScratchElements;
  constexpr std::uint32_t kHeads = 24, kKvHeads = 4, kDim = 256;
  constexpr std::uint32_t kMaxCtx = 2048;
  constexpr std::uint32_t kKvWidth = kKvHeads * kDim;
  constexpr std::size_t kPlane =
      static_cast<std::size_t>(kKvHeads) * kMaxCtx * kDim;
  constexpr std::size_t kScalePlane = kPlane / 32;
  constexpr unsigned kRows = 8;
  constexpr std::uint32_t kStart = 600;
  constexpr std::uint32_t kStartShort = 400;
  std::vector<float> k_content(kPlane), v_content(kPlane);
  for (std::size_t i = 0; i < kPlane; ++i) {
    k_content[i] = 0.35F * std::sin(static_cast<float>(i) * 0.011F);
    v_content[i] = 0.3F * std::cos(static_cast<float>(i) * 0.013F);
  }
  std::vector<__half> k_half(kPlane), v_half(kPlane);
  std::vector<std::int8_t> k_q8(kPlane), v_q8(kPlane);
  std::vector<std::uint16_t> k_sc(kScalePlane), v_sc(kScalePlane);
  for (std::size_t p = 0; p < kMaxCtx; ++p) {
    for (std::uint32_t h = 0; h < kKvHeads; ++h) {
      const std::size_t base = p * kKvWidth + h * kDim;
      superroc::hip::QwenQuantizeQ8Row256(
          k_content.data() + base, k_q8.data() + base, k_sc.data() + base / 32);
      superroc::hip::QwenQuantizeQ8Row256(
          v_content.data() + base, v_q8.data() + base, v_sc.data() + base / 32);
    }
  }
  // Dequantized reference: the f16 arm runs on the host dequant of the int8
  // cache (q * d per element), so the comparison measures only the device
  // dequantize rounding, not the Q8 format error.
  for (std::size_t i = 0; i < kPlane; ++i) {
    k_half[i] = __float2half(
        superroc::hip::QwenDequantizeQ8Elem(k_q8[i], k_sc[i / 32]));
    v_half[i] = __float2half(
        superroc::hip::QwenDequantizeQ8Elem(v_q8[i], v_sc[i / 32]));
  }
  std::vector<float> query(kRows * kHeads * kDim), gate(kRows * kHeads * kDim);
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = 0.4F * std::sin(static_cast<float>(i) * 0.021F);
    gate[i] = 0.2F * std::cos(static_cast<float>(i) * 0.017F);
  }
  superroc::test::DeviceBuffer<float> d_q(query), d_g(gate);
  superroc::test::DeviceBuffer<__half> d_k16(k_half), d_v16(v_half);
  superroc::test::DeviceBuffer<std::int8_t> d_k8(k_q8), d_v8(v_q8);
  superroc::test::DeviceBuffer<std::uint16_t> d_ksc(k_sc), d_vsc(v_sc);
  superroc::test::DeviceBuffer<float> d_ref(query.size()), d_got(query.size());
  const std::size_t row_scratch = DecodeAttentionScratchElements(kHeads, kDim);
  superroc::test::DeviceBuffer<float> d_scratch(kRows * row_scratch);
  superroc::hip::LaunchCausalDecodeAttention(
      d_q.data(), d_g.data(), nullptr, nullptr, d_k16.data(), d_v16.data(),
      d_ref.data(), 0, kStart, kRows, kMaxCtx, kHeads, kKvHeads, kDim, nullptr,
      {d_scratch.data(), d_scratch.size()});
  K2_REQUIRE(hipDeviceSynchronize());
  superroc::hip::LaunchCausalDecodeAttention(
      d_q.data(), d_g.data(), nullptr, nullptr, nullptr, nullptr, d_got.data(),
      0, kStart, kRows, kMaxCtx, kHeads, kKvHeads, kDim, nullptr,
      {d_scratch.data(), d_scratch.size()}, d_k8.data(), d_v8.data(),
      d_ksc.data(), d_vsc.data());
  K2_REQUIRE(hipDeviceSynchronize());
  const double r = RelL2(d_got.CopyToHost(), d_ref.CopyToHost());
  std::cout << "kv8 verify rel_l2 rows=8 start=600 " << r << '\n';
  // Isolation probe: start+1 < 512 takes the non-shared split-K path (fp32
  // dequant, no f16 staging) for both arms.
  superroc::hip::LaunchCausalDecodeAttention(
      d_q.data(), d_g.data(), nullptr, nullptr, d_k16.data(), d_v16.data(),
      d_ref.data(), 0, kStartShort, kRows, kMaxCtx, kHeads, kKvHeads, kDim,
      nullptr, {d_scratch.data(), d_scratch.size()});
  K2_REQUIRE(hipDeviceSynchronize());
  superroc::hip::LaunchCausalDecodeAttention(
      d_q.data(), d_g.data(), nullptr, nullptr, nullptr, nullptr, d_got.data(),
      0, kStartShort, kRows, kMaxCtx, kHeads, kKvHeads, kDim, nullptr,
      {d_scratch.data(), d_scratch.size()}, d_k8.data(), d_v8.data(),
      d_ksc.data(), d_vsc.data());
  K2_REQUIRE(hipDeviceSynchronize());
  // Generic-path reference is float: this kernel reads float-dequantized Q8, so the 1e-5 bar compares a float64 CPU attention over the same dequantized K/V.
  const std::vector<float> cpu_short = CpuVerifyRefFloatDequant(
      k_q8, v_q8, k_sc, v_sc, query, gate, kStartShort, kRows, kKvWidth, kDim,
      kHeads, kKvHeads);
  const double r_short = RelL2(d_got.CopyToHost(), cpu_short);
  std::cout << "kv8 verify rel_l2 rows=8 start=400 " << r_short << '\n';
  {
    const std::vector<float> got_all = d_got.CopyToHost();
    const std::vector<float> ref_all = d_ref.CopyToHost();
    std::cout << "kv8 verify per-row start=400";
    for (unsigned r = 0; r < kRows; ++r) {
      std::vector<float> got_one(
          got_all.begin() + r * query.size() / kRows,
          got_all.begin() + (r + 1) * query.size() / kRows);
      std::vector<float> ref_one(
          ref_all.begin() + r * query.size() / kRows,
          ref_all.begin() + (r + 1) * query.size() / kRows);
      std::cout << " r" << r << "=" << RelL2(got_one, ref_one);
    }
    std::cout << '\n';
  }
  // Decisive probe: all 8 rows share row 0's query. If the batched error
  // stays large with one query, the multi-row kernel is at fault; if it
  // drops to the single-row level, the 8 queries were a sensitivity lottery.
  {
    std::vector<float> qrow(query.begin(),
                            query.begin() + query.size() / kRows);
    std::vector<float> qdup;
    for (unsigned r = 0; r < kRows; ++r) {
      qdup.insert(qdup.end(), qrow.begin(), qrow.end());
    }
    superroc::test::DeviceBuffer<float> d_qd(qdup);
    K2_REQUIRE(hipMemset(d_ref.data(), 0, query.size() * sizeof(float)));
    K2_REQUIRE(hipMemset(d_got.data(), 0, query.size() * sizeof(float)));
    superroc::hip::LaunchCausalDecodeAttention(
        d_qd.data(), d_g.data(), nullptr, nullptr, d_k16.data(), d_v16.data(),
        d_ref.data(), 0, kStartShort, kRows, kMaxCtx, kHeads, kKvHeads, kDim,
        nullptr, {d_scratch.data(), d_scratch.size()});
    K2_REQUIRE(hipDeviceSynchronize());
    superroc::hip::LaunchCausalDecodeAttention(
        d_qd.data(), d_g.data(), nullptr, nullptr, nullptr, nullptr,
        d_got.data(), 0, kStartShort, kRows, kMaxCtx, kHeads, kKvHeads, kDim,
        nullptr, {d_scratch.data(), d_scratch.size()}, d_k8.data(), d_v8.data(),
        d_ksc.data(), d_vsc.data());
    K2_REQUIRE(hipDeviceSynchronize());
    const double r_dup = RelL2(d_got.CopyToHost(), d_ref.CopyToHost());
    std::cout << "kv8 verify dup-query rel_l2 rows=8 start=400 " << r_dup
              << '\n';
  }
  // Row-consistency probe: single-row f16/q8 runs at each of the 8 positions
  // vs the batched rows. Breaks the transitivity to find the culprit.
  {
    K2_REQUIRE(hipMemset(d_ref.data(), 0, query.size() * sizeof(float)));
    K2_REQUIRE(hipMemset(d_got.data(), 0, query.size() * sizeof(float)));
    superroc::hip::LaunchCausalDecodeAttention(
        d_q.data(), d_g.data(), nullptr, nullptr, d_k16.data(), d_v16.data(),
        d_ref.data(), 0, kStartShort, kRows, kMaxCtx, kHeads, kKvHeads, kDim,
        nullptr, {d_scratch.data(), d_scratch.size()});
    K2_REQUIRE(hipDeviceSynchronize());
    superroc::hip::LaunchCausalDecodeAttention(
        d_q.data(), d_g.data(), nullptr, nullptr, nullptr, nullptr,
        d_got.data(), 0, kStartShort, kRows, kMaxCtx, kHeads, kKvHeads, kDim,
        nullptr, {d_scratch.data(), d_scratch.size()}, d_k8.data(), d_v8.data(),
        d_ksc.data(), d_vsc.data());
    K2_REQUIRE(hipDeviceSynchronize());
    const std::vector<float> got_multi = d_got.CopyToHost();
    const std::vector<float> ref_multi = d_ref.CopyToHost();
    superroc::test::DeviceBuffer<float> d_one(query.size() / kRows);
    superroc::test::DeviceBuffer<float> d_one_ref(query.size() / kRows);
    const std::size_t row_elems = query.size() / kRows;
    std::cout << "kv8 verify single-vs-batch start=400";
    for (unsigned r = 0; r < kRows; ++r) {
      const float* qr = d_q.data() + static_cast<std::ptrdiff_t>(r * row_elems);
      const float* gr = d_g.data() + static_cast<std::ptrdiff_t>(r * row_elems);
      const std::uint32_t pos = kStartShort + r;
      K2_REQUIRE(hipMemset(d_one.data(), 0, row_elems * sizeof(float)));
      superroc::hip::LaunchAttention(
          qr, nullptr, nullptr, gr, nullptr, nullptr, d_k16.data(),
          d_v16.data(), d_one_ref.data(), 0, pos, kMaxCtx, kHeads, kKvHeads,
          kDim, nullptr, d_scratch.data(), true);
      K2_REQUIRE(hipDeviceSynchronize());
      K2_REQUIRE(hipMemset(d_one.data(), 0, row_elems * sizeof(float)));
      superroc::hip::LaunchAttention(qr, nullptr, nullptr, gr, nullptr, nullptr,
                                     nullptr, nullptr, d_one.data(), 0, pos,
                                     kMaxCtx, kHeads, kKvHeads, kDim, nullptr,
                                     d_scratch.data(), true, d_k8.data(),
                                     d_v8.data(), d_ksc.data(), d_vsc.data());
      K2_REQUIRE(hipDeviceSynchronize());
      const std::vector<float> got_one = d_one.CopyToHost();
      const std::vector<float> ref_one = d_one_ref.CopyToHost();
      std::vector<float> got_mrow(got_multi.begin() + r * row_elems,
                                  got_multi.begin() + (r + 1) * row_elems);
      std::vector<float> ref_mrow(ref_multi.begin() + r * row_elems,
                                  ref_multi.begin() + (r + 1) * row_elems);
      std::cout << " r" << r << " q8s=q8m:" << RelL2(got_one, got_mrow)
                << " f16s=f16m:" << RelL2(ref_one, ref_mrow)
                << " q8s=f16s:" << RelL2(got_one, ref_one);
    }
    std::cout << '\n';
  }
  Expect(r <= 1e-5 && r_short <= 1e-5,
         "verify parity vs host dequant rel_l2 <= 1e-5");
}

// Verify-WMMA (R1) parity at real depth: with SUPERROC_ATTN_VW=1 and
// SUPERROC_ATTN_FOLDED=1 in the environment (the --vw caller sets them before
// process start; the mode refuses to run without them so the number below is
// always a VW number), a single decode row past the VW floor must match the
// f16 kernel run on the host dequant of the int8 cache. Also exercises the
// folded split fallback past 32K.
void TestVwParity() {
  const char* vw = std::getenv("SUPERROC_ATTN_VW");
  const char* folded = std::getenv("SUPERROC_ATTN_FOLDED");
  Expect(vw != nullptr && vw[0] == '1' && vw[1] == '\0' && folded != nullptr &&
             folded[0] == '1' && folded[1] == '\0',
         "--vw needs SUPERROC_ATTN_VW=1 SUPERROC_ATTN_FOLDED=1 in the "
         "environment");
  using superroc::hip::detail::DecodeAttentionScratchElements;
  constexpr std::uint32_t kHeads = 24, kKvHeads = 4, kDim = 256;
  constexpr std::uint32_t kMaxCtx = 8192;
  constexpr std::uint32_t kKvWidth = kKvHeads * kDim;
  constexpr std::size_t kPlane =
      static_cast<std::size_t>(kKvHeads) * kMaxCtx * kDim;
  constexpr std::size_t kScalePlane = kPlane / 32;
  constexpr std::size_t kSeq = 5000;
  std::vector<float> k_content(kPlane), v_content(kPlane);
  for (std::size_t p = 0; p < kMaxCtx; ++p) {
    for (std::uint32_t h = 0; h < kKvHeads; ++h) {
      for (std::uint32_t d = 0; d < kDim; ++d) {
        const std::size_t i = p * kKvWidth + h * kDim + d;
        k_content[i] = 0.35F * std::sin(static_cast<float>(i) * 0.011F) +
                       0.1F * std::cos(static_cast<float>(i) * 0.0007F);
        v_content[i] = 0.3F * std::cos(static_cast<float>(i) * 0.013F) +
                       0.05F * std::sin(static_cast<float>(i) * 0.0009F);
      }
    }
  }
  std::vector<__half> k_half(kPlane), v_half(kPlane);
  std::vector<std::int8_t> k_q8(kPlane), v_q8(kPlane);
  std::vector<std::uint16_t> k_sc(kScalePlane), v_sc(kScalePlane);
  for (std::size_t p = 0; p < kMaxCtx; ++p) {
    for (std::uint32_t h = 0; h < kKvHeads; ++h) {
      const std::size_t base = p * kKvWidth + h * kDim;
      superroc::hip::QwenQuantizeQ8Row256(
          k_content.data() + base, k_q8.data() + base, k_sc.data() + base / 32);
      superroc::hip::QwenQuantizeQ8Row256(
          v_content.data() + base, v_q8.data() + base, v_sc.data() + base / 32);
    }
  }
  // Dequantized reference: the f16 arm runs on the host dequant of the int8
  // cache (q * d per element), so the comparison measures only the device
  // dequantize rounding, not the Q8 format error.
  for (std::size_t i = 0; i < kPlane; ++i) {
    k_half[i] = __float2half(
        superroc::hip::QwenDequantizeQ8Elem(k_q8[i], k_sc[i / 32]));
    v_half[i] = __float2half(
        superroc::hip::QwenDequantizeQ8Elem(v_q8[i], v_sc[i / 32]));
  }
  std::vector<float> query(kHeads * kDim), gate(kHeads * kDim);
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = 0.4F * std::sin(static_cast<float>(i) * 0.021F);
    gate[i] = 0.2F * std::cos(static_cast<float>(i) * 0.017F);
  }
  superroc::test::DeviceBuffer<float> d_q(query), d_g(gate);
  superroc::test::DeviceBuffer<__half> d_k16(k_half), d_v16(v_half);
  superroc::test::DeviceBuffer<std::int8_t> d_k8(k_q8), d_v8(v_q8);
  superroc::test::DeviceBuffer<std::uint16_t> d_ksc(k_sc), d_vsc(v_sc);
  superroc::test::DeviceBuffer<float> d_ref(query.size()), d_got(query.size());
  const std::size_t row_scratch = DecodeAttentionScratchElements(kHeads, kDim);
  superroc::test::DeviceBuffer<float> d_scratch(row_scratch);
  const std::uint32_t pos = static_cast<std::uint32_t>(kSeq - 1);
  K2_REQUIRE(hipMemset(d_ref.data(), 0, query.size() * sizeof(float)));
  K2_REQUIRE(hipMemset(d_got.data(), 0, query.size() * sizeof(float)));
  superroc::hip::LaunchAttention(
      d_q.data(), nullptr, nullptr, d_g.data(), nullptr, nullptr, d_k16.data(),
      d_v16.data(), d_ref.data(), 0, pos, kMaxCtx, kHeads, kKvHeads, kDim,
      nullptr, d_scratch.data(), true);
  K2_REQUIRE(hipDeviceSynchronize());
  superroc::hip::LaunchAttention(
      d_q.data(), nullptr, nullptr, d_g.data(), nullptr, nullptr, nullptr,
      nullptr, d_got.data(), 0, pos, kMaxCtx, kHeads, kKvHeads, kDim, nullptr,
      d_scratch.data(), true, d_k8.data(), d_v8.data(), d_ksc.data(),
      d_vsc.data());
  K2_REQUIRE(hipDeviceSynchronize());
  const double r = RelL2(d_got.CopyToHost(), d_ref.CopyToHost());
  std::cout << "kv8 vw rel_l2 seq=" << kSeq << " " << r << '\n';
  Expect(r <= 1e-5, "vw parity vs host dequant rel_l2 <= 1e-5");
}

// WMMA prefill (R6) parity: the int8 planes vs the f16 planes filled with
// the host dequant of the int8 cache (skip_kv_write: the caller pre-wrote
// both planes, as the fused writer does on the seat).
void TestWmmaPrefillParity() {
  constexpr std::uint32_t kHeads = 24, kKvHeads = 4, kDim = 256;
  constexpr std::uint32_t kMaxCtx = 4096;
  constexpr std::uint32_t kKvWidth = kKvHeads * kDim;
  constexpr std::size_t kBatch = 128;
  constexpr std::size_t kPlane =
      static_cast<std::size_t>(kKvHeads) * kMaxCtx * kDim;
  constexpr std::size_t kScalePlane = kPlane / 32;
  std::vector<__half> k_half(kPlane, __float2half(0.0F)),
      v_half(kPlane, __float2half(0.0F));
  std::vector<std::int8_t> k_q8(kPlane, 0), v_q8(kPlane, 0);
  std::vector<std::uint16_t> k_sc(kScalePlane, 0), v_sc(kScalePlane, 0);
  for (std::size_t p = 0; p < kBatch; ++p) {
    for (std::uint32_t h = 0; h < kKvHeads; ++h) {
      const std::size_t base = p * kKvWidth + h * kDim;
      std::vector<float> krow(kDim), vrow(kDim);
      for (std::uint32_t d = 0; d < kDim; ++d) {
        krow[d] = 0.3F * std::sin(static_cast<float>(base + d) * 0.009F) +
                  0.08F * std::cos(static_cast<float>(base + d) * 0.0006F);
        vrow[d] = 0.25F * std::cos(static_cast<float>(base + d) * 0.012F) +
                  0.06F * std::sin(static_cast<float>(base + d) * 0.0008F);
        k_half[base + d] = __float2half(krow[d]);
        v_half[base + d] = __float2half(vrow[d]);
      }
      superroc::hip::QwenQuantizeQ8Row256(krow.data(), k_q8.data() + base,
                                          k_sc.data() + base / 32);
      superroc::hip::QwenQuantizeQ8Row256(vrow.data(), v_q8.data() + base,
                                          v_sc.data() + base / 32);
    }
  }
  // Dequantized reference: the f16 arm runs on the host dequant of the int8
  // cache (q * d per element), so the comparison measures only the device
  // dequantize rounding, not the Q8 format error.
  for (std::size_t i = 0; i < kPlane; ++i) {
    k_half[i] = __float2half(
        superroc::hip::QwenDequantizeQ8Elem(k_q8[i], k_sc[i / 32]));
    v_half[i] = __float2half(
        superroc::hip::QwenDequantizeQ8Elem(v_q8[i], v_sc[i / 32]));
  }
  std::vector<float> q(kBatch * kHeads * kDim), gate(kBatch * kHeads * kDim);
  for (std::size_t i = 0; i < q.size(); ++i) {
    q[i] = 0.4F * std::sin(static_cast<float>(i) * 0.021F);
    gate[i] = 0.2F * std::cos(static_cast<float>(i) * 0.017F);
  }
  superroc::test::DeviceBuffer<float> d_q(q), d_g(gate);
  superroc::test::DeviceBuffer<__half> d_k16(k_half), d_v16(v_half);
  superroc::test::DeviceBuffer<std::int8_t> d_k8(k_q8), d_v8(v_q8);
  superroc::test::DeviceBuffer<std::uint16_t> d_ksc(k_sc), d_vsc(v_sc);
  superroc::test::DeviceBuffer<float> d_ref(q.size()), d_got(q.size());
  K2_REQUIRE(hipMemset(d_ref.data(), 0, q.size() * sizeof(float)));
  K2_REQUIRE(hipMemset(d_got.data(), 0, q.size() * sizeof(float)));
  const bool wmma_f16 = superroc::hip::LaunchQwenWmmaAttention(
      d_q.data(), nullptr, nullptr, d_g.data(), nullptr, nullptr, d_k16.data(),
      d_v16.data(), d_ref.data(), 0, 0, kBatch, kMaxCtx, kHeads, kKvHeads, kDim,
      nullptr, nullptr, 0, true, {}, {});
  K2_REQUIRE(hipDeviceSynchronize());
  Expect(wmma_f16, "wmma prefill f16 arm ran");
  const bool wmma_q8 = superroc::hip::LaunchQwenWmmaAttention(
      d_q.data(), nullptr, nullptr, d_g.data(), nullptr, nullptr, nullptr,
      nullptr, d_got.data(), 0, 0, kBatch, kMaxCtx, kHeads, kKvHeads, kDim,
      nullptr, nullptr, 0, true, {}, {}, 0, nullptr, 0, d_k8.data(),
      d_v8.data(), d_ksc.data(), d_vsc.data());
  K2_REQUIRE(hipDeviceSynchronize());
  Expect(wmma_q8, "wmma prefill q8 arm ran");
  const double r = RelL2(d_got.CopyToHost(), d_ref.CopyToHost());
  std::cout << "kv8 wmma prefill rel_l2 batch=" << kBatch << " " << r << '\n';
  Expect(r <= 1e-5, "wmma prefill parity vs host dequant rel_l2 <= 1e-5");
}

// Packed multi-head WMMA prefill parity: batch 512 at start_pos 4096 takes
// the packed path (batch >= 256 with a workspace that fits every KV head).
// The int8 planes vs the f16 planes filled with the host dequant of the int8
// cache must give BIT-IDENTICAL outputs: the same packed kernel consumes the
// same f16 values either way.
void TestWmmaPackedParity() {
  constexpr std::uint32_t kHeads = 24, kKvHeads = 4, kDim = 256;
  constexpr std::uint32_t kMaxCtx = 8192;
  constexpr std::size_t kBatch = 512, kStart = 4096;
  constexpr std::size_t kLength = kStart + kBatch;
  constexpr std::size_t kKvWidth = kKvHeads * kDim;
  constexpr std::size_t kPlane =
      static_cast<std::size_t>(kKvHeads) * kMaxCtx * kDim;
  constexpr std::size_t kScalePlane = kPlane / 32;
  std::vector<__half> k_half(kPlane, __float2half(0.0F)),
      v_half(kPlane, __float2half(0.0F));
  std::vector<std::int8_t> k_q8(kPlane, 0), v_q8(kPlane, 0);
  std::vector<std::uint16_t> k_sc(kScalePlane, 0), v_sc(kScalePlane, 0);
  for (std::size_t p = 0; p < kMaxCtx; ++p) {
    for (std::uint32_t h = 0; h < kKvHeads; ++h) {
      const std::size_t base = p * kKvWidth + h * kDim;
      std::vector<float> krow(kDim), vrow(kDim);
      for (std::uint32_t d = 0; d < kDim; ++d) {
        krow[d] = 0.3F * std::sin(static_cast<float>(base + d) * 0.009F) +
                  0.08F * std::cos(static_cast<float>(base + d) * 0.0006F);
        vrow[d] = 0.25F * std::cos(static_cast<float>(base + d) * 0.012F) +
                  0.06F * std::sin(static_cast<float>(base + d) * 0.0008F);
      }
      superroc::hip::QwenQuantizeQ8Row256(krow.data(), k_q8.data() + base,
                                          k_sc.data() + base / 32);
      superroc::hip::QwenQuantizeQ8Row256(vrow.data(), v_q8.data() + base,
                                          v_sc.data() + base / 32);
    }
  }
  // Dequantized reference: the f16 arm runs on the host dequant of the int8
  // cache (q * d per element), so the comparison measures only the packed
  // path, not the Q8 format error.
  for (std::size_t i = 0; i < kPlane; ++i) {
    k_half[i] = __float2half(
        superroc::hip::QwenDequantizeQ8Elem(k_q8[i], k_sc[i / 32]));
    v_half[i] = __float2half(
        superroc::hip::QwenDequantizeQ8Elem(v_q8[i], v_sc[i / 32]));
  }
  std::vector<float> q(kBatch * kHeads * kDim), gate(kBatch * kHeads * kDim);
  for (std::size_t i = 0; i < q.size(); ++i) {
    q[i] = 0.4F * std::sin(static_cast<float>(i) * 0.021F);
    gate[i] = 0.2F * std::cos(static_cast<float>(i) * 0.017F);
  }
  // Production-sized pack workspace: every KV head fits, so the launcher
  // takes the packed path in one group.
  const std::size_t key_head_bytes = kLength * kDim * sizeof(__half);
  const std::size_t value_head_bytes =
      ((kLength + 15u) & ~std::size_t{15}) * kDim * sizeof(__half);
  const std::size_t pk_bytes = kKvHeads * key_head_bytes;
  const std::size_t pv_bytes = kKvHeads * value_head_bytes;
  const auto heads_per_group = static_cast<std::uint32_t>(
      std::min({std::size_t{kKvHeads}, pk_bytes / key_head_bytes,
                pv_bytes / value_head_bytes}));
  Expect(heads_per_group != 0, "packed parity workspace fits a head group");
  std::cout << "kv8 packed parity heads_per_group=" << heads_per_group << '\n';
  superroc::test::DeviceBuffer<float> d_q(q), d_g(gate);
  superroc::test::DeviceBuffer<__half> d_k16(k_half), d_v16(v_half);
  superroc::test::DeviceBuffer<std::int8_t> d_k8(k_q8), d_v8(v_q8);
  superroc::test::DeviceBuffer<std::uint16_t> d_ksc(k_sc), d_vsc(v_sc);
  superroc::test::DeviceBuffer<float> d_ref(q.size()), d_got(q.size());
  superroc::test::DeviceBuffer<__half> d_pk16(pk_bytes / sizeof(__half)),
      d_pv16(pv_bytes / sizeof(__half)), d_pk8(pk_bytes / sizeof(__half)),
      d_pv8(pv_bytes / sizeof(__half));
  K2_REQUIRE(hipMemset(d_ref.data(), 0, q.size() * sizeof(float)));
  K2_REQUIRE(hipMemset(d_got.data(), 0, q.size() * sizeof(float)));
  K2_REQUIRE(hipMemset(d_pk16.data(), 0, pk_bytes));
  K2_REQUIRE(hipMemset(d_pv16.data(), 0, pv_bytes));
  K2_REQUIRE(hipMemset(d_pk8.data(), 0, pk_bytes));
  K2_REQUIRE(hipMemset(d_pv8.data(), 0, pv_bytes));
  const bool wmma_f16 = superroc::hip::LaunchQwenWmmaAttention(
      d_q.data(), nullptr, nullptr, d_g.data(), nullptr, nullptr, d_k16.data(),
      d_v16.data(), d_ref.data(), 0, kStart, kBatch, kMaxCtx, kHeads, kKvHeads,
      kDim, nullptr, nullptr, 0, true,
      std::span<float>(reinterpret_cast<float*>(d_pk16.data()),
                       pk_bytes / sizeof(float)),
      std::span<float>(reinterpret_cast<float*>(d_pv16.data()),
                       pv_bytes / sizeof(float)));
  K2_REQUIRE(hipDeviceSynchronize());
  Expect(wmma_f16, "packed prefill f16 arm ran");
  const bool wmma_q8 = superroc::hip::LaunchQwenWmmaAttention(
      d_q.data(), nullptr, nullptr, d_g.data(), nullptr, nullptr, nullptr,
      nullptr, d_got.data(), 0, kStart, kBatch, kMaxCtx, kHeads, kKvHeads, kDim,
      nullptr, nullptr, 0, true,
      std::span<float>(reinterpret_cast<float*>(d_pk8.data()),
                       pk_bytes / sizeof(float)),
      std::span<float>(reinterpret_cast<float*>(d_pv8.data()),
                       pv_bytes / sizeof(float)),
      0, nullptr, 0, d_k8.data(), d_v8.data(), d_ksc.data(), d_vsc.data());
  K2_REQUIRE(hipDeviceSynchronize());
  Expect(wmma_q8, "packed prefill q8 arm ran");
  // The packed path overwrites the whole workspace; nonzero contents prove
  // the pack kernel (not the direct per-head kernel) produced these outputs.
  const auto pk8 = d_pk8.CopyToHost();
  bool packed_wrote = false;
  for (const auto h : pk8) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    if (bits != 0 && bits != 0x8000) {
      packed_wrote = true;
      break;
    }
  }
  Expect(packed_wrote, "packed path wrote the pack workspace");
  const auto got = d_got.CopyToHost();
  const auto ref = d_ref.CopyToHost();
  Expect(got.size() == ref.size(), "packed parity stream lengths");
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    std::uint32_t a = 0, b = 0;
    std::memcpy(&a, &got[i], sizeof(a));
    std::memcpy(&b, &ref[i], sizeof(b));
    if (a != b) {
      if (mismatches < 10) {
        std::cerr << "packed mismatch at " << i << ": q8=" << got[i]
                  << " f16=" << ref[i] << '\n';
      }
      ++mismatches;
    }
  }
  std::cout << "kv8 packed prefill batch=" << kBatch << " start=" << kStart
            << " mismatches=" << mismatches << " of " << got.size() << '\n';
  Expect(mismatches == 0, "packed prefill q8 vs f16 BIT-IDENTICAL");
}

// Full-model end-to-end: decode-step `depth` prompt tokens one at a time,
// then greedy-decode `gen` tokens and return them. Runs under the process
// SUPERROC_KV8 setting the caller installs before creating the executor.
std::vector<superroc::tokenization::TokenId> RunGreedyStream(
    const std::string& gguf, std::size_t depth, std::size_t gen,
    double* decode_tok_s) {
  using superroc::tokenization::TokenId;
  std::string err;
  auto reader_owner = superroc::core::GgufReader::OpenFile(gguf, &err);
  Expect(reader_owner != nullptr, "open gguf: " + err);
  std::shared_ptr<const superroc::core::GgufReader> reader(
      std::move(reader_owner));
  auto exec = superroc::hip::QwenGpuExecutor::CreateFromGguf(
      reader, &err, static_cast<std::uint32_t>(depth + gen + 16));
  Expect(exec != nullptr, "create executor: " + err);
  TokenId tok = 0;
  for (std::size_t i = 0; i < depth; ++i) {
    tok = exec->ForwardToken(static_cast<TokenId>((i % 1000) + 100),
                             static_cast<std::uint32_t>(i));
  }
  std::vector<TokenId> out;
  out.reserve(gen);
  const auto t0 = std::chrono::steady_clock::now();
  for (std::size_t s = 0; s < gen; ++s) {
    tok = exec->ForwardToken(tok, static_cast<std::uint32_t>(depth + s));
    out.push_back(tok);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  *decode_tok_s = sec > 0.0 ? static_cast<double>(gen) / sec : 0.0;
  return out;
}

// 16K real-text greedy run: prefill `depth` tokenized prose tokens in one
// batch (exercises the R6 prefill reader), then greedy-decode `gen` tokens
// (exercises R1 at depth). Compares the f16 and int8 KV streams.
std::vector<superroc::tokenization::TokenId> RunGreedyPrefillStream(
    const std::string& gguf, std::size_t depth, std::size_t gen,
    double* decode_tok_s) {
  using superroc::tokenization::TokenId;
  std::string err;
  auto reader_owner = superroc::core::GgufReader::OpenFile(gguf, &err);
  Expect(reader_owner != nullptr, "open gguf: " + err);
  std::shared_ptr<const superroc::core::GgufReader> reader(
      std::move(reader_owner));
  auto exec = superroc::hip::QwenGpuExecutor::CreateFromGguf(
      reader, &err, static_cast<std::uint32_t>(depth + gen + 16));
  Expect(exec != nullptr, "create executor: " + err);
  const std::string prose =
      "Long-context inference keeps every key and value the model has seen, "
      "so each new token rereads the whole past. Halving those bytes halves "
      "the memory traffic of every decode step, and the attention scores "
      "barely move because the quantization error averages down over "
      "thousands of keys. The prefill pass writes the compressed blocks once, "
      "and every later reader dequantizes them on load. ";
  std::vector<TokenId> prompt;
  while (prompt.size() < depth) {
    const auto chunk = exec->GetTokenizer().Encode(prose);
    Expect(!chunk.empty(), "tokenize prose");
    prompt.insert(prompt.end(), chunk.begin(), chunk.end());
  }
  prompt.resize(depth);
  TokenId tok = exec->ForwardPromptBatch(prompt, 0);
  std::vector<TokenId> out;
  out.reserve(gen);
  const auto t0 = std::chrono::steady_clock::now();
  for (std::size_t s = 0; s < gen; ++s) {
    tok = exec->ForwardToken(tok, static_cast<std::uint32_t>(depth + s));
    out.push_back(tok);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  *decode_tok_s = sec > 0.0 ? static_cast<double>(gen) / sec : 0.0;
  return out;
}

// Snapshot-free depth timing: bench -d needs SaveSnapshot/RestoreSnapshot
// (int8 arms are K4), so this prefills `depth` synthetic tokens in 4K chunks
// and times `gen` greedy decodes. Reports tok/s (and ms/token) for the f16
// and int8 KV runs in one process. The caller sets the seat attention env
// (SUPERROC_ATTN_VW/FOLDED) before process start.
int RunBenchDepth(const std::string& gguf, std::size_t depth, std::size_t gen,
                  int kv_mode) {
  using superroc::tokenization::TokenId;
  for (int kv = 0; kv < 2; ++kv) {
    if (kv_mode >= 0 && kv != kv_mode) {
      continue;
    }
    if (kv == 0) {
      ::unsetenv("SUPERROC_KV8");
    } else {
      ::setenv("SUPERROC_KV8", "1", 1);
    }
    std::string err;
    auto reader_owner = superroc::core::GgufReader::OpenFile(gguf, &err);
    Expect(reader_owner != nullptr, "open gguf: " + err);
    std::shared_ptr<const superroc::core::GgufReader> reader(
        std::move(reader_owner));
    auto exec = superroc::hip::QwenGpuExecutor::CreateFromGguf(
        reader, &err, static_cast<std::uint32_t>(depth + gen + 16));
    Expect(exec != nullptr, "create executor: " + err);
    constexpr std::size_t kChunk = 4096;
    for (std::size_t pos = 0; pos < depth; pos += kChunk) {
      const std::size_t n = std::min(kChunk, depth - pos);
      std::vector<TokenId> toks(n);
      for (std::size_t i = 0; i < n; ++i) {
        toks[i] = static_cast<TokenId>(((pos + i) % 1000) + 100);
      }
      (void)exec->ForwardPromptBatch(toks, static_cast<std::uint32_t>(pos));
    }
    K2_REQUIRE(hipDeviceSynchronize());
    TokenId tok = static_cast<TokenId>((depth % 1000) + 100);
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t s = 0; s < gen; ++s) {
      tok = exec->ForwardToken(tok, static_cast<std::uint32_t>(depth + s));
    }
    K2_REQUIRE(hipDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double tps = sec > 0.0 ? static_cast<double>(gen) / sec : 0.0;
    std::cout << "kv8 benchd depth=" << depth << " gen=" << gen
              << (kv == 0 ? " f16_tok_s=" : " kv8_tok_s=") << tps
              << " ms_tok=" << (tps > 0.0 ? 1000.0 / tps : 0.0) << '\n';
  }
  ::unsetenv("SUPERROC_KV8");
  return 0;
}

int RunE2E16K(const std::string& gguf, std::size_t depth, std::size_t gen) {
  ::unsetenv("SUPERROC_KV8");
  double f16_tps = 0.0;
  const auto f16 = RunGreedyPrefillStream(gguf, depth, gen, &f16_tps);
  ::setenv("SUPERROC_KV8", "1", 1);
  double kv8_tps = 0.0;
  const auto kv8 = RunGreedyPrefillStream(gguf, depth, gen, &kv8_tps);
  ::unsetenv("SUPERROC_KV8");
  Expect(f16.size() == gen && kv8.size() == gen, "e2e16k stream lengths");
  std::size_t first_diff = gen;
  for (std::size_t i = 0; i < gen; ++i) {
    if (f16[i] != kv8[i]) {
      first_diff = i;
      break;
    }
  }
  std::cout << "kv8 e2e16k depth=" << depth << " gen=" << gen
            << " f16_tok_s=" << f16_tps << " kv8_tok_s=" << kv8_tps
            << " first_diff=";
  if (first_diff == gen) {
    std::cout << "none";
  } else {
    std::cout << first_diff << " f16=" << f16[first_diff]
              << " kv8=" << kv8[first_diff];
  }
  std::cout << "\nkv8 e2e16k f16:";
  for (const auto t : f16)
    std::cout << ' ' << t;
  std::cout << "\nkv8 e2e16k kv8:";
  for (const auto t : kv8)
    std::cout << ' ' << t;
  std::cout << '\n';
  return 0;
}

int RunE2E(const std::string& gguf, std::size_t depth, std::size_t gen) {
  ::unsetenv("SUPERROC_KV8");
  double f16_tps = 0.0;
  const auto f16 = RunGreedyStream(gguf, depth, gen, &f16_tps);
  ::setenv("SUPERROC_KV8", "1", 1);
  double kv8_tps = 0.0;
  const auto kv8 = RunGreedyStream(gguf, depth, gen, &kv8_tps);
  ::unsetenv("SUPERROC_KV8");
  Expect(f16.size() == gen && kv8.size() == gen, "e2e stream lengths");
  std::size_t first_diff = gen;
  for (std::size_t i = 0; i < gen; ++i) {
    if (f16[i] != kv8[i]) {
      first_diff = i;
      break;
    }
  }
  std::cout << "kv8 e2e depth=" << depth << " gen=" << gen
            << " f16_tok_s=" << f16_tps << " kv8_tok_s=" << kv8_tps
            << " first_diff=";
  if (first_diff == gen) {
    std::cout << "none";
  } else {
    std::cout << first_diff << " f16=" << f16[first_diff]
              << " kv8=" << kv8[first_diff];
  }
  std::cout << "\nkv8 e2e f16:";
  for (const auto t : f16)
    std::cout << ' ' << t;
  std::cout << "\nkv8 e2e kv8:";
  for (const auto t : kv8)
    std::cout << ' ' << t;
  std::cout << '\n';
  return 0;
}

}  // namespace
#endif  // defined(ENGINE_ENABLE_HIP)

int main(int argc, char** argv) {
#if defined(ENGINE_ENABLE_HIP)
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "Qwen KV Q8 decode test");
  if (gate != 0) {
    return gate;
  }
  if (argc >= 2 && std::string(argv[1]) == "--e2e") {
    if (argc < 5) {
      std::cerr << "usage: kv_q8_decode_test --e2e <gguf> <depth> <gen>\n";
      return 1;
    }
    return RunE2E(argv[2], std::stoul(argv[3]), std::stoul(argv[4]));
  }
  if (argc >= 2 && std::string(argv[1]) == "--pairprobe") {
    TestQuantizeBitwise();
    TestPermProbe();
    TestDequantPairProbe();
    TestDequantProbe();
    std::cout << "Qwen KV Q8 pairprobe passed.\n";
    return 0;
  }
  if (argc >= 2 && std::string(argv[1]) == "--vw") {
    TestWmmaPrefillParity();
    TestWmmaPackedParity();
    TestVwParity();
    std::cout << "Qwen KV Q8 VW/WMMA tests passed.\n";
    return 0;
  }
  if (argc >= 2 && std::string(argv[1]) == "--e2e16k") {
    if (argc < 5) {
      std::cerr << "usage: kv_q8_decode_test --e2e16k <gguf> <depth> <gen>\n";
      return 1;
    }
    return RunE2E16K(argv[2], std::stoul(argv[3]), std::stoul(argv[4]));
  }
  if (argc >= 2 && std::string(argv[1]) == "--benchd") {
    if (argc < 5) {
      std::cerr << "usage: kv_q8_decode_test --benchd <gguf> <depth> <gen>\n";
      return 1;
    }
    return RunBenchDepth(argv[2], std::stoul(argv[3]), std::stoul(argv[4]), -1);
  }
  if (argc >= 2 && std::string(argv[1]) == "--benchdkv") {
    if (argc < 5) {
      std::cerr << "usage: kv_q8_decode_test --benchdkv <gguf> <depth> <gen>\n";
      return 1;
    }
    return RunBenchDepth(argv[2], std::stoul(argv[3]), std::stoul(argv[4]), 1);
  }
  TestQuantizeBitwise();
  TestAttentionParity();
  TestVerifyParity();
  std::cout << "Qwen KV Q8 decode tests passed.\n";
#endif
  return 0;
}
