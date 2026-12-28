#include <chrono>

#include "src/core/rocm_fp4/q4_down91.hpp"
#include "src/core/rocm_fp4/q4_ssm78.hpp"
#include "src/core/rocm_fp4/q4_ssm86.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/pack63.hpp"
// (a) FP4->F16 decode exactness vs the
// superroc_fp4_elem CPU oracle (all 16 codes x all 256 scale bytes x types
// 100/101, bitwise + max_abs); (b) Fp4DenseF16Gemm vs an F64 reference on
// every dense (m, k) at 16/96/1024/2048 tokens, next to DenseF16Gemm/Q8_0's
// own error, plus bitwise determinism; 6(a) FP4->int8 code exactness;
// 6(b) Fp4Int8Gemm vs F64 on 320x10240 and 2560x6144; mixer F16-vs-F32
// equivalence. Run on an otherwise idle GPU. (LANGUAGE HIP.)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/grid_tile.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/fp4_f16.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/parallel_ranges.hpp"
#include "tests/testing/step_set.hpp"

using superroc::test::OrInf;

namespace {
namespace rocm = superroc::models::qwen38_flash_next::rocm;
namespace fp4 = rocm::fp4_f16;

int failures = 0;

// 20:02 fault ruling: a dead context must FAIL the test. Every HIP call is
// checked and every launch is followed by hipGetLastError + a checked sync;
// any error aborts with the case name (never a tainted PASS).
const char* g_hip_case = "startup";
[[noreturn]] void LfpHipDie(hipError_t e, const char* what, int line) {
  std::printf("HIP FATAL [%s] %s:%d: %s (%d)\n", g_hip_case, what, line,
              hipGetErrorString(e), static_cast<int>(e));
  std::fflush(stdout);
  std::exit(1);
}
inline void LfpHipCheck(hipError_t e, const char* what, int line) {
  if (e != hipSuccess) {
    LfpHipDie(e, what, line);
  }
}
#define LFP_HIP_CHECK(x) LfpHipCheck((x), #x, __LINE__)
#define LFP_LAUNCHED() \
  LfpHipCheck(hipGetLastError(), "hipGetLastError", __LINE__)
void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    ++failures;
  }
}

std::uint64_t rng = 0xFEDCBA987654321ULL;
std::uint64_t Next() {
  rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return rng >> 11;
}

// One thread decodes one block with the exact device function the kernel uses.
__global__ void DecodeCheckKernel(const std::uint8_t* blocks,
                                  std::uint16_t* out, int n_blocks,
                                  int stride) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n_blocks) {
    return;
  }
  const std::uint8_t* blk = blocks + static_cast<std::size_t>(i) * stride;
  std::uint32_t code4[4];
  __builtin_memcpy(code4, blk, 16);
  __half2 h[16];
  const bool fast = stride == 17;
  fp4::Fp4DecodeBlock(code4, blk[16], fast ? blk[16] : blk[17], h);
  __builtin_memcpy(out + static_cast<std::size_t>(i) * 32, h, 64);
}

// The same with the short decode of the register-weight tile.
__global__ void DecodeTailCheckKernel(const std::uint8_t* blocks,
                                      std::uint16_t* out, int n_blocks,
                                      int stride) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n_blocks) {
    return;
  }
  const std::uint8_t* blk = blocks + static_cast<std::size_t>(i) * stride;
  std::uint32_t code4[4];
  std::uint32_t tail = 0;
  __builtin_memcpy(code4, blk, 16);
  __builtin_memcpy(&tail, blk + stride - 4, 4);
  std::uint32_t h[16];
  if (stride == 17) {
    fp4::Fp4DecodeBlockTail<true>(code4, tail, h, h + 8);
  } else {
    fp4::Fp4DecodeBlockTail<false>(code4, tail, h, h + 8);
  }
  __builtin_memcpy(out + static_cast<std::size_t>(i) * 32, h, 64);
}

// 4(a): every nibble value in both halves, every scale byte, both types.
// Type 100 runs the full 256x256 (s0, s1) cross product. Both device decodes
// and the host packer of expanded weights must give the same bits, and every
// zero must be +0: the matrix instruction returns other low bits for -0.
void DecodeExactness() {
  g_hip_case = __func__;
  for (int type = 100; type <= 101; ++type) {
    const bool fast = type == 101;
    const int stride = fast ? 17 : 18;
    const int n_blocks = fast ? 256 : 65536;
    std::vector<std::uint8_t> blocks(static_cast<std::size_t>(n_blocks) *
                                     stride);
    for (int b = 0; b < n_blocks; ++b) {
      std::uint8_t* blk = &blocks[static_cast<std::size_t>(b) * stride];
      for (int i = 0; i < 16; ++i) {
        blk[i] = static_cast<std::uint8_t>(i | ((15 - i) << 4));
      }
      if (fast) {
        blk[16] = static_cast<std::uint8_t>(b);
      } else {
        blk[16] = static_cast<std::uint8_t>(b & 0xFF);
        blk[17] = static_cast<std::uint8_t>((b >> 8) & 0xFF);
      }
    }
    std::uint8_t* d_blocks = nullptr;
    std::uint16_t* d_out = nullptr;
    LFP_HIP_CHECK(hipMalloc(&d_blocks, blocks.size()));
    LFP_HIP_CHECK(
        hipMalloc(&d_out, static_cast<std::size_t>(n_blocks) * 32 * 2));
    LFP_HIP_CHECK(hipMemcpy(d_blocks, blocks.data(), blocks.size(),
                            hipMemcpyHostToDevice));
    const int threads = 256;
    DecodeCheckKernel<<<(n_blocks + threads - 1) / threads, threads, 0,
                        nullptr>>>(d_blocks, d_out, n_blocks, stride);
    LFP_LAUNCHED();
    LFP_HIP_CHECK(hipDeviceSynchronize());
    std::vector<std::uint16_t> out(static_cast<std::size_t>(n_blocks) * 32);
    LFP_HIP_CHECK(
        hipMemcpy(out.data(), d_out, out.size() * 2, hipMemcpyDeviceToHost));
    DecodeTailCheckKernel<<<(n_blocks + threads - 1) / threads, threads, 0,
                            nullptr>>>(d_blocks, d_out, n_blocks, stride);
    LFP_LAUNCHED();
    LFP_HIP_CHECK(hipDeviceSynchronize());
    std::vector<std::uint16_t> out_tail(out.size());
    LFP_HIP_CHECK(hipMemcpy(out_tail.data(), d_out, out.size() * 2,
                            hipMemcpyDeviceToHost));
    Check(out == out_tail,
          "4a the two decodes differ type " + std::to_string(type));
    double max_abs = 0.0;
    long bit_bad = 0;
    long zeros = 0;
    for (int b = 0; b < n_blocks; ++b) {
      const std::uint8_t* blk = &blocks[static_cast<std::size_t>(b) * stride];
      for (int j = 0; j < 32; ++j) {
        const float ref = superroc_fp4_elem(type, blk, j);
        const std::uint16_t got = out[static_cast<std::size_t>(b) * 32 + j];
        __half gh;
        __builtin_memcpy(&gh, &got, 2);
        const double d = std::fabs(static_cast<double>(__half2float(gh)) - ref);
        if (d > max_abs) {
          max_abs = d;
        }
        const __half rh = __float2half_rn(ref);
        std::uint16_t want = 0;
        __builtin_memcpy(&want, &rh, 2);
        // The reference's F32 (-x)*(+0) is -0; the device rule is +0.
        if ((want & 0x7FFF) == 0) {
          want = 0;
          ++zeros;
        }
        const unsigned nib = (blk[j % 16] >> (j < 16 ? 0 : 4)) & 15U;
        const std::uint8_t scale = blk[fast || j < 16 ? 16 : 17];
        if (got != want || superroc::core::ssm86::Product(scale, nib) != want) {
          ++bit_bad;
        }
      }
    }
    std::printf("4a type=%d blocks=%d max_abs=%.3g bitwise_bad=%ld zeros=%ld\n",
                type, n_blocks, max_abs, bit_bad, zeros);
    Check(max_abs == 0.0, "4a max_abs != 0 type " + std::to_string(type));
    Check(bit_bad == 0, "4a bitwise mismatch type " + std::to_string(type));
    LFP_HIP_CHECK(hipFree(d_blocks));
    LFP_HIP_CHECK(hipFree(d_out));
  }
  // The host scale reference matches the oracle on all 256 bytes (value).
  for (int e = 0; e < 256; ++e) {
    __half h;
    const std::uint16_t bits =
        fp4::Fp4ScaleByteToHalf(static_cast<std::uint8_t>(e));
    __builtin_memcpy(&h, &bits, 2);
    const float ref = superroc_fp4_ue4m3_half(static_cast<std::uint8_t>(e));
    if (static_cast<double>(__half2float(h)) != static_cast<double>(ref)) {
      Check(false, "host scale table mismatch e=" + std::to_string(e));
      break;
    }
  }
}

struct Dev {
  void* p = nullptr;
  explicit Dev(std::size_t n) { LFP_HIP_CHECK(hipMalloc(&p, n ? n : 1)); }
  ~Dev() { LFP_HIP_CHECK(hipFree(p)); }
};

std::vector<std::uint8_t> MakeFp4(std::size_t m, std::size_t k, bool fast) {
  const std::size_t nb = k / 32;
  const std::size_t bb = fast ? 17 : 18;
  std::vector<std::uint8_t> w(m * nb * bb);
  for (std::size_t i = 0; i < w.size(); ++i) {
    w[i] = static_cast<std::uint8_t>(Next() & 0xFF);
  }
  return w;
}

std::vector<std::uint8_t> MakeQ80(std::size_t m, std::size_t k) {
  const std::size_t nb = k / 32;
  std::vector<std::uint8_t> w(m * nb * 34);
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t b = 0; b < nb; ++b) {
      std::uint8_t* blk = &w[(r * nb + b) * 34];
      const __half d = __float2half(0.02f);
      __builtin_memcpy(blk, &d, 2);
      for (int i = 0; i < 32; ++i) {
        blk[2 + i] = static_cast<std::uint8_t>(Next() & 0xFF);
      }
    }
  }
  return w;
}

// One Q8_0 row as F32: the half scale times a signed byte is exact in F32.
void DequantRowQ80(const std::uint8_t* wrow, float* out, std::size_t k) {
  for (std::size_t i = 0; i < k; ++i) {
    const std::uint8_t* blk = wrow + (i / 32) * 34;
    __half d;
    __builtin_memcpy(&d, blk, 2);
    out[i] = __half2float(d) * static_cast<std::int8_t>(blk[2 + i % 32]);
  }
}

void GemmCase(std::size_t batch, std::size_t m, std::size_t k, bool fast) {
  g_hip_case = __func__;
  const std::size_t bb = fast ? 17 : 18;
  const auto w = MakeFp4(m, k, fast);
  const auto wq = MakeQ80(m, k);
  std::vector<__half> xh(batch * k);
  for (__half& v : xh) {
    v = __float2half(static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f);
  }
  Dev d_w(w.size()), d_wq(wq.size()), d_x(xh.size() * 2), d_o1(batch * m * 4),
      d_o2(batch * m * 4), d_oq(batch * m * 4);
  LFP_HIP_CHECK(hipMemcpy(d_w.p, w.data(), w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemcpy(d_wq.p, wq.data(), wq.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_x.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  const bool ok1 =
      rocm::Fp4DenseF16Gemm(d_w.p, static_cast<const __half*>(d_x.p),
                            static_cast<float*>(d_o1.p), batch, m, k, fast, st);
  LFP_LAUNCHED();
  const bool ok2 =
      rocm::Fp4DenseF16Gemm(d_w.p, static_cast<const __half*>(d_x.p),
                            static_cast<float*>(d_o2.p), batch, m, k, fast, st);
  LFP_LAUNCHED();
  const bool okq =
      rocm::DenseF16Gemm(d_wq.p, static_cast<const __half*>(d_x.p),
                         static_cast<float*>(d_oq.p), batch, m, k, st);
  LFP_LAUNCHED();
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  Check(ok1 && ok2 && okq, "launcher returned false");
  std::vector<float> o1(batch * m), o2(batch * m), oq(batch * m);
  LFP_HIP_CHECK(
      hipMemcpy(o1.data(), d_o1.p, o1.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(o2.data(), d_o2.p, o2.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(oq.data(), d_oq.p, oq.size() * 4, hipMemcpyDeviceToHost));
  Check(std::memcmp(o1.data(), o2.data(), o1.size() * 4) == 0,
        "nondeterministic GEMM");
  // Sampled F64 reference: all rows/tokens when small, else strided.
  const std::size_t n_rt = m <= 640 ? m : 256;
  const std::size_t n_tt = batch <= 96 ? batch : 64;
  double max_abs = 0.0, max_abs_q = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0,
         dot_q = 0.0, n1_q = 0.0, n2_q = 0.0, max_ref = 0.0;
  bool finite = true;
  for (float v : o1) {
    if (!std::isfinite(v)) {
      finite = false;
    }
  }
  Check(finite, "non-finite output");
  // F64 dots over K-ascending exact dequantized weights: refs[row][token].
  std::vector<float> xs(n_tt * k);
  for (std::size_t b = 0; b < n_tt; ++b) {
    const std::size_t t = batch <= 96 ? b : b * batch / n_tt;
    for (std::size_t i = 0; i < k; ++i) {
      xs[b * k + i] = __half2float(xh[t * k + i]);
    }
  }
  std::vector<double> refs(n_rt * n_tt), refs_q(n_rt * n_tt);
  superroc::test::ParallelRanges(n_rt, [&](std::size_t begin, std::size_t end) {
    std::vector<float> row(k);
    for (std::size_t a = begin; a < end; ++a) {
      const std::size_t r = m <= 640 ? a : a * m / n_rt;
      superroc_fp4_dequant_row(fast ? 101 : 100, &w[r * (k / 32) * bb],
                               row.data(), static_cast<int>(k));
      superroc::test::DotRows(xs.data(), n_tt, k, row.data(), &refs[a * n_tt]);
      DequantRowQ80(&wq[r * (k / 32) * 34], row.data(), k);
      superroc::test::DotRows(xs.data(), n_tt, k, row.data(),
                              &refs_q[a * n_tt]);
    }
  });
  for (std::size_t a = 0; a < n_rt; ++a) {
    const std::size_t r = m <= 640 ? a : a * m / n_rt;
    for (std::size_t b = 0; b < n_tt; ++b) {
      const std::size_t t = batch <= 96 ? b : b * batch / n_tt;
      const double ref = refs[a * n_tt + b];
      const double got = o1[t * m + r];
      const double refq = refs_q[a * n_tt + b];
      const double gotq = oq[t * m + r];
      max_abs = std::max(max_abs, OrInf(std::fabs(got - ref)));
      max_ref = std::max(max_ref, std::fabs(ref));
      max_abs_q = std::max(max_abs_q, OrInf(std::fabs(gotq - refq)));
      dot += got * ref;
      n1 += got * got;
      n2 += ref * ref;
      dot_q += gotq * refq;
      n1_q += gotq * gotq;
      n2_q += refq * refq;
    }
  }
  const double cos = dot / std::sqrt(n1 * n2);
  const double cos_q = dot_q / std::sqrt(n1_q * n2_q);
  std::printf(
      "4b %s batch=%4zu m=%5zu k=%5zu max_abs=%.3g (%.1e of %.3g) cos=%.9f | "
      "Q8_0 max_abs=%.3g cos=%.9f\n",
      fast ? "101" : "100", batch, m, k, max_abs, max_abs / max_ref, max_ref,
      cos, max_abs_q, cos_q);
  Check(cos > 0.9999, "low cosine");
  LFP_HIP_CHECK(hipStreamDestroy(st));
}

// One thread decodes one nibble dword with the int8 device function.
__global__ void Int8CheckKernel(const std::uint32_t* nibs, std::uint32_t* out,
                                int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) {
    return;
  }
  fp4::Fp4NibblesToInt8(nibs[i], out[i]);
}

// 6(a): int8 code bytes match superroc_fp4_rocmfp4_code on every nibble, in
// every lane, with garbage upper bits set (the contract ignores them).
void Int8Exactness() {
  g_hip_case = __func__;
  std::vector<std::uint32_t> nibs;
  for (int b = 0; b < 256; ++b) {
    nibs.push_back(static_cast<std::uint32_t>(b * 0x01010101u));
  }
  for (int r = 0; r < 256; ++r) {
    nibs.push_back(static_cast<std::uint32_t>(Next() | 0xF0F0F0F0u));
  }
  const int n = static_cast<int>(nibs.size());
  Dev d_n(n * 4), d_o(n * 4);
  LFP_HIP_CHECK(hipMemcpy(d_n.p, nibs.data(), n * 4, hipMemcpyHostToDevice));
  const int threads = 256;
  Int8CheckKernel<<<(n + threads - 1) / threads, threads, 0, nullptr>>>(
      static_cast<const std::uint32_t*>(d_n.p),
      static_cast<std::uint32_t*>(d_o.p), n);
  LFP_LAUNCHED();
  LFP_HIP_CHECK(hipDeviceSynchronize());
  std::vector<std::uint32_t> out(n);
  LFP_HIP_CHECK(hipMemcpy(out.data(), d_o.p, n * 4, hipMemcpyDeviceToHost));
  long bad = 0;
  for (int i = 0; i < n; ++i) {
    for (int lane = 0; lane < 4; ++lane) {
      const int nib = (nibs[i] >> (lane * 8)) & 0xF;
      const auto got = static_cast<std::int8_t>((out[i] >> (lane * 8)) & 0xFF);
      const int want =
          superroc_fp4_rocmfp4_code(static_cast<std::uint32_t>(nib));
      if (got != want) {
        ++bad;
      }
    }
  }
  std::printf("6a nibbles=%d bad=%ld\n", n * 4, bad);
  Check(bad == 0, "6a int8 code mismatch");
  // The host float-scale twin matches the oracle on all 256 bytes, exactly.
  for (int e = 0; e < 256; ++e) {
    const float got = fp4::Fp4ScaleByteToFloat(static_cast<std::uint8_t>(e));
    const float ref = superroc_fp4_ue4m3_half(static_cast<std::uint8_t>(e));
    if (got != ref) {
      Check(false, "host float scale mismatch e=" + std::to_string(e));
      break;
    }
  }
}

// Tiled-Q8 host parse (mirrors QuantizeQ8TiledKernel's layout: 576-byte
// tiles, two 256-byte code halves of 16 tokens x 16 codes, 16 float
// scales at byte 512).
float TiledQ8At(const std::uint8_t* tiled, std::size_t k, std::size_t t,
                std::size_t i) {
  const std::size_t nb = k / 32;
  const std::size_t kb = i / 32, lane = i % 32;
  const std::size_t half = lane >> 4, pos = lane & 15;
  const std::size_t tt = t / 16, tl = t % 16;
  const std::uint8_t* tile = tiled + ((tt * nb + kb) * 576);
  const auto q = static_cast<std::int8_t>(tile[half * 256 + tl * 16 + pos]);
  float d = 0;
  __builtin_memcpy(&d, tile + 512 + tl * 4, 4);
  return q * d;
}

// 6(b): Fp4Int8Gemm vs F64 references (FAST only): against the QUANTIZED
// activations (isolates kernel error: int32-exact math plus F32 scale
// products) and against the float activations (total path error).
void Int8GemmCase(std::size_t batch, std::size_t m, std::size_t k) {
  g_hip_case = __func__;
  // Realistic scales (exp <= 3): edge scales would overflow downstream
  // F16 products; the kernel math is scale-agnostic and 6(a) covers the
  // full scale range exactly.
  auto w = MakeFp4(m, k, true);
  const std::size_t nb = k / 32;
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t b = 0; b < nb; ++b) {
      w[(r * nb + b) * 17 + 16] &= 0x1F;
    }
  }
  std::vector<float> xf(batch * k);
  for (float& v : xf) {
    v = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
  }
  const std::size_t qb = rocm::Q8TiledBytes(batch, k);
  Dev d_w(w.size()), d_x(xf.size() * 4), d_q(qb), d_o1(batch * m * 4),
      d_o2(batch * m * 4);
  LFP_HIP_CHECK(hipMemcpy(d_w.p, w.data(), w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_x.p, xf.data(), xf.size() * 4, hipMemcpyHostToDevice));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  rocm::QuantizeQ8Tiled(static_cast<const float*>(d_x.p), d_q.p, batch, k, st);
  LFP_LAUNCHED();
  const bool ok1 = rocm::Fp4Int8Gemm(d_w.p, d_q.p, static_cast<float*>(d_o1.p),
                                     batch, m, k, true, st);
  LFP_LAUNCHED();
  const bool ok2 = rocm::Fp4Int8Gemm(d_w.p, d_q.p, static_cast<float*>(d_o2.p),
                                     batch, m, k, true, st);
  LFP_LAUNCHED();
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  Check(ok1 && ok2, "int8 launcher returned false");
  std::vector<float> o1(batch * m), o2(batch * m);
  std::vector<std::uint8_t> q(qb);
  LFP_HIP_CHECK(
      hipMemcpy(o1.data(), d_o1.p, o1.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(o2.data(), d_o2.p, o2.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipMemcpy(q.data(), d_q.p, qb, hipMemcpyDeviceToHost));
  Check(std::memcmp(o1.data(), o2.data(), o1.size() * 4) == 0,
        "nondeterministic int8 GEMM");
  bool finite = true;
  for (float v : o1) {
    if (!std::isfinite(v)) {
      finite = false;
    }
  }
  Check(finite, "non-finite int8 output");
  const std::size_t n_rt = m <= 640 ? m : 64;
  const std::size_t n_tt = batch <= 96 ? batch : 32;
  double max_k = 0.0, max_ref = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
  double max_t = 0.0, dott = 0.0, n1t = 0.0, n2t = 0.0;
  // refs[row][token] against the quantized activations, refs_t against the
  // float ones.
  std::vector<float> xs(n_tt * k), xs_t(n_tt * k);
  for (std::size_t b = 0; b < n_tt; ++b) {
    const std::size_t t = batch <= 96 ? b : b * batch / n_tt;
    for (std::size_t i = 0; i < k; ++i) {
      xs[b * k + i] = TiledQ8At(q.data(), k, t, i);
      xs_t[b * k + i] = xf[t * k + i];
    }
  }
  std::vector<double> refs(n_rt * n_tt), refs_t(n_rt * n_tt);
  superroc::test::ParallelRanges(n_rt, [&](std::size_t begin, std::size_t end) {
    std::vector<float> row(k);
    for (std::size_t a = begin; a < end; ++a) {
      const std::size_t r = m <= 640 ? a : a * m / n_rt;
      superroc_fp4_dequant_row(101, &w[r * (k / 32) * 17], row.data(),
                               static_cast<int>(k));
      superroc::test::DotRows(xs.data(), n_tt, k, row.data(), &refs[a * n_tt]);
      superroc::test::DotRows(xs_t.data(), n_tt, k, row.data(),
                              &refs_t[a * n_tt]);
    }
  });
  for (std::size_t a = 0; a < n_rt; ++a) {
    const std::size_t r = m <= 640 ? a : a * m / n_rt;
    for (std::size_t b = 0; b < n_tt; ++b) {
      const std::size_t t = batch <= 96 ? b : b * batch / n_tt;
      const double ref = refs[a * n_tt + b];
      const double reft = refs_t[a * n_tt + b];
      const double got = o1[t * m + r];
      max_k = std::max(max_k, OrInf(std::fabs(got - ref)));
      max_ref = std::max(max_ref, std::fabs(ref));
      dot += got * ref;
      n1 += got * got;
      n2 += ref * ref;
      max_t = std::max(max_t, OrInf(std::fabs(got - reft)));
      dott += got * reft;
      n1t += got * got;
      n2t += reft * reft;
    }
  }
  const double cos = dot / std::sqrt(n1 * n2);
  const double cost = dott / std::sqrt(n1t * n2t);
  std::printf(
      "6b batch=%4zu m=%5zu k=%5zu kernel rel=%.2e cos=%.9f | total rel=%.2e "
      "cos=%.9f\n",
      batch, m, k, max_k / max_ref, cos, max_t / max_ref, cost);
  Check(max_k / max_ref < 2e-6 && cos > 0.999999, "int8 kernel error");
  Check(max_t / max_ref < 2e-2 && cost > 0.999, "int8 total error");
  LFP_HIP_CHECK(hipStreamDestroy(st));
}

// IEEE half bits to float, on the host.
float HalfBitsToFloat(std::uint16_t h) {
  const int sign = h >> 15;
  const int exp = (h >> 10) & 0x1F;
  const int man = h & 0x3FF;
  double v;
  if (exp == 0) {
    v = std::ldexp(static_cast<double>(man), -24);
  } else if (exp == 31) {
    v = man == 0 ? HUGE_VAL : NAN;
  } else {
    v = std::ldexp(static_cast<double>(man + 1024), exp - 25);
  }
  return static_cast<float>(sign != 0 ? -v : v);
}

std::vector<std::uint8_t> MakeHcDownFp4(std::size_t m = 320,
                                        std::size_t k = 10240) {
  auto w = MakeFp4(m, k, true);
  // Realistic scales (exp <= 3), as in Int8GemmCase.
  for (std::size_t i = 16; i < w.size(); i += 17) {
    w[i] &= 0x1F;
  }
  return w;
}

// The fused mixer down projection (FP4 FAST weights, SiLU(x / 4), F16 out)
// against the separate kernel's F32 result, twice for determinism, and the
// first 96 rows of the batch against a 96-row launch. Both mixer shapes:
// 320 x 10240 (hidden 2560) and 256 x 8192 (hidden 2048).
void HcDownFusedCase(std::size_t batch, std::size_t m = 320,
                     std::size_t k = 10240) {
  g_hip_case = __func__;
  constexpr std::uint32_t small = 96;
  const auto w = MakeHcDownFp4(m, k);
  const auto m32 = static_cast<std::uint32_t>(m);
  const auto k32 = static_cast<std::uint32_t>(k);
  std::vector<float> xf(batch * k);
  for (float& v : xf) {
    v = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
  }
  const std::size_t qb = rocm::Q8TiledBytes(batch, k);
  // d_h1 carries 4 KiB of guard bytes past batch x m half values: a partial
  // token tile must not store past the last row.
  constexpr std::size_t kGuard = 4096;
  Dev d_w(w.size()), d_x(xf.size() * 4), d_q(qb), d_f(batch * m * 4),
      d_h1(batch * m * 2 + kGuard), d_h2(batch * m * 2),
      d_hs(static_cast<std::size_t>(small) * m * 2);
  LFP_HIP_CHECK(hipMemset(d_h1.p, 0xA5, batch * m * 2 + kGuard));
  LFP_HIP_CHECK(hipMemcpy(d_w.p, w.data(), w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_x.p, xf.data(), xf.size() * 4, hipMemcpyHostToDevice));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  rocm::QuantizeQ8Tiled(static_cast<const float*>(d_x.p), d_q.p, batch, k, st);
  LFP_LAUNCHED();
  const bool ok_f = rocm::Fp4Int8Gemm(d_w.p, d_q.p, static_cast<float*>(d_f.p),
                                      batch, m, k, true, st);
  LFP_LAUNCHED();
  const auto n32 = static_cast<std::uint32_t>(batch);
  const bool ok_1 = rocm::Fp4HcDownF16Gemm(
      d_w.p, d_q.p, static_cast<__half*>(d_h1.p), n32, st, m32, k32);
  LFP_LAUNCHED();
  const bool ok_2 = rocm::Fp4HcDownF16Gemm(
      d_w.p, d_q.p, static_cast<__half*>(d_h2.p), n32, st, m32, k32);
  LFP_LAUNCHED();
  const bool ok_s = rocm::Fp4HcDownF16Gemm(
      d_w.p, d_q.p, static_cast<__half*>(d_hs.p), small, st, m32, k32);
  LFP_LAUNCHED();
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  Check(ok_f && ok_1 && ok_2 && ok_s,
        "fused mixer down launcher returned false");
  std::vector<float> f(batch * m);
  std::vector<std::uint16_t> h1(batch * m), h2(batch * m),
      hs(static_cast<std::size_t>(small) * m);
  LFP_HIP_CHECK(
      hipMemcpy(f.data(), d_f.p, f.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(h1.data(), d_h1.p, h1.size() * 2, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(h2.data(), d_h2.p, h2.size() * 2, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(hs.data(), d_hs.p, hs.size() * 2, hipMemcpyDeviceToHost));
  Check(std::memcmp(h1.data(), h2.data(), h1.size() * 2) == 0,
        "nondeterministic fused mixer down");
  Check(std::memcmp(h1.data(), hs.data(), hs.size() * 2) == 0,
        "fused mixer down rows depend on the batch size");
  double max_err = 0.0;
  double max_ref = 0.0;
  for (std::size_t i = 0; i < f.size(); ++i) {
    const double scaled = 0.25 * static_cast<double>(f[i]);
    const double ref = scaled / (1.0 + std::exp(-scaled));
    const double got = HalfBitsToFloat(h1[i]);
    // One F16 rounding step plus the device's F32 sigmoid.
    max_err = std::max(max_err, OrInf(std::fabs(got - ref) /
                                      std::max(std::fabs(ref), 1.0 / 1024.0)));
    max_ref = std::max(max_ref, std::fabs(ref));
  }
  std::printf(
      "6c batch=%4zu m=%zu k=%zu fused mixer down rel=%.2e "
      "max_ref=%.3f\n",
      batch, m, k, max_err, max_ref);
  Check(max_err < 1.5e-3 && max_ref > 0.01, "fused mixer down error");
  Check(!rocm::Fp4HcDownF16Gemm(d_w.p, d_q.p, static_cast<__half*>(d_h1.p), 95,
                                st, m32, k32),
        "fused mixer down accepted fewer than 96 rows");
  Check(!rocm::Fp4HcDownF16Gemm(d_w.p, d_q.p, static_cast<__half*>(d_h1.p), n32,
                                st, m32, k32 / 2),
        "fused mixer down accepted a shape it was not written for");
  // The two shapes crossed, and null operands.
  Check(!rocm::Fp4HcDownF16Gemm(d_w.p, d_q.p, static_cast<__half*>(d_h1.p), n32,
                                st, 320, 8192) &&
            !rocm::Fp4HcDownF16Gemm(d_w.p, d_q.p, static_cast<__half*>(d_h1.p),
                                    n32, st, 256, 10240),
        "fused mixer down accepted a crossed shape");
  Check(
      !rocm::Fp4HcDownF16Gemm(nullptr, d_q.p, static_cast<__half*>(d_h1.p), n32,
                              st, m32, k32) &&
          !rocm::Fp4HcDownF16Gemm(d_w.p, nullptr, static_cast<__half*>(d_h1.p),
                                  n32, st, m32, k32) &&
          !rocm::Fp4HcDownF16Gemm(d_w.p, d_q.p, nullptr, n32, st, m32, k32),
      "fused mixer down accepted a null operand");
  std::vector<std::uint8_t> guard(kGuard);
  LFP_HIP_CHECK(hipMemcpy(guard.data(),
                          static_cast<std::uint8_t*>(d_h1.p) + batch * m * 2,
                          kGuard, hipMemcpyDeviceToHost));
  Check(std::all_of(guard.begin(), guard.end(),
                    [](std::uint8_t b) { return b == 0xA5; }),
        "fused mixer down stored past the last row");
  LFP_HIP_CHECK(hipStreamDestroy(st));
}

// The FP4 FAST mixer-down decode kernel against an F64 reference on the Q8_1
// rows it reads, and every row alone against the same row inside a batch.
void HcDownVecCase() {
  g_hip_case = __func__;
  constexpr int m = 320;
  constexpr int k = 10240;
  constexpr int tokens = 8;
  const auto w = MakeHcDownFp4();
  std::vector<float> xf(static_cast<std::size_t>(tokens) * k);
  for (float& v : xf) {
    v = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
  }
  const std::size_t row_bytes = qfn_mmq_q8_1_bytes(1, k);
  const std::size_t q_bytes = qfn_mmq_q8_1_bytes(tokens, k);
  Check(row_bytes == static_cast<std::size_t>(k) / 32 * 36 &&
            q_bytes == tokens * row_bytes,
        "Q8_1 rows of the mixer width are padded");
  Dev d_w(w.size()), d_x(xf.size() * 4), d_q(q_bytes),
      d_one(static_cast<std::size_t>(tokens) * m * 4),
      d_many(static_cast<std::size_t>(tokens) * m * 4 + 16);
  LFP_HIP_CHECK(hipMemcpy(d_w.p, w.data(), w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_x.p, xf.data(), xf.size() * 4, hipMemcpyHostToDevice));
  Check(qfn_mmq_quantize_q8_1(static_cast<const float*>(d_x.p), d_q.p, tokens,
                              k, nullptr) == 0,
        "mixer down input quantization failed");
  LFP_LAUNCHED();
  const auto* dq = static_cast<const std::uint8_t*>(d_q.p);
  auto* one = static_cast<float*>(d_one.p);
  for (int t = 0; t < tokens; ++t) {
    Check(qfn_mmq_fp4_hc_down_vec_preq(d_w.p, dq + t * row_bytes, one + t * m,
                                       1, nullptr) == 0,
          "mixer down decode kernel failed");
    LFP_LAUNCHED();
  }
  LFP_HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> scalar(static_cast<std::size_t>(tokens) * m);
  std::vector<std::uint8_t> q(q_bytes);
  LFP_HIP_CHECK(hipMemcpy(scalar.data(), d_one.p, scalar.size() * 4,
                          hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipMemcpy(q.data(), d_q.p, q_bytes, hipMemcpyDeviceToHost));
  for (int n = 2; n <= tokens; ++n) {
    std::vector<float> batch(static_cast<std::size_t>(n) * m + 4);
    LFP_HIP_CHECK(hipMemset(d_many.p, 0xA5, batch.size() * 4));
    // The batch ends at the end of the input allocation.
    Check(qfn_mmq_fp4_hc_down_vec_preq(d_w.p, dq + (tokens - n) * row_bytes,
                                       static_cast<float*>(d_many.p), n,
                                       nullptr) == 0,
          "batched mixer down decode kernel failed");
    LFP_LAUNCHED();
    LFP_HIP_CHECK(hipDeviceSynchronize());
    LFP_HIP_CHECK(hipMemcpy(batch.data(), d_many.p, batch.size() * 4,
                            hipMemcpyDeviceToHost));
    Check(std::memcmp(scalar.data() + static_cast<std::size_t>(tokens - n) * m,
                      batch.data(), static_cast<std::size_t>(n) * m * 4) == 0,
          "mixer down decode rows depend on the batch size, n=" +
              std::to_string(n));
    std::uint32_t guard = 0;
    std::memcpy(&guard, &batch[static_cast<std::size_t>(n) * m], 4);
    Check(guard == 0xA5A5A5A5u, "mixer down decode kernel wrote past its rows");
  }
  double max_err = 0.0;
  double max_ref = 0.0;
  for (int t = 0; t < tokens; ++t) {
    const std::uint8_t* xrow = q.data() + t * row_bytes;
    for (int r = 0; r < m; ++r) {
      const std::uint8_t* wrow =
          &w[static_cast<std::size_t>(r) * (k / 32) * 17];
      double ref = 0.0;
      for (int b = 0; b < k / 32; ++b) {
        const std::uint8_t* xb = xrow + static_cast<std::size_t>(b) * 36;
        std::uint16_t d_bits;
        std::memcpy(&d_bits, xb, 2);
        const double d = HalfBitsToFloat(d_bits);
        double dot = 0.0;
        for (int i = 0; i < 32; ++i) {
          dot += static_cast<double>(superroc_fp4_elem(101, wrow, b * 32 + i)) *
                 static_cast<std::int8_t>(xb[4 + i]);
        }
        ref += d * dot;
      }
      max_err = std::max(max_err, OrInf(std::fabs(scalar[t * m + r] - ref)));
      max_ref = std::max(max_ref, std::fabs(ref));
    }
  }
  std::printf("6d mixer down decode kernel rel=%.2e max_ref=%.3f\n",
              max_err / max_ref, max_ref);
  Check(max_err / max_ref < 2e-6 && max_ref > 0.01,
        "mixer down decode kernel error");
  Check(qfn_mmq_fp4_hc_down_vec_preq(d_w.p, dq, one, 9, nullptr) != 0,
        "mixer down decode kernel accepted nine rows");
}

// The F16 mixer route against the F32 route on
// identical inputs. Both parts must agree within F16 rounding.
void MixerEquiv() {
  g_hip_case = __func__;
  const std::uint32_t tok = 128, hid = 2560, used = 10, streams = 4;
  const std::uint32_t hcd = hid * streams;
  const float eps = 1e-5f;
  std::vector<__half> eh(static_cast<std::size_t>(tok) * used * hid);
  for (__half& v : eh) {
    v = __float2half(static_cast<float>(Next() % 2000) / 1000.f - 1.f);
  }
  std::vector<float> wt(static_cast<std::size_t>(tok) * used);
  for (float& v : wt) {
    v = static_cast<float>(Next() % 1000) / 1000.f * 0.3f;
  }
  std::vector<float> sh(static_cast<std::size_t>(tok) * hid);
  for (float& v : sh) {
    v = static_cast<float>(Next() % 4000) / 1000.f - 2.f;
  }
  std::vector<float> gate(static_cast<std::size_t>(tok) * 513);
  for (float& v : gate) {
    v = static_cast<float>(Next() % 2000) / 1000.f - 1.f;
  }
  std::vector<float> inj(static_cast<std::size_t>(tok) * streams);
  for (float& v : inj) {
    v = static_cast<float>(Next() % 2000) / 1000.f - 1.f;
  }
  std::vector<float> gamma(hcd);
  for (float& v : gamma) {
    v = 0.9f + static_cast<float>(Next() % 1000) / 1000.f * 0.2f;
  }
  std::vector<float> res(static_cast<std::size_t>(tok) * hcd);
  for (float& v : res) {
    v = static_cast<float>(Next() % 2000) / 1000.f - 1.f;
  }
  const std::size_t xnqb = rocm::Q8TiledBytes(tok, hcd);
  Dev d_eh(eh.size() * 2), d_wt(wt.size() * 4), d_sh(sh.size() * 4),
      d_g(gate.size() * 4), d_in(inj.size() * 4), d_ga(gamma.size() * 4),
      d_rA(res.size() * 4), d_rB(res.size() * 4), d_xnh(res.size() * 2),
      d_xnq(xnqb), d_bo(sh.size() * 4), d_xnf(res.size() * 4);
  LFP_HIP_CHECK(
      hipMemcpy(d_eh.p, eh.data(), eh.size() * 2, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_wt.p, wt.data(), wt.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_sh.p, sh.data(), sh.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_g.p, gate.data(), gate.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_in.p, inj.data(), inj.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_ga.p, gamma.data(), gamma.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_rA.p, res.data(), res.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_rB.p, res.data(), res.size() * 4, hipMemcpyHostToDevice));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  const bool ok = rocm::HcCombineMoeF16(
      static_cast<float*>(d_rA.p), static_cast<const __half*>(d_eh.p),
      static_cast<const float*>(d_wt.p), static_cast<const float*>(d_sh.p),
      static_cast<const float*>(d_g.p), 513, used,
      static_cast<const float*>(d_in.p), 1, static_cast<const float*>(d_ga.p),
      static_cast<__half*>(d_xnh.p), d_xnq.p, tok, hid, streams, eps, st);
  LFP_LAUNCHED();
  Check(ok, "moe-f16 geometry declined");
  rocm::MoeEpilogueVec4F16(
      static_cast<const __half*>(d_eh.p), static_cast<const float*>(d_wt.p),
      static_cast<const float*>(d_sh.p), static_cast<const float*>(d_g.p), 513,
      static_cast<float*>(d_bo.p), tok, used, hid, st);
  LFP_LAUNCHED();
  rocm::HcCombine(
      static_cast<float*>(d_rB.p), static_cast<const float*>(d_bo.p),
      static_cast<const float*>(d_in.p), 1, static_cast<const float*>(d_ga.p),
      static_cast<float*>(d_xnf.p), tok, hid, streams, eps, st);
  LFP_LAUNCHED();
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  std::vector<float> rA(res.size()), rB(res.size()), xnf(res.size());
  std::vector<__half> xnh(res.size());
  LFP_HIP_CHECK(
      hipMemcpy(rA.data(), d_rA.p, rA.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(rB.data(), d_rB.p, rB.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(xnh.data(), d_xnh.p, xnh.size() * 2, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(xnf.data(), d_xnf.p, xnf.size() * 4, hipMemcpyDeviceToHost));
  double max_r = 0.0, ref_r = 0.0, max_x = 0.0, ref_x = 0.0;
  for (std::size_t i = 0; i < res.size(); ++i) {
    max_r =
        std::max(max_r, OrInf(std::fabs(static_cast<double>(rA[i] - rB[i]))));
    ref_r = std::max(ref_r, std::fabs(static_cast<double>(rB[i])));
    const double xh = __half2float(xnh[i]);
    max_x = std::max(max_x, OrInf(std::fabs(xh - xnf[i])));
    ref_x = std::max(ref_x, std::fabs(static_cast<double>(xnf[i])));
  }
  std::printf("mixer combine res rel=%.2e xn rel=%.2e\n", max_r / ref_r,
              max_x / ref_x);
  Check(max_r / ref_r < 2e-3, "mixer res mismatch");
  Check(max_x / ref_x < 2e-3, "mixer xn mismatch");
  // The same combine with a space behind each norm row: the same rows, the
  // same residual and Q8 copy, and nothing written into the space.
  const std::size_t pitch = hcd + 128;
  Dev d_spaced(tok * pitch * 2), d_q8(xnqb);
  std::vector<std::uint8_t> q8a(xnqb), q8b(xnqb);
  std::vector<std::uint16_t> spaced(tok * pitch);
  LFP_HIP_CHECK(hipMemset(d_spaced.p, 0x5A, tok * pitch * 2));
  LFP_HIP_CHECK(hipMemset(d_q8.p, 0, xnqb));
  LFP_HIP_CHECK(hipMemset(d_xnq.p, 0, xnqb));
  for (const bool spread : {false, true}) {
    LFP_HIP_CHECK(hipMemcpy(spread ? d_rB.p : d_rA.p, res.data(),
                            res.size() * 4, hipMemcpyHostToDevice));
    Check(
        rocm::HcCombineMoeF16(
            static_cast<float*>(spread ? d_rB.p : d_rA.p),
            static_cast<const __half*>(d_eh.p),
            static_cast<const float*>(d_wt.p),
            static_cast<const float*>(d_sh.p), static_cast<const float*>(d_g.p),
            513, used, static_cast<const float*>(d_in.p), 1,
            static_cast<const float*>(d_ga.p),
            static_cast<__half*>(spread ? d_spaced.p : d_xnh.p),
            spread ? d_q8.p : d_xnq.p, tok, hid, streams, eps, st, nullptr,
            nullptr, nullptr, nullptr, false, spread ? pitch : 0),
        "spaced moe-f16 declined");
    LFP_LAUNCHED();
  }
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  LFP_HIP_CHECK(
      hipMemcpy(rA.data(), d_rA.p, rA.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(rB.data(), d_rB.p, rB.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipMemcpy(q8a.data(), d_xnq.p, xnqb, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipMemcpy(q8b.data(), d_q8.p, xnqb, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipMemcpy(spaced.data(), d_spaced.p, spaced.size() * 2,
                          hipMemcpyDeviceToHost));
  std::size_t wrong = 0;
  for (std::size_t t = 0; t < tok; ++t) {
    wrong += std::memcmp(&spaced[t * pitch], &xnh[t * hcd], hcd * 2) != 0;
    for (std::size_t i = hcd; i < pitch; ++i)
      wrong += spaced[t * pitch + i] != 0x5A5A;
  }
  Check(wrong == 0, "spaced norm rows differ or the space was written");
  Check(std::memcmp(rA.data(), rB.data(), rA.size() * 4) == 0 && q8a == q8b,
        "spaced norm rows changed the residual or the Q8 copy");
  // Mix epilogue: F16-xn input vs F32-xn input (same gate, no inject/Q8).
  std::vector<float> xnf2(res.size()), gf(res.size());
  for (float& v : xnf2) {
    v = static_cast<float>(Next() % 4000) / 1000.f - 2.f;
  }
  for (float& v : gf) {
    v = static_cast<float>(Next() % 4000) / 1000.f - 2.f;
  }
  std::vector<__half> xnh2(res.size());
  for (std::size_t i = 0; i < res.size(); ++i) {
    xnh2[i] = __float2half(xnf2[i]);
  }
  Dev d_xf(xnf2.size() * 4), d_xh(xnh2.size() * 2), d_gf(gf.size() * 4),
      d_mA(sh.size() * 4), d_mB(sh.size() * 4);
  LFP_HIP_CHECK(
      hipMemcpy(d_xf.p, xnf2.data(), xnf2.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_xh.p, xnh2.data(), xnh2.size() * 2, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_gf.p, gf.data(), gf.size() * 4, hipMemcpyHostToDevice));
  rocm::HcMixEpilogueVec4F16(static_cast<const __half*>(d_xh.p),
                             static_cast<const float*>(d_gf.p), nullptr,
                             static_cast<float*>(d_mA.p), nullptr, nullptr,
                             nullptr, tok, hid, st);
  LFP_LAUNCHED();
  rocm::HcMixEpilogueVec4(
      static_cast<const float*>(d_xf.p), static_cast<const float*>(d_gf.p),
      nullptr, static_cast<float*>(d_mB.p), nullptr, tok, hid, streams, st);
  LFP_LAUNCHED();
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  std::vector<float> mA(sh.size()), mB(sh.size());
  LFP_HIP_CHECK(
      hipMemcpy(mA.data(), d_mA.p, mA.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(mB.data(), d_mB.p, mB.size() * 4, hipMemcpyDeviceToHost));
  double max_m = 0.0, ref_m = 0.0;
  for (std::size_t i = 0; i < sh.size(); ++i) {
    max_m =
        std::max(max_m, OrInf(std::fabs(static_cast<double>(mA[i] - mB[i]))));
    ref_m = std::max(ref_m, std::fabs(static_cast<double>(mB[i])));
  }
  std::printf("mixer epilogue mixed rel=%.2e\n", max_m / ref_m);
  Check(max_m / ref_m < 2e-3, "mixer epilogue mismatch");
  LFP_HIP_CHECK(hipStreamDestroy(st));
}

// Host twin of SsmConv4Value (same fmaf order; silu matches to ~1ulp).
float HostSsmConv(const float* w, float x0, float x1, float x2, float x3) {
  float acc = std::fmaf(w[0], x0, w[1] * x1);
  acc = std::fmaf(w[2], x2, acc);
  acc = std::fmaf(w[3], x3, acc);
  return acc / (1.0f + std::exp(-acc));
}

// Fp4SsmF16Gemm vs two separate Fp4DenseF16Gemm runs (raw rows must be
// BITWISE identical: same K order) and the convolved rows vs a host
// 4-tap reference (silu/exp to ~1ulp). fast_qkv/fast_gate select the
// FAST (17-byte) layout per tensor. The (2048,8192,4096) both-type-100
// case mirrors production's Dense -> Fp4DenseF16Gemm x2 + SsmConv4Kernel
// (in GatedDeltaNet); HostSsmConv is that kernel's host twin.
void SsmFusedCase(std::size_t batch, bool fast_qkv = false,
                  bool fast_gate = true, std::size_t k = 2560,
                  std::size_t qkv = 10240, std::size_t gate = 6144,
                  std::uint32_t ckpt = 0) {
  g_hip_case = __func__;
  const std::size_t m = qkv + gate;
  auto wq = MakeFp4(qkv, k, fast_qkv);
  auto wg = MakeFp4(gate, k, fast_gate);
  std::vector<__half> xh(batch * k);
  for (__half& v : xh) {
    v = __float2half(static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f);
  }
  std::vector<float> convw(qkv * 4), hist(3 * qkv);
  for (float& v : convw) {
    v = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
  }
  for (float& v : hist) {
    v = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
  }
  Dev d_wq(wq.size()), d_wg(wg.size()), d_x(xh.size() * 2),
      d_cw(convw.size() * 4), d_hi(hist.size() * 4), d_qkvz(batch * m * 4),
      d_conv(batch * qkv * 4), d_raw1(batch * qkv * 4),
      d_raw2(batch * gate * 4), d_qkvz2(batch * m * 4),
      d_conv2(batch * qkv * 4);
  LFP_HIP_CHECK(hipMemcpy(d_wq.p, wq.data(), wq.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemcpy(d_wg.p, wg.data(), wg.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_x.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_cw.p, convw.data(), convw.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_hi.p, hist.data(), hist.size() * 4, hipMemcpyHostToDevice));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  const bool ok = rocm::Fp4SsmF16Gemm(
      d_wq.p, d_wg.p, static_cast<const __half*>(d_x.p),
      static_cast<const float*>(d_cw.p), static_cast<const float*>(d_hi.p),
      static_cast<float*>(d_qkvz.p), static_cast<float*>(d_conv.p),
      static_cast<std::uint32_t>(batch), static_cast<std::uint32_t>(m),
      static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(qkv), 4, st,
      fast_qkv, fast_gate, ckpt);
  LFP_LAUNCHED();
  Check(ok, "ssm launcher returned false");
  // The staged-weight tile directly: a reference of another kernel at every
  // batch size.
  const bool ok1 = rocm::Fp4DenseF16GemmTile(
      0, d_wq.p, static_cast<const __half*>(d_x.p),
      static_cast<float*>(d_raw1.p), batch, qkv, k, fast_qkv, st);
  LFP_LAUNCHED();
  const bool ok2 = rocm::Fp4DenseF16GemmTile(
      0, d_wg.p, static_cast<const __half*>(d_x.p),
      static_cast<float*>(d_raw2.p), batch, gate, k, fast_gate, st);
  LFP_LAUNCHED();
  Check(ok1 && ok2, "ssm ref launchers returned false");
  const bool okr = rocm::Fp4SsmF16Gemm(
      d_wq.p, d_wg.p, static_cast<const __half*>(d_x.p),
      static_cast<const float*>(d_cw.p), static_cast<const float*>(d_hi.p),
      static_cast<float*>(d_qkvz2.p), static_cast<float*>(d_conv2.p),
      static_cast<std::uint32_t>(batch), static_cast<std::uint32_t>(m),
      static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(qkv), 4, st,
      fast_qkv, fast_gate, ckpt);
  LFP_LAUNCHED();
  Check(okr, "ssm replay failed");
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  std::vector<float> qkvz(batch * m), conv(batch * qkv), raw1(batch * qkv),
      raw2(batch * gate), qkvz2(batch * m), conv2(batch * qkv);
  LFP_HIP_CHECK(
      hipMemcpy(qkvz.data(), d_qkvz.p, qkvz.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(conv.data(), d_conv.p, conv.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(raw1.data(), d_raw1.p, raw1.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(raw2.data(), d_raw2.p, raw2.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipMemcpy(qkvz2.data(), d_qkvz2.p, qkvz2.size() * 4,
                          hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipMemcpy(conv2.data(), d_conv2.p, conv2.size() * 4,
                          hipMemcpyDeviceToHost));
  Check(std::memcmp(qkvz.data(), qkvz2.data(), qkvz.size() * 4) == 0,
        "nondeterministic ssm raw");
  Check(std::memcmp(conv.data(), conv2.data(), conv.size() * 4) == 0,
        "nondeterministic ssm conv");
  // Raw rows: gate rows are always written; qkv rows only on tile
  // boundaries (tok_l < 3 or >= 29) and the batch tail (tok + 3 >= batch).
  // Interior qkv raw rows are NEVER written — stock's contract (the
  // convolved path reads them from conv_out instead) — so they are
  // excluded here. tok_l == t % 32: t0 is a multiple of 32 (t_block is
  // 128-wide, j steps by 2) and tok = t0 + tok_l with tok_l < 32.
  long raw_bad = 0;
  for (std::size_t t = 0; t < batch; ++t) {
    if (std::memcmp(&qkvz[t * m + qkv], &raw2[t * gate], gate * 4) != 0) {
      ++raw_bad;
    }
    const std::size_t tok_l = t % 32;
    if (tok_l < 3 || tok_l >= 29 || t + 3 >= batch ||
        (t < ckpt && t + 3 >= ckpt)) {
      if (std::memcmp(&qkvz[t * m], &raw1[t * qkv], qkv * 4) != 0) {
        ++raw_bad;
      }
    }
  }
  std::printf("ssm batch=%4zu fast_qkv=%d raw bitwise_bad=%ld\n", batch,
              fast_qkv ? 1 : 0, raw_bad);
  Check(raw_bad == 0, "ssm raw mismatch");
  // Convolved rows vs the host 4-tap reference (all tokens x all channels
  // would take minutes; stride to ~2M cells).
  double max_abs = 0.0, max_ref = 0.0;
  const std::size_t t_step = 1, c_step = 5;
  for (std::size_t t = 0; t < batch; t += t_step) {
    for (std::size_t c = 0; c < qkv; c += c_step) {
      float v[4];
      for (int j = 0; j < 4; ++j) {
        const long src = static_cast<long>(t) - 3 + j;
        v[j] = src < 0 ? hist[(src + 3) * qkv + c] : raw1[src * qkv + c];
      }
      const float ref = HostSsmConv(&convw[c * 4], v[0], v[1], v[2], v[3]);
      const double got = conv[t * qkv + c];
      max_abs = std::max(max_abs, OrInf(std::fabs(got - ref)));
      max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref)));
    }
  }
  std::printf("ssm batch=%4zu conv max_abs=%.3g rel=%.2e\n", batch, max_abs,
              max_abs / max_ref);
  Check(max_abs / max_ref < 1e-5, "ssm conv mismatch");
  LFP_HIP_CHECK(hipStreamDestroy(st));
}

// A prompt-cache checkpoint copies the three raw qkv rows before its
// boundary (HistoryPrefix). Without a checkpoint argument the fused
// projection stores those rows only at boundaries 0..3 past a 32-row tile
// and at the chunk end; with the boundaries passed as checkpoint_tokens /
// checkpoint2_tokens it stores the three rows before each, so the copied
// history equals the separate projection's at every boundary. Unwritten
// rows are NaN-filled. 2560-wide (qkv type 100, gate 101) and 2048-wide
// (both type 100) geometries, on whole and partial 32-row tiles.
struct CheckpointBoundary {
  std::uint32_t tokens;
  bool stored;  ///< stored without a checkpoint argument
};
void SsmFusedCheckpointRows(std::size_t kBatch, std::size_t k, std::size_t qkv,
                            std::size_t gate, bool fast_gate,
                            std::initializer_list<CheckpointBoundary> no_arg,
                            std::initializer_list<std::uint32_t> passed) {
  g_hip_case = __func__;
  const std::size_t m = qkv + gate;
  auto wq = MakeFp4(qkv, k, false);
  auto wg = MakeFp4(gate, k, fast_gate);
  std::vector<__half> xh(kBatch * k);
  for (__half& v : xh) {
    v = __float2half(static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f);
  }
  std::vector<float> convw(qkv * 4), hist(3 * qkv);
  for (float& v : convw) {
    v = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
  }
  for (float& v : hist) {
    v = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
  }
  Dev d_wq(wq.size()), d_wg(wg.size()), d_x(xh.size() * 2),
      d_cw(convw.size() * 4), d_hi(hist.size() * 4), d_qkvz(kBatch * m * 4),
      d_conv(kBatch * qkv * 4), d_raw(kBatch * qkv * 4),
      d_fused_hist(3 * qkv * 4), d_raw_hist(3 * qkv * 4);
  LFP_HIP_CHECK(hipMemcpy(d_wq.p, wq.data(), wq.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemcpy(d_wg.p, wg.data(), wg.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_x.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_cw.p, convw.data(), convw.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_hi.p, hist.data(), hist.size() * 4, hipMemcpyHostToDevice));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  const auto* x = static_cast<const __half*>(d_x.p);
  const auto* history = static_cast<const float*>(d_hi.p);
  const auto* conv_w = static_cast<const float*>(d_cw.p);
  Check(rocm::Fp4DenseF16GemmTile(0, d_wq.p, x, static_cast<float*>(d_raw.p),
                                  kBatch, qkv, k, false, st),
        "checkpoint rows: reference launcher returned false");
  LFP_LAUNCHED();
  // Copies the history at `tokens` from both outputs; true when equal.
  const auto same_at = [&](std::uint32_t tokens) {
    rocm::HistoryPrefix(static_cast<const float*>(d_qkvz.p), m, history,
                        static_cast<float*>(d_fused_hist.p), tokens, qkv, 3,
                        st);
    rocm::HistoryPrefix(static_cast<const float*>(d_raw.p), qkv, history,
                        static_cast<float*>(d_raw_hist.p), tokens, qkv, 3, st);
    LFP_LAUNCHED();
    LFP_HIP_CHECK(hipStreamSynchronize(st));
    std::vector<float> fused(3 * qkv), raw(3 * qkv);
    LFP_HIP_CHECK(hipMemcpy(fused.data(), d_fused_hist.p, fused.size() * 4,
                            hipMemcpyDeviceToHost));
    LFP_HIP_CHECK(hipMemcpy(raw.data(), d_raw_hist.p, raw.size() * 4,
                            hipMemcpyDeviceToHost));
    return std::memcmp(fused.data(), raw.data(), raw.size() * 4) == 0;
  };
  const auto run_fused = [&](std::uint32_t c1, std::uint32_t c2) {
    LFP_HIP_CHECK(hipMemset(d_qkvz.p, 0xFF, kBatch * m * 4));  // NaN rows
    Check(rocm::Fp4SsmF16Gemm(d_wq.p, d_wg.p, x, conv_w, history,
                              static_cast<float*>(d_qkvz.p),
                              static_cast<float*>(d_conv.p), kBatch, m, k, qkv,
                              4, st, false, fast_gate, c1, c2),
          "checkpoint rows: ssm launcher returned false");
    LFP_LAUNCHED();
  };
  // Without a checkpoint argument: only tile edges and the end are stored.
  run_fused(0, 0);
  for (const CheckpointBoundary b : no_arg) {
    const bool same = same_at(b.tokens);
    std::printf(
        "ssm k=%zu batch=%zu checkpoint rows boundary=%4u no-arg "
        "stored=%d same=%d\n",
        k, kBatch, b.tokens, b.stored ? 1 : 0, same ? 1 : 0);
    Check(same == b.stored, "fused projection rows without a checkpoint");
  }
  // Passed as checkpoints: every boundary, one and two at a time, including
  // boundaries 1-3 (history partly from the rolling state) and boundaries
  // that are not a multiple of 32.
  for (const std::uint32_t b : passed) {
    run_fused(b, 0);
    const bool one = same_at(b);
    run_fused(b, 101);
    const bool both = same_at(b) && same_at(101);
    run_fused(0, b);
    const bool second = same_at(b);
    std::printf(
        "ssm k=%zu batch=%zu checkpoint rows boundary=%4u same=%d "
        "pair=%d second=%d\n",
        k, kBatch, b, one ? 1 : 0, both ? 1 : 0, second ? 1 : 0);
    Check(one && both && second, "fused projection checkpoint rows");
  }
  LFP_HIP_CHECK(hipStreamDestroy(st));
}

// Fp4SplitF16Gemm vs Fp4DenseF16Gemm + UnpackQGate.
// Same tile and K order feed the same scatter, so q|gate must be
// BITWISE identical to the two-kernel reference (heads x d256; the
// 24-head x d256 = 12288-row geometry and the 16-head x d256 =
// 8192-row one both take the launcher).
void SplitCase(std::size_t batch, std::size_t heads, std::size_t m,
               std::size_t k) {
  g_hip_case = __func__;
  const std::size_t width = m / 2;
  auto w = MakeFp4(m, k, true);
  std::vector<__half> xh(batch * k);
  for (__half& v : xh) {
    v = __float2half(static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f);
  }
  Dev d_w(w.size()), d_x(xh.size() * 2), d_q(batch * width * 4),
      d_g(batch * width * 4), d_qg(batch * m * 4), d_qr(batch * width * 4),
      d_gr(batch * width * 4), d_q2(batch * width * 4), d_g2(batch * width * 4);
  LFP_HIP_CHECK(hipMemcpy(d_w.p, w.data(), w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_x.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  const bool ok = rocm::Fp4SplitF16Gemm(
      d_w.p, static_cast<const __half*>(d_x.p), static_cast<float*>(d_q.p),
      static_cast<float*>(d_g.p), batch, m, k, true, st);
  LFP_LAUNCHED();
  Check(ok, "split launcher returned false");
  const bool okr = rocm::Fp4DenseF16GemmTile(
      0, d_w.p, static_cast<const __half*>(d_x.p), static_cast<float*>(d_qg.p),
      batch, m, k, true, st);
  LFP_LAUNCHED();
  Check(okr, "split ref launcher returned false");
  rocm::UnpackQGate(static_cast<const float*>(d_qg.p),
                    static_cast<std::uint32_t>(m), static_cast<float*>(d_qr.p),
                    static_cast<float*>(d_gr.p), nullptr, nullptr,
                    static_cast<std::uint32_t>(batch),
                    static_cast<std::uint32_t>(heads), 256, 0, st);
  LFP_LAUNCHED();
  const bool ok2 = rocm::Fp4SplitF16Gemm(
      d_w.p, static_cast<const __half*>(d_x.p), static_cast<float*>(d_q2.p),
      static_cast<float*>(d_g2.p), batch, m, k, true, st);
  LFP_LAUNCHED();
  Check(ok2, "split replay failed");
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  std::vector<float> q(batch * width), g(batch * width), qr(batch * width),
      gr(batch * width), q2(batch * width), g2(batch * width);
  LFP_HIP_CHECK(
      hipMemcpy(q.data(), d_q.p, q.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(g.data(), d_g.p, g.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(qr.data(), d_qr.p, qr.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(gr.data(), d_gr.p, gr.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(q2.data(), d_q2.p, q2.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(g2.data(), d_g2.p, g2.size() * 4, hipMemcpyDeviceToHost));
  Check(std::memcmp(q.data(), q2.data(), q.size() * 4) == 0,
        "nondeterministic split q");
  Check(std::memcmp(g.data(), g2.data(), g.size() * 4) == 0,
        "nondeterministic split gate");
  const bool q_ok = std::memcmp(q.data(), qr.data(), q.size() * 4) == 0;
  const bool g_ok = std::memcmp(g.data(), gr.data(), g.size() * 4) == 0;
  std::printf(
      "split batch=%4zu heads=%2zu m=%5zu k=%4zu q_bitwise=%d "
      "gate_bitwise=%d\n",
      batch, heads, m, k, q_ok, g_ok);
  Check(q_ok && g_ok, "split mismatch");
  LFP_HIP_CHECK(hipStreamDestroy(st));
}

// The launcher's register-weight tile against the staged-weight tile, bit for
// bit, with every scale byte value and code in the weights. `takes` is what
// the launcher must route the shape to; `registers` asks for the other
// register-weight tile by name.
void LaneGemmCase(std::size_t batch, std::size_t m, std::size_t k, bool fast,
                  bool takes, bool registers = false) {
  g_hip_case = __func__;
  const auto w = MakeFp4(m, k, fast);
  std::vector<__half> xh(batch * k);
  for (__half& v : xh) {
    v = __float2half(static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f);
  }
  const std::size_t bytes = batch * m * 4;
  Dev d_w(w.size()), d_x(xh.size() * 2), d_o(bytes + 1024), d_r(bytes);
  LFP_HIP_CHECK(hipMemcpy(d_w.p, w.data(), w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_x.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemset(d_o.p, 0x6B, bytes + 1024));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  const auto* x = static_cast<const __half*>(d_x.p);
  auto* const out = static_cast<float*>(d_o.p);
  const bool ok =
      (registers
           ? rocm::Fp4RegWF16Gemm(d_w.p, x, out, batch, m, k, fast, st)
           : rocm::Fp4DenseF16Gemm(d_w.p, x, out, batch, m, k, fast, st)) &&
      rocm::Fp4DenseF16GemmTile(0, d_w.p, x, static_cast<float*>(d_r.p), batch,
                                m, k, fast, st);
  LFP_LAUNCHED();
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  std::vector<float> ref(batch * m);
  std::vector<std::uint8_t> got(bytes + 1024);
  LFP_HIP_CHECK(hipMemcpy(ref.data(), d_r.p, bytes, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(got.data(), d_o.p, got.size(), hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipStreamDestroy(st));
  std::size_t finite = 0;
  std::size_t nonzero = 0;
  for (const float v : ref) {
    finite += std::isfinite(v) ? 1 : 0;
    nonzero += v != 0.0F ? 1 : 0;
  }
  const bool same = std::memcmp(got.data(), ref.data(), bytes) == 0;
  const bool inside =
      std::all_of(got.begin() + static_cast<std::ptrdiff_t>(bytes), got.end(),
                  [](std::uint8_t v) { return v == 0x6B; });
  const bool lane = rocm::Fp4DenseLaneGemmTakes(batch, m, k);
  std::printf("lane gemm batch=%zu m=%zu k=%zu fast=%d lane=%d bitwise=%d\n",
              batch, m, k, static_cast<int>(fast), static_cast<int>(lane),
              static_cast<int>(same));
  Check(ok, "lane gemm launcher returned false");
  Check(finite == ref.size() && nonzero > ref.size() / 2,
        "lane gemm reference is not a real result");
  Check(same, "lane gemm mismatch");
  Check(inside, "lane gemm wrote past the last row");
  Check(lane == takes, "lane gemm route");
}

// The dense kernel's F16 rows: its F32 rows rounded once, nothing behind them.
void HalfOutputCase(std::size_t batch, std::size_t m, std::size_t k, bool fast,
                    std::size_t space) {
  g_hip_case = __func__;
  const std::size_t stride = k + space;
  const auto w = MakeFp4(m, k, fast);
  std::vector<__half> x(batch * stride);
  for (__half& v : x) {
    v = __float2half(static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f);
  }
  const std::size_t count = batch * m;
  const std::size_t guard = 1024;
  Dev d_w(w.size()), d_x(x.size() * 2), d_wide(count * 4),
      d_half(count * 2 + guard);
  LFP_HIP_CHECK(hipMemcpy(d_w.p, w.data(), w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_x.p, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemset(d_half.p, 0x6B, count * 2 + guard));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  const auto run = [&](void* out, bool half) {
    return rocm::Fp4DenseRegF16Gemm(
        d_w.p, static_cast<const __half*>(d_x.p), static_cast<float*>(out),
        static_cast<std::uint32_t>(batch), static_cast<std::uint32_t>(m),
        static_cast<std::uint32_t>(k), fast, st, true, 1U,
        static_cast<std::uint32_t>(stride), half);
  };
  const bool ok = run(d_wide.p, false) && run(d_half.p, true);
  LFP_LAUNCHED();
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  LFP_HIP_CHECK(hipStreamDestroy(st));
  Check(ok, "half output launcher returned false");
  std::vector<float> wide(count);
  std::vector<std::uint16_t> half(count + guard / 2);
  LFP_HIP_CHECK(
      hipMemcpy(wide.data(), d_wide.p, count * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipMemcpy(half.data(), d_half.p, count * 2 + guard,
                          hipMemcpyDeviceToHost));
  std::size_t real = 0;
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const __half want = __float2half_rn(wide[i]);
    real += std::isfinite(wide[i]) && wide[i] != 0.0F ? 1 : 0;
    wrong += std::memcmp(&half[i], &want, 2) != 0 ? 1 : 0;
  }
  const bool inside =
      std::all_of(half.begin() + static_cast<std::ptrdiff_t>(count), half.end(),
                  [](std::uint16_t v) { return v == 0x6B6B; });
  std::printf("half output batch=%zu m=%zu k=%zu fast=%d wrong=%zu of %zu\n",
              batch, m, k, static_cast<int>(fast), wrong, count);
  Check(real > count / 2, "half output reference is not a real result");
  Check(wrong == 0, "half output is not the rounded F32 output");
  Check(inside, "half output wrote past the last row");
}

// Activation rows with a space behind each one against the same rows packed.
// The space holds NaN, so a read outside a row shows in the output. form 0:
// Fp4DenseF16Gemm, 1: Fp4DenseRegF16Gemm, 2: Fp4SplitF16Gemm, 3: the fused
// SSM projection (qkv and gate as two tensors, 8192 + 4096 or 10240 + 6144).
void SpacedRowsCase(int form, std::size_t batch, std::size_t m, std::size_t k,
                    bool fast) {
  g_hip_case = __func__;
  const std::size_t stride = k + 64;
  const std::size_t qkv = form != 3 ? m : k == 2560 ? 10240 : 8192;
  const bool fast_gate = k == 2560;
  const auto w = MakeFp4(qkv, k, fast);
  const auto gate = MakeFp4(form == 3 ? m - qkv : 32, k, fast_gate);
  std::vector<__half> packed(batch * k);
  std::vector<std::uint16_t> spaced(batch * stride, 0x7E00);
  for (__half& v : packed) {
    v = __float2half(static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f);
  }
  for (std::size_t t = 0; t < batch; ++t)
    std::memcpy(&spaced[t * stride], &packed[t * k], k * 2);
  std::vector<float> conv(4 * qkv);
  for (float& v : conv)
    v = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
  const std::size_t bytes = batch * m * 4;
  const std::size_t conv_bytes = batch * qkv * 4;
  const std::size_t guard = 1024;
  Dev d_w(w.size()), d_g(gate.size()), d_x(packed.size() * 2),
      d_s(spaced.size() * 2), d_c(conv.size() * 4), d_h(3 * qkv * 4);
  LFP_HIP_CHECK(hipMemcpy(d_w.p, w.data(), w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_g.p, gate.data(), gate.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemcpy(d_x.p, packed.data(), packed.size() * 2,
                          hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemcpy(d_s.p, spaced.data(), spaced.size() * 2,
                          hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_c.p, conv.data(), conv.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemset(d_h.p, 0, 3 * qkv * 4));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  std::vector<std::uint8_t> out[2];
  std::vector<std::uint8_t> convolved[2];
  for (const int side : {0, 1}) {
    const auto* x = static_cast<const __half*>(side ? d_s.p : d_x.p);
    const auto step = static_cast<std::uint32_t>(side ? stride : 0);
    Dev d_o(bytes + guard), d_v(form == 3 ? conv_bytes + guard : guard);
    LFP_HIP_CHECK(hipMemset(d_o.p, 0x6B, bytes + guard));
    LFP_HIP_CHECK(hipMemset(d_v.p, 0x6B, form == 3 ? conv_bytes : guard));
    auto* o = static_cast<float*>(d_o.p);
    const auto n32 = static_cast<std::uint32_t>(batch);
    const auto m32 = static_cast<std::uint32_t>(m);
    const auto k32 = static_cast<std::uint32_t>(k);
    bool ok = false;
    if (form == 0)
      ok = rocm::Fp4DenseF16Gemm(d_w.p, x, o, batch, m, k, fast, st,
                                 rocm::kTokGroupDefault, step);
    else if (form == 1)
      ok = rocm::Fp4DenseRegF16Gemm(d_w.p, x, o, n32, m32, k32, fast, st, true,
                                    1U, step);
    else if (form == 2)
      ok = rocm::Fp4SplitF16Gemm(d_w.p, x, o, o + batch * m / 2, batch, m, k,
                                 fast, st, rocm::kTokGroupDefault, step);
    else
      ok = rocm::Fp4SsmF16Gemm78(
          nullptr, d_w.p, d_g.p, x, static_cast<const float*>(d_c.p),
          static_cast<const float*>(d_h.p), o, static_cast<float*>(d_v.p), n32,
          m32, k32, static_cast<std::uint32_t>(qkv), 4, st, fast, fast_gate, 0,
          0, rocm::kTokGroupDefault, step);
    LFP_LAUNCHED();
    LFP_HIP_CHECK(hipStreamSynchronize(st));
    Check(ok, "spaced rows launcher returned false");
    out[side].resize(bytes + guard);
    LFP_HIP_CHECK(hipMemcpy(out[side].data(), d_o.p, bytes + guard,
                            hipMemcpyDeviceToHost));
    convolved[side].resize(form == 3 ? conv_bytes : 0);
    if (form == 3)
      LFP_HIP_CHECK(hipMemcpy(convolved[side].data(), d_v.p, conv_bytes,
                              hipMemcpyDeviceToHost));
  }
  LFP_HIP_CHECK(hipStreamDestroy(st));
  const auto* ref = reinterpret_cast<const float*>(out[0].data());
  std::size_t real = 0;
  for (std::size_t i = 0; i < batch * m; ++i)
    real += std::isfinite(ref[i]) && ref[i] != 0.0F ? 1 : 0;
  const bool same = out[0] == out[1] && convolved[0] == convolved[1];
  const bool inside =
      std::all_of(out[1].begin() + static_cast<std::ptrdiff_t>(bytes),
                  out[1].end(), [](std::uint8_t v) { return v == 0x6B; });
  std::printf("spaced rows form=%d batch=%zu m=%zu k=%zu fast=%d bitwise=%d\n",
              form, batch, m, k, static_cast<int>(fast),
              static_cast<int>(same));
  Check(real > batch * m / 2, "spaced rows reference is not a real result");
  Check(same, "spaced rows changed the output");
  Check(inside, "spaced rows wrote past the last row");
}

// A wide batch against the same rows launched one 128-token tile at a time:
// a one-tile launch has a single launch order, so a wide batch must match it
// bit for bit whatever order its launcher picks. kind 0: Fp4DenseF16Gemm,
// 1: DenseF16Gemm (Q8_0), 2: Fp4Int8Gemm (FAST, tiled Q8 activations),
// 3: W8A8Gemm (Q8_0, tiled Q8 activations).
void OrderCase(int kind, std::size_t batch, std::size_t m, std::size_t k,
               bool fast) {
  g_hip_case = __func__;
  constexpr std::size_t kTile = 128;
  auto w =
      kind == 1 || kind == 3 ? MakeQ80(m, k) : MakeFp4(m, k, kind == 2 || fast);
  if (kind == 2) {
    const std::size_t nb = k / 32;
    for (std::size_t r = 0; r < m; ++r) {
      for (std::size_t b = 0; b < nb; ++b) {
        w[(r * nb + b) * 17 + 16] &= 0x1F;
      }
    }
  }
  std::vector<float> xf(batch * k);
  std::vector<__half> xh(batch * k);
  for (std::size_t i = 0; i < xf.size(); ++i) {
    xf[i] = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
    xh[i] = __float2half(xf[i]);
  }
  Dev d_w(w.size()), d_xh(xh.size() * 2), d_xf(xf.size() * 4),
      d_q(rocm::Q8TiledBytes(batch, k)), d_qt(rocm::Q8TiledBytes(kTile, k)),
      d_o(batch * m * 4), d_ot(batch * m * 4);
  LFP_HIP_CHECK(hipMemcpy(d_w.p, w.data(), w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_xh.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_xf.p, xf.data(), xf.size() * 4, hipMemcpyHostToDevice));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  const auto run = [&](std::size_t t0, std::size_t rows, float* out) {
    const auto* xh0 = static_cast<const __half*>(d_xh.p) + t0 * k;
    switch (kind) {
      case 0:
        return rocm::Fp4DenseF16Gemm(d_w.p, xh0, out, rows, m, k, fast, st);
      case 1:
        return rocm::DenseF16Gemm(d_w.p, xh0, out, rows, m, k, st);
      default: {
        void* q = rows == batch ? d_q.p : d_qt.p;
        rocm::QuantizeQ8Tiled(static_cast<const float*>(d_xf.p) + t0 * k, q,
                              rows, k, st);
        return kind == 2
                   ? rocm::Fp4Int8Gemm(d_w.p, q, out, rows, m, k, true, st)
                   : rocm::W8A8Gemm(d_w.p, q, out, rows, m, k, st);
      }
    }
  };
  bool ok = run(0, batch, static_cast<float*>(d_o.p));
  LFP_LAUNCHED();
  for (std::size_t t0 = 0; t0 < batch; t0 += kTile) {
    ok = run(t0, kTile, static_cast<float*>(d_ot.p) + t0 * m) && ok;
    LFP_LAUNCHED();
    // The single tile buffer is reused by the next slice.
    LFP_HIP_CHECK(hipStreamSynchronize(st));
  }
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  std::vector<float> o(batch * m), ot(batch * m);
  LFP_HIP_CHECK(
      hipMemcpy(o.data(), d_o.p, o.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(
      hipMemcpy(ot.data(), d_ot.p, ot.size() * 4, hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipStreamDestroy(st));
  const bool same = std::memcmp(o.data(), ot.data(), o.size() * 4) == 0;
  std::printf("order kind=%d batch=%zu m=%zu k=%zu fast=%d bitwise=%d\n", kind,
              batch, m, k, static_cast<int>(fast), static_cast<int>(same));
  Check(ok, "order case launcher returned false");
  Check(same, "launch order changed a result");
}

// Each block of a (token tiles) x (row tiles) grid records the tile
// GridTile gives it; every tile must be taken exactly once, and order 0
// must be the grid order.
__global__ void GridTileProbeKernel(unsigned order, unsigned* hits,
                                    unsigned* order0) {
  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  rocm::GridTile(order, &row_tile, &tok_tile);
  if (row_tile < gridDim.y && tok_tile < gridDim.x) {
    atomicAdd(&hits[(tok_tile * gridDim.y) + row_tile], 1u);
  } else {
    atomicAdd(&hits[gridDim.x * gridDim.y], 1u);
  }
  if (order == 0 && (row_tile != blockIdx.y || tok_tile != blockIdx.x)) {
    atomicAdd(order0, 1u);
  }
}

void GridTileCase(unsigned tok_tiles, unsigned row_tiles, unsigned order) {
  g_hip_case = __func__;
  const std::size_t cells = std::size_t{tok_tiles} * row_tiles + 2;
  unsigned* d = nullptr;
  LFP_HIP_CHECK(hipMalloc(&d, cells * sizeof(unsigned)));
  LFP_HIP_CHECK(hipMemset(d, 0, cells * sizeof(unsigned)));
  hipLaunchKernelGGL(GridTileProbeKernel, dim3(tok_tiles, row_tiles), dim3(1),
                     0, nullptr, order, d, d + cells - 1);
  LFP_LAUNCHED();
  LFP_HIP_CHECK(hipDeviceSynchronize());
  std::vector<unsigned> h(cells);
  LFP_HIP_CHECK(
      hipMemcpy(h.data(), d, cells * sizeof(unsigned), hipMemcpyDeviceToHost));
  LFP_HIP_CHECK(hipFree(d));
  bool once = h[cells - 2] == 0 && h[cells - 1] == 0;
  for (std::size_t i = 0; i + 2 < cells; ++i) {
    once = once && h[i] == 1;
  }
  Check(once, "grid tile coverage tok_tiles=" + std::to_string(tok_tiles) +
                  " row_tiles=" + std::to_string(row_tiles) +
                  " order=" + std::to_string(order));
}

}  // namespace

void TestSsm78(unsigned batch) {
  g_hip_case = __func__;
  constexpr unsigned qkv = 8192, gate = 4096, k = 2048;
  constexpr bool fast_qkv = false, fast_gate = false;
  const std::size_t m = qkv + gate;
  auto wq = MakeFp4(qkv, k, fast_qkv);
  auto wg = MakeFp4(gate, k, fast_gate);
  std::vector<__half> xh(batch * k);
  for (__half& v : xh) {
    v = __float2half(static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f);
  }
  std::vector<float> convw(qkv * 4), hist(3 * qkv);
  for (float& v : convw) {
    v = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
  }
  for (float& v : hist) {
    v = static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f;
  }
  Dev d_wq(wq.size()), d_wg(wg.size()), d_x(xh.size() * 2),
      d_cw(convw.size() * 4), d_hi(hist.size() * 4), d_qkvz(batch * m * 4),
      d_conv(batch * qkv * 4), d_qkvz2(batch * m * 4), d_conv2(batch * qkv * 4);
  LFP_HIP_CHECK(hipMemcpy(d_wq.p, wq.data(), wq.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemcpy(d_wg.p, wg.data(), wg.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_x.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_cw.p, convw.data(), convw.size() * 4, hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(d_hi.p, hist.data(), hist.size() * 4, hipMemcpyHostToDevice));
  hipStream_t st = nullptr;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  namespace plane = superroc::core::ssm78;
  namespace expanded = superroc::core::ssm86;
  const auto size86 = expanded::Mode() ? expanded::kSize : plane::kSize;
  std::vector<std::uint8_t> packed(size86);
  if (expanded::Mode())
    expanded::Pack(packed.data(), wq.data(), wg.data());
  else
    plane::Pack(packed.data(), wq.data(), wg.data());
  // Check the original device FP4 decoder against expanded fragments
  // before launching either matrix path. Signed zero is logged separately.
  if (expanded::Mode() && batch == 128) {
    Dev decoded(expanded::kSize);
    auto* dst = static_cast<std::uint16_t*>(decoded.p);
    for (int i = 0; i < 2; ++i) {
      const int blocks = (i ? gate : qkv) * 64;
      hipLaunchKernelGGL(DecodeCheckKernel, dim3(blocks / 256), dim3(256), 0,
                         st,
                         static_cast<const std::uint8_t*>(i ? d_wg.p : d_wq.p),
                         dst + (i ? qkv * k : 0), blocks, 18);
      LFP_LAUNCHED();
    }
    LFP_HIP_CHECK(hipStreamSynchronize(st));
    std::vector<std::uint16_t> ref(expanded::kSize / 2);
    LFP_HIP_CHECK(hipMemcpy(ref.data(), decoded.p, expanded::kSize,
                            hipMemcpyDeviceToHost));
    unsigned bad = 0, zeros = 0;
    for (unsigned row = 0; row < m; ++row) {
      for (unsigned kb = 0; kb < 64; ++kb) {
        const unsigned tid =
            ((row & 255) / 32) * 32 + (row & 15) + 16 * ((row ^ kb) & 1);
        const auto* stage =
            packed.data() + (row / 256 * 32 + kb / 2) * expanded::kStage;
        for (unsigned j = 0; j < 32; ++j) {
          std::uint16_t h;
          const unsigned plane = ((row >> 4) & 1) * 4 + j / 8;
          std::memcpy(&h, stage + 16 * (plane * 256 + tid) + 2 * (j & 7), 2);
          const auto r = ref[(row * 64 + kb) * 32 + j];
          if (h == r)
            continue;
          if (((h | r) & 0x7fff) == 0) {
            ++zeros;
            continue;
          }
          if (!bad++)
            std::printf("FIX86 decode row=%u kb=%u j=%u ref=%04x got=%04x\n",
                        row, kb, j, unsigned(r), unsigned(h));
        }
      }
    }
    std::printf("FIX86 elements=25165824 numerical_diff=%u signed_zeros=%u\n",
                bad, zeros);
    Check(bad == 0, "FIX86 FP4 numerical mismatch");
  }
  Dev view(size86);
  LFP_HIP_CHECK(
      hipMemcpy(view.p, packed.data(), size86, hipMemcpyHostToDevice));
  for (auto* dst : {d_qkvz.p, d_qkvz2.p})
    LFP_HIP_CHECK(hipMemset(dst, 0x6b, batch * m * 4));
  LFP_HIP_CHECK(hipMemset(d_conv.p, 0x6b, batch * qkv * 4));
  LFP_HIP_CHECK(hipMemset(d_conv2.p, 0x79, batch * qkv * 4));
  auto launch = [&](bool candidate, unsigned n) {
    const bool test94 = std::getenv("SUPERROC_TEST_PF94") != nullptr;
    return rocm::Fp4SsmF16Gemm78(
        (candidate || test94) ? view.p : nullptr, d_wq.p, d_wg.p,
        static_cast<const __half*>(d_x.p), static_cast<const float*>(d_cw.p),
        static_cast<const float*>(d_hi.p),
        static_cast<float*>(candidate ? d_qkvz2.p : d_qkvz.p),
        static_cast<float*>(candidate ? d_conv2.p : d_conv.p), n, m, k, qkv, 4,
        st, false, false, 59, n - 5,
        test94 && !candidate ? 0xfffffffeu : rocm::kTokGroupDefault);
  };
  Check(!launch(true, 127), "SSM78 short must decline");
  for (bool use : {false, true}) {
    Check(launch(use, batch), "SSM78 launch");
    LFP_LAUNCHED();
  }
  LFP_HIP_CHECK(hipStreamSynchronize(st));
  auto compare = [&](void* a, void* b, std::size_t bytes) {
    constexpr std::size_t limit = 4u << 20;
    std::vector<unsigned char> want(limit), got(limit);
    for (std::size_t off = 0; off < bytes; off += limit) {
      const auto n = std::min(limit, bytes - off);
      LFP_HIP_CHECK(hipMemcpy(want.data(), static_cast<unsigned char*>(a) + off,
                              n, hipMemcpyDeviceToHost));
      LFP_HIP_CHECK(hipMemcpy(got.data(), static_cast<unsigned char*>(b) + off,
                              n, hipMemcpyDeviceToHost));
      if (std::memcmp(want.data(), got.data(), n)) {
        unsigned bad = 0;
        for (std::size_t pos = 0; pos < n; pos += 4) {
          unsigned r, v;
          std::memcpy(&r, want.data() + pos, 4);
          std::memcpy(&v, got.data() + pos, 4);
          if (r != v && bad++ < 3)
            std::printf("FIX86 word=%zu ref=%08x got=%08x\n", (off + pos) / 4,
                        r, v);
        }
        std::printf("FIX86 mismatches=%u first_chunk_bytes=%zu\n", bad, n);
        return false;
      }
    }
    return true;
  };
  Check(compare(d_qkvz.p, d_qkvz2.p, batch * m * 4),
        "SSM78 raw/checkpoint/gate mismatch");
  Check(compare(d_conv.p, d_conv2.p, batch * qkv * 4),
        "SSM78 convolved mismatch");
  if (!failures)
    std::printf("PASS SSM78 n=%u raw gate checkpoints convolution exact\n",
                batch);
  if (!failures && batch >= 2048) {
    hipEvent_t start, stop;
    LFP_HIP_CHECK(hipEventCreate(&start));
    LFP_HIP_CHECK(hipEventCreate(&stop));
    auto measure = [&](bool use) {
      LFP_HIP_CHECK(hipEventRecord(start, st));
      Check(launch(use, batch), "SSM78 timing launch");
      LFP_LAUNCHED();
      LFP_HIP_CHECK(hipEventRecord(stop, st));
      LFP_HIP_CHECK(hipEventSynchronize(stop));
      float elapsed = 0.0f;
      LFP_HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));
      return elapsed;
    };
    float ref[8], candidate[8];
    for (int i = 0; i < 8; ++i) {
      if (i % 2) {
        candidate[i] = measure(true);
        ref[i] = measure(false);
      } else {
        ref[i] = measure(false);
        candidate[i] = measure(true);
      }
      std::printf("SSM78 n=%u trial=%d ref_ms=%.5f view_ms=%.5f\n", batch, i,
                  ref[i], candidate[i]);
    }
    std::sort(ref, ref + 8);
    std::sort(candidate, candidate + 8);
    std::printf("SSM78 n=%u median ref_ms=%.5f view_ms=%.5f\n", batch,
                (ref[3] + ref[4]) / 2, (candidate[3] + candidate[4]) / 2);
    LFP_HIP_CHECK(hipEventDestroy(start));
    LFP_HIP_CHECK(hipEventDestroy(stop));
  }
  LFP_HIP_CHECK(hipStreamDestroy(st));
}

static void Down91Case(unsigned n, bool hc) {
  g_hip_case = "DOWN91";
  namespace view = superroc::core::down91;
  const unsigned m = hc ? 256 : 2048, k = hc ? 8192 : 4096;
  const unsigned size = n * m * (hc ? 2 : 4);
  constexpr unsigned guard = 4096;
  std::vector<std::uint8_t> w(m * (k / 32) * (hc ? 34 : 17));
  for (auto& v : w)
    v = static_cast<std::uint8_t>(Next());
  if (hc) {
    for (unsigned i = 0; i < w.size(); i += 34) {
      // Small, signed binary16 scales, including subnormal values.
      w[i + 1] &= 0x8f;
    }
  } else {
    for (unsigned i = 16; i < w.size(); i += 17)
      w[i] &= 0x3f;
  }
  std::vector<std::uint8_t> view_w(view::Bytes(hc));
  view::Pack(view_w.data(), w.data(), hc);
  // Fill the native input layout directly. PACK63 is four interleaved
  // blocks per group. SSM uses the ordinary one-block tiled layout.
  std::vector<std::uint8_t> x(n / 16 * (k / 32) * 576);
  const unsigned group = hc ? 4 : 1;
  for (unsigned i = 0; i < x.size(); i += 576 * group) {
    for (unsigned j = 0; j < 512 * group; ++j)
      x[i + j] = static_cast<std::uint8_t>(Next());
    for (unsigned j = 0; j < 16 * group; ++j) {
      const float d = static_cast<float>(Next() & 65535) * 1.0e-7f;
      std::memcpy(x.data() + i + 512 * group + 4 * j, &d, 4);
    }
  }
  Dev a(w.size()), b(view_w.size()), act(x.size()), ref(size + guard),
      out(size + guard);
  LFP_HIP_CHECK(hipMemcpy(a.p, w.data(), w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(
      hipMemcpy(b.p, view_w.data(), view_w.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemcpy(act.p, x.data(), x.size(), hipMemcpyHostToDevice));
  LFP_HIP_CHECK(hipMemset(ref.p, 0x3c, size + guard));
  LFP_HIP_CHECK(hipMemset(out.p, 0xa5, size + guard));
  hipStream_t st;
  LFP_HIP_CHECK(hipStreamCreate(&st));
  for (unsigned bad : {0u, 1u, 96u, 127u, 129u, 2047u})
    Check(!rocm::Q4Down91(b.p, act.p, out.p, bad, hc, st),
          "DOWN91 must decline partial tiles");
  Check(!rocm::Q4Down91(nullptr, act.p, out.p, n, hc, st),
        "DOWN91 null weight");
  auto launch = [&](bool use) {
    if (use)
      Check(rocm::Q4Down91(b.p, act.p, out.p, n, hc, st), "DOWN91 declined");
    else if (hc)
      rocm::pack63::Down(a.p, act.p, static_cast<__half*>(ref.p), n, st);
    else
      Check(rocm::Fp4Int8Gemm(a.p, act.p, static_cast<float*>(ref.p), n, m, k,
                              true, st),
            "DOWN91 SSM reference declined");
    LFP_LAUNCHED();
  };
  auto compare = [&]() {
    LFP_HIP_CHECK(hipStreamSynchronize(st));
    std::vector<std::uint8_t> first(size + guard), second(size + guard);
    LFP_HIP_CHECK(
        hipMemcpy(first.data(), ref.p, first.size(), hipMemcpyDeviceToHost));
    LFP_HIP_CHECK(
        hipMemcpy(second.data(), out.p, second.size(), hipMemcpyDeviceToHost));
    if (std::memcmp(first.data(), second.data(), size)) {
      unsigned i = 0;
      while (i < size && first[i] == second[i])
        ++i;
      std::printf("DOWN91 mismatch hc=%u n=%u byte=%u ref=%u out=%u\n",
                  unsigned(hc), n, i, unsigned(first[i]), unsigned(second[i]));
      Check(false, "DOWN91 different bytes");
    }
    for (unsigned j = size; j < size + guard; ++j)
      if (first[j] != 0x3c || second[j] != 0xa5) {
        Check(false, "DOWN91 guard overrun");
        break;
      }
  };
  launch(false);
  launch(true);
  compare();
  if (!failures) {
    // Avoid GPU event clock inversions. Time completed work in batches.
    auto time = [&](bool use) {
      constexpr unsigned samples = 5;
      LFP_HIP_CHECK(hipStreamSynchronize(st));
      const auto start = std::chrono::steady_clock::now();
      for (unsigned j = 0; j < samples; ++j)
        launch(use);
      LFP_HIP_CHECK(hipStreamSynchronize(st));
      const auto elapsed = std::chrono::steady_clock::now() - start;
      const float ms =
          std::chrono::duration<float, std::milli>(elapsed).count() / samples;
      Check(ms > 0.f && std::isfinite(ms), "invalid DOWN91 elapsed time");
      return ms;
    };
    for (unsigned i = 0; i < 8; ++i) {
      float v[2];
      v[i & 1] = time(i & 1);
      v[1 - (i & 1)] = time(!(i & 1));
      std::printf("DOWN91 %s n=%u group=%u pair=%u base_ms=%.6f view_ms=%.6f\n",
                  hc ? "hc" : "ssm", n, view::Order(hc), i, v[0], v[1]);
    }
    compare();
  }
  LFP_HIP_CHECK(hipStreamDestroy(st));
  if (!failures)
    std::printf("PASS DOWN91 %s n=%u exact guards\n", hc ? "hc" : "ssm", n);
}

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  if (std::getenv("SUPERROC_TEST_DOWN91")) {
    if (superroc::core::down91::Mode() != 3)
      return 2;
    for (unsigned n : {128u, 2048u, 8192u}) {
      for (bool hc : {false, true}) {
        Down91Case(n, hc);
        if (failures)
          return 1;
      }
    }
    return 0;
  }
  g_hip_case = __func__;
  if (std::getenv("SUPERROC_TEST_SSM78")) {
    if (!superroc::core::ssm78::Mode() && !superroc::core::ssm86::Mode())
      return 2;
    if (superroc::core::ssm86::Mode()) {
      char report[4096]{};
      const int waves =
          rocm::Fp4F16PrefillMinWavesPerSimd(report, sizeof(report));
      std::printf("%s", report);
      if (waves < 200)
        return 3;
    }
    for (unsigned n : {128u, 159u, 2048u, 8192u}) {
      TestSsm78(n);
      if (failures)
        return 1;
    }
    return 0;
  }
  // Launch orders: 32,768 rows are 256 token tiles; partial last groups.
  for (unsigned tok_tiles : {1u, 3u, 32u, 33u, 194u, 256u}) {
    for (unsigned group : {0u, 1u, 2u, 4u, 8u, 16u, 0x101u, 0x104u}) {
      for (unsigned row_tiles : {1u, 5u, 8u, 48u, 64u}) {
        GridTileCase(tok_tiles, row_tiles, group);
      }
    }
  }
  // Wide prompt passes (the 2048-wide profile's dense shapes).
  OrderCase(0, 8192, 8192, 2048, false);
  OrderCase(0, 8192, 512, 2048, true);
  OrderCase(0, 8192, 2048, 2048, true);
  OrderCase(1, 8192, 512, 2048, false);
  OrderCase(1, 8192, 2048, 512, false);
  OrderCase(2, 8192, 2048, 4096, true);
  OrderCase(3, 8192, 512, 2048, false);
  OrderCase(3, 8192, 257, 2048, false);
  // The 2560-wide profile's dense shapes.
  OrderCase(0, 4096, 2560, 6144, true);
  OrderCase(0, 4096, 2560, 2560, true);
  OrderCase(0, 4096, 6144, 2560, false);
  OrderCase(0, 4096, 640, 2560, true);
  OrderCase(0, 2048, 5376, 2688, true);
  OrderCase(1, 4096, 2560, 640, false);
  OrderCase(1, 4096, 2560, 6144, false);
  OrderCase(1, 4096, 16384, 2560, false);
  OrderCase(2, 4096, 2560, 6144, true);
  OrderCase(3, 4096, 513, 2560, false);
  g_hip_case = __func__;
  DecodeExactness();
  Check(!rocm::Fp4DenseF16Gemm(nullptr, nullptr, nullptr, 1, 1, 31, true,
                               nullptr),
        "k%32 guard missing");
  Check(!rocm::Fp4DenseF16Gemm(nullptr, nullptr, nullptr, 0, 8, 32, true,
                               nullptr),
        "batch==0 guard missing");
  Check(!rocm::Fp4DenseF16Gemm(nullptr, nullptr, nullptr, 128, 256, 2048, true,
                               nullptr, rocm::kTokGroupDefault, 2040),
        "rows closer than their width must be refused");
  // The dense, output, attention and recurrent projections of both widths.
  SpacedRowsCase(0, 1024, 512, 2048, true);
  SpacedRowsCase(0, 1161, 1024, 2560, true);
  SpacedRowsCase(0, 137, 512, 2048, false);
  SpacedRowsCase(1, 1024, 2048, 4096, true);
  SpacedRowsCase(1, 1024, 2560, 6144, true);
  SpacedRowsCase(1, 1024, 2048, 2048, true);
  SpacedRowsCase(2, 1024, 12288, 2560, false);
  SpacedRowsCase(3, 1024, 12288, 2048, false);
  SpacedRowsCase(3, 1024, 16384, 2560, true);
  if (rocm::Fp4DenseLaneGemmTakes(1024, 2048, 4096)) {
    HalfOutputCase(1024, 2048, 4096, true, 0);
    HalfOutputCase(3712, 2560, 6144, true, 32);
    HalfOutputCase(1024, 2048, 4096, false, 64);
  }
  // The routes differ by device and switch; the bits never do.
  const bool lane = rocm::Fp4DenseLaneGemmTakes(4096, 2048, 2048);
  for (const bool fast : {true, false}) {
    LaneGemmCase(1024, 512, 2048, fast, lane);
    LaneGemmCase(1161, 1024, 2560, fast, lane);
    LaneGemmCase(192, 2048, 2048, fast, lane);
    LaneGemmCase(161, 2560, 640, fast, lane);
    LaneGemmCase(257, 1536, 1024, fast, lane);
    LaneGemmCase(1161, 9216, 2048, fast, lane);
    LaneGemmCase(2047, 2304, 3072, fast, lane);
    // Too few tokens, a partial row tile and an odd K block count stay.
    LaneGemmCase(127, 2048, 2048, fast, false);
    LaneGemmCase(1023, 512, 2048, fast, false);
    // Short passes: one block of tokens, partly filled.
    for (const std::size_t tokens : {1, 2, 17, 32, 33, 64, 97, 128}) {
      LaneGemmCase(tokens, 1344, 2688, fast, false);
      LaneGemmCase(tokens, 2304, 1088, fast, false, true);
    }
    // The last block of tokens without its empty columns: one token in it, one
    // full column, one empty column, none.
    for (const std::size_t tokens : {129, 144, 160, 193, 240, 241, 300, 511}) {
      LaneGemmCase(tokens, 1344, 2688, fast, false);
      LaneGemmCase(tokens, 5376, 640, fast, lane);
      LaneGemmCase(tokens, 2304, 1088, fast, lane, true);
    }
    LaneGemmCase(77, 5376, 640, fast, false);
    LaneGemmCase(145, 100, 5376, fast, false);
    LaneGemmCase(2048, 640, 2560, fast, false);
    LaneGemmCase(1024, 2048, 2080, fast, false);
  }
  // 96x2560 = the stacked ssm_alpha_beta (device_model Stack).
  const std::size_t shapes[][2] = {
      {10240, 2560}, {6144, 2560}, {2560, 6144}, {96, 2560},   {48, 2560},
      {12288, 2560}, {512, 2560},  {128, 2560},  {10240, 320}, {320, 10240},
      {4, 10240},    {640, 2560},  {2560, 640},  {2560, 2560}};
  for (std::size_t batch : {16, 96, 1024, 2048}) {
    for (const auto& s : shapes) {
      for (bool fast : {true, false}) {
        GemmCase(batch, s[0], s[1], fast);
      }
    }
  }
  Int8Exactness();
  Check(!rocm::Fp4Int8Gemm(nullptr, nullptr, nullptr, 1, 1, 31, true, nullptr),
        "int8 k%32 guard missing");
  Check(!rocm::Fp4Int8Gemm(nullptr, nullptr, nullptr, 1, 320, 10240, false,
                           nullptr),
        "int8 fast guard missing");
  Int8GemmCase(2048, 320, 10240);
  Int8GemmCase(96, 320, 10240);
  Int8GemmCase(2048, 2560, 6144);
  Int8GemmCase(96, 2560, 6144);
  HcDownFusedCase(96);
  HcDownFusedCase(224);
  HcDownFusedCase(2048);
  HcDownFusedCase(96, 256, 8192);
  HcDownFusedCase(1161, 256, 8192);
  HcDownFusedCase(2048, 256, 8192);
  Check(qfn_mmq_init(0) == 0, "decode kernel setup failed");
  HcDownVecCase();
  MixerEquiv();
  SsmFusedCase(1024);
  SsmFusedCase(2048);
  SsmFusedCase(1024, true);
  SsmFusedCase(2048, true);
  SsmFusedCase(1024, false, false, 2048, 8192, 4096);
  SsmFusedCase(1161, false, false, 2048, 8192, 4096);
  // A checkpoint inside the pass keeps its three raw history rows.
  SsmFusedCase(1161, false, false, 2048, 8192, 4096, 1000);
  SsmFusedCase(1024, false, true, 2560, 10240, 6144, 517);
  SsmFusedCase(8192, false, false, 2048, 8192, 4096);
  SsmFusedCheckpointRows(
      256, 2560, 10240, 6144, true,
      {{64, true}, {33, true}, {256, true}, {40, false}, {200, false}},
      {1, 2, 3, 4, 37, 40, 77, 129, 200, 253, 255});
  SsmFusedCheckpointRows(
      256, 2048, 8192, 4096, false,
      {{64, true}, {35, true}, {256, true}, {40, false}, {200, false}},
      {1, 2, 3, 4, 37, 40, 77, 129, 200, 253, 255});
  // A partial last tile: its last three rows are stored, the rows before
  // them on that tile only when passed as a checkpoint.
  SsmFusedCheckpointRows(
      1161, 2048, 8192, 4096, false,
      {{1161, true}, {1153, true}, {1160, false}, {1100, false}},
      {1100, 1157, 1160});
  Check(!rocm::Fp4SsmF16Gemm(nullptr, nullptr, nullptr, nullptr, nullptr,
                             nullptr, nullptr, 1024, 12288, 2048, 8192, 4,
                             nullptr, false, true),
        "ssm 2048 gate-type guard missing");
  Check(!rocm::Fp4SplitF16Gemm(nullptr, nullptr, nullptr, nullptr, 95, 12288,
                               2560, true, nullptr),
        "split batch guard missing");
  Check(!rocm::Fp4SplitF16Gemm(nullptr, nullptr, nullptr, nullptr, 96, 12287,
                               2560, true, nullptr),
        "split geometry guard missing");
  SplitCase(2048, 24, 12288, 2560);
  SplitCase(96, 24, 12288, 2560);
  // The hidden-2048 attention query: 16 heads x d256, m = 8192, k = 2048,
  // the second geometry the launcher takes (SUPERROC_FN_PF_QSPLIT_2048 in
  // the executor). A ragged batch (1161) covers the token-tile tail.
  SplitCase(1024, 16, 8192, 2048);
  SplitCase(1161, 16, 8192, 2048);
  SplitCase(8192, 16, 8192, 2048);
  if (failures == 0) {
    std::puts("FP4_F16_TEST PASS");
  } else {
    std::printf("FP4_F16_TEST %d FAILURES\n", failures);
  }
  return failures ? 1 : 0;
}
