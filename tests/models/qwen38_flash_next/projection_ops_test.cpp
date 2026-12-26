#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc48.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc55.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc56.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc56_api.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc59_api.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen38_flash_next/kernels/rocm/q4mix62.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/q4mix62_api.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

using superroc::test::OrInf;

namespace q = superroc::models::qwen38_flash_next::rocm;
namespace {

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

float Uniform(std::uint32_t* state, float scale) {
  return scale *
         static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                            32768) /
         32768.0F;
}

/// Row-major Q8_0 weights [m][k] and their dequantized values.
struct Q8Weights {
  std::vector<std::uint8_t> blocks;
  std::vector<float> values;
};

Q8Weights MakeWeights(std::size_t m, std::size_t k, std::uint32_t seed,
                      bool reference_values = true) {
  Q8Weights w;
  w.blocks.resize(m * (k / 32) * 34);
  if (reference_values)
    w.values.resize(m * k);
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t b = 0; b < k / 32; ++b) {
      float raw[32];
      float max_abs = 0.0F;
      for (float& v : raw) {
        v = Uniform(&seed, 1.0F);
        max_abs = std::max(max_abs, std::abs(v));
      }
      const __half d = __float2half(max_abs / 127.0F);
      const float df = __half2float(d);
      std::uint8_t* block = w.blocks.data() + (r * (k / 32) + b) * 34;
      std::memcpy(block, &d, 2);
      for (std::size_t i = 0; i < 32; ++i) {
        const auto qv = static_cast<std::int8_t>(
            std::lround(df != 0.0F ? raw[i] / df : 0.0F));
        block[2 + i] = static_cast<std::uint8_t>(qv);
        if (reference_values)
          w.values[r * k + b * 32 + i] = df * static_cast<float>(qv);
      }
    }
  }
  return w;
}

// Reuse the wide projection fixture to check the fused convolution through
// its actual consumer, including the state carried into the next chunk. `vh`
// value heads of 128 stand beside 16 key heads (48 at 2560 wide, 32 at 2048).
void CheckSsmProjection(std::uint32_t k, std::uint32_t vh, const void* w,
                        const __half* x, float* projected,
                        const std::vector<float>& reference,
                        std::uint32_t batch) {
  constexpr std::uint32_t kh = 16, d = 128;
  const std::uint32_t value_dim = vh * d;
  const std::uint32_t channels = 2 * kh * d + value_dim;
  const std::uint32_t m = channels + value_dim;
  const std::size_t conv_count = std::size_t(batch) * channels;
  const std::size_t state_count = std::size_t(vh) * d * d;
  const std::size_t out_count = std::size_t(batch) * value_dim;
  struct Buffers {
    std::vector<float*> pointers;
    ~Buffers() {
      for (float* p : pointers) {
        (void)hipFree(p);
      }
    }
    float* Make(std::size_t count) {
      float* p = nullptr;
      CheckHip(hipMalloc(&p, count * sizeof(float)), "SSM allocation");
      pointers.push_back(p);
      return p;
    }
  } buffers;
  std::uint32_t seed = 0x349B71U;
  auto values = [&](std::size_t count, float scale, float offset = 0.0F) {
    std::vector<float> v(count);
    for (float& x : v) {
      x = offset + Uniform(&seed, scale);
    }
    return v;
  };
  auto upload = [](float* p, const std::vector<float>& v) {
    CheckHip(
        hipMemcpy(p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice),
        "SSM upload");
  };
  auto input = [&](std::size_t count, float scale, float offset = 0.0F) {
    float* p = buffers.Make(count);
    upload(p, values(count, scale, offset));
    return p;
  };
  auto download = [](const float* p, std::size_t count) {
    std::vector<float> v(count);
    CheckHip(
        hipMemcpy(v.data(), p, count * sizeof(float), hipMemcpyDeviceToHost),
        "SSM download");
    return v;
  };
  auto exact = [&](const std::vector<float>& expected, const float* actual,
                   const char* name) {
    const auto result = download(actual, expected.size());
    if (std::memcmp(expected.data(), result.data(),
                    expected.size() * sizeof(float)) != 0) {
      throw std::runtime_error(std::string("fused SSM changed ") + name);
    }
    for (float value : result) {
      if (!std::isfinite(value)) {
        throw std::runtime_error(std::string("nonfinite SSM ") + name);
      }
    }
  };
  float* conv_w = input(channels * 4, 0.05F);
  float* ab = input(std::size_t(batch) * 2 * vh, 1.0F);
  float* a = input(vh, 0.5F, -1.5F);
  float* dt = input(vh, 1.0F);
  float* norm = input(d, 0.5F, 1.0F);
  const auto history = values(channels * 3, 0.5F);
  const auto initial_state = values(state_count, 0.05F);
  float* conv_state = buffers.Make(history.size());
  float* state = buffers.Make(state_count);
  float* scratch = buffers.Make(conv_count + channels * 4);
  float* qn = buffers.Make(std::size_t(batch) * kh * d);
  float* kn = buffers.Make(std::size_t(batch) * kh * d);
  float* raw = buffers.Make(out_count);
  float* out = buffers.Make(out_count);
  float* fused = buffers.Make(reference.size() + 8);
  auto consume = [&](float* qkvz, bool convolved) {
    q::GatedDeltaNet(qkvz, m, qkvz + channels, m, ab, conv_w, a, dt, norm,
                     conv_state, scratch, qn, kn, raw, state, out, nullptr, {},
                     {}, batch, kh, vh, d, 4, true, convolved, 1e-6F, nullptr);
  };
  upload(conv_state, history);
  upload(state, initial_state);
  consume(projected, false);
  const auto expected_conv = download(scratch, conv_count);
  const auto expected_history = download(conv_state, history.size());
  const auto expected_state = download(state, state_count);
  const auto expected_out = download(out, out_count);
  for (int replay = 0; replay < 2; ++replay) {
    upload(conv_state, history);
    upload(state, initial_state);
    CheckHip(hipMemset(fused, 0xFF, (reference.size() + 8) * sizeof(float)),
             "poison fused projection");
    CheckHip(hipMemset(scratch, 0xFF, conv_count * sizeof(float)),
             "poison fused convolution");
    if (!q::DenseF16SsmGemm(w, x, conv_w, conv_state, fused, scratch, batch, m,
                            k, channels, 4, nullptr)) {
      throw std::runtime_error("SSM projection rejected the shape");
    }
    exact(expected_conv, scratch, "convolution");
    const auto projected = download(fused, reference.size() + 8);
    for (std::size_t t = 0; t < batch; ++t) {
      const std::size_t first = t + 3 >= batch ? 0 : channels;
      if (std::memcmp(projected.data() + t * m + first,
                      reference.data() + t * m + first,
                      (m - first) * sizeof(float)) != 0) {
        throw std::runtime_error("SSM projection changed Z or final QKV");
      }
    }
    for (std::size_t i = reference.size(); i < projected.size(); ++i) {
      if (std::bit_cast<std::uint32_t>(projected[i]) != 0xFFFFFFFFU) {
        throw std::runtime_error("SSM projection overwrote its guard");
      }
    }
    consume(fused, true);
    exact(expected_history, conv_state, "history");
    exact(expected_state, state, "recurrent state");
    exact(expected_out, out, "output");
  }
  // A rejected geometry must not touch any pointer.
  if (q::DenseF16SsmGemm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                         127, m, k, channels, 4, nullptr) ||
      q::DenseF16SsmGemm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                         batch, m, k, channels, 3, nullptr)) {
    throw std::runtime_error("SSM projection accepted an unsupported shape");
  }
  std::cout << "fused SSM convolution, output, state and replay are exact\n";
}

void CheckAttentionProjection(const void* weights, const __half* input,
                              const float* projected, std::uint32_t batch,
                              std::uint32_t heads) {
  // [query | gate] per head, then two key and two value heads, 256 wide.
  const std::uint32_t rows = (heads * 2 + 4) * 256;
  const std::uint32_t cols = heads == 24 ? 2560 : 2048;
  constexpr std::uint32_t start = 131069;
  const std::size_t query_bytes = (std::size_t(batch) * heads * 256 + 16) * 4;
  const std::size_t cache_bytes =
      (std::size_t(start + batch) * 512 + 16) * sizeof(__half);
  struct Buffers {
    std::vector<void*> pointers;
    ~Buffers() {
      for (void* p : pointers)
        (void)hipFree(p);
    }
    void* Make(std::size_t bytes) {
      void* p = nullptr;
      CheckHip(hipMalloc(&p, bytes), "attention allocation");
      pointers.push_back(p);
      CheckHip(hipMemset(p, 0xA5, bytes), "attention guards");
      return p;
    }
  } buffers;
  void* expected[4];
  void* actual[4];
  for (unsigned i = 0; i < 4; ++i) {
    const auto bytes = i < 2 ? query_bytes : cache_bytes;
    expected[i] = buffers.Make(bytes);
    actual[i] = buffers.Make(bytes);
  }
  auto* position = static_cast<std::uint32_t*>(buffers.Make(4));
  CheckHip(hipMemcpy(position, &start, 4, hipMemcpyHostToDevice),
           "attention position");
  std::vector<float> gamma(512);
  std::uint32_t seed = 0x34185A9U;
  for (float& value : gamma)
    value = 1.0F + Uniform(&seed, 0.5F);
  auto* device_gamma = static_cast<float*>(buffers.Make(gamma.size() * 4));
  CheckHip(hipMemcpy(device_gamma, gamma.data(), gamma.size() * 4,
                     hipMemcpyHostToDevice),
           "attention norm weights");
  if (!q::PrepareAttention(projected, rows, device_gamma, device_gamma + 256,
                           static_cast<float*>(expected[0]) + 8,
                           static_cast<float*>(expected[1]) + 8,
                           static_cast<__half*>(expected[2]) + 8,
                           static_cast<__half*>(expected[3]) + 8, batch, heads,
                           2, 256, 64, position, 1e7F, 1e-6F, nullptr))
    throw std::runtime_error("attention preparation rejected the model shape");
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t replay = nullptr;
  CheckHip(hipStreamCreate(&stream), "attention stream");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "attention capture");
  if (!q::AttentionF16Gemm(weights, input, device_gamma, device_gamma + 256,
                           static_cast<float*>(actual[0]) + 8,
                           static_cast<float*>(actual[1]) + 8,
                           static_cast<__half*>(actual[2]) + 8,
                           static_cast<__half*>(actual[3]) + 8, batch, position,
                           1e7F, 1e-6F, stream, nullptr, rows, cols))
    throw std::runtime_error("attention fusion rejected the model shape");
  CheckHip(hipStreamEndCapture(stream, &graph), "attention capture end");
  CheckHip(hipGraphInstantiate(&replay, graph, nullptr, nullptr, 0),
           "attention graph");
  for (unsigned repetition = 0; repetition < 2; ++repetition) {
    for (unsigned i = 0; i < 4; ++i)
      CheckHip(hipMemsetAsync(actual[i], 0xA5,
                              i < 2 ? query_bytes : cache_bytes, stream),
               "attention replay guards");
    CheckHip(hipGraphLaunch(replay, stream), "attention replay");
    CheckHip(hipStreamSynchronize(stream), "attention wait");
    for (unsigned i = 0; i < 4; ++i) {
      const auto bytes = i < 2 ? query_bytes : cache_bytes;
      std::vector<std::byte> a(bytes), b(bytes);
      CheckHip(hipMemcpy(a.data(), expected[i], bytes, hipMemcpyDeviceToHost),
               "attention reference download");
      CheckHip(hipMemcpy(b.data(), actual[i], bytes, hipMemcpyDeviceToHost),
               "attention output download");
      if (a != b)
        throw std::runtime_error(
            "attention fusion changed rounding, cache boundaries or replay");
    }
  }
  if (q::AttentionF16Gemm(weights, input, device_gamma, device_gamma + 256,
                          static_cast<float*>(actual[0]) + 8,
                          static_cast<float*>(actual[1]) + 8,
                          static_cast<__half*>(actual[2]) + 8,
                          static_cast<__half*>(actual[3]) + 8, 127, position,
                          1e7F, 1e-6F, nullptr, nullptr, rows, cols))
    throw std::runtime_error("attention fusion accepted a short batch");
  // Padded input rows change no bits.
  constexpr std::size_t kPad = 64;
  auto* const padded = static_cast<__half*>(
      buffers.Make(std::size_t(batch) * (cols + kPad) * sizeof(__half)));
  CheckHip(hipMemcpy2D(padded, (cols + kPad) * sizeof(__half), input,
                       cols * sizeof(__half), cols * sizeof(__half), batch,
                       hipMemcpyDeviceToDevice),
           "attention padded rows");
  CheckHip(hipMemset(actual[0], 0xA5, query_bytes), "attention pad guards");
  if (!q::AttentionF16Gemm(weights, padded, device_gamma, device_gamma + 256,
                           static_cast<float*>(actual[0]) + 8,
                           static_cast<float*>(actual[1]) + 8,
                           static_cast<__half*>(actual[2]) + 8,
                           static_cast<__half*>(actual[3]) + 8, batch, position,
                           1e7F, 1e-6F, nullptr, nullptr, rows, cols,
                           cols + kPad))
    throw std::runtime_error("attention fusion rejected padded rows");
  {
    std::vector<std::byte> a(query_bytes), b(query_bytes);
    CheckHip(
        hipMemcpy(a.data(), expected[0], query_bytes, hipMemcpyDeviceToHost),
        "attention reference download");
    CheckHip(hipMemcpy(b.data(), actual[0], query_bytes, hipMemcpyDeviceToHost),
             "attention padded download");
    if (a != b)
      throw std::runtime_error("attention fusion changed with padded rows");
  }
  std::cout << "fused attention projection " << rows << " x " << cols << ", "
            << batch << " tokens: bit-identical\n";
  CheckHip(hipGraphExecDestroy(replay), "attention graph free");
  CheckHip(hipGraphDestroy(graph), "attention graph definition free");
  CheckHip(hipStreamDestroy(stream), "attention stream free");
}

void CheckHcDownProjection(const void* w, const void* tiled,
                           const float* projected, std::uint32_t batch,
                           std::uint32_t rows, std::uint32_t cols) {
  const std::size_t count = std::size_t(batch) * rows;
  float* activated = nullptr;
  __half* reference = nullptr;
  __half* output = nullptr;
  CheckHip(hipMalloc(&activated, count * sizeof(float)), "HC allocation");
  CheckHip(hipMalloc(&reference, (count + 16) * sizeof(__half)),
           "HC reference");
  CheckHip(hipMalloc(&output, (count + 16) * sizeof(__half)), "HC output");
  CheckHip(hipMemset(reference, 0xA5, (count + 16) * sizeof(__half)),
           "HC guards");
  CheckHip(hipMemcpy(activated, projected, count * sizeof(float),
                     hipMemcpyDeviceToDevice),
           "HC projection copy");
  q::SiluScale(activated, 0.25F, count, nullptr);
  q::NarrowActivations(activated, reference + 8, false, count, nullptr);
  std::vector<__half> expected(count + 16), actual(count + 16);
  CheckHip(hipMemcpy(expected.data(), reference,
                     expected.size() * sizeof(__half), hipMemcpyDeviceToHost),
           "HC reference download");
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t replay = nullptr;
  CheckHip(hipStreamCreate(&stream), "HC stream");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "HC capture");
  if (!q::HcDownF16Gemm(w, tiled, output + 8, batch, stream, rows, cols))
    throw std::runtime_error("fused HC down rejected the model shape");
  CheckHip(hipStreamEndCapture(stream, &graph), "HC capture end");
  CheckHip(hipGraphInstantiate(&replay, graph, nullptr, nullptr, 0),
           "HC graph");
  for (unsigned repetition = 0; repetition < 2; ++repetition) {
    CheckHip(
        hipMemsetAsync(output, 0xA5, actual.size() * sizeof(__half), stream),
        "HC output guards");
    CheckHip(hipGraphLaunch(replay, stream), "HC replay");
    CheckHip(
        hipMemcpyAsync(actual.data(), output, actual.size() * sizeof(__half),
                       hipMemcpyDeviceToHost, stream),
        "HC download");
    CheckHip(hipStreamSynchronize(stream), "HC wait");
    if (std::memcmp(actual.data(), expected.data(),
                    actual.size() * sizeof(__half)) != 0)
      throw std::runtime_error(
          "fused HC down changed rounding, guards or replay");
  }
  if (q::HcDownF16Gemm(w, tiled, output + 8, 95, nullptr, rows, cols))
    throw std::runtime_error("fused HC down accepted a short batch");
  CheckHip(hipGraphExecDestroy(replay), "HC graph free");
  CheckHip(hipGraphDestroy(graph), "HC graph definition free");
  CheckHip(hipStreamDestroy(stream), "HC stream free");
  CheckHip(hipFree(output), "HC output free");
  CheckHip(hipFree(reference), "HC reference free");
  CheckHip(hipFree(activated), "HC activation free");
}

/// A batch a few tokens past a full 128-token tile computes its tail with
/// W8A8TailKernel; every row must equal the tiled kernel's row from a batch
/// whose tail is too wide to split.
void CheckW8A8Tail(std::size_t m, std::size_t k, std::uint32_t seed) {
  constexpr std::size_t kShort = 2051;  // three tokens past 16 tiles
  constexpr std::size_t kLong = 2091;   // a 43-token tail stays tiled
  const Q8Weights w = MakeWeights(m, k, seed, false);
  std::vector<float> x(kLong * k);
  std::uint32_t state = seed ^ 0x7A11U;
  for (float& v : x) {
    v = Uniform(&state, 2.0F);
  }
  void* d_w = nullptr;
  float* d_x = nullptr;
  void* d_tiled = nullptr;
  float* d_long = nullptr;
  float* d_short = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "tail weights");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "tail input");
  CheckHip(hipMalloc(&d_tiled, q::Q8TiledBytes(kLong, k)), "tail tiles");
  CheckHip(hipMalloc(&d_long, kLong * m * 4), "tail long output");
  CheckHip(hipMalloc(&d_short, kLong * m * 4), "tail short output");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "tail weight upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "tail input upload");
  CheckHip(hipMemset(d_short, 0x7F, kLong * m * 4), "tail guards");
  q::QuantizeQ8Tiled(d_x, d_tiled, kLong, k, nullptr);
  if (!q::W8A8Gemm(d_w, d_tiled, d_long, kLong, m, k, nullptr) ||
      !q::W8A8Gemm(d_w, d_tiled, d_short, kShort, m, k, nullptr))
    throw std::runtime_error("W8A8 tail shapes rejected");
  std::vector<float> a(kLong * m);
  std::vector<float> b(kLong * m);
  CheckHip(hipMemcpy(a.data(), d_long, a.size() * 4, hipMemcpyDeviceToHost),
           "tail long download");
  CheckHip(hipMemcpy(b.data(), d_short, b.size() * 4, hipMemcpyDeviceToHost),
           "tail short download");
  if (std::memcmp(a.data(), b.data(), kShort * m * 4) != 0)
    throw std::runtime_error("W8A8 tail rows differ from the tiled rows");
  for (std::size_t i = kShort * m; i < b.size(); ++i) {
    std::uint32_t bits;
    std::memcpy(&bits, &b[i], sizeof(bits));
    if (bits != 0x7F7F7F7FU)
      throw std::runtime_error("W8A8 tail wrote past its batch");
  }
  if (m == 320 && k == 10240) {
    __half* h_long = nullptr;
    __half* h_short = nullptr;
    CheckHip(hipMalloc(&h_long, kLong * m * 2), "HC tail long");
    CheckHip(hipMalloc(&h_short, kLong * m * 2), "HC tail short");
    if (!q::HcDownF16Gemm(d_w, d_tiled, h_long, kLong, nullptr) ||
        !q::HcDownF16Gemm(d_w, d_tiled, h_short, kShort, nullptr))
      throw std::runtime_error("HC down tail shapes rejected");
    std::vector<__half> ha(kShort * m);
    std::vector<__half> hb(kShort * m);
    CheckHip(hipMemcpy(ha.data(), h_long, ha.size() * 2, hipMemcpyDeviceToHost),
             "HC tail long download");
    CheckHip(
        hipMemcpy(hb.data(), h_short, hb.size() * 2, hipMemcpyDeviceToHost),
        "HC tail short download");
    if (std::memcmp(ha.data(), hb.data(), ha.size() * 2) != 0)
      throw std::runtime_error("HC down tail rows differ from the tiled rows");
    (void)hipFree(h_long);
    (void)hipFree(h_short);
  }
  std::cout << "W8A8 tail m=" << m << " k=" << k << ": exact\n";
  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_tiled);
  (void)hipFree(d_long);
  (void)hipFree(d_short);
}

// The fused shared-expert gate|up projection with SwiGLU must equal two
// W8A8 projections and SwigluHalf bit for bit, and write nothing past its
// batch (full tiles, a short tail, a tail kept tiled, the first batch).
void CheckSharedSwiglu(std::size_t m, std::size_t k, std::uint32_t seed) {
  constexpr std::size_t kMax = 4096;
  const Q8Weights wg = MakeWeights(m, k, seed, false);
  const Q8Weights wu = MakeWeights(m, k, seed ^ 0x5EEDU, false);
  std::vector<float> x(kMax * k);
  std::uint32_t state = seed ^ 0x5A1FU;
  for (float& v : x) {
    v = Uniform(&state, 3.0F);
  }
  void* d_wg = nullptr;
  void* d_wu = nullptr;
  float* d_x = nullptr;
  void* d_tiled = nullptr;
  float* d_g = nullptr;
  float* d_u = nullptr;
  __half* d_ref = nullptr;
  __half* d_got = nullptr;
  CheckHip(hipMalloc(&d_wg, wg.blocks.size() + 4096), "swiglu gate");
  CheckHip(hipMalloc(&d_wu, wu.blocks.size() + 4096), "swiglu up");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "swiglu input");
  CheckHip(hipMalloc(&d_tiled, q::Q8TiledBytes(kMax, k)), "swiglu tiles");
  CheckHip(hipMalloc(&d_g, kMax * m * 4), "swiglu gate rows");
  CheckHip(hipMalloc(&d_u, kMax * m * 4), "swiglu up rows");
  CheckHip(hipMalloc(&d_ref, kMax * m * 2), "swiglu reference");
  CheckHip(hipMalloc(&d_got, kMax * m * 2), "swiglu fused");
  CheckHip(hipMemcpy(d_wg, wg.blocks.data(), wg.blocks.size(),
                     hipMemcpyHostToDevice),
           "swiglu gate upload");
  CheckHip(hipMemcpy(d_wu, wu.blocks.data(), wu.blocks.size(),
                     hipMemcpyHostToDevice),
           "swiglu up upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "swiglu input upload");
  for (const std::size_t batch : {96U, 1000U, 2051U, 2091U, 4096U}) {
    q::QuantizeQ8Tiled(d_x, d_tiled, batch, k, nullptr);
    if (!q::W8A8Gemm(d_wg, d_tiled, d_g, batch, m, k, nullptr) ||
        !q::W8A8Gemm(d_wu, d_tiled, d_u, batch, m, k, nullptr))
      throw std::runtime_error("shared swiglu reference rejected");
    q::SwigluHalf(d_g, d_u, d_ref, batch * m, nullptr);
    CheckHip(hipMemset(d_got, 0x7F, kMax * m * 2), "swiglu guards");
    if (!q::W8A8SwigluHalfGemm(d_wg, d_wu, d_tiled, d_got, batch, m, k,
                               nullptr))
      throw std::runtime_error("shared swiglu shape rejected");
    std::vector<std::uint16_t> a(kMax * m);
    std::vector<std::uint16_t> b(kMax * m);
    CheckHip(hipMemcpy(a.data(), d_ref, a.size() * 2, hipMemcpyDeviceToHost),
             "swiglu reference download");
    CheckHip(hipMemcpy(b.data(), d_got, b.size() * 2, hipMemcpyDeviceToHost),
             "swiglu fused download");
    if (std::memcmp(a.data(), b.data(), batch * m * 2) != 0)
      throw std::runtime_error("shared swiglu rows differ from the reference");
    for (std::size_t i = batch * m; i < b.size(); ++i) {
      if (b[i] != 0x7F7FU)
        throw std::runtime_error("shared swiglu wrote past its batch");
    }
  }
  std::cout << "shared swiglu m=" << m << " k=" << k << ": exact\n";
  (void)hipFree(d_wg);
  (void)hipFree(d_wu);
  (void)hipFree(d_x);
  (void)hipFree(d_tiled);
  (void)hipFree(d_g);
  (void)hipFree(d_u);
  (void)hipFree(d_ref);
  (void)hipFree(d_got);
}

void CheckRoutedQ8Placement() {
  constexpr int rows = 64, cols = 512, tokens = 65, experts = 2;
  const auto weights = MakeWeights(rows * experts, cols, 31415, false);
  std::vector<float> input(tokens * cols), output(tokens * experts * rows);
  std::vector<std::int32_t> ids(tokens * experts);
  std::uint32_t seed = 271828;
  // Isolate the dot product and row layout from quantizer tie semantics.
  // Non-power-of-two scales still exercise FP32 product contraction.
  for (int b = 0; b < cols / 32; ++b) {
    const float scale = 0.0012345F * (1 + b % 7);
    for (int j = 0; j < 32; ++j)
      input[b * 32 + j] =
          (j == 0 ? 127 : int(NextRandom(&seed) % 255) - 127) * scale;
  }
  for (int t = 0; t < tokens; ++t) {
    if (t)
      std::copy_n(input.data(), cols, input.data() + t * cols);
    for (int e = 0; e < experts; ++e)
      ids[t * experts + e] = (t + e) % experts;
  }
  void* dw = nullptr;
  float *dx = nullptr, *dy = nullptr;
  std::int32_t* di = nullptr;
  CheckHip(hipMalloc(&dw, weights.blocks.size()), "routed Q8 weights");
  CheckHip(hipMalloc(&dx, input.size() * sizeof(float)), "routed Q8 input");
  CheckHip(hipMalloc(&dy, output.size() * sizeof(float)), "routed Q8 output");
  CheckHip(hipMalloc(&di, ids.size() * sizeof(std::int32_t)), "routed Q8 IDs");
  CheckHip(hipMemcpy(dw, weights.blocks.data(), weights.blocks.size(),
                     hipMemcpyHostToDevice),
           "routed Q8 upload");
  CheckHip(hipMemcpy(dx, input.data(), input.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "routed Q8 upload");
  CheckHip(hipMemcpy(di, ids.data(), ids.size() * sizeof(std::int32_t),
                     hipMemcpyHostToDevice),
           "routed Q8 upload");
  qfn_mmq_set_routed_max_expert_rows(tokens);
  qfn_mmq_set_routed_tile_cols(32);
  if (qfn_mmq_q8_0_moe_raw(dw, dx, di, dy, rows, cols, tokens, experts, experts,
                           nullptr) != 0)
    throw std::runtime_error("routed Q8 placement projection failed");
  CheckHip(hipMemcpy(output.data(), dy, output.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "routed Q8 download");
  for (int row = 0; row < experts * rows; ++row) {
    double expected = 0;
    for (int b = 0; b < cols / 32; ++b) {
      float maximum = 0;
      for (int j = 0; j < 32; ++j)
        maximum = std::max(maximum, std::abs(input[b * 32 + j]));
      const float inverse = 127.0F / maximum;
      const float scale = 1.0F / inverse;
      const auto* block = weights.blocks.data() + (row * (cols / 32) + b) * 34;
      __half weight_scale;
      std::memcpy(&weight_scale, block, sizeof(weight_scale));
      int dot = 0;
      for (int j = 0; j < 32; ++j)
        dot += static_cast<std::int8_t>(block[2 + j]) *
               static_cast<int>(std::round(input[b * 32 + j] * inverse));
      expected += double(__half2float(weight_scale)) * scale * dot;
    }
    if (!std::isfinite(output[row]) ||
        std::abs(double(output[row]) - expected) > 1e-4)
      throw std::runtime_error(
          "routed Q8 differs from FP64 dot oracle at row " +
          std::to_string(row) + ": actual=" + std::to_string(output[row]) +
          " expected=" + std::to_string(expected));
  }
  // Identical activations must not depend on expert packing, column minitile
  // or the ragged final tile. Fast-math formerly contracted these differently.
  for (std::size_t slot = 0; slot < ids.size(); ++slot) {
    if (std::memcmp(output.data() + slot * rows,
                    output.data() + ids[slot] * rows,
                    rows * sizeof(float)) != 0)
      throw std::runtime_error("routed Q8 output depends on row placement");
  }
  qfn_mmq_set_routed_max_expert_rows(0);
  qfn_mmq_set_routed_tile_cols(0);
  for (void* p : {dw, static_cast<void*>(dx), static_cast<void*>(dy),
                  static_cast<void*>(di)})
    CheckHip(hipFree(p), "routed Q8 free");
}

double Run(std::size_t batch, std::size_t m, std::size_t k, std::uint32_t seed,
           std::size_t reference_tokens = 0) {
  const Q8Weights w = MakeWeights(m, k, seed);
  std::vector<float> x(batch * k);
  std::uint32_t state = seed ^ 0xABCDEF01U;
  for (float& v : x) {
    v = Uniform(&state, 2.0F);
  }
  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_mmq = nullptr;
  float* d_w8 = nullptr;
  float* d_f16 = nullptr;
  __half* d_x_half = nullptr;
  void* d_tiled = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "hipMalloc");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_mmq, batch * m * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_w8, batch * m * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_tiled, q::Q8TiledBytes(batch, k)), "hipMalloc");
  CheckHip(hipMalloc(&d_f16, batch * m * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_x_half, x.size() * 2), "hipMalloc");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "upload");
  CheckHip(hipMemset(d_w8, 0, batch * m * 4), "memset");
  CheckHip(hipMemset(d_f16, 0, batch * m * 4), "memset");
  if (qfn_mmq_q8_0_dense(d_w, d_x, d_mmq, static_cast<int>(m),
                         static_cast<int>(batch), static_cast<int>(k),
                         nullptr) != 0) {
    throw std::runtime_error("MMQ dense failed");
  }
  q::QuantizeQ8Tiled(d_x, d_tiled, batch, k, nullptr);
  if (!q::W8A8Gemm(d_w, d_tiled, d_w8, batch, m, k, nullptr)) {
    throw std::runtime_error("W8A8 GEMM rejected the shape");
  }
  q::NarrowActivations(d_x, d_x_half, false, x.size(), nullptr);
  if (!q::DenseF16Gemm(d_w, d_x_half, d_f16, batch, m, k, nullptr)) {
    throw std::runtime_error("dense F16 GEMM rejected the shape");
  }
  CheckHip(hipDeviceSynchronize(), "GEMMs");
  std::vector<float> mmq(batch * m);
  std::vector<float> w8(batch * m);
  std::vector<float> f16(batch * m);
  CheckHip(hipMemcpy(f16.data(), d_f16, f16.size() * 4, hipMemcpyDeviceToHost),
           "download");
  CheckHip(hipMemcpy(mmq.data(), d_mmq, mmq.size() * 4, hipMemcpyDeviceToHost),
           "download");
  CheckHip(hipMemcpy(w8.data(), d_w8, w8.size() * 4, hipMemcpyDeviceToHost),
           "download");
  // Both routes quantize the activations per 32-wide block, so they agree
  // to accumulation order; the F64 reference over the dequantized weights
  // bounds the activation quantization itself.
  double worst_vs_mmq = 0.0;
  double worst_f16_vs_mmq = 0.0;
  double worst_vs_ref = 0.0;
  double worst_f16 = 0.0;
  double ref_scale = 0.0;
  for (std::size_t i = 0; i < w8.size(); ++i) {
    if (!std::isfinite(w8[i]) || !std::isfinite(f16[i])) {
      throw std::runtime_error("projection output is not finite");
    }
    worst_vs_mmq = std::max(
        worst_vs_mmq, OrInf(std::abs(static_cast<double>(mmq[i] - w8[i]))));
    worst_f16_vs_mmq =
        std::max(worst_f16_vs_mmq,
                 OrInf(std::abs(static_cast<double>(mmq[i] - f16[i]))));
  }
  if (!q::W8A8Gemm(d_w, d_tiled, d_w8, batch, m, k, nullptr)) {
    throw std::runtime_error("W8A8 replay rejected the shape");
  }
  std::vector<float> replay(w8.size());
  CheckHip(hipMemcpy(replay.data(), d_w8, replay.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "replay download");
  if (replay != w8) {
    throw std::runtime_error("W8A8 replay changed the output");
  }
  if (!q::DenseF16Gemm(d_w, d_x_half, d_f16, batch, m, k, nullptr)) {
    throw std::runtime_error("F16 replay rejected the shape");
  }
  CheckHip(hipMemcpy(replay.data(), d_f16, replay.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "F16 replay download");
  if (std::memcmp(replay.data(), f16.data(), replay.size() * sizeof(float)) !=
      0) {
    throw std::runtime_error("F16 replay changed the output");
  }
  if (batch >= 128 && m == 2560 && k == 6144) {
    const std::size_t stride = k + 32;
    __half* padded = nullptr;
    // The ragged final row ends at the allocation boundary. NaN padding
    // exposes accidental reads without masking them with extra valid rows.
    const auto elements = (batch - 1) * stride + k;
    CheckHip(hipMalloc(&padded, elements * sizeof(__half)), "padded input");
    CheckHip(hipMemset(padded, 0xFF, elements * sizeof(__half)), "padding");
    CheckHip(hipMemcpy2D(padded, stride * sizeof(__half), d_x_half,
                         k * sizeof(__half), k * sizeof(__half), batch,
                         hipMemcpyDeviceToDevice),
             "padded rows");
    if (!q::DenseF16Gemm(d_w, padded, d_f16, batch, m, k, nullptr, stride))
      throw std::runtime_error("strided F16 projection rejected the shape");
    CheckHip(hipMemcpy(replay.data(), d_f16, replay.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "strided output");
    CheckHip(hipFree(padded), "free padded input");
    if (std::memcmp(replay.data(), f16.data(), replay.size() * sizeof(float)))
      throw std::runtime_error("strided F16 projection changed the output");
  }

  // Large production shapes still compare every output against MMQ. Sample
  // evenly spaced tokens for the more expensive independent F64 reference.
  const std::size_t samples =
      reference_tokens == 0 ? batch : std::min(batch, reference_tokens);
  for (std::size_t sample = 0; sample < samples; ++sample) {
    const std::size_t t =
        samples > 1 ? sample * (batch - 1) / (samples - 1) : 0;
    for (std::size_t r = 0; r < m; ++r) {
      double ref = 0.0;
      for (std::size_t i = 0; i < k; ++i) {
        ref += static_cast<double>(w.values[r * k + i]) * x[t * k + i];
      }
      const std::size_t idx = t * m + r;
      worst_vs_ref = std::max(worst_vs_ref, OrInf(std::abs(ref - w8[idx])));
      worst_f16 = std::max(worst_f16, OrInf(std::abs(ref - f16[idx])));
      ref_scale = std::max(ref_scale, std::abs(ref));
    }
  }
  std::cout << "W8A8 batch=" << batch << " m=" << m << " k=" << k
            << ": worst |W8A8 - MMQ| " << worst_vs_mmq << ", worst |F16 - MMQ| "
            << worst_f16_vs_mmq << ", worst |W8A8 - F64| " << worst_vs_ref
            << ", worst |F16 - F64| " << worst_f16 << " (reference scale "
            << ref_scale << ")\n";
  if (((m == 16384 && k == 2560) || (m == 12288 && k == 2048)) &&
      batch >= 128) {
    CheckSsmProjection(static_cast<std::uint32_t>(k), k == 2560 ? 48 : 32, d_w,
                       d_x_half, d_f16, f16, static_cast<std::uint32_t>(batch));
  }
  if (((m == 320 && k == 10240) || (m == 256 && k == 8192)) && batch >= 96) {
    CheckHcDownProjection(d_w, d_tiled, d_w8, static_cast<std::uint32_t>(batch),
                          static_cast<std::uint32_t>(m),
                          static_cast<std::uint32_t>(k));
  }
  if (((m == 13312 && k == 2560) || (m == 9216 && k == 2048)) && batch >= 128) {
    CheckAttentionProjection(d_w, d_x_half, d_f16,
                             static_cast<std::uint32_t>(batch),
                             k == 2560 ? 24 : 16);
  }
  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_mmq);
  (void)hipFree(d_w8);
  (void)hipFree(d_tiled);
  (void)hipFree(d_f16);
  (void)hipFree(d_x_half);
  // The MMQ agreement is accumulation order; the F64 gap is the shared
  // 8-bit activation quantization, well under 1% of the output scale. The
  // F16 route's gap is its F16 activation rounding, a few ulps smaller.
  return worst_vs_mmq < 1e-3
             ? std::max({worst_vs_ref, worst_f16, worst_f16_vs_mmq}) / ref_scale
             : 1.0;
}

// Unquantized router, alpha/beta and indexer projections must keep the same
// result when a token moves between decode and any verification batch width.
void CheckSmallProjection(q::WeightType type, unsigned rows, unsigned cols) {
  constexpr unsigned tokens = 64;
  const unsigned element_bytes = type == q::WeightType::kF32 ? 4 : 2;
  std::vector<std::uint8_t> weights(std::size_t(rows) * cols * element_bytes);
  std::vector<float> reference_weights(std::size_t(rows) * cols);
  std::vector<float> input(std::size_t(tokens) * cols);
  std::uint32_t seed = 0x319F42U;
  for (std::size_t i = 0; i < reference_weights.size(); ++i) {
    float value = Uniform(&seed, 0.125F);
    if (type == q::WeightType::kF32) {
      std::memcpy(weights.data() + i * 4, &value, 4);
    } else if (type == q::WeightType::kBF16) {
      const auto packed =
          static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
      std::memcpy(weights.data() + i * 2, &packed, 2);
      value = std::bit_cast<float>(std::uint32_t(packed) << 16);
    } else {
      const __half packed = __float2half(value);
      std::memcpy(weights.data() + i * 2, &packed, 2);
      value = __half2float(packed);
    }
    reference_weights[i] = value;
  }
  for (float& value : input)
    value = Uniform(&seed, 1.7F);
  void* dw = nullptr;
  float* dx = nullptr;
  float* dy = nullptr;
  const std::size_t count = std::size_t(tokens) * rows;
  CheckHip(hipMalloc(&dw, weights.size()), "small weights allocation");
  CheckHip(hipMalloc(&dx, input.size() * sizeof(float)),
           "small input allocation");
  CheckHip(hipMalloc(&dy, (count + 8) * sizeof(float)),
           "small output allocation");
  CheckHip(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice),
           "small weights upload");
  CheckHip(hipMemcpy(dx, input.data(), input.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "small input upload");
  for (unsigned token = 0; token < tokens; ++token)
    q::SmallGemm(dw, type, dx + token * cols, dy + token * rows, 1, rows, cols,
                 nullptr);
  std::vector<float> scalar(count), batch(count + 8), replay(count);
  CheckHip(hipMemcpy(scalar.data(), dy, count * sizeof(float),
                     hipMemcpyDeviceToHost),
           "small scalar output");
  for (unsigned token = 0; token < tokens; ++token) {
    for (unsigned row = 0; row < rows; ++row) {
      double expected = 0.0;
      for (unsigned col = 0; col < cols; ++col)
        expected += double(reference_weights[std::size_t(row) * cols + col]) *
                    input[std::size_t(token) * cols + col];
      const float actual = scalar[std::size_t(token) * rows + row];
      if (!std::isfinite(actual) || std::abs(double(actual) - expected) >
                                        2e-5 * (1.0 + std::abs(expected)))
        throw std::runtime_error(
            "small projection differs from FP64 reference");
    }
  }
  for (const unsigned n :
       {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 16U, 31U, 32U, 33U, tokens}) {
    CheckHip(hipMemset(dy, 0xA5, batch.size() * sizeof(float)),
             "small output poison");
    q::SmallGemm(dw, type, dx, dy, n, rows, cols, nullptr);
    CheckHip(hipMemcpy(batch.data(), dy, batch.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "small batch output");
    if (std::memcmp(scalar.data(), batch.data(),
                    std::size_t(n) * rows * sizeof(float)))
      throw std::runtime_error("small projection changes with batch width");
    for (std::size_t i = std::size_t(n) * rows; i < batch.size(); ++i)
      if (std::bit_cast<std::uint32_t>(batch[i]) != 0xA5A5A5A5U)
        throw std::runtime_error("small projection overwrote its output guard");
  }
  q::SmallGemm(dw, type, dx, dy, tokens, rows, cols, nullptr);
  CheckHip(hipMemcpy(replay.data(), dy, count * sizeof(float),
                     hipMemcpyDeviceToHost),
           "small replay output");
  if (std::memcmp(scalar.data(), replay.data(), count * sizeof(float)))
    throw std::runtime_error("small projection replay differs");
  CheckHip(hipFree(dy), "small output free");
  CheckHip(hipFree(dx), "small input free");
  CheckHip(hipFree(dw), "small weights free");
}

// Compare every router logit and post-SwiGLU activation, including router
// row 512 (shared-expert weighting) and the unpaired rows 513 through 639.
template<bool Wide = true>
void CheckRouterShared31() {
  constexpr int k = Wide ? 2560 : 2048, r = Wide ? 513 : 257,
                u = Wide ? 640 : 512, maxn = 8;
  constexpr int stride = (r + u) * maxn + 8;
  const auto upload = [](int rows, std::uint32_t seed) {
    const auto w = MakeWeights(rows, k, seed, false);
    void* d = nullptr;
    CheckHip(hipMalloc(&d, w.blocks.size()), "shared31 weights");
    CheckHip(
        hipMemcpy(d, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
        "shared31 upload");
    return d;
  };
  void* router = upload(r, 1234567);
  void* up = upload(u, 2345678);
  void* gate = upload(u, 3456789);
  float* dx = nullptr;
  float* dy = nullptr;
  void* dq = nullptr;
  CheckHip(hipMalloc(&dx, k * maxn * sizeof(float)), "shared31 inputs");
  CheckHip(hipMalloc(&dy, stride * sizeof(float)), "shared31 outputs");
  CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(maxn, k)), "shared31 q8");
  std::vector<float> x(k * maxn);
  int mismatches = 0;
  std::uint32_t seed = 4567890;
  for (int trial = 0; trial < 3; ++trial) {
    for (std::size_t i = 0; i < x.size(); ++i) {
      const float scale = trial == 0   ? 2.f
                          : trial == 1 ? 0.003f
                                       : (i / 32 % 5 == 0 ? 0.f : 0.25f);
      x[i] = Uniform(&seed, scale);
    }
    CheckHip(hipMemcpy(dx, x.data(), x.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "shared31 input");
    if (qfn_mmq_quantize_q8_1(dx, dq, maxn, k, nullptr))
      throw std::runtime_error("shared31 activation quantization failed");
    for (int n = 1; n <= maxn; ++n) {
      const auto* q8 = static_cast<const std::uint8_t*>(dq) +
                       qfn_mmq_q8_1_bytes(maxn - n, k);
      std::vector<std::uint32_t> ref(stride), got(stride);
      for (int mode : {0, 1}) {
        const unsigned byte = mode ? 0x5A : 0xA5;
        CheckHip(hipMemset(dy, byte, stride * sizeof(float)), "shared31 guard");
        auto* out = dy + n * r + 4;
        if (!mode) {
          if (qfn_mmq_q8_0_dense_vec_preq(router, nullptr, q8, dy, r, n, k,
                                          nullptr) ||
              qfn_mmq_q8_0_dense_vec_preq(up, gate, q8, out, u, n, k, nullptr))
            throw std::runtime_error("shared31 reference failed");
        } else if ((Wide ? qfn_mmq_router_shared31 : qfn_mmq_router_shared20)(
                       router, up, gate, q8, dy, out, n, nullptr)) {
          throw std::runtime_error("shared31 launch failed");
        }
        auto& bits = mode ? got : ref;
        CheckHip(hipMemcpy(bits.data(), dy, stride * sizeof(float),
                           hipMemcpyDeviceToHost),
                 "shared31 read");
        for (int i = 0; i < stride; ++i) {
          if ((i >= r * n && i < r * n + 4) || i >= (r + u) * n + 4) {
            if (bits[i] != byte * 0x01010101U)
              throw std::runtime_error("shared31 output overrun");
            bits[i] = 0;
          }
        }
      }
      if (ref != got) {
        const auto index =
            std::mismatch(ref.begin(), ref.end(), got.begin()).first -
            ref.begin();
        int rr = 0, gg = 0;
        for (int i = 0; i < stride; ++i)
          if (ref[i] != got[i])
            (i < r * n ? rr : gg)++;
        ++mismatches;
        std::fprintf(stderr,
                     "DIFF31 n=%d trial=%d router=%d gated=%d idx=%td ref=%08x "
                     "got=%08x\n",
                     n, trial, rr, gg, index, ref[index], got[index]);
      }
    }
  }
  for (void* ptr :
       {router, up, gate, dq, static_cast<void*>(dx), static_cast<void*>(dy)})
    CheckHip(hipFree(ptr), "shared31 free");
  if (mismatches)
    throw std::runtime_error("shared31 mismatched trials");
  std::printf("PASS shared%d Q8 router and gated outputs + guards 24/24\n",
              Wide ? 31 : 20);
}

void CheckKv32() {
  constexpr int k = 2560, r = 512, u = 512, maxn = 8;
  constexpr int stride = (r + u) * maxn + 8;
  const auto upload = [](int rows, std::uint32_t seed) {
    const auto w = MakeWeights(rows, k, seed, false);
    void* d = nullptr;
    CheckHip(hipMalloc(&d, w.blocks.size()), "kv32 weights");
    CheckHip(
        hipMemcpy(d, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
        "kv32 upload");
    return d;
  };
  void* key = upload(r, 1234567);
  void* value = upload(u, 2345678);
  float* dx = nullptr;
  float* dy = nullptr;
  void* dq = nullptr;
  CheckHip(hipMalloc(&dx, k * maxn * sizeof(float)), "kv32 inputs");
  CheckHip(hipMalloc(&dy, stride * sizeof(float)), "kv32 outputs");
  CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(maxn, k)), "kv32 q8");
  std::vector<float> x(k * maxn);
  int mismatches = 0;
  std::uint32_t seed = 4567890;
  for (int trial = 0; trial < 3; ++trial) {
    for (std::size_t i = 0; i < x.size(); ++i) {
      const float scale = trial == 0   ? 2.f
                          : trial == 1 ? 0.003f
                                       : (i / 32 % 5 == 0 ? 0.f : 0.25f);
      x[i] = Uniform(&seed, scale);
    }
    CheckHip(hipMemcpy(dx, x.data(), x.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "kv32 input");
    if (qfn_mmq_quantize_q8_1(dx, dq, maxn, k, nullptr))
      throw std::runtime_error("kv32 activation quantization failed");
    for (int n = 1; n <= maxn; ++n) {
      const auto* q8 = static_cast<const std::uint8_t*>(dq) +
                       qfn_mmq_q8_1_bytes(maxn - n, k);
      std::vector<std::uint32_t> ref(stride), got(stride);
      for (int mode : {0, 1}) {
        const unsigned byte = mode ? 0x5A : 0xA5;
        CheckHip(hipMemset(dy, byte, stride * sizeof(float)), "kv32 guard");
        auto* out = dy + n * r + 4;
        if (!mode) {
          if (qfn_mmq_q8_0_dense_vec_preq(key, nullptr, q8, dy, r, n, k,
                                          nullptr) ||
              qfn_mmq_q8_0_dense_vec_preq(value, nullptr, q8, out, u, n, k,
                                          nullptr))
            throw std::runtime_error("kv32 reference failed");
        } else if (qfn_mmq_kv32(key, value, q8, dy, out, n, nullptr)) {
          throw std::runtime_error("kv32 launch failed");
        }
        auto& bits = mode ? got : ref;
        CheckHip(hipMemcpy(bits.data(), dy, stride * sizeof(float),
                           hipMemcpyDeviceToHost),
                 "kv32 read");
        for (int i = 0; i < stride; ++i) {
          if ((i >= r * n && i < r * n + 4) || i >= (r + u) * n + 4) {
            if (bits[i] != byte * 0x01010101U)
              throw std::runtime_error("kv32 output overrun");
            bits[i] = 0;
          }
        }
      }
      if (ref != got) {
        const auto index =
            std::mismatch(ref.begin(), ref.end(), got.begin()).first -
            ref.begin();
        int rr = 0, gg = 0;
        for (int i = 0; i < stride; ++i)
          if (ref[i] != got[i])
            (i < r * n ? rr : gg)++;
        ++mismatches;
        std::fprintf(
            stderr,
            "DIFF32 n=%d trial=%d key=%d value=%d idx=%td ref=%08x got=%08x\n",
            n, trial, rr, gg, index, ref[index], got[index]);
      }
    }
  }
  if (qfn_mmq_kv32(key, value, dq, dy, dy + r + 4, 0, nullptr) != -1 ||
      qfn_mmq_kv32(key, value, dq, dy, dy + r + 4, 9, nullptr) != -1 ||
      qfn_mmq_kv32(key, value, dq, dy, dy, 1, nullptr) != -1)
    throw std::runtime_error(
        "kv32 accepted invalid shape or overlapping outputs");
  for (void* ptr :
       {key, value, dq, static_cast<void*>(dx), static_cast<void*>(dy)})
    CheckHip(hipFree(ptr), "kv32 free");
  if (mismatches)
    throw std::runtime_error("kv32 mismatched trials");
  std::puts("PASS kv32 Q8 key and value outputs + guards 24/24");
}

void CheckDecodeGrouping(int rows, int cols, int grouped_tokens = 0) {
  const int tokens = grouped_tokens != 0 ? grouped_tokens
                     : rows == 320 && cols == 10240
                         ? 64
                         : (rows >= 8192 && cols == 2560 ? 48 : 32);
  const auto w = MakeWeights(rows, cols, 11, false);
  // The large fixtures exercise matrix dispatch. Gated vectors already have
  // independent-weight coverage in the small fixtures.
  const auto gate =
      rows <= 320 ? MakeWeights(rows, cols, 17, false) : Q8Weights{};
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 37;
  for (auto& v : x)
    v = Uniform(&seed, 2.0F);
  void* dw = nullptr;
  void* dg = nullptr;
  float* dx = nullptr;
  void* dq = nullptr;
  float* out = nullptr;
  CheckHip(hipMalloc(&dw, w.blocks.size() + 4096), "decode weights");
  if (!gate.blocks.empty())
    CheckHip(hipMalloc(&dg, gate.blocks.size() + 4096), "decode gate");
  CheckHip(hipMalloc(&dx, x.size() * sizeof(float)), "decode inputs");
  CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(tokens, cols)),
           "decode quantized inputs");
  CheckHip(hipMalloc(&out, (rows * tokens + 4) * sizeof(float)),
           "decode output");
  CheckHip(
      hipMemcpy(dw, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "weights upload");
  if (dg != nullptr)
    CheckHip(hipMemcpy(dg, gate.blocks.data(), gate.blocks.size(),
                       hipMemcpyHostToDevice),
             "gate upload");
  CheckHip(
      hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice),
      "input upload");
  if (qfn_mmq_quantize_q8_1(dx, dq, tokens, cols, nullptr))
    throw std::runtime_error("decode input quantization failed");
  for (const bool gated : {false, true}) {
    if (gated && dg == nullptr)
      continue;
    for (int t = 0; t < tokens; ++t) {
      const auto* qrow = static_cast<const std::uint8_t*>(dq) +
                         t * qfn_mmq_q8_1_bytes(1, cols);
      if (qfn_mmq_q8_0_dense_vec_preq(dw, gated ? dg : nullptr, qrow,
                                      out + t * rows, rows, 1, cols, nullptr))
        throw std::runtime_error("scalar dense projection failed");
    }
    std::vector<float> scalar(tokens * rows), batch(tokens * rows + 4);
    CheckHip(hipMemcpy(scalar.data(), out, scalar.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "scalar output");
    for (int n = 2; n <= (gated ? 8 : tokens); ++n) {
      if (grouped_tokens != 0 && n > 32 && n % 32 != 0)
        continue;
      if (rows == 320 && cols == 10240 && n > 32 && n % 8 != 0)
        continue;
      CheckHip(hipMemset(out, 0xA5, batch.size() * sizeof(float)),
               "decode output guard");
      // End every shape at the allocation boundary. Using a full shared
      // input buffer can hide overreads by a partially populated final wave.
      const auto* input = static_cast<const std::uint8_t*>(dq) +
                          qfn_mmq_q8_1_bytes(tokens - n, cols);
      if (qfn_mmq_q8_0_dense_vec_preq(dw, gated ? dg : nullptr, input, out,
                                      rows, n, cols, nullptr))
        throw std::runtime_error("batched dense projection failed");
      CheckHip(hipMemcpy(batch.data(), out, batch.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "batch output");
      if (std::memcmp(scalar.data() + (tokens - n) * rows, batch.data(),
                      n * rows * sizeof(float)) != 0)
        throw std::runtime_error(
            "Q8 dense grouping differs: M=" + std::to_string(rows) +
            " K=" + std::to_string(cols) + " N=" + std::to_string(n) +
            " gated=" + std::to_string(gated));
      for (std::size_t i = std::size_t(n) * rows; i < batch.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(batch[i]) != 0xA5A5A5A5U)
          throw std::runtime_error("Q8 batch projection overwrote its guard");
      }
    }
  }
  for (void* ptr :
       {dw, dg, static_cast<void*>(dx), dq, static_cast<void*>(out)})
    CheckHip(hipFree(ptr), "decode test free");
}

// Shapes whose decode rows take the load-ahead Q8_0 kernel (K a multiple of
// 2048, 128 to 1,024 rows, 1 to 4 inputs) must give the one-wave kernel's
// bits. Inputs end at the allocation boundary to expose overreads.
void CheckLoadAheadRows(int rows, int cols, std::uint32_t seed) {
  constexpr int kTokens = 4;
  const auto w = MakeWeights(rows, cols, seed, false);
  std::vector<float> x(kTokens * cols);
  for (std::size_t i = 0; i < x.size(); ++i) {
    // Mixed magnitudes, so products span several exponents.
    x[i] = Uniform(&seed, (i / 32) % 7 == 0 ? 40.0F : 2.0F);
  }
  void* dw = nullptr;
  float* dx = nullptr;
  void* dq = nullptr;
  float* out = nullptr;
  float* ref = nullptr;
  const std::size_t out_floats = std::size_t(rows) * kTokens + 64;
  CheckHip(hipMalloc(&dw, w.blocks.size()), "ahead weights");
  CheckHip(hipMalloc(&dx, x.size() * sizeof(float)), "ahead inputs");
  CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(kTokens, cols)), "ahead q8");
  CheckHip(hipMalloc(&out, out_floats * sizeof(float)), "ahead output");
  CheckHip(hipMalloc(&ref, out_floats * sizeof(float)), "ahead reference");
  CheckHip(
      hipMemcpy(dw, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "ahead weights upload");
  CheckHip(
      hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice),
      "ahead input upload");
  if (qfn_mmq_quantize_q8_1(dx, dq, kTokens, cols, nullptr))
    throw std::runtime_error("ahead input quantization failed");
  std::vector<float> got(out_floats), want(out_floats);
  for (int n = 1; n <= kTokens; ++n) {
    const auto* input = static_cast<const std::uint8_t*>(dq) +
                        qfn_mmq_q8_1_bytes(kTokens - n, cols);
    CheckHip(hipMemset(out, 0xA5, out_floats * sizeof(float)), "ahead guard");
    CheckHip(hipMemset(ref, 0xA5, out_floats * sizeof(float)), "ahead guard");
    if (qfn_mmq_q8_0_dense_vec_preq(dw, nullptr, input, out, rows, n, cols,
                                    nullptr) ||
        qfn_mmq_q8_0_dense_vec_one_wave_preq(dw, input, ref, rows, n, cols,
                                             nullptr))
      throw std::runtime_error("ahead projection launch failed");
    CheckHip(hipMemcpy(got.data(), out, out_floats * sizeof(float),
                       hipMemcpyDeviceToHost),
             "ahead output");
    CheckHip(hipMemcpy(want.data(), ref, out_floats * sizeof(float),
                       hipMemcpyDeviceToHost),
             "ahead reference output");
    if (std::memcmp(got.data(), want.data(), out_floats * sizeof(float)) != 0)
      throw std::runtime_error(
          "load-ahead Q8 rows differ: M=" + std::to_string(rows) +
          " K=" + std::to_string(cols) + " N=" + std::to_string(n));
    for (std::size_t i = std::size_t(n) * rows; i < out_floats; ++i) {
      if (std::bit_cast<std::uint32_t>(got[i]) != 0xA5A5A5A5U)
        throw std::runtime_error("load-ahead Q8 rows overwrote their guard");
    }
    // Timing, printed for the record only.
    hipEvent_t e0, e1;
    CheckHip(hipEventCreate(&e0), "event");
    CheckHip(hipEventCreate(&e1), "event");
    float ms_new = 0.0F, ms_old = 0.0F;
    for (int pass = 0; pass < 2; ++pass) {
      for (const bool ahead : {true, false}) {
        CheckHip(hipEventRecord(e0, nullptr), "event record");
        for (int r = 0; r < 50; ++r) {
          if (ahead)
            (void)qfn_mmq_q8_0_dense_vec_preq(dw, nullptr, input, out, rows, n,
                                              cols, nullptr);
          else
            (void)qfn_mmq_q8_0_dense_vec_one_wave_preq(dw, input, ref, rows, n,
                                                       cols, nullptr);
        }
        CheckHip(hipEventRecord(e1, nullptr), "event record");
        CheckHip(hipEventSynchronize(e1), "event sync");
        CheckHip(hipEventElapsedTime(ahead ? &ms_new : &ms_old, e0, e1),
                 "event time");
      }
    }
    std::cout << "load-ahead Q8 M=" << rows << " K=" << cols << " N=" << n
              << " us_ahead=" << ms_new * 20.0F
              << " us_one_wave=" << ms_old * 20.0F << '\n';
    CheckHip(hipEventDestroy(e0), "event");
    CheckHip(hipEventDestroy(e1), "event");
  }
  for (void* ptr : {dw, static_cast<void*>(dx), dq, static_cast<void*>(out),
                    static_cast<void*>(ref)})
    CheckHip(hipFree(ptr), "ahead test free");
}

void CheckMtpOutputHead(float input_scale) {
  constexpr int rows = 65, cols = 2560, blocks = cols / 32;
  auto weights = MakeWeights(rows, cols, 73);
  std::vector<float> input(cols), output(rows + 8, -1234567.0F);
  std::uint32_t seed = 31;
  for (auto& value : input)
    value = Uniform(&seed, 2.0F * input_scale);
  std::vector<std::uint8_t> quantized(qfn_mmq_q8_1_bytes(1, cols));
  void *dw = nullptr, *dq = nullptr;
  float *dx = nullptr, *dy = nullptr;
  CheckHip(hipMalloc(&dw, weights.blocks.size()), "MTP Q8 weights");
  CheckHip(hipMalloc(&dq, quantized.size()), "MTP Q8 input");
  CheckHip(hipMalloc(&dx, input.size() * 4), "MTP input");
  CheckHip(hipMalloc(&dy, output.size() * 4), "MTP output");
  CheckHip(hipMemcpy(dw, weights.blocks.data(), weights.blocks.size(),
                     hipMemcpyHostToDevice),
           "weights");
  CheckHip(hipMemcpy(dx, input.data(), input.size() * 4, hipMemcpyHostToDevice),
           "input");
  CheckHip(
      hipMemcpy(dy, output.data(), output.size() * 4, hipMemcpyHostToDevice),
      "guards");
  if (qfn_mmq_quantize_q8_1(dx, dq, 1, cols, nullptr))
    throw std::runtime_error("MTP input quantization failed");
  hipStream_t stream;
  hipGraph_t graph;
  hipGraphExec_t replay;
  CheckHip(hipStreamCreate(&stream), "MTP stream");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "MTP capture");
  if (qfn_mmq_q8_0_dense_vec_preq(dw, nullptr, dq, dy + 4, rows, 1, cols,
                                  stream))
    throw std::runtime_error("MTP Q8 head launch failed");
  CheckHip(hipStreamEndCapture(stream, &graph), "MTP capture end");
  CheckHip(hipGraphInstantiate(&replay, graph, nullptr, nullptr, 0),
           "MTP graph");
  std::vector<float> first;
  for (unsigned repetition = 0; repetition < 2; ++repetition) {
    CheckHip(hipGraphLaunch(replay, stream), "MTP replay");
    CheckHip(hipStreamSynchronize(stream), "MTP wait");
    CheckHip(
        hipMemcpy(output.data(), dy, output.size() * 4, hipMemcpyDeviceToHost),
        "MTP output");
    if (repetition == 0)
      first = output;
    else if (output != first)
      throw std::runtime_error("MTP Q8 replay changed");
  }
  CheckHip(
      hipMemcpy(quantized.data(), dq, quantized.size(), hipMemcpyDeviceToHost),
      "MTP quantized input");
  for (int i = 0; i < rows + 8; ++i)
    if ((i < 4 || i >= rows + 4) && output[i] != -1234567.0F)
      throw std::runtime_error("MTP Q8 output guard changed");
  for (int row = 0; row < rows; ++row) {
    double expected = 0;
    for (int b = 0; b < blocks; ++b) {
      const auto* w = weights.blocks.data() + (row * blocks + b) * 34;
      const auto* x = quantized.data() + b * 36;
      __half wd, xd;
      std::memcpy(&wd, w, 2);
      std::memcpy(&xd, x, 2);
      int dot = 0;
      for (int i = 0; i < 32; ++i)
        dot += static_cast<std::int8_t>(w[2 + i]) *
               static_cast<std::int8_t>(x[4 + i]);
      expected += double(__half2float(wd)) * __half2float(xd) * dot;
    }
    if (!std::isfinite(output[row + 4]) ||
        std::abs(output[row + 4] - expected) > 0.001 * input_scale)
      throw std::runtime_error("MTP Q8 projection differs from F64 dot oracle");
  }
  CheckHip(hipGraphExecDestroy(replay), "MTP graph free");
  CheckHip(hipGraphDestroy(graph), "MTP source graph free");
  CheckHip(hipStreamDestroy(stream), "MTP stream free");
  for (void* p : {dw, dq, static_cast<void*>(dx), static_cast<void*>(dy)})
    CheckHip(hipFree(p), "MTP free");
}

template<bool Wide = true>
void CheckPack33() {
  constexpr int E = Wide ? 512 : 256, W = Wide ? 640 : 512;
  std::uint32_t seed = 4103;
  for (const int used : {6, 7, Wide ? 10 : 8})
    for (int m = 1; m <= 8; ++m)
      for (int p = 0; p < 6; ++p) {
        std::vector<float> logits((E + 1) * m), values(W * m);
        for (auto& v : logits)
          v = p == 0   ? 0.f
              : p == 1 ? Uniform(&seed, 5.f)
                       : float(NextRandom(&seed) % 4);
        if (p >= 3) {
          for (int t = 0; t < m; ++t) {
            auto* row = logits.data() + t * (E + 1);
            for (int e = 0; e < E; ++e) {
              if (p == 3)
                row[e] = (e >= E - 16 ? 7.f : -7.f);
              if (p == 4)
                row[e] = (e + 1) % 16 <= 1 ? 1.f : -2.f;
              if (p == 5)
                row[e] = e == E - 1 ? 100.f : -100.f;
            }
            row[E] = 500.f;  // shared gate is never a routed expert
          }
        }
        for (auto& v : values)
          v = p ? Uniform(&seed, 2.f) : 0.f;
        const auto n = qfn_mmq_q8_1_bytes(m, W);
        float *x, *l;
        CheckHip(hipMalloc(&x, 4 * values.size()), "alloc x");
        CheckHip(hipMalloc(&l, 4 * logits.size()), "alloc l");
        CheckHip(hipMemcpy(x, values.data(), 4 * values.size(),
                           hipMemcpyHostToDevice),
                 "values");
        CheckHip(hipMemcpy(l, logits.data(), 4 * logits.size(),
                           hipMemcpyHostToDevice),
                 "logits");
        const auto stride = used * m * 4 + 64;
        std::vector<unsigned char> result[2], every;
        // With a floor the lighter experts lose their weight and their number;
        // the first one stays whatever it weighs.
        // `keep` does the same to every slot behind the heaviest ones.
        struct Cut {
          float floor;
          std::uint32_t keep;
          float tail;
        };
        const auto last = static_cast<std::uint32_t>(used);
        for (const auto [floor, keep, tail] :
             {Cut{0.0F, 32, 0.0F}, Cut{0.12F, 32, 0.0F}, Cut{0.9F, 32, 0.0F},
              Cut{0.0F, last - 2, 0.0F}, Cut{0.12F, last - 1, 0.0F},
              Cut{0.0F, 1, 0.0F}, Cut{0.0F, 32, 0.05F}, Cut{0.0F, 32, 0.25F},
              Cut{0.12F, last - 1, 0.25F}}) {
          for (int mode = 0; mode <= 1; ++mode) {
            auto& host = result[mode];
            host.resize(n + 64 + 2 * stride);
            unsigned char* y;
            CheckHip(hipMalloc(&y, host.size()), "alloc results");
            CheckHip(hipMemset(y, 0xa5, host.size()), "guards");
            auto* ids = reinterpret_cast<std::int32_t*>(y + n + 64);
            auto* w = reinterpret_cast<float*>(y + n + 64 + stride);
            int k = p == 1 ? 7 : (p == 3 ? 32 : 10);
            if (k < used)
              k = used;  // the selection depth is never below the routed count
            if (!mode) {
              q::RouterTopK(l, E + 1, ids, w, m, E, used, k, nullptr, floor,
                            true, keep, tail);
              if (qfn_mmq_quantize_q8_1(x, y, m, W, nullptr))
                throw std::runtime_error("PACK33 reference");
            } else {
              (Wide ? q::RouterPack33 : q::RouterPack20)(
                  l, ids, w, m, used, k, x, y, n / m / 36 * 32, nullptr, floor,
                  true, keep, tail);
            }
            CheckHip(hipGetLastError(), "PACK33 launch");
            CheckHip(
                hipMemcpy(host.data(), y, host.size(), hipMemcpyDeviceToHost),
                "download");
            CheckHip(hipFree(y), "free results");
          }
          if (result[0] != result[1])
            throw std::runtime_error("PACK33 mismatch");
          if (floor == 0.0F && keep == 32 && tail == 0.0F)
            every = result[0];
          for (int i = 0; i < used * m; ++i) {
            std::int32_t id[2];
            float share[2];
            for (int j = 0; j < 2; ++j) {
              const auto& from = j ? every : result[0];
              std::memcpy(&id[j], from.data() + n + 64 + 4 * i, 4);
              std::memcpy(&share[j], from.data() + n + 64 + stride + 4 * i, 4);
            }
            const int t = i / used;
            const int slot = i % used;
            std::uint32_t stay = static_cast<std::uint32_t>(used);
            float rest = 0.0F;
            if (tail > 0.0F) {
              while (stay > 1) {
                float w = 0.0F;
                std::memcpy(&w,
                            every.data() + n + 64 + stride +
                                4 * (t * used + (stay - 1)),
                            4);
                if (!(rest + w <= tail))
                  break;
                rest += w;
                --stay;
              }
            }
            const bool kept =
                slot == 0 ||
                (share[1] >= floor && static_cast<std::uint32_t>(slot) < keep &&
                 static_cast<std::uint32_t>(slot) < stay);
            if (kept ? id[0] != id[1] || share[0] != share[1]
                     : id[0] != SUPERROC_FP4_NO_EXPERT || share[0] != 0.0F)
              throw std::runtime_error(
                  "the floor kept or dropped the wrong one");
          }
        }
        CheckHip(hipFree(x), "free x");
        CheckHip(hipFree(l), "free l");
        std::printf("PACK%d exact used=%d m=%d pattern=%d\n", Wide ? 33 : 20,
                    used, m, p);
      }
}

// Two fresh processes, one per switch state, write raw outputs for
// byte comparison. Deterministic Q8_0 blocks with finite half scales.
template<bool up = false>
void CheckHc31(bool test50 = false) {
  constexpr int m = up ? 10240 : 320, k = up ? 320 : 10240, nt = 8,
                matrices = 97;
  constexpr size_t bytes = size_t(m) * (k / 32) * 34;
  std::vector<std::uint8_t> w(bytes);
  std::uint32_t seed = 0x121431;
  for (size_t i = 0; i < w.size(); i += 34) {
    w[i] = NextRandom(&seed) & 255;
    w[i + 1] = 0x21 + (NextRandom(&seed) % 20);
    for (int j = 2; j < 34; j++)
      w[i + j] = NextRandom(&seed) >> 24;
  }
  std::vector<float> x(nt * k);
  for (auto& v : x)
    v = Uniform(&seed, 2.0F);
  std::uint8_t* dw = nullptr;
  void* dq = nullptr;
  float *dx = nullptr, *dy = nullptr;
  hipStream_t s;
  hipEvent_t a, b;
  CheckHip(hipStreamCreate(&s), "stream");
  CheckHip(hipEventCreate(&a), "a");
  CheckHip(hipEventCreate(&b), "b");
  CheckHip(hipMalloc(&dw, bytes * matrices), "weights");
  CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(nt, k)), "q");
  CheckHip(hipMalloc(&dx, x.size() * sizeof(float)), "x");
  CheckHip(hipMalloc(&dy, (nt * m + 8) * matrices * sizeof(float)), "y");
  const char* flag = std::getenv("SUPERROC_FN_FUSE50");
  const bool fuse50 = test50 && flag && std::strcmp(flag, "1") == 0;
  unsigned* arrivals = nullptr;
  unsigned expected = 0xfffffff8u;
  std::uint8_t* low = nullptr;
  constexpr size_t qrow = 16 * 36;
  if (test50) {
    if (up || hc48::Mode() != 0 || qfn_mmq_q8_1_bytes(1, 320) != qrow)
      throw std::runtime_error("FUSE50 requires original Q8 mixer");
    CheckHip(hipMalloc(&low, matrices * (nt * qrow + 32)), "low q8");
    CheckHip(hipMalloc(&arrivals, 10 * sizeof(unsigned)), "arrivals");
    std::vector<unsigned> init(10, expected);
    CheckHip(hipMemcpy(arrivals, init.data(), 10 * sizeof(unsigned),
                       hipMemcpyHostToDevice),
             "init");
  }
  static_assert(bytes == hc48::kBytes);
  const bool packed48 = (hc48::Mode() & (up ? 2 : 1)) != 0;
  std::vector<std::uint8_t> packed(packed48 ? bytes : 0);
  for (int j = 0; j < matrices; ++j) {
    w[2 + j] = std::uint8_t(j + 1);
    if (test50)
      for (size_t b = 0; b < bytes; b += 34 * 320)
        w[b + 2] = std::uint8_t(j + 1);
    if (packed48)
      hc48::Pack(packed.data(), w.data());
    CheckHip(hipMemcpy(dw + j * bytes, packed48 ? packed.data() : w.data(),
                       bytes, hipMemcpyHostToDevice),
             "W");
  }
  CheckHip(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice), "X");
  if (qfn_mmq_quantize_q8_1(dx, dq, nt, k, s))
    throw std::runtime_error("quant");
  CheckHip(hipStreamSynchronize(s), "pre");
  auto* f =
      std::fopen(test50 ? "fuse50.bin" : (up ? "up33.bin" : "hc31.bin"), "wx");
  if (!f)
    throw std::runtime_error("file");
  for (int n = 1; n <= nt; ++n) {
    auto run = [&](int i) {
      auto* z = test50 ? low + i * (n * qrow + 32) + 16 : nullptr;
      auto* dst = dy + i * (n * m + 8) + 4;
      if (fuse50) {
        if (qfn_mmq_hc50_preq(dw + i * bytes, dq, dst, z, arrivals, n, s))
          throw std::runtime_error("fused projection");
        return;
      }
      if (packed48 ? qfn_mmq_hc48_preq(dw + i * bytes, dq,
                                       dy + i * (n * m + 8) + 4, m, n, k, s)
                   : qfn_mmq_q8_0_dense_vec_preq(dw + i * bytes, nullptr, dq,
                                                 dy + i * (n * m + 8) + 4, m, n,
                                                 k, s))
        throw std::runtime_error("projection");
      if (test50 && !q::SiluScaleQ8_1(dst, 0.25f, n, 320, 512, z, s))
        throw std::runtime_error("reference silu");
    };
    run(0);
    CheckHip(hipStreamSynchronize(s), "warm");
    std::vector<std::uint32_t> y((n * m + 8) * matrices);
    CheckHip(hipMemset(dy, 0xa5, y.size() * 4), "redzones");
    std::vector<std::uint8_t> codes(test50 ? matrices * (n * qrow + 32) : 0);
    if (test50)
      CheckHip(hipMemset(low, 0xa5, codes.size()), "q8 guards");
    hipGraph_t g;
    hipGraphExec_t exec;
    CheckHip(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal), "capture");
    for (int j = 0; j < matrices; ++j)
      run(j);
    CheckHip(hipStreamEndCapture(s, &g), "graph");
    if (test50) {
      size_t nodes = 0;
      CheckHip(hipGraphGetNodes(g, nullptr, &nodes), "count nodes");
      if (nodes != size_t(matrices) * (fuse50 ? 1 : 2))
        throw std::runtime_error("FUSE50 launch count");
      std::printf("FUSE50 graph n=%d nodes=%zu\n", n, nodes);
    }
    CheckHip(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate");
    for (int j = 0; j < 3; ++j)
      CheckHip(hipGraphLaunch(exec, s), "warmup");
    float samples[5];
    for (auto& ms : samples) {
      CheckHip(hipEventRecord(a, s), "start");
      for (int j = 0; j < 12; ++j)
        CheckHip(hipGraphLaunch(exec, s), "replay");
      CheckHip(hipEventRecord(b, s), "end");
      CheckHip(hipEventSynchronize(b), "sync");
      CheckHip(hipEventElapsedTime(&ms, a, b), "ms");
      ms /= 12;
    }
    std::sort(samples, samples + 5);
    CheckHip(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost),
             "result");
    for (int j = 0; j < matrices; ++j) {
      auto* z = y.data() + j * (n * m + 8);
      for (int l = 0; l < 4; l++)
        if (z[l] != 0xa5a5a5a5u || z[n * m + 4 + l] != 0xa5a5a5a5u)
          throw std::runtime_error("hc guard");
      for (int l = 4; l < n * m + 4; l++)
        if (z[l] == 0xa5a5a5a5u || (z[l] & 0x7f800000u) == 0x7f800000u)
          throw std::runtime_error("hc invalid");
    }
    if (std::fwrite(y.data(), 4, y.size(), f) != y.size())
      throw std::runtime_error("write");
    if (test50) {
      CheckHip(
          hipMemcpy(codes.data(), low, codes.size(), hipMemcpyDeviceToHost),
          "q8 result");
      for (int j = 0; j < matrices; ++j) {
        const auto* start = codes.data() + j * (n * qrow + 32);
        for (size_t l = 0; l < 16; l++)
          if (start[l] != 0xa5 || start[n * qrow + 16 + l] != 0xa5)
            throw std::runtime_error("FUSE50 q8 guard");
        for (int t = 0; t < n; t++)
          for (size_t l = 10 * 36; l < qrow; l++)
            if (start[16 + t * qrow + l] != 0xa5)
              throw std::runtime_error("FUSE50 q8 padding");
      }
      for (int replay = 0; replay < 2; ++replay) {
        CheckHip(hipMemsetAsync(dy, 0xa5, y.size() * 4, s), "reset f32");
        CheckHip(hipMemsetAsync(low, 0xa5, codes.size(), s), "reset q8");
        CheckHip(hipGraphLaunch(exec, s), "replay after reset");
        CheckHip(hipStreamSynchronize(s), "replay sync");
        auto yy = y;
        auto cc = codes;
        CheckHip(hipMemcpy(yy.data(), dy, yy.size() * 4, hipMemcpyDeviceToHost),
                 "repeat f32");
        CheckHip(hipMemcpy(cc.data(), low, cc.size(), hipMemcpyDeviceToHost),
                 "repeat q8");
        if (yy != y || cc != codes)
          throw std::runtime_error("FUSE50 replay drift");
      }
      if (fuse50)
        expected += 8u * (1u + matrices * (3u + 5u * 12u + 2u));
      unsigned actual[10];
      CheckHip(
          hipMemcpy(actual, arrivals, sizeof(actual), hipMemcpyDeviceToHost),
          "arrivals");
      for (auto v : actual)
        if (v != expected)
          throw std::runtime_error("FUSE50 counter");
      if (std::fwrite(codes.data(), 1, codes.size(), f) != codes.size())
        throw std::runtime_error("write q8");
    }
    std::printf("%s n=%d median_ms=%.6f low=%.6f high=%.6f\n",
                test50 ? "FUSE50" : (up ? "UP33" : "HC31"), n, samples[2],
                samples[0], samples[4]);
    CheckHip(hipGraphExecDestroy(exec), "release");
    CheckHip(hipGraphDestroy(g), "release graph");
  }
  if (std::fclose(f))
    throw std::runtime_error("close");
  if (test50) {
    CheckHip(hipFree(low), "free low");
    CheckHip(hipFree(arrivals), "free arrivals");
  }
  CheckHip(hipFree(dw), "W");
  CheckHip(hipFree(dx), "X");
  CheckHip(hipFree(dy), "Y");
  CheckHip(hipFree(dq), "Q");
  CheckHip(hipEventDestroy(a), "a");
  CheckHip(hipEventDestroy(b), "b");
  CheckHip(hipStreamDestroy(s), "stream");
}

template<bool wide = false>
void CheckFuse55() {
  const char* mode = std::getenv("SUPERROC_FN_FUSE55");
  const bool fused = !wide && mode && std::strcmp(mode, "1") == 0;
  constexpr int m = 97, k = 320, width = 10240, h = 2560, nt = wide ? 8 : 3;
  constexpr int first = wide ? 4 : 1;
  const bool pack56 = hc56::Use(first);
  const bool retain_raw = pack56 && !hc56::Use(nt);
  static_assert(size_t(width) * 10 * 34 == hc48::kBytes);
  constexpr size_t bytes = width * 10 * 34, iw = 4 * width;
  std::uint32_t seed = 0x551214;
  hipStream_t s;
  hipEvent_t a, b;
  CheckHip(hipStreamCreate(&s), "stream");
  CheckHip(hipEventCreate(&a), "start");
  CheckHip(hipEventCreate(&b), "end");
  std::vector<void*> allocs;
  auto allocate = [&](size_t size) {
    void* z = nullptr;
    CheckHip(hipMalloc(&z, size), "FUSE55 allocate");
    allocs.push_back(z);
    return static_cast<std::uint8_t*>(z);
  };
  auto* w = allocate(m * bytes);
  auto* x = reinterpret_cast<float*>(allocate(nt * k * 4));
  auto* lo = allocate(qfn_mmq_q8_1_bytes(nt, k));
  auto* xn = reinterpret_cast<float*>(allocate(m * nt * width * 4));
  auto* inject_w = reinterpret_cast<float*>(allocate(m * iw * 4));
  auto* raw = retain_raw ? allocate(m * bytes) : w;
  std::vector<std::uint8_t> weights(bytes), packed(pack56 ? bytes : 0);
  for (int j = 0; j < m; ++j) {
    for (size_t r = 0; r < bytes; r += 34) {
      weights[r] = NextRandom(&seed) & 255;
      weights[r + 1] = 0x10 + NextRandom(&seed) % 15;
      for (int i = 2; i < 34; ++i)
        weights[r + i] = NextRandom(&seed) >> 24;
    }
    if (retain_raw)
      CheckHip(hipMemcpy(raw + j * bytes, weights.data(), bytes,
                         hipMemcpyHostToDevice),
               "raw");
    if (pack56)
      hc56::Pack(packed.data(), weights.data());
    CheckHip(hipMemcpy(w + j * bytes, pack56 ? packed.data() : weights.data(),
                       bytes, hipMemcpyHostToDevice),
             "weights");
  }
  auto randomize = [&](float* ptr, size_t count, float scale) {
    std::vector<float> v(count);
    for (auto& z : v)
      z = Uniform(&seed, scale);
    CheckHip(hipMemcpy(ptr, v.data(), count * 4, hipMemcpyHostToDevice),
             "activation");
  };
  randomize(x, nt * k, 1.75f);
  randomize(xn, m * nt * width, 2.5f);
  randomize(inject_w, m * iw, 0.25f);
  if (qfn_mmq_quantize_q8_1(x, lo, nt, k, s))
    throw std::runtime_error("FUSE55 low");
  CheckHip(hipStreamSynchronize(s), "FUSE55 low sync");
  FILE* f = std::fopen(wide ? "wide56.bin" : "fuse55.bin", "wx");
  if (!f)
    throw std::runtime_error("FUSE56 open");
  for (int n = first; n <= nt; ++n) {
    const bool packed56 = hc56::Use(n);
    const size_t sizes[6] = {size_t(n * width * 4), size_t(n * h * 4),
                             size_t(n * 40 * 4),    qfn_mmq_q8_1_bytes(n, h),
                             size_t(n * h),         size_t(n * 80 * 4)};
    const char* names[] = {"gate", "mixed", "inject", "q8", "fp4-q", "fp4-d"};
    std::uint8_t* buf[6];
    for (int i = 0; i < 6; ++i) {
      buf[i] = allocate(m * (sizes[i] + 32));
      CheckHip(hipMemset(buf[i], 0xa5, m * (sizes[i] + 32)), "guard");
    }
    auto run = [&](int j, bool debug) {
      auto ptr = [&](int i) { return buf[i] + j * (sizes[i] + 32) + 16; };
      auto* y = reinterpret_cast<float*>(ptr(0));
      auto* mixed = reinterpret_cast<float*>(ptr(1));
      auto* inject = reinterpret_cast<float*>(ptr(2));
      auto* q8 = ptr(3);
      auto* codes = reinterpret_cast<std::int8_t*>(ptr(4));
      auto* scales = reinterpret_cast<float*>(ptr(5));
      const float* v = xn + j * nt * width;
      const float* wt = inject_w + j * iw;
      if (packed56) {
        const auto project = hc59::Mode(n) ? qfn_hc59 : qfn_hc56;
        if (project(w + j * bytes, lo, v, wt, mixed, inject, q8, codes, scales,
                    n, s, debug ? y : nullptr))
          throw std::runtime_error("FUSE56 launch");
      } else if (fused) {
        if (qfn_hc55(w + j * bytes, lo, v, wt, mixed, inject, q8, codes, scales,
                     n, s, debug ? y : nullptr))
          throw std::runtime_error("FUSE55 launch");
      } else {
        if (qfn_mmq_q8_0_dense_vec_preq(raw + j * bytes, nullptr, lo, y, width,
                                        n, k, s))
          throw std::runtime_error("Q8 up");
        q::HcMixEpilogue(v, y, wt, mixed, inject, n, h, 4, s, q8, codes,
                         scales);
      }
    };
    run(0, false);
    CheckHip(hipStreamSynchronize(s), "warm");
    hipGraph_t g;
    hipGraphExec_t exec;
    CheckHip(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal), "capture");
    for (int j = 0; j < m; ++j)
      run(j, false);
    CheckHip(hipStreamEndCapture(s, &g), "graph");
    size_t nodes = 0;
    CheckHip(hipGraphGetNodes(g, nullptr, &nodes), "nodes");
    if (nodes != size_t(m) * ((fused || packed56) ? 1 : 2))
      throw std::runtime_error("FUSE55 graph count");
    CheckHip(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate");
    for (int j = 0; j < 3; ++j)
      CheckHip(hipGraphLaunch(exec, s), "warm");
    float ms[5];
    for (auto& sample : ms) {
      CheckHip(hipEventRecord(a, s), "start");
      for (int j = 0; j < 12; ++j)
        CheckHip(hipGraphLaunch(exec, s), "replay");
      CheckHip(hipEventRecord(b, s), "end");
      CheckHip(hipEventSynchronize(b), "sync");
      CheckHip(hipEventElapsedTime(&sample, a, b), "timer");
      sample /= 12;
    }
    std::sort(ms, ms + 5);
    std::printf("FUSE55 n=%d nodes=%zu median_ms=%.6f low=%.6f high=%.6f\n", n,
                nodes, ms[2], ms[0], ms[4]);
    std::vector<std::uint8_t> timed[6];
    for (int i = 1; i < 6; ++i) {
      timed[i].resize(m * (sizes[i] + 32));
      CheckHip(hipMemcpy(timed[i].data(), buf[i], timed[i].size(),
                         hipMemcpyDeviceToHost),
               "timed");
    }
    // Separate, untimed pass exports all gates for pinpointing a mismatch.
    for (int i = 0; i < 6; i++)
      CheckHip(hipMemsetAsync(buf[i], 0xa5, m * (sizes[i] + 32), s), "reset");
    for (int j = 0; j < m; ++j)
      run(j, true);
    CheckHip(hipStreamSynchronize(s), "debug sync");
    for (int i = 0; i < 6; i++) {
      std::vector<std::uint8_t> v(m * (sizes[i] + 32));
      CheckHip(hipMemcpy(v.data(), buf[i], v.size(), hipMemcpyDeviceToHost),
               "read");
      if (i && timed[i] != v)
        throw std::runtime_error("FUSE55 replay drift");
      for (int j = 0; j < m; j++) {
        const auto* z = v.data() + j * (sizes[i] + 32);
        for (size_t l = 0; l < 16; l++)
          if (z[l] != 0xa5 || z[16 + sizes[i] + l] != 0xa5)
            throw std::runtime_error("FUSE55 guard");
        if (i <= 2 || i == 5)
          for (size_t l = 16; l < 16 + sizes[i]; l += 4) {
            std::uint32_t bits;
            std::memcpy(&bits, z + l, 4);
            if (bits == 0xa5a5a5a5u || (bits & 0x7f800000u) == 0x7f800000u)
              throw std::runtime_error("FUSE55 invalid F32");
          }
      }
      std::printf("FUSE55 n=%d section=%s bytes=%zu\n", n, names[i], v.size());
      if (std::fwrite(v.data(), 1, v.size(), f) != v.size())
        throw std::runtime_error("FUSE55 write");
    }
    CheckHip(hipGraphExecDestroy(exec), "exec");
    CheckHip(hipGraphDestroy(g), "graph");
  }
  if (std::fclose(f))
    throw std::runtime_error("fuse55 close");
  for (void* z : allocs)
    CheckHip(hipFree(z), "free");
  CheckHip(hipEventDestroy(a), "a");
  CheckHip(hipEventDestroy(b), "b");
  CheckHip(hipStreamDestroy(s), "stream");
}

void CheckQ4Mix62() {
  constexpr int m = 80, k = 256, width = 8192, h = 2048, nt = 8, first = 1;
  const bool pack62 = q4mix62::Up(first);
  const bool retain_raw = pack62 && !q4mix62::Up(nt);
  static_assert(size_t(width) * 8 * 34 == q4mix62::kBytes);
  if (qfn_mmq_q8_1_bytes(1, k) != 16 * 36)
    throw std::runtime_error("Q4MIX62 unexpected low row stride");
  constexpr size_t bytes = width * 8 * 34, iw = 4 * width;
  std::uint32_t seed = 0x551214;
  hipStream_t s;
  hipEvent_t a, b;
  CheckHip(hipStreamCreate(&s), "stream");
  CheckHip(hipEventCreate(&a), "start");
  CheckHip(hipEventCreate(&b), "end");
  std::vector<void*> allocs;
  auto allocate = [&](size_t size) {
    void* z = nullptr;
    CheckHip(hipMalloc(&z, size), "Q4MIX62 allocate");
    allocs.push_back(z);
    return static_cast<std::uint8_t*>(z);
  };
  auto* w = allocate(m * bytes);
  auto* x = reinterpret_cast<float*>(allocate(nt * k * 4));
  auto* lo = allocate(qfn_mmq_q8_1_bytes(nt, k));
  auto* xn = reinterpret_cast<float*>(allocate(m * nt * width * 4));
  auto* inject_w = reinterpret_cast<float*>(allocate(m * iw * 4));
  auto* raw = retain_raw ? allocate(m * bytes) : w;
  std::vector<std::uint8_t> weights(bytes), packed(pack62 ? bytes : 0);
  for (int j = 0; j < m; ++j) {
    for (size_t r = 0; r < bytes; r += 34) {
      weights[r] = NextRandom(&seed) & 255;
      weights[r + 1] = 0x10 + NextRandom(&seed) % 15;
      for (int i = 2; i < 34; ++i)
        weights[r + i] = NextRandom(&seed) >> 24;
    }
    if (retain_raw)
      CheckHip(hipMemcpy(raw + j * bytes, weights.data(), bytes,
                         hipMemcpyHostToDevice),
               "raw");
    if (pack62)
      q4mix62::Pack(packed.data(), weights.data());
    CheckHip(hipMemcpy(w + j * bytes, pack62 ? packed.data() : weights.data(),
                       bytes, hipMemcpyHostToDevice),
             "weights");
  }
  auto randomize = [&](float* ptr, size_t count, float scale) {
    std::vector<float> v(count);
    for (auto& z : v)
      z = Uniform(&seed, scale);
    CheckHip(hipMemcpy(ptr, v.data(), count * 4, hipMemcpyHostToDevice),
             "activation");
  };
  randomize(x, nt * k, 1.75f);
  randomize(xn, m * nt * width, 2.5f);
  randomize(inject_w, m * iw, 0.25f);
  if (qfn_mmq_quantize_q8_1(x, lo, nt, k, s))
    throw std::runtime_error("Q4MIX62 low");
  CheckHip(hipStreamSynchronize(s), "Q4MIX62 low sync");
  FILE* f = std::fopen("q4mix62.bin", "wx");
  if (!f)
    throw std::runtime_error("Q4MIX62 open");
  for (int n = first; n <= nt; ++n) {
    const bool packed62 = q4mix62::Up(n);
    const size_t sizes[6] = {size_t(n * width * 4), size_t(n * h * 4),
                             size_t(n * 32 * 4),    qfn_mmq_q8_1_bytes(n, h),
                             size_t(n * h),         size_t(n * 64 * 4)};
    const char* names[] = {"gate", "mixed", "inject", "q8", "fp4-q", "fp4-d"};
    std::uint8_t* buf[6];
    for (int i = 0; i < 6; ++i) {
      buf[i] = allocate(m * (sizes[i] + 32));
      CheckHip(hipMemset(buf[i], 0xa5, m * (sizes[i] + 32)), "guard");
    }
    auto run = [&](int j, bool debug) {
      auto ptr = [&](int i) { return buf[i] + j * (sizes[i] + 32) + 16; };
      auto* y = reinterpret_cast<float*>(ptr(0));
      auto* mixed = reinterpret_cast<float*>(ptr(1));
      auto* inject = reinterpret_cast<float*>(ptr(2));
      auto* q8 = ptr(3);
      auto* codes = reinterpret_cast<std::int8_t*>(ptr(4));
      auto* scales = reinterpret_cast<float*>(ptr(5));
      const float* v = xn + j * nt * width;
      const float* wt = inject_w + j * iw;
      if (packed62) {
        const auto project = qfn_q4mix62;
        if (project(w + j * bytes, lo, v, wt, mixed, inject, q8, codes, scales,
                    n, s, debug ? y : nullptr))
          throw std::runtime_error("Q4MIX62 launch");
      } else {
        if (qfn_mmq_q8_0_dense_vec_preq(raw + j * bytes, nullptr, lo, y, width,
                                        n, k, s))
          throw std::runtime_error("Q8 up");
        q::HcMixEpilogue(v, y, wt, mixed, inject, n, h, 4, s, q8, codes,
                         scales);
      }
    };
    run(0, false);
    CheckHip(hipStreamSynchronize(s), "warm");
    hipGraph_t g;
    hipGraphExec_t exec;
    CheckHip(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal), "capture");
    for (int j = 0; j < m; ++j)
      run(j, false);
    CheckHip(hipStreamEndCapture(s, &g), "graph");
    size_t nodes = 0;
    CheckHip(hipGraphGetNodes(g, nullptr, &nodes), "nodes");
    if (nodes != size_t(m) * ((packed62) ? 1 : 2))
      throw std::runtime_error("Q4MIX62 graph count");
    CheckHip(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate");
    for (int j = 0; j < 3; ++j)
      CheckHip(hipGraphLaunch(exec, s), "warm");
    float ms[5];
    for (auto& sample : ms) {
      CheckHip(hipEventRecord(a, s), "start");
      for (int j = 0; j < 12; ++j)
        CheckHip(hipGraphLaunch(exec, s), "replay");
      CheckHip(hipEventRecord(b, s), "end");
      CheckHip(hipEventSynchronize(b), "sync");
      CheckHip(hipEventElapsedTime(&sample, a, b), "timer");
      sample /= 12;
    }
    std::sort(ms, ms + 5);
    std::printf("Q4MIX62 n=%d nodes=%zu median_ms=%.6f low=%.6f high=%.6f\n", n,
                nodes, ms[2], ms[0], ms[4]);
    std::vector<std::uint8_t> timed[6];
    for (int i = 1; i < 6; ++i) {
      timed[i].resize(m * (sizes[i] + 32));
      CheckHip(hipMemcpy(timed[i].data(), buf[i], timed[i].size(),
                         hipMemcpyDeviceToHost),
               "timed");
    }
    // Separate, untimed pass exports all gates for pinpointing a mismatch.
    for (int i = 0; i < 6; i++)
      CheckHip(hipMemsetAsync(buf[i], 0xa5, m * (sizes[i] + 32), s), "reset");
    for (int j = 0; j < m; ++j)
      run(j, true);
    CheckHip(hipStreamSynchronize(s), "debug sync");
    for (int i = 0; i < 6; i++) {
      std::vector<std::uint8_t> v(m * (sizes[i] + 32));
      CheckHip(hipMemcpy(v.data(), buf[i], v.size(), hipMemcpyDeviceToHost),
               "read");
      if (i && timed[i] != v)
        throw std::runtime_error("Q4MIX62 replay drift");
      for (int j = 0; j < m; j++) {
        const auto* z = v.data() + j * (sizes[i] + 32);
        for (size_t l = 0; l < 16; l++)
          if (z[l] != 0xa5 || z[16 + sizes[i] + l] != 0xa5)
            throw std::runtime_error("Q4MIX62 guard");
        if (i <= 2 || i == 5)
          for (size_t l = 16; l < 16 + sizes[i]; l += 4) {
            std::uint32_t bits;
            std::memcpy(&bits, z + l, 4);
            if (bits == 0xa5a5a5a5u || (bits & 0x7f800000u) == 0x7f800000u)
              throw std::runtime_error("Q4MIX62 invalid F32");
          }
      }
      std::printf("Q4MIX62 n=%d section=%s bytes=%zu\n", n, names[i], v.size());
      if (std::fwrite(v.data(), 1, v.size(), f) != v.size())
        throw std::runtime_error("Q4MIX62 write");
    }
    CheckHip(hipGraphExecDestroy(exec), "exec");
    CheckHip(hipGraphDestroy(g), "graph");
  }
  if (std::fclose(f))
    throw std::runtime_error("fuse55 close");
  for (void* z : allocs)
    CheckHip(hipFree(z), "free");
  CheckHip(hipEventDestroy(a), "a");
  CheckHip(hipEventDestroy(b), "b");
  CheckHip(hipStreamDestroy(s), "stream");
}

template<int k = 2560>
void CheckHead30() {
  constexpr int rows = 248320, maxn = 8;
  constexpr std::size_t block = 210,
                        bytes = std::size_t(rows) * (k / 256) * block;
  std::vector<std::uint8_t> w(bytes);
  std::uint32_t seed = 0x6B30u;
  for (std::size_t i = 0; i < bytes; i += block) {
    for (std::size_t j = 0; j < 208; j += 4) {
      const auto word = NextRandom(&seed);
      std::memcpy(w.data() + i + j, &word, sizeof(word));
    }
    w[i + 208] = static_cast<std::uint8_t>(NextRandom(&seed));
    w[i + 209] = static_cast<std::uint8_t>(0x24 + NextRandom(&seed) % 20);
  }
  std::vector<float> x(maxn * k);
  for (auto& v : x)
    v = Uniform(&seed, 2.0F);
  void* dw = nullptr;
  void* dq = nullptr;
  float* dx = nullptr;
  float* dy = nullptr;
  CheckHip(hipMalloc(&dw, bytes), "head30 weights");
  CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(maxn, k)), "head30 quantized");
  CheckHip(hipMalloc(&dx, x.size() * sizeof(float)), "head30 inputs");
  CheckHip(hipMalloc(&dy, (maxn * rows + 8) * sizeof(float)), "head30 logits");
  CheckHip(hipMemcpy(dw, w.data(), bytes, hipMemcpyHostToDevice), "head30 W");
  CheckHip(
      hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice),
      "head30 X");
  if (qfn_mmq_quantize_q8_1(dx, dq, maxn, k, nullptr))
    throw std::runtime_error("head30 quantization");
  auto* file = std::fopen("head30.bin", "wx");
  if (!file)
    throw std::runtime_error("head30 output file");
  const auto stride = qfn_mmq_q8_1_bytes(1, k);
  for (int n = 1; n <= maxn; ++n) {
    std::vector<std::uint32_t> y(n * rows + 8);
    CheckHip(hipMemset(dy, 0xA5, y.size() * sizeof(float)), "head30 guard");
    const auto* q = static_cast<const std::uint8_t*>(dq) + (maxn - n) * stride;
    if (qfn_mmq_q6_K_dense_vec_preq(dw, q, dy + 4, rows, n, k, nullptr))
      throw std::runtime_error("head30 projection");
    if constexpr (k == 2048) {
      hipEvent_t start, stop;
      CheckHip(hipEventCreate(&start), "start");
      CheckHip(hipEventCreate(&stop), "stop");
      float samples[7]{};
      for (auto& ms : samples) {
        CheckHip(hipEventRecord(start, nullptr), "start");
        for (int r = 0; r < 7; ++r)
          if (qfn_mmq_q6_K_dense_vec_preq(dw, q, dy + 4, rows, n, k, nullptr))
            throw std::runtime_error("head68 projection");
        CheckHip(hipEventRecord(stop, nullptr), "stop");
        CheckHip(hipEventSynchronize(stop), "sync");
        CheckHip(hipEventElapsedTime(&ms, start, stop), "elapsed");
      }
      std::sort(samples, samples + 7);
      std::printf("HEAD68 n=%d ms=%.5f\n", n, samples[3] / 7.0);
      CheckHip(hipEventDestroy(start), "start");
      CheckHip(hipEventDestroy(stop), "stop");
    }
    CheckHip(hipMemcpy(y.data(), dy, y.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "head30 download");
    for (int i = 0; i < 4; ++i) {
      if (y[i] != 0xA5A5A5A5u || y[n * rows + 4 + i] != 0xA5A5A5A5u)
        throw std::runtime_error("head30 output guard changed");
    }
    if (std::fwrite(y.data() + 4, sizeof(float), n * rows, file) !=
        std::size_t(n * rows))
      throw std::runtime_error("head30 write");
    std::cout << "HEAD30 guards passed n=" << n << '\n';
  }
  if (std::fclose(file))
    throw std::runtime_error("head30 close");
  CheckHip(hipFree(dw), "head30 W free");
  CheckHip(hipFree(dx), "head30 X free");
  CheckHip(hipFree(dq), "head30 quantized free");
  CheckHip(hipFree(dy), "head30 logits free");
}

}  // namespace

#include "src/core/rocm_fp4/fn_dense47.hpp"
#include "src/core/rocm_fp4/q4_dense69.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"

static void CheckQ4Dense69() {
  namespace pack = superroc::core::q4dense69;
  constexpr int a = 8192, b = 4096, c = 64, k = 2048, guard = 32;
  constexpr int capacity = 8 * (a + b + c) + 4 * guard;
  constexpr int banks = 6;
  constexpr int dual = SUPERROC_FP4_Q4_0_ROCMFP4;
  constexpr int fast = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  std::uint32_t seed = 0x695065u;
  struct Storage {
    std::vector<void*> ptrs;
    ~Storage() {
      for (void* p : ptrs)
        (void)hipFree(p);
    }
  } storage;
  auto upload = [&]<class T>(const std::vector<T>& host) {
    T* p = nullptr;
    const auto size = host.size() * sizeof(T);
    CheckHip(hipMalloc(&p, size), "DENSE69 allocate");
    storage.ptrs.push_back(p);
    CheckHip(hipMemcpy(p, host.data(), size, hipMemcpyHostToDevice),
             "DENSE69 copy");
    return p;
  };
  std::vector<std::uint8_t> raw(pack::kBytes), enc(raw.size());
  std::vector<std::uint8_t> out(pack::kOutBytes), outenc(out.size());
  std::vector<std::int8_t> quants(8 * 4096);
  std::vector<float> scales(8 * 128), input(8 * k);
  std::vector<__half> ab(c * k);
  std::vector<float> ref(banks * capacity), got(ref.size());
  std::uint8_t *dw[banks], *dp[banks], *dwo[banks], *dpo[banks];
  for (int i = 0; i < banks; ++i) {
    for (std::size_t j = 0; j < raw.size(); ++j) {
      const auto r = NextRandom(&seed);
      raw[j] = j % 18 >= 16 ? 10 + r % 94 : r & 255;
    }
    for (std::size_t j = 0; j < out.size(); ++j) {
      const auto r = NextRandom(&seed);
      out[j] = j % 17 == 16 ? 10 + r % 94 : r & 255;
    }
    pack::Pack(enc.data(), raw.data(), raw.data() + a * 1152);
    superroc::core::attn48::Pack(outenc.data(), out.data(), 2048 * 128, false);
    dw[i] = upload(raw);
    dp[i] = upload(enc);
    dwo[i] = upload(out);
    dpo[i] = upload(outenc);
  }
  for (auto& v : quants)
    v = static_cast<int>(NextRandom(&seed) % 255) - 127;
  for (auto& v : scales)
    v = (1 + NextRandom(&seed) % 255) / 8192.f;
  for (auto& v : input)
    v = Uniform(&seed, 1.7345f);
  for (auto& v : ab)
    v = __float2half(Uniform(&seed, 0.042f));
  auto* dq = upload(quants);
  auto* dd = upload(scales);
  auto* dh = upload(ab);
  auto* dx = upload(input);
  auto* dr = upload(ref);
  auto* dy = upload(got);
  hipStream_t st{};
  hipEvent_t e0, e1;
  CheckHip(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream");
  CheckHip(hipEventCreate(&e0), "start");
  CheckHip(hipEventCreate(&e1), "end");
  for (int m : {0, 9}) {
    if (superroc_fp4_q4_dense69(dp[0], dq, dd, dy, dy + a, dh, dx, dy + a + b,
                                m, st) != SUPERROC_FP4_ERR_ARG ||
        superroc_fp4_q4_out69(dpo[0], dq, dd, dy, m, st) !=
            SUPERROC_FP4_ERR_ARG)
      throw std::runtime_error("DENSE69 invalid width accepted");
  }
  // The packed walk loads the input 16 bytes at a time.
  if (superroc_fp4_q4_dense69(dp[0], dq + 8, dd, dy, dy + a, dh, dx, dy + a + b,
                              1, st) != SUPERROC_FP4_ERR_ARG)
    throw std::runtime_error("DENSE69 input off its 16 byte grid accepted");
  for (int m = 1; m <= 8; ++m) {
    const int z = 2 * guard + a * m, h = z + guard + b * m;
    for (int output = 0; output < 2; ++output) {
      const int size = output ? m * k + 2 * guard : h + m * c + guard;
      const auto bytes = banks * size * sizeof(float);
      auto run = [&](bool packed) {
        for (int i = 0; i < banks; ++i) {
          float* y = (packed ? dy : dr) + i * size;
          int rc = 0;
          if (output) {
            rc = packed
                     ? superroc_fp4_q4_out69(dpo[i], dq, dd, y + guard, m, st)
                     : superroc_fp4_gemv_q8_m(fast, dwo[i], dq, dd, y + guard,
                                              4096, k, m, st);
          } else if (packed) {
            rc = superroc_fp4_q4_dense69(dp[i], dq, dd, y + guard, y + z, dh,
                                         dx, y + h, m, st);
          } else {
            rc = superroc_fp4_gemv_q8_m(dual, dw[i], dq, dd, y + guard, k, a, m,
                                        st);
            rc |= superroc_fp4_gemv_q8_m(dual, dw[i] + a * 1152, dq, dd, y + z,
                                         k, b, m, st);
            q::SmallGemm(dh, q::WeightType::kF16, dx, y + h, m, c, k, st);
          }
          if (rc)
            throw std::runtime_error("DENSE69 launch");
        }
      };
      auto check = [&]() {
        CheckHip(hipStreamSynchronize(st), "DENSE69 sync");
        CheckHip(hipMemcpy(ref.data(), dr, bytes, hipMemcpyDeviceToHost),
                 "oracle");
        CheckHip(hipMemcpy(got.data(), dy, bytes, hipMemcpyDeviceToHost),
                 "output");
        for (int i = 0; i < banks * size; ++i) {
          const int j = i % size;
          const bool value = output ? j >= guard && j < guard + m * k
                                    : (j >= guard && j < guard + m * a) ||
                                          (j >= z && j < z + m * b) ||
                                          (j >= h && j < h + m * c);
          std::uint32_t bits;
          std::memcpy(&bits, &ref[i], 4);
          if ((value ? !std::isfinite(ref[i]) : bits != 0xffffffffu) ||
              std::memcmp(&ref[i], &got[i], 4)) {
            std::fprintf(stderr,
                         "DENSE69 FAIL output=%d m=%d i=%d ref=%a got=%a\n",
                         output, m, i, ref[i], got[i]);
            throw std::runtime_error("DENSE69 bit mismatch");
          }
        }
      };
      CheckHip(hipMemsetAsync(dr, 0xff, bytes, st), "clear oracle");
      CheckHip(hipMemsetAsync(dy, 0xff, bytes, st), "clear output");
      run(false);
      run(true);
      check();
      float med[2];
      for (int packed = 0; packed < 2; ++packed) {
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        CheckHip(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal),
                 "capture");
        run(packed);
        CheckHip(hipStreamEndCapture(st, &graph), "end capture");
        std::size_t nodes = 0;
        CheckHip(hipGraphGetNodes(graph, nullptr, &nodes), "nodes");
        if (nodes !=
            static_cast<std::size_t>(banks * (output || packed ? 1 : 3)))
          throw std::runtime_error("DENSE69 graph count");
        CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                 "instantiate");
        CheckHip(hipMemsetAsync(packed ? dy : dr, 0xff, bytes, st),
                 "clear replay");
        CheckHip(hipGraphLaunch(exec, st), "warm");
        check();
        float times[7];
        for (auto& ms : times) {
          CheckHip(hipEventRecord(e0, st), "record start");
          for (int rep = 0; rep < 5; ++rep)
            CheckHip(hipGraphLaunch(exec, st), "replay");
          CheckHip(hipEventRecord(e1, st), "record end");
          CheckHip(hipEventSynchronize(e1), "timing");
          CheckHip(hipEventElapsedTime(&ms, e0, e1), "elapsed");
        }
        check();
        std::sort(times, times + 7);
        med[packed] = times[3] * 1000.f / (5 * banks);
        CheckHip(hipGraphExecDestroy(exec), "free exec");
        CheckHip(hipGraphDestroy(graph), "free graph");
      }
      std::printf(
          "DENSE69 %s m=%d exact guards=ok nodes=ok base_us=%.4f "
          "packed_us=%.4f\n",
          output ? "output" : "input", m, med[0], med[1]);
    }
  }
  CheckHip(hipEventDestroy(e0), "free e0");
  CheckHip(hipEventDestroy(e1), "free e1");
  CheckHip(hipStreamDestroy(st), "free stream");
}

static void CheckAlpha32() {
  constexpr int k = 2560, a = 10240, b = 6144, c = 96, rb = 1360, guard = 32;
  constexpr int capacity = 8 * (a + b + c) + 4 * guard;
  constexpr auto bytes = capacity * sizeof(float);
  std::vector<std::uint8_t> weights((a + b) * rb + 64);
  std::vector<std::int8_t> quants(8 * k + 64);
  std::vector<float> scales(8 * 80 + 16), input(8 * k), ref(capacity),
      got(capacity);
  std::vector<__half> ab(c * k);
  std::uint32_t seed = 32256;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    auto r = NextRandom(&seed);
    weights[i] = i % 17 == 16 ? 10 + r % 94 : r & 255;
  }
  for (auto& v : quants)
    v = static_cast<int>(NextRandom(&seed) % 255) - 127;
  for (auto& v : scales)
    v = (1 + NextRandom(&seed) % 255) / 8192.f;
  for (auto& v : input)
    v = Uniform(&seed, 1.7345f);
  for (auto& v : ab)
    v = __float2half(Uniform(&seed, 0.042f));
  struct Storage {
    std::vector<void*> ptrs;
    ~Storage() {
      for (void* p : ptrs)
        (void)hipFree(p);
    }
  } storage;
  auto upload = [&]<class T>(const std::vector<T>& host) {
    T* p = nullptr;
    const auto size = host.size() * sizeof(T);
    CheckHip(hipMalloc(&p, size), "ALPHA32 allocate");
    storage.ptrs.push_back(p);
    CheckHip(hipMemcpy(p, host.data(), size, hipMemcpyHostToDevice),
             "ALPHA32 copy");
    return p;
  };
  auto* dw = upload(weights);
  auto* gate = dw + a * rb;
  const bool aligned = std::getenv("SUPERROC_TEST_DENSE47") != nullptr;
  std::vector<std::uint8_t> packed(superroc::core::dense47::kBytes);
  superroc::core::dense47::Pack(packed.data(), weights.data(),
                                weights.data() + a * rb);
  auto* planes = upload(packed);
  auto* dq = upload(quants);
  auto* dd = upload(scales);
  auto* dh = upload(ab);
  auto* dx = upload(input);
  auto* dr = upload(ref);
  auto* dy = upload(got);
  for (int m : {0, 9}) {
    if (superroc_fp4_dense47(planes, dq, dd, dy, dy + a, dh, dx, dy + a + b, m,
                             nullptr) != SUPERROC_FP4_ERR_ARG)
      throw std::runtime_error("DENSE47 invalid width accepted");
    if (superroc_fp4_alpha32(dw, gate, dq, dd, dy, dy + a, dh, dx, dy + a + b,
                             m, nullptr) != SUPERROC_FP4_ERR_ARG)
      throw std::runtime_error("ALPHA32 invalid width accepted");
  }
  for (int m = 1; m <= 8; ++m) {
    const int z = 2 * guard + a * m, h = z + guard + b * m;
    CheckHip(hipMemset(dr, 0xa5, bytes), "ALPHA32 clear oracle");
    CheckHip(hipMemset(dy, 0xa5, bytes), "ALPHA32 clear output");
    if (superroc_fp4_dense31(dw, gate, dq, dd, dr + guard, dr + z, m,
                             nullptr) != SUPERROC_FP4_OK)
      throw std::runtime_error("ALPHA32 DENSE31 reference");
    q::SmallGemm(dh, q::WeightType::kF16, dx, dr + h, m, c, k, nullptr);
    CheckHip(hipGetLastError(), "ALPHA32 SmallGemm reference");
    if ((aligned
             ? superroc_fp4_dense47(planes, dq, dd, dy + guard, dy + z, dh, dx,
                                    dy + h, m, nullptr)
             : superroc_fp4_alpha32(dw, gate, dq, dd, dy + guard, dy + z, dh,
                                    dx, dy + h, m, nullptr)) != SUPERROC_FP4_OK)
      throw std::runtime_error("ALPHA32 fused launch");
    CheckHip(hipMemcpy(ref.data(), dr, bytes, hipMemcpyDeviceToHost),
             "ALPHA32 oracle");
    CheckHip(hipMemcpy(got.data(), dy, bytes, hipMemcpyDeviceToHost),
             "ALPHA32 output");
    for (int i = 0; i < capacity; ++i) {
      if (std::memcmp(&ref[i], &got[i], sizeof(float)) == 0)
        continue;
      std::fprintf(stderr, "ALPHA32 FAIL m=%d i=%d z=%d h=%d ref=%a got=%a\n",
                   m, i, z, h, ref[i], got[i]);
      throw std::runtime_error("ALPHA32 bit mismatch");
    }
    std::printf("%s exact m=%d floats=%d guards=ok\n",
                aligned ? "DENSE47" : "ALPHA32", m, m * (a + b + c));
  }
}

static void CheckAttn48(int k, int rows, bool q8) {
  constexpr int guard = 32;
  const bool kv = rows == 512;
  const int count = kv ? 2 : 1;
  const int capacity = 8 * rows * count + (count + 1) * guard;
  const auto bytes = capacity * sizeof(float);
  const std::size_t blocks = rows * (k / 32), span = blocks * (q8 ? 34 : 17);
  std::uint32_t seed = 48375;
  std::vector<std::uint8_t> weights(count * span + 64), packed(count * span);
  std::vector<std::int8_t> quants(8 * k + 64);
  std::vector<float> scales(8 * (k / 32) + 16), input(8 * k);
  std::vector<std::uint32_t> ref(capacity), got(capacity);
  if (q8) {
    const auto w = MakeWeights(rows * count, k, seed, false);
    std::memcpy(weights.data(), w.blocks.data(), span * count);
  } else {
    for (std::size_t i = 0; i < span; ++i) {
      const auto r = NextRandom(&seed);
      weights[i] = i % 17 == 16 ? 10 + r % 94 : r & 255;
    }
  }
  for (int i = 0; i < count; ++i)
    superroc::core::attn48::Pack(packed.data() + i * span,
                                 weights.data() + i * span, blocks, q8);
  for (auto& v : quants)
    v = static_cast<int>(NextRandom(&seed) % 255) - 127;
  for (auto& v : scales)
    v = (1 + NextRandom(&seed) % 255) / 8192.f;
  for (auto& v : input)
    v = Uniform(&seed, 1.7345f);
  struct Storage {
    std::vector<void*> ptrs;
    ~Storage() {
      for (void* p : ptrs)
        (void)hipFree(p);
    }
  } storage;
  auto upload = [&]<class T>(const std::vector<T>& host) {
    T* p = nullptr;
    const auto size = host.size() * sizeof(T);
    CheckHip(hipMalloc(&p, size), "ATTN48 allocate");
    storage.ptrs.push_back(p);
    CheckHip(hipMemcpy(p, host.data(), size, hipMemcpyHostToDevice),
             "ATTN48 copy");
    return p;
  };
  auto* dw = upload(weights);
  auto* planes = upload(packed);
  auto* dx = upload(input);
  auto* dq = upload(quants);
  auto* dd = upload(scales);
  std::vector<std::uint8_t> q8rows(qfn_mmq_q8_1_bytes(8, k));
  auto* act = upload(q8rows);
  if (q8 && qfn_mmq_quantize_q8_1(dx, act, 8, k, nullptr))
    throw std::runtime_error("ATTN48 Q8 input");
  auto* dr = reinterpret_cast<float*>(upload(ref));
  auto* dy = reinterpret_cast<float*>(upload(got));
  auto candidate = [&](int m) {
    auto* dest = dy + guard;
    if (q8)
      return qfn_mmq_attn48(
          planes, kv ? planes + span : nullptr, act, dest,
          kv ? dest + rows * (m >= 1 && m <= 8 ? m : 1) + guard : nullptr, m,
          nullptr);
    return superroc_fp4_attn48(planes, dq, dd, dest, k, rows, m, nullptr);
  };
  if (candidate(0) == 0 || candidate(9) == 0)
    throw std::runtime_error("ATTN48 bad width accepted");
  for (int m = 1; m <= 8; ++m) {
    CheckHip(hipMemset(dr, 0xa5, bytes), "ATTN48 clear oracle");
    CheckHip(hipMemset(dy, 0x5a, bytes), "ATTN48 clear output");
    auto* dst = dr + guard;
    const int status =
        kv   ? qfn_mmq_kv32(dw, dw + span, act, dst, dst + rows * m + guard, m,
                            nullptr)
        : q8 ? qfn_mmq_q8_0_dense_vec_preq(dw, nullptr, act, dst, rows, m, k,
                                           nullptr)
             : superroc_fp4_gemv_q8_m(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, dw, dq,
                                      dd, dst, k, rows, m, nullptr);
    if (status || candidate(m))
      throw std::runtime_error("ATTN48 launch");
    CheckHip(hipMemcpy(ref.data(), dr, bytes, hipMemcpyDeviceToHost),
             "ATTN48 oracle");
    CheckHip(hipMemcpy(got.data(), dy, bytes, hipMemcpyDeviceToHost),
             "ATTN48 result");
    for (int i = 0; i < capacity; ++i) {
      const int span_out = rows * m + guard;
      const bool active = i < count * span_out && i % span_out >= guard;
      if (active ? ref[i] != got[i]
                 : (ref[i] != 0xa5a5a5a5U || got[i] != 0x5a5a5a5aU)) {
        std::fprintf(stderr,
                     "ATTN48 k=%d rows=%d q8=%d m=%d idx=%d %08x vs %08x\n", k,
                     rows, int(q8), m, i, ref[i], got[i]);
        throw std::runtime_error("ATTN48 bit or guard mismatch");
      }
    }
    std::printf("ATTN48 exact k=%d rows=%d q8=%d m=%d guards=ok\n", k, rows,
                int(q8), m);
  }
}

// Independent processes write every guarded row for byte-level comparison.
// Cycle across a whole 80-mixer footprint, well beyond the last-level cache.
void CheckDecode88() {
  constexpr int rows = 256, k = 8192, matrices = 80;
  constexpr std::size_t bytes = std::size_t(rows) * (k / 32) * 34;
  std::uint32_t seed = 0x88ced417U;
  std::vector<std::uint8_t> w(bytes);
  for (std::size_t i = 0; i < bytes; i += 34) {
    w[i] = NextRandom(&seed) & 255;
    w[i + 1] = 0x21 + NextRandom(&seed) % 20;
    for (int j = 2; j < 34; j++)
      w[i + j] = NextRandom(&seed) >> 24;
  }
  std::vector<float> x(8 * k);
  for (auto& v : x)
    v = Uniform(&seed, 2.f);
  std::uint8_t* dw = nullptr;
  void* dq = nullptr;
  float *dx = nullptr, *dy = nullptr;
  hipStream_t s;
  hipEvent_t a, b;
  CheckHip(hipStreamCreate(&s), "stream");
  CheckHip(hipEventCreate(&a), "start");
  CheckHip(hipEventCreate(&b), "stop");
  CheckHip(hipMalloc(&dw, bytes * matrices), "weights");
  CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(8, k)), "q8");
  CheckHip(hipMalloc(&dx, x.size() * 4), "x");
  CheckHip(hipMalloc(&dy, (8 * rows + 8) * matrices * 4), "y");
  for (int j = 0; j < matrices; ++j) {
    for (std::size_t i = 2; i < bytes; i += 34 * 256)
      w[i] = NextRandom(&seed) >> 24;
    CheckHip(hipMemcpy(dw + j * bytes, w.data(), bytes, hipMemcpyHostToDevice),
             "transfer W");
  }
  CheckHip(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "transfer x");
  if (qfn_mmq_quantize_q8_1(dx, dq, 8, k, s))
    throw std::runtime_error("quant");
  auto* f = std::fopen("decode88.bin", "wb");
  if (!f)
    throw std::runtime_error("file");
  for (int n = 1; n <= 8; ++n) {
    const int stride = n * rows + 8;
    const std::size_t count = stride * matrices;
    auto run = [&]() {
      for (int j = 0; j < matrices; ++j)
        if (qfn_mmq_q8_0_dense_vec_preq(dw + j * bytes, nullptr, dq,
                                        dy + j * stride + 4, rows, n, k, s))
          throw std::runtime_error("Decode88 launch");
    };
    auto read = [&]() {
      std::vector<std::uint32_t> y(count);
      CheckHip(hipStreamSynchronize(s), "sync");
      CheckHip(hipMemcpy(y.data(), dy, count * 4, hipMemcpyDeviceToHost),
               "download");
      for (int j = 0; j < matrices; ++j)
        for (int i = 0; i < stride; ++i) {
          const auto bits = y[j * stride + i];
          if (i < 4 || i >= stride - 4) {
            if (bits != 0xffffffffU)
              throw std::runtime_error("Decode88 sentinel");
          } else if ((bits & 0x7f800000U) == 0x7f800000U)
            throw std::runtime_error("Decode88 unwritten or nonfinite");
        }
      return y;
    };
    CheckHip(hipMemsetAsync(dy, 0xff, count * 4, s), "guards");
    run();
    const auto y = read();
    hipGraph_t g;
    hipGraphExec_t exec;
    CheckHip(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal), "capture");
    run();
    CheckHip(hipStreamEndCapture(s, &g), "end");
    std::size_t nodes = 0;
    CheckHip(hipGraphGetNodes(g, nullptr, &nodes), "nodes");
    if (nodes != matrices)
      throw std::runtime_error("Decode88 graph count");
    CheckHip(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate");
    CheckHip(hipMemsetAsync(dy, 0xff, count * 4, s), "reset");
    CheckHip(hipGraphLaunch(exec, s), "replay");
    if (read() != y)
      throw std::runtime_error("Decode88 graph drift");
    float times[7];
    for (auto& ms : times) {
      CheckHip(hipEventRecord(a, s), "start");
      for (int i = 0; i < 6; i++)
        CheckHip(hipGraphLaunch(exec, s), "timed replay");
      CheckHip(hipEventRecord(b, s), "stop");
      CheckHip(hipEventSynchronize(b), "elapsed");
      CheckHip(hipEventElapsedTime(&ms, a, b), "time");
      ms /= 6;
    }
    if (read() != y)
      throw std::runtime_error("Decode88 replay drift");
    std::sort(times, times + 7);
    if (std::fwrite(y.data(), 4, count, f) != count)
      throw std::runtime_error("write");
    std::printf("DECODE88 n=%d nodes=%zu median_ms=%.6f low=%.6f high=%.6f\n",
                n, nodes, times[3], times[0], times[6]);
    CheckHip(hipGraphExecDestroy(exec), "destroy executable");
    CheckHip(hipGraphDestroy(g), "destroy graph");
  }
  if (std::fclose(f))
    throw std::runtime_error("close");
  CheckHip(hipFree(dw), "W");
  CheckHip(hipFree(dx), "x");
  CheckHip(hipFree(dq), "q8");
  CheckHip(hipFree(dy), "y");
  CheckHip(hipEventDestroy(a), "start");
  CheckHip(hipEventDestroy(b), "stop");
  CheckHip(hipStreamDestroy(s), "stream");
}

// Compact draft head: the best `count` rows by the compact copy are scored
// exactly (bit for bit the full head's), every other row is -infinity, and
// count == rows reproduces the full head.
static void CheckCompactHead(int r) {
  constexpr int rows = 98304, k = 2560;
  constexpr int fast = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  const int cb = r / 32;
  std::uint32_t seed = 0xC0A7u + static_cast<std::uint32_t>(r);
  std::vector<std::uint8_t> head(std::size_t{rows} * (k / 32) * 17);
  for (std::size_t b = 0; b < head.size() / 17; ++b) {
    for (int j = 0; j < 16; ++j)
      head[b * 17 + j] = static_cast<std::uint8_t>(NextRandom(&seed));
    head[b * 17 + 16] =
        static_cast<std::uint8_t>(0x30 + NextRandom(&seed) % 32);
  }
  // The compact rows are each row's first r columns, so the compact score is
  // a partial sum of the full one and the ranking follows it loosely.
  std::vector<std::uint8_t> compact(std::size_t{rows} * cb * 17);
  for (std::size_t row = 0; row < rows; ++row)
    std::memcpy(compact.data() + row * cb * 17,
                head.data() + row * (k / 32) * 17, std::size_t(cb) * 17);
  std::vector<float> x(k);
  for (auto& v : x)
    v = Uniform(&seed, 2.0F);
  struct Storage {
    std::vector<void*> ptrs;
    ~Storage() {
      for (void* p : ptrs)
        (void)hipFree(p);
    }
  } st;
  auto dev = [&](std::size_t bytes, const void* host) {
    void* p = nullptr;
    CheckHip(hipMalloc(&p, bytes), "COMPACT allocate");
    st.ptrs.push_back(p);
    if (host)
      CheckHip(hipMemcpy(p, host, bytes, hipMemcpyHostToDevice),
               "COMPACT copy");
    return p;
  };
  auto* dh = dev(head.size(), head.data());
  auto* dc = dev(compact.size(), compact.data());
  auto* dx = static_cast<float*>(dev(k * 4, x.data()));
  auto* dfull = static_cast<float*>(dev(rows * 4, nullptr));
  auto* dout = static_cast<float*>(dev(rows * 4, nullptr));
  auto* dref = static_cast<float*>(dev(rows * 4, nullptr));
  auto* dscore = static_cast<float*>(dev(rows * 4, nullptr));
  auto* dids = static_cast<int*>(
      dev(SUPERROC_FP4_COMPACT_IDS_WORDS(rows, rows) * 4, nullptr));
  auto* xq = static_cast<std::int8_t*>(dev(k, nullptr));
  auto* xd = static_cast<float*>(dev(k / 8, nullptr));
  auto* zq = static_cast<std::int8_t*>(dev(r, nullptr));
  auto* zd = static_cast<float*>(dev(r / 8, nullptr));
  // z = x[0 .. r): the projection is the identity on the first r inputs.
  if (superroc_fp4_gemv_m(fast, dh, dx, dfull, k, rows, 1, nullptr) ||
      superroc_fp4_gemv_m(fast, dc, dx, dref, r, rows, 1, nullptr))
    throw std::runtime_error("COMPACT reference launch");
  std::vector<float> full(rows), out(rows), ref(rows), score(rows);
  std::vector<int> ids(rows);
  CheckHip(hipMemcpy(full.data(), dfull, rows * 4, hipMemcpyDeviceToHost),
           "COMPACT full");
  CheckHip(hipMemcpy(ref.data(), dref, rows * 4, hipMemcpyDeviceToHost),
           "COMPACT ref");
  const auto key = [](float v) {
    const auto u = std::bit_cast<std::uint32_t>(v);
    return u ^ ((u >> 31) ? 0xffffffffU : 0x80000000U);
  };
  int full_best = 0;
  for (int i = 1; i < rows; ++i)
    if (full[i] > full[full_best])
      full_best = i;
  for (const int count : {1, 1024, 4096, rows}) {
    CheckHip(hipMemset(dout, 0x5a, rows * 4), "COMPACT clear");
    if (superroc_fp4_compact_logits(fast, dh, dc, dx, dx, k, r, rows, count, xq,
                                    xd, zq, zd, dscore, dids, dout, nullptr))
      throw std::runtime_error("COMPACT launch");
    CheckHip(hipDeviceSynchronize(), "COMPACT sync");
    CheckHip(hipMemcpy(out.data(), dout, rows * 4, hipMemcpyDeviceToHost),
             "COMPACT out");
    CheckHip(hipMemcpy(score.data(), dscore, rows * 4, hipMemcpyDeviceToHost),
             "COMPACT score");
    unsigned listed = 0;
    CheckHip(hipMemcpy(&listed, dids + 4099, 4, hipMemcpyDeviceToHost),
             "COMPACT n");
    const int cap = SUPERROC_FP4_COMPACT_CAP(rows, count);
    if (listed < static_cast<unsigned>(count) ||
        listed > static_cast<unsigned>(cap))
      throw std::runtime_error("COMPACT list length " + std::to_string(listed));
    CheckHip(hipMemcpy(ids.data(), dids + SUPERROC_FP4_COMPACT_SEL_WORDS,
                       listed * 4, hipMemcpyDeviceToHost),
             "COMPACT ids");
    // Compact scores agree with the plain GEMV on the compact copy.
    double worst = 0;
    for (int i = 0; i < rows; ++i)
      worst = std::max(worst, OrInf(std::abs(double(score[i]) - ref[i]) /
                                    (1e-3 + std::abs(double(ref[i])))));
    if (worst > 1e-4)
      throw std::runtime_error("COMPACT score mismatch");
    // The list holds the count largest scores (and possibly a few more).
    std::vector<int> order(rows);
    for (int i = 0; i < rows; ++i)
      order[i] = i;
    std::partial_sort(
        order.begin(), order.begin() + count, order.end(), [&](int a, int b) {
          return key(score[a]) != key(score[b]) ? key(score[a]) > key(score[b])
                                                : a < b;
        });
    std::vector<char> want(rows, 0), got(rows, 0);
    for (int i = 0; i < count; ++i)
      want[order[i]] = 1;
    for (unsigned i = 0; i < listed; ++i) {
      if (ids[i] < 0 || ids[i] >= rows || got[ids[i]])
        throw std::runtime_error("COMPACT bad or repeated id");
      got[ids[i]] = 1;
    }
    for (int i = 0; i < rows; ++i)
      if (want[i] && !got[i])
        throw std::runtime_error("COMPACT list misses a top row");
    int best = 0;
    for (int i = 0; i < rows; ++i) {
      const bool listed = got[i] != 0;
      if (listed ? std::bit_cast<std::uint32_t>(out[i]) !=
                       std::bit_cast<std::uint32_t>(full[i])
                 : !(std::isinf(out[i]) && out[i] < 0))
        throw std::runtime_error("COMPACT logit mismatch at " +
                                 std::to_string(i));
      if (out[i] > out[best])
        best = i;
    }
    const bool inside = got[full_best] != 0;
    if (inside && best != full_best)
      throw std::runtime_error("COMPACT argmax differs");
    std::printf(
        "COMPACT r=%d count=%d listed=%u rows exact, others -inf, full best %s "
        "list, "
        "argmax %s\n",
        r, count, listed, inside ? "in" : "outside",
        best == full_best ? "same" : "differs");
  }
}

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  // The fused projections are checked against the separate ones through the
  // recurrence, so both must take its exact row-split form.
  (void)setenv("SUPERROC_FN_GDN_WMMA", "0", 1);
  try {
    if (std::getenv("SUPERROC_TEST_DECODE88")) {
      if (qfn_mmq_init(0))
        throw std::runtime_error("prepare Decode88");
      CheckDecode88();
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_SHARED20")) {
      if (qfn_mmq_init(0))
        throw std::runtime_error("prepare shared20");
      CheckRouterShared31<false>();
      CheckPack33<false>();
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_PACK33")) {
      CheckPack33();
      CheckPack33<false>();
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_Q4MIX62")) {
      CheckQ4Mix62();
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_Q4DENSE69")) {
      CheckQ4Dense69();
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_COMPACT")) {
      CheckCompactHead(512);
      CheckCompactHead(768);
      CheckCompactHead(256);
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_ALPHA32")) {
      CheckAlpha32();
      return 0;
    }
    CheckHip(q::PrepareW8A8GemmWave64(), "prepare wide Q8 projection");
    if (qfn_mmq_init(0) != 0)
      throw std::runtime_error("prepare quantized decode projections");
    if (std::getenv("SUPERROC_TEST_ATTN48")) {
      CheckAttn48(6144, 2560, false);
      CheckAttn48(2560, 12288, false);
      CheckAttn48(6144, 2560, true);
      CheckAttn48(2560, 512, true);
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_UP33")) {
      CheckHc31<true>();
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_FUSE56")) {
      CheckFuse55<false>();
      CheckFuse55<true>();
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_FUSE55")) {
      CheckFuse55();
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_FUSE50")) {
      CheckHc31<false>(true);
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_HC31")) {
      CheckHc31();
      return 0;
    }
    if (const char* t = std::getenv("SUPERROC_TEST_HEAD30");
        t && std::strcmp(t, "1") == 0) {
      if (std::getenv("SUPERROC_TEST_HEAD68"))
        CheckHead30<2048>();
      else
        CheckHead30();
      return 0;
    }
    if (const char* t = std::getenv("SUPERROC_TEST_SHARED31");
        t && std::strcmp(t, "1") == 0) {
      CheckRouterShared31();
      return 0;
    }
    if (const char* t = std::getenv("SUPERROC_TEST_KV32");
        t && std::strcmp(t, "1") == 0) {
      CheckKv32();
      CheckRouterShared31();
      return 0;
    }
    CheckRouterShared31<false>();
    CheckPack33<false>();
    CheckRoutedQ8Placement();
    CheckSmallProjection(q::WeightType::kF32, 513, 2560);
    CheckSmallProjection(q::WeightType::kF32, 96, 2560);
    CheckSmallProjection(q::WeightType::kBF16, 129, 2560);
    CheckSmallProjection(q::WeightType::kF16, 513, 2560);
    CheckSmallProjection(q::WeightType::kF16, 96, 2560);
    CheckSmallProjection(q::WeightType::kBF16, 128, 2560);
    CheckSmallProjection(q::WeightType::kBF16, 512, 2560);
    CheckSmallProjection(q::WeightType::kF16, 7, 131);
    CheckDecodeGrouping(64, 2560);
    CheckDecodeGrouping(320, 10240);
    CheckDecodeGrouping(1024, 2560, 256);
    CheckDecodeGrouping(10240, 320, 256);
    CheckDecodeGrouping(2561, 2560, 64);
    CheckDecodeGrouping(12289, 2560);
    CheckDecodeGrouping(65537, 2560);
    // Qwen4 mixer down (256 x 8192) and router plus shared gate
    // (257 x 2048), and the ends of the load-ahead row range.
    CheckLoadAheadRows(256, 8192, 0xA8E4D256U);
    CheckLoadAheadRows(257, 2048, 0xA8E4D257U);
    CheckLoadAheadRows(128, 2048, 0xA8E4D128U);
    CheckLoadAheadRows(1024, 8192, 0xA8E41024U);
    CheckLoadAheadRows(300, 4096, 0xA8E4D300U);
    CheckMtpOutputHead(1.0F);
    // Small activations must retain products below F16's normal range.
    CheckMtpOutputHead(0.0001F);
    CheckW8A8Tail(320, 10240, 0x7A1320U);
    CheckW8A8Tail(640, 2560, 0x7A1640U);
    CheckSharedSwiglu(512, 2048, 0x5A12048U);
    CheckSharedSwiglu(640, 2560, 0x5A12560U);
    bool ok = true;
    // Ragged batch and rows against the 128-wide macro tiles, the 64-token
    // tile below 96, and the model's ssm_out / shexp_down widths.
    ok = Run(100, 320, 2560, 0x1234ABCDU) < 1e-2 && ok;
    ok = Run(37, 640, 2560, 0x0BADF00DU) < 1e-2 && ok;
    ok = Run(200, 200, 6144, 0xDEADBEEFU) < 1e-2 && ok;
    ok = Run(1025, 2560, 6144, 0x51A17U, 2) < 1e-2 && ok;
    ok = Run(2049, 2560, 6144, 0x25606144U, 2) < 1e-2 && ok;
    // Wide SSM projection: two K blocks per stage, with a partial token tile.
    ok = Run(2049, 16384, 2560, 0x16384256U, 2) < 1e-2 && ok;
    ok = Run(2049, 12288, 2048, 0x12288204U, 2) < 1e-2 && ok;
    ok = Run(2049, 9216, 2048, 0x9216204U, 2) < 1e-2 && ok;
    ok = Run(2049, 13312, 2560, 0x13312256U, 2) < 1e-2 && ok;
    // HC up: the grouped grid, including the last partial token tile.
    ok = Run(2049, 10240, 320, 0x8A8A320U, 2) < 1e-2 && ok;
    // HC down fusion: its first supported batch and a partial final tile.
    ok = Run(96, 320, 10240, 0x320A96U, 2) < 1e-2 && ok;
    ok = Run(2049, 320, 10240, 0x320A2049U, 2) < 1e-2 && ok;
    // Qwen4's HC down fusion: the same two batch widths at 256 rows over
    // K = 8192.
    ok = Run(96, 256, 8192, 0x8192A96U, 2) < 1e-2 && ok;
    ok = Run(2049, 256, 8192, 0x81922049U, 2) < 1e-2 && ok;
    // Qwen4's shared-expert down (2048 x 512): the eight-row-group launch
    // order from its first wide row count, and a partial final tile.
    ok = Run(129, 2048, 512, 0x2048129U, 2) < 1e-2 && ok;
    ok = Run(2049, 2048, 512, 0x20482049U, 2) < 1e-2 && ok;
    // The wide routes from their first row count, and ragged sizes under a
    // tile.
    for (const std::size_t rows : {128U, 129U, 255U, 1023U}) {
      const auto seed = 0x128AU + static_cast<std::uint32_t>(rows);
      ok = Run(rows, 2560, 6144, seed, 2) < 1e-2 && ok;
      ok = Run(rows, 16384, 2560, seed + 1U, 2) < 1e-2 && ok;
      ok = Run(rows, 12288, 2048, seed + 2U, 2) < 1e-2 && ok;
      ok = Run(rows, 13312, 2560, seed + 2U, 2) < 1e-2 && ok;
      ok = Run(rows, 9216, 2048, seed + 2U, 2) < 1e-2 && ok;
      ok = Run(rows, 10240, 320, seed + 3U, 2) < 1e-2 && ok;
    }
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
