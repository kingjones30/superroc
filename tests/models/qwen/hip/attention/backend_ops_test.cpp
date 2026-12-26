#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/core/hip/detail/hip_graph_decode_executor.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/modules/ffn.hpp"
#include "src/models/qwen/modules/layer_view.hpp"
#include "src/models/qwen/modules/module_ctx.hpp"
#include "src/models/qwen/modules/norm.hpp"
#include "src/models/qwen/modules/quant_gemm.hpp"
#include "src/models/qwen/modules/residual.hpp"
#include "tests/models/qwen/hip/support/bfloat16.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

void TestBatchedAttentionEquivalence() {
  constexpr std::size_t batch = 2048;
  constexpr std::uint32_t num_heads = 2;
  constexpr std::uint32_t num_kv_heads = 1;
  constexpr std::uint32_t head_dim = 32;
  constexpr std::uint32_t max_context = 2048;

  const std::size_t q_size = batch * num_heads * head_dim;
  const std::size_t kv_size = batch * num_kv_heads * head_dim;
  const std::size_t cache_size = 8 * num_kv_heads * max_context * head_dim * 2;

  std::vector<float> h_q(q_size);
  std::vector<float> h_k(kv_size);
  std::vector<float> h_v(kv_size);
  std::vector<float> h_gate(q_size);
  for (std::size_t index = 0; index < q_size; ++index) {
    h_q[index] = 0.08F * std::sin(static_cast<float>(index % 257) * 0.07F);
    h_gate[index] = 0.4F * std::cos(static_cast<float>(index % 193) * 0.05F);
  }
  for (std::size_t index = 0; index < kv_size; ++index) {
    h_k[index] = 0.07F * std::cos(static_cast<float>(index % 251) * 0.06F);
    h_v[index] = 0.2F * std::sin(static_cast<float>(index % 239) * 0.04F);
  }

  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_gate = nullptr;
  float *d_cache_seq = nullptr, *d_cache_batch = nullptr,
        *d_cache_gemm = nullptr;
  float *d_out_seq = nullptr, *d_out_batch = nullptr, *d_out_gemm = nullptr;
  float* d_scores = nullptr;
  hipblasHandle_t hipblas_handle = nullptr;

  HIPBLAS_CHECK(hipblasCreate(&hipblas_handle));
  HIP_CHECK(hipMalloc(&d_q, q_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k, kv_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v, kv_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_gate, q_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache_seq, cache_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache_batch, cache_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache_gemm, cache_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_out_seq, q_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_out_batch, q_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_out_gemm, q_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_scores, (num_heads / num_kv_heads) * batch *
                                     max_context * sizeof(float)));

  HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k, h_k.data(), kv_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v, h_v.data(), kv_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gate, h_gate.data(), q_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_cache_seq, 0, cache_size * sizeof(float)));
  HIP_CHECK(hipMemset(d_cache_batch, 0, cache_size * sizeof(float)));
  HIP_CHECK(hipMemset(d_cache_gemm, 0, cache_size * sizeof(float)));

  const std::size_t total_k = 8 * num_kv_heads * max_context * head_dim;

  // Sequential
  for (std::size_t t = 0; t < batch; ++t) {
    superroc::hip::LaunchAttention(
        d_q + t * num_heads * head_dim, d_k + t * num_kv_heads * head_dim,
        d_v + t * num_kv_heads * head_dim, d_gate + t * num_heads * head_dim,
        d_cache_seq, d_cache_seq + total_k, nullptr, nullptr,
        d_out_seq + t * num_heads * head_dim, 0, static_cast<std::uint32_t>(t),
        max_context, num_heads, num_kv_heads, head_dim);
  }

  // Batched
  superroc::hip::LaunchBatchedAttention(
      d_q, d_k, d_v, d_gate, d_cache_batch, d_cache_batch + total_k, nullptr,
      nullptr, d_out_batch, 0, 0, batch, max_context, num_heads, num_kv_heads,
      head_dim);
  superroc::hip::LaunchBatchedAttentionGemm(
      hipblas_handle, d_q, d_k, d_v, d_gate, d_cache_gemm,
      d_cache_gemm + total_k, nullptr, nullptr, d_scores, d_out_gemm, 0, 0,
      batch, max_context, num_heads, num_kv_heads, head_dim);

  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> res_seq(q_size), res_batch(q_size), res_gemm(q_size);
  HIP_CHECK(hipMemcpy(res_seq.data(), d_out_seq, q_size * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(res_batch.data(), d_out_batch, q_size * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(res_gemm.data(), d_out_gemm, q_size * sizeof(float),
                      hipMemcpyDeviceToHost));

  float max_diff = 0.0F;
  float max_gemm_diff = 0.0F;
  for (std::size_t i = 0; i < res_seq.size(); ++i) {
    const float d = std::abs(res_seq[i] - res_batch[i]);
    if (OrInf(d) > max_diff)
      max_diff = OrInf(d);
    const float gemm_diff = std::abs(res_seq[i] - res_gemm[i]);
    if (OrInf(gemm_diff) > max_gemm_diff)
      max_gemm_diff = OrInf(gemm_diff);
  }
  std::cout << "Attention Seq vs Batch max diff: " << max_diff << "\n";
  std::cout << "Attention Seq vs GEMM max diff: " << max_gemm_diff << "\n";
  if (max_diff >= 1e-4F || max_gemm_diff >= 1e-4F) {
    std::cerr << "Batched attention mismatch\n";
    std::abort();
  }

  HIPBLAS_CHECK(hipblasDestroy(hipblas_handle));
  HIP_CHECK(hipFree(d_q));
  HIP_CHECK(hipFree(d_k));
  HIP_CHECK(hipFree(d_v));
  HIP_CHECK(hipFree(d_gate));
  HIP_CHECK(hipFree(d_cache_seq));
  HIP_CHECK(hipFree(d_cache_batch));
  HIP_CHECK(hipFree(d_cache_gemm));
  HIP_CHECK(hipFree(d_out_seq));
  HIP_CHECK(hipFree(d_out_batch));
  HIP_CHECK(hipFree(d_out_gemm));
  HIP_CHECK(hipFree(d_scores));
}

void TestAttentionBackendEquivalence() {
  constexpr std::size_t batch = 128;
  constexpr std::uint32_t num_heads = 24;
  constexpr std::uint32_t num_kv_heads = 4;
  constexpr std::uint32_t head_dim = 256;
  constexpr std::uint32_t max_context = 128;
  const std::size_t attention_width = num_heads * head_dim;
  const std::size_t kv_width = num_kv_heads * head_dim;
  const std::size_t q_size = batch * attention_width;
  const std::size_t kv_size = batch * kv_width;
  const std::size_t cache_elements = num_kv_heads * max_context * head_dim;

  std::vector<float> h_q(q_size);
  std::vector<float> h_k(kv_size);
  std::vector<float> h_v(kv_size);
  std::vector<float> h_gate(q_size);
  for (std::size_t index = 0; index < q_size; ++index) {
    h_q[index] =
        0.15F * std::sin(static_cast<float>((index % 257) + 1) * 0.017F);
    h_gate[index] =
        0.5F * std::cos(static_cast<float>((index % 193) + 1) * 0.013F);
  }
  for (std::size_t index = 0; index < kv_size; ++index) {
    h_k[index] =
        0.2F * std::cos(static_cast<float>((index % 251) + 1) * 0.019F);
    h_v[index] =
        0.25F * std::sin(static_cast<float>((index % 239) + 1) * 0.023F);
  }
  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_gate = nullptr;
  float *d_cache_seq = nullptr, *d_cache_tile = nullptr,
        *d_cache_wmma = nullptr;
  float *d_out_seq = nullptr, *d_out_tile = nullptr, *d_out_wmma = nullptr;
  void *d_cache_tile_f16 = nullptr, *d_cache_wmma_f16 = nullptr;

  HIP_CHECK(hipMalloc(&d_q, q_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k, kv_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v, kv_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_gate, q_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache_seq, 2 * cache_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache_tile, 2 * cache_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache_wmma, 2 * cache_elements * sizeof(float)));
  HIP_CHECK(
      hipMalloc(&d_cache_tile_f16, 2 * cache_elements * sizeof(hip_bfloat16)));
  HIP_CHECK(
      hipMalloc(&d_cache_wmma_f16, 2 * cache_elements * sizeof(hip_bfloat16)));
  HIP_CHECK(hipMalloc(&d_out_seq, q_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_out_tile, q_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_out_wmma, q_size * sizeof(float)));

  HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k, h_k.data(), kv_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v, h_v.data(), kv_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gate, h_gate.data(), q_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_cache_seq, 0, 2 * cache_elements * sizeof(float)));
  HIP_CHECK(hipMemset(d_cache_tile, 0, 2 * cache_elements * sizeof(float)));
  HIP_CHECK(hipMemset(d_cache_wmma, 0, 2 * cache_elements * sizeof(float)));
  HIP_CHECK(hipMemset(d_cache_tile_f16, 0,
                      2 * cache_elements * sizeof(hip_bfloat16)));
  HIP_CHECK(hipMemset(d_cache_wmma_f16, 0,
                      2 * cache_elements * sizeof(hip_bfloat16)));

  for (std::size_t token = 0; token < batch; ++token) {
    superroc::hip::LaunchAttention(
        d_q + token * attention_width, d_k + token * kv_width,
        d_v + token * kv_width, d_gate + token * attention_width, d_cache_seq,
        d_cache_seq + cache_elements, nullptr, nullptr,
        d_out_seq + token * attention_width, 0,
        static_cast<std::uint32_t>(token), max_context, num_heads, num_kv_heads,
        head_dim);
  }
  const bool tile_launched = superroc::hip::LaunchBatchedAttentionTile(
      d_q, d_k, d_v, d_gate, d_cache_tile, d_cache_tile + cache_elements,
      d_cache_tile_f16,
      static_cast<std::uint16_t*>(d_cache_tile_f16) + cache_elements,
      d_out_tile, 0, 0, batch, max_context, num_heads, num_kv_heads, head_dim);
  if (!tile_launched) {
    std::cerr << "Tiled attention rejected the Qwen shape\n";
    std::abort();
  }
  const bool launched = superroc::hip::LaunchQwenWmmaAttention(
      d_q, d_k, d_v, d_gate, d_cache_wmma, d_cache_wmma + cache_elements,
      d_cache_wmma_f16,
      static_cast<std::uint16_t*>(d_cache_wmma_f16) + cache_elements,
      d_out_wmma, 0, 0, batch, max_context, num_heads, num_kv_heads, head_dim);
  if (!launched) {
    std::cerr << "Native WMMA attention rejected the Qwen shape\n";
    std::abort();
  }
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> sequential(q_size), tiled(q_size), wmma(q_size);
  std::vector<float> sequential_cache(2 * cache_elements);
  std::vector<float> tile_cache(2 * cache_elements);
  std::vector<float> ck_cache(2 * cache_elements);
  HIP_CHECK(hipMemcpy(sequential.data(), d_out_seq, q_size * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(tiled.data(), d_out_tile, q_size * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(wmma.data(), d_out_wmma, q_size * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(sequential_cache.data(), d_cache_seq,
                      sequential_cache.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(tile_cache.data(), d_cache_tile,
                      tile_cache.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(ck_cache.data(), d_cache_wmma,
                      ck_cache.size() * sizeof(float), hipMemcpyDeviceToHost));
  float max_tile_diff = 0.0F;
  float max_wmma_diff = 0.0F;
  for (std::size_t index = 0; index < q_size; ++index) {
    max_tile_diff = std::max(max_tile_diff,
                             OrInf(std::abs(sequential[index] - tiled[index])));
    max_wmma_diff = std::max(max_wmma_diff,
                             OrInf(std::abs(sequential[index] - wmma[index])));
  }
  float max_tile_cache_diff = 0.0F;
  float max_cache_diff = 0.0F;
  for (std::size_t index = 0; index < sequential_cache.size(); ++index) {
    max_tile_cache_diff =
        std::max(max_tile_cache_diff,
                 OrInf(std::abs(sequential_cache[index] - tile_cache[index])));
    max_cache_diff =
        std::max(max_cache_diff,
                 OrInf(std::abs(sequential_cache[index] - ck_cache[index])));
  }
  std::cout << "Attention Seq vs tile max diff: " << max_tile_diff << "\n";
  std::cout << "Attention Seq vs tile cache max diff: " << max_tile_cache_diff
            << "\n";
  std::cout << "Attention Seq vs WMMA max diff: " << max_wmma_diff << "\n";
  std::cout << "Attention Seq vs WMMA cache max diff: " << max_cache_diff
            << "\n";
  if (max_tile_diff >= 5e-3F || max_tile_cache_diff != 0.0F) {
    std::cerr << "Tiled attention mismatch\n";
    std::abort();
  }
  if (max_wmma_diff >= 2e-3F || max_cache_diff != 0.0F) {
    std::cerr << "Native WMMA attention mismatch\n";
    std::abort();
  }

  HIP_CHECK(hipMemset(d_cache_tile, 0, 2 * cache_elements * sizeof(float)));
  HIP_CHECK(hipMemset(d_cache_tile_f16, 0,
                      2 * cache_elements * sizeof(hip_bfloat16)));
  HIP_CHECK(hipMemset(d_out_tile, 0, q_size * sizeof(float)));
  constexpr std::size_t chunk_size = batch / 2;
  const bool first_chunk_launched = superroc::hip::LaunchBatchedAttentionTile(
      d_q, d_k, d_v, d_gate, d_cache_tile, d_cache_tile + cache_elements,
      d_cache_tile_f16,
      static_cast<std::uint16_t*>(d_cache_tile_f16) + cache_elements,
      d_out_tile, 0, 0, chunk_size, max_context, num_heads, num_kv_heads,
      head_dim);
  const bool second_chunk_launched = superroc::hip::LaunchBatchedAttentionTile(
      d_q + chunk_size * attention_width, d_k + chunk_size * kv_width,
      d_v + chunk_size * kv_width, d_gate + chunk_size * attention_width,
      d_cache_tile, d_cache_tile + cache_elements, d_cache_tile_f16,
      static_cast<std::uint16_t*>(d_cache_tile_f16) + cache_elements,
      d_out_tile + chunk_size * attention_width, 0,
      static_cast<std::uint32_t>(chunk_size), chunk_size, max_context,
      num_heads, num_kv_heads, head_dim);
  if (!first_chunk_launched || !second_chunk_launched) {
    std::cerr << "Tiled attention rejected a chunked Qwen shape\n";
    std::abort();
  }
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(tiled.data(), d_out_tile, q_size * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(tile_cache.data(), d_cache_tile,
                      tile_cache.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  float max_chunked_diff = 0.0F;
  float max_chunked_cache_diff = 0.0F;
  for (std::size_t index = 0; index < q_size; ++index) {
    max_chunked_diff = std::max(
        max_chunked_diff, OrInf(std::abs(sequential[index] - tiled[index])));
  }
  for (std::size_t index = 0; index < sequential_cache.size(); ++index) {
    max_chunked_cache_diff =
        std::max(max_chunked_cache_diff,
                 OrInf(std::abs(sequential_cache[index] - tile_cache[index])));
  }
  std::cout << "Attention Seq vs chunked tile max diff: " << max_chunked_diff
            << "\n";
  std::cout << "Attention Seq vs chunked tile cache max diff: "
            << max_chunked_cache_diff << "\n";
  if (max_chunked_diff >= 5e-3F || max_chunked_cache_diff != 0.0F) {
    std::cerr << "Chunked tiled attention mismatch\n";
    std::abort();
  }

  HIP_CHECK(hipFree(d_q));
  HIP_CHECK(hipFree(d_k));
  HIP_CHECK(hipFree(d_v));
  HIP_CHECK(hipFree(d_gate));
  HIP_CHECK(hipFree(d_cache_seq));
  HIP_CHECK(hipFree(d_cache_tile));
  HIP_CHECK(hipFree(d_cache_wmma));
  HIP_CHECK(hipFree(d_cache_tile_f16));
  HIP_CHECK(hipFree(d_cache_wmma_f16));
  HIP_CHECK(hipFree(d_out_seq));
  HIP_CHECK(hipFree(d_out_tile));
  HIP_CHECK(hipFree(d_out_wmma));
}

// One process, many launches of the two block softmax kernels that reduce
// the maximum into a shared array, read slot 0 in every thread, then let
// thread 0 store its partial sum into slot 0: the GEMM route's causal
// softmax and the FP16 scalar decode (head_dim 32 is neither split-K nor
// online). q is zero, so every score is 0 and the maximum is 0; with 1024
// keys and 256 threads thread 0 owns keys 0, 256, 512 and 768, so its partial
// sum is 4. A wave that read slot 0 after that store would use 4 as the
// maximum and weight its keys by exp(-4) instead of 1. Only keys whose index
// modulo 256 is below 32 (the first wave's lanes) carry a value of 1, so a
// down-weighted later wave raises the output above the exact mean.
void TestSoftmaxSlotRepeat(int launches) {
  constexpr std::uint32_t head_dim = 32;
  constexpr std::uint32_t max_context = 1024;
  constexpr std::uint32_t start_pos = 1016;
  constexpr std::size_t batch = 8;
  const auto value_of = [](std::size_t position) {
    return (position % 256) < 32 ? 1.0F : 0.0F;
  };
  const std::size_t cache_size =
      static_cast<std::size_t>(max_context) * head_dim;
  std::vector<float> h_v_cache(cache_size);
  std::vector<std::uint16_t> h_v_half(cache_size);
  for (std::size_t position = 0; position < max_context; ++position) {
    for (std::size_t d = 0; d < head_dim; ++d) {
      h_v_cache[position * head_dim + d] = value_of(position);
      h_v_half[position * head_dim + d] =
          value_of(position) != 0.0F ? 0x3C00U : 0U;
    }
  }
  std::vector<float> h_v_new(batch * head_dim);
  for (std::size_t t = 0; t < batch; ++t) {
    for (std::size_t d = 0; d < head_dim; ++d) {
      h_v_new[t * head_dim + d] = value_of(start_pos + t);
    }
  }
  const auto want_for = [&](std::size_t visible) {
    double sum = 0.0;
    for (std::size_t position = 0; position < visible; ++position) {
      sum += value_of(position);
    }
    return sum / (static_cast<double>(visible) + 1e-9);
  };

  float *d_zero = nullptr, *d_v_new = nullptr, *d_k_cache = nullptr,
        *d_v_cache = nullptr, *d_scores = nullptr, *d_out = nullptr;
  std::uint16_t *d_k_half = nullptr, *d_v_half = nullptr;
  hipblasHandle_t hipblas_handle = nullptr;
  HIPBLAS_CHECK(hipblasCreate(&hipblas_handle));
  HIP_CHECK(hipMalloc(&d_zero, batch * head_dim * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v_new, batch * head_dim * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k_cache, cache_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v_cache, cache_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_scores, batch * max_context * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_out, batch * head_dim * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k_half, cache_size * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_v_half, cache_size * sizeof(std::uint16_t)));
  HIP_CHECK(hipMemset(d_zero, 0, batch * head_dim * sizeof(float)));
  HIP_CHECK(hipMemset(d_k_cache, 0, cache_size * sizeof(float)));
  HIP_CHECK(hipMemset(d_k_half, 0, cache_size * sizeof(std::uint16_t)));
  HIP_CHECK(hipMemcpy(d_v_new, h_v_new.data(), batch * head_dim * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v_cache, h_v_cache.data(), cache_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v_half, h_v_half.data(),
                      cache_size * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice));

  std::vector<float> got(batch * head_dim);
  long wrong_gemm = 0;
  long wrong_half = 0;
  for (int launch = 0; launch < launches; ++launch) {
    const bool half = (launch % 2) != 0;
    if (half) {
      superroc::hip::LaunchAttention(
          d_zero, d_zero, d_v_new + (batch - 1) * head_dim, nullptr, nullptr,
          nullptr, d_k_half, d_v_half, d_out, 0, max_context - 1, max_context,
          1, 1, head_dim);
    } else {
      superroc::hip::LaunchBatchedAttentionGemm(
          hipblas_handle, d_zero, d_zero, d_v_new, nullptr, d_k_cache,
          d_v_cache, nullptr, nullptr, d_scores, d_out, 0, start_pos, batch,
          max_context, 1, 1, head_dim);
    }
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    bool ok = true;
    const std::size_t rows = half ? 1 : batch;
    for (std::size_t t = 0; t < rows && ok; ++t) {
      const double want = want_for(half ? max_context : start_pos + t + 1);
      for (std::size_t d = 0; d < head_dim && ok; ++d) {
        ok = std::abs(got[t * head_dim + d] - want) < 1e-4;
      }
    }
    if (!ok) {
      ++(half ? wrong_half : wrong_gemm);
    }
  }
  std::cout << "Softmax shared-slot repeat: launches=" << launches
            << " wrong_gemm=" << wrong_gemm << " wrong_half=" << wrong_half
            << "\n";

  HIPBLAS_CHECK(hipblasDestroy(hipblas_handle));
  HIP_CHECK(hipFree(d_zero));
  HIP_CHECK(hipFree(d_v_new));
  HIP_CHECK(hipFree(d_k_cache));
  HIP_CHECK(hipFree(d_v_cache));
  HIP_CHECK(hipFree(d_scores));
  HIP_CHECK(hipFree(d_out));
  HIP_CHECK(hipFree(d_k_half));
  HIP_CHECK(hipFree(d_v_half));
  if (wrong_gemm != 0 || wrong_half != 0) {
    std::cerr << "Softmax shared-slot repeat mismatch\n";
    std::abort();
  }
}

#endif  // defined(ENGINE_ENABLE_HIP)

int main(int argc, char** argv) {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "Qwen attention backend ops test");
  if (device_status != superroc::test::kHipTestSuccess) {
    return device_status;
  }

  TestBatchedAttentionEquivalence();
  TestAttentionBackendEquivalence();
  // Optional argument: the number of launches of the softmax repeat check.
  const int launches = argc > 1 ? std::atoi(argv[1]) : 200;
  if (launches <= 0) {
    std::cerr << "usage: " << argv[0] << " [launches]\n";
    return 1;
  }
  TestSoftmaxSlotRepeat(launches);
  std::cout << "Qwen attention backend ops test passed on gfx1151.\n";
  return 0;
#else
  (void)argc;
  (void)argv;
  std::cout << "HIP disabled, skipping Qwen attention backend ops test.\n";
  return 77;
#endif
}
