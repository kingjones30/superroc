#include "src/core/amd/wmma.hpp"
#include "qfn_mmq_prelude.h"
namespace qfn_mmq {
#include "mmvq.hpp"
#include "unary.hpp"
#include "vecdotq.hpp"

// Each wave handles up to eight dense inputs for one weight row on gfx1151.
// `scatter` reduces the inputs' sums together and stores them from one lane
// each (same bits as reducing each sum on every lane and storing from lane 0).
template<int ncols_dst, bool has_gate, int token_waves = 1, bool ragged = false,
         bool scatter = false>
__launch_bounds__(32 * token_waves, 1) static __global__
    void mul_mat_vec_q8(const void* __restrict__ weights,
                        const void* __restrict__ gate,
                        const block_q8_1* __restrict__ input,
                        float* __restrict__ output, const uint32_t ncols_x,
                        const uint32_t nrows_x, const uint32_t stride_col_y,
                        const uint32_t valid_tokens = ncols_dst) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = token_waves > 1 ? threadIdx.x % 32 : threadIdx.x;
  const int first_token = token_waves > 1 ? threadIdx.x / 32 * ncols_dst : 0;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK8_0;
  const int row_offset = row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[ncols_dst] = {};
  float gate_sum[ncols_dst] = {};
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      // The last wave may contain fewer than eight inputs. Its inactive
      // columns reuse a valid row; their results are never stored.
      const int token =
          ragged ? min(first_token + j, int(valid_tokens) - 1) : first_token + j;
      sum[j] += vec_dot_q8_0_q8_1(
          weights, input + token * stride_col_y + kbx,
          row_offset + kbx, kqs);
      if constexpr (has_gate) {
        gate_sum[j] += vec_dot_q8_0_q8_1(gate, input + j * stride_col_y + kbx,
                                         row_offset + kbx, kqs);
      }
    }
  }
  if constexpr (scatter) {
    static_assert(token_waves == 1 && !ragged);
    constexpr int shift = 5 - ScatterLevels(ncols_dst);
    // Both reductions run on the full wave; only the stores are per lane.
    float value = scatter_reduce_sum(sum, lane);
    float gate_value = 0.0f;
    if constexpr (has_gate)
      gate_value = scatter_reduce_sum(gate_sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < ncols_dst) {
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_value);
      output[token * nrows_x + row] = value;
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = warp_reduce_sum<32>(sum[j]);
    if constexpr (has_gate)
      gate_sum[j] = warp_reduce_sum<32>(gate_sum[j]);
    if (lane == 0 && (token_waves == 1 || first_token + j < valid_tokens)) {
      float value = sum[j];
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_sum[j]);
      output[(first_token + j) * nrows_x + row] = value;
    }
  }
}

// Nine to 64 dense inputs in one launch. A group holds one wave per eight
// inputs and all of them read the same weight row, so a weight line is fetched
// once for the whole batch. The last wave takes the last eight inputs and
// stores only those no earlier wave owns. Lane order, sums and reduction are
// those of mul_mat_vec_q8, so an input has the same bits at every batch width.
template<bool has_gate>
__launch_bounds__(256, 1) static __global__
    void mul_mat_vec_q8_tiles(const void* __restrict__ weights,
                              const void* __restrict__ gate,
                              const block_q8_1* __restrict__ input,
                              float* __restrict__ output, const uint32_t ncols_x,
                              const uint32_t nrows_x,
                              const uint32_t stride_col_y, const int tokens) {
  constexpr int cols = 8;
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x % 32;
  const int first = threadIdx.x / 32 * cols;
  const int base = min(first, tokens - cols);
  const int skip = first - base;
  input += static_cast<size_t>(base) * stride_col_y;
  output += static_cast<size_t>(base) * nrows_x;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK8_0;
  const int row_offset = row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[cols] = {};
  float gate_sum[cols] = {};
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
#pragma unroll
    for (int j = 0; j < cols; ++j) {
      const auto* x = input + j * stride_col_y + kbx;
      sum[j] += vec_dot_q8_0_q8_1(weights, x, row_offset + kbx, kqs);
      if constexpr (has_gate)
        gate_sum[j] += vec_dot_q8_0_q8_1(gate, x, row_offset + kbx, kqs);
    }
  }
  constexpr int shift = 5 - ScatterLevels(cols);
  float value = scatter_reduce_sum(sum, lane);
  float gate_value = 0.0f;
  if constexpr (has_gate)
    gate_value = scatter_reduce_sum(gate_sum, lane);
  const int j = lane >> shift;
  if ((lane & ((1 << shift) - 1)) == 0 && j >= skip) {
    if constexpr (has_gate)
      value *= ggml_hip_op_silu_single(gate_value);
    output[j * nrows_x + row] = value;
  }
}

__device__ __forceinline__ float Q8Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

// mul_mat_vec_q8 for one input over a few long rows (the draft block's
// 4-row HC inject, K 10240): a wave is a row's whole latency chain, so each
// lane loads `steps` of its blocks before the first product. The lane's
// blocks, products and order are the one-row kernel's, spelled out as it
// compiles them: d0 * sumi, then one fma with d1 into the sum.
template<int steps>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q8_ahead(const void* __restrict__ weights,
                              const block_q8_1* __restrict__ input,
                              float* __restrict__ output,
                              const uint32_t ncols_x) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK8_0;
  const block_q8_0* bx =
      static_cast<const block_q8_0*>(weights) + row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum = 0.0f;
  for (int kb = lane / (qi / vdr); kb < blocks_per_row;
       kb += steps * blocks_per_iter) {
    int v[steps][vdr];
    int u[steps][vdr];
    half d0[steps];
    half d1[steps];
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      const block_q8_0* w = bx + kb + s * blocks_per_iter;
      const block_q8_1* y = input + kb + s * blocks_per_iter;
#pragma unroll
      for (int i = 0; i < vdr; ++i) {
        v[s][i] = get_int_b2(w->qs, kqs + i);
        u[s][i] = get_int_b4(y->qs, kqs + i);
      }
      d0[s] = w->d;
      d1[s] = __low2half(y->ds);
    }
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      int sumi = 0;
#pragma unroll
      for (int i = 0; i < vdr; ++i)
        sumi = ggml_hip_dp4a(v[s][i], u[s][i], sumi);
      const float p =
          Q8Materialize(__half2float(d0[s]) * static_cast<float>(sumi));
      sum = Q8Materialize(__builtin_fmaf(p, __half2float(d1[s]), sum));
    }
  }
  sum = warp_reduce_sum<32>(sum);
  if (lane == 0)
    output[row] = sum;
}

// mul_mat_vec_q8 for one to four inputs over a few hundred rows whose lane
// chains are long (K 2048 and 8192 at 128 to 1,024 rows): every lane loads
// `steps` of its blocks for every input before the first product, so a wave
// keeps that many loads in flight. Blocks, products, their order and the
// reduction are the one-row kernel's, spelled out as mul_mat_vec_q8_ahead
// spells them; several inputs reduce through the same butterfly as the
// scatter form of mul_mat_vec_q8.
template<int ncols_dst, int steps>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q8_ahead_n(const void* __restrict__ weights,
                                const block_q8_1* __restrict__ input,
                                float* __restrict__ output,
                                const uint32_t ncols_x, const uint32_t nrows_x,
                                const uint32_t stride_col_y) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK8_0;
  const block_q8_0* bx =
      static_cast<const block_q8_0*>(weights) + row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[ncols_dst] = {};
  for (int kb = lane / (qi / vdr); kb < blocks_per_row;
       kb += steps * blocks_per_iter) {
    int v[steps][vdr];
    half d0[steps];
    int u[ncols_dst][steps][vdr];
    half d1[ncols_dst][steps];
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      const block_q8_0* w = bx + kb + s * blocks_per_iter;
#pragma unroll
      for (int i = 0; i < vdr; ++i)
        v[s][i] = get_int_b2(w->qs, kqs + i);
      d0[s] = w->d;
#pragma unroll
      for (int j = 0; j < ncols_dst; ++j) {
        const block_q8_1* y =
            input + j * stride_col_y + kb + s * blocks_per_iter;
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          u[j][s][i] = get_int_b4(y->qs, kqs + i);
        d1[j][s] = __low2half(y->ds);
      }
    }
#pragma unroll
    for (int s = 0; s < steps; ++s) {
#pragma unroll
      for (int j = 0; j < ncols_dst; ++j) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          sumi = ggml_hip_dp4a(v[s][i], u[j][s][i], sumi);
        const float p =
            Q8Materialize(__half2float(d0[s]) * static_cast<float>(sumi));
        sum[j] =
            Q8Materialize(__builtin_fmaf(p, __half2float(d1[j][s]), sum[j]));
      }
    }
  }
  if constexpr (ncols_dst == 1) {
    const float value = warp_reduce_sum<32>(sum[0]);
    if (lane == 0)
      output[row] = value;
  } else {
    constexpr int shift = 5 - ScatterLevels(ncols_dst);
    const float value = scatter_reduce_sum(sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < ncols_dst)
      output[token * nrows_x + row] = value;
  }
}

// Full Q6_K vocabulary. Decode one 256-weight block per wave iteration,
// outside the unrolled input loop. Each lane retains its ten FP32 updates.
// With Tiled a group holds one wave per eight inputs, all on one vocabulary
// row; the last wave takes the last eight inputs and stores only its own.
template<int Tokens, bool Scatter, int Blocks=10, bool Tiled=false>
__launch_bounds__(Tiled ? 256 : 32, 1) static __global__
    void qfn_q6_head47(const block_q6_K* __restrict__ weights,
                       const block_q8_1* __restrict__ input,
                       float* __restrict__ output, int input_stride, int live=Tokens) {
  static_assert(QI6_K == 32 && VDR_Q6_K_Q8_1_MMVQ == 1 && QR6_K == 2 &&
                QK_K == 256 && QK8_1 == 32 && QI8_1 == 8);
  constexpr int rows = 248320;
  const int row = blockIdx.x, lane = threadIdx.x & 31;
  const int own = Tiled ? (threadIdx.x >> 5) * Tokens : 0;
  const int first = Tiled ? min(own, live - Tokens) : 0;
  input += first * input_stride;
  output += static_cast<size_t>(first) * rows;
  const int hi_word = (lane / 16) * 8 + (lane & 7);
  const int shift = 2 * ((lane / 8) & 1);
  const int scale = (lane / 16) * 8 + ((lane & 15) / 4);
  const int pair = (lane / 16) * 4 + ((lane / 8) & 1);
  float sum[Tokens] = {};
#pragma unroll 1
  for (int b = 0; b < Blocks; ++b) {
    const block_q6_K& w = weights[Blocks * row + b];
    // Odd blocks are halfword aligned. No 32-bit alignment assumption.
    unsigned lo, hi;
    __builtin_memcpy(&lo, w.ql + 4 * lane, sizeof(lo));
    __builtin_memcpy(&hi, w.qh + 4 * hi_word, sizeof(hi));
    hi >>= shift;
    int vi[2], sc[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const unsigned low = (lo >> (4*i)) & 0x0f0f0f0fu;
      const unsigned high = ((hi >> (4*i)) << 4) & 0x30303030u;
      vi[i] = static_cast<int>(((low | high) + 0x60606060u) ^ 0x80808080u);
      sc[i] = w.scales[scale + 4*i];
    }
    const float d = w.d;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
      const block_q8_1* x = input + t * input_stride + b * 8 + pair;
      float sumf = 0.0f;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int u = get_int_b4(x[2*i].qs, lane & 7);
        const float d8 = __low2float(x[2*i].ds);
        sumf += d8 * (ggml_hip_dp4a(vi[i], u, 0) * sc[i]);
      }
      sum[t] += d * sumf;
    }
  }
  if constexpr (Scatter) {
    constexpr int shift_out = 5 - ScatterLevels(Tokens);
    const float x = scatter_reduce_sum(sum, lane);
    const int t = lane >> shift_out;
    if (!(lane & ((1 << shift_out) - 1)) && t < Tokens && first + t >= own)
      output[t * rows + row] = x;
  } else {
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
      const float x = warp_reduce_sum<32>(sum[t]);
      if (!lane) output[t * rows + row] = x;
    }
  }
}

// Dense Q6_K GEMV for the ROC LM head (248320x2560). Same grid as
// mul_mat_vec_q8 (one wave per weight row, up to eight inputs per wave).
// Each Q6_K block spans QK_K/QK8_1 Q8_1 input blocks, so the input advances
// by that many blocks per weight block -- the same indexing the MoE kernel
// uses through kby. Output is token-major, matching the Q8_0 path.
template<int ncols_dst, int token_waves = 1, bool ragged = false, bool Head30 = false>
__launch_bounds__(32 * token_waves, 1) static __global__
    void mul_mat_vec_q6_K(const void* __restrict__ weights,
                          const block_q8_1* __restrict__ input,
                          float* __restrict__ output, const uint32_t ncols_x,
                          const uint32_t nrows_x, const uint32_t stride_col_y,
                          const uint32_t valid_tokens = ncols_dst) {
  constexpr int qi = QI6_K;
  constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  constexpr int in_blocks = QK_K / QK8_1;
  const int lane = token_waves > 1 ? threadIdx.x % 32 : threadIdx.x;
  const int first_token = token_waves > 1 ? threadIdx.x / 32 * ncols_dst : 0;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK_K;
  const int row_offset = row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[ncols_dst] = {};
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      // The last wave may contain fewer than eight inputs. Its inactive
      // columns reuse a valid row; their results are never stored.
      const int token =
          ragged ? min(first_token + j, int(valid_tokens) - 1) : first_token + j;
      sum[j] += vec_dot_q6_K_q8_1_head<Head30>(
          weights, input + token * stride_col_y + kbx * in_blocks,
          row_offset + kbx, kqs);
    }
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = warp_reduce_sum<32>(sum[j]);
    if (lane == 0 && (token_waves == 1 || first_token + j < valid_tokens)) {
      output[(first_token + j) * nrows_x + row] = sum[j];
    }
  }
}

// Integer matrix products reuse each Q8 weight across up to 48 inputs.
// Keep four separate K8 sums per wave: merging them into a K32 integer sum
// would change the scalar kernel's rounded products, FMA chain and reduction.
template<int token_tiles, bool ragged, bool grouped = false>
__launch_bounds__(256) static __global__ void mul_mat_q8_decode_batch(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input, float* __restrict__ output,
    int k, int rows, int input_stride, int tokens) {
  if constexpr (grouped) {
    input += std::size_t{blockIdx.y} * token_tiles * 16 * input_stride;
    output += std::size_t{blockIdx.y} * token_tiles * 16 * rows;
  }
  using Int4 = __attribute__((ext_vector_type(4))) int;
  using Int8 = __attribute__((ext_vector_type(8))) int;
  __shared__ float partial[16 * 16 * 32];
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int sub = lane % 16;
  const int half = lane / 16;
  const int first_row = blockIdx.x * 16;
  const int blocks = k / QK8_0;
  float acc[token_tiles][4][8]{};
  for (int kb = wave; kb < blocks; kb += 8) {
    const auto* w = weights + min(first_row + sub, rows - 1) * blocks + kb;
    const float scale = __half2float(w->d);
    float scales[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      scales[i] = __shfl(scale, 2 * i + half, 32);
    Int4 codes[4];
#pragma unroll
    for (int part = 0; part < 4; ++part)
      codes[part] = {get_int_b2(w->qs, 2 * part),
                     get_int_b2(w->qs, 2 * part + 1), 0, 0};
#pragma unroll
    for (int tile = 0; tile < token_tiles; ++tile) {
      const int token = ragged && tile == token_tiles - 1
                            ? min(tile * 16 + sub, tokens - 1)
                            : tile * 16 + sub;
      const auto* x = input + token * input_stride + kb;
      const float x_scale = __low2float(x->ds);
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        const Int4 values = {get_int_b4(x->qs, 2 * part),
                              get_int_b4(x->qs, 2 * part + 1), 0, 0};
        Int8 dots{};
        dots = SR_WMMA_I8(
            true, codes[part], true, values, dots, false);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[tile][part][i] =
              __fmaf_rn(x_scale, __fmul_rn(scales[i], float(dots[i])),
                        acc[tile][part][i]);
      }
    }
  }
  // Reuse the 32 KiB transpose for each token tile. One thread reduces each
  // output in the original lane-zero tree, avoiding duplicate wave sums.
#pragma unroll
  for (int tile = 0; tile < token_tiles; ++tile) {
#pragma unroll
    for (int part = 0; part < 4; ++part) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int out = sub * 16 + 2 * i + half;
        const int swizzle = (out ^ (out >> 4)) & 31;
        partial[out * 32 + ((wave * 4 + part) ^ swizzle)] = acc[tile][part][i];
      }
    }
    __syncthreads();
    const int out = threadIdx.x;
    const int swizzle = (out ^ (out >> 4)) & 31;
    float sums[32];
#pragma unroll
    for (int i = 0; i < 32; ++i)
      sums[i] = partial[out * 32 + (i ^ swizzle)];
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
#pragma unroll
      for (int i = 0; i < delta; ++i)
        sums[i] = __fadd_rn(sums[i], sums[i + delta]);
    }
    const int row = first_row + out % 16;
    const int token = tile * 16 + out / 16;
    if (row < rows && (!ragged || token < tokens))
      output[token * rows + row] = sums[0];
    __syncthreads();
  }
}

typedef float (*vec_dot_q_hip_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_hip_t get_vec_dot_q_hip(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        default:                return 1;
    }
}

template<ggml_type type, int c_rows_per_block, bool gated = false>
__launch_bounds__(mmvq_moe_max_batch(type) * (gated ? 64 : 32),
                  1) static __global__
    void mul_mat_vec_q_moe(const void* __restrict__ weights,
                           const void* __restrict__ vy,
                           const int32_t* __restrict__ ids,
                           float* __restrict__ dst, const uint32_t ncols_x,
                           const uint32_t nrows_x, const uint32_t stride_row_x,
                           const uint32_t stride_col_y,
                           const uint32_t stride_col_dst,
                           const uint32_t stride_channel_x,
                           const uint32_t stride_channel_dst,
                           const uint32_t ncols_dst, const uint32_t ids_stride,
                           const void* __restrict__ up_weights = nullptr,
                           const int32_t* __restrict__ dst_slots = nullptr) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int warp_size = 32;

  constexpr vec_dot_q_hip_t vec_dot_q_hip = get_vec_dot_q_hip(type);

  const bool is_up = gated && threadIdx.y != 0;
  const uint32_t token_idx =
      gated ? 0 : blockIdx.z * blockDim.y + threadIdx.y;
  const void* vx = is_up ? up_weights : weights;
  const int row0 = c_rows_per_block * blockIdx.x;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  const uint32_t channel_dst = blockIdx.y;

  if (token_idx >= ncols_dst) {
    return;
  }

  // Inactive experts still write zero to every output row. The expert ID
  // and its validity are uniform within a wave.
  const int32_t id_raw = ids[channel_dst + token_idx * ids_stride];
  const bool invalid_id = id_raw < 0;
  // Expert-ordered slot rows store to their source slot; the load is issued
  // with the expert's, not after the dot product.
  const uint32_t dst_token = dst_slots ? dst_slots[token_idx] : token_idx;
  const uint32_t channel_x = invalid_id ? 0u : (uint32_t)id_raw;

  const block_q8_1* y = ((const block_q8_1*)vy) + token_idx * stride_col_y;
  uint32_t row_offsets[c_rows_per_block];
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        // A ragged tile reads the last valid row again for its unused lane.
        // Keep the bounds check out of the quantized dot-product loop.
        const uint32_t row = min(uint32_t(row0 + i), nrows_x - 1);
        row_offsets[i] = channel_x*stride_channel_x + row*stride_row_x;
    }

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_hip(vx, &y[kby], row_offsets[i] + kbx, kqs);
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    }

    if constexpr (gated) {
      // Separate waves preserve each projection's original dot-product
      // grouping. Combining two accumulators in one wave lets fast-math
      // reassociate their shared input scales.
      __shared__ float values[2][c_rows_per_block];
      if (threadIdx.x < c_rows_per_block) {
        const float value = tmp[threadIdx.x];
        values[is_up][threadIdx.x] = isfinite(value) ? value : 0.0f;
      }
      __syncthreads();
      if (!is_up && threadIdx.x < c_rows_per_block &&
          uint32_t(row0 + threadIdx.x) < nrows_x) {
        const float g = values[0][threadIdx.x];
        const float u = values[1][threadIdx.x];
        dst[channel_dst * stride_channel_dst + row0 + threadIdx.x] =
            (g * (1.0f / (1.0f + __expf(-g)))) * u;
      }
      return;
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        const float value = tmp[threadIdx.x];
        dst[channel_dst*stride_channel_dst + dst_token*stride_col_dst + row0 + threadIdx.x] =
            isfinite(value) ? value : 0.0f;
    }
}

// Keep one anchor per expert and a slot mask for each token. Duplicate
// experts share their weights; inactive slots still get explicit zeroes.
// Two anchor lists follow the groups, each a count and then its anchors in
// ascending order: list 0 holds the inactive slots and the groups the first
// launch computes, list 1 (split launches only) the groups with one active
// token. One block of at most kMoeGroupAnchors threads covers every anchor.
constexpr int kMoeGroupAnchors = 256;

static __global__ void group_moe_slots(const int32_t* ids, int32_t* groups,
                                       int tokens, int experts_used,
                                       bool split) {
  const int anchors = tokens * experts_used;
  const int anchor = threadIdx.x;
  // The scans below read the routing from LDS, not one dependent global
  // load per step.
  __shared__ int32_t routed[kMoeGroupAnchors];
  if (anchor < anchors)
    routed[anchor] = ids[anchor];
  __syncthreads();
  int list = -1;
  if (anchor < anchors) {
    const int expert = routed[anchor];
    int32_t* group = groups + anchor * (tokens + 1);
    group[0] = -1;
    if (expert < 0) {
      group[0] = -2;
      list = 0;
    } else {
      bool leader = true;
#pragma unroll 8
      for (int i = 0; i < anchor; ++i)
        leader &= routed[i] != expert;
      if (leader) {
        group[0] = expert;
        int active = 0;
        for (int t = 0; t < tokens; ++t) {
          uint32_t slots = 0;
          for (int j = 0; j < experts_used; ++j)
            if (routed[t * experts_used + j] == expert)
              slots |= uint32_t{1} << j;
          group[t + 1] = static_cast<int32_t>(slots);
          active += slots != 0;
        }
        list = split && active == 1 ? 1 : 0;
      }
    }
  }
  // Each list keeps its anchors in ascending order: a rank is the members
  // in lower lanes of this wave plus the members of lower waves.
  __shared__ int wave_counts[2][kMoeGroupAnchors / 32];
  const int lane = anchor % 32;
  const int wave = anchor / 32;
  const uint32_t member[2] = {static_cast<uint32_t>(__ballot(list == 0)),
                              static_cast<uint32_t>(__ballot(list == 1))};
  if (lane == 0) {
    wave_counts[0][wave] = __popc(member[0]);
    wave_counts[1][wave] = __popc(member[1]);
  }
  __syncthreads();
  int32_t* lists = groups + anchors * (tokens + 1);
  const int waves = blockDim.x / 32;
  if (anchor == 0) {
    int counts[2] = {};
    for (int w = 0; w < waves; ++w) {
      counts[0] += wave_counts[0][w];
      counts[1] += wave_counts[1][w];
    }
    lists[0] = counts[0];
    lists[anchors + 1] = counts[1];
  }
  if (list < 0)
    return;
  int rank = __popc(member[list] & ((uint32_t{1} << lane) - 1));
  for (int w = 0; w < wave; ++w)
    rank += wave_counts[list][w];
  lists[list * (anchors + 1) + 1 + rank] = anchor;
}


template<ggml_type type, int tokens, bool single_request = false>
__launch_bounds__(64) static __global__
    void mul_mat_vec_moe_grouped(const void* __restrict__ gate,
                                 const void* __restrict__ up,
                                 const block_q8_1* __restrict__ input,
                                 const int32_t* __restrict__ groups,
                                 const int32_t* __restrict__ list,
                                 float* __restrict__ output, int k, int rows,
                                 int experts_used, int input_stride) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int blocks_per_iter = vdr * 32 / qi;
  constexpr auto dot = get_vec_dot_q_hip(type);
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const bool is_up = tid >= 32;
  const int row0 = blockIdx.x * 2;
  const int listed = list != nullptr ? list[0] : static_cast<int>(gridDim.y);
  for (int entry = blockIdx.y; entry < listed; entry += gridDim.y) {
  const int anchor = list != nullptr ? list[1 + entry] : entry;
  const int32_t* group = groups + anchor * (tokens + 1);
  const int expert = group[0];
  if (expert < 0) {
    if (!single_request && expert == -2 && tid < 2 && row0 + tid < rows)
      output[anchor * rows + row0 + tid] = 0.0f;
    continue;
  }

  constexpr bool split = type == GGML_TYPE_Q4_K && tokens >= 3;
  constexpr int columns = single_request ? 1 : tokens;
  int token = 0;
  if constexpr (split) {
    int active = 0;
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      if (group[t + 1] != 0) {
        ++active;
        token = t;
      }
    }
    if (single_request ? active != 1 : active <= 1)
      continue;
  }
  const void* weights = is_up ? up : gate;
  const int blocks_per_row = k / qk;
  uint32_t slots[columns];
#pragma unroll
  for (int t = 0; t < columns; ++t)
    slots[t] = static_cast<uint32_t>(group[(single_request ? token : t) + 1]);
  float sum[columns][2] = {};
  for (int kb = lane / (qi / vdr); kb < blocks_per_row; kb += blocks_per_iter) {
    const int kqs = vdr * (lane % (qi / vdr));
    if constexpr (split && !single_request) {
      const Q4MoeFragment w0(
          weights, (expert * rows + row0) * blocks_per_row + kb, kqs);
      const Q4MoeFragment w1(
          weights, (expert * rows + min(row0 + 1, rows - 1)) * blocks_per_row + kb,
          kqs);
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const auto* x = input + t * input_stride + kb * (qk / QK8_1);
        sum[t][0] += w0.Dot(x, kqs);
        sum[t][1] += w1.Dot(x, kqs);
      }
    } else {
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sum[t][r] += dot(
              weights,
              input + (single_request ? token : t) * input_stride +
                  kb * (qk / QK8_1),
              (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb,
              kqs);
      }
    }
  }

  // Gate and up stay in separate waves to retain the scalar projection's
  // sum order, including the treatment of nonfinite quantization scales.
  __shared__ float values[columns][2][2];
#pragma unroll
  for (int t = 0; t < columns; ++t) {
    if (slots[t] == 0)
      continue;
#pragma unroll
    for (int r = 0; r < 2; ++r)
      sum[t][r] = warp_reduce_sum<32>(sum[t][r]);
    if (lane < 2)
      values[t][is_up][lane] = isfinite(sum[t][lane]) ? sum[t][lane] : 0.0f;
  }
  __syncthreads();
  if (!is_up && lane < 2 && row0 + lane < rows) {
#pragma unroll
    for (int t = 0; t < columns; ++t) {
      if (slots[t] == 0)
        continue;
      const float g = values[t][0][lane];
      const float u = values[t][1][lane];
      uint32_t bits = slots[t];
      while (bits) {
        const int slot = __ffs(static_cast<int>(bits)) - 1;
        output[((single_request ? token : t) * experts_used + slot) * rows +
               row0 + lane] =
            (g * (1.0f / (1.0f + __expf(-g)))) * u;
        bits &= bits - 1;
      }
    }
  }
  // The next listed group rewrites values.
  __syncthreads();
  }
}

// Group equal experts across the complete request batch. Each distinct token
// appears once; its mask retains duplicate output slots. The append order
// affects scheduling only: no two groups write the same output element.
static __global__ void group_moe_batch(const int32_t* ids, int32_t* storage,
                                       int tokens, int experts_used) {
  const int anchor = blockIdx.x * blockDim.x + threadIdx.x;
  if (anchor >= tokens * experts_used)
    return;
  const int expert = ids[anchor];
  const int first = anchor / experts_used;
  auto* groups = reinterpret_cast<MoeBatchGroup*>(storage + 1);
  if (expert < 0) {
    auto& group = groups[atomicAdd(storage, 1)];
    group.expert = -2;
    group.anchor = anchor;
    return;
  }
  for (int j = 0; j < anchor % experts_used; ++j)
    if (ids[first * experts_used + j] == expert)
      return;
  int before = 0;
  for (int t = 0; t < first; ++t) {
    bool found = false;
    for (int j = 0; j < experts_used; ++j)
      found |= ids[t * experts_used + j] == expert;
    before += found;
  }
  if (before % MMVQ_MAX_BATCH_SIZE != 0)
    return;
  auto& group = groups[atomicAdd(storage, 1)];
  group.expert = expert;
  group.anchor = anchor;
  int count = 0;
  for (int t = first; t < tokens && count < MMVQ_MAX_BATCH_SIZE; ++t) {
    uint32_t mask = 0;
    for (int j = 0; j < experts_used; ++j)
      if (ids[t * experts_used + j] == expert)
        mask |= uint32_t{1} << j;
    if (mask) {
      group.token[count] = t;
      group.slots[count++] = mask;
    }
  }
  for (; count < MMVQ_MAX_BATCH_SIZE; ++count) {
    group.token[count] = 0;
    group.slots[count] = 0;
  }
}


template<ggml_type type, int tokens = 2>
static void launch_moe_grouped(const void* gate, const void* up,
                               const block_q8_1* input, const int32_t* groups,
                               float* output, int k, int rows, int n_tokens,
                               int experts_used, int input_stride,
                               hipStream_t stream) {
  if (n_tokens == tokens) {
    // Q4_K splits groups across two launches from three tokens on, so most
    // of a block row per slot would only read a group header and exit. Two
    // block rows walk each launch's anchor list instead. Two tokens keep one
    // block row per slot.
    constexpr bool split = type == GGML_TYPE_Q4_K && tokens >= 3;
    constexpr int kListRows = 2;
    const int anchors = tokens * experts_used;
    const int32_t* lists = split ? groups + anchors * (tokens + 1) : nullptr;
    const dim3 grid((rows + 1) / 2,
                    split ? std::min(kListRows, anchors) : anchors);
    mul_mat_vec_moe_grouped<type, tokens><<<grid, 64, 0, stream>>>(
        gate, up, input, groups, lists, output, k, rows, experts_used,
        input_stride);
    if constexpr (split) {
      mul_mat_vec_moe_grouped<type, tokens, true><<<grid, 64, 0, stream>>>(
          gate, up, input, groups, lists + anchors + 1, output, k, rows,
          experts_used, input_stride);
    }
  } else if constexpr (tokens < MMVQ_MAX_BATCH_SIZE) {
    launch_moe_grouped<type, tokens + 1>(gate, up, input, groups, output, k,
                                         rows, n_tokens, experts_used,
                                         input_stride, stream);
  } else {
    GGML_ABORT("invalid gated vector batch width");
  }
}

template <int tokens>
static void launch_q8_one_wave(const void* weights, const block_q8_1* input,
                               float* output, int k, int rows,
                               int input_stride, hipStream_t stream) {
  if constexpr (tokens > 1) {
    mul_mat_vec_q8<tokens, false, 1, false, true><<<rows, 32, 0, stream>>>(
        weights, nullptr, input, output, k, rows, input_stride);
  } else {
    mul_mat_vec_q8<tokens, false><<<rows, 32, 0, stream>>>(
        weights, nullptr, input, output, k, rows, input_stride);
  }
}

void mul_mat_vec_q8_one_wave(const void* weights, const block_q8_1* input,
                             float* output, int k, int rows, int tokens,
                             int input_stride, hipStream_t stream) {
  switch (tokens) {
    case 1:
      launch_q8_one_wave<1>(weights, input, output, k, rows, input_stride,
                            stream);
      break;
    case 2:
      launch_q8_one_wave<2>(weights, input, output, k, rows, input_stride,
                            stream);
      break;
    case 3:
      launch_q8_one_wave<3>(weights, input, output, k, rows, input_stride,
                            stream);
      break;
    case 4:
      launch_q8_one_wave<4>(weights, input, output, k, rows, input_stride,
                            stream);
      break;
    default:
      GGML_ABORT("invalid one-wave batch width");
  }
}

template <int tokens>
static void launch_q8_ahead_n(const void* weights, const block_q8_1* input,
                              float* output, int k, int rows,
                              int input_stride, hipStream_t stream) {
  if constexpr (tokens <= 4) {
    // Four steps ahead measured fastest on Qwen4's mixer and router rows
    // (2, 8 and 16 steps were slower).
    mul_mat_vec_q8_ahead_n<tokens, 4><<<rows, 32, 0, stream>>>(
        weights, input, output, k, rows, input_stride);
  }
}

// HC up has ten Q8 blocks per row. Preserve the 32-lane reduction tree
// and the main-then-tail FMA for lanes 0..7. Fetch both weight fragments
// up front and reuse one copy of the activation across independent rows.
template<int tokens, int waves>
__launch_bounds__(32 * waves, 1) static __global__
    void up33(const block_q8_0* __restrict__ weights,
              const block_q8_1* __restrict__ input,
              float* __restrict__ output, int stride) {
  static_assert(QI8_0 == 8 && VDR_Q8_0_Q8_1_MMVQ == 2 && QK8_0 == 32);
  static_assert(10240 % waves == 0);
  const int tid = threadIdx.x;
  const int row = blockIdx.x * waves + (tid >> 5);
  const int lane = tid & 31;
  const int kb = lane >> 2;
  const int base = 2 * (lane & 3);
  const block_q8_0* w = weights + row * 10 + kb;
  const int v0 = get_int_b2(w->qs, base);
  const int v1 = get_int_b2(w->qs, base + 1);
  const half d = w->d;
  int v2 = 0, v3 = 0;
  half dt = d;
  if (lane < 8) {
    v2 = get_int_b2(w[8].qs, base);
    v3 = get_int_b2(w[8].qs, base + 1);
    dt = w[8].d;
  }
  __shared__ int words[tokens][80];
  __shared__ float scale[tokens][10];
  for (int i = tid; i < tokens * 80; i += 32 * waves) {
    const int t = i / 80, j = i % 80;
    const block_q8_1& x = input[t * stride + (j >> 3)];
    words[t][j] = get_int_b4(x.qs, j & 7);
    if ((j & 7) == 0)
      scale[t][j >> 3] = __half2float(__low2half(x.ds));
  }
  __syncthreads();
  float sum[tokens];
#pragma unroll
  for (int t = 0; t < tokens; ++t) {
    const int* x = words[t] + 2 * lane;
    int dot = ggml_hip_dp4a(v0, x[0], 0);
    dot = ggml_hip_dp4a(v1, x[1], dot);
    const float p = Q8Materialize(__half2float(d) * static_cast<float>(dot));
    sum[t] = Q8Materialize(__builtin_fmaf(p, scale[t][kb], 0.0f));
    if (lane < 8) {
      int tail = ggml_hip_dp4a(v2, x[64], 0);
      tail = ggml_hip_dp4a(v3, x[65], tail);
      const float q = Q8Materialize(__half2float(dt) * static_cast<float>(tail));
      sum[t] = Q8Materialize(__builtin_fmaf(q, scale[t][kb + 8], sum[t]));
    }
  }
  if constexpr (tokens == 1) {
    const float value = warp_reduce_sum<32>(sum[0]);
    if (lane == 0)
      output[row] = value;
  } else {
    constexpr int shift = 5 - ScatterLevels(tokens);
    const float value = scatter_reduce_sum(sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < tokens)
      output[token * 10240 + row] = value;
  }
}

static int Up33Waves() {
  static const int waves = [] {
    const char* v = std::getenv("SUPERROC_FN_UP33");
    if (!v || !v[0] || v[1]) return 0;
    const int n = v[0] == '8' ? 8 : (v[0] == '1' || v[0] == '4') ? 4 : 0;
    if (n)
      std::fprintf(stderr, "SUPERROC_FN_UP33 waves=%d rows=10240 k=320\n", n);
    return n;
  }();
  return waves;
}

// HC UP. Each lane owns 8 quantized values from one block, plus another
// 8 in lanes 0..7. Keep the original 32-lane accumulation order while
// issuing the entire short row before waiting for any products.
struct Mix34Pair { int lo, hi; };
static_assert(sizeof(Mix34Pair) == 8 && sizeof(block_q8_0) == 34);

template<bool aligned>
__device__ __forceinline__ Mix34Pair mix34_weight(
    const block_q8_0* row, int kb, int part) {
  Mix34Pair v;
  if constexpr (!aligned) {
    // The source of an even block's payload is only halfword aligned.
    __builtin_memcpy(&v, row[kb].qs + part * 8, 8);
  } else {
    // Each even/odd pair occupies 68 bytes. Read a naturally aligned
    // 12-byte window. The block payload begins 2 (even) or 4 (odd)
    // bytes into that window. Ends at byte 67 for the last odd part.
    const auto* bytes = reinterpret_cast<const unsigned char*>(row);
    const int odd = kb & 1;
    const int offset = (kb >> 1) * 68 + odd * 32 + part * 8;
    unsigned u[3];
    __builtin_memcpy(u, __builtin_assume_aligned(bytes + offset, 4), 12);
    const unsigned sel = odd ? 0x07060504u : 0x05040302u;
    v.lo = static_cast<int>(__builtin_amdgcn_perm(u[1], u[0], sel));
    v.hi = static_cast<int>(__builtin_amdgcn_perm(u[2], u[1], sel));
  }
  return v;
}

template<int tokens, bool aligned>
__launch_bounds__(32, 1) static __global__
    void mix34(const block_q8_0* __restrict__ weights,
               const block_q8_1* __restrict__ input,
               float* __restrict__ output, int stride) {
  static_assert(QI8_0 == 8 && VDR_Q8_0_Q8_1_MMVQ == 2 && QK8_0 == 32);
  const int lane = threadIdx.x;
  const int kb = lane >> 2, part = lane & 3;
  const block_q8_0* w = weights + blockIdx.x * 10;
  Mix34Pair v[2], u[2][tokens];
  half dw[2], dx[2][tokens];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (!i || lane < 8) {
      const int b = kb + i * 8;
      v[i] = mix34_weight<aligned>(w, b, part);
      dw[i] = w[b].d;
#pragma unroll
      for (int t = 0; t < tokens; ++t) {
        const block_q8_1& a = input[t * stride + b];
        dx[i][t] = __low2half(a.ds);
        __builtin_memcpy(&u[i][t], a.qs + part * 8, 8);
      }
    }
  }
  // Compiler scheduling boundary only. No workgroup or LDS dependency.
  __builtin_amdgcn_sched_barrier(0);
  float sum[tokens] = {};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (!i || lane < 8) {
#pragma unroll
      for (int t = 0; t < tokens; ++t) {
        int dot = ggml_hip_dp4a(v[i].lo, u[i][t].lo, 0);
        dot = ggml_hip_dp4a(v[i].hi, u[i][t].hi, dot);
        const float p = Q8Materialize(__half2float(dw[i]) * static_cast<float>(dot));
        sum[t] = Q8Materialize(__builtin_fmaf(p, __half2float(dx[i][t]), sum[t]));
      }
    }
  }
  if constexpr (tokens == 1) {
    const float value = warp_reduce_sum<32>(sum[0]);
    if (lane == 0)
      output[blockIdx.x] = value;
  } else {
    constexpr int shift = 5 - ScatterLevels(tokens);
    const float value = scatter_reduce_sum(sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < tokens)
      output[token * 10240 + blockIdx.x] = value;
  }
}

static int Mix34Mode() {
  static const int mode = [] {
    const char* v = std::getenv("SUPERROC_FN_MIX34");
    if (!v || !v[0] || v[1] || (v[0] != '1' && v[0] != '2')) return 0;
    return v[0] - '0';
  }();
  return mode;
}

static void Mix34Mark(int mode) {
  static const bool marked = [mode] {
    std::fprintf(stderr, "SUPERROC_FN_MIX34 mode=%d rows=10240 k=320\n", mode);
    return true;
  }();
  (void)marked;
}

// Qwen4 HC down issues only 256 waves for a long K=8192 row. Additional
// waves own disjoint token groups for the same row. Preserve lane mapping,
// block order and the rounded weight product -> input FMA sequence.
// With Tiled the wave count follows the input count (live, 9 to 32): four
// inputs a wave, and the last wave takes the last four and stores its own.
template<int N, int Waves, int Ahead, bool Aligned, bool Tiled = false>
__launch_bounds__(Tiled ? 256 : 32 * Waves, 1) static __global__ void q4_hc88(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input, float* __restrict__ output,
    int live = N) {
  constexpr int blocks = 8192 / QK8_0;
  constexpr int cols = (N + Waves - 1) / Waves;
  static_assert(N >= 4 && N <= 8 && blocks == 256);
  static_assert(!Tiled || N % Waves == 0);
  static_assert(VDR_Q8_0_Q8_1_MMVQ == 2 && QI8_0 == 8);
  static_assert(blocks % (8 * Ahead) == 0 && (Waves - 1) * cols < N);
  const int row = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int own = (threadIdx.x >> 5) * cols;
  const int first = Tiled ? min(own, live - cols) : own;
  const int pair = lane & 3;
  const auto* w = weights + row * blocks;
  float sum[cols]{};
#pragma unroll 1
  for (int start = lane >> 2; start < blocks; start += 8 * Ahead) {
    Mix34Pair v[Ahead], u[Ahead][cols];
    half dw[Ahead], dx[Ahead][cols];
#pragma unroll
    for (int j = 0; j < Ahead; ++j) {
      const int b = start + 8 * j;
      v[j] = mix34_weight<Aligned>(w, b, pair);
      dw[j] = w[b].d;
#pragma unroll
      for (int c = 0; c < cols; ++c) {
        // Odd tails may duplicate a valid input lane but never its store.
        const int t = Tiled || first + c < N ? first + c : N - 1;
        const auto& a = input[t * blocks + b];
        __builtin_memcpy(&u[j][c], a.qs + 8 * pair, 8);
        dx[j][c] = __low2half(a.ds);
      }
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < Ahead; ++j) {
#pragma unroll
      for (int c = 0; c < cols; ++c) {
        int dot = ggml_hip_dp4a(v[j].lo, u[j][c].lo, 0);
        dot = ggml_hip_dp4a(v[j].hi, u[j][c].hi, dot);
        const float p = Q8Materialize(__half2float(dw[j]) * float(dot));
        sum[c] = Q8Materialize(__builtin_fmaf(p, __half2float(dx[j][c]), sum[c]));
      }
    }
  }
  constexpr int shift = 5 - ScatterLevels(cols);
  const float result = scatter_reduce_sum(sum, lane);
  const int col = lane >> shift;
  if (!(lane & ((1 << shift) - 1)) && col < cols &&
      (Tiled ? first + col >= own : first + col < N))
    output[(first + col) * 256 + row] = result;
}

template<int N>
static bool q4_launch88(const void* weights, const block_q8_1* input,
                        float* out, hipStream_t stream) {
  static const int mode = [] {
    const char* v = std::getenv("SUPERROC_Q4_DECODE88");
    if (!v || *v < '1' || *v > '4' || v[1]) return 0;
    std::fprintf(stderr,"SUPERROC_Q4_DECODE88 mode=%c n=%d\n", *v, N);
    return *v - '0';
  }();
  const auto* w = static_cast<const block_q8_0*>(weights);
  switch (mode) {
    case 1:
      q4_hc88<N,2,4,false><<<256,64,0,stream>>>(w,input,out);
      break;
    case 2:
      q4_hc88<N,2,2,true><<<256,64,0,stream>>>(w,input,out);
      break;
    case 3:
      q4_hc88<N,1,2,true><<<256,32,0,stream>>>(w,input,out);
      break;
    case 4: {
      constexpr int waves = (N + 1) / 2;
      q4_hc88<N,waves,4,true><<<256,32*waves,0,stream>>>(w,input,out);
      break;
    }
    default: return false;
  }
  return true;
}

template <int tokens>
static void launch_q8(const void* weights, const void* gate, const block_q8_1* input,
                      float* output, int k, int rows, int input_stride, hipStream_t stream) {
    if constexpr (tokens >= 4 && tokens <= 8) {
        if (!gate && k == 8192 && rows == 256 && input_stride == 256 &&
            !(reinterpret_cast<uintptr_t>(weights) & 3u) &&
            q4_launch88<tokens>(weights, input, output, stream)) return;
    }
    if (!gate && k == 320 && rows == 10240 && input_stride >= 10) {
        const int mode = Mix34Mode();
        if (mode == 1) {
            Mix34Mark(mode);
            mix34<tokens, false><<<10240, 32, 0, stream>>>(
                static_cast<const block_q8_0*>(weights), input, output, input_stride);
            return;
        }
        if (mode == 2 && !(reinterpret_cast<uintptr_t>(weights) & 3u)) {
            Mix34Mark(mode);
            mix34<tokens, true><<<10240, 32, 0, stream>>>(
                static_cast<const block_q8_0*>(weights), input, output, input_stride);
            return;
        }
        const int waves = Up33Waves();
        if (waves == 4) {
            up33<tokens, 4><<<10240 / 4, 128, 0, stream>>>(
                static_cast<const block_q8_0*>(weights), input, output, input_stride);
            return;
        }
        if (waves == 8) {
            up33<tokens, 8><<<10240 / 8, 256, 0, stream>>>(
                static_cast<const block_q8_0*>(weights), input, output, input_stride);
            return;
        }
    }
    if (gate && tokens > 1) {
        mul_mat_vec_q8<tokens, true, 1, false, true><<<rows, 32, 0, stream>>>(
            weights, gate, input, output, k, rows, input_stride);
    } else if (gate) {
        mul_mat_vec_q8<tokens, true><<<rows, 32, 0, stream>>>(
            weights, gate, input, output, k, rows, input_stride);
    } else if (tokens == 1 && rows <= 64 && k % (32 * 8 * 20) == 0) {
        // Few rows cannot hide a lane's load latency behind other waves.
        mul_mat_vec_q8_ahead<20><<<rows, 32, 0, stream>>>(weights, input,
                                                          output, k);
    } else if (tokens <= 4 && rows >= 128 && rows <= 1024 &&
               k % (32 * 8 * 8) == 0) {
        // Few waves with long lane chains: issue each lane's loads early.
        launch_q8_ahead_n<tokens>(weights, input, output, k, rows,
                                  input_stride, stream);
    } else if (tokens > 1) {
        mul_mat_vec_q8<tokens, false, 1, false, true><<<rows, 32, 0, stream>>>(
            weights, nullptr, input, output, k, rows, input_stride);
    } else {
        mul_mat_vec_q8<tokens, false><<<rows, 32, 0, stream>>>(
            weights, nullptr, input, output, k, rows, input_stride);
    }
}

template<int waves>
static void launch_q8_batch(const void* weights, const block_q8_1* input,
                            float* output, int k, int rows, int tokens,
                            int input_stride, hipStream_t stream) {
  if (tokens % 8 != 0) {
    mul_mat_vec_q8<8, false, waves, true><<<rows, 32 * waves, 0, stream>>>(
        weights, nullptr, input, output, k, rows, input_stride, tokens);
  } else {
    mul_mat_vec_q8<8, false, waves><<<rows, 32 * waves, 0, stream>>>(
        weights, nullptr, input, output, k, rows, input_stride, tokens);
  }
}

template<int token_tiles>
static void launch_q8_matrix(const void* weights, const block_q8_1* input,
                             float* output, int k, int rows, int tokens,
                             int input_stride, hipStream_t stream) {
  if (tokens == 16 * token_tiles)
    mul_mat_q8_decode_batch<token_tiles, false>
        <<<(rows + 15) / 16, 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
  else
    mul_mat_q8_decode_batch<token_tiles, true>
        <<<(rows + 15) / 16, 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
}

int prepare_q8_decode() {
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(
             &attributes,
             reinterpret_cast<const void*>(mul_mat_vec_q8<1, false>)) ==
                 hipSuccess
             ? 0
             : -2;
}

void mul_mat_vec_q8_dispatch(const void* weights, const void* gate,
                             const block_q8_1* input, float* output, int k,
                             int rows, int tokens, int input_stride,
                             hipStream_t stream) {
  const bool matrix_shape =
      ((k == 2560 || (k == 2048 && tokens >= 128)) && rows >= 1024) ||
      (k == 320 && rows == 10240);
  if (!gate && matrix_shape && tokens > 48 && tokens % 32 == 0) {
    // Independent 32-row tiles retain the cache-invariant arithmetic.
    // Put the tile loop in the grid instead of launching once per tile.
    mul_mat_q8_decode_batch<2, false, true>
        <<<dim3((rows + 15) / 16, tokens / 32), 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, 32);
    return;
  }
  if (!gate && matrix_shape && tokens >= 9 && tokens <= 48) {
    if (tokens <= 16)
      launch_q8_matrix<1>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    else if (tokens <= 32)
      launch_q8_matrix<2>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    else
      launch_q8_matrix<3>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    return;
  }
  GGML_ASSERT(k % QK8_0 == 0 && rows > 0);
  if (tokens > 8) {
    GGML_ASSERT(tokens <= 32 && !gate);
    // Each wave retains the eight-row arithmetic. Adjacent waves work
    // on the same weight row, reusing cache lines across requests.
    if (tokens <= 16) {
      launch_q8_batch<2>(weights, input, output, k, rows, tokens, input_stride,
                          stream);
    } else if (tokens <= 24) {
      launch_q8_batch<3>(weights, input, output, k, rows, tokens, input_stride,
                          stream);
    } else {
      launch_q8_batch<4>(weights, input, output, k, rows, tokens, input_stride,
                          stream);
    }
    return;
  }
  switch (tokens) {
    case 1:
      launch_q8<1>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 2:
      launch_q8<2>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 3:
      launch_q8<3>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 4:
      launch_q8<4>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 5:
      launch_q8<5>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 6:
      launch_q8<6>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 7:
      launch_q8<7>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 8:
      launch_q8<8>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    default:
      GGML_ABORT("invalid vector batch width");
  }
}

bool mul_mat_vec_q8_tiles_dispatch(const void* weights, const void* gate,
                                   const block_q8_1* input, float* output,
                                   int k, int rows, int tokens,
                                   int input_stride, hipStream_t stream) {
  if (tokens <= 8 || tokens > 64 || rows <= 0 || k <= 0 || k % QK8_0 != 0)
    return false;
  const int waves = (tokens + 7) / 8;
  if (gate) {
    mul_mat_vec_q8_tiles<true><<<rows, 32 * waves, 0, stream>>>(
        weights, gate, input, output, k, rows, input_stride, tokens);
  } else if (k == 8192 && rows == 256 && input_stride == 256) {
    // Few rows with long lane chains: four inputs a wave, loads ahead.
    const int groups = (tokens + 31) / 32;
    for (int g = 0, at = 0; g < groups; ++g) {
      const int n = (tokens - at + groups - g - 1) / (groups - g);
      q4_hc88<8, 2, 4, false, true>
          <<<256, 32 * ((n + 3) / 4), 0, stream>>>(
              static_cast<const block_q8_0*>(weights),
              input + static_cast<size_t>(at) * input_stride,
              output + static_cast<size_t>(at) * rows, n);
      at += n;
    }
  } else {
    mul_mat_vec_q8_tiles<false><<<rows, 32 * waves, 0, stream>>>(
        weights, nullptr, input, output, k, rows, input_stride, tokens);
  }
  return true;
}

// Launchers for the dense Q6_K GEMV, mirroring the Q8_0 ones.
template <int tokens>
static void launch_q6_K(const void* weights, const block_q8_1* input,
                        float* output, int k, int rows, int input_stride,
                        hipStream_t stream) {
  // Only the Flash Next target vocabulary shape. Preserve every
  // lane's block order, dot products, FMA chain and reduction.
  static const bool head30 = [] {
    const char* v = std::getenv("SUPERROC_FN_HEAD30");
    return v && v[0] == '1' && !v[1];
  }();
  if (rows == 248320 && k == 2048) {
    static const int mode68 = [] {
      const char* v = std::getenv("SUPERROC_Q4_HEAD68");
      if (!v || *v < '1' || *v > '4' || v[1]) return 0;
      std::fprintf(stderr, "Q4_HEAD68 mode=%c tokens=%d\n", *v, tokens);
      return *v - '0';
    }();
    // Same eight consecutive Q6_K blocks in all cases. Mode 4
    // leaves narrow rows on the original, bandwidth-limited path.
    if (mode68 && (mode68 != 4 || tokens >= 4)) {
      if (mode68 == 1) {
        mul_mat_vec_q6_K<tokens, 1, false, true><<<rows, 32, 0, stream>>>(
            weights, input, output, k, rows, input_stride);
      } else if (mode68 == 2) {
        qfn_q6_head47<tokens, false, 8><<<rows, 32, 0, stream>>>(
            static_cast<const block_q6_K*>(weights), input, output, input_stride);
      } else {
        qfn_q6_head47<tokens, true, 8><<<rows, 32, 0, stream>>>(
            static_cast<const block_q6_K*>(weights), input, output, input_stride);
      }
      return;
    }
  }
  if (head30 && rows == 248320 && k == 2560) {
    static const int head47 = [] {
      const char* v = std::getenv("SUPERROC_FN_HEAD47");
      if (!v || (*v != '1' && *v != '2') || v[1]) return 0;
      std::fprintf(stderr, "SUPERROC_FN_HEAD47 mode=%c tokens=%d\n", *v, tokens);
      return *v - '0';
    }();
    if (head47 == 1) {
      qfn_q6_head47<tokens, false><<<rows, 32, 0, stream>>>(
          static_cast<const block_q6_K*>(weights), input, output, input_stride);
    } else if (head47 == 2) {
      qfn_q6_head47<tokens, true><<<rows, 32, 0, stream>>>(
          static_cast<const block_q6_K*>(weights), input, output, input_stride);
    } else {
      mul_mat_vec_q6_K<tokens, 1, false, true><<<rows, 32, 0, stream>>>(
          weights, input, output, k, rows, input_stride);
    }
    static const bool once = [] {
      std::fprintf(stderr, "SUPERROC_FN_HEAD30 rows=248320 k=2560 tokens=%d\n", tokens);
      return true;
    }();
    (void)once;
    return;
  }
  mul_mat_vec_q6_K<tokens><<<rows, 32, 0, stream>>>(
      weights, input, output, k, rows, input_stride);
}

template<int waves>
static void launch_q6_K_batch(const void* weights, const block_q8_1* input,
                              float* output, int k, int rows, int tokens,
                              int input_stride, hipStream_t stream) {
  if (tokens % 8 != 0) {
    mul_mat_vec_q6_K<8, waves, true><<<rows, 32 * waves, 0, stream>>>(
        weights, input, output, k, rows, input_stride, tokens);
  } else {
    mul_mat_vec_q6_K<8, waves><<<rows, 32 * waves, 0, stream>>>(
        weights, input, output, k, rows, input_stride, tokens);
  }
}

bool mul_mat_vec_q6_K_tiles_dispatch(const void* weights,
                                     const block_q8_1* input, float* output,
                                     int k, int rows, int tokens,
                                     int input_stride, hipStream_t stream) {
  if (tokens <= 8 || tokens > 64 || rows != 248320 || (k != 2048 && k != 2560))
    return false;
  const int threads = 32 * ((tokens + 7) / 8);
  const auto* w = static_cast<const block_q6_K*>(weights);
  if (k == 2048)
    qfn_q6_head47<8, true, 8, true><<<rows, threads, 0, stream>>>(
        w, input, output, input_stride, tokens);
  else
    qfn_q6_head47<8, true, 10, true><<<rows, threads, 0, stream>>>(
        w, input, output, input_stride, tokens);
  return true;
}

void mul_mat_vec_q6_K_dispatch(const void* weights, const block_q8_1* input,
                               float* output, int k, int rows, int tokens,
                               int input_stride, hipStream_t stream) {
  GGML_ASSERT(k % QK_K == 0 && rows > 0);
  if (tokens > 8) {
    GGML_ASSERT(tokens <= 32);
    if (tokens >= 12 && tokens <= 16 && k == 2048 && rows == 248320) {
      const auto* v = std::getenv("SUPERROC_Q4_HEAD129");
      if (v && *v == '1' && !v[1]) {
        static const int once = std::fprintf(stderr, "Q4_HEAD129 paired vocabulary\n");
        (void)once;
        qfn_q6_head47<8, true, 8, true><<<rows, 64, 0, stream>>>(
            static_cast<const block_q6_K*>(weights), input, output, input_stride, tokens);
        return;
      }
    }
    // Each wave retains the eight-row arithmetic. Adjacent waves work
    // on the same weight row, reusing cache lines across requests.
    if (tokens <= 16) {
      launch_q6_K_batch<2>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    } else if (tokens <= 24) {
      launch_q6_K_batch<3>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    } else {
      launch_q6_K_batch<4>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    }
    return;
  }
  switch (tokens) {
    case 1:
      launch_q6_K<1>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 2:
      launch_q6_K<2>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 3:
      launch_q6_K<3>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 4:
      launch_q6_K<4>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 5:
      launch_q6_K<5>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 6:
      launch_q6_K<6>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 7:
      launch_q6_K<7>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 8:
      launch_q6_K<8>(weights, input, output, k, rows, input_stride, stream);
      break;
    default:
      GGML_ABORT("invalid vector batch width");
  }
}

template<ggml_type type, int rows_per_wave = 2>
static void launch_moe(const void* weights, const block_q8_1* input,
                       const int32_t* ids, float* output, int k, int rows,
                       int tokens, int experts_used, int input_stride,
                       hipStream_t stream,
                       const int32_t* dst_slots = nullptr) {
  GGML_ASSERT(k % ggml_blck_size(type) == 0 && rows > 0);
  GGML_ASSERT(tokens > 0);
  const int block_tokens = std::min(tokens, mmvq_moe_max_batch(type));
  const int row_stride = k / ggml_blck_size(type);
  mul_mat_vec_q_moe<type, rows_per_wave>
      <<<dim3((rows + rows_per_wave - 1) / rows_per_wave, experts_used,
              (tokens + block_tokens - 1) / block_tokens),
         dim3(32, block_tokens), 0, stream>>>(
          weights, input, ids, output, k, rows, row_stride, input_stride,
          rows * experts_used, rows * row_stride, rows, tokens, experts_used,
          nullptr, dst_slots);
}

// Rows per wave of a K-quant down projection (test hook; 0 = the default).
static int g_kq_down_rows = 0;
void mmvq_kq_down_rows(int rows) { g_kq_down_rows = rows; }
static bool g_kq_down_sort = true;
void mmvq_kq_down_sort(bool on) { g_kq_down_sort = on; }
bool mmvq_kq_down_sorted() { return g_kq_down_sort; }

/// A K-quant down projection of slot rows (k <= 640, one expert per row): the
/// input is so short that a wave of two rows spends most of its time starting
/// up. Wider row tiles read the same input once for more weight rows; every
/// row keeps its own sum in the same order, so the values do not change.
template<ggml_type type>
static bool launch_moe_kq_down(const void* weights, const block_q8_1* input,
                               const int32_t* ids, float* output, int k, int rows,
                               int tokens, int experts_used, int input_stride,
                               hipStream_t stream, const int32_t* dst_slots) {
  if (k > 640 || experts_used != 1 || tokens <= 1) return false;
  const int width = g_kq_down_rows != 0 ? g_kq_down_rows : 8;
  switch (width) {
    case 4:
      launch_moe<type, 4>(weights, input, ids, output, k, rows, tokens,
                          experts_used, input_stride, stream, dst_slots);
      return true;
    case 8:
      launch_moe<type, 8>(weights, input, ids, output, k, rows, tokens,
                          experts_used, input_stride, stream, dst_slots);
      return true;
    case 16:
      launch_moe<type, 16>(weights, input, ids, output, k, rows, tokens,
                           experts_used, input_stride, stream, dst_slots);
      return true;
    default:
      launch_moe<type, 2>(weights, input, ids, output, k, rows, tokens,
                          experts_used, input_stride, stream, dst_slots);
      return true;
  }
}

void mul_mat_vec_moe_dispatch(const void* weights, ggml_type type,
                             const block_q8_1* input, const int32_t* ids, float* output,
                             int k, int rows, int tokens, int experts_used,
                             int input_stride, hipStream_t stream,
                             const int32_t* dst_slots) {
    // dst_slots (expert-ordered slot rows) is only used by the down view.
    GGML_ASSERT(!dst_slots || (k <= 640 && experts_used == 1 && tokens > 1));
    switch (type) {
        case GGML_TYPE_Q5_1:
          // Down projection slots have independent inputs. Wider row tiles
          // reuse each short input without changing its dot-product sum.
          if (k == 640 && experts_used == 1 && tokens > 1) {
            if (tokens > 20) {
              launch_moe<GGML_TYPE_Q5_1, 8>(
                  weights, input, ids, output, k, rows, tokens, experts_used,
                  input_stride, stream, dst_slots);
            } else {
              launch_moe<GGML_TYPE_Q5_1, 4>(
                  weights, input, ids, output, k, rows, tokens, experts_used,
                  input_stride, stream, dst_slots);
            }
            break;
          }
            launch_moe<GGML_TYPE_Q5_1>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
          // Down projection slots have independent inputs. Four rows reuse
          // each short input across more weights without changing its sum.
          if (k == 640 && experts_used == 1 && tokens > 1) {
            launch_moe<GGML_TYPE_Q8_0, 4>(weights, input, ids, output, k, rows,
                                          tokens, experts_used, input_stride,
                                          stream, dst_slots);
            break;
          }
            launch_moe<GGML_TYPE_Q8_0>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            if (launch_moe_kq_down<GGML_TYPE_Q4_K>(weights, input, ids, output, k,
                                                  rows, tokens, experts_used,
                                                  input_stride, stream,
                                                  dst_slots)) {
              break;
            }
            launch_moe<GGML_TYPE_Q4_K>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            if (launch_moe_kq_down<GGML_TYPE_Q5_K>(weights, input, ids, output, k,
                                                  rows, tokens, experts_used,
                                                  input_stride, stream,
                                                  dst_slots)) {
              break;
            }
            launch_moe<GGML_TYPE_Q5_K>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            if (launch_moe_kq_down<GGML_TYPE_Q6_K>(weights, input, ids, output, k,
                                                  rows, tokens, experts_used,
                                                  input_stride, stream,
                                                  dst_slots)) {
              break;
            }
            launch_moe<GGML_TYPE_Q6_K>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        default: GGML_ABORT("unsupported vector weight format");
    }
}

void mul_mat_vec_moe_gated(const void* gate, const void* up, ggml_type type,
                           const block_q8_1* input, const int32_t* ids,
                           int32_t* groups, float* output, int k, int rows,
                           int tokens, int experts_used, int input_stride,
                           hipStream_t stream) {
  GGML_ASSERT(tokens > 0 && tokens <= MMVQ_MAX_ROUTED_BATCH);
  if (tokens > MMVQ_MAX_BATCH_SIZE) {
    GGML_ASSERT(type == GGML_TYPE_Q4_K && groups && experts_used <= 32);
    group_moe_batch<<<(tokens * experts_used + 127) / 128, 128, 0, stream>>>(
        ids, groups, tokens, experts_used);
    mul_mat_vec_moe_batch_wave64(gate, up, input, groups, output, k, rows,
                                 experts_used, input_stride, stream);
    return;
  }
  if (tokens > 1) {
    GGML_ASSERT(groups && experts_used <= 32);
    const int anchors = tokens * experts_used;
    GGML_ASSERT(anchors <= kMoeGroupAnchors);
    group_moe_slots<<<1, (anchors + 31) / 32 * 32, 0, stream>>>(
        ids, groups, tokens, experts_used,
        type == GGML_TYPE_Q4_K && tokens >= 3);
    if (type == GGML_TYPE_Q4_K) {
      launch_moe_grouped<GGML_TYPE_Q4_K>(gate, up, input, groups, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream);
    } else if (type == GGML_TYPE_Q8_0) {
      launch_moe_grouped<GGML_TYPE_Q8_0>(gate, up, input, groups, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream);
    } else if (type == GGML_TYPE_Q6_K) {
      launch_moe_grouped<GGML_TYPE_Q6_K>(gate, up, input, groups, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream);
    } else {
      GGML_ASSERT(type == GGML_TYPE_Q5_K);
      launch_moe_grouped<GGML_TYPE_Q5_K>(gate, up, input, groups, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream);
    }
    return;
  }
  const int row_stride = k / ggml_blck_size(type);
  const dim3 grid((rows + 1) / 2, experts_used);
  const dim3 block(32, 2);
  if (type == GGML_TYPE_Q4_K) {
    mul_mat_vec_q_moe<GGML_TYPE_Q4_K, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up);
  } else if (type == GGML_TYPE_Q8_0) {
    mul_mat_vec_q_moe<GGML_TYPE_Q8_0, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up);
  } else if (type == GGML_TYPE_Q6_K) {
    mul_mat_vec_q_moe<GGML_TYPE_Q6_K, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up);
  } else {
    GGML_ASSERT(type == GGML_TYPE_Q5_K);
    mul_mat_vec_q_moe<GGML_TYPE_Q5_K, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up);
  }
}

// Single grid with independent row waves. Keep the original vector kernel's
// dynamic K loop, scale ordering, reduction and SwiGLU code in both arms.
template<int ncols_dst, bool has_gate, int token_waves = 1, bool ragged = false,
         bool scatter = false>
__device__ __noinline__ void shared31_row(
    int row31, const void* __restrict__ weights, const void* __restrict__ gate,
    const block_q8_1* __restrict__ input, float* __restrict__ output,
    const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t stride_col_y,
    const uint32_t valid_tokens = ncols_dst) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = token_waves > 1 ? threadIdx.x % 32 : threadIdx.x;
  const int first_token = token_waves > 1 ? threadIdx.x / 32 * ncols_dst : 0;
  const int row = row31;
  const int blocks_per_row = ncols_x / QK8_0;
  const int row_offset = row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[ncols_dst] = {};
  float gate_sum[ncols_dst] = {};
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      // The last wave may contain fewer than eight inputs. Its inactive
      // columns reuse a valid row; their results are never stored.
      const int token =
          ragged ? min(first_token + j, int(valid_tokens) - 1) : first_token + j;
      sum[j] += vec_dot_q8_0_q8_1(
          weights, input + token * stride_col_y + kbx,
          row_offset + kbx, kqs);
      if constexpr (has_gate) {
        gate_sum[j] += vec_dot_q8_0_q8_1(gate, input + j * stride_col_y + kbx,
                                         row_offset + kbx, kqs);
      }
    }
  }
  if constexpr (scatter) {
    static_assert(token_waves == 1 && !ragged);
    constexpr int shift = 5 - ScatterLevels(ncols_dst);
    // Both reductions run on the full wave; only the stores are per lane.
    float value = scatter_reduce_sum(sum, lane);
    float gate_value = 0.0f;
    if constexpr (has_gate)
      gate_value = scatter_reduce_sum(gate_sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < ncols_dst) {
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_value);
      output[token * nrows_x + row] = value;
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = warp_reduce_sum<32>(sum[j]);
    if constexpr (has_gate)
      gate_sum[j] = warp_reduce_sum<32>(gate_sum[j]);
    if (lane == 0 && (token_waves == 1 || first_token + j < valid_tokens)) {
      float value = sum[j];
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_sum[j]);
      output[(first_token + j) * nrows_x + row] = value;
    }
  }
}

template<int N>
__launch_bounds__(32, 1) static __global__ void q8_router_shared31(
    const block_q8_0* __restrict__ router, const block_q8_0* __restrict__ up,
    const block_q8_0* __restrict__ gate, const block_q8_1* __restrict__ x,
    float* __restrict__ logits, float* __restrict__ activated,
    uint32_t k, uint32_t stride) {
  const int row = blockIdx.x;
  if (row < 513) {
    shared31_row<N, false, 1, false, (N > 1)>(
        row, router, nullptr, x, logits, k, 513, stride);
  } else {
    shared31_row<N, true, 1, false, (N > 1)>(
        row - 513, up, gate, x, activated, k, 640, stride);
  }
}

template<int N = 1>
static void launch_router_shared31(const void* router, const void* up,
                                   const void* gate, const void* x,
                                   float* logits, float* activated,
                                   int n, hipStream_t stream) {
  if (n == N) {
    q8_router_shared31<N><<<1153, 32, 0, stream>>>(
        static_cast<const block_q8_0*>(router), static_cast<const block_q8_0*>(up),
        static_cast<const block_q8_0*>(gate), static_cast<const block_q8_1*>(x),
        logits, activated, 2560, GGML_PAD(2560, MATRIX_ROW_PADDING) / QK8_1);
  } else if constexpr (N < 8) {
    launch_router_shared31<N+1>(router, up, gate, x, logits, activated, n, stream);
  }
}

// One Q8 row, or a gate and an up row with their SwiGLU, for one to eight
// inputs. As in mul_mat_vec_q8_ahead_n, a lane loads `Steps` of its blocks for
// every input before the first product. Blocks, products and the activation are
// those of mul_mat_vec_q8. This file is built with -ffast-math, so there the
// compiler picks the order of the sums: the order here is written to match the
// one it picked, and projection_ops_test compares both bit for bit. A new
// compiler can pick another one, and then that test fails.
template<int N, int Steps, bool Gated>
__device__ __forceinline__ void q8_row_ahead(
    const block_q8_0* __restrict__ w, const block_q8_0* __restrict__ g,
    const block_q8_1* __restrict__ x, float* __restrict__ out, int blocks,
    int rows, uint32_t stride) {
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int next = vdr * 32 / QI8_0;
  constexpr int M = Gated ? 2 : 1;
  const int lane = threadIdx.x;
  const int kqs = vdr * (lane % (QI8_0 / vdr));
  float sum[M][N] = {};
  for (int kb = lane / (QI8_0 / vdr); kb < blocks; kb += Steps * next) {
    int v[M][Steps][vdr];
    half dw[M][Steps];
    int u[N][Steps][vdr];
    half dx[N][Steps];
#pragma unroll
    for (int s = 0; s < Steps; ++s) {
      const int b = kb + s * next;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const block_q8_0* q = (m ? g : w) + b;
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          v[m][s][i] = get_int_b2(q->qs, kqs + i);
        dw[m][s] = q->d;
      }
#pragma unroll
      for (int j = 0; j < N; ++j) {
        const block_q8_1* y = x + j * stride + b;
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          u[j][s][i] = get_int_b4(y->qs, kqs + i);
        dx[j][s] = __low2half(y->ds);
      }
    }
#pragma unroll
    for (int s = 0; s < Steps; ++s) {
#pragma unroll
      for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
          int sumi = 0;
#pragma unroll
          for (int i = 0; i < vdr; ++i)
            sumi = ggml_hip_dp4a(v[m][s][i], u[j][s][i], sumi);
          // mul_mat_vec_q8 multiplies a gate product by the input's scale
          // first, every other product by the weight's.
          const half first = m ? dx[j][s] : dw[m][s];
          const half second = m ? dw[m][s] : dx[j][s];
          const float p =
              Q8Materialize(__half2float(first) * static_cast<float>(sumi));
          sum[m][j] =
              Q8Materialize(__builtin_fmaf(p, __half2float(second), sum[m][j]));
        }
      }
    }
  }
  constexpr int shift = N > 1 ? 5 - ScatterLevels(N) : 5;
  float value, gate = 0.0f;
  if constexpr (N > 1) {
    value = scatter_reduce_sum(sum[0], lane);
    if constexpr (Gated)
      gate = scatter_reduce_sum(sum[1], lane);
  } else {
    value = warp_reduce_sum<32>(sum[0][0]);
    if constexpr (Gated)
      gate = warp_reduce_sum<32>(sum[1][0]);
  }
  const int token = lane >> shift;
  if ((lane & ((1 << shift) - 1)) == 0 && token < N) {
    if constexpr (Gated)
      value = Q8Materialize(value * gate) / (1.0f + expf(-gate));
    out[token * rows] = value;
  }
}

// The router and the gated shared expert of the 2048-wide profile (257 and
// 512 rows) in one launch: neither fills the device alone, together they do.
template<int N, int Steps>
__launch_bounds__(32, 1) static __global__ void q8_router_shared20(
    const block_q8_0* __restrict__ router, const block_q8_0* __restrict__ up,
    const block_q8_0* __restrict__ gate, const block_q8_1* __restrict__ x,
    float* __restrict__ logits, float* __restrict__ activated,
    uint32_t stride) {
  constexpr int blocks = 2048 / QK8_0;
  const int row = blockIdx.x;
  if (row < 257)
    q8_row_ahead<N, Steps, false>(router + row * blocks, nullptr, x,
                                  logits + row, blocks, 257, stride);
  else
    q8_row_ahead<N, Steps, true>(up + (row - 257) * blocks,
                                 gate + (row - 257) * blocks, x,
                                 activated + (row - 257), blocks, 512, stride);
}

template<int N = 1>
static void launch_router_shared20(const block_q8_0* router,
                                   const block_q8_0* up, const block_q8_0* gate,
                                   const block_q8_1* x, float* logits,
                                   float* activated, int n,
                                   hipStream_t stream) {
  if (n == N) {
    // Longer read-ahead at five rows and more takes more registers than the
    // 769 waves of the launch leave.
    q8_router_shared20<N, (N <= 4 ? 4 : 2)><<<769, 32, 0, stream>>>(
        router, up, gate, x, logits, activated,
        GGML_PAD(2048, MATRIX_ROW_PADDING) / QK8_1);
  } else if constexpr (N < 8) {
    launch_router_shared20<N + 1>(router, up, gate, x, logits, activated, n,
                                  stream);
  }
}

// Two grids of 512 rows in one launch. The active matrix and destination
// are uniform for a wave. Reuse the exact out-of-line Q8 projection from
// SHARED31, including its runtime inner dimension and butterfly order.
template<int N>
__launch_bounds__(32, 1) static __global__ void q8_kv32(
    const block_q8_0* __restrict__ wk, const block_q8_0* __restrict__ wv,
    const block_q8_1* __restrict__ x, float* __restrict__ key,
    float* __restrict__ value, uint32_t k, uint32_t stride) {
  const int row = blockIdx.x;
  const bool v = blockIdx.y != 0;
  shared31_row<N, false, 1, false, (N > 1)>(
      row, v ? wv : wk, nullptr, x, v ? value : key, k, 512, stride);
}

template<int N = 1>
static void launch_kv32(const void* wk, const void* wv, const void* x,
                        float* key, float* value, int n, hipStream_t stream) {
  if (n == N) {
    q8_kv32<N><<<dim3(512, 2), 32, 0, stream>>>(
        static_cast<const block_q8_0*>(wk), static_cast<const block_q8_0*>(wv),
        static_cast<const block_q8_1*>(x), key, value, 2560,
        GGML_PAD(2560, MATRIX_ROW_PADDING) / QK8_1);
  } else if constexpr (N < 8) {
    launch_kv32<N+1>(wk, wv, x, key, value, n, stream);
  }
}


// Same per-lane block sequence, Q8 dot and reduction as shared31_row.
// Each 4-lane group issues one aligned 32-byte payload read per block.
template<int N, int K, int Rows>
__launch_bounds__(32, 1) static __global__ void q8_attn48(
    const int2* __restrict__ w, const int2* __restrict__ wv,
    const block_q8_1* __restrict__ x, float* __restrict__ out,
    float* __restrict__ value) {
  constexpr int blocks = K / QK8_0;
  constexpr int stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  static_assert(VDR_Q8_0_Q8_1_MMVQ == 2 && QI8_0 == 8);
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const bool v = Rows == 512 && blockIdx.y != 0;
  const int2* codes = v ? wv : w;
  float* dest = v ? value : out;
  const auto* scales = reinterpret_cast<const half*>(codes + Rows * blocks * 4);
  const int pair = lane % 4;
  float sum[N]{};
#pragma unroll 2
  for (int b = lane / 4; b < blocks; b += 8) {
    const int index = row * blocks + b;
    const int2 word = codes[index * 4 + pair];
    const int weight[] = {word.x, word.y};
    const float scale = scales[index];
#pragma unroll
    for (int j = 0; j < N; ++j) {
      const auto* input = x + stride * j + b;
      const int act[] = {get_int_b4(input->qs, pair * 2),
                         get_int_b4(input->qs, pair * 2 + 1)};
      sum[j] += vec_dot_q8_0_q8_1_impl<float, 2>(
          weight, act, scale, __low2half(input->ds));
    }
  }
  if constexpr (N > 1) {
    constexpr int shift = 5 - ScatterLevels(N);
    const float result = scatter_reduce_sum(sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < N)
      dest[token * Rows + row] = result;
  } else {
    const float result = warp_reduce_sum<32>(sum[0]);
    if (!lane) dest[row] = result;
  }
}

template<int N = 1>
static void launch_attn48(const int2* w, const int2* wv, const block_q8_1* x,
                          float* out, float* value, int n, hipStream_t stream) {
  if (n == N) {
    if (wv)
      q8_attn48<N, 2560, 512><<<dim3(512, 2), 32, 0, stream>>>(w, wv, x, out, value);
    else
      q8_attn48<N, 6144, 2560><<<2560, 32, 0, stream>>>(w, nullptr, x, out, nullptr);
  } else if constexpr (N < 8) {
    launch_attn48<N + 1>(w, wv, x, out, value, n, stream);
  }
}

}  // namespace qfn_mmq

extern "C" int qfn_mmq_router_shared31(const void* router, const void* up,
                                        const void* gate, const void* x,
                                        float* logits, float* activated, int n,
                                        hipStream_t stream) {
  if (!router || !up || !gate || !x || !logits || !activated || n < 1 || n > 8)
    return -1;
  qfn_mmq::launch_router_shared31(router, up, gate, x, logits, activated, n, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qfn_mmq_router_shared20(const void* router, const void* up,
                                        const void* gate, const void* x,
                                        float* logits, float* activated, int n,
                                        hipStream_t stream) {
  if (!router || !up || !gate || !x || !logits || !activated || n < 1 || n > 8)
    return -1;
  using qfn_mmq::block_q8_0;
  qfn_mmq::launch_router_shared20(
      static_cast<const block_q8_0*>(router), static_cast<const block_q8_0*>(up),
      static_cast<const block_q8_0*>(gate),
      static_cast<const qfn_mmq::block_q8_1*>(x), logits, activated, n, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qfn_mmq_kv32(const void* wk, const void* wv, const void* x,
                            float* key, float* value, int n, hipStream_t stream) {
  if (!wk || !wv || !x || !key || !value || key == value || n < 1 || n > 8)
    return -1;
  qfn_mmq::launch_kv32(wk, wv, x, key, value, n, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qfn_mmq_attn48(const void* w, const void* wv, const void* x,
                    float* out, float* value, int n, hipStream_t stream) {
  if (!w || !x || !out || n < 1 || n > 8 || out == value ||
      (wv == nullptr) != (value == nullptr) ||
      (reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(wv)) % 8)
    return -1;
  qfn_mmq::launch_attn48(static_cast<const int2*>(w), static_cast<const int2*>(wv),
                         static_cast<const qfn_mmq::block_q8_1*>(x), out, value, n, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
