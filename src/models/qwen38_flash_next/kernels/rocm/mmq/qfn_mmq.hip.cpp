// SPDX-License-Identifier: MIT
// HIP adapters for the llama.cpp-derived quantized kernels. See VENDOR.md.
#include "qfn_mmq_prelude.h"
#include "../hc48.hpp"
#include "../routed_codes.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"
namespace qfn_mmq {
#include "qfn_mmq.h"
#include "common.hpp"
#include "mmq.hpp"
#include "mmvq.hpp"
#include "quantize.hpp"
#include "mmid.hpp"
static int g_routed_max_expert_rows = 0;
static int g_routed_tile_cols = 0;
static int prepare_decode_kernels();
static constexpr int kZeroIds = 1024;
static int32_t* g_zero_ids = nullptr;
extern "C" int qfn_mmq_init(int device) {
    if (device < 0) {
        fprintf(stderr, "qfn_mmq_init: invalid device %d\n", device);
        return -1;
    }
    ggml_hip_set_device(device);

    const auto & info = ggml_hip_info();
    if (info.device_count == 0) {
        fprintf(stderr, "qfn_mmq_init: no HIP devices found\n");
        return -1;
    }
    if (device >= info.device_count) {
        fprintf(stderr, "qfn_mmq_init: device %d out of range (have %d)\n",
                device, info.device_count);
        return -1;
    }

    // One expert slot of id 0 per row lets the routed vector kernel run a
    // dense projection (qfn_mmq_kquant_dense_vec_preq). Allocated here, never
    // inside a captured graph.
    if (g_zero_ids == nullptr) {
        if (hipMalloc(&g_zero_ids, kZeroIds * sizeof(int32_t)) != hipSuccess ||
            hipMemset(g_zero_ids, 0, kZeroIds * sizeof(int32_t)) != hipSuccess) {
            fprintf(stderr, "qfn_mmq_init: zero id buffer allocation failed\n");
            g_zero_ids = nullptr;
            return -1;
        }
    }
    return prepare_decode_kernels();
}

extern "C" void qfn_mmq_set_routed_max_expert_rows(int rows) {
    g_routed_max_expert_rows = rows > 0 ? rows : 0;
}

extern "C" void qfn_mmq_set_routed_tile_cols(int cols) {
    g_routed_tile_cols = cols > 0 ? cols : 0;
}

extern "C" int qfn_mmq_routed_tile_cols_for_counts(
        const unsigned int *counts, int n_experts) {

    if (!counts || n_experts <= 0) return 0;
    constexpr int kPanel = 16;
    int best_cols = 0;
    long long best_cost = 0;
    for (int w = 16; w <= 80; w += 16) {
        long long cost = 0;
        for (int e = 0; e < n_experts; e++) {
            const unsigned int c = counts[e];
            if (c == 0u) continue;
            cost += (long long)((c + (unsigned int)w - 1u) / (unsigned int)w) *
                    (long long)(w + kPanel);
        }
        if (best_cols == 0 || cost < best_cost) {
            best_cols = w;
            best_cost = cost;
        }
    }
    return best_cols;
}

__global__ static void qfn_mmq_sanitize_f32_kernel(float *p, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = p[i];
    if (!isfinite(v)) p[i] = 0.0f;
}

static void qfn_mmq_sanitize_f32(float *p, uint64_t n, hipStream_t stream) {
    if (!p || n == 0) return;
    qfn_mmq_sanitize_f32_kernel<<<(unsigned)((n + 255u) / 256u), 256, 0, stream>>>(p, n);
}

ggml_backend_hip_context * get_ctx_for_device(int device) {
    static std::unique_ptr<ggml_backend_hip_context> cached[GGML_HIP_MAX_DEVICES];
    if (device < 0 || device >= GGML_HIP_MAX_DEVICES) return nullptr;
    if (!cached[device]) {
        cached[device] = std::make_unique<ggml_backend_hip_context>(device);
    }
    return cached[device].get();
}

template <ggml_type type>
int qfn_mmq_dense_impl(
        const char  * tag,
        const void  * W,
        const float * X_f32,
        float       * out_f32,
        int           M,
        int           N,
        int           K,
        hipStream_t  stream) {

    if (!W || !X_f32 || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (K <= 0 || M <= 0 || N <= 0) {
        fprintf(stderr, "%s: bad shape M=%d N=%d K=%d\n", tag, M, N, K);
        return -1;
    }
    if (K % 32 != 0) {

        fprintf(stderr, "%s: K=%d must be a multiple of 32\n", tag, K);
        return -1;
    }

    const int dev = ggml_hip_get_device();
    const int cc  = ggml_hip_info().devices[dev].cc;

    ggml_backend_hip_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get HIP context for device %d\n", tag, dev);
        return -1;
    }

    const int64_t ne00         = K;
    const int64_t ne10_padded  = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const int64_t ne11         = N;
    const int64_t ne12         = 1;
    const int64_t ne13         = 1;

    const size_t y_block_size = sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = 4 * QK8_1;
    const size_t nbytes_src1_q8_1 =
        ne13 * ne12 * ne11 * ne10_padded * y_block_size /
            y_values_per_block +
        get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);

    ggml_hip_pool_alloc<char> src1_q8_1_pool(ctx->pool(), nbytes_src1_q8_1);
    char *src1_q8_1 = src1_q8_1_pool.get();

        quantize_mmq_q8_1_hip(
            X_f32, nullptr, (void *)src1_q8_1,
            type, K, (int64_t)K, 0, 0,
            ne10_padded, ne11, ne12, ne13,
            stream);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: quantize failed: %s\n", tag, hipGetErrorString(err));
        return -2;
    }

    const int64_t blck   = ggml_blck_size(type);
    const int64_t s01    = (int64_t)K / blck;
    const int64_t s1     = (int64_t)M;
    const int64_t s12    = ne11 * ne10_padded * y_block_size /
                           (y_values_per_block * sizeof(int));
    const int64_t s13    = ne12 * s12;

    const bool use_stream_k = false;

    mmq_args args = {
        (const char *)W,
        type,
        (const int *)src1_q8_1,
        nullptr,
        nullptr,
        out_f32,
        ne00,    (int64_t)M,    ne11,
        s01,ne11,          s1,
        1,   1,
        0, s12, 0,
        1,    1,
        0, s13, 0,
        use_stream_k,
        ne11,
    };
    const bool inline_sanitize =
        type == GGML_TYPE_Q8_0 && !use_stream_k;
    args.sanitize_output = inline_sanitize;

    mul_mat_q_case<type>(*ctx, args, stream);

    err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: mul_mat_q_case launch failed: %s\n", tag, hipGetErrorString(err));
        return -3;
    }
    if (!inline_sanitize) {
        qfn_mmq_sanitize_f32(out_f32, (uint64_t)M * (uint64_t)N, stream);
    }
    return 0;
}

extern "C" int qfn_mmq_q8_0_dense(
        const void * W, const float * X, float * out,
        int M, int N, int K, hipStream_t stream) {
    return qfn_mmq_dense_impl<GGML_TYPE_Q8_0>("qfn_mmq_q8_0_dense", W, X, out, M, N, K, stream);
}

extern "C" int qfn_mmq_kquant_dense(int weight_type, const void* W,
                                    const float* X, float* out, int M, int N,
                                    int K, hipStream_t stream) {
    constexpr const char* tag = "qfn_mmq_kquant_dense";
    if (K % QK_K != 0) {
        fprintf(stderr, "%s: K=%d is not a whole K-quant block\n", tag, K);
        return -1;
    }
    switch (static_cast<ggml_type>(weight_type)) {
        case GGML_TYPE_Q4_K:
            return qfn_mmq_dense_impl<GGML_TYPE_Q4_K>(tag, W, X, out, M, N, K, stream);
        case GGML_TYPE_Q5_K:
            return qfn_mmq_dense_impl<GGML_TYPE_Q5_K>(tag, W, X, out, M, N, K, stream);
        case GGML_TYPE_Q6_K:
            return qfn_mmq_dense_impl<GGML_TYPE_Q6_K>(tag, W, X, out, M, N, K, stream);
        default:
            fprintf(stderr, "%s: unsupported weight type %d\n", tag, weight_type);
            return -1;
    }
}

template <ggml_type type>
int qfn_mmq_moe_impl(
        const char    * tag,
        const void    * W,
        const float   * X_f32,
        const int32_t * ids,
        float         * out_f32,
        int             M,
        int             K,
        int             n_tokens,
        int             n_experts,
        int             n_expert_used,
        hipStream_t    stream,
        const void * W_b = nullptr, float *out_b = nullptr) {

    if (!W || !X_f32 || !ids || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 || n_expert_used <= 0) {
        fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n",
                tag, M, K, n_tokens, n_experts, n_expert_used);
        return -1;
    }
    if (K % 32 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 32\n", tag, K);
        return -1;
    }
    if (n_expert_used > n_experts) {
        fprintf(stderr, "%s: n_expert_used=%d > n_experts=%d\n", tag, n_expert_used, n_experts);
        return -1;
    }

    const int dev = ggml_hip_get_device();
    const int cc  = ggml_hip_info().devices[dev].cc;

    ggml_backend_hip_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get HIP context for device %d\n", tag, dev);
        return -1;
    }

    const int64_t ne_get_rows  = (int64_t)n_tokens * n_expert_used;
    const int64_t ne00         = K;
    const int64_t ne10_padded  = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const int64_t ne11         = 1;
    const int64_t ne12         = n_tokens;
    const int64_t blck         = ggml_blck_size(type);
    const int64_t s01          = (int64_t)K / blck;
    const int64_t s02          = (int64_t)M * s01;

    ggml_hip_pool_alloc<int32_t> ids_src1(ctx->pool(), ne_get_rows);
    ggml_hip_pool_alloc<int32_t> ids_dst(ctx->pool(), ne_get_rows);
    ggml_hip_pool_alloc<int32_t> expert_bounds(ctx->pool(), n_experts + 1);

    hipMemsetAsync(ids_src1.get(), 0, ne_get_rows * sizeof(int32_t), stream);
    hipMemsetAsync(ids_dst.get(),  0, ne_get_rows * sizeof(int32_t), stream);

    const int si1  = n_expert_used;
    const int sis1 = 1;

    ggml_hip_launch_mm_ids_helper(
        ids, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
        n_experts, n_tokens, n_expert_used, (int)ne11, si1, sis1, stream);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: mm_ids_helper failed: %s\n", tag, hipGetErrorString(err));
        return -2;
    }

    const size_t y_block_size = sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = 4 * QK8_1;
    const size_t nbytes_src1_q8_1 =
        ne_get_rows * ne10_padded * y_block_size / y_values_per_block +
        get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
    ggml_hip_pool_alloc<char> src1_q8_1(ctx->pool(), nbytes_src1_q8_1);

    const int64_t s11_src = (int64_t)K;
    const int64_t s12_src = (int64_t)K * ne11;
    const int64_t s13_src = (int64_t)K * ne11 * ne12;

        quantize_mmq_q8_1_hip(
            X_f32, ids_src1.get(), (void *)src1_q8_1.get(),
            type, K, s11_src, s12_src, s13_src,
            ne10_padded, ne_get_rows, 1, 1,
            stream);

    err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: MMQ activation quantize failed: %s\n",
                tag, hipGetErrorString(err));
        return -3;
    }

    const int64_t s1            = (int64_t)M;

    const int64_t s12_mmq = ne11 * ne10_padded * y_block_size /
                            (y_values_per_block * sizeof(int));
    const int64_t s13_mmq = ne12 * s12_mmq;

    const bool use_stream_k = false;

    mmq_args args = {
        (const char *)W,
        type,
        (const int *)src1_q8_1.get(),
        ids_dst.get(),
        expert_bounds.get(),
        out_f32,
        ne00,
        (int64_t)M,
        ne_get_rows,
        s01,
        ne_get_rows,
        s1,
        (int64_t)n_experts,
        (int64_t)n_experts,
        s02,
        s12_mmq,
        (int64_t)0,
        1,
        1,
        0,
        s13_mmq,
        0,
        use_stream_k,
        W_b ? n_tokens : ne_get_rows,
        nullptr,
        0,
    };

    args.ncols_grid_max =
        g_routed_max_expert_rows > 0 &&
        (int64_t)g_routed_max_expert_rows < ne_get_rows
            ? (int64_t)g_routed_max_expert_rows
            : 0;
    args.mmq_x_request = g_routed_tile_cols;

    mul_mat_q_case<type>(*ctx, args, stream);
    if (W_b) {
        args.x = static_cast<const char *>(W_b);
        args.dst = out_b;
        mul_mat_q_case<type>(*ctx, args, stream);
    }

    err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: mul_mat_q_case (moe) launch failed: %s\n", tag, hipGetErrorString(err));
        return -4;
    }

    return 0;
}

// One lane owns one activation scale. The two nibbles in each byte
// belong to the first and second groups of sixteen, respectively.
template<int Q>
__device__ inline float routed_dot32(const uint32_t* w, int j,
                                     const block_q8_1& x) {
  using namespace routed_codes;
  constexpr bool native = Q == kIQ4XS;
  constexpr int table = native ? kPackedIQ4 : Q;
  const uint32_t* codes = w + (native ? 2 : 0) + 4 * j;
  int lo = 0, hi = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t q = codes[i];
    lo = ggml_hip_dp4a(PackedFour<table>(q), get_int_b4(x.qs, i), lo);
    hi = ggml_hip_dp4a(PackedFour<table>(q >> 4), get_int_b4(x.qs, i + 4), hi);
  }
  float base;
  int sum;
  if constexpr (native) {
    const int scale = ((w[1] >> (4 * j)) & 15) |
                      (((w[0] >> (16 + 2 * j)) & 3) << 4);
    base = __half2float(__ushort_as_half(static_cast<unsigned short>(w[0])));
    sum = (lo + hi) * (scale - 32);
  } else if constexpr (Q == kPackedQ2) {
    base = __uint_as_float(w[32 + j / 2]);
    sum = lo + hi;
  } else {
    const uint32_t scales = w[32 + j / 2] >> (16 * (j & 1));
    sum = lo * static_cast<int8_t>(scales) + hi * static_cast<int8_t>(scales >> 8);
    base = __uint_as_float(w[36]);
  }
  return float(sum) * (base * __low2float(x.ds));
}

template<int Q, bool Pair>
__global__ void routed_vector(const uint32_t* w, const uint32_t* up,
                              const block_q8_1* x, const int32_t* ids,
                              float* out, float* out_up, int m, int k,
                              int used, int stride) {
  constexpr int words = Q == routed_codes::kIQ4XS ? 34 : 37;
  const int slot = blockIdx.y;
  const int expert = ids[slot];
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (row >= m) return;
  float a = 0, b = 0;
  if (expert >= 0) {
    const size_t offset = (size_t(expert) * m + row) * ((k + 255) / 256) * words;
    const block_q8_1* input = x + size_t(slot / used) * stride;
    for (int i = lane; i < k / QK8_1; i += 32) {
      const size_t pos = offset + (i / 8) * words;
      a += routed_dot32<Q>(w + pos, i & 7, input[i]);
      if constexpr (Pair) b += routed_dot32<Q>(up + pos, i & 7, input[i]);
    }
  }
  a = warp_reduce_sum<32>(a);
  if constexpr (Pair) b = warp_reduce_sum<32>(b);
  if (lane == 0) {
    const size_t dst = size_t(slot) * m + row;
    if constexpr (Pair) {
      if (out_up) out_up[dst] = b;
      else a = (a / (1.0f + expf(-a))) * b;
    }
    out[dst] = a;
  }
}

static int routed_vector_launch(int type, const void* w, const void* up,
                                const block_q8_1* x, const int32_t* ids,
                                float* out, float* out_up, int m, int k,
                                int tokens, int used, int stride, hipStream_t stream) {
  using namespace routed_codes;
  const dim3 grid((m + 3) / 4, tokens * used);
  const auto launch = [&](auto kind, auto paired) {
    constexpr int Q = decltype(kind)::value;
    constexpr bool Pair = decltype(paired)::value;
    hipLaunchKernelGGL((routed_vector<Q, Pair>), grid, dim3(128), 0, stream,
                       static_cast<const uint32_t*>(w), static_cast<const uint32_t*>(up),
                       x, ids, out, out_up, m, k, used, stride);
    return hipGetLastError() == hipSuccess ? 0 : -3;
  };
#define ROUTED_VECTOR(Q)                                                \
  case Q:                                                               \
    return up ? launch(std::integral_constant<int, Q>{}, std::true_type{}) \
              : launch(std::integral_constant<int, Q>{}, std::false_type{})
  switch (PackedFamily(type)) {
    ROUTED_VECTOR(kPackedIQ1);
    ROUTED_VECTOR(kPackedIQ2);
    ROUTED_VECTOR(kPackedIQ3XXS);
    ROUTED_VECTOR(kPackedIQ3S);
    ROUTED_VECTOR(kPackedIQ4);
    ROUTED_VECTOR(kPackedQ3);
    ROUTED_VECTOR(kPackedQ2);
    ROUTED_VECTOR(kIQ4XS);
    default: return -1;
  }
#undef ROUTED_VECTOR
}

extern "C" int qfn_mmq_routed_vec_supported(int type, int k) {
  return routed_codes::VectorType(type) && k > 0 &&
         k % (type == routed_codes::kPackedQ2 ? 64 : 256) == 0;
}

static int moe_vector_projection(int weight_type, const void* W,
                                 const float* X_f32, const int32_t* ids,
                                 float* out_f32, int M, int K, int n_tokens,
                                 int n_experts, int n_expert_used,
                                 hipStream_t stream, const void* W_b,
                                 float* out_b, bool gated,
                                 const void* X_q8 = nullptr) {
  constexpr const char* tag = "qfn_mmq_moe_vec";
  const bool routed = routed_codes::VectorType(weight_type);
  // The activation quantizer uses the same Q8_1 layout for every format.
  const auto type = routed ? GGML_TYPE_Q4_K : static_cast<ggml_type>(weight_type);
  if (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K &&
      type != GGML_TYPE_Q5_1 && type != GGML_TYPE_Q8_0 &&
      type != GGML_TYPE_Q6_K) {
    fprintf(stderr, "%s: unsupported weight type %d\n", tag, weight_type);
    return -1;
  }

  if (!W || !(X_f32 || X_q8) || !ids || !out_f32 ||
      (gated ? !W_b : bool(W_b) != bool(out_b))) {
    fprintf(stderr, "%s: null pointer\n", tag);
    return -1;
  }
  if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 ||
      n_expert_used <= 0) {
    fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n", tag,
            M, K, n_tokens, n_experts, n_expert_used);
    return -1;
  }
  const int block = weight_type == routed_codes::kPackedQ2 ? 64 : ggml_blck_size(type);
  if (K % block != 0) {
    fprintf(stderr, "%s: K=%d is not a whole weight block\n", tag, K);
    return -1;
  }
  if (n_expert_used > n_experts) {
    fprintf(stderr, "%s: n_expert_used=%d > n_experts=%d\n", tag, n_expert_used,
            n_experts);
    return -1;
  }
  const int max_gated_rows = type == GGML_TYPE_Q4_K
                                 ? MMVQ_MAX_ROUTED_BATCH
                                 : MMVQ_MAX_BATCH_SIZE;
  if (!routed && gated && (n_tokens > max_gated_rows || n_expert_used > 32 ||
                (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K &&
                 type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q6_K))) {
    fprintf(stderr,
            "%s: gated vector exceeds its format's row or expert limit\n",
            tag);
    return -1;
  }

  const int dev = ggml_hip_get_device();
  ggml_backend_hip_context* ctx = get_ctx_for_device(dev);
  if (!ctx) {
    fprintf(stderr, "%s: failed to get HIP context for device %d\n", tag, dev);
    return -1;
  }

  const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
  const size_t nbytes_q8_1 =
      (size_t)n_tokens * ne10_padded * sizeof(block_q8_1) / QK8_1;
  // The down projection's slot rows are quantized in expert order, so the
  // slots that share an expert read its weights in the same block.
  const bool by_expert =
      !routed && !gated && !W_b && !X_q8 && n_expert_used == 1 && n_tokens > 1 &&
      (((type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0) && K == 640) ||
       (mmvq_kq_down_sorted() && K <= 640 &&
        (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
         type == GGML_TYPE_Q6_K)));
  const size_t group_bytes =
      by_expert ? 2 * size_t(n_tokens) * sizeof(int32_t)
      : !routed && gated && n_tokens > 1
          ? (n_tokens > MMVQ_MAX_BATCH_SIZE
                 ? sizeof(int32_t) +
                       size_t(n_tokens) * n_expert_used * sizeof(MoeBatchGroup)
                 : size_t(mmvq_moe_group_ints(n_tokens, n_expert_used)) *
                       sizeof(int32_t))
          : 0;
  // A caller-quantized input (the same rows quantize_row_q8_1 writes) only
  // needs the pool for the gated route's expert groups.
  const size_t input_bytes = X_q8 ? 0 : nbytes_q8_1;
  ggml_hip_pool_alloc<char> src1_q8_1_pool;
  char* src1_q8_1_ptr = nullptr;
  if (input_bytes + group_bytes > 0) {
    src1_q8_1_pool.alloc(ctx->pool(), input_bytes + group_bytes);
    src1_q8_1_ptr = src1_q8_1_pool.get();
  }
  hipError_t err = hipSuccess;
  int32_t* const sorted_ids =
      by_expert ? reinterpret_cast<int32_t*>(src1_q8_1_ptr + input_bytes)
                : nullptr;
  int32_t* const slot_of_rank = by_expert ? sorted_ids + n_tokens : nullptr;
  if (by_expert) {
    quantize_row_q8_1_by_expert_hip(X_f32, ids, (void*)src1_q8_1_ptr,
                                    sorted_ids, slot_of_rank, K, K,
                                    ne10_padded, n_tokens, stream);
    err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "%s: quantize_row_q8_1_by_expert_hip failed: %s\n", tag,
              hipGetErrorString(err));
      return -2;
    }
  } else if (!X_q8) {
    quantize_row_q8_1_hip(X_f32, nullptr, (void*)src1_q8_1_ptr, type, K,
                          (int64_t)K, (int64_t)K, (int64_t)K * n_tokens,
                          ne10_padded, 1, n_tokens, 1, stream);

    err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "%s: quantize_row_q8_1_hip failed: %s\n", tag,
              hipGetErrorString(err));
      return -2;
    }
  }
  const auto* input = reinterpret_cast<const block_q8_1*>(
      X_q8 ? X_q8 : static_cast<const void*>(src1_q8_1_ptr));
  const int input_stride = ne10_padded / QK8_1;
  if (routed)
    return routed_vector_launch(weight_type, W, W_b, input, ids, out_f32, out_b,
                                M, K, n_tokens, n_expert_used, input_stride, stream);
  int32_t* groups = reinterpret_cast<int32_t*>(src1_q8_1_ptr + input_bytes);
  if (gated) {
    if (n_tokens > MMVQ_MAX_BATCH_SIZE &&
        hipMemsetAsync(groups, 0, sizeof(int32_t), stream) != hipSuccess)
      return -2;
    mul_mat_vec_moe_gated(W, W_b, type, input, ids, groups, out_f32, K, M,
                          n_tokens, n_expert_used, input_stride, stream);
    err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "%s: gated vector launch failed: %s\n", tag,
              hipGetErrorString(err));
      return -3;
    }
    return 0;
  }
  // Gate and up share one Q8 input. Each projection covers every slot in
  // one grid; the kernel retains the per-format number of waves per block.
  for (int projection = 0; projection < (W_b ? 2 : 1); ++projection) {
    const void* weights = projection == 0 ? W : W_b;
    float* output = projection == 0 ? out_f32 : out_b;
    mul_mat_vec_moe_dispatch(weights, type, input,
                             by_expert ? sorted_ids : ids, output, K, M,
                             n_tokens, n_expert_used, input_stride, stream,
                             slot_of_rank);

    err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "%s: mul_mat_vec_moe_dispatch launch failed: %s\n", tag,
              hipGetErrorString(err));
      return -3;
    }
  }

  return 0;
}

extern "C" int qfn_mmq_moe_vec(int weight_type, const void* W,
                               const float* X_f32, const int32_t* ids,
                               float* out_f32, int M, int K, int n_tokens,
                               int n_experts, int n_expert_used,
                               hipStream_t stream, const void* W_b,
                               float* out_b) {
  return moe_vector_projection(weight_type, W, X_f32, ids, out_f32, M, K,
                               n_tokens, n_experts, n_expert_used, stream, W_b,
                               out_b, false);
}

extern "C" int qfn_mmq_moe_gated_vec(int weight_type, const void* gate,
                                     const void* up, const float* x,
                                     const int32_t* ids, float* out, int m,
                                     int k, int tokens, int experts,
                                     int experts_used, hipStream_t stream) {
  return moe_vector_projection(weight_type, gate, x, ids, out, m, k, tokens,
                               experts, experts_used, stream, up, nullptr,
                               true);
}

extern "C" int qfn_mmq_moe_gated_vec_preq(int weight_type, const void* gate,
                                          const void* up, const void* x_q8,
                                          const int32_t* ids, float* out,
                                          int m, int k, int tokens, int experts,
                                          int experts_used,
                                          hipStream_t stream) {
  return moe_vector_projection(weight_type, gate, nullptr, ids, out, m, k,
                               tokens, experts, experts_used, stream, up,
                               nullptr, true, x_q8);
}

extern "C" int qfn_mmq_draft77_gate(
    const void* gate, const void* up, const void* q8, float* out,
    int n, int32_t* groups, size_t group_bytes, hipStream_t stream) {
  if (!gate || !up || !q8 || !out || !groups || !g_zero_ids || n <= 0 ||
      n > MMVQ_MAX_BATCH_SIZE || n > 8 ||
      group_bytes < size_t(mmvq_moe_group_ints(n, 1)) * sizeof(int32_t))
    return -1;
  // Avoid the target's temporary group allocator on a different stream.
  constexpr int k = 2048;
  const int stride = GGML_PAD(k, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_vec_moe_gated(gate, up, GGML_TYPE_Q4_K,
                         static_cast<const block_q8_1*>(q8), g_zero_ids,
                         groups, out, k, 6144, n, 1, stride, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qfn_mmq_kquant_gated_dense_vec_preq(
    int weight_type, const void* gate, const void* up, const void* x_q8,
    float* out, int m, int n, int k, hipStream_t stream) {
  if (g_zero_ids == nullptr || n <= 0 || n > MMVQ_MAX_BATCH_SIZE) {
    fprintf(stderr, "qfn_mmq_kquant_gated_dense_vec_preq: bad arguments\n");
    return -1;
  }
  // Every row routed to the one "expert": the gated routed kernel, so the
  // pair shares one activation read and its SwiGLU.
  return moe_vector_projection(weight_type, gate, nullptr, g_zero_ids, out, m,
                               k, n, 1, 1, stream, up, nullptr, true, x_q8);
}

extern "C" int qfn_mmq_q8_0_moe_raw(const void* W, const float* X,
                                    const int32_t* ids, float* out, int M,
                                    int K, int n_tokens, int n_experts,
                                    int n_expert_used, hipStream_t stream) {
  return qfn_mmq_moe_impl<GGML_TYPE_Q8_0>(
      "qfn_mmq_q8_0_moe_raw", W, X, ids, out, M, K, n_tokens, n_experts,
      n_expert_used, stream, nullptr, nullptr);
}

extern "C" int qfn_mmq_q4_K_moe_raw(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream) {
    return qfn_mmq_moe_impl<GGML_TYPE_Q4_K>("qfn_mmq_q4_K_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr);
}

extern "C" int qfn_mmq_q5_1_moe_raw(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream) {
    return qfn_mmq_moe_impl<GGML_TYPE_Q5_1>("qfn_mmq_q5_1_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr);
}

extern "C" int qfn_mmq_q5_K_moe_raw(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream) {
    return qfn_mmq_moe_impl<GGML_TYPE_Q5_K>("qfn_mmq_q5_K_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr);
}

extern "C" int qfn_mmq_q6_K_moe_raw(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream) {
    return qfn_mmq_moe_impl<GGML_TYPE_Q6_K>("qfn_mmq_q6_K_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr);
}

extern "C" int qfn_mmq_q4_K_moe_pair_unique(
    const void * W_a, const void * W_b, const float * X, const int32_t * ids,
    float * out_a, float * out_b, int M, int K, int n_tokens, int n_experts,
    int n_expert_used, hipStream_t stream) {
    if (!W_b || !out_b) return -1;
    return qfn_mmq_moe_impl<GGML_TYPE_Q4_K>("qfn_mmq_q4_K_moe_pair_unique",
        W_a, X, ids, out_a, M, K, n_tokens, n_experts, n_expert_used, stream,
        W_b, out_b);
}

extern "C" size_t qfn_mmq_q8_1_bytes(int N, int K) {
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    return (size_t)N * ne10_padded * sizeof(block_q8_1) / QK8_1;
}

extern "C" int qfn_mmq_quantize_q8_1(
        const float * X_f32, void * X_q8, int N, int K, hipStream_t stream) {
    if (!X_f32 || !X_q8 || N <= 0 || K <= 0 || K % 32 != 0) {
        fprintf(stderr, "qfn_mmq_quantize_q8_1: bad arguments N=%d K=%d\n", N, K);
        return -1;
    }
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    quantize_row_q8_1_hip(
        X_f32, nullptr, X_q8, GGML_TYPE_Q8_0, K,
        (int64_t)K, (int64_t)K * N, (int64_t)K * N,
        ne10_padded, N, 1, 1, stream);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

// The 320-row HC down projection has too few waves to hide its long K
// loads. Fetch two iterations together, retaining the MMVQ sum order.
template<int tokens, bool grouped = false, int prefetch = 2, int waves = 1,
         bool aligned48 = false>
__launch_bounds__(32 * waves) __global__ static void qfn_q8_hc_down_kernel(
        const block_q8_0* __restrict__ weights,
        const block_q8_1* __restrict__ input, float* __restrict__ output) {
    constexpr int blocks = 10240 / QK8_0;
    static_assert(40 % prefetch == 0);
    if constexpr (grouped) {
        input += size_t(blockIdx.y) * tokens * blocks;
        output += size_t(blockIdx.y) * tokens * 320;
    }
    // Keep one wave32 per row. Co-schedule adjacent rows so independent
    // waves can reuse the same activation cache lines on a WGP.
    static_assert(waves == 1 || waves == 2 || waves == 4);
    static_assert(!grouped || waves == 1);
    const int lane = waves == 1 ? threadIdx.x : threadIdx.x % 32;
    const int row = waves == 1 ? blockIdx.x : blockIdx.x * waves + threadIdx.x / 32;
    const int part = (lane & 3) * 2;
    float sum[tokens] = {};
    for (int first = lane / 4; first < blocks; first += 8 * prefetch) {
        int v[prefetch][2], u[prefetch][tokens][2];
        half dw[prefetch], dx[prefetch][tokens];
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
            const int kb = first + 8 * j;
            if constexpr (aligned48) {
                const int b = row * blocks + kb;
                const auto* codes = reinterpret_cast<const int2*>(weights);
                const int2 pair = codes[b * 4 + (lane & 3)];
                v[j][0] = pair.x;
                v[j][1] = pair.y;
                const auto* raw = reinterpret_cast<const uint8_t*>(weights);
                dw[j] = reinterpret_cast<const half*>(raw + hc48::kCodes)[b];
            } else {
                const auto& w = weights[row * blocks + kb];
                dw[j] = w.d;
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    v[j][i] = get_int_b2(w.qs, part + i);
            }
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                const auto& x = input[t * blocks + kb];
                dx[j][t] = __low2half(x.ds);
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    u[j][t][i] = get_int_b4(x.qs, part + i);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                int dot = ggml_hip_dp4a(v[j][0], u[j][t][0], 0);
                dot = ggml_hip_dp4a(v[j][1], u[j][t][1], dot);
                if constexpr (tokens == 1) {
                    const float scale =
                        __fmul_rn(__half2float(dw[j]), __half2float(dx[j][t]));
                    const float product = __fmul_rn(scale, static_cast<float>(dot));
                    sum[t] = __fadd_rn(sum[t], product);
                } else {
                    // Preserve the batched MMVQ weight-dot rounding and
                    // input-scale FMA; reassociating the scales changes logits.
                    const float product =
                        __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
                    sum[t] = __fmaf_rn(__half2float(dx[j][t]), product, sum[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
        sum[t] = warp_reduce_sum<32>(sum[t]);
        if (lane == 0) output[t * 320 + row] = sum[t];
    }
}

template<int tokens = 1>
static int prepare_hc_down() {
    hipFuncAttributes attributes{};
    if (hipFuncGetAttributes(
            &attributes,
            reinterpret_cast<const void*>(qfn_q8_hc_down_kernel<tokens, false>)) != hipSuccess)
        return -2;
    if constexpr (tokens < MMVQ_MAX_BATCH_SIZE)
        return prepare_hc_down<tokens + 1>();
    return 0;
}

// ue4m3 scale byte of an FP4 block: e > 0x7e -> +0; exp == 0 -> man / 1024;
// else 2^(exp - 8) * (1 + man / 8). Step set 2: a quarter of that.
__device__ __forceinline__ float qfn_fp4_scale(unsigned e) {
    if (e > 0x7eu) return 0.0f;
    const unsigned exp = (e >> 3) & 0xFu;
    const unsigned man = e & 0x7u;
    if (exp == 0) return static_cast<float>(man) * SUPERROC_FP4_STEPS.low;
    const unsigned bits = ((exp + SUPERROC_FP4_STEPS.float_exponent) << 23) | (man << 20);
    float value;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

// Four FP4 nibbles (the low four bits of each byte; upper bits ignored) to
// four signed int8 codes, the steps of the set in use (fp4_steps.hpp).
__device__ __forceinline__ int qfn_fp4_codes(unsigned nib) {
    const unsigned pos =
        __builtin_amdgcn_perm(SUPERROC_FP4_STEPS.code[1], SUPERROC_FP4_STEPS.code[0],
                              nib & 0x07070707u);
    const unsigned neg =
        __builtin_amdgcn_perm(SUPERROC_FP4_STEPS.code[3], SUPERROC_FP4_STEPS.code[2],
                              nib & 0x07070707u);
    // Selector byte i: i (second operand) for a clear sign bit, 4 + i (first
    // operand) for a set one.
    const unsigned select = 0x03020100u | ((nib & 0x08080808u) >> 1);
    return static_cast<int>(__builtin_amdgcn_perm(neg, pos, select));
}

// The 320-row HC down projection over FP4 FAST weights: 17-byte blocks, 16
// nibble bytes (element j in the low nibble of byte j, element 16 + j in the
// high one) and one scale byte. Four lanes share a block, one dword of nibbles
// each, and four blocks are fetched together, because a row has too few waves
// to hide its K loads. It reads the same Q8_1 rows as the Q8_0 kernel. Every
// token count sums in one order, so a row's result does not depend on the
// batch it is computed in.
template<int tokens>
__launch_bounds__(32) __global__ static void qfn_fp4_hc_down_kernel(
        const uint8_t* __restrict__ weights,
        const block_q8_1* __restrict__ input, float* __restrict__ output) {
    constexpr int blocks = 10240 / QK8_0;
    constexpr int block_bytes = 17;
    constexpr int prefetch = 4;
    static_assert(blocks % (8 * prefetch) == 0);
    const int lane = threadIdx.x;
    const int word = lane & 3;
    const uint8_t* row = weights + size_t(blockIdx.x) * (blocks * block_bytes);
    float sum[tokens] = {};
    for (int first = lane / 4; first < blocks; first += 8 * prefetch) {
        unsigned nib[prefetch], scale_byte[prefetch];
        int u[prefetch][tokens][2];
        half dx[prefetch][tokens];
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
            const int kb = first + 8 * j;
            const uint8_t* block = row + kb * block_bytes;
            // Blocks are 17 bytes apart: the dword is not aligned.
            __builtin_memcpy(&nib[j], block + 4 * word, 4);
            scale_byte[j] = block[16];
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                const auto& x = input[t * blocks + kb];
                dx[j][t] = __low2half(x.ds);
                u[j][t][0] = get_int_b4(x.qs, word);
                u[j][t][1] = get_int_b4(x.qs, word + 4);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
            const int low = qfn_fp4_codes(nib[j]);
            const int high = qfn_fp4_codes(nib[j] >> 4);
            const float dw = qfn_fp4_scale(scale_byte[j]);
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                int dot = ggml_hip_dp4a(low, u[j][t][0], 0);
                dot = ggml_hip_dp4a(high, u[j][t][1], dot);
                const float scale = __fmul_rn(dw, __half2float(dx[j][t]));
                const float product = __fmul_rn(scale, static_cast<float>(dot));
                sum[t] = __fadd_rn(sum[t], product);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
        sum[t] = warp_reduce_sum<32>(sum[t]);
        if (lane == 0) output[t * 320 + blockIdx.x] = sum[t];
    }
}

template<int tokens = 1>
static int prepare_fp4_hc_down() {
    hipFuncAttributes attributes{};
    if (hipFuncGetAttributes(
            &attributes,
            reinterpret_cast<const void*>(qfn_fp4_hc_down_kernel<tokens>)) != hipSuccess)
        return -2;
    if constexpr (tokens < MMVQ_MAX_BATCH_SIZE)
        return prepare_fp4_hc_down<tokens + 1>();
    return 0;
}

template<int tokens = 1>
static void launch_fp4_hc_down(const void* weights, const void* input,
                               float* output, int rows, hipStream_t stream) {
    if (rows == tokens) {
        qfn_fp4_hc_down_kernel<tokens><<<320, 32, 0, stream>>>(
            static_cast<const uint8_t*>(weights),
            static_cast<const block_q8_1*>(input), output);
    } else if constexpr (tokens < MMVQ_MAX_BATCH_SIZE) {
        launch_fp4_hc_down<tokens + 1>(weights, input, output, rows, stream);
    }
}

extern "C" int qfn_mmq_fp4_hc_down_vec_preq(const void* W, const void* X_q8,
                                            float* out_f32, int N,
                                            hipStream_t stream) {
    if (!W || !X_q8 || !out_f32 || N <= 0 || N > MMVQ_MAX_BATCH_SIZE) {
        fprintf(stderr, "qfn_mmq_fp4_hc_down_vec_preq: bad arguments N=%d\n", N);
        return -1;
    }
    launch_fp4_hc_down(W, X_q8, out_f32, N, stream);
    return hipGetLastError() == hipSuccess ? 0 : -3;
}

static int prepare_decode_kernels() {
    // Resolving the first scalar HC function can leave a ~30 ms GPU idle
    // gap after prefill. Load the AR/MTP functions before serving, without
    // trial launches, temporary activations, or changes to session state.
    auto status = prepare_hc_down();
    if (status == 0) status = prepare_fp4_hc_down();
    return status == 0 ? prepare_q8_decode() : status;
}

// Keep HC50 in a separate HIP compilation so the compiler sees the
// original device projections, even when fusion is enabled.
void launch_fuse50(const block_q8_0* weights, const block_q8_1* input,
                   float* output, void* low_q8, unsigned* arrivals,
                   int tokens, int prefetch, hipStream_t stream);

template<int tokens, int prefetch>
static inline void launch_hc_down_rows(const void* weights, const void* input,
                                       float* output, hipStream_t stream, bool aligned48 = false,
                              void* low_q8 = nullptr, unsigned* arrivals = nullptr) {
    static const int mode = [] {
        const char* v = ::getenv("SUPERROC_FN_MIX38");
        if (!v || (*v != '1' && *v != '2') || v[1]) return 0;
        fprintf(stderr, "SUPERROC_FN_MIX38 mode=%c n=%d prefetch=%d\n",
                *v, tokens, prefetch);
        return *v - '0';
    }();
    const auto* w = static_cast<const block_q8_0*>(weights);
    const auto* x = static_cast<const block_q8_1*>(input);
    if (low_q8) {
        static const bool mark = [] {
            fprintf(stderr, "SUPERROC_FN_FUSE50 n=%d\n", tokens);
            return true;
        }();
        (void)mark;
        launch_fuse50(w, x, output, low_q8, arrivals, tokens, prefetch, stream);
        return;
    }
    if (aligned48) {
        if (mode == 1)
            qfn_q8_hc_down_kernel<tokens, false, prefetch, 2, true><<<160, 64, 0, stream>>>(w, x, output);
        else if (mode == 2)
            qfn_q8_hc_down_kernel<tokens, false, prefetch, 4, true><<<80, 128, 0, stream>>>(w, x, output);
        else
            qfn_q8_hc_down_kernel<tokens, false, prefetch, 1, true><<<320, 32, 0, stream>>>(w, x, output);
        return;
    }
    if (mode == 1)
        qfn_q8_hc_down_kernel<tokens, false, prefetch, 2><<<160, 64, 0, stream>>>(w, x, output);
    else if (mode == 2)
        qfn_q8_hc_down_kernel<tokens, false, prefetch, 4><<<80, 128, 0, stream>>>(w, x, output);
    else
        qfn_q8_hc_down_kernel<tokens, false, prefetch><<<320, 32, 0, stream>>>(w, x, output);
}

template<int tokens = 1>
static void launch_q8_hc_down(const void* weights, const void* input,
                              float* output, int rows, hipStream_t stream, bool aligned48 = false,
                              void* low_q8 = nullptr, unsigned* arrivals = nullptr) {
    if (rows == tokens) {
        if constexpr (tokens == 2 || tokens == 3) {
            static const bool ahead = [] {
                const char* v = ::getenv("SUPERROC_FN_HC31");
                if (!v || *v != '4' || v[1]) return false;
                fprintf(stderr, "SUPERROC_FN_HC31 n=%d prefetch=4\n",tokens);
                return true;
            }();
            if (ahead) {
                launch_hc_down_rows<tokens, 4>(weights, input, output, stream, aligned48, low_q8, arrivals);
                return;
            }
        }
        launch_hc_down_rows<tokens, 2>(weights, input, output, stream, aligned48, low_q8, arrivals);
    } else if constexpr (tokens < MMVQ_MAX_BATCH_SIZE) {
        launch_q8_hc_down<tokens + 1>(weights, input, output, rows, stream, aligned48, low_q8, arrivals);
    }
}

extern "C" int qfn_mmq_hc50_preq(const void* weights, const void* input,
                                  float* output, void* low_q8, unsigned* arrivals,
                                  int N, hipStream_t stream) {
    if (!weights || !input || !output || !low_q8 || !arrivals ||
        N < 1 || N > MMVQ_MAX_BATCH_SIZE) return -1;
    launch_q8_hc_down(weights, input, output, N, stream, false, low_q8, arrivals);
    return hipGetLastError() == hipSuccess ? 0 : -3;
}

// Same wave, lane ownership, vec-dot primitive, token scatter and padded
// input stride as the unfused Q8 MMVQ used for this projection.
template<int tokens>
__launch_bounds__(32, 1) static __global__ void hc48_up(
        const int2* __restrict__ codes, const half* __restrict__ scales,
        const block_q8_1* __restrict__ input, float* __restrict__ output) {
    constexpr int blocks = 320 / QK8_0;
    constexpr int stride = GGML_PAD(320, MATRIX_ROW_PADDING) / QK8_1;
    static_assert(VDR_Q8_0_Q8_1_MMVQ == 2 && QI8_0 == 8);
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const int part = 2 * (lane & 3);
    float sum[tokens] = {};
    for (int kb = lane / 4; kb < blocks; kb += 8) {
        const int b = row * blocks + kb;
        const int2 pair = codes[b * 4 + (lane & 3)];
        const int v[2] = {pair.x, pair.y};
        const half d = scales[b];
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
            const auto& x = input[t * stride + kb];
            const int u[2] = {get_int_b4(x.qs, part), get_int_b4(x.qs, part + 1)};
            sum[t] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, d, __low2half(x.ds));
        }
    }
    if constexpr (tokens == 1) {
        const float value = warp_reduce_sum<32>(sum[0]);
        if (lane == 0) output[row] = value;
    } else {
        constexpr int shift = 5 - ScatterLevels(tokens);
        const float value = scatter_reduce_sum(sum, lane);
        const int t = lane >> shift;
        if ((lane & ((1 << shift) - 1)) == 0 && t < tokens)
            output[t * 10240 + row] = value;
    }
}

template<int tokens = 1>
static void launch_hc48_up(const void* weights, const void* input,
                            float* output, int rows, hipStream_t stream) {
    if (rows == tokens) {
        const auto* raw = static_cast<const uint8_t*>(weights);
        hc48_up<tokens><<<10240, 32, 0, stream>>>(
            static_cast<const int2*>(weights),
            reinterpret_cast<const half*>(raw + hc48::kCodes),
            static_cast<const block_q8_1*>(input), output);
    } else if constexpr (tokens < MMVQ_MAX_BATCH_SIZE) {
        launch_hc48_up<tokens + 1>(weights, input, output, rows, stream);
    }
}

extern "C" int qfn_mmq_hc48_preq(const void* weights, const void* input,
                                  float* output, int M, int N, int K, hipStream_t stream) {
    const bool down = M == 320 && K == 10240;
    if (!weights || !input || !output || (reinterpret_cast<uintptr_t>(weights) & 7u) ||
        N < 1 || N > MMVQ_MAX_BATCH_SIZE || (!down && (M != 10240 || K != 320))) return -1;
    static thread_local unsigned seen = 0;
    const unsigned bit = 1u << (N + (down ? 0 : 8));
    if (!(seen & bit)) {
        fprintf(stderr, "SUPERROC_FN_HC48 %s n=%d\n", down ? "down" : "up", N);
        seen |= bit;
    }
    if (down) launch_q8_hc_down(weights, input, output, N, stream, true);
    else launch_hc48_up(weights, input, output, N, stream);
    return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qfn_mmq_q8_0_dense_vec_preq(const void* W, const void* W_gate,
                                           const void* X_q8, float* out_f32,
                                           int M, int N, int K,
                                           hipStream_t stream) {
  const bool wide_matrix = K == 2560 && M >= 8192 && N <= 48;
  const bool grouped_matrix =
      N > 48 && N % 32 == 0 &&
      (((K == 2560 || (K == 2048 && N >= 128)) && M >= 1024) ||
       (K == 320 && M == 10240));
  if (!W || !X_q8 || !out_f32 || M <= 0 || N <= 0 || K <= 0 || K % 32 != 0 ||
      (N > 32 && !wide_matrix && !grouped_matrix &&
       (M != 320 || K != 10240 || N % 8 != 0)) ||
      (N > MMVQ_MAX_BATCH_SIZE && W_gate)) {
    fprintf(stderr,
            "qfn_mmq_q8_0_dense_vec_preq: bad arguments M=%d N=%d K=%d\n", M, N,
            K);
    return -1;
  }
  if (N <= MMVQ_MAX_BATCH_SIZE && M == 320 && K == 10240 && W_gate == nullptr) {
    launch_q8_hc_down(W, X_q8, out_f32, N, stream);
    return hipGetLastError() == hipSuccess ? 0 : -3;
  }
  if (N > MMVQ_MAX_BATCH_SIZE && N % 8 == 0 && M == 320 && K == 10240) {
    qfn_q8_hc_down_kernel<8, true><<<dim3(320, N / 8), 32, 0, stream>>>(
        static_cast<const block_q8_0*>(W),
        static_cast<const block_q8_1*>(X_q8), out_f32);
    return hipGetLastError() == hipSuccess ? 0 : -3;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_vec_q8_dispatch(W, W_gate, static_cast<const block_q8_1*>(X_q8),
                          out_f32, K, M, N, input_stride, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qfn_mmq_q8_0_dense_vec_one_wave_preq(const void* W,
                                                    const void* X_q8,
                                                    float* out_f32, int M,
                                                    int N, int K,
                                                    hipStream_t stream) {
  if (!W || !X_q8 || !out_f32 || M <= 0 || N <= 0 || N > 4 || K <= 0 ||
      K % 32 != 0) {
    fprintf(stderr,
            "qfn_mmq_q8_0_dense_vec_one_wave_preq: bad arguments M=%d N=%d "
            "K=%d\n",
            M, N, K);
    return -1;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_vec_q8_one_wave(W, static_cast<const block_q8_1*>(X_q8), out_f32, K,
                          M, N, input_stride, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

// Dense K-quant GEMV over pre-quantized Q8_1 activations: the routed
// vector kernel with every row on expert 0 (Q4_K/Q5_K), the dense Q6_K
// GEMV for Q6_K.
extern "C" int qfn_mmq_kquant_dense_vec_preq(int weight_type, const void* W,
                                             const void* X_q8, float* out_f32,
                                             int M, int N, int K,
                                             hipStream_t stream) {
  const auto type = static_cast<ggml_type>(weight_type);
  if (!W || !X_q8 || !out_f32 || M <= 0 || N <= 0 ||
      N > MMVQ_MAX_BATCH_SIZE || K <= 0 || K % QK_K != 0 ||
      (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K &&
       type != GGML_TYPE_Q6_K) ||
      g_zero_ids == nullptr) {
    fprintf(stderr,
            "qfn_mmq_kquant_dense_vec_preq: bad arguments type=%d M=%d N=%d "
            "K=%d\n",
            weight_type, M, N, K);
    return -1;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  if (type == GGML_TYPE_Q6_K) {
    mul_mat_vec_q6_K_dispatch(W, static_cast<const block_q8_1*>(X_q8), out_f32,
                              K, M, N, input_stride, stream);
  } else {
    mul_mat_vec_moe_dispatch(W, type, static_cast<const block_q8_1*>(X_q8),
                             g_zero_ids, out_f32, K, M, N, 1, input_stride,
                             stream);
  }
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qfn_mmq_dense_tiles_preq(int weight_type, const void* W,
                                        const void* W_gate, const void* X_q8,
                                        float* out_f32, int M, int N, int K,
                                        hipStream_t stream) {
  if (!W || !X_q8 || !out_f32 || M <= 0 || N <= 0 || K <= 0)
    return -1;
  const auto type = static_cast<ggml_type>(weight_type);
  const auto* input = static_cast<const block_q8_1*>(X_q8);
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  const bool launched =
      type == GGML_TYPE_Q8_0
          ? mul_mat_vec_q8_tiles_dispatch(W, W_gate, input, out_f32, K, M, N,
                                          input_stride, stream)
          : type == GGML_TYPE_Q6_K && !W_gate &&
                mul_mat_vec_q6_K_tiles_dispatch(W, input, out_f32, K, M, N,
                                                input_stride, stream);
  if (!launched)
    return -1;
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

// Dense Q6_K GEMV over pre-quantized Q8_1 activations (the ROC LM
// head on narrow batches). Only N output rows are written.
extern "C" int qfn_mmq_q6_K_dense_vec_preq(const void* W, const void* X_q8,
                                           float* out_f32, int M, int N, int K,
                                           hipStream_t stream) {
  if (!W || !X_q8 || !out_f32 || M <= 0 || N <= 0 || N > 32 || K <= 0 ||
      K % QK_K != 0) {
    fprintf(stderr,
            "qfn_mmq_q6_K_dense_vec_preq: bad arguments M=%d N=%d K=%d\n", M, N,
            K);
    return -1;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_vec_q6_K_dispatch(W, static_cast<const block_q8_1*>(X_q8), out_f32,
                            K, M, N, input_stride, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
template void mul_mat_q_case<GGML_TYPE_Q8_0>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);
template void mul_mat_q_case<GGML_TYPE_Q4_K>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);
template void mul_mat_q_case<GGML_TYPE_Q5_1>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);
template void mul_mat_q_case<GGML_TYPE_Q5_K>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);
template void mul_mat_q_case<GGML_TYPE_Q6_K>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);
} // namespace qfn_mmq
