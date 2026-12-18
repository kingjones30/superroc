// Restore exactly DequantizeQ8_0's FP32 product. Binary16 significands
// times int8 use at most 18 significant bits, with no intermediate F16
// multiply, requantization, or reordering of the injection FMA chain.
__device__ __forceinline__ float4 Decode85(unsigned code, float scale) {
  return float4{
      __fmul_rn(scale, float(static_cast<std::int8_t>(code))),
      __fmul_rn(scale, float(static_cast<std::int8_t>(code >> 8))),
      __fmul_rn(scale, float(static_cast<std::int8_t>(code >> 16))),
      __fmul_rn(scale, float(static_cast<std::int8_t>(code >> 24)))};
}

__device__ __forceinline__ void Load85(const void* source, unsigned offset,
                                        float4 (&coeff)[4]) {
  const auto* src = static_cast<const std::uint8_t*>(source);
  const uint4 q = reinterpret_cast<const uint4*>(src)[offset / 4];
  const uint2 d = reinterpret_cast<const uint2*>(src + 32768)[offset / 32];
  const __half2 s01 = __builtin_bit_cast(__half2, d.x);
  const __half2 s23 = __builtin_bit_cast(__half2, d.y);
  coeff[0] = Decode85(q.x, __low2float(s01));
  coeff[1] = Decode85(q.y, __high2float(s01));
  coeff[2] = Decode85(q.z, __low2float(s23));
  coeff[3] = Decode85(q.w, __high2float(s23));
}

// Per-lane norm fragments in their final F16 bit patterns. One logical
// 2048-channel stream spans two 1024-channel parts.
struct Row71 {
  uint2 bytes[4][2];
};

__device__ __forceinline__ uint2 Pack71(__half2 lo, __half2 hi) {
  return uint2{__builtin_bit_cast(unsigned, lo), __builtin_bit_cast(unsigned, hi)};
}

__device__ __forceinline__ float4 Unpack71(uint2 h) {
  const auto lo = __builtin_bit_cast(__half2, h.x);
  const auto hi = __builtin_bit_cast(__half2, h.y);
  return float4{__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi)};
}

// Share the 4 x 8192 F32 injection weights across Rows independent tokens.
// Keep the exact first multiply and subsequent FMAs, stream/component order,
// lane XOR tree and eight-wave reduction from HcInjectPart.
template<unsigned Rows, bool Compact85 = false>
__device__ __forceinline__ void Inject71(const Row71 (&norm)[Rows],
                                         const float* w, float* out,
                                         unsigned base) {
  static_assert(Rows == 1 || Rows == 2 || Rows == 4);
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned wave = tid >> 5u;
  __shared__ float partial[2][Rows][4][8];
#pragma unroll
  for (unsigned part = 0; part < 2; ++part) {
    const unsigned channel = part * 1024 + tid * 4;
    float dot[Rows][4];
#pragma unroll
    for (unsigned s = 0; s < 4; ++s) {
      float4 coeff[4];
      if constexpr (Compact85) {
        Load85(w, s * 2048 + channel, coeff);
      } else {
#pragma unroll
        for (unsigned o = 0; o < 4; ++o)
          coeff[o] = *reinterpret_cast<const float4*>(
              w + o * 8192 + s * 2048 + channel);
      }
#pragma unroll
      for (unsigned r = 0; r < Rows; ++r) {
        const float4 x = Unpack71(norm[r].bytes[s][part]);
#pragma unroll
        for (unsigned o = 0; o < 4; ++o) {
          const float4 v = coeff[o];
          float a = s == 0 ? __fmul_rn(v.x, x.x)
                           : __fmaf_rn(v.x, x.x, dot[r][o]);
          a = __fmaf_rn(v.y, x.y, a);
          a = __fmaf_rn(v.z, x.z, a);
          dot[r][o] = __fmaf_rn(v.w, x.w, a);
        }
      }
    }
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
#pragma unroll
      for (unsigned o = 0; o < 4; ++o) {
        const float reduced = WaveSum(dot[r][o]);
        if (lane == 0) partial[part][r][o][wave] = reduced;
      }
    }
  }
  // All logits for all input tokens in this workgroup have already been
  // consumed. No other workgroup owns any of these same inject rows.
  __syncthreads();
  if (tid < Rows * 8) {
    const unsigned r = tid >> 3;
    const unsigned part = tid & 1;
    const unsigned o = (tid >> 1) & 3;
    float total = 0.0F;
    for (unsigned wave = 0; wave < 8; ++wave)
      total += partial[part][r][o][wave];
    out[static_cast<std::size_t>(base) * 8 + tid] = total;
  }
}

template<unsigned Rows>
__global__ void Vec71(
    float* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, __half* xn, void* xn_q8,
    std::uint32_t hidden, float eps, float* defer_w,
    const float* inject_w = nullptr, float* inject_out = nullptr) {
  static_assert(Rows == 1 || Rows == 2 || Rows == 4);
  constexpr unsigned kStreams = 4;
  constexpr unsigned kMaxChunks = 8;
  hidden = 2048;
  inject_parts = 2;
  const unsigned base71 = blockIdx.x * Rows;
  Row71 norms[Rows];
  __shared__ float shared[kStreams][kThreads / 32];
  constexpr bool kDefer = true;
  using XnT = __half;
#pragma unroll
  for (unsigned row71 = 0; row71 < Rows; ++row71) {
    const unsigned t = base71 + row71;
    const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
    float w[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      float logit = 0.0f;
      for (std::uint32_t p = 0; p < inject_parts; ++p) {
        logit +=
            inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                   p];
      }
      w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
    }
    // A deferred update leaves the residual as it was and keeps the stream
    // weights; the next combine reapplies it (HcCombineMoeF16Kernel).
    if constexpr (kDefer) {
      if (threadIdx.x < kStreams) {
        defer_w[static_cast<std::size_t>(t) * kStreams + threadIdx.x] =
            w[threadIdx.x];
      }
    }
    float* dst = res + static_cast<std::size_t>(t) * hc_dim;
    const float* src = block_out + static_cast<std::size_t>(t) * hidden;
    const std::uint32_t chunks = static_cast<std::uint32_t>(hc_dim / 4);
    float4 v[kMaxChunks];
    float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
      v[c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (e < hc_dim) {
        const std::uint32_t s = e / hidden;
        const std::uint32_t i = e - (s * hidden);
        const float ws = w[s];
        const float4 r = *reinterpret_cast<const float4*>(dst + e);
        const float4 b = *reinterpret_cast<const float4*>(src + i);
        v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                      r.w + b.w * ws};
        if constexpr (!kDefer) {
          *reinterpret_cast<float4*>(dst + e) = v[c];
        }
        const float sq =
            v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
#pragma unroll
        for (std::uint32_t k = 0; k < kStreams; ++k) {
          ss[k] += (k == s) ? sq : 0.0F;
        }
      }
    }
    if (gamma == nullptr) {
      return;
    }
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      ss[k] = WaveSum(ss[k]);
      if (lane == 0) {
        shared[k][wave] = ss[k];
      }
    }
    __syncthreads();
    float scale[kStreams];
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      float total = 0.0F;
      for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
        total += shared[k][q];
      }
      scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    const std::size_t num_blocks = hc_dim / 32;
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
      // Every lane of the wave takes part in the block reductions below, so
      // lanes past the row carry zeros instead of leaving.
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      if (e < hc_dim) {
        const std::uint32_t s = e / hidden;
        const float sc = scale[s];
        const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
        n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                   v[c].w * sc * gm.w};
        XnT* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
        if constexpr (std::is_same_v<XnT, float>) {
          *reinterpret_cast<float4*>(out) = n;
        } else {
          const __half2 lo = __floats2half2_rn(n.x, n.y);
          const __half2 hi = __floats2half2_rn(n.z, n.w);
          *reinterpret_cast<__half2*>(out) = lo;
          *reinterpret_cast<__half2*>(out + 2) = hi;
          norms[row71].bytes[c >> 1][c & 1] = Pack71(lo, hi);
        }
      }
      if (xn_q8 == nullptr) {
        continue;
      }
      // Eight lanes hold one 32-wide block: absmax over them, then each lane
      // stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (e < hc_dim) {
        const float d = max_abs / 127.0F;
        const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
        const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.x * id))));
        const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.y * id))));
        const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.z * id))));
        const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.w * id))));
        const std::size_t kb = e / 32;
        const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
        // Four K32 records per token. One wave writes 128 consecutive
        // code bytes and four consecutive scales to the private layout.
        auto* tile = Q8ActTile(xn_q8, num_blocks, t / 16, kb & ~std::size_t{3});
        const unsigned record = (t & 15u) * 4u + (kb & 3u);
        *reinterpret_cast<std::uint32_t*>(tile + 32 * record + pos) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (pos == 0) reinterpret_cast<float*>(tile + 2048)[record] = d;
      }
    }
    // Every wave has consumed this row's scale scratch before reuse.
    if (row71 + 1 < Rows) __syncthreads();
  }
  Inject71(norms, inject_w, inject_out, base71);
}

// Nearest-even BF16 residual word. Same bit pattern as the narrow/widen path.
struct Bf16Bits {
  std::uint16_t bits;
};

__device__ __forceinline__ std::uint32_t Bf16Round(float x) {
  const std::uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return (u >> 16) | 0x40u;
  }
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float4 LoadRes4(const Bf16Bits* p) {
  const uint2 w = *reinterpret_cast<const uint2*>(p);
  return float4{__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u)};
}

__device__ __forceinline__ void StoreRes4(Bf16Bits* p, float4 v) {
  *reinterpret_cast<uint2*>(p) = uint2{Bf16Round(v.x) | (Bf16Round(v.y) << 16),
                                       Bf16Round(v.z) | (Bf16Round(v.w) << 16)};
}

template<unsigned Rows, bool Compact85 = false, unsigned Variant95 = 0,
         bool kRes16 = false, bool kInvRms = false>
__global__ void Vec73(
    std::conditional_t<kRes16, Bf16Bits*, float*> res, const float* block_out,
    const float* inject,
    std::uint32_t inject_parts, const float* gamma, __half* xn, void* xn_q8,
    std::uint32_t hidden, float eps, float* defer_w,
    const float* inject_w = nullptr, float* inject_out = nullptr,
    float* __restrict__ inv_rms = nullptr) {
  static_assert(Rows == 1 || Rows == 2 || Rows == 4);
  static_assert(!kInvRms || kRes16);
  constexpr unsigned kStreams = 4;
  // As in HcCombineVec4Kernel, keep hidden and inject_parts as runtime
  // parameters. A literal changes the optimizer's RMS accumulation tree.
  // The host wrapper dispatches exactly width 2048 and two parts.
  constexpr unsigned kMaxChunks = Variant95 == 3 ? 8 : 10;
  const unsigned base71 = blockIdx.x * Rows;
  Row71 norms[Rows];
  __shared__ float shared[kStreams][kThreads / 32];
  constexpr bool kDefer = true;
  using XnT = __half;
#pragma unroll
  for (unsigned row71 = 0; row71 < Rows; ++row71) {
    const unsigned t = base71 + row71;
    const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
    float w[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      float logit = 0.0f;
      for (std::uint32_t p = 0; p < inject_parts; ++p) {
        logit +=
            inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                   p];
      }
      w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
    }
    // A deferred update leaves the residual as it was and keeps the stream
    // weights; the next combine reapplies it (HcCombineMoeF16Kernel).
    if constexpr (kDefer) {
      if (threadIdx.x < kStreams) {
        defer_w[static_cast<std::size_t>(t) * kStreams + threadIdx.x] =
            w[threadIdx.x];
      }
    }
    auto* dst = res + static_cast<std::size_t>(t) * hc_dim;
    const float* src = block_out + static_cast<std::size_t>(t) * hidden;
    const std::uint32_t chunks = static_cast<std::uint32_t>(hc_dim / 4);
    float4 v[kMaxChunks];
    float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
      v[c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (e < hc_dim) {
        const std::uint32_t s = e / hidden;
        const std::uint32_t i = e - (s * hidden);
        const float ws = w[s];
        float4 r;
        if constexpr (kRes16)
          r = LoadRes4(dst + e);
        else
          r = *reinterpret_cast<const float4*>(dst + e);
        const float4 b = *reinterpret_cast<const float4*>(src + i);
        v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                      r.w + b.w * ws};
        if constexpr (!kDefer) {
          if constexpr (kRes16)
            StoreRes4(dst + e, v[c]);
          else
            *reinterpret_cast<float4*>(dst + e) = v[c];
        }
        const float sq =
            v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
#pragma unroll
        for (std::uint32_t k = 0; k < kStreams; ++k) {
          ss[k] += (k == s) ? sq : 0.0F;
        }
      }
    }
    if (gamma == nullptr) {
      return;
    }
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      ss[k] = WaveSum(ss[k]);
      if (lane == 0) {
        shared[k][wave] = ss[k];
      }
    }
    __syncthreads();
    float scale[kStreams];
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      float total = 0.0F;
      for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
        total += shared[k][q];
      }
      scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    // One lane per stream writes the inverse RMS this row was normalized by.
    if constexpr (kInvRms) {
      if (threadIdx.x < kStreams)
        inv_rms[static_cast<std::size_t>(t) * kStreams + threadIdx.x] =
            scale[threadIdx.x];
    }
    const std::size_t num_blocks = hc_dim / 32;
#pragma unroll
    for (std::uint32_t c = 0; c < (Variant95 ? 8 : kMaxChunks); ++c) {
      const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
      // Every lane of the wave takes part in the block reductions below, so
      // lanes past the row carry zeros instead of leaving.
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      if (e < hc_dim) {
        const std::uint32_t s = e / hidden;
        const float sc = scale[s];
        const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
        n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                   v[c].w * sc * gm.w};
        if constexpr (!kInvRms) {
          XnT* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
          if constexpr (std::is_same_v<XnT, float>) {
            *reinterpret_cast<float4*>(out) = n;
          } else {
            const __half2 lo = __floats2half2_rn(n.x, n.y);
            const __half2 hi = __floats2half2_rn(n.z, n.w);
            *reinterpret_cast<__half2*>(out) = lo;
            *reinterpret_cast<__half2*>(out + 2) = hi;
            if (c < 8) norms[row71].bytes[c >> 1][c & 1] = Pack71(lo, hi);
          }
        } else {
          const __half2 lo = __floats2half2_rn(n.x, n.y);
          const __half2 hi = __floats2half2_rn(n.z, n.w);
          if (c < 8) norms[row71].bytes[c >> 1][c & 1] = Pack71(lo, hi);
        }
      }
      if (xn_q8 == nullptr) {
        continue;
      }
      // Eight lanes hold one 32-wide block: absmax over them, then each lane
      // stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (e < hc_dim) {
        const float d = max_abs / 127.0F;
        const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
        unsigned quant;
        if constexpr (Variant95 != 0) {
          quant = Word95(n, id);
        } else {
          const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(n.x * id))));
          const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(n.y * id))));
          const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(n.z * id))));
          const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(n.w * id))));
          quant = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        const std::size_t kb = e / 32;
        const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
        // Four K32 records per token. One wave writes 128 consecutive
        // code bytes and four consecutive scales to the private layout.
        auto* tile = Q8ActTile(xn_q8, num_blocks, t / 16, kb & ~std::size_t{3});
        const unsigned record = (t & 15u) * 4u + (kb & 3u);
        *reinterpret_cast<std::uint32_t*>(tile + 32 * record + pos) =
            quant;
        if (pos == 0) reinterpret_cast<float*>(tile + 2048)[record] = d;
      }
    }
    // Every wave has consumed this row's scale scratch before reuse.
    if (row71 + 1 < Rows) __syncthreads();
  }
  Inject71<Rows, Compact85>(norms, inject_w, inject_out, base71);
}

template<unsigned Rows, bool Compact85 = false, unsigned Variant95 = 0,
         bool kRes16 = false, bool kInvRms = false>
__global__ void Moe71(
    std::conditional_t<kRes16, Bf16Bits*, float*> res, const __half* expert_out,
    const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t hidden,
    float eps, const float* prior_out, const float* prior_w,
    const float* inject_w, float* inject_out,
    float* __restrict__ inv_rms = nullptr) {
  static_assert(Rows == 1 || Rows == 2 || Rows == 4);
  static_assert(!kInvRms || kRes16);
  constexpr unsigned kStreams = 4;
  constexpr unsigned kMaxChunks = 2;
  hidden = 2048;
  inject_parts = 2;
  const unsigned base71 = blockIdx.x * Rows;
  Row71 norms[Rows];
  __shared__ float shared[kStreams][kThreads / 32];
  constexpr bool kPrior = true, kNormalize = true, kUsed8 = true;
  constexpr bool kLoadRes = Variant95 == 3, kStriped = false;
  constexpr unsigned kEarlySlots = Variant95 >= 2 ? 8 : 0;
  used = 8;
  gate_stride = 257;
#pragma unroll
  for (unsigned row71 = 0; row71 < Rows; ++row71) {
    const unsigned t = base71 + row71;
    const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
    float w[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      float logit = 0.0f;
      for (std::uint32_t p = 0; p < inject_parts; ++p) {
        logit +=
            inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                   p];
      }
      w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
    }
    auto* dst = res + static_cast<std::size_t>(t) * hc_dim;
    // The block output: sum of the weighted expert rows plus the gated shared
    // expert, per hidden chunk.
    const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
    const __half* rows = expert_out + static_cast<std::size_t>(t) * used * hidden;
    // Reuse the token's routing weights across all hidden chunks.
    float slot_weights[kEarlySlots ? kEarlySlots : 1];
    if constexpr (kEarlySlots != 0) {
#pragma unroll
      for (unsigned k = 0; k < kEarlySlots; ++k)
        slot_weights[k] = weights[t * kEarlySlots + k];
    }
    float4 v[kStreams][kMaxChunks];
    float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
      float4 prior{0.0F, 0.0F, 0.0F, 0.0F};
      if constexpr (kPrior) {
        if (i < hidden)
          prior = *reinterpret_cast<const float4*>(
              prior_out + static_cast<std::size_t>(t) * hidden + i);
      }
      // Read the four independent residual streams while the eight
      // expert contributions are in flight. Keep the old FMA order.
      float4 cached[kStreams];
      if constexpr (kLoadRes) {
#pragma unroll
        for (unsigned s = 0; s < kStreams; ++s) {
          if constexpr (kRes16)
            cached[s] = LoadRes4(dst + s * hidden + i);
          else
            cached[s] = *reinterpret_cast<const float4*>(dst + s * hidden + i);
        }
      }
      float4 b{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < hidden) {
        if constexpr (kEarlySlots != 0) {
          b = EarlyExpertSum<kEarlySlots>(rows, slot_weights, hidden, i);
        } else if constexpr (kUsed8) {
          // Eight experts: every row load is issued before the sum, instead
          // of one load and one full memory wait per expert. The sum keeps
          // the loop's compiled order and rounding: one fused multiply-add
          // per expert, in expert order.
          float wk8[8];
          float4 e8[8];
#pragma unroll
          for (std::uint32_t k = 0; k < 8; ++k) {
            wk8[k] = weights[t * 8 + k];
            const auto pos = kStriped
                ? (i / 128 * 8 + k) * 128 + i % 128
                : static_cast<std::size_t>(k) * hidden + i;
            e8[k] = Load4(rows + pos);
          }
#pragma unroll
          for (std::uint32_t k = 0; k < 8; ++k) {
            b.x = __fmaf_rn(wk8[k], e8[k].x, b.x);
            b.y = __fmaf_rn(wk8[k], e8[k].y, b.y);
            b.z = __fmaf_rn(wk8[k], e8[k].z, b.z);
            b.w = __fmaf_rn(wk8[k], e8[k].w, b.w);
          }
        } else {
          for (std::uint32_t k = 0; k < used; ++k) {
            const float wk = weights[t * used + k];
            const float4 e =
                Load4(rows + static_cast<std::size_t>(k) * hidden + i);
            b.x += wk * e.x;
            b.y += wk * e.y;
            b.z += wk * e.z;
            b.w += wk * e.w;
          }
        }
        const float4 sh = *reinterpret_cast<const float4*>(
            shared_out + static_cast<std::size_t>(t) * hidden + i);
        b.x += g * sh.x;
        b.y += g * sh.y;
        b.z += g * sh.z;
        b.w += g * sh.w;
      }
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        v[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < hidden) {
          const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
          float4 r;
          if constexpr (kRes16)
            r = kLoadRes ? cached[s] : LoadRes4(dst + e);
          else
            r = kLoadRes ? cached[s] : *reinterpret_cast<const float4*>(dst + e);
          if constexpr (kPrior) {
            const float pw = prior_w[static_cast<std::size_t>(t) * kStreams + s];
            r = float4{__fmaf_rn(prior.x, pw, r.x), __fmaf_rn(prior.y, pw, r.y),
                       __fmaf_rn(prior.z, pw, r.z), __fmaf_rn(prior.w, pw, r.w)};
            // Retain the previous combine's F32 rounding boundary without
            // storing and reloading the intermediate residual.
            asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
          }
          v[s][c] = float4{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                           r.w + b.w * w[s]};
          if constexpr (kRes16)
            StoreRes4(dst + e, v[s][c]);
          else
            *reinterpret_cast<float4*>(dst + e) = v[s][c];
          {
            // One square-accumulation order for every instantiation. The
            // deferred path must stay bit-identical to the separate-store
            // path, and fast-math reorders a plain `ss += x*x + ...`
            // differently per template instantiation (gfx1151 stream 3), so
            // the two would start from sums differing in the last F32 bits
            // and disagree in the Q8 block scales. The pinned order is the
            // compiled order of the separate-store build this defers.
            const float4 n = v[s][c];
            if (s == 3) {
              ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
              ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
              ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
            } else {
              if (s == 0 && c == 0) {
                ss[s] = __fmul_rn(n.y, n.y);
                ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
              } else {
                ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
                ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
              }
              ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
              ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
            }
          }
        }
      }
    }
    if constexpr (!kNormalize)
      return;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      ss[k] = WaveSum(ss[k]);
      if (lane == 0) {
        shared[k][wave] = ss[k];
      }
    }
    __syncthreads();
    float scale[kStreams];
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      float total = 0.0F;
      for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
        total += shared[k][q];
      }
      scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    // One lane per stream writes the inverse RMS this row was normalized by.
    if constexpr (kInvRms) {
      if (threadIdx.x < kStreams)
        inv_rms[static_cast<std::size_t>(t) * kStreams + threadIdx.x] =
            scale[threadIdx.x];
    }
    const std::size_t num_blocks = hc_dim / 32;
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
#pragma unroll
      for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
        const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
        const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
        // Every lane of the wave takes part in the block reductions below,
        // so lanes past the row carry zeros instead of leaving.
        float4 n{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < hidden) {
          const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
          const float4 g =
              float4{__fmul_rn(gm.x, scale[s]), __fmul_rn(gm.y, scale[s]),
                     __fmul_rn(gm.z, scale[s]), __fmul_rn(gm.w, scale[s])};
          n = float4{__fmul_rn(v[s][c].x, g.x), __fmul_rn(v[s][c].y, g.y),
                     __fmul_rn(v[s][c].z, g.z), __fmul_rn(v[s][c].w, g.w)};
          const __half2 lo = __floats2half2_rn(n.x, n.y);
          const __half2 hi = __floats2half2_rn(n.z, n.w);
          if constexpr (!kInvRms) {
            __half* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
            *reinterpret_cast<__half2*>(out) = lo;
            *reinterpret_cast<__half2*>(out + 2) = hi;
          }
          norms[row71].bytes[s][c] = Pack71(lo, hi);
        }
        // Eight lanes hold one 32-wide block: absmax over them, then each
        // lane stores its four codes as one word.
        float max_abs =
            fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
        for (int off = 4; off > 0; off >>= 1) {
          max_abs = fmaxf(max_abs, XorLane(max_abs, off));
        }
        if (i < hidden) {
          const float d = max_abs / 127.0F;
          const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
          unsigned quant;
          if constexpr (Variant95 != 0) {
            quant = Word95(n, id);
          } else {
            const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
                static_cast<std::int8_t>(roundf(n.x * id))));
            const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
                static_cast<std::int8_t>(roundf(n.y * id))));
            const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
                static_cast<std::int8_t>(roundf(n.z * id))));
            const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
                static_cast<std::int8_t>(roundf(n.w * id))));
            quant = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
          }
          const std::size_t kb = e / 32;
          const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
          // Four K32 records per token. One wave writes 128 consecutive
          // code bytes and four consecutive scales to the private layout.
          auto* tile = Q8ActTile(xn_q8, num_blocks, t / 16, kb & ~std::size_t{3});
          const unsigned record = (t & 15u) * 4u + (kb & 3u);
          *reinterpret_cast<std::uint32_t*>(tile + 32 * record + pos) =
              quant;
          if (pos == 0) reinterpret_cast<float*>(tile + 2048)[record] = d;
        }
      }
    }
    // Every wave has consumed this row's scale scratch before reuse.
    if (row71 + 1 < Rows) __syncthreads();
  }
  Inject71<Rows, Compact85>(norms, inject_w, inject_out, base71);
}

// Strictly opt in and limit the feature to the private full-tile path.
unsigned Mode71(char branch) {
  const char* raw = std::getenv("SUPERROC_Q4_HC71");
  if (raw == nullptr || !*raw) return 0;
  if (*raw == branch) ++raw;
  return (*raw == '2' || *raw == '4') && !raw[1]
             ? static_cast<unsigned>(*raw - '0') : 0U;
}
