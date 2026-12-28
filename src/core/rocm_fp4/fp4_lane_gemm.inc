// Included once by fp4_f16_prefill.hip, inside its anonymous namespace.

/// Where a finished tile goes: one [batch][m] matrix, the q|gate pair of
/// the 512-row interleave, raw rows plus the fused convolution, one
/// [batch][m] matrix of halves (y points to halves then), or the
/// residual add (y points to floats, y += value).
enum class LaneGemmOut { kDense, kSplit, kConv, kHalf, kResidual };

/// Wide FP4 prompt GEMM with the weights held in registers: one 256-row by
/// 128-token tile per group, eight waves of 32 rows, two K blocks per stage.
/// A lane reads the K block of its row that its half of the wave owns, decodes
/// it, and gets the other block's fragment from its peer (permlanex16).
/// Activations pass through a 16 KiB stage in group memory.
///
/// What it saves against the staged-weight kernels: one group-memory round
/// trip for every weight; a block is one 16-byte and one 4-byte load at an
/// address that moves by a scalar per stage; and one test per tile, not per
/// block, picks the weight tensor. Rows past m and tokens past the batch read
/// the last valid one, so nothing is masked, and they are never stored.
///
/// The scheduling fences keep the next stage's loads above the products and
/// one stage of operands alive at a time; without them the newer supported
/// compiler runs out of registers.
///
/// The products and their order are those of the other FP4 F16 kernels, so
/// every output bit is equal. Needs m % 32 == 0 and K % 64 == 0.
/// Rows [0, split) come from w0 (type 101 when kFast0), the rest from w1.
/// kPartial leaves out the columns of 16 tokens behind the last one.
/// kOwnStart replays the large tile's K order (its first 256-column
/// block is the row group's own, wrapping around). Needs k % 256 == 0.
template<LaneGemmOut kOut, bool kFast0, bool kFast1, bool kPartial = false,
         bool kOwnStart = false>
__launch_bounds__(256) __global__ void Fp4LaneGemmKernel(
    const void* __restrict__ w0, const void* __restrict__ w1,
    const __half* __restrict__ x, float* __restrict__ y,
    float* __restrict__ y2, const float* __restrict__ conv_w,
    std::uint32_t batch, std::uint32_t m, std::uint32_t k, std::uint32_t split,
    std::uint32_t checkpoint_tokens, std::uint32_t checkpoint2_tokens,
    std::uint32_t order, std::uint32_t x_stride) {
  using Word4 = __attribute__((__ext_vector_type__(4))) std::uint32_t;
  using Word8 = __attribute__((__ext_vector_type__(8))) std::uint32_t;
  constexpr int kRows = 256;
  constexpr int kToks = 128;
  constexpr int kRowTiles = 2;  // per wave
  constexpr int kTokTiles = 8;
  constexpr bool kConv = kOut == LaneGemmOut::kConv;
  // The convolution needs whole 32-token neighborhoods in group memory.
  constexpr int kOutToks = kConv ? static_cast<int>(kSsmProjectionTileTokens) : 16;
  constexpr int kOutGroups = kOutToks / 16;
  constexpr int kStride = 36;  // 32 rows and padding against bank conflicts
  constexpr int kStageChunks = 2 * kToks * 4;
  constexpr int kOutChunks = 8 * kOutToks * kStride / 4;
  __shared__ __attribute__((aligned(16)))
  Word4 s_lds[kOutChunks < kStageChunks ? kStageChunks : kOutChunks];

  const int tid = static_cast<int>(threadIdx.x) & 255;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(order, &row_tile, &tok_tile);
  const std::uint32_t r_block = row_tile * kRows;
  const std::uint32_t t_block = tok_tile * kToks;
  const int num_kb = static_cast<int>(k / 32);
  // K stages of 64 columns run in the large tile's order when kOwnStart
  // holds: the first 256-column block is the row group's own, wrapping
  // around, so the sums match it bit for bit. Needs k % 256 == 0.
  const int num_stages = num_kb / 2;
  const int num_blocks =
      (kOwnStart && k % 256 == 0) ? static_cast<int>(k / 256) : 0;
  const int first_block =
      num_blocks > 0 ? static_cast<int>(row_tile % (unsigned)num_blocks)
                     : 0;
  const auto stage_kb0 = [&](int s) {
    if (num_blocks == 0) return s * 2;
    const int at = (s >> 2) + first_block;
    return (((at >= num_blocks ? at - num_blocks : at) << 2) | (s & 3))
           << 1;
  };

  v8f acc[kRowTiles][kTokTiles];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8f{};
    }
  }

  // Two lanes stage one token's 64 elements, half each. The four 16-byte
  // chunks of a token's K block are permuted by token so that a fragment read
  // (16 tokens at once) covers all bank groups.
  const int stage_tok = tid >> 1;
  const std::uint32_t x_off =
      min(t_block + static_cast<std::uint32_t>(stage_tok), batch - 1) *
          x_stride * 2 +
      (tid & 1) * 64;
  const int stage_swizzle = (stage_tok >> 1) & 3;
  const int read_swizzle = (sub >> 1) & 3;

  const auto products = [&]<bool kFast>(const std::uint8_t* w,
                                        std::uint32_t first_row) {
    constexpr std::uint32_t kBlockBytes = kFast ? 17 : 18;
    const std::uint32_t owned_k = (sub & 1) ^ half;
    std::uint32_t w_off[kRowTiles];
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
      const std::uint32_t row =
          min(r_block + static_cast<std::uint32_t>(wave * 32 + i * 16 + sub),
              m - 1);
      w_off[i] = ((row - first_row) * num_kb + owned_k) * kBlockBytes;
    }
    std::uint32_t code4[kRowTiles][4];
    std::uint32_t tail[kRowTiles];
    Word4 act[4];
    const auto fetch = [&](int kb0) {
      const std::uint8_t* w_stage =
          w + static_cast<std::size_t>(kb0) * kBlockBytes;
      const std::uint8_t* x_stage = reinterpret_cast<const std::uint8_t*>(x) +
                                    static_cast<std::size_t>(kb0) * 64;
      // Opaque scalars: the stage step stays out of the vector registers.
      __asm__("" : "+s"(w_stage));
      __asm__("" : "+s"(x_stage));
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
        const std::uint8_t* blk = w_stage + static_cast<std::size_t>(w_off[i]);
        __builtin_memcpy(code4[i], blk, 16);
        __builtin_memcpy(&tail[i], blk + kBlockBytes - 4, 4);
      }
      const auto* src = reinterpret_cast<const Word4*>(
          x_stage + static_cast<std::size_t>(x_off));
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        act[c] = src[c];
      }
    };

    fetch(stage_kb0(0));
    for (int s = 0; s < num_stages; ++s) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_lds[((tid & 1) * kToks + stage_tok) * 4 + (c ^ stage_swizzle)] =
            act[c];
      }
      __syncthreads();
      // The stage stores waited for every load, so this stage's weights have
      // arrived too. The next loads go out first and the decode runs in their
      // shadow; the other way round costs 2 to 3 %.
      std::uint32_t now4[kRowTiles][4];
      std::uint32_t now_tail[kRowTiles];
      __builtin_memcpy(now4, code4, sizeof(now4));
      __builtin_memcpy(now_tail, tail, sizeof(now_tail));
      if (s + 1 < num_stages) {
        fetch(stage_kb0(s + 1));
      }
      __builtin_amdgcn_sched_barrier(0);
      std::uint32_t lo[kRowTiles][8];
      std::uint32_t hi[kRowTiles][8];
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
        fp4_f16::Fp4DecodeBlockTail<kFast>(now4[i], now_tail[i], lo[i], hi[i]);
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const auto side = [&](const std::uint32_t own[8]) {
          std::uint32_t v[8];
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            v[q] = kb == 0 ? own[q]
                           : __builtin_amdgcn_permlanex16(
                                 own[q], own[q], 0x76543210U, 0xFEDCBA98U,
                                 false, false);
          }
          v16h out;
          __builtin_memcpy(&out, v, 32);
          return out;
        };
        v16h a_lo[kRowTiles];
        v16h a_hi[kRowTiles];
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i) {
          a_lo[i] = side(lo[i]);
          a_hi[i] = side(hi[i]);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < kTokTiles; ++j) {
          if (kPartial && t_block + j * 16 >= batch) {
            continue;
          }
          const Word4* tok = s_lds + (kb * kToks + j * 16 + sub) * 4;
          const auto fragment = [&](int h) {
            const Word4 c0 = tok[(2 * h) ^ read_swizzle];
            const Word4 c1 = tok[(2 * h + 1) ^ read_swizzle];
            return __builtin_bit_cast(
                v16h, Word8{c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2],
                            c1[3]});
          };
          const v16h b_lo = fragment(0);
          const v16h b_hi = fragment(1);
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (int i = 0; i < kRowTiles; ++i) {
            acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
            acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
          }
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      __syncthreads();
    }
  };
  const bool first = r_block < split;
  const auto* w0_bytes = static_cast<const std::uint8_t*>(w0);
  const auto* w1_bytes = static_cast<const std::uint8_t*>(w1);
  if constexpr (kFast0 == kFast1) {
    products.template operator()<kFast0>(first ? w0_bytes : w1_bytes,
                                         first ? 0U : split);
  } else if (first) {
    products.template operator()<kFast0>(w0_bytes, 0U);
  } else {
    products.template operator()<kFast1>(w1_bytes, split);
  }

  // Transpose through group memory so that every store covers 32 consecutive
  // rows of one token, a full 128-byte line.
  float* scratch = reinterpret_cast<float*>(s_lds) + wave * kOutToks * kStride;
  const std::uint32_t r0 = r_block + wave * 32;
  const int row_l = (lane & 1) * 16;
#pragma unroll
  for (int j = 0; j < kTokTiles; j += kOutGroups) {
#pragma unroll
    for (int g = 0; g < kOutGroups; ++g) {
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          scratch[(sub + g * 16) * kStride + 16 * i + 2 * l + half] =
              acc[i][j + g][l];
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int g = 0; g < kOutGroups; ++g) {
      // A lane pair stores one token's 32 rows as eight float4.
      const int tok_l = (lane >> 1) + g * 16;
      const std::size_t tok = t_block + j * 16 + tok_l;
      if (tok >= batch || r0 >= m) {
        continue;
      }
      const auto at = [&](int t, int v) {
        return *reinterpret_cast<const float4*>(scratch + t * kStride + row_l +
                                                v * 4);
      };
      if constexpr (kConv) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const std::uint32_t row = r0 + row_l + v * 4;
          const float4 x3 = at(tok_l, v);
          // Raw rows survive where a later reader needs them: tile edges
          // (the boundary convolution), the pass end (the next history) and
          // the three rows before each checkpoint (its history).
          if (row >= split || tok_l < 3 || tok_l >= kOutToks - 3 ||
              tok + 3 >= batch ||
              (tok < checkpoint_tokens && tok + 3 >= checkpoint_tokens) ||
              (tok < checkpoint2_tokens && tok + 3 >= checkpoint2_tokens)) {
            *reinterpret_cast<float4*>(y + tok * m + row) = x3;
          }
          if (row < split && tok_l >= 3) {
            const float4 x0 = at(tok_l - 3, v);
            const float4 x1 = at(tok_l - 2, v);
            const float4 x2 = at(tok_l - 1, v);
            const auto* taps =
                reinterpret_cast<const float4*>(conv_w + row * 4);
            const float4 t0 = taps[0];
            const float4 t1 = taps[1];
            const float4 t2 = taps[2];
            const float4 t3 = taps[3];
            *reinterpret_cast<float4*>(y2 + tok * split + row) =
                float4{SsmConv4Value(t0, x0.x, x1.x, x2.x, x3.x),
                       SsmConv4Value(t1, x0.y, x1.y, x2.y, x3.y),
                       SsmConv4Value(t2, x0.z, x1.z, x2.z, x3.z),
                       SsmConv4Value(t3, x0.w, x1.w, x2.w, x3.w)};
          }
        }
      } else if constexpr (kOut == LaneGemmOut::kHalf) {
        auto* dst = reinterpret_cast<__half2*>(
            reinterpret_cast<__half*>(y) + tok * m + r0 + row_l);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const float4 value = at(tok_l, v);
          dst[2 * v] = __floats2half2_rn(value.x, value.y);
          dst[2 * v + 1] = __floats2half2_rn(value.z, value.w);
        }
      } else if constexpr (kOut == LaneGemmOut::kResidual) {
        // Adds after the dot product, like the residual epilogue.
        const std::size_t row = r0 + row_l;
        auto* dst = reinterpret_cast<float4*>(y + tok * m + row);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const float4 add = at(tok_l, v);
          const float4 cur = dst[v];
          dst[v] = float4{__fadd_rn(cur.x, add.x),
                          __fadd_rn(cur.y, add.y),
                          __fadd_rn(cur.z, add.z),
                          __fadd_rn(cur.w, add.w)};
        }
      } else {
        const std::size_t row = r0 + row_l;
        auto* dst = reinterpret_cast<float4*>(
            kOut == LaneGemmOut::kSplit ? Fp4SplitOut(y, y2, tok, row, m / 2)
                                        : y + tok * m + row);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          dst[v] = at(tok_l, v);
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

/// The rounding guard of the Qwen prefill epilogue: the barrier keeps
/// the producer from fusing with the conversion, so halfway values
/// round like the standalone float producer.
__device__ __forceinline__ __half LaneRoundHalf(float value) {
  __asm__ volatile("" : "+v"(value));
  return __float2half_rn(value);
}

__device__ __forceinline__ float LanePinned(float value) {
  __asm__ volatile("" : "+v"(value));
  return value;
}

/// 1 / (1 + exp(-g)) with the bits of the plain expression in a file that is
/// compiled for exact division. This file's options turn that expression into
/// the short exponential and a bare reciprocal, one unit apart now and then:
/// enough for other words in one reply of seven. Here the steps are written
/// out: exp as the compiler expands it, then the full division.
__device__ __forceinline__ float LaneSigmoidExact(float g) {
  constexpr float kHi = 0x1.715476p+0F;
  constexpr float kLo = 0x1.4ae0bep-26F;
  const float x = -g;
  const float t = LanePinned(__fmul_rn(x, kHi));
  const float low = __fmaf_rn(x, kLo, __fmaf_rn(x, kHi, -t));
  const float whole = __builtin_rintf(t);
  const float part = LanePinned(LanePinned(t - whole) + low);
  float e = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(part),
                                    static_cast<int>(whole));
  e = x < -0x1.9d1da0p+6F ? 0.0F : e;
  e = x > 0x1.62e430p+6F ? __builtin_inff() : e;
  const float den = LanePinned(1.0F + e);
  bool unused = false;
  bool scaled = false;
  const float d = __builtin_amdgcn_div_scalef(1.0F, den, false, &unused);
  const float n = __builtin_amdgcn_div_scalef(1.0F, den, true, &scaled);
  float r = __builtin_amdgcn_rcpf(d);
  r = __fmaf_rn(__fmaf_rn(-d, r, 1.0F), r, r);
  float q = LanePinned(__fmul_rn(n, r));
  q = __fmaf_rn(__fmaf_rn(-d, q, n), r, q);
  const float rest = __fmaf_rn(-d, q, n);
  return __builtin_amdgcn_div_fixupf(
      __builtin_amdgcn_div_fmasf(rest, r, q, scaled), den, 1.0F);
}

/// Gate/up pair form of the lane tile: one 128-channel by 128-token
/// group, eight waves of 16 channels; row tile 0 of a wave is the 16
/// gate rows, row tile 1 the 16 up rows of the same channels (two
/// weight tensors, one type). K stages run in the large tile's
/// kOwnStart order keyed to the row group's number, so every output
/// bit equals today's pair kernel. The gate and up sums of a channel
/// share a lane, so the fused epilogue (sigmoid of the gate,
/// RoundActivation, half store) needs no exchange between lanes; it
/// still goes through the lane transpose, whose 16 contiguous halves
/// per lane beat scattered half stores across the token stride.
template<bool kFast, bool kOwnStart = false>
__launch_bounds__(256) __global__ void Fp4LanePairGemmKernel(
    const void* __restrict__ w_gate, const void* __restrict__ w_up,
    const __half* __restrict__ x, __half* __restrict__ y,
    std::uint32_t batch, std::uint32_t m, std::uint32_t k,
    std::uint32_t order, std::uint32_t x_stride) {
  using Word4 = __attribute__((__ext_vector_type__(4))) std::uint32_t;
  using Word8 = __attribute__((__ext_vector_type__(8))) std::uint32_t;
  constexpr int kChan = 128;
  constexpr int kToks = 128;
  constexpr int kRowTiles = 2;  // 0 = gate, 1 = up
  constexpr int kTokTiles = 8;
  constexpr int kOutToks = 16;
  constexpr int kStride = 36;
  constexpr int kStageChunks = 2 * kToks * 4;
  constexpr int kOutChunks = 8 * kOutToks * kStride / 4;
  __shared__ __attribute__((aligned(16)))
  Word4 s_lds[kOutChunks < kStageChunks ? kStageChunks : kOutChunks];

  const int tid = static_cast<int>(threadIdx.x) & 255;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(order, &row_tile, &tok_tile);
  const std::uint32_t r_block = row_tile * kChan;
  const std::uint32_t t_block = tok_tile * kToks;
  const int num_kb = static_cast<int>(k / 32);
  const int num_stages = num_kb / 2;
  const int num_blocks =
      (kOwnStart && k % 256 == 0) ? static_cast<int>(k / 256) : 0;
  const int first_block =
      num_blocks > 0 ? static_cast<int>(row_tile % (unsigned)num_blocks)
                     : 0;
  const auto stage_kb0 = [&](int s) {
    if (num_blocks == 0) return s * 2;
    const int at = (s >> 2) + first_block;
    return (((at >= num_blocks ? at - num_blocks : at) << 2) | (s & 3))
           << 1;
  };

  v8f acc[kRowTiles][kTokTiles];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8f{};
    }
  }

  // Two lanes stage one token's 64 elements, half each. The four
  // 16-byte chunks of a token's K block are permuted by token so that
  // a fragment read (16 tokens at once) covers all bank groups.
  const int stage_tok = tid >> 1;
  const std::uint32_t x_off =
      min(t_block + static_cast<std::uint32_t>(stage_tok), batch - 1) *
          x_stride * 2 +
      (tid & 1) * 64;
  const int stage_swizzle = (stage_tok >> 1) & 3;
  const int read_swizzle = (sub >> 1) & 3;

  // One channel set for both tensors: the gate and up rows of the
  // wave's 16 channels share the K ownership of the single tile.
  constexpr std::uint32_t kBlockBytes = kFast ? 17 : 18;
  const std::uint32_t owned_k = (sub & 1) ^ half;
  const std::uint32_t w_row =
      min(r_block + static_cast<std::uint32_t>(wave * 16 + sub), m - 1);
  const std::uint32_t w_off =
      (w_row * static_cast<std::uint32_t>(num_kb) + owned_k) *
      kBlockBytes;
  const auto* g_base = static_cast<const std::uint8_t*>(w_gate);
  const auto* u_base = static_cast<const std::uint8_t*>(w_up);
  std::uint32_t code4_g[4], code4_u[4];
  std::uint32_t tail_g, tail_u;
  Word4 act[4];
  const auto fetch = [&](int kb0) {
    const std::uint8_t* g_stage =
        g_base + static_cast<std::size_t>(kb0) * kBlockBytes;
    const std::uint8_t* u_stage =
        u_base + static_cast<std::size_t>(kb0) * kBlockBytes;
    const std::uint8_t* x_stage = reinterpret_cast<const std::uint8_t*>(x) +
                                  static_cast<std::size_t>(kb0) * 64;
    // Opaque scalars: the stage step stays out of the vector registers.
    __asm__("" : "+s"(g_stage));
    __asm__("" : "+s"(u_stage));
    __asm__("" : "+s"(x_stage));
    const std::uint8_t* gb = g_stage + static_cast<std::size_t>(w_off);
    __builtin_memcpy(code4_g, gb, 16);
    __builtin_memcpy(&tail_g, gb + kBlockBytes - 4, 4);
    const std::uint8_t* ub = u_stage + static_cast<std::size_t>(w_off);
    __builtin_memcpy(code4_u, ub, 16);
    __builtin_memcpy(&tail_u, ub + kBlockBytes - 4, 4);
    const auto* src = reinterpret_cast<const Word4*>(
        x_stage + static_cast<std::size_t>(x_off));
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      act[c] = src[c];
    }
  };

  fetch(stage_kb0(0));
  for (int s = 0; s < num_stages; ++s) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      s_lds[((tid & 1) * kToks + stage_tok) * 4 + (c ^ stage_swizzle)] =
          act[c];
    }
    __syncthreads();
    // The stage stores waited for every load, so this stage's weights
    // have arrived too. The next loads go out first and the decode runs
    // in their shadow.
    std::uint32_t now4_g[4], now4_u[4];
    std::uint32_t now_tail_g, now_tail_u;
    __builtin_memcpy(now4_g, code4_g, sizeof(now4_g));
    __builtin_memcpy(now4_u, code4_u, sizeof(now4_u));
    __builtin_memcpy(&now_tail_g, &tail_g, sizeof(now_tail_g));
    __builtin_memcpy(&now_tail_u, &tail_u, sizeof(now_tail_u));
    if (s + 1 < num_stages) {
      fetch(stage_kb0(s + 1));
    }
    __builtin_amdgcn_sched_barrier(0);
    std::uint32_t lo_g[8], hi_g[8], lo_u[8], hi_u[8];
    fp4_f16::Fp4DecodeBlockTail<kFast>(now4_g, now_tail_g, lo_g, hi_g);
    fp4_f16::Fp4DecodeBlockTail<kFast>(now4_u, now_tail_u, lo_u, hi_u);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const auto side = [&](const std::uint32_t own[8]) {
        std::uint32_t v[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          v[q] = kb == 0 ? own[q]
                         : __builtin_amdgcn_permlanex16(
                               own[q], own[q], 0x76543210U, 0xFEDCBA98U,
                               false, false);
        }
        v16h out;
        __builtin_memcpy(&out, v, 32);
        return out;
      };
      const v16h ga_lo = side(lo_g);
      const v16h ga_hi = side(hi_g);
      const v16h ua_lo = side(lo_u);
      const v16h ua_hi = side(hi_u);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        const Word4* tok = s_lds + (kb * kToks + j * 16 + sub) * 4;
        const auto fragment = [&](int h) {
          const Word4 c0 = tok[(2 * h) ^ read_swizzle];
          const Word4 c1 = tok[(2 * h + 1) ^ read_swizzle];
          return __builtin_bit_cast(
              v16h, Word8{c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2],
                          c1[3]});
        };
        const v16h b_lo = fragment(0);
        const v16h b_hi = fragment(1);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][j] = Wmma(ga_lo, b_lo, acc[0][j]);
        acc[0][j] = Wmma(ga_hi, b_hi, acc[0][j]);
        acc[1][j] = Wmma(ua_lo, b_lo, acc[1][j]);
        acc[1][j] = Wmma(ua_hi, b_hi, acc[1][j]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }

  // Transpose through group memory so that one token's 16 gate and 16
  // up rows sit side by side; the even lane of a pair then fuses both
  // halves for its 16 channels into 16 contiguous halves.
  float* scratch = reinterpret_cast<float*>(s_lds) + wave * 16 * kStride;
  const std::uint32_t r0 = r_block + wave * 16;
  const auto fuse = [&](float g, float u) {
    return LaneRoundHalf(
        __fmul_rn(LanePinned(__fmul_rn(g, LaneSigmoidExact(g))), u));
  };
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        scratch[sub * kStride + 16 * i + 2 * l + half] = acc[i][j][l];
      }
    }
    __builtin_amdgcn_wave_barrier();
    // A lane pair stores one token's 32 rows as gate and up halves.
    const int tok_l = lane >> 1;
    const std::size_t tok = t_block + j * 16 + tok_l;
    // All sixteen results first, then the stores: 6 % less time than a store
    // after every result.
    __half held[16];
    if ((lane & 1) == 0) {
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const float4 g4 = *reinterpret_cast<const float4*>(
            scratch + tok_l * kStride + v * 4);
        const float4 u4 = *reinterpret_cast<const float4*>(
            scratch + tok_l * kStride + 16 + v * 4);
        held[4 * v] = fuse(g4.x, u4.x);
        held[4 * v + 1] = fuse(g4.y, u4.y);
        held[4 * v + 2] = fuse(g4.z, u4.z);
        held[4 * v + 3] = fuse(g4.w, u4.w);
      }
    }
    if ((lane & 1) == 0 && tok < batch && r0 < m) {
      auto* dst = reinterpret_cast<__half*>(y) + tok * m + r0;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        dst[c] = held[c];
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

/// SUPERROC_FP4_LANE_GEMM=0 keeps the staged-weight kernels everywhere. The
/// kernel is measured on gfx1151 only, so other devices keep them too.
bool LaneGemmEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("SUPERROC_FP4_LANE_GEMM");
    return v == nullptr || std::strcmp(v, "0") != 0;
  }();
  if (!on) {
    return false;
  }
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    return false;
  }
  static thread_local int cached = -1;
  static thread_local bool supported = false;
  if (device != cached) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, device) != hipSuccess) {
      return false;
    }
    supported = std::strncmp(props.gcnArchName, "gfx1151", 7) == 0 &&
                (props.gcnArchName[7] == '\0' || props.gcnArchName[7] == ':');
    cached = device;
  }
  return supported;
}

/// Fewest tokens a launch takes this tile with, measured per shape from 128
/// to 4,096 tokens. A dense shape of fewer than 1,536 rows makes too few
/// 256-row tiles on a short pass to fill the device and keeps its 64-row
/// tiles there.
constexpr std::size_t kLaneGemmTokens = 128;
constexpr std::size_t kLaneGemmNarrowTokens = 1024;
constexpr std::size_t kLaneGemmNarrowRows = 1536;

bool LaneGemmTakes(std::size_t batch, std::size_t m, std::size_t k) {
  return batch >= (m < kLaneGemmNarrowRows ? kLaneGemmNarrowTokens
                                           : kLaneGemmTokens) &&
         m % 256 == 0 && k % 64 == 0 && LaneGemmEnabled();
}

/// Whether empty token places of the last block are worth a question: the pass
/// is short and at least one column of 16 tokens of that block is empty.
bool PartialTokenTile(std::size_t batch) {
  return batch < 512 && (batch - 1) % 128 < 112;
}

template<LaneGemmOut kOut>
void LaunchLaneGemm(const void* w, const __half* x, float* y, float* y2,
                    std::size_t batch, std::size_t m, std::size_t k, bool fast,
                    hipStream_t stream, std::uint32_t order,
                    std::size_t x_stride) {
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>(m / 256));
  const auto launch = [&](auto kernel_fn) {
    hipLaunchKernelGGL(kernel_fn, grid, dim3(kThreads), 0, stream, w, w, x, y,
                       y2, nullptr, static_cast<std::uint32_t>(batch),
                       static_cast<std::uint32_t>(m),
                       static_cast<std::uint32_t>(k),
                       static_cast<std::uint32_t>(m), 0U, 0U, order,
                       static_cast<std::uint32_t>(x_stride));
  };
  if constexpr (kOut == LaneGemmOut::kDense) {
    if (PartialTokenTile(batch)) {
      fast ? launch(Fp4LaneGemmKernel<kOut, true, true, true>)
           : launch(Fp4LaneGemmKernel<kOut, false, false, true>);
      return;
    }
  }
  fast ? launch(Fp4LaneGemmKernel<kOut, true, true>)
       : launch(Fp4LaneGemmKernel<kOut, false, false>);
}
