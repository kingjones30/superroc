// Included once by fp5_dense_gemm.hip inside its anonymous namespace.

// Wide FP5 prompt GEMM with the weights held in registers: one 256-row by
// 128-token tile per group, eight waves of 32 rows, two K blocks per stage.
// A lane reads the K block of its row that its half of the wave owns, decodes
// it, and gets the other block's fragment from its peer (permlanex16).
// Activations pass through a 16 KiB stage in group memory.
//
// What it saves against the staged-weight kernel: one group-memory round
// trip for every weight; a block is one 16-byte and one 8-byte load at an
// address that moves by a scalar per stage. Rows past m and tokens past the
// batch read the last valid one, so nothing is masked, and they are never
// stored.
//
// The scheduling fences keep the next stage's loads above the products and
// one stage of operands alive at a time; without them the newer supported
// compiler runs out of registers.
//
// The products and their order are those of Fp5DenseGemmKernel, so every
// output bit is equal. Needs m % 256 == 0 and k % 64 == 0.
template <bool kPlain>
__launch_bounds__(256) __global__ void Fp5LaneGemmKernel(
    const std::uint8_t* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ out, float* __restrict__ gate, std::uint32_t batch,
    std::uint32_t m, std::uint32_t k, std::uint32_t order,
    std::uint32_t x_stride) {
  using Word4 = __attribute__((__ext_vector_type__(4))) std::uint32_t;
  using Word8 = __attribute__((__ext_vector_type__(8))) std::uint32_t;
  constexpr int kRows = 256;
  constexpr int kToks = 128;
  constexpr int kRowTiles = 2;  // per wave
  constexpr int kTokTiles = 8;
  constexpr int kOutToks = 16;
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
  superroc::models::qwen38_flash_next::rocm::GridTile(order, &row_tile,
                                                      &tok_tile);
  const std::uint32_t r_block = row_tile * kRows;
  const std::uint32_t t_block = tok_tile * kToks;
  const int num_kb = static_cast<int>(k / 32);
  const int num_stages = num_kb / 2;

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
  const std::uint32_t stage_tok_u = static_cast<std::uint32_t>(stage_tok);
  const std::uint32_t x_off =
      (t_block + stage_tok_u < batch ? t_block + stage_tok_u : batch - 1) *
          x_stride * 2 +
      static_cast<std::uint32_t>(tid & 1) * 64;
  const int stage_swizzle = (stage_tok >> 1) & 3;
  const int read_swizzle = (sub >> 1) & 3;

  constexpr std::uint32_t kBlockBytes = 21;
  const std::uint32_t owned_k =
      static_cast<std::uint32_t>((sub & 1) ^ half);
  std::uint32_t w_off[kRowTiles];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i) {
    const std::uint32_t row =
        r_block + static_cast<std::uint32_t>(wave * 32 + i * 16 + sub);
    const std::uint32_t clamped = row < m ? row : m - 1;
    w_off[i] = (clamped * static_cast<std::uint32_t>(num_kb) + owned_k) *
               kBlockBytes;
  }
  std::uint32_t code4[kRowTiles][4];
  std::uint32_t tail[kRowTiles][2];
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
      __builtin_memcpy(tail[i], blk + 13, 8);
    }
    const auto* src =
        reinterpret_cast<const Word4*>(x_stage + static_cast<std::size_t>(x_off));
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      act[c] = src[c];
    }
  };

  fetch(0);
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
    std::uint32_t now_tail[kRowTiles][2];
    __builtin_memcpy(now4, code4, sizeof(now4));
    __builtin_memcpy(now_tail, tail, sizeof(now_tail));
    if (s + 1 < num_stages) {
      fetch((s + 1) * 2);
    }
    __builtin_amdgcn_sched_barrier(0);
    std::uint32_t lo[kRowTiles][8];
    std::uint32_t hi[kRowTiles][8];
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
      const std::uint32_t high =
          (now_tail[i][0] >> 24) | (now_tail[i][1] << 8);
      const std::uint8_t scale =
          static_cast<std::uint8_t>(now_tail[i][1] >> 24);
      __half2 h[16];
      Fp5DecodeBlock(now4[i], high, scale, h);
      __builtin_memcpy(lo[i], h, 32);
      __builtin_memcpy(hi[i], h + 8, 32);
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
        const Word4* tok = s_lds + (kb * kToks + j * 16 + sub) * 4;
        const auto fragment = [&](int hh) {
          const Word4 c0 = tok[(2 * hh) ^ read_swizzle];
          const Word4 c1 = tok[(2 * hh + 1) ^ read_swizzle];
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

  // Transpose through group memory so that every store covers 32 consecutive
  // rows of one token, a full 128-byte line.
  float* scratch = reinterpret_cast<float*>(s_lds) + wave * kOutToks * kStride;
  const std::uint32_t r0 = r_block + static_cast<std::uint32_t>(wave * 32);
  const int row_l = (lane & 1) * 16;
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
    // A lane pair stores one token's 32 rows as eight float4.
    const int tok_l = lane >> 1;
    const std::uint32_t tok = t_block + static_cast<std::uint32_t>(j * 16) +
                              static_cast<std::uint32_t>(tok_l);
    if (tok >= batch || r0 >= m) {
      __builtin_amdgcn_wave_barrier();
      continue;
    }
    const auto at = [&](int t, int v) {
      return *reinterpret_cast<const float4*>(scratch + t * kStride + row_l +
                                              v * 4);
    };
    if constexpr (kPlain) {
      (void)gate;
      auto* dst = reinterpret_cast<float4*>(
          out + static_cast<std::size_t>(tok) * m + r0 + row_l);
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        dst[v] = at(tok_l, v);
      }
    } else {
      const std::size_t width = m / 2;
      const std::size_t row = static_cast<std::size_t>(r0) + row_l;
      auto* dst = reinterpret_cast<float4*>(
          Fp5SplitOut(out, gate, tok, row, width));
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        dst[v] = at(tok_l, v);
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

// SUPERROC_FP5_LANE=0 keeps the staged-weight kernel everywhere.
bool Fp5LaneEnabled() {
  static const bool on = [] {
    const char* v = ::superroc::core::GetEnv("SUPERROC_FP5_LANE");
    return v == nullptr || std::strcmp(v, "0") != 0;
  }();
  return on;
}

// Measured in pairs on whole models, prompts in tok/s: Qwen3.8 27B (widths
// 5,120 and 17,408) +7 %, Gemma 4 26B (2,816) +3.5 %, NemoChonk (3,072) equal,
// but Muse Glimmer (6,656 and 19,968) -20 % and Gemma 4 31B (5,376 and 21,504)
// -3 %. Those two stay on the staged-weight kernel, whose results are the same
// bits.
bool Fp5LaneSlow(std::size_t width) {
  return width % 6656 == 0 || width % 5376 == 0;
}

bool Fp5LaneTakes(std::size_t batch, std::size_t m, std::size_t k) {
  return batch >= 64 && m % 256 == 0 && k % 64 == 0 && !Fp5LaneSlow(m) &&
         !Fp5LaneSlow(k) && Fp5LaneEnabled();
}
