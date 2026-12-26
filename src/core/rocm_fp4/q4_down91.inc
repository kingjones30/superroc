// Weight staging for full 128-token panels only. Copy two code strips
// and one pre-swizzled scale strip per workgroup, already in LDS order.
template<bool kHcDown, unsigned Split = 0>
__launch_bounds__(256) __global__ void Q4Down91Kernel(
    const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::uint32_t order) {
  constexpr int BM = kHcDown ? 64 : 128, BN = Split ? 64 : 128, BK = 256 / BM;
  static_assert(Split <= 2 && (!Split || !kHcDown));
  constexpr int WM = kHcDown || Split == 2 ? 2 : 4, WN = 8 / WM;
  constexpr int m = kHcDown ? 256 : 2048;
  constexpr int num_kb = kHcDown ? 256 : 128;
  constexpr int steps = num_kb / BK;
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 16 KB to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kPlane = kABytes + kDwBytes + kBBytes + kDxBytes;
  constexpr int kLdsBytes = kPlane < 16384 ? 16384 : kPlane;
  static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(order, &row_tile, &tok_tile);
  const std::size_t r_block = static_cast<std::size_t>(row_tile) * BM;
  const std::size_t t_block = static_cast<std::size_t>(tok_tile) * BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  static_assert(steps == 64 && kABytes + kDwBytes == core::down91::kStage);
  const auto* weight = w + row_tile * steps * core::down91::kStage;
  const auto* act = x_blocks + (tt_block + wave_id % kTokTiles) * num_kb * kQ8ActTileBytes;
  int32x4_t a_lo, a_hi, b[BK];
  float a_scale, next_dx[BK];
  const auto fetch_stage = [&](int step) {
    const auto* slab = weight + step * core::down91::kStage;
    a_lo = reinterpret_cast<const int32x4_t*>(slab)[tid];
    a_hi = reinterpret_cast<const int32x4_t*>(slab)[256 + tid];
    a_scale = reinterpret_cast<const float*>(slab + kABytes)[tid];
    const auto* stage = act + step * BK * kQ8ActTileBytes;
    if constexpr (Split) {
      // Four token subtiles and two K slices. One wave per pair.
      static_assert(BK == 2 && kTokTiles == 4);
      const auto* tile = stage + (wave_id / kTokTiles) * kQ8ActTileBytes;
      b[0] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
      next_dx[0] = reinterpret_cast<const float*>(tile + kQ8ActScaleOffset)[sub_lane];
      return;
    }
#pragma unroll
    for (int i = 0; i < BK; ++i) {
      if constexpr (kHcDown) {
        b[i] = reinterpret_cast<const int32x4_t*>(stage)[i * 32 + lane_id];
        next_dx[i] = reinterpret_cast<const float*>(stage + 2048)[sub_lane * 4 + i];
      } else {
        const auto* tile = stage + i * kQ8ActTileBytes;
        b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        next_dx[i] = reinterpret_cast<const float*>(tile + kQ8ActScaleOffset)[sub_lane];
      }
    }
  };
  fetch_stage(0);
#pragma unroll 1
  for (int step = 0; step < steps; ++step) {
    reinterpret_cast<int32x4_t*>(lds)[tid] = a_lo;
    reinterpret_cast<int32x4_t*>(lds)[256 + tid] = a_hi;
    reinterpret_cast<float*>(lds + kABytes)[tid] = a_scale;
    if constexpr (Split) {
      const unsigned kb = wave_id / kTokTiles;
      const unsigned ts = wave_id % kTokTiles;
      s_b[kb][ts][lane_id] = b[0];
      if (lane_id < 16) s_dx[kb][ts][lane_id] = next_dx[0];
    } else {
#pragma unroll
    for (int i = 0; i < BK; ++i) {
      if constexpr (kHcDown) {
        const unsigned sub = lane_id & 7;
        const unsigned token = 4 * i + (lane_id >> 3);
        s_b[sub >> 1][wave_id][16 * (sub & 1) + (token ^ sub)] = b[i];
      } else {
        s_b[i][wave_id][lane_id] = b[i];
      }
      if (lane_id < 16) s_dx[i][wave_id][lane_id] = next_dx[i];
    }
    }
    __syncthreads();
    if (step + 1 < steps) fetch_stage(step + 1);

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane ^ (kHcDown ? 2 * kb : 0)];
        const int32x4_t b1 = s_b[kb][ts][16 + (sub_lane ^ (kHcDown ? 2 * kb + 1 : 0))];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            if constexpr (kHcDown) {
              // PACK63 requires its explicit rounded multiply and FMA.
              acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, static_cast<float>(c[l])),
                                       dw[i][l], acc[i][j][l]);
            } else {
              acc[i][j][l] += (dw[i][l] * dx) * static_cast<float>(c[l]);
            }
          }
        }
      }
      // Left alone the compiler hoists the next K block's operands above this
      // one's WMMAs, which spills registers on gfx1151: LLVM 23 in every form,
      // LLVM 22 only in the unsplit 128-token form. The fence costs the forms
      // that do not need it about 3%.
      if constexpr (__clang_major__ >= 23 || (!kHcDown && !Split))
        __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  __syncthreads();
  constexpr unsigned kOutputStride = kHcDown ? 36 : 32;
  static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
  float* tile_scratch =
      reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row] over 16 tokens x 32 rows.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          r_block +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          t_block +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      {
        if constexpr (kHcDown) {
          auto* dst = y + tok * m + r0 + static_cast<std::size_t>(row_l);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = src[q];
            *reinterpret_cast<__half2*>(dst + 4 * q) =
                __floats2half2_rn(HcScaledSilu(v.x), HcScaledSilu(v.y));
            *reinterpret_cast<__half2*>(dst + 4 * q + 2) =
                __floats2half2_rn(HcScaledSilu(v.z), HcScaledSilu(v.w));
          }
        } else {
          auto* dst = reinterpret_cast<float4*>(
              y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            dst[q] = src[q];
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}
