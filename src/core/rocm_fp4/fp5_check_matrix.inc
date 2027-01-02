// Nine to 32 reply rows against one read of the weights, on the matrix unit.
// Included by fp5_dense_rows.hip.
//
// One group of four waves owns 16 weight rows. Each lane reads the 21 bytes
// of its own weight row, the lower half decodes the first 16 codes and the
// upper half the last 16, and the halves hand them over. One wave keeps 8 of
// the 32 running sums (block b goes to sum b % 32) for all 16 x 16 pairs of
// weight row and input row at once, folds its branch in registers, and the
// group folds the last two levels through shared memory. Two such groups of
// waves side by side serve 17 to 32 input rows.
//
// The sums keep today's order: the same per-block products added in the same
// tree, so a row kept beside others gets the bits it gets alone.

typedef int Fp5CheckI32x4 __attribute__((ext_vector_type(4)));
typedef int Fp5CheckI32x8 __attribute__((ext_vector_type(8)));
typedef int Fp5CheckLoad4 __attribute__((ext_vector_type(4), aligned(4)));

inline constexpr int kFp5CheckWaves = 4;                // that share the sums
inline constexpr int kFp5CheckSums = 32 / kFp5CheckWaves;  // of one wave
inline constexpr int kFp5CheckStride = kFp5CheckWaves;  // from sum to sum
inline constexpr int kFp5CheckAhead = 4;  // blocks read before the first is used

// Orders shared memory between the waves of a group.
__device__ __forceinline__ void fp5_check_meet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// The value of the same lane in the other half of the wave.
__device__ __forceinline__ uint32_t fp5_check_other_half(uint32_t v) {
  return __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xfedcba98u, false,
                                      false);
}

// One scale byte through the same two permutes: down for the low half, along
// for the high half.
__device__ __forceinline__ float fp5_check_scales(uint32_t e, bool low) {
  const uint32_t v =
      __builtin_bit_cast(uint32_t, ::superroc::core::Fp5ScaleOf(e));
  const uint32_t down = fp5_check_other_half(v);
  const uint32_t along = __builtin_amdgcn_permlane16(0u, v, 0x77553311u,
                                                     0xffddbb99u, false, false);
  return __builtin_bit_cast(float, low ? down : along);
}

// Lane `Lane` of each half, for the whole half.
template<int Lane>
__device__ __forceinline__ float fp5_check_share(float v) {
  constexpr int kRowShare = 0x150;
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v),
                                         kRowShare + Lane, 0xF, 0xF, true));
}

// The first 16 codes of a block: weights 0 to 15.
__device__ __forceinline__ void Fp5DecodeLow(const uint32_t* w, uint32_t high,
                                             uint32_t* c) {
  c[0] = ::superroc::core::Fp5Codes(::superroc::core::Fp5Levels(w[0], high >> 0));
  c[1] = ::superroc::core::Fp5Codes(::superroc::core::Fp5Levels(w[1], high >> 4));
  c[2] = ::superroc::core::Fp5Codes(::superroc::core::Fp5Levels(w[2], high >> 8));
  c[3] =
      ::superroc::core::Fp5Codes(::superroc::core::Fp5Levels(w[3], high >> 12));
}

// The last 16 codes of a block: weights 16 to 31.
__device__ __forceinline__ void Fp5DecodeHigh(const uint32_t* w, uint32_t high,
                                              uint32_t* c) {
  c[0] = ::superroc::core::Fp5Codes(
      ::superroc::core::Fp5Levels(w[0] >> 4, high >> 16));
  c[1] = ::superroc::core::Fp5Codes(
      ::superroc::core::Fp5Levels(w[1] >> 4, high >> 20));
  c[2] = ::superroc::core::Fp5Codes(
      ::superroc::core::Fp5Levels(w[2] >> 4, high >> 24));
  c[3] = ::superroc::core::Fp5Codes(
      ::superroc::core::Fp5Levels(w[3] >> 4, high >> 28));
}

// One block of 32 values: 16 weight rows, 16 input rows.
struct Fp5CheckBlock {
  uint32_t w[5];  // five 32-bit words: bytes 0 to 19 of the 21-byte block
  uint8_t scale;  // byte 20
  Fp5CheckI32x4 x0, x1;
  float d;
};

struct Fp5CheckWave {
  int nblk;
  int lane16;
  bool low;
  const int8_t* xq;
  const float* xd;

  __device__ __forceinline__ Fp5CheckBlock Read(const uint8_t* row,
                                               int b) const {
    Fp5CheckBlock r;
    const auto at = static_cast<size_t>(static_cast<unsigned>(b));
    __builtin_memcpy(r.w, row + at * 21, 20);
    r.scale = *(row + at * 21 + 20);
    const auto* p = reinterpret_cast<const Fp5CheckLoad4*>(xq + at * 32);
    r.x0 = p[0];
    r.x1 = p[1];
    r.d = xd[at];
    return r;
  }

  template<int J = 0>
  __device__ __forceinline__ void Add(const Fp5CheckI32x8& i1, float s, float d,
                                      float* acc) const {
#pragma clang fp contract(off)
    acc[J] += d * (fp5_check_share<2 * J>(s) * static_cast<float>(i1[J]));
    if constexpr (J < 7)
      Add<J + 1>(i1, s, d, acc);
  }

  __device__ __forceinline__ void Finish(const Fp5CheckBlock& r,
                                         float* acc) const {
    // Each half of the wave decodes its half of the codes and hands it over,
    // so every lane holds the first 16 codes in w0 and the last 16 in w1.
    uint32_t v[4];
    if (low) {
      Fp5DecodeLow(r.w, r.w[4], v);
    } else {
      Fp5DecodeHigh(r.w, r.w[4], v);
    }
    const int v0 = static_cast<int>(v[0]);
    const int v1 = static_cast<int>(v[1]);
    const int v2 = static_cast<int>(v[2]);
    const int v3 = static_cast<int>(v[3]);
    const int o0 = static_cast<int>(fp5_check_other_half(v[0]));
    const int o1 = static_cast<int>(fp5_check_other_half(v[1]));
    const int o2 = static_cast<int>(fp5_check_other_half(v[2]));
    const int o3 = static_cast<int>(fp5_check_other_half(v[3]));
    const Fp5CheckI32x4 w0{low ? v0 : o0, low ? v1 : o1, low ? v2 : o2,
                           low ? v3 : o3};
    const Fp5CheckI32x4 w1{low ? o0 : v0, low ? o1 : v1, low ? o2 : v2,
                           low ? o3 : v3};
    const Fp5CheckI32x8 zero{};
    // Element j of a lane: weight row 2j + half, input row lane16.
    const Fp5CheckI32x8 i0 = SR_WMMA_I8(true, w0, true, r.x0, zero, false);
    const Fp5CheckI32x8 i1 = SR_WMMA_I8(true, w1, true, r.x1, i0, false);
    const float s = fp5_check_scales(r.scale, low);
    Add(i1, s, r.d, acc);
  }

  // Blocks base + stride * (G .. G + kFp5CheckAhead - 1): read them all,
  // finish them, go on. `left` blocks are this wave's from base on.
  template<int G = 0>
  __device__ __forceinline__ void Walk(const uint8_t* row, int base, int left,
                                       float (&acc)[kFp5CheckSums][8]) const {
    if (G >= left)
      return;
    Fp5CheckBlock r[kFp5CheckAhead];
    ReadAhead<0, G>(row, base, r);
    FinishAll<0, G>(r, left, acc);
    if constexpr (G + kFp5CheckAhead < kFp5CheckSums) {
      Walk<G + kFp5CheckAhead>(row, base, left, acc);
    }
  }
  template<int I, int G>
  __device__ __forceinline__ void ReadAhead(
      const uint8_t* row, int base, Fp5CheckBlock (&r)[kFp5CheckAhead]) const {
    const int b = base + (G + I) * kFp5CheckStride;
    r[I] = Read(row, b < nblk ? b : nblk - 1);
    if constexpr (I + 1 < kFp5CheckAhead)
      ReadAhead<I + 1, G>(row, base, r);
  }
  template<int I, int G>
  __device__ __forceinline__ void FinishAll(
      const Fp5CheckBlock (&r)[kFp5CheckAhead], int left,
      float (&acc)[kFp5CheckSums][8]) const {
    if (I == 0 || G + I < left) {
      float* a = acc[G + I];
      Finish(r[I], a);
      asm volatile(""
                   : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3]), "+v"(a[4]),
                     "+v"(a[5]), "+v"(a[6]), "+v"(a[7]));
    }
    if constexpr (I + 1 < kFp5CheckAhead)
      FinishAll<I + 1, G>(r, left, acc);
  }
};

// The first three levels of today's tree: neighbours 16, 8 and 4 apart.
template<int Half, int I = 0>
__device__ __forceinline__ void fp5_check_branch(
    float (&acc)[kFp5CheckSums][8]) {
#pragma clang fp contract(off)
#pragma unroll
  for (int j = 0; j < 8; ++j)
    acc[I][j] = acc[I][j] + acc[I + Half][j];
  if constexpr (I + 1 < Half) {
    fp5_check_branch<Half, I + 1>(acc);
  } else if constexpr (Half > 1) {
    fp5_check_branch<Half / 2, 0>(acc);
  }
}

template<int Bundles>
__global__ void __launch_bounds__(Bundles * kFp5CheckWaves * 32, 1)
    fp5_check_matrix(const uint8_t* W, size_t row_bytes, const int8_t* xq,
                     const float* xd, float* y, int k, int n, int m) {
#pragma clang fp contract(off)
  __shared__ float4 fold[2][Bundles][kFp5CheckWaves][2][32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int bundle = wave / kFp5CheckWaves, part = wave % kFp5CheckWaves;
  const int half = lane >> 4;
  Fp5CheckWave cw;
  cw.nblk = k >> 5;
  cw.lane16 = lane & 15;
  cw.low = half == 0;
  // Lanes past the last input row read it again and store nothing.
  const int t = 16 * bundle + cw.lane16;
  const size_t from = static_cast<size_t>(t < m ? t : m - 1);
  cw.xq = xq + from * static_cast<size_t>(k);
  cw.xd = xd + from * static_cast<size_t>(cw.nblk);
  // Sums part, part + 4, ..., part + 28 are this wave's.
  const int p0 = part;
  int turn = 0;
  for (int row0 = static_cast<int>(blockIdx.x) * 16; row0 < n;
       row0 += static_cast<int>(gridDim.x) * 16) {
    const int r = row0 + cw.lane16 < n ? row0 + cw.lane16 : n - 1;
    const uint8_t* row = W + static_cast<size_t>(r) * row_bytes;
    float acc[kFp5CheckSums][8]{};
    for (int base = p0; base < cw.nblk; base += 32) {
      cw.Walk(row, base, (cw.nblk - base + kFp5CheckStride - 1) / kFp5CheckStride,
              acc);
    }
    fp5_check_branch<kFp5CheckSums / 2>(acc);
    auto& all = fold[turn][bundle];
    all[part][0][lane] =
        make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
    all[part][1][lane] =
        make_float4(acc[0][4], acc[0][5], acc[0][6], acc[0][7]);
    fp5_check_meet();
    // Two of the waves finish four weight rows per lane each. The next tile
    // goes to the other half of `fold`, so nobody has to wait for them.
    if (part < 2 && t < m) {
      const float4 even = all[0][part][lane] + all[2][part][lane];
      const float4 odd = all[1][part][lane] + all[3][part][lane];
      const float4 sum = even + odd;
      const int first = row0 + half + 8 * part;
      float* out = y + static_cast<size_t>(t) * static_cast<size_t>(n) + first;
      if (first < n)
        out[0] = sum.x;
      if (first + 2 < n)
        out[2] = sum.y;
      if (first + 4 < n)
        out[4] = sum.z;
      if (first + 6 < n)
        out[6] = sum.w;
    }
    turn ^= 1;
  }
}
