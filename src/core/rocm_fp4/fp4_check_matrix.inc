// Nine to 32 check rows against one read of the weights, on the matrix unit.
// Included by superroc_fp4_gemv_q8.hip, whose decode it uses.
//
// The one-row kernels add the 32-value blocks of a weight row in 64 running
// sums (block b goes to sum b % 64) and fold those 64 in a fixed tree. Every
// width keeps that order, so a token checked beside others gets the bits it
// gets alone. Here a group of four waves owns 16 weight rows. Each wave keeps
// the 16 running sums that form one whole branch of the tree, for all 16 x 16
// pairs of weight row and check row at once, folds its branch in registers,
// and the group folds the last two levels through shared memory. Two such
// groups of waves side by side serve 17 to 32 check rows.
//
// Why: with one dot product per block and check row the arithmetic of 16 rows
// takes 1.4 times as long as reading the weights; on the matrix unit it takes
// three quarters of that time, and the two overlap.

typedef uint32_t CheckU32x3 __attribute__((ext_vector_type(3), aligned(1)));
typedef int CheckI32x4 __attribute__((ext_vector_type(4)));
typedef int CheckLoad4 __attribute__((ext_vector_type(4), aligned(4)));
typedef float CheckLoad4f __attribute__((ext_vector_type(4), aligned(4)));
typedef int CheckI32x8 __attribute__((ext_vector_type(8)));

inline constexpr int kCheckWaves = 4;                 // that share the 64 sums
inline constexpr int kCheckSums = 64 / kCheckWaves;   // of one wave
inline constexpr int kCheckStride = kCheckWaves / 2;  // from sum to sum
inline constexpr int kCheckAhead = 4;  // blocks read before the first is used

// Orders shared memory between the waves of a group. The vector caches keep
// their lines, unlike with __syncthreads.
__device__ __forceinline__ void check_meet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// The value of the same lane in the other half of the wave.
__device__ __forceinline__ uint32_t check_other_half(uint32_t v) {
  return __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xfedcba98u, false,
                                      false);
}

// superroc_fp4_ue4m3_half without a branch: the byte's exponent and fraction
// sit in a float's own places, 119 (step set 2: 117) powers of two too low (the
// lowest exponent as a subnormal, which is where its values without a leading
// one belong).
__device__ __forceinline__ float check_scale(uint32_t e) {
  const float v = __builtin_bit_cast(float, e << 20) * SUPERROC_FP4_STEPS.unit;
  return e > 0x7Eu ? 0.f : v;
}

// The upper half of a wave holds the scales of weight rows 0..15. Lane 2j of
// a half ends up with that of row 2j + half, the rows its products belong to.
__device__ __forceinline__ float check_scales(uint32_t e, bool low) {
  const uint32_t v = __builtin_bit_cast(uint32_t, check_scale(e));
  const uint32_t down = check_other_half(v);
  const uint32_t along = __builtin_amdgcn_permlane16(0u, v, 0x77553311u,
                                                     0xffddbb99u, false, false);
  return __builtin_bit_cast(float, low ? down : along);
}

// Lane `Lane` of each half, for the whole half.
template<int Lane>
__device__ __forceinline__ float check_share(float v) {
  constexpr int kRowShare = 0x150;
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v),
                                         kRowShare + Lane, 0xF, 0xF, true));
}

// One block of 32 values: 16 weight rows, 16 check rows.
struct CheckBlock {
  CheckU32x3 w;  // half of a weight row's codes; the upper half has the scales
  CheckI32x4 x0, x1;
  float d;
};

// Two: a scale per 16 weights (18-byte blocks) instead of one per 32 (17).
// Packed: the activations lie as check_quant writes them, not row by row.
template<bool Two, bool Packed>
struct CheckWave {
  static constexpr int kBytes = Two ? 18 : 17;
  int nblk;
  int lane16;
  bool low;
  int off;    // of this lane's 12 bytes in a block
  int shift;  // of its codes in those
  const int8_t* xq;
  const float* xd;

  __device__ __forceinline__ CheckBlock Read(const uint8_t* row, int b) const {
    CheckBlock r;
    const auto at = static_cast<size_t>(static_cast<unsigned>(b));
    r.w = *reinterpret_cast<const CheckU32x3*>(row + at * kBytes + off);
    if constexpr (Packed) {
      const auto* p =
          reinterpret_cast<const CheckLoad4*>(xq) + at * 32 + lane16;
      r.x0 = p[0];
      r.x1 = p[16];
      r.d = xd[at * 16 + lane16];
    } else {
      const auto* p = reinterpret_cast<const CheckLoad4*>(xq + at * 32);
      r.x0 = p[0];
      r.x1 = p[1];
      r.d = xd[at];
    }
    return r;
  }

  template<int J = 0>
  __device__ __forceinline__ void Add(const CheckI32x8& i0,
                                      const CheckI32x8& i1, float s0, float s1,
                                      float d, float* acc) const {
#pragma clang fp contract(off)
    if constexpr (Two) {
      acc[J] += d * (check_share<2 * J>(s0) * static_cast<float>(i0[J]) +
                     check_share<2 * J>(s1) * static_cast<float>(i1[J]));
    } else {
      // One scale of four significant bits: the two halves' sum is exact.
      acc[J] += d * (check_share<2 * J>(s1) * static_cast<float>(i1[J]));
    }
    if constexpr (J < 7)
      Add<J + 1>(i0, i1, s0, s1, d, acc);
  }

  __device__ __forceinline__ void Finish(const CheckBlock& r,
                                         float* acc) const {
    // Each half of the wave unpacks half of the codes and hands them over.
    const uint32_t q0 = __builtin_amdgcn_alignbyte(r.w.y, r.w.x, shift);
    const uint32_t q1 = __builtin_amdgcn_alignbyte(r.w.z, r.w.y, shift);
    const int2 a = ls1_fp4_codebook16(static_cast<int>(q0));
    const int2 c = ls1_fp4_codebook16(static_cast<int>(q1));
    const int ax = static_cast<int>(check_other_half(a.x));
    const int cx = static_cast<int>(check_other_half(c.x));
    const int ay = static_cast<int>(check_other_half(a.y));
    const int cy = static_cast<int>(check_other_half(c.y));
    const CheckI32x4 w0{low ? a.x : ax, low ? c.x : cx, low ? ax : a.x,
                        low ? cx : c.x};
    const CheckI32x4 w1{low ? a.y : ay, low ? c.y : cy, low ? ay : a.y,
                        low ? cy : c.y};
    const CheckI32x8 zero{};
    // Element j of a lane: weight row 2j + half, check row lane16.
    const CheckI32x8 i0 = SR_WMMA_I8(true, w0, true, r.x0, zero, false);
    const CheckI32x8 i1 =
        SR_WMMA_I8(true, w1, true, r.x1, Two ? zero : i0, false);
    const float s0 = Two ? check_scales((r.w.z >> 16) & 0xFFu, low) : 0.f;
    Add(i0, i1, s0, check_scales(r.w.z >> 24, low), r.d, acc);
  }

  // Blocks base + stride * (G .. G + kCheckAhead - 1): read them all, finish
  // them, go on. The marks keep the compiler from reading further ahead than
  // its registers reach. `left` blocks are this wave's from base on.
  template<int G = 0>
  __device__ __forceinline__ void Walk(const uint8_t* row, int base, int left,
                                       float (&acc)[kCheckSums][8]) const {
    if (G >= left)
      return;
    CheckBlock r[kCheckAhead];
    ReadAhead<0, G>(row, base, r);
    FinishAll<0, G>(r, left, acc);
    if constexpr (G + kCheckAhead < kCheckSums) {
      Walk<G + kCheckAhead>(row, base, left, acc);
    }
  }
  template<int I, int G>
  __device__ __forceinline__ void ReadAhead(
      const uint8_t* row, int base, CheckBlock (&r)[kCheckAhead]) const {
    const int b = base + (G + I) * kCheckStride;
    r[I] = Read(row, b < nblk ? b : nblk - 1);
    if constexpr (I + 1 < kCheckAhead)
      ReadAhead<I + 1, G>(row, base, r);
  }
  template<int I, int G>
  __device__ __forceinline__ void FinishAll(const CheckBlock (&r)[kCheckAhead],
                                            int left,
                                            float (&acc)[kCheckSums][8]) const {
    if (I == 0 || G + I < left) {
      float* a = acc[G + I];
      Finish(r[I], a);
      asm volatile(""
                   : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3]), "+v"(a[4]),
                     "+v"(a[5]), "+v"(a[6]), "+v"(a[7]));
    }
    if constexpr (I + 1 < kCheckAhead)
      FinishAll<I + 1, G>(r, left, acc);
  }
};

// The tree of ls1_lane0_sum from its first level down to one sum: neighbours
// here are 16, 8, 4 and 2 lanes apart there.
template<int Half, int I = 0>
__device__ __forceinline__ void check_branch(float (&acc)[kCheckSums][8]) {
#pragma clang fp contract(off)
#pragma unroll
  for (int j = 0; j < 8; ++j)
    acc[I][j] = acc[I][j] + acc[I + Half][j];
  if constexpr (I + 1 < Half) {
    check_branch<Half, I + 1>(acc);
  } else if constexpr (Half > 1) {
    check_branch<Half / 2, 0>(acc);
  }
}

template<bool Two, bool Packed, int Bundles>
__global__ void __launch_bounds__(Bundles * kCheckWaves * 32, 1)
    superroc_fp4_k_check_matrix(const uint8_t* W, size_t row_bytes,
                                const int8_t* xq, const float* xd, float* y,
                                int k, int n, int m) {
#pragma clang fp contract(off)
  __shared__ float4 fold[2][Bundles][kCheckWaves][2][32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int bundle = wave / kCheckWaves, part = wave % kCheckWaves;
  const int half = lane >> 4;
  CheckWave<Two, Packed> cw;
  cw.nblk = k >> 5;
  cw.lane16 = lane & 15;
  cw.low = half == 0;
  cw.off = cw.low ? 0 : cw.kBytes - 12;
  cw.shift = cw.low ? 0 : 20 - cw.kBytes;
  // Lanes past the last check row read it again and store nothing.
  const int t = 16 * bundle + cw.lane16;
  const size_t from = Packed ? static_cast<size_t>(16 * bundle)
                             : static_cast<size_t>(t < m ? t : m - 1);
  cw.xq = xq + from * static_cast<size_t>(k);
  cw.xd = xd + from * static_cast<size_t>(cw.nblk);
  // Sums 0..31 and 32..63 are the two halves of the tree's last level.
  const int p0 = (part / kCheckStride) * 32 + part % kCheckStride;
  int turn = 0;
  for (int row0 = static_cast<int>(blockIdx.x) * 16; row0 < n;
       row0 += static_cast<int>(gridDim.x) * 16) {
    const int r = row0 + cw.lane16 < n ? row0 + cw.lane16 : n - 1;
    const uint8_t* row = W + static_cast<size_t>(r) * row_bytes;
    float acc[kCheckSums][8]{};
    for (int base = p0; base < cw.nblk; base += 64) {
      cw.Walk(row, base, (cw.nblk - base + kCheckStride - 1) / kCheckStride,
              acc);
    }
    check_branch<kCheckSums / 2>(acc);
    auto& all = fold[turn][bundle];
    all[part][0][lane] =
        make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
    all[part][1][lane] =
        make_float4(acc[0][4], acc[0][5], acc[0][6], acc[0][7]);
    check_meet();
    // Two of the waves finish four weight rows per lane each. The next tile
    // goes to the other half of `fold`, so nobody has to wait for them.
    if (part < 2 && t < m) {
      const float4 even = all[0][part][lane] + all[1][part][lane];
      const float4 odd = all[2][part][lane] + all[3][part][lane];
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

// superroc_fp4_k_q8_1_quant for m check rows of k values, in the order the
// matrix unit reads: per 16 rows [block][half][row][16 codes] and
// [block][row]. Places of rows past m stay as they are; nothing uses them.
__global__ void __launch_bounds__(256)
    superroc_fp4_k_check_quant(const float* x, int8_t* qs, float* ds, int k,
                               int m) {
  const int nblk = k >> 5;
  const int lane16 = static_cast<int>(threadIdx.x) & 15;
  const int b =
      static_cast<int>(blockIdx.x) * 16 + (static_cast<int>(threadIdx.x) >> 4);
  const int bundle = static_cast<int>(blockIdx.y);
  const int t = 16 * bundle + lane16;
  if (b >= nblk || t >= m)
    return;
  const auto* from = reinterpret_cast<const CheckLoad4f*>(
                         x + static_cast<size_t>(t) * static_cast<size_t>(k)) +
                     8 * b;
  float v[32];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const CheckLoad4f f = from[i];
    v[4 * i] = f.x;
    v[4 * i + 1] = f.y;
    v[4 * i + 2] = f.z;
    v[4 * i + 3] = f.w;
  }
  float amax = 0.f;
  float max = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float a = fabsf(v[j]);
    if (a > amax) {
      amax = a;
      max = v[j];
    }
  }
  const float d = max / 127.f;
  const float id = d != 0.f ? 1.0f / d : 0.f;
  uint32_t code[8]{};
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    code[j >> 2] |=
        (static_cast<uint32_t>(static_cast<int>(roundf(v[j] * id))) & 0xFFu)
        << (8 * (j & 3));
  }
  const size_t at = static_cast<size_t>(bundle * nblk + b) * 32 + lane16;
  auto* to = reinterpret_cast<uint4*>(qs) + at;
  to[0] = make_uint4(code[0], code[1], code[2], code[3]);
  to[16] = make_uint4(code[4], code[5], code[6], code[7]);
  ds[static_cast<size_t>(bundle * nblk + b) * 16 + lane16] = d;
}

// SUPERROC_FP4_CHECK_MATRIX=0 brings the kernels of one dot product per block
// and check row back.
static bool check_matrix_takes(int qtype, int k, int m) {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_FP4_CHECK_MATRIX");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on && m >= 9 && m <= 32 && k >= 32 && k % 32 == 0 &&
         (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 ||
          qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
}

template<bool Packed>
static void check_matrix_launch(int qtype, const uint8_t* W, size_t row_bytes,
                                const int8_t* xq, const float* xd, float* y,
                                int k, int n, int m, hipStream_t stream) {
  const int tiles = (n + 15) >> 4;
  const auto grid = static_cast<unsigned>(tiles < SUPERROC_FP4_LS1_GEMV_WIDE_MAX
                                              ? tiles
                                              : SUPERROC_FP4_LS1_GEMV_WIDE_MAX);
  const auto go = [&]<bool Two, int Bundles>() {
    superroc_fp4_k_check_matrix<Two, Packed, Bundles>
        <<<grid, Bundles * kCheckWaves * 32, 0, stream>>>(W, row_bytes, xq, xd,
                                                          y, k, n, m);
  };
  if (qtype == SUPERROC_FP4_Q4_0_ROCMFP4) {
    m <= 16 ? go.template operator()<true, 1>()
            : go.template operator()<true, 2>();
  } else {
    m <= 16 ? go.template operator()<false, 1>()
            : go.template operator()<false, 2>();
  }
}
