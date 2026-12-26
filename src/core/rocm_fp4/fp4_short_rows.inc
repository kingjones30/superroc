// Short-rows kernels and dispatch for FP4 prefill. Included once by
// fp4_f16_prefill.hip inside its anonymous namespace. Each workgroup
// reads one weight row in neighbouring lanes.
template<int Rows, int BN, int K, bool Swi = false, bool Fast = true>
__global__ __launch_bounds__(128) void ShortRowsKernel(
    const unsigned char* __restrict__ raw, const __half* __restrict__ x,
    float* __restrict__ y, unsigned batch, unsigned m, const float* gate, __half* act) {
  static_assert((Rows == 16 || Rows == 32) && K % 64 == 0);
  constexpr int BK = 2;
  constexpr int Tiles = Rows / 16;
  constexpr int Blocks = K / 32;
  constexpr int Scratch = 4 * 16 * (Rows + 4) / 4;
  constexpr int Chunks = BK * BN * 4;
  __shared__ uint4 lds[Chunks > Scratch ? Chunks : Scratch];
  auto* b = reinterpret_cast<uint4(*)[BN][4]>(lds);
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const int sub = lane % 16, half = lane / 16;
  const unsigned row = (blockIdx.x * 4 + wave) * Rows;
  constexpr int Span = 256 / Rows;
  // Half waves take consecutive FP4 blocks of two adjacent rows.
  // LDS belongs to this wave alone. The last Gemma group has eight blocks.
  __shared__ uint4 wc[4][Span][Rows];
  __shared__ std::conditional_t<Fast, unsigned char, unsigned short> ws[4][Span][Rows];
  const int token = tid / 2;
  const int offset = tid % 2;
  const auto sw = [](int t, int j) { return j ^ ((t >> 1) & 3); };
  uint4 codes[Tiles], xb[BN > 64 ? 8 : 4];
  std::conditional_t<Fast, unsigned char, unsigned short> sc[Tiles];
  const auto fetch = [&](int kb) {
    if ((kb & (Span - 1))==0) {
      __builtin_amdgcn_wave_barrier();
#pragma unroll
      for(int i=0;i<8;i++){
        const unsigned r = (32 / Span) * i + lane / Span;
        const unsigned c = lane % Span;
        const unsigned slot = r ^ (Rows == 32 ? c : c / 2);
        if(kb+c<Blocks){
          auto src=raw+((row+r)*Blocks+kb+c)*(Fast ? 17 : 18);
          uint4 v; __builtin_memcpy(&v,src,16);
          wc[wave][c][slot]=v;
          ws[wave][c][slot] = Fast ? src[16] : src[16] | (src[17] << 8);
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
    // Both halves use the same XOR as the stores, so the transpose
    // keeps lane parity and WMMA accumulation order.
    const int col=(kb & (Span - 1))+((sub&1)^half);
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
      const unsigned slot = 16 * i + (sub ^ (Rows == 32 ? col : col / 2));
      codes[i] = wc[wave][col][slot];
      sc[i] = ws[wave][col][slot];
    }
#pragma unroll
    for (int t = 0; t < BN; t += 64) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        xb[t / 16 + j] = token + t < BN && token + t < batch
            ? reinterpret_cast<const uint4*>(x + (token + t) * K + (kb + offset) * 32)[j]
            : make_uint4(0, 0, 0, 0);
      }
    }
  };
  v8f acc[Tiles][BN / 16] = {};
  fetch(0);
  for (int kb = 0; kb < Blocks; kb += 2) {
    v16h lo[Tiles], hi[Tiles];
#pragma unroll
    for (int i = 0; i < Tiles; i++) {
      unsigned words[4];
      __builtin_memcpy(words, &codes[i], 16);
      __half2 h[16];
      fp4_f16::Fp4DecodeBlock(words, sc[i] & 255, Fast ? sc[i] : sc[i] >> 8, h);
      __builtin_memcpy(&lo[i], h, 32);
      __builtin_memcpy(&hi[i], h + 8, 32);
    }
#pragma unroll
    for (int t = 0; t < BN; t += 64) {
      if (token + t < BN) {
#pragma unroll
        for (int j = 0; j < 4; j++)
          b[offset][token+t][sw(token+t, j)] = xb[t / 16 + j];
      }
    }
    __syncthreads();
    if (kb + 2 < Blocks) fetch(kb + 2);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int z = 0; z < 2; z++) {
      if (z) {
        const auto peer = [](v16h v) {
          unsigned tmp[8];
          __builtin_memcpy(tmp, &v, 32);
#pragma unroll
          for (int i = 0; i < 8; i++) {
            tmp[i] = __builtin_amdgcn_permlanex16(
                tmp[i], tmp[i], 0x76543210u, 0xfedcba98u, false, false);
          }
          __builtin_memcpy(&v, tmp, 32);
          return v;
        };
#pragma unroll
        for (int i = 0; i < Tiles; i++) {
          lo[i] = peer(lo[i]);
          hi[i] = peer(hi[i]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < BN / 16; j++) {
        const int t = j * 16 + sub;
        uint4 c[4];
#pragma unroll
        for (int h = 0; h < 4; h++) c[h] = b[z][t][sw(t, h)];
        v16h u, v;
        __builtin_memcpy(&u, c, 32);
        __builtin_memcpy(&v, c + 2, 32);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < Tiles; i++) {
          acc[i][j] = Wmma(lo[i], u, acc[i][j]);
          acc[i][j] = Wmma(hi[i], v, acc[i][j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }
  constexpr int Stride = Rows + 4;
  float* tmp = reinterpret_cast<float*>(lds) + wave * 16 * Stride;
#pragma unroll
  for (int j = 0; j < BN / 16; j++) {
#pragma unroll
    for (int i = 0; i < Tiles; i++) {
#pragma unroll
      for (int l = 0; l < 8; l++)
        tmp[sub * Stride + 16 * i + 2 * l + half] = acc[i][j][l];
    }
    __builtin_amdgcn_wave_barrier();
    const int t = 16 * j + lane / 2, r = (lane % 2) * (Rows / 2);
    if (t < batch) {
      if constexpr (Swi) {
        const unsigned base = t * m + row + r;
        __half h[Rows / 2];
#pragma unroll
        for (int q = 0; q < Rows / 2; ++q) {
          const float g = gate[base + q];
          const float sig = 1.0F / (1.0F + expf(-g));
          float val = (g * sig) * tmp[(lane / 2) * Stride + r + q];
          asm volatile("" : "+v"(val));
          h[q] = __float2half_rn(val);
        }
        __builtin_memcpy(act + base, h, sizeof(h));
      } else {
#pragma unroll
      for (int l = 0; l < Rows / 8; l++)
        reinterpret_cast<float4*>(y + t * m + row + r)[l] =
            reinterpret_cast<float4*>(tmp + (lane / 2) * Stride + r)[l];
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

template<int K, bool Swi = false, int R = 16, bool Fast = true>
static void LaunchShortRows(const void* w, const __half* x, float* out,
                            unsigned n, unsigned m, hipStream_t stream,
                            const float* gate = nullptr, __half* act = nullptr) {
  const auto* raw = static_cast<const unsigned char*>(w);
  const dim3 grid(m / (4 * R));
  if (n <= 16) {
    hipLaunchKernelGGL((ShortRowsKernel<R, 16, K, Swi, Fast>), grid, dim3(128), 0, stream, raw, x, out, n, m, gate, act);
  } else if (n <= 32) {
    hipLaunchKernelGGL((ShortRowsKernel<R, 32, K, Swi, Fast>), grid, dim3(128), 0, stream, raw, x, out, n, m, gate, act);
  } else if (n <= 48) {
    hipLaunchKernelGGL((ShortRowsKernel<R, 48, K, Swi, Fast>), grid, dim3(128), 0, stream, raw, x, out, n, m, gate, act);
  } else {
    hipLaunchKernelGGL((ShortRowsKernel<R, 64, K, Swi, Fast>), grid, dim3(128), 0, stream, raw, x, out, n, m, gate, act);
  }
}

// 65 rows and more: a second stripe of activations in the same block, so the
// matrix is still read once.
template<int K, bool Swi, bool Fast, int R, int Limit>
static void WideShortRows(const void* w, const __half* x, float* y, unsigned n,
                          unsigned m, hipStream_t stream, const float* gate = nullptr,
                          __half* act = nullptr) {
  const auto tile = [&]<int BN, int Rows = R>() {
    hipLaunchKernelGGL((ShortRowsKernel<Rows, BN, K, Swi, Fast>), dim3(m / (4 * Rows)),
                       dim3(128), 0, stream, static_cast<const unsigned char*>(w),
                       x, y, n, m, gate, act);
  };
  if (n <= 80) return tile.template operator()<80>();
  if constexpr (Limit >= 96)
    if (n <= 96) return tile.template operator()<96>();
  if constexpr (Limit >= 112)
    if (n <= 112) return tile.template operator()<112>();
  if constexpr (Limit >= 128) tile.template operator()<128, 16>();
}

using ShortRowsLaunch = void (*)(const void* w, const __half* x, float* out,
                                 unsigned n, unsigned m, hipStream_t stream,
                                 const float* gate, __half* act);

struct ShortRowsRow {
  ShortRowsRule rule;
  ShortRowsLaunch launch;
};

using Entry = ShortRowsRule::Entry;

// Shape, the function the product comes through, the block type, the rows of a
// pass, and the kernel with its tile. The first row that matches is taken. Two
// functions may take other tiles for one shape: each was timed with what runs
// around it.
template<int K, int BN, bool Fast>
static void LaunchPackedRows(const void* w, const __half* x, float* out,
                             unsigned n, unsigned m, hipStream_t stream,
                             const float*, __half*) {
  const dim3 grid((n + BN - 1) / BN, (m + 31) / 32);
  hipLaunchKernelGGL((Fp4Int8GemmKernel<32, BN, BN / 4, 1, BN / 16, Fast>),
                     grid, dim3(BN * 2), 0, stream, w, x, out, n, m, K);
}

constexpr ShortRowsRow kShortRows[] = {
    {{4096, 6656, Entry::kRegister, true, 2, 16},
     LaunchShortRows<6656, false, 16>},
    {{6656, 4096, Entry::kRegister, true, 2, 64},
     LaunchShortRows<4096, false, 32>},
    {{19968, 6656, Entry::kRegister, true, 2, 64},
     LaunchShortRows<6656, false, 32>},
    {{19968, 6656, Entry::kRegister, true, 65, 112},
     WideShortRows<6656, false, true, 32, 112>},
    {{6656, 19968, Entry::kRegister, true, 17, 64},
     LaunchShortRows<19968, false, 32>},
    {{6656, 19968, Entry::kRegister, true, 65, 112},
     WideShortRows<19968, false, true, 32, 112>},
    {{19968, 6656, Entry::kSwiGlu, true, 2, 64},
     LaunchShortRows<6656, true, 32>},
    {{19968, 6656, Entry::kSwiGlu, true, 65, 112},
     WideShortRows<6656, true, true, 32, 112>},
    {{2048, 5376, Entry::kDense, false, 2, 64},
     LaunchShortRows<5376, false, 16, false>},
    {{4096, 5376, Entry::kDense, false, 2, 64},
     LaunchShortRows<5376, false, 16, false>},
    {{8192, 5376, Entry::kDense, false, 2, 64},
     LaunchShortRows<5376, false, 32, false>},
    {{16384, 5376, Entry::kDense, false, 2, 64},
     LaunchShortRows<5376, false, 32, false>},
    {{21504, 5376, Entry::kDense, false, 2, 64},
     LaunchShortRows<5376, false, 16, false>},
    {{21504, 5376, Entry::kDense, false, 65, 96},
     WideShortRows<5376, false, false, 16, 96>},
    {{21504, 5376, Entry::kDense, true, 2, 64},
     LaunchShortRows<5376, false, 16, true>},
    {{21504, 5376, Entry::kDense, true, 65, 112},
     WideShortRows<5376, false, true, 16, 112>},
    {{5376, 8192, Entry::kDense, false, 2, 48},
     LaunchShortRows<8192, false, 16, false>},
    {{5376, 16384, Entry::kDense, false, 2, 48},
     LaunchShortRows<16384, false, 16, false>},
    {{5376, 21504, Entry::kDense, false, 17, 48},
     LaunchShortRows<21504, false, 32, false>},
    {{5376, 21504, Entry::kDense, false, 65, 80},
     WideShortRows<21504, false, false, 32, 80>},
    {{5376, 21504, Entry::kDense, true, 17, 48},
     LaunchShortRows<21504, false, 32, true>},
    {{5376, 21504, Entry::kDense, true, 65, 80},
     WideShortRows<21504, false, true, 32, 80>},
    {{256, 6656, Entry::kDense, true, 2, 32}, LaunchShortRows<6656, false, 16>},
    {{19968, 6656, Entry::kDense, true, 17, 64},
     LaunchShortRows<6656, false, 16>},
    {{17408, 5120, Entry::kDense, true, 17, 64},
     LaunchShortRows<5120, false, 16>},
    {{128, 2048, Entry::kDense, true, 2, 32},
     LaunchShortRows<2048, false, 16, true>},
    {{128, 2560, Entry::kDense, true, 2, 48},
     LaunchShortRows<2560, false, 16, true>},
    {{384, 2304, Entry::kDense, false, 2, 48},
     LaunchShortRows<2304, false, 16, false>},
    {{512, 2048, Entry::kDense, false, 2, 48},
     LaunchShortRows<2048, false, 16, false>},
    {{512, 2048, Entry::kDense, true, 2, 32},
     LaunchShortRows<2048, false, 16, true>},
    {{512, 2560, Entry::kDense, false, 2, 48},
     LaunchShortRows<2560, false, 16, false>},
    {{512, 2560, Entry::kDense, true, 2, 48},
     LaunchShortRows<2560, false, 16, true>},
    {{640, 2560, Entry::kDense, true, 2, 48},
     LaunchShortRows<2560, false, 16, true>},
    {{1024, 2304, Entry::kDense, false, 2, 48},
     LaunchShortRows<2304, false, 16, false>},
    {{2048, 512, Entry::kDense, true, 2, 64},
     LaunchShortRows<512, false, 16, true>},
    {{2048, 2048, Entry::kDense, true, 2, 48},
     LaunchShortRows<2048, false, 16, true>},
    {{2048, 4096, Entry::kDense, true, 2, 48},
     LaunchShortRows<4096, false, 16, true>},
    {{2304, 3072, Entry::kDense, true, 2, 48},
     LaunchShortRows<3072, false, 16, true>},
    {{2560, 640, Entry::kDense, true, 2, 64},
     LaunchShortRows<640, false, 16, true>},
    {{2560, 2560, Entry::kDense, true, 2, 48},
     LaunchShortRows<2560, false, 16, true>},
    {{2560, 6144, Entry::kDense, true, 2, 48},
     LaunchShortRows<6144, false, 16, true>},
    {{3072, 2304, Entry::kDense, false, 2, 64},
     LaunchShortRows<2304, false, 16, false>},
    {{3072, 2304, Entry::kDense, true, 2, 48},
     LaunchShortRows<2304, false, 16, true>},
    {{6144, 2560, Entry::kDense, true, 2, 48},
     LaunchShortRows<2560, false, 16, true>},
    {{8192, 2048, Entry::kDense, true, 2, 64},
     LaunchShortRows<2048, false, 32, true>},
    {{10240, 2560, Entry::kDense, false, 2, 64},
     LaunchShortRows<2560, false, 32, false>},
    {{10240, 2560, Entry::kDense, true, 2, 64},
     LaunchShortRows<2560, false, 32, true>},
    {{12288, 2048, Entry::kDense, false, 2, 48},
     LaunchShortRows<2048, false, 16, false>},
    {{12288, 2560, Entry::kDense, true, 2, 64},
     LaunchShortRows<2560, false, 16, true>},
    {{256, 8192, Entry::kPacked, true, 9, 95},
     LaunchPackedRows<8192, 16, true>},
    {{320, 10240, Entry::kPacked, true, 9, 95},
     LaunchPackedRows<10240, 16, true>},
    {{2048, 4096, Entry::kPacked, true, 2, 16},
     LaunchPackedRows<4096, 16, true>},
    {{2048, 4096, Entry::kPacked, true, 17, 32},
     LaunchPackedRows<4096, 32, true>},
    {{2560, 6144, Entry::kPacked, true, 2, 16},
     LaunchPackedRows<6144, 16, true>},
    {{2560, 6144, Entry::kPacked, true, 17, 32},
     LaunchPackedRows<6144, 32, true>},
    {{8192, 256, Entry::kPacked, false, 2, 48},
     LaunchPackedRows<256, 16, false>},
    {{8192, 256, Entry::kPacked, false, 53, 64},
     LaunchPackedRows<256, 16, false>},
    {{10240, 320, Entry::kPacked, false, 2, 48},
     LaunchPackedRows<320, 16, false>},
};

// Launches the short-pass kernel when a row of the table takes this product.
// False = nothing launched. The SwiGLU entry writes `act` and not `out`.
static bool TryShortRows(Entry entry, const void* w, const __half* x,
                         float* out, std::size_t batch, std::size_t m,
                         std::size_t k, bool fast, hipStream_t stream,
                         std::size_t x_stride, const float* gate = nullptr,
                         __half* act = nullptr) {
  const bool swiglu = entry == Entry::kSwiGlu;
  const void* const to = swiglu ? static_cast<const void*>(act) : out;
  if (w == nullptr || x == nullptr || to == nullptr || x_stride != k ||
      (swiglu && gate == nullptr) ||
      ((reinterpret_cast<std::uintptr_t>(x) |
        reinterpret_cast<std::uintptr_t>(to)) & 15) != 0 ||
      !Fp4ShortRowsOn()) {
    return false;
  }
  for (const auto& [rule, launch] : kShortRows) {
    if (rule.m == m && rule.k == k && rule.entry == entry &&
        rule.fast == fast && batch >= rule.from && batch <= rule.to) {
      launch(w, x, swiglu ? nullptr : out, static_cast<unsigned>(batch),
             static_cast<unsigned>(m), stream, gate, act);
      return true;
    }
  }
  return false;
}
