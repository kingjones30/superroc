// The combine after attention and the delta-net kernel on the 2560-wide
// profile's prompt pass (four streams, a deferred update). Included by
// kernels.hip.cpp inside its anonymous namespace.
//
// Same bits as HcCombineVec4Kernel<__half, true, true>, which stays for every
// other shape: each fused multiply-add below stands where that kernel compiles
// one, and the sums run over the same threads in the same order.
//   - A thread owns the same four elements of all four streams in up to three
//     chunks; the last chunk is live in the first four waves only.
//   - The rows of a chunk are read before the first of them is waited for.
//   - The norm stays in registers, so the next mixer's inject partials need no
//     copy of it in shared memory, and all three parts share one barrier.

/// Writes the inject partials of token t: `xh[c][s]` holds this thread's
/// F16-rounded norm of chunk c. The sums of HcInjectPart, behind one barrier.
__device__ __forceinline__ void HcInject2560(const float4 (&xh)[3][4],
                                             const float* inject_w,
                                             float* inject, std::size_t t) {
  constexpr unsigned kStreams = 4;
  constexpr unsigned kHidden = 2560;
  constexpr unsigned kParts = 3;
  __shared__ float partial[kParts][kStreams][kThreads / 32];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned wave = tid >> 5U;
#pragma unroll
  for (unsigned c = 0; c < kParts; ++c) {
    const unsigned i = (c * kThreads + tid) * 4;
    float dots[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
    if (i < kHidden) {
      float4 wq[kStreams][kStreams];
#pragma unroll
      for (unsigned o = 0; o < kStreams; ++o) {
#pragma unroll
        for (unsigned s = 0; s < kStreams; ++s)
          wq[o][s] = *reinterpret_cast<const float4*>(
              inject_w + (o * kStreams + s) * kHidden + i);
      }
#pragma unroll
      for (unsigned o = 0; o < kStreams; ++o) {
        float dot = __fmul_rn(wq[o][0].x, xh[c][0].x);
        dot = __fmaf_rn(wq[o][0].y, xh[c][0].y, dot);
        dot = __fmaf_rn(wq[o][0].z, xh[c][0].z, dot);
        dot = __fmaf_rn(wq[o][0].w, xh[c][0].w, dot);
#pragma unroll
        for (unsigned s = 1; s < kStreams; ++s) {
          dot = __fmaf_rn(wq[o][s].x, xh[c][s].x, dot);
          dot = __fmaf_rn(wq[o][s].y, xh[c][s].y, dot);
          dot = __fmaf_rn(wq[o][s].z, xh[c][s].z, dot);
          dot = __fmaf_rn(wq[o][s].w, xh[c][s].w, dot);
        }
        dots[o] = dot;
      }
    }
#pragma unroll
    for (unsigned o = 0; o < kStreams; ++o) {
      const float sum = WaveSum(dots[o]);
      if (lane == 0)
        partial[c][o][wave] = sum;
    }
  }
  __syncthreads();
  if (tid < kStreams * kParts) {
    const unsigned o = tid / kParts;
    const unsigned c = tid % kParts;
    float sum[kThreads / 32];
#pragma unroll
    for (unsigned q = 0; q < kThreads / 32; ++q)
      sum[q] = partial[c][o][q];
    float total = 0.0F;
#pragma unroll
    for (unsigned q = 0; q < kThreads / 32; ++q)
      total = Materialize(total + sum[q]);
    inject[t * kStreams * kParts + tid] = total;
  }
}

/// `block` is this combine's update; the next combine applies it to `res`, and
/// `block_w` receives its stream weights. `hidden` is 2560; it stays an
/// argument because the reciprocal of a runtime divisor rounds differently
/// from a constant one.
__launch_bounds__(kThreads) __global__ void HcCombineVec2560Kernel(
    const float* res, const float* block, float* block_w, const float* inject,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t hidden,
    float eps, const float* inject_w, float* inject_out, std::size_t xn_pitch) {
  constexpr unsigned kStreams = 4;
  constexpr unsigned kHidden = 2560;
  constexpr unsigned kHc = kStreams * kHidden;
  constexpr unsigned kChunks = 3;
  constexpr unsigned kParts = 3;  // inject partials per logit
  static_assert((kChunks - 1) * kThreads * 4 < kHidden &&
                kChunks * kThreads * 4 >= kHidden);
  __shared__ float shared[kStreams][kThreads / 32];
  const std::size_t t = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned wave = tid >> 5U;
  const float* const row = res + t * kHc;

  float w[kStreams];
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s) {
    const float* const logit = inject + (t * kStreams + s) * kParts;
    const float sum = Materialize(logit[0] + logit[1]) + logit[2];
    w[s] = 2.0F * SigmoidF(sum / static_cast<float>(kStreams));
  }
  if (tid < kStreams)
    block_w[t * kStreams + tid] = w[tid];

  float4 v[kStreams][kChunks] = {};
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (unsigned c = 0; c < kChunks; ++c) {
    const unsigned i = (c * kThreads + tid) * 4;
    if (i >= kHidden)
      continue;
    const float4 b = *reinterpret_cast<const float4*>(block + t * kHidden + i);
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
      v[s][c] = *reinterpret_cast<const float4*>(row + s * kHidden + i);
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s) {
      const float4 r = v[s][c];
      const float4 n{__fmaf_rn(b.x, w[s], r.x), __fmaf_rn(b.y, w[s], r.y),
                     __fmaf_rn(b.z, w[s], r.z), __fmaf_rn(b.w, w[s], r.w)};
      v[s][c] = n;
      // The compiled order of HcCombineVec4Kernel's sum of four squares.
      float sq = __fmul_rn(n.w, n.w);
      sq = __fmaf_rn(n.y, n.y, sq);
      sq = __fmaf_rn(n.z, n.z, sq);
      sq = __fmaf_rn(n.x, n.x, sq);
      // Rounded by itself: the compiler would add ss into the chain.
      ss[s] = Materialize(ss[s] + Materialize(sq));
    }
  }
  // The norm factors come from the caches; they are read ahead of the barrier.
  float4 factor[kChunks][kStreams];
#pragma unroll
  for (unsigned c = 0; c < kChunks; ++c) {
    const unsigned i = (c * kThreads + tid) * 4;
    if (i >= kHidden)
      continue;
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
      factor[c][s] = *reinterpret_cast<const float4*>(gamma + s * kHidden + i);
  }
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s) {
    ss[s] = WaveSum(ss[s]);
    if (lane == 0)
      shared[s][wave] = ss[s];
  }
  __syncthreads();
  float sums[kStreams][kThreads / 32];
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s) {
#pragma unroll
    for (unsigned q = 0; q < kThreads / 32; ++q)
      sums[s][q] = shared[s][q];
  }
  float scale[kStreams];
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s) {
    // HcCombineVec4Kernel deals all four rows to its threads in one run, so
    // that its streams 1 and 3 start half a chunk in: the elements this wave
    // holds of them are those of its wave (q ^ 4).
    const unsigned from = (s & 1U) != 0 ? 4U : 0U;
    float total = 0.0F;
#pragma unroll
    for (unsigned q = 0; q < kThreads / 32; ++q)
      total = Materialize(total + sums[s][q ^ from]);
    scale[s] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }

  const std::size_t tl = t % kQ8ActTileTokens;
  __half* const norm = xn + t * xn_pitch;
  float4 xh[kChunks][kStreams] = {};
#pragma unroll
  for (unsigned c = 0; c < kChunks; ++c) {
    const unsigned i = (c * kThreads + tid) * 4;
    if (i >= kHidden)
      continue;
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s) {
      const unsigned e = s * kHidden + i;
      const float4 gm = factor[c][s];
      const float4 n{__fmul_rn(v[s][c].x, __fmul_rn(gm.x, scale[s])),
                     __fmul_rn(v[s][c].y, __fmul_rn(gm.y, scale[s])),
                     __fmul_rn(v[s][c].z, __fmul_rn(gm.z, scale[s])),
                     __fmul_rn(v[s][c].w, __fmul_rn(gm.w, scale[s]))};
      const __half2 lo = __floats2half2_rn(n.x, n.y);
      const __half2 hi = __floats2half2_rn(n.z, n.w);
      *reinterpret_cast<uint2*>(norm + e) = uint2{
          __builtin_bit_cast(unsigned, lo), __builtin_bit_cast(unsigned, hi)};
      xh[c][s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                        __high2float(hi)};
      // Eight lanes hold one 32-wide block: absmax over them, then each lane
      // stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
#pragma unroll
      for (int off = 4; off > 0; off >>= 1)
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto code = [id](float x) {
        return static_cast<unsigned>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(x * id))));
      };
      const unsigned pos = e % 32;  // 0, 4, ..., 28
      std::int8_t* const tile =
          Q8ActTile(xn_q8, kHc / 32, t / kQ8ActTileTokens, e / 32);
      *reinterpret_cast<unsigned*>(tile + (pos >> 4U) * 256 + tl * 16 +
                                   (pos & 15U)) =
          code(n.x) | (code(n.y) << 8) | (code(n.z) << 16) | (code(n.w) << 24);
      if (pos == 0)
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  tl * sizeof(float)) = d;
    }
  }
  HcInject2560(xh, inject_w, inject_out, t);
}
