#include "src/models/nemochonk/kernels/rocm/dsa_compact.hpp"
#include "src/models/nemochonk/kernels/rocm/dsa.hpp"

#include <cstddef>

namespace superroc::models::nemochonk::rocm {
namespace {

/// One wave on the gfx1151 target: 32 lanes. The attention kernels fix this
/// (they give each lane eight of the 256 key dimensions).
constexpr std::uint32_t kLanes = 32;
constexpr std::uint32_t kAttnThreads = 256;
constexpr std::uint32_t kAttnWarps = kAttnThreads / kLanes;
constexpr std::uint32_t kLaneDims = kDsaHeadDim / kLanes;
/// A lane's share of a 256-wide row as half2 words: the split kernel reads the
/// row with lane offsets inside each 32-word quarter, so one warp load covers
/// 128 contiguous bytes instead of 32 scattered sectors.
constexpr std::uint32_t kAttnWords = kDsaHeadDim / (2 * kLanes);
constexpr float kAttnScale = 1.0f / 16.0f;

/// Decode splits the causal key range into tiles of about this many keys, one
/// block per (key split, token), and merges the per-split softmaxes with a
/// second kernel. No more than kDsaMaxSplits tiles are used: past that the
/// partials cost more than the extra parallelism returns, so a long context
/// gives every split a wider range instead.
constexpr std::uint32_t kDsaSplitKeys = 32;
constexpr std::uint32_t kDsaMaxSplits = 40;
/// Per-split record in floats: m and l, two pad words, then the 256 running
/// means as half. The means are acc / l, so they are bounded by the values
/// themselves and not by the key count (a half cannot overflow at any
/// context), and the record is a quarter of the previous float block, which
/// is what bounds a short context: the split writes and the combine reads
/// dominate there. The 16-byte header keeps every record 16-byte aligned.
constexpr std::uint32_t kDsaSplitHeader = 4;
constexpr std::uint32_t kDsaSplitRecord = kDsaSplitHeader + kDsaHeadDim / 2;
/// Up to this many tokens the split path runs; wider batches keep the
/// one-block-per-token kernel, whose partials would not fit the scratch.
constexpr std::uint32_t kDsaSplitTokens = 8;
/// The indexer select histograms the top 16 bits of each score key, per token,
/// and hands the threshold back as a two-word record (bin, ties to keep).
constexpr std::uint32_t kDsaHistBins = 1u << 16;
/// Threads in the histogram scan block. One block per token walks the whole
/// histogram, so the block is sized to fill its CU and read 16 bytes per lane;
/// the segment suffix scan over it needs a power of two.
constexpr std::uint32_t kScanThreads = 1024;
/// Keys per indexer score block: small enough that an 8K context still fills
/// the device with blocks, large enough to keep the shared query load cheap.
constexpr std::uint32_t kScoreTile = 128;

__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = static_cast<int>(kLanes) / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  return v;
}

/// Sum over the block; every thread receives the total. The second call in a
/// row starts with a barrier, so it may reuse the same shared array.
__device__ __forceinline__ float BlockSum(float v, float* shared) {
  v = WaveSum(v);
  const int lane = threadIdx.x % kLanes;
  const int warp = threadIdx.x / kLanes;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / kLanes); ++w) {
    total += shared[w];
  }
  return total;
}

/// k/v rows of the batch as f16 cache rows at their positions.
__global__ void DsaKvAppendKernel(const float* __restrict__ k_new,
                                  const float* __restrict__ v_new,
                                  __half* __restrict__ k_cache,
                                  __half* __restrict__ v_cache,
                                  std::uint32_t start_pos) {
  const std::uint32_t i = threadIdx.x;
  const std::size_t src = static_cast<std::size_t>(blockIdx.x) * kDsaHeadDim + i;
  const std::size_t dst =
      static_cast<std::size_t>(start_pos + blockIdx.x) * kDsaHeadDim + i;
  k_cache[dst] = __float2half_rn(k_new[src]);
  v_cache[dst] = __float2half_rn(v_new[src]);
}

/// One block per (query token, query head): eight warps split the causal key
/// range in contiguous chunks, each running an online (flash) softmax that
/// keeps the 256 accumulator lanes in registers. The block then merges the
/// eight partial softmaxes. Decode is the same kernel at one token.
__global__ void DsaAttentionKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, float* __restrict__ out,
    std::uint32_t start_pos, const std::int32_t* __restrict__ key_index,
    const std::int32_t* __restrict__ key_counts, std::uint32_t key_stride) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t pos = start_pos + t;
  const int lane = threadIdx.x % kLanes;
  const int warp = threadIdx.x / kLanes;

  const float* qrow =
      q + (static_cast<std::size_t>(t) * kDsaHeads + head) * kDsaHeadDim;
  float qv[kLaneDims];
#pragma unroll
  for (std::uint32_t i = 0; i < kLaneDims; ++i) {
    qv[i] = qrow[lane * kLaneDims + i];
  }

  const std::int32_t* list =
      key_index != nullptr
          ? key_index + static_cast<std::size_t>(t) * key_stride
          : nullptr;
  std::uint32_t n = pos + 1;
  if (list != nullptr) {
    n = key_counts != nullptr ? static_cast<std::uint32_t>(key_counts[t])
                              : key_stride;
    if (n > key_stride) {
      n = key_stride;
    }
  }
  const std::uint32_t begin = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(n) * warp) / kAttnWarps);
  const std::uint32_t end = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(n) * (warp + 1)) / kAttnWarps);

  float acc[kLaneDims];
#pragma unroll
  for (std::uint32_t i = 0; i < kLaneDims; ++i) {
    acc[i] = 0.0f;
  }
  float m = -INFINITY;
  float l = 0.0f;
  for (std::uint32_t c = begin; c < end; ++c) {
    const std::int32_t j = list != nullptr ? list[c] : static_cast<std::int32_t>(c);
    if (j < 0 || static_cast<std::uint32_t>(j) > pos) {
      continue;
    }
    const std::size_t row =
        static_cast<std::size_t>(j) * kDsaHeadDim + lane * kLaneDims;
    const __half* kr = k_cache + row;
    const __half* vr = v_cache + row;
    float s = 0.0f;
#pragma unroll
    for (std::uint32_t i = 0; i < kLaneDims; ++i) {
      s += qv[i] * __half2float(kr[i]);
    }
    s = WaveSum(s) * kAttnScale;
    const float nm = fmaxf(m, s);
    const float corr = expf(m - nm);
    const float wgt = expf(s - nm);
    l = l * corr + wgt;
#pragma unroll
    for (std::uint32_t i = 0; i < kLaneDims; ++i) {
      acc[i] = acc[i] * corr + wgt * __half2float(vr[i]);
    }
    m = nm;
  }

  __shared__ float sm[kAttnWarps];
  __shared__ float sl[kAttnWarps];
  __shared__ float sfac[kAttnWarps];
  __shared__ float sacc[kAttnWarps][kDsaHeadDim];
  sm[warp] = m;
  sl[warp] = l;
#pragma unroll
  for (std::uint32_t i = 0; i < kLaneDims; ++i) {
    sacc[warp][lane * kLaneDims + i] = acc[i];
  }
  __syncthreads();
  float top = -INFINITY;
  for (std::uint32_t w = 0; w < kAttnWarps; ++w) {
    top = fmaxf(top, sm[w]);
  }
  if (threadIdx.x < kAttnWarps) {
    sfac[threadIdx.x] =
        sm[threadIdx.x] == -INFINITY ? 0.0f : expf(sm[threadIdx.x] - top);
  }
  __syncthreads();
  float denom = 0.0f;
  for (std::uint32_t w = 0; w < kAttnWarps; ++w) {
    denom += sl[w] * sfac[w];
  }
  const std::uint32_t d = threadIdx.x;
  float total = 0.0f;
  for (std::uint32_t w = 0; w < kAttnWarps; ++w) {
    total += sacc[w][d] * sfac[w];
  }
  out[(static_cast<std::size_t>(t) * kDsaHeads + head) * kDsaHeadDim + d] =
      denom > 0.0f ? total / denom : 0.0f;
}

/// One block per (key split, token), one warp per head: the sixteen query
/// heads walk the same key range, so a key row is fetched once per block and
/// the remaining warps hit it in cache instead of re-reading it from memory
/// sixteen times. Each warp keeps its own online softmax and writes (m, l,
/// mean) for its head to partial[(token, head)][split], where mean = acc / l
/// is the split's running average, stored as half.
__global__ void DsaAttentionSplitKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, float* __restrict__ partial,
    std::uint32_t start_pos, const std::int32_t* __restrict__ key_index,
    const std::int32_t* __restrict__ key_counts, std::uint32_t key_stride,
    std::uint32_t splits, bool fork_leaf) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t split = blockIdx.x;
  const bool sibling = fork_leaf && t + 1 == gridDim.y;
  const std::uint32_t pos = start_pos + t - sibling;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t head = threadIdx.x / kLanes;

  // Eight consecutive head dims per lane: a lane's share of a key row is one
  // 16-byte load, so a warp pulls the whole row with a single instruction.
  float qv[kLaneDims];
  {
    const float4* qrow = reinterpret_cast<const float4*>(
        q + (static_cast<std::size_t>(t) * kDsaHeads + head) * kDsaHeadDim);
    const float4 a = qrow[2 * lane];
    const float4 b = qrow[2 * lane + 1];
    qv[0] = a.x;
    qv[1] = a.y;
    qv[2] = a.z;
    qv[3] = a.w;
    qv[4] = b.x;
    qv[5] = b.y;
    qv[6] = b.z;
    qv[7] = b.w;
  }

  const std::int32_t* list =
      key_index != nullptr
          ? key_index + static_cast<std::size_t>(t) * key_stride
          : nullptr;
  std::uint32_t n = pos + 1;
  if (list != nullptr) {
    n = key_counts != nullptr ? static_cast<std::uint32_t>(key_counts[t])
                              : key_stride;
    if (n > key_stride) {
      n = key_stride;
    }
  }
  // Each half-rounded partial must span the same keys as serial decode.
  // The grid stride uses the longest row, but a verify batch may straddle
  // a 32-key boundary. Leave excess partitions empty for earlier rows.
  const auto needed = (n + kDsaSplitKeys - 1) / kDsaSplitKeys;
  const auto parts = list == nullptr && needed < splits ? needed : splits;
  const std::uint32_t begin = split >= parts ? n : static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(n) * split) / parts);
  const std::uint32_t end = split >= parts ? n : static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(n) * (split + 1)) / parts);

  float acc[kLaneDims];
#pragma unroll
  for (std::uint32_t i = 0; i < kLaneDims; ++i) {
    acc[i] = 0.0f;
  }
  constexpr std::uint32_t kBatch = 4;
  const std::uint32_t vec = 8 * lane;
  float m = -INFINITY;
  float l = 0.0f;
  for (std::uint32_t c = begin; c < end; c += kBatch) {
    // Four keys per step: their rows are fetched with one burst of independent
    // loads, so a warp pays one memory round trip per four keys instead of one
    // per key.
    std::uint32_t row[kBatch];
    bool live[kBatch];
    __align__(16) __half2 kv[kBatch][kAttnWords];
    __align__(16) __half2 vv[kBatch][kAttnWords];
    float s[kBatch];
    const std::uint32_t count = end - c < kBatch ? end - c : kBatch;
#pragma unroll
    for (std::uint32_t u = 0; u < kBatch; ++u) {
      live[u] = u < count;
      row[u] = 0;
      if (live[u]) {
        const std::int32_t j =
            list != nullptr ? list[c + u] : static_cast<std::int32_t>(c + u);
        live[u] = j >= 0 && static_cast<std::uint32_t>(j) <= pos;
        row[u] = live[u] ? static_cast<std::uint32_t>(j) : 0;
        if (sibling && row[u] == pos) ++row[u];
      }
    }
#pragma unroll
    for (std::uint32_t u = 0; u < kBatch; ++u) {
      if (live[u]) {
        const std::size_t at =
            static_cast<std::size_t>(row[u]) * kDsaHeadDim + vec;
        *reinterpret_cast<float4*>(kv[u]) =
            *reinterpret_cast<const float4*>(k_cache + at);
        *reinterpret_cast<float4*>(vv[u]) =
            *reinterpret_cast<const float4*>(v_cache + at);
      }
    }
#pragma unroll
    for (std::uint32_t u = 0; u < kBatch; ++u) {
      s[u] = 0.0f;
      if (live[u]) {
#pragma unroll
        for (std::uint32_t w = 0; w < kAttnWords; ++w) {
          const float2 kf = __half22float2(kv[u][w]);
          s[u] += qv[2 * w] * kf.x + qv[2 * w + 1] * kf.y;
        }
      }
      s[u] = WaveSum(s[u]) * kAttnScale;
    }
    float nm = m;
#pragma unroll
    for (std::uint32_t u = 0; u < kBatch; ++u) {
      if (live[u]) {
        nm = fmaxf(nm, s[u]);
      }
    }
    // A batch with no live key (possible with -1 padding in a key list) leaves
    // nm at -inf; exp(-inf - -inf) is NaN and would poison the running sum.
    if (nm == -INFINITY) {
      continue;
    }
    const float corr = expf(m - nm);
    l *= corr;
#pragma unroll
    for (std::uint32_t i = 0; i < kLaneDims; ++i) {
      acc[i] *= corr;
    }
#pragma unroll
    for (std::uint32_t u = 0; u < kBatch; ++u) {
      if (live[u]) {
        const float wgt = expf(s[u] - nm);
        l += wgt;
#pragma unroll
        for (std::uint32_t w = 0; w < kAttnWords; ++w) {
          const float2 vf = __half22float2(vv[u][w]);
          acc[2 * w] += wgt * vf.x;
          acc[2 * w + 1] += wgt * vf.y;
        }
      }
    }
    m = nm;
  }

  float* dst = partial + ((static_cast<std::size_t>(t) * kDsaHeads + head) *
                              splits +
                          split) *
                             kDsaSplitRecord;
  if (lane == 0) {
    dst[0] = m;
    dst[1] = l;
  }
  // The split stores its running mean (acc / l) instead of the raw sum: the
  // mean stays inside the value range at any context, so a half holds it
  // without overflow. The combine weights each mean by l * exp(m - top), so
  // the merged result is exactly the same softmax average as before.
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  __half* const means = reinterpret_cast<__half*>(dst + kDsaSplitHeader);
#pragma unroll
  for (std::uint32_t i = 0; i < kLaneDims; ++i) {
    means[vec + i] = __float2half(acc[i] * inv);
  }
}

/// Merges the per-split softmaxes of one (token, head): out =
/// sum_s l_s * exp(m_s - max) * mean_s / sum_s l_s * exp(m_s - max). A split
/// that saw no key has m = -inf and drops out.
__global__ void DsaAttentionCombineKernel(const float* __restrict__ partial,
                                          float* __restrict__ out,
                                          std::uint32_t splits) {
  // The block stages its whole (token, head) partial block in shared memory
  // with 16-byte loads, so the split walk below never waits on a strided
  // global load. Records are kDsaSplitRecord floats each and 16-byte aligned.
  __shared__ __align__(16) unsigned char sh[kDsaMaxSplits * kDsaSplitRecord *
                                            sizeof(float)];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const unsigned char* base = reinterpret_cast<const unsigned char*>(
      partial + (static_cast<std::size_t>(t) * kDsaHeads + head) * splits *
                    kDsaSplitRecord);
  const std::uint32_t bytes = splits * kDsaSplitRecord * sizeof(float);
  for (std::uint32_t i = threadIdx.x * 16; i < bytes; i += blockDim.x * 16) {
    *reinterpret_cast<uint4*>(sh + i) =
        *reinterpret_cast<const uint4*>(base + i);
  }
  __syncthreads();
  float top = -INFINITY;
  for (std::uint32_t s = 0; s < splits; ++s) {
    top = fmaxf(top, *reinterpret_cast<const float*>(
                         sh + s * kDsaSplitRecord * sizeof(float)));
  }
  const std::uint32_t d = threadIdx.x;
  float denom = 0.0f;
  float total = 0.0f;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const unsigned char* rec = sh + s * kDsaSplitRecord * sizeof(float);
    const float m = *reinterpret_cast<const float*>(rec);
    if (m == -INFINITY) {
      continue;
    }
    // l * exp(m - top) is the split's share of the mass; the stored value is
    // the split's running mean.
    const float w =
        *reinterpret_cast<const float*>(rec + sizeof(float)) * expf(m - top);
    denom += w;
    total +=
        w * __half2float(reinterpret_cast<const __half*>(rec + 16)[d]);
  }
  out[(static_cast<std::size_t>(t) * kDsaHeads + head) * kDsaHeadDim + d] =
      denom > 0.0f ? total / denom : 0.0f;
}

/// Per-token LayerNorm of the indexer key projection into the f16 cache.
__global__ void DsaIndexerKeyKernel(const float* __restrict__ k_proj,
                                    const float* __restrict__ norm_w,
                                    const float* __restrict__ norm_b,
                                    __half* __restrict__ key_cache,
                                    std::uint32_t start_pos, float eps) {
  __shared__ float shared[kLanes];
  const std::uint32_t d = threadIdx.x;
  const float v =
      k_proj[static_cast<std::size_t>(blockIdx.x) * kDsaIndexerDim + d];
  const float mean = BlockSum(v, shared) / static_cast<float>(kDsaIndexerDim);
  const float dev = v - mean;
  const float var =
      BlockSum(dev * dev, shared) / static_cast<float>(kDsaIndexerDim);
  const float inv = rsqrtf(var + eps);
  const float y = dev * inv * norm_w[d] + norm_b[d];
  key_cache[static_cast<std::size_t>(start_pos + blockIdx.x) * kDsaIndexerDim +
            d] = __float2half_rn(y);
}

/// One block per (256-key tile, query): the indexer score of every causal key
/// against the query's four heads. A warp owns one key at a time and each lane
/// reads two of the 64 half2 words, so a row is fetched with coalesced 128-byte
/// loads; the four dots reduce across the warp. Lane 0 writes the weighted
/// relu sum to scores[token][key].
__global__ void DsaIndexerScoreKernel(const float* __restrict__ q_index,
                                      const float* __restrict__ weights,
                                      const __half* __restrict__ key_cache,
                                      std::uint32_t start_pos,
                                      std::uint32_t context,
                                      float* __restrict__ scores,
                                      std::uint32_t* __restrict__ hist) {
  __shared__ float qs[kDsaIndexerHeads][kDsaIndexerDim];
  __shared__ float ws[kDsaIndexerHeads];
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t n = start_pos + t + 1;
  for (std::uint32_t e = threadIdx.x;
       e < kDsaIndexerHeads * kDsaIndexerDim; e += blockDim.x) {
    qs[e / kDsaIndexerDim][e % kDsaIndexerDim] =
        q_index[static_cast<std::size_t>(t) * kDsaIndexerHeads *
                    kDsaIndexerDim +
                e];
  }
  if (threadIdx.x < kDsaIndexerHeads) {
    ws[threadIdx.x] =
        weights[static_cast<std::size_t>(t) * kDsaIndexerHeads + threadIdx.x];
  }
  __syncthreads();
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t warp = threadIdx.x / kLanes;
  // 64 half2 words to the row: the warp reads word `lane` and word `lane + 32`.
  constexpr std::uint32_t kWords = kDsaIndexerDim / (2 * kLanes);
  constexpr std::uint32_t kBatch = 4;
  // The lane's share of the four query rows lives in registers: reading it from
  // shared memory once per multiply would put sixteen shared loads behind every
  // key.
  float qr[kDsaIndexerHeads][2 * kWords];
#pragma unroll
  for (std::uint32_t h = 0; h < kDsaIndexerHeads; ++h) {
#pragma unroll
    for (std::uint32_t w = 0; w < kWords; ++w) {
      qr[h][2 * w] = qs[h][2 * (w * kLanes + lane)];
      qr[h][2 * w + 1] = qs[h][2 * (w * kLanes + lane) + 1];
    }
  }
  const std::uint32_t tile = blockIdx.x * kScoreTile;
  for (std::uint32_t base = tile + warp * kBatch; base < tile + kScoreTile;
       base += kAttnWarps * kBatch) {
    // Four keys per step: the eight row words land in one burst of independent
    // loads, which is what a short context needs (too few blocks to hide the
    // latency with occupancy alone).
    bool live[kBatch];
    __half2 kv[kBatch][kWords];
#pragma unroll
    for (std::uint32_t u = 0; u < kBatch; ++u) {
      const std::uint32_t j = base + u;
      live[u] = j < n && j < tile + kScoreTile;
      if (live[u]) {
        const __half2* k2 = reinterpret_cast<const __half2*>(
            key_cache + static_cast<std::size_t>(j) * kDsaIndexerDim);
#pragma unroll
        for (std::uint32_t w = 0; w < kWords; ++w) {
          kv[u][w] = k2[w * kLanes + lane];
        }
      }
    }
#pragma unroll
    for (std::uint32_t u = 0; u < kBatch; ++u) {
      if (!live[u]) {
        continue;
      }
      const std::uint32_t j = base + u;
      float dot[kDsaIndexerHeads];
#pragma unroll
      for (std::uint32_t h = 0; h < kDsaIndexerHeads; ++h) {
        dot[h] = 0.0f;
      }
#pragma unroll
      for (std::uint32_t w = 0; w < kWords; ++w) {
        const float2 kf = __half22float2(kv[u][w]);
#pragma unroll
        for (std::uint32_t h = 0; h < kDsaIndexerHeads; ++h) {
          dot[h] += qr[h][2 * w] * kf.x + qr[h][2 * w + 1] * kf.y;
        }
      }
      float score = 0.0f;
#pragma unroll
      for (std::uint32_t h = 0; h < kDsaIndexerHeads; ++h) {
        dot[h] = WaveSum(dot[h]);
        score += ws[h] * fmaxf(dot[h], 0.0f);
      }
      if (lane == 0) {
        scores[static_cast<std::size_t>(t) * context + j] = score;
        atomicAdd(hist + static_cast<std::size_t>(t) * kDsaHistBins +
                      (ScoreKey(score) >> 16),
                  1u);
      }
    }
  }
}

/// One block per token: turn the score histogram into the 24-bit threshold and
/// the top-k list in one pass. The block scans the 16-bit histogram, refines
/// the chosen bin with the next eight key bits in shared memory (a relative
/// resolution of about 3e-5), then collects the keys above the threshold and
/// writes the list with one coalesced run. These used to be four kernels, each
/// waiting on a launch between a few microseconds of work; keeping them in the
/// block that already holds the histogram also removes the global refinement
/// buffer and its per-call zeroing.
__global__ void DsaIndexerSelectKernel(const float* __restrict__ scores,
                                       std::uint32_t* __restrict__ hist,
                                       std::uint32_t context,
                                       std::uint32_t start_pos,
                                       std::uint32_t* __restrict__ info,
                                       std::int32_t* __restrict__ index_out,
                                       std::int32_t* __restrict__ count_out) {
  constexpr std::uint32_t kSegBins = kDsaHistBins / kScanThreads;
  static_assert(kSegBins % 4 == 0, "the scan reads four bins per load");
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t n = start_pos + t + 1;
  const std::uint32_t keep = n < kDsaTopK ? n : kDsaTopK;
  std::uint32_t* const bins = hist + static_cast<std::size_t>(t) * kDsaHistBins;
  const float* const row = scores + static_cast<std::size_t>(t) * context;
  std::int32_t* const dst = index_out + static_cast<std::size_t>(t) * kDsaTopK;
  __shared__ std::uint32_t sseg[kScanThreads];
  __shared__ std::uint32_t sb[256];
  __shared__ std::uint32_t spick;
  __shared__ std::uint32_t sbin16;
  __shared__ std::uint32_t sthreshold;
  __shared__ std::uint32_t sties;
  // Segment sums of the 16-bit histogram, read with 16-byte loads, then their
  // inclusive suffix sum: sseg[s] ends as the number of keys in segment s or
  // above. The segment to split at is the largest s whose running total still
  // covers the keys wanted, which every thread can test.
  std::uint32_t* const mine = bins + threadIdx.x * kSegBins;
  std::uint32_t sum = 0;
  for (std::uint32_t i = 0; i < kSegBins; i += 4) {
    const uint4 v = *reinterpret_cast<const uint4*>(mine + i);
    sum += v.x + v.y + v.z + v.w;
  }
  sseg[threadIdx.x] = sum;
  if (threadIdx.x == 0) {
    spick = 0;
  }
  __syncthreads();
  for (std::uint32_t offset = 1; offset < kScanThreads; offset <<= 1) {
    const std::uint32_t from = threadIdx.x + offset;
    const std::uint32_t add = from < kScanThreads ? sseg[from] : 0u;
    __syncthreads();
    sseg[threadIdx.x] += add;
    __syncthreads();
  }
  if (sseg[threadIdx.x] >= keep) {
    atomicMax(&spick, threadIdx.x);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const std::uint32_t seg = spick;
    const std::uint32_t base = seg * kSegBins;
    // sseg[seg + 1] is the number of keys above the segment.
    std::uint32_t above = seg + 1 < kScanThreads ? sseg[seg + 1] : 0u;
    std::uint32_t bin = base;
    for (int b = static_cast<int>(kSegBins) - 1; b >= 0; --b) {
      const std::uint32_t count = bins[base + static_cast<std::uint32_t>(b)];
      if (above + count >= keep) {
        bin = base + static_cast<std::uint32_t>(b);
        break;
      }
      above += count;
    }
    sbin16 = bin;
    sties = keep - above;
  }
  if (threadIdx.x < 256) {
    sb[threadIdx.x] = 0;
  }
  __syncthreads();
  // Refine the chosen 16-bit bin with the next eight key bits: its keys land in
  // a 256-bin shared histogram.
  const std::uint32_t bin16 = sbin16;
  for (std::uint32_t j = threadIdx.x; j < n; j += blockDim.x) {
    const std::uint32_t key = ScoreKey(row[j]);
    if ((key >> 16) == bin16) {
      atomicAdd(&sb[(key >> 8) & 0xFFu], 1u);
    }
  }
  __syncthreads();
  // Inclusive suffix sum over the refinement bins. Every thread reaches the
  // barriers; the threads past 255 contribute nothing.
  for (std::uint32_t offset = 1; offset < 256; offset <<= 1) {
    std::uint32_t add = 0;
    if (threadIdx.x < 256) {
      const std::uint32_t from = threadIdx.x + offset;
      add = from < 256 ? sb[from] : 0u;
    }
    __syncthreads();
    if (threadIdx.x < 256) {
      sb[threadIdx.x] += add;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    spick = 0;
  }
  __syncthreads();
  if (threadIdx.x < 256 && sb[threadIdx.x] >= sties) {
    atomicMax(&spick, threadIdx.x);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const std::uint32_t b = spick;
    // sb[b + 1] is the number of keys above the refinement bin.
    const std::uint32_t above = b + 1 < 256 ? sb[b + 1] : 0u;
    sthreshold = (bin16 << 8) | b;
    sties -= above;
    info[2 * t] = sthreshold;
    info[2 * t + 1] = sties;
    count_out[t] = static_cast<std::int32_t>(keep);
  }
  __syncthreads();
  DsaCompact<kScanThreads, 8>(row, n, sthreshold, keep, sties, dst);
  // Zero the histogram for the next call.
  const uint4 zero = make_uint4(0, 0, 0, 0);
  for (std::uint32_t i = 0; i < kSegBins; i += 4) {
    *reinterpret_cast<uint4*>(mine + i) = zero;
  }
}

/// Device scratch kept between calls: the split attention partials and the
/// indexer score rows. A grow frees the old block only after a device-wide
/// sync, so no launch that may still read it is in flight.
struct PersistentBuffer {
  float* data;
  std::size_t capacity;
};

float* Reserve(PersistentBuffer& buffer, std::size_t floats) {
  if (floats <= buffer.capacity) {
    return buffer.data;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    return nullptr;
  }
  if (buffer.data != nullptr) {
    (void)hipFree(buffer.data);
  }
  void* fresh = nullptr;
  if (hipMalloc(&fresh, floats * sizeof(float)) != hipSuccess) {
    buffer.data = nullptr;
    buffer.capacity = 0;
    return nullptr;
  }
  buffer.data = static_cast<float*>(fresh);
  buffer.capacity = floats;
  return buffer.data;
}

PersistentBuffer g_attn_partial{nullptr, 0};
PersistentBuffer g_indexer_scores{nullptr, 0};
PersistentBuffer g_indexer_hist{nullptr, 0};
PersistentBuffer g_indexer_info{nullptr, 0};
/// Capacity of the histogram buffer that is known to be zeroed; the selection
/// kernel re-zeroes what it used, so only a fresh allocation needs a memset.
std::size_t g_indexer_hist_clean = 0;
bool Launched(hipError_t error) { return error == hipSuccess; }

}  // namespace

bool DsaKvAppend(const float* k_new, const float* v_new, __half* k_cache,
                 __half* v_cache, std::uint32_t tokens,
                 std::uint32_t start_pos, hipStream_t stream) {
  if (k_new == nullptr || v_new == nullptr || k_cache == nullptr ||
      v_cache == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(DsaKvAppendKernel, dim3(tokens), dim3(kDsaHeadDim), 0,
                     stream, k_new, v_new, k_cache, v_cache, start_pos);
  return Launched(hipGetLastError());
}

bool DsaAttention(const float* q, const __half* k_cache, const __half* v_cache,
                  float* out, std::uint32_t tokens, std::uint32_t start_pos,
                  std::uint32_t context, const std::int32_t* key_index,
                  const std::int32_t* key_counts, std::uint32_t key_stride,
                  hipStream_t stream, bool fork_leaf) {
  if (fork_leaf && (key_index || tokens < 3 || tokens > kDsaSplitTokens))
    return false;
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      out == nullptr || context == 0) {
    return false;
  }
  if (static_cast<std::uint64_t>(start_pos) + tokens > context) {
    return false;
  }
  if (key_index != nullptr && key_stride == 0) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  // Decode splits the keys across blocks; wider batches keep one block per
  // (token, head) so the split partials stay small.
  const std::uint32_t longest =
      key_index != nullptr ? key_stride : start_pos + tokens;
  if (tokens <= kDsaSplitTokens) {
    // One split per ~32 keys fills the device with whole 16-warp blocks even
    // at a short context; the cap keeps the partials a small fraction of the
    // key cache itself.
    std::uint32_t splits = (longest + kDsaSplitKeys - 1) / kDsaSplitKeys;
    if (splits == 0) {
      splits = 1;
    }
    if (splits > kDsaMaxSplits) {
      splits = kDsaMaxSplits;
    }
    const std::size_t partial_floats =
        static_cast<std::size_t>(tokens) * kDsaHeads * splits *
        kDsaSplitRecord;
    float* partial = Reserve(g_attn_partial, partial_floats);
    if (partial == nullptr) {
      return false;
    }
    hipLaunchKernelGGL(DsaAttentionSplitKernel, dim3(splits, tokens),
                       dim3(kDsaHeads * kLanes), 0, stream, q, k_cache,
                       v_cache, partial, start_pos, key_index, key_counts,
                       key_stride, splits, fork_leaf);
    if (!Launched(hipGetLastError())) {
      return false;
    }
    hipLaunchKernelGGL(DsaAttentionCombineKernel, dim3(tokens, kDsaHeads),
                       dim3(kDsaHeadDim), 0, stream, partial, out, splits);
    return Launched(hipGetLastError());
  }
  hipLaunchKernelGGL(DsaAttentionKernel, dim3(tokens, kDsaHeads),
                     dim3(kAttnThreads), 0, stream, q, k_cache, v_cache, out,
                     start_pos, key_index, key_counts, key_stride);
  return Launched(hipGetLastError());
}

bool DsaIndexerKey(const float* k_proj, const float* norm_w,
                   const float* norm_b, __half* key_cache,
                   std::uint32_t tokens, std::uint32_t start_pos, float eps,
                   hipStream_t stream) {
  if (k_proj == nullptr || norm_w == nullptr || norm_b == nullptr ||
      key_cache == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(DsaIndexerKeyKernel, dim3(tokens), dim3(kDsaIndexerDim),
                     0, stream, k_proj, norm_w, norm_b, key_cache, start_pos,
                     eps);
  return Launched(hipGetLastError());
}

bool DsaIndexerTopK(const float* q_index, const float* weights,
                    const __half* key_cache, std::uint32_t tokens,
                    std::uint32_t start_pos, std::uint32_t context,
                    std::int32_t* index_out, std::int32_t* count_out,
                    hipStream_t stream) {
  if (q_index == nullptr || weights == nullptr || key_cache == nullptr ||
      index_out == nullptr || count_out == nullptr || context == 0) {
    return false;
  }
  if (static_cast<std::uint64_t>(start_pos) + tokens > context) {
    return false;
  }
  if (context <= kDsaTopK) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  float* const scores = Reserve(g_indexer_scores,
                                static_cast<std::size_t>(tokens) * context);
  float* const hist_raw =
      Reserve(g_indexer_hist, static_cast<std::size_t>(tokens) * kDsaHistBins);
  // info[2t], info[2t+1] = the 24-bit threshold and the tie count, written by
  // the selection kernel for the attention kernel of the model path.
  float* const info_raw = Reserve(g_indexer_info, 2 * tokens);
  if (scores == nullptr || hist_raw == nullptr || info_raw == nullptr) {
    return false;
  }
  auto* const hist = reinterpret_cast<std::uint32_t*>(hist_raw);
  auto* const info = reinterpret_cast<std::uint32_t*>(info_raw);
  if (g_indexer_hist_clean != g_indexer_hist.capacity) {
    // Zero the whole fresh allocation, not just this call's rows: a later call
    // with more tokens may reach rows this one never touched. The capacity is
    // already in words (tokens * kDsaHistBins).
    if (hipMemsetAsync(hist, 0, g_indexer_hist.capacity * sizeof(float),
                       stream) != hipSuccess) {
      return false;
    }
    g_indexer_hist_clean = g_indexer_hist.capacity;
  }
  const std::uint32_t tiles = (context + kScoreTile - 1) / kScoreTile;
  hipLaunchKernelGGL(DsaIndexerScoreKernel, dim3(tiles, tokens),
                     dim3(kAttnThreads), 0, stream, q_index, weights,
                     key_cache, start_pos, context, scores, hist);
  if (!Launched(hipGetLastError())) {
    return false;
  }
  hipLaunchKernelGGL(DsaIndexerSelectKernel, dim3(tokens), dim3(kScanThreads),
                     0, stream, scores, hist, context, start_pos, info,
                     index_out, count_out);
  return Launched(hipGetLastError());
}

}  // namespace superroc::models::nemochonk::rocm
