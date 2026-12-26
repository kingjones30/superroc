// Masked prefill attention on the WMMA matrix cores. One pass covers the
// visible prefix and causal diagonal, using the canonical FP16 KV cache.
// Validated against the CPU double-precision reference below.
//
// Design. Wave32 fragment layout, verified against a CPU double-precision
// reference: A holds row L%16 and 16 contiguous k, B holds column L%16 and 16
// contiguous k (so B is fed a transposed tile), and C element i is row
// 2i + L/16, column L%16.
//
// Three things set the shape of this kernel, each found by ablation:
//
//   * Global request count dominates, not bytes. Every block re-reads K and V
//     for its key range, so the cost per query row falls as the block covers
//     more rows. 32 rows per block spends 2.43 ms of a 5.03 ms call on global
//     memory; 64 rows halves that to 0.94 ms of 3.24 ms. 64 is the most the
//     eight-wave split supports without spilling.
//   * V has to reach LDS transposed, because both WMMA operands want 16
//     contiguous values of the contracted dimension and V is stored
//     [position][head][dim]. Writing it with each lane owning 8 contiguous dims
//     of one key -- what the coalesced global read wants -- puts all 32 lanes
//     of a wave on LDS rows kVtStride halves apart, which is a single bank and
//     a 32-way conflict. Giving each lane one key instead costs a strided
//     global read but makes the LDS writes conflict-free, and was worth 1.8x.
//   * V's global load must not sit at its point of use, behind the barriers it
//     needs, where its latency is fully exposed. Hoisting it to the top of the
//     same key-tile iteration was worth 1.14x; `opt-c178-attn-prefetch` below
//     goes further and moves it a whole tile ahead.
//
// Barriers are not a cost here in the sense of bank or issue cost: removing all
// four per key tile changes nothing measurable at depth 0. They do serialize
// the phases, which is a different and real cost -- see the latency note below.
//
// opt-c178-attn-prefetch. What the ablations above actually price is *exposed
// latency*, not work. Per SIMD the kernel issued one WMMA every 223 cycles
// against a ~64-cycle issue cost, so the SIMD sat idle 71% of the time: 23 KB
// of LDS fits only two blocks per CU, giving four waves per SIMD to cover a
// dependency chain that all eight waves of a block walk in lockstep, and whose
// head is a global load. Loading tile i+1's K and V into a second set of
// registers immediately after tile i's staging barrier puts that load behind
// tile i's S, softmax and PV phases instead of in front of them, for 16 VGPRs
// and 16 v_mov per tile. One layer call at batch 2048, interleaved with the
// unpipelined kernel to cancel APU throttling:
//
//   depth      before    after   speedup
//       0       3.250    2.500     1.30x
//    4096      15.082   13.022     1.16x
//    8192      27.026   23.955     1.13x
//   16384      51.595   46.107     1.12x
//
// 15.9 -> 20.6 TFLOPS at depth 0 and 17.2 -> 19.4 at depth 8192. The staged
// bytes, their order and the WMMA sequence are all unchanged, so the result is
// bit-identical, which the oracle test asserts directly.
//
// Two things measured alongside it and rejected, both recorded in the model
// card: remapping V's global read so four lanes cover 32 contiguous dims of one
// key (fewer, fully-used line requests, and it lets the transpose write 8
// packed dwords instead of 16 halves) is 4% faster at depth 0 but 30% *slower*
// at depth 16384; and dropping the V^T row padding to fit three blocks per CU
// costs more in fragment-read bank conflicts than the occupancy returns.
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/amd/wmma.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <type_traits>

#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/attention_prompt_rows.hpp"
#include "src/models/qwen/hip/detail/kv_q8_store.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "src/core/hip_launch_check.hpp"


namespace superroc::hip {

// Defined in kernels/attention_tile.hip; the WMMA route reuses the same FP16
// cache and the same pack/sync pair unchanged.
// KAT-ATTN: the pack kernel is templated on head config (default (24,4)); the
// WMMA launcher instantiates it explicitly per dispatched config.
// The pack kernel is also templated on head dim (default 256); the
// launcher passes all three arguments explicitly.
template<std::uint32_t kHq, std::uint32_t kHkv, std::uint32_t kHd>
__global__ void PackTiledAttentionKvKernel(
    const float* __restrict__ k, const float* __restrict__ v,
    __half* __restrict__ k_cache_f16, __half* __restrict__ v_cache_f16,
    float* __restrict__ k_cache, float* __restrict__ v_cache,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context);

__global__ void SyncTiledAttentionKvPrefixKernel(
    const float* __restrict__ k_cache, const float* __restrict__ v_cache,
    __half* __restrict__ k_cache_f16, __half* __restrict__ v_cache_f16,
    std::uint32_t layer_idx, std::uint32_t prefix_length,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim);

namespace {

constexpr std::uint32_t kHeadDim = detail::kTiledAttentionHeadDim;
constexpr std::uint32_t kQueryHeads = detail::kTiledAttentionQueryHeads;
constexpr std::uint32_t kKvHeads = detail::kTiledAttentionKvHeads;
// KAT-ATTN: the head-count-derived widths (GQA, attention/KV row widths) now
// come from each instantiation's <kHq, kHkv> template parameters under the
// same names, so every use below is unchanged textually; <24,4> folds to the
// same values as before. kQueryHeads/kKvHeads stay as the template defaults.

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

// A fragment is 16 contiguous halves = 32 bytes. Reading it element by element
// costs 16 ds_read_u16 plus 16 __half -> _Float16 conversions; the two formats
// are bit-identical, so two 16-byte loads and a bitcast do the same work in two
// instructions. Every fragment base here is 16-byte aligned by construction.
__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

constexpr std::uint32_t kWmmaHeads =
    2;  // query heads per block, must divide GQA
// Measured tile: 32 queries x 2 heads = 64 rows per block against 16 keys. See
// the header note on why more rows per block is the lever that matters.
constexpr std::uint32_t kWmmaQueryRows = 32;
constexpr std::uint32_t kWmmaKeys = 16;
constexpr std::uint32_t kWmmaKSteps = kHeadDim / 16;

// Row padding keeps a 16-byte-per-lane fragment read off a single bank group.
constexpr std::uint32_t kWmmaKStride = kHeadDim + 8;

}  // namespace

// External linkage on purpose: an anonymous-namespace kernel is dispatched with
// an empty name, and rocprofv3 then merges it into an unattributed "other"
// bucket -- 7.3% of a depth-8192 profile in this kernel's case.
//
// kQueryRows queries x kWmmaHeads heads form (kQueryRows / 16) * kWmmaHeads
// 16-row blocks, and kKeys keys form kKeys / 16 key blocks. Their product is
// pinned to 4 so the eight waves split as four S tiles x two halves of the head
// dimension, which is what keeps Q in registers at 64 VGPRs. Growing kQueryRows
// and shrinking kKeys in step therefore trades nothing in the tiling but halves
// the K/V bytes each block pulls per query row -- the dominant cost.
// kHeadDimT (default 256) extends the kernel to Glimmer's head_dim 128,
// and kWindowed (default false) adds the sliding-window lower bound. Every
// new statement sits inside if constexpr (kWindowed) or folds to the old
// value at 256, so the (24,4)/(16,2) instantiations are unchanged.
template<std::uint32_t kQueryRows, std::uint32_t kKeys, bool kHeadMajor = false,
         std::uint32_t kHq = kQueryHeads, std::uint32_t kHkv = kKvHeads,
         std::uint32_t kHeadDimT = kHeadDim, bool kWindowed = false,
         std::uint32_t kWmmaHeadsT = kWmmaHeads, bool kFoldedGqa = false>
__launch_bounds__(256, 2) __global__
    void WmmaCausalAttention(const float* __restrict__ q,
                             const float* __restrict__ gate,
                             const __half* __restrict__ k_cache_f16,
                             const __half* __restrict__ v_cache_f16,
                             float* __restrict__ out_context,
                             std::uint32_t start_pos, std::size_t batch_size,
                             float* __restrict__ lse_out,
                             std::uint32_t key_begin, std::uint32_t window,
                             const float* __restrict__ sinks,
                             std::uint32_t key_limit = 0,
                             std::uint32_t splits = 1,
                             std::uint32_t fixed_chunk = 0,
                             bool skip_tail = false,
                             bool win_interior = false, bool q8 = false,
                             const std::int8_t* __restrict__ k_cache_q8 = nullptr,
                             const std::int8_t* __restrict__ v_cache_q8 = nullptr,
                             const __half* __restrict__ k_scale = nullptr,
                             const __half* __restrict__ v_scale = nullptr,
                             std::uint32_t packed_capacity = 0) {
  // KAT-ATTN: per-instantiation head geometry. Same names as the old file
  // constants, so the body below is untouched; (24,4): GQA 6, widths 6144 /
  // 1024. (16,2): GQA 8, widths 4096 / 512.
  // Same treatment for the head dim: the shadows below keep every
  // kHeadDim/kWmmaKSteps/kWmmaKStride use textually untouched, and 256 folds
  // to the same values as before. kDimTilesPerWave is 2 at 256 (each wave
  // owns dim tiles wave and wave+8) and 1 at 128.
  constexpr std::uint32_t kHeadDim = kHeadDimT;
  constexpr std::uint32_t kWmmaKSteps = kHeadDim / 16;
  constexpr std::uint32_t kWmmaKStride = kHeadDim + 8;
  constexpr std::uint32_t kDimTilesPerWave = (kHeadDim / 16) / 8;
  static_assert(kDimTilesPerWave == 1 || kDimTilesPerWave == 2,
                "head dim 128 or 256");
  constexpr std::uint32_t kGqa = kHq / kHkv;
  constexpr std::uint32_t kWmmaHeads = kWmmaHeadsT;
  constexpr std::uint32_t kAttnWidth = kHq * kHeadDim;
  constexpr std::uint32_t kKvWidth = kHkv * kHeadDim;
  static_assert(kHq % kHkv == 0, "GQA must be integral");
  static_assert((kHq / kHkv) % kWmmaHeads == 0,
                "kWmmaHeads must divide GQA");
  constexpr std::uint32_t kRowBlocks = (kQueryRows / 16) * kWmmaHeads;
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / (8 / kSTiles);
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kOTilesPerWave = (kRowBlocks * kWmmaKSteps) / 8;
  constexpr std::uint32_t kSoftmaxLanes = 256 / kRows;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(kSTiles == 4 || kSTiles == 8,
                "eight waves cover four S tiles in two halves (eight for 4-head window)");
  static_assert(kOTilesPerWave == kDimTilesPerWave * kRowBlocks,
                "O tiles per wave");
  static_assert(kKeys % 16 == 0 && kQueryRows % 16 == 0, "16-row WMMA tiles");
  static_assert(kKStepsPerWave * 8 / kSTiles == kWmmaKSteps, "k split");
  static_assert(!kHeadMajor || kKeys == 16, "packed value tile width");
  static_assert(kWmmaKStride % 8 == 0 && kVtStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");

  static_assert(!kFoldedGqa || (!kWindowed && !kHeadMajor),
                "folded GQA is full attention, unpacked");
  static_assert(!kFoldedGqa || kWmmaHeads == 1,
                "folded GQA uses the one-head row tile");
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  // with a folded split sweep, blockIdx.x is the split index and
  // every row lives at the final batch positions.
  const std::uint32_t query_start =
      kFoldedGqa ? 0u : blockIdx.x * kQueryRows;
  const std::uint32_t head_pair = blockIdx.y;
  // folded GQA: for a small batch (a speculative verify block),
  // one block owns ONE KV head and folds the whole GQA group into the row
  // dimension -- row = (query head of the group) * batch + batch row -- so
  // every K/V row is read once instead of once per query head (7x at 8K
  // context). Per-row arithmetic is unchanged: same WMMA fragment order, same
  // online softmax, same causal-tail recompute, so each (head, batch) cell
  // is bit-identical to the one-head-per-block instantiation.
  const std::uint32_t kv_head =
      kFoldedGqa ? head_pair : head_pair / (kGqa / kWmmaHeads);
  const std::uint32_t pair_in_group =
      kFoldedGqa ? 0u : head_pair % (kGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      (kv_head * kGqa) + (pair_in_group * kWmmaHeads);
  // 1/sqrt(head_dim) as an f16-exact Q factor times an fp32 score
  // factor. 256 folds to today's single 1/16 exactly; 128 is 2^-4*sqrt(2),
  // which keeps the systematic f16 rounding of 1/sqrt(128) out of Q.
  constexpr float kQScale16 = (kHeadDim == 256) ? (1.0F / 16.0F) : 0.0625F;
  constexpr float kScoreScale =
      (kHeadDim == 256) ? 1.0F : 1.4142135623730951F;

  // Row block -> (query head, 16-query sub-block of this block's rows).
  [[maybe_unused]] const auto row_block_head = [&](std::uint32_t rb) {
    return first_query_head + (rb % kWmmaHeads);
  };
  const auto row_block_offset = [&](std::uint32_t rb) {
    return (rb / kWmmaHeads) * 16;
  };

  constexpr std::uint32_t kKvLdsHalves =
      kHeadMajor || kKeys * kWmmaKStride > kHeadDim * kVtStride
          ? kKeys * kWmmaKStride
          : kHeadDim * kVtStride;
  __shared__ __half kv_lds[kKvLdsHalves];
  // Padding avoids repeated banks in softmax reads and probability fragments.
  __shared__ float s_lds[2][kSTiles][16][17];
  __shared__ __half p_lds[kRows][kKeys + 8];
  __shared__ float row_max[kRows];
  __shared__ float row_sum[kRows];
  __shared__ float row_scale[kRows];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
  {
    const std::uint32_t row_local = row_block_offset(s_rb) + sub;
    bool live = false;
    const float* q_row = nullptr;
    if constexpr (kFoldedGqa) {
      const std::uint32_t head_in_group = row_local / batch_size;
      const std::uint32_t batch_row = row_local % batch_size;
      live = head_in_group < kGqa;
      q_row = q + (static_cast<std::size_t>(batch_row) * kAttnWidth) +
              (static_cast<std::size_t>((kv_head * kGqa) + head_in_group) *
               kHeadDim);
    } else {
      const std::uint32_t local_query = query_start + row_local;
      live = local_query < batch_size;
      q_row = q + (static_cast<std::size_t>(local_query) * kAttnWidth) +
              (static_cast<std::size_t>(row_block_head(s_rb)) * kHeadDim);
    }
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * kQScale16);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * kQScale16);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * kQScale16);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * kQScale16);
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block, so both
  // halves of the head dimension stay evenly loaded. At head_dim 128
  // each wave owns one dim tile (`wave`).
  v8f o_acc[kRowBlocks][kDimTilesPerWave] = {};
  // Each softmax row keeps the same four owner lanes across the key sweep.
  // Only the final statistics and each tile's rescale factor cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end =
      start_pos + static_cast<std::uint32_t>(batch_size);
  // Folded rows all sit at the final batch positions, so the sweep ends at
  // the real context edge rather than the row tile's positional extent.
  // a nonzero key_limit caps the sweep for one split of a folded
  // verify attention (the split's merge recombines the partials).
  std::uint32_t max_visible =
      kFoldedGqa ? context_end
                : min(context_end, start_pos + query_start + kQueryRows);
  if (key_limit != 0) {
    max_visible = min(max_visible, key_limit);
  }

  // One key per lane for V, a 16-dim slice per thread. This costs a strided
  // global read but makes the transpose's LDS writes conflict-free, which is
  // worth 1.8x; a coalesced remapping was measured and is slower at depth.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  constexpr std::size_t kv_stride = kHeadMajor ? kHeadDim : kKvWidth;
  // A persistent packed workspace keeps one fixed per-head row capacity
  // across the chunks of a prompt; the transient scratch packs stride by the
  // live context, which is what a zero capacity selects.
  if constexpr (!kHeadMajor) {
    (void)packed_capacity;
  }
  const std::size_t head_rows =
      kHeadMajor ? (packed_capacity != 0
                        ? static_cast<std::size_t>(packed_capacity)
                        : static_cast<std::size_t>(context_end))
                 : std::size_t{1};
  const std::size_t head_offset =
      static_cast<std::size_t>(kv_head) * kHeadDim * head_rows;
  const auto* v_base = v_cache_f16 + head_offset + v_slice;
  const auto* k_base = k_cache_f16 + head_offset;
  // The int8 value plane shares the f16 plane's element offsets, so the head
  // base carries over; the scale plane holds one value per 32 elements and
  // the head offset is a multiple of 32. Sub-offsets (v_slice, d8) stay in
  // the element argument so the block-boundary lookup stays exact.
  const std::int8_t* v_q8_base = v_cache_q8 + head_offset;
  const std::int8_t* k_q8_base = k_cache_q8 + head_offset;
  const __half* v_sc_base = v_scale + head_offset / kQwenQ8BlockSize;
  const __half* k_sc_base = k_scale + head_offset / kQwenQ8BlockSize;

  using ValueFragment = std::conditional_t<kHeadMajor, v16h, uint4>;
  constexpr std::uint32_t kValueFragments = kHeadMajor ? 2 : kVRegs;
  const auto load_v = [&](std::uint32_t key_start, ValueFragment* dst) {
    if constexpr (kHeadMajor) {
      // Each wave consumes two dimension tiles. The temporary value layout
      // supplies their WMMA fragments directly, avoiding a repeated LDS
      // transpose and barrier for every 16-key tile.
      const std::size_t padded =
          (packed_capacity != 0
               ? (static_cast<std::size_t>(packed_capacity) + 15u)
               : (static_cast<std::size_t>(context_end) + 15u)) &
          ~std::size_t{15};
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
        const std::uint32_t dim = (wave + t * 8u) * 16u + sub;
        dst[t] = LoadFrag(
            v_cache_f16 +
            static_cast<std::size_t>(kv_head) * padded * kHeadDim +
            static_cast<std::size_t>(key_start / 16u) * kHeadDim * 16u +
            dim * 16u);
      }
    } else {
      const std::uint32_t key_position = key_start + v_key;
      const auto* src =
          v_base + (static_cast<std::size_t>(key_position) * kv_stride);
      const bool live = key_position < context_end;
      // The windowed instantiations never run with int8 planes: fold the
      // q8 arm out at compile time so it costs no registers or scratch.
      const bool use_q8 = !kWindowed && q8;
#pragma unroll
      for (std::uint32_t j = 0; j < kVRegs; ++j) {
        if (use_q8) {
          if constexpr (!kWindowed) {
            // The packed (head-major) instantiation never runs with int8
            // planes: the launcher skips the packed path when they are given.
            dst[j] =
                live
                    ? QwenLoadQ8AsHalf8(
                          v_q8_base, v_sc_base,
                          static_cast<std::size_t>(v_slice) +
                              static_cast<std::size_t>(key_position) * kv_stride +
                              (j * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
          }
        } else {
          dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                        : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes (256 with int8
  // planes, dequantized to the same fp16 fragments on load).
  const auto load_k = [&](std::uint32_t key_start, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = key_start + (idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      const bool live = key_position < context_end;
      // Windowed instantiations never see int8 planes: compile the arm out.
      const bool use_q8 = !kWindowed && q8;
      if (use_q8) {
        if constexpr (!kWindowed) {
          dst[n] =
              live ? QwenLoadQ8AsHalf8(
                         k_q8_base, k_sc_base,
                         static_cast<std::size_t>(key_position) * kv_stride + d8)
                   : make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        dst[n] =
            live
                ? *reinterpret_cast<const uint4*>(
                      k_base +
                      (static_cast<std::size_t>(key_position) * kv_stride) + d8)
                : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  uint4 k_cur[kKRegs];
  ValueFragment v_cur[kValueFragments];
  uint4 k_pre[kKRegs] = {};
  ValueFragment v_pre[kValueFragments] = {};
  // A windowed block starts its sweep at its earliest row's window
  // begin, aligned down to a 16-key tile (aligning up would drop keys).
  // Rows whose own window starts later re-apply the bound per row below.
  std::uint32_t loop_begin = key_begin;
  if constexpr (kFoldedGqa) {
    // One launch, splits in grid.x: each block sweeps one contiguous key
    // range and the merge kernel recombines the partials.
    // A fixed chunk puts every key in the same block whatever rows share the call.
    if (splits > 1 || fixed_chunk != 0) {
      const std::uint32_t chunk =
          fixed_chunk != 0 ? fixed_chunk : (context_end + splits - 1u) / splits;
      loop_begin = blockIdx.x * chunk;
      max_visible = min(max_visible, loop_begin + chunk);
    }
  }
  if constexpr (kWindowed) {
    const std::uint32_t rows_begin = start_pos + query_start;
    std::uint32_t wbegin = (window == 0 || rows_begin + 1 <= window)
                               ? 0
                               : rows_begin + 1 - window;
    wbegin &= ~15u;
    loop_begin = loop_begin > wbegin ? loop_begin : wbegin;
  } else {
    (void)window;
  }
  // Interior-tile bounds for the window path. Max over rows of window
  // begin (last live row, begin is monotonic) and min over rows of position
  // (first row). A 16-key tile with key_start >= max_begin and
  // key_start+15 <= min_pos is seen by every live row, so it runs without
  // window/causal/tail evaluation. Same visit order, same accumulation.
  const bool do_interior = kWindowed && win_interior;
  std::uint32_t interior_max_begin = 0xFFFFFFFFu;
  std::uint32_t interior_min_pos = 0u;
  if (do_interior) {
    const std::uint32_t live_rows =
        (query_start < batch_size)
            ? (query_start + kQueryRows <= batch_size
                   ? kQueryRows
                   : static_cast<std::uint32_t>(batch_size - query_start))
            : 0u;
    if (live_rows != 0u) {
      const std::uint32_t first_p = start_pos + query_start;
      const std::uint32_t last_p = first_p + live_rows - 1u;
      interior_min_pos = first_p;
      interior_max_begin =
          (window == 0 || last_p + 1u <= window) ? 0u : last_p + 1u - window;
    }
  }
  load_k(loop_begin, k_cur);
  load_v(loop_begin, v_cur);

  for (std::uint32_t key_start = loop_begin; key_start < max_visible;
       key_start += kKeys) {
    // Interior tile test, uniform across the block for this visit.
    const bool interior_tile =
        do_interior && (key_start >= interior_max_begin) &&
        (key_start + 15u <= interior_min_pos);
    // --- stage K from the registers the previous iteration prefetched
    __syncthreads();
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&kv_lds[(key_row * kWmmaKStride) + d8]) =
          k_cur[n];
    }
    __syncthreads();

    // --- prefetch the next key tile. Everything below covers its latency.
    const std::uint32_t next_start = key_start + kKeys;
    if (next_start < max_visible) {
      load_k(next_start, k_pre);
      if constexpr (!kHeadMajor)
        load_v(next_start, v_pre);
    }

    // --- S = Q K^T ---
    {
      v8f s_acc = {};
      // 8-tile (4-head) keeps the two-half summation order bit-identical
      // to the 4-tile path (dims 0..63 then 64..127, then sum), not one
      // 8-long chain, so the S bytes match the 2-head path exactly.
      if constexpr (kSTiles == 8) {
        v8f s0 = {};
        v8f s1 = {};
#pragma unroll
        for (std::uint32_t ks = 0; ks < 4; ++ks) {
          const std::uint32_t d0 = ks * 16;
          const v16h k_frag =
              LoadFrag(&kv_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
          s0 = Wmma(q_frag[ks], k_frag, s0);
        }
#pragma unroll
        for (std::uint32_t ks = 4; ks < 8; ++ks) {
          const std::uint32_t d0 = ks * 16;
          const v16h k_frag =
              LoadFrag(&kv_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
          s1 = Wmma(q_frag[ks], k_frag, s1);
        }
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          s_acc[i] = s0[i] + s1[i];
        }
      } else {
#pragma unroll
        for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
          const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
          const v16h k_frag =
              LoadFrag(&kv_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
          s_acc = Wmma(q_frag[ks], k_frag, s_acc);
        }
      }
      // Each half writes its own slot, so the reader sums them instead of a
      // read-modify-write that would need a barrier between the halves.
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        // The fp32 half of the 1/sqrt(head_dim) pair. Discarded at 256.
        float s = s_acc[i];
        if constexpr (kScoreScale != 1.0F) {
          s *= kScoreScale;
        }
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s;
      }
    }
    __syncthreads();

    // --- online softmax: kSoftmaxLanes threads per query row ---
    {
      const std::uint32_t rg = tid / kSoftmaxLanes;
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      [[maybe_unused]] const std::uint32_t local_query =
          query_start + row_block_offset(rb) + row;
      [[maybe_unused]] const std::uint32_t absolute_query =
          start_pos + local_query;
      float part_max = -INFINITY;
      float vals[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_position = key_start + col;
        // The window lower bound is per row (pos = start+row); the
        // block sweep above starts at the earliest row's begin.
        // Interior tiles skip the per-row window evaluation (uniform
        // true for every live row); same S WMMA, same softmax code/order.
        [[maybe_unused]] bool window_ok = true;
        if constexpr (kWindowed) {
          if (!interior_tile) {
            const std::uint32_t row_begin =
                (window == 0 || absolute_query + 1 <= window)
                    ? 0u
                    : absolute_query + 1u - window;
            window_ok = key_position >= row_begin;
          }
        }
        // folded GQA: row = (head * batch) + batch row, so the
        // causal bound is per decomposed row; padding rows past the group
        // are dead.
        const bool valid = [&] {
          if constexpr (kFoldedGqa) {
            const std::uint32_t row_local = row_block_offset(rb) + row;
            return (row_local / batch_size) < kGqa &&
                   key_position <= start_pos + (row_local % batch_size) &&
                   key_position < max_visible;
          } else {
            if (interior_tile) {
              return local_query < batch_size &&
                     key_position < context_end;
            }
            return local_query < batch_size &&
                   key_position <= absolute_query &&
                   key_position < context_end && window_ok;
          }
        }();
        const std::uint32_t tile = ((col / 16) * kRowBlocks) + rb;
        // 8-tile (4-head) windows keep the whole head dim in one half
        // (s_kh is 0 for every wave), so there is no second half to sum.
        float s_sum = s_lds[0][tile][row][col % 16];
        if constexpr (kSTiles == 4) {
          s_sum += s_lds[1][tile][row][col % 16];
        }
        vals[m] = valid ? s_sum : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, __shfl_xor(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p_lds[rg][(seg * kPerLane) + m] = static_cast<__half>(w);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += __shfl_xor(part_sum, off);
      }
      running_max = next_max;
      running_sum = (running_sum * prior_scale) + part_sum;
      if (seg == 0)
        row_scale[rg] = prior_scale;
    }
    __syncthreads();

    // The unpacked path shares each scale across both dimension tiles. Packed
    // V instead rescales immediately before PV, shortening register lifetimes
    // enough to retain six waves per SIMD with the causal-tail correction.
    if constexpr (!kHeadMajor) {
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
        float scale[8];
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
        }
#pragma unroll
        for (std::uint32_t t = 0; t < kDimTilesPerWave; ++t) {
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            o_acc[rb][t][i] *= scale[i];
          }
        }
      }
    }

    // --- stage V transposed. No barrier is needed here: the barrier after the
    // softmax already separates every read of K in the S phase from these
    // writes to the same buffer.
    //
    // Lane L owns key L % kKeys and each thread a dim slice, so consecutive
    // lanes write consecutive *columns* of V^T: two 16-bit writes share a dword
    // and the wave covers 16 banks. The mapping the coalesced global read would
    // prefer -- each lane taking 8 contiguous dims of one key -- puts all 32
    // lanes on rows kVtStride halves apart, which is one bank, and costs a
    // 32-way conflict on every write.
    if constexpr (!kHeadMajor) {
#pragma unroll
      for (std::uint32_t j = 0; j < kVRegs; ++j) {
        const auto* packed = reinterpret_cast<const __half*>(&v_cur[j]);
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          kv_lds[((v_slice + (j * 8) + i) * kVtStride) + v_key] = packed[i];
        }
      }
      __syncthreads();
    }

    // --- O += P V ---
    // Packed V is in registers: visit each row block's two dimension tiles
    // together, sharing its scales. Unpacked V comes from LDS: visit dimension
    // tiles first so the compiler can share their fragments across row blocks.
    // The order is compile-time constant and both paths keep the same
    // arithmetic.
#pragma unroll
    for (std::uint32_t outer = 0;
         outer < (kHeadMajor ? kRowBlocks : kDimTilesPerWave); ++outer) {
      float scale[8];
      if constexpr (kHeadMajor) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i)
          scale[i] = row_scale[outer * 16 + 2 * i + half_id];
      }
#pragma unroll
      for (std::uint32_t inner = 0;
           inner < (kHeadMajor ? kDimTilesPerWave : kRowBlocks); ++inner) {
        const std::uint32_t rb = kHeadMajor ? outer : inner;
        const std::uint32_t t = kHeadMajor ? inner : outer;
        const std::uint32_t dim_tile = wave + t * 8;
        v16h v_frag[kKeyBlocks];
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          if constexpr (kHeadMajor)
            v_frag[kb] = v_cur[t];
          else
            v_frag[kb] =
                LoadFrag(&kv_lds[(dim_tile * 16 + sub) * kVtStride + kb * 16]);
        }
        if constexpr (kHeadMajor) {
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i)
            o_acc[rb][t][i] *= scale[i];
        }
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
          v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t]);
          const auto first_key = key_start + kb * 16;
          // Like Flash-Next, sum a query's final partial tile over visible
          // keys only. WMMA can round differently when a zero probability
          // multiplies a populated future value instead of chunk padding.
          // Complete tiles keep the matrix-core path and its original order.
          // The window's left edge is the same kind of edge as the
          // causal right edge. A tile straddling some row's window begin, or
          // lying fully before it, is recomputed over visible keys only.
          // Interior tiles skip edge evaluation entirely (need_* are
          // false there); same visit order, so accumulation order unchanged.
          if (interior_tile) {
            o_acc[rb][t] = next;
          } else {
          const bool need_right =
              first_key + 15 > start_pos + query_start;
          bool need_left = false;
          if constexpr (kWindowed) {
            const std::uint32_t sub_first =
                start_pos + query_start + row_block_offset(rb);
            const std::uint32_t begin_first =
                (window == 0 || sub_first + 1 <= window)
                    ? 0u
                    : sub_first + 1u - window;
            const std::uint32_t begin_last =
                (window == 0 || sub_first + 16 <= window)
                    ? 0u
                    : sub_first + 16u - window;
            need_left = (begin_last > first_key &&
                         begin_first < first_key + 16) ||
                        (begin_first > first_key + 15);
          }
          // FASTEDGE skips the straddling-tile ordered-fmaf recompute
          // (the P=0 masking above and the zeroed K/V past the context
          // stay); default keeps today's path exactly.
          if ((need_right || need_left) && !skip_tail) {
            v8f tail = o_acc[rb][t];
            // Keep the position difference uniform across the wave; only the
            // even/odd row owner varies between its two half-waves.
            [[maybe_unused]] const int relative_key =
                static_cast<int>(first_key) -
                static_cast<int>(start_pos + query_start +
                                 row_block_offset(rb));
            // folded GQA: each row's position comes from its
            // decomposed batch row, not from its tile offset.
            [[maybe_unused]] const auto folded_relative = [&](std::uint32_t i) {
              const int row_local = static_cast<int>(row_block_offset(rb)) +
                                    static_cast<int>(2 * i) +
                                    static_cast<int>(half_id);
              const int row_pos = static_cast<int>(start_pos) +
                                  (row_local % static_cast<int>(batch_size));
              return static_cast<int>(first_key) - row_pos;
            };
#pragma unroll
            for (std::uint32_t key = 0; key < 16; ++key) {
              const float value = static_cast<float>(v_frag[kb][key]);
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                bool take;
                if constexpr (kFoldedGqa) {
                  const int rel = folded_relative(i);
                  take = (rel + 15 > 0) && (static_cast<int>(key) <= -rel);
                } else {
                  take = static_cast<int>(half_id) <
                             relative_key + 15 - static_cast<int>(2 * i) &&
                         static_cast<int>(half_id) >=
                             relative_key + static_cast<int>(key) -
                                 static_cast<int>(2 * i);
                }
                if constexpr (kWindowed) {
                  // This row's own window begin, in absolute positions.
                  // A key is taken iff it is visible on BOTH sides. Note the
                  // first conjunct above is the row-level right gate (row
                  // masks a key at the right), not a key condition: a row
                  // with left-only masking is all-false there, so the
                  // windowed take re-tests only key <= abs plus the window.
                  const int abs_q =
                      static_cast<int>(start_pos + query_start +
                                       row_block_offset(rb)) +
                      static_cast<int>(2 * i) + static_cast<int>(half_id);
                  const int row_begin =
                      (abs_q + 1 <= static_cast<int>(window))
                          ? 0
                          : abs_q + 1 - static_cast<int>(window);
                  take = static_cast<int>(half_id) >= relative_key +
                                                             static_cast<int>(key) -
                                                             static_cast<int>(2 * i) &&
                         static_cast<int>(first_key + key) >= row_begin;
                }
                if (take) {
                  tail[i] =
                      fmaf(__half2float(
                               p_lds[rb * 16 + 2 * i + half_id][kb * 16 + key]),
                           value, tail[i]);
                }
              }
            }
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
              bool use_tail;
              if constexpr (kFoldedGqa) {
                use_tail = folded_relative(i) + 15 > 0;
              } else {
                use_tail = static_cast<int>(half_id) <
                           relative_key + 15 - static_cast<int>(2 * i);
              }
              if constexpr (kWindowed) {
                const int abs_q =
                    static_cast<int>(start_pos + query_start +
                                     row_block_offset(rb)) +
                    static_cast<int>(2 * i) + static_cast<int>(half_id);
                const int row_begin =
                    (abs_q + 1 <= static_cast<int>(window))
                        ? 0
                        : abs_q + 1 - static_cast<int>(window);
                use_tail =
                    use_tail || (row_begin > static_cast<int>(first_key));
              }
              if (use_tail) {
                next[i] = tail[i];
              }
            }
          }
          o_acc[rb][t] = next;
          }  // end non-interior edge path
        }
      }
    }

#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      k_cur[n] = k_pre[n];
    }
    if constexpr (kHeadMajor) {
      // Packed V is already in WMMA order. Load it after the current PV work;
      // the next QK/softmax hides its latency without retaining a second set
      // of fragments across the causal-tail calculation.
      if (next_start < max_visible)
        load_v(next_start, v_cur);
    } else {
#pragma unroll
      for (std::uint32_t n = 0; n < kValueFragments; ++n)
        v_cur[n] = v_pre[n];
    }
  }
  if (tid % kSoftmaxLanes == 0) {
    row_max[tid / kSoftmaxLanes] = running_max;
    row_sum[tid / kSoftmaxLanes] = running_sum;
  }
  __syncthreads();

  // --- epilogue ---
  // a split block writes its partial to this launch's slice.
  float* out_split =
      (kFoldedGqa && splits > 1)
          ? out_context + (static_cast<std::size_t>(blockIdx.x) * batch_size *
                           kAttnWidth)
          : out_context;
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
    [[maybe_unused]] const std::uint32_t query_head = row_block_head(rb);
    const std::uint32_t row_offset = row_block_offset(rb);
#pragma unroll
    for (std::uint32_t t = 0; t < kDimTilesPerWave; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        std::size_t offset;
        if constexpr (kFoldedGqa) {
          const std::uint32_t row_local = row_offset + row;
          const std::uint32_t head_in_group = row_local / batch_size;
          if (head_in_group >= kGqa) {
            continue;
          }
          const std::uint32_t batch_row = row_local % batch_size;
          offset = (static_cast<std::size_t>(batch_row) * kAttnWidth) +
                   (static_cast<std::size_t>((kv_head * kGqa) +
                                            head_in_group) *
                    kHeadDim) +
                   (dim_tile * 16) + sub;
          const float denominator =
              row_sum[(rb * 16) + row] +
              ((sinks != nullptr && isfinite(row_max[(rb * 16) + row]))
                   ? __expf(sinks[(kv_head * kGqa) + head_in_group] -
                            row_max[(rb * 16) + row])
                   : 0.0F);
          float value =
              (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
          if (gate != nullptr && lse_out == nullptr) {
            value *= 1.0F / (1.0F + __expf(-gate[offset]));
          }
          out_split[offset] = value;
        } else {
          const std::uint32_t local_query = query_start + row_offset + row;
          if (local_query >= batch_size) {
            continue;
          }
          const float denominator =
              row_sum[(rb * 16) + row] +
              ((sinks != nullptr && isfinite(row_max[(rb * 16) + row]))
                   ? __expf(sinks[query_head] - row_max[(rb * 16) + row])
                   : 0.0F);
          offset = (static_cast<std::size_t>(local_query) * kAttnWidth) +
                   (static_cast<std::size_t>(query_head) * kHeadDim) +
                   (dim_tile * 16) + sub;
          float value =
              (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
          if (gate != nullptr && lse_out == nullptr) {
            value *= 1.0F / (1.0F + __expf(-gate[offset]));
          }
          out_context[offset] = value;
        }
      }
    }
  }
  if (lse_out != nullptr && wave == 0) {
    for (std::uint32_t rg = lane; rg < kRows; rg += 32) {
      const std::uint32_t rb = rg / 16;
      if constexpr (kFoldedGqa) {
        // folded rows decompose as head/batch; the split merge
        // recombines these partial log-sum-exp values per (head, batch).
        const std::uint32_t row_local =
            row_block_offset(rb) + (rg % 16);
        const std::uint32_t head_in_group = row_local / batch_size;
        if (head_in_group >= kGqa) {
          continue;
        }
        const std::uint32_t batch_row = row_local % batch_size;
        const float denominator = row_sum[rg];
        const std::size_t lse_row =
            (static_cast<std::size_t>((kv_head * kGqa) + head_in_group) *
             batch_size) +
            batch_row;
        lse_out[lse_row * splits + blockIdx.x] =
            (denominator > 0.0F) ? (row_max[rg] + logf(denominator))
                                 : -INFINITY;
      } else {
        const std::uint32_t local_query =
            query_start + row_block_offset(rb) + (rg % 16);
        if (local_query >= batch_size) {
          continue;
        }
        const float denominator = row_sum[rg];
        lse_out[(static_cast<std::size_t>(row_block_head(rb)) * batch_size) +
                local_query] =
            (denominator > 0.0F) ? (row_max[rg] + logf(denominator)) : -INFINITY;
      }
    }
  }
}

// merge kernel for the split folded verify attention. Every
// split wrote a normalized [batch][head][dim] partial plus its partial
// log-sum-exp per (head, batch row); this combines them with the standard
// max-shifted split-softmax weights. One thread per (batch, head, dim).
__global__ void WmmaFoldedAttentionMerge(
    const float* __restrict__ lse, const float* __restrict__ partials,
    float* __restrict__ out, std::uint32_t splits,
    std::size_t partial_stride, std::uint32_t batch, std::uint32_t heads,
    std::uint32_t head_dim, std::size_t attn_width) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * heads * head_dim;
  for (std::size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x; idx < total;
       idx += (gridDim.x * blockDim.x)) {
    const std::uint32_t dim = static_cast<std::uint32_t>(idx % head_dim);
    const std::uint32_t head = static_cast<std::uint32_t>(
        (idx / head_dim) % heads);
    const std::uint32_t row = static_cast<std::uint32_t>(
        idx / (static_cast<std::size_t>(heads) * head_dim));
    const std::size_t lse_base =
        (head * static_cast<std::size_t>(batch)) + row;
    float best = -INFINITY;
    for (std::uint32_t s = 0; s < splits; ++s) {
      best = fmaxf(best, lse[(lse_base * splits) + s]);
    }
    const std::size_t out_base = (row * attn_width) +
                                  (head * head_dim) + dim;
    if (!isfinite(best)) {
      out[out_base] = 0.0F;
      continue;
    }
    float denom = 0.0F;
    for (std::uint32_t s = 0; s < splits; ++s) {
      denom += __expf(lse[(lse_base * splits) + s] - best);
    }
    float value = 0.0F;
    for (std::uint32_t s = 0; s < splits; ++s) {
      const float weight = __expf(lse[(lse_base * splits) + s] - best);
      if (weight > 0.0F) {
        value += partials[(s * partial_stride) + out_base] * weight;
      }
    }
    out[out_base] = (denom > 0.0F) ? (value / denom) : 0.0F;
  }
}

// FFN scratch is idle during attention. Keep K head-major and transpose each
// 16-key V tile into the layout consumed by WMMA. Persistent KV is unchanged.
// KAT-ATTN: templated on head config (default (24,4)); only the KV-head count
// enters the source stride and group bounds below.
// Templated on head dim (default 256); (24,4) and (16,2) fold to the
// same values as before.
// `count` rows are packed from `keys`/`values` (whose base may already sit at
// the first row; `src_offset` skips source rows when it does not) into packed
// rows [dst_begin, dst_begin + count) of a per-head layout with `key_rows` K
// rows and `v_rows` (16-padded) V rows per head. The whole-prefix call of the
// transient scratch passes count = key_rows = length, v_rows = padded(length)
// and zero offsets; a persistent workspace passes its fixed capacity and packs
// only the chunk's own rows. dst_begin must be a multiple of 16.
template<std::uint32_t kHq = kQueryHeads, std::uint32_t kHkv = kKvHeads,
         std::uint32_t kHd = kHeadDim>
__global__ void PackAttentionHeads(const __half* keys, const __half* values,
                                   __half* packed_keys, __half* packed_values,
                                   std::uint32_t count, std::uint32_t key_rows,
                                   std::uint32_t v_rows,
                                   std::uint32_t dst_begin,
                                   std::size_t src_offset) {
  constexpr std::uint32_t kKvHeads = kHkv;
  constexpr std::uint32_t kHeadDim = kHd;
  (void)kHq;
  __shared__ __half tile[16][kHeadDim + 8];
  // Adjacent blocks read adjacent heads of the same source token tile.
  const std::uint32_t head = blockIdx.x, base = blockIdx.y * 16;
  for (std::uint32_t i = threadIdx.x; i < 16 * kHeadDim / 8; i += 256) {
    const std::uint32_t key = i / (kHeadDim / 8);
    const std::uint32_t dim = (i % (kHeadDim / 8)) * 8;
    uint4 value = make_uint4(0, 0, 0, 0);
    if (base + key < count) {
      const auto src =
          src_offset +
          (static_cast<std::size_t>(base + key) * kKvHeads + head) * kHeadDim +
          dim;
      const auto dst = (static_cast<std::size_t>(head) * key_rows + dst_begin +
                        base + key) *
                           kHeadDim +
                       dim;
      *reinterpret_cast<uint4*>(packed_keys + dst) =
          *reinterpret_cast<const uint4*>(keys + src);
      value = *reinterpret_cast<const uint4*>(values + src);
    }
    *reinterpret_cast<uint4*>(&tile[key][dim]) = value;
  }
  __syncthreads();
  const std::size_t padded = v_rows;
  for (std::uint32_t i = threadIdx.x; i < 16 * kHeadDim / 8; i += 256) {
    const std::uint32_t dim = i / 2, key = (i % 2) * 8;
    union {
      uint4 packed;
      __half halves[8];
    } value;
#pragma unroll
    for (std::uint32_t j = 0; j < 8; ++j)
      value.halves[j] = tile[key + j][dim];
    *reinterpret_cast<uint4*>(
        packed_values + static_cast<std::size_t>(head) * padded * kHeadDim +
        static_cast<std::size_t>(dst_begin + base) * kHeadDim + dim * 16 +
        key) =
        value.packed;
  }
}

// The int8 twin of PackAttentionHeads: the same grid, block, tile, index math
// and output layout, with the K and V f16 loads replaced by block-scale
// dequantization of the int8 planes (8 values plus their block scales per
// load). The outputs match the f16 values the direct int8 kernel computes.
template<std::uint32_t kHq = kQueryHeads, std::uint32_t kHkv = kKvHeads,
         std::uint32_t kHd = kHeadDim>
__global__ void PackAttentionHeadsQ8(const std::int8_t* keys_q8,
                                     const __half* key_scales,
                                     const std::int8_t* values_q8,
                                     const __half* value_scales,
                                     __half* packed_keys, __half* packed_values,
                                     std::uint32_t count,
                                     std::uint32_t key_rows,
                                     std::uint32_t v_rows,
                                     std::uint32_t dst_begin,
                                     std::size_t src_offset) {
  constexpr std::uint32_t kKvHeads = kHkv;
  constexpr std::uint32_t kHeadDim = kHd;
  (void)kHq;
  __shared__ __half tile[16][kHeadDim + 8];
  // Adjacent blocks read adjacent heads of the same source token tile.
  const std::uint32_t head = blockIdx.x, base = blockIdx.y * 16;
  for (std::uint32_t i = threadIdx.x; i < 16 * kHeadDim / 8; i += 256) {
    const std::uint32_t key = i / (kHeadDim / 8);
    const std::uint32_t dim = (i % (kHeadDim / 8)) * 8;
    uint4 value = make_uint4(0, 0, 0, 0);
    if (base + key < count) {
      const auto src =
          src_offset +
          (static_cast<std::size_t>(base + key) * kKvHeads + head) * kHeadDim +
          dim;
      const auto dst = (static_cast<std::size_t>(head) * key_rows + dst_begin +
                        base + key) *
                           kHeadDim +
                       dim;
      *reinterpret_cast<uint4*>(packed_keys + dst) =
          QwenLoadQ8AsHalf8(keys_q8, key_scales, src);
      value = QwenLoadQ8AsHalf8(values_q8, value_scales, src);
    }
    *reinterpret_cast<uint4*>(&tile[key][dim]) = value;
  }
  __syncthreads();
  const std::size_t padded = v_rows;
  for (std::uint32_t i = threadIdx.x; i < 16 * kHeadDim / 8; i += 256) {
    const std::uint32_t dim = i / 2, key = (i % 2) * 8;
    union {
      uint4 packed;
      __half halves[8];
    } value;
#pragma unroll
    for (std::uint32_t j = 0; j < 8; ++j)
      value.halves[j] = tile[key + j][dim];
    *reinterpret_cast<uint4*>(
        packed_values + static_cast<std::size_t>(head) * padded * kHeadDim +
        static_cast<std::size_t>(dst_begin + base) * kHeadDim + dim * 16 +
        key) =
        value.packed;
  }
}

// Opt-in SUPERROC_ATTN_FASTEDGE=1 skips the causal-tail / window-edge
// PV recompute in WmmaCausalAttention below (the P=0 masking in the
// softmax and the zeroed K/V past the context stay). Read once; default
// off. Applies to every arm of LaunchQwenWmmaAttention via the impl.
bool AttnFastEdgeOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_ATTN_FASTEDGE");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

// Opt-in SUPERROC_ATTN_WIN_INTERIOR=1 runs interior window tiles without
// window/causal/tail evaluation (same S WMMA, same online-softmax code and
// order, same visit order). Read once; default off (today's code exactly).
bool AttnWinInteriorOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_ATTN_WIN_INTERIOR");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

// Opt-in SUPERROC_ATTN_WIN_HEADS=4 instantiates 4 heads per block on the
// window path only (grid.y halves). Read once; default is today's 2.
bool AttnWinHeads4On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_ATTN_WIN_HEADS");
    return e != nullptr && e[0] == '4' && e[1] == '\0';
  }();
  return on;
}

// KAT-ATTN: the launcher body for one instantiated head config. The grid,
// strides, pack widths and group loop below derive from <kHq, kHkv>; the
// <24,4> instantiation is the production path with identical values.
// kHeadDimT (default 256) and kWindowed (default false) extend the
// body to Glimmer's (32,2,128) windowed and windowless instantiations.
template<std::uint32_t kHq, std::uint32_t kHkv,
         std::uint32_t kHeadDimT = kHeadDim, bool kWindowed = false,
         bool kFoldedGqa = false>
bool LaunchQwenWmmaAttentionImpl(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t batch_size, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, hipStream_t stream,
    float* lse_out, std::uint32_t key_begin, bool skip_kv_write,
    std::span<float> packed_k_workspace, std::span<float> packed_v_workspace,
    std::uint32_t window = 0, const float* sinks = nullptr,
    std::uint32_t key_limit = 0, std::uint32_t splits = 1,
    std::uint32_t fixed_chunk = 0, void* k_cache_i8 = nullptr,
    void* v_cache_i8 = nullptr, void* k_scale_f16 = nullptr,
    void* v_scale_f16 = nullptr, std::uint32_t packed_capacity = 0,
    std::uint32_t* packed_through = nullptr) {
  constexpr std::uint32_t kGqa = kHq / kHkv;
  // Default tile is 32 query rows x 2 heads (kSTiles=4). Llama GQA is 7, which
  // 2 does not divide, so that instantiation uses 1 head x 64 rows instead.
  constexpr std::uint32_t kHeadsPerBlock =
      (!kFoldedGqa && kGqa % kWmmaHeads == 0) ? kWmmaHeads : 1u;
  constexpr std::uint32_t kQueryRowsT =
      (kHeadsPerBlock == kWmmaHeads) ? kWmmaQueryRows : 64u;
  constexpr std::uint32_t kKvWidth = kHkv * kHeadDimT;
  constexpr std::uint32_t kKvHeads = kHkv;
  static_assert(kHq % kHkv == 0, "GQA must be integral");
  static_assert(kGqa % kHeadsPerBlock == 0, "kHeadsPerBlock must divide GQA");
  static_assert(!kFoldedGqa || (kHeadsPerBlock == 1 && kQueryRowsT == 64),
                "folded GQA needs the one-head 64-row tile");
  static_assert(!kFoldedGqa || !kWindowed, "folded GQA is full attention");
  const bool q8 = (k_cache_i8 != nullptr);
  if (q8 && (v_cache_i8 == nullptr || k_scale_f16 == nullptr ||
             v_scale_f16 == nullptr)) {
    throw std::logic_error(
        "kv8: WMMA attention needs all four int8 planes (K/V values/scales)");
  }
  if (q8 && (k_cache != nullptr || k_cache_f16 != nullptr)) {
    throw std::logic_error(
        "kv8: WMMA attention saw f32/f16 planes next to int8 planes");
  }
  const detail::AttentionSupportParams support_params{
      .batch_size = batch_size,
      .start_pos = start_pos,
      .max_context = max_context,
      .num_heads = num_heads,
      .num_kv_heads = num_kv_heads,
      .head_dim = head_dim,
      .has_k_cache_f16 = k_cache_f16 != nullptr,
      .has_v_cache_f16 = v_cache_f16 != nullptr,
      .has_k_cache_q8 = k_cache_i8 != nullptr,
      .has_v_cache_q8 = v_cache_i8 != nullptr,
  };
  if (!detail::IsWmmaAttentionSupportedFor<kHq, kHkv, kHeadDimT>(
          support_params)) {
    return false;
  }
  if (q8 && !skip_kv_write) {
    // The tiled pack and prefix sync write f16 only; under int8 planes the
    // fused writer has already stored this chunk, so reaching this point
    // without skip means the caller misrouted. Fail closed instead of
    // writing one representation and reading the other.
    return false;
  }
  if constexpr (kWindowed) {
    // The split contract needs one key_begin shared by both halves; a
    // per-row window would need per-row partition bounds. Glimmer prefill
    // never uses the split path.
    if (lse_out != nullptr) {
      return false;
    }
  }

  constexpr std::size_t block_size = 256;
  const std::size_t layer_cache_offset =
      static_cast<std::size_t>(layer_idx) * max_context * kKvWidth;
  auto* layer_k = static_cast<__half*>(k_cache_f16) + layer_cache_offset;
  auto* layer_v = static_cast<__half*>(v_cache_f16) + layer_cache_offset;
  // The int8 value plane shares the f16 element offsets; the scale plane is
  // indexed by element offset / 32.
  auto* layer_k8 = q8 ? static_cast<std::int8_t*>(k_cache_i8) + layer_cache_offset
                      : nullptr;
  auto* layer_v8 = q8 ? static_cast<std::int8_t*>(v_cache_i8) + layer_cache_offset
                      : nullptr;
  auto* layer_ksc =
      q8 ? static_cast<__half*>(k_scale_f16) + layer_cache_offset / kQwenQ8BlockSize
         : nullptr;
  auto* layer_vsc =
      q8 ? static_cast<__half*>(v_scale_f16) + layer_cache_offset / kQwenQ8BlockSize
         : nullptr;

  if (!skip_kv_write) {
    if (start_pos > 0 && k_cache != nullptr && v_cache != nullptr) {
      const dim3 sync_grid(
          static_cast<unsigned int>((kKvWidth + block_size - 1) / block_size),
          static_cast<unsigned int>(start_pos));
      SyncTiledAttentionKvPrefixKernel<<<sync_grid, block_size, 0, stream>>>(
          k_cache, v_cache, static_cast<__half*>(k_cache_f16),
          static_cast<__half*>(v_cache_f16), layer_idx, start_pos, max_context,
          num_kv_heads, head_dim);
      if (::superroc::hip_check::LaunchFailed()) return false;
    }
    const dim3 pack_grid(
        static_cast<unsigned int>((kKvWidth + block_size - 1) / block_size),
        static_cast<unsigned int>(batch_size));
    PackTiledAttentionKvKernel<kHq, kHkv, kHeadDimT>
        <<<pack_grid, block_size, 0, stream>>>(
            k, v, static_cast<__half*>(k_cache_f16),
            static_cast<__half*>(v_cache_f16), k_cache, v_cache, layer_idx,
            start_pos, batch_size, max_context);
    if (::superroc::hip_check::LaunchFailed()) return false;
  }

  const dim3 grid(
      kFoldedGqa ? (splits > 1 ? splits : 1u)
                 : static_cast<unsigned int>(
                       (batch_size + kQueryRowsT - 1) / kQueryRowsT),
      kFoldedGqa ? kKvHeads : kKvHeads * (kGqa / kHeadsPerBlock));
  const auto length = start_pos + static_cast<std::uint32_t>(batch_size);
  const std::size_t key_head_bytes =
      static_cast<std::size_t>(length) * kHeadDimT * sizeof(__half);
  const std::size_t value_head_bytes =
      ((static_cast<std::size_t>(length) + 15u) & ~std::size_t{15}) *
      kHeadDimT * sizeof(__half);
  const auto heads_per_group = static_cast<std::uint32_t>(std::min(
      {std::size_t{kKvHeads}, packed_k_workspace.size_bytes() / key_head_bytes,
       packed_v_workspace.size_bytes() / value_head_bytes}));
  // Heads the same workspaces hold at the persistent capacity (zero when no
  // capacity is given; the divisions below stay guarded against zero).
  const std::size_t cap_key_head_bytes =
      static_cast<std::size_t>(packed_capacity) * kHeadDimT * sizeof(__half);
  const std::size_t cap_value_head_bytes =
      ((static_cast<std::size_t>(packed_capacity) + 15u) & ~std::size_t{15}) *
      kHeadDimT * sizeof(__half);
  const auto capacity_heads =
      static_cast<std::uint32_t>(std::min(
          {std::size_t{kKvHeads},
           cap_key_head_bytes == 0
               ? std::size_t{0}
               : packed_k_workspace.size_bytes() / cap_key_head_bytes,
           cap_value_head_bytes == 0
               ? std::size_t{0}
               : packed_v_workspace.size_bytes() / cap_value_head_bytes}));
  // Copying the prefix pays off only for large chunks. Small prefill tails
  // and speculative commit replays retain the canonical cache directly.
  // Reuse the same workspace for bounded groups at depths where all four
  // heads no longer fit; every head keeps its original key order.
  // the packed multi-head path keeps its own instantiation and
  // is dead code for the folded tile (small batches never reach it).
  const bool fast_edge = AttnFastEdgeOn();  // every arm via this impl
  const bool win_interior = AttnWinInteriorOn();  // interior fast path
  // 4 heads per block on the window path only (grid.y halves). The
  // launch has a heads-per-block template parameter (kWmmaHeadsT via
  // kHeadsPerBlock), so instantiate 4 here; default stays 2.
  if constexpr (kWindowed && !kFoldedGqa) {
    if (AttnWinHeads4On() && (kGqa % 4u) == 0u) {
      constexpr std::uint32_t kHeads4 = 4u;
      const dim3 grid4(
          static_cast<unsigned int>((batch_size + kQueryRowsT - 1) / kQueryRowsT),
          kKvHeads * (kGqa / kHeads4));
      if constexpr (!kFoldedGqa) {
        if (batch_size >= 256 && heads_per_group != 0 && key_begin < length &&
            key_begin % kWmmaKeys == 0) {
          auto* packed_k =
              reinterpret_cast<__half*>(packed_k_workspace.data());
          auto* packed_v =
              reinterpret_cast<__half*>(packed_v_workspace.data());
          for (std::uint32_t first = 0; first < kKvHeads;
               first += heads_per_group) {
            const auto heads = std::min(heads_per_group, kKvHeads - first);
            const std::size_t query_offset =
                static_cast<std::size_t>(first) * kGqa * kHeadDimT;
            PackAttentionHeads<kHq, kHkv, kHeadDimT>
                <<<dim3(heads, (length + 15u) / 16u), block_size, 0, stream>>>(
                    layer_k + first * kHeadDimT, layer_v + first * kHeadDimT,
                    packed_k, packed_v, length, length,
                    (length + 15u) & ~std::uint32_t{15}, 0,
                    std::size_t{0});
            if (::superroc::hip_check::LaunchFailed()) return false;
            const dim3 group_grid4(grid4.x, heads * (kGqa / kHeads4));
            // The query, gate, output and lse pointers above advance to this
            // group's heads; the sinks index heads from zero inside the
            // launch, so the sink pointer advances the same way.
            WmmaCausalAttention<kQueryRowsT, kWmmaKeys, true, kHq, kHkv,
                                kHeadDimT, true, kHeads4>
                <<<group_grid4, block_size, 0, stream>>>(
                    q + query_offset, gate ? gate + query_offset : nullptr,
                    packed_k, packed_v, out_context + query_offset, start_pos,
                    batch_size,
                    lse_out ? lse_out + first * kGqa * batch_size : nullptr,
                    key_begin, window,
                    sinks ? sinks + first * kGqa : nullptr, key_limit, splits,
                    fixed_chunk, fast_edge, win_interior);
            if (::superroc::hip_check::LaunchFailed()) return false;
          }
          return true;
        }
      }
      WmmaCausalAttention<kQueryRowsT, kWmmaKeys, false, kHq, kHkv, kHeadDimT,
                          true, kHeads4>
          <<<grid4, block_size, 0, stream>>>(
              q, gate, layer_k, layer_v, out_context, start_pos, batch_size,
              lse_out, key_begin, window, sinks, key_limit, splits, fixed_chunk,
              fast_edge, win_interior);
      if (::superroc::hip_check::LaunchFailed()) return false;
      return true;
    }
  }
  if constexpr (!kFoldedGqa) {
    // Persistent packed workspace: the per-head row capacity is fixed across
    // the chunks of one prompt, so a chunk packs only its own rows and keeps
    // the prefix that earlier chunks packed (their cache rows are immutable).
    // *packed_through names the valid prefix rows; on any mismatch (first
    // chunk, new prompt, restore) the whole prefix is packed once -- exactly
    // the transient scratch's per-call work. Capacity 0 keeps today's
    // whole-prefix pack every call.
    const bool persistent =
        packed_capacity != 0 && packed_through != nullptr &&
        static_cast<std::size_t>(length) <=
            static_cast<std::size_t>(packed_capacity) &&
        capacity_heads == kKvHeads;
    if (batch_size >= 256 && key_begin < length &&
        key_begin % kWmmaKeys == 0 && (persistent || heads_per_group != 0)) {
    const std::uint32_t group_heads =
        persistent ? kKvHeads : heads_per_group;
    const std::uint32_t key_rows = persistent ? packed_capacity : length;
    const std::uint32_t v_rows =
        persistent ? ((packed_capacity + 15u) & ~std::uint32_t{15})
                   : ((length + 15u) & ~std::uint32_t{15});
    // Incremental: rows [0, start_pos) are already packed, so this chunk
    // packs only its own rows at their absolute positions. The 16-row pack
    // tile needs a 16-aligned start_pos.
    const bool incremental =
        persistent && *packed_through == start_pos && (start_pos % 16u) == 0;
    const std::uint32_t count =
        incremental ? static_cast<std::uint32_t>(batch_size) : length;
    const std::uint32_t dst_begin = incremental ? start_pos : 0;
    const std::size_t src_offset =
        incremental ? static_cast<std::size_t>(start_pos) * kKvWidth
                    : std::size_t{0};
    auto* packed_k = reinterpret_cast<__half*>(packed_k_workspace.data());
    auto* packed_v = reinterpret_cast<__half*>(packed_v_workspace.data());
    for (std::uint32_t first = 0; first < kKvHeads; first += group_heads) {
      const auto heads = std::min(group_heads, kKvHeads - first);
      const std::size_t query_offset =
          static_cast<std::size_t>(first) * kGqa * kHeadDimT;
      if (q8) {
        // Value planes advance in element offsets; the scale planes hold
        // one entry per 32 elements, so their offset is the element
        // offset divided by the block size (kHeadDimT is a multiple of
        // 32, keeping the block alignment).
        PackAttentionHeadsQ8<kHq, kHkv, kHeadDimT>
            <<<dim3(heads, (count + 15u) / 16u), block_size, 0, stream>>>(
                layer_k8 + first * kHeadDimT,
                layer_ksc + (first * kHeadDimT) / kQwenQ8BlockSize,
                layer_v8 + first * kHeadDimT,
                layer_vsc + (first * kHeadDimT) / kQwenQ8BlockSize, packed_k,
                packed_v, count, key_rows, v_rows, dst_begin, src_offset);
      } else {
        PackAttentionHeads<kHq, kHkv, kHeadDimT>
            <<<dim3(heads, (count + 15u) / 16u), block_size, 0, stream>>>(
                layer_k + first * kHeadDimT, layer_v + first * kHeadDimT,
                packed_k, packed_v, count, key_rows, v_rows, dst_begin,
                src_offset);
      }
      if (::superroc::hip_check::LaunchFailed()) return false;
      if constexpr (!kWindowed) {
        if (lse_out == nullptr && key_begin == 0 && key_limit == 0 &&
            splits == 1 && fixed_chunk == 0 &&
            PromptRowsAttentionEnabled() &&
            PromptRowsAttentionIsFaster(
                kHq, kHkv, kHeadDimT,
                static_cast<std::uint32_t>(batch_size))) {
          PromptRowsArgs args;
          args.q = q + query_offset;
          args.gate = gate ? gate + query_offset : nullptr;
          args.k_packed = packed_k;
          args.v_packed = packed_v;
          args.out = out_context + query_offset;
          args.sinks = sinks ? sinks + first * kGqa : nullptr;
          args.start_pos = start_pos;
          args.batch = static_cast<std::uint32_t>(batch_size);
          args.key_rows = key_rows;
          args.value_rows = v_rows;
          args.kv_heads = heads;
          args.heads = kHq;
          args.model_kv_heads = kHkv;
          args.head_dim = kHeadDimT;
          args.fast_edge = fast_edge;
          if (!LaunchPromptRowsAttention(args, stream)) return false;
          continue;
        }
      }
      const dim3 group_grid(grid.x, heads * (kGqa / kHeadsPerBlock));
      // The query, gate, output and lse pointers above advance to this
      // group's heads; the sinks index heads from zero inside the launch, so
      // the sink pointer advances the same way.
      WmmaCausalAttention<kQueryRowsT, kWmmaKeys, true, kHq, kHkv, kHeadDimT,
                          kWindowed, kHeadsPerBlock>
          <<<group_grid, block_size, 0, stream>>>(
              q + query_offset, gate ? gate + query_offset : nullptr, packed_k,
              packed_v, out_context + query_offset, start_pos, batch_size,
              lse_out ? lse_out + first * kGqa * batch_size : nullptr,
              key_begin, window, sinks ? sinks + first * kGqa : nullptr,
              key_limit, splits, fixed_chunk, fast_edge, win_interior,
              /*q8=*/false, nullptr, nullptr, nullptr, nullptr,
              persistent ? packed_capacity : 0);
      if (::superroc::hip_check::LaunchFailed()) return false;
    }
    if (persistent) {
      *packed_through = length;
    }
    return true;
    }
  }
  WmmaCausalAttention<kQueryRowsT, kWmmaKeys, false, kHq, kHkv, kHeadDimT,
                      kWindowed, kHeadsPerBlock, kFoldedGqa>
      <<<grid, block_size, 0, stream>>>(
          q, gate, layer_k, layer_v, out_context, start_pos, batch_size,
          lse_out, key_begin, window, sinks, key_limit, splits, fixed_chunk,
          fast_edge, win_interior, q8, layer_k8, layer_v8, layer_ksc,
          layer_vsc);
  if (::superroc::hip_check::LaunchFailed()) return false;
  return true;
}

namespace {

template<std::uint32_t kHq, std::uint32_t kHkv, std::uint32_t kHd>
bool LaunchPackedAs(const PromptRowsArgs& a, hipStream_t stream) {
  const dim3 grid((a.batch + kWmmaQueryRows - 1U) / kWmmaQueryRows,
                  a.kv_heads * (kHq / kHkv / kWmmaHeads));
  WmmaCausalAttention<kWmmaQueryRows, kWmmaKeys, true, kHq, kHkv, kHd, false,
                      kWmmaHeads>
      <<<grid, 256, 0, stream>>>(
          a.q, a.gate, static_cast<const __half*>(a.k_packed),
          static_cast<const __half*>(a.v_packed), a.out, a.start_pos, a.batch,
          nullptr, 0, 0, a.sinks, 0, 1, 0, a.fast_edge, false, false, nullptr,
          nullptr, nullptr, nullptr, a.key_rows);
  return !::superroc::hip_check::LaunchFailed();
}

}  // namespace

bool LaunchPackedWmmaAttention(const PromptRowsArgs& a, hipStream_t stream) {
  const auto is = [&](std::uint32_t hq, std::uint32_t hkv, std::uint32_t hd) {
    return a.heads == hq && a.model_kv_heads == hkv && a.head_dim == hd;
  };
  if (is(24, 4, 256)) return LaunchPackedAs<24, 4, 256>(a, stream);
  if (is(16, 2, 256)) return LaunchPackedAs<16, 2, 256>(a, stream);
  if (is(32, 2, 128)) return LaunchPackedAs<32, 2, 128>(a, stream);
  if (is(32, 4, 128)) return LaunchPackedAs<32, 4, 128>(a, stream);
  return false;
}

bool LaunchQwenWmmaAttention(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t batch_size, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, hipStream_t stream,
    float* lse_out, std::uint32_t key_begin, bool skip_kv_write,
    std::span<float> packed_k_workspace, std::span<float> packed_v_workspace,
    std::uint32_t window, const float* sinks, std::uint32_t key_limit,
    void* k_cache_i8, void* v_cache_i8, void* k_scale_f16, void* v_scale_f16,
    bool single_sweep, std::uint32_t packed_capacity,
    std::uint32_t* packed_through) {
  // KAT-ATTN: runtime dispatch at the launcher edge. (24,4) is the production
  // 27B instantiation; (16,2) is KAT-Coder full attention; (16,4) is MiMo-9B
  // full attention; (32,2) is Ornith-1.5-122B full attention. Anything else
  // returns false so the caller falls back (tiled/baseline). The other
  // families have no int8 arm and fail closed under int8 planes.
  const bool q8 = (k_cache_i8 != nullptr);
  if (q8 && (v_cache_i8 == nullptr || k_scale_f16 == nullptr ||
             v_scale_f16 == nullptr)) {
    throw std::logic_error(
        "kv8: WMMA prefill needs all four int8 planes (K/V values/scales)");
  }
  (void)single_sweep;
  const detail::AttentionSupportParams support_params{
      .batch_size = batch_size,
      .start_pos = start_pos,
      .max_context = max_context,
      .num_heads = num_heads,
      .num_kv_heads = num_kv_heads,
      .head_dim = head_dim,
      .has_k_cache_f16 = k_cache_f16 != nullptr,
      .has_v_cache_f16 = v_cache_f16 != nullptr,
      .has_k_cache_q8 = k_cache_i8 != nullptr,
      .has_v_cache_q8 = v_cache_i8 != nullptr,
  };
  if (detail::IsWmmaAttentionSupportedFor<detail::kTiledAttentionQueryHeads,
                                          detail::kTiledAttentionKvHeads>(
          support_params)) {
    return LaunchQwenWmmaAttentionImpl<detail::kTiledAttentionQueryHeads,
                                       detail::kTiledAttentionKvHeads>(
        q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, out_context,
        layer_idx, start_pos, batch_size, max_context, num_heads, num_kv_heads,
        head_dim, stream, lse_out, key_begin, skip_kv_write, packed_k_workspace,
        packed_v_workspace, 0, nullptr, 0, 1, 0, k_cache_i8, v_cache_i8,
        k_scale_f16, v_scale_f16, packed_capacity, packed_through);
  }
  if (detail::IsWmmaAttentionSupportedFor<detail::kKatFullAttentionQueryHeads,
                                          detail::kKatFullAttentionKvHeads>(
          support_params)) {
    return LaunchQwenWmmaAttentionImpl<detail::kKatFullAttentionQueryHeads,
                                       detail::kKatFullAttentionKvHeads>(
        q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, out_context,
        layer_idx, start_pos, batch_size, max_context, num_heads, num_kv_heads,
        head_dim, stream, lse_out, key_begin, skip_kv_write, packed_k_workspace,
        packed_v_workspace, 0, nullptr, 0, 1, 0, k_cache_i8, v_cache_i8,
        k_scale_f16, v_scale_f16, packed_capacity, packed_through);
  }
  if (detail::IsWmmaAttentionSupportedFor<detail::kMimoFullAttentionQueryHeads,
                                          detail::kMimoFullAttentionKvHeads>(
          support_params)) {
    return LaunchQwenWmmaAttentionImpl<detail::kMimoFullAttentionQueryHeads,
                                       detail::kMimoFullAttentionKvHeads>(
        q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, out_context,
        layer_idx, start_pos, batch_size, max_context, num_heads, num_kv_heads,
        head_dim, stream, lse_out, key_begin, skip_kv_write, packed_k_workspace,
        packed_v_workspace, 0, nullptr, 0, 1, 0, k_cache_i8, v_cache_i8,
        k_scale_f16, v_scale_f16, packed_capacity, packed_through);
  }
  if (q8) {
    return false;
  }
  if (detail::IsWmmaAttentionSupportedFor<
          detail::kOrnith122FullAttentionQueryHeads,
          detail::kOrnith122FullAttentionKvHeads>(support_params)) {
    return LaunchQwenWmmaAttentionImpl<
        detail::kOrnith122FullAttentionQueryHeads,
        detail::kOrnith122FullAttentionKvHeads>(
        q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, out_context,
        layer_idx, start_pos, batch_size, max_context, num_heads, num_kv_heads,
        head_dim, stream, lse_out, key_begin, skip_kv_write,
        packed_k_workspace, packed_v_workspace, 0, nullptr);
  }
  // Glimmer 30B prefill (32 Q, 2 KV, head_dim 128). Window 0 is full
  // attention; a nonzero window selects the windowed instantiation.
  if (detail::IsWmmaAttentionSupportedFor<detail::kGlimmerQueryHeads,
                                          detail::kGlimmerKvHeads,
                                          detail::kGlimmerHeadDim>(
          support_params)) {
    if (window == 0) {
      return LaunchQwenWmmaAttentionImpl<detail::kGlimmerQueryHeads,
                                         detail::kGlimmerKvHeads,
                                         detail::kGlimmerHeadDim, false>(
          q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16,
          out_context, layer_idx, start_pos, batch_size, max_context,
          num_heads, num_kv_heads, head_dim, stream, lse_out, key_begin,
          skip_kv_write, packed_k_workspace, packed_v_workspace, window,
          nullptr);
    }
    return LaunchQwenWmmaAttentionImpl<detail::kGlimmerQueryHeads,
                                       detail::kGlimmerKvHeads,
                                       detail::kGlimmerHeadDim, true>(
        q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, out_context,
        layer_idx, start_pos, batch_size, max_context, num_heads, num_kv_heads,
        head_dim, stream, lse_out, key_begin, skip_kv_write,
        packed_k_workspace, packed_v_workspace, window, nullptr);
  }
  // Flint (32 Q, 4 KV, head_dim 128) with per-head sinks.
  if (detail::IsWmmaAttentionSupportedFor<detail::kFlintQueryHeads,
                                          detail::kFlintKvHeads,
                                          detail::kFlintHeadDim>(
          support_params)) {
    if (window == 0) {
      return LaunchQwenWmmaAttentionImpl<detail::kFlintQueryHeads,
                                         detail::kFlintKvHeads,
                                         detail::kFlintHeadDim, false>(
          q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16,
          out_context, layer_idx, start_pos, batch_size, max_context,
          num_heads, num_kv_heads, head_dim, stream, lse_out, key_begin,
          skip_kv_write, packed_k_workspace, packed_v_workspace, window,
          sinks);
    }
    return LaunchQwenWmmaAttentionImpl<detail::kFlintQueryHeads,
                                       detail::kFlintKvHeads,
                                       detail::kFlintHeadDim, true>(
        q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, out_context,
        layer_idx, start_pos, batch_size, max_context, num_heads, num_kv_heads,
        head_dim, stream, lse_out, key_begin, skip_kv_write,
        packed_k_workspace, packed_v_workspace, window, sinks);
  }
  // Llama (56 Q, 8 KV, head_dim 128). Window 0 is full attention; GQA 7 uses
  // the 1-head x 64-row tile inside the impl.
  if (detail::IsWmmaAttentionSupportedFor<detail::kLlamaQueryHeads,
                                          detail::kLlamaKvHeads,
                                          detail::kLlamaHeadDim>(
          support_params)) {
    if (window == 0) {
      // a small batch (a speculative verify block, a prefill
      // tail) folds the GQA group into the row tile, so each KV row is read
      // once per layer instead of once per query head -- at 8K context the
      // verify attention was 7x the K/V bytes of the shared-cache floor.
      constexpr std::uint32_t kLlamaGqa =
          detail::kLlamaQueryHeads / detail::kLlamaKvHeads;
      if (lse_out == nullptr && batch_size != 0 &&
          batch_size <= 64u / kLlamaGqa) {
        // Deep contexts split the key sweep across blocks (the folded tile
        // is latency-bound at eight blocks) and merge the partials; each
        // split keeps at least 512 keys so every launch stays non-empty.
        const std::uint32_t length =
            start_pos + static_cast<std::uint32_t>(batch_size);
        const std::size_t attn_width =
            static_cast<std::size_t>(detail::kLlamaQueryHeads) *
            detail::kLlamaHeadDim;
        const std::size_t partial_stride = batch_size * attn_width;
        const std::size_t lse_stride =
            static_cast<std::size_t>(detail::kLlamaQueryHeads) * batch_size;
        // A caller that needs the same bits for every pass size asks for
        // the single sweep.
        std::uint32_t splits =
            single_sweep ? 1 : std::min<std::uint32_t>(8, length / 512);
        while (splits >= 2 &&
               static_cast<std::size_t>(splits - 1) *
                       ((length + splits - 1) / splits) >=
                   length) {
          --splits;
        }
        if (splits >= 2 &&
            packed_k_workspace.size_bytes() >=
                splits * partial_stride * sizeof(float) &&
            packed_v_workspace.size_bytes() >=
                lse_stride * splits * sizeof(float)) {
          auto* partials = packed_k_workspace.data();
          auto* split_lse = packed_v_workspace.data();
          if (!LaunchQwenWmmaAttentionImpl<detail::kLlamaQueryHeads,
                                           detail::kLlamaKvHeads,
                                           detail::kLlamaHeadDim, false,
                                           /*kFoldedGqa=*/true>(
                  q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16,
                  partials, layer_idx, start_pos, batch_size, max_context,
                  num_heads, num_kv_heads, head_dim, stream, split_lse,
                  key_begin, skip_kv_write, packed_k_workspace,
                  packed_v_workspace, window, nullptr,
                  /*key_limit=*/0, /*splits=*/splits)) {
            return false;
          }
          const std::size_t merge_threads = batch_size * attn_width;
          const unsigned int merge_grid = static_cast<unsigned int>(
              (merge_threads + 255) / 256);
          WmmaFoldedAttentionMerge<<<merge_grid, 256, 0, stream>>>(
              split_lse, partials, out_context, splits, partial_stride,
              static_cast<std::uint32_t>(batch_size), detail::kLlamaQueryHeads,
              detail::kLlamaHeadDim, attn_width);
          if (::superroc::hip_check::LaunchFailed()) return false;
          return true;
        }
        return LaunchQwenWmmaAttentionImpl<detail::kLlamaQueryHeads,
                                           detail::kLlamaKvHeads,
                                           detail::kLlamaHeadDim, false,
                                           /*kFoldedGqa=*/true>(
            q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16,
            out_context, layer_idx, start_pos, batch_size, max_context,
            num_heads, num_kv_heads, head_dim, stream, lse_out, key_begin,
            skip_kv_write, packed_k_workspace, packed_v_workspace, window,
            nullptr, key_limit);
      }
      return LaunchQwenWmmaAttentionImpl<detail::kLlamaQueryHeads,
                                         detail::kLlamaKvHeads,
                                         detail::kLlamaHeadDim, false>(
          q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16,
          out_context, layer_idx, start_pos, batch_size, max_context,
          num_heads, num_kv_heads, head_dim, stream, lse_out, key_begin,
          skip_kv_write, packed_k_workspace, packed_v_workspace, window,
          nullptr);
    }
  }
  return false;
}

// The split merge for decode attention with the output gate: the split weights as in
// WmmaFoldedAttentionMerge, then the gate the one-pass epilogue applies.
__global__ void WmmaFoldedDecodeMerge(
    const float* __restrict__ lse, const float* __restrict__ partials,
    const float* __restrict__ gate, float* __restrict__ out, std::uint32_t splits,
    std::size_t partial_stride, std::uint32_t batch, std::uint32_t heads,
    std::uint32_t head_dim, std::size_t attn_width) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * heads * head_dim;
  for (std::size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x; idx < total;
       idx += (gridDim.x * blockDim.x)) {
    const std::uint32_t dim = static_cast<std::uint32_t>(idx % head_dim);
    const std::uint32_t head = static_cast<std::uint32_t>(
        (idx / head_dim) % heads);
    const std::uint32_t row = static_cast<std::uint32_t>(
        idx / (static_cast<std::size_t>(heads) * head_dim));
    const std::size_t lse_base =
        (head * static_cast<std::size_t>(batch)) + row;
    float best = -INFINITY;
    for (std::uint32_t s = 0; s < splits; ++s) {
      best = fmaxf(best, lse[(lse_base * splits) + s]);
    }
    const std::size_t out_base = (row * attn_width) +
                                  (head * head_dim) + dim;
    if (!isfinite(best)) {
      out[out_base] = 0.0F;
      continue;
    }
    float denom = 0.0F;
    for (std::uint32_t s = 0; s < splits; ++s) {
      denom += __expf(lse[(lse_base * splits) + s] - best);
    }
    float value = 0.0F;
    for (std::uint32_t s = 0; s < splits; ++s) {
      const float weight = __expf(lse[(lse_base * splits) + s] - best);
      if (weight > 0.0F) {
        value += partials[(s * partial_stride) + out_base] * weight;
      }
    }
    value = (denom > 0.0F) ? (value / denom) : 0.0F;
    if (gate != nullptr) {
      value *= 1.0F / (1.0F + __expf(-gate[out_base]));
    }
    out[out_base] = value;
  }
}

bool FoldedDecodeAttentionOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_ATTN_FOLDED");
    return e == nullptr || e[0] != '0';
  }();
  return on;
}

// Decode and verify attention on the matrix unit for small batches, one block per KV head and
// turn. Keys run in 32-key tiles counted from position 0, and the blocks of a KV head take the
// tiles in turn: together they read the planes from front to back, which the memory serves a
// quarter to a half faster than a stretch of the keys for each block. The number of turns is
// fixed, so a key's block does not depend on the length. The rows of every query head of the
// GQA group (G heads x R rows <= 64) fold into four 16-row tiles: S = Q K^T with each tile's two
// head-dim halves on two waves (Q stays at 64 VGPRs a lane), the softmax of a row inside one
// wave, O += P V with each wave owning one row tile and one head-dim half. Barriers wait on LDS
// only, so the next key tile's loads stay in flight. A row's arithmetic does not depend on
// which rows share the call, so drafted and plain decoding agree.
namespace {
constexpr std::uint32_t kVwTileKeys = 32;
constexpr std::uint32_t kVwKStride = 256 + 8;            // K tile row, halves
constexpr std::uint32_t kVwVStride = kVwTileKeys + 8;    // transposed V row, halves
constexpr std::uint32_t kVwSStride = kVwTileKeys + 1;    // score row, floats
constexpr std::uint32_t kVwPStride = kVwTileKeys + 8;    // probability row, halves

__device__ __forceinline__ __attribute__((convergent)) void VwBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// `base` + `at` bytes: the offset stays one register, the base a scalar pair.
template <typename T, typename B>
__device__ __forceinline__ T VwLoad(const B* base, std::uint32_t at) {
  return *reinterpret_cast<const T*>(reinterpret_cast<const char*>(base) + at);
}

// Zeroes the keys at and past n of a 16-key B fragment (n >= 16 keeps them all).
__device__ __forceinline__ v16h VwMaskKeys(v16h v, std::uint32_t n) {
  using v8u = __attribute__((__vector_size__(8 * sizeof(std::uint32_t)))) std::uint32_t;
  v8u w = __builtin_bit_cast(v8u, v);
#pragma unroll
  for (std::uint32_t j = 0; j < 8U; ++j)
    w[j] &= (2U * j < n ? 0x0000FFFFU : 0U) | (2U * j + 1U < n ? 0xFFFF0000U : 0U);
  return __builtin_bit_cast(v16h, w);
}

// A row runs here once its own length (position + 1) reaches this; shorter rows stay on the
// default path.
constexpr std::uint32_t kVwMinLength = 1024;

// Research: SUPERROC_ATTN_VW_TRACE=1 prints one stderr line per call, for the first 3000 calls.
void VwTrace(const char* what, std::uint32_t start_pos, std::size_t rows, std::size_t low, bool ok,
             std::size_t scratch) {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_ATTN_VW_TRACE");
    return e != nullptr && e[0] == '1';
  }();
  static int calls = 0;
  if (on && calls < 3000) {
    ++calls;
    std::fprintf(stderr, "vwtrace %s start=%u rows=%zu low=%zu ok=%d scratch=%zu\n", what, start_pos, rows, low,
                 ok ? 1 : 0, scratch);
  }
}
}  // namespace

template <std::uint32_t kHq, std::uint32_t kHkv, bool kQ8>
__launch_bounds__(256, 1) __global__
    void QwenVerifyWmmaPartials(const float* __restrict__ q, const __half* __restrict__ k_layer,
                                const __half* __restrict__ v_layer, float* __restrict__ partials,
                                float* __restrict__ lse, std::uint32_t start_pos, std::uint32_t rows,
                                std::uint32_t splits,
                                const std::int8_t* __restrict__ k_q8_layer = nullptr,
                                const __half* __restrict__ k_sc_layer = nullptr,
                                const std::int8_t* __restrict__ v_q8_layer = nullptr,
                                const __half* __restrict__ v_sc_layer = nullptr) {
  constexpr std::uint32_t kHd = 256;
  constexpr std::uint32_t kG = kHq / kHkv;
  constexpr std::uint32_t kAttnWidth = kHq * kHd;
  constexpr std::uint32_t kKvWidth = kHkv * kHd;
  constexpr float kQScale = 1.0F / 16.0F;  // 1/sqrt(256), exact in half
  __shared__ __align__(16) __half k_lds[kVwTileKeys * kVwKStride];
  __shared__ __align__(16) __half v_lds[kHd * kVwVStride];
  __shared__ float s_lds[2][4][16][kVwSStride];
  // Both waves of a row tile write the same probabilities, so they share one copy.
  __shared__ __align__(16) __half p_lds[4][16][kVwPStride];

  const std::uint32_t tid = threadIdx.x, lane = tid & 31U, wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U, half_id = lane >> 4U;
  const std::uint32_t rt = wave & 3U, kh = wave >> 2U;  // row tile, head-dim half
  // The KV heads of one split are neighbouring blocks, so a position's whole KV row is read at once.
  const std::uint32_t kv_head = blockIdx.x, split = blockIdx.y;
  const std::uint32_t begin = split * kVwTileKeys;
  const std::uint32_t step = splits * kVwTileKeys;
  const std::uint32_t end = start_pos + rows;
  // Keys behind the pass are read as its last one; no row counts them.
  const std::uint32_t last = end - 1U;
  const bool tile_live = rt * 16U < kG * rows;  // wave-uniform

  // This lane's row of the tile (lanes 16-31 repeat lanes 0-15, as the A operand wants).
  const std::uint32_t row_local = rt * 16U + sub;
  const std::uint32_t head_in_group = row_local / rows;
  const std::uint32_t batch_row = row_local % rows;
  const bool row_live = head_in_group < kG;

  v16h q_frag[8];
  {
    const float* q_row = q + static_cast<std::size_t>(batch_row) * kAttnWidth +
                         static_cast<std::size_t>(kv_head * kG + (row_live ? head_in_group : 0U)) * kHd +
                         kh * 128U;
    // The address is valid for dead rows too (head 0), so every load issues at once and the
    // value is zeroed after; a guarded load would wait for each one in turn.
    const float live_scale = row_live ? kQScale : 0.F;
#pragma unroll
    for (std::uint32_t ks = 0; ks < 8U; ++ks) {
      const auto* qp = reinterpret_cast<const float4*>(q_row + ks * 16U);
#pragma unroll
      for (std::uint32_t v = 0; v < 4U; ++v) {
        const float4 f = qp[v];
        q_frag[ks][v * 4U + 0U] = static_cast<_Float16>(f.x * live_scale);
        q_frag[ks][v * 4U + 1U] = static_cast<_Float16>(f.y * live_scale);
        q_frag[ks][v * 4U + 2U] = static_cast<_Float16>(f.z * live_scale);
        q_frag[ks][v * 4U + 3U] = static_cast<_Float16>(f.w * live_scale);
      }
    }
  }

  // K: a wave reads one key's 512 contiguous bytes per load. V: a wave reads four keys' 128
  // contiguous bytes per load (64-dim block wave / 2, keys 16 * (wave % 2) + 4 n + lane % 4).
  const __half* k_head = k_layer + static_cast<std::size_t>(kv_head) * kHd;
  const __half* v_head = v_layer + static_cast<std::size_t>(kv_head) * kHd;
  const std::uint32_t v_dim = (wave >> 1U) * 64U + (lane >> 2U) * 8U;
  const std::uint32_t v_key0 = (wave & 1U) * 16U + (lane & 3U);
  const std::int8_t* k_q8_head =
      k_q8_layer + static_cast<std::size_t>(kv_head) * kHd;
  const std::int8_t* v_q8_head =
      v_q8_layer + static_cast<std::size_t>(kv_head) * kHd;
  const __half* k_sc_head =
      k_sc_layer + static_cast<std::size_t>(kv_head) * kHd / kQwenQ8BlockSize;
  const __half* v_sc_head =
      v_sc_layer + static_cast<std::size_t>(kv_head) * kHd / kQwenQ8BlockSize;
  const std::uint32_t v_dim16 = (wave >> 1U) * 64U + (lane >> 3U) * 16U;
  const std::uint32_t v_key0_16 = (wave & 1U) * 16U + (lane & 7U);
  uint4 k_reg[4], v_reg[4];
  // Int8 planes: fetch_raw issues the tile's four 16-byte value loads plus
  // the four block scales with no dependent ALU between them, and dequant
  // expands the raw bytes backwards in place (second 16 bytes into the dead
  // high registers first) into the same fragments the store below consumes.
  // The raw bytes of the prefetched tile ride in the low half of k_reg/v_reg
  // through the current tile's S/softmax/PV, so the next tile's loads stay in
  // flight across that whole compute instead of stalling the dequant.
  __half2 k_sc2, v_sc2;  // packed (second-16 scale, first-16 scale)
  const auto fetch_raw = [&](std::uint32_t tile) {
    __half ks[2], vs[2];
#pragma unroll
    for (std::uint32_t n = 0; n < 2U; ++n) {
      const std::uint32_t idx = tid + n * 256U, key = min(tile + (idx >> 4U), last);
      const std::uint32_t k_elem = key * kKvWidth + (idx & 15U) * 16U;
      k_reg[n] = VwLoad<uint4>(k_q8_head, k_elem);
      ks[n] = VwLoad<__half>(k_sc_head, k_elem / kQwenQ8BlockSize * 2U);
    }
#pragma unroll
    for (std::uint32_t j = 0; j < 2U; ++j) {
      const std::uint32_t key = min(tile + v_key0_16 + j * 8U, last);
      const std::uint32_t v_elem = key * kKvWidth + v_dim16;
      v_reg[j] = VwLoad<uint4>(v_q8_head, v_elem);
      vs[j] = VwLoad<__half>(v_sc_head, v_elem / kQwenQ8BlockSize * 2U);
    }
    k_sc2 = __builtin_bit_cast(
        __half2, (static_cast<std::uint32_t>(__half_as_ushort(ks[1])) << 16) |
                     __half_as_ushort(ks[0]));
    v_sc2 = __builtin_bit_cast(
        __half2, (static_cast<std::uint32_t>(__half_as_ushort(vs[1])) << 16) |
                     __half_as_ushort(vs[0]));
  };
  const auto dequant = [&]() {
    const auto broadcast = [](__half2 packed, bool hi) {
      const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, packed);
      return __half2half2(
          __ushort_as_half(static_cast<std::uint16_t>(hi ? bits >> 16 : bits)));
    };
    const QwenHalf16Pair k1 =
        QwenDequantRaw16(k_reg[1], broadcast(k_sc2, true));
    k_reg[2] = k1.lo;
    k_reg[3] = k1.hi;
    const QwenHalf16Pair k0 =
        QwenDequantRaw16(k_reg[0], broadcast(k_sc2, false));
    k_reg[0] = k0.lo;
    k_reg[1] = k0.hi;
    const QwenHalf16Pair v1 =
        QwenDequantRaw16(v_reg[1], broadcast(v_sc2, true));
    v_reg[2] = v1.lo;
    v_reg[3] = v1.hi;
    const QwenHalf16Pair v0 =
        QwenDequantRaw16(v_reg[0], broadcast(v_sc2, false));
    v_reg[0] = v0.lo;
    v_reg[1] = v0.hi;
  };
  const auto fetch = [&](std::uint32_t tile) {
    if constexpr (kQ8) {
      fetch_raw(tile);
      dequant();
      return;
    }
#pragma unroll
    for (std::uint32_t n = 0; n < 4U; ++n) {
      const std::uint32_t idx = tid + n * 256U, key = min(tile + (idx >> 5U), last);
      k_reg[n] = VwLoad<uint4>(k_head, (key * kKvWidth + (idx & 31U) * 8U) * 2U);
    }
#pragma unroll
    for (std::uint32_t j = 0; j < 4U; ++j) {
      const std::uint32_t key = min(tile + v_key0 + j * 4U, last);
      v_reg[j] = VwLoad<uint4>(v_head, (key * kKvWidth + v_dim) * 2U);
    }
  };
  const auto store = [&]() {
    if constexpr (kQ8) {
#pragma unroll
      for (std::uint32_t m = 0; m < 4U; ++m) {
        const std::uint32_t idx = tid + (m >> 1U) * 256U;
        *reinterpret_cast<uint4*>(&k_lds[(idx >> 4U) * kVwKStride +
                                         (idx & 15U) * 16U + (m & 1U) * 8U]) =
            k_reg[m];
      }
#pragma unroll
      for (std::uint32_t j = 0; j < 2U; ++j) {
        const __half* hlo = reinterpret_cast<const __half*>(&v_reg[2U * j]);
        const __half* hhi =
            reinterpret_cast<const __half*>(&v_reg[2U * j + 1U]);
        const std::uint32_t key = v_key0_16 + j * 8U;
#pragma unroll
        for (std::uint32_t i = 0; i < 8U; ++i)
          v_lds[(v_dim16 + i) * kVwVStride + key] = hlo[i];
#pragma unroll
        for (std::uint32_t i = 0; i < 8U; ++i)
          v_lds[(v_dim16 + 8U + i) * kVwVStride + key] = hhi[i];
      }
      return;
    }
#pragma unroll
    for (std::uint32_t n = 0; n < 4U; ++n) {
      const std::uint32_t idx = tid + n * 256U;
      *reinterpret_cast<uint4*>(&k_lds[(idx >> 5U) * kVwKStride + (idx & 31U) * 8U]) = k_reg[n];
    }
#pragma unroll
    for (std::uint32_t j = 0; j < 4U; ++j) {
      const __half* h = reinterpret_cast<const __half*>(&v_reg[j]);
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i)
        v_lds[(v_dim + i) * kVwVStride + v_key0 + j * 4U] = h[i];
    }
  };

  v8f o_acc[8] = {};
  float running_max = -INFINITY, running_sum = 0.F;
  // One 32-key tile: S, the softmax update, then O += P V. The tiles every row sees in full run
  // the plain matrix-unit PV in their own loop; the tiles that hold some row's causal edge come
  // last and run the masked PV, so the main loop keeps its register budget.
  // A tile is plain when its last key is at or before the first row's position.
  const std::uint32_t plain_end = ((start_pos + 1U) / kVwTileKeys) * kVwTileKeys;
  const auto tile_step = [&](const std::uint32_t tile, auto edge) {
    if constexpr (!decltype(edge)::value)
      store();
    VwBarrier();
    if constexpr (!decltype(edge)::value) {
      if (tile + step < end) {
        if constexpr (kQ8) {
          // Next tile's 16-byte loads issue here so they stay in flight
          // across this tile's S/softmax/PV below; the dequant of that tile
          // runs after that compute, at the end of this iteration.
          fetch_raw(tile + step);
        } else {
          fetch(tile + step);
        }
      }
    }
    if (tile_live) {
      // --- S: this wave's head-dim half of its row tile against both 16-key blocks
#pragma unroll
      for (std::uint32_t kb = 0; kb < 2U; ++kb) {
        v8f s = {};
#pragma unroll
        for (std::uint32_t ks = 0; ks < 8U; ++ks) {
          s = Wmma(q_frag[ks], LoadFrag(&k_lds[(kb * 16U + sub) * kVwKStride + kh * 128U + ks * 16U]), s);
          // At most four fragments in flight: the kernel runs at the register limit.
          if (ks % 4U == 3U)
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (std::uint32_t i = 0; i < 8U; ++i)
          s_lds[kh][rt][2U * i + half_id][kb * 16U + sub] = s[i];
      }
    }
    VwBarrier();
    if (tile_live) {
      // --- softmax: lane l holds row l % 16 and keys 16 * (l / 16) .. + 15; both waves of the
      // row tile compute the same values.
      const std::uint32_t row = sub, key0 = half_id * 16U;
      const std::uint32_t own_end = min(end, start_pos + ((rt * 16U + row) % rows) + 1U);
      float sv[16];
      float tile_max = -INFINITY;
#pragma unroll
      for (std::uint32_t k = 0; k < 16U; ++k) {
        const std::uint32_t key = tile + key0 + k;
        const float v = s_lds[0][rt][row][key0 + k] + s_lds[1][rt][row][key0 + k];
        sv[k] = key < own_end ? v : -INFINITY;
        tile_max = fmaxf(tile_max, sv[k]);
        if (k % 4U == 3U)
          __builtin_amdgcn_sched_barrier(0);
      }
      tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));
      const float new_max = fmaxf(running_max, tile_max);
      const float alpha = running_max == -INFINITY ? 0.F : __expf(running_max - new_max);
      float part = 0.F;
#pragma unroll
      for (std::uint32_t k = 0; k < 16U; ++k) {
        const float p = sv[k] == -INFINITY ? 0.F : __expf(sv[k] - new_max);
        part += p;
        p_lds[rt][row][key0 + k] = static_cast<__half>(p);
        if (k % 4U == 3U)
          __builtin_amdgcn_sched_barrier(0);
      }
      running_sum = running_sum * alpha + (part + __shfl_xor(part, 16));
      running_max = new_max;
      // Lanes read probabilities other lanes of this wave wrote: wait for the writes and keep
      // the compiler from moving the reads above them.
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      // --- O = O * alpha + P V over this wave's eight 16-dim tiles
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i) {
        const float a = __shfl(alpha, 2U * i + half_id);
#pragma unroll
        for (std::uint32_t t = 0; t < 8U; ++t)
          o_acc[t][i] *= a;
        __builtin_amdgcn_sched_barrier(0);
      }
      if constexpr (!decltype(edge)::value) {
        // Every row sees every key of this tile.
#pragma unroll
        for (std::uint32_t kb = 0; kb < 2U; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[rt][sub][kb * 16U]);
#pragma unroll
          for (std::uint32_t t = 0; t < 8U; ++t) {
            o_acc[t] = Wmma(p_frag, LoadFrag(&v_lds[(kh * 128U + t * 16U + sub) * kVwVStride + kb * 16U]), o_acc[t]);
            if (t % 4U == 3U)
              __builtin_amdgcn_sched_barrier(0);
          }
        }
      } else {
        // The causal edge of some rows falls in this tile. Each row sums a 16-key block over its
        // own keys only: its future keys' values are zeroed in the B operand, as a call that ends
        // at that row loads them, because the matrix unit rounds a zero probability times a
        // populated value differently from zero times padding. A row that sees no key of a block
        // keeps its sum.
        std::uint32_t row_r[8];
#pragma unroll
        for (std::uint32_t i = 0; i < 8U; ++i)
          row_r[i] = (rt * 16U + 2U * i + half_id) % rows;
#pragma unroll 1
        for (std::uint32_t kb = 0; kb < 2U; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[rt][sub][kb * 16U]);
          const std::int32_t first_key = static_cast<std::int32_t>(tile + kb * 16U);
#pragma unroll
          for (std::uint32_t t = 0; t < 8U; ++t) {
            const __half* v_frag = &v_lds[(kh * 128U + t * 16U + sub) * kVwVStride + kb * 16U];
            v8f res = o_acc[t];
#pragma unroll 1
            for (std::uint32_t r = 0; r < rows; ++r) {
              const std::int32_t seen = static_cast<std::int32_t>(start_pos + r + 1U) - first_key;
              if (seen <= 0)
                continue;
              const v8f d = Wmma(p_frag, VwMaskKeys(LoadFrag(v_frag), static_cast<std::uint32_t>(seen)), o_acc[t]);
              // Rows past r see more keys, so once r sees the whole block they all do.
              const bool all = seen >= 16;
#pragma unroll
              for (std::uint32_t i = 0; i < 8U; ++i)
                if (all ? row_r[i] >= r : row_r[i] == r)
                  res[i] = d[i];
              if (all)
                break;
            }
            o_acc[t] = res;
          }
        }
      }
    }
    VwBarrier();
    if constexpr (!decltype(edge)::value) {
      // Dequantize the prefetched next tile now that this tile's compute has
      // covered the load latency; the next iteration stores it directly.
      if (kQ8 && tile + step < end) {
        dequant();
      }
    }
  };
  fetch(begin);
  std::uint32_t tile = begin;
  for (; tile < plain_end; tile += step)
    tile_step(tile, std::false_type{});
  // An edge tile's keys are stored before its step: no next tile is in flight during the edge
  // PV, which needs those registers.
  if (tile < end)
    store();
  for (; tile < end; tile += step) {
    tile_step(tile, std::true_type{});
    if (tile + step < end) {
      fetch(tile + step);
      store();
    }
  }
  if (!tile_live)
    return;
  // --- partials normalised by this split's sum, and the split's log-sum-exp
  const std::size_t split_base = static_cast<std::size_t>(split) * rows * kAttnWidth;
#pragma unroll
  for (std::uint32_t i = 0; i < 8U; ++i) {
    const std::uint32_t row = 2U * i + half_id, local = rt * 16U + row;
    const std::uint32_t hig = local / rows, br = local % rows;
    const float sum = __shfl(running_sum, row);
    if (hig >= kG)
      continue;
    const std::size_t base = split_base + static_cast<std::size_t>(br) * kAttnWidth +
                             static_cast<std::size_t>(kv_head * kG + hig) * kHd + kh * 128U + sub;
#pragma unroll
    for (std::uint32_t t = 0; t < 8U; ++t)
      partials[base + t * 16U] = sum > 0.F ? o_acc[t][i] / sum : 0.F;
  }
  if (kh == 0U && half_id == 0U && row_live) {
    lse[(static_cast<std::size_t>(kv_head * kG + head_in_group) * rows + batch_row) * splits + split] =
        running_sum > 0.F ? running_max + logf(running_sum) : -INFINITY;
  }
}

namespace {
// SUPERROC_ATTN_VW=0 keeps the kernels from before the tiles in turn: for one row the older
// one-wave-per-tile kernel from 4,096 keys on (24/4, 16/2 and 16/4), else the default ones.
bool VerifyWmmaOn() {
  const char* e = std::getenv("SUPERROC_ATTN_VW");
  return e == nullptr || e[0] != '0';
}
// One partials buffer per stream for VW calls past the caller's scratch (these paths are not
// graph-captured). Grown only when a larger size is asked for, after the stream is idle.
float* VwScratch(hipStream_t stream, std::size_t elements) {
  static std::mutex mu;
  static std::unordered_map<hipStream_t, std::pair<float*, std::size_t>> buffers;
  std::lock_guard<std::mutex> lock(mu);
  auto& b = buffers[stream];
  if (b.second >= elements) {
    return b.first;
  }
  if (b.first != nullptr) {
    (void)hipStreamSynchronize(stream);
    (void)hipFree(b.first);
    b = {nullptr, 0};
  }
  float* p = nullptr;
  if (hipMalloc(&p, elements * sizeof(float)) != hipSuccess) {
    return nullptr;
  }
  b = {p, elements};
  if (std::getenv("SUPERROC_ATTN_VW_TRACE") != nullptr) {
    std::fprintf(stderr, "vwtrace scratch-alloc elements=%zu\n", elements);
  }
  return p;
}
// Blocks a pass: two for every pair of compute units, each with a tile of 32 keys in work and
// the next one on its way.
constexpr std::uint32_t kVwBlocks = 40;
template <std::uint32_t kHq, std::uint32_t kHkv>
bool LaunchVerifyWmmaT(const float* q, const float* gate, void* k_cache_f16, void* v_cache_f16, float* out_context,
                       std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t rows,
                       std::uint32_t max_context, hipStream_t stream, std::span<float> scratch,
                       void* k_cache_i8 = nullptr, void* v_cache_i8 = nullptr,
                       void* k_scale_f16 = nullptr, void* v_scale_f16 = nullptr) {
  constexpr std::uint32_t kG = kHq / kHkv;
  constexpr std::size_t kAttnWidth = static_cast<std::size_t>(kHq) * 256;
  constexpr std::size_t kKvWidth = static_cast<std::size_t>(kHkv) * 256;
  // One launch folds at most 64 rows (G heads x R rows); a longer block runs in pieces, which
  // leaves every row's arithmetic as it is.
  constexpr std::size_t kMaxRows = 64U / kG;
  // A layer's planes are addressed in 32 bits.
  if (rows == 0 || start_pos + 1U < kVwMinLength ||
      static_cast<std::uint64_t>(max_context) * kKvWidth * 2U > UINT32_MAX) {
    return false;
  }
  constexpr std::uint32_t splits = kVwBlocks / kHkv;
  const std::size_t piece = rows < kMaxRows ? rows : kMaxRows;
  // The caller's scratch holds 32 splits per row; a caller with less gets this stream's own.
  float* base = scratch.data();
  if (scratch.size() < splits * piece * (kAttnWidth + kHq)) {
    base = VwScratch(stream, splits * kMaxRows * (kAttnWidth + kHq));
    if (base == nullptr) {
      return false;
    }
  }
  const std::size_t layer_offset = static_cast<std::size_t>(layer_idx) * max_context * kKvWidth;
  const bool q8 = (k_cache_i8 != nullptr);
  const std::size_t layer_scale_offset = layer_offset / kQwenQ8BlockSize;
  for (std::size_t done = 0; done < rows; done += kMaxRows) {
    const std::uint32_t n = static_cast<std::uint32_t>(rows - done < kMaxRows ? rows - done : kMaxRows);
    const std::uint32_t first = start_pos + static_cast<std::uint32_t>(done);
    const std::size_t partial_stride = static_cast<std::size_t>(n) * kAttnWidth;
    float* partials = base;
    float* lse = base + splits * partial_stride;
    const auto kernel = q8 ? QwenVerifyWmmaPartials<kHq, kHkv, true> : QwenVerifyWmmaPartials<kHq, kHkv, false>;
    kernel<<<dim3(kHkv, splits), 256, 0, stream>>>(
        q + done * kAttnWidth, static_cast<const __half*>(k_cache_f16) + layer_offset,
        static_cast<const __half*>(v_cache_f16) + layer_offset, partials, lse, first, n, splits,
        static_cast<const std::int8_t*>(k_cache_i8) + layer_offset,
        static_cast<const __half*>(k_scale_f16) + layer_scale_offset,
        static_cast<const std::int8_t*>(v_cache_i8) + layer_offset,
        static_cast<const __half*>(v_scale_f16) + layer_scale_offset);
    if (::superroc::hip_check::LaunchFailed()) {
      return false;
    }
    WmmaFoldedDecodeMerge<<<static_cast<unsigned int>((partial_stride + 255) / 256), 256, 0, stream>>>(
        lse, partials, gate != nullptr ? gate + done * kAttnWidth : nullptr, out_context + done * kAttnWidth, splits,
        partial_stride, n, kHq, 256, kAttnWidth);
    if (::superroc::hip_check::LaunchFailed()) {
      return false;
    }
  }
  return true;
}
}  // namespace

namespace {
template<std::uint32_t kHq, std::uint32_t kHkv>
bool LaunchFoldedDecodeT(const float* q, const float* gate, void* k_cache_f16,
                         void* v_cache_f16, float* out_context, std::uint32_t layer_idx,
                         std::uint32_t start_pos, std::size_t rows, std::uint32_t max_context,
                         std::uint32_t num_heads, std::uint32_t num_kv_heads,
                         std::uint32_t head_dim, hipStream_t stream, std::span<float> scratch,
                         void* k_cache_i8 = nullptr, void* v_cache_i8 = nullptr,
                         void* k_scale_f16 = nullptr, void* v_scale_f16 = nullptr) {
  constexpr std::uint32_t kGqa = kHq / kHkv;
  constexpr std::size_t kAttnWidth = static_cast<std::size_t>(kHq) * 256;
  if (rows == 0 || rows > 64u / kGqa) {
    return false;
  }
  // A fixed chunk puts a key in the same block for every call that sees it. Below the floor
  // the folded tile has too few blocks to hide its per-tile barriers.
  constexpr std::uint32_t chunk = 1024;
  constexpr std::uint32_t kFoldedMinContext = 4096;
  const std::uint32_t length = start_pos + static_cast<std::uint32_t>(rows);
  if (length < kFoldedMinContext) {
    return false;
  }
  const std::uint32_t splits = (length + chunk - 1) / chunk;
  const std::size_t partial_stride = rows * kAttnWidth;
  const std::size_t partial_elements = splits * partial_stride;
  const std::size_t lse_elements = static_cast<std::size_t>(kHq) * rows * splits;
  if (scratch.size() < partial_elements + lse_elements) {
    return false;
  }
  float* partials = scratch.data();
  float* lse = scratch.data() + partial_elements;
  if (!LaunchQwenWmmaAttentionImpl<kHq, kHkv, 256, false, /*kFoldedGqa=*/true>(
          q, nullptr, nullptr, gate, nullptr, nullptr, k_cache_f16, v_cache_f16,
          partials, layer_idx, start_pos, rows, max_context, num_heads, num_kv_heads,
          head_dim, stream, lse, /*key_begin=*/0, /*skip_kv_write=*/true, {}, {},
          /*window=*/0, nullptr, /*key_limit=*/0, splits, chunk, k_cache_i8,
          v_cache_i8, k_scale_f16, v_scale_f16)) {
    return false;
  }
  const std::size_t merge_threads = rows * kAttnWidth;
  WmmaFoldedDecodeMerge<<<static_cast<unsigned int>((merge_threads + 255) / 256), 256, 0, stream>>>(
      lse, partials, gate, out_context, splits, partial_stride, static_cast<std::uint32_t>(rows), kHq,
      256, kAttnWidth);
  return !::superroc::hip_check::LaunchFailed();
}
}  // namespace

bool LaunchQwenFoldedDecodeAttention(
    const float* q, const float* gate, void* k_cache_f16, void* v_cache_f16,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t rows, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, hipStream_t stream,
    std::span<float> scratch, void* k_cache_i8, void* v_cache_i8,
    void* k_scale_f16, void* v_scale_f16) {
  const bool q8 = (k_cache_i8 != nullptr);
  if (q8 && (v_cache_i8 == nullptr || k_scale_f16 == nullptr ||
             v_scale_f16 == nullptr)) {
    throw std::logic_error(
        "kv8: folded decode needs all four int8 planes (K/V values/scales)");
  }
  if (q8 && (k_cache_f16 != nullptr || v_cache_f16 != nullptr)) {
    throw std::logic_error(
        "kv8: folded decode saw f16 planes next to int8 planes");
  }
  if ((k_cache_f16 == nullptr && !q8) || (v_cache_f16 == nullptr && !q8) ||
      head_dim != 256 ||
      static_cast<std::size_t>(start_pos) + rows > max_context) {
    return false;
  }
  if (VerifyWmmaOn()) {
    using Launch =
        bool (*)(const float*, const float*, void*, void*, float*,
                 std::uint32_t, std::uint32_t, std::size_t, std::uint32_t,
                 hipStream_t, std::span<float>, void*, void*, void*, void*);
    Launch launch = nullptr;
    if (num_heads == detail::kTiledAttentionQueryHeads && num_kv_heads == detail::kTiledAttentionKvHeads)
      launch = &LaunchVerifyWmmaT<detail::kTiledAttentionQueryHeads, detail::kTiledAttentionKvHeads>;
    else if (!q8 && num_heads == detail::kKatFullAttentionQueryHeads && num_kv_heads == detail::kKatFullAttentionKvHeads)
      launch = &LaunchVerifyWmmaT<detail::kKatFullAttentionQueryHeads, detail::kKatFullAttentionKvHeads>;
    else if (!q8 && num_heads == detail::kMimoFullAttentionQueryHeads && num_kv_heads == detail::kMimoFullAttentionKvHeads)
      launch = &LaunchVerifyWmmaT<detail::kMimoFullAttentionQueryHeads, detail::kMimoFullAttentionKvHeads>;
    else if (!q8 && num_heads == detail::kOrnith122FullAttentionQueryHeads && num_kv_heads == detail::kOrnith122FullAttentionKvHeads)
      launch = &LaunchVerifyWmmaT<detail::kOrnith122FullAttentionQueryHeads, detail::kOrnith122FullAttentionKvHeads>;
    // A row shorter than kVwMinLength stays on the default path wherever it sits in a block, so
    // drafted and plain decoding run every row through the same kernel.
    const std::size_t low = start_pos + 1U >= kVwMinLength
                                ? 0U
                                : (rows < kVwMinLength - 1U - start_pos ? rows : kVwMinLength - 1U - start_pos);
    if (launch == nullptr || low == rows) {
      VwTrace("vw-default", start_pos, rows, low, false, scratch.size());
      return false;
    }
    if (low > 0) {
      LaunchCausalDecodeAttention(
          q, gate, nullptr, nullptr, k_cache_f16, v_cache_f16, out_context,
          layer_idx, start_pos, low, max_context, num_heads, num_kv_heads,
          head_dim, stream, scratch, k_cache_i8, v_cache_i8, k_scale_f16,
          v_scale_f16);
    }
    const std::size_t width = static_cast<std::size_t>(num_heads) * head_dim;
    const bool ok = launch(
        q + low * width, gate != nullptr ? gate + low * width : nullptr,
        k_cache_f16, v_cache_f16, out_context + low * width, layer_idx,
        start_pos + static_cast<std::uint32_t>(low), rows - low, max_context,
        stream, scratch, k_cache_i8, v_cache_i8, k_scale_f16, v_scale_f16);
    VwTrace("vw", start_pos, rows, low, ok, scratch.size());
    return ok;
  }
  if (num_heads == detail::kTiledAttentionQueryHeads && num_kv_heads == detail::kTiledAttentionKvHeads) {
    return LaunchFoldedDecodeT<detail::kTiledAttentionQueryHeads, detail::kTiledAttentionKvHeads>(
        q, gate, k_cache_f16, v_cache_f16, out_context, layer_idx, start_pos, rows, max_context,
        num_heads, num_kv_heads, head_dim, stream, scratch,
        k_cache_i8, v_cache_i8, k_scale_f16, v_scale_f16);
  }
  if (!q8 && num_heads == detail::kKatFullAttentionQueryHeads &&
      num_kv_heads == detail::kKatFullAttentionKvHeads) {
    return LaunchFoldedDecodeT<detail::kKatFullAttentionQueryHeads, detail::kKatFullAttentionKvHeads>(
        q, gate, k_cache_f16, v_cache_f16, out_context, layer_idx, start_pos, rows, max_context,
        num_heads, num_kv_heads, head_dim, stream, scratch);
  }
  // 9B-class qwen35 (16/4), whose split-K decode kernel reads the cache once per query head.
  if (!q8 && num_heads == detail::kMimoFullAttentionQueryHeads &&
      num_kv_heads == detail::kMimoFullAttentionKvHeads) {
    return LaunchFoldedDecodeT<detail::kMimoFullAttentionQueryHeads, detail::kMimoFullAttentionKvHeads>(
        q, gate, k_cache_f16, v_cache_f16, out_context, layer_idx, start_pos, rows, max_context,
        num_heads, num_kv_heads, head_dim, stream, scratch);
  }
  return false;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
