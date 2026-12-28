#ifndef SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_MOE_PREFILL_HPP_
#define SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_MOE_PREFILL_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>

#include "src/models/nemochonk/kernels/rocm/moe.hpp"

/// Latent mixture-of-experts PREFILL: the whole routed path for a chunk of
/// tokens in a handful of wide launches, instead of one workgroup per token.
///
/// Pipeline (every stage on `stream`, in order):
///   1. router GEMM: logits[t][512] = sc * gate_f16 as an f16-operand WMMA
///      GEMM with f32 accumulation over `gate_f16`, the engine's load-time
///      f16 copy of the router gate (the same values the decode router
///      reads). The logits only rank experts; see 2.
///   2. top-10 selection: take the 12 highest-ranked experts per token, redo
///      their dot products with the decode router's f16 math (f32 activations
///      against the f16 gate copy, the decode kernel's lane-strided k
///      accumulation and xor-tree sum), then select, tie-break and weight
///      exactly as the decode router does. When the approximate score margin
///      between ranks 10 and 13 is below 2.5e-3 (so the f16 ranking could
///      have missed a true top-10 expert), all 512 experts are redone
///      exactly instead; the selected ids and weights therefore match the
///      decode router's f16 math exactly.
///   3. stable counting sort of the (token, slot) pairs by expert:
///      histogram, per-expert token bitmap, one-block prefix, scatter.
///      The scatter is deterministic: a pair's sorted position is its
///      expert's offset plus the number of that expert's pairs ordered
///      before it (every token below the pair's token that chose the
///      expert, then every earlier slot of the same token that did), so
///      the within-expert order is ascending (token, slot), a pure
///      function of the routing.
///   4. grouped up GEMM per expert over the sorted pairs: f16 WMMA with f32
///      accumulation, the MXFP4 weights decoded to scaled f16 tiles in
///      registers/LDS (the shared dequantizer's E2M1 code values times the
///      halved E8M0 scale) and z gathered as f16 values.
///      The epilogue applies the clamped squared relu,
///      act(x) = (max(0, 16 * tanh(x / 16)))^2, and stores the hidden
///      activation quantised to int8 with one f32 scale per pair per
///      32-element block, straight into the down GEMM's tiles (no f32 copy
///      of [pairs][4096]).
///   5. grouped down GEMM per expert, f16 output per pair.
///   6. per-token combine: r = sum_slot w[slot] * down_out[pos(slot)] in
///      ascending slot order, then rmsnorm(r) * routed_norm.
///
/// Pairs live in 16-pair WMMA tiles that never span two experts; tiles are
/// allocated per expert in 128-pair groups (8 tiles), so an expert's weights
/// are streamed once per 128-pair group and experts with zero tokens get no
/// tiles at all. Padding pairs are zero-filled, so they contribute exactly
/// zero everywhere.
///
/// Every pointer is a device pointer; launches are asynchronous on
/// `stream`. Launchers return false, launching nothing, on an unusable
/// argument or a launch error. A router id outside [0, 512) is dropped
/// (its pair never enters the sort) rather than indexed.
namespace superroc::models::nemochonk::rocm {

/// Pairs per WMMA token tile / per grouped-GEMM token block.
inline constexpr std::uint32_t kMoePrefillSubTile = 16;
inline constexpr std::uint32_t kMoePrefillPairTile = 128;

// Each live group consumes at least one pair. Each expert can also
// contribute at most one partial group beyond its complete groups.
inline constexpr std::uint32_t MoePrefillGridY(std::size_t pairs) {
  const auto limit = kMoeExperts + pairs / kMoePrefillPairTile;
  return static_cast<std::uint32_t>(pairs < limit ? pairs : limit);
}

/// Device scratch for one MoePrefill call. Carved from one buffer by
/// MoePrefillMakeWork; the caller owns the buffer for the duration of the
/// calls (all launches are stream-ordered, the buffer must simply outlive
/// them).
struct MoePrefillWork {
  float* logits;                ///< [tokens][512] router logits
  std::int32_t* ids;            ///< [tokens][10] selected experts
  float* weights;               ///< [tokens][10] normalised expert weights
  std::int32_t* counts;         ///< [512] pairs per expert
  std::uint32_t* chosen;        ///< [512][ceil(tokens/32)] token-chosen bits
  std::int32_t* off;            ///< [513] exclusive prefix of counts
  std::int32_t* tiles;          ///< [513] exclusive prefix of 128-pair groups
  std::int32_t* token_of_pair;  ///< [pairs] token of each sorted position
  std::int32_t* pos_of_pair;    ///< [pairs] sorted position of (token, slot)
  std::uint8_t* qz;             ///< f16 z, 16-pair tiles, 24 blocks each
  std::uint8_t* qh;             ///< int8 act(up) + f32 scales, 16-pair tiles
  std::uint16_t* down_out;      ///< [pairs][768] f16 down outputs, sorted order
};

/// Device bytes MoePrefill needs for `tokens` tokens. Upper bound over
/// routings (the tile counts depend on the sorted counts).
std::size_t MoePrefillWorkBytes(std::uint32_t tokens);

/// Carves the work pointers out of one device buffer of at least
/// MoePrefillWorkBytes(tokens) bytes. Host-only pointer arithmetic.
MoePrefillWork MoePrefillMakeWork(void* buffer, std::uint32_t tokens);

/// Router: logits GEMM (f16 operands over `gate_f16`, the engine's f16 copy
/// of the router gate, f32 accumulation) then top-10 selection with the
/// decode router's f16 math. `logits` must have room for tokens * 512 floats
/// and is left valid for inspection. `floor` zeroes a slot below that share
/// of its token's routing weight; ids never change. Unset or 0 keeps every
/// byte as today.
bool MoePrefillRouter(const float* sc, const std::uint16_t* gate_f16,
                      const float* bias, float* logits, std::int32_t* ids,
                      float* weights, std::uint32_t tokens, hipStream_t stream,
                      float floor = 0.0f);

/// Router logits stage alone: the f16 WMMA GEMM ([tokens x 3072] x
/// [3072 x 512], f32 accumulation) that ranks the experts. The top-10
/// selection (MoePrefillTopk) re-checks the ranking; the benches time the
/// two stages separately.
bool MoePrefillRouterGemm(const float* sc, const std::uint16_t* gate_f16,
                          float* logits, std::uint32_t tokens,
                          hipStream_t stream);

/// Top-10 selection with the decode router's f16 math over `logits` (the
/// ranking produced by MoePrefillRouterGemm): ids [tokens][10],
/// weights [tokens][10]. `floor` zeroes a slot below that share of its
/// token's routing weight; ids never change. Unset or 0 keeps every byte as
/// today.
bool MoePrefillTopk(const float* sc, const std::uint16_t* gate_f16,
                    const float* bias, const float* logits, std::int32_t* ids,
                    float* weights, std::uint32_t tokens, hipStream_t stream,
                    float floor = 0.0f);

/// Resets the router fallback counter (tokens whose approximate margin was
/// inconclusive and forced the all-512 exact recheck). Diagnostic for the
/// benches; stream-ordered.
bool MoePrefillResetFallbacks(hipStream_t stream);

/// Reads and clears the router fallback counter (device-synchronising).
std::uint32_t MoePrefillReadFallbacks();

/// Rounds a [512][3072] f32 router gate to f16, once at load time; the
/// engine keeps the copy (the decode router reads the same values) and
/// hands it to MoePrefillRouter/MoePrefill.
bool MoePrefillGateToF16(const float* gate_inp, std::uint16_t* gate_f16,
                         hipStream_t stream);

/// Counting sort by expert from `ids`; fills counts/chosen/off/tiles/
/// token_of_pair/pos_of_pair in `work`.
bool MoePrefillSort(const std::int32_t* ids, std::uint32_t tokens,
                    const MoePrefillWork& work, hipStream_t stream);

/// Gathers z[t][768] as f16 into the sorted 16-pair tiles.
bool MoePrefillQuant(const float* z, const MoePrefillWork& work,
                     std::uint32_t tokens, hipStream_t stream);

bool PackExpertPanels(const void* src, void* dst, unsigned rows, unsigned cols,
                      hipStream_t stream);

/// Grouped up GEMM: clamped squared relu as int8 tiles into work.qh. With
/// `rows` the weights stay in registers (MoeRowsKernel): the same bytes.
bool MoePrefillExpertsUp(const void* up_exps, const MoePrefillWork& work,
                         std::uint32_t tokens, hipStream_t stream,
                         bool panel = false, bool rows = false);

/// Grouped down GEMM into work.down_out (per sorted pair, f16).
bool MoePrefillExpertsDown(const void* down_exps, const MoePrefillWork& work,
                           std::uint32_t tokens, hipStream_t stream,
                           bool panel = false, bool rows = false);

/// Weighted combine + rmsnorm * routed_norm into out[t][768].
bool MoePrefillCombine(const MoePrefillWork& work, const float* routed_norm,
                       float* out, std::uint32_t tokens, float eps,
                       hipStream_t stream);

/// The fewest rows a pass must have for SUPERROC_NEMO_PREFILL_MASS to skip
/// experts: `text` (SUPERROC_NEMO_PREFILL_MASS_FROM) where it is a number from
/// 512 to 65536, else 4096.
std::uint32_t MoePrefillSkipFrom(const char* text);

/// The whole layer: router, sort, quantise, up, down, combine. `gate_f16` is
/// the engine's f16 copy of the router gate (MoePrefillGateToF16 at load);
/// `work` must hold MoePrefillWorkBytes(tokens) bytes of device memory.
/// `scored`: the caller has put the ranking of MoePrefillRouterGemm into the
/// work record's logits. Any ranking of that precision gives the same experts
/// and weights, because MoePrefillTopk decides from exact scores. `floor`
/// zeroes a slot below that share of its token's routing weight; ids never
/// change. Unset or 0 keeps every byte as today.
// `between`, when given, queues other work between the experts' two products;
// false from it stops the pass.
bool MoePrefill(const float* sc, const std::uint16_t* gate_f16,
                const float* bias, const float* z, const void* up_exps,
                const void* down_exps, const float* routed_norm, float* out,
                std::uint32_t tokens, float eps, void* work,
                std::size_t work_bytes, hipStream_t stream, bool panel = false,
                bool scored = false, float floor = 0.0f,
                const std::function<bool()>& between = {});

}  // namespace superroc::models::nemochonk::rocm

#endif  // SUPERROC_MODELS_NEMOCHONK_KERNELS_ROCM_MOE_PREFILL_HPP_
