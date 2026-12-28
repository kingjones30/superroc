// gemma4_moe.hpp — router and GELU feed-forward operators of gemma4
// (PHASE2-SPEC 3.2-3.3).
//
// Owner: the MoE lane. The functions below are the contract the executor
// calls; gemma4_moe.hip carries their implementations (which may wrap
// shared kernels in src/core/rocm_fp4 and src/models/qwen through new
// template instances; the old entry points stay bit-identical).
//
// GELU is the tanh form in f32: gelu(x) = 0.5 x (1 + tanhf(0.7978845608 x
// (1 + 0.044715 x^2))). Rows are row-major f32.

#ifndef SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_MOE_HPP_
#define SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_MOE_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/rocm_fp4/grid_tile.hpp"
#include "src/models/gemma4/hip/gemma4_kernels.hpp"

namespace superroc::models::gemma4::gpu {

/// Routing of n_rows rows (3.2). logits [n][n_expert] f32 (the F32 router
/// product, computed by the caller); per row: softmax over n_expert, the
/// n_used largest probabilities in descending order (ties: lower id),
/// w = p / max(sum of the selected p, 6.103515625e-5), then w *= scale[id]
/// once. ids [n][n_used], weights [n][n_used].
Gemma4Status Gemma4RouteRows(const float* logits, const float* expert_scale,
                             std::uint32_t n_rows, std::uint32_t n_expert,
                             std::uint32_t n_used, std::int32_t* ids,
                             float* weights, hipStream_t stream);

/// Routed experts of ONE row (3.3a): gate_up holds 2 * n_ff rows per expert
/// (rows 0 .. n_ff-1 gate, n_ff .. 2 n_ff-1 up), down n_ff -> k.
/// y[k] = sum over the n_used slots in slot order of weights[s] *
/// down_e(gelu(gate_e x) * up_e x). WRITES y.
Gemma4Status Gemma4ExpertGeluDecode(Gemma4WeightType type, const void* gate_up,
                                    const void* down, const float* x,
                                    const std::int32_t* ids,
                                    const float* weights, std::uint32_t n_used,
                                    std::uint32_t n_expert, std::uint32_t k,
                                    std::uint32_t n_ff, float* y,
                                    hipStream_t stream);

/// The same for n_rows rows (3.3b): x [n][k], ids / weights [n][n_used],
/// y [n][k]. n_rows <= 16384. `f16`: passes of 128 rows and more run the
/// experts on half-precision rows (LaunchGeluMoeRoutedF16) where the shape
/// allows it.
Gemma4Status Gemma4ExpertGeluPrefill(
    Gemma4WeightType type, const void* gate_up, const void* down,
    const float* x, const std::int32_t* ids, const float* weights,
    std::uint32_t n_rows, std::uint32_t n_used, std::uint32_t n_expert,
    std::uint32_t k, std::uint32_t n_ff, float* y, hipStream_t stream,
    bool f16 = false, const __half* x_half = nullptr);

/// Routed experts of n_rows rows (1..16) reading each distinct expert once
/// per chunk of up to 8 rows: x [n][k], ids / weights [n][n_used],
/// y [n][k]. Every row is bit-identical to Gemma4ExpertGeluDecode of that
/// row. kBadArgument (nothing queued) when the geometry is not covered, so
/// the caller can fall back to the per-row entry.
Gemma4Status Gemma4ExpertGeluVerify(
    Gemma4WeightType type, const void* gate_up, const void* down,
    const float* x, const std::int32_t* ids, const float* weights,
    std::uint32_t n_rows, std::uint32_t n_used, std::uint32_t n_expert,
    std::uint32_t k, std::uint32_t n_ff, float* y, hipStream_t stream);

/// Dense GELU feed-forward of n_rows rows (1..16) reading gate, up and down
/// once per chunk of up to 8 rows: x [n][k], y [n][k]. Every row is
/// bit-identical to Gemma4DenseGeluDecode of that row on the expert kernels
/// (8-bit weights, or GEMMA4_DENSE_PATH=expert). kBadArgument (nothing queued)
/// when the geometry is not covered.
Gemma4Status Gemma4DenseGeluVerify(Gemma4WeightType type, const void* gate,
                                   const void* up, const void* down,
                                   const float* x, std::uint32_t n_rows,
                                   std::uint32_t k, std::uint32_t n_ff,
                                   float* y, hipStream_t stream);

/// Dense GELU feed-forward of one row (3.3c): y = down(gelu(gate x) * up x);
/// gate and up are separate [n_ff][k] matrices, down [k][n_ff]. WRITES y.
Gemma4Status Gemma4DenseGeluDecode(Gemma4WeightType type, const void* gate,
                                   const void* up, const void* down,
                                   const float* x, std::uint32_t k,
                                   std::uint32_t n_ff, float* y,
                                   hipStream_t stream);

/// The same for n_rows rows (3.3c): x [n][k], y [n][k], n_rows <= 16384.
/// f16 opts into the F16-activation route (SUPERROC_G4_F16_PROMPT=2): the
/// input and the GELU output are cast F32 -> F16 into f16 (f16_row halves
/// per row, >= max(k, n_ff); the two casts reuse it in stream order) and
/// the three projections run as F16 dense GEMMs on the caller's stream,
/// with no q8_quant and no null-stream drains; null keeps today's code.
/// kernel_mode (SUPERROC_G4_F16_KERNEL, read by the engine): 1 = split, 2 =
/// split2 — the projections use Fp4DenseRegF16Gemm (the register-weight
/// tile) when n_rows, m and k are whole tile multiples, else the dense
/// kernel; 0 or any other value = the dense kernel everywhere.
/// down_order (SUPERROC_G4_DOWN_ORDER, read by the engine) is the GridTile
/// launch order the down-type projections (k > m) take, on the register tile
/// as well as on the dense kernel; kTokGroupDefault = the launcher's own
/// order.
Gemma4Status Gemma4DenseGeluPrefill(
    Gemma4WeightType type, const void* gate, const void* up, const void* down,
    const float* x, std::uint32_t n_rows, std::uint32_t k, std::uint32_t n_ff,
    float* y, hipStream_t stream, __half* f16 = nullptr,
    std::size_t f16_row = 0, int kernel_mode = 0,
    std::uint32_t down_order =
        ::superroc::models::qwen38_flash_next::rocm::kTokGroupDefault);

/// `y` [n][m] = `x` [n][k] through the 4-bit matrix `w`, both in halves. A row
/// has the same bits in a pass of any length; a short pass takes the product in
/// floats first, into `wide` [n][m].
bool Gemma4HalfGemm(const void* w, const __half* x, __half* y, float* wide,
                    std::uint32_t n_rows, std::uint32_t m, std::uint32_t k,
                    bool fast, hipStream_t stream);

/// Dense GELU feed-forward of `n_rows` rows on half-precision activations:
/// `x` [n][k] halves, `h` [n][n_ff] halves, `y` [n][k] halves; `wide` as in
/// Gemma4HalfGemm. A declined product returns kLaunchFailed.
Gemma4Status Gemma4DenseGeluPrefillHalf(Gemma4WeightType type, const void* gate,
                                        const void* up, const void* down,
                                        const __half* x, std::uint32_t n_rows,
                                        std::uint32_t k, std::uint32_t n_ff,
                                        __half* h, __half* y, float* wide,
                                        hipStream_t stream);

/// Takes what Gemma4DenseGeluPrefill needs for `n_rows` rows now. False when
/// it does not fit; the pass then asks for it. Weights of a type the pass does
/// not take need nothing.
bool Gemma4ReserveDensePrefill(Gemma4WeightType type, std::uint32_t n_rows,
                               std::uint32_t k, std::uint32_t n_ff);

}  // namespace superroc::models::gemma4::gpu

#endif  // SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_MOE_HPP_
