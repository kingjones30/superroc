#pragma once
// Routed expert projections on quantized weights (the GGUF types listed
// at superroc_kq_routed_f16) for wide
// batches, F16 activations and output, F16 matrix cores with F32
// accumulation. It takes the same compacted (expert, token tile) map, row
// indices and F16 rows as the routed F16 GEMMs, so a stock Q4_K_M file's
// down experts can run on that route (SUPERROC_FN_KQ_EXPERTS).
//
// Weights are decoded in F32 exactly as the reference dequantization spells
// it (Q4_K: d * sc * q - dmin * m; Q6_K: d * sc * (q - 32)) and rounded to
// F16 once.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// Only the launch argument carries this bit. The tensor keeps its source type.
inline constexpr int kKqPacked16 = 1 << 16;

extern "C" {

/// out[rows_out[b + c]][0..m) = W_e x[rows_in[b + c]] for every compacted
/// row c of every listed tile (expert e = tile & 0xFFFF, token tile
/// tile >> 16 of `tile_rows` rows; b = pad_bounds[e]). Rows with a negative
/// index are skipped. qtype is the GGUF type (2 = Q4_0, 3 = Q4_1,
/// 6 = Q5_0, 7 = Q5_1, 8 = Q8_0, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K,
/// 20 = IQ4_NL, 23 = IQ4_XS, 39 = MXFP4, 40 = NVFP4).
/// Returns 0, or 1 when the shape is not served (nothing queued).
int superroc_kq_routed_f16(int qtype, const void* w, const __half* x,
                           const std::int32_t* tiles, std::uint32_t n_tiles,
                           std::uint32_t tile_rows,
                           const std::int32_t* pad_bounds,
                           const std::int32_t* rows_in,
                           const std::int32_t* rows_out, __half* out,
                           std::size_t m, std::size_t k, hipStream_t stream);

/// Same-type gate and up on 128-row tiles. Live output slots must cover
/// [0, rows). gate_scratch and out each hold rows * m halves. SwiGLU uses
/// FP32 arithmetic and replaces the up projection in out.
/// Device-built maps may pad the tile list with -1.
int superroc_kq_routed_pair_f16(
    int qtype, const void* gate, const void* up, const __half* x,
    const std::int32_t* tiles, std::uint32_t n_tiles,
    const std::int32_t* pad_bounds, const std::int32_t* rows_in,
    const std::int32_t* rows_out, __half* out, std::size_t m, std::size_t k,
    hipStream_t stream, __half* gate_scratch, std::size_t rows);

/// superroc_kq_routed_f16 with the weights decoded into registers (no
/// weight LDS): tile_rows 32 or 64, every expert's tiles of that height.
/// The same bits as superroc_kq_routed_f16. Returns 0, or 1 when the shape
/// is not served (nothing queued).
int superroc_kq_routed_reg_f16(int qtype, const void* w, const __half* x,
                               const std::int32_t* tiles, std::uint32_t n_tiles,
                               std::uint32_t tile_rows,
                               const std::int32_t* pad_bounds,
                               const std::int32_t* rows_in,
                               const std::int32_t* rows_out, __half* out,
                               std::size_t m, std::size_t k,
                               hipStream_t stream);

/// superroc_kq_routed_f16 with a per-expert output scale: output row
/// values are multiplied by expert_scale[e] (e = the tile's expert)
/// before the F16 store. expert_scale is F32 [experts] and may be null,
/// in which case the bits are the same as superroc_kq_routed_f16.
int superroc_kq_routed_scaled_f16(
    int qtype, const void* w, const __half* x, const std::int32_t* tiles,
    std::uint32_t n_tiles, std::uint32_t tile_rows,
    const std::int32_t* pad_bounds, const std::int32_t* rows_in,
    const std::int32_t* rows_out, __half* out, std::size_t m, std::size_t k,
    const float* expert_scale, hipStream_t stream);

/// superroc_kq_routed_reg_f16 with a per-expert output scale (see
/// superroc_kq_routed_scaled_f16). Null gives the same bits as
/// superroc_kq_routed_reg_f16.
int superroc_kq_routed_reg_scaled_f16(
    int qtype, const void* w, const __half* x, const std::int32_t* tiles,
    std::uint32_t n_tiles, std::uint32_t tile_rows,
    const std::int32_t* pad_bounds, const std::int32_t* rows_in,
    const std::int32_t* rows_out, __half* out, std::size_t m, std::size_t k,
    const float* expert_scale, hipStream_t stream);

/// The kernels that can run a list of 64-row expert tiles. All give the same
/// bits; the measured choice depends on the rows an expert gets. 0: 64-row
/// tile kernel; 1: 64-row register kernel; 2: 32-row register kernel (experts
/// of at most 32 rows); 3: 16-row tile kernel (at most 16 rows).
/// max_rows is the largest number of rows any listed expert gets.
int superroc_kq_routed_form(int qtype, std::uint32_t max_rows, std::size_t m,
                            std::size_t k);

/// superroc_kq_routed_scaled_f16 on a 64-row tile list, launched in the form
/// superroc_kq_routed_form names. bounds are the exact bucket starts (no
/// padding): row lists hold bounds[experts] entries. When k is not a multiple
/// of 256, x needs room for 256 more values behind its last row: the register
/// kernels read a row in pieces of 256 (what they read there is not used).
/// Returns 0, or 1 when the shape is not served (nothing queued).
int superroc_kq_routed_step_f16(int qtype, const void* w, const __half* x,
                                const std::int32_t* tiles,
                                std::uint32_t n_tiles, std::uint32_t max_rows,
                                const std::int32_t* bounds,
                                const std::int32_t* rows_in,
                                const std::int32_t* rows_out, __half* out,
                                std::size_t m, std::size_t k,
                                const float* expert_scale, hipStream_t stream);

/// SUPERROC_STOCK_EXPERTS_FORMS (default 1): 0 keeps stock experts on the
/// 64-row tile kernel with bucket lists padded to whole tiles.
int superroc_kq_routed_forms_on(void);

/// Dense rows: out[t][0..m) = W x[t] (F32 out) for t < n, x F16 [n][k].
/// Returns 0, or 1 when the shape is not served (nothing queued).
int superroc_kq_dense_f16(int qtype, const void* w, const __half* x, float* out,
                          std::size_t n, std::size_t m, std::size_t k,
                          hipStream_t stream);

/// Whether superroc_kq_routed_f16 serves this shape (no launch).
int superroc_kq_routed_supported(int qtype, std::uint32_t tile_rows,
                                 std::size_t m, std::size_t k);

/// Host reference of one weight row (for tests): the F16 values the kernel
/// multiplies, as floats.
void superroc_kq_decode_row_host(int qtype, const void* row, std::size_t k,
                                 float* out);

/// Tests: 1 launches the eight-row-group layout with separate LDS buffers
/// (the first version), which must give the same bits; 0 the default.
void superroc_kq_reference_layout(int on);

/// Tests and benches: 0 multiplies every token fragment of a tile (the
/// behaviour before the dead-row skip), 1 the default skip.
void superroc_kq_skip_dead(int on);

/// Tests and benches: 0 runs the K loop one stage at a time (sub-block
/// index at run time), 1 the default superblock-unrolled loop.
void superroc_kq_superblock(int on);

/// Tests and benches: how the superblock loop fetches weight bytes: 1 one
/// stage ahead, 2 two stages ahead, 3 (default) one stage ahead with each
/// byte of a superblock loaded once.
void superroc_kq_fetch_mode(int mode);

/// Tests and benches: 1 runs Q5_K and IQ4_XS 64-row register tiles on the
/// kernel that loads the weights ahead, 0 on the older one; any other value
/// restores the default (SUPERROC_FN_KQ_REG_AHEAD).
void superroc_kq_reg_ahead(int on);

/// Tests and benches: the form superroc_kq_routed_step_f16 launches (0 to 3,
/// kept only where the rows fit it), -1 the measured choice.
void superroc_kq_force_form(int form);

/// Tests and benches: 0 or 1 in place of SUPERROC_STOCK_EXPERTS_FORMS; any
/// other value restores the environment's setting.
void superroc_kq_set_forms(int on);

/// Tests and benches: force the dense token tile (64, 128 or 256); any other
/// value restores the automatic choice.
void superroc_kq_dense_tile(int tile);

/// Tests: the tile the automatic choice picks for this dense launch (the
/// same arguments superroc_kq_dense_f16 takes, plus the quantization).
int superroc_kq_dense_tile_pick(int qtype, std::size_t n, std::size_t m,
                                std::size_t k);

}  // extern "C"
