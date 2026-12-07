#pragma once
// Routed expert projections on K-quant weights (Q4_K, Q6_K) for wide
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

extern "C" {

/// out[rows_out[b + c]][0..m) = W_e x[rows_in[b + c]] for every compacted
/// row c of every listed tile (expert e = tile & 0xFFFF, token tile
/// tile >> 16 of `tile_rows` rows; b = pad_bounds[e]). Rows with a negative
/// index are skipped. qtype is the GGUF type (12 = Q4_K, 14 = Q6_K).
/// Returns 0, or 1 when the shape is not served (nothing queued).
int superroc_kq_routed_f16(int qtype, const void* w, const __half* x,
                           const std::int32_t* tiles, std::uint32_t n_tiles,
                           std::uint32_t tile_rows,
                           const std::int32_t* pad_bounds,
                           const std::int32_t* rows_in,
                           const std::int32_t* rows_out, __half* out,
                           std::size_t m, std::size_t k, hipStream_t stream);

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

/// Tests and benches: force the dense token tile (64, 128 or 256); any other
/// value restores the automatic choice.
void superroc_kq_dense_tile(int tile);

/// Tests: the tile the automatic choice picks for this dense launch (the
/// same arguments superroc_kq_dense_f16 takes, plus the quantization).
int superroc_kq_dense_tile_pick(int qtype, std::size_t n, std::size_t m,
                                std::size_t k);

}  // extern "C"
