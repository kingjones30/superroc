#pragma once
// Half-precision matrix-core route of the prompt pass.
//
// The dense projections and the routed experts of a pass run on the shared
// F16 matrix kernels over F16 activation rows: the 4-bit weights are decoded
// in registers and every output accumulates in F32 over the whole row, in an
// order that depends neither on the pass size nor on a token's place in it.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ling3 {

/// Scratch of the route, sized once for `cap` tokens. Device pointers.
struct Prefill16 {
  int cap{0};
  int n_used{0};
  int n_expert{0};
  int hidden{0};
  int n_ff_max{0};
  __half* x{nullptr};       ///< [cap][hidden] the rows every projection reads
  __half* inner{nullptr};   ///< [cap][inner] input of the attention output
  __half* h{nullptr};       ///< gated activations, one row per (token, slot)
  __half* down{nullptr};    ///< [cap * (n_used + 1)][hidden] partial results
  __half* router{nullptr};  ///< [n_expert][hidden] F32 weights narrowed
  float* logits{nullptr};   ///< [cap][n_expert]
  std::uint32_t* counts{nullptr};  ///< per expert, then one fault word
  std::int32_t* bounds{nullptr};
  std::int32_t* cursors{nullptr};
  std::int32_t* rows_token{nullptr};
  std::int32_t* rows_slot{nullptr};
  std::int32_t* tiles{nullptr};
  std::int32_t* one_rows{nullptr};   ///< [cap] 0, 1, 2, ...
  std::int32_t* one_tiles{nullptr};  ///< every 128-row tile of one matrix
  std::int32_t* one_bounds{nullptr};
  std::vector<std::uint32_t> host_counts;
  std::vector<std::int32_t> host_tiles;
  int one_n{0};  ///< the row count one_bounds holds
  std::vector<void*> allocs;
};

/// Bytes Prefill16New allocates for these sizes.
std::size_t prefill16_bytes(int cap, int n_used, int n_expert, int hidden,
                            int inner, int n_ff, int n_ff_dense);
/// Null when memory is short or hidden is not 2,560. n_ff: the routed experts'
/// width; n_ff_dense: the widest plain gated layer.
Prefill16* prefill16_new(int cap, int n_used, int n_expert, int hidden,
                         int inner, int n_ff, int n_ff_dense);
void prefill16_free(Prefill16* s) noexcept;

/// Whether the route decodes a tensor of this type (the two 4-bit forms).
bool prefill16_type(int type);

/// F16 copy of `count` floats.
void prefill16_narrow(const float* x, __half* out, std::size_t count,
                      hipStream_t stream);
/// y [n][rows] = w [rows][k] * x [n][k].
bool prefill16_dense(int type, const void* w, const __half* x, float* y, int n,
                     int rows, int k, hipStream_t stream);

/// y [n][rows] = w [rows][hidden] * s->x for the narrow F32 projections, with
/// F16 factors. At most n_expert rows.
bool prefill16_dense_f32(Prefill16* s, const float* w, float* y, int n,
                         int rows, hipStream_t stream);

/// prefill16_dense with F16 results; false without a launch for short passes
/// and narrow shapes (Fp4DenseHalfGemm).
bool prefill16_dense_half(int type, const void* w, const __half* x, __half* y,
                          int n, int rows, int k, hipStream_t stream);

/// Whether prefill16_route covers this split of the experts into groups.
bool prefill16_groups(int n_expert, int n_used, int n_groups, int n_group_used);

/// The router over the n rows of s->x: w [n_expert][hidden], the experts in
/// n_groups equal groups of which n_group_used take part (1 and 1: all of
/// them). The logits have F16 factors and F32 sums; from them the choice is
/// ling3_route_batch's: a row in which scores of the kept experts or groups
/// are equal goes through the same sorting network. ids, weights and rc have
/// ling3_route_batch's layout. False when the shape is not covered.
bool prefill16_route(Prefill16* s, const float* w, const float* bias, int n,
                     int n_groups, int n_group_used, float scale, bool norm,
                     int* ids, float* weights, int* rc, hipStream_t stream);

/// One gated layer over all n rows of s->x: down(min(silu(gate), limit) *
/// clamp(up, limit)). The result stays in s->down as the (n_used)-th block
/// of rows [cap * n_used + t]; prefill16_sum adds it in.
bool prefill16_gated(Prefill16* s, int type, const void* gate, const void* up,
                     int down_type, const void* down, int n, int n_ff,
                     float limit, hipStream_t stream);

/// The routed experts over the n rows of s->x. ids and weights are
/// [n][n_used], rc one word per token. The per-slot results go to s->down.
/// Waits once for the expert counts. A router fault or an expert id out of
/// range returns false with *fault set.
bool prefill16_experts(Prefill16* s, int type, const void* gate, const void* up,
                       int down_type, const void* down, const int* ids,
                       const int* rc, int n, int n_ff, float limit, bool* fault,
                       hipStream_t stream);

/// sum [n][hidden] = x + add (add and sum may be null); norm = the RMS norm of
/// that row times gamma, in F16. norm may be the rows of `add`'s reader only,
/// not `add` itself.
void prefill16_norm(const float* x, const __half* add, const float* gamma,
                    float eps, float* sum, __half* norm, int n,
                    hipStream_t stream);

/// y [n][hidden] = residual (when not null) + the sum over the slots of
/// weights * s->down, in slot order (when `routed`) + the plain gated layer's
/// rows (when `plain`). With gamma also norm, as in prefill16_norm.
void prefill16_sum(const Prefill16* s, const float* weights, bool routed,
                   bool plain, const float* residual, const float* gamma,
                   float eps, float* y, __half* norm, int n,
                   hipStream_t stream);

}  // namespace ling3
