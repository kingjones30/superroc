#pragma once

// Small element-wise kernels the trunk forward needs between the block
// kernels: the q/k/v rows packed into the delta-rule mixer's 16,896-wide
// layout, the indexer query's LayerNorm, the clamped squared ReLU of the dense
// and shared feed-forward branches, and a scalar scale.
//
// Every pointer is a device pointer, every row is float32, and the launches
// are asynchronous on `stream`. A launcher returns false, launching nothing,
// on an unusable argument or a launch error.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::nemochonk::rocm {

/// mixed[t][c] = q[t][c] for c < 3072, k[t][c - 3072] for c < 12288 and
/// v[t][c - 12288] above, i.e. the delta-rule mixer's [q | k | v] row.
///   q [tokens][3072]   k [tokens][9216]   v [tokens][4608]
///   mixed [tokens][16896]                must not alias the inputs
bool QkvPack(const float* q, const float* k, const float* v, float* mixed,
             std::uint32_t tokens, hipStream_t stream);

/// The same [q | k | v] row pack with 16-byte float4 loads and stores. The
/// three widths (3072, 9216, 4608) and the mixed stride (16896) are multiples
/// of 4, so every row base stays 16-byte aligned for any token count.
bool QkvPackVec4(const float* q, const float* k, const float* v, float* mixed,
                 std::uint32_t tokens, hipStream_t stream);

/// out[r][i] = (x[r][i] - mean) * rsqrt(var + eps) * w[i] + b[i], the indexer
/// query's LayerNorm (mean and variance over the row, both in double).
///   x, out [rows][dim]   w, b [dim]
bool LayerNorm(const float* x, const float* w, const float* b, float* out,
               std::uint32_t rows, std::uint32_t dim, float eps,
               hipStream_t stream);

/// x[i] = relu(limit * tanh(x[i] / limit))^2, in place. `count` is the flat
/// element count of the buffer.
bool ClampedSquaredRelu(float* x, std::uint64_t count, float limit,
                        hipStream_t stream);

/// The same in-place activation, and out[i] receives the activated value
/// rounded to F16 (exactly ClampedSquaredRelu followed by FloatToFp16, in one
/// pass over x). `count` is the flat element count.
bool ClampedSquaredReluToFp16(float* x, __half* out, std::uint64_t count,
                              float limit, hipStream_t stream);

/// x[i] *= scale, in place.
bool Scale(float* x, std::uint64_t count, float scale, hipStream_t stream);

/// F32 -> F16 round-to-nearest-even conversion (the same value as
/// FloatToFp16), eight elements per thread: two 16-byte float loads and one
/// 16-byte half store. `count` must be a multiple of 8 and `x`, `out` 16-byte
/// aligned; callers fall back to FloatToFp16 otherwise.
bool CastToFp16Vec8(const float* x, __half* out, std::uint64_t count,
                    hipStream_t stream);

}  // namespace superroc::models::nemochonk::rocm
