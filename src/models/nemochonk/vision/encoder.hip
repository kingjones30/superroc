#include <hip/hip_fp16.h>
#include "src/models/nemochonk/vision/encoder.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <list>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/nemochonk/vision/fused_attention.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace superroc::models::nemochonk::vision {
namespace {

using Bf16 = float;

constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kHeadDim = kHidden / kHeads;
constexpr std::uint32_t kFfn = 6144;
constexpr std::uint32_t kLayers = 30;
constexpr std::uint32_t kPatchDim = 3 * kPatchSize * kPatchSize;
constexpr std::uint32_t kMergeWidth = kHidden * kMergeSize * kMergeSize;
/// Patches along the longest edge: the positions of the rotary table.
constexpr std::uint32_t kMaxEdgePatches = kFullEdge / kPatchSize;
constexpr std::uint32_t kThreads = 256;
/// Rows of one projection GEMM. Every projection works row by row, so the
/// block size only bounds the scratch.
constexpr std::uint32_t kProjectionRows = 2048;
/// Query rows of one attention pass.
constexpr std::uint32_t kAttentionRows = 128;

// The runtime keeps the last error of a thread until somebody reads it, and
// the launch checks of the language model read it. An error reported here must
// not fail the next request on this thread too, so both take it along.
void Check(hipError_t error) {
  if (error == hipSuccess)
    return;
  (void)hipGetLastError();
  throw std::runtime_error(std::string("image tower: ") +
                           hipGetErrorString(error));
}
void CheckBlas(hipblasStatus_t status) {
  if (status == HIPBLAS_STATUS_SUCCESS)
    return;
  (void)hipGetLastError();
  throw std::runtime_error("image tower: hipBLAS status " +
                           std::to_string(status));
}
void CheckLaunch() {
  if (::superroc::hip_check::LaunchFailed())
    throw std::runtime_error("image tower: a kernel launch failed");
}

bool UseFusedVision() {
  static const bool enabled = [] {
    const char* value = core::GetEnv("SUPERROC_VISION_FUSED");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

enum class Stage { Patches, Norms, Qkv, Layout, Attention, Out, Ffn, Gate, Merger, End };

class VisionTimer {
 public:
  explicit VisionTimer(hipStream_t stream) : stream_(stream) {
    const char* value = core::GetEnv("SUPERROC_NEMOCHONK_VISION_TIMING");
    enabled_ = value && std::strcmp(value, "1") == 0;
  }
  VisionTimer(const VisionTimer&) = delete;
  VisionTimer& operator=(const VisionTimer&) = delete;
  ~VisionTimer() {
    for (const auto& mark : marks_)
      if (mark.event)
        (void)hipEventDestroy(mark.event);
  }

  void Begin(Stage stage) {
    if (!enabled_)
      return;
    if (used_ == marks_.size()) {
      marks_.emplace_back();
      Check(hipEventCreate(&marks_.back().event));
    }
    auto& mark = marks_[used_++];
    mark.stage = stage;
    Check(hipEventRecord(mark.event, stream_));
  }

  // Reuse the events after the stream has finished each block.
  void Collect() {
    for (std::size_t i = 1; i < used_; ++i) {
      const auto& start = marks_[i - 1];
      float ms = 0;
      Check(hipEventElapsedTime(&ms, start.event, marks_[i].event));
      totals_[static_cast<std::size_t>(start.stage)] += ms;
    }
    used_ = 0;
  }

  void Print(std::uint32_t patches) const {
    if (!enabled_)
      return;
    double sum = 0;
    for (double ms : totals_)
      sum += ms;
    const auto& [patch, norms, qkv, layout, attention, out, ffn, gate, merger] = totals_;
    std::fprintf(stderr,
                 "nemochonk_vision patches=%u patches_ms=%.3f norms_ms=%.3f "
                 "qkv_ms=%.3f layout_ms=%.3f attention_ms=%.3f out_ms=%.3f "
                 "ffn_ms=%.3f gate_ms=%.3f merger_ms=%.3f sum_ms=%.3f\n",
                 patches, patch, norms, qkv, layout, attention, out, ffn, gate,
                 merger, sum);
  }

 private:
  struct Mark {
    hipEvent_t event{};
    Stage stage{};
  };
  hipStream_t stream_;
  bool enabled_;
  std::vector<Mark> marks_;
  std::size_t used_{};
  std::array<double, static_cast<std::size_t>(Stage::End)> totals_{};
};

struct Allocation {
  void* data{nullptr};
  Allocation() = default;
  explicit Allocation(std::size_t bytes) {
    // Weights and scratch: in the device heap while its reserve permits.
    Check(superroc::hip::AllocateDevice(&data, bytes));
  }
  ~Allocation() {
    if (data != nullptr)
      (void)hipFree(data);
  }
  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
  Allocation(Allocation&& other) noexcept
      : data(std::exchange(other.data, nullptr)) {}
  Allocation& operator=(Allocation&& other) noexcept {
    std::swap(data, other.data);
    return *this;
  }
  template<class T>
  [[nodiscard]] T* As() const {
    return static_cast<T*>(data);
  }
};

/// Host to device through one bounded pinned buffer. Async copies from file
/// or heap pages would leave those pages registered with the driver, and
/// moving them later can evict the text queues.
class PinnedUpload {
public:
  PinnedUpload(hipStream_t stream, std::size_t bytes)
      : capacity_(std::min(bytes, kMaxBytes)), stream_(stream) {
    Check(allocations_.Allocate(&data_, capacity_));
  }
  void Copy(void* destination, const void* source, std::size_t bytes) {
    auto* out = static_cast<std::byte*>(destination);
    const auto* in = static_cast<const std::byte*>(source);
    for (std::size_t offset = 0; offset < bytes;) {
      const auto count = std::min(capacity_, bytes - offset);
      std::memcpy(data_, in + offset, count);
      Check(hipMemcpyAsync(out + offset, data_, count, hipMemcpyHostToDevice,
                           stream_));
      Check(hipStreamSynchronize(stream_));
      offset += count;
    }
  }
  static constexpr std::size_t kMaxBytes = std::size_t{16} << 20;

private:
  superroc::hip::HostAllocations allocations_;
  void* data_{nullptr};
  std::size_t capacity_;
  hipStream_t stream_;
};

std::uint32_t Blocks(std::size_t elements) {
  return static_cast<std::uint32_t>((elements + kThreads - 1) / kThreads);
}

// ------------------------------------------------------------------ kernels

// Query heads have a full patch stride. Probabilities use the compact
// query tile stride. The 2x2 merge guarantees four-float vector alignment.
// All sums use FP32 and the edge threads still participate in both barriers.
static_assert(kHeadDim == 128 && kMergeSize == 2);
// The two image attention products share the same 128-channel head layout.
// Each 16x16 block accumulates one 64x64 output tile entirely in FP32.
template<bool Score>
__global__ void ImageProduct(const float* __restrict__ a,
                             const float* __restrict__ b, float* __restrict__ c,
                             unsigned m, unsigned n, unsigned inner,
                             unsigned patches) {
  __shared__ float left[16][68], right[16][68];
  const unsigned t = threadIdx.x, x = t % 16, y = t / 16;
  const unsigned col = blockIdx.x * 64, row = blockIdx.y * 64;
  a += blockIdx.z * patches * 128;
  b += blockIdx.z * (Score ? patches : n) * inner;
  c += blockIdx.z * n * m;
  float acc[4][4] = {};
  for (unsigned k = 0; k < inner; k += 16) {
    const unsigned r = t / 4, d = (t % 4) * 4;
    const float4 bv =
        row + r < n && k + d < inner
            ? *reinterpret_cast<const float4*>(b + (row + r) * inner + k + d)
            : float4{};
    right[d][r] = bv.x;
    right[d + 1][r] = bv.y;
    right[d + 2][r] = bv.z;
    right[d + 3][r] = bv.w;
    if constexpr (Score) {
      const float4 av =
          col + r < m
              ? *reinterpret_cast<const float4*>(a + (col + r) * 128 + k + d)
              : float4{};
      left[d][r] = av.x;
      left[d + 1][r] = av.y;
      left[d + 2][r] = av.z;
      left[d + 3][r] = av.w;
    } else {
      const float4 av = k + y < inner ? *reinterpret_cast<const float4*>(
                                            a + (k + y) * 128 + col + x * 4)
                                      : float4{};
      left[y][x * 4] = av.x;
      left[y][x * 4 + 1] = av.y;
      left[y][x * 4 + 2] = av.z;
      left[y][x * 4 + 3] = av.w;
    }
    __syncthreads();
#pragma unroll
    for (unsigned z = 0; z < 16; ++z) {
#pragma unroll
      for (unsigned i = 0; i < 4; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
          acc[i][j] =
              fmaf(right[z][y + i * 16], left[z][x + j * 16], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (unsigned i = 0; i < 4; ++i)
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      if (row + y + i * 16 < n && col + x + j * 16 < m)
        c[(row + y + i * 16) * m + col + x + j * 16] = acc[i][j];
}

// Convert a fallback matrix in place on the same stream as its products.
__global__ void HalfToBf16(std::uint16_t* values, std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * kThreads + threadIdx.x;
  if (i >= count)
    return;
  __half half = __ushort_as_half(values[i]);
  const std::uint32_t bits = __float_as_uint(__half2float(half));
  values[i] = static_cast<std::uint16_t>(
      (bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

// Patch rows in raster order; the elements of a patch are channel, row,
// column, the order of the convolution's weights.
__global__ void Patchify(const float* pixels, float* patches,
                         std::uint32_t grid_width, std::uint32_t count) {
  const std::uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= count * kPatchDim)
    return;
  const std::uint32_t patch = i / kPatchDim;
  const std::uint32_t element = i % kPatchDim;
  const std::uint32_t channel = element / (kPatchSize * kPatchSize);
  const std::uint32_t inside = element % (kPatchSize * kPatchSize);
  const std::uint32_t y =
      patch / grid_width * kPatchSize + inside / kPatchSize;
  const std::uint32_t x =
      patch % grid_width * kPatchSize + inside % kPatchSize;
  const float mean = channel == 0   ? kImageMean[0]
                     : channel == 1 ? kImageMean[1]
                                    : kImageMean[2];
  const float deviation = channel == 0   ? kImageStd[0]
                          : channel == 1 ? kImageStd[1]
                                         : kImageStd[2];
  patches[i] =
      (pixels[(y * grid_width * kPatchSize + x) * 3 + channel] / 255.0F -
       mean) /
      deviation;
}

// One block per row: x / sqrt(mean(x^2) + 1e-5) * weight.
template<class Out>
__global__ void RmsNorm(const float* input, const float* weight, Out* output) {
  const float* in = input + std::size_t{blockIdx.x} * kHidden;
  Out* out = output + std::size_t{blockIdx.x} * kHidden;
  constexpr std::uint32_t kEach = kHidden / kThreads;
  __shared__ float reduce[kThreads];
  float values[kEach];
  float sum = 0.0F;
#pragma unroll
  for (std::uint32_t j = 0; j < kEach; ++j) {
    values[j] = in[threadIdx.x + j * kThreads];
    sum += values[j] * values[j];
  }
  reduce[threadIdx.x] = sum;
  __syncthreads();
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(reduce[0] / static_cast<float>(kHidden) + 1e-5F);
#pragma unroll
  for (std::uint32_t j = 0; j < kEach; ++j) {
    const std::uint32_t at = threadIdx.x + j * kThreads;
    out[at] = Out(values[j] * scale * weight[at]);
  }
}

// [rows][2048] projections to [heads][patches][128]. With a table, pairs of
// neighbours rotate: the first 32 pairs of a head by the patch's row, the
// other 32 by its column. table[position][2 * harmonic] = {cos, sin}.
template<typename Out>
__global__ void HeadLayout(const float* input, const float2* table,
                           Out* output, std::uint32_t begin,
                           std::uint32_t rows, std::uint32_t patches,
                           std::uint32_t grid_width) {
  const std::uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= rows * (kHidden / 2))
    return;
  const std::uint32_t row = i / (kHidden / 2);
  const std::uint32_t pair = i % (kHidden / 2);
  const std::uint32_t head = pair / (kHeadDim / 2);
  const std::uint32_t harmonic = pair % (kHeadDim / 2);
  const std::uint32_t patch = begin + row;
  float a = input[std::size_t{row} * kHidden + pair * 2];
  float b = input[std::size_t{row} * kHidden + pair * 2 + 1];
  if (table != nullptr) {
    const std::uint32_t position = harmonic < kHeadDim / 4
                                       ? patch / grid_width
                                       : patch % grid_width;
    const float2 turn = table[position * (kHeadDim / 2) + harmonic];
    const float rotated = a * turn.x - b * turn.y;
    b = a * turn.y + b * turn.x;
    a = rotated;
  }
  const std::size_t target =
      (std::size_t{head} * patches + patch) * kHeadDim + harmonic * 2;
  if constexpr (std::is_same_v<Out, std::uint16_t>) {
    const __half x = __float2half_rn(fminf(65504.0F, fmaxf(-65504.0F, a)));
    const __half y = __float2half_rn(fminf(65504.0F, fmaxf(-65504.0F, b)));
    __builtin_memcpy(output + target, &x, sizeof(x));
    __builtin_memcpy(output + target + 1, &y, sizeof(y));
  } else {
    output[target] = a;
    output[target + 1] = b;
  }
}

// One block per score row. Rows of up to 256 * kValues patches stay in
// registers between the three passes; kValues = 0 reads them again.
template<std::uint32_t kValues>
__global__ void Softmax(const float* scores, Bf16* probabilities,
                        std::uint32_t length) {
  constexpr float kScale = 0.08838834764831845F;  // 1 / sqrt(128)
  const float* row = scores + std::size_t{blockIdx.x} * length;
  Bf16* out = probabilities + std::size_t{blockIdx.x} * length;
  __shared__ float reduce[kThreads];
  float values[kValues != 0 ? kValues : 1];
  float maximum = -INFINITY;
  if constexpr (kValues != 0) {
#pragma unroll
    for (std::uint32_t j = 0; j < kValues; ++j) {
      const std::uint32_t i = threadIdx.x + j * kThreads;
      values[j] = i < length ? row[i] * kScale : -INFINITY;
      maximum = fmaxf(maximum, values[j]);
    }
  } else {
    for (std::uint32_t i = threadIdx.x; i < length; i += kThreads)
      maximum = fmaxf(maximum, row[i] * kScale);
  }
  reduce[threadIdx.x] = maximum;
  __syncthreads();
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] =
          fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + stride]);
    __syncthreads();
  }
  maximum = reduce[0];
  __syncthreads();
  float sum = 0.0F;
  if constexpr (kValues != 0) {
#pragma unroll
    for (std::uint32_t j = 0; j < kValues; ++j) {
      // exp(-infinity) is zero, so the padding adds nothing.
      values[j] = expf(values[j] - maximum);
      sum += values[j];
      // Keep the exponentials from overlapping: wide rows spill otherwise.
      if constexpr (kValues > 16)
        __builtin_amdgcn_sched_barrier(0);
    }
  } else {
    for (std::uint32_t i = threadIdx.x; i < length; i += kThreads)
      sum += expf(row[i] * kScale - maximum);
  }
  reduce[threadIdx.x] = sum;
  __syncthreads();
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = 1.0F / reduce[0];
  if constexpr (kValues != 0) {
#pragma unroll
    for (std::uint32_t j = 0; j < kValues; ++j) {
      const std::uint32_t i = threadIdx.x + j * kThreads;
      if (i < length)
        out[i] = Bf16(values[j] * inverse);
    }
  } else {
    for (std::uint32_t i = threadIdx.x; i < length; i += kThreads)
      out[i] = Bf16(expf(row[i] * kScale - maximum) * inverse);
  }
}

// [heads][rows][128] attention output to [patches][2048].
__global__ void JoinHeads(const float* input, Bf16* output,
                          std::uint32_t begin, std::uint32_t rows) {
  const std::uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= rows * kHidden)
    return;
  const std::uint32_t row = i / kHidden;
  const std::uint32_t head = i % kHidden / kHeadDim;
  output[std::size_t{begin} * kHidden + i] = Bf16(
      input[(std::size_t{head} * rows + row) * kHeadDim + i % kHeadDim]);
}

__global__ void AddRows(float* hidden, const float* addition,
                        std::uint32_t size) {
  const std::uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i < size)
    hidden[i] += addition[i];
}

__global__ void SiluGate(const float* gate, const float* up, Bf16* output,
                         std::uint32_t size) {
  const std::uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i < size)
    output[i] = Bf16(gate[i] / (1.0F + expf(-gate[i])) * up[i]);
}

// Every 2 x 2 patches become one row of 8192: the four values of a channel
// lie together, in reading order of the four patches.
__global__ void MergePatches(const float* input, Bf16* output,
                             std::uint32_t begin, std::uint32_t rows,
                             std::uint32_t cells_per_row) {
  const std::uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= rows * kMergeWidth)
    return;
  const std::uint32_t cell = begin + i / kMergeWidth;
  const std::uint32_t element = i % kMergeWidth;
  const std::uint32_t corner = element % (kMergeSize * kMergeSize);
  const std::uint32_t y =
      cell / cells_per_row * kMergeSize + corner / kMergeSize;
  const std::uint32_t x =
      cell % cells_per_row * kMergeSize + corner % kMergeSize;
  output[i] = Bf16(
      input[(std::size_t{y} * cells_per_row * kMergeSize + x) * kHidden +
            element / (kMergeSize * kMergeSize)]);
}

template<bool kGelu>
__global__ void Narrow(const float* input, Bf16* output, std::uint32_t size) {
  const std::uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= size)
    return;
  const float x = input[i];
  if constexpr (kGelu) {
    output[i] = Bf16(
        0.5F * x *
        (1.0F + tanhf(0.7978845608028654F * (x + 0.044715F * x * x * x))));
  } else {
    output[i] = Bf16(x);
  }
}

bool IsMatrix(const core::GgufTensorInfo& tensor) {
  return tensor.dimensions.size() == 2;
}

constexpr std::string_view kPatchTensor = "v.patch_embd.weight";
/// A copy of the language model's break-token row, which the prompt already
/// carries as token 12. Some converters add it; it is not read.
constexpr std::string_view kBreakTensor = "v.token_embd.img_break";

}  // namespace

__global__ void PackVisionHalf(const float* input, __half* packed, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    packed[i] = __float2half_rn(fminf(65504.0F, fmaxf(-65504.0F, input[i])));
}

__global__ void Split219(const float*x,hip_bfloat16*h,hip_bfloat16*l,unsigned n){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){hip_bfloat16 a(x[i]);h[i]=a;l[i]=hip_bfloat16(x[i]-float(a));}
}
__global__ void Add219(float*y,const float*z,unsigned n){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)y[i]+=z[i];
}
struct Encoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  std::uint32_t output_width{0};
  std::string identity;
  std::once_flag identity_once;
  std::size_t resident_bytes{0};
  std::uint64_t encoded{0};
  struct Weight {
    Allocation buffer;
    bool fp16{false};
  };
  std::unordered_map<std::string_view, Weight> weights;
  Allocation patch;  ///< [2048][588] float
  Allocation rope;   ///< [110][64] {cos, sin}
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  std::unique_ptr<superroc::hip::HipblasLtGemm> lt;
  bool uploaded{false};

  struct Stored {
    std::string key;
    std::shared_ptr<const Embedding> rows;
    std::size_t bytes{0};
  };
  std::list<Stored> store;  // newest first
  std::size_t store_bytes{0};
  const std::size_t store_capacity;
  std::weak_ptr<Run> active;  ///< the picture in the tower
  std::uint64_t started{0};

  Impl(const std::filesystem::path& path, std::uint32_t width,
       std::size_t capacity)
      : output_width(width), store_capacity(capacity) {
    std::string error;
    reader = core::GgufReader::OpenFile(path, &error,
                                        core::GgufReader::FileRole::kSidecar);
    if (!reader)
      throw std::invalid_argument(error);
    const auto text = [&](std::string_view key, std::string_view value) {
      if (reader->GetMetadataString(key) != value)
        throw std::invalid_argument(
            "the projector is not one for NemoChonk: " + std::string(key) +
            " is not " + std::string(value));
    };
    const auto number = [&](std::string_view key, std::uint64_t value) {
      if (reader->GetMetadataUint64(key) != value)
        throw std::invalid_argument(
            "the projector is not one for NemoChonk: " + std::string(key) +
            " is not " + std::to_string(value));
    };
    text("general.architecture", "clip");
    text("clip.projector_type", "pixtral");
    number("clip.vision.projection_dim", width);
    number("clip.vision.patch_size", kPatchSize);
    number("clip.vision.embedding_length", kHidden);
    number("clip.vision.feed_forward_length", kFfn);
    number("clip.vision.block_count", kLayers);
    number("clip.vision.attention.head_count", kHeads);
    number("clip.vision.spatial_merge_size", kMergeSize);
    number("clip.vision.image_size", kFullEdge);
    if (reader->GetMetadataBool("clip.use_silu") != true ||
        reader->GetMetadataFloat32(
            "clip.vision.attention.layer_norm_epsilon") != 1e-5F)
      throw std::invalid_argument(
          "the projector is not one for NemoChonk: activation or norm "
          "epsilon");
    // Optional keys must agree when they are there.
    if (const auto base = reader->GetMetadataFloat32("clip.rope.freq_base");
        base.has_value() && *base != 10000.0F)
      throw std::invalid_argument("unsupported projector position base");
    const auto triple = [&](const char* key, const float (&expected)[3]) {
      const auto* value = reader->FindMetadata(key);
      const auto* array =
          value ? std::get_if<std::vector<double>>(&value->value) : nullptr;
      if (array == nullptr || array->size() != 3)
        throw std::invalid_argument(std::string("missing ") + key);
      for (std::size_t i = 0; i < 3; ++i) {
        if (std::fabs((*array)[i] - expected[i]) > 1e-6)
          throw std::invalid_argument(std::string("unsupported ") + key);
      }
    };
    triple("clip.vision.image_mean", kImageMean);
    triple("clip.vision.image_std", kImageStd);

    std::size_t expected = 0;
    const auto require = [&](const std::string& name,
                             std::initializer_list<std::uint64_t> shape) {
      ++expected;
      const auto* tensor = reader->FindTensor(name);
      const bool vector = shape.size() == 1;
      if (tensor == nullptr ||
          tensor->dimensions != std::vector<std::uint64_t>(shape) ||
          (vector ? tensor->type != core::GgmlType::kF32
                  : tensor->type != core::GgmlType::kF16 &&
                        tensor->type != core::GgmlType::kBF16 &&
                        tensor->type != core::GgmlType::kF32))
        throw std::invalid_argument("projector tensor " + name +
                                    " is missing or has another shape or type");
      const std::size_t bytes = Bytes(*tensor);
      const auto address = reinterpret_cast<std::uintptr_t>(tensor->data);
      const bool mapped = std::ranges::any_of(
          reader->GetMappedRegions(), [&](const auto& region) {
            const auto begin = reinterpret_cast<std::uintptr_t>(region.data);
            return address >= begin && address - begin <= region.size &&
                   bytes <= region.size - (address - begin);
          });
      if (!mapped)
        throw std::invalid_argument("the projector file is cut off at tensor " +
                                    name);
    };
    require(std::string(kPatchTensor), {kPatchSize, kPatchSize, 3, kHidden});
    require("v.pre_ln.weight", {kHidden});
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
      const auto prefix = Prefix(layer);
      for (const char* name : {"attn_q", "attn_k", "attn_v", "attn_out"})
        require(prefix + name + ".weight", {kHidden, kHidden});
      require(prefix + "ffn_gate.weight", {kHidden, kFfn});
      require(prefix + "ffn_up.weight", {kHidden, kFfn});
      require(prefix + "ffn_down.weight", {kFfn, kHidden});
      require(prefix + "ln1.weight", {kHidden});
      require(prefix + "ln2.weight", {kHidden});
    }
    require("mm.input_norm.weight", {kHidden});
    require("mm.patch_merger.weight", {kMergeWidth, kHidden});
    require("mm.1.weight", {kHidden, width});
    require("mm.2.weight", {width, width});
    if (reader->FindTensor(std::string(kBreakTensor)) != nullptr)
      ++expected;
    // A bias or an extra block would change the graph: refuse, never ignore.
    if (reader->GetTensorCount() != expected)
      throw std::invalid_argument(
          "the projector has tensors this tower does not use");
  }

  ~Impl() {
    if (stream != nullptr)
      (void)hipStreamSynchronize(stream);
    lt.reset();
    store.clear();
    weights.clear();
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  static std::string Prefix(std::uint32_t layer) {
    return "v.blk." + std::to_string(layer) + ".";
  }
  static std::size_t Bytes(const core::GgufTensorInfo& tensor) {
    return tensor.ElementCount() *
           (tensor.type == core::GgmlType::kF32 ? 4 : 2);
  }

  void UseBf16(Weight& weight, std::size_t count) {
    HalfToBf16<<<Blocks(count), kThreads, 0, stream>>>(
        weight.buffer.As<std::uint16_t>(), count);
    CheckLaunch();
    weight.fp16 = false;
  }

  void Upload() {
    if (uploaded)
      return;
    if (stream == nullptr)
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    if (blas == nullptr)
      CheckBlas(hipblasCreate(&blas));
    CheckBlas(hipblasSetStream(blas, stream));
    lt = std::make_unique<superroc::hip::HipblasLtGemm>(
        superroc::hip::HipblasLtGemmOptions{.ignore_environment = true});
    weights.clear();
    std::size_t bytes_uploaded = 0;
    PinnedUpload upload(stream, PinnedUpload::kMaxBytes);
    for (const auto& tensor : reader->GetTensors()) {
      if (tensor.name == kPatchTensor || tensor.name == kBreakTensor)
        continue;
      const std::size_t count = tensor.ElementCount();
      if (IsMatrix(tensor) && tensor.type == core::GgmlType::kF32) {
        const auto* in = static_cast<const float*>(tensor.data);
        std::vector<std::uint16_t> narrow(count);
        for (std::size_t i = 0; i < count; ++i) {
          std::uint32_t bits = 0;
          std::memcpy(&bits, in + i, sizeof(bits));
          narrow[i] = static_cast<std::uint16_t>(
              (bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
        }
        Allocation buffer(count * 2);
        upload.Copy(buffer.data, narrow.data(), count * 2);
        bytes_uploaded += count * 2;
        weights.emplace(tensor.name, Weight{std::move(buffer)});
        continue;
      }
      const std::size_t bytes = Bytes(tensor);
      Allocation buffer(bytes);
      upload.Copy(buffer.data, tensor.data, bytes);
      bytes_uploaded += bytes;
      Weight weight{std::move(buffer), tensor.type == core::GgmlType::kF16};
      if (weight.fp16 && (!UseFusedVision() || !IsMatrix(tensor) ||
                          tensor.dimensions[0] % 32 != 0))
        UseBf16(weight, count);
      weights.emplace(tensor.name, std::move(weight));
    }
    // The patch projection reads raw pixels and is tiny: keep it in 32 bits.
    const auto& source = *reader->FindTensor(std::string(kPatchTensor));
    std::vector<float> values(source.ElementCount());
    const auto* raw = static_cast<const std::byte*>(source.data);
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (source.type == core::GgmlType::kF32) {
        std::memcpy(&values[i], raw + i * 4, 4);
        continue;
      }
      std::uint16_t half = 0;
      std::memcpy(&half, raw + i * 2, 2);
      if (source.type == core::GgmlType::kF16) {
        values[i] = quant::Fp16ToFloat(half);
      } else {
        const std::uint32_t bits = std::uint32_t{half} << 16;
        std::memcpy(&values[i], &bits, 4);
      }
    }
    patch = Allocation(values.size() * sizeof(float));
    upload.Copy(patch.data, values.data(), values.size() * sizeof(float));
    // Harmonic j of the row half turns by 10000^(-2j/64), of the column half
    // by 10000^(-(2j+1)/64).
    std::vector<float2> table(std::size_t{kMaxEdgePatches} * (kHeadDim / 2));
    for (std::uint32_t position = 0; position < kMaxEdgePatches; ++position) {
      for (std::uint32_t j = 0; j < kHeadDim / 2; ++j) {
        const bool column = j >= kHeadDim / 4;
        const double exponent =
            (2.0 * (j % (kHeadDim / 4)) + (column ? 1.0 : 0.0)) /
            (kHeadDim / 2);
        const double angle = position * std::pow(10000.0, -exponent);
        table[std::size_t{position} * (kHeadDim / 2) + j] = {
            static_cast<float>(std::cos(angle)),
            static_cast<float>(std::sin(angle))};
      }
    }
    rope = Allocation(table.size() * sizeof(float2));
    upload.Copy(rope.data, table.data(), table.size() * sizeof(float2));
    Check(hipStreamSynchronize(stream));
    resident_bytes = bytes_uploaded + values.size() * sizeof(float) +
                     table.size() * sizeof(float2);
    uploaded = true;
  }

  [[nodiscard]] const float* Norm(const std::string& name) const {
    return weights.at(name).buffer.As<float>();
  }

  Allocation hi, lo, tail;

  /// output[rows][out] = input[rows][in] * weight[out][in]^T.
  void Gemm(const std::string& name, const float* input, float* output,
            std::uint32_t rows, std::uint32_t out, std::uint32_t in) {
    if (rows > kProjectionRows || out > kMergeWidth || in > kMergeWidth)
      throw std::runtime_error("tile");
    constexpr auto capacity = std::size_t{kProjectionRows} * kMergeWidth;
    if (!hi.data)
      hi = Allocation(capacity * sizeof(__half));
    auto& weight = weights.at(name);
    const void* w = weight.buffer.data;
    if (weight.fp16) {
      PackVisionHalf<<<Blocks(rows * in), kThreads, 0, stream>>>(
          input, hi.As<__half>(), rows * in);
      CheckLaunch();
      if (qwen38_flash_next::rocm::UnquantizedF16Gemm(
              w, hi.As<__half>(), output, rows, out, in, stream)) {
        CheckLaunch();
        return;
      }
      UseBf16(weight, std::size_t{out} * in);
    }

    if (!lo.data)
      lo = Allocation(capacity * sizeof(hip_bfloat16));
    if (!tail.data)
      tail = Allocation(capacity * sizeof(float));
    Split219<<<Blocks(rows * in), kThreads, 0, stream>>>(
        input, hi.As<hip_bfloat16>(), lo.As<hip_bfloat16>(), rows * in);
    CheckLaunch();
    auto run = [&](const void* x, float* y) {
      if (lt->RunBf16(w, x, y, rows, out, in, stream))
        return;
      const float one = 1, zero = 0;
      CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                              &one, w, HIP_R_16BF, in, x, HIP_R_16BF, in, &zero,
                              y, HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                              HIPBLAS_GEMM_DEFAULT));
    };
    run(hi.data, output);
    run(lo.data, tail.As<float>());
    Add219<<<Blocks(rows * out), kThreads, 0, stream>>>(
        output, tail.As<float>(), rows * out);
    CheckLaunch();
  }

  void LaunchSoftmax(const float* scores, Bf16* probabilities,
                     std::uint32_t rows, std::uint32_t length) {
    const std::uint32_t blocks = kHeads * rows;
    if (length <= 1024) {
      Softmax<4><<<blocks, kThreads, 0, stream>>>(scores, probabilities,
                                                  length);
    } else if (length <= 2048) {
      Softmax<8><<<blocks, kThreads, 0, stream>>>(scores, probabilities,
                                                  length);
    } else if (length <= 4096) {
      Softmax<16><<<blocks, kThreads, 0, stream>>>(scores, probabilities,
                                                   length);
    } else if (length <= 8192) {
      Softmax<32><<<blocks, kThreads, 0, stream>>>(scores, probabilities,
                                                   length);
    } else {
      Softmax<0><<<blocks, kThreads, 0, stream>>>(scores, probabilities,
                                                  length);
    }
    CheckLaunch();
  }

  [[nodiscard]] std::shared_ptr<const Embedding> Find(const std::string& key) {
    const auto found = std::ranges::find_if(
        store, [&](const Stored& entry) { return entry.key == key; });
    if (found == store.end())
      return nullptr;
    store.splice(store.begin(), store, found);
    return store.front().rows;
  }
  /// Decoded pixels into the tower. The caller owns the run.
  [[nodiscard]] std::shared_ptr<Run> Begin(const PreparedImage& image);
  /// Blocks of `run` until `end`, one at least. A failure stays in the run:
  /// another request may be the one that moves it on.
  void Work(Run& run, std::chrono::steady_clock::time_point end);
  /// Tests only: SUPERROC_NEMO_VISION_TEST_FAIL=N makes the Nth picture of
  /// this tower run out of GPU memory in its middle block.
  const std::uint64_t planted_failure = [] {
    const char* value = core::GetEnv("SUPERROC_NEMO_VISION_TEST_FAIL");
    return value == nullptr ? 0 : std::strtoull(value, nullptr, 10);
  }();

  /// The newest picture always stays; older ones leave when the store is full.
  void Keep(const std::string& key, std::shared_ptr<const Embedding> rows) {
    const std::size_t bytes =
        std::size_t{rows->rows()} * rows->width() * sizeof(float);
    while (!store.empty() && store_bytes + bytes > store_capacity) {
      store_bytes -= store.back().bytes;
      store.pop_back();
    }
    store.push_front({key, std::move(rows), bytes});
    store_bytes += bytes;
  }
};

Encoder::Embedding::~Embedding() {
  if (data_ != nullptr)
    (void)hipFree(data_);
}

Encoder::Encoder(const std::filesystem::path& path, std::uint32_t output_width,
                 std::size_t store_bytes)
    : impl_(std::make_unique<Impl>(path, output_width, store_bytes)) {}
Encoder::~Encoder() = default;

const std::string& Encoder::identity() const {
  std::call_once(impl_->identity_once, [&] {
    crypto::Sha256Hasher hash;
    for (const auto& region : impl_->reader->GetMappedRegions())
      hash.Update({static_cast<const std::uint8_t*>(region.data), region.size});
    impl_->identity = hash.FinishHex();
  });
  return impl_->identity;
}

void Encoder::Upload() {
  impl_->Upload();
}
std::size_t Encoder::ResidentBytes() const noexcept {
  return impl_->resident_bytes;
}
std::uint64_t Encoder::EncodedImages() const noexcept {
  return impl_->encoded;
}

/// The tower at work on one picture, block by block. Every step ends with an
/// idle stream, so the language model may run between two of them.
struct Encoder::Run {
  Impl& impl;
  const std::string key;
  const Grid grid;
  const std::uint32_t grid_width;
  const std::uint32_t count;
  const std::uint32_t cells;
  const std::uint32_t block;
  const std::uint32_t tile;
  const bool fused = UseFusedVision();
  const hipStream_t stream;
  VisionTimer timer{stream};
  const std::uint64_t number;  ///< counts the pictures of this tower
  /// The next block of the tower; kLayers stands for the merger behind them.
  std::uint32_t layer{0};
  std::shared_ptr<const Embedding> rows;
  /// Set when a step failed, for the request that this picture belongs to.
  std::exception_ptr failure;

  /// Released once the image rows are ready.
  struct Scratch {
    Allocation hidden, normalized, heads, gate, up, gated, scores,
        probabilities, tile_output;
  } scratch;
  static constexpr float one = 1.0F;
  static constexpr float zero = 0.0F;

  Run(Impl& owner, const PreparedImage& image)
      : impl(owner),
        key(image.key),
        grid(image.grid),
        grid_width(grid.width * kMergeSize),
        count(grid.Rows() * kMergeSize * kMergeSize),
        cells(grid.Rows()),
        block(std::min(count, kProjectionRows)),
        tile(std::min(count, kAttentionRows)),
        stream(owner.stream),
        number(++owner.started) {
    const std::size_t hidden_size = std::size_t{count} * kHidden;
    scratch.hidden = Allocation(hidden_size * sizeof(float));
    scratch.normalized = Allocation(hidden_size * sizeof(Bf16));
    scratch.heads = Allocation(
        3 * hidden_size * (fused ? sizeof(std::uint16_t) : sizeof(Bf16)));
    scratch.gate = Allocation(std::size_t{block} * kFfn * sizeof(float));
    scratch.up = Allocation(std::size_t{block} * kFfn * sizeof(float));
    scratch.gated = Allocation(std::size_t{block} * kMergeWidth * sizeof(Bf16));
    if (!fused) {
      scratch.scores =
          Allocation(std::size_t{kHeads} * tile * count * sizeof(float));
      scratch.probabilities =
          Allocation(std::size_t{kHeads} * tile * count * sizeof(Bf16));
      scratch.tile_output =
          Allocation(std::size_t{tile} * kHidden * sizeof(float));
    }
    const Allocation& hidden = scratch.hidden;
    Allocation pixels(image.pixels.size() * sizeof(float));
    Allocation patches(std::size_t{count} * kPatchDim * sizeof(float));
    PinnedUpload upload(stream, image.pixels.size() * sizeof(float));
    timer.Begin(Stage::Patches);
    upload.Copy(pixels.data, image.pixels.data(),
                image.pixels.size() * sizeof(float));
    Patchify<<<Blocks(std::size_t{count} * kPatchDim), kThreads, 0, stream>>>(
        pixels.As<float>(), patches.As<float>(), grid_width, count);
    CheckLaunch();
    CheckBlas(hipblasSgemm(
        impl.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(kHidden),
        static_cast<int>(count), static_cast<int>(kPatchDim), &one,
        impl.patch.As<float>(), static_cast<int>(kPatchDim),
        patches.As<float>(), static_cast<int>(kPatchDim), &zero,
        hidden.As<float>(), static_cast<int>(kHidden)));
    timer.Begin(Stage::Norms);
    RmsNorm<float><<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), impl.Norm("v.pre_ln.weight"),
        hidden.As<float>());
    CheckLaunch();
    timer.Begin(Stage::End);
    Check(hipStreamSynchronize(stream));
    timer.Collect();
  }

  /// One block, or the merger once all blocks are done.
  void Step() {
    if (number == impl.planted_failure && layer == kLayers / 2)
      const Allocation too_large(std::size_t{1} << 60);
    if (layer < kLayers) {
      Block();
      ++layer;
    } else {
      Merge();
    }
  }

  void Block() {
    const std::size_t hidden_size = std::size_t{count} * kHidden;
    const auto& [hidden, normalized, heads, gate, up, gated, scores,
                 probabilities, tile_output] = scratch;
    const std::string prefix = Impl::Prefix(layer);
    timer.Begin(Stage::Norms);
    RmsNorm<Bf16><<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), impl.Norm(prefix + "ln1.weight"),
        normalized.As<Bf16>());
    CheckLaunch();
    auto project = [&](auto* q, auto* k, auto* v) {
      for (const auto& [name, target] :
           {std::pair{"attn_q.weight", q}, std::pair{"attn_k.weight", k},
            std::pair{"attn_v.weight", v}}) {
        for (std::uint32_t begin = 0; begin < count; begin += block) {
          const std::uint32_t rows = std::min(block, count - begin);
          timer.Begin(Stage::Qkv);
          impl.Gemm(prefix + name,
                      normalized.As<Bf16>() + std::size_t{begin} * kHidden,
                      gate.As<float>(), rows, kHidden, kHidden);
          timer.Begin(Stage::Layout);
          HeadLayout<<<Blocks(std::size_t{rows} * kHidden / 2), kThreads, 0,
                       stream>>>(gate.As<float>(),
                                 target == v ? nullptr
                                             : impl.rope.As<float2>(),
                                 target, begin, rows, count, grid_width);
          CheckLaunch();
        }
      }
    };
    // Attention output takes the place of the normalized rows, which the
    // three projections have finished reading.
    if (fused) {
      auto* const q16 = heads.As<std::uint16_t>();
      auto* const k16 = q16 + hidden_size;
      auto* const v16 = k16 + hidden_size;
      project(q16, k16, v16);
      timer.Begin(Stage::Attention);
      constexpr unsigned kQueryRows = 1024;
      for (unsigned begin = 0; begin < count; begin += kQueryRows) {
        const unsigned rows = std::min(kQueryRows, count - begin);
        FusedImageAttention(q16, k16, v16, normalized.As<float>(), count,
                            begin, rows, stream);
        CheckLaunch();
      }
    } else {
      Bf16* const q = heads.As<Bf16>();
      Bf16* const k = q + hidden_size;
      Bf16* const v = k + hidden_size;
      project(q, k, v);
      timer.Begin(Stage::Attention);
      for (std::uint32_t begin = 0; begin < count; begin += tile) {
        const std::uint32_t rows = std::min(tile, count - begin);
        const dim3 grid((count + 63) / 64, (rows + 63) / 64, kHeads);
        ImageProduct<true><<<grid, 256, 0, stream>>>(k, q + begin * kHeadDim,
                                                     scores.As<float>(), count,
                                                     rows, kHeadDim, count);
        CheckLaunch();
        impl.LaunchSoftmax(scores.As<float>(), probabilities.As<Bf16>(), rows,
                             count);
        ImageProduct<false>
            <<<dim3(2, (rows + 63) / 64, kHeads), 256, 0, stream>>>(
                v, probabilities.As<float>(), tile_output.As<float>(), kHeadDim,
                rows, count, count);
        CheckLaunch();
        JoinHeads<<<Blocks(std::size_t{rows} * kHidden), kThreads, 0, stream>>>(
            tile_output.As<float>(), normalized.As<Bf16>(), begin, rows);
        CheckLaunch();
      }
    }
    for (std::uint32_t begin = 0; begin < count; begin += block) {
      const std::uint32_t rows = std::min(block, count - begin);
      const std::size_t at = std::size_t{begin} * kHidden;
      timer.Begin(Stage::Out);
      impl.Gemm(prefix + "attn_out.weight", normalized.As<Bf16>() + at,
                  gate.As<float>(), rows, kHidden, kHidden);
      AddRows<<<Blocks(std::size_t{rows} * kHidden), kThreads, 0, stream>>>(
          hidden.As<float>() + at, gate.As<float>(), rows * kHidden);
      CheckLaunch();
    }
    timer.Begin(Stage::Norms);
    RmsNorm<Bf16><<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), impl.Norm(prefix + "ln2.weight"),
        normalized.As<Bf16>());
    CheckLaunch();
    for (std::uint32_t begin = 0; begin < count; begin += block) {
      const std::uint32_t rows = std::min(block, count - begin);
      const std::size_t at = std::size_t{begin} * kHidden;
      const Bf16* input = normalized.As<Bf16>() + at;
      timer.Begin(Stage::Ffn);
      impl.Gemm(prefix + "ffn_gate.weight", input, gate.As<float>(), rows,
                  kFfn, kHidden);
      impl.Gemm(prefix + "ffn_up.weight", input, up.As<float>(), rows, kFfn,
                  kHidden);
      timer.Begin(Stage::Gate);
      SiluGate<<<Blocks(std::size_t{rows} * kFfn), kThreads, 0, stream>>>(
          gate.As<float>(), up.As<float>(), gated.As<Bf16>(), rows * kFfn);
      CheckLaunch();
      timer.Begin(Stage::Ffn);
      impl.Gemm(prefix + "ffn_down.weight", gated.As<Bf16>(),
                  gate.As<float>(), rows, kHidden, kFfn);
      AddRows<<<Blocks(std::size_t{rows} * kHidden), kThreads, 0, stream>>>(
          hidden.As<float>() + at, gate.As<float>(), rows * kHidden);
      CheckLaunch();
    }
    // Bounds the queued work, so a cancelled request stops within a block.
    timer.Begin(Stage::End);
    Check(hipStreamSynchronize(stream));
    timer.Collect();
  }

  void Merge() {
    const auto& [hidden, normalized, heads, gate, up, gated, scores,
                 probabilities, tile_output] = scratch;
    timer.Begin(Stage::Norms);
    RmsNorm<float><<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), impl.Norm("mm.input_norm.weight"),
        hidden.As<float>());
    CheckLaunch();
    timer.Begin(Stage::Merger);
    auto embedding = std::shared_ptr<Embedding>(new Embedding);
    embedding->rows_ = cells;
    embedding->width_ = impl.output_width;
    const std::uint32_t width = impl.output_width;
    Check(superroc::hip::AllocateDevice(
        &embedding->data_, std::size_t{cells} * width * sizeof(float)));
    for (std::uint32_t begin = 0; begin < cells; begin += block) {
      const std::uint32_t rows = std::min(block, cells - begin);
      MergePatches<<<Blocks(std::size_t{rows} * kMergeWidth), kThreads, 0,
                     stream>>>(hidden.As<float>(), gated.As<Bf16>(), begin, rows,
                               grid.width);
      CheckLaunch();
      impl.Gemm("mm.patch_merger.weight", gated.As<Bf16>(), gate.As<float>(),
                  rows, kHidden, kMergeWidth);
      Narrow<false><<<Blocks(std::size_t{rows} * kHidden), kThreads, 0,
                      stream>>>(gate.As<float>(), gated.As<Bf16>(),
                                rows * kHidden);
      CheckLaunch();
      impl.Gemm("mm.1.weight", gated.As<Bf16>(), gate.As<float>(), rows, width,
                  kHidden);
      Narrow<true><<<Blocks(std::size_t{rows} * width), kThreads, 0, stream>>>(
          gate.As<float>(), gated.As<Bf16>(), rows * width);
      CheckLaunch();
      impl.Gemm("mm.2.weight", gated.As<Bf16>(),
                  embedding->data_ + std::size_t{begin} * width, rows, width,
                  width);
    }
    timer.Begin(Stage::End);
    Check(hipStreamSynchronize(stream));
    timer.Collect();
    timer.Print(count);
    rows = std::move(embedding);
    scratch = {};
  }
};

std::shared_ptr<Encoder::Run> Encoder::Impl::Begin(const PreparedImage& image) {
  const Grid& grid = image.grid;
  constexpr std::uint32_t kMaxCells = kMaxEdgePatches / kMergeSize;
  if (grid.width == 0 || grid.height == 0 || grid.width > kMaxCells ||
      grid.height > kMaxCells ||
      image.pixels.size() !=
          std::size_t{grid.Rows()} * kCellSize * kCellSize * 3)
    throw std::invalid_argument("the picture does not match its cell grid");
  Upload();
  return std::make_shared<Run>(*this, image);
}

void Encoder::Impl::Work(Run& run, std::chrono::steady_clock::time_point end) {
  try {
    do {
      run.Step();
    } while (run.rows == nullptr && std::chrono::steady_clock::now() < end);
  } catch (...) {
    run.failure = std::current_exception();
    run.scratch = {};
    active.reset();
    return;
  }
  if (run.rows == nullptr)
    return;
  ++encoded;
  Keep(run.key, run.rows);
  active.reset();
}

std::shared_ptr<const Encoder::Embedding> Encoder::Encode(
    const PreparedImage& image, const CancellationCheck& is_cancelled,
    const Observer& observer) {
  const auto check_cancelled = [&] {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("vision encoding cancelled");
  };
  check_cancelled();
  if (!observer) {
    if (auto known = Find(image.key))
      return known;
  }
  const auto run = impl_->Begin(image);
  const auto observe = [&](const std::string& stage, const float* data,
                           std::size_t size) {
    if (!observer)
      return;
    std::vector<float> copy(size);
    Check(hipMemcpyAsync(copy.data(), data, size * sizeof(float),
                         hipMemcpyDeviceToHost, run->stream));
    Check(hipStreamSynchronize(run->stream));
    observer(stage, copy);
  };
  const std::size_t hidden_size = std::size_t{run->count} * kHidden;
  observe("patch", run->scratch.hidden.As<float>(), hidden_size);
  while (run->layer < kLayers) {
    check_cancelled();
    run->Step();
    observe("layer" + std::to_string(run->layer - 1),
            run->scratch.hidden.As<float>(), hidden_size);
  }
  run->Step();
  check_cancelled();
  observe("rows", run->rows->data(),
          std::size_t{run->cells} * run->rows->width());
  ++impl_->encoded;
  if (!observer)
    impl_->Keep(image.key, run->rows);
  return run->rows;
}

std::shared_ptr<const Encoder::Embedding> Encoder::Find(
    const std::string& key) {
  return impl_->Find(key);
}

std::shared_ptr<const Encoder::Embedding> Encoder::Advance(
    const Picture& picture, std::shared_ptr<Run>& run,
    std::chrono::milliseconds slice) {
  const auto end = std::chrono::steady_clock::now() + slice;
  if (run == nullptr) {
    if (auto known = Find(picture.key))
      return known;
    // One picture is in the tower at a time, whoever sent it: this bounds the
    // scratch memory. The same picture of another prompt is shared, any other
    // one is helped to its end first.
    auto busy = impl_->active.lock();
    if (busy != nullptr && busy->key != picture.key) {
      impl_->Work(*busy, end);
      return nullptr;
    }
    if (busy != nullptr) {
      run = std::move(busy);
    } else {
      // The pixels live until they are on the GPU, for one picture at a time.
      run = impl_->Begin(PrepareImage(picture));
      impl_->active = run;
    }
  }
  if (run->rows == nullptr && run->failure == nullptr)
    impl_->Work(*run, end);
  if (run->rows == nullptr && run->failure == nullptr)
    return nullptr;
  const auto finished = std::move(run);
  run.reset();
  if (finished->failure != nullptr)
    std::rethrow_exception(finished->failure);
  return finished->rows;
}

}  // namespace superroc::models::nemochonk::vision
