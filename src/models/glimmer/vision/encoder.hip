#include "src/models/glimmer/vision/encoder.hpp"
#include "src/models/glimmer/vision/position.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <span>
#include <utility>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/glimmer/vision/window_attention.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

namespace superroc::models::glimmer::vision {
namespace core = ::superroc::core;
namespace quant = ::superroc::quant;
bool UseFusedVision() {
  static const bool enabled = [] {
    const char* value = core::GetEnv("SUPERROC_VISION_FUSED");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

namespace {

constexpr std::uint32_t kHidden = 1536;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kHeadDim = kHidden / kHeads;
constexpr std::uint32_t kFfn = 8960;
constexpr std::uint32_t kLayers = 50;
constexpr std::uint32_t kPatch = 14;
constexpr std::uint32_t kPatchDim = 3 * kPatch * kPatch;
constexpr std::uint32_t kMerge = 2;
constexpr std::uint32_t kMergeHidden = kHidden * kMerge * kMerge;
constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kSparseFactor = 4;
constexpr float kRopeTheta = 10000.0F;

void Check(hipError_t error) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string("vision hip failure: ") +
                             hipGetErrorString(error));
  }
}
void CheckBlas(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("vision hipBLAS failure: " +
                             std::to_string(status));
  }
}
void CheckLaunch() {
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess) {
    throw std::runtime_error(std::string("vision launch failed: ") +
                             hipGetErrorString(error));
  }
}

bool VisionTimingOn() {
  const char* value = std::getenv("SUPERROC_GLIMMER_VISION_TIMING");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// Per-encode GPU stage buckets. hipEvents are created only when
// SUPERROC_GLIMMER_VISION_TIMING=1; the default path never records or waits.
enum class VisionStage : std::uint8_t {
  kUpload = 0,
  kPatchEmbed,
  kLayernorms,
  kQkvGemm,
  kQkvRopeLayout,
  kAttnScoresGemm,
  kSoftmaxMask,
  kAttnContextGemm,
  kAttnOutGemm,
  kFfnUpGemm,
  kGelu,
  kFfnDownGemm,
  kMerge,
  kProjector,
  kConvertInput,
  kGpuTotal,
  kOther,
  kCount
};

struct VisionSpan {
  VisionStage stage{VisionStage::kUpload};
  hipEvent_t start{};
  hipEvent_t stop{};
};

struct VisionTimer {
  bool on{false};
  hipStream_t stream{nullptr};
  std::vector<VisionSpan> spans;
  hipEvent_t gpu_start{};
  hipEvent_t gpu_stop{};
  bool open{false};
  bool gpu_open{false};

  void Arm(hipStream_t in_stream) {
    on = VisionTimingOn();
    stream = in_stream;
  }

  void BeginGpu() {
    if (!on)
      return;
    Check(hipEventCreate(&gpu_start));
    Check(hipEventCreate(&gpu_stop));
    Check(hipEventRecord(gpu_start, stream));
    gpu_open = true;
  }

  void EndGpu() {
    if (!on)
      return;
    if (!gpu_open)
      throw std::logic_error("vision gpu timing is not open");
    Check(hipEventRecord(gpu_stop, stream));
    gpu_open = false;
  }

  void Begin(VisionStage stage) {
    if (!on)
      return;
    if (open)
      throw std::logic_error("vision timing span already open");
    VisionSpan span;
    span.stage = stage;
    Check(hipEventCreate(&span.start));
    Check(hipEventCreate(&span.stop));
    Check(hipEventRecord(span.start, stream));
    spans.push_back(span);
    open = true;
  }

  void End() {
    if (!on)
      return;
    if (!open)
      throw std::logic_error("vision timing span is not open");
    Check(hipEventRecord(spans.back().stop, stream));
    open = false;
  }

  [[nodiscard]] VisionTimer* Ptr() { return on ? this : nullptr; }

  [[nodiscard]] std::array<double, static_cast<std::size_t>(VisionStage::kCount)>
  Drain() {
    std::array<double, static_cast<std::size_t>(VisionStage::kCount)> ms{};
    if (!on)
      return ms;
    if (open)
      throw std::logic_error("vision timing span still open");
    if (gpu_start != nullptr && gpu_stop != nullptr) {
      Check(hipEventSynchronize(gpu_stop));
      float dt = 0.0F;
      Check(hipEventElapsedTime(&dt, gpu_start, gpu_stop));
      ms[static_cast<std::size_t>(VisionStage::kGpuTotal)] =
          static_cast<double>(dt);
      Check(hipEventDestroy(gpu_start));
      Check(hipEventDestroy(gpu_stop));
      gpu_start = nullptr;
      gpu_stop = nullptr;
    }
    for (auto& span : spans) {
      Check(hipEventSynchronize(span.stop));
      float dt = 0.0F;
      Check(hipEventElapsedTime(&dt, span.start, span.stop));
      ms[static_cast<std::size_t>(span.stage)] += static_cast<double>(dt);
      Check(hipEventDestroy(span.start));
      Check(hipEventDestroy(span.stop));
    }
    spans.clear();
    return ms;
  }

  ~VisionTimer() {
    if (gpu_start != nullptr)
      (void)hipEventDestroy(gpu_start);
    if (gpu_stop != nullptr)
      (void)hipEventDestroy(gpu_stop);
    for (auto& span : spans) {
      if (span.start != nullptr)
        (void)hipEventDestroy(span.start);
      if (span.stop != nullptr)
        (void)hipEventDestroy(span.stop);
    }
  }
  VisionTimer() = default;
  VisionTimer(const VisionTimer&) = delete;
  VisionTimer& operator=(const VisionTimer&) = delete;
};

// Device-side allocation with the APU fallback: the device heap is a cap
// below physical unified memory, so fall back to coarse-grain managed pages
// once hipMalloc reports out of memory.
struct Allocation {
  void* data{nullptr};
  Allocation() = default;
  explicit Allocation(std::size_t bytes) {
    Check(superroc::hip::AllocateDeviceOrManaged(&data, bytes));
  }
  // Uploaded projector weights: kept in the device heap only while its
  // dispatch reserve permits, as the other vision sidecar's weights are.
  static Allocation Weight(std::size_t bytes) {
    Allocation allocation;
    Check(superroc::hip::AllocateDevice(&allocation.data, bytes));
    return allocation;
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
    if (this != &other) {
      if (data != nullptr)
        (void)hipFree(data);
      data = std::exchange(other.data, nullptr);
    }
    return *this;
  }
  template<class T>
  [[nodiscard]] T* As() const {
    return static_cast<T*>(data);
  }
};

__device__ __forceinline__ float GeluErf(float x) {
  return 0.5F * x * (1.0F + erff(x * 0.7071067811865476F));
}

// ---------------------------------------------------------------- patchify
// Token t = oy*grid_w + ox (x fastest); inner index k = (ic, kh, kw).
__global__ void PatchifyKernel(const float* pixels, float* patches,
                               std::uint32_t width, std::uint32_t height,
                               std::uint32_t grid_w, std::uint32_t count) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kPatchDim)
    return;
  const std::uint32_t token = i / kPatchDim;
  const std::uint32_t k = i % kPatchDim;
  const std::uint32_t oy = token / grid_w;
  const std::uint32_t ox = token % grid_w;
  const std::uint32_t channel = k / (kPatch * kPatch);
  const std::uint32_t spatial = k % (kPatch * kPatch);
  const std::uint32_t kh = spatial / kPatch;
  const std::uint32_t kw = spatial % kPatch;
  patches[i] = pixels[channel * width * height +
                      (oy * kPatch + kh) * width + ox * kPatch + kw];
}

__global__ void AddPositionKernel(float* hidden, const float* position,
                                  std::uint32_t size) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    hidden[i] += position[i];
}

__global__ void GatherTokensKernel(const float* source,
                                   const std::int32_t* permutation,
                                   float* destination, std::uint32_t elements,
                                   std::uint32_t width) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elements)
    return;
  const std::uint32_t token = i / width;
  const std::uint32_t d = i % width;
  destination[i] = source[static_cast<std::size_t>(
                              permutation[token]) *
                              width +
                          d];
}

__global__ void LayerNormKernel(const float* input, const float* weight,
                                const float* bias, float* output,
                                std::uint32_t width, float eps) {
  const std::uint32_t row = blockIdx.x;
  const float* in = input + static_cast<std::size_t>(row) * width;
  __shared__ float reduce[kThreads];
  float sum = 0.0F;
  for (std::uint32_t j = threadIdx.x; j < width; j += blockDim.x)
    sum += in[j];
  reduce[threadIdx.x] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = reduce[0] / static_cast<float>(width);
  __syncthreads();
  float variance = 0.0F;
  for (std::uint32_t j = threadIdx.x; j < width; j += blockDim.x) {
    const float centered = in[j] - mean;
    variance += centered * centered;
  }
  reduce[threadIdx.x] = variance;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(reduce[0] / static_cast<float>(width) + eps);
  float* out = output + static_cast<std::size_t>(row) * width;
  for (std::uint32_t j = threadIdx.x; j < width; j += blockDim.x)
    out[j] = (in[j] - mean) * scale * weight[j] + bias[j];
}

__global__ void AddBiasKernel(float* values, const float* bias,
                              std::uint32_t size, std::uint32_t width) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    values[i] += bias[i % width];
}

// 2D RoPE with adjacent pairs: dims [0,48) rotate with pos_w, dims [48,96)
// with pos_h; pair p of a half uses frequency theta^(-2*(p/2)/48).
__global__ void QkvRopeKernel(const float* input, const std::int32_t* pos_w,
                              const std::int32_t* pos_h, float* output,
                              std::uint32_t count) {
  constexpr std::uint32_t kPairs = kHidden / 2;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kPairs)
    return;
  const std::uint32_t token = i / kPairs;
  const std::uint32_t pair = i % kPairs;
  const std::uint32_t oc = pair * 2;
  const std::uint32_t head = oc / kHeadDim;
  const std::uint32_t d0 = oc % kHeadDim;
  const bool use_w = d0 < kHeadDim / 2;
  const std::uint32_t within = use_w ? d0 : d0 - kHeadDim / 2;
  const std::uint32_t harmonic = within / 2;
  const float inverse = powf(
      kRopeTheta,
      -2.0F * static_cast<float>(harmonic) /
          static_cast<float>(kHeadDim / 2));
  const float position =
      static_cast<float>(use_w ? pos_w[token] : pos_h[token]);
  const float angle = position * inverse;
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  const float a = input[static_cast<std::size_t>(token) * kHidden + oc];
  const float b = input[static_cast<std::size_t>(token) * kHidden + oc + 1];
  const std::size_t base =
      (static_cast<std::size_t>(head) * count + token) * kHeadDim + d0;
  output[base] = a * cosine - b * sine;
  output[base + 1] = a * sine + b * cosine;
}

__global__ void QkvLayoutKernel(const float* input, float* output,
                                std::uint32_t count) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const std::uint32_t token = i / kHidden;
  const std::uint32_t oc = i % kHidden;
  const std::uint32_t head = oc / kHeadDim;
  const std::uint32_t d = oc % kHeadDim;
  output[(static_cast<std::size_t>(head) * count + token) * kHeadDim + d] =
      input[i];
}

__host__ __device__ __forceinline__ std::uint16_t FloatToF16Bits(
    float value);

// Half forms for the fused path: same order, half output.
__global__ void QkvRopeHalfKernel(const float* input, const std::int32_t* pos_w,
                                  const std::int32_t* pos_h,
                                  std::uint16_t* output,
                                  std::uint32_t count) {
  constexpr std::uint32_t kPairs = kHidden / 2;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kPairs)
    return;
  const std::uint32_t token = i / kPairs;
  const std::uint32_t pair = i % kPairs;
  const std::uint32_t oc = pair * 2;
  const std::uint32_t head = oc / kHeadDim;
  const std::uint32_t d0 = oc % kHeadDim;
  const bool use_w = d0 < kHeadDim / 2;
  const std::uint32_t within = use_w ? d0 : d0 - kHeadDim / 2;
  const std::uint32_t harmonic = within / 2;
  const float inverse = powf(
      kRopeTheta,
      -2.0F * static_cast<float>(harmonic) /
          static_cast<float>(kHeadDim / 2));
  const float position =
      static_cast<float>(use_w ? pos_w[token] : pos_h[token]);
  const float angle = position * inverse;
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  const float a = input[static_cast<std::size_t>(token) * kHidden + oc];
  const float b = input[static_cast<std::size_t>(token) * kHidden + oc + 1];
  const std::size_t base =
      (static_cast<std::size_t>(head) * count + token) * kHeadDim + d0;
  output[base] = FloatToF16Bits(a * cosine - b * sine);
  output[base + 1] = FloatToF16Bits(a * sine + b * cosine);
}

__global__ void QkvLayoutHalfKernel(const float* input, std::uint16_t* output,
                                    std::uint32_t count) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const std::uint32_t token = i / kHidden;
  const std::uint32_t oc = i % kHidden;
  const std::uint32_t head = oc / kHeadDim;
  const std::uint32_t d = oc % kHeadDim;
  output[(static_cast<std::size_t>(head) * count + token) * kHeadDim + d] =
      FloatToF16Bits(input[i]);
}

__global__ void SoftmaxMaskKernel(float* scores, const float* mask,
                                  std::uint32_t count, float scale,
                                  bool apply_mask) {
  const std::uint32_t row_index = blockIdx.x;
  float* row = scores + static_cast<std::size_t>(row_index) * count;
  const float* mask_row =
      mask + static_cast<std::size_t>(row_index % count) * count;
  __shared__ float reduce[kThreads];
  float maximum = -INFINITY;
  for (std::uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
    const float value =
        row[i] * scale + (apply_mask ? mask_row[i] : 0.0F);
    maximum = fmaxf(maximum, value);
  }
  reduce[threadIdx.x] = maximum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] =
          fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + stride]);
    __syncthreads();
  }
  maximum = reduce[0];
  __syncthreads();
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
    const float value =
        row[i] * scale + (apply_mask ? mask_row[i] : 0.0F);
    const float exponent = expf(value - maximum);
    row[i] = exponent;
    sum += exponent;
  }
  reduce[threadIdx.x] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = 1.0F / reduce[0];
  for (std::uint32_t i = threadIdx.x; i < count; i += blockDim.x)
    row[i] *= inverse;
}

__global__ void AttentionRowsKernel(const float* input, float* output,
                                    std::uint32_t count) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const std::uint32_t token = i / kHidden;
  const std::uint32_t oc = i % kHidden;
  const std::uint32_t head = oc / kHeadDim;
  const std::uint32_t d = oc % kHeadDim;
  output[i] =
      input[(static_cast<std::size_t>(head) * count + token) * kHeadDim + d];
}

__global__ void ResidualBiasKernel(float* hidden, const float* addition,
                                   const float* bias, std::uint32_t size,
                                   std::uint32_t width) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    hidden[i] += addition[i] + bias[i % width];
}

__global__ void GeluBiasKernel(const float* input, const float* bias,
                               float* output, std::uint32_t size,
                               std::uint32_t width) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    output[i] = GeluErf(input[i] + bias[i % width]);
}

__global__ void GeluKernel(float* values, std::uint32_t size) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    values[i] = GeluErf(values[i]);
}

// 2x2 pixel shuffle: merged[o][d*4+s] = post[perm[4*o+s]][d], where perm is
// inv_perm[ds_perm[j]] (the post-LN un-permute composed with the merge
// permutation).
__global__ void MergeKernel(const float* post, const std::int32_t* inv_perm,
                            const std::int32_t* ds_perm, float* merged,
                            std::uint32_t tokens, std::uint32_t merged_width) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t total =
      static_cast<std::uint32_t>(merged_width * (tokens / (kMerge * kMerge)));
  if (i >= total)
    return;
  const std::uint32_t out_token = i / merged_width;
  const std::uint32_t r = i % merged_width;
  const std::uint32_t d = r / (kMerge * kMerge);
  const std::uint32_t s = r % (kMerge * kMerge);
  const std::int32_t source =
      inv_perm[ds_perm[out_token * (kMerge * kMerge) + s]];
  merged[i] = post[static_cast<std::size_t>(source) * kHidden + d];
}

std::uint32_t Blocks(std::uint64_t elements) {
  return static_cast<std::uint32_t>((elements + kThreads - 1) / kThreads);
}

// SUPERROC_GLIMMER_VISION_WEIGHTS: bf16 is the default when the switch is
// unset. f32 keeps every projector GEMM weight resident as float32; bf16/f16
// store the GEMM weights in 16 bits and run those GEMMs with 16-bit inputs
// and f32 accumulation.
enum class WeightPrecision { kF32, kBF16, kF16 };

// The only tensors the half modes convert: the operands of the projection
// GEMMs. Biases, norms and the position table stay float32.
bool IsGemmTensor(std::string_view name) {
  if (name == "v.patch_embd.weight" || name == "mm.0.weight" ||
      name == "mm.1.weight" || name == "mm.2.weight") {
    return true;
  }
  if (!name.starts_with("v.blk."))
    return false;
  for (const std::string_view suffix :
       {".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
        ".attn_out.weight", ".ffn_up.weight", ".ffn_down.weight"}) {
    if (name.ends_with(suffix))
      return true;
  }
  return false;
}

// Host/device bit access to a float (the host pass cannot use the device
// intrinsic).
__host__ __device__ __forceinline__ std::uint32_t FloatBits(float value) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __float_as_uint(value);
#else
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
#endif
}

// Round-to-nearest-even float32 -> bf16 (same rounding as the engine's other
// bf16 host conversions).
__host__ __device__ __forceinline__ std::uint16_t FloatToBf16Bits(float value) {
  const std::uint32_t bits = FloatBits(value);
  return static_cast<std::uint16_t>(
      (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

// Round-to-nearest-even float32 -> f16 (IEEE subnormals, overflow to inf).
__host__ __device__ __forceinline__ std::uint16_t FloatToF16Bits(float value) {
  const std::uint32_t bits = FloatBits(value);
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t exponent = (bits >> 23) & 0xFFu;
  const std::uint32_t mantissa = bits & 0x7FFFFFu;
  if (exponent == 0xFFu) {
    return static_cast<std::uint16_t>(
        sign | (mantissa == 0 ? 0x7C00u : 0x7E00u));
  }
  const int biased = static_cast<int>(exponent) - 127 + 15;
  if (biased >= 0x1F)
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  if (biased <= 0) {
    if (biased < -10)
      return sign;
    const std::uint32_t m = mantissa | 0x800000u;
    const int shift = 14 - biased;
    std::uint32_t rounded = m >> shift;
    const std::uint32_t remainder = m & ((1u << shift) - 1u);
    const std::uint32_t halfway = 1u << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (rounded & 1u) != 0u))
      ++rounded;
    return static_cast<std::uint16_t>(sign | rounded);
  }
  const std::uint32_t m = mantissa >> 13;
  const std::uint32_t remainder = mantissa & 0x1FFFu;
  std::uint32_t rounded = (static_cast<std::uint32_t>(biased) << 10) | m;
  if (remainder > 0x1000u || (remainder == 0x1000u && (m & 1u) != 0u))
    ++rounded;
  return static_cast<std::uint16_t>(sign | rounded);
}

// Convert `elements` float activations to the resident weight type. In f16
// mode values that do not fit a half are counted before rounding (the counter
// is read once per encode).
template <bool kBF16>
__global__ void ConvertInputKernel(const float* input, std::uint16_t* output,
                                   std::uint32_t elements,
                                   std::uint32_t* overflow) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elements)
    return;
  const float value = input[i];
  if (!kBF16 && overflow != nullptr && fabsf(value) > 60000.0F)
    atomicAdd(overflow, 1u);
  output[i] = kBF16 ? FloatToBf16Bits(value) : FloatToF16Bits(value);
}

// The GEMM operand lookup: `half` is true only for the tensors Upload() stored
// in 16 bits.
struct WeightRef {
  const void* data{nullptr};
  bool half{false};
  [[nodiscard]] const float* AsFloat() const {
    return static_cast<const float*>(data);
  }
};

// Host-side dequantisation of one projector tensor to float32. Q4_K / Q6_K
// use the engine's canonical dequantisers (identical integer math to gguf-py).
std::vector<float> DequantizeHost(const core::GgufTensorInfo& tensor) {
  const std::size_t count = tensor.ElementCount();
  std::vector<float> out(count);
  switch (tensor.type) {
    case core::GgmlType::kF32:
      std::memcpy(out.data(), tensor.data, count * sizeof(float));
      break;
    case core::GgmlType::kBF16: {
      const auto* source = static_cast<const std::uint16_t*>(tensor.data);
      for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t bits =
            static_cast<std::uint32_t>(source[i]) << 16;
        std::memcpy(&out[i], &bits, sizeof(bits));
      }
      break;
    }
    case core::GgmlType::kF16: {
      const auto* source = static_cast<const std::uint16_t*>(tensor.data);
      for (std::size_t i = 0; i < count; ++i)
        out[i] = quant::Fp16ToFloat(source[i]);
      break;
    }
    case core::GgmlType::kQ4_0:
      quant::DequantizeQ4_0(tensor.data, out.data(), count);
      break;
    case core::GgmlType::kQ4_1:
      quant::DequantizeQ4_1(tensor.data, out.data(), count);
      break;
    case core::GgmlType::kQ5_0:
      quant::DequantizeQ5_0(tensor.data, out.data(), count);
      break;
    case core::GgmlType::kQ8_0:
      quant::DequantizeQ8_0(tensor.data, out.data(), count);
      break;
    case core::GgmlType::kQ3_K:
      quant::DequantizeQ3_K(tensor.data, out.data(), count);
      break;
    case core::GgmlType::kQ4_K:
      quant::DequantizeQ4_K(tensor.data, out.data(), count);
      break;
    case core::GgmlType::kQ5_K:
      quant::DequantizeQ5_K(tensor.data, out.data(), count);
      break;
    case core::GgmlType::kQ6_K:
      quant::DequantizeQ6_K(tensor.data, out.data(), count);
      break;
    case core::GgmlType::kQ8_K:
      quant::DequantizeQ8_K(tensor.data, out.data(), count);
      break;
    case core::GgmlType::kIQ4_NL:
      quant::DequantizeIQ4_NL(tensor.data, out.data(), count);
      break;
    case core::GgmlType::kIQ4_XS:
      quant::DequantizeIQ4_XS(tensor.data, out.data(), count);
      break;
    default:
      throw std::invalid_argument(std::string("unsupported vision tensor ") +
                                  std::string(tensor.name) + " type " +
                                  std::string(core::ToString(tensor.type)));
  }
  return out;
}

}  // namespace

struct Encoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  std::uint32_t output_width{0};
  float eps{1e-5F};
  bool is_1_5{false};
  std::unordered_map<std::string, Allocation> weights;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  std::size_t resident{0};
  WeightPrecision precision{WeightPrecision::kBF16};
  superroc::hip::HipblasLtGemm matrix;
  // Grow-only 16-bit activation scratch for the half-precision GEMMs.
  Allocation input_scratch;
  std::size_t input_scratch_elements{0};
  // f16-only count of inputs whose magnitude exceeds the half range.
  Allocation overflow_counter;
  bool uploaded{false};

  Impl(const std::filesystem::path& path, std::uint32_t width)
      : output_width(width) {
    if (const char* mode = std::getenv("SUPERROC_GLIMMER_VISION_WEIGHTS");
        mode != nullptr && *mode != '\0') {
      const std::string_view value(mode);
      if (value == "f32") {
        precision = WeightPrecision::kF32;
      } else if (value == "bf16") {
        precision = WeightPrecision::kBF16;
      } else if (value == "f16") {
        precision = WeightPrecision::kF16;
      } else {
        throw std::invalid_argument(
            "unsupported SUPERROC_GLIMMER_VISION_WEIGHTS value (f32|bf16|f16): " +
            std::string(value));
      }
    }
    std::string error;
    reader = core::GgufReader::OpenFile(path, &error,
                                        core::GgufReader::FileRole::kSidecar);
    if (!reader)
      throw std::invalid_argument(error);
    const auto expect = [&](std::string_view key, std::uint64_t value) {
      if (reader->GetMetadataUint64(key) != value) {
        throw std::invalid_argument("incompatible vision metadata: " +
                                    std::string(key));
      }
    };
    expect("clip.vision.projection_dim", width);
    expect("clip.vision.patch_size", kPatch);
    expect("clip.vision.embedding_length", kHidden);
    expect("clip.vision.feed_forward_length", kFfn);
    expect("clip.vision.block_count", kLayers);
    expect("clip.vision.attention.head_count", kHeads);
    expect("clip.vision.spatial_merge_size", kMerge);
    const auto eps_value = reader->GetMetadataFloat32(
        "clip.vision.attention.layer_norm_epsilon");
    // The projector type key moved between converter generations.
    const auto projector = reader->GetMetadataString("clip.projector_type")
                               .value_or(reader->GetMetadataString(
                                   "clip.vision.projector_type")
                                             .value_or(""));
    const auto use_gelu = reader->GetMetadataBool("clip.use_gelu");
    if (reader->GetMetadataString("general.architecture") != "clip" ||
        reader->GetMetadataString("general.type") != "mmproj" ||
        reader->GetMetadataBool("clip.has_vision_encoder") != true ||
        (projector != "muse-glimmer" && projector != "muse-glimmer-1.5") ||
        (use_gelu.has_value() && *use_gelu != true) ||
        !eps_value || !(*eps_value > 0.0F)) {
      throw std::invalid_argument(
          "vision sidecar does not match the Muse-Glimmer projector");
    }
    is_1_5 = projector == "muse-glimmer-1.5";
    eps = *eps_value;
    for (const auto key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
      const auto* value = reader->FindMetadata(key);
      const auto* array =
          value ? std::get_if<std::vector<double>>(&value->value) : nullptr;
      if (!array || *array != std::vector<double>{0.5, 0.5, 0.5}) {
        throw std::invalid_argument("unsupported Muse-Glimmer normalisation");
      }
    }
    const auto require = [&](const std::string& name,
                             std::initializer_list<std::uint64_t> shape,
                             std::initializer_list<core::GgmlType> types) {
      const auto* tensor = reader->FindTensor(name);
      if (tensor == nullptr ||
          tensor->dimensions != std::vector<std::uint64_t>(shape)) {
        throw std::invalid_argument("invalid vision tensor: " + name);
      }
      for (const auto type : types) {
        if (tensor->type == type)
          return;
      }
      throw std::invalid_argument("invalid vision tensor type: " + name);
    };
    // Any layout the host dequantisers above read; Q4_1/Q8_0 in the 1.5
    // sidecar, Q4_K/Q6_K in older ones.
    const auto require_weight = [&](const std::string& name,
                                    std::uint64_t in, std::uint64_t out) {
      const auto* tensor = reader->FindTensor(name);
      if (tensor == nullptr ||
          tensor->dimensions != std::vector<std::uint64_t>{in, out}) {
        throw std::invalid_argument("invalid vision tensor: " + name);
      }
      switch (tensor->type) {
        case core::GgmlType::kF16:
        case core::GgmlType::kBF16:
        case core::GgmlType::kQ4_0:
        case core::GgmlType::kQ4_1:
        case core::GgmlType::kQ5_0:
        case core::GgmlType::kQ8_0:
        case core::GgmlType::kQ3_K:
        case core::GgmlType::kQ4_K:
        case core::GgmlType::kQ5_K:
        case core::GgmlType::kQ6_K:
        case core::GgmlType::kQ8_K:
        case core::GgmlType::kIQ4_NL:
        case core::GgmlType::kIQ4_XS:
          return;
        default:
          throw std::invalid_argument("invalid vision tensor type: " + name);
      }
    };
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
      const auto prefix = "v.blk." + std::to_string(layer) + ".";
      for (const auto* norm : {"ln1", "ln2"}) {
        require(prefix + norm + ".weight", {kHidden},
                {core::GgmlType::kF32});
        require(prefix + norm + ".bias", {kHidden}, {core::GgmlType::kF32});
      }
      for (const auto* name : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
        require_weight(prefix + name + ".weight", kHidden, kHidden);
        require(prefix + name + ".bias", {kHidden}, {core::GgmlType::kF32});
      }
      require_weight(prefix + "ffn_up.weight", kHidden, kFfn);
      require(prefix + "ffn_up.bias", {kFfn}, {core::GgmlType::kF32});
      require_weight(prefix + "ffn_down.weight", kFfn, kHidden);
      require(prefix + "ffn_down.bias", {kHidden}, {core::GgmlType::kF32});
    }
    require("v.patch_embd.weight", {kPatch, kPatch, 3, kHidden},
            {core::GgmlType::kF32, core::GgmlType::kBF16, core::GgmlType::kF16});
    // 1.5 splits the temporal (pt=2) patch convolution into two slabs; a
    // still image sums them (the reference's build_inp_temporal_merge).
    const auto* slab = reader->FindTensor("v.patch_embd.weight.1");
    if (slab != nullptr &&
        (slab->dimensions !=
             std::vector<std::uint64_t>{kPatch, kPatch, 3, kHidden} ||
         (slab->type != core::GgmlType::kF32 &&
          slab->type != core::GgmlType::kBF16 &&
          slab->type != core::GgmlType::kF16))) {
      throw std::invalid_argument("invalid vision tensor: v.patch_embd.weight.1");
    }
    require("v.position_embd.weight", {kHidden, 1024},
            {core::GgmlType::kF32});
    require("v.pre_ln.weight", {kHidden}, {core::GgmlType::kF32});
    require("v.pre_ln.bias", {kHidden}, {core::GgmlType::kF32});
    require("v.post_ln.weight", {kHidden}, {core::GgmlType::kF32});
    require("v.post_ln.bias", {kHidden}, {core::GgmlType::kF32});
    require("mm.0.weight", {kMergeHidden, 4096}, {core::GgmlType::kBF16});
    require("mm.1.weight", {4096, 4096}, {core::GgmlType::kBF16});
    require("mm.2.weight", {4096, width}, {core::GgmlType::kBF16});
    if (reader->GetTensorCount() != (slab != nullptr ? 810u : 809u)) {
      throw std::invalid_argument(
          "unexpected tensors in Muse-Glimmer projector");
    }
  }

  ~Impl() {
    if (stream != nullptr)
      (void)hipStreamSynchronize(stream);
    weights.clear();
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  void Upload() {
    if (uploaded)
      return;
    if (stream == nullptr)
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Check(hipStreamSynchronize(stream));
    weights.clear();
    resident = 0;
    if (blas == nullptr)
      CheckBlas(hipblasCreate(&blas));
    CheckBlas(hipblasSetStream(blas, stream));
    const auto* slab = reader->FindTensor("v.patch_embd.weight.1");
    for (const auto& tensor : reader->GetTensors()) {
      if (tensor.name == "v.patch_embd.weight.1")
        continue;
      std::vector<float> host = DequantizeHost(tensor);
      if (tensor.name == "v.patch_embd.weight" && slab != nullptr) {
        const std::vector<float> second = DequantizeHost(*slab);
        if (second.size() != host.size())
          throw std::invalid_argument("invalid vision tensor: v.patch_embd.weight.1");
        for (std::size_t i = 0; i < host.size(); ++i)
          host[i] += second[i];
      }
      if (precision != WeightPrecision::kF32 && IsGemmTensor(tensor.name)) {
        std::vector<std::uint16_t> packed(host.size());
        if (precision == WeightPrecision::kBF16) {
          for (std::size_t i = 0; i < host.size(); ++i)
            packed[i] = FloatToBf16Bits(host[i]);
        } else {
          for (std::size_t i = 0; i < host.size(); ++i)
            packed[i] = FloatToF16Bits(host[i]);
        }
        const std::size_t bytes = packed.size() * sizeof(std::uint16_t);
        Allocation buffer = Allocation::Weight(bytes);
        Check(hipMemcpyAsync(buffer.data, packed.data(), bytes,
                             hipMemcpyHostToDevice, stream));
        Check(hipStreamSynchronize(stream));
        resident += bytes;
        weights.emplace(std::string(tensor.name), std::move(buffer));
        continue;
      }
      const std::size_t bytes = host.size() * sizeof(float);
      Allocation buffer = Allocation::Weight(bytes);
      Check(hipMemcpyAsync(buffer.data, host.data(), bytes,
                           hipMemcpyHostToDevice, stream));
      Check(hipStreamSynchronize(stream));
      resident += bytes;
      weights.emplace(std::string(tensor.name), std::move(buffer));
    }
    uploaded = true;
  }

  [[nodiscard]] WeightRef Weight(const std::string& name) const {
    return WeightRef{weights.at(name).data,
                     precision != WeightPrecision::kF32 &&
                         IsGemmTensor(name)};
  }

  // Zero the f16 overflow counter for this encode and return it.
  std::uint32_t* PrepareOverflowCounter() {
    if (overflow_counter.data == nullptr)
      overflow_counter = Allocation(sizeof(std::uint32_t));
    Check(hipMemsetAsync(overflow_counter.data, 0, sizeof(std::uint32_t),
                         stream));
    return overflow_counter.As<std::uint32_t>();
  }

  // Grow-only activation scratch: reallocations only grow and only happen
  // while no kernel can still be reading the old buffer.
  void EnsureInputScratch(std::size_t elements) {
    if (elements <= input_scratch_elements)
      return;
    std::size_t capacity =
        input_scratch_elements == 0 ? elements : input_scratch_elements;
    while (capacity < elements)
      capacity *= 2;
    Check(hipStreamSynchronize(stream));
    input_scratch = Allocation(capacity * sizeof(std::uint16_t));
    input_scratch_elements = capacity;
  }

  void Gemm(const WeightRef& weight, const float* input, float* output,
            std::uint32_t rows, std::uint32_t out, std::uint32_t in,
            VisionTimer* timer = nullptr,
            VisionStage gemm_stage = VisionStage::kOther) {
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    if (!weight.half) {
      if (timer != nullptr)
        timer->Begin(gemm_stage);
      CheckBlas(hipblasSgemm(
          blas, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(out),
          static_cast<int>(rows), static_cast<int>(in), &alpha,
          static_cast<const float*>(weight.data), static_cast<int>(in), input,
          static_cast<int>(in), &beta, output, static_cast<int>(out)));
      if (timer != nullptr)
        timer->End();
      return;
    }
    const std::size_t elements =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(in);
    EnsureInputScratch(elements);
    auto* packed_input = input_scratch.As<std::uint16_t>();
    if (timer != nullptr)
      timer->Begin(VisionStage::kConvertInput);
    if (precision == WeightPrecision::kBF16) {
      ConvertInputKernel<true><<<Blocks(elements), kThreads, 0, stream>>>(
          input, packed_input, static_cast<std::uint32_t>(elements), nullptr);
    } else {
      ConvertInputKernel<false><<<Blocks(elements), kThreads, 0, stream>>>(
          input, packed_input, static_cast<std::uint32_t>(elements),
          overflow_counter.As<std::uint32_t>());
    }
    CheckLaunch();
    if (timer != nullptr)
      timer->End();
    const hipDataType type =
        precision == WeightPrecision::kBF16 ? HIP_R_16BF : HIP_R_16F;
    if (timer != nullptr)
      timer->Begin(gemm_stage);
    // The text side's matrix route takes the same layout. It refuses a
    // shape it has no kernel for.
    const bool done = precision == WeightPrecision::kBF16 && UseFusedVision() &&
                      matrix.RunBf16(weight.data, packed_input, output, rows,
                                     out, in, stream);
    if (!done)
      CheckBlas(hipblasGemmEx(
          blas, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(out),
          static_cast<int>(rows), static_cast<int>(in), &alpha, weight.data,
          type, static_cast<int>(in), packed_input, type, static_cast<int>(in),
          &beta, output, HIP_R_32F, static_cast<int>(out), HIPBLAS_COMPUTE_32F,
          HIPBLAS_GEMM_DEFAULT));
    if (timer != nullptr)
      timer->End();
  }
};

Encoder::Encoder(const std::filesystem::path& path, std::uint32_t width)
    : impl_(std::make_unique<Impl>(path, width)) {}
Encoder::~Encoder() = default;

std::shared_ptr<Encoder> Encoder::Open(const std::filesystem::path& path,
                                       std::uint32_t output_width) {
  return std::make_shared<Encoder>(path, output_width);
}

std::size_t Encoder::ResidentBytes() const noexcept {
  return impl_->resident;
}
void Encoder::Upload() { impl_->Upload(); }
bool Encoder::IsGlimmer15() const noexcept { return impl_->is_1_5; }

std::vector<float> Encoder::PositionEmbeddings(std::uint32_t grid_w,
                                               std::uint32_t grid_h) const {
  if (grid_w == 0 || grid_h == 0)
    throw std::invalid_argument("vision grid must not be empty");
  const auto* tensor = impl_->reader->FindTensor("v.position_embd.weight");
  if (tensor == nullptr)
    throw std::logic_error("vision projector has no position table");
  const std::vector<float> table = DequantizeHost(*tensor);
  constexpr std::uint32_t kGrid = 32;
  if (table.size() != std::size_t{kHidden} * kGrid * kGrid)
    throw std::logic_error("vision position table is not 32x32");
  std::vector<float> out(std::size_t{grid_w} * grid_h * kHidden);
  if (grid_w == kGrid && grid_h == kGrid) {
    out = table;
    return out;
  }
  // 1.5 reads the table in row-major (i, j) order. An environment override
  // keeps the 1.0 bilinear path so the two layouts can be compared.
  bool use_ij = impl_->is_1_5;
  if (const char* mode = std::getenv("SUPERROC_GLIMMER_VISION_POS");
      mode != nullptr && *mode != '\0') {
    const std::string_view value(mode);
    if (value == "bilinear")
      use_ij = false;
    else if (value == "ij")
      use_ij = true;
    else
      throw std::invalid_argument(
          "unsupported SUPERROC_GLIMMER_VISION_POS value (bilinear|ij)");
  }
  if (use_ij)
    return IjPositionEmbeddings(table.data(), kHidden, kGrid, grid_w, grid_h);
  // The 1.0 graph's upscale, bilinear with align_corners=false: sample
  // at (i + 0.5) * src/dst - 0.5 with clamped edges. The graph samples
  // ne0=x (width), ne1=y (height).
  const float sf_x = static_cast<float>(grid_w) / kGrid;
  const float sf_y = static_cast<float>(grid_h) / kGrid;
  for (std::uint32_t y = 0; y < grid_h; ++y) {
    const float fy = (static_cast<float>(y) + 0.5F) / sf_y - 0.5F;
    int y0 = static_cast<int>(std::floor(fy));
    int y1 = y0 + 1;
    y0 = std::clamp(y0, 0, static_cast<int>(kGrid) - 1);
    y1 = std::clamp(y1, 0, static_cast<int>(kGrid) - 1);
    const float dy =
        std::clamp(fy - static_cast<float>(y0), 0.0F, 1.0F);
    for (std::uint32_t x = 0; x < grid_w; ++x) {
      const float fx = (static_cast<float>(x) + 0.5F) / sf_x - 0.5F;
      int x0 = static_cast<int>(std::floor(fx));
      int x1 = x0 + 1;
      x0 = std::clamp(x0, 0, static_cast<int>(kGrid) - 1);
      x1 = std::clamp(x1, 0, static_cast<int>(kGrid) - 1);
      const float dx =
          std::clamp(fx - static_cast<float>(x0), 0.0F, 1.0F);
      const auto at = [&](int row_y, int col_x) {
        return table.data() +
               (static_cast<std::size_t>(row_y) * kGrid +
                static_cast<std::uint32_t>(col_x)) *
                   kHidden;
      };
      const float* a = at(y0, x0);
      const float* b = at(y0, x1);
      const float* c = at(y1, x0);
      const float* d = at(y1, x1);
      float* row = out.data() +
                   (std::size_t{y} * grid_w + x) * kHidden;
      for (std::uint32_t k = 0; k < kHidden; ++k) {
        row[k] = a[k] * (1.0F - dx) * (1.0F - dy) +
                 b[k] * dx * (1.0F - dy) + c[k] * (1.0F - dx) * dy +
                 d[k] * dx * dy;
      }
    }
  }
  return out;
}

Encoder::Embedding::~Embedding() {
  if (data_ != nullptr)
    (void)hipFree(data_);
}

std::shared_ptr<const Encoder::Embedding> Encoder::Encode(
    const EncodeInputs& inputs, const Observer& observer,
    const CancellationCheck& is_cancelled) {
  const auto check_cancelled = [&] {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("vision encoding cancelled");
  };
  check_cancelled();
  if (inputs.width == 0 || inputs.height == 0 ||
      inputs.width % kPatch != 0 || inputs.height % kPatch != 0 ||
      inputs.pixels.size() !=
          std::size_t{inputs.width} * inputs.height * 3) {
    throw std::invalid_argument(
        "vision encoder requires a planar normalised RGB grid");
  }
  const std::uint32_t grid_w = inputs.width / kPatch;
  const std::uint32_t grid_h = inputs.height / kPatch;
  const std::uint32_t tokens = grid_w * grid_h;
  const bool fused = UseFusedVision();
  if (tokens % (kMerge * kMerge) != 0 ||
      inputs.sp_perm.size() != tokens || inputs.inv_perm.size() != tokens ||
      inputs.ds_perm.size() != tokens || inputs.pos_w.size() != tokens ||
      inputs.pos_h.size() != tokens) {
    throw std::invalid_argument("vision inputs do not match the patch grid");
  }
  if (!fused) {
    if (inputs.sp_mask.size() != std::size_t{tokens} * tokens) {
      throw std::invalid_argument(
          "vision inputs do not match the patch grid");
    }
  } else if (inputs.windows.empty() &&
             inputs.sp_mask.size() != std::size_t{tokens} * tokens) {
    throw std::invalid_argument("vision inputs do not match the patch grid");
  }
  impl_->Upload();
  const auto stream = impl_->stream;
  VisionTimer timer;
  timer.Arm(stream);
  const auto wall_started = timer.on ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
  std::uint32_t* overflow_counter = nullptr;
  if (impl_->precision == WeightPrecision::kF16)
    overflow_counter = impl_->PrepareOverflowCounter();
  const auto* pixels = inputs.pixels.data();
  const auto* host_sp_perm = inputs.sp_perm.data();
  const auto* host_inv_perm = inputs.inv_perm.data();
  const auto* host_ds_perm = inputs.ds_perm.data();
  const auto* host_pos_w = inputs.pos_w.data();
  const auto* host_pos_h = inputs.pos_h.data();
  const auto* host_sp_mask = inputs.sp_mask.data();
  if (!inputs.pos_embd.empty() &&
      inputs.pos_embd.size() != std::size_t{tokens} * kHidden) {
    throw std::invalid_argument(
        "vision position table does not match the patch grid");
  }

  const std::uint32_t merged = tokens / (kMerge * kMerge);
  const std::uint32_t ffn_elements = tokens * kFfn;
  const std::uint32_t hidden_elements = tokens * kHidden;

  auto copy_in = [&](Allocation& buffer, const void* source,
                     std::size_t bytes) {
    Check(hipMemcpyAsync(buffer.data, source, bytes, hipMemcpyHostToDevice,
                         stream));
  };

  Allocation device_pixels(inputs.pixels.size() * sizeof(float));
  Allocation patch_buffer(std::size_t{tokens} * kPatchDim * sizeof(float));
  Allocation hidden_a(std::size_t{hidden_elements} * sizeof(float));
  Allocation hidden_b(std::size_t{hidden_elements} * sizeof(float));
  Allocation normalized(std::size_t{ffn_elements} * sizeof(float));
  Allocation qkv(std::size_t{3} * hidden_elements * sizeof(float));
  Allocation qkv_layout;
  Allocation context(std::size_t{hidden_elements} * sizeof(float));
  Allocation scores;
  Allocation qkv_half;
  Allocation window_tiles_buf;
  Allocation global_tiles_buf;
  std::vector<AttentionTile> host_window_tiles;
  std::vector<AttentionTile> host_global_tiles;
  std::vector<std::uint32_t> host_windows;
  if (!fused) {
    qkv_layout = Allocation(std::size_t{3} * hidden_elements * sizeof(float));
    scores = Allocation(std::size_t{kHeads} * tokens * tokens * sizeof(float));
  } else {
    qkv_half =
        Allocation(std::size_t{3} * hidden_elements * sizeof(std::uint16_t));
    if (!inputs.windows.empty()) {
      host_windows.assign(inputs.windows.begin(), inputs.windows.end());
    } else {
      std::uint32_t offset = 0;
      while (offset < tokens) {
        std::uint32_t length = 0;
        const std::size_t base =
            std::size_t{offset} * tokens + offset;
        while (offset + length < tokens &&
               host_sp_mask[base + length] == 0.0F)
          ++length;
        if (length == 0)
          length = 1;
        host_windows.push_back(length);
        offset += length;
      }
    }
    std::size_t covered = 0;
    for (const std::uint32_t length : host_windows)
      covered += length;
    if (covered != tokens)
      throw std::invalid_argument("vision windows do not cover the patch grid");
    host_window_tiles = WindowTiles(host_windows);
    host_global_tiles = GlobalTiles(tokens);
    if (!host_window_tiles.empty())
      window_tiles_buf = Allocation(host_window_tiles.size() *
                                    sizeof(AttentionTile));
    if (!host_global_tiles.empty())
      global_tiles_buf = Allocation(host_global_tiles.size() *
                                    sizeof(AttentionTile));
  }
  Allocation work(std::size_t{std::max(ffn_elements, merged * kMergeHidden)} *
                  sizeof(float));
  Allocation merged_buffer(std::size_t{merged} * kMergeHidden * sizeof(float));
  Allocation permutations(std::size_t{5} * tokens * sizeof(std::int32_t));
  Allocation mask_buffer;
  if (!fused)
    mask_buffer = Allocation(std::size_t{tokens} * tokens * sizeof(float));

  timer.Begin(VisionStage::kUpload);
  copy_in(device_pixels, pixels, inputs.pixels.size() * sizeof(float));
  if (!fused) {
    copy_in(mask_buffer, host_sp_mask,
            std::size_t{tokens} * tokens * sizeof(float));
  } else {
    if (!host_window_tiles.empty())
      copy_in(window_tiles_buf, host_window_tiles.data(),
              host_window_tiles.size() * sizeof(AttentionTile));
    if (!host_global_tiles.empty())
      copy_in(global_tiles_buf, host_global_tiles.data(),
              host_global_tiles.size() * sizeof(AttentionTile));
  }
  auto* device_perms = permutations.As<std::int32_t>();
  const std::size_t perm_bytes = std::size_t{tokens} * sizeof(std::int32_t);
  Check(hipMemcpyAsync(device_perms, host_sp_perm, perm_bytes,
                       hipMemcpyHostToDevice, stream));
  Check(hipMemcpyAsync(device_perms + tokens, host_inv_perm, perm_bytes,
                       hipMemcpyHostToDevice, stream));
  Check(hipMemcpyAsync(device_perms + 2 * std::size_t{tokens}, host_ds_perm,
                       perm_bytes, hipMemcpyHostToDevice, stream));
  Check(hipMemcpyAsync(device_perms + 3 * std::size_t{tokens}, host_pos_w,
                       perm_bytes, hipMemcpyHostToDevice, stream));
  Check(hipMemcpyAsync(device_perms + 4 * std::size_t{tokens}, host_pos_h,
                       perm_bytes, hipMemcpyHostToDevice, stream));
  Allocation position_override;
  const float* position_table =
      impl_->Weight("v.position_embd.weight").AsFloat();
  if (!inputs.pos_embd.empty()) {
    position_override =
        Allocation(std::size_t{hidden_elements} * sizeof(float));
    copy_in(position_override, inputs.pos_embd.data(),
            std::size_t{hidden_elements} * sizeof(float));
    position_table = position_override.As<float>();
  }
  timer.End();
  Check(hipStreamSynchronize(stream));

  const auto observe = [&](std::string_view stage, const float* data,
                           std::size_t size) {
    if (!observer)
      return;
    std::vector<float> copy(size);
    Check(hipMemcpyAsync(copy.data(), data, size * sizeof(float),
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    observer(stage, copy);
  };

  float* hidden = hidden_a.As<float>();
  float* scratch = hidden_b.As<float>();

  timer.BeginGpu();
  timer.Begin(VisionStage::kPatchEmbed);
  PatchifyKernel<<<Blocks(std::size_t{tokens} * kPatchDim), kThreads, 0,
                   stream>>>(device_pixels.As<float>(),
                             patch_buffer.As<float>(), inputs.width,
                             inputs.height, grid_w, tokens);
  CheckLaunch();
  timer.End();
  impl_->Gemm(impl_->Weight("v.patch_embd.weight"), patch_buffer.As<float>(),
              hidden, tokens, kHidden, kPatchDim, timer.Ptr(),
              VisionStage::kPatchEmbed);
  AddPositionKernel<<<Blocks(hidden_elements), kThreads, 0, stream>>>(
      hidden, position_table, hidden_elements);
  CheckLaunch();
  observe("after_posemb", hidden, hidden_elements);

  // Sparse-window grouping: new token j is old token sp_perm[j].
  GatherTokensKernel<<<Blocks(hidden_elements), kThreads, 0, stream>>>(
      hidden, device_perms, scratch, hidden_elements, kHidden);
  CheckLaunch();
  std::swap(hidden, scratch);

  // The pre-LN output is the residual stream entering block 0 (clip.cpp
  // replaces cur with pre_ln(cur)); the raw gathered patches are not used
  // again, so normalise in place.  Each element is read before its own row
  // position is written, so aliasing input and output is safe.
  timer.Begin(VisionStage::kLayernorms);
  LayerNormKernel<<<tokens, kThreads, 0, stream>>>(
      hidden, impl_->Weight("v.pre_ln.weight").AsFloat(),
      impl_->Weight("v.pre_ln.bias").AsFloat(), hidden, kHidden, impl_->eps);
  CheckLaunch();
  timer.End();
  observe("pre_ln", hidden, hidden_elements);

  auto* q = qkv.As<float>();
  auto* k = q + hidden_elements;
  auto* v = k + hidden_elements;
  float* q_layout = nullptr;
  float* k_layout = nullptr;
  float* v_layout = nullptr;
  std::uint16_t* q_half = nullptr;
  std::uint16_t* k_half = nullptr;
  std::uint16_t* v_half = nullptr;
  if (!fused) {
    q_layout = qkv_layout.As<float>();
    k_layout = q_layout + hidden_elements;
    v_layout = k_layout + hidden_elements;
  } else {
    q_half = qkv_half.As<std::uint16_t>();
    k_half = q_half + hidden_elements;
    v_half = k_half + hidden_elements;
  }
  const std::int32_t* perm_inv = device_perms + tokens;
  const std::int32_t* perm_ds = device_perms + 2 * std::size_t{tokens};
  const std::int32_t* pos_w = device_perms + 3 * std::size_t{tokens};
  const std::int32_t* pos_h = device_perms + 4 * std::size_t{tokens};

  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    check_cancelled();
    const auto prefix = "v.blk." + std::to_string(layer) + ".";
    timer.Begin(VisionStage::kLayernorms);
    LayerNormKernel<<<tokens, kThreads, 0, stream>>>(
        hidden, impl_->Weight(prefix + "ln1.weight").AsFloat(),
        impl_->Weight(prefix + "ln1.bias").AsFloat(), normalized.As<float>(),
        kHidden, impl_->eps);
    CheckLaunch();
    timer.End();
    const bool diagnose = observer && layer == 0;
    if (diagnose)
      observe("layer0_ln1", normalized.As<float>(), hidden_elements);
    for (auto* destination : {q, k, v}) {
      const auto* name =
          destination == q ? "attn_q" : (destination == k ? "attn_k" : "attn_v");
      impl_->Gemm(impl_->Weight(prefix + name + ".weight"),
                  normalized.As<float>(), destination, tokens, kHidden,
                  kHidden, timer.Ptr(), VisionStage::kQkvGemm);
      AddBiasKernel<<<Blocks(hidden_elements), kThreads, 0, stream>>>(
          destination, impl_->Weight(prefix + name + ".bias").AsFloat(),
          hidden_elements, kHidden);
      CheckLaunch();
    }
    if (!fused) {
      timer.Begin(VisionStage::kQkvRopeLayout);
      QkvRopeKernel<<<Blocks(std::size_t{tokens} * kHidden / 2), kThreads, 0,
                      stream>>>(q, pos_w, pos_h, q_layout, tokens);
      CheckLaunch();
      QkvRopeKernel<<<Blocks(std::size_t{tokens} * kHidden / 2), kThreads, 0,
                      stream>>>(k, pos_w, pos_h, k_layout, tokens);
      CheckLaunch();
      QkvLayoutKernel<<<Blocks(hidden_elements), kThreads, 0, stream>>>(
          v, v_layout, tokens);
      CheckLaunch();
      timer.End();
      if (diagnose) {
        observe("layer0_q", q_layout, std::size_t{3} * hidden_elements);
        observe("layer0_v", v_layout, hidden_elements);
      }
    } else {
      timer.Begin(VisionStage::kQkvRopeLayout);
      QkvRopeHalfKernel<<<Blocks(std::size_t{tokens} * kHidden / 2), kThreads,
                          0, stream>>>(q, pos_w, pos_h, q_half, tokens);
      CheckLaunch();
      QkvRopeHalfKernel<<<Blocks(std::size_t{tokens} * kHidden / 2), kThreads,
                          0, stream>>>(k, pos_w, pos_h, k_half, tokens);
      CheckLaunch();
      QkvLayoutHalfKernel<<<Blocks(hidden_elements), kThreads, 0, stream>>>(
          v, v_half, tokens);
      CheckLaunch();
      timer.End();
    }

    if (!fused) {
      constexpr float one = 1.0F;
      constexpr float zero = 0.0F;
      timer.Begin(VisionStage::kAttnScoresGemm);
      CheckBlas(hipblasSgemmStridedBatched(
          impl_->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(tokens),
          static_cast<int>(tokens), static_cast<int>(kHeadDim), &one, k_layout,
          static_cast<int>(kHeadDim), static_cast<long long>(tokens) * kHeadDim,
          q_layout, static_cast<int>(kHeadDim),
          static_cast<long long>(tokens) * kHeadDim, &zero, scores.As<float>(),
          static_cast<int>(tokens),
          static_cast<long long>(tokens) * tokens, static_cast<int>(kHeads)));
      timer.End();
      const bool sparse =
          (layer + 1) % kSparseFactor != 0 && layer != kLayers - 1;
      const float attention_scale =
          1.0F / std::sqrt(static_cast<float>(kHeadDim));
      timer.Begin(VisionStage::kSoftmaxMask);
      SoftmaxMaskKernel<<<kHeads * tokens, kThreads, 0, stream>>>(
          scores.As<float>(), mask_buffer.As<float>(), tokens, attention_scale,
          sparse);
      CheckLaunch();
      timer.End();
      timer.Begin(VisionStage::kAttnContextGemm);
      CheckBlas(hipblasSgemmStridedBatched(
          impl_->blas, HIPBLAS_OP_N, HIPBLAS_OP_N, static_cast<int>(kHeadDim),
          static_cast<int>(tokens), static_cast<int>(tokens), &one, v_layout,
          static_cast<int>(kHeadDim), static_cast<long long>(tokens) * kHeadDim,
          scores.As<float>(), static_cast<int>(tokens),
          static_cast<long long>(tokens) * tokens, &zero, context.As<float>(),
          static_cast<int>(kHeadDim),
          static_cast<long long>(tokens) * kHeadDim, static_cast<int>(kHeads)));
      timer.End();
    } else {
      const bool sparse =
          (layer + 1) % kSparseFactor != 0 && layer != kLayers - 1;
      timer.Begin(VisionStage::kAttnScoresGemm);
      if (sparse) {
        const auto* tiles = window_tiles_buf.As<AttentionTile>();
        for (std::size_t begin = 0; begin < host_window_tiles.size();
             begin += 64) {
          const std::size_t chunk =
              std::min<std::size_t>(64, host_window_tiles.size() - begin);
          WindowAttention(q_half, k_half, v_half, scratch, tiles + begin,
                          static_cast<unsigned>(chunk), tokens, stream);
        }
      } else {
        const auto* tiles = global_tiles_buf.As<AttentionTile>();
        for (std::size_t begin = 0; begin < host_global_tiles.size();
             begin += 8) {
          if (begin > 0)
            check_cancelled();
          const std::size_t chunk =
              std::min<std::size_t>(8, host_global_tiles.size() - begin);
          WindowAttention(q_half, k_half, v_half, scratch, tiles + begin,
                          static_cast<unsigned>(chunk), tokens, stream);
        }
      }
      timer.End();
    }
    if (!fused) {
      AttentionRowsKernel<<<Blocks(hidden_elements), kThreads, 0, stream>>>(
          context.As<float>(), scratch, tokens);
      CheckLaunch();
      if (diagnose)
        observe("layer0_context", context.As<float>(), hidden_elements);
    }
    impl_->Gemm(impl_->Weight(prefix + "attn_out.weight"), scratch,
                work.As<float>(), tokens, kHidden, kHidden, timer.Ptr(),
                VisionStage::kAttnOutGemm);
    ResidualBiasKernel<<<Blocks(hidden_elements), kThreads, 0, stream>>>(
        hidden, work.As<float>(),
        impl_->Weight(prefix + "attn_out.bias").AsFloat(), hidden_elements,
        kHidden);
    CheckLaunch();
    if (diagnose)
      observe("layer0_res_attn", hidden, hidden_elements);

    timer.Begin(VisionStage::kLayernorms);
    LayerNormKernel<<<tokens, kThreads, 0, stream>>>(
        hidden, impl_->Weight(prefix + "ln2.weight").AsFloat(),
        impl_->Weight(prefix + "ln2.bias").AsFloat(), normalized.As<float>(),
        kHidden, impl_->eps);
    CheckLaunch();
    timer.End();
    if (diagnose)
      observe("layer0_ln2", normalized.As<float>(), hidden_elements);
    impl_->Gemm(impl_->Weight(prefix + "ffn_up.weight"),
                normalized.As<float>(), work.As<float>(), tokens, kFfn,
                kHidden, timer.Ptr(), VisionStage::kFfnUpGemm);
    if (diagnose)
      observe("layer0_up", work.As<float>(), ffn_elements);
    timer.Begin(VisionStage::kGelu);
    GeluBiasKernel<<<Blocks(ffn_elements), kThreads, 0, stream>>>(
        work.As<float>(), impl_->Weight(prefix + "ffn_up.bias").AsFloat(),
        normalized.As<float>(), ffn_elements, kFfn);
    CheckLaunch();
    timer.End();
    impl_->Gemm(impl_->Weight(prefix + "ffn_down.weight"),
                normalized.As<float>(), work.As<float>(), tokens, kHidden,
                kFfn, timer.Ptr(), VisionStage::kFfnDownGemm);
    ResidualBiasKernel<<<Blocks(hidden_elements), kThreads, 0, stream>>>(
        hidden, work.As<float>(),
        impl_->Weight(prefix + "ffn_down.bias").AsFloat(), hidden_elements,
        kHidden);
    CheckLaunch();
    observe("layer" + std::to_string(layer), hidden, hidden_elements);
  }

  timer.Begin(VisionStage::kLayernorms);
  LayerNormKernel<<<tokens, kThreads, 0, stream>>>(
      hidden, impl_->Weight("v.post_ln.weight").AsFloat(),
      impl_->Weight("v.post_ln.bias").AsFloat(), normalized.As<float>(),
      kHidden, impl_->eps);
  CheckLaunch();
  timer.End();
  timer.Begin(VisionStage::kMerge);
  MergeKernel<<<Blocks(std::size_t{merged} * kMergeHidden), kThreads, 0,
                stream>>>(normalized.As<float>(), perm_inv, perm_ds,
                          merged_buffer.As<float>(), tokens, kMergeHidden);
  CheckLaunch();
  timer.End();

  impl_->Gemm(impl_->Weight("mm.0.weight"), merged_buffer.As<float>(),
              work.As<float>(), merged, 4096, kMergeHidden, timer.Ptr(),
              VisionStage::kProjector);
  timer.Begin(VisionStage::kGelu);
  GeluKernel<<<Blocks(std::size_t{merged} * 4096), kThreads, 0, stream>>>(
      work.As<float>(), merged * 4096);
  CheckLaunch();
  timer.End();
  impl_->Gemm(impl_->Weight("mm.1.weight"), work.As<float>(),
              merged_buffer.As<float>(), merged, 4096, 4096, timer.Ptr(),
              VisionStage::kProjector);
  timer.Begin(VisionStage::kGelu);
  GeluKernel<<<Blocks(std::size_t{merged} * 4096), kThreads, 0, stream>>>(
      merged_buffer.As<float>(), merged * 4096);
  CheckLaunch();
  timer.End();

  auto embedding = std::shared_ptr<Embedding>(new Embedding);
  embedding->rows_ = merged;
  embedding->width_ = impl_->output_width;
  Check(hipMalloc(&embedding->data_,
                  std::size_t{merged} * impl_->output_width * sizeof(float)));
  impl_->Gemm(impl_->Weight("mm.2.weight"), merged_buffer.As<float>(),
              embedding->data_, merged, impl_->output_width, 4096, timer.Ptr(),
              VisionStage::kProjector);
  Check(hipGetLastError());
  timer.EndGpu();
  Check(hipStreamSynchronize(stream));
  if (timer.on) {
    const auto stage_ms = timer.Drain();
    const auto at = [&](VisionStage stage) {
      return stage_ms[static_cast<std::size_t>(stage)];
    };
    const double named =
        at(VisionStage::kPatchEmbed) + at(VisionStage::kLayernorms) +
        at(VisionStage::kQkvGemm) + at(VisionStage::kQkvRopeLayout) +
        at(VisionStage::kAttnScoresGemm) + at(VisionStage::kSoftmaxMask) +
        at(VisionStage::kAttnContextGemm) + at(VisionStage::kAttnOutGemm) +
        at(VisionStage::kFfnUpGemm) + at(VisionStage::kGelu) +
        at(VisionStage::kFfnDownGemm) + at(VisionStage::kMerge) +
        at(VisionStage::kProjector) + at(VisionStage::kConvertInput);
    const double gpu_total = at(VisionStage::kGpuTotal);
    const double other = gpu_total > named ? gpu_total - named : 0.0;
    const double wall_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wall_started)
            .count() +
        inputs.preprocess_ms;
    std::fprintf(
        stderr,
        "[vision-timing] tokens=%u merged=%u preprocess_ms=%.3f upload_ms=%.3f "
        "patch_embed_ms=%.3f layernorms_ms=%.3f qkv_gemm_ms=%.3f "
        "qkv_rope_layout_ms=%.3f attn_scores_gemm_ms=%.3f softmax_mask_ms=%.3f "
        "attn_context_gemm_ms=%.3f attn_out_gemm_ms=%.3f ffn_up_gemm_ms=%.3f "
        "gelu_ms=%.3f ffn_down_gemm_ms=%.3f merge_ms=%.3f projector_ms=%.3f "
        "convert_input_ms=%.3f other_ms=%.3f gpu_total_ms=%.3f wall_ms=%.3f\n",
        tokens, merged, inputs.preprocess_ms, at(VisionStage::kUpload),
        at(VisionStage::kPatchEmbed), at(VisionStage::kLayernorms),
        at(VisionStage::kQkvGemm), at(VisionStage::kQkvRopeLayout),
        at(VisionStage::kAttnScoresGemm), at(VisionStage::kSoftmaxMask),
        at(VisionStage::kAttnContextGemm), at(VisionStage::kAttnOutGemm),
        at(VisionStage::kFfnUpGemm), at(VisionStage::kGelu),
        at(VisionStage::kFfnDownGemm), at(VisionStage::kMerge),
        at(VisionStage::kProjector), at(VisionStage::kConvertInput), other,
        gpu_total, wall_ms);
    std::fflush(stderr);
  }
  if (overflow_counter != nullptr) {
    std::uint32_t overflow_inputs = 0;
    Check(hipMemcpy(&overflow_inputs, overflow_counter,
                    sizeof(overflow_inputs), hipMemcpyDeviceToHost));
    std::fprintf(stderr, "[glimmer-vision] f16 overflow inputs %u\n",
                 overflow_inputs);
    std::fflush(stderr);
  }
  // SUPERROC_GLIMMER_VISION_DUMP=<path> writes the projector rows that
  // feed the language model as raw float32 [merged][output_width]. Unset
  // leaves the encode path unchanged.
  if (const char* dump = std::getenv("SUPERROC_GLIMMER_VISION_DUMP");
      dump != nullptr && dump[0] != '\0') {
    const std::size_t count =
        std::size_t{merged} * impl_->output_width;
    std::vector<float> host(count);
    Check(hipMemcpy(host.data(), embedding->data_, count * sizeof(float),
                    hipMemcpyDeviceToHost));
    std::FILE* file = std::fopen(dump, "wb");
    if (file == nullptr) {
      throw std::runtime_error(std::string("vision dump open failed: ") +
                               dump);
    }
    if (std::fwrite(host.data(), sizeof(float), count, file) != count) {
      std::fclose(file);
      throw std::runtime_error(std::string("vision dump write failed: ") +
                               dump);
    }
    std::fclose(file);
    std::fprintf(stderr,
                 "[glimmer-vision] dump rows=%u width=%u path=%s\n", merged,
                 impl_->output_width, dump);
    std::fflush(stderr);
  }
  check_cancelled();
  observe("embedding", embedding->data_,
          std::size_t{merged} * impl_->output_width);
  return embedding;
}

}  // namespace superroc::models::glimmer::vision
