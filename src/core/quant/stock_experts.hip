#include "src/core/quant/stock_experts.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {
// Grid blocks for n threads of 256.
[[nodiscard]] dim3 Grid(std::size_t n) {
  return dim3(static_cast<unsigned int>((n + 255) / 256));
}
}  // namespace

#include "src/models/qwen38_flash_next/kernels/rocm/kq_routed.hpp"

namespace superroc::quant {
namespace {

// One compacted tile holds this many rows; every served (m, k) accepts it.
constexpr std::uint32_t kTileRows = 64;
// The register kernels read an input row in pieces of 256 values, so a row of
// another length is read past its end. The values are never used; this much
// room behind the last row keeps the reads inside the buffer.
constexpr std::size_t kRowReadPast = 256;
// Rows per chunk: the slot staging stays small while prompts still run in a
// few launches.
constexpr std::uint32_t kChunkRows = 1024;

[[nodiscard]] bool Fail(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
  return false;
}

[[nodiscard]] void* DevAlloc(std::size_t bytes, std::string* error_msg) {
  if (bytes == 0) {
    return nullptr;
  }
  void* p = nullptr;
  if (hipMalloc(&p, bytes) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = "stock experts: allocating the scratch failed";
    }
    return nullptr;
  }
  return p;
}

// One block per input row: the row's largest |x| picks the integer e >= 0
// with max * 2^-e <= 64, the row is stored as x * 2^-e in F16 (exact: a
// power of two changes no mantissa bit) and row_scale[row] = 2^e in F32.
// A row of zeros or with a non-finite value takes e = 0 (non-finite values
// go through as they are).
__global__ void ScaleCastKernel(const float* x, __half* out, float* row_scale,
                                std::uint32_t rows, std::uint32_t k) {
  __shared__ float red[256];
  __shared__ int bred[256];
  __shared__ float inv_scale;
  __shared__ float fwd_scale;
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (row >= rows) {
    return;
  }
  const float* xr = x + static_cast<std::size_t>(row) * k;
  __half* dst = out + static_cast<std::size_t>(row) * k;
  float mx = 0.0F;
  int bad = 0;
  for (std::uint32_t j = tid; j < k; j += 256) {
    const float v = xr[j];
    if (isnan(v) || isinf(v)) {
      bad = 1;
    } else {
      const float a = fabsf(v);
      if (a > mx) {
        mx = a;
      }
    }
  }
  red[tid] = mx;
  bred[tid] = bad;
  __syncthreads();
  for (std::uint32_t s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      if (red[tid + s] > red[tid]) {
        red[tid] = red[tid + s];
      }
      bred[tid] |= bred[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    int e = 0;
    if (bred[0] == 0 && red[0] > 0.0F) {
      float t = red[0];
      while (t > 64.0F) {
        t *= 0.5F;
        ++e;
      }
    }
    fwd_scale = ldexpf(1.0F, e);
    inv_scale = ldexpf(1.0F, -e);
    row_scale[row] = fwd_scale;
  }
  __syncthreads();
  for (std::uint32_t j = tid; j < k; j += 256) {
    dst[j] = __float2half(xr[j] * inv_scale);
  }
}

// One block per slot row: the F16 projection values times row_scale[row]
// are the true values in F32, the activation runs in F32 exactly as before,
// and the slot row's largest |mid| picks e >= 0 with max * 2^-e <= 256;
// mid * 2^-e is stored in F16 and slot_scale[slot] = 2^e in F32.
__global__ void ClampedReluScaledKernel(const __half* in, __half* out,
                                       const float* row_scale,
                                       float* slot_scale, std::uint32_t slots,
                                       std::uint32_t nslots,
                                       std::uint32_t width) {
  __shared__ float red[256];
  __shared__ int bred[256];
  __shared__ float inv_scale;
  __shared__ float fwd_scale;
  const std::uint32_t slot = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (slot >= nslots) {
    return;
  }
  const float rs = row_scale[slot / slots];
  const __half* ir = in + static_cast<std::size_t>(slot) * width;
  float mx = 0.0F;
  int bad = 0;
  for (std::uint32_t j = tid; j < width; j += 256) {
    const float v = __half2float(ir[j]) * rs;
    const float c = 16.0F * tanhf(v / 16.0F);
    const float a = c > 0.0F ? c * c : 0.0F;
    if (isnan(a) || isinf(a)) {
      bad = 1;
    } else if (a > mx) {
      mx = a;
    }
  }
  red[tid] = mx;
  bred[tid] = bad;
  __syncthreads();
  for (std::uint32_t s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      if (red[tid + s] > red[tid]) {
        red[tid] = red[tid + s];
      }
      bred[tid] |= bred[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    int e = 0;
    if (bred[0] == 0 && red[0] > 0.0F) {
      float t = red[0];
      while (t > 256.0F) {
        t *= 0.5F;
        ++e;
      }
    }
    fwd_scale = ldexpf(1.0F, e);
    inv_scale = ldexpf(1.0F, -e);
    slot_scale[slot] = fwd_scale;
  }
  __syncthreads();
  __half* dst = out + static_cast<std::size_t>(slot) * width;
  for (std::uint32_t j = tid; j < width; j += 256) {
    const float v = __half2float(ir[j]) * rs;
    const float c = 16.0F * tanhf(v / 16.0F);
    const float a = c > 0.0F ? c * c : 0.0F;
    dst[j] = __float2half(a * inv_scale);
  }
}

__global__ void SwiGluScaledKernel(const __half* gate, const __half* up,
                                   __half* mid, const float* row_scale,
                                   float* slot_scale, std::uint32_t slots,
                                   std::uint32_t nslots,
                                   std::uint32_t width) {
  __shared__ float red[256];
  __shared__ int bred[256];
  __shared__ float inv_scale;
  __shared__ float fwd_scale;
  const std::uint32_t slot = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (slot >= nslots) {
    return;
  }
  const float rs = row_scale[slot / slots];
  const __half* gr = gate + static_cast<std::size_t>(slot) * width;
  const __half* ur = up + static_cast<std::size_t>(slot) * width;
  float mx = 0.0F;
  int bad = 0;
  for (std::uint32_t j = tid; j < width; j += 256) {
    const float g = __half2float(gr[j]) * rs;
    const float u = __half2float(ur[j]) * rs;
    const float m = g / (1.0F + expf(-g)) * u;
    if (isnan(m) || isinf(m)) {
      bad = 1;
    } else {
      const float a = fabsf(m);
      if (a > mx) {
        mx = a;
      }
    }
  }
  red[tid] = mx;
  bred[tid] = bad;
  __syncthreads();
  for (std::uint32_t s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      if (red[tid + s] > red[tid]) {
        red[tid] = red[tid + s];
      }
      bred[tid] |= bred[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    int e = 0;
    if (bred[0] == 0 && red[0] > 0.0F) {
      float t = red[0];
      while (t > 256.0F) {
        t *= 0.5F;
        ++e;
      }
    }
    fwd_scale = ldexpf(1.0F, e);
    inv_scale = ldexpf(1.0F, -e);
    slot_scale[slot] = fwd_scale;
  }
  __syncthreads();
  __half* dst = mid + static_cast<std::size_t>(slot) * width;
  for (std::uint32_t j = tid; j < width; j += 256) {
    const float g = __half2float(gr[j]) * rs;
    const float u = __half2float(ur[j]) * rs;
    const float m = g / (1.0F + expf(-g)) * u;
    dst[j] = __float2half(m * inv_scale);
  }
}

__global__ void SituScaledKernel(const __half* gate_up, __half* mid,
                                 const float* row_scale, float* slot_scale,
                                 std::uint32_t slots, std::uint32_t nslots,
                                 std::uint32_t ff, float beta, float lb) {
  __shared__ float red[256];
  __shared__ int bred[256];
  __shared__ float inv_scale;
  __shared__ float fwd_scale;
  const std::uint32_t slot = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (slot >= nslots) {
    return;
  }
  const float rs = row_scale[slot / slots];
  const std::size_t base =
      static_cast<std::size_t>(slot) * 2 * static_cast<std::size_t>(ff);
  float mx = 0.0F;
  int bad = 0;
  for (std::uint32_t r = tid; r < ff; r += 256) {
    const float g = __half2float(gate_up[base + r]) * rs;
    const float u = __half2float(gate_up[base + ff + r]) * rs;
    const float act = beta * tanhf(g / beta) / (1.0F + expf(-g));
    const float lin = lb > 0.0F ? lb * tanhf(u / lb) : u;
    const float m = act * lin;
    if (isnan(m) || isinf(m)) {
      bad = 1;
    } else {
      const float a = fabsf(m);
      if (a > mx) {
        mx = a;
      }
    }
  }
  red[tid] = mx;
  bred[tid] = bad;
  __syncthreads();
  for (std::uint32_t s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      if (red[tid + s] > red[tid]) {
        red[tid] = red[tid + s];
      }
      bred[tid] |= bred[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    int e = 0;
    if (bred[0] == 0 && red[0] > 0.0F) {
      float t = red[0];
      while (t > 256.0F) {
        t *= 0.5F;
        ++e;
      }
    }
    fwd_scale = ldexpf(1.0F, e);
    inv_scale = ldexpf(1.0F, -e);
    slot_scale[slot] = fwd_scale;
  }
  __syncthreads();
  __half* dst = mid + static_cast<std::size_t>(slot) * ff;
  for (std::uint32_t r = tid; r < ff; r += 256) {
    const float g = __half2float(gate_up[base + r]) * rs;
    const float u = __half2float(gate_up[base + ff + r]) * rs;
    const float act = beta * tanhf(g / beta) / (1.0F + expf(-g));
    const float lin = lb > 0.0F ? lb * tanhf(u / lb) : u;
    dst[r] = __float2half(act * lin * inv_scale);
  }
}

__global__ void CombineKernel(const __half* down, const float* weights,
                              const float* slot_scale, float* out,
                              std::uint32_t rows, std::uint32_t slots,
                              std::uint32_t m) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * m;
  if (i >= total) {
    return;
  }
  const std::size_t row = i / m;
  const std::size_t j = i % m;
  float acc = 0.0F;
  for (std::uint32_t s = 0; s < slots; ++s) {
    const std::size_t slot = row * static_cast<std::size_t>(slots) + s;
    const float w = weights[slot];
    acc += w * slot_scale[slot] *
           __half2float(down[slot * m + j]);
  }
  out[i] = acc;
}

__global__ void RmsNormKernel(const float* x, const float* gain, float* out,
                              std::uint32_t rows, std::uint32_t m, float eps) {
  __shared__ float red[256];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (row >= rows) {
    return;
  }
  const float* xr = x + static_cast<std::size_t>(row) * m;
  float* dst = out + static_cast<std::size_t>(row) * m;
  float sum = 0.0F;
  for (std::uint32_t j = tid; j < m; j += 256) {
    const float v = xr[j];
    sum += v * v;
  }
  red[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      red[tid] += red[tid + stride];
    }
    __syncthreads();
  }
  const float inv = rsqrtf(red[0] / static_cast<float>(m) + eps);
  for (std::uint32_t j = tid; j < m; j += 256) {
    dst[j] = xr[j] * inv * gain[j];
  }
}

// SUPERROC_STOCK_EXPERTS_TRACE=1: after each stage print the largest
// magnitude and the number of non-finite values (waits for the stream;
// diagnosis only).
[[nodiscard]] bool TraceOn() {
  static const bool on = [] {
    const char* v = std::getenv("SUPERROC_STOCK_EXPERTS_TRACE");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return on;
}

template<typename T>
void TraceStage(const char* what, const T* device, std::size_t n,
                hipStream_t stream) {
  if (!TraceOn() || n == 0) {
    return;
  }
  std::vector<T> host(n);
  if (hipStreamSynchronize(stream) != hipSuccess ||
      hipMemcpy(host.data(), device, n * sizeof(T), hipMemcpyDeviceToHost) !=
          hipSuccess) {
    std::fprintf(stderr, "STOCK_TRACE %s: read failed\n", what);
    return;
  }
  float largest = 0.0F;
  std::size_t bad = 0;
  for (const T& v : host) {
    const float f = static_cast<float>(v);
    if (!std::isfinite(f)) {
      ++bad;
    } else {
      largest = std::max(largest, std::fabs(f));
    }
  }
  std::fprintf(stderr, "STOCK_TRACE %s n=%zu max=%g nonfinite=%zu\n", what, n,
               static_cast<double>(largest), bad);
}

[[nodiscard]] bool Launch(std::string* error_msg, const char* what) {
  if (hipGetLastError() != hipSuccess) {
    return Fail(error_msg, std::string("stock experts: ") + what +
                               " launch failed");
  }
  return true;
}

}  // namespace

bool StockExpertsTypeServed(core::GgmlType type, std::size_t m,
                            std::size_t k) noexcept {
  // SUPERROC_STOCK_EXPERTS=0 turns the shared routed path off: families
  // with their own per-expert code fall back to it, the others refuse.
  static const bool enabled = [] {
    const char* v = std::getenv("SUPERROC_STOCK_EXPERTS");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  if (!enabled) {
    return false;
  }
  return superroc_kq_routed_supported(static_cast<int>(type), kTileRows, m,
                                      k) != 0;
}

bool StockExpertsInit(StockExpertsHandle* handle, std::uint32_t max_rows,
                      std::uint32_t slots_per_row, std::uint32_t max_experts,
                      std::uint32_t k_in, std::uint32_t mid_width,
                      std::uint32_t m_down, std::uint32_t k_down,
                      bool merged_gate_up, void* stream,
                      std::string* error_msg, bool separate_gate_up) {
  if (handle == nullptr || max_rows == 0 || slots_per_row == 0 ||
      max_experts == 0 || k_in == 0 || mid_width == 0 || m_down == 0 ||
      k_down == 0 || (merged_gate_up && mid_width % 2 != 0) ||
      (merged_gate_up && separate_gate_up)) {
    return Fail(error_msg, "stock experts: init has no shape");
  }
  (void)stream;
  StockExpertsDestroy(handle);
  const std::uint32_t chunk = std::min(max_rows, kChunkRows);
  const std::size_t chunk_slots =
      static_cast<std::size_t>(chunk) * slots_per_row;
  const std::size_t map_rows = chunk_slots * kTileRows;
  handle->tiles = DevAlloc(chunk_slots * sizeof(std::int32_t), error_msg);
  handle->pad_bounds =
      DevAlloc((static_cast<std::size_t>(max_experts) + 1) *
               sizeof(std::int32_t),
               error_msg);
  handle->rows_in = DevAlloc(map_rows * sizeof(std::int32_t), error_msg);
  handle->rows_out = DevAlloc(map_rows * sizeof(std::int32_t), error_msg);
  handle->weights_dev =
      DevAlloc(chunk_slots * sizeof(float), error_msg);
  handle->x_half = DevAlloc(
      (static_cast<std::size_t>(chunk) * k_in + kRowReadPast) * sizeof(__half),
      error_msg);
  handle->mid_half =
      DevAlloc(((chunk_slots + 1) * mid_width + kRowReadPast) * sizeof(__half),
               error_msg);
  if (merged_gate_up) {
    handle->pack_half = DevAlloc(
        ((chunk_slots + 1) * (mid_width / 2) + kRowReadPast) * sizeof(__half),
        error_msg);
  }
  if (separate_gate_up) {
    handle->gate_half =
        DevAlloc((chunk_slots + 1) * mid_width * sizeof(__half), error_msg);
  }
  handle->down_half = DevAlloc((chunk_slots + 1) * m_down * sizeof(__half),
                               error_msg);
  handle->row_scale =
      DevAlloc(static_cast<std::size_t>(chunk) * sizeof(float), error_msg);
  handle->slot_scale =
      DevAlloc(chunk_slots * sizeof(float), error_msg);
  const std::size_t map_words =
      4 * chunk_slots + static_cast<std::size_t>(max_experts) + 1;
  handle->map = DevAlloc(map_words * sizeof(std::int32_t), error_msg);
  if (handle->tiles == nullptr || handle->pad_bounds == nullptr ||
      handle->rows_in == nullptr || handle->rows_out == nullptr ||
      handle->weights_dev == nullptr || handle->x_half == nullptr ||
      handle->mid_half == nullptr || handle->down_half == nullptr ||
      handle->row_scale == nullptr || handle->slot_scale == nullptr ||
      handle->map == nullptr ||
      (merged_gate_up && handle->pack_half == nullptr) ||
      (separate_gate_up && handle->gate_half == nullptr)) {
    StockExpertsDestroy(handle);
    return Fail(error_msg, "stock experts: allocating the scratch failed");
  }
  handle->chunk_rows = chunk;
  handle->slots_per_row = slots_per_row;
  handle->max_experts = max_experts;
  handle->k_in = k_in;
  handle->mid_width = mid_width;
  handle->m_down = m_down;
  handle->k_down = k_down;
  handle->merged = merged_gate_up;
  handle->separate = separate_gate_up;
  handle->host_tiles.assign(chunk_slots, 0);
  handle->host_bounds.assign(static_cast<std::size_t>(max_experts) + 1, 0);
  handle->host_in.assign(map_rows, -1);
  handle->host_out.assign(map_rows, -1);
  handle->host_weights.assign(chunk_slots, 0.0F);
  handle->host_ids.assign(chunk_slots, 0);
  handle->host_map.assign(map_words, 0);
  handle->ok = true;
  return true;
}

bool StockExpertsEnsure(StockExpertsHandle* handle, std::uint32_t max_rows,
                        std::uint32_t slots_per_row, std::uint32_t max_experts,
                        std::uint32_t k_in, std::uint32_t mid_width,
                        std::uint32_t m_down, std::uint32_t k_down,
                        StockActivation activation, void* stream,
                        std::string* error_msg) {
  if (handle == nullptr) {
    return Fail(error_msg, "stock experts: the scratch is not initialized");
  }
  const bool want_merged = activation == StockActivation::kMergedSitu;
  const bool want_separate = activation == StockActivation::kSwiGlu;
  const std::uint32_t want_chunk = std::min(max_rows, kChunkRows);
  if (handle->ok && handle->chunk_rows == want_chunk &&
      handle->slots_per_row == slots_per_row &&
      handle->max_experts == max_experts && handle->k_in == k_in &&
      handle->mid_width == mid_width && handle->m_down == m_down &&
      handle->k_down == k_down && handle->merged == want_merged &&
      handle->separate == want_separate) {
    return true;
  }
  return StockExpertsInit(handle, max_rows, slots_per_row, max_experts, k_in,
                          mid_width, m_down, k_down, want_merged, stream,
                          error_msg, want_separate);
}

void StockExpertsDestroy(StockExpertsHandle* handle) {
  if (handle == nullptr) {
    return;
  }
  for (void* p :
       {handle->tiles, handle->pad_bounds, handle->rows_in, handle->rows_out,
        handle->weights_dev, handle->x_half, handle->mid_half,
        handle->pack_half, handle->gate_half, handle->down_half,
        handle->row_scale, handle->slot_scale, handle->map}) {
    if (p != nullptr) {
      (void)hipFree(p);
    }
  }
  *handle = StockExpertsHandle{};
}

bool StockExpertsRun(StockExpertsHandle* handle, const StockExpertsRunArgs& a,
                     std::string* error_msg) {
  if (handle == nullptr || !handle->ok) {
    return Fail(error_msg, "stock experts: the scratch is not initialized");
  }
  if (a.rows == 0) {
    return true;
  }
  const bool use_ids_dev = a.ids_device != nullptr;
  const bool use_wts_dev = a.weights_device != nullptr;
  if (((a.ids_host == nullptr && !use_ids_dev) ||
       (a.weights_host == nullptr && !use_wts_dev)) ||
      a.rows_device == nullptr || a.out_device == nullptr ||
      a.up.data == nullptr || a.down.data == nullptr || a.slots == 0 ||
      a.n_experts == 0 || a.n_experts > handle->max_experts ||
      a.slots > handle->slots_per_row) {
    return Fail(error_msg, "stock experts: run has no input, ids or output");
  }
  if (a.up.cols != handle->k_in || a.up.rows != handle->mid_width ||
      a.down.cols != handle->k_down || a.down.rows != handle->m_down) {
    return Fail(error_msg, "stock experts: run shape differs from the init");
  }
  if (a.activation == StockActivation::kSwiGlu) {
    if (a.gate.data == nullptr) {
      return Fail(error_msg, "stock experts: swiglu run has no gate matrix");
    }
    if (a.gate.type != a.up.type || a.gate.rows != a.up.rows ||
        a.gate.cols != a.up.cols) {
      return Fail(error_msg,
                  "stock experts: gate type " +
                      std::to_string(static_cast<int>(a.gate.type)) +
                      " with m=" + std::to_string(a.gate.rows) +
                      " k=" + std::to_string(a.gate.cols) +
                      " must match the up projection");
    }
  }
  if (!StockExpertsTypeServed(a.up.type, a.up.rows, a.up.cols)) {
    return Fail(error_msg, "stock experts: up type " +
                               std::to_string(static_cast<int>(a.up.type)) +
                               " with m=" + std::to_string(a.up.rows) +
                               " k=" + std::to_string(a.up.cols) +
                               " is not served by the routed kernels");
  }
  if (!StockExpertsTypeServed(a.down.type, a.down.rows, a.down.cols)) {
    return Fail(error_msg, "stock experts: down type " +
                               std::to_string(static_cast<int>(a.down.type)) +
                               " with m=" + std::to_string(a.down.rows) +
                               " k=" + std::to_string(a.down.cols) +
                               " is not served by the routed kernels");
  }
  if (a.activation == StockActivation::kSwiGlu &&
      !StockExpertsTypeServed(a.gate.type, a.gate.rows, a.gate.cols)) {
    return Fail(error_msg, "stock experts: gate type " +
                               std::to_string(static_cast<int>(a.gate.type)) +
                               " with m=" + std::to_string(a.gate.rows) +
                               " k=" + std::to_string(a.gate.cols) +
                               " is not served by the routed kernels");
  }
  hipStream_t stream = static_cast<hipStream_t>(a.stream);
  const std::uint32_t ff =
      a.activation == StockActivation::kMergedSitu
          ? handle->mid_width / 2
          : handle->mid_width;
  if (a.activation == StockActivation::kMergedSitu &&
      handle->mid_width % 2 != 0) {
    return Fail(error_msg, "stock experts: merged rows are not a gate/up pair");
  }
  if ((a.activation == StockActivation::kMergedSitu) != handle->merged ||
      (a.activation == StockActivation::kSwiGlu) != handle->separate) {
    return Fail(error_msg,
                "stock experts: run activation differs from the init");
  }
  auto* tiles = static_cast<std::int32_t*>(handle->tiles);
  auto* bounds = static_cast<std::int32_t*>(handle->pad_bounds);
  auto* rows_in = static_cast<std::int32_t*>(handle->rows_in);
  auto* rows_out = static_cast<std::int32_t*>(handle->rows_out);
  auto* weights_dev = static_cast<float*>(handle->weights_dev);
  auto* x_half = static_cast<__half*>(handle->x_half);
  auto* mid_half = static_cast<__half*>(handle->mid_half);
  auto* pack_half = static_cast<__half*>(handle->pack_half);
  auto* gate_half = static_cast<__half*>(handle->gate_half);
  auto* down_half = static_cast<__half*>(handle->down_half);
  auto* row_scale = static_cast<float*>(handle->row_scale);
  auto* slot_scale = static_cast<float*>(handle->slot_scale);
  const bool exact = superroc_kq_routed_forms_on() != 0;
  // One routed projection over the chunk's tile map.
  const auto project = [&](const StockExpertMat& mat, const __half* x,
                           const std::int32_t* rows, __half* out,
                           const float* scales, std::uint32_t n_tiles,
                           std::uint32_t max_rows) {
    const int type = static_cast<int>(mat.type);
    if (exact) {
      return superroc_kq_routed_step_f16(type, mat.data, x, tiles, n_tiles,
                                         max_rows, bounds, rows, rows_out, out,
                                         mat.rows, mat.cols, scales, stream);
    }
    if (scales != nullptr) {
      return superroc_kq_routed_scaled_f16(
          type, mat.data, x, tiles, n_tiles, kTileRows, bounds, rows, rows_out,
          out, mat.rows, mat.cols, scales, stream);
    }
    return superroc_kq_routed_f16(type, mat.data, x, tiles, n_tiles, kTileRows,
                                  bounds, rows, rows_out, out, mat.rows,
                                  mat.cols, stream);
  };

  for (std::uint32_t base = 0; base < a.rows; base += handle->chunk_rows) {
    const std::uint32_t crows =
        std::min(handle->chunk_rows, a.rows - base);
    const std::size_t cslots =
        static_cast<std::size_t>(crows) * a.slots;
    // The uploads read the handle's host lists until the stream has run
    // them, so wait before the lists are written again.
    if (const hipError_t wait_rc = hipStreamSynchronize(stream);
        wait_rc != hipSuccess) {
      return Fail(error_msg,
                  std::string("stock experts: waiting for the stream failed (") +
                      hipGetErrorString(wait_rc) + ")");
    }
    // A device ids input is read back here, after the stream wait, so the
    // routing the map is built from is exactly what the stream wrote.
    const std::int32_t* ids = a.ids_host;
    if (use_ids_dev) {
      if (handle->host_ids.size() < cslots) {
        return Fail(error_msg, "stock experts: the scratch is short on ids");
      }
      if (hipMemcpy(handle->host_ids.data(),
                    a.ids_device + static_cast<std::size_t>(base) * a.slots,
                    cslots * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        return Fail(error_msg, "stock experts: reading back the ids failed");
      }
      ids = handle->host_ids.data();
    } else {
      ids += static_cast<std::size_t>(base) * a.slots;
    }
    // Two passes over the chunk's slots: counts, then each (row, slot)
    // pair appended to its expert's bucket, so the bucket order is
    // (row, slot) ascending, a pure function of the routing.
    std::vector<std::uint32_t> counts(a.n_experts, 0);
    for (std::size_t s = 0; s < cslots; ++s) {
      const std::int32_t e = ids[s];
      if (e < 0 || static_cast<std::uint32_t>(e) >= a.n_experts) {
        return Fail(error_msg, "stock experts: expert id " +
                                   std::to_string(e) + " outside 0.." +
                                   std::to_string(a.n_experts));
      }
      counts[static_cast<std::uint32_t>(e)]++;
    }
    std::vector<std::uint32_t> starts(a.n_experts + 1, 0);
    for (std::uint32_t e = 0; e < a.n_experts; ++e) {
      starts[e + 1] = starts[e] + counts[e];
    }
    std::vector<std::uint32_t> flat(cslots);
    std::vector<std::uint32_t> cursor(starts.begin(), starts.end() - 1);
    for (std::uint32_t rr = 0; rr < crows; ++rr) {
      for (std::uint32_t ss = 0; ss < a.slots; ++ss) {
        const std::uint32_t e =
            static_cast<std::uint32_t>(ids[rr * a.slots + ss]);
        flat[cursor[e]++] = rr * a.slots + ss;
      }
    }
    // Tiles and row lists, one (expert, tile) entry per tile_rows rows of
    // the expert's bucket. Exact lists hold the routed rows only, so the
    // kernels skip the empty part of a tile; padded lists fill every tile
    // with rows that read zeros and store nothing.
    std::uint32_t n_tiles = 0;
    std::uint32_t max_rows = 0;
    std::size_t at = 0;
    for (std::uint32_t e = 0; e < a.n_experts; ++e) {
      // The kernels read bucket starts in rows, not in tiles.
      handle->host_bounds[e] = static_cast<std::int32_t>(at);
      max_rows = std::max(max_rows, counts[e]);
      const std::uint32_t tiles_e =
          (counts[e] + kTileRows - 1) / kTileRows;
      std::uint32_t done = 0;
      for (std::uint32_t j = 0; j < tiles_e; ++j) {
        handle->host_tiles[n_tiles++] = static_cast<std::int32_t>(
            e | (j << 16));
        const std::uint32_t tile_len =
            exact ? std::min(kTileRows, counts[e] - done) : kTileRows;
        for (std::uint32_t r = 0; r < tile_len; ++r) {
          if (done < counts[e]) {
            const std::uint32_t slot =
                flat[starts[e] + done++];
            handle->host_in[at] =
                static_cast<std::int32_t>(slot / a.slots);
            handle->host_out[at] = static_cast<std::int32_t>(slot);
          } else {
            handle->host_in[at] = -1;
            handle->host_out[at] = -1;
          }
          ++at;
        }
      }
    }
    handle->host_bounds[a.n_experts] = static_cast<std::int32_t>(at);
    const std::size_t map_len = at;
    // The device weights stay in place for the combine; the host weights
    // are copied because the caller's memory may go away once Run returns.
    const float* chunk_weights = nullptr;
    if (use_wts_dev) {
      chunk_weights =
          a.weights_device + static_cast<std::size_t>(base) * a.slots;
    } else {
      std::copy_n(a.weights_host + static_cast<std::size_t>(base) * a.slots,
                  cslots, handle->host_weights.begin());
      chunk_weights = weights_dev;
    }
    bool uploaded = true;
    if (exact) {
      // One copy: the list pointers move to their places in the block.
      auto* const map_dev = static_cast<std::int32_t*>(handle->map);
      std::size_t words = 0;
      const auto pack = [&](const void* src, std::size_t n) {
        std::memcpy(handle->host_map.data() + words, src,
                    n * sizeof(std::int32_t));
        words += n;
        return map_dev + words - n;
      };
      tiles = pack(handle->host_tiles.data(), n_tiles);
      bounds = pack(handle->host_bounds.data(),
                    static_cast<std::size_t>(a.n_experts) + 1);
      rows_in = pack(handle->host_in.data(), map_len);
      rows_out = pack(handle->host_out.data(), map_len);
      if (!use_wts_dev) {
        chunk_weights = reinterpret_cast<const float*>(
            pack(handle->host_weights.data(), cslots));
      }
      uploaded = hipMemcpyAsync(map_dev, handle->host_map.data(),
                                words * sizeof(std::int32_t),
                                hipMemcpyHostToDevice, stream) == hipSuccess;
    } else {
      uploaded = hipMemcpyAsync(
                     tiles, handle->host_tiles.data(),
                     static_cast<std::size_t>(n_tiles) * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream) == hipSuccess &&
                 hipMemcpyAsync(bounds, handle->host_bounds.data(),
                                (static_cast<std::size_t>(a.n_experts) + 1) *
                                    sizeof(std::int32_t),
                                hipMemcpyHostToDevice, stream) == hipSuccess &&
                 hipMemcpyAsync(rows_in, handle->host_in.data(),
                                map_len * sizeof(std::int32_t),
                                hipMemcpyHostToDevice, stream) == hipSuccess &&
                 hipMemcpyAsync(rows_out, handle->host_out.data(),
                                map_len * sizeof(std::int32_t),
                                hipMemcpyHostToDevice, stream) == hipSuccess &&
                 (use_wts_dev ||
                  hipMemcpyAsync(weights_dev, handle->host_weights.data(),
                                 cslots * sizeof(float), hipMemcpyHostToDevice,
                                 stream) == hipSuccess);
    }
    if (!uploaded) {
      return Fail(error_msg, "stock experts: uploading the tile map failed");
    }
    const float* chunk_rows =
        a.rows_device + static_cast<std::size_t>(base) * handle->k_in;
    auto* chunk_x = x_half;
    auto* chunk_mid = mid_half;
    auto* chunk_down = down_half;
    auto* chunk_row_scale = row_scale;
    auto* chunk_slot_scale = slot_scale;
    float* chunk_out =
        a.out_device + static_cast<std::size_t>(base) * handle->m_down;
    hipLaunchKernelGGL(ScaleCastKernel, dim3(crows), dim3(256), 0, stream,
                       chunk_rows, chunk_x, chunk_row_scale, crows,
                       handle->k_in);
    if (!Launch(error_msg, "cast")) {
      return false;
    }
    const std::size_t flat_x = static_cast<std::size_t>(crows) * handle->k_in;
    TraceStage("x_f32", chunk_rows, flat_x, stream);
    TraceStage("x_f16", chunk_x, flat_x, stream);
    TraceStage("row_scale", chunk_row_scale, crows, stream);
    int rc = project(a.up, chunk_x, rows_in, chunk_mid, a.up_scales_device,
                     n_tiles, max_rows);
    if (rc != 0) {
      return Fail(error_msg, "stock experts: the routed up projection failed");
    }
    __half* down_in = chunk_mid;
    const std::uint32_t nslots32 = static_cast<std::uint32_t>(cslots);
    if (a.activation == StockActivation::kMergedSitu) {
      // The merged rows hold gate then up per slot; the SITU rows pack
      // into the side buffer so the down projection reads dense rows.
      hipLaunchKernelGGL(SituScaledKernel, dim3(nslots32), dim3(256), 0,
                         stream, chunk_mid, pack_half, chunk_row_scale,
                         chunk_slot_scale, a.slots, nslots32, ff,
                         a.situ.beta, a.situ.linear_beta);
      if (!Launch(error_msg, "situ")) {
        return false;
      }
      down_in = pack_half;
    } else if (a.activation == StockActivation::kSwiGlu) {
      // The gate rows run into the side buffer with the same scales rule
      // as the up rows, then silu(gate) * up packs into the up rows.
      const int gate_rc = project(a.gate, chunk_x, rows_in, gate_half,
                                  a.up_scales_device, n_tiles, max_rows);
      if (gate_rc != 0) {
        return Fail(error_msg,
                    "stock experts: the routed gate projection failed");
      }
      const std::size_t total = cslots * handle->mid_width;
      TraceStage("gate_f16", gate_half, total, stream);
      TraceStage("up_f16", chunk_mid, total, stream);
      hipLaunchKernelGGL(SwiGluScaledKernel, dim3(nslots32), dim3(256), 0,
                         stream, gate_half, chunk_mid, chunk_mid,
                         chunk_row_scale, chunk_slot_scale, a.slots, nslots32,
                         handle->mid_width);
      if (!Launch(error_msg, "swiglu")) {
        return false;
      }
      TraceStage("mid_f16", chunk_mid, total, stream);
    } else {
      hipLaunchKernelGGL(ClampedReluScaledKernel, dim3(nslots32), dim3(256), 0,
                         stream, chunk_mid, chunk_mid, chunk_row_scale,
                         chunk_slot_scale, a.slots, nslots32,
                         handle->mid_width);
      if (!Launch(error_msg, "activation")) {
        return false;
      }
    }
    TraceStage("slot_scale", chunk_slot_scale, cslots, stream);
    // The down inputs are the slot rows the up projection wrote.
    rc = project(a.down, down_in, rows_out, chunk_down, a.down_scales_device,
                 n_tiles, max_rows);
    if (rc != 0) {
      return Fail(error_msg, "stock experts: the routed down projection failed");
    }
    TraceStage("down_f16", chunk_down, cslots * handle->m_down, stream);
    const std::size_t total_out =
        static_cast<std::size_t>(crows) * handle->m_down;
    if (a.norm_gain_device != nullptr) {
      // Combine into the output rows first, then normalize in place.
      hipLaunchKernelGGL(CombineKernel, Grid(total_out),
                         dim3(256), 0, stream, chunk_down, chunk_weights,
                         chunk_slot_scale, chunk_out, crows, a.slots,
                         handle->m_down);
      if (!Launch(error_msg, "combine")) {
        return false;
      }
      hipLaunchKernelGGL(RmsNormKernel, dim3(crows), dim3(256), 0, stream,
                         chunk_out, a.norm_gain_device, chunk_out, crows,
                         handle->m_down, a.norm_eps);
      if (!Launch(error_msg, "norm")) {
        return false;
      }
    } else {
      hipLaunchKernelGGL(CombineKernel, Grid(total_out),
                         dim3(256), 0, stream, chunk_down, chunk_weights,
                         chunk_slot_scale, chunk_out, crows, a.slots,
                         handle->m_down);
      if (!Launch(error_msg, "combine")) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace superroc::quant
