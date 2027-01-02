#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <variant>

#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/models/minicpmo/vision/encoder.hpp"
#include "src/models/qwen/vision/fused_attention.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace superroc::models::minicpmo::vision {
namespace {

constexpr unsigned kHidden = 1152;
constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = kHidden / kHeads;
constexpr unsigned kFfn = 4304;
constexpr unsigned kFold = 4 * kHidden;
constexpr unsigned kDepth = 27;
constexpr unsigned kWindow = 6;
constexpr unsigned kPositionSide = 70;
constexpr unsigned kThreads = 256;
constexpr float kEpsilon = 1e-6F;
using Bf = hip_bfloat16;

void Check(hipError_t result) {
  if (result != hipSuccess)
    throw std::runtime_error(hipGetErrorString(result));
}

void Blas(hipblasStatus_t result) {
  if (result != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("MiniCPM-o hipBLAS error " +
                             std::to_string(result));
}

template<class T>
struct Buffer {
  T* data = nullptr;
  explicit Buffer(std::size_t size) {
    Check(hipMalloc(&data, size * sizeof(T)));
  }
  ~Buffer() { (void)hipFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

unsigned Blocks(unsigned size) {
  return (size + kThreads - 1) / kThreads;
}

template<class T>
__global__ void Pack(const T* input, __half* output, unsigned size) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    output[i] = __float2half(static_cast<float>(input[i]));
}

__global__ void Position(float* x, const float* bias, const __half* table,
                         unsigned h, unsigned w) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned row = i / kHidden;
  if (row >= h * w)
    return;
  const unsigned y = (row / w) * kPositionSide / h;
  const unsigned col = (row % w) * kPositionSide / w;
  const unsigned c = i % kHidden;
  x[i] +=
      bias[c] + __half2float(table[(y * kPositionSide + col) * kHidden + c]);
}

// Independent rows. Two passes avoid cancellation on nearly constant rows.
__global__ void Normalize(const float* x, const float* gain, const float* bias,
                          float* z, unsigned width) {
  __shared__ float sums[kThreads];
  __shared__ float mean;
  const unsigned t = threadIdx.x;
  x += blockIdx.x * width;
  z += blockIdx.x * width;
  for (unsigned pass = 0; pass < 2; ++pass) {
    float s = 0;
    for (unsigned j = t; j < width; j += kThreads) {
      const float v = x[j];
      s += pass ? (v - mean) * (v - mean) : v;
    }
    sums[t] = s;
    __syncthreads();
    for (unsigned stride = kThreads / 2; stride; stride /= 2) {
      if (t < stride)
        sums[t] += sums[t + stride];
      __syncthreads();
    }
    if (!pass && !t)
      mean = sums[0] / width;
    __syncthreads();
  }
  const float scale = rsqrtf(sums[0] / width + kEpsilon);
  for (unsigned j = t; j < width; j += kThreads)
    z[j] = (x[j] - mean) * scale * gain[j] + bias[j];
}

// Group each 2x2 in raster order. Contiguous groups can be interpreted
// either as four attention tokens or one 4608-channel row.
__global__ void Fold(const float* x, float* out, unsigned count, unsigned w) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const unsigned r = i / kHidden;
  const unsigned y = r / w;
  const unsigned col = r % w;
  const unsigned group = (y / 2) * (w / 2) + col / 2;
  out[(4 * group + 2 * (y % 2) + col % 2) * kHidden + i % kHidden] = x[i];
}

__global__ void Heads(const float* x, const float* bias, Bf* out, unsigned size,
                      unsigned length) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  const unsigned row = i / kHidden;
  const unsigned c = i % kHidden;
  const unsigned head = (row / length) * kHeads + c / kHeadDim;
  out[(head * length + row % length) * kHeadDim + c % kHeadDim] =
      Bf(x[i] + bias[c]);
}

__global__ void Add(float* dst, const float* src, const float* bias,
                    unsigned size, unsigned width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    dst[i] += (src ? src[i] : 0.F) + bias[i % width];
}

// The window merger keeps the mean of the four places it joins.
__global__ void WindowMean(const float* input, float* output, unsigned size) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  const unsigned first = i / kHidden * 4 * kHidden + i % kHidden;
  output[i] = 0.25F * (input[first] + input[first + kHidden] +
                       input[first + 2 * kHidden] + input[first + 3 * kHidden]);
}

__global__ void Gelu(float* x, const float* bias, unsigned size, unsigned width,
                     bool approximate) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  const float v = x[i] + bias[i % width];
  const float a = approximate
                      ? tanhf(0.7978845608028654F * v * (1 + 0.044715F * v * v))
                      : erff(v * 0.7071067811865475F);
  x[i] = 0.5F * v * (1 + a);
}

std::string Layer(unsigned n) {
  return "v.blk." + std::to_string(n) + ".";
}

void Validate(const core::GgufReader& reader) {
  if (reader.GetMetadataString("general.architecture") != "clip" ||
      reader.GetMetadataString("clip.projector_type") != "minicpmo5" ||
      reader.GetMetadataBool("clip.has_vision_encoder") != true ||
      reader.GetMetadataBool("clip.has_minicpmv_projector") != true ||
      reader.GetMetadataBool("clip.has_text_encoder") != false ||
      reader.GetMetadataBool("clip.use_gelu") != true ||
      reader.GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon") !=
          kEpsilon ||
      reader.GetMetadataUintArray("clip.vision.wa_layer_indexes") !=
          std::vector<std::uint64_t>{kWindow})
    throw std::runtime_error("Expected MiniCPM-o 5.5 clip vision sidecar");
  auto expect = [&](const char* key, unsigned n) {
    if (reader.GetMetadataUint64(key) != n)
      throw std::runtime_error(std::string("Invalid MiniCPM-o field ") + key);
  };
  expect("clip.minicpmv_version", 100046);
  expect("clip.vision.image_size", kScale);
  expect("clip.vision.patch_size", kPatch);
  expect("clip.vision.embedding_length", kHidden);
  expect("clip.vision.feed_forward_length", kFfn);
  expect("clip.vision.projection_dim", 0);
  expect("clip.vision.attention.head_count", kHeads);
  expect("clip.vision.block_count", kDepth);
  expect("clip.minicpmv_query_num", 64);
  expect("clip.vision.projector.scale_factor", 4);
  for (auto key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    const auto* field = reader.FindMetadata(key);
    const auto* values =
        field ? std::get_if<std::vector<double>>(&field->value) : nullptr;
    if (!values || *values != std::vector<double>{0.5, 0.5, 0.5})
      throw std::runtime_error("Invalid MiniCPM-o image normalization");
  }
  using Type = core::GgmlType;
  unsigned checked = 0;
  auto need = [&](const std::string& name, std::vector<std::uint64_t> shape,
                  Type type = Type::kF32) {
    const auto* t = reader.FindTensor(name);
    if (!t || t->dimensions != shape || t->type != type || !t->data ||
        t->size_bytes != t->ElementCount() * (type == Type::kF32 ? 4 : 2))
      throw std::runtime_error("Invalid MiniCPM-o tensor " + name);
    const auto addr = reinterpret_cast<std::uintptr_t>(t->data);
    for (const auto& region : reader.GetMappedRegions()) {
      const auto base = reinterpret_cast<std::uintptr_t>(region.data);
      if (addr >= base && addr - base <= region.size &&
          t->size_bytes <= region.size - (addr - base)) {
        ++checked;
        return;
      }
    }
    throw std::runtime_error("Truncated MiniCPM-o tensor " + name);
  };
  auto norm = [&](const std::string& prefix, unsigned size) {
    need(prefix + ".weight", {size});
    need(prefix + ".bias", {size});
  };
  auto dense = [&](const std::string& prefix, unsigned in, unsigned out) {
    need(prefix + ".weight", {in, out}, Type::kF16);
    need(prefix + ".bias", {out});
  };
  auto attention = [&](const std::string& prefix) {
    norm(prefix + "ln1", kHidden);
    for (auto proj : {"attn_q", "attn_k", "attn_v", "attn_out"})
      dense(prefix + proj, kHidden, kHidden);
  };
  need("v.patch_embd.weight", {kPatch, kPatch, 3, kHidden}, Type::kF16);
  need("v.patch_embd.bias", {kHidden});
  need("v.position_embd.weight", {kHidden, kMaxPatches}, Type::kF16);
  for (unsigned n = 0; n < kDepth; ++n) {
    const auto prefix = Layer(n);
    attention(prefix);
    norm(prefix + "ln2", kHidden);
    // This file labels the expansion "down" and contraction "up".
    dense(prefix + "ffn_down", kHidden, kFfn);
    dense(prefix + "ffn_up", kFfn, kHidden);
  }
  attention("v.vit_merger.");
  norm("v.vit_merger.ds_ln", kFold);
  dense("v.vit_merger.ds_ffn_up", kFold, 4 * kFfn);
  dense("v.vit_merger.ds_ffn_down", 4 * kFfn, kHidden);
  norm("v.post_ln", kHidden);
  norm("mm.input_norm", kFold);
  dense("mm.up", kFold, kFold);
  dense("mm.down", kFold, Encoder::kWidth);
  if (checked != reader.GetTensors().size())
    throw std::runtime_error("Unexpected MiniCPM-o vision tensor count");
}

}  // namespace

struct Encoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  std::string identity;
  hipStream_t stream = nullptr;
  hipblasHandle_t blas = nullptr;
  std::atomic<std::size_t> resident{0};
  void* storage = nullptr;
  std::unordered_map<std::string, std::size_t> offsets;

  explicit Impl(const std::filesystem::path& path, unsigned width) {
    if (width != kWidth)
      throw std::runtime_error("MiniCPM-o vision output width must be 2048");
    std::string error;
    reader = core::GgufReader::OpenFile(path, &error,
                                        core::GgufReader::FileRole::kSidecar);
    if (!reader)
      throw std::runtime_error("Cannot open MiniCPM-o vision file: " + error);
    Validate(*reader);
    identity = crypto::Sha256FileHex(path);
  }

  ~Impl() {
    if (blas)
      (void)hipblasDestroy(blas);
    if (storage)
      (void)hipFree(storage);
    if (stream)
      (void)hipStreamDestroy(stream);
  }

  void Upload() {
    if (resident.load())
      return;
    if (!stream)
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    if (!blas)
      Blas(hipblasCreate(&blas));
    Blas(hipblasSetStream(blas, stream));
    std::size_t total = 0;
    for (const auto& tensor : reader->GetTensors()) {
      offsets[std::string(tensor.name)] = total;
      total += (tensor.size_bytes + 255) / 256 * 256;
    }
    if (!storage)
      Check(::superroc::hip::AllocateDevice(&storage, total));
    for (const auto& tensor : reader->GetTensors()) {
      auto* ptr =
          static_cast<char*>(storage) + offsets.at(std::string(tensor.name));
      Check(hipMemcpy(ptr, tensor.data, tensor.size_bytes,
                      hipMemcpyHostToDevice));
    }
    resident.store(total);
  }

  template<class T = float>
  const T* Weight(const std::string& name) const {
    return reinterpret_cast<const T*>(static_cast<char*>(storage) +
                                      offsets.at(name));
  }

  template<class T>
  void Gemm(const std::string& name, const T* input, __half* packed, float* dst,
            unsigned rows, unsigned in, unsigned out) const {
    Pack<<<Blocks(rows * in), kThreads, 0, stream>>>(input, packed, rows * in);
    SUPERROC_CHECK_LAUNCH("vision pack");
    const auto* matrix = Weight<__half>(name + ".weight");
    if (qwen38_flash_next::rocm::UnquantizedF16Gemm(matrix, packed, dst, rows,
                                                    out, in, stream)) {
      SUPERROC_CHECK_LAUNCH("vision F16 GEMM");
      return;
    }
    constexpr float one = 1, zero = 0;
    Blas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in, &one,
                       matrix, HIP_R_16F, in, packed, HIP_R_16F, in, &zero, dst,
                       HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                       HIPBLAS_GEMM_DEFAULT));
  }

  void Run(Tile tile, const float* patches, float* result,
           const Observer& observer, const CancellationCheck& cancelled) const {
    const unsigned count = tile.patches();
    unsigned rows = count;
    const unsigned size = count * kHidden;
    Buffer<float> hidden(size), norm(size), temp(size), ff(count * kFfn);
    Buffer<__half> packed(count * kFfn);
    Buffer<Bf> qkv(3 * size), context(size);
    auto observe = [&](std::string_view stage, const float* ptr, unsigned n) {
      if (!observer)
        return;
      std::vector<float> host(n);
      Check(hipMemcpyAsync(host.data(), ptr, n * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
      Check(hipStreamSynchronize(stream));
      observer(stage, host);
    };
    auto normalize = [&](const std::string& name, const float* input,
                         unsigned n, unsigned width) {
      Normalize<<<n, kThreads, 0, stream>>>(input, Weight(name + ".weight"),
                                            Weight(name + ".bias"), norm.data,
                                            width);
      SUPERROC_CHECK_LAUNCH("vision layer norm");
    };
    auto project = [&](const std::string& name, const auto* x, float* dst,
                       unsigned n, unsigned in, unsigned out, bool residual) {
      Gemm(name, x, packed.data, residual ? temp.data : dst, n, in, out);
      Add<<<Blocks(n * out), kThreads, 0, stream>>>(
          dst, residual ? temp.data : nullptr, Weight(name + ".bias"), n * out,
          out);
      SUPERROC_CHECK_LAUNCH("vision bias and residual");
    };
    auto mlp = [&](const std::string& up, const std::string& down, unsigned n,
                   unsigned in, unsigned mid, unsigned out, float* dst,
                   bool residual, bool tanh_gelu) {
      Gemm(up, norm.data, packed.data, ff.data, n, in, mid);
      Gelu<<<Blocks(n * mid), kThreads, 0, stream>>>(
          ff.data, Weight(up + ".bias"), n * mid, mid, tanh_gelu);
      SUPERROC_CHECK_LAUNCH("vision GELU");
      project(down, ff.data, dst, n, mid, out, residual);
    };
    auto attention = [&](const std::string& prefix, float* state,
                         unsigned len) {
      const unsigned elements = rows * kHidden;
      normalize(prefix + "ln1", state, rows, kHidden);
      unsigned offset = 0;
      for (auto proj : {"attn_q", "attn_k", "attn_v"}) {
        Gemm(prefix + proj, norm.data, packed.data, temp.data, rows, kHidden,
             kHidden);
        Heads<<<Blocks(elements), kThreads, 0, stream>>>(
            temp.data, Weight(prefix + proj + ".bias"), qkv.data + offset,
            elements, len);
        SUPERROC_CHECK_LAUNCH("vision attention heads");
        offset += elements;
      }
      // The fused routine owns one independent sequence. For window
      // attention the fold above the call site makes each sequence contiguous.
      for (unsigned first = 0; first < rows; first += len) {
        const unsigned start = first * kHidden;
        const auto* q =
            reinterpret_cast<const std::uint16_t*>(qkv.data + start);
        qwen::vision::FusedVisionAttention(q, q + elements, q + 2 * elements,
                                           context.data + start, len, 0, len,
                                           stream);
      }
      project(prefix + "attn_out", context.data, state, rows, kHidden, kHidden,
              true);
    };

    if (observer)
      observer("input", std::span(patches, count * kPatchValues));
    Check(hipMemcpyAsync(temp.data, patches,
                         count * kPatchValues * sizeof(float),
                         hipMemcpyHostToDevice, stream));
    Gemm("v.patch_embd", temp.data, packed.data, hidden.data, rows,
         kPatchValues, kHidden);
    Position<<<Blocks(size), kThreads, 0, stream>>>(
        hidden.data, Weight("v.patch_embd.bias"),
        Weight<__half>("v.position_embd.weight"), tile.grid_h(), tile.grid_w());
    SUPERROC_CHECK_LAUNCH("vision patch position");
    observe("patch", hidden.data, size);
    for (unsigned i = 0; i < kDepth; ++i) {
      if (cancelled && cancelled())
        throw std::runtime_error("MiniCPM-o encoding cancelled");
      const auto prefix = Layer(i);
      attention(prefix, hidden.data, rows);
      normalize(prefix + "ln2", hidden.data, rows, kHidden);
      mlp(prefix + "ffn_down", prefix + "ffn_up", rows, kHidden, kFfn, kHidden,
          hidden.data, true, true);
      if (!i)
        observe("layer1", hidden.data, rows * kHidden);
      if (i == kWindow) {
        observe("layer7", hidden.data, rows * kHidden);
        Fold<<<Blocks(size), kThreads, 0, stream>>>(hidden.data, ff.data, rows,
                                                    tile.grid_w());
        SUPERROC_CHECK_LAUNCH("vision window order");
        attention("v.vit_merger.", ff.data, 4);
        rows /= 4;
        normalize("v.vit_merger.ds_ln", ff.data, rows, kFold);
        WindowMean<<<Blocks(rows * kHidden), kThreads, 0, stream>>>(
            ff.data, hidden.data, rows * kHidden);
        SUPERROC_CHECK_LAUNCH("vision window mean");
        mlp("v.vit_merger.ds_ffn_up", "v.vit_merger.ds_ffn_down", rows, kFold,
            4 * kFfn, kHidden, hidden.data, true, true);
        observe("window", hidden.data, rows * kHidden);
      }
    }
    observe("layer27", hidden.data, rows * kHidden);
    normalize("v.post_ln", hidden.data, rows, kHidden);
    observe("post", norm.data, rows * kHidden);
    Fold<<<Blocks(rows * kHidden), kThreads, 0, stream>>>(
        norm.data, temp.data, rows, tile.grid_w() / 2);
    SUPERROC_CHECK_LAUNCH("vision projector order");
    rows /= 4;
    normalize("mm.input_norm", temp.data, rows, kFold);
    mlp("mm.up", "mm.down", rows, kFold, kFold, kWidth, result, false, false);
    Check(hipStreamSynchronize(stream));
    observe("output", result, rows * kWidth);
  }
};

Encoder::Encoder(const std::filesystem::path& path, unsigned width)
    : impl_(std::make_unique<Impl>(path, width)) {}

Encoder::~Encoder() = default;

std::shared_ptr<Encoder> Encoder::Open(const std::filesystem::path& target,
                                       const std::filesystem::path& sidecar,
                                       unsigned width) {
  auto path = sidecar;
  if (path.empty()) {
    constexpr auto name = "MiniCPM-o-5_5-vision-F16.gguf";
    path = target.parent_path() / name;
    if (!std::filesystem::exists(path))
      path = target.parent_path().parent_path() / name;
  }
  return std::make_shared<Encoder>(path, width);
}

const std::string& Encoder::identity() const {
  return impl_->identity;
}

std::size_t Encoder::ResidentBytes() const noexcept {
  return impl_->resident.load();
}

void Encoder::Upload() {
  impl_->Upload();
}

Encoder::Embedding::~Embedding() {
  if (data_)
    (void)hipFree(data_);
}

std::shared_ptr<const Encoder::Embedding> Encoder::Encode(
    const core::Image& image, const Observer& observer,
    const CancellationCheck& is_cancelled) {
  if (is_cancelled && is_cancelled())
    throw std::runtime_error("MiniCPM-o encoding cancelled");
  const auto prepared = Prepare(image);
  Upload();
  auto output = std::shared_ptr<Embedding>(new Embedding);
  output->layout_ = prepared.layout;
  Check(hipMalloc(&output->data_,
                  std::size_t(output->rows()) * kWidth * sizeof(float)));
  const float* input = prepared.patches.data();
  float* dst = output->data_;
  for (unsigned i = 0; i <= prepared.layout.slices(); ++i) {
    const auto tile = i ? prepared.layout.slice : prepared.layout.overview;
    impl_->Run(tile, input, dst, observer, is_cancelled);
    input += tile.patches() * kPatchValues;
    dst += tile.rows() * kWidth;
  }
  return output;
}

}  // namespace superroc::models::minicpmo::vision
