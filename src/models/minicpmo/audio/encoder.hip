#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>

#include "src/core/gguf_reader.hpp"
#include "src/models/minicpmo/audio/encoder.hpp"
#include "src/models/minicpmo/audio/mel.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen3_tts/hip/encoder_ops.hpp"
#include "src/models/qwen3_tts/hip/speech_decoder_ops.hpp"

namespace superroc::models::minicpmo::audio {
namespace {
namespace ops = qwen3_tts::hip;
constexpr unsigned kHidden = 1024, kHeads = 16, kDim = kHidden / kHeads;
constexpr unsigned kLayers = 24, kFfn = 4096, kPositions = 1500;
constexpr unsigned kChunk = kRate / kHop / 2, kThreads = 256;
constexpr unsigned kWidth = Encoder::kWidth;

void Check(hipError_t result) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string("MiniCPM-o audio HIP: ") +
                             hipGetErrorString(result));
}
void Blas(hipblasStatus_t result) {
  if (result != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("MiniCPM-o audio hipBLAS status " +
                             std::to_string(result));
}
struct Handle {
  hipblasHandle_t value{};
  Handle() { Blas(hipblasCreate(&value)); }
  ~Handle() { hipblasDestroy(value); }
};
template<class T>
struct Buffer {
  T* p = nullptr;
  Buffer() = default;
  explicit Buffer(std::size_t n) { Allocate(n); }
  void Allocate(std::size_t n) {
    if (n)
      Check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
  }
  ~Buffer() {
    if (p)
      (void)hipFree(p);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

std::vector<float> Read(const float* p, std::size_t n) {
  std::vector<float> data(n);
  if (n)
    Check(hipMemcpy(data.data(), p, n * sizeof(float), hipMemcpyDeviceToHost));
  return data;
}

unsigned Blocks(unsigned n) {
  return (n + kThreads - 1) / kThreads;
}

// Keep the rounding remainder so the F16 products approximate F32 inputs.
__global__ void Split(const float* in, __half* hi, __half* lo, unsigned n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const auto top = __float2half(in[i]);
    hi[i] = top;
    lo[i] = __float2half(in[i] - __half2float(top));
  }
}

__global__ void ChunkSoftmax(float* scores, unsigned rows, unsigned keys,
                             unsigned valid, bool duplex) {
  __shared__ float scratch[kThreads];
  const auto t = threadIdx.x;
  const auto q = blockIdx.x % rows;
  auto* data = scores + blockIdx.x * keys;
  const unsigned stop = duplex ? keys : ((q / kChunk) + 1) * kChunk;
  const unsigned limit = stop < valid ? stop : valid;
  float high = -INFINITY;
  for (unsigned j = t; j < limit; j += kThreads)
    high = fmaxf(high, data[j]);
  scratch[t] = high;
  __syncthreads();
  for (unsigned d = kThreads / 2; d; d /= 2) {
    if (t < d)
      scratch[t] = fmaxf(scratch[t], scratch[t + d]);
    __syncthreads();
  }
  high = scratch[0];
  __syncthreads();
  float sum = 0;
  for (unsigned j = t; j < keys; j += kThreads) {
    const float value = j < limit ? expf(data[j] - high) : 0;
    data[j] = value;
    sum += value;
  }
  scratch[t] = sum;
  __syncthreads();
  for (unsigned d = kThreads / 2; d; d /= 2) {
    if (t < d)
      scratch[t] += scratch[t + d];
    __syncthreads();
  }
  for (unsigned j = t; j < keys; j += kThreads)
    data[j] /= scratch[0];
}

__global__ void Pool(const float* src, float* dst, unsigned n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const auto start = (i / kWidth) * kPool * kWidth + i % kWidth;
    float sum = 0;
    for (unsigned j = 0; j < kPool; ++j)
      sum += src[start + j * kWidth];
    dst[i] = sum / kPool;
  }
}

std::string Layer(unsigned i) {
  return "encoder.blocks." + std::to_string(i) + ".";
}

struct Weights {
  std::size_t resident = 0;
  std::unordered_map<std::string, Buffer<std::byte>> data;
  explicit Weights(const std::filesystem::path& path) {
    using Reader = core::GgufReader;
    using Type = core::GgmlType;
    std::string why;
    auto file = Reader::OpenFile(path, &why, Reader::FileRole::kSidecar);
    if (!file)
      throw std::runtime_error("Cannot open MiniCPM-o audio file: " + why);
    if (file->GetMetadataString("general.architecture") != "whisper" ||
        file->GetMetadataString("general.description") !=
            "audio encoder for MiniCPM-omni" ||
        file->GetTensorCount() != 371)
      throw std::runtime_error("Expected the MiniCPM-o Whisper audio F16 GGUF");
    auto expect = [&](const char* name, unsigned value) {
      if (file->GetMetadataUint64(name) != value)
        throw std::runtime_error(
            std::string("Incompatible MiniCPM-o audio field: ") + name);
    };
    expect("encoder_attention_heads", kHeads);
    expect("encoder_ffn_dim", kFfn);
    expect("encoder_layers", kLayers);
    expect("num_hidden_layers", kLayers);
    expect("d_model", kHidden);
    expect("audio_pool_step", kPool);
    expect("n_mel", kBands);
    expect("n_fft", kBins);
    const auto* field = file->FindMetadata("filters");
    const auto* bank =
        field ? std::get_if<std::vector<double>>(&field->value) : nullptr;
    auto expected = Filters();
    if (!bank || bank->size() != expected.size())
      throw std::runtime_error("Invalid MiniCPM-o audio filters array");
    for (std::size_t i = 0; i < expected.size(); ++i) {
      // The file holds the bank rounded to seven digits.
      if (!(std::abs((*bank)[i] - expected[i]) <= 1e-7))
        throw std::runtime_error(
            "MiniCPM-o mel filter differs at coefficient " + std::to_string(i));
    }

    auto bind = [&](const std::string& key, Type type,
                    std::vector<std::uint64_t> dims) {
      const auto* tensor = file->FindTensor(key);
      if (!tensor || !tensor->data || tensor->type != type ||
          tensor->dimensions != dims ||
          tensor->size_bytes !=
              tensor->ElementCount() * (type == Type::kF16 ? 2 : 4))
        throw std::runtime_error(
            "Missing or incompatible MiniCPM-o audio tensor: " + key);
      data.try_emplace(key);
    };
    auto norm = [&](const std::string& key) {
      bind(key + ".weight", Type::kF32, {kHidden});
      bind(key + ".bias", Type::kF32, {kHidden});
    };
    auto linear = [&](const std::string& key, unsigned in, unsigned out,
                      bool bias = true) {
      bind(key + ".weight", Type::kF16, {in, out});
      if (bias)
        bind(key + ".bias", Type::kF32, {out});
    };
    for (const auto& key : {"encoder.conv1", "encoder.conv2"}) {
      const std::string prefix(key);
      bind(prefix + ".weight", Type::kF16,
           {3, prefix == "encoder.conv1" ? kBands : kHidden, kHidden});
      bind(prefix + ".bias", Type::kF32, {1, kHidden});
    }
    bind("encoder.positional_embedding", Type::kF32, {kHidden, kPositions});
    norm("encoder.ln_post");
    for (unsigned i = 0; i < kLayers; ++i) {
      auto base = Layer(i);
      norm(base + "attn_ln");
      norm(base + "mlp_ln");
      for (auto name : {"query", "key", "value", "out"}) {
        linear(base + "attn." + name, kHidden, kHidden,
               std::string_view(name) != "key");
      }
      linear(base + "mlp.0", kHidden, kFfn);
      linear(base + "mlp.2", kFfn, kHidden);
    }
    linear("audio_projector.linear1", kHidden, kWidth);
    linear("audio_projector.linear2", kWidth, kWidth);
    for (auto& [name, buffer] : data) {
      const auto* t = file->FindTensor(name);
      buffer.Allocate(t->size_bytes);
      resident += t->size_bytes;
      Check(hipMemcpy(buffer.p, t->data, t->size_bytes, hipMemcpyHostToDevice));
    }
  }
  const float* F32(const std::string& name) const {
    return reinterpret_cast<const float*>(data.at(name).p);
  }
};

struct Cache {
  StreamingMel mel;
  Buffer<float> key, value;
  unsigned past = 0;
  Cache()
      : key(kLayers * kPositions * kHidden),
        value(kLayers * kPositions * kHidden) {}
};
}  // namespace

struct Encoder::Impl {
  Weights weights;
  Handle blas;
  std::unique_ptr<Cache> cache;
  explicit Impl(const std::filesystem::path& path) : weights(path) {}

  void Product(const void* w, const __half* x, float* y, unsigned rows,
               unsigned out, unsigned in) {
    if (!qwen38_flash_next::rocm::UnquantizedF16Gemm(w, x, y, rows, out, in,
                                                     nullptr)) {
      // The first convolution has 3 * 80 columns, outside the shared tile.
      const float one = 1, zero = 0;
      Blas(hipblasGemmEx(blas.value, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                         &one, w, HIP_R_16F, in, x, HIP_R_16F, in, &zero, y,
                         HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                         HIPBLAS_GEMM_DEFAULT));
    }
    Check(hipGetLastError());
  }

  void Attention(const float* q, const float* k, const float* v, float* scores,
                 float* y, unsigned rows, unsigned keys, unsigned valid,
                 bool duplex) {
    const float one = 1, zero = 0,
                scale = 1 / std::sqrt(static_cast<float>(kDim));
    Blas(hipblasGemmStridedBatchedEx(
        blas.value, HIPBLAS_OP_T, HIPBLAS_OP_N, keys, rows, kDim, &scale, k,
        HIP_R_32F, kHidden, kDim, q, HIP_R_32F, kHidden, kDim, &zero, scores,
        HIP_R_32F, keys, rows * keys, kHeads, HIPBLAS_COMPUTE_32F,
        HIPBLAS_GEMM_DEFAULT));
    ChunkSoftmax<<<rows * kHeads, kThreads>>>(scores, rows, keys, valid,
                                              duplex);
    Check(hipGetLastError());
    Blas(hipblasGemmStridedBatchedEx(
        blas.value, HIPBLAS_OP_N, HIPBLAS_OP_N, kDim, rows, keys, &one, v,
        HIP_R_32F, kHidden, kDim, scores, HIP_R_32F, keys, rows * keys, &zero,
        y, HIP_R_32F, kHidden, kDim, kHeads, HIPBLAS_COMPUTE_32F,
        HIPBLAS_GEMM_DEFAULT));
  }

  std::vector<float> Run(std::span<const float> mel, unsigned valid_frames,
                         std::size_t segment, Cache* state,
                         const Observer& observe) {
    const unsigned frames = static_cast<unsigned>(mel.size() / kBands);
    const unsigned conv = (frames + 1) / 2;
    const unsigned prefix = state && state->past ? (kContext + 1) / 2 : 0;
    const unsigned rows = conv - prefix - (state ? (kContext + 1) / 2 : 0);
    // The maker checks capacity before removing convolution context.
    if (state && state->past + conv >= kPositions)
      state->past = 0;
    const unsigned past = state ? state->past : 0;
    const unsigned keys = past + rows;
    // Whole batches compare the key index with the raw feature length.
    const unsigned valid = state ? keys : std::min(valid_frames, keys);
    const unsigned capacity = conv * kFfn;
    Buffer<__half> high(capacity), low(capacity);
    Buffer<float> tail(capacity), columns(capacity), first(frames * kHidden),
        second(conv * kHidden), x(rows * kHidden), norm(rows * kHidden),
        q(rows * kHidden), a(rows * kHidden), tmp(rows * kHidden),
        ff(rows * kFfn), scores(rows * keys * kHeads),
        k0(state ? 0 : rows * kHidden), v0(state ? 0 : rows * kHidden);

    auto trace = [&](std::string_view name, const float* data, unsigned n,
                     unsigned width) {
      if (observe) {
        auto host = Read(data, n * width);
        observe(segment, name, host, width);
      }
    };
    auto linear = [&](const std::string& name, const float* input,
                      float* output, unsigned n, unsigned in, unsigned out,
                      bool bias = true) {
      const auto* w = weights.data.at(name + ".weight").p;
      Split<<<Blocks(n * in), kThreads>>>(input, high.p, low.p, n * in);
      Check(hipGetLastError());
      Product(w, high.p, output, n, out, in);
      Product(w, low.p, tail.p, n, out, in);
      ops::LaunchAdd(output, tail.p, output, n * out, nullptr);
      if (bias)
        ops::LaunchAddBias(output, weights.F32(name + ".bias"), n, out,
                           nullptr);
      Check(hipGetLastError());
    };
    auto normalize = [&](const std::string& name) {
      ops::LaunchLayerNorm(x.p, weights.F32(name + ".weight"),
                           weights.F32(name + ".bias"), norm.p, rows, kHidden,
                           1e-5F, nullptr);
      Check(hipGetLastError());
    };
    auto convolution = [&](const std::string& name, const float* input,
                           float* output, unsigned n, unsigned channels,
                           unsigned stride) {
      const unsigned count = (n + stride - 1) / stride;
      ops::LaunchEncoderConv1dIm2Col(input, columns.p, n, channels, count, 3,
                                     stride, 1, 1,
                                     ops::EncoderPaddingMode::kZero, nullptr);
      linear(name, columns.p, output, count, channels * 3, kHidden);
      ops::LaunchGelu(output, count * kHidden, nullptr);
      Check(hipGetLastError());
    };
    if (observe)
      observe(segment, "mel", mel, kBands);
    Check(hipMemcpy(x.p, mel.data(), mel.size_bytes(), hipMemcpyHostToDevice));
    convolution("encoder.conv1", x.p, first.p, frames, kBands, 1);
    convolution("encoder.conv2", first.p, second.p, frames, kHidden, 2);
    trace("conv2", second.p, conv, kHidden);
    ops::LaunchAdd(second.p + prefix * kHidden,
                   weights.F32("encoder.positional_embedding") + past * kHidden,
                   x.p, rows * kHidden, nullptr);
    for (unsigned i = 0; i < kLayers; ++i) {
      const auto layer = Layer(i);
      const auto offset = i * kPositions * kHidden;
      auto* k = state ? state->key.p + offset : k0.p;
      auto* v = state ? state->value.p + offset : v0.p;
      normalize(layer + "attn_ln");
      linear(layer + "attn.query", norm.p, q.p, rows, kHidden, kHidden);
      linear(layer + "attn.key", norm.p, k + past * kHidden, rows, kHidden,
             kHidden, false);
      linear(layer + "attn.value", norm.p, v + past * kHidden, rows, kHidden,
             kHidden);
      Attention(q.p, k, v, scores.p, a.p, rows, keys, valid, state != nullptr);
      linear(layer + "attn.out", a.p, tmp.p, rows, kHidden, kHidden);
      ops::LaunchAdd(x.p, tmp.p, x.p, rows * kHidden, nullptr);
      normalize(layer + "mlp_ln");
      linear(layer + "mlp.0", norm.p, ff.p, rows, kHidden, kFfn);
      ops::LaunchGelu(ff.p, rows * kFfn, nullptr);
      linear(layer + "mlp.2", ff.p, tmp.p, rows, kFfn, kHidden);
      ops::LaunchAdd(x.p, tmp.p, x.p, rows * kHidden, nullptr);
      if (i == 0 || i + 1 == kLayers)
        trace(i == 0 ? "layer1" : "layer24", x.p, rows, kHidden);
    }
    normalize("encoder.ln_post");
    trace("norm", norm.p, rows, kHidden);
    linear("audio_projector.linear1", norm.p, ff.p, rows, kHidden, kWidth);
    ops::LaunchRelu(ff.p, rows * kWidth, nullptr);
    linear("audio_projector.linear2", ff.p, columns.p, rows, kWidth, kWidth);
    trace("projector", columns.p, rows, kWidth);
    const unsigned pooled = rows / kPool;
    if (pooled) {
      Pool<<<Blocks(pooled * kWidth), kThreads>>>(columns.p, ff.p,
                                                  pooled * kWidth);
      Check(hipGetLastError());
    }
    auto output = Read(ff.p, pooled * kWidth);
    if (observe)
      observe(segment, "pool", output, kWidth);
    if (state)
      state->past = keys;
    else
      output.resize(((valid_frames + 1) / 2 / kPool) * kWidth);
    return output;
  }
};

Encoder::Encoder(const std::filesystem::path& path)
    : impl_(std::make_unique<Impl>(path)) {}
Encoder::~Encoder() = default;
std::size_t Encoder::ResidentBytes() const noexcept {
  return impl_->weights.resident;
}
void Encoder::Reset() {
  impl_->cache.reset();
}

std::vector<float> Encoder::Encode(std::span<const float> pcm,
                                   const Observer& observe) {
  std::vector<float> result;
  const auto batch_frames = Frames(std::min(pcm.size(), kSegment));
  std::size_t index = 0;
  while (!pcm.empty()) {
    const auto part = pcm.first(std::min(pcm.size(), kSegment));
    auto mel = Mel(part);
    mel.resize(batch_frames * kBands);
    auto out = impl_->Run(mel, static_cast<unsigned>(Frames(part.size())),
                          index++, nullptr, observe);
    result.insert(result.end(), out.begin(), out.end());
    pcm = pcm.subspan(part.size());
  }
  return result;
}

std::vector<float> Encoder::Push(std::span<const float> second,
                                 const Observer& observe) {
  if (!impl_->cache)
    impl_->cache = std::make_unique<Cache>();
  try {
    const auto mel = impl_->cache->mel.Push(second);
    return impl_->Run(mel, static_cast<unsigned>(mel.size() / kBands), 0,
                      impl_->cache.get(), observe);
  } catch (...) {
    Reset();
    throw;
  }
}
}  // namespace superroc::models::minicpmo::audio
