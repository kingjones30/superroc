#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <random>
#include <unordered_map>

#include "src/models/glimmer/hip/glimmer_decode.hpp"
#include "src/models/llama/hip/llama_rope.hpp"
#include "src/models/minicpmo/speech/file.hpp"
#include "src/models/minicpmo/speech/sampling.hpp"
#include "src/models/minicpmo/speech/talker.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace superroc::models::minicpmo::speech {
namespace {
constexpr unsigned kWidth = 768, kLayers = 20, kFF = 3072;
constexpr unsigned kHeads = 12, kDim = 64, kThreads = 256;
constexpr unsigned kCodes = kEos + 1;
constexpr std::size_t kPlane = kCapacity * kWidth * kLayers;

void Check(hipError_t rc) {
  if (rc != hipSuccess)
    throw std::runtime_error(std::string("Talker HIP: ") +
                             hipGetErrorString(rc));
}

void Check(hip::GlimmerLaunchStatus rc) {
  if (!rc.ok)
    throw std::runtime_error(rc.error ? rc.error : "Talker attention failed.");
}

struct Free {
  void operator()(void* p) const { (void)hipFree(p); }
};

template<class T>
using Device = std::unique_ptr<T, Free>;

template<class T>
Device<T> Allocate(std::size_t n) {
  void* p = nullptr;
  Check(hipMalloc(&p, n * sizeof(T)));
  return Device<T>(static_cast<T*>(p));
}

void Read(std::vector<float>& dst, const float* src, std::size_t n) {
  dst.resize(n);
  Check(hipMemcpy(dst.data(), src, n * sizeof(float), hipMemcpyDeviceToHost));
}

__global__ void Pack(const float* x, __half* out, unsigned n) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = __float2half(x[i]);
}

__global__ void BiasRelu(float* x, const float* b) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  x[i] = fmaxf(x[i] + b[i % kWidth], 0.0F);
}

// One block per input row. Text markers and speech codes are table only.
__global__ void Assemble(const __half* table, const Id* ids, float* x,
                         const float* projected, const float* bias,
                         unsigned text) {
  unsigned row = blockIdx.x;
  unsigned t = threadIdx.x;
  auto* embedding = table + ids[row] * kWidth;
  x += row * kWidth;
  if (row >= text) {
    for (unsigned i = t; i < kWidth; i += kThreads)
      x[i] = __half2float(embedding[i]);
    return;
  }
  __shared__ float sums[kThreads];
  projected += row * kWidth;
  float sum = 0;
  for (unsigned i = t; i < kWidth; i += kThreads) {
    x[i] = projected[i] + bias[i];
    sum += x[i] * x[i];
  }
  sums[t] = sum;
  __syncthreads();
  for (unsigned step = kThreads / 2; step; step /= 2) {
    if (t < step)
      sums[t] += sums[t + step];
    __syncthreads();
  }
  float len = fmaxf(sqrtf(sums[0]), 1e-12F);
  for (unsigned i = t; i < kWidth; i += kThreads)
    x[i] = __half2float(embedding[i]) + x[i] / len;
}

struct Weights {
  std::unordered_map<std::string, Device<char>> data;

  explicit Weights(const std::filesystem::path& path) {
    auto f = Open(path, "llama", 197);
    if (f->GetMetadataUint32("llama.block_count") != kLayers ||
        f->GetMetadataUint32("llama.context_length") != kCapacity ||
        f->GetMetadataUint32("llama.embedding_length") != kWidth ||
        f->GetMetadataUint32("llama.feed_forward_length") != kFF ||
        f->GetMetadataUint32("llama.attention.head_count") != kHeads ||
        f->GetMetadataUint32("llama.attention.head_count_kv") != kHeads ||
        f->GetMetadataUint32("llama.attention.key_length") != kDim ||
        f->GetMetadataUint32("llama.attention.value_length") != kDim ||
        f->GetMetadataUint32("llama.rope.dimension_count") != kDim ||
        f->GetMetadataFloat32("llama.rope.freq_base") != 10000.F ||
        f->GetMetadataFloat32("llama.attention.layer_norm_rms_epsilon") !=
            1e-6F)
      throw std::runtime_error("Incompatible MiniCPM-o talker metadata.");
    auto add = [&](std::string key, unsigned in, unsigned out = 0,
                   bool used = true) {
      std::vector<std::uint64_t> shape{in};
      if (out)
        shape.push_back(out);
      auto& t = Require(*f, key, out ? Type::kF16 : Type::kF32, shape);
      if (used) {
        auto mem = Allocate<char>(t.size_bytes);
        Check(
            hipMemcpy(mem.get(), t.data, t.size_bytes, hipMemcpyHostToDevice));
        data.emplace(key, std::move(mem));
      }
    };
    add("token_embd.weight", kWidth, 32000, false);
    add("emb_text.weight", kWidth, kTextCount);
    add("emb_code.0.weight", kWidth, kCodes);
    add("head_code.0.weight", kWidth, kCodes);
    add("output_norm.weight", kWidth);
    for (std::string p : {"projector_semantic", "projector_spk"}) {
      bool used = p == "projector_semantic";
      add(p + ".linear1.weight", kHidden, kWidth, used);
      add(p + ".linear1.bias", kWidth, 0, used);
      add(p + ".linear2.weight", kWidth, kWidth, used);
      add(p + ".linear2.bias", kWidth, 0, used);
      add(p + "_norm.weight", kWidth, 0, false);
      add(p + "_norm.bias", kWidth, 0, false);
    }
    for (unsigned i = 0; i < kLayers; ++i) {
      auto p = "blk." + std::to_string(i) + ".";
      add(p + "attn_norm.weight", kWidth);
      add(p + "ffn_norm.weight", kWidth);
      for (auto name : {"attn_q", "attn_k", "attn_v", "attn_output"})
        add(p + name + ".weight", kWidth, kWidth);
      add(p + "ffn_gate.weight", kWidth, kFF);
      add(p + "ffn_up.weight", kWidth, kFF);
      add(p + "ffn_down.weight", kFF, kWidth);
    }
  }

  template<class T = float>
  const T* Get(const std::string& name) const {
    return reinterpret_cast<const T*>(data.at(name).get());
  }
};
}  // namespace

struct Talker::Impl {
  Weights w;
  Device<float> keys = Allocate<float>(kPlane);
  Device<float> values = Allocate<float>(kPlane);
  Device<float> scores = Allocate<float>(kCodes);
  Device<Id> ids = Allocate<Id>(kCapacity);
  Device<__half> packed;
  Device<float> work;
  unsigned capacity = 0, pos = 0;
  std::mt19937 random;
  std::vector<Id> text, history;
  std::vector<float> rows;
  bool ready = false;

  explicit Impl(const std::filesystem::path& file) : w(file) {}

  void Linear(const std::string& name, const float* in, float* out, unsigned n,
              unsigned m = kWidth, unsigned k = kWidth) {
    Pack<<<(n * k + kThreads - 1) / kThreads, kThreads>>>(in, packed.get(),
                                                          n * k);
    Check(hipGetLastError());
    if (!qwen38_flash_next::rocm::UnquantizedF16Gemm(
            w.Get<__half>(name + ".weight"), packed.get(), out, n, m, k,
            nullptr))
      throw std::runtime_error("Unsupported talker projection " + name + ".");
    Check(hipGetLastError());
  }

  std::vector<float> Forward(std::span<const Id> input, bool prompt,
                             Trace* trace) {
    if (input.empty() || input.size() > kCapacity - pos)
      throw std::runtime_error("Talker KV capacity exceeded.");
    unsigned n = input.size(), size = n * kWidth;
    if (n > capacity) {
      work = Allocate<float>(n * (2 * kWidth + 3 * kFF));
      packed = Allocate<__half>(n * kFF);
      capacity = n;
    }
    auto* x = work.get();
    auto* norm = x + size;
    auto* a = norm + size;
    auto* b = a + n * kFF;
    auto* c = b + n * kFF;
    Check(hipMemcpy(ids.get(), input.data(), input.size_bytes(),
                    hipMemcpyHostToDevice));
    unsigned count = prompt ? text.size() : 0;
    if (count) {
      Check(hipMemcpy(a, rows.data(), rows.size() * sizeof(float),
                      hipMemcpyHostToDevice));
      Linear("projector_semantic.linear1", a, b, count, kWidth, kHidden);
      BiasRelu<<<count * kWidth / kThreads, kThreads>>>(
          b, w.Get("projector_semantic.linear1.bias"));
      Check(hipGetLastError());
      Linear("projector_semantic.linear2", b, a, count);
    }
    Assemble<<<n, kThreads>>>(
        w.Get<__half>(prompt ? "emb_text.weight" : "emb_code.0.weight"),
        ids.get(), x, a, w.Get("projector_semantic.linear2.bias"), count);
    Check(hipGetLastError());
    if (trace)
      Read(trace->input, x, size);
    for (unsigned l = 0; l < kLayers; ++l) {
      auto p = "blk." + std::to_string(l) + ".";
      hip::LaunchBatchedRMSNorm(x, w.Get(p + "attn_norm.weight"), norm, nullptr,
                                n, kWidth, 1e-6F, nullptr);
      Linear(p + "attn_q", norm, a, n);
      Linear(p + "attn_k", norm, b, n);
      Linear(p + "attn_v", norm, c, n);
      hip::LaunchBatchedRoPENorm(a, b, n, kHeads, kHeads, kDim, kDim, pos,
                                 10000.F, nullptr);
      Check(hip::LaunchGlimmerBatchedWriteKv(b, c, keys.get(), values.get(), l,
                                             pos, n, kCapacity, kHeads, kDim,
                                             size, kPlane, nullptr));
      Check(hip::LaunchGlimmerPrefillAttention(
          a, nullptr, keys.get(), values.get(), norm, l, pos, n, 0, kCapacity,
          kHeads, kHeads, kDim, size, 0, kPlane, size, nullptr));
      Linear(p + "attn_output", norm, a, n);
      hip::LaunchResidualAdd(x, a, x, size, nullptr);
      hip::LaunchBatchedRMSNorm(x, w.Get(p + "ffn_norm.weight"), norm, nullptr,
                                n, kWidth, 1e-6F, nullptr);
      Linear(p + "ffn_gate", norm, a, n, kFF);
      Linear(p + "ffn_up", norm, b, n, kFF);
      hip::LaunchBatchedSwiGLUActivation(a, b, c, nullptr, n * kFF, nullptr);
      Linear(p + "ffn_down", c, a, n, kWidth, kFF);
      hip::LaunchResidualAdd(x, a, x, size, nullptr);
      if (trace && l == 0)
        Read(trace->layer1, x, size);
      if (trace && l + 1 == kLayers)
        Read(trace->layer20, x, size);
    }
    hip::LaunchBatchedRMSNorm(x, w.Get("output_norm.weight"), norm, nullptr, n,
                              kWidth, 1e-6F, nullptr);
    if (trace)
      Read(trace->norm, norm, size);
    Linear("head_code.0", norm + size - kWidth, scores.get(), 1, kCodes);
    std::vector<float> logits;
    Read(logits, scores.get(), kCodes);
    pos += n;
    return logits;
  }
};

Talker::Talker(const std::filesystem::path& file)
    : impl_(std::make_unique<Impl>(file)) {}
Talker::~Talker() = default;

void Talker::Start(std::span<const float> voice, std::uint32_t seed) {
  if (!voice.empty())
    throw std::runtime_error(
        "Dedicated speaker rows are disabled in this checkpoint.");
  auto& s = *impl_;
  s.pos = 0;
  s.text.clear();
  s.rows.clear();
  s.history.clear();
  s.random.seed(seed);
  s.ready = true;
}

void Talker::Push(std::span<const Id> tokens, std::span<const float> hidden) {
  auto& s = *impl_;
  if (!s.ready || tokens.size() > kCapacity - s.pos - s.text.size() ||
      hidden.size() != tokens.size() * kHidden)
    throw std::runtime_error(
        "Start the talker and provide one 2048-wide row per id within "
        "capacity.");
  s.text.insert(s.text.end(), tokens.begin(), tokens.end());
  s.rows.insert(s.rows.end(), hidden.begin(), hidden.end());
}

std::vector<Id> Talker::Next(Generation g, Trace* trace,
                             std::span<const Id> forced,
                             const std::function<bool(Id)>& sink) {
  auto& s = *impl_;
  if (!s.ready || (g.mode == Mode::kReply && (!g.final || s.pos)))
    throw std::runtime_error("Start a fresh talker for a full reply.");
  auto prompt = Prompt(s.text, g.final);
  const bool duplex = g.mode == Mode::kDuplex;
  const bool mask = g.suppress_eos || (duplex && !g.final && s.pos != 0);
  const auto draws = Budget(g, s.text.size());
  if (forced.size() > draws)
    throw std::runtime_error("Too many forced talker draws.");
  if (trace)
    *trace = {};
  if (duplex)
    s.history.clear();
  s.ready = false;
  auto logits = s.Forward(prompt, true, trace);
  std::vector<Id> codes;
  for (unsigned i = 0; i < draws; ++i) {
    auto probs = Scores(logits, s.history, g.mode, mask);
    if (trace && i < 20) {
      trace->logits.insert(trace->logits.end(), logits.begin(), logits.end());
      trace->scores.insert(trace->scores.end(), probs.begin(), probs.end());
    }
    Id id;
    if (i < forced.size())
      id = forced[i];
    else if (g.greedy)
      id = std::max_element(probs.begin(), probs.end()) - probs.begin();
    else
      id = std::discrete_distribution<Id>(probs.begin(), probs.end())(s.random);
    if (id < 0 || id > kEos || (mask && id == kEos))
      throw std::runtime_error("Invalid forced speech code.");
    if (id == kEos || (duplex && i + 1 == draws))
      break;
    s.history.push_back(id);
    codes.push_back(id);
    if (sink && !sink(id))
      break;
    if (i + 1 < draws)
      logits = s.Forward(std::span<const Id>(&id, 1), false, nullptr);
  }
  s.text.clear();
  s.rows.clear();
  s.ready = !g.final;
  return codes;
}

}  // namespace superroc::models::minicpmo::speech
